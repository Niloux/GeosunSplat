/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#ifndef NOMINMAX
#define NOMINMAX
#endif

#include "bilateral_grid.hpp"
#include "config_serialization.hpp"
#include "core/cuda_error.hpp"
#include "core/logger.hpp"
#include "core/tensor/internal/cuda_stream_context.hpp"
#include "core/tensor/internal/tensor_serialization.hpp"
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
#include <limits>
#include <nvtx3/nvToolsExt.h>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace geosun::splat::training {

    namespace {
        constexpr uint32_t CHECKPOINT_MAGIC = 0x4C464247; // "LFBG"
        constexpr uint32_t CHECKPOINT_MIN_VERSION = 1;
        constexpr uint32_t CHECKPOINT_VERSION = 4;
        constexpr uint32_t CONFIG_SCHEMA_VERSION = 4;
        constexpr uint32_t CONFIG_SCHEMA_V1_BYTES = 52;
        constexpr uint32_t CONFIG_SCHEMA_V2_BYTES = 56;
        constexpr uint32_t CONFIG_SCHEMA_V3_BYTES = 60;
        constexpr uint32_t CONFIG_SCHEMA_V4_BYTES = 72;

        constexpr float kCharbonnierTvScale = 0.015f;
        constexpr float kCharbonnierTvEps = 0.05f;
        constexpr float kCharbonnierTvZWeight = 0.5f;

        [[nodiscard]] bool is_known_parameterization(const int32_t value) {
            return value == static_cast<int32_t>(BilateralGridParameterization::ExposureChroma);
        }

        struct DeserializedGridConfig {
            BilateralGrid::Config config{};
            BilateralGridParameterization parameterization = BilateralGridParameterization::ExposureChroma;
        };

        void serialize_config(std::ostream& os,
                              const BilateralGrid::Config& config,
                              const BilateralGridParameterization parameterization) {
            using config_serialization_detail::write_little_endian;

            // Schema is append-only. Bump the schema version and append fields;
            // payload size lets older readers skip the suffix and retain defaults.
            write_little_endian(os, CONFIG_SCHEMA_VERSION, "bilateral-grid config schema");
            write_little_endian(os, CONFIG_SCHEMA_V4_BYTES, "bilateral-grid config size");
            write_little_endian(os, config.lr, "bilateral-grid config lr");
            write_little_endian(os, config.beta1, "bilateral-grid config beta1");
            write_little_endian(os, config.beta2, "bilateral-grid config beta2");
            write_little_endian(os, config.eps, "bilateral-grid config eps");
            write_little_endian(
                os, static_cast<int32_t>(config.warmup_steps), "bilateral-grid config warmup_steps");
            write_little_endian(
                os, config.warmup_start_factor, "bilateral-grid config warmup_start_factor");
            write_little_endian(os, config.final_lr_factor, "bilateral-grid config final_lr_factor");
            write_little_endian(os, static_cast<int32_t>(parameterization),
                                "bilateral-grid config parameterization");
            // Reserved slot formerly holding use_adagrad (removed).
            write_little_endian(os, int32_t{0},
                                "bilateral-grid config reserved");
            write_little_endian(os, static_cast<int32_t>(config.per_image_adam ? 1 : 0),
                                "bilateral-grid config per_image_adam");
            write_little_endian(os, static_cast<int32_t>(config.charbonnier_tv ? 1 : 0),
                                "bilateral-grid config charbonnier_tv");
            write_little_endian(os, config.zero_prior_weight,
                                "bilateral-grid config zero_prior_weight");
        }

        [[nodiscard]] DeserializedGridConfig deserialize_config(std::istream& is) {
            using config_serialization_detail::read_little_endian;

            const uint32_t schema_version =
                read_little_endian<uint32_t>(is, "bilateral-grid config schema");
            const uint32_t payload_bytes =
                read_little_endian<uint32_t>(is, "bilateral-grid config size");
            if (schema_version == 0) {
                config_serialization_detail::throw_config_data_loss(
                    "bilateral-grid config schema", "version must be positive");
            }
            if (payload_bytes < CONFIG_SCHEMA_V1_BYTES ||
                payload_bytes > config_serialization_detail::MAX_CONFIG_PAYLOAD_BYTES) {
                config_serialization_detail::throw_config_data_loss(
                    "bilateral-grid config size", "payload size is out of bounds");
            }

            DeserializedGridConfig parsed{};
            parsed.config.lr = read_little_endian<double>(is, "bilateral-grid config lr");
            parsed.config.beta1 = read_little_endian<double>(is, "bilateral-grid config beta1");
            parsed.config.beta2 = read_little_endian<double>(is, "bilateral-grid config beta2");
            parsed.config.eps = read_little_endian<double>(is, "bilateral-grid config eps");
            parsed.config.warmup_steps =
                read_little_endian<int32_t>(is, "bilateral-grid config warmup_steps");
            parsed.config.warmup_start_factor =
                read_little_endian<double>(is, "bilateral-grid config warmup_start_factor");
            parsed.config.final_lr_factor =
                read_little_endian<double>(is, "bilateral-grid config final_lr_factor");
            uint32_t consumed = CONFIG_SCHEMA_V1_BYTES;
            if (payload_bytes >= CONFIG_SCHEMA_V2_BYTES) {
                const int32_t parameterization =
                    read_little_endian<int32_t>(is, "bilateral-grid config parameterization");
                if (!is_known_parameterization(parameterization)) {
                    config_serialization_detail::throw_config_data_loss(
                        "bilateral-grid config parameterization", "unknown parameterization");
                }
                parsed.parameterization = static_cast<BilateralGridParameterization>(parameterization);
                consumed = CONFIG_SCHEMA_V2_BYTES;
            }
            if (payload_bytes >= CONFIG_SCHEMA_V3_BYTES) {
                const int32_t legacy_use_adagrad =
                    read_little_endian<int32_t>(is, "bilateral-grid config use_adagrad");
                if (legacy_use_adagrad != 0) {
                    config_serialization_detail::throw_config_data_loss(
                        "bilateral-grid config use_adagrad", "AdaGrad bilateral grids are no longer supported");
                }
                consumed = CONFIG_SCHEMA_V3_BYTES;
            }
            if (payload_bytes >= CONFIG_SCHEMA_V4_BYTES) {
                const int32_t per_image_adam =
                    read_little_endian<int32_t>(is, "bilateral-grid config per_image_adam");
                const int32_t charbonnier_tv =
                    read_little_endian<int32_t>(is, "bilateral-grid config charbonnier_tv");
                const float zero_prior_weight =
                    read_little_endian<float>(is, "bilateral-grid config zero_prior_weight");
                parsed.config.per_image_adam = (per_image_adam != 0);
                parsed.config.charbonnier_tv = (charbonnier_tv != 0);
                parsed.config.zero_prior_weight = zero_prior_weight;
                consumed = CONFIG_SCHEMA_V4_BYTES;
            }
            config_serialization_detail::skip_bytes(
                is, payload_bytes - consumed, "bilateral-grid config");
            return parsed;
        }

        struct ImageLayout {
            bool chw = false;
            int height = 0;
            int width = 0;
        };

        [[nodiscard]] size_t validated_grid_elements(
            const int num_images,
            const int grid_width,
            const int grid_height,
            const int grid_guidance,
            const int channels,
            const int total_iterations,
            const BilateralGrid::Config& config) {
            if (num_images <= 0 || grid_width <= 0 || grid_height <= 0 || grid_guidance <= 0)
                throw std::invalid_argument("BilateralGrid dimensions and image count must be positive");
            if (channels <= 0)
                throw std::invalid_argument("BilateralGrid channel count must be positive");
            if (total_iterations <= 0)
                throw std::invalid_argument("BilateralGrid total_iterations must be positive");
            if (!std::isfinite(config.lr) || config.lr < 0.0 ||
                !std::isfinite(config.beta1) || config.beta1 < 0.0 || config.beta1 >= 1.0 ||
                !std::isfinite(config.beta2) || config.beta2 < 0.0 || config.beta2 >= 1.0 ||
                !std::isfinite(config.eps) || config.eps <= 0.0 || config.warmup_steps < 0 ||
                !std::isfinite(config.warmup_start_factor) || config.warmup_start_factor < 0.0 ||
                !std::isfinite(config.final_lr_factor) || config.final_lr_factor <= 0.0 ||
                !std::isfinite(config.zero_prior_weight) || config.zero_prior_weight < 0.0f) {
                throw std::invalid_argument("Invalid BilateralGrid optimizer configuration");
            }

            uint64_t elements = static_cast<uint64_t>(num_images);
            for (const uint64_t factor : {
                     static_cast<uint64_t>(channels),
                     static_cast<uint64_t>(grid_guidance),
                     static_cast<uint64_t>(grid_height),
                     static_cast<uint64_t>(grid_width)}) {
                if (elements > std::numeric_limits<uint64_t>::max() / factor)
                    throw std::length_error("BilateralGrid allocation size overflows");
                elements *= factor;
            }
            if (elements > geosun::splat::core::MAX_SERIALIZED_TENSOR_BYTES / sizeof(float) ||
                elements > static_cast<uint64_t>(std::numeric_limits<int>::max())) {
                throw std::length_error("BilateralGrid allocation exceeds the CUDA kernel index budget");
            }
            return static_cast<size_t>(elements);
        }

        [[nodiscard]] ImageLayout validate_image_tensor(
            const geosun::splat::core::Tensor& tensor,
            const std::string_view operation) {
            if (!tensor.is_valid())
                throw std::invalid_argument(std::string(operation) + ": image tensor is invalid");
            if (tensor.device() != geosun::splat::core::Device::CUDA || tensor.dtype() != geosun::splat::core::DataType::Float32)
                throw std::invalid_argument(std::string(operation) + ": image tensor must be CUDA Float32");
            if (tensor.ndim() != 3)
                throw std::invalid_argument(std::string(operation) + ": image tensor must have rank 3");

            const auto& shape = tensor.shape();
            const bool chw = shape[0] == 3;
            const bool hwc = shape[2] == 3;
            if (!chw && !hwc)
                throw std::invalid_argument(std::string(operation) + ": expected CHW or HWC image with 3 channels");

            const size_t height = chw ? shape[1] : shape[0];
            const size_t width = chw ? shape[2] : shape[1];
            if (height == 0 || width == 0 ||
                height > static_cast<size_t>(std::numeric_limits<int>::max()) ||
                width > static_cast<size_t>(std::numeric_limits<int>::max()) ||
                height > static_cast<size_t>(std::numeric_limits<int>::max()) / width) {
                throw std::invalid_argument(std::string(operation) + ": image dimensions must be positive signed ints");
            }
            return {
                .chw = chw,
                .height = static_cast<int>(height),
                .width = static_cast<int>(width),
            };
        }

        [[nodiscard]] geosun::splat::core::Tensor prepare_guidance_map(
            const geosun::splat::core::Tensor& guidance,
            const ImageLayout& layout,
            const std::string_view operation) {
            if (!guidance.is_valid() || guidance.numel() == 0) {
                return {};
            }
            if (guidance.device() != geosun::splat::core::Device::CUDA ||
                guidance.dtype() != geosun::splat::core::DataType::Float32) {
                throw std::invalid_argument(std::string(operation) + ": guidance map must be CUDA Float32");
            }
            if (guidance.ndim() != 2 ||
                static_cast<int>(guidance.shape()[0]) != layout.height ||
                static_cast<int>(guidance.shape()[1]) != layout.width) {
                throw std::invalid_argument(std::string(operation) + ": guidance map shape must match image [H, W]");
            }
            return guidance.is_contiguous() ? guidance : guidance.contiguous();
        }
    } // namespace

    BilateralGrid::BilateralGrid(int num_images, int grid_W, int grid_H, int grid_L,
                                 int total_iterations, Config config,
                                 BilateralGridParameterization parameterization)
        : config_(config),
          current_lr_(config.warmup_steps > 0
                          ? config.lr * config.warmup_start_factor
                          : config.lr),
          initial_lr_(config.lr),
          total_iterations_(total_iterations),
          num_images_(num_images),
          grid_width_(grid_W),
          grid_height_(grid_H),
          grid_guidance_(grid_L),
          channels_(bilateral_grid_channel_count(parameterization)),
          parameterization_(parameterization) {

        (void)validated_grid_elements(
            num_images, grid_W, grid_H, grid_L, channels_, total_iterations, config);

        const size_t n = static_cast<size_t>(num_images);
        const size_t c = static_cast<size_t>(channels_);
        const size_t guidance = static_cast<size_t>(grid_L);
        const size_t height = static_cast<size_t>(grid_H);
        const size_t width = static_cast<size_t>(grid_W);
        grids_ = geosun::splat::core::Tensor::zeros({n, c, guidance, height, width}, geosun::splat::core::Device::CPU);
        exp_avg_ = geosun::splat::core::Tensor::zeros(grids_.shape(), geosun::splat::core::Device::CPU);
        exp_avg_sq_ = geosun::splat::core::Tensor::zeros(grids_.shape(), geosun::splat::core::Device::CPU);
        allocate_resident_slots();
        slice_grad_ = geosun::splat::core::Tensor::zeros(
            {c, guidance, height, width}, geosun::splat::core::Device::CUDA);

        const size_t spatial = guidance * height * width;
        const size_t temp_size = std::max(size_t(2048), (spatial + 255) / 256);
        tv_temp_buffer_ = geosun::splat::core::Tensor::empty({temp_size}, geosun::splat::core::Device::CUDA);
        tv_loss_scalar_ = geosun::splat::core::Tensor::zeros({1}, geosun::splat::core::Device::CUDA);

        last_step_.assign(n, 0);
        image_steps_.assign(n, 0);

        rebuild_identity_mean();
        // Every cell starts at the identity, so the dataset mean is the identity itself.
        set_projection_state(identity_mean_);

        LOG_DEBUG("BilateralGrid: {}x{}x{} for {} images, C={}, lr={:.2e}",
                  grid_W, grid_H, grid_L, num_images, channels_, config.lr);
    }

    geosun::splat::core::Tensor BilateralGrid::apply(const geosun::splat::core::Tensor& rgb, int image_idx,
                                           const geosun::splat::core::Tensor& guidance) {
        const ImageLayout layout = validate_image_tensor(rgb, "BilateralGrid::apply");
        const auto& shape = rgb.shape();
        auto output = layout.chw
                          ? geosun::splat::core::Tensor::empty({3, shape[1], shape[2]}, geosun::splat::core::Device::CUDA)
                          : geosun::splat::core::Tensor::empty({shape[0], shape[1], 3}, geosun::splat::core::Device::CUDA);
        apply_into(rgb.contiguous(), output, image_idx, guidance);
        return output;
    }

    void BilateralGrid::apply_to(const geosun::splat::core::Tensor& rgb, geosun::splat::core::Tensor& output,
                                 int image_idx, const geosun::splat::core::Tensor& guidance) {
        (void)validate_image_tensor(rgb, "BilateralGrid::apply_to");
        const auto rgb_cont = rgb.is_contiguous() ? rgb : rgb.contiguous();
        if (!output.is_valid() ||
            output.device() != geosun::splat::core::Device::CUDA ||
            output.dtype() != geosun::splat::core::DataType::Float32 ||
            output.shape() != rgb_cont.shape() ||
            !output.is_contiguous()) {
            output = geosun::splat::core::Tensor::empty(
                rgb_cont.shape(), geosun::splat::core::Device::CUDA, geosun::splat::core::DataType::Float32);
        }
        const cudaStream_t stream = geosun::splat::core::getCurrentCUDAStream();
        rgb_cont.sync_to_stream(stream);
        output.sync_to_stream(stream);
        apply_into(rgb_cont, output, image_idx, guidance);
        output.set_stream(stream);
    }

    void BilateralGrid::apply_in_place(geosun::splat::core::Tensor& rgb, int image_idx,
                                       const geosun::splat::core::Tensor& guidance) {
        LFS_ASSERT(rgb.is_contiguous());
        apply_into(rgb, rgb, image_idx, guidance);
    }

    void BilateralGrid::apply_into(const geosun::splat::core::Tensor& rgb, geosun::splat::core::Tensor& output, int image_idx,
                                   const geosun::splat::core::Tensor& guidance) {
        if (image_idx < 0 || image_idx >= num_images_) {
            throw std::out_of_range("BilateralGrid::apply: image_idx out of range");
        }

        const ImageLayout layout = validate_image_tensor(rgb, "BilateralGrid::apply");
        const auto guidance_map = prepare_guidance_map(guidance, layout, "BilateralGrid::apply");
        const float* guidance_ptr = guidance_map.is_valid() ? guidance_map.ptr<float>() : nullptr;
        const float* grid_ptr = device_slice(resident_grids_, resident_slot(image_idx));
        const float* offset_ptr = shared_offset_.ptr<float>();
        assert(static_cast<int>(grids_.shape()[1]) == channels_);

        const cudaStream_t stream = geosun::splat::core::getCurrentCUDAStream();
        if (layout.chw) {
            kernels::launch_bilateral_grid_slice_forward_exposure_chroma_chw(
                grid_ptr, rgb.ptr<float>(), output.ptr<float>(),
                grid_guidance_, grid_height_, grid_width_, layout.height, layout.width,
                offset_ptr, guidance_ptr, stream);
            return;
        }

        kernels::launch_bilateral_grid_slice_forward_exposure_chroma(
            grid_ptr, rgb.ptr<float>(), output.ptr<float>(),
            grid_guidance_, grid_height_, grid_width_, layout.height, layout.width,
            offset_ptr, guidance_ptr, stream);
    }

    geosun::splat::core::Tensor BilateralGrid::backward(const geosun::splat::core::Tensor& rgb,
                                              const geosun::splat::core::Tensor& grad_output,
                                              int image_idx,
                                              const geosun::splat::core::Tensor& guidance) {
        const ImageLayout layout = validate_image_tensor(rgb, "BilateralGrid::backward");
        const auto& shape = rgb.shape();
        auto grad_rgb = layout.chw
                            ? geosun::splat::core::Tensor::empty({3, shape[1], shape[2]}, geosun::splat::core::Device::CUDA)
                            : geosun::splat::core::Tensor::empty({shape[0], shape[1], 3}, geosun::splat::core::Device::CUDA);
        backward_into(rgb, grad_output.contiguous(), grad_rgb, image_idx, guidance, true);
        return grad_rgb;
    }

    void BilateralGrid::backward_in_place(const geosun::splat::core::Tensor& rgb, geosun::splat::core::Tensor& grad, int image_idx,
                                          const geosun::splat::core::Tensor& guidance) {
        LFS_ASSERT(grad.is_contiguous());
        backward_into(rgb, grad, grad, image_idx, guidance, true);
    }

    void BilateralGrid::backward_rgb_only_in_place(const geosun::splat::core::Tensor& rgb, geosun::splat::core::Tensor& grad, int image_idx,
                                                   const geosun::splat::core::Tensor& guidance) {
        LFS_ASSERT(grad.is_contiguous());
        backward_into(rgb, grad, grad, image_idx, guidance, false);
    }

    void BilateralGrid::backward_dual_in_place(const geosun::splat::core::Tensor& rgb,
                                               geosun::splat::core::Tensor& main_grad,
                                               geosun::splat::core::Tensor& aux_grad,
                                               int image_idx,
                                               const geosun::splat::core::Tensor& guidance,
                                               const bool add_aux_to_main) {
        LFS_ASSERT(main_grad.is_contiguous() && aux_grad.is_contiguous());
        if (image_idx < 0 || image_idx >= num_images_) {
            throw std::out_of_range("BilateralGrid::backward_dual: image_idx out of range");
        }

        const ImageLayout layout = validate_image_tensor(rgb, "BilateralGrid::backward_dual");
        const ImageLayout main_layout = validate_image_tensor(main_grad, "BilateralGrid::backward_dual");
        const ImageLayout aux_layout = validate_image_tensor(aux_grad, "BilateralGrid::backward_dual");
        if (rgb.shape() != main_grad.shape() || rgb.shape() != aux_grad.shape() ||
            layout.chw != main_layout.chw || layout.chw != aux_layout.chw) {
            throw std::invalid_argument("BilateralGrid::backward_dual: tensor shapes and layouts must match");
        }

        const auto guidance_map = prepare_guidance_map(guidance, layout, "BilateralGrid::backward_dual");
        const float* guidance_ptr = guidance_map.is_valid() ? guidance_map.ptr<float>() : nullptr;
        if (!layout.chw || guidance_ptr == nullptr) {
            backward_into(rgb, main_grad, main_grad, image_idx, guidance, true);
            backward_into(rgb, aux_grad, aux_grad, image_idx, guidance, false);
            if (add_aux_to_main) {
                main_grad.add_(aux_grad);
            }
            return;
        }

        const auto rgb_cont = rgb.is_contiguous() ? rgb : rgb.contiguous();
        const float* grid_ptr = device_slice(resident_grids_, resident_slot(image_idx));
        const float* offset_ptr = shared_offset_.ptr<float>();
        float* grad_grid_ptr = slice_grad_.ptr<float>();
        assert(static_cast<int>(grids_.shape()[1]) == channels_);

        const cudaStream_t stream = geosun::splat::core::getCurrentCUDAStream();
        if (!slice_grad_zeroed_) {
            LFS_CUDA_CHECK(cudaMemsetAsync(
                grad_grid_ptr, 0, slice_elements() * sizeof(float), stream));
        }
        slice_grad_zeroed_ = false;

        kernels::launch_bilateral_grid_slice_backward_exposure_chroma_chw_dual(
            grid_ptr, rgb_cont.ptr<float>(), main_grad.ptr<float>(),
            grad_grid_ptr, main_grad.ptr<float>(),
            aux_grad.ptr<float>(), add_aux_to_main,
            grid_guidance_, grid_height_, grid_width_, layout.height, layout.width,
            offset_ptr, guidance_ptr, stream);
    }

    bool BilateralGrid::can_fuse_pair(const BilateralGrid& first,
                                      const BilateralGrid& second,
                                      const geosun::splat::core::Tensor& rgb,
                                      const geosun::splat::core::Tensor& first_guidance,
                                      const geosun::splat::core::Tensor& second_guidance) {
        if (&first == &second)
            return false;
        if (first.grid_width_ != second.grid_width_ ||
            first.grid_height_ != second.grid_height_ ||
            first.grid_guidance_ != second.grid_guidance_ ||
            first.channels_ != second.channels_) {
            return false;
        }
        if (!rgb.is_valid() ||
            rgb.device() != geosun::splat::core::Device::CUDA ||
            rgb.dtype() != geosun::splat::core::DataType::Float32 ||
            rgb.ndim() != 3 || rgb.shape()[0] != 3) {
            return false;
        }
        if (!first_guidance.is_valid() || first_guidance.numel() == 0 ||
            !second_guidance.is_valid() || second_guidance.numel() == 0) {
            return false;
        }
        return true;
    }

    void BilateralGrid::apply_pair_to(BilateralGrid& first, int first_image_idx,
                                      const geosun::splat::core::Tensor& first_guidance,
                                      BilateralGrid& second, int second_image_idx,
                                      const geosun::splat::core::Tensor& second_guidance,
                                      const geosun::splat::core::Tensor& rgb,
                                      geosun::splat::core::Tensor& output,
                                      const geosun::splat::core::Tensor& glare_grid,
                                      int glare_cam_slot) {
        if (first_image_idx < 0 || first_image_idx >= first.num_images_)
            throw std::out_of_range("BilateralGrid::apply_pair_to: first_image_idx out of range");
        if (second_image_idx < 0 || second_image_idx >= second.num_images_)
            throw std::out_of_range("BilateralGrid::apply_pair_to: second_image_idx out of range");
        if (!can_fuse_pair(first, second, rgb, first_guidance, second_guidance))
            throw std::invalid_argument("BilateralGrid::apply_pair_to: incompatible grids, layout, or guidance");

        const ImageLayout layout = validate_image_tensor(rgb, "BilateralGrid::apply_pair_to");
        const auto rgb_cont = rgb.is_contiguous() ? rgb : rgb.contiguous();
        const auto guide1 = prepare_guidance_map(first_guidance, layout, "BilateralGrid::apply_pair_to");
        const auto guide2 = prepare_guidance_map(second_guidance, layout, "BilateralGrid::apply_pair_to");
        if (!output.is_valid() ||
            output.device() != geosun::splat::core::Device::CUDA ||
            output.dtype() != geosun::splat::core::DataType::Float32 ||
            output.shape() != rgb_cont.shape() ||
            !output.is_contiguous()) {
            output = geosun::splat::core::Tensor::empty(
                rgb_cont.shape(), geosun::splat::core::Device::CUDA, geosun::splat::core::DataType::Float32);
        }

        const cudaStream_t stream = geosun::splat::core::getCurrentCUDAStream();
        rgb_cont.sync_to_stream(stream);
        guide1.sync_to_stream(stream);
        guide2.sync_to_stream(stream);
        output.sync_to_stream(stream);

        const float* glare_ptr = nullptr;
        int glare_h = 0;
        int glare_w = 0;
        if (glare_grid.is_valid() && glare_grid.numel() > 0) {
            if (glare_grid.device() != geosun::splat::core::Device::CUDA ||
                glare_grid.dtype() != geosun::splat::core::DataType::Float32 ||
                !glare_grid.is_contiguous() ||
                glare_grid.ndim() != 4 || glare_grid.shape()[1] != 3 ||
                glare_cam_slot < 0 || static_cast<size_t>(glare_cam_slot) >= glare_grid.shape()[0]) {
                throw std::invalid_argument("BilateralGrid::apply_pair_to: invalid glare_grid or glare_cam_slot");
            }
            glare_grid.sync_to_stream(stream);
            glare_h = static_cast<int>(glare_grid.shape()[2]);
            glare_w = static_cast<int>(glare_grid.shape()[3]);
            glare_ptr = glare_grid.ptr<float>() +
                        static_cast<size_t>(glare_cam_slot) * 3u *
                            static_cast<size_t>(glare_h) * static_cast<size_t>(glare_w);
        }

        const float* grid1_ptr = first.device_slice(first.resident_grids_, first.resident_slot(first_image_idx));
        const float* grid2_ptr = second.device_slice(second.resident_grids_, second.resident_slot(second_image_idx));
        kernels::launch_bilateral_grid_slice_forward_exposure_chroma_chw_pair(
            grid1_ptr, first.shared_offset_.ptr<float>(), guide1.ptr<float>(),
            grid2_ptr, second.shared_offset_.ptr<float>(), guide2.ptr<float>(),
            rgb_cont.ptr<float>(), output.ptr<float>(),
            first.grid_guidance_, first.grid_height_, first.grid_width_,
            layout.height, layout.width, stream,
            glare_ptr, glare_h, glare_w);
        output.set_stream(stream);
    }

    void BilateralGrid::backward_pair_in_place(BilateralGrid& first, int first_image_idx,
                                               const geosun::splat::core::Tensor& first_guidance,
                                               BilateralGrid& second, int second_image_idx,
                                               const geosun::splat::core::Tensor& second_guidance,
                                               const geosun::splat::core::Tensor& rgb,
                                               geosun::splat::core::Tensor& main_grad,
                                               const geosun::splat::core::Tensor& aux_grad) {
        LFS_ASSERT(main_grad.is_contiguous());
        if (first_image_idx < 0 || first_image_idx >= first.num_images_)
            throw std::out_of_range("BilateralGrid::backward_pair_in_place: first_image_idx out of range");
        if (second_image_idx < 0 || second_image_idx >= second.num_images_)
            throw std::out_of_range("BilateralGrid::backward_pair_in_place: second_image_idx out of range");
        if (!can_fuse_pair(first, second, rgb, first_guidance, second_guidance))
            throw std::invalid_argument("BilateralGrid::backward_pair_in_place: incompatible grids, layout, or guidance");

        const ImageLayout layout = validate_image_tensor(rgb, "BilateralGrid::backward_pair_in_place");
        const ImageLayout main_layout = validate_image_tensor(main_grad, "BilateralGrid::backward_pair_in_place");
        if (rgb.shape() != main_grad.shape() || layout.chw != main_layout.chw)
            throw std::invalid_argument("BilateralGrid::backward_pair_in_place: rgb and main_grad shapes must match");

        const bool has_aux = aux_grad.is_valid() && aux_grad.numel() > 0;
        geosun::splat::core::Tensor aux_cont;
        if (has_aux) {
            const ImageLayout aux_layout = validate_image_tensor(aux_grad, "BilateralGrid::backward_pair_in_place");
            if (rgb.shape() != aux_grad.shape() || layout.chw != aux_layout.chw)
                throw std::invalid_argument("BilateralGrid::backward_pair_in_place: aux_grad shape must match");
            aux_cont = aux_grad.is_contiguous() ? aux_grad : aux_grad.contiguous();
        }

        const auto rgb_cont = rgb.is_contiguous() ? rgb : rgb.contiguous();
        const auto guide1 = prepare_guidance_map(first_guidance, layout, "BilateralGrid::backward_pair_in_place");
        const auto guide2 = prepare_guidance_map(second_guidance, layout, "BilateralGrid::backward_pair_in_place");

        const cudaStream_t stream = geosun::splat::core::getCurrentCUDAStream();
        rgb_cont.sync_to_stream(stream);
        guide1.sync_to_stream(stream);
        guide2.sync_to_stream(stream);
        main_grad.sync_to_stream(stream);
        if (has_aux)
            aux_cont.sync_to_stream(stream);

        const float* grid1_ptr = first.device_slice(first.resident_grids_, first.resident_slot(first_image_idx));
        const float* grid2_ptr = second.device_slice(second.resident_grids_, second.resident_slot(second_image_idx));
        float* grad_grid1_ptr = first.slice_grad_.ptr<float>();
        float* grad_grid2_ptr = second.slice_grad_.ptr<float>();

        if (!first.slice_grad_zeroed_) {
            LFS_CUDA_CHECK(cudaMemsetAsync(grad_grid1_ptr, 0, first.slice_elements() * sizeof(float), stream));
        }
        if (!second.slice_grad_zeroed_) {
            LFS_CUDA_CHECK(cudaMemsetAsync(grad_grid2_ptr, 0, second.slice_elements() * sizeof(float), stream));
        }
        first.slice_grad_zeroed_ = false;
        second.slice_grad_zeroed_ = false;

        kernels::launch_bilateral_grid_slice_backward_exposure_chroma_chw_pair(
            grid1_ptr, first.shared_offset_.ptr<float>(), guide1.ptr<float>(), grad_grid1_ptr,
            grid2_ptr, second.shared_offset_.ptr<float>(), guide2.ptr<float>(), grad_grid2_ptr,
            rgb_cont.ptr<float>(), main_grad.ptr<float>(), main_grad.ptr<float>(),
            has_aux ? aux_cont.ptr<float>() : nullptr,
            first.grid_guidance_, first.grid_height_, first.grid_width_,
            layout.height, layout.width, stream);
        main_grad.set_stream(stream);
    }

    void BilateralGrid::backward_into(const geosun::splat::core::Tensor& rgb,
                                      const geosun::splat::core::Tensor& grad_output,
                                      geosun::splat::core::Tensor& grad_rgb,
                                      int image_idx,
                                      const geosun::splat::core::Tensor& guidance,
                                      const bool accumulate_grid_grad) {
        if (image_idx < 0 || image_idx >= num_images_) {
            throw std::out_of_range("BilateralGrid::backward: image_idx out of range");
        }

        const ImageLayout layout = validate_image_tensor(rgb, "BilateralGrid::backward");
        const ImageLayout grad_layout = validate_image_tensor(grad_output, "BilateralGrid::backward");
        if (rgb.shape() != grad_output.shape() || layout.chw != grad_layout.chw)
            throw std::invalid_argument("BilateralGrid::backward: rgb and grad_output shapes must match");

        const auto guidance_map = prepare_guidance_map(guidance, layout, "BilateralGrid::backward");
        const float* guidance_ptr = guidance_map.is_valid() ? guidance_map.ptr<float>() : nullptr;
        const auto rgb_cont = rgb.contiguous();
        const float* grid_ptr = device_slice(resident_grids_, resident_slot(image_idx));
        const float* offset_ptr = shared_offset_.ptr<float>();
        float* grad_grid_ptr = slice_grad_.ptr<float>();
        assert(static_cast<int>(grids_.shape()[1]) == channels_);

        const cudaStream_t stream = geosun::splat::core::getCurrentCUDAStream();
        if (accumulate_grid_grad) {
            if (!slice_grad_zeroed_) {
                LFS_CUDA_CHECK(cudaMemsetAsync(
                    grad_grid_ptr, 0, slice_elements() * sizeof(float), stream));
            }
            slice_grad_zeroed_ = false;
        }

        if (layout.chw) {
            if (accumulate_grid_grad) {
                kernels::launch_bilateral_grid_slice_backward_exposure_chroma_chw(
                    grid_ptr, rgb_cont.ptr<float>(), grad_output.ptr<float>(),
                    grad_grid_ptr, grad_rgb.ptr<float>(),
                    grid_guidance_, grid_height_, grid_width_, layout.height, layout.width,
                    offset_ptr, guidance_ptr, stream);
            } else {
                kernels::launch_bilateral_grid_slice_backward_exposure_chroma_chw_rgb_only(
                    grid_ptr, rgb_cont.ptr<float>(), grad_output.ptr<float>(),
                    grad_rgb.ptr<float>(),
                    grid_guidance_, grid_height_, grid_width_, layout.height, layout.width,
                    offset_ptr, guidance_ptr, stream);
            }
            return;
        }

        if (accumulate_grid_grad) {
            kernels::launch_bilateral_grid_slice_backward_exposure_chroma(
                grid_ptr, rgb_cont.ptr<float>(), grad_output.ptr<float>(),
                grad_grid_ptr, grad_rgb.ptr<float>(),
                grid_guidance_, grid_height_, grid_width_, layout.height, layout.width,
                offset_ptr, guidance_ptr, stream);
        } else {
            kernels::launch_bilateral_grid_slice_backward_exposure_chroma_rgb_only(
                grid_ptr, rgb_cont.ptr<float>(), grad_output.ptr<float>(),
                grad_rgb.ptr<float>(),
                grid_guidance_, grid_height_, grid_width_, layout.height, layout.width,
                offset_ptr, guidance_ptr, stream);
        }
    }

    geosun::splat::core::Tensor BilateralGrid::tv_loss_gpu() {
        assert(static_cast<int>(grids_.shape()[1]) == channels_);
        auto total = geosun::splat::core::Tensor::zeros({1}, geosun::splat::core::Device::CUDA);
        for (int i = 0; i < num_images_; ++i) {
            total = total.add(tv_loss_gpu(i));
        }
        if (num_images_ > 0) {
            total = total * (1.0f / static_cast<float>(num_images_));
        }
        return total;
    }

    geosun::splat::core::Tensor BilateralGrid::tv_loss_gpu(int image_idx) {
        if (image_idx < 0 || image_idx >= num_images_) {
            throw std::out_of_range("BilateralGrid::tv_loss_gpu: image_idx out of range");
        }
        const cudaStream_t stream = geosun::splat::core::getCurrentCUDAStream();
        LFS_CUDA_CHECK(cudaMemsetAsync(
            tv_loss_scalar_.ptr<float>(), 0, sizeof(float), stream));
        if (config_.charbonnier_tv) {
            const float zero_prior_rel = config_.zero_prior_weight / kCharbonnierTvScale;
            kernels::launch_bilateral_grid_charbonnier_tv_forward(
                device_slice(resident_grids_, resident_slot(image_idx)), tv_loss_scalar_.ptr<float>(),
                tv_temp_buffer_.ptr<float>(),
                1, channels_, grid_guidance_, grid_height_, grid_width_,
                1, kCharbonnierTvScale, kCharbonnierTvEps, kCharbonnierTvZWeight, zero_prior_rel, stream);
        } else {
            kernels::launch_bilateral_grid_tv_forward(
                device_slice(resident_grids_, resident_slot(image_idx)), tv_loss_scalar_.ptr<float>(),
                tv_temp_buffer_.ptr<float>(),
                1, channels_, grid_guidance_, grid_height_, grid_width_,
                1, stream);
        }
        return tv_loss_scalar_;
    }

    void BilateralGrid::tv_backward(float tv_weight) {
        const cudaStream_t stream = geosun::splat::core::getCurrentCUDAStream();
        for (int i = 0; i < num_images_; ++i) {
            LFS_CUDA_CHECK(cudaMemsetAsync(
                slice_grad_.ptr<float>(), 0, slice_elements() * sizeof(float), stream));
            tv_backward(tv_weight, i);
        }
    }

    void BilateralGrid::tv_backward(float tv_weight, int image_idx) {
        if (image_idx < 0 || image_idx >= num_images_) {
            throw std::out_of_range("BilateralGrid::tv_backward: image_idx out of range");
        }
        const cudaStream_t stream = geosun::splat::core::getCurrentCUDAStream();
        slice_grad_zeroed_ = false;
        if (config_.charbonnier_tv) {
            const float zero_prior_rel = config_.zero_prior_weight / kCharbonnierTvScale;
            kernels::launch_bilateral_grid_charbonnier_tv_backward(
                device_slice(resident_grids_, resident_slot(image_idx)),
                tv_weight * kCharbonnierTvScale, slice_grad_.ptr<float>(),
                1, channels_, grid_guidance_, grid_height_, grid_width_,
                1, kCharbonnierTvEps, kCharbonnierTvZWeight, zero_prior_rel, stream);
        } else {
            kernels::launch_bilateral_grid_tv_backward(
                device_slice(resident_grids_, resident_slot(image_idx)), tv_weight, slice_grad_.ptr<float>(),
                1, channels_, grid_guidance_, grid_height_, grid_width_,
                1, stream);
        }
    }

    void BilateralGrid::optimizer_step() {
        for (int i = 0; i < num_images_; ++i) {
            optimizer_step(i);
        }
        flush_resident();
    }

    void BilateralGrid::optimizer_step(int image_idx, const bool zero_grad_after) {
        if (image_idx < 0 || image_idx >= num_images_) {
            throw std::out_of_range("BilateralGrid::optimizer_step: image_idx out of range");
        }
        const cudaStream_t stream = geosun::splat::core::getCurrentCUDAStream();
        const int slot = resident_slot(image_idx);
        slots_[static_cast<size_t>(slot)].dirty = true;
        float* const exp_avg_sq = device_slice(resident_exp_avg_sq_, slot);
        float* const exp_avg = device_slice(resident_exp_avg_, slot);
        float* const grad_ptr = slice_grad_.ptr<float>();
        float* const grad_zero_ptr = zero_grad_after ? grad_ptr : nullptr;
        if (config_.per_image_adam) {
            if (image_steps_.size() != static_cast<size_t>(num_images_)) {
                image_steps_.assign(static_cast<size_t>(num_images_), 0);
            }
            const int64_t t = ++image_steps_[static_cast<size_t>(image_idx)];
            const float bc1_rcp = static_cast<float>(1.0 / (1.0 - std::pow(config_.beta1, static_cast<double>(t))));
            const float bc2_sqrt_rcp = static_cast<float>(1.0 / std::sqrt(1.0 - std::pow(config_.beta2, static_cast<double>(t))));
            kernels::launch_bilateral_grid_adam_update(
                device_slice(resident_grids_, slot), exp_avg,
                exp_avg_sq, grad_ptr,
                static_cast<int>(slice_elements()),
                static_cast<float>(current_lr_),
                static_cast<float>(config_.beta1), static_cast<float>(config_.beta2),
                bc1_rcp, bc2_sqrt_rcp, static_cast<float>(config_.eps), stream, grad_zero_ptr);
            if (zero_grad_after) {
                slice_grad_zeroed_ = true;
            }
            last_step_[static_cast<size_t>(image_idx)] = step_;
            return;
        }
        const int64_t K = step_ - last_step_[static_cast<size_t>(image_idx)];
        if (K > 1) {
            const double skipped = static_cast<double>(K - 1);
            const float scale_avg = static_cast<float>(std::pow(config_.beta1, skipped));
            const float scale_avg_sq = static_cast<float>(std::pow(config_.beta2, skipped));
            kernels::launch_bilateral_grid_scale_moments(
                exp_avg, exp_avg_sq,
                static_cast<int>(slice_elements()), scale_avg, scale_avg_sq, stream);
        }
        float bc1_rcp, bc2_sqrt_rcp;
        compute_bias_corrections(bc1_rcp, bc2_sqrt_rcp);
        kernels::launch_bilateral_grid_adam_update(
            device_slice(resident_grids_, slot), exp_avg,
            exp_avg_sq, grad_ptr,
            static_cast<int>(slice_elements()),
            static_cast<float>(current_lr_),
            static_cast<float>(config_.beta1), static_cast<float>(config_.beta2),
            bc1_rcp, bc2_sqrt_rcp, static_cast<float>(config_.eps), stream, grad_zero_ptr);
        if (zero_grad_after) {
            slice_grad_zeroed_ = true;
        }
        last_step_[static_cast<size_t>(image_idx)] = step_;
    }

    void BilateralGrid::step_image(int image_idx, float tv_weight) {
        nvtxRangePush("bilateral_grid_tv_backward");
        tv_backward(tv_weight, image_idx);
        nvtxRangePop();

        const bool skip_projection = config_.charbonnier_tv;
        const geosun::splat::core::Tensor mean_old = skip_projection ? geosun::splat::core::Tensor{} : channel_mean_of_image(image_idx);

        nvtxRangePush("bilateral_grid_adam");
        optimizer_step(image_idx, /*zero_grad_after=*/true);
        nvtxRangePop();

        if (!skip_projection) {
            nvtxRangePush("bilateral_grid_project_mean");
            project_image_with_old_mean(image_idx, mean_old);
            nvtxRangePop();
        }

        scheduler_step();
    }

    void BilateralGrid::zero_grad() {
        if (!slice_grad_zeroed_) {
            LFS_CUDA_CHECK(cudaMemsetAsync(slice_grad_.ptr<float>(), 0,
                                           slice_grad_.numel() * sizeof(float),
                                           geosun::splat::core::getCurrentCUDAStream()));
            slice_grad_zeroed_ = true;
        }
    }

    void BilateralGrid::scheduler_step() {
        ++step_;

        if (config_.warmup_steps > 0 && step_ <= config_.warmup_steps) {
            const double progress = static_cast<double>(step_) / config_.warmup_steps;
            const double scale = config_.warmup_start_factor + (1.0 - config_.warmup_start_factor) * progress;
            current_lr_ = initial_lr_ * scale;
        } else {
            const int decay_steps = std::max(1, total_iterations_ - config_.warmup_steps);
            const double gamma = std::pow(config_.final_lr_factor,
                                          1.0 / decay_steps);
            current_lr_ = initial_lr_ * std::pow(gamma, std::max<int64_t>(0, step_ - config_.warmup_steps));
        }
    }

    void BilateralGrid::rebuild_identity_mean() {
        std::vector<float> identity(static_cast<size_t>(channels_), 0.0f);
        identity_mean_ = geosun::splat::core::Tensor::from_vector(
            identity,
            {static_cast<size_t>(channels_)},
            geosun::splat::core::Device::CUDA);
    }

    void BilateralGrid::rebuild_projection_state() {
        flush_resident();
        const int dataset_axes[] = {0, 2, 3, 4};
        set_projection_state(grids_.mean(std::span<const int>(dataset_axes), false).cuda());
    }

    void BilateralGrid::set_projection_state(const geosun::splat::core::Tensor& mean) {
        const float spatial = static_cast<float>(grid_guidance_ * grid_height_ * grid_width_);
        // Sum over every image's cells: N * L * H * W, not the per-image spatial count.
        const float n_spatial = spatial * static_cast<float>(num_images_);
        channel_sum_ = mean * n_spatial;
        shared_offset_ = identity_mean_.sub(mean);
    }

    size_t BilateralGrid::slice_elements() const {
        return static_cast<size_t>(channels_) *
               static_cast<size_t>(grid_guidance_) *
               static_cast<size_t>(grid_height_) *
               static_cast<size_t>(grid_width_);
    }

    void BilateralGrid::allocate_resident_slots() {
        const size_t per_image_bytes = 3u * slice_elements() * sizeof(float);
        size_t resident_budget = kMinResidentBytes;
        size_t free_bytes = 0, total_bytes = 0;
        if (cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess) {
            resident_budget = std::clamp(free_bytes / size_t{16}, kMinResidentBytes, kMaxResidentBytes);
        }
        const size_t budget_slots =
            std::max<size_t>(2u, resident_budget / std::max<size_t>(per_image_bytes, 1u));
        resident_slot_count_ =
            static_cast<int>(std::min<size_t>(static_cast<size_t>(num_images_), budget_slots));
        const geosun::splat::core::TensorShape shape{
            static_cast<size_t>(resident_slot_count_), static_cast<size_t>(channels_),
            static_cast<size_t>(grid_guidance_), static_cast<size_t>(grid_height_),
            static_cast<size_t>(grid_width_)};
        resident_grids_ = geosun::splat::core::Tensor::empty(shape, geosun::splat::core::Device::CUDA);
        resident_exp_avg_ = geosun::splat::core::Tensor::empty(shape, geosun::splat::core::Device::CUDA);
        resident_exp_avg_sq_ = geosun::splat::core::Tensor::empty(shape, geosun::splat::core::Device::CUDA);
        slots_.assign(static_cast<size_t>(resident_slot_count_), ResidentSlot{});
        image_to_slot_.assign(static_cast<size_t>(num_images_), -1);
        next_free_slot_ = 0;
        slot_clock_ = 0;
    }

    float* BilateralGrid::device_slice(geosun::splat::core::Tensor& resident, const int slot) const {
        return resident.ptr<float>() + static_cast<size_t>(slot) * slice_elements();
    }

    int BilateralGrid::resident_slot(const int image_idx) {
        assert(image_idx >= 0 && image_idx < num_images_);
        const int existing = image_to_slot_[static_cast<size_t>(image_idx)];
        if (existing >= 0) {
            slots_[static_cast<size_t>(existing)].last_use = ++slot_clock_;
            return existing;
        }
        size_t victim = 0;
        if (next_free_slot_ < resident_slot_count_) {
            victim = static_cast<size_t>(next_free_slot_++);
        } else {
            for (size_t s = 1; s < slots_.size(); ++s) {
                if (slots_[s].last_use < slots_[victim].last_use) {
                    victim = s;
                }
            }
            if (slots_[victim].image >= 0) {
                image_to_slot_[static_cast<size_t>(slots_[victim].image)] = -1;
            }
            write_back(static_cast<int>(victim));
        }

        const cudaStream_t stream = geosun::splat::core::getCurrentCUDAStream();
        if (copy_stream_ && *copy_stream_ != stream) {
            LFS_CUDA_CHECK(cudaStreamSynchronize(*copy_stream_));
        }
        copy_stream_ = stream;
        const size_t elements = slice_elements();
        const size_t host_offset = static_cast<size_t>(image_idx) * elements;
        const std::array<std::pair<geosun::splat::core::Tensor*, geosun::splat::core::Tensor*>, 3> tensors{{
            {&grids_, &resident_grids_},
            {&exp_avg_, &resident_exp_avg_},
            {&exp_avg_sq_, &resident_exp_avg_sq_},
        }};
        for (const auto& [host, device] : tensors) {
            LFS_CUDA_CHECK(cudaMemcpyAsync(device_slice(*device, static_cast<int>(victim)),
                                           host->ptr<float>() + host_offset, elements * sizeof(float),
                                           cudaMemcpyHostToDevice, stream));
        }
        slots_[victim] = {.image = image_idx, .dirty = false, .last_use = ++slot_clock_};
        image_to_slot_[static_cast<size_t>(image_idx)] = static_cast<int>(victim);
        return static_cast<int>(victim);
    }

    void BilateralGrid::write_back(const int slot) const {
        auto& state = slots_[static_cast<size_t>(slot)];
        if (state.image < 0 || !state.dirty) {
            return;
        }
        const cudaStream_t stream = geosun::splat::core::getCurrentCUDAStream();
        if (copy_stream_ && *copy_stream_ != stream) {
            LFS_CUDA_CHECK(cudaStreamSynchronize(*copy_stream_));
        }
        copy_stream_ = stream;
        auto& self = const_cast<BilateralGrid&>(*this);
        const size_t elements = slice_elements();
        const size_t host_offset = static_cast<size_t>(state.image) * elements;
        const std::array<std::pair<geosun::splat::core::Tensor*, geosun::splat::core::Tensor*>, 3> tensors{{
            {&self.grids_, &self.resident_grids_},
            {&self.exp_avg_, &self.resident_exp_avg_},
            {&self.exp_avg_sq_, &self.resident_exp_avg_sq_},
        }};
        for (const auto& [host, device] : tensors) {
            LFS_CUDA_CHECK(cudaMemcpyAsync(host->ptr<float>() + host_offset,
                                           device_slice(*device, slot), elements * sizeof(float),
                                           cudaMemcpyDeviceToHost, stream));
        }
        state.dirty = false;
    }

    void BilateralGrid::flush_resident() const {
        for (int s = 0; s < static_cast<int>(slots_.size()); ++s) {
            write_back(s);
        }
        if (copy_stream_) {
            LFS_CUDA_CHECK(cudaStreamSynchronize(*copy_stream_));
        }
    }

    void BilateralGrid::drop_resident() {
        flush_resident();
        std::fill(slots_.begin(), slots_.end(), ResidentSlot{});
        std::fill(image_to_slot_.begin(), image_to_slot_.end(), -1);
        next_free_slot_ = 0;
    }

    geosun::splat::core::Tensor& BilateralGrid::grids() {
        drop_resident();
        return grids_;
    }

    const geosun::splat::core::Tensor& BilateralGrid::grids() const {
        flush_resident();
        return grids_;
    }

    geosun::splat::core::Tensor BilateralGrid::channel_mean_of_image(int image_idx) {
        const auto slot = static_cast<size_t>(resident_slot(image_idx));
        return resident_grids_.slice(0, slot, slot + 1).squeeze(0).flatten(1).mean(1);
    }

    void BilateralGrid::project_image(int image_idx) {
        if (image_idx < 0 || image_idx >= num_images_) {
            throw std::out_of_range("BilateralGrid::project_image: image_idx out of range");
        }
        const auto mean_old = channel_mean_of_image(image_idx);
        project_image_with_old_mean(image_idx, mean_old);
    }

    void BilateralGrid::anchor_mid_depth_gauge(int image_idx) {
        if (image_idx < 0 || image_idx >= num_images_) {
            throw std::out_of_range("BilateralGrid::anchor_mid_depth_gauge: image_idx out of range");
        }
        const int slot = resident_slot(image_idx);
        const int z_lo = grid_guidance_ / 4;
        const int z_hi = std::max(z_lo + 1, grid_guidance_ / 2);
        slots_[static_cast<size_t>(slot)].dirty = true;
        kernels::launch_bilateral_grid_anchor_band_mean(
            device_slice(resident_grids_, slot),
            identity_mean_.ptr<float>(),
            channels_, grid_guidance_, grid_height_, grid_width_, z_lo, z_hi,
            geosun::splat::core::getCurrentCUDAStream());
    }

    void BilateralGrid::project_image_with_old_mean(int image_idx, const geosun::splat::core::Tensor& mean_old) {
        if (image_idx < 0 || image_idx >= num_images_) {
            throw std::out_of_range("BilateralGrid::project_image: image_idx out of range");
        }
        const cudaStream_t stream = geosun::splat::core::getCurrentCUDAStream();
        const auto mean_curr = channel_mean_of_image(image_idx);
        const int slot = resident_slot(image_idx);
        slots_[static_cast<size_t>(slot)].dirty = true;
        kernels::launch_bilateral_grid_project_mean(
            device_slice(resident_grids_, slot), mean_curr.ptr<float>(), identity_mean_.ptr<float>(),
            1, channels_, grid_guidance_, grid_height_, grid_width_, 1, stream);
        const float spatial = static_cast<float>(grid_guidance_ * grid_height_ * grid_width_);
        const float inv_n_spatial = 1.0f / (static_cast<float>(num_images_) * spatial);
        kernels::launch_bilateral_grid_update_shared_offset(
            channel_sum_.ptr<float>(), shared_offset_.ptr<float>(),
            identity_mean_.ptr<float>(), mean_old.ptr<float>(), identity_mean_.ptr<float>(),
            channels_, spatial, inv_n_spatial, stream);
    }

    void BilateralGrid::project_mean(bool per_image) {
        assert(grids_.is_valid());
        assert(grids_.ndim() == 5);
        assert(static_cast<int>(grids_.shape()[0]) == num_images_);
        assert(static_cast<int>(grids_.shape()[1]) == channels_);
        assert(identity_mean_.is_valid());

        if (per_image) {
            for (int i = 0; i < num_images_; ++i) {
                project_image(i);
            }
            flush_resident();
            return;
        }
        rebuild_projection_state();
    }

    float BilateralGrid::max_abs_channel_mean_deviation() const {
        flush_resident();
        const int dataset_axes[] = {0, 2, 3, 4};
        auto mean_cpu = grids_.mean(std::span<const int>(dataset_axes), false).cpu();
        auto off_cpu = shared_offset_.cpu();
        auto id_cpu = identity_mean_.cpu();
        const float* mean = mean_cpu.ptr<float>();
        const float* off = off_cpu.ptr<float>();
        const float* id = id_cpu.ptr<float>();
        float max_dev = 0.0f;
        for (int c = 0; c < channels_; ++c) {
            max_dev = std::max(max_dev, std::abs((mean[c] + off[c]) - id[c]));
        }
        return max_dev;
    }

    void BilateralGrid::log_eval_diagnostics(const char* label) const {
        const char* tag = (label && *label) ? label : "BilateralGrid";
        LOG_INFO("{} drift: max_abs_channel_mean_deviation={:.6e} parameterization={}",
                 tag,
                 max_abs_channel_mean_deviation(),
                 bilateral_grid_parameterization_name(parameterization_));
        if (!grids_.is_valid() || grids_.ndim() != 5 || grids_.shape()[1] < 1) {
            return;
        }
        flush_resident();
        const float offset0 =
            (shared_offset_.is_valid() && shared_offset_.numel() >= 1)
                ? shared_offset_.cpu().ptr<float>()[0]
                : 0.0f;
        const auto ch0_cpu = grids_.slice(1, 0, 1).cpu().contiguous();
        const float* ptr = ch0_cpu.ptr<float>();
        const size_t total = ch0_cpu.numel();
        std::vector<float> vals;
        vals.reserve(total);
        for (size_t i = 0; i < total; ++i) {
            const float v = ptr[i] + offset0;
            if (std::isfinite(v))
                vals.push_back(v);
        }
        if (vals.empty())
            return;
        std::sort(vals.begin(), vals.end());
        const size_t n = vals.size();
        const auto pct = [&](const double p) -> float {
            return vals[static_cast<size_t>(p * static_cast<double>(n - 1))];
        };
        LOG_INFO("{} ch0 EV (n={}): min={:.3f} p05={:.3f} p50={:.3f} p95={:.3f} max={:.3f}",
                 tag, n, vals.front(), pct(0.05), vals[(n - 1) / 2], pct(0.95), vals.back());
    }

    void BilateralGrid::serialize(std::ostream& os) const {
        os.write(reinterpret_cast<const char*>(&CHECKPOINT_MAGIC), sizeof(CHECKPOINT_MAGIC));
        os.write(reinterpret_cast<const char*>(&CHECKPOINT_VERSION), sizeof(CHECKPOINT_VERSION));

        os.write(reinterpret_cast<const char*>(&num_images_), sizeof(num_images_));
        os.write(reinterpret_cast<const char*>(&grid_width_), sizeof(grid_width_));
        os.write(reinterpret_cast<const char*>(&grid_height_), sizeof(grid_height_));
        os.write(reinterpret_cast<const char*>(&grid_guidance_), sizeof(grid_guidance_));

        serialize_config(os, config_, parameterization_);
        os.write(reinterpret_cast<const char*>(&step_), sizeof(step_));
        os.write(reinterpret_cast<const char*>(&current_lr_), sizeof(current_lr_));
        os.write(reinterpret_cast<const char*>(&initial_lr_), sizeof(initial_lr_));
        os.write(reinterpret_cast<const char*>(&total_iterations_), sizeof(total_iterations_));

        flush_resident();
        os << grids_ << exp_avg_ << exp_avg_sq_;
        assert(last_step_.size() == static_cast<size_t>(num_images_));
        const size_t last_step_bytes = last_step_.size() * sizeof(int64_t);
        os.write(reinterpret_cast<const char*>(last_step_.data()),
                 static_cast<std::streamsize>(last_step_bytes));
        assert(image_steps_.size() == static_cast<size_t>(num_images_));
        const size_t image_steps_bytes = image_steps_.size() * sizeof(int64_t);
        os.write(reinterpret_cast<const char*>(image_steps_.data()),
                 static_cast<std::streamsize>(image_steps_bytes));
    }

    void BilateralGrid::deserialize(std::istream& is) {
        uint32_t magic = 0, version = 0;
        geosun::splat::core::serialization_detail::read_exact(is, &magic, sizeof(magic), "bilateral-grid magic");
        geosun::splat::core::serialization_detail::read_exact(is, &version, sizeof(version), "bilateral-grid version");

        if (magic != CHECKPOINT_MAGIC) {
            throw std::runtime_error("Invalid BilateralGrid checkpoint");
        }
        if (version < CHECKPOINT_MIN_VERSION || version > CHECKPOINT_VERSION) {
            config_serialization_detail::throw_unsupported_component_version(
                "BilateralGrid", version, CHECKPOINT_MIN_VERSION, CHECKPOINT_VERSION);
        }

        int num_images = 0;
        int grid_width = 0;
        int grid_height = 0;
        int grid_guidance = 0;
        Config config{};
        BilateralGridParameterization parameterization = BilateralGridParameterization::ExposureChroma;
        int64_t step = 0;
        double current_lr = 0.0;
        double initial_lr = 0.0;
        int total_iterations = 0;
        geosun::splat::core::serialization_detail::read_exact(is, &num_images, sizeof(num_images), "bilateral-grid image count");
        geosun::splat::core::serialization_detail::read_exact(is, &grid_width, sizeof(grid_width), "bilateral-grid width");
        geosun::splat::core::serialization_detail::read_exact(is, &grid_height, sizeof(grid_height), "bilateral-grid height");
        geosun::splat::core::serialization_detail::read_exact(is, &grid_guidance, sizeof(grid_guidance), "bilateral-grid guidance size");
        if (version == CHECKPOINT_MIN_VERSION) {
            throw std::runtime_error("Legacy v1 Affine BilateralGrid checkpoints are no longer supported");
        }
        const auto parsed = deserialize_config(is);
        config = parsed.config;
        parameterization = parsed.parameterization;
        geosun::splat::core::serialization_detail::read_exact(is, &step, sizeof(step), "bilateral-grid step");
        geosun::splat::core::serialization_detail::read_exact(is, &current_lr, sizeof(current_lr), "bilateral-grid learning rate");
        geosun::splat::core::serialization_detail::read_exact(is, &initial_lr, sizeof(initial_lr), "bilateral-grid initial learning rate");
        geosun::splat::core::serialization_detail::read_exact(
            is, &total_iterations, sizeof(total_iterations), "bilateral-grid iteration count");

        if (num_images <= 0 || grid_width <= 0 || grid_height <= 0 || grid_guidance <= 0 ||
            num_images > 10'000'000 || grid_width > 4096 || grid_height > 4096 || grid_guidance > 4096 ||
            step < 0 || total_iterations <= 0 ||
            !std::isfinite(current_lr) || current_lr < 0.0 ||
            !std::isfinite(initial_lr) || initial_lr < 0.0 ||
            !std::isfinite(config.lr) || config.lr < 0.0 ||
            !std::isfinite(config.beta1) || config.beta1 < 0.0 || config.beta1 >= 1.0 ||
            !std::isfinite(config.beta2) || config.beta2 < 0.0 || config.beta2 >= 1.0 ||
            !std::isfinite(config.eps) || config.eps <= 0.0 || config.warmup_steps < 0 ||
            !std::isfinite(config.warmup_start_factor) || config.warmup_start_factor < 0.0 ||
            !std::isfinite(config.final_lr_factor) || config.final_lr_factor <= 0.0 ||
            !std::isfinite(config.zero_prior_weight) || config.zero_prior_weight < 0.0f) {
            throw std::runtime_error("Invalid BilateralGrid checkpoint state");
        }

        const int channels = bilateral_grid_channel_count(parameterization);
        uint64_t grid_elements = static_cast<uint64_t>(num_images);
        for (const auto factor : {static_cast<size_t>(channels),
                                  static_cast<size_t>(grid_guidance),
                                  static_cast<size_t>(grid_height),
                                  static_cast<size_t>(grid_width)}) {
            if (grid_elements > std::numeric_limits<uint64_t>::max() / factor)
                throw std::runtime_error("Invalid BilateralGrid checkpoint: grid size overflows");
            grid_elements *= factor;
        }
        if (grid_elements > geosun::splat::core::MAX_SERIALIZED_TENSOR_BYTES / sizeof(float) ||
            grid_elements > static_cast<uint64_t>(std::numeric_limits<int>::max())) {
            throw std::runtime_error("Invalid BilateralGrid checkpoint: grid exceeds CUDA kernel index budget");
        }

        geosun::splat::core::Tensor grids, exp_avg, exp_avg_sq;
        is >> grids >> exp_avg >> exp_avg_sq;

        std::vector<int64_t> last_step(static_cast<size_t>(num_images), 0);
        if (version >= 3) {
            geosun::splat::core::serialization_detail::read_exact(
                is, last_step.data(), last_step.size() * sizeof(int64_t),
                "bilateral-grid last_step");
            for (const int64_t last : last_step) {
                if (last < 0) {
                    throw std::runtime_error("Invalid BilateralGrid checkpoint last_step");
                }
            }
        }
        std::vector<int64_t> image_steps(static_cast<size_t>(num_images), 0);
        if (version >= 4) {
            geosun::splat::core::serialization_detail::read_exact(
                is, image_steps.data(), image_steps.size() * sizeof(int64_t),
                "bilateral-grid image_steps");
            for (const int64_t img_step : image_steps) {
                if (img_step < 0) {
                    throw std::runtime_error("Invalid BilateralGrid checkpoint image_steps");
                }
            }
        }
        const geosun::splat::core::TensorShape expected_shape{
            static_cast<size_t>(num_images), static_cast<size_t>(channels),
            static_cast<size_t>(grid_guidance), static_cast<size_t>(grid_height), static_cast<size_t>(grid_width)};
        if (grids.dtype() != geosun::splat::core::DataType::Float32 || grids.shape() != expected_shape ||
            exp_avg.dtype() != geosun::splat::core::DataType::Float32 || exp_avg.shape() != expected_shape ||
            exp_avg_sq.dtype() != geosun::splat::core::DataType::Float32 || exp_avg_sq.shape() != expected_shape) {
            throw std::runtime_error("Invalid BilateralGrid checkpoint tensor schema");
        }

        grids = grids.cpu();
        exp_avg = exp_avg.cpu();
        exp_avg_sq = exp_avg_sq.cpu();

        const size_t spatial = static_cast<size_t>(grid_guidance) * static_cast<size_t>(grid_height) *
                               static_cast<size_t>(grid_width);
        const size_t temp_size = std::max(size_t(2048), (spatial + 255) / 256);
        auto tv_temp_buffer = geosun::splat::core::Tensor::empty({temp_size}, geosun::splat::core::Device::CUDA);
        auto tv_loss_scalar = geosun::splat::core::Tensor::zeros({1}, geosun::splat::core::Device::CUDA);
        auto slice_grad = geosun::splat::core::Tensor::zeros(
            {static_cast<size_t>(channels), static_cast<size_t>(grid_guidance),
             static_cast<size_t>(grid_height), static_cast<size_t>(grid_width)},
            geosun::splat::core::Device::CUDA);

        num_images_ = num_images;
        grid_width_ = grid_width;
        grid_height_ = grid_height;
        grid_guidance_ = grid_guidance;
        channels_ = channels;
        parameterization_ = parameterization;
        config_ = config;
        step_ = step;
        current_lr_ = current_lr;
        initial_lr_ = initial_lr;
        total_iterations_ = total_iterations;
        grids_ = std::move(grids);
        exp_avg_ = std::move(exp_avg);
        exp_avg_sq_ = std::move(exp_avg_sq);
        slice_grad_ = std::move(slice_grad);
        slice_grad_zeroed_ = false;
        tv_temp_buffer_ = std::move(tv_temp_buffer);
        tv_loss_scalar_ = std::move(tv_loss_scalar);
        last_step_ = std::move(last_step);
        image_steps_ = std::move(image_steps);
        allocate_resident_slots();
        rebuild_identity_mean();
        if (config_.charbonnier_tv) {
            set_projection_state(identity_mean_);
        } else {
            rebuild_projection_state();
        }
    }

    void BilateralGrid::adopt_checkpoint_state(BilateralGrid& loaded) {
        if (parameterization_ != loaded.parameterization_) {
            throw std::runtime_error(
                std::string("BilateralGrid parameterization mismatch: checkpoint is ") +
                bilateral_grid_parameterization_name(loaded.parameterization_) +
                ", current is " +
                bilateral_grid_parameterization_name(parameterization_));
        }
        std::swap(grids_, loaded.grids_);
        std::swap(exp_avg_, loaded.exp_avg_);
        std::swap(exp_avg_sq_, loaded.exp_avg_sq_);
        std::swap(resident_grids_, loaded.resident_grids_);
        std::swap(resident_exp_avg_, loaded.resident_exp_avg_);
        std::swap(resident_exp_avg_sq_, loaded.resident_exp_avg_sq_);
        std::swap(resident_slot_count_, loaded.resident_slot_count_);
        std::swap(slots_, loaded.slots_);
        std::swap(image_to_slot_, loaded.image_to_slot_);
        std::swap(next_free_slot_, loaded.next_free_slot_);
        std::swap(slot_clock_, loaded.slot_clock_);
        std::swap(copy_stream_, loaded.copy_stream_);
        std::swap(slice_grad_, loaded.slice_grad_);
        std::swap(slice_grad_zeroed_, loaded.slice_grad_zeroed_);
        std::swap(tv_temp_buffer_, loaded.tv_temp_buffer_);
        std::swap(tv_loss_scalar_, loaded.tv_loss_scalar_);
        std::swap(identity_mean_, loaded.identity_mean_);
        std::swap(shared_offset_, loaded.shared_offset_);
        std::swap(channel_sum_, loaded.channel_sum_);
        std::swap(config_, loaded.config_);
        std::swap(step_, loaded.step_);
        std::swap(last_step_, loaded.last_step_);
        std::swap(image_steps_, loaded.image_steps_);
        std::swap(current_lr_, loaded.current_lr_);
        std::swap(initial_lr_, loaded.initial_lr_);
        std::swap(total_iterations_, loaded.total_iterations_);
        std::swap(num_images_, loaded.num_images_);
        std::swap(grid_width_, loaded.grid_width_);
        std::swap(grid_height_, loaded.grid_height_);
        std::swap(grid_guidance_, loaded.grid_guidance_);
        std::swap(channels_, loaded.channels_);
        std::swap(parameterization_, loaded.parameterization_);
    }

} // namespace geosun::splat::training
