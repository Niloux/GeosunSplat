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
#include "training/joint_adam_codec.hpp"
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
        // v8: schema v5 (68 B config without removed tv_weight) + 8-bit zero-reserved joint Adam moments.
        constexpr uint32_t CHECKPOINT_VERSION = 8;
        constexpr uint32_t CONFIG_SCHEMA_VERSION = 5;
        constexpr uint32_t CONFIG_SCHEMA_BYTES = 68;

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

            write_little_endian(os, CONFIG_SCHEMA_VERSION, "bilateral-grid config schema");
            write_little_endian(os, CONFIG_SCHEMA_BYTES, "bilateral-grid config size");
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
            write_little_endian(os, static_cast<int32_t>(config.per_image_adam ? 1 : 0),
                                "bilateral-grid config per_image_adam");
            const int32_t mode_flags =
                (config.charbonnier_tv ? 1 : 0) |
                (config.linear_light ? 2 : 0) |
                (config.zero_dc_per_image ? 4 : 0);
            write_little_endian(os, mode_flags,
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
            if (schema_version != CONFIG_SCHEMA_VERSION) {
                config_serialization_detail::throw_config_data_loss(
                    "bilateral-grid config schema", "unsupported schema version");
            }
            if (payload_bytes != CONFIG_SCHEMA_BYTES) {
                config_serialization_detail::throw_config_data_loss(
                    "bilateral-grid config size", "unexpected payload size");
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
            const int32_t parameterization =
                read_little_endian<int32_t>(is, "bilateral-grid config parameterization");
            if (!is_known_parameterization(parameterization)) {
                config_serialization_detail::throw_config_data_loss(
                    "bilateral-grid config parameterization", "unknown parameterization");
            }
            parsed.parameterization = static_cast<BilateralGridParameterization>(parameterization);
            const int32_t per_image_adam =
                read_little_endian<int32_t>(is, "bilateral-grid config per_image_adam");
            const int32_t mode_flags =
                read_little_endian<int32_t>(is, "bilateral-grid config charbonnier_tv");
            const float zero_prior_weight =
                read_little_endian<float>(is, "bilateral-grid config zero_prior_weight");
            parsed.config.per_image_adam = (per_image_adam != 0);
            parsed.config.charbonnier_tv = ((mode_flags & 1) != 0);
            parsed.config.linear_light = ((mode_flags & 2) != 0);
            parsed.config.zero_dc_per_image = ((mode_flags & 4) != 0);
            parsed.config.zero_prior_weight = zero_prior_weight;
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
        [[nodiscard]] float* ensure_obs_weight_buffer(
            geosun::splat::core::Tensor* obs_weight_out,
            const int height,
            const int width,
            const cudaStream_t stream) {
            if (!obs_weight_out)
                return nullptr;
            const geosun::splat::core::TensorShape expected{
                static_cast<size_t>(height), static_cast<size_t>(width)};
            if (!obs_weight_out->is_valid() ||
                obs_weight_out->device() != geosun::splat::core::Device::CUDA ||
                obs_weight_out->dtype() != geosun::splat::core::DataType::Float32 ||
                obs_weight_out->shape() != expected ||
                !obs_weight_out->is_contiguous()) {
                *obs_weight_out = geosun::splat::core::Tensor::empty(
                    expected, geosun::splat::core::Device::CUDA, geosun::splat::core::DataType::Float32);
            }
            obs_weight_out->sync_to_stream(stream);
            obs_weight_out->set_stream(stream);
            return obs_weight_out->ptr<float>();
        }

        [[nodiscard]] geosun::splat::core::Tensor prepare_alpha_map(
            const geosun::splat::core::Tensor& alpha_hw,
            const ImageLayout& layout,
            const std::string_view operation) {
            if (!alpha_hw.is_valid() || alpha_hw.numel() == 0) {
                return {};
            }
            geosun::splat::core::Tensor a2d =
                (alpha_hw.ndim() == 3 && alpha_hw.shape()[0] == 1) ? alpha_hw.squeeze(0) : alpha_hw;
            if (a2d.device() != geosun::splat::core::Device::CUDA ||
                a2d.dtype() != geosun::splat::core::DataType::Float32 ||
                a2d.ndim() != 2 ||
                static_cast<int>(a2d.shape()[0]) != layout.height ||
                static_cast<int>(a2d.shape()[1]) != layout.width) {
                throw std::invalid_argument(std::string(operation) + ": alpha_hw must be CUDA Float32 [H, W]");
            }
            return a2d.is_contiguous() ? a2d : a2d.contiguous();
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
        packed_moments_ = geosun::splat::core::Tensor::zeros(
            {n, slice_packed_bytes()}, geosun::splat::core::Device::CPU, geosun::splat::core::DataType::UInt8);
        moment_bounds_ = geosun::splat::core::Tensor::zeros(
            {n, slice_bounds_blocks(), size_t{4}}, geosun::splat::core::Device::CPU, geosun::splat::core::DataType::Float32);
        allocate_resident_slots(/*zero_init_all=*/true);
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

    std::unique_ptr<BilateralGrid> BilateralGrid::create_frozen(
        geosun::splat::core::Tensor grids_cpu_f32,
        const BilateralGridParameterization parameterization,
        const geosun::splat::core::Tensor& frame_gates_cpu,
        const bool linear_light) {
        if (!grids_cpu_f32.is_valid() ||
            grids_cpu_f32.device() != geosun::splat::core::Device::CPU ||
            grids_cpu_f32.dtype() != geosun::splat::core::DataType::Float32 ||
            grids_cpu_f32.ndim() != 5) {
            throw std::invalid_argument(
                "BilateralGrid::create_frozen: grids_cpu_f32 must be a valid 5D CPU Float32 tensor [N, C, L, H, W]");
        }
        const int expected_channels = bilateral_grid_channel_count(parameterization);
        const auto& shape = grids_cpu_f32.shape();
        if (shape[0] == 0 || shape[0] > 10'000'000u ||
            static_cast<int>(shape[1]) != expected_channels ||
            shape[2] == 0 || shape[2] > 4096u ||
            shape[3] == 0 || shape[3] > 4096u ||
            shape[4] == 0 || shape[4] > 4096u) {
            throw std::invalid_argument("BilateralGrid::create_frozen: invalid grid dimensions");
        }

        const int num_images = static_cast<int>(shape[0]);
        const int grid_l = static_cast<int>(shape[2]);
        const int grid_h = static_cast<int>(shape[3]);
        const int grid_w = static_cast<int>(shape[4]);
        Config frozen_cfg{};
        frozen_cfg.lr = 0.0;
        frozen_cfg.linear_light = linear_light;
        (void)validated_grid_elements(
            num_images, grid_w, grid_h, grid_l, expected_channels, 1, frozen_cfg);

        auto grid = std::unique_ptr<BilateralGrid>(new BilateralGrid(FrozenTag{}));
        grid->frozen_ = true;
        grid->config_ = frozen_cfg;
        grid->current_lr_ = 0.0;
        grid->initial_lr_ = 0.0;
        grid->total_iterations_ = 1;
        grid->num_images_ = num_images;
        grid->grid_width_ = grid_w;
        grid->grid_height_ = grid_h;
        grid->grid_guidance_ = grid_l;
        grid->channels_ = expected_channels;
        grid->parameterization_ = parameterization;
        grid->grids_ = grids_cpu_f32.is_contiguous() ? grids_cpu_f32.clone() : grids_cpu_f32.contiguous();
        grid->rebuild_identity_mean();
        grid->shared_offset_ = geosun::splat::core::Tensor::zeros(
            {static_cast<size_t>(expected_channels)},
            geosun::splat::core::Device::CUDA,
            geosun::splat::core::DataType::Float32);

        if (frame_gates_cpu.is_valid() && frame_gates_cpu.numel() > 0) {
            if (frame_gates_cpu.device() != geosun::splat::core::Device::CPU ||
                frame_gates_cpu.dtype() != geosun::splat::core::DataType::Float32 ||
                frame_gates_cpu.ndim() != 1 ||
                frame_gates_cpu.shape()[0] > 10'000'000u) {
                throw std::invalid_argument(
                    "BilateralGrid::create_frozen: frame_gates_cpu must be a 1D CPU Float32 tensor");
            }
            grid->num_mod_frames_ = static_cast<int>(frame_gates_cpu.shape()[0]);
            grid->frame_gates_dev_ =
                (frame_gates_cpu.is_contiguous() ? frame_gates_cpu : frame_gates_cpu.contiguous()).cuda();
        }

        grid->allocate_resident_slots(/*zero_init_all=*/false);
        return grid;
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
                                 int image_idx, const geosun::splat::core::Tensor& guidance,
                                 const int modulation_frame_idx,
                                 const float* ppisp_ev_ptr,
                                 geosun::splat::core::Tensor* obs_weight_out,
                                 const geosun::splat::core::Tensor* prev_ev_in,
                                 geosun::splat::core::Tensor* ev_out,
                                 const geosun::splat::core::Tensor& alpha_hw,
                                 geosun::splat::core::Tensor* total_ev_out) {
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
        apply_into(rgb_cont, output, image_idx, guidance, modulation_frame_idx,
                   ppisp_ev_ptr, obs_weight_out, prev_ev_in, ev_out, alpha_hw, total_ev_out);
        output.set_stream(stream);
    }

    void BilateralGrid::apply_in_place(geosun::splat::core::Tensor& rgb, int image_idx,
                                       const geosun::splat::core::Tensor& guidance) {
        LFS_ASSERT(rgb.is_contiguous());
        apply_into(rgb, rgb, image_idx, guidance);
    }

    const float* BilateralGrid::modulation_gate_ptr(const int frame_idx, const cudaStream_t stream) const {
        if (num_mod_frames_ <= 0 || frame_idx < 0) {
            return nullptr;
        }
        if (frame_idx >= num_mod_frames_ || !frame_gates_dev_.is_valid()) {
            throw std::out_of_range("BilateralGrid::modulation_gate_ptr: modulation_frame_idx out of range");
        }
        frame_gates_dev_.sync_to_stream(stream);
        return frame_gates_dev_.ptr<float>() + frame_idx;
    }

    float* BilateralGrid::prepare_modulation_gate_grad(const int frame_idx, const cudaStream_t stream) {
        if (num_mod_frames_ <= 0 || frame_idx < 0) {
            return nullptr;
        }
        if (frame_idx >= num_mod_frames_ || !gate_grad_dev_.is_valid()) {
            throw std::out_of_range("BilateralGrid::prepare_modulation_gate_grad: modulation_frame_idx out of range");
        }
        gate_grad_dev_.sync_to_stream(stream);
        gate_grad_dev_.set_stream(stream);
        if (!gate_grad_zeroed_) {
            LFS_CUDA_CHECK(cudaMemsetAsync(gate_grad_dev_.ptr<float>(), 0, sizeof(float), stream));
        }
        gate_grad_zeroed_ = false;
        return gate_grad_dev_.ptr<float>();
    }

    void BilateralGrid::enable_frame_modulation(const int num_frames) {
        if (frozen_) {
            throw std::logic_error("BilateralGrid::enable_frame_modulation: cannot mutate frozen grid");
        }
        if (num_frames <= 0) {
            num_mod_frames_ = 0;
            frame_gates_dev_ = {};
            gate_exp_avg_dev_ = {};
            gate_exp_avg_sq_dev_ = {};
            gate_grad_dev_ = {};
            gate_grad_zeroed_ = true;
            gate_steps_.clear();
            return;
        }
        num_mod_frames_ = num_frames;
        const size_t n = static_cast<size_t>(num_frames);
        frame_gates_dev_ = geosun::splat::core::Tensor::full(
            {n}, 0.5f, geosun::splat::core::Device::CUDA, geosun::splat::core::DataType::Float32);
        gate_exp_avg_dev_ = geosun::splat::core::Tensor::zeros(
            {n}, geosun::splat::core::Device::CUDA, geosun::splat::core::DataType::Float32);
        gate_exp_avg_sq_dev_ = geosun::splat::core::Tensor::zeros(
            {n}, geosun::splat::core::Device::CUDA, geosun::splat::core::DataType::Float32);
        gate_grad_dev_ = geosun::splat::core::Tensor::zeros(
            {1}, geosun::splat::core::Device::CUDA, geosun::splat::core::DataType::Float32);
        gate_grad_zeroed_ = true;
        gate_steps_.assign(n, 0);
    }

    void BilateralGrid::reset_frame_modulation() {
        if (frozen_) {
            throw std::logic_error("BilateralGrid::reset_frame_modulation: cannot mutate frozen grid");
        }
        if (num_mod_frames_ <= 0)
            return;
        frame_gates_dev_.fill_(0.5f);
        gate_exp_avg_dev_.zero_();
        gate_exp_avg_sq_dev_.zero_();
        gate_grad_dev_.zero_();
        gate_grad_zeroed_ = true;
        std::fill(gate_steps_.begin(), gate_steps_.end(), 0);
    }

    void BilateralGrid::step_frame_gate(const int frame_idx, const float min_lr_floor) {
        if (frozen_) {
            throw std::logic_error("BilateralGrid::step_frame_gate: cannot mutate frozen grid");
        }
        if (num_mod_frames_ <= 0)
            return;
        if (frame_idx < 0 || frame_idx >= num_mod_frames_) {
            throw std::out_of_range("BilateralGrid::step_frame_gate: frame_idx out of range");
        }
        constexpr double kGateInitLr = 0.25;
        constexpr double kGateFinalFactor = 0.05;
        constexpr double kGateBeta1 = 0.5;
        constexpr double kGateBeta2 = 0.85;
        constexpr float kGateEps = 1e-6f;
        const double progress = std::clamp(
            static_cast<double>(step_) / static_cast<double>(std::max(1, total_iterations_)), 0.0, 1.0);
        const float scheduled_lr = static_cast<float>(kGateInitLr * std::pow(kGateFinalFactor, progress));
        const float lr_gate = (std::isfinite(min_lr_floor) && min_lr_floor > scheduled_lr)
                                  ? min_lr_floor
                                  : scheduled_lr;
        const int64_t t = ++gate_steps_[static_cast<size_t>(frame_idx)];
        const float bc1_rcp = static_cast<float>(1.0 / (1.0 - std::pow(kGateBeta1, static_cast<double>(t))));
        const float bc2_sqrt_rcp = static_cast<float>(1.0 / std::sqrt(1.0 - std::pow(kGateBeta2, static_cast<double>(t))));
        const cudaStream_t stream = geosun::splat::core::getCurrentCUDAStream();
        frame_gates_dev_.sync_to_stream(stream);
        gate_exp_avg_dev_.sync_to_stream(stream);
        gate_exp_avg_sq_dev_.sync_to_stream(stream);
        gate_grad_dev_.sync_to_stream(stream);
        kernels::launch_bilateral_grid_gate_adam_step(
            frame_gates_dev_.ptr<float>() + frame_idx,
            gate_exp_avg_dev_.ptr<float>() + frame_idx,
            gate_exp_avg_sq_dev_.ptr<float>() + frame_idx,
            gate_grad_dev_.ptr<float>(),
            lr_gate, static_cast<float>(kGateBeta1), static_cast<float>(kGateBeta2),
            bc1_rcp, bc2_sqrt_rcp, kGateEps, stream);
        frame_gates_dev_.set_stream(stream);
        gate_exp_avg_dev_.set_stream(stream);
        gate_exp_avg_sq_dev_.set_stream(stream);
        gate_grad_dev_.set_stream(stream);
        gate_grad_zeroed_ = true;
    }

    geosun::splat::core::Tensor BilateralGrid::frame_gates_cpu() const {
        if (num_mod_frames_ <= 0 || !frame_gates_dev_.is_valid())
            return {};
        return frame_gates_dev_.cpu().contiguous();
    }

    void BilateralGrid::initialize_image_exposure_from_luminance(
        const int image_idx,
        const geosun::splat::core::Tensor& input_rgb_chw,
        const geosun::splat::core::Tensor& target_rgb_chw,
        const geosun::splat::core::Tensor& guidance_hw,
        const geosun::splat::core::Tensor& alpha_hw,
        const geosun::splat::core::Tensor& mask_hw,
        const bool mask_segment_and_ignore,
        const bool mask_ignore,
        const float* ppisp_ev_ptr,
        const geosun::splat::core::Tensor& bg_rgb_chw) {
        if (frozen_) {
            throw std::logic_error("BilateralGrid::initialize_image_exposure_from_luminance: cannot mutate frozen grid");
        }
        if (image_idx < 0 || image_idx >= num_images_) {
            throw std::out_of_range("BilateralGrid::initialize_image_exposure_from_luminance: image_idx out of range");
        }
        const ImageLayout in_layout = validate_image_tensor(input_rgb_chw, "BilateralGrid::init_exposure");
        if (!in_layout.chw || !target_rgb_chw.is_valid() || target_rgb_chw.ndim() != 3 ||
            target_rgb_chw.shape()[0] != 3 ||
            static_cast<int>(target_rgb_chw.shape()[1]) != in_layout.height ||
            static_cast<int>(target_rgb_chw.shape()[2]) != in_layout.width ||
            target_rgb_chw.device() != geosun::splat::core::Device::CUDA) {
            return;
        }

        const auto in_cont = input_rgb_chw.is_contiguous() ? input_rgb_chw : input_rgb_chw.contiguous();
        const auto tgt_cont = target_rgb_chw.is_contiguous() ? target_rgb_chw : target_rgb_chw.contiguous();
        const float* tgt_f32 = (tgt_cont.dtype() == geosun::splat::core::DataType::Float32) ? tgt_cont.ptr<float>() : nullptr;
        const unsigned char* tgt_u8 = (tgt_cont.dtype() == geosun::splat::core::DataType::UInt8) ? tgt_cont.ptr<unsigned char>() : nullptr;
        if (!tgt_f32 && !tgt_u8)
            return;

        const auto guide_map = prepare_guidance_map(guidance_hw, in_layout, "BilateralGrid::init_exposure");
        const float* guide_ptr = guide_map.is_valid() ? guide_map.ptr<float>() : nullptr;

        geosun::splat::core::Tensor alpha_cont;
        const float* alpha_ptr = nullptr;
        if (alpha_hw.is_valid() && alpha_hw.numel() > 0 &&
            alpha_hw.device() == geosun::splat::core::Device::CUDA &&
            alpha_hw.dtype() == geosun::splat::core::DataType::Float32) {
            geosun::splat::core::Tensor a2d = (alpha_hw.ndim() == 3 && alpha_hw.shape()[0] == 1)
                                                  ? alpha_hw.squeeze(0)
                                                  : alpha_hw;
            if (a2d.ndim() == 2 &&
                static_cast<int>(a2d.shape()[0]) == in_layout.height &&
                static_cast<int>(a2d.shape()[1]) == in_layout.width) {
                alpha_cont = a2d.is_contiguous() ? a2d : a2d.contiguous();
                alpha_ptr = alpha_cont.ptr<float>();
            }
        }

        geosun::splat::core::Tensor mask_cont;
        const float* mask_f32 = nullptr;
        const unsigned char* mask_u8 = nullptr;
        if ((mask_segment_and_ignore || mask_ignore) && mask_hw.is_valid() && mask_hw.numel() > 0 &&
            mask_hw.device() == geosun::splat::core::Device::CUDA) {
            geosun::splat::core::Tensor m2d = (mask_hw.ndim() == 3 && mask_hw.shape()[0] == 1)
                                                  ? mask_hw.squeeze(0)
                                                  : mask_hw;
            if (m2d.ndim() == 2 &&
                static_cast<int>(m2d.shape()[0]) == in_layout.height &&
                static_cast<int>(m2d.shape()[1]) == in_layout.width) {
                mask_cont = m2d.is_contiguous() ? m2d : m2d.contiguous();
                if (mask_cont.dtype() == geosun::splat::core::DataType::Float32) {
                    mask_f32 = mask_cont.ptr<float>();
                } else if (mask_cont.dtype() == geosun::splat::core::DataType::UInt8 ||
                           mask_cont.dtype() == geosun::splat::core::DataType::Bool) {
                    mask_u8 = mask_cont.ptr<unsigned char>();
                }
            }
        }

        geosun::splat::core::Tensor bg_cont;
        const float* bg_ptr = nullptr;
        if (bg_rgb_chw.is_valid() && bg_rgb_chw.numel() > 0) {
            const ImageLayout bg_layout = validate_image_tensor(bg_rgb_chw, "BilateralGrid::init_exposure(bg)");
            if (!bg_layout.chw || bg_layout.height != in_layout.height || bg_layout.width != in_layout.width) {
                throw std::invalid_argument("BilateralGrid::init_exposure: bg_rgb_chw shape/layout must match input");
            }
            bg_cont = bg_rgb_chw.is_contiguous() ? bg_rgb_chw : bg_rgb_chw.contiguous();
            bg_ptr = bg_cont.ptr<float>();
        }

        const cudaStream_t stream = geosun::splat::core::getCurrentCUDAStream();
        const size_t scratch_elems = static_cast<size_t>(3) * static_cast<size_t>(grid_guidance_) *
                                     static_cast<size_t>(grid_height_) * static_cast<size_t>(grid_width_);
        if (!init_scratch_.is_valid() || init_scratch_.numel() != scratch_elems) {
            init_scratch_ = geosun::splat::core::Tensor::empty(
                {scratch_elems}, geosun::splat::core::Device::CUDA, geosun::splat::core::DataType::Float32);
        }
        in_cont.sync_to_stream(stream);
        tgt_cont.sync_to_stream(stream);
        if (guide_map.is_valid())
            guide_map.sync_to_stream(stream);
        if (alpha_cont.is_valid())
            alpha_cont.sync_to_stream(stream);
        if (mask_cont.is_valid())
            mask_cont.sync_to_stream(stream);
        if (bg_cont.is_valid())
            bg_cont.sync_to_stream(stream);

        const geosun::splat::core::Tensor mean_old =
            config_.charbonnier_tv ? geosun::splat::core::Tensor{} : channel_mean_of_image(image_idx);

        const int slot = resident_slot(image_idx);
        slots_[static_cast<size_t>(slot)].dirty = true;
        float* const grid_ch0 = device_slice(resident_grids_, slot);

        kernels::launch_bilateral_grid_init_exposure_from_luminance(
            grid_ch0, init_scratch_.ptr<float>(),
            in_cont.ptr<float>(), tgt_f32, tgt_u8,
            guide_ptr, alpha_ptr, mask_f32, mask_u8,
            mask_segment_and_ignore, mask_ignore, ppisp_ev_ptr,
            grid_guidance_, grid_height_, grid_width_,
            in_layout.height, in_layout.width, stream, bg_ptr, config_.linear_light);

        if (config_.zero_dc_per_image) {
            const bool linear_light_ch0 =
                config_.linear_light && (parameterization_ == BilateralGridParameterization::ExposureChroma);
            accumulate_cell_support(
                in_cont.ptr<float>(), guide_ptr, bg_ptr != nullptr ? alpha_ptr : nullptr,
                in_layout.height, in_layout.width, stream,
                /*grad_output_chw=*/nullptr, mask_f32, mask_u8,
                mask_segment_and_ignore, mask_ignore);
            kernels::launch_bilateral_grid_project_support_zero_dc(
                grid_ch0, cell_support_.ptr<float>(), identity_mean_.ptr<float>(),
                1, grid_guidance_, grid_height_, grid_width_, stream, linear_light_ch0);
            cell_support_valid_ = false;
        } else if (!config_.charbonnier_tv) {
            const auto mean_new = channel_mean_of_image(image_idx);
            const float spatial = static_cast<float>(grid_guidance_ * grid_height_ * grid_width_);
            const float inv_n_spatial = 1.0f / (static_cast<float>(num_images_) * spatial);
            kernels::launch_bilateral_grid_update_shared_offset(
                channel_sum_.ptr<float>(), shared_offset_.ptr<float>(),
                identity_mean_.ptr<float>(), mean_old.ptr<float>(), mean_new.ptr<float>(),
                channels_, spatial, inv_n_spatial, stream);
        }
    }

    void BilateralGrid::apply_into(const geosun::splat::core::Tensor& rgb, geosun::splat::core::Tensor& output, int image_idx,
                                   const geosun::splat::core::Tensor& guidance,
                                   const int modulation_frame_idx,
                                   const float* ppisp_ev_ptr,
                                   geosun::splat::core::Tensor* obs_weight_out,
                                   const geosun::splat::core::Tensor* prev_ev_in,
                                   geosun::splat::core::Tensor* ev_out,
                                   const geosun::splat::core::Tensor& alpha_hw,
                                   geosun::splat::core::Tensor* total_ev_out) {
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
            const float* gate_ptr = modulation_gate_ptr(modulation_frame_idx, stream);
            const auto alpha_cont = prepare_alpha_map(alpha_hw, layout, "BilateralGrid::apply");
            const float* alpha_ptr = nullptr;
            if (alpha_cont.is_valid()) {
                alpha_cont.sync_to_stream(stream);
                alpha_ptr = alpha_cont.ptr<float>();
            }
            geosun::splat::core::Tensor prev_ev_cont;
            const float* prev_ev_ptr = nullptr;
            if (prev_ev_in != nullptr) {
                if (!prev_ev_in->is_valid() ||
                    prev_ev_in->device() != geosun::splat::core::Device::CUDA ||
                    prev_ev_in->dtype() != geosun::splat::core::DataType::Float32 ||
                    prev_ev_in->ndim() != 2 ||
                    static_cast<int>(prev_ev_in->shape()[0]) != layout.height ||
                    static_cast<int>(prev_ev_in->shape()[1]) != layout.width) {
                    throw std::invalid_argument("BilateralGrid::apply: prev_ev_in must be CUDA Float32 [H, W]");
                }
                prev_ev_cont = prev_ev_in->is_contiguous() ? *prev_ev_in : prev_ev_in->contiguous();
                prev_ev_cont.sync_to_stream(stream);
                prev_ev_ptr = prev_ev_cont.ptr<float>();
            }
            float* obs_ptr = ensure_obs_weight_buffer(obs_weight_out, layout.height, layout.width, stream);
            float* ev_out_ptr = ensure_obs_weight_buffer(ev_out, layout.height, layout.width, stream);
            float* total_ev_ptr = ensure_obs_weight_buffer(total_ev_out, layout.height, layout.width, stream);
            kernels::launch_bilateral_grid_slice_forward_exposure_chroma_chw(
                grid_ptr, rgb.ptr<float>(), output.ptr<float>(),
                grid_guidance_, grid_height_, grid_width_, layout.height, layout.width,
                offset_ptr, guidance_ptr, stream, gate_ptr, ppisp_ev_ptr, obs_ptr, prev_ev_ptr, ev_out_ptr,
                config_.linear_light, alpha_ptr, total_ev_ptr);
            return;
        }

        if ((num_mod_frames_ > 0 && modulation_frame_idx >= 0) ||
            ppisp_ev_ptr != nullptr || obs_weight_out != nullptr ||
            prev_ev_in != nullptr || ev_out != nullptr || total_ev_out != nullptr ||
            (alpha_hw.is_valid() && alpha_hw.numel() > 0)) {
            throw std::invalid_argument(
                "BilateralGrid::apply: modulation gate, PPISP EV, alpha_hw, and obs_weight/EV buffers require CHW layout");
        }

        kernels::launch_bilateral_grid_slice_forward_exposure_chroma(
            grid_ptr, rgb.ptr<float>(), output.ptr<float>(),
            grid_guidance_, grid_height_, grid_width_, layout.height, layout.width,
            offset_ptr, guidance_ptr, stream, config_.linear_light);
    }

    geosun::splat::core::Tensor BilateralGrid::backward(const geosun::splat::core::Tensor& rgb,
                                              const geosun::splat::core::Tensor& grad_output,
                                              int image_idx,
                                              const geosun::splat::core::Tensor& guidance,
                                              const int modulation_frame_idx) {
        const ImageLayout layout = validate_image_tensor(rgb, "BilateralGrid::backward");
        const auto& shape = rgb.shape();
        auto grad_rgb = layout.chw
                            ? geosun::splat::core::Tensor::empty({3, shape[1], shape[2]}, geosun::splat::core::Device::CUDA)
                            : geosun::splat::core::Tensor::empty({shape[0], shape[1], 3}, geosun::splat::core::Device::CUDA);
        backward_into(rgb, grad_output.contiguous(), grad_rgb, image_idx, guidance, true, modulation_frame_idx);
        return grad_rgb;
    }

    void BilateralGrid::backward_in_place(const geosun::splat::core::Tensor& rgb, geosun::splat::core::Tensor& grad, int image_idx,
                                          const geosun::splat::core::Tensor& guidance,
                                          const int modulation_frame_idx,
                                          const geosun::splat::core::Tensor& alpha_hw,
                                          geosun::splat::core::Tensor* grad_alpha_unpremul_hw,
                                          const geosun::splat::core::Tensor& obs_weight_hw) {
        LFS_ASSERT(grad.is_contiguous());
        backward_into(rgb, grad, grad, image_idx, guidance, true, modulation_frame_idx,
                      alpha_hw, grad_alpha_unpremul_hw, obs_weight_hw);
    }

    void BilateralGrid::backward_rgb_only_in_place(const geosun::splat::core::Tensor& rgb, geosun::splat::core::Tensor& grad, int image_idx,
                                                   const geosun::splat::core::Tensor& guidance,
                                                   const int modulation_frame_idx,
                                                   const geosun::splat::core::Tensor& alpha_hw,
                                                   geosun::splat::core::Tensor* grad_alpha_unpremul_hw,
                                                   const geosun::splat::core::Tensor& obs_weight_hw) {
        LFS_ASSERT(grad.is_contiguous());
        backward_into(rgb, grad, grad, image_idx, guidance, false, modulation_frame_idx,
                      alpha_hw, grad_alpha_unpremul_hw, obs_weight_hw);
    }

    void BilateralGrid::backward_dual_in_place(const geosun::splat::core::Tensor& rgb,
                                               geosun::splat::core::Tensor& main_grad,
                                               geosun::splat::core::Tensor& aux_grad,
                                               int image_idx,
                                               const geosun::splat::core::Tensor& guidance,
                                               const bool add_aux_to_main,
                                               const int modulation_frame_idx,
                                               const geosun::splat::core::Tensor& alpha_hw,
                                               geosun::splat::core::Tensor* grad_alpha_unpremul_hw,
                                               const geosun::splat::core::Tensor& obs_weight_hw) {
        if (frozen_) {
            throw std::logic_error("BilateralGrid::backward_dual_in_place: cannot accumulate gradients on frozen grid");
        }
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
            backward_into(rgb, main_grad, main_grad, image_idx, guidance, true, modulation_frame_idx,
                          alpha_hw, grad_alpha_unpremul_hw, obs_weight_hw);
            backward_into(rgb, aux_grad, aux_grad, image_idx, guidance, false, modulation_frame_idx,
                          alpha_hw, grad_alpha_unpremul_hw, obs_weight_hw);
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
        const float* gate_ptr = modulation_gate_ptr(modulation_frame_idx, stream);
        float* grad_gate_ptr = prepare_modulation_gate_grad(modulation_frame_idx, stream);

        const auto alpha_cont = prepare_alpha_map(alpha_hw, layout, "BilateralGrid::backward_dual");
        const float* alpha_ptr = nullptr;
        if (alpha_cont.is_valid()) {
            alpha_cont.sync_to_stream(stream);
            alpha_ptr = alpha_cont.ptr<float>();
        }
        float* grad_alpha_ptr = nullptr;
        if (grad_alpha_unpremul_hw != nullptr) {
            if (!grad_alpha_unpremul_hw->is_valid() ||
                grad_alpha_unpremul_hw->device() != geosun::splat::core::Device::CUDA ||
                grad_alpha_unpremul_hw->dtype() != geosun::splat::core::DataType::Float32 ||
                grad_alpha_unpremul_hw->ndim() != 2 ||
                static_cast<int>(grad_alpha_unpremul_hw->shape()[0]) != layout.height ||
                static_cast<int>(grad_alpha_unpremul_hw->shape()[1]) != layout.width ||
                !grad_alpha_unpremul_hw->is_contiguous()) {
                throw std::invalid_argument(
                    "BilateralGrid::backward_dual: grad_alpha_unpremul_hw must be contiguous CUDA Float32 [H, W]");
            }
            grad_alpha_unpremul_hw->sync_to_stream(stream);
            grad_alpha_ptr = grad_alpha_unpremul_hw->ptr<float>();
        }
        geosun::splat::core::Tensor obs_cont;
        const float* obs_ptr = nullptr;
        if (obs_weight_hw.is_valid() && obs_weight_hw.numel() > 0) {
            if (obs_weight_hw.device() != geosun::splat::core::Device::CUDA ||
                obs_weight_hw.dtype() != geosun::splat::core::DataType::Float32 ||
                obs_weight_hw.ndim() != 2 ||
                static_cast<int>(obs_weight_hw.shape()[0]) != layout.height ||
                static_cast<int>(obs_weight_hw.shape()[1]) != layout.width) {
                throw std::invalid_argument("BilateralGrid::backward_dual: obs_weight_hw must be CUDA Float32 [H, W]");
            }
            obs_cont = obs_weight_hw.is_contiguous() ? obs_weight_hw : obs_weight_hw.contiguous();
            obs_cont.sync_to_stream(stream);
            obs_ptr = obs_cont.ptr<float>();
        }

        rgb_cont.sync_to_stream(stream);
        main_grad.sync_to_stream(stream);
        aux_grad.sync_to_stream(stream);
        if (guidance_map.is_valid())
            guidance_map.sync_to_stream(stream);
        if (config_.zero_dc_per_image) {
            // Accumulate masked cell support before the in-place backward kernel overwrites main_grad.
            accumulate_cell_support(
                rgb_cont.ptr<float>(), guidance_ptr, alpha_ptr, layout.height, layout.width, stream,
                main_grad.ptr<float>());
        }
        kernels::launch_bilateral_grid_slice_backward_exposure_chroma_chw_dual(
            grid_ptr, rgb_cont.ptr<float>(), main_grad.ptr<float>(),
            grad_grid_ptr, main_grad.ptr<float>(),
            aux_grad.ptr<float>(), add_aux_to_main,
            grid_guidance_, grid_height_, grid_width_, layout.height, layout.width,
            offset_ptr, guidance_ptr, stream, gate_ptr, grad_gate_ptr,
            config_.linear_light, alpha_ptr, grad_alpha_ptr, obs_ptr);
        if (grad_alpha_unpremul_hw != nullptr) {
            grad_alpha_unpremul_hw->set_stream(stream);
        }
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
            first.channels_ != second.channels_ ||
            first.config_.linear_light != second.config_.linear_light) {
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
                                      int glare_cam_slot,
                                      const int first_modulation_frame_idx,
                                      const float* ppisp_ev_ptr,
                                      geosun::splat::core::Tensor* obs_weight_out,
                                      const geosun::splat::core::Tensor& bg_rgb,
                                      const geosun::splat::core::Tensor& alpha_hw,
                                      geosun::splat::core::Tensor* fg_out,
                                      geosun::splat::core::Tensor* total_ev_out) {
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
        if (output.data_ptr() == rgb_cont.data_ptr()) {
            throw std::invalid_argument("BilateralGrid::apply_pair_to: output must not alias rgb");
        }

        const bool has_bg = bg_rgb.is_valid() && bg_rgb.numel() > 0;
        const bool has_alpha = alpha_hw.is_valid() && alpha_hw.numel() > 0;
        if (has_bg && !has_alpha) {
            throw std::invalid_argument("BilateralGrid::apply_pair_to: bg_rgb requires alpha_hw");
        }
        if (fg_out != nullptr && !has_bg) {
            throw std::invalid_argument("BilateralGrid::apply_pair_to: fg_out requires bg_rgb and alpha_hw");
        }
        geosun::splat::core::Tensor bg_cont;
        geosun::splat::core::Tensor alpha_cont;
        const float* bg_ptr = nullptr;
        const float* alpha_ptr = nullptr;
        float* fg_out_ptr = nullptr;
        if (has_alpha) {
            alpha_cont = prepare_alpha_map(alpha_hw, layout, "BilateralGrid::apply_pair_to");
            alpha_cont.sync_to_stream(stream);
            alpha_ptr = alpha_cont.ptr<float>();
        }
        if (has_bg) {
            const ImageLayout bg_layout = validate_image_tensor(bg_rgb, "BilateralGrid::apply_pair_to(bg)");
            if (!bg_layout.chw || bg_rgb.shape() != rgb_cont.shape()) {
                throw std::invalid_argument("BilateralGrid::apply_pair_to: bg_rgb shape/layout must match rgb");
            }
            bg_cont = bg_rgb.is_contiguous() ? bg_rgb : bg_rgb.contiguous();
            bg_cont.sync_to_stream(stream);
            bg_ptr = bg_cont.ptr<float>();
            if (output.data_ptr() == bg_cont.data_ptr()) {
                throw std::invalid_argument("BilateralGrid::apply_pair_to: output must not alias bg_rgb");
            }

            if (fg_out != nullptr) {
                if (!fg_out->is_valid() ||
                    fg_out->device() != geosun::splat::core::Device::CUDA ||
                    fg_out->dtype() != geosun::splat::core::DataType::Float32 ||
                    fg_out->shape() != rgb_cont.shape() ||
                    !fg_out->is_contiguous()) {
                    *fg_out = geosun::splat::core::Tensor::empty(
                        rgb_cont.shape(), geosun::splat::core::Device::CUDA, geosun::splat::core::DataType::Float32);
                }
                fg_out->sync_to_stream(stream);
                fg_out->set_stream(stream);
                fg_out_ptr = fg_out->ptr<float>();
                if (fg_out->data_ptr() == output.data_ptr() ||
                    fg_out->data_ptr() == rgb_cont.data_ptr() ||
                    fg_out->data_ptr() == bg_cont.data_ptr()) {
                    throw std::invalid_argument("BilateralGrid::apply_pair_to: fg_out must not alias output, rgb, or bg_rgb");
                }
            }
        }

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
        const float* gate1_ptr = first.modulation_gate_ptr(first_modulation_frame_idx, stream);
        float* obs_ptr = ensure_obs_weight_buffer(obs_weight_out, layout.height, layout.width, stream);
        float* total_ev_ptr = ensure_obs_weight_buffer(total_ev_out, layout.height, layout.width, stream);
        kernels::launch_bilateral_grid_slice_forward_exposure_chroma_chw_pair(
            grid1_ptr, first.shared_offset_.ptr<float>(), guide1.ptr<float>(),
            grid2_ptr, second.shared_offset_.ptr<float>(), guide2.ptr<float>(),
            rgb_cont.ptr<float>(), output.ptr<float>(),
            first.grid_guidance_, first.grid_height_, first.grid_width_,
            layout.height, layout.width, stream,
            glare_ptr, glare_h, glare_w,
            gate1_ptr, ppisp_ev_ptr, obs_ptr,
            bg_ptr, alpha_ptr, fg_out_ptr, first.config_.linear_light, total_ev_ptr);
        output.set_stream(stream);
    }

    void BilateralGrid::backward_pair_impl(BilateralGrid& first, int first_image_idx,
                                           const geosun::splat::core::Tensor& first_guidance,
                                           BilateralGrid& second, int second_image_idx,
                                           const geosun::splat::core::Tensor& second_guidance,
                                           const geosun::splat::core::Tensor& rgb,
                                           geosun::splat::core::Tensor& main_grad,
                                           const geosun::splat::core::Tensor& aux_grad,
                                           const int first_modulation_frame_idx,
                                           const geosun::splat::core::Tensor& bg_rgb,
                                           const geosun::splat::core::Tensor& obs_weight_hw,
                                           geosun::splat::core::Tensor* grad_alpha_hw,
                                           const bool scale_grad_fg_by_obs,
                                           const bool accumulate_grid_grad,
                                           const geosun::splat::core::Tensor& alpha_hw) {
        const char* const op_name = accumulate_grid_grad
                                        ? "BilateralGrid::backward_pair_in_place"
                                        : "BilateralGrid::backward_pair_rgb_only_in_place";
        if (accumulate_grid_grad && (first.frozen_ || second.frozen_)) {
            throw std::logic_error(
                "BilateralGrid::backward_pair_in_place: use backward_pair_rgb_only_in_place for frozen grids");
        }
        LFS_ASSERT(main_grad.is_contiguous());
        if (first_image_idx < 0 || first_image_idx >= first.num_images_)
            throw std::out_of_range(std::string(op_name) + ": first_image_idx out of range");
        if (second_image_idx < 0 || second_image_idx >= second.num_images_)
            throw std::out_of_range(std::string(op_name) + ": second_image_idx out of range");
        if (!can_fuse_pair(first, second, rgb, first_guidance, second_guidance))
            throw std::invalid_argument(std::string(op_name) + ": incompatible grids, layout, or guidance");

        const ImageLayout layout = validate_image_tensor(rgb, op_name);
        const ImageLayout main_layout = validate_image_tensor(main_grad, op_name);
        if (rgb.shape() != main_grad.shape() || layout.chw != main_layout.chw)
            throw std::invalid_argument(std::string(op_name) + ": rgb and main_grad shapes must match");

        const bool has_aux = aux_grad.is_valid() && aux_grad.numel() > 0;
        geosun::splat::core::Tensor aux_cont;
        if (has_aux) {
            const ImageLayout aux_layout = validate_image_tensor(aux_grad, op_name);
            if (rgb.shape() != aux_grad.shape() || layout.chw != aux_layout.chw)
                throw std::invalid_argument(std::string(op_name) + ": aux_grad shape must match");
            aux_cont = aux_grad.is_contiguous() ? aux_grad : aux_grad.contiguous();
        }

        const auto rgb_cont = rgb.is_contiguous() ? rgb : rgb.contiguous();
        const auto guide1 = prepare_guidance_map(first_guidance, layout, op_name);
        const auto guide2 = prepare_guidance_map(second_guidance, layout, op_name);

        const cudaStream_t stream = geosun::splat::core::getCurrentCUDAStream();
        rgb_cont.sync_to_stream(stream);
        guide1.sync_to_stream(stream);
        guide2.sync_to_stream(stream);
        main_grad.sync_to_stream(stream);
        if (main_grad.data_ptr() == rgb_cont.data_ptr()) {
            throw std::invalid_argument(std::string(op_name) + ": main_grad must not alias rgb");
        }
        if (has_aux) {
            aux_cont.sync_to_stream(stream);
            if (aux_cont.data_ptr() == main_grad.data_ptr()) {
                throw std::invalid_argument(std::string(op_name) + ": aux_grad must not alias main_grad");
            }
        }

        const bool has_bg = bg_rgb.is_valid() && bg_rgb.numel() > 0;
        const bool has_alpha = alpha_hw.is_valid() && alpha_hw.numel() > 0;
        const bool has_obs = obs_weight_hw.is_valid() && obs_weight_hw.numel() > 0;
        if (has_bg && grad_alpha_hw == nullptr) {
            throw std::invalid_argument(std::string(op_name) + ": bg_rgb requires grad_alpha_hw");
        }
        if (grad_alpha_hw != nullptr && !has_bg && !has_alpha) {
            throw std::invalid_argument(std::string(op_name) + ": grad_alpha_hw requires bg_rgb or alpha_hw");
        }
        if (grad_alpha_hw == nullptr && has_obs) {
            throw std::invalid_argument(std::string(op_name) + ": obs_weight_hw requires grad_alpha_hw");
        }
        if (scale_grad_fg_by_obs && (!has_bg || !has_obs || grad_alpha_hw == nullptr)) {
            throw std::invalid_argument(
                std::string(op_name) + ": scale_grad_fg_by_obs requires bg_rgb, grad_alpha_hw, and obs_weight_hw");
        }
        geosun::splat::core::Tensor bg_cont;
        geosun::splat::core::Tensor alpha_cont;
        geosun::splat::core::Tensor obs_cont;
        const float* bg_ptr = nullptr;
        const float* alpha_ptr = nullptr;
        const float* obs_ptr = nullptr;
        float* grad_alpha_ptr = nullptr;
        if (has_alpha) {
            alpha_cont = prepare_alpha_map(alpha_hw, layout, op_name);
            alpha_cont.sync_to_stream(stream);
            alpha_ptr = alpha_cont.ptr<float>();
        }
        if (has_bg) {
            const ImageLayout bg_layout = validate_image_tensor(bg_rgb, op_name);
            if (!bg_layout.chw || bg_rgb.shape() != rgb_cont.shape()) {
                throw std::invalid_argument(std::string(op_name) + ": bg_rgb shape/layout must match rgb");
            }
            bg_cont = bg_rgb.is_contiguous() ? bg_rgb : bg_rgb.contiguous();
            bg_cont.sync_to_stream(stream);
            bg_ptr = bg_cont.ptr<float>();
            if (main_grad.data_ptr() == bg_cont.data_ptr()) {
                throw std::invalid_argument(std::string(op_name) + ": main_grad must not alias bg_rgb");
            }
        }
        if (grad_alpha_hw != nullptr) {
            if (!grad_alpha_hw->is_valid() ||
                grad_alpha_hw->device() != geosun::splat::core::Device::CUDA ||
                grad_alpha_hw->dtype() != geosun::splat::core::DataType::Float32 ||
                grad_alpha_hw->ndim() != 2 ||
                static_cast<int>(grad_alpha_hw->shape()[0]) != layout.height ||
                static_cast<int>(grad_alpha_hw->shape()[1]) != layout.width ||
                !grad_alpha_hw->is_contiguous()) {
                throw std::invalid_argument(
                    std::string(op_name) + ": grad_alpha_hw must be contiguous CUDA Float32 [H, W]");
            }
            grad_alpha_hw->sync_to_stream(stream);
            grad_alpha_ptr = grad_alpha_hw->ptr<float>();
        }
        if (has_obs) {
            if (obs_weight_hw.device() != geosun::splat::core::Device::CUDA ||
                obs_weight_hw.dtype() != geosun::splat::core::DataType::Float32 ||
                obs_weight_hw.ndim() != 2 ||
                static_cast<int>(obs_weight_hw.shape()[0]) != layout.height ||
                static_cast<int>(obs_weight_hw.shape()[1]) != layout.width) {
                throw std::invalid_argument(std::string(op_name) + ": obs_weight_hw must be CUDA Float32 [H, W]");
            }
            obs_cont = obs_weight_hw.is_contiguous() ? obs_weight_hw : obs_weight_hw.contiguous();
            obs_cont.sync_to_stream(stream);
            obs_ptr = obs_cont.ptr<float>();
            if (grad_alpha_hw != nullptr && grad_alpha_hw->data_ptr() == obs_cont.data_ptr()) {
                throw std::invalid_argument(std::string(op_name) + ": grad_alpha_hw must not alias obs_weight_hw");
            }
        }

        const float* grid1_ptr = first.device_slice(first.resident_grids_, first.resident_slot(first_image_idx));
        const float* grid2_ptr = second.device_slice(second.resident_grids_, second.resident_slot(second_image_idx));
        const float* gate1_ptr = first.modulation_gate_ptr(first_modulation_frame_idx, stream);

        if (accumulate_grid_grad) {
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
            float* grad_gate1_ptr = first.prepare_modulation_gate_grad(first_modulation_frame_idx, stream);
            // Accumulate masked cell support before the in-place pair backward kernel overwrites
            // main_grad, evaluating first(rgb) inline for second so its omega matches the sequential path.
            if (first.config_.zero_dc_per_image) {
                first.accumulate_cell_support(
                    rgb_cont.ptr<float>(), guide1.ptr<float>(), alpha_ptr, layout.height, layout.width, stream,
                    main_grad.ptr<float>());
            }
            if (second.config_.zero_dc_per_image) {
                second.accumulate_cell_support(
                    rgb_cont.ptr<float>(), guide2.ptr<float>(), alpha_ptr, layout.height, layout.width, stream,
                    main_grad.ptr<float>(), nullptr, nullptr, false, false,
                    grid1_ptr, first.shared_offset_.ptr<float>(), guide1.ptr<float>(), gate1_ptr,
                    first.config_.linear_light);
            }
            kernels::launch_bilateral_grid_slice_backward_exposure_chroma_chw_pair(
                grid1_ptr, first.shared_offset_.ptr<float>(), guide1.ptr<float>(), grad_grid1_ptr,
                grid2_ptr, second.shared_offset_.ptr<float>(), guide2.ptr<float>(), grad_grid2_ptr,
                rgb_cont.ptr<float>(), main_grad.ptr<float>(), main_grad.ptr<float>(),
                has_aux ? aux_cont.ptr<float>() : nullptr,
                first.grid_guidance_, first.grid_height_, first.grid_width_,
                layout.height, layout.width, stream, gate1_ptr, grad_gate1_ptr,
                bg_ptr, obs_ptr, grad_alpha_ptr, scale_grad_fg_by_obs,
                first.config_.linear_light, alpha_ptr);
        } else {
            kernels::launch_bilateral_grid_slice_backward_exposure_chroma_chw_pair_rgb_only(
                grid1_ptr, first.shared_offset_.ptr<float>(), guide1.ptr<float>(),
                grid2_ptr, second.shared_offset_.ptr<float>(), guide2.ptr<float>(),
                rgb_cont.ptr<float>(), main_grad.ptr<float>(), main_grad.ptr<float>(),
                has_aux ? aux_cont.ptr<float>() : nullptr,
                first.grid_guidance_, first.grid_height_, first.grid_width_,
                layout.height, layout.width, stream, gate1_ptr,
                bg_ptr, obs_ptr, grad_alpha_ptr, scale_grad_fg_by_obs,
                first.config_.linear_light, alpha_ptr);
        }
        main_grad.set_stream(stream);
        if (grad_alpha_hw != nullptr) {
            grad_alpha_hw->set_stream(stream);
        }
    }

    void BilateralGrid::backward_pair_in_place(BilateralGrid& first, int first_image_idx,
                                               const geosun::splat::core::Tensor& first_guidance,
                                               BilateralGrid& second, int second_image_idx,
                                               const geosun::splat::core::Tensor& second_guidance,
                                               const geosun::splat::core::Tensor& rgb,
                                               geosun::splat::core::Tensor& main_grad,
                                               const geosun::splat::core::Tensor& aux_grad,
                                               const int first_modulation_frame_idx,
                                               const geosun::splat::core::Tensor& bg_rgb,
                                               const geosun::splat::core::Tensor& obs_weight_hw,
                                               geosun::splat::core::Tensor* grad_alpha_hw,
                                               const bool scale_grad_fg_by_obs,
                                               const geosun::splat::core::Tensor& alpha_hw) {
        backward_pair_impl(
            first, first_image_idx, first_guidance,
            second, second_image_idx, second_guidance,
            rgb, main_grad, aux_grad, first_modulation_frame_idx,
            bg_rgb, obs_weight_hw, grad_alpha_hw, scale_grad_fg_by_obs,
            /*accumulate_grid_grad=*/true, alpha_hw);
    }

    void BilateralGrid::backward_pair_rgb_only_in_place(BilateralGrid& first, int first_image_idx,
                                                        const geosun::splat::core::Tensor& first_guidance,
                                                        BilateralGrid& second, int second_image_idx,
                                                        const geosun::splat::core::Tensor& second_guidance,
                                                        const geosun::splat::core::Tensor& rgb,
                                                        geosun::splat::core::Tensor& main_grad,
                                                        const geosun::splat::core::Tensor& aux_grad,
                                                        const int first_modulation_frame_idx,
                                                        const geosun::splat::core::Tensor& bg_rgb,
                                                        const geosun::splat::core::Tensor& obs_weight_hw,
                                                        geosun::splat::core::Tensor* grad_alpha_hw,
                                                        const bool scale_grad_fg_by_obs,
                                                        const geosun::splat::core::Tensor& alpha_hw) {
        backward_pair_impl(
            first, first_image_idx, first_guidance,
            second, second_image_idx, second_guidance,
            rgb, main_grad, aux_grad, first_modulation_frame_idx,
            bg_rgb, obs_weight_hw, grad_alpha_hw, scale_grad_fg_by_obs,
            /*accumulate_grid_grad=*/false, alpha_hw);
    }

    void BilateralGrid::backward_into(const geosun::splat::core::Tensor& rgb,
                                      const geosun::splat::core::Tensor& grad_output,
                                      geosun::splat::core::Tensor& grad_rgb,
                                      int image_idx,
                                      const geosun::splat::core::Tensor& guidance,
                                      const bool accumulate_grid_grad,
                                      const int modulation_frame_idx,
                                      const geosun::splat::core::Tensor& alpha_hw,
                                      geosun::splat::core::Tensor* grad_alpha_unpremul_hw,
                                      const geosun::splat::core::Tensor& obs_weight_hw) {
        if (accumulate_grid_grad && frozen_) {
            throw std::logic_error("BilateralGrid::backward: cannot accumulate gradients on frozen grid");
        }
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
        float* grad_grid_ptr = accumulate_grid_grad ? slice_grad_.ptr<float>() : nullptr;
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
            const float* gate_ptr = modulation_gate_ptr(modulation_frame_idx, stream);
            const auto alpha_cont = prepare_alpha_map(alpha_hw, layout, "BilateralGrid::backward");
            const float* alpha_ptr = nullptr;
            if (alpha_cont.is_valid()) {
                alpha_cont.sync_to_stream(stream);
                alpha_ptr = alpha_cont.ptr<float>();
            }
            float* grad_alpha_ptr = nullptr;
            if (grad_alpha_unpremul_hw != nullptr) {
                if (!grad_alpha_unpremul_hw->is_valid() ||
                    grad_alpha_unpremul_hw->device() != geosun::splat::core::Device::CUDA ||
                    grad_alpha_unpremul_hw->dtype() != geosun::splat::core::DataType::Float32 ||
                    grad_alpha_unpremul_hw->ndim() != 2 ||
                    static_cast<int>(grad_alpha_unpremul_hw->shape()[0]) != layout.height ||
                    static_cast<int>(grad_alpha_unpremul_hw->shape()[1]) != layout.width ||
                    !grad_alpha_unpremul_hw->is_contiguous()) {
                    throw std::invalid_argument(
                        "BilateralGrid::backward: grad_alpha_unpremul_hw must be contiguous CUDA Float32 [H, W]");
                }
                grad_alpha_unpremul_hw->sync_to_stream(stream);
                grad_alpha_ptr = grad_alpha_unpremul_hw->ptr<float>();
            }
            geosun::splat::core::Tensor obs_cont;
            const float* obs_ptr = nullptr;
            if (obs_weight_hw.is_valid() && obs_weight_hw.numel() > 0) {
                if (obs_weight_hw.device() != geosun::splat::core::Device::CUDA ||
                    obs_weight_hw.dtype() != geosun::splat::core::DataType::Float32 ||
                    obs_weight_hw.ndim() != 2 ||
                    static_cast<int>(obs_weight_hw.shape()[0]) != layout.height ||
                    static_cast<int>(obs_weight_hw.shape()[1]) != layout.width) {
                    throw std::invalid_argument("BilateralGrid::backward: obs_weight_hw must be CUDA Float32 [H, W]");
                }
                obs_cont = obs_weight_hw.is_contiguous() ? obs_weight_hw : obs_weight_hw.contiguous();
                obs_cont.sync_to_stream(stream);
                obs_ptr = obs_cont.ptr<float>();
            }
            rgb_cont.sync_to_stream(stream);
            grad_output.sync_to_stream(stream);
            grad_rgb.sync_to_stream(stream);
            if (guidance_map.is_valid())
                guidance_map.sync_to_stream(stream);
            if (accumulate_grid_grad) {
                float* grad_gate_ptr = prepare_modulation_gate_grad(modulation_frame_idx, stream);
                if (config_.zero_dc_per_image) {
                    // Accumulate masked cell support before backward overwrites grad_rgb (which may alias grad_output).
                    accumulate_cell_support(
                        rgb_cont.ptr<float>(), guidance_ptr, alpha_ptr, layout.height, layout.width, stream,
                        grad_output.ptr<float>());
                }
                kernels::launch_bilateral_grid_slice_backward_exposure_chroma_chw(
                    grid_ptr, rgb_cont.ptr<float>(), grad_output.ptr<float>(),
                    grad_grid_ptr, grad_rgb.ptr<float>(),
                    grid_guidance_, grid_height_, grid_width_, layout.height, layout.width,
                    offset_ptr, guidance_ptr, stream, gate_ptr, grad_gate_ptr,
                    config_.linear_light, alpha_ptr, grad_alpha_ptr, obs_ptr);
            } else {
                kernels::launch_bilateral_grid_slice_backward_exposure_chroma_chw_rgb_only(
                    grid_ptr, rgb_cont.ptr<float>(), grad_output.ptr<float>(),
                    grad_rgb.ptr<float>(),
                    grid_guidance_, grid_height_, grid_width_, layout.height, layout.width,
                    offset_ptr, guidance_ptr, stream, gate_ptr,
                    config_.linear_light, alpha_ptr, grad_alpha_ptr, obs_ptr);
            }
            if (grad_alpha_unpremul_hw != nullptr) {
                grad_alpha_unpremul_hw->set_stream(stream);
            }
            return;
        }

        if ((num_mod_frames_ > 0 && modulation_frame_idx >= 0) ||
            (alpha_hw.is_valid() && alpha_hw.numel() > 0) ||
            grad_alpha_unpremul_hw != nullptr ||
            (obs_weight_hw.is_valid() && obs_weight_hw.numel() > 0)) {
            throw std::invalid_argument(
                "BilateralGrid::backward: modulation gate, alpha_hw, and obs_weight_hw require CHW layout");
        }

        if (accumulate_grid_grad) {
            kernels::launch_bilateral_grid_slice_backward_exposure_chroma(
                grid_ptr, rgb_cont.ptr<float>(), grad_output.ptr<float>(),
                grad_grid_ptr, grad_rgb.ptr<float>(),
                grid_guidance_, grid_height_, grid_width_, layout.height, layout.width,
                offset_ptr, guidance_ptr, stream, config_.linear_light);
        } else {
            kernels::launch_bilateral_grid_slice_backward_exposure_chroma_rgb_only(
                grid_ptr, rgb_cont.ptr<float>(), grad_output.ptr<float>(),
                grad_rgb.ptr<float>(),
                grid_guidance_, grid_height_, grid_width_, layout.height, layout.width,
                offset_ptr, guidance_ptr, stream, config_.linear_light);
        }
    }

    geosun::splat::core::Tensor BilateralGrid::tv_loss_gpu() {
        if (frozen_) {
            throw std::logic_error("BilateralGrid::tv_loss_gpu: frozen grid has no TV workspace");
        }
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
        if (frozen_) {
            throw std::logic_error("BilateralGrid::tv_loss_gpu: frozen grid has no TV workspace");
        }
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

    void BilateralGrid::tv_backward(float tv_weight, int image_idx) {
        if (frozen_) {
            throw std::logic_error("BilateralGrid::tv_backward: cannot mutate frozen grid");
        }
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

    void BilateralGrid::optimizer_step(int image_idx, const bool zero_grad_after) {
        if (frozen_) {
            throw std::logic_error("BilateralGrid::optimizer_step: cannot mutate frozen grid");
        }
        if (image_idx < 0 || image_idx >= num_images_) {
            throw std::out_of_range("BilateralGrid::optimizer_step: image_idx out of range");
        }
        const cudaStream_t stream = geosun::splat::core::getCurrentCUDAStream();
        const int slot = resident_slot(image_idx);
        slots_[static_cast<size_t>(slot)].dirty = true;
        uint8_t* const packed = device_packed_slice(slot);
        float* const bounds = device_bounds_slice(slot);
        float* const grad_ptr = slice_grad_.ptr<float>();
        const uint32_t sr_seed =
            static_cast<uint32_t>(
                static_cast<uint64_t>(step_ + 1) ^
                (static_cast<uint64_t>(image_idx) * 2654435761ull)) |
            1u;
        if (config_.per_image_adam) {
            if (image_steps_.size() != static_cast<size_t>(num_images_)) {
                image_steps_.assign(static_cast<size_t>(num_images_), 0);
            }
            const int64_t t = ++image_steps_[static_cast<size_t>(image_idx)];
            const float bc1_rcp = static_cast<float>(1.0 / (1.0 - std::pow(config_.beta1, static_cast<double>(t))));
            const float bc2_sqrt_rcp = static_cast<float>(1.0 / std::sqrt(1.0 - std::pow(config_.beta2, static_cast<double>(t))));
            kernels::launch_bilateral_grid_adam_joint8_update(
                device_slice(resident_grids_, slot), packed, bounds, grad_ptr,
                static_cast<int>(slice_elements()),
                static_cast<float>(current_lr_),
                static_cast<float>(config_.beta1), static_cast<float>(config_.beta2),
                bc1_rcp, bc2_sqrt_rcp, static_cast<float>(config_.eps),
                1.0f, 1.0f, sr_seed, stream, zero_grad_after);
            if (zero_grad_after) {
                slice_grad_zeroed_ = true;
            }
            last_step_[static_cast<size_t>(image_idx)] = step_;
            return;
        }
        const int64_t K = step_ - last_step_[static_cast<size_t>(image_idx)];
        float prev_m_scale = 1.0f;
        float prev_v_scale = 1.0f;
        if (K > 1) {
            const double skipped = static_cast<double>(K - 1);
            prev_m_scale = static_cast<float>(std::pow(config_.beta1, skipped));
            prev_v_scale = static_cast<float>(std::pow(config_.beta2, skipped));
        }
        float bc1_rcp, bc2_sqrt_rcp;
        compute_bias_corrections(bc1_rcp, bc2_sqrt_rcp);
        kernels::launch_bilateral_grid_adam_joint8_update(
            device_slice(resident_grids_, slot), packed, bounds, grad_ptr,
            static_cast<int>(slice_elements()),
            static_cast<float>(current_lr_),
            static_cast<float>(config_.beta1), static_cast<float>(config_.beta2),
            bc1_rcp, bc2_sqrt_rcp, static_cast<float>(config_.eps),
            prev_m_scale, prev_v_scale, sr_seed, stream, zero_grad_after);
        if (zero_grad_after) {
            slice_grad_zeroed_ = true;
        }
        if (image_steps_.size() != static_cast<size_t>(num_images_)) {
            image_steps_.assign(static_cast<size_t>(num_images_), 0);
        }
        ++image_steps_[static_cast<size_t>(image_idx)];
        last_step_[static_cast<size_t>(image_idx)] = step_;
    }

    void BilateralGrid::accumulate_cell_support(
        const float* rgb_chw,
        const float* guidance_hw,
        const float* alpha_hw,
        const int h,
        const int w,
        const cudaStream_t stream,
        const float* grad_output_chw,
        const float* mask_f32_hw,
        const unsigned char* mask_u8_hw,
        const bool mask_segment_and_ignore,
        const bool mask_ignore,
        const float* prev_grid,
        const float* prev_shared_offset,
        const float* prev_guidance_hw,
        const float* prev_gate_ptr,
        const bool prev_linear_light) {
        if (frozen_ || rgb_chw == nullptr || h <= 0 || w <= 0)
            return;
        const size_t spatial = static_cast<size_t>(grid_guidance_) *
                               static_cast<size_t>(grid_height_) *
                               static_cast<size_t>(grid_width_);
        if (!cell_support_.is_valid() || cell_support_.numel() != spatial ||
            cell_support_.device() != geosun::splat::core::Device::CUDA ||
            cell_support_.dtype() != geosun::splat::core::DataType::Float32) {
            cell_support_ = geosun::splat::core::Tensor::empty(
                {spatial}, geosun::splat::core::Device::CUDA, geosun::splat::core::DataType::Float32);
        }
        cell_support_.sync_to_stream(stream);
        kernels::launch_bilateral_grid_accumulate_cell_support(
            cell_support_.ptr<float>(), rgb_chw, guidance_hw, alpha_hw,
            grid_guidance_, grid_height_, grid_width_, h, w, stream,
            grad_output_chw, mask_f32_hw, mask_u8_hw, mask_segment_and_ignore, mask_ignore,
            prev_grid, prev_shared_offset, prev_guidance_hw, prev_gate_ptr, prev_linear_light);
        cell_support_.set_stream(stream);
        cell_support_valid_ = true;
    }

    void BilateralGrid::step_image(int image_idx, float tv_weight) {
        if (frozen_) {
            throw std::logic_error("BilateralGrid::step_image: cannot mutate frozen grid");
        }
        nvtxRangePush("bilateral_grid_tv_backward");
        tv_backward(tv_weight, image_idx);
        nvtxRangePop();

        const cudaStream_t stream = geosun::splat::core::getCurrentCUDAStream();
        const bool use_support_zero_dc =
            config_.zero_dc_per_image && cell_support_valid_ && cell_support_.is_valid();
        const bool linear_light_ch0 =
            config_.linear_light && (parameterization_ == BilateralGridParameterization::ExposureChroma);
        if (use_support_zero_dc) {
            const int slot = resident_slot(image_idx);
            cell_support_.sync_to_stream(stream);
            kernels::launch_bilateral_grid_project_support_zero_dc_grad(
                slice_grad_.ptr<float>(), cell_support_.ptr<float>(),
                channels_, grid_guidance_, grid_height_, grid_width_, stream,
                device_slice(resident_grids_, slot), linear_light_ch0);
        }

        const bool skip_projection = config_.charbonnier_tv;
        const geosun::splat::core::Tensor mean_old =
            (skip_projection || config_.zero_dc_per_image)
                ? geosun::splat::core::Tensor{}
                : channel_mean_of_image(image_idx);

        nvtxRangePush("bilateral_grid_adam");
        optimizer_step(image_idx, /*zero_grad_after=*/true);
        nvtxRangePop();

        if (config_.zero_dc_per_image) {
            nvtxRangePush("bilateral_grid_project_zero_dc");
            if (use_support_zero_dc) {
                const int slot = resident_slot(image_idx);
                slots_[static_cast<size_t>(slot)].dirty = true;
                kernels::launch_bilateral_grid_project_support_zero_dc(
                    device_slice(resident_grids_, slot), cell_support_.ptr<float>(),
                    identity_mean_.ptr<float>(),
                    channels_, grid_guidance_, grid_height_, grid_width_, stream,
                    linear_light_ch0);
            } else {
                project_image_zero_dc(image_idx);
            }
            cell_support_valid_ = false;
            nvtxRangePop();
        } else if (!skip_projection) {
            nvtxRangePush("bilateral_grid_project_mean");
            project_image_with_old_mean(image_idx, mean_old);
            nvtxRangePop();
        }

        scheduler_step();
    }

    void BilateralGrid::zero_grad() {
        if (frozen_) {
            return;
        }
        const cudaStream_t stream = geosun::splat::core::getCurrentCUDAStream();
        if (!slice_grad_zeroed_) {
            LFS_CUDA_CHECK(cudaMemsetAsync(slice_grad_.ptr<float>(), 0,
                                           slice_grad_.numel() * sizeof(float), stream));
            slice_grad_zeroed_ = true;
        }
        if (num_mod_frames_ > 0 && gate_grad_dev_.is_valid() && !gate_grad_zeroed_) {
            gate_grad_dev_.sync_to_stream(stream);
            LFS_CUDA_CHECK(cudaMemsetAsync(gate_grad_dev_.ptr<float>(), 0, sizeof(float), stream));
            gate_grad_dev_.set_stream(stream);
            gate_grad_zeroed_ = true;
        }
    }

    void BilateralGrid::scheduler_step() {
        if (frozen_) {
            throw std::logic_error("BilateralGrid::scheduler_step: cannot mutate frozen grid");
        }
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

    size_t BilateralGrid::slice_packed_bytes() const {
        return joint_adam::packed_bytes(slice_elements(), 8);
    }

    size_t BilateralGrid::slice_bounds_blocks() const {
        return joint_adam::n_bounds_for_prims(slice_elements());
    }

    void BilateralGrid::allocate_resident_slots(const bool zero_init_all) {
        const size_t grid_bytes_per_img = slice_elements() * sizeof(float);
        const size_t packed_bytes_per_img = slice_packed_bytes();
        const size_t bounds_bytes_per_img = slice_bounds_blocks() * size_t{4} * sizeof(float);
        const size_t per_image_bytes =
            frozen_ ? grid_bytes_per_img : (grid_bytes_per_img + packed_bytes_per_img + bounds_bytes_per_img);
        size_t resident_budget = kMinResidentBytes;
        size_t free_bytes = 0, total_bytes = 0;
        if (cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess) {
            resident_budget = std::clamp(free_bytes / size_t{12}, kMinResidentBytes, kMaxResidentBytes);
        }
        const size_t budget_slots =
            std::max<size_t>(2u, resident_budget / std::max<size_t>(per_image_bytes, 1u));
        resident_slot_count_ =
            static_cast<int>(std::min<size_t>(static_cast<size_t>(num_images_), budget_slots));
        const size_t slots_u = static_cast<size_t>(resident_slot_count_);
        const geosun::splat::core::TensorShape shape{
            slots_u, static_cast<size_t>(channels_),
            static_cast<size_t>(grid_guidance_), static_cast<size_t>(grid_height_),
            static_cast<size_t>(grid_width_)};
        resident_grids_ = geosun::splat::core::Tensor::empty(shape, geosun::splat::core::Device::CUDA);
        if (!frozen_) {
            resident_packed_moments_ = geosun::splat::core::Tensor::empty(
                {slots_u, packed_bytes_per_img}, geosun::splat::core::Device::CUDA, geosun::splat::core::DataType::UInt8);
            resident_moment_bounds_ = geosun::splat::core::Tensor::empty(
                {slots_u, slice_bounds_blocks(), size_t{4}}, geosun::splat::core::Device::CUDA, geosun::splat::core::DataType::Float32);
        } else {
            resident_packed_moments_ = {};
            resident_moment_bounds_ = {};
        }
        slots_.assign(slots_u, ResidentSlot{});
        image_to_slot_.assign(static_cast<size_t>(num_images_), -1);
        next_free_slot_ = 0;
        slot_clock_ = 0;
        if (frozen_ && resident_slot_count_ == num_images_ && num_images_ > 0) {
            const cudaStream_t stream = geosun::splat::core::getCurrentCUDAStream();
            LFS_CUDA_CHECK(cudaMemcpyAsync(
                resident_grids_.data_ptr(), grids_.data_ptr(), resident_grids_.bytes(),
                cudaMemcpyHostToDevice, stream));
            LFS_CUDA_CHECK(cudaStreamSynchronize(stream));
            copy_stream_.reset();
            for (int i = 0; i < num_images_; ++i) {
                slots_[static_cast<size_t>(i)] = {.image = i, .dirty = false, .last_use = 0};
                image_to_slot_[static_cast<size_t>(i)] = i;
            }
            next_free_slot_ = num_images_;
        } else if (!frozen_ && zero_init_all && resident_slot_count_ == num_images_ && num_images_ > 0) {
            const cudaStream_t stream = geosun::splat::core::getCurrentCUDAStream();
            LFS_CUDA_CHECK(cudaMemsetAsync(resident_grids_.data_ptr(), 0, resident_grids_.bytes(), stream));
            LFS_CUDA_CHECK(cudaMemsetAsync(
                resident_packed_moments_.data_ptr(), 0, resident_packed_moments_.bytes(), stream));
            LFS_CUDA_CHECK(cudaMemsetAsync(
                resident_moment_bounds_.data_ptr(), 0, resident_moment_bounds_.bytes(), stream));
            LFS_CUDA_CHECK(cudaStreamSynchronize(stream));
            copy_stream_.reset();
            for (int i = 0; i < num_images_; ++i) {
                slots_[static_cast<size_t>(i)] = {.image = i, .dirty = false, .last_use = 0};
                image_to_slot_[static_cast<size_t>(i)] = i;
            }
            next_free_slot_ = num_images_;
        }
        LOG_DEBUG("BilateralGrid resident cache ({}): {}/{} slices on GPU ({:.1f} MiB, budget {:.1f} MiB)",
                  frozen_ ? "frozen" : "trainable",
                  resident_slot_count_, num_images_,
                  static_cast<double>(slots_u * per_image_bytes) / (1024.0 * 1024.0),
                  static_cast<double>(resident_budget) / (1024.0 * 1024.0));
    }

    float* BilateralGrid::device_slice(geosun::splat::core::Tensor& resident, const int slot) const {
        return resident.ptr<float>() + static_cast<size_t>(slot) * slice_elements();
    }

    uint8_t* BilateralGrid::device_packed_slice(const int slot) {
        return resident_packed_moments_.ptr<uint8_t>() + static_cast<size_t>(slot) * slice_packed_bytes();
    }

    float* BilateralGrid::device_bounds_slice(const int slot) {
        return resident_moment_bounds_.ptr<float>() + static_cast<size_t>(slot) * slice_bounds_blocks() * size_t{4};
    }

    int BilateralGrid::resident_slot(const int image_idx) {
        assert(image_idx >= 0 && image_idx < num_images_);
        const cudaStream_t stream = geosun::splat::core::getCurrentCUDAStream();
        const int existing = image_to_slot_[static_cast<size_t>(image_idx)];
        if (existing >= 0) {
            if (copy_stream_ && *copy_stream_ != stream) {
                geosun::splat::core::waitForCUDAStream(stream, *copy_stream_);
            }
            copy_stream_ = stream;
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
            if (!frozen_) {
                write_back(static_cast<int>(victim));
            }
        }

        if (copy_stream_ && *copy_stream_ != stream) {
            LFS_CUDA_CHECK(cudaStreamSynchronize(*copy_stream_));
        }
        copy_stream_ = stream;
        const size_t elements = slice_elements();
        const size_t img_u = static_cast<size_t>(image_idx);
        const int victim_i = static_cast<int>(victim);
        LFS_CUDA_CHECK(cudaMemcpyAsync(
            device_slice(resident_grids_, victim_i),
            grids_.ptr<float>() + img_u * elements,
            elements * sizeof(float), cudaMemcpyHostToDevice, stream));
        if (!frozen_) {
            const size_t packed_bytes = slice_packed_bytes();
            const size_t bounds_floats = slice_bounds_blocks() * size_t{4};
            LFS_CUDA_CHECK(cudaMemcpyAsync(
                device_packed_slice(victim_i),
                packed_moments_.ptr<uint8_t>() + img_u * packed_bytes,
                packed_bytes, cudaMemcpyHostToDevice, stream));
            LFS_CUDA_CHECK(cudaMemcpyAsync(
                device_bounds_slice(victim_i),
                moment_bounds_.ptr<float>() + img_u * bounds_floats,
                bounds_floats * sizeof(float), cudaMemcpyHostToDevice, stream));
        }
        slots_[victim] = {.image = image_idx, .dirty = false, .last_use = ++slot_clock_};
        image_to_slot_[static_cast<size_t>(image_idx)] = victim_i;
        return victim_i;
    }

    void BilateralGrid::write_back(const int slot) const {
        if (frozen_) {
            return;
        }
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
        const size_t packed_bytes = slice_packed_bytes();
        const size_t bounds_floats = slice_bounds_blocks() * size_t{4};
        const size_t img_u = static_cast<size_t>(state.image);
        LFS_CUDA_CHECK(cudaMemcpyAsync(
            self.grids_.ptr<float>() + img_u * elements,
            device_slice(self.resident_grids_, slot),
            elements * sizeof(float), cudaMemcpyDeviceToHost, stream));
        LFS_CUDA_CHECK(cudaMemcpyAsync(
            self.packed_moments_.ptr<uint8_t>() + img_u * packed_bytes,
            self.device_packed_slice(slot),
            packed_bytes, cudaMemcpyDeviceToHost, stream));
        LFS_CUDA_CHECK(cudaMemcpyAsync(
            self.moment_bounds_.ptr<float>() + img_u * bounds_floats,
            self.device_bounds_slice(slot),
            bounds_floats * sizeof(float), cudaMemcpyDeviceToHost, stream));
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
        if (frozen_) {
            throw std::logic_error("BilateralGrid::grids: cannot obtain mutable reference to frozen grid");
        }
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
        if (frozen_) {
            throw std::logic_error("BilateralGrid::project_image: cannot mutate frozen grid");
        }
        if (image_idx < 0 || image_idx >= num_images_) {
            throw std::out_of_range("BilateralGrid::project_image: image_idx out of range");
        }
        if (config_.charbonnier_tv) {
            project_image_zero_dc(image_idx);
            return;
        }
        const auto mean_old = channel_mean_of_image(image_idx);
        project_image_with_old_mean(image_idx, mean_old);
    }

    void BilateralGrid::project_image_zero_dc(int image_idx) {
        if (frozen_) {
            throw std::logic_error("BilateralGrid::project_image_zero_dc: cannot mutate frozen grid");
        }
        if (image_idx < 0 || image_idx >= num_images_) {
            throw std::out_of_range("BilateralGrid::project_image_zero_dc: image_idx out of range");
        }
        const cudaStream_t stream = geosun::splat::core::getCurrentCUDAStream();
        const auto mean_curr = channel_mean_of_image(image_idx);
        mean_curr.sync_to_stream(stream);
        const int slot = resident_slot(image_idx);
        slots_[static_cast<size_t>(slot)].dirty = true;
        kernels::launch_bilateral_grid_project_mean(
            device_slice(resident_grids_, slot), mean_curr.ptr<float>(), identity_mean_.ptr<float>(),
            1, channels_, grid_guidance_, grid_height_, grid_width_, 1, stream);
    }

    void BilateralGrid::anchor_mid_depth_gauge(int image_idx) {
        if (frozen_) {
            throw std::logic_error("BilateralGrid::anchor_mid_depth_gauge: cannot mutate frozen grid");
        }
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
        if (frozen_) {
            throw std::logic_error("BilateralGrid::project_mean: cannot mutate frozen grid");
        }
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
        if (num_mod_frames_ > 0 && frame_gates_dev_.is_valid()) {
            const auto gates = frame_gates_dev_.cpu().contiguous();
            const float* gp = gates.ptr<float>();
            std::vector<float> gv;
            gv.reserve(static_cast<size_t>(num_mod_frames_));
            size_t near0 = 0, near1 = 0;
            for (int i = 0; i < num_mod_frames_; ++i) {
                const float g = gp[i];
                if (std::isfinite(g)) {
                    gv.push_back(g);
                    if (g < 0.1f)
                        ++near0;
                    if (g > 0.9f)
                        ++near1;
                }
            }
            if (!gv.empty()) {
                std::sort(gv.begin(), gv.end());
                const size_t gn = gv.size();
                const auto gpct = [&](const double p) -> float {
                    return gv[static_cast<size_t>(p * static_cast<double>(gn - 1))];
                };
                LOG_INFO("{} frame gates (n={}): min={:.3f} p05={:.3f} p50={:.3f} p95={:.3f} max={:.3f} (<0.1: {:.1f}%, >0.9: {:.1f}%)",
                         tag, gn, gv.front(), gpct(0.05), gv[(gn - 1) / 2], gpct(0.95), gv.back(),
                         100.0 * static_cast<double>(near0) / static_cast<double>(gn),
                         100.0 * static_cast<double>(near1) / static_cast<double>(gn));
            }
        }
    }

    void BilateralGrid::serialize(std::ostream& os) const {
        if (frozen_) {
            throw std::logic_error("BilateralGrid::serialize: frozen grid does not hold checkpoint optimizer state");
        }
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
        os << grids_ << packed_moments_ << moment_bounds_;
        assert(last_step_.size() == static_cast<size_t>(num_images_));
        const size_t last_step_bytes = last_step_.size() * sizeof(int64_t);
        os.write(reinterpret_cast<const char*>(last_step_.data()),
                 static_cast<std::streamsize>(last_step_bytes));
        assert(image_steps_.size() == static_cast<size_t>(num_images_));
        const size_t image_steps_bytes = image_steps_.size() * sizeof(int64_t);
        os.write(reinterpret_cast<const char*>(image_steps_.data()),
                 static_cast<std::streamsize>(image_steps_bytes));
        const int32_t mod_frames = static_cast<int32_t>(num_mod_frames_);
        os.write(reinterpret_cast<const char*>(&mod_frames), sizeof(mod_frames));
        if (num_mod_frames_ > 0) {
            os << frame_gates_dev_.cpu() << gate_exp_avg_dev_.cpu() << gate_exp_avg_sq_dev_.cpu();
            assert(gate_steps_.size() == static_cast<size_t>(num_mod_frames_));
            os.write(reinterpret_cast<const char*>(gate_steps_.data()),
                     static_cast<std::streamsize>(gate_steps_.size() * sizeof(int64_t)));
        }
    }

    void BilateralGrid::deserialize(std::istream& is) {
        if (frozen_) {
            throw std::logic_error("BilateralGrid::deserialize: cannot overwrite frozen grid");
        }
        uint32_t magic = 0, version = 0;
        geosun::splat::core::serialization_detail::read_exact(is, &magic, sizeof(magic), "bilateral-grid magic");
        geosun::splat::core::serialization_detail::read_exact(is, &version, sizeof(version), "bilateral-grid version");

        if (magic != CHECKPOINT_MAGIC) {
            throw std::runtime_error("Invalid BilateralGrid checkpoint");
        }
        if (version != CHECKPOINT_VERSION) {
            config_serialization_detail::throw_unsupported_component_version(
                "BilateralGrid", version, CHECKPOINT_VERSION, CHECKPOINT_VERSION);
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

        geosun::splat::core::Tensor grids, moments_a, moments_b;
        is >> grids >> moments_a >> moments_b;

        std::vector<int64_t> last_step(static_cast<size_t>(num_images), 0);
        geosun::splat::core::serialization_detail::read_exact(
            is, last_step.data(), last_step.size() * sizeof(int64_t),
            "bilateral-grid last_step");
        for (const int64_t last : last_step) {
            if (last < 0) {
                throw std::runtime_error("Invalid BilateralGrid checkpoint last_step");
            }
        }
        std::vector<int64_t> image_steps(static_cast<size_t>(num_images), 0);
        geosun::splat::core::serialization_detail::read_exact(
            is, image_steps.data(), image_steps.size() * sizeof(int64_t),
            "bilateral-grid image_steps");
        for (const int64_t img_step : image_steps) {
            if (img_step < 0) {
                throw std::runtime_error("Invalid BilateralGrid checkpoint image_steps");
            }
        }
        int num_mod_frames = 0;
        geosun::splat::core::Tensor mod_gates, mod_avg, mod_avg_sq;
        std::vector<int64_t> mod_steps;
        {
            int32_t mod_frames_raw = 0;
            geosun::splat::core::serialization_detail::read_exact(
                is, &mod_frames_raw, sizeof(mod_frames_raw), "bilateral-grid num_mod_frames");
            if (mod_frames_raw < 0 || mod_frames_raw > 10'000'000) {
                throw std::runtime_error("Invalid BilateralGrid checkpoint num_mod_frames");
            }
            num_mod_frames = static_cast<int>(mod_frames_raw);
            if (num_mod_frames > 0) {
                is >> mod_gates >> mod_avg >> mod_avg_sq;
                const geosun::splat::core::TensorShape mod_shape{static_cast<size_t>(num_mod_frames)};
                if (mod_gates.dtype() != geosun::splat::core::DataType::Float32 || mod_gates.shape() != mod_shape ||
                    mod_avg.dtype() != geosun::splat::core::DataType::Float32 || mod_avg.shape() != mod_shape ||
                    mod_avg_sq.dtype() != geosun::splat::core::DataType::Float32 || mod_avg_sq.shape() != mod_shape) {
                    throw std::runtime_error("Invalid BilateralGrid checkpoint modulation tensor schema");
                }
                mod_steps.assign(static_cast<size_t>(num_mod_frames), 0);
                geosun::splat::core::serialization_detail::read_exact(
                    is, mod_steps.data(), mod_steps.size() * sizeof(int64_t),
                    "bilateral-grid gate_steps");
                for (const int64_t gs : mod_steps) {
                    if (gs < 0) {
                        throw std::runtime_error("Invalid BilateralGrid checkpoint gate_steps");
                    }
                }
            }
        }
        const geosun::splat::core::TensorShape expected_shape{
            static_cast<size_t>(num_images), static_cast<size_t>(channels),
            static_cast<size_t>(grid_guidance), static_cast<size_t>(grid_height), static_cast<size_t>(grid_width)};
        const size_t loaded_slice_elems =
            static_cast<size_t>(channels) * static_cast<size_t>(grid_guidance) *
            static_cast<size_t>(grid_height) * static_cast<size_t>(grid_width);
        const size_t loaded_packed_bytes = joint_adam::packed_bytes(loaded_slice_elems, 8);
        const size_t loaded_bounds_blocks = joint_adam::n_bounds_for_prims(loaded_slice_elems);
        if (grids.dtype() != geosun::splat::core::DataType::Float32 || grids.shape() != expected_shape) {
            throw std::runtime_error("Invalid BilateralGrid checkpoint grids tensor schema");
        }
        grids = grids.cpu().contiguous();

        const geosun::splat::core::TensorShape expected_packed{
            static_cast<size_t>(num_images), loaded_packed_bytes};
        const geosun::splat::core::TensorShape expected_bounds{
            static_cast<size_t>(num_images), loaded_bounds_blocks, size_t{4}};
        if (moments_a.dtype() != geosun::splat::core::DataType::UInt8 || moments_a.shape() != expected_packed ||
            moments_b.dtype() != geosun::splat::core::DataType::Float32 || moments_b.shape() != expected_bounds) {
            throw std::runtime_error("Invalid BilateralGrid quantized moment tensor schema");
        }
        geosun::splat::core::Tensor packed_moments = moments_a.cpu().contiguous();
        geosun::splat::core::Tensor moment_bounds = moments_b.cpu().contiguous();
        const float* const bp = moment_bounds.ptr<float>();
        const size_t total_blocks = static_cast<size_t>(num_images) * loaded_bounds_blocks;
        for (size_t blk = 0; blk < total_blocks; ++blk) {
            const float umin = bp[blk * 4u + 0u];
            const float umax = bp[blk * 4u + 1u];
            const float smin = bp[blk * 4u + 2u];
            const float smax = bp[blk * 4u + 3u];
            if (!std::isfinite(umin) || !std::isfinite(umax) || !(umin <= umax) || !std::isfinite(umax - umin) ||
                !std::isfinite(smin) || !std::isfinite(smax) || !(smin <= smax) || !std::isfinite(smax - smin)) {
                throw std::runtime_error("Invalid BilateralGrid checkpoint: corrupt moment_bounds");
            }
        }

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
        packed_moments_ = std::move(packed_moments);
        moment_bounds_ = std::move(moment_bounds);
        slice_grad_ = std::move(slice_grad);
        slice_grad_zeroed_ = false;
        cell_support_ = {};
        cell_support_valid_ = false;
        init_scratch_ = {};
        tv_temp_buffer_ = std::move(tv_temp_buffer);
        tv_loss_scalar_ = std::move(tv_loss_scalar);
        last_step_ = std::move(last_step);
        image_steps_ = std::move(image_steps);
        num_mod_frames_ = num_mod_frames;
        if (num_mod_frames_ > 0) {
            frame_gates_dev_ = mod_gates.cuda();
            gate_exp_avg_dev_ = mod_avg.cuda();
            gate_exp_avg_sq_dev_ = mod_avg_sq.cuda();
            gate_grad_dev_ = geosun::splat::core::Tensor::zeros(
                {1}, geosun::splat::core::Device::CUDA, geosun::splat::core::DataType::Float32);
            gate_grad_zeroed_ = true;
            gate_steps_ = std::move(mod_steps);
        } else {
            frame_gates_dev_ = {};
            gate_exp_avg_dev_ = {};
            gate_exp_avg_sq_dev_ = {};
            gate_grad_dev_ = {};
            gate_grad_zeroed_ = true;
            gate_steps_.clear();
        }
        allocate_resident_slots();
        if (resident_slot_count_ == num_images_ && num_images_ > 0) {
            const cudaStream_t stream = geosun::splat::core::getCurrentCUDAStream();
            LFS_CUDA_CHECK(cudaMemcpyAsync(
                resident_grids_.data_ptr(), grids_.data_ptr(), resident_grids_.bytes(),
                cudaMemcpyHostToDevice, stream));
            LFS_CUDA_CHECK(cudaMemcpyAsync(
                resident_packed_moments_.data_ptr(), packed_moments_.data_ptr(),
                resident_packed_moments_.bytes(), cudaMemcpyHostToDevice, stream));
            LFS_CUDA_CHECK(cudaMemcpyAsync(
                resident_moment_bounds_.data_ptr(), moment_bounds_.data_ptr(),
                resident_moment_bounds_.bytes(), cudaMemcpyHostToDevice, stream));
            LFS_CUDA_CHECK(cudaStreamSynchronize(stream));
            copy_stream_.reset();
            for (int i = 0; i < num_images_; ++i) {
                slots_[static_cast<size_t>(i)] = {.image = i, .dirty = false, .last_use = 0};
                image_to_slot_[static_cast<size_t>(i)] = i;
            }
            next_free_slot_ = num_images_;
        }
        rebuild_identity_mean();
        if (config_.charbonnier_tv) {
            set_projection_state(identity_mean_);
        } else {
            rebuild_projection_state();
        }
    }

    void BilateralGrid::adopt_checkpoint_state(BilateralGrid& loaded) {
        if (frozen_ || loaded.frozen_) {
            throw std::logic_error("BilateralGrid::adopt_checkpoint_state: cannot adopt into or from frozen grid");
        }
        if (parameterization_ != loaded.parameterization_) {
            throw std::runtime_error(
                std::string("BilateralGrid parameterization mismatch: checkpoint is ") +
                bilateral_grid_parameterization_name(loaded.parameterization_) +
                ", current is " +
                bilateral_grid_parameterization_name(parameterization_));
        }
        std::swap(grids_, loaded.grids_);
        std::swap(packed_moments_, loaded.packed_moments_);
        std::swap(moment_bounds_, loaded.moment_bounds_);
        std::swap(resident_grids_, loaded.resident_grids_);
        std::swap(resident_packed_moments_, loaded.resident_packed_moments_);
        std::swap(resident_moment_bounds_, loaded.resident_moment_bounds_);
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
        std::swap(init_scratch_, loaded.init_scratch_);
        std::swap(cell_support_, loaded.cell_support_);
        std::swap(cell_support_valid_, loaded.cell_support_valid_);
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
        std::swap(num_mod_frames_, loaded.num_mod_frames_);
        std::swap(frame_gates_dev_, loaded.frame_gates_dev_);
        std::swap(gate_exp_avg_dev_, loaded.gate_exp_avg_dev_);
        std::swap(gate_exp_avg_sq_dev_, loaded.gate_exp_avg_sq_dev_);
        std::swap(gate_grad_dev_, loaded.gate_grad_dev_);
        std::swap(gate_grad_zeroed_, loaded.gate_grad_zeroed_);
        std::swap(gate_steps_, loaded.gate_steps_);
    }

} // namespace geosun::splat::training
