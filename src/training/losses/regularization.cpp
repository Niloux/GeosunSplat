/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "regularization.hpp"
#include "training/kernels/regularization.cuh" // LibTorch-free CUDA kernels
#include <format>

namespace geosun::splat::training::losses {

    std::expected<geosun::splat::core::Tensor, std::string> ScaleRegularization::forward(
        const geosun::splat::core::Tensor& scaling_raw,
        geosun::splat::core::Tensor& scaling_raw_grad,
        const Params& params) {
        try {
            if (params.weight <= 0.0f) {
                return geosun::splat::core::Tensor::zeros({1}, geosun::splat::core::Device::CUDA);
            }

            // Validate inputs
            if (scaling_raw.device() != geosun::splat::core::Device::CUDA) {
                return std::unexpected("scaling_raw must be on CUDA device");
            }
            if (scaling_raw_grad.device() != geosun::splat::core::Device::CUDA) {
                return std::unexpected("scaling_raw_grad must be on CUDA device");
            }
            if (scaling_raw.shape() != scaling_raw_grad.shape()) {
                return std::unexpected("scaling_raw and scaling_raw_grad must have same shape");
            }

            size_t n = scaling_raw.numel();
            if (n == 0) {
                return geosun::splat::core::Tensor::zeros({1}, geosun::splat::core::Device::CUDA);
            }

            // Allocate temporary buffers
            size_t num_blocks = std::min((n + 255) / 256, size_t(1024));
            auto temp_buffer = geosun::splat::core::Tensor::empty({num_blocks}, geosun::splat::core::Device::CUDA);
            auto loss_tensor = geosun::splat::core::Tensor::empty({1}, geosun::splat::core::Device::CUDA);

            // Launch LibTorch-free fused kernel with warp reductions
            geosun::splat::training::kernels::launch_fused_scale_regularization(
                scaling_raw.ptr<float>(),
                scaling_raw_grad.ptr<float>(),
                loss_tensor.ptr<float>(),
                temp_buffer.ptr<float>(),
                n,
                params.weight,
                nullptr);

            // NO .item<float>() - keep on GPU!
            return loss_tensor;

        } catch (const std::exception& e) {
            return std::unexpected(std::format("Error in ScaleRegularization::forward: {}", e.what()));
        }
    }

    std::expected<geosun::splat::core::Tensor, std::string> ScaleRegularization::forward_loss_only(
        const geosun::splat::core::Tensor& scaling_raw,
        const Params& params) {
        try {
            if (params.weight <= 0.0f) {
                return geosun::splat::core::Tensor::zeros({1}, geosun::splat::core::Device::CUDA);
            }
            if (scaling_raw.device() != geosun::splat::core::Device::CUDA) {
                return std::unexpected("scaling_raw must be on CUDA device");
            }

            size_t n = scaling_raw.numel();
            if (n == 0) {
                return geosun::splat::core::Tensor::zeros({1}, geosun::splat::core::Device::CUDA);
            }

            size_t num_blocks = std::min((n + 255) / 256, size_t(1024));
            auto temp_buffer = geosun::splat::core::Tensor::empty({num_blocks}, geosun::splat::core::Device::CUDA);
            auto loss_tensor = geosun::splat::core::Tensor::empty({1}, geosun::splat::core::Device::CUDA);

            geosun::splat::training::kernels::launch_fused_scale_regularization(
                scaling_raw.ptr<float>(),
                nullptr,
                loss_tensor.ptr<float>(),
                temp_buffer.ptr<float>(),
                n,
                params.weight,
                nullptr);

            return loss_tensor;
        } catch (const std::exception& e) {
            return std::unexpected(std::format("Error in ScaleRegularization::forward_loss_only: {}", e.what()));
        }
    }

    std::expected<geosun::splat::core::Tensor, std::string> OpacityRegularization::forward(
        const geosun::splat::core::Tensor& opacity_raw,
        geosun::splat::core::Tensor& opacity_raw_grad,
        const Params& params) {
        try {
            if (params.weight <= 0.0f) {
                return geosun::splat::core::Tensor::zeros({1}, geosun::splat::core::Device::CUDA);
            }

            // Validate inputs
            if (opacity_raw.device() != geosun::splat::core::Device::CUDA) {
                return std::unexpected("opacity_raw must be on CUDA device");
            }
            if (opacity_raw_grad.device() != geosun::splat::core::Device::CUDA) {
                return std::unexpected("opacity_raw_grad must be on CUDA device");
            }
            if (opacity_raw.shape() != opacity_raw_grad.shape()) {
                return std::unexpected("opacity_raw and opacity_raw_grad must have same shape");
            }

            size_t n = opacity_raw.numel();
            if (n == 0) {
                return geosun::splat::core::Tensor::zeros({1}, geosun::splat::core::Device::CUDA);
            }

            // Allocate temporary buffers
            size_t num_blocks = std::min((n + 255) / 256, size_t(1024));
            auto temp_buffer = geosun::splat::core::Tensor::empty({num_blocks}, geosun::splat::core::Device::CUDA);
            auto loss_tensor = geosun::splat::core::Tensor::empty({1}, geosun::splat::core::Device::CUDA);

            // Launch LibTorch-free fused kernel with warp reductions
            geosun::splat::training::kernels::launch_fused_opacity_regularization(
                opacity_raw.ptr<float>(),
                opacity_raw_grad.ptr<float>(),
                loss_tensor.ptr<float>(),
                temp_buffer.ptr<float>(),
                n,
                params.weight,
                nullptr);

            // NO .item<float>() - keep on GPU!
            return loss_tensor;

        } catch (const std::exception& e) {
            return std::unexpected(std::format("Error in OpacityRegularization::forward: {}", e.what()));
        }
    }

    std::expected<geosun::splat::core::Tensor, std::string> OpacityRegularization::forward_loss_only(
        const geosun::splat::core::Tensor& opacity_raw,
        const Params& params) {
        try {
            if (params.weight <= 0.0f) {
                return geosun::splat::core::Tensor::zeros({1}, geosun::splat::core::Device::CUDA);
            }
            if (opacity_raw.device() != geosun::splat::core::Device::CUDA) {
                return std::unexpected("opacity_raw must be on CUDA device");
            }

            size_t n = opacity_raw.numel();
            if (n == 0) {
                return geosun::splat::core::Tensor::zeros({1}, geosun::splat::core::Device::CUDA);
            }

            size_t num_blocks = std::min((n + 255) / 256, size_t(1024));
            auto temp_buffer = geosun::splat::core::Tensor::empty({num_blocks}, geosun::splat::core::Device::CUDA);
            auto loss_tensor = geosun::splat::core::Tensor::empty({1}, geosun::splat::core::Device::CUDA);

            geosun::splat::training::kernels::launch_fused_opacity_regularization(
                opacity_raw.ptr<float>(),
                nullptr,
                loss_tensor.ptr<float>(),
                temp_buffer.ptr<float>(),
                n,
                params.weight,
                nullptr);

            return loss_tensor;
        } catch (const std::exception& e) {
            return std::unexpected(std::format("Error in OpacityRegularization::forward_loss_only: {}", e.what()));
        }
    }

} // namespace geosun::splat::training::losses
