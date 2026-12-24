/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "mask_loss.hpp"

#include "core/assert.hpp"
#include "training/kernels/mask_preprocess.hpp"

#include <cmath>

namespace geosun::splat::training::losses {

    void MaskPreprocessWorkspace::ensure_size(const size_t H, const size_t W) {
        if (H == 0 || W == 0) {
            return;
        }
        if (allocated_h == H && allocated_w == W &&
            photometric_weight.is_valid() && grad_alpha.is_valid() &&
            loss_scalar.is_valid() && reduce_temp.is_valid()) {
            return;
        }
        photometric_weight = geosun::splat::core::Tensor::empty(
            {H, W}, geosun::splat::core::Device::CUDA, geosun::splat::core::DataType::Float32);
        grad_alpha = geosun::splat::core::Tensor::empty(
            {H, W}, geosun::splat::core::Device::CUDA, geosun::splat::core::DataType::Float32);
        loss_scalar = geosun::splat::core::Tensor::empty(
            {1}, geosun::splat::core::Device::CUDA, geosun::splat::core::DataType::Float32);
        reduce_temp = geosun::splat::core::Tensor::empty(
            {1024}, geosun::splat::core::Device::CUDA, geosun::splat::core::DataType::Float32);
        allocated_h = H;
        allocated_w = W;
    }

    namespace {

        [[nodiscard]] std::pair<size_t, size_t> hw2(const geosun::splat::core::Tensor& t) {
            LFS_ASSERT_MSG(t.is_valid() && t.ndim() == 2, "mask preprocess expects 2D tensor");
            return {t.shape()[0], t.shape()[1]};
        }

        [[nodiscard]] const float* roi_ptr_or_null(const geosun::splat::core::Tensor& roi) {
            if (!roi.is_valid() || roi.numel() == 0) {
                return nullptr;
            }
            LFS_ASSERT_MSG(roi.dtype() == geosun::splat::core::DataType::Float32, "ROI must be Float32");
            return roi.ptr<float>();
        }

    } // namespace

    geosun::splat::core::Tensor fuse_photometric_mask_weight(
        MaskPreprocessWorkspace& ws,
        const geosun::splat::core::Tensor& user_mask,
        const geosun::splat::core::Tensor& roi_weight,
        const bool segment_and_ignore,
        const bool require_float) {
        if (!user_mask.is_valid() || user_mask.numel() == 0) {
            return roi_weight;
        }

        LFS_ASSERT_MSG(user_mask.ndim() == 2, "photometric mask must be 2D");
        LFS_ASSERT_MSG(
            user_mask.device() == geosun::splat::core::Device::CUDA,
            "photometric mask must be CUDA");
        LFS_ASSERT_MSG(
            user_mask.dtype() == geosun::splat::core::DataType::Float32 ||
                user_mask.dtype() == geosun::splat::core::DataType::UInt8 ||
                user_mask.dtype() == geosun::splat::core::DataType::Bool,
            "photometric mask dtype must be Float32, UInt8, or Bool");

        const auto [H, W] = hw2(user_mask);
        if (roi_weight.is_valid()) {
            LFS_ASSERT_MSG(
                roi_weight.ndim() == 2 &&
                    roi_weight.shape()[0] == H &&
                    roi_weight.shape()[1] == W,
                "ROI weight shape must match mask");
            LFS_ASSERT_MSG(
                roi_weight.dtype() == geosun::splat::core::DataType::Float32,
                "ROI weight must be Float32");
        }

        // No user remap + no ROI: return original (UInt8 ok for masked SSIM).
        if (!segment_and_ignore && !roi_weight.is_valid() &&
            (!require_float || user_mask.dtype() == geosun::splat::core::DataType::Float32)) {
            return user_mask;
        }

        ws.ensure_size(H, W);
        const auto mode = segment_and_ignore
                              ? geosun::splat::training::kernels::MaskPhotoMode::SegmentAndIgnore
                              : geosun::splat::training::kernels::MaskPhotoMode::BinaryGt0;
        const float* roi = roi_ptr_or_null(roi_weight);

        if (user_mask.dtype() == geosun::splat::core::DataType::Float32) {
            geosun::splat::training::kernels::launch_fuse_photometric_mask_weight_f32(
                user_mask.ptr<float>(),
                roi,
                ws.photometric_weight.ptr<float>(),
                static_cast<int>(H),
                static_cast<int>(W),
                mode);
        } else {
            // Bool is stored as uint8 in this codebase for dense masks.
            geosun::splat::training::kernels::launch_fuse_photometric_mask_weight_u8(
                user_mask.ptr<uint8_t>(),
                roi,
                ws.photometric_weight.ptr<float>(),
                static_cast<int>(H),
                static_cast<int>(W),
                mode);
        }
        return ws.photometric_weight;
    }

    geosun::splat::core::Tensor fuse_photometric_mask_and_structure_weight(
        MaskPreprocessWorkspace& ws,
        const geosun::splat::core::Tensor& user_mask,
        const geosun::splat::core::Tensor& roi_weight,
        const geosun::splat::core::Tensor& structure_map,
        geosun::splat::core::Tensor& struct_out,
        const bool segment_and_ignore,
        const float structure_gain) {
        LFS_ASSERT_MSG(user_mask.is_valid() && user_mask.ndim() == 2 &&
                           user_mask.device() == geosun::splat::core::Device::CUDA,
                       "fused mask+structure requires valid 2D CUDA user_mask");
        LFS_ASSERT_MSG(structure_map.is_valid() && structure_map.ndim() == 2 &&
                           structure_map.device() == geosun::splat::core::Device::CUDA &&
                           structure_map.shape() == user_mask.shape(),
                       "fused mask+structure requires matching 2D CUDA structure_map");
        LFS_ASSERT_MSG(structure_map.dtype() == geosun::splat::core::DataType::UInt8 ||
                           structure_map.dtype() == geosun::splat::core::DataType::Float32,
                       "fused mask+structure structure_map must be UInt8 or Float32");
        LFS_ASSERT_MSG(std::isfinite(structure_gain) && structure_gain >= 0.0f && structure_gain <= 4.0f,
                       "fused mask+structure structure_gain must be finite and in [0, 4]");

        const auto [H, W] = hw2(user_mask);
        if (roi_weight.is_valid()) {
            LFS_ASSERT_MSG(roi_weight.device() == geosun::splat::core::Device::CUDA &&
                               roi_weight.ndim() == 2 && roi_weight.shape()[0] == H && roi_weight.shape()[1] == W &&
                               roi_weight.dtype() == geosun::splat::core::DataType::Float32,
                           "ROI weight device/shape/dtype mismatch");
        }

        ws.ensure_size(H, W);
        const geosun::splat::core::TensorShape out_shape{H, W};
        if (!struct_out.is_valid() || struct_out.device() != geosun::splat::core::Device::CUDA ||
            struct_out.dtype() != geosun::splat::core::DataType::Float32 ||
            struct_out.shape() != out_shape || !struct_out.is_contiguous()) {
            struct_out = geosun::splat::core::Tensor::empty(
                out_shape, geosun::splat::core::Device::CUDA, geosun::splat::core::DataType::Float32);
        }

        const cudaStream_t stream = geosun::splat::core::getCurrentCUDAStream();
        const auto mask_c = user_mask.is_contiguous() ? user_mask : user_mask.contiguous();
        const auto struct_c = structure_map.is_contiguous() ? structure_map : structure_map.contiguous();
        const auto roi_c = (roi_weight.is_valid() && !roi_weight.is_contiguous()) ? roi_weight.contiguous() : roi_weight;
        mask_c.sync_to_stream(stream);
        struct_c.sync_to_stream(stream);
        if (roi_c.is_valid()) {
            roi_c.sync_to_stream(stream);
        }
        const float* roi = roi_ptr_or_null(roi_c);
        const auto mode = segment_and_ignore
                              ? geosun::splat::training::kernels::MaskPhotoMode::SegmentAndIgnore
                              : geosun::splat::training::kernels::MaskPhotoMode::BinaryGt0;
        const bool struct_is_u8 = (struct_c.dtype() == geosun::splat::core::DataType::UInt8);
        const void* const struct_ptr =
            struct_is_u8 ? static_cast<const void*>(struct_c.ptr<uint8_t>())
                         : static_cast<const void*>(struct_c.ptr<float>());

        if (mask_c.dtype() == geosun::splat::core::DataType::Float32) {
            geosun::splat::training::kernels::launch_fuse_photometric_mask_and_structure_weight_f32(
                mask_c.ptr<float>(), roi, struct_ptr, struct_is_u8,
                ws.photometric_weight.ptr<float>(), struct_out.ptr<float>(),
                static_cast<int>(H), static_cast<int>(W), mode, structure_gain, stream);
        } else {
            LFS_ASSERT_MSG(mask_c.dtype() == geosun::splat::core::DataType::UInt8 ||
                               mask_c.dtype() == geosun::splat::core::DataType::Bool,
                           "photometric mask dtype must be Float32, UInt8, or Bool");
            geosun::splat::training::kernels::launch_fuse_photometric_mask_and_structure_weight_u8(
                mask_c.ptr<uint8_t>(), roi, struct_ptr, struct_is_u8,
                ws.photometric_weight.ptr<float>(), struct_out.ptr<float>(),
                static_cast<int>(H), static_cast<int>(W), mode, structure_gain, stream);
        }
        ws.photometric_weight.set_stream(stream);
        struct_out.set_stream(stream);
        return ws.photometric_weight;
    }

    MaskOpacityPenalty fuse_mask_opacity_penalty(
        MaskPreprocessWorkspace& ws,
        const geosun::splat::core::Tensor& alpha,
        const geosun::splat::core::Tensor& mask_raw,
        const geosun::splat::core::Tensor& roi_weight,
        const float power,
        const float scale,
        const bool segment_and_ignore,
        const bool log_barrier,
        const float solid_scale,
        const geosun::splat::core::Tensor& solid_override_mask) {
        LFS_ASSERT_MSG(alpha.is_valid() && mask_raw.is_valid(), "opacity penalty inputs");
        LFS_ASSERT_MSG(alpha.dtype() == geosun::splat::core::DataType::Float32, "alpha must be Float32");
        LFS_ASSERT_MSG(alpha.ndim() == 2 && mask_raw.ndim() == 2, "opacity penalty expects 2D");
        LFS_ASSERT_MSG(alpha.shape() == mask_raw.shape(), "alpha/mask shape mismatch");
        LFS_ASSERT_MSG(std::isfinite(scale) && scale >= 0.0f, "scale must be finite >= 0");
        LFS_ASSERT_MSG(std::isfinite(solid_scale) && solid_scale >= 0.0f, "solid_scale must be finite >= 0");
        LFS_ASSERT_MSG(std::isfinite(power), "power must be finite");

        const auto [H, W] = hw2(alpha);
        if (roi_weight.is_valid()) {
            LFS_ASSERT_MSG(
                roi_weight.dtype() == geosun::splat::core::DataType::Float32 &&
                    roi_weight.shape() == alpha.shape(),
                "ROI must match alpha");
        }
        const uint8_t* solid_ptr = nullptr;
        if (solid_override_mask.is_valid() && solid_override_mask.numel() > 0) {
            LFS_ASSERT_MSG(
                solid_override_mask.device() == geosun::splat::core::Device::CUDA &&
                    solid_override_mask.dtype() == geosun::splat::core::DataType::UInt8 &&
                    solid_override_mask.ndim() == 2 &&
                    solid_override_mask.shape() == alpha.shape() &&
                    solid_override_mask.is_contiguous(),
                "solid_override_mask must be contiguous CUDA UInt8 [H,W]");
            solid_ptr = solid_override_mask.ptr<uint8_t>();
        }

        ws.ensure_size(H, W);
        const auto mode = segment_and_ignore
                              ? geosun::splat::training::kernels::MaskOpacityMode::SegmentAndIgnore
                              : geosun::splat::training::kernels::MaskOpacityMode::BinaryGt0;
        const float* roi = roi_ptr_or_null(roi_weight);

        if (mask_raw.dtype() == geosun::splat::core::DataType::Float32) {
            geosun::splat::training::kernels::launch_fuse_mask_opacity_penalty_f32(
                alpha.ptr<float>(),
                mask_raw.ptr<float>(),
                roi,
                ws.grad_alpha.ptr<float>(),
                ws.reduce_temp.ptr<float>(),
                ws.loss_scalar.ptr<float>(),
                static_cast<int>(H),
                static_cast<int>(W),
                power,
                scale,
                mode,
                nullptr,
                log_barrier,
                solid_scale,
                solid_ptr);
        } else {
            LFS_ASSERT_MSG(
                mask_raw.dtype() == geosun::splat::core::DataType::UInt8 ||
                    mask_raw.dtype() == geosun::splat::core::DataType::Bool,
                "mask dtype");
            geosun::splat::training::kernels::launch_fuse_mask_opacity_penalty_u8(
                alpha.ptr<float>(),
                mask_raw.ptr<uint8_t>(),
                roi,
                ws.grad_alpha.ptr<float>(),
                ws.reduce_temp.ptr<float>(),
                ws.loss_scalar.ptr<float>(),
                static_cast<int>(H),
                static_cast<int>(W),
                power,
                scale,
                mode,
                nullptr,
                log_barrier,
                solid_scale,
                solid_ptr);
        }

        return MaskOpacityPenalty{
            .loss = ws.loss_scalar,
            .grad_alpha = ws.grad_alpha};
    }

    MaskOpacityPenalty fuse_alpha_consistent(
        MaskPreprocessWorkspace& ws,
        const geosun::splat::core::Tensor& alpha,
        const geosun::splat::core::Tensor& mask,
        const geosun::splat::core::Tensor& roi_weight,
        const float weight) {
        LFS_ASSERT_MSG(alpha.is_valid() && mask.is_valid(), "alpha consistent inputs");
        LFS_ASSERT_MSG(alpha.dtype() == geosun::splat::core::DataType::Float32, "alpha must be Float32");
        LFS_ASSERT_MSG(alpha.ndim() == 2 && mask.ndim() == 2, "alpha consistent expects 2D");
        LFS_ASSERT_MSG(alpha.shape() == mask.shape(), "alpha/mask shape mismatch");
        LFS_ASSERT_MSG(std::isfinite(weight), "weight must be finite");

        const auto [H, W] = hw2(alpha);
        if (roi_weight.is_valid()) {
            LFS_ASSERT_MSG(
                roi_weight.dtype() == geosun::splat::core::DataType::Float32 &&
                    roi_weight.shape() == alpha.shape(),
                "ROI must match alpha");
        }

        ws.ensure_size(H, W);
        const float* roi = roi_ptr_or_null(roi_weight);

        if (mask.dtype() == geosun::splat::core::DataType::Float32) {
            geosun::splat::training::kernels::launch_fuse_alpha_consistent_f32(
                alpha.ptr<float>(),
                mask.ptr<float>(),
                roi,
                ws.grad_alpha.ptr<float>(),
                ws.reduce_temp.ptr<float>(),
                ws.loss_scalar.ptr<float>(),
                static_cast<int>(H),
                static_cast<int>(W),
                weight);
        } else {
            LFS_ASSERT_MSG(
                mask.dtype() == geosun::splat::core::DataType::UInt8 ||
                    mask.dtype() == geosun::splat::core::DataType::Bool,
                "mask dtype");
            geosun::splat::training::kernels::launch_fuse_alpha_consistent_u8(
                alpha.ptr<float>(),
                mask.ptr<uint8_t>(),
                roi,
                ws.grad_alpha.ptr<float>(),
                ws.reduce_temp.ptr<float>(),
                ws.loss_scalar.ptr<float>(),
                static_cast<int>(H),
                static_cast<int>(W),
                weight);
        }

        return MaskOpacityPenalty{
            .loss = ws.loss_scalar,
            .grad_alpha = ws.grad_alpha};
    }

} // namespace geosun::splat::training::losses
