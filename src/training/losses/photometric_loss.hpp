/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/tensor.hpp"
#include "training/kernels/ssim.cuh"
#include <expected>
#include <string>

namespace geosun::splat::training::losses {

    /**
     * @brief Photometric loss combining L1 and SSIM with manual gradient computation
     *
     * Loss = (1 - lambda_dssim) * L1 + lambda_dssim * (1 - SSIM)
     *
     * This is a libtorch-free implementation that wraps the existing CUDA SSIM kernels.
     * Pre-allocates SSIM workspace to avoid per-frame allocation overhead.
     */
    struct PhotometricLoss {
        struct Params {
            float lambda_dssim; ///< Weight for D-SSIM term (0.0 = pure L1, 1.0 = pure SSIM)
        };

        struct Context {
            geosun::splat::core::Tensor loss_tensor; ///< [1] scalar loss on GPU (avoid sync!)
            geosun::splat::core::Tensor grad_image;  ///< [H, W, C] gradient w.r.t. rendered image
        };

        /**
         * @brief Compute photometric loss and gradient
         * @param rendered [H, W, C] rendered image
         * @param gt_image [H, W, C] ground truth image
         * @param params Loss parameters
         * @return (loss_tensor, context) or error - loss stays on GPU!
         */
        std::expected<std::pair<geosun::splat::core::Tensor, Context>, std::string> forward(
            const geosun::splat::core::Tensor& rendered,
            const geosun::splat::core::Tensor& gt_image,
            const Params& params);

        // fused / pure-SSIM / decoupled / masked variants share one arena.
        [[nodiscard]] kernels::LossWorkspaceArena& arena() { return arena_; }
        [[nodiscard]] const kernels::LossWorkspaceArena& arena() const { return arena_; }

        const kernels::FusedL1SSIMWorkspace& fused_workspace() const { return arena_.fused(); }
        const kernels::SSIMWorkspace& ssim_workspace() const { return arena_.pure_ssim(); }

    private:
        // Shared grow-only storage for mutually-exclusive L1+SSIM workspaces.
        geosun::splat::training::kernels::LossWorkspaceArena arena_;

        // Pre-allocated buffers for pure-L1 path (lambda_dssim == 0)
        geosun::splat::core::Tensor grad_buffer_;         // Reusable gradient buffer [N, C, H, W]
        geosun::splat::core::Tensor loss_scalar_;         // Reusable scalar loss [1]
        geosun::splat::core::Tensor l1_reduction_buffer_; // Reusable L1 reduction buffer [num_blocks]
        std::vector<size_t> allocated_shape_;   // Track allocated shape
        size_t allocated_num_blocks_ = 0;       // Track allocated reduction buffer size

        // Ensure buffers are sized correctly (only reallocates if shape/size changed)
        void ensure_buffers(const std::vector<size_t>& shape, size_t num_blocks);
    };

} // namespace geosun::splat::training::losses
