/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

namespace geosun::splat::training::kernels {

    /**
     * @brief Add gradients from src to dst buffer (dst += src)
     *
     * Simple element-wise addition for gradient accumulation.
     * Both buffers must have the same number of elements.
     *
     * @param dst Destination gradient buffer, modified in-place
     * @param src Source gradient buffer
     * @param n_elements Total number of float elements
     * @param stream CUDA stream
     */
    void launch_grad_accumulate(
        float* dst,
        const float* src,
        int64_t n_elements,
        cudaStream_t stream = nullptr);

    /**
     * @brief Compute L2 norm of each row and add to destination buffer
     *
     * For each Gaussian, computes ||grad_means[i]||_2 and adds it to densification_info[i].
     * This avoids allocating a temporary tensor for the norm result.
     *
     * @param densification_info Destination buffer [N], modified in-place (adds norm)
     * @param grad_means Source gradient buffer [N, 3]
     * @param N Number of Gaussians
     * @param stream CUDA stream
     */
    void launch_grad_norm_accumulate(
        float* densification_info,
        const float* grad_means,
        int64_t N,
        cudaStream_t stream = nullptr);

    struct LossScalarGatherArgs {
        static constexpr int kMaxScalars = 16;
        const float* ptrs[kMaxScalars]{};
        float defaults[kMaxScalars]{};
        int count = 0;
    };

    // Gather up to 16 device scalar floats into a contiguous device buffer in 1 launch.
    void launch_gather_loss_scalars(
        const LossScalarGatherArgs& args,
        float* dst_device,
        cudaStream_t stream = nullptr);

    // Out-of-place element-wise sum: dst[i] = a[i] + b[i] (replaces DtoD copy + add_).
    void launch_add_two_buffers(
        const float* a,
        const float* b,
        float* dst,
        int64_t n_elements,
        cudaStream_t stream = nullptr);

} // namespace geosun::splat::training::kernels
