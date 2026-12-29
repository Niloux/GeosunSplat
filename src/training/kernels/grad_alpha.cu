/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/cuda_error.hpp"
#include "grad_alpha.hpp"
#include <cmath>
#include <cstdint>

#include "kernel_stream.hpp"

namespace geosun::splat::training::kernels {

    namespace {
        constexpr int kThreadsPerBlock = 256;

        [[nodiscard]] inline unsigned int num_blocks_1d(const int64_t total) {
            return static_cast<unsigned int>((total + kThreadsPerBlock - 1) / kThreadsPerBlock);
        }
    } // namespace

    // ==================== Gradient Accumulation ====================
    // Simple element-wise addition: dst += src
    __global__ void grad_accumulate_kernel(
        float* __restrict__ dst,
        const float* __restrict__ src,
        int64_t n_elements) {
        int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (idx >= n_elements)
            return;

        dst[idx] += src[idx];
    }

    void launch_grad_accumulate(
        float* dst,
        const float* src,
        int64_t n_elements,
        cudaStream_t stream) {
        stream = resolve_stream(stream);
        const unsigned int blocks = num_blocks_1d(n_elements);
        grad_accumulate_kernel<<<blocks, kThreadsPerBlock, 0, stream>>>(
            dst, src, n_elements);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.grad_alpha.grad_accumulate");
    }

    // ==================== Gradient Norm Accumulate ====================
    // Computes ||grad_means[i]||_2 and adds to densification_info[i]
    __global__ void grad_norm_accumulate_kernel(
        float* __restrict__ densification_info, // [N]
        const float* __restrict__ grad_means,   // [N, 3]
        int64_t N) {
        int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (idx >= N)
            return;

        // Load gradient components
        int64_t base = idx * 3;
        float gx = grad_means[base + 0];
        float gy = grad_means[base + 1];
        float gz = grad_means[base + 2];

        // Compute L2 norm
        float norm = sqrtf(gx * gx + gy * gy + gz * gz);

        // Add to densification info
        densification_info[idx] += norm;
    }

    void launch_grad_norm_accumulate(
        float* densification_info,
        const float* grad_means,
        int64_t N,
        cudaStream_t stream) {
        stream = resolve_stream(stream);
        const unsigned int blocks = num_blocks_1d(N);
        grad_norm_accumulate_kernel<<<blocks, kThreadsPerBlock, 0, stream>>>(
            densification_info, grad_means, N);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.grad_alpha.grad_norm_accumulate");
    }

    __global__ void gather_loss_scalars_kernel(const LossScalarGatherArgs args, float* __restrict__ dst) {
        const int i = static_cast<int>(threadIdx.x);
        if (i < args.count) {
            const float* const p = args.ptrs[i];
            dst[i] = (p != nullptr) ? *p : args.defaults[i];
        }
    }

    void launch_gather_loss_scalars(
        const LossScalarGatherArgs& args,
        float* dst_device,
        cudaStream_t stream) {
        if (args.count <= 0 || dst_device == nullptr)
            return;
        stream = resolve_stream(stream);
        gather_loss_scalars_kernel<<<1, 32, 0, stream>>>(args, dst_device);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.grad_alpha.gather_loss_scalars");
    }

    __global__ void add_two_buffers_vec4_kernel(
        const float4* __restrict__ a,
        const float4* __restrict__ b,
        float4* __restrict__ dst,
        const int64_t n4) {
        const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (idx >= n4)
            return;
        const float4 va = a[idx];
        const float4 vb = b[idx];
        dst[idx] = make_float4(va.x + vb.x, va.y + vb.y, va.z + vb.z, va.w + vb.w);
    }

    __global__ void add_two_buffers_kernel(
        const float* __restrict__ a,
        const float* __restrict__ b,
        float* __restrict__ dst,
        const int64_t n) {
        const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (idx >= n)
            return;
        dst[idx] = a[idx] + b[idx];
    }

    void launch_add_two_buffers(
        const float* a,
        const float* b,
        float* dst,
        const int64_t n_elements,
        cudaStream_t stream) {
        if (n_elements <= 0)
            return;
        stream = resolve_stream(stream);
        const bool aligned16 =
            ((reinterpret_cast<uintptr_t>(a) | reinterpret_cast<uintptr_t>(b) |
              reinterpret_cast<uintptr_t>(dst)) & 15u) == 0u;
        if (aligned16 && (n_elements & 3) == 0) {
            const int64_t n4 = n_elements >> 2;
            add_two_buffers_vec4_kernel<<<num_blocks_1d(n4), kThreadsPerBlock, 0, stream>>>(
                reinterpret_cast<const float4*>(a),
                reinterpret_cast<const float4*>(b),
                reinterpret_cast<float4*>(dst),
                n4);
        } else {
            add_two_buffers_kernel<<<num_blocks_1d(n_elements), kThreadsPerBlock, 0, stream>>>(
                a, b, dst, n_elements);
        }
        LFS_CUDA_LAUNCH_CHECK(stream, "training.grad_alpha.add_two_buffers");
    }

} // namespace geosun::splat::training::kernels
