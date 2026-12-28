/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/tensor.hpp"

#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

namespace geosun::splat::training::kernels {

    /// Device scratch launch_morton_permutation uses for n Gaussians.
    [[nodiscard]] std::size_t morton_permutation_scratch_bytes(std::size_t n);

    /// 30-bit Morton argsort of [N, 3] CUDA float means. Returns Int64 [N]
    /// permutation such that dest[i] <- src[perm[i]]. Works in `scratch` when
    /// it holds morton_permutation_scratch_bytes(N), otherwise allocates it.
    [[nodiscard]] geosun::splat::core::Tensor launch_morton_permutation(
        const geosun::splat::core::Tensor& means,
        cudaStream_t stream = nullptr,
        void* scratch = nullptr,
        std::size_t scratch_bytes = 0);

    /// Decode joint packed rows under source block bounds, write dest packed
    /// with freshly reduced dest-block bounds. src/dst packed must not alias.
    /// `n_prims` is the destination row count; `src_n_prims` defaults to
    /// `n_prims` (square permutation) and can be larger for compaction gathers.
    void launch_joint_permute_contiguous(
        const std::uint8_t* src_packed,
        const float* src_bounds,
        std::uint8_t* dst_packed,
        float* dst_bounds,
        const std::int64_t* perm,
        int n_prims,
        int n_attr,
        int bits,
        cudaStream_t stream = nullptr,
        int src_n_prims = -1);

    /// Same for float4-swizzled SH moment cells (8-bit joint).
    void launch_joint_permute_shN(
        const std::uint8_t* src_packed,
        const float* src_bounds,
        std::uint8_t* dst_packed,
        float* dst_bounds,
        const std::int64_t* perm,
        int n_prims,
        int slots_per_primitive,
        int bits,
        cudaStream_t stream = nullptr);

    /// launch_joint_permute_shN without a second full moment array: the new
    /// block bounds go to dst_bounds, then the moments are re-encoded in slot
    /// groups that fit group_scratch and copied back into `packed` in place.
    /// The caller installs dst_bounds after the call. Same bytes as the
    /// one-shot launch.
    void launch_joint_permute_shN_grouped(
        std::uint8_t* packed,
        const float* src_bounds,
        float* dst_bounds,
        const std::int64_t* perm,
        int n_prims,
        int slots_per_primitive,
        int bits,
        std::uint8_t* group_scratch,
        std::size_t group_scratch_bytes,
        cudaStream_t stream = nullptr);

} // namespace geosun::splat::training::kernels
