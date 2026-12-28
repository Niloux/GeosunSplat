/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "training/partition/visibility_histogram.cuh"

#include "core/cuda_error.hpp"
#include "training/kernels/kernel_stream.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace geosun::splat::training::partition {

    namespace {

        constexpr uint32_t kThreadsPerBlock = 256u;
        constexpr uint32_t kMaxSmemBlocks = 256u;
        constexpr uint32_t kMaxGridBlocks = 512u;

        template <bool UseSharedMem>
        __global__ void accumulate_block_visibility_histogram_kernel(
            const int32_t* __restrict__ median_ids,
            const float* __restrict__ median_depth,
            const int32_t* __restrict__ flatten_ids,
            const int32_t* __restrict__ vis_gids,
            const int32_t* __restrict__ splat_block_id,
            const int64_t n_isects,
            const uint32_t num_splats,
            const uint32_t num_pixels,
            const uint32_t num_blocks,
            const float d_ref,
            const float max_range_m,
            float* __restrict__ out_block_weights,
            uint32_t* __restrict__ out_block_hits,
            uint32_t* __restrict__ out_valid_pixels) {
            extern __shared__ uint32_t smem[];
            float* s_w = nullptr;
            uint32_t* s_hits = nullptr;
            uint32_t* s_valid = nullptr;
            if constexpr (UseSharedMem) {
                s_w = reinterpret_cast<float*>(smem);
                s_hits = reinterpret_cast<uint32_t*>(s_w + num_blocks);
                s_valid = s_hits + num_blocks;
                for (uint32_t i = threadIdx.x; i < num_blocks; i += blockDim.x) {
                    s_w[i] = 0.0f;
                    s_hits[i] = 0u;
                }
                if (threadIdx.x == 0u) {
                    *s_valid = 0u;
                }
                __syncthreads();
            }

            uint32_t local_valid = 0u;
            const uint32_t stride = blockDim.x * gridDim.x;
            for (uint32_t pix = blockIdx.x * blockDim.x + threadIdx.x; pix < num_pixels; pix += stride) {
                const int32_t mid = median_ids[pix];
                if (mid < 0 || static_cast<int64_t>(mid) >= n_isects) {
                    continue;
                }
                const float d = median_depth[pix];
                if (!isfinite(d) || d <= 0.0f || (max_range_m > 0.0f && d > max_range_m)) {
                    continue;
                }
                ++local_valid;
                const int32_t slot = flatten_ids[mid];
                if (slot < 0) {
                    continue;
                }
                const int32_t gid = (vis_gids != nullptr) ? vis_gids[slot] : slot;
                if (gid < 0 || static_cast<uint32_t>(gid) >= num_splats) {
                    continue;
                }
                const int32_t bid = splat_block_id[gid];
                if (bid >= 0 && static_cast<uint32_t>(bid) < num_blocks) {
                    const float ratio = d / d_ref;
                    const float w = 1.0f / (1.0f + ratio * ratio);
                    if constexpr (UseSharedMem) {
                        atomicAdd(&s_w[bid], w);
                        atomicAdd(&s_hits[bid], 1u);
                    } else {
                        atomicAdd(&out_block_weights[bid], w);
                        atomicAdd(&out_block_hits[bid], 1u);
                    }
                }
            }

            if constexpr (UseSharedMem) {
                if (local_valid > 0u) {
                    atomicAdd(s_valid, local_valid);
                }
                __syncthreads();
                for (uint32_t i = threadIdx.x; i < num_blocks; i += blockDim.x) {
                    const uint32_t h = s_hits[i];
                    if (h > 0u) {
                        atomicAdd(&out_block_hits[i], h);
                        const float w = s_w[i];
                        if (w > 0.0f) {
                            atomicAdd(&out_block_weights[i], w);
                        }
                    }
                }
                if (threadIdx.x == 0u) {
                    const uint32_t v = *s_valid;
                    if (v > 0u) {
                        atomicAdd(out_valid_pixels, v);
                    }
                }
            } else {
                if (local_valid > 0u) {
                    atomicAdd(out_valid_pixels, local_valid);
                }
            }
        }

    } // namespace

    void launch_accumulate_block_visibility_histogram(
        const int32_t* const median_ids,
        const float* const median_depth,
        const int32_t* const flatten_ids,
        const int32_t* const vis_gids,
        const int32_t* const splat_block_id,
        const int64_t n_isects,
        const uint32_t num_splats,
        const uint32_t num_pixels,
        const uint32_t num_blocks,
        const float d_ref,
        const float max_range_m,
        float* const out_block_weights,
        uint32_t* const out_block_hits,
        uint32_t* const out_valid_pixels,
        cudaStream_t stream) {
        if (num_pixels == 0u || num_blocks == 0u || num_splats == 0u || n_isects <= 0 ||
            median_ids == nullptr || median_depth == nullptr || flatten_ids == nullptr ||
            splat_block_id == nullptr || out_block_weights == nullptr ||
            out_block_hits == nullptr || out_valid_pixels == nullptr) {
            return;
        }

        const float safe_d_ref = (std::isfinite(d_ref) && d_ref > 1e-4f) ? d_ref : 1.0f;
        const cudaStream_t eff_stream = resolve_stream(stream);
        const uint32_t grid = std::min<uint32_t>(
            (num_pixels + kThreadsPerBlock - 1u) / kThreadsPerBlock,
            kMaxGridBlocks);

        if (num_blocks <= kMaxSmemBlocks) {
            const std::size_t smem_bytes =
                (static_cast<std::size_t>(num_blocks) * 2u + 1u) * sizeof(uint32_t);
            accumulate_block_visibility_histogram_kernel<true>
                <<<grid, kThreadsPerBlock, smem_bytes, eff_stream>>>(
                    median_ids, median_depth, flatten_ids, vis_gids, splat_block_id,
                    n_isects, num_splats, num_pixels, num_blocks,
                    safe_d_ref, max_range_m,
                    out_block_weights, out_block_hits, out_valid_pixels);
        } else {
            accumulate_block_visibility_histogram_kernel<false>
                <<<grid, kThreadsPerBlock, 0u, eff_stream>>>(
                    median_ids, median_depth, flatten_ids, vis_gids, splat_block_id,
                    n_isects, num_splats, num_pixels, num_blocks,
                    safe_d_ref, max_range_m,
                    out_block_weights, out_block_hits, out_valid_pixels);
        }
        LFS_CUDA_CHECK_MSG(cudaGetLastError(), "launch_accumulate_block_visibility_histogram");
    }

} // namespace geosun::splat::training::partition
