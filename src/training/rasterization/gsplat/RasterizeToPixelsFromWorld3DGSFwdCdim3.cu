/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "RasterizeToPixelsFromWorld3DGSFwdImpl.cuh"

namespace gsplat_lfs {

    __global__ void classify_splitk_tiles_kernel(
        const uint32_t n_tiles,
        const int32_t* __restrict__ tile_offsets,
        const int32_t* __restrict__ tile_order,
        const bool* __restrict__ masks,
        const uint32_t* __restrict__ tile_sub_masks,
        SplitKLayout layout) {
        __shared__ int32_t s_tile_id[256];
        __shared__ int32_t s_start[256];
        __shared__ int32_t s_end[256];
        __shared__ uint8_t s_heavy[256];
        __shared__ uint32_t s_total_chunks;
        __shared__ uint32_t s_heavy_count;
        __shared__ uint32_t s_stop;

        const uint32_t t = threadIdx.x;
        if (t == 0u) {
            s_total_chunks = 0u;
            s_heavy_count = 0u;
            s_stop = 0u;
        }
        __syncthreads();

        for (uint32_t base = 0; base < n_tiles; base += 256u) {
            const uint32_t rank = base + t;
            uint8_t heavy = 0u;
            int32_t tid = 0;
            int32_t r0 = 0;
            int32_t r1 = 0;
            if (rank < n_tiles) {
                tid = (tile_order != nullptr) ? tile_order[rank] : static_cast<int32_t>(rank);
                r0 = tile_offsets[tid];
                r1 = tile_offsets[tid + 1];
                const int32_t cnt = r1 - r0;
                const bool live_tile =
                    (masks == nullptr || masks[tid]) &&
                    (tile_sub_masks == nullptr || tile_sub_masks[tid] != 0u);
                if (live_tile && cnt > static_cast<int32_t>(kSplitKThreshold)) {
                    heavy = 1u;
                }
            }
            s_tile_id[t] = tid;
            s_start[t] = r0;
            s_end[t] = r1;
            s_heavy[t] = heavy;
            if (!__syncthreads_or(heavy != 0u)) {
                if (tile_order != nullptr)
                    break;
                continue;
            }
            if (t == 0u) {
                const uint32_t limit = min(256u, n_tiles - base);
                for (uint32_t k = 0u; k < limit; ++k) {
                    if (!s_heavy[k])
                        continue;
                    if (s_heavy_count >= layout.max_heavy) {
                        s_stop = 1u;
                        break;
                    }
                    const int32_t cnt = s_end[k] - s_start[k];
                    const uint32_t K = min(
                        kSplitKMaxChunksPerTile,
                        (static_cast<uint32_t>(cnt) + kSplitKChunkSize - 1u) / kSplitKChunkSize);
                    if (K < 2u)
                        continue;
                    if (s_total_chunks + K > layout.max_chunks) {
                        continue;
                    }
                    const uint32_t hi = s_heavy_count++;
                    const uint32_t cb = s_total_chunks;
                    const int32_t stride = (cnt + static_cast<int32_t>(K) - 1) / static_cast<int32_t>(K);
                    layout.heavy_tiles[hi] = SplitKHeavyTile{
                        s_tile_id[k], s_start[k], s_end[k],
                        static_cast<int32_t>(cb), static_cast<int32_t>(K), stride};
                    layout.tile_is_split[s_tile_id[k]] = 1u;
                    for (uint32_t c = 0u; c < K; ++c) {
                        layout.work_items[cb + c] = SplitKWorkItem{
                            static_cast<int32_t>(hi), static_cast<int32_t>(c)};
                    }
                    s_total_chunks += K;
                }
            }
            __syncthreads();
            if (s_stop != 0u)
                break;
        }
        if (t == 0u) {
            layout.d_counts[0] = s_total_chunks;
            layout.d_counts[1] = s_heavy_count;
        }
    }

    void launch_classify_splitk_tiles(
        const uint32_t n_tiles,
        const int32_t* tile_offsets,
        const int32_t* tile_order,
        const bool* masks,
        const uint32_t* tile_sub_masks,
        const SplitKLayout layout,
        const cudaStream_t stream) {
        classify_splitk_tiles_kernel<<<1, 256, 0, stream>>>(
            n_tiles, tile_offsets, tile_order, masks, tile_sub_masks, layout);
        LFS_CUDA_LAUNCH_CHECK(stream, "gsplat.classify_splitk_tiles");
    }

    GSPLAT_INSTANTIATE_RASTERIZE_FWD(3)

} // namespace gsplat_lfs
