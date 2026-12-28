/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include <cstdint>
#include <cuda_runtime.h>

namespace geosun::splat::training::partition {

    // Accumulates per-block distance-attenuated visibility weights, hit counts, and valid pixel
    // count for one rendered view from the rasterizer's forward-only median depth/id buffers.
    // All output buffers must be pre-zeroed (or caller-initialized) on `stream` for accumulation.
    void launch_accumulate_block_visibility_histogram(
        const int32_t* median_ids,       // [num_pixels]
        const float* median_depth,       // [num_pixels]
        const int32_t* flatten_ids,      // [n_isects]
        const int32_t* vis_gids,         // [nnz] or nullptr
        const int32_t* splat_block_id,   // [num_splats]
        int64_t n_isects,
        uint32_t num_splats,
        uint32_t num_pixels,
        uint32_t num_blocks,
        float d_ref,
        float max_range_m,               // <= 0 disables hard depth cutoff
        float* out_block_weights,        // [num_blocks] (accumulated into camera's row)
        uint32_t* out_block_hits,        // [num_blocks]
        uint32_t* out_valid_pixels,      // [1]
        cudaStream_t stream);

} // namespace geosun::splat::training::partition
