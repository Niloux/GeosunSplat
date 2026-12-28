// densification_kernels.hpp
/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include <cstdint>
#include <cuda_runtime.h>
#include <limits>

namespace geosun::splat::training::kernels {

    /**
     * @brief Custom CUDA kernels for Gaussian densification (LAS path).
     *
     * Long-axis split densification kernels minimize intermediate allocations.
     */

    /**
     * @brief In-place Long-Axis-Split selected Gaussians
     *
     * Modifies original Gaussians in-place for first split result,
     * writes second split result to separate output arrays.
     *
     * This kernel is designed for soft-deletion mode where kept Gaussians
     * remain in their original positions (no compaction).
     *
     * Output layout:
     * - First split result: written back to original positions (in-place)
     * - Second split result: written to second_* arrays [num_split, ...]
     *
     * @param positions Input/output positions [N, 3] - modified in-place for split Gaussians
     * @param rotations Input/output rotations [N, 4] - unchanged (same rotation for both splits)
     * @param scales Input/output scales [N, 3] - modified in-place for split Gaussians
     * @param sh0 Input SH degree 0 [N, 3] - unchanged
     * @param shN Input SH higher degrees [N, shN_dim] - unchanged
     * @param opacities Input/output opacities [N, 1]
     * @param second_positions Output positions for second split [num_split, 3]
     * @param second_rotations Output rotations for second split [num_split, 4]
     * @param second_scales Output scales for second split [num_split, 3]
     * @param second_sh0 Output SH degree 0 for second split [num_split, 3]
     * @param second_shN Output SH higher degrees for second split [num_split, shN_dim]
     * @param second_opacities Output opacities for second split [num_split, 1]
     * @param split_indices Indices of Gaussians to split [num_split]
     * @param num_split Number of Gaussians to split
     * @param shN_dim SH higher degree dimension
     * @param stream CUDA stream
     * @param conserve_axis_scale 0: the long axis halves, the two shorter axes take
     *        LONG_AXIS_SPLIT_CROSS_AXIS_SCALE and both children LONG_AXIS_SPLIT_OPACITY_SCALE x the
     *        parent's opacity. > 0: the longest and the smallest axis take this factor, the middle
     *        axis is kept, and each child gets opacity 1 - sqrt(1 - o), so that the two children
     *        composite back to the parent's opacity o.
     */
    inline constexpr float LONG_AXIS_SPLIT_CROSS_AXIS_SCALE = 0.85f;
    inline constexpr float LONG_AXIS_SPLIT_OPACITY_SCALE = 0.6f;
    void launch_long_axis_split_gaussians_inplace(
        float* positions,
        float* rotations,
        float* scales,
        const float* sh0,
        const float* shN,
        float* opacities,
        float* second_positions,
        float* second_rotations,
        float* second_scales,
        float* second_sh0,
        float* second_shN,
        float* second_opacities,
        const int64_t* split_indices,
        int num_split,
        int shN_dim,
        cudaStream_t stream = nullptr,
        float conserve_axis_scale = 0.0f,
        float* max_screen_share = nullptr);

    /**
     * fused free-slot write.
     *
     * For each i in [0, n_fill): writes child row i into param row target_indices[i]
     * (means/rot/scale/sh0/opacity), zeros up to 12 Adam per-primitive scale buffers
     * at that index, and sets free_mask[target]=false.
     *
     * sh0 layout: source is always 3 floats per row (flat). Destination is either
     * [N,3] (sh0_dst_stride3=true) or [N,1,3] contiguous (false → write 3 floats at
     * index*3 still works for [N,1,3] since middle dim is 1).
     * opacity_dim: 0 → [N], 1 → [N,1].
     * adam_scale_ptrs: nullable array of length n_adam_scales; each is [N] float.
     */
    void launch_fill_free_slots_fused(
        const int64_t* target_indices,
        size_t n_fill,
        const float* src_means,
        const float* src_rotations,
        const float* src_scales,
        const float* src_sh0,
        const float* src_opacities,
        float* dst_means,
        float* dst_rotations,
        float* dst_scales,
        float* dst_sh0,
        float* dst_opacities,
        int opacity_dim,
        float* const* adam_scale_ptrs,
        int n_adam_scales,
        bool* free_mask,
        size_t N,
        cudaStream_t stream = nullptr);

    /**
     * Zero Adam per-primitive scales at indices (quantized moments dequant to 0).
     * Used for parent-split reset without a full free-slot write.
     */
    void launch_zero_adam_scales_at_indices(
        const int64_t* indices,
        size_t n_indices,
        float* const* adam_scale_ptrs,
        int n_adam_scales,
        size_t N,
        cudaStream_t stream = nullptr);

    /**
     * pack up to 4 host-needed counts into one device buffer for a
     * single D2H. Each input may be null (skipped → out[i]=0).
     *   slot 0/1: count of true bools over n_bool0/1
     *   slot 2/3: count of strictly-positive floats over n_f0/1
     */
    void launch_packed_refine_counts(
        const bool* bool0,
        size_t n_bool0,
        const bool* bool1,
        size_t n_bool1,
        const float* float0,
        size_t n_float0,
        const float* float1,
        size_t n_float1,
        int64_t* out_counts4,
        cudaStream_t stream = nullptr);

    /**
     * Zero NaNs, then divide data in-place by max(median, 1e-9) where the
     * median is the (count/2)-th smallest positive value, found by an exact
     * radix select (no sort, no per-element scratch). All-zero when no value
     * is positive.
     */
    void launch_normalize_by_positive_median(
        float* data,
        size_t n,
        cudaStream_t stream = nullptr);

    /// Compute the positive median over compact finite scores[0..nnz) and accumulate
    /// (scores[vid] / max(median, 1e-9)) * weight[vid] into score_sum[vis_gids[vid]] for positive scores.
    void launch_accumulate_normalized_by_positive_median_sparse(
        const float* compact_scores,
        const int32_t* vis_gids,
        size_t nnz,
        float* score_sum,
        size_t n_total,
        cudaStream_t stream = nullptr,
        const float* compact_weights = nullptr);

    /// Exact (n/2)-th smallest of all n values in cub::DeviceRadixSort float
    /// order. Synchronizes the stream to return the value.
    [[nodiscard]] float launch_select_median(const float* values, size_t n, cudaStream_t stream);

    /// The median launch_normalize_by_positive_median divides by, without
    /// touching the values: 0 when none is positive. Synchronizes the stream.
    [[nodiscard]] float launch_select_positive_median(const float* values, size_t n, cudaStream_t stream);

    /// Accumulate the image-clipped projected bounding rectangle area / image area.
    /// radii and means2d are [N, 2]; zero radii exclude culled splats. Call once
    /// per completed training frame, independently of tile batching.
    void launch_accumulate_projected_screen_share(
        const int32_t* radii, const float* means2d,
        float* shares, size_t n, uint32_t width, uint32_t height, cudaStream_t stream,
        const int32_t* vis_gids = nullptr);

    /// Accumulate the exact 3D anisotropic angular screen-share metric
    /// (gaussian_screen_share) for visible splats on the GUT path.
    /// When `shares_limit > 0`, indices `vis_gids[i] >= shares_limit` (frozen tail) are skipped.
    void launch_accumulate_angular_screen_share(
        const int32_t* radii,
        const float* means,
        const float* log_scales,
        const float* quats,
        const float* raw_opacities,
        const float* cam_pos,
        float* shares,
        size_t n,
        cudaStream_t stream,
        const int32_t* vis_gids = nullptr,
        size_t shares_limit = 0);

    /// Build per-256-splat-block max log-scale cache ([ceil(n/256)] float32)
    /// paired with SplatData::_chunk_aabb for conservative block culling.
    void launch_build_chunk_max_log_scale(
        const float* log_scales,
        size_t n,
        float* chunk_max_log_scale,
        cudaStream_t stream = nullptr);

    /// Accumulate angular screen share for near-camera or wide-angle front-hemisphere
    /// splats culled by GUT unscented sigma-point projection so giant close splats
    /// cannot evade max_screen_share enforcement.
    /// When both `chunk_aabb` and `chunk_max_log_scale` are supplied, `clear_gid_to_vis`
    /// must be false (callers clear `gid_to_vis` sparsely over `vis_gids`) and blocks
    /// provably unable to exceed `limit` exit in O(1) without scanning splats.
    void launch_accumulate_culled_front_screen_share(
        const float* means,
        const float* log_scales,
        const float* raw_opacities,
        const float* quats,
        const float* viewmat,
        const float* cam_pos,
        bool is_fisheye_or_wide,
        float tan_half_fov_x,
        float tan_half_fov_y,
        float limit,
        float* shares,
        size_t n,
        cudaStream_t stream = nullptr,
        int32_t* gid_to_vis_clear = nullptr,
        uint8_t* ss_active_block = nullptr,
        const float* chunk_aabb = nullptr,
        const float* chunk_max_log_scale = nullptr,
        bool clear_gid_to_vis = true);

    /// Clamp axes exceeding max_log - min(log(share/limit), log(2.0)) when share > limit,
    /// shrinking both major axes on flat 2D pancakes while leaving thinner axes unchanged.
    void launch_clip_log_scale_by_screen_share(
        float* log_scales, // [N, 3]
        const float* max_share,
        float limit,
        size_t n,
        cudaStream_t stream = nullptr);

    /// Retain 0.5x residual max_share for severely oversized splats (> 2*limit) across
    /// refine windows while clearing resolved entries to 0.
    void launch_decay_screen_share_after_clip(
        float* max_share,
        float limit,
        size_t n,
        cudaStream_t stream = nullptr);

    /// Zero grad[i] wherever !(val[i] > 0.0f && val[i] < 1.0f) (NaN-safe, zero allocation).
    void launch_mask_grad_open_unit_interval_inplace(
        const float* val,
        float* grad,
        size_t n,
        cudaStream_t stream = nullptr);

    /// Zero grad[i] wherever !(val[i] < 1.0f) (NaN-safe, zero allocation).
    void launch_mask_grad_lt_one_inplace(
        const float* val,
        float* grad,
        size_t n,
        cudaStream_t stream = nullptr);

    /// Sparsely clear up to 4 float row buffers (to 0.0f), an optional int32 gid_to_vis
    /// table (to gid_fill_val), and an optional uint8 flag buffer (to 0) at the given indices.
    /// Any subset of pointers may be null; count == 0 is a no-op; negative indices are ignored.
    /// When `row_limit > 0`, p0..p3 and u8_buf writes skip indices `>= row_limit` while gid_to_vis
    /// still clears all valid visible indices.
    void launch_zero_rows_at_indices(
        const int32_t* indices,
        uint32_t count,
        float* p0,
        float* p1,
        float* p2,
        float* p3,
        int32_t* gid_to_vis,
        int32_t gid_fill_val,
        cudaStream_t stream = nullptr,
        uint8_t* u8_buf = nullptr,
        uint32_t row_limit = 0);

    struct SeamScaleGuardConfig {
        bool enabled = false;
        float core_min[3] = {0.0f, 0.0f, 0.0f};
        float core_max[3] = {0.0f, 0.0f, 0.0f};
        float band_width_m = 0.0f;
        float max_log_scale = 0.0f;
        bool guard_z_faces = false;
        uint8_t neighbor_face_mask = 0x3Fu; // bits 0..5 = x_neg, x_pos, y_neg, y_pos, z_neg, z_pos
    };

    /// Clamps log-scales of active splats within +/-band_width_m of any core boundary face
    /// to <= max_log_scale so oblique splats cannot bleed across spatial partition seams.
    void launch_clamp_seam_band_log_scales(
        const float* means,
        float* log_scales,
        size_t n,
        const SeamScaleGuardConfig& cfg,
        cudaStream_t stream = nullptr);

} // namespace geosun::splat::training::kernels
