/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include <cstdint>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <limits>

namespace fast_lfs::optimizer {

    struct JointContiguousBatchEntry {
        float* param = nullptr;
        std::uint8_t* packed = nullptr;
        float* bounds = nullptr;
        float* grad = nullptr;
        int n_prims = 0;
        int n_attr = 0;
        int bits = 16;
        float lr = 0.0f;
        float bias_correction1_rcp = 1.0f;
        float bias_correction2_sqrt_rcp = 1.0f;
        // per-splat mean-step scaling applies to this entry (Means only)
        int apply_mean_step = 0;
        // screen-share hinge applies to this entry (Scaling only)
        int apply_screen_share = 0;
        // sparse in-place gradient zeroing after reading
        int zero_grad = 0;
        // per-splat GUT shape / DC / opacity regularization flags (Scaling / Sh0 / Opacity)
        int apply_gut_scale_reg = 0;
        int apply_gut_dc_reg = 0;
        int apply_gut_opacity_reg = 0;
        // optional strided / scaled input gradient view (0 = contiguous n_attr)
        int grad_stride = 0;
        float grad_scale = 1.0f;
        const std::int32_t* grad_index_map = nullptr; // optional global -> compact gradient row map (-1 = culled)
        int grad_n_prims = -1; // optional bound when pooled grad stays at pre-growth row count
        // stochastic rounding seed (0 = round-to-nearest)
        std::uint32_t sr_seed = 0;
        // Per-32-splat-warp lazy update tracking
        std::int32_t* lazy_step = nullptr;
        int step_count = 0;
        int allow_lazy = 0;
        int check_grad_for_active = 0;
        int clamp_sh0_nonneg = 0;
        // Per-32-splat-warp dirty/OOB flag for Sh0 dc_reg (1 = may contain OOB row or dirty)
        std::uint8_t* sh0_oob_block = nullptr;
        // Per-32-splat-warp active screen-share (> limit) flag for Scaling lazy early exit
        std::uint8_t* ss_active_block = nullptr;
        // Optional per-256-splat-chunk world AABB [n_chunks * 8] (float4 min/max pairs, Means only).
        float* chunk_aabb = nullptr;
        // Optional per-256-splat-chunk max log-scale [n_chunks] (Scaling only).
        float* chunk_max_log_scale = nullptr;
    };

    struct GutRegularizationArgs {
        const float* blend_peak = nullptr; // [n_prims], optional rendered-only gate
        float log_scale_weight = 0.0f;
        float erank_weight = 0.0f;
        float flatten_weight = 0.0f;
        float dc_weight = 0.0f;
        float* scale_loss_out = nullptr;
        float* erank_loss_out = nullptr;
        float* dc_loss_out = nullptr;
        float dc_max_rgb = 1.0f;
        float opacity_reg_weight = 0.0f;
        // Optional per-32-splat-warp active blend_peak bitmask [ceil(n_prims/256)] (1 bit per warp)
        // for fast lazy-Adam early exit.
        const std::uint8_t* active_block_bp = nullptr;
        // Optional per-splat minimum log-scale ratio relative to max axis (negative enables clamp, e.g. log(0.025) = 40:1).
        float min_scale_axis_log_ratio = 0.0f;
        float* opacity_loss_out = nullptr;
    };

    // Ray-depth coordinate around the unfused Adam step (lfs/training/ray_depth_step.cuh).
    struct RayDepthStepArgs {
        float* state = nullptr;           // [n, kStateStride]
        float* means = nullptr;           // [n, 3]
        float* log_scales = nullptr;      // [n, 3]
        const float* rotations = nullptr; // [n, 4]
        const float* means_grad = nullptr;
        int means_grad_stride = 3; // 3 for contiguous [n, 3], or 32 for compact AoS lines
        const std::int32_t* means_grad_index_map = nullptr; // optional global -> compact row map (-1 = culled)
        const float* camera = nullptr; // [3], world
        float far_limit = 0.0f;        // the rasterizer's far plane, world units
        float* proposals = nullptr;    // [n]: dt, or kNotObserved
        int n = 0;
        float lr = 0.0f;
        float mean_lr = 0.0f; // position learning rate, world units
        const bool* crop_damping_mask = nullptr;
        int crop_damping_mask_size = 0;
        float cropbox_lr_scale = 1.0f;
        // Per-splat mean-step ratio of far rows; null when off.
        const bool* mean_step_far_mask = nullptr;
        int mean_step_far_mask_n = 0;
        float mean_step_median_extent = 0.0f;
        // Optional per-32-splat-warp active blend_peak bitmask [ceil(n/256)] (1 bit per warp)
        // to skip zero-gradient warps.
        const std::uint8_t* active_block_bp = nullptr;
        // Optional per-256-splat-block world AABB [n_blocks * 8] expanded when commit moves means.
        float* chunk_aabb = nullptr;
        // Optional per-256-splat-block max log-scale [n_blocks] expanded when commit shifts log_scales.
        float* chunk_max_log_scale = nullptr;
    };

    // Before the step: steps 1-7 from the rendered parameters into proposals.
    void ray_depth_propose(const RayDepthStepArgs& args, cudaStream_t stream);
    // After the step: the move and the observer statistics.
    void ray_depth_commit(const RayDepthStepArgs& args, cudaStream_t stream);

    // Pure CUDA interface - no torch dependencies

    // Non-fused joint (u,log_s) Adam step for contiguous [n_prims, n_attr] parameters.
    // Launches one 256-thread block per joint-bounds block (blockIdx.x is the bounds row).
    // bits is the joint codec cell width (8 or 16).
    void adam_step_joint_contiguous_raw(
        float* param,
        std::uint8_t* packed,
        float* bounds,
        const float* param_grad,
        const bool* crop_damping_mask,
        int crop_damping_mask_size,
        float cropbox_lr_scale,
        int n_prims,
        int n_attr,
        int bits,
        float lr,
        float beta1,
        float beta2,
        float eps,
        float bias_correction1_rcp,
        float bias_correction2_sqrt_rcp,
        cudaStream_t stream = nullptr,
        float* screen_share_max = nullptr,
        int screen_share_n = 0,
        float screen_share_limit = 0.0f,
        float screen_share_penalty = 0.0f,
        std::uint32_t sr_seed = 0,
        int grad_n_prims = -1);

    // Contiguous FP16 Spherical Beta SHrank step (2 grouped uint16 log2(v) per lobe = 4 B/lobe).
    void adam_step_sb_shrank_contiguous_fp16_raw(
        __half* param,
        std::uint16_t* v_state,
        const float* param_grad,
        const bool* crop_damping_mask,
        int crop_damping_mask_size,
        float cropbox_lr_scale,
        int n_prims,
        int sb_lobes,
        float lr,
        float beta2,
        float eps,
        float bias_correction2_sqrt_rcp,
        cudaStream_t stream = nullptr,
        std::uint32_t sr_seed = 0,
        int grad_n_prims = -1);

    // One launch over a fixed-size value batch of contiguous joint params
    // (means/sh0/scale/rot/opa).
    void adam_step_joint_contiguous_batched(
        const JointContiguousBatchEntry* host_entries,
        int n_entries,
        const bool* crop_damping_mask,
        int crop_damping_mask_size,
        float cropbox_lr_scale,
        float beta1,
        float beta2,
        float eps,
        cudaStream_t stream = nullptr,
        const float* mean_step_scale_raw = nullptr,
        int mean_step_scale_n = 0,
        float mean_step_median_extent = 0.0f,
        const bool* mean_step_far_mask = nullptr,
        int mean_step_far_mask_n = 0,
        float* screen_share_max = nullptr,
        int screen_share_n = 0,
        float screen_share_limit = 0.0f,
        float screen_share_penalty = 0.0f,
        const GutRegularizationArgs& gut_reg = {},
        bool flush_only = false);

    // Zero-materialization GUT Spherical Beta SHrank (4 B/lobe = 8 B/splat for 2 lobes):
    // derives v_sb_params directly from v_colors [n_prims, color_stride] and dirs [n_prims, 3],
    // adds v_means contribution, updates per-lobe grouped uint16 log2(v) state [n_prims, sb_lobes * 2]
    // and FP16 sb_params, and applies post-step color/chroma decay and clamping inline.
    void adam_step_sb_shrank_from_color(
        __half* sb_params,
        std::uint16_t* v_state,
        std::int32_t* lazy_step,
        const float* v_colors,
        const float* dirs,
        float* v_means,
        int color_stride,
        const bool* crop_damping_mask,
        int crop_damping_mask_size,
        float cropbox_lr_scale,
        int n_prims,
        int sb_lobes,
        float lr,
        float beta2,
        float eps,
        float bias_correction2_sqrt_rcp,
        float min_beta,
        float max_beta,
        float color_decay,
        float chroma_decay,
        const float* blend_peak,
        int step_count,
        bool allow_lazy,
        bool flush_only,
        cudaStream_t stream = nullptr,
        std::uint32_t sr_seed = 0,
        const std::int32_t* gid_to_vis = nullptr,
        bool trust_blend_peak = false,
        const std::uint8_t* active_block_bp = nullptr,
        int v_means_stride = 3);

    // Zero selected rows of SHrank uint16 v_state [n_prims, n_groups] on device (0 = exact v=0).
    void sb_shrank_zero_rows_at_indices(
        std::uint16_t* v_state,
        const int64_t* indices_device,
        int n_indices,
        int n_groups,
        int n_prims,
        cudaStream_t stream = nullptr);

    // Joint (u,log_s) densify reset: encode true (m,v)=(0,0). Widens block
    // bounds to include 0 when needed and re-encodes the block.
    // Contiguous params: n_attr cells/row, bits 8 or 16. n_prims = live N.
    void joint_encode_zero_rows_at_indices(
        std::uint8_t* packed,
        float* bounds, // float4 per 256-splat block (mutable — may widen)
        const int64_t* indices_device,
        const int n_indices,
        const int n_attr,
        const int bits,
        const int n_prims,
        cudaStream_t stream = nullptr);

    void joint_encode_zero_rows_range(
        std::uint8_t* packed,
        float* bounds,
        int start_prim,
        int end_prim,
        int n_attr,
        int bits,
        int n_prims,
        cudaStream_t stream = nullptr);

    void fill_u16_at_indices(
        std::uint16_t* data,
        const int64_t* indices_device,
        int n_indices,
        int n_prims,
        std::uint16_t value,
        cudaStream_t stream = nullptr);

    void fill_u16_range(
        std::uint16_t* data,
        int start,
        int count,
        std::uint16_t value,
        cudaStream_t stream = nullptr);

    // Re-encode gathered joint rows and update destination block bounds.
    void joint_transcode_gathered_rows_at_indices(
        std::uint8_t* packed,
        float* bounds,
        const int64_t* indices_device,
        int n_new,
        int old_N,
        int n_attr,
        int bits,
        cudaStream_t stream = nullptr);

} // namespace fast_lfs::optimizer
