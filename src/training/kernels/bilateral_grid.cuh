/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once
#include <cstdint>
#include <cuda_runtime.h>

namespace geosun::splat::training::kernels {

    // Slice forwards may write output over rgb, and slice backwards may write grad_rgb over grad_output: every
    // pixel is read before it is written, and the grid gradient is taken before grad_rgb.

    // HWC layout ExposureChroma kernels

    void launch_bilateral_grid_slice_forward_exposure_chroma(
        const float* grid, const float* rgb, float* output,
        int L, int H, int W, int h, int w,
        const float* shared_offset,
        const float* guidance_map = nullptr,
        cudaStream_t stream = nullptr,
        bool linear_light = false);

    void launch_bilateral_grid_slice_backward_exposure_chroma(
        const float* grid, const float* rgb, const float* grad_output,
        float* grad_grid, float* grad_rgb,
        int L, int H, int W, int h, int w,
        const float* shared_offset,
        const float* guidance_map = nullptr,
        cudaStream_t stream = nullptr,
        bool linear_light = false);

    void launch_bilateral_grid_slice_backward_exposure_chroma_rgb_only(
        const float* grid, const float* rgb, const float* grad_output,
        float* grad_rgb,
        int L, int H, int W, int h, int w,
        const float* shared_offset,
        const float* guidance_map = nullptr,
        cudaStream_t stream = nullptr,
        bool linear_light = false);

    void launch_bilateral_grid_slice_forward_exposure_chroma_chw(
        const float* grid, const float* rgb, float* output,
        int L, int H, int W, int h, int w,
        const float* shared_offset,
        const float* guidance_map = nullptr,
        cudaStream_t stream = nullptr,
        const float* gate_ptr = nullptr,
        const float* ppisp_ev_ptr = nullptr,
        float* obs_weight_out = nullptr,
        const float* prev_ev_hw = nullptr,
        float* ev_out_hw = nullptr,
        bool linear_light = false,
        const float* alpha_hw = nullptr,
        float* total_ev_out_hw = nullptr);

    void launch_bilateral_grid_slice_backward_exposure_chroma_chw(
        const float* grid, const float* rgb, const float* grad_output,
        float* grad_grid, float* grad_rgb,
        int L, int H, int W, int h, int w,
        const float* shared_offset,
        const float* guidance_map = nullptr,
        cudaStream_t stream = nullptr,
        const float* gate_ptr = nullptr,
        float* grad_gate_out = nullptr,
        bool linear_light = false,
        const float* alpha_hw = nullptr,
        float* grad_alpha_unpremul_hw = nullptr,
        const float* obs_weight_hw = nullptr);

    void launch_bilateral_grid_slice_backward_exposure_chroma_chw_rgb_only(
        const float* grid, const float* rgb, const float* grad_output,
        float* grad_rgb,
        int L, int H, int W, int h, int w,
        const float* shared_offset,
        const float* guidance_map = nullptr,
        cudaStream_t stream = nullptr,
        const float* gate_ptr = nullptr,
        bool linear_light = false,
        const float* alpha_hw = nullptr,
        float* grad_alpha_unpremul_hw = nullptr,
        const float* obs_weight_hw = nullptr);

    // Fused dual-gradient CHW backward (requires non-null guidance_map):
    // Accumulates grid gradient from grad_output, writes dL_main/drgb to grad_rgb,
    // and transforms aux_grad_io through d(out)/drgb without touching grad_grid.
    // When add_aux_to_main is true, writes (dL_main/drgb + dL_aux/drgb) into grad_rgb directly.
    void launch_bilateral_grid_slice_backward_exposure_chroma_chw_dual(
        const float* grid, const float* rgb, const float* grad_output,
        float* grad_grid, float* grad_rgb,
        float* aux_grad_io, bool add_aux_to_main,
        int L, int H, int W, int h, int w,
        const float* shared_offset,
        const float* guidance_map,
        cudaStream_t stream = nullptr,
        const float* gate_ptr = nullptr,
        float* grad_gate_out = nullptr,
        bool linear_light = false,
        const float* alpha_hw = nullptr,
        float* grad_alpha_unpremul_hw = nullptr,
        const float* obs_weight_hw = nullptr);

    // Fused series-pair CHW forward: applies grid1(rgb, guide1) -> rgb1 -> grid2(rgb1, guide2)
    // (+ optional bg foreground extraction / skybox recomposite + additive non-negative veiling glare) -> output
    // in one pass without materializing intermediate images in DRAM.
    // When bg_chw and alpha_hw are non-null:
    //   - If fg_out_chw is non-null, rgb is the full render; extracts fg = max(0, rgb - max(0, 1 - alpha) * bg),
    //     stores fg into fg_out_chw, applies grid1+grid2 to fg, then recomposites + max(0, 1 - alpha) * bg.
    //   - If fg_out_chw is null, rgb is already extracted fg; applies grid1+grid2, then recomposites + max(0, 1 - alpha) * bg.
    void launch_bilateral_grid_slice_forward_exposure_chroma_chw_pair(
        const float* grid1, const float* shared_offset1, const float* guidance_map1,
        const float* grid2, const float* shared_offset2, const float* guidance_map2,
        const float* rgb, float* output,
        int L, int H, int W, int h, int w,
        cudaStream_t stream = nullptr,
        const float* glare_grid = nullptr,
        int glare_H = 0,
        int glare_W = 0,
        const float* gate1_ptr = nullptr,
        const float* ppisp_ev_ptr = nullptr,
        float* obs_weight_out = nullptr,
        const float* bg_chw = nullptr,
        const float* alpha_hw = nullptr,
        float* fg_out_chw = nullptr,
        bool linear_light = false,
        float* total_ev_out_hw = nullptr);

    // Fused series-pair CHW backward (requires identical grid dims L, H, W and non-null guidance maps):
    // Recomputes rgb1 = grid1(rgb, guide1) in registers, runs grid2 backward (accumulating grad_grid2),
    // chains into grid1 backward (accumulating grad_grid1), and writes final grad_rgb (merging aux if kDualAux).
    // When bg_chw and grad_alpha_hw are non-null, also fuses bg_separate alpha gradient correction
    // (using grad_scene = grad_output + aux_grad_in in registers) and optionally scales grad_rgb by obs_weight_hw.
    void launch_bilateral_grid_slice_backward_exposure_chroma_chw_pair(
        const float* grid1, const float* shared_offset1, const float* guidance_map1, float* grad_grid1,
        const float* grid2, const float* shared_offset2, const float* guidance_map2, float* grad_grid2,
        const float* rgb, const float* grad_output, float* grad_rgb,
        const float* aux_grad_in,
        int L, int H, int W, int h, int w,
        cudaStream_t stream = nullptr,
        const float* gate1_ptr = nullptr,
        float* grad_gate1_out = nullptr,
        const float* bg_chw = nullptr,
        const float* obs_weight_hw = nullptr,
        float* grad_alpha_hw = nullptr,
        bool scale_grad_fg_by_obs = false,
        bool linear_light = false,
        const float* alpha_hw = nullptr);

    // Lightweight 2D fused series-pair CHW backward for frozen grids (RGB gradients only):
    // Zero shared-memory histograms, zero atomics, zero homography parameter VJP.
    // Recomputes rgb1 = grid1(rgb, guide1) in registers, chains VJP(grid2) -> VJP(grid1) on
    // (grad_output + optional aux_grad_in), and optionally fuses bg_separate grad_alpha_hw
    // correction and obs_weight_hw scaling of grad_rgb.
    void launch_bilateral_grid_slice_backward_exposure_chroma_chw_pair_rgb_only(
        const float* grid1, const float* shared_offset1, const float* guidance_map1,
        const float* grid2, const float* shared_offset2, const float* guidance_map2,
        const float* rgb, const float* grad_output, float* grad_rgb,
        const float* aux_grad_in,
        int L, int H, int W, int h, int w,
        cudaStream_t stream = nullptr,
        const float* gate1_ptr = nullptr,
        const float* bg_chw = nullptr,
        const float* obs_weight_hw = nullptr,
        float* grad_alpha_hw = nullptr,
        bool scale_grad_fg_by_obs = false,
        bool linear_light = false,
        const float* alpha_hw = nullptr);

    // Radiometric observability weight helpers (Wiener SNR coupling for heavily attenuated pixels).
    void launch_fill_obs_weight_from_ppisp_ev(
        const float* ppisp_ev_ptr,
        float* obs_weight_out,
        int h, int w,
        cudaStream_t stream = nullptr,
        float* total_ev_out = nullptr);

    // Residual-SNR-modulated splat gradient weight: preserves exact w_gain suppression inside the
    // 8-bit dark sensor noise floor (|I_corr - I_gt| <= 6/255) while restoring photometric carving
    // gradients on macroscopic floaters hiding inside negative-EV bilateral cells, and suppresses
    // right-censored sensor-clipped overexposure pull under positive-EV gain boost. When
    // total_ev_hw is provided, the positive/negative EV regime is determined directly from total_ev
    // rather than inferred from y_corr > y_raw (avoiding dark/clipped/glare misclassifications).
    void launch_build_residual_snr_splat_obs_weight(
        const float* obs_weight_hw,
        const float* corrected_rgb_chw,
        const float* target_f32_chw,
        const uint8_t* target_u8_chw,
        float* splat_obs_weight_out,
        int h, int w,
        cudaStream_t stream = nullptr,
        const float* raw_rgb_chw = nullptr,
        const float* total_ev_hw = nullptr);

    void launch_apply_obs_weight_chw_inplace(
        float* grad_chw,
        const float* obs_weight_hw,
        int h, int w,
        cudaStream_t stream = nullptr);

    // Visit-1 cold-start closed-form exposure initialization for ch0 of one bilateral grid slice.
    void launch_bilateral_grid_init_exposure_from_luminance(
        float* grid_ch0,
        float* scratch_3lhw,
        const float* input_rgb_chw,
        const float* target_f32_chw,
        const unsigned char* target_u8_chw,
        const float* guidance_hw,
        const float* alpha_hw,
        const float* mask_f32_hw,
        const unsigned char* mask_u8_hw,
        bool mask_segment_and_ignore,
        bool mask_ignore,
        const float* ppisp_ev_ptr,
        int L, int H, int W, int h, int w,
        cudaStream_t stream = nullptr,
        const float* bg_rgb_chw = nullptr,
        bool linear_light = false);

    // Single-scalar projected Adam update on frame modulation gate m_i in [0, 1] (zeroes grad inline).
    void launch_bilateral_grid_gate_adam_step(
        float* gate_slot,
        float* exp_avg_slot,
        float* exp_avg_sq_slot,
        float* grad_scalar,
        float lr, float beta1, float beta2,
        float bias_corr1_rcp, float bias_corr2_sqrt_rcp, float eps,
        cudaStream_t stream = nullptr);

    inline constexpr int kAutoDepthGuidanceReduceBlocks = 256;
    inline constexpr int kCoarseTargetDepthTileSize = 16;

    // Builds [ceil(H / 16), ceil(W / 16)] coarse log-mean of valid sparse LAS target_depth codes (>= 0.02f)
    // so 3x3 neighbor tiles fill scanline/glare gaps on background surfaces without letting mid-air
    // floaters pull depth guidance into separate z slices.
    void launch_build_coarse_target_depth_grid(
        const float* target_depth,
        float* coarse_out,
        int h, int w,
        cudaStream_t stream = nullptr);

    void launch_build_metric_depth_guidance(
        const float* target_depth,
        const float* rendered_depth,
        const float* rendered_alpha,
        float* guidance_out,
        int h, int w,
        float anchor_scale,
        float anchor_shift,
        float log_lo,
        float log_hi,
        float fallback_depth,
        cudaStream_t stream = nullptr,
        const float* coarse_target_depth = nullptr,
        int coarse_h = 0,
        int coarse_w = 0,
        bool rendered_depth_is_median = false);

    void launch_build_metric_depth_guidance_dual(
        const float* target_depth,
        const float* rendered_depth,
        const float* rendered_alpha,
        float* guidance_out_a,
        float* guidance_out_b,
        int h, int w,
        float anchor_scale,
        float anchor_shift,
        float log_lo_a,
        float log_hi_a,
        float fallback_a,
        float log_lo_b,
        float log_hi_b,
        float fallback_b,
        cudaStream_t stream = nullptr,
        const float* coarse_target_depth = nullptr,
        int coarse_h = 0,
        int coarse_w = 0,
        bool rendered_depth_is_median = false);

    void launch_build_auto_depth_guidance(
        const float* rendered_depth,
        const float* rendered_alpha,
        const float* target_depth,
        float anchor_scale,
        float anchor_shift,
        bool use_target_depth,
        float* guidance_out,
        float* reduce_buf,
        float* bounds_buf,
        int h, int w,
        cudaStream_t stream = nullptr,
        bool rendered_depth_is_median = false);

    // TV loss kernels. norm_n is the divisor for the (C * N) normalisation;
    // pass 0 to use N (the number of images in this launch).

    void launch_bilateral_grid_tv_forward(
        const float* grids, float* tv_loss, float* temp_buffer,
        int N, int C, int L, int H, int W, int norm_n,
        cudaStream_t stream = nullptr);

    void launch_bilateral_grid_tv_backward(
        const float* grids, float grad_output, float* grad_grids,
        int N, int C, int L, int H, int W, int norm_n,
        cudaStream_t stream = nullptr);

    void launch_bilateral_grid_charbonnier_tv_forward(
        const float* grids, float* tv_loss, float* temp_buffer,
        int N, int C, int L, int H, int W, int norm_n,
        float scale, float eps, float z_weight, float zero_prior_rel_weight,
        cudaStream_t stream = nullptr);

    void launch_bilateral_grid_charbonnier_tv_backward(
        const float* grids, float grad_output, float* grad_grids,
        int N, int C, int L, int H, int W, int norm_n,
        float eps, float z_weight, float zero_prior_rel_weight,
        cudaStream_t stream = nullptr);

    // Utility kernels

    void launch_bilateral_grid_project_mean(
        float* grids, const float* mean, const float* identity,
        int N, int C, int L, int H, int W, int per_image,
        cudaStream_t stream = nullptr);

    void launch_bilateral_grid_anchor_band_mean(
        float* grid, const float* identity,
        int C, int L, int H, int W, int z_lo, int z_hi,
        cudaStream_t stream = nullptr);

    void launch_bilateral_grid_accumulate_cell_support(
        float* support_lhw,
        const float* rgb_chw,
        const float* guidance_hw,
        const float* alpha_hw,
        int L, int H, int W, int h, int w,
        cudaStream_t stream = nullptr,
        const float* grad_output_chw = nullptr,
        const float* mask_f32_hw = nullptr,
        const unsigned char* mask_u8_hw = nullptr,
        bool mask_segment_and_ignore = false,
        bool mask_ignore = false,
        const float* prev_grid = nullptr,
        const float* prev_shared_offset = nullptr,
        const float* prev_guidance_hw = nullptr,
        const float* prev_gate_ptr = nullptr,
        bool prev_linear_light = false);

    void launch_bilateral_grid_project_support_zero_dc_grad(
        float* grad_grid,
        const float* support_lhw,
        int C, int L, int H, int W,
        cudaStream_t stream = nullptr,
        const float* ref_grid = nullptr,
        bool linear_light_ch0 = false);

    void launch_bilateral_grid_project_support_zero_dc(
        float* grid,
        const float* support_lhw,
        const float* identity,
        int C, int L, int H, int W,
        cudaStream_t stream = nullptr,
        bool linear_light_ch0 = false);

    void launch_bilateral_grid_update_shared_offset(
        float* channel_sum, float* shared_offset,
        const float* identity, const float* mean_old, const float* mean_new,
        int C, float spatial, float inv_n_spatial,
        cudaStream_t stream = nullptr);

    void launch_bilateral_grid_adam_joint8_update(
        float* grid,
        uint8_t* packed_moments,
        float* moment_bounds,
        float* grad_grid,
        int num_elements,
        float lr,
        float beta1,
        float beta2,
        float bias_corr1_rcp,
        float bias_corr2_sqrt_rcp,
        float eps,
        float prev_m_scale = 1.0f,
        float prev_v_scale = 1.0f,
        uint32_t sr_seed = 0u,
        cudaStream_t stream = nullptr,
        bool zero_grad_after = false);

} // namespace geosun::splat::training::kernels
