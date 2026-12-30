/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once
#include <cstdint>
#include <cuda_runtime.h>

namespace geosun::splat::training::kernels {

    // Forward pass on a full-width row band [y_offset, y_offset + band_height) of an
    // image with full_height rows; vignetting uses full-image coordinates so banded
    // output is bit-identical to the full-image pass.
    void launch_ppisp_forward_chw_region(const float* exposure_params, const float* vignetting_params,
                                         const float* color_params, const float* crf_params, const float* rgb_in,
                                         float* rgb_out, int band_height, int width, int y_offset, int full_height,
                                         int num_cameras, int num_frames, int camera_idx, int frame_idx,
                                         cudaStream_t stream = nullptr, bool apply_crf = true,
                                         bool clamp_without_crf = true, bool linear_light = false);

    // Takes a photo back to what the forward pass was given.
    // Optional sky_mask (SegmentAndIgnore UInt8 or Float32 [H, W]) skips inverting non-sky pixels.
    void launch_ppisp_inverse_chw(const float* exposure_params, const float* vignetting_params, const float* color_params,
                                  const float* rgb_in, float* rgb_out, int height, int width,
                                  int camera_idx, int frame_idx, cudaStream_t stream = nullptr,
                                  const uint8_t* sky_mask_u8 = nullptr, const float* sky_mask_f32 = nullptr,
                                  bool linear_light = false);

    void launch_ppisp_inverse_chw_u8(const float* exposure_params, const float* vignetting_params, const float* color_params,
                                     const uint8_t* rgb_in, float* rgb_out, int height, int width,
                                     int camera_idx, int frame_idx, cudaStream_t stream = nullptr,
                                     const uint8_t* sky_mask_u8 = nullptr, const float* sky_mask_f32 = nullptr,
                                     bool linear_light = false);

    // Backward pass (CHW layout). Parameter gradient pointers may all be null for RGB-only backward.
    void launch_ppisp_backward_chw(const float* exposure_params, const float* vignetting_params,
                                   const float* color_params, const float* rgb_in,
                                   const float* grad_rgb_out, float* grad_exposure_params,
                                   float* grad_vignetting_params, float* grad_color_params,
                                   float* grad_rgb_in, int height, int width, int num_cameras, int num_frames,
                                   int camera_idx, int frame_idx, cudaStream_t stream = nullptr,
                                   bool clamp_without_crf = true, bool linear_light = false,
                                   float exposure_bleach_reg = 0.0f,
                                   const float* fg_alpha_hw = nullptr,
                                   int full_num_pixels = 0);

    // Fused dual backward pass (CHW layout): accumulates parameter gradients from grad_rgb_out,
    // writes main dL/drgb_in into grad_rgb_in, and transforms aux_grad_io in-place without
    // accumulating aux_grad_io into parameter gradients.
    void launch_ppisp_backward_dual_chw(const float* exposure_params, const float* vignetting_params,
                                        const float* color_params, const float* rgb_in,
                                        const float* grad_rgb_out, float* grad_exposure_params,
                                        float* grad_vignetting_params, float* grad_color_params,
                                        float* grad_rgb_in, float* aux_grad_io,
                                        int height, int width, int num_cameras, int num_frames,
                                        int camera_idx, int frame_idx, cudaStream_t stream = nullptr,
                                        bool clamp_main = true, bool clamp_aux = false,
                                        bool mask_aux_lt_one = false, bool linear_light = false,
                                        float exposure_bleach_reg = 0.0f,
                                        const float* fg_alpha_hw = nullptr,
                                        int full_num_pixels = 0);

    struct PPISPAdamGroup {
        float* params = nullptr;
        float* exp_avg = nullptr;
        float* exp_avg_sq = nullptr;
        const float* grad = nullptr;
        int n = 0;
        float* grad_zero = nullptr;
    };

    // One launch covering the four PPISP Adam groups. A group with n==0 is skipped.
    // When frame_lr / frame_bc* > 0, exposure and color use those per-frame values.
    void launch_ppisp_adam_update_batched(PPISPAdamGroup exposure, PPISPAdamGroup vignetting,
                                          PPISPAdamGroup color, PPISPAdamGroup crf, float lr, float beta1,
                                          float beta2, float bc1_rcp, float bc2_sqrt_rcp, float eps,
                                          cudaStream_t stream = nullptr,
                                          float frame_lr = -1.0f,
                                          float frame_bc1_rcp = -1.0f,
                                          float frame_bc2_sqrt_rcp = -1.0f);

    // Per-frame ZCA color latent L2 and optional prior-centered Charbonnier residual anchor
    // (applied only where exposure_prior_mask > 0.5).
    // Null grad or loss skips that output. Grad is accumulated (+=). Caller zeros *loss if writing it.
    // When active_frame_idx >= 0, gradients are written only for that frame index.
    void launch_ppisp_frame_reg(const float* exposure_params, float* exposure_grad,
                                const float* color_params, float* color_grad,
                                float* loss, int num_frames,
                                float color_l2_weight,
                                cudaStream_t stream = nullptr,
                                int active_frame_idx = -1,
                                float exposure_prior_reg_weight = 0.0f,
                                const float* exposure_prior = nullptr,
                                const float* exposure_prior_mask = nullptr);

    // Subtract global exposure gauge drift and per-channel colour mean in one launch.
    // When exposure_prior and exposure_prior_mask are non-null, exposure is projected via
    // prior-anchored zero-mean: e_i -= mean_{mask[j] > 0.5}(e_j - prior_j), locking global
    // intercept drift to 0 while allowing arbitrary inter-frame EV spans with zero resistance.
    // Otherwise subtracts unconstrained mean(e_j) over all frames.
    void launch_ppisp_project_mean(float* exposure_params, float* color_params, int num_frames,
                                   cudaStream_t stream = nullptr,
                                   const float* exposure_prior = nullptr,
                                   const float* exposure_prior_mask = nullptr);

    // Initialize parameters to identity
    void launch_ppisp_init_identity(float* exposure, float* vignetting, float* color, float* crf, int num_cameras,
                                    int num_frames, cudaStream_t stream = nullptr);

    // Visit-1 closed-form scalar exposure initialization for one PPISP frame from midtone luminance
    // of the pre-PPISP composite render (which already includes background under bg_separate).
    // scratch_3 must hold at least 3 floats on device.
    void launch_ppisp_init_frame_exposure_from_luminance(
        float* exposure_slot,
        float* scratch_3,
        const float* input_rgb_chw,
        const float* target_f32_chw,
        const unsigned char* target_u8_chw,
        const float* alpha_hw,
        const float* mask_f32_hw,
        const unsigned char* mask_u8_hw,
        bool mask_segment_and_ignore,
        bool mask_ignore,
        int h, int w,
        cudaStream_t stream = nullptr,
        bool linear_light = false);

} // namespace geosun::splat::training::kernels
