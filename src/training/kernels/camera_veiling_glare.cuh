/* SPDX-FileCopyrightText: 2026 Geosun
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once
#include <cuda_runtime.h>

namespace geosun::splat::training::kernels {

    // Extract foreground radiance contribution before spatial illumination:
    //   fg = max(0, render - max(0, 1 - alpha) * bg)
    void launch_extract_foreground_radiance_chw(
        const float* render_chw,
        const float* bg_chw,
        const float* alpha_hw,
        float* fg_chw,
        int h,
        int w,
        cudaStream_t stream = nullptr);

    // Recomposite unattenuated skybox background after spatial illumination:
    //   scene = fg_lit + max(0, 1 - alpha) * bg
    // Safe for in-place execution (scene_chw == fg_lit_chw).
    void launch_recomposite_background_chw(
        const float* fg_lit_chw,
        const float* bg_chw,
        const float* alpha_hw,
        float* scene_chw,
        int h,
        int w,
        cudaStream_t stream = nullptr);

    // Chain-rule correction to dL/d(alpha) when spatial lighting acts only on foreground F
    // and not on background B (where R = F + (1 - alpha) * B):
    //   grad_alpha += w * sum_{c=0..2} (grad_fg[c] - grad_scene[c]) * bg[c]
    // where w = obs_weight_hw[idx] if provided (matching obs_weight scaling of grad_fg), else 1.
    // When grad_fg_scale_out is non-null (may alias grad_fg_chw) and obs_weight_hw is non-null,
    // also writes grad_fg_scale_out[c] = grad_fg[c] * w in the same pass.
    void launch_accumulate_bg_alpha_grad_correction(
        const float* grad_fg_chw,
        const float* grad_scene_chw,
        const float* bg_chw,
        float* grad_alpha_hw,
        int h,
        int w,
        cudaStream_t stream = nullptr,
        const float* obs_weight_hw = nullptr,
        float* grad_fg_scale_out = nullptr);

    // Non-negative bilinear additive veiling-glare field forward (in-place on rgb_chw [3, h, w]):
    //   rgb[c, y, x] += max(0, bilinear(grid_cam[c], y, x))
    void launch_veiling_glare_forward_chw(
        const float* grid_cam,
        float* rgb_chw,
        int H_g,
        int W_g,
        int h,
        int w,
        cudaStream_t stream = nullptr);

    // Out-of-place (or in-place when rgb_out_chw == rgb_in_chw) veiling-glare forward:
    //   rgb_out[c, y, x] = rgb_in[c, y, x] + max(0, bilinear(grid_cam[c], y, x))
    void launch_veiling_glare_forward_to_chw(
        const float* grid_cam,
        const float* rgb_in_chw,
        float* rgb_out_chw,
        int H_g,
        int W_g,
        int h,
        int w,
        cudaStream_t stream = nullptr);

    // Non-negative bilinear veiling-glare subtraction (in-place on rgb_chw [3, h, w]):
    //   rgb[c, y, x] = max(0, rgb[c, y, x] - max(0, bilinear(grid_cam[c], y, x)))
    void launch_veiling_glare_subtract_chw(
        const float* grid_cam,
        float* rgb_chw,
        int H_g,
        int W_g,
        int h,
        int w,
        cudaStream_t stream = nullptr);

    // Deterministic gather reduction for veiling-glare backward:
    // accumulates dL/d(grid_cam) into grad_grid_cam [3, H_g, W_g].
    void launch_veiling_glare_backward_chw(
        const float* grad_rgb_chw,
        float* grad_grid_cam,
        int H_g,
        int W_g,
        int h,
        int w,
        cudaStream_t stream = nullptr);

    // Sparse log-sum + 2D Charbonnier TV regularization forward & backward gradient accumulation.
    void launch_veiling_glare_reg_forward_backward(
        const float* grid_cam,
        float* grad_grid_cam,
        float* reg_loss_out,
        int H_g,
        int W_g,
        float l1_weight,
        float sparsity_tau,
        float tv_weight,
        float tv_eps,
        cudaStream_t stream = nullptr);

    // Projected Adam step on grid_cam [count] enforcing grid_cam in [0, max_val] and zeroing grad_cam.
    void launch_veiling_glare_adam_step(
        float* grid_cam,
        float* grad_cam,
        float* m_cam,
        float* v_cam,
        int count,
        float lr,
        float beta1,
        float beta2,
        float eps,
        float bias_corr1_inv,
        float bias_corr2_inv,
        float max_val,
        cudaStream_t stream = nullptr);

} // namespace geosun::splat::training::kernels
