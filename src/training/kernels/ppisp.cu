/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: GPL-3.0-or-later AND Apache-2.0
 *
 * Based on NVIDIA PPISP implementation.
 */

#include "core/cuda_error.hpp"
#include "mask_preprocess.hpp"
#include "training/kernels/ppisp.cuh"
#include "ppisp_math.cuh"
#include "ppisp_math_bwd.cuh"
#include <cassert>
#include <cub/cub.cuh>
#include <type_traits>

#include "kernel_stream.hpp"

namespace geosun::splat::training::kernels {

    namespace {
        constexpr int PPISP_BLOCK_SIZE = 256;
        constexpr float PPISP_SATURATED_RESTORE_LEAK = 0.10f;

        inline int divUp(int a, int b) { return (a + b - 1) / b; }

        // Leaky clamp backward: block gradients pushing further past [0, 1]. For restoring gradients
        // above sensor full-well (v >= 1), damp by alpha / v^2 so L1 sign(1 - gt) from camera/WB
        // highlight rolloff cannot amplify by 2^ev and collapse BilateralGrid/SH0, while mistakenly
        // saturated dark pixels and overshot bright walls still recover cleanly.
        __device__ __forceinline__ float ppisp_clamp_bwd_grad(const float v, const float g) {
            if ((v <= 0.0f && g > 0.0f) || (v >= 1.0f && g < 0.0f)) {
                return 0.0f;
            }
            if (v >= 1.0f) {
                return (PPISP_SATURATED_RESTORE_LEAK * g) / (v * v);
            }
            return g;
        }

        // Exact analytical VJP of y_srgb = linear_to_srgb(soft_knee_linear(v_lin)) for v_lin > 0,
        // preserving restoring leak when v_lin <= 0 and g < 0 while blocking g > 0 below black.
        __device__ __forceinline__ float ppisp_linear_soft_knee_to_srgb_bwd_grad(const float v_lin, const float g) {
            if (v_lin <= 0.0f) {
                return (g < 0.0f) ? (g * PPISP_SRGB_INV_LINEAR_SLOPE) : 0.0f;
            }
            const float kneed = ppisp_soft_knee_linear(v_lin);
            const float d_knee = ppisp_soft_knee_linear_deriv(v_lin);
            const float d_srgb = ppisp_linear_to_srgb_deriv(kneed);
            return g * (d_srgb * d_knee);
        }
    } // namespace

    // Forward kernel (CHW layout). Processes a full-width row band starting at
    // y_offset within an image of full_height rows; vignetting is evaluated in
    // full-image coordinates so banded application matches the full-image pass.
    template <bool ApplyCRF, bool ClampWithoutCRF = true, bool LinearLight = false>
    __global__ void ppisp_forward_chw_kernel(int height, int width, int y_offset, int full_height, int num_cameras,
                                             int num_frames, const float* __restrict__ exposure_params,
                                             const VignettingChannelParams* __restrict__ vignetting_params,
                                             const ColorPPISPParams* __restrict__ color_params,
                                             const CRFPPISPChannelParams* __restrict__ crf_params,
                                             const float* __restrict__ rgb_in, float* __restrict__ rgb_out,
                                             int camera_idx, int frame_idx) {
        (void)num_cameras;
        (void)num_frames;
        __shared__ float s_exp_factor;
        __shared__ float3x3 s_H;
        __shared__ VignettingChannelParams s_vig[3];
        __shared__ float s_crf_toe[3];
        __shared__ float s_crf_shoulder[3];
        __shared__ float s_crf_gamma[3];
        __shared__ float s_crf_center[3];
        __shared__ float s_crf_a[3];
        __shared__ float s_crf_b[3];

        if (threadIdx.x == 0) {
            if (frame_idx != -1) {
                s_exp_factor = exp2f(ppisp_exposure_value(exposure_params[frame_idx]));
                s_H = ppisp_compute_homography(&color_params[frame_idx]);
            }
            if (camera_idx != -1) {
#pragma unroll
                for (int i = 0; i < 3; ++i) {
                    const VignettingChannelParams p = vignetting_params[camera_idx * 3 + i];
                    s_vig[i].cx = ppisp_finite_or_zero(p.cx);
                    s_vig[i].cy = ppisp_finite_or_zero(p.cy);
                    s_vig[i].alpha0 = ppisp_finite_or_zero(p.alpha0);
                    s_vig[i].alpha1 = ppisp_finite_or_zero(p.alpha1);
                    s_vig[i].alpha2 = ppisp_finite_or_zero(p.alpha2);
                }
                if constexpr (ApplyCRF) {
#pragma unroll
                    for (int i = 0; i < 3; ++i) {
                        const CRFPPISPChannelParams& p = crf_params[camera_idx * 3 + i];
                        const float toe = ppisp_bounded_positive_forward(p.toe, 0.3f);
                        const float shoulder = ppisp_bounded_positive_forward(p.shoulder, 0.3f);
                        const float gamma = ppisp_bounded_positive_forward(p.gamma, 0.1f);
                        const float center = ppisp_clamped_forward(p.center);
                        const float lerp_val = __fmaf_rn(shoulder - toe, center, toe);
                        const float a = __fdividef(shoulder * center, lerp_val);
                        s_crf_toe[i] = toe;
                        s_crf_shoulder[i] = shoulder;
                        s_crf_gamma[i] = gamma;
                        s_crf_center[i] = center;
                        s_crf_a[i] = a;
                        s_crf_b[i] = 1.0f - a;
                    }
                }
            }
        }
        __syncthreads();

        const int idx = blockIdx.x * blockDim.x + threadIdx.x;
        const int num_pixels = height * width;
        if (idx >= num_pixels)
            return;

        const int y = idx / width;
        const int x = idx - y * width;

        // Load RGB from CHW layout
        float3 rgb =
            make_float3(rgb_in[0 * num_pixels + idx], rgb_in[1 * num_pixels + idx], rgb_in[2 * num_pixels + idx]);
        if constexpr (LinearLight) {
            rgb = ppisp_srgb_to_linear(rgb);
        }

        // ISP Pipeline
        if (frame_idx != -1) {
            rgb = rgb * s_exp_factor;
        }

        if (camera_idx != -1) {
            const float res_x = static_cast<float>(width);
            const float res_y = static_cast<float>(full_height);
            const float max_res = fmaxf(res_x, res_y);
            const float2 uv = make_float2(__fdividef((x + 0.5f) - res_x * 0.5f, max_res),
                                          __fdividef((y_offset + y + 0.5f) - res_y * 0.5f, max_res));
            float rgb_arr[3] = {rgb.x, rgb.y, rgb.z};
#pragma unroll
            for (int i = 0; i < 3; ++i) {
                const VignettingChannelParams& p = s_vig[i];
                const float dx = uv.x - p.cx;
                const float dy = uv.y - p.cy;
                const float r2 = __fmaf_rn(dx, dx, dy * dy);
                const float r4 = r2 * r2;
                const float r6 = r4 * r2;
                float falloff = __fmaf_rn(p.alpha2, r6, __fmaf_rn(p.alpha1, r4, __fmaf_rn(p.alpha0, r2, 1.0f)));
                falloff = fmaxf(0.0f, fminf(1.0f, falloff));
                rgb_arr[i] *= falloff;
            }
            rgb = make_float3(rgb_arr[0], rgb_arr[1], rgb_arr[2]);
        }

        if (frame_idx != -1) {
            const float3 rgb_pos = make_float3(fmaxf(rgb.x, 0.0f), fmaxf(rgb.y, 0.0f), fmaxf(rgb.z, 0.0f));
            const float intensity = rgb_pos.x + rgb_pos.y + rgb_pos.z;
            const float3 rgi_in = make_float3(rgb_pos.x, rgb_pos.y, intensity);
            const float3 rgi_out = s_H * rgi_in;
            const float z_floor = 1.0e-4f * fabsf(intensity) + 1.0e-8f;
            const float z_safe = fmaxf(rgi_out.z, z_floor);
            const float norm_factor = __fdividef(intensity, z_safe);
            const float out_r = rgi_out.x * norm_factor;
            const float out_g = rgi_out.y * norm_factor;
            rgb = make_float3(out_r, out_g, intensity - out_r - out_g);
        }

        if constexpr (LinearLight) {
            if constexpr (ApplyCRF || ClampWithoutCRF) {
                if (camera_idx != -1) {
                    rgb = ppisp_soft_knee_linear(rgb);
                }
            }
            rgb = ppisp_linear_to_srgb(rgb);
            if constexpr (ApplyCRF) {
                if (camera_idx != -1) {
                    const float3 rgb_clamped = ppisp_clamp(rgb, 0.0f, 1.0f);
                    const float in_arr[3] = {rgb_clamped.x, rgb_clamped.y, rgb_clamped.z};
                    float out_arr[3];
#pragma unroll
                    for (int i = 0; i < 3; ++i) {
                        const float xv = in_arr[i];
                        const float center = s_crf_center[i];
                        float yv;
                        if (xv <= center) {
                            yv = s_crf_a[i] * __powf(__fdividef(xv, center), s_crf_toe[i]);
                        } else {
                            yv = 1.0f - s_crf_b[i] * __powf(__fdividef(1.0f - xv, 1.0f - center), s_crf_shoulder[i]);
                        }
                        out_arr[i] = __powf(fmaxf(0.0f, yv), s_crf_gamma[i]);
                    }
                    rgb = make_float3(out_arr[0], out_arr[1], out_arr[2]);
                }
            }
        } else if constexpr (ApplyCRF) {
            if (camera_idx != -1) {
                const float3 rgb_clamped = ppisp_clamp(rgb, 0.0f, 1.0f);
                const float in_arr[3] = {rgb_clamped.x, rgb_clamped.y, rgb_clamped.z};
                float out_arr[3];
#pragma unroll
                for (int i = 0; i < 3; ++i) {
                    const float xv = in_arr[i];
                    const float center = s_crf_center[i];
                    float yv;
                    if (xv <= center) {
                        yv = s_crf_a[i] * __powf(__fdividef(xv, center), s_crf_toe[i]);
                    } else {
                        yv = 1.0f - s_crf_b[i] * __powf(__fdividef(1.0f - xv, 1.0f - center), s_crf_shoulder[i]);
                    }
                    out_arr[i] = __powf(fmaxf(0.0f, yv), s_crf_gamma[i]);
                }
                rgb = make_float3(out_arr[0], out_arr[1], out_arr[2]);
            }
        } else if constexpr (ClampWithoutCRF) {
            if (camera_idx != -1) {
                rgb = ppisp_clamp(rgb, 0.0f, 1.0f);
            }
        }

        // Store output (CHW layout)
        rgb_out[0 * num_pixels + idx] = rgb.x;
        rgb_out[1 * num_pixels + idx] = rgb.y;
        rgb_out[2 * num_pixels + idx] = rgb.z;
    }

    template <typename InputT, bool LinearLight = false>
    __global__ void ppisp_inverse_chw_kernel(int height, int width, const float* __restrict__ exposure_params,
                                             const VignettingChannelParams* __restrict__ vignetting_params,
                                             const ColorPPISPParams* __restrict__ color_params,
                                             const InputT* __restrict__ rgb_in, float* __restrict__ rgb_out,
                                             int camera_idx, int frame_idx,
                                             const uint8_t* __restrict__ sky_mask_u8,
                                             const float* __restrict__ sky_mask_f32) {
        __shared__ float3 s_r0, s_r1, s_r2;
        __shared__ float s_sign;
        __shared__ float s_exp_inv;
        __shared__ VignettingChannelParams s_vig[3];
        if (threadIdx.x == 0) {
            const float3x3 H = ppisp_compute_homography(&color_params[frame_idx]);
            const float3 c0 = make_float3(H(0, 0), H(1, 0), H(2, 0));
            const float3 c1 = make_float3(H(0, 1), H(1, 1), H(2, 1));
            const float3 c2 = make_float3(H(0, 2), H(1, 2), H(2, 2));
            const float3 r0 = ppisp_cross(c1, c2);
            s_r0 = r0;
            s_r1 = ppisp_cross(c2, c0);
            s_r2 = ppisp_cross(c0, c1);
            s_sign = ppisp_dot(c0, r0) < 0.0f ? -1.0f : 1.0f;
            s_exp_inv = exp2f(-ppisp_exposure_value(exposure_params[frame_idx]));
#pragma unroll
            for (int i = 0; i < 3; ++i) {
                const VignettingChannelParams p = vignetting_params[camera_idx * 3 + i];
                s_vig[i].cx = ppisp_finite_or_zero(p.cx);
                s_vig[i].cy = ppisp_finite_or_zero(p.cy);
                s_vig[i].alpha0 = ppisp_finite_or_zero(p.alpha0);
                s_vig[i].alpha1 = ppisp_finite_or_zero(p.alpha1);
                s_vig[i].alpha2 = ppisp_finite_or_zero(p.alpha2);
            }
        }
        __syncthreads();

        const int idx = blockIdx.x * blockDim.x + threadIdx.x;
        const int num_pixels = height * width;
        if (idx >= num_pixels)
            return;
        if (sky_mask_u8 != nullptr) {
            const uint8_t mv = sky_mask_u8[idx];
            if (mv < kMaskSegmentByteMin || mv > kMaskKeepByteMin)
                return;
        } else if (sky_mask_f32 != nullptr) {
            const float mv = sky_mask_f32[idx];
            if (!(mv >= kMaskSegmentMin && mv <= kMaskKeepMin))
                return;
        }
        float3 raw_rgb;
        if constexpr (std::is_same_v<InputT, uint8_t>) {
            constexpr float kInv255 = 1.0f / 255.0f;
            raw_rgb = make_float3(static_cast<float>(rgb_in[idx]) * kInv255,
                                  static_cast<float>(rgb_in[num_pixels + idx]) * kInv255,
                                  static_cast<float>(rgb_in[2 * num_pixels + idx]) * kInv255);
        } else {
            raw_rgb = make_float3(rgb_in[idx], rgb_in[num_pixels + idx], rgb_in[2 * num_pixels + idx]);
        }
        if constexpr (LinearLight) {
            raw_rgb = ppisp_srgb_to_linear(raw_rgb);
            if (camera_idx != -1) {
                const bool is_sky_photo = (sky_mask_u8 != nullptr || sky_mask_f32 != nullptr);
                if (is_sky_photo) {
                    // Sensor-captured sky photographs are 8-bit quantized & right-censored at 255
                    // rather than produced by analytic per-channel soft-knee roll-off: invert above-
                    // knee highlights via max-channel norm (hue-preserving for bright blue/sunset skies)
                    // and smoothly desaturate ONLY multi-channel near-white sensor-clipped glare
                    // (m_lin > 0.88 && min_lin > 0.72) so minor 1-4 LSB sun-glare clipping asymmetry
                    // (e.g. RGB = 255, 252, 244) cannot diverge into salmon/orange without whitewashing
                    // chromatic bright skies (e.g. RGB = 130, 190, 254).
                    const float m_lin = fmaxf(raw_rgb.x, fmaxf(raw_rgb.y, raw_rgb.z));
                    if (m_lin > PPISP_SOFT_KNEE_LIN_START) {
                        const float min_lin = fminf(raw_rgb.x, fminf(raw_rgb.y, raw_rgb.z));
                        const float clip_t = fminf(1.0f, fmaxf(0.0f, (m_lin - 0.88f) * 10.0f));
                        const float neutral_t = fminf(1.0f, fmaxf(0.0f, (min_lin - 0.72f) * (1.0f / 0.14f)));
                        const float desat_t = clip_t * neutral_t;
                        raw_rgb.x += desat_t * (m_lin - raw_rgb.x);
                        raw_rgb.y += desat_t * (m_lin - raw_rgb.y);
                        raw_rgb.z += desat_t * (m_lin - raw_rgb.z);
                        const float inv_scale = ppisp_soft_knee_linear_inv(m_lin) / m_lin;
                        raw_rgb = raw_rgb * inv_scale;
                    }
                } else {
                    raw_rgb = make_float3(ppisp_soft_knee_linear_inv(raw_rgb.x),
                                          ppisp_soft_knee_linear_inv(raw_rgb.y),
                                          ppisp_soft_knee_linear_inv(raw_rgb.z));
                }
            }
        }
        const float3 rgb_pos = make_float3(fmaxf(raw_rgb.x, 0.0f), fmaxf(raw_rgb.y, 0.0f), fmaxf(raw_rgb.z, 0.0f));
        const float intensity = rgb_pos.x + rgb_pos.y + rgb_pos.z;
        const float3 rgi_out = make_float3(rgb_pos.x, rgb_pos.y, intensity);
        const float3 rgi = make_float3(ppisp_dot(s_r0, rgi_out), ppisp_dot(s_r1, rgi_out), ppisp_dot(s_r2, rgi_out)) * s_sign;
        const float z_floor = 1.0e-4f * fabsf(intensity) + 1.0e-8f;
        const float scale = __fdividef(intensity, fmaxf(rgi.z, z_floor));
        const float out_r = rgi.x * scale;
        const float out_g = rgi.y * scale;
        float out_arr[3] = {out_r, out_g, intensity - out_r - out_g};

        const int y = idx / width;
        const int x = idx - y * width;
        const float res_x = static_cast<float>(width);
        const float res_y = static_cast<float>(height);
        const float max_res = fmaxf(res_x, res_y);
        const float2 uv = make_float2(__fdividef((x + 0.5f) - res_x * 0.5f, max_res),
                                      __fdividef((y + 0.5f) - res_y * 0.5f, max_res));
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            const VignettingChannelParams& p = s_vig[i];
            const float dx = uv.x - p.cx;
            const float dy = uv.y - p.cy;
            const float r2 = __fmaf_rn(dx, dx, dy * dy);
            const float r4 = r2 * r2;
            const float falloff = __fmaf_rn(p.alpha2, r4 * r2, __fmaf_rn(p.alpha1, r4, __fmaf_rn(p.alpha0, r2, 1.0f)));
            out_arr[i] = __fdividef(out_arr[i], fmaxf(PPISP_MIN_INVERSE_FALLOFF, fminf(1.0f, falloff))) * s_exp_inv;
            if constexpr (LinearLight) {
                out_arr[i] = ppisp_linear_to_srgb(out_arr[i]);
            }
        }
        rgb_out[idx] = out_arr[0];
        rgb_out[num_pixels + idx] = out_arr[1];
        rgb_out[2 * num_pixels + idx] = out_arr[2];
    }

    // Backward kernel (CHW layout): hoists frame/camera params & homography into SMEM,
    // accumulates linear grad_H per thread and calls ppisp_compute_homography_bwd ONCE per block,
    // and optionally fuses an auxiliary RGB-only backward pass (DualAux) reusing forward state.
    template <int BLOCK_SIZE, bool ClampMain = true, bool DualAux = false, bool ClampAux = false,
              bool AccumParams = true, bool AccumVig = AccumParams, bool LinearLight = false>
    __global__ void __launch_bounds__(BLOCK_SIZE, AccumVig ? 2 : 3)
    ppisp_backward_chw_kernel(int height, int width, int num_cameras, int num_frames,
                                              const float* __restrict__ exposure_params,
                                              const VignettingChannelParams* __restrict__ vignetting_params,
                                              const ColorPPISPParams* __restrict__ color_params,
                                              const float* __restrict__ rgb_in, const float* grad_rgb_out,
                                              float* __restrict__ grad_exposure_params,
                                              VignettingChannelParams* __restrict__ grad_vignetting_params,
                                              ColorPPISPParams* __restrict__ grad_color_params,
                                              float* grad_rgb_in, float* aux_grad_io,
                                              int camera_idx, int frame_idx,
                                              bool mask_aux_lt_one = false,
                                              float exposure_bleach_reg = 0.0f,
                                              const float* __restrict__ fg_alpha_hw = nullptr,
                                              int full_num_pixels = 0) {
        (void)num_cameras;
        (void)num_frames;
        constexpr int WARP_SIZE = 32;
        constexpr int NUM_WARPS = BLOCK_SIZE / WARP_SIZE;
        static_assert(BLOCK_SIZE % WARP_SIZE == 0, "BLOCK_SIZE must be a multiple of 32");

        const int num_pixels = height * width;
        const int tid = static_cast<int>(threadIdx.x);
        const int lane = tid & (WARP_SIZE - 1);
        const int warp = tid / WARP_SIZE;
        const int stride = static_cast<int>(gridDim.x) * BLOCK_SIZE;

        __shared__ float s_exp_factor;
        __shared__ int s_exp_has_grad;
        __shared__ float s_bleach_per_px;
        __shared__ float3x3 s_H;
        __shared__ float3x3 s_H_T;
        __shared__ VignettingChannelParams s_vig[3];
        __shared__ int s_vig_non_identity;
        if (tid == 0) {
            s_bleach_per_px = 0.0f;
            if (frame_idx != -1) {
                const float exp_raw = exposure_params[frame_idx];
                s_exp_factor = exp2f(ppisp_exposure_value(exp_raw));
                s_exp_has_grad = (isfinite(exp_raw) &&
                                  exp_raw > PPISP_MIN_EXPOSURE_EV &&
                                  exp_raw < PPISP_MAX_EXPOSURE_EV)
                                     ? 1
                                     : 0;
                if constexpr (AccumParams && LinearLight) {
                    const int norm_pixels = (full_num_pixels > 0) ? full_num_pixels : num_pixels;
                    if (exposure_bleach_reg > 0.0f && s_exp_has_grad && exp_raw < 0.0f && norm_pixels > 0) {
                        s_bleach_per_px =
                            exposure_bleach_reg * fminf(-exp_raw, 1.0f) / static_cast<float>(norm_pixels);
                    }
                }
                const float3x3 H = ppisp_compute_homography(&color_params[frame_idx]);
                s_H = H;
                s_H_T = ppisp_transpose(H);
            }
            int vig_active = 0;
            if (camera_idx != -1) {
#pragma unroll
                for (int i = 0; i < 3; ++i) {
                    const VignettingChannelParams p = vignetting_params[camera_idx * 3 + i];
                    s_vig[i].cx = ppisp_finite_or_zero(p.cx);
                    s_vig[i].cy = ppisp_finite_or_zero(p.cy);
                    s_vig[i].alpha0 = ppisp_finite_or_zero(p.alpha0);
                    s_vig[i].alpha1 = ppisp_finite_or_zero(p.alpha1);
                    s_vig[i].alpha2 = ppisp_finite_or_zero(p.alpha2);
                    if (s_vig[i].alpha0 != 0.0f || s_vig[i].alpha1 != 0.0f || s_vig[i].alpha2 != 0.0f) {
                        vig_active = 1;
                    }
                }
            }
            s_vig_non_identity = vig_active;
        }
        __syncthreads();

        const float res_x = static_cast<float>(width);
        const float res_y = static_cast<float>(height);
        const float max_res = fmaxf(res_x, res_y);
        const bool eval_vig = (camera_idx != -1) && (AccumVig || (s_vig_non_identity != 0));

        // Per-thread gradient accumulators (unused when AccumParams == false)
        float grad_exposure_local = 0.0f;
        float grad_H_local[9] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        VignettingChannelParams grad_vignetting_local[AccumVig ? 3 : 1] = {};

        for (int idx = static_cast<int>(blockIdx.x) * BLOCK_SIZE + tid; idx < num_pixels; idx += stride) {
            float3 main_grad = make_float3(grad_rgb_out[0 * num_pixels + idx], grad_rgb_out[1 * num_pixels + idx],
                                           grad_rgb_out[2 * num_pixels + idx]);
            const bool main_nz = (main_grad.x != 0.0f || main_grad.y != 0.0f || main_grad.z != 0.0f);
            float3 aux_grad = make_float3(0.0f, 0.0f, 0.0f);
            bool aux_nz = false;
            if constexpr (DualAux) {
                aux_grad = make_float3(aux_grad_io[0 * num_pixels + idx], aux_grad_io[1 * num_pixels + idx],
                                       aux_grad_io[2 * num_pixels + idx]);
                aux_nz = (aux_grad.x != 0.0f || aux_grad.y != 0.0f || aux_grad.z != 0.0f);
            }

            if (!main_nz && !aux_nz) {
                grad_rgb_in[0 * num_pixels + idx] = 0.0f;
                grad_rgb_in[1 * num_pixels + idx] = 0.0f;
                grad_rgb_in[2 * num_pixels + idx] = 0.0f;
                if constexpr (DualAux) {
                    aux_grad_io[0 * num_pixels + idx] = 0.0f;
                    aux_grad_io[1 * num_pixels + idx] = 0.0f;
                    aux_grad_io[2 * num_pixels + idx] = 0.0f;
                }
                continue;
            }

            // Load input from CHW
            const float3 rgb_srgb_input = make_float3(
                rgb_in[0 * num_pixels + idx], rgb_in[1 * num_pixels + idx], rgb_in[2 * num_pixels + idx]);
            const float3 rgb_input = LinearLight ? ppisp_srgb_to_linear(rgb_srgb_input) : rgb_srgb_input;
            const float3 in_srgb_deriv = LinearLight
                                             ? make_float3(ppisp_srgb_to_linear_deriv(rgb_srgb_input.x),
                                                           ppisp_srgb_to_linear_deriv(rgb_srgb_input.y),
                                                           ppisp_srgb_to_linear_deriv(rgb_srgb_input.z))
                                             : make_float3(1.0f, 1.0f, 1.0f);

            // Recompute forward pass once (shared between main_grad and aux_grad)
            float3 rgb = rgb_input;
            float3 rgb_after_exp = rgb;
            if (frame_idx != -1) {
                rgb_after_exp = rgb * s_exp_factor;
                rgb = rgb_after_exp;
            }

            float dx_v[AccumVig ? 3 : 1] = {};
            float dy_v[AccumVig ? 3 : 1] = {};
            float r2_v[AccumVig ? 3 : 1] = {};
            float falloff_raw[AccumVig ? 3 : 1] = {};
            float falloff_clamped[3] = {1.0f, 1.0f, 1.0f};
            float3 rgb_after_vig = rgb;
            if (eval_vig) {
                const int y = idx / width;
                const int x = idx - y * width;
                const float2 uv = make_float2(__fdividef((x + 0.5f) - res_x * 0.5f, max_res),
                                              __fdividef((y + 0.5f) - res_y * 0.5f, max_res));
                float rgb_arr[3] = {rgb.x, rgb.y, rgb.z};
#pragma unroll
                for (int i = 0; i < 3; ++i) {
                    const VignettingChannelParams& p = s_vig[i];
                    const float dx = uv.x - p.cx;
                    const float dy = uv.y - p.cy;
                    const float r2 = __fmaf_rn(dx, dx, dy * dy);
                    const float r4 = r2 * r2;
                    const float r6 = r4 * r2;
                    const float f = __fmaf_rn(p.alpha2, r6, __fmaf_rn(p.alpha1, r4, __fmaf_rn(p.alpha0, r2, 1.0f)));
                    const float fc = fmaxf(0.0f, fminf(1.0f, f));
                    if constexpr (AccumVig) {
                        dx_v[i] = dx;
                        dy_v[i] = dy;
                        r2_v[i] = r2;
                        falloff_raw[i] = f;
                    }
                    falloff_clamped[i] = fc;
                    rgb_arr[i] *= fc;
                }
                rgb_after_vig = make_float3(rgb_arr[0], rgb_arr[1], rgb_arr[2]);
                rgb = rgb_after_vig;
            }

            float3 rgi_in = make_float3(0.0f, 0.0f, 0.0f);
            float3 rgi_out = make_float3(0.0f, 0.0f, 0.0f);
            float z_floor = 1.0e-8f;
            float z_safe = 1.0e-8f;
            float norm_factor = 1.0f;
            float3 rgb_after_color = rgb;
            if (frame_idx != -1) {
                const float3 rgb_pos = make_float3(fmaxf(rgb.x, 0.0f), fmaxf(rgb.y, 0.0f), fmaxf(rgb.z, 0.0f));
                const float intensity = rgb_pos.x + rgb_pos.y + rgb_pos.z;
                rgi_in = make_float3(rgb_pos.x, rgb_pos.y, intensity);
                rgi_out = s_H * rgi_in;
                z_floor = 1.0e-4f * fabsf(intensity) + 1.0e-8f;
                z_safe = fmaxf(rgi_out.z, z_floor);
                norm_factor = __fdividef(intensity, z_safe);
                const float out_r = rgi_out.x * norm_factor;
                const float out_g = rgi_out.y * norm_factor;
                rgb_after_color = make_float3(out_r, out_g, intensity - out_r - out_g);
            }

            // Main backward pass (full RGB + parameter gradients when AccumParams == true)
            if (main_nz) {
                if constexpr (LinearLight) {
                    if constexpr (ClampMain) {
                        if (camera_idx != -1) {
                            main_grad.x = ppisp_linear_soft_knee_to_srgb_bwd_grad(rgb_after_color.x, main_grad.x);
                            main_grad.y = ppisp_linear_soft_knee_to_srgb_bwd_grad(rgb_after_color.y, main_grad.y);
                            main_grad.z = ppisp_linear_soft_knee_to_srgb_bwd_grad(rgb_after_color.z, main_grad.z);
                        } else {
                            main_grad.x *= ppisp_linear_to_srgb_deriv(rgb_after_color.x);
                            main_grad.y *= ppisp_linear_to_srgb_deriv(rgb_after_color.y);
                            main_grad.z *= ppisp_linear_to_srgb_deriv(rgb_after_color.z);
                        }
                    } else {
                        main_grad.x *= ppisp_linear_to_srgb_deriv(rgb_after_color.x);
                        main_grad.y *= ppisp_linear_to_srgb_deriv(rgb_after_color.y);
                        main_grad.z *= ppisp_linear_to_srgb_deriv(rgb_after_color.z);
                    }
                } else if constexpr (ClampMain) {
                    if (camera_idx != -1) {
                        main_grad.x = ppisp_clamp_bwd_grad(rgb_after_color.x, main_grad.x);
                        main_grad.y = ppisp_clamp_bwd_grad(rgb_after_color.y, main_grad.y);
                        main_grad.z = ppisp_clamp_bwd_grad(rgb_after_color.z, main_grad.z);
                    }
                }

                if (frame_idx != -1) {
                    const float gx = main_grad.x - main_grad.z;
                    const float gy = main_grad.y - main_grad.z;
                    float3 grad_rgi_out;
                    grad_rgi_out.x = gx * norm_factor;
                    grad_rgi_out.y = gy * norm_factor;
                    const float grad_norm_factor = gx * rgi_out.x + gy * rgi_out.y;
                    float grad_intensity = main_grad.z;
                    if (rgi_out.z > z_floor) {
                        grad_rgi_out.z = -grad_norm_factor * norm_factor / z_safe;
                        grad_intensity += __fdividef(grad_norm_factor, z_safe);
                    } else {
                        grad_rgi_out.z = 0.0f;
                        grad_intensity += grad_norm_factor * __fdividef(1.0e-8f, z_safe * z_safe);
                    }
                    if constexpr (AccumParams) {
                        grad_H_local[0] = __fmaf_rn(grad_rgi_out.x, rgi_in.x, grad_H_local[0]);
                        grad_H_local[1] = __fmaf_rn(grad_rgi_out.x, rgi_in.y, grad_H_local[1]);
                        grad_H_local[2] = __fmaf_rn(grad_rgi_out.x, rgi_in.z, grad_H_local[2]);
                        grad_H_local[3] = __fmaf_rn(grad_rgi_out.y, rgi_in.x, grad_H_local[3]);
                        grad_H_local[4] = __fmaf_rn(grad_rgi_out.y, rgi_in.y, grad_H_local[4]);
                        grad_H_local[5] = __fmaf_rn(grad_rgi_out.y, rgi_in.z, grad_H_local[5]);
                        grad_H_local[6] = __fmaf_rn(grad_rgi_out.z, rgi_in.x, grad_H_local[6]);
                        grad_H_local[7] = __fmaf_rn(grad_rgi_out.z, rgi_in.y, grad_H_local[7]);
                        grad_H_local[8] = __fmaf_rn(grad_rgi_out.z, rgi_in.z, grad_H_local[8]);
                    }
                    const float3 grad_rgi_in = s_H_T * grad_rgi_out;
                    main_grad.x = (rgb_after_vig.x < 0.0f) ? 0.0f : (grad_rgi_in.x + grad_rgi_in.z + grad_intensity);
                    main_grad.y = (rgb_after_vig.y < 0.0f) ? 0.0f : (grad_rgi_in.y + grad_rgi_in.z + grad_intensity);
                    main_grad.z = (rgb_after_vig.z < 0.0f) ? 0.0f : (grad_rgi_in.z + grad_intensity);
                }

                if (eval_vig) {
                    const float rgb_exp_arr[3] = {rgb_after_exp.x, rgb_after_exp.y, rgb_after_exp.z};
                    float g_arr[3] = {main_grad.x, main_grad.y, main_grad.z};
#pragma unroll
                    for (int i = 0; i < 3; ++i) {
                        const float g_out = g_arr[i];
                        g_arr[i] = g_out * falloff_clamped[i];
                        if constexpr (AccumVig) {
                            const float f = falloff_raw[i];
                            if (f >= 0.0f && f <= 1.0f) {
                                const VignettingChannelParams& p = s_vig[i];
                                const float r2 = r2_v[i];
                                const float r4 = r2 * r2;
                                const float r6 = r4 * r2;
                                const float grad_falloff = g_out * rgb_exp_arr[i];
                                grad_vignetting_local[i].alpha0 += grad_falloff * r2;
                                grad_vignetting_local[i].alpha1 += grad_falloff * r4;
                                grad_vignetting_local[i].alpha2 += grad_falloff * r6;
                                const float grad_r2 = grad_falloff *
                                                      __fmaf_rn(3.0f * p.alpha2, r4,
                                                                __fmaf_rn(2.0f * p.alpha1, r2, p.alpha0));
                                grad_vignetting_local[i].cx += -grad_r2 * 2.0f * dx_v[i];
                                grad_vignetting_local[i].cy += -grad_r2 * 2.0f * dy_v[i];
                            }
                        }
                    }
                    main_grad = make_float3(g_arr[0], g_arr[1], g_arr[2]);
                }

                if (frame_idx != -1) {
                    if constexpr (AccumParams) {
                        if (s_exp_has_grad) {
                            const float grad_exp_px = ppisp_dot(main_grad, rgb_after_exp) * 0.69314718f;
                            if (isfinite(grad_exp_px))
                                grad_exposure_local += grad_exp_px;
                            if constexpr (LinearLight) {
                                if (s_bleach_per_px > 0.0f) {
                                    const bool fg_ok = (fg_alpha_hw == nullptr) || (fg_alpha_hw[idx] > 0.5f);
                                    if (fg_ok) {
                                        const float c_max =
                                            fmaxf(rgb_srgb_input.x, fmaxf(rgb_srgb_input.y, rgb_srgb_input.z));
                                        if (c_max > 0.85f && isfinite(c_max)) {
                                            const float ex = fminf(c_max - 0.85f, 1.0f);
                                            grad_exposure_local -= s_bleach_per_px * (ex * ex);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    main_grad = main_grad * s_exp_factor;
                }

                if constexpr (LinearLight) {
                    main_grad.x *= in_srgb_deriv.x;
                    main_grad.y *= in_srgb_deriv.y;
                    main_grad.z *= in_srgb_deriv.z;
                }
                grad_rgb_in[0 * num_pixels + idx] = main_grad.x;
                grad_rgb_in[1 * num_pixels + idx] = main_grad.y;
                grad_rgb_in[2 * num_pixels + idx] = main_grad.z;
            } else {
                grad_rgb_in[0 * num_pixels + idx] = 0.0f;
                grad_rgb_in[1 * num_pixels + idx] = 0.0f;
                grad_rgb_in[2 * num_pixels + idx] = 0.0f;
            }

            // Auxiliary RGB-only backward pass (never accumulates parameter gradients)
            if constexpr (DualAux) {
                if (aux_nz) {
                    if constexpr (LinearLight) {
                        if (mask_aux_lt_one) {
                            // raw_loss_input == soft-kneed sRGB output (when camera_idx != -1): exact
                            // derivative is 0 for x <= 0 and d(linear_to_srgb)/dy * d(soft_knee)/dx for x > 0.
                            if (camera_idx != -1) {
                                aux_grad.x = (rgb_after_color.x <= 0.0f)
                                                 ? 0.0f
                                                 : ppisp_linear_soft_knee_to_srgb_bwd_grad(rgb_after_color.x, aux_grad.x);
                                aux_grad.y = (rgb_after_color.y <= 0.0f)
                                                 ? 0.0f
                                                 : ppisp_linear_soft_knee_to_srgb_bwd_grad(rgb_after_color.y, aux_grad.y);
                                aux_grad.z = (rgb_after_color.z <= 0.0f)
                                                 ? 0.0f
                                                 : ppisp_linear_soft_knee_to_srgb_bwd_grad(rgb_after_color.z, aux_grad.z);
                            } else {
                                aux_grad.x = (rgb_after_color.x <= 0.0f)
                                                 ? 0.0f
                                                 : aux_grad.x * ppisp_linear_to_srgb_deriv(rgb_after_color.x);
                                aux_grad.y = (rgb_after_color.y <= 0.0f)
                                                 ? 0.0f
                                                 : aux_grad.y * ppisp_linear_to_srgb_deriv(rgb_after_color.y);
                                aux_grad.z = (rgb_after_color.z <= 0.0f)
                                                 ? 0.0f
                                                 : aux_grad.z * ppisp_linear_to_srgb_deriv(rgb_after_color.z);
                            }
                        } else if constexpr (ClampAux) {
                            if (camera_idx != -1) {
                                aux_grad.x = ppisp_linear_soft_knee_to_srgb_bwd_grad(rgb_after_color.x, aux_grad.x);
                                aux_grad.y = ppisp_linear_soft_knee_to_srgb_bwd_grad(rgb_after_color.y, aux_grad.y);
                                aux_grad.z = ppisp_linear_soft_knee_to_srgb_bwd_grad(rgb_after_color.z, aux_grad.z);
                            } else {
                                aux_grad.x *= ppisp_linear_to_srgb_deriv(rgb_after_color.x);
                                aux_grad.y *= ppisp_linear_to_srgb_deriv(rgb_after_color.y);
                                aux_grad.z *= ppisp_linear_to_srgb_deriv(rgb_after_color.z);
                            }
                        } else {
                            aux_grad.x *= ppisp_linear_to_srgb_deriv(rgb_after_color.x);
                            aux_grad.y *= ppisp_linear_to_srgb_deriv(rgb_after_color.y);
                            aux_grad.z *= ppisp_linear_to_srgb_deriv(rgb_after_color.z);
                        }
                    } else {
                        if (mask_aux_lt_one) {
                            if (rgb_after_color.x <= 0.0f || rgb_after_color.x >= 1.0f)
                                aux_grad.x = 0.0f;
                            if (rgb_after_color.y <= 0.0f || rgb_after_color.y >= 1.0f)
                                aux_grad.y = 0.0f;
                            if (rgb_after_color.z <= 0.0f || rgb_after_color.z >= 1.0f)
                                aux_grad.z = 0.0f;
                        }
                        if constexpr (ClampAux) {
                            if (camera_idx != -1) {
                                aux_grad.x = ppisp_clamp_bwd_grad(rgb_after_color.x, aux_grad.x);
                                aux_grad.y = ppisp_clamp_bwd_grad(rgb_after_color.y, aux_grad.y);
                                aux_grad.z = ppisp_clamp_bwd_grad(rgb_after_color.z, aux_grad.z);
                            }
                        }
                    }

                    if (frame_idx != -1) {
                        const float agx = aux_grad.x - aux_grad.z;
                        const float agy = aux_grad.y - aux_grad.z;
                        float3 agrad_rgi_out;
                        agrad_rgi_out.x = agx * norm_factor;
                        agrad_rgi_out.y = agy * norm_factor;
                        const float agrad_norm = agx * rgi_out.x + agy * rgi_out.y;
                        float agrad_int = aux_grad.z;
                        if (rgi_out.z > z_floor) {
                            agrad_rgi_out.z = -agrad_norm * norm_factor / z_safe;
                            agrad_int += __fdividef(agrad_norm, z_safe);
                        } else {
                            agrad_rgi_out.z = 0.0f;
                            agrad_int += agrad_norm * __fdividef(1.0e-8f, z_safe * z_safe);
                        }
                        const float3 agrad_rgi_in = s_H_T * agrad_rgi_out;
                        aux_grad.x = (rgb_after_vig.x < 0.0f) ? 0.0f : (agrad_rgi_in.x + agrad_rgi_in.z + agrad_int);
                        aux_grad.y = (rgb_after_vig.y < 0.0f) ? 0.0f : (agrad_rgi_in.y + agrad_rgi_in.z + agrad_int);
                        aux_grad.z = (rgb_after_vig.z < 0.0f) ? 0.0f : (agrad_rgi_in.z + agrad_int);
                    }

                    if (eval_vig) {
                        aux_grad.x *= falloff_clamped[0];
                        aux_grad.y *= falloff_clamped[1];
                        aux_grad.z *= falloff_clamped[2];
                    }

                    if (frame_idx != -1) {
                        aux_grad = aux_grad * s_exp_factor;
                    }
                    if constexpr (LinearLight) {
                        aux_grad.x *= in_srgb_deriv.x;
                        aux_grad.y *= in_srgb_deriv.y;
                        aux_grad.z *= in_srgb_deriv.z;
                    }

                    aux_grad_io[0 * num_pixels + idx] = aux_grad.x;
                    aux_grad_io[1 * num_pixels + idx] = aux_grad.y;
                    aux_grad_io[2 * num_pixels + idx] = aux_grad.z;
                } else {
                    aux_grad_io[0 * num_pixels + idx] = 0.0f;
                    aux_grad_io[1 * num_pixels + idx] = 0.0f;
                    aux_grad_io[2 * num_pixels + idx] = 0.0f;
                }
            }
        }

        if constexpr (AccumParams) {
            // Single-barrier warp-shuffle block reduction over active parameter accumulators:
            // [0]: exposure, [1..9]: linear grad_H (9 floats), [10..24]: vignetting (15 floats when AccumVig).
            constexpr int kNumAcc = AccumVig ? 25 : 10;
            float acc[kNumAcc];
            acc[0] = grad_exposure_local;
#pragma unroll
            for (int i = 0; i < 9; ++i) {
                acc[1 + i] = grad_H_local[i];
            }
            if constexpr (AccumVig) {
#pragma unroll
                for (int ch = 0; ch < 3; ++ch) {
                    acc[10 + ch * 5 + 0] = grad_vignetting_local[ch].cx;
                    acc[10 + ch * 5 + 1] = grad_vignetting_local[ch].cy;
                    acc[10 + ch * 5 + 2] = grad_vignetting_local[ch].alpha0;
                    acc[10 + ch * 5 + 3] = grad_vignetting_local[ch].alpha1;
                    acc[10 + ch * 5 + 4] = grad_vignetting_local[ch].alpha2;
                }
            }

            const bool want_exp = (frame_idx != -1 && grad_exposure_params != nullptr);
            const bool want_col = (frame_idx != -1 && grad_color_params != nullptr);
            const bool want_vig = AccumVig && (camera_idx != -1 && grad_vignetting_params != nullptr);
            __shared__ float warp_sums[kNumAcc * NUM_WARPS];
            const int k_begin = want_exp ? 0 : (want_col ? 1 : (want_vig ? 10 : kNumAcc));
            const int k_end = want_vig ? 25 : (want_col ? 10 : (want_exp ? 1 : 0));
            for (int k = k_begin; k < k_end; ++k) {
                if (k == 0 && !want_exp)
                    continue;
                if (k >= 1 && k < 10 && !want_col)
                    continue;
                float val = acc[k];
#pragma unroll
                for (int offset = WARP_SIZE >> 1; offset > 0; offset >>= 1) {
                    val += __shfl_down_sync(0xffffffffu, val, offset);
                }
                if (lane == 0) {
                    warp_sums[k * NUM_WARPS + warp] = val;
                }
            }
            __syncthreads();

            if (want_exp && tid == 0) {
                float sum = 0.0f;
#pragma unroll
                for (int w = 0; w < NUM_WARPS; ++w) {
                    sum += warp_sums[0 * NUM_WARPS + w];
                }
                if (sum != 0.0f) {
                    atomicAdd(&grad_exposure_params[frame_idx], sum);
                }
            } else if (want_col && tid == 1) {
                float3x3 block_grad_H;
                bool any_nz = false;
#pragma unroll
                for (int i = 0; i < 9; ++i) {
                    float s = 0.0f;
#pragma unroll
                    for (int w = 0; w < NUM_WARPS; ++w) {
                        s += warp_sums[(1 + i) * NUM_WARPS + w];
                    }
                    block_grad_H.m[i] = s;
                    if (s != 0.0f)
                        any_nz = true;
                }
                if (any_nz) {
                    ColorPPISPParams block_grad_color = {{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};
                    ppisp_compute_homography_bwd(&color_params[frame_idx], block_grad_H, &block_grad_color);
                    ColorPPISPParams* out_c = &grad_color_params[frame_idx];
                    if (block_grad_color.b.x != 0.0f) atomicAdd(&out_c->b.x, block_grad_color.b.x);
                    if (block_grad_color.b.y != 0.0f) atomicAdd(&out_c->b.y, block_grad_color.b.y);
                    if (block_grad_color.r.x != 0.0f) atomicAdd(&out_c->r.x, block_grad_color.r.x);
                    if (block_grad_color.r.y != 0.0f) atomicAdd(&out_c->r.y, block_grad_color.r.y);
                    if (block_grad_color.g.x != 0.0f) atomicAdd(&out_c->g.x, block_grad_color.g.x);
                    if (block_grad_color.g.y != 0.0f) atomicAdd(&out_c->g.y, block_grad_color.g.y);
                    if (block_grad_color.n.x != 0.0f) atomicAdd(&out_c->n.x, block_grad_color.n.x);
                    if (block_grad_color.n.y != 0.0f) atomicAdd(&out_c->n.y, block_grad_color.n.y);
                }
            }
            if constexpr (AccumVig) {
                if (want_vig && tid >= 10 && tid < 25) {
                    float sum = 0.0f;
#pragma unroll
                    for (int w = 0; w < NUM_WARPS; ++w) {
                        sum += warp_sums[tid * NUM_WARPS + w];
                    }
                    if (sum != 0.0f) {
                        const int v = tid - 10;
                        VignettingChannelParams* out_v = &grad_vignetting_params[camera_idx * 3 + (v / 5)];
                        switch (v % 5) {
                        case 0: atomicAdd(&out_v->cx, sum); break;
                        case 1: atomicAdd(&out_v->cy, sum); break;
                        case 2: atomicAdd(&out_v->alpha0, sum); break;
                        case 3: atomicAdd(&out_v->alpha1, sum); break;
                        default: atomicAdd(&out_v->alpha2, sum); break;
                        }
                    }
                }
            }
        }
    }

    __device__ __forceinline__ void ppisp_adam_one(float* params, float* exp_avg, float* exp_avg_sq,
                                                   const float* grad, int idx, float lr, float beta1,
                                                   float beta2, float bc1_rcp, float bc2_sqrt_rcp, float eps,
                                                   float* grad_zero = nullptr) {
        const bool valid_param = isfinite(params[idx]);
        const float parameter = valid_param ? params[idx] : 0.0f;
        const float raw_g = grad[idx];
        if (grad_zero != nullptr && raw_g != 0.0f) {
            grad_zero[idx] = 0.0f;
        }
        const float g = valid_param && isfinite(raw_g) ? raw_g : 0.0f;
        float m = valid_param && isfinite(exp_avg[idx]) ? exp_avg[idx] : 0.0f;
        float v = valid_param && isfinite(exp_avg_sq[idx]) && exp_avg_sq[idx] >= 0.0f
                      ? exp_avg_sq[idx]
                      : 0.0f;

        m = beta1 * m + (1.0f - beta1) * g;
        v = beta2 * v + (1.0f - beta2) * g * g;

        const float m_hat = m * bc1_rcp;
        const float v_hat_sqrt = sqrtf(v) * bc2_sqrt_rcp;
        const float updated = parameter - lr * m_hat / (v_hat_sqrt + eps);

        if (isfinite(updated) && isfinite(m) && isfinite(v)) {
            params[idx] = updated;
            exp_avg[idx] = m;
            exp_avg_sq[idx] = v;
        } else {
            params[idx] = parameter;
            exp_avg[idx] = 0.0f;
            exp_avg_sq[idx] = 0.0f;
        }
    }

    __global__ void ppisp_adam_update_batched_kernel(PPISPAdamGroup g0, PPISPAdamGroup g1, PPISPAdamGroup g2,
                                                     PPISPAdamGroup g3, float lr, float beta1, float beta2,
                                                     float bc1_rcp, float bc2_sqrt_rcp, float eps,
                                                     float frame_lr, float frame_bc1_rcp,
                                                     float frame_bc2_sqrt_rcp) {
        const int idx = blockIdx.x * blockDim.x + threadIdx.x;
        const int n0 = g0.n > 0 ? g0.n : 0;
        const int n1 = g1.n > 0 ? g1.n : 0;
        const int n2 = g2.n > 0 ? g2.n : 0;
        const int n3 = g3.n > 0 ? g3.n : 0;
        const int t01 = n0 + n1;
        const int t012 = t01 + n2;
        const int total = t012 + n3;
        if (idx >= total)
            return;
        if (idx < n0) {
            ppisp_adam_one(g0.params, g0.exp_avg, g0.exp_avg_sq, g0.grad, idx, frame_lr, beta1, beta2,
                           frame_bc1_rcp, frame_bc2_sqrt_rcp, eps, g0.grad_zero);
        } else if (idx < t01) {
            ppisp_adam_one(g1.params, g1.exp_avg, g1.exp_avg_sq, g1.grad, idx - n0, lr, beta1, beta2, bc1_rcp,
                           bc2_sqrt_rcp, eps, g1.grad_zero);
        } else if (idx < t012) {
            ppisp_adam_one(g2.params, g2.exp_avg, g2.exp_avg_sq, g2.grad, idx - t01, frame_lr, beta1, beta2,
                           frame_bc1_rcp, frame_bc2_sqrt_rcp, eps, g2.grad_zero);
        } else {
            ppisp_adam_one(g3.params, g3.exp_avg, g3.exp_avg_sq, g3.grad, idx - t012, lr, beta1, beta2, bc1_rcp,
                           bc2_sqrt_rcp, eps, g3.grad_zero);
        }
    }

    // Optional prior-centered Charbonnier anchor (stabilizing weakly-connected regional gauge
    // nullspaces without pulling valid +EV frames toward 0 or resisting bad-frame absorption)
    // and ZCA color latent L2.
    __global__ void ppisp_frame_reg_kernel(const float* __restrict__ exposure_params,
                                           float* __restrict__ exposure_grad,
                                           const float* __restrict__ color_params,
                                           float* __restrict__ color_grad,
                                           float* __restrict__ loss,
                                           const int num_frames,
                                           const float w_color_l2,
                                           const int active_frame_idx,
                                           const float w_exp_prior,
                                           const float* __restrict__ exposure_prior,
                                           const float* __restrict__ exposure_prior_mask) {
        using BlockReduce = cub::BlockReduce<float, PPISP_BLOCK_SIZE>;
        __shared__ typename BlockReduce::TempStorage temp;

        const bool use_prior =
            (w_exp_prior > 0.0f && exposure_prior != nullptr && exposure_prior_mask != nullptr);
        if (num_frames <= 0 || (w_color_l2 <= 0.0f && !use_prior))
            return;

        constexpr float kExpPriorDelta = 0.25f;

        auto prior_term_loss = [w_exp_prior](const float diff) -> float {
            return w_exp_prior * (sqrtf(diff * diff + kExpPriorDelta * kExpPriorDelta) - kExpPriorDelta);
        };
        auto prior_term_grad = [w_exp_prior](const float diff) -> float {
            return w_exp_prior * (diff / sqrtf(diff * diff + kExpPriorDelta * kExpPriorDelta));
        };

        if (active_frame_idx >= 0) {
            if (active_frame_idx < num_frames) {
                if (use_prior && exposure_params && exposure_grad && threadIdx.x == 0) {
                    const float e = ppisp_finite_or_zero(exposure_params[active_frame_idx]);
                    if (exposure_prior_mask[active_frame_idx] > 0.5f) {
                        const float p = exposure_prior[active_frame_idx];
                        if (isfinite(p)) {
                            const float g_acc = prior_term_grad(e - p);
                            if (g_acc != 0.0f) {
                                exposure_grad[active_frame_idx] += g_acc;
                            }
                        }
                    }
                }
                if (w_color_l2 > 0.0f && color_params && color_grad && threadIdx.x < 8) {
                    const int col_idx = active_frame_idx * 8 + static_cast<int>(threadIdx.x);
                    const float c = ppisp_finite_or_zero(color_params[col_idx]);
                    color_grad[col_idx] += (2.0f * w_color_l2 * 0.125f) * c;
                }
            }
            if (!loss)
                return;
        }

        float local_loss = 0.0f;
        if (use_prior && exposure_params) {
            const float inv_frames = 1.0f / static_cast<float>(num_frames);
            for (int f = static_cast<int>(threadIdx.x); f < num_frames; f += PPISP_BLOCK_SIZE) {
                if (exposure_prior_mask[f] > 0.5f) {
                    const float p = exposure_prior[f];
                    if (isfinite(p)) {
                        const float e = ppisp_finite_or_zero(exposure_params[f]);
                        const float diff = e - p;
                        if (loss)
                            local_loss += prior_term_loss(diff) * inv_frames;
                        if (exposure_grad && active_frame_idx < 0)
                            exposure_grad[f] += prior_term_grad(diff) * inv_frames;
                    }
                }
            }
        }
        if (w_color_l2 > 0.0f && color_params) {
            const int total = num_frames * 8;
            const float inv_total = 1.0f / static_cast<float>(total);
            const float g_scale = 2.0f * w_color_l2 * inv_total;
            for (int i = static_cast<int>(threadIdx.x); i < total; i += PPISP_BLOCK_SIZE) {
                const float c = ppisp_finite_or_zero(color_params[i]);
                if (loss)
                    local_loss += w_color_l2 * c * c * inv_total;
                if (color_grad && active_frame_idx < 0)
                    color_grad[i] += g_scale * c;
            }
        }
        if (loss) {
            const float block_loss = BlockReduce(temp).Sum(local_loss);
            if (threadIdx.x == 0 && block_loss != 0.0f)
                atomicAdd(loss, block_loss);
        }
    }

    __global__ void ppisp_project_mean_kernel(float* __restrict__ exposure,
                                              float* __restrict__ color,
                                              const float* __restrict__ exposure_prior,
                                              const float* __restrict__ exposure_prior_mask,
                                              int n) {
        using BlockReduce = cub::BlockReduce<float, PPISP_BLOCK_SIZE>;
        __shared__ typename BlockReduce::TempStorage temp;
        __shared__ float smean;
        __shared__ float col_mean[8];

        if (blockIdx.x == 0) {
            const bool use_prior = (exposure_prior != nullptr && exposure_prior_mask != nullptr);
            float local_sum = 0.0f;
            float local_cnt = 0.0f;
            for (int i = static_cast<int>(threadIdx.x); i < n; i += PPISP_BLOCK_SIZE) {
                const float e = exposure[i];
                if (!isfinite(e))
                    continue;
                if (use_prior) {
                    if (exposure_prior_mask[i] > 0.5f) {
                        const float p = exposure_prior[i];
                        if (isfinite(p)) {
                            local_sum += (e - p);
                            local_cnt += 1.0f;
                        }
                    }
                } else {
                    local_sum += e;
                    local_cnt += 1.0f;
                }
            }
            const float sum = BlockReduce(temp).Sum(local_sum);
            __syncthreads();
            const float cnt = BlockReduce(temp).Sum(local_cnt);
            if (threadIdx.x == 0)
                smean = (cnt > 0.0f) ? (sum / cnt) : 0.0f;
            __syncthreads();
            const float mean = smean;
            if (mean != 0.0f && isfinite(mean)) {
                for (int i = static_cast<int>(threadIdx.x); i < n; i += PPISP_BLOCK_SIZE)
                    exposure[i] -= mean;
            }
        } else {
            for (int c = 0; c < 8; ++c) {
                float local = 0.0f;
                for (int f = static_cast<int>(threadIdx.x); f < n; f += PPISP_BLOCK_SIZE)
                    local += color[f * 8 + c];
                const float sum = BlockReduce(temp).Sum(local);
                if (threadIdx.x == 0)
                    col_mean[c] = n > 0 ? sum / static_cast<float>(n) : 0.0f;
                __syncthreads();
            }
            for (int i = static_cast<int>(threadIdx.x); i < n * 8; i += PPISP_BLOCK_SIZE)
                color[i] -= col_mean[i % 8];
        }
    }

    // Inverse of bounded_positive_forward: find raw value that produces target
    // bounded_positive_forward(raw, min_value) = min_value + log(1 + exp(raw))
    // Inverse: raw = log(exp(target - min_value) - 1)
    __device__ __forceinline__ float bounded_positive_inverse(float target, float min_value) {
        float delta = target - min_value;
        return __logf(__expf(delta) - 1.0f);
    }

    // Initialize parameters to zero/identity
    __global__ void ppisp_init_identity_kernel(float* exposure, float* vignetting, float* color, float* crf,
                                               int num_cameras, int num_frames) {
        int idx = blockIdx.x * blockDim.x + threadIdx.x;

        if (idx < num_frames) {
            exposure[idx] = 0.0f;
        }

        int vig_total = num_cameras * 3 * 5;
        if (idx < vig_total) {
            vignetting[idx] = 0.0f;
        }

        int color_total = num_frames * 8;
        if (idx < color_total) {
            color[idx] = 0.0f;
        }

        // CRF: Initialize to identity curve (toe=1, shoulder=1, gamma=1, center=0.5)
        // CRF layout: [num_cameras * 3 channels * 4 params] where params are [toe, shoulder, gamma, center]
        int crf_total = num_cameras * 3 * 4;
        if (idx < crf_total) {
            int param_idx = idx % 4; // Which of the 4 CRF params
            float raw_value;
            switch (param_idx) {
            case 0: // toe: target=1.0, min_value=0.3
                raw_value = bounded_positive_inverse(1.0f, 0.3f);
                break;
            case 1: // shoulder: target=1.0, min_value=0.3
                raw_value = bounded_positive_inverse(1.0f, 0.3f);
                break;
            case 2: // gamma: target=1.0, min_value=0.1
                raw_value = bounded_positive_inverse(1.0f, 0.1f);
                break;
            default: // case 3: center: sigmoid(0) = 0.5 (identity)
                raw_value = 0.0f;
                break;
            }
            crf[idx] = raw_value;
        }
    }

    // Regularization backward kernel
    // Launch functions
    void launch_ppisp_forward_chw_region(const float* exposure_params, const float* vignetting_params,
                                         const float* color_params, const float* crf_params, const float* rgb_in,
                                         float* rgb_out, int band_height, int width, int y_offset, int full_height,
                                         int num_cameras, int num_frames, int camera_idx, int frame_idx,
                                         cudaStream_t stream, bool apply_crf, bool clamp_without_crf,
                                         bool linear_light) {
        assert(band_height > 0 && width > 0);
        assert(y_offset >= 0 && y_offset + band_height <= full_height);
        stream = resolve_stream(stream);
        int num_pixels = band_height * width;
        int threads = PPISP_BLOCK_SIZE;
        int blocks = divUp(num_pixels, threads);

        auto launch = [&](auto apply_crf_tag, auto clamp_tag, auto lin_tag) {
            ppisp_forward_chw_kernel<apply_crf_tag.value, clamp_tag.value, lin_tag.value><<<blocks, threads, 0, stream>>>(
                band_height, width, y_offset, full_height, num_cameras, num_frames, exposure_params,
                reinterpret_cast<const VignettingChannelParams*>(vignetting_params),
                reinterpret_cast<const ColorPPISPParams*>(color_params),
                reinterpret_cast<const CRFPPISPChannelParams*>(crf_params), rgb_in, rgb_out, camera_idx, frame_idx);
        };
        auto dispatch_lin = [&](auto apply_crf_tag, auto clamp_tag) {
            if (linear_light)
                launch(apply_crf_tag, clamp_tag, std::true_type{});
            else
                launch(apply_crf_tag, clamp_tag, std::false_type{});
        };
        if (apply_crf) {
            dispatch_lin(std::true_type{}, std::false_type{});
        } else if (clamp_without_crf) {
            dispatch_lin(std::false_type{}, std::true_type{});
        } else {
            dispatch_lin(std::false_type{}, std::false_type{});
        }

        LFS_CUDA_CHECK_MSG(cudaGetLastError(), "PPISP forward kernel launch failed");
    }

    void launch_ppisp_inverse_chw(const float* exposure_params, const float* vignetting_params, const float* color_params,
                                  const float* rgb_in, float* rgb_out, int height, int width,
                                  int camera_idx, int frame_idx, cudaStream_t stream,
                                  const uint8_t* sky_mask_u8, const float* sky_mask_f32,
                                  bool linear_light) {
        if (height <= 0 || width <= 0)
            return;
        stream = resolve_stream(stream);
        if (linear_light) {
            ppisp_inverse_chw_kernel<float, true><<<divUp(height * width, PPISP_BLOCK_SIZE), PPISP_BLOCK_SIZE, 0, stream>>>(
                height, width, exposure_params, reinterpret_cast<const VignettingChannelParams*>(vignetting_params),
                reinterpret_cast<const ColorPPISPParams*>(color_params),
                rgb_in, rgb_out, camera_idx, frame_idx, sky_mask_u8, sky_mask_f32);
        } else {
            ppisp_inverse_chw_kernel<float, false><<<divUp(height * width, PPISP_BLOCK_SIZE), PPISP_BLOCK_SIZE, 0, stream>>>(
                height, width, exposure_params, reinterpret_cast<const VignettingChannelParams*>(vignetting_params),
                reinterpret_cast<const ColorPPISPParams*>(color_params),
                rgb_in, rgb_out, camera_idx, frame_idx, sky_mask_u8, sky_mask_f32);
        }
        LFS_CUDA_CHECK_MSG(cudaGetLastError(), "PPISP inverse kernel launch failed");
    }

    void launch_ppisp_inverse_chw_u8(const float* exposure_params, const float* vignetting_params, const float* color_params,
                                     const uint8_t* rgb_in, float* rgb_out, int height, int width,
                                     int camera_idx, int frame_idx, cudaStream_t stream,
                                     const uint8_t* sky_mask_u8, const float* sky_mask_f32,
                                     bool linear_light) {
        if (height <= 0 || width <= 0)
            return;
        stream = resolve_stream(stream);
        if (linear_light) {
            ppisp_inverse_chw_kernel<uint8_t, true><<<divUp(height * width, PPISP_BLOCK_SIZE), PPISP_BLOCK_SIZE, 0, stream>>>(
                height, width, exposure_params, reinterpret_cast<const VignettingChannelParams*>(vignetting_params),
                reinterpret_cast<const ColorPPISPParams*>(color_params),
                rgb_in, rgb_out, camera_idx, frame_idx, sky_mask_u8, sky_mask_f32);
        } else {
            ppisp_inverse_chw_kernel<uint8_t, false><<<divUp(height * width, PPISP_BLOCK_SIZE), PPISP_BLOCK_SIZE, 0, stream>>>(
                height, width, exposure_params, reinterpret_cast<const VignettingChannelParams*>(vignetting_params),
                reinterpret_cast<const ColorPPISPParams*>(color_params),
                rgb_in, rgb_out, camera_idx, frame_idx, sky_mask_u8, sky_mask_f32);
        }
        LFS_CUDA_CHECK_MSG(cudaGetLastError(), "PPISP inverse u8 kernel launch failed");
    }

    void launch_ppisp_backward_chw(const float* exposure_params, const float* vignetting_params,
                                   const float* color_params, const float* rgb_in,
                                   const float* grad_rgb_out, float* grad_exposure_params,
                                   float* grad_vignetting_params, float* grad_color_params,
                                   float* grad_rgb_in, int height, int width, int num_cameras, int num_frames,
                                   int camera_idx, int frame_idx, cudaStream_t stream,
                                   bool clamp_without_crf, bool linear_light,
                                   float exposure_bleach_reg,
                                   const float* fg_alpha_hw,
                                   int full_num_pixels) {
        stream = resolve_stream(stream);
        int num_pixels = height * width;
        if (num_pixels <= 0)
            return;
        int threads = PPISP_BLOCK_SIZE;
        const bool accum_vig = (camera_idx != -1 && grad_vignetting_params != nullptr);
        const bool accum_params = (grad_exposure_params != nullptr) ||
                                  accum_vig ||
                                  (grad_color_params != nullptr);
        int blocks = accum_params ? min(divUp(num_pixels, threads), 560) : divUp(num_pixels, threads);

        auto launch = [&](auto clamp_tag, auto accum_tag, auto vig_tag, auto lin_tag) {
            ppisp_backward_chw_kernel<PPISP_BLOCK_SIZE, clamp_tag.value, false, false, accum_tag.value, vig_tag.value, lin_tag.value>
                <<<blocks, threads, 0, stream>>>(
                    height, width, num_cameras, num_frames, exposure_params,
                    reinterpret_cast<const VignettingChannelParams*>(vignetting_params),
                    reinterpret_cast<const ColorPPISPParams*>(color_params), rgb_in, grad_rgb_out,
                    grad_exposure_params,
                    reinterpret_cast<VignettingChannelParams*>(grad_vignetting_params),
                    reinterpret_cast<ColorPPISPParams*>(grad_color_params), grad_rgb_in, nullptr,
                    camera_idx, frame_idx, false, exposure_bleach_reg, fg_alpha_hw, full_num_pixels);
        };
        auto dispatch_lin = [&](auto clamp_tag, auto accum_tag, auto vig_tag) {
            if (linear_light)
                launch(clamp_tag, accum_tag, vig_tag, std::true_type{});
            else
                launch(clamp_tag, accum_tag, vig_tag, std::false_type{});
        };
        auto dispatch_accum = [&](auto clamp_tag) {
            if (!accum_params)
                dispatch_lin(clamp_tag, std::false_type{}, std::false_type{});
            else if (accum_vig)
                dispatch_lin(clamp_tag, std::true_type{}, std::true_type{});
            else
                dispatch_lin(clamp_tag, std::true_type{}, std::false_type{});
        };
        if (clamp_without_crf) {
            dispatch_accum(std::true_type{});
        } else {
            dispatch_accum(std::false_type{});
        }

        LFS_CUDA_CHECK_MSG(cudaGetLastError(), "PPISP backward kernel launch failed");
    }

    void launch_ppisp_backward_dual_chw(const float* exposure_params, const float* vignetting_params,
                                        const float* color_params, const float* rgb_in,
                                        const float* grad_rgb_out, float* grad_exposure_params,
                                        float* grad_vignetting_params, float* grad_color_params,
                                        float* grad_rgb_in, float* aux_grad_io,
                                        int height, int width, int num_cameras, int num_frames,
                                        int camera_idx, int frame_idx, cudaStream_t stream,
                                        bool clamp_main, bool clamp_aux, bool mask_aux_lt_one,
                                        bool linear_light, float exposure_bleach_reg,
                                        const float* fg_alpha_hw, int full_num_pixels) {
        stream = resolve_stream(stream);
        int num_pixels = height * width;
        if (num_pixels <= 0)
            return;
        int threads = PPISP_BLOCK_SIZE;
        const bool accum_vig = (camera_idx != -1 && grad_vignetting_params != nullptr);
        const bool accum_params = (grad_exposure_params != nullptr) ||
                                  accum_vig ||
                                  (grad_color_params != nullptr);
        int blocks = accum_params ? min(divUp(num_pixels, threads), 560) : divUp(num_pixels, threads);

        auto launch = [&](auto clamp_main_tag, auto clamp_aux_tag, auto accum_tag, auto vig_tag, auto lin_tag) {
            ppisp_backward_chw_kernel<PPISP_BLOCK_SIZE, clamp_main_tag.value, true, clamp_aux_tag.value, accum_tag.value, vig_tag.value, lin_tag.value>
                <<<blocks, threads, 0, stream>>>(
                    height, width, num_cameras, num_frames, exposure_params,
                    reinterpret_cast<const VignettingChannelParams*>(vignetting_params),
                    reinterpret_cast<const ColorPPISPParams*>(color_params), rgb_in, grad_rgb_out,
                    grad_exposure_params,
                    reinterpret_cast<VignettingChannelParams*>(grad_vignetting_params),
                    reinterpret_cast<ColorPPISPParams*>(grad_color_params), grad_rgb_in, aux_grad_io,
                    camera_idx, frame_idx, mask_aux_lt_one, exposure_bleach_reg, fg_alpha_hw, full_num_pixels);
        };
        auto dispatch_lin = [&](auto clamp_main_tag, auto clamp_aux_tag, auto accum_tag, auto vig_tag) {
            if (linear_light)
                launch(clamp_main_tag, clamp_aux_tag, accum_tag, vig_tag, std::true_type{});
            else
                launch(clamp_main_tag, clamp_aux_tag, accum_tag, vig_tag, std::false_type{});
        };
        auto dispatch_accum = [&](auto clamp_main_tag, auto clamp_aux_tag) {
            if (!accum_params)
                dispatch_lin(clamp_main_tag, clamp_aux_tag, std::false_type{}, std::false_type{});
            else if (accum_vig)
                dispatch_lin(clamp_main_tag, clamp_aux_tag, std::true_type{}, std::true_type{});
            else
                dispatch_lin(clamp_main_tag, clamp_aux_tag, std::true_type{}, std::false_type{});
        };
        if (clamp_main && !clamp_aux) {
            dispatch_accum(std::true_type{}, std::false_type{});
        } else if (clamp_main && clamp_aux) {
            dispatch_accum(std::true_type{}, std::true_type{});
        } else if (!clamp_main && clamp_aux) {
            dispatch_accum(std::false_type{}, std::true_type{});
        } else {
            dispatch_accum(std::false_type{}, std::false_type{});
        }

        LFS_CUDA_CHECK_MSG(cudaGetLastError(), "PPISP dual backward kernel launch failed");
    }

    void launch_ppisp_adam_update_batched(PPISPAdamGroup exposure, PPISPAdamGroup vignetting, PPISPAdamGroup color,
                                          PPISPAdamGroup crf, float lr, float beta1, float beta2, float bc1_rcp,
                                          float bc2_sqrt_rcp, float eps, cudaStream_t stream,
                                          float frame_lr, float frame_bc1_rcp, float frame_bc2_sqrt_rcp) {
        const int n0 = exposure.n > 0 ? exposure.n : 0;
        const int n1 = vignetting.n > 0 ? vignetting.n : 0;
        const int n2 = color.n > 0 ? color.n : 0;
        const int n3 = crf.n > 0 ? crf.n : 0;
        const int total = n0 + n1 + n2 + n3;
        if (total <= 0)
            return;
        const float f_lr = frame_lr > 0.0f ? frame_lr : lr;
        const float f_bc1_rcp = frame_bc1_rcp > 0.0f ? frame_bc1_rcp : bc1_rcp;
        const float f_bc2_sqrt_rcp = frame_bc2_sqrt_rcp > 0.0f ? frame_bc2_sqrt_rcp : bc2_sqrt_rcp;
        stream = resolve_stream(stream);
        const int threads = PPISP_BLOCK_SIZE;
        const int blocks = divUp(total, threads);
        ppisp_adam_update_batched_kernel<<<blocks, threads, 0, stream>>>(
            exposure, vignetting, color, crf, lr, beta1, beta2, bc1_rcp, bc2_sqrt_rcp, eps,
            f_lr, f_bc1_rcp, f_bc2_sqrt_rcp);
        LFS_CUDA_CHECK_MSG(cudaGetLastError(), "PPISP batched Adam update kernel launch failed");
    }

    void launch_ppisp_frame_reg(const float* exposure_params, float* exposure_grad,
                                const float* color_params, float* color_grad,
                                float* loss, int num_frames,
                                float color_l2_weight,
                                cudaStream_t stream, int active_frame_idx,
                                float exposure_prior_reg_weight,
                                const float* exposure_prior,
                                const float* exposure_prior_mask) {
        const bool use_prior =
            (exposure_prior_reg_weight > 0.0f && exposure_prior != nullptr && exposure_prior_mask != nullptr);
        if (num_frames <= 0 || (color_l2_weight <= 0.0f && !use_prior))
            return;
        stream = resolve_stream(stream);
        ppisp_frame_reg_kernel<<<1, PPISP_BLOCK_SIZE, 0, stream>>>(
            exposure_params, exposure_grad, color_params, color_grad, loss, num_frames,
            color_l2_weight, active_frame_idx,
            exposure_prior_reg_weight, exposure_prior, exposure_prior_mask);
        LFS_CUDA_CHECK_MSG(cudaGetLastError(), "PPISP frame reg kernel launch failed");
    }

    void launch_ppisp_project_mean(float* exposure_params, float* color_params, int num_frames,
                                   cudaStream_t stream,
                                   const float* exposure_prior,
                                   const float* exposure_prior_mask) {
        if (num_frames <= 0)
            return;
        stream = resolve_stream(stream);
        ppisp_project_mean_kernel<<<2, PPISP_BLOCK_SIZE, 0, stream>>>(
            exposure_params, color_params, exposure_prior, exposure_prior_mask, num_frames);
        LFS_CUDA_CHECK_MSG(cudaGetLastError(), "PPISP project_mean kernel launch failed");
    }

    void launch_ppisp_init_identity(float* exposure, float* vignetting, float* color, float* crf, int num_cameras,
                                    int num_frames, cudaStream_t stream) {
        stream = resolve_stream(stream);
        int a = num_frames;
        int b = num_cameras * 3 * 5;
        int c = num_frames * 8;
        int d = num_cameras * 3 * 4;
        int max_elements = std::max(std::max(a, b), std::max(c, d));
        int threads = PPISP_BLOCK_SIZE;
        int blocks = divUp(max_elements, threads);

        ppisp_init_identity_kernel<<<blocks, threads, 0, stream>>>(exposure, vignetting, color, crf, num_cameras,
                                                                   num_frames);

        LFS_CUDA_CHECK_MSG(cudaGetLastError(), "PPISP init kernel launch failed");
    }

    __global__ void ppisp_init_frame_exposure_accum_kernel(
        float* __restrict__ scratch_3,
        const float* __restrict__ input_rgb_chw,
        const float* __restrict__ target_f32_chw,
        const unsigned char* __restrict__ target_u8_chw,
        const float* __restrict__ alpha_hw,
        const float* __restrict__ mask_f32_hw,
        const unsigned char* __restrict__ mask_u8_hw,
        const bool mask_segment_and_ignore,
        const bool mask_ignore,
        const int hw,
        const bool linear_light) {
        using BlockReduce = cub::BlockReduce<float, PPISP_BLOCK_SIZE>;
        __shared__ typename BlockReduce::TempStorage temp_w;
        __shared__ typename BlockReduce::TempStorage temp_a;
        __shared__ typename BlockReduce::TempStorage temp_b;

        float local_w = 0.0f;
        float local_a = 0.0f;
        float local_b = 0.0f;
        const int stride = gridDim.x * blockDim.x;
        for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < hw; idx += stride) {
            if (mask_segment_and_ignore) {
                if (mask_f32_hw != nullptr) {
                    if (!(mask_f32_hw[idx] > kMaskInBoxKeepMin))
                        continue;
                } else if (mask_u8_hw != nullptr) {
                    if (!(static_cast<float>(mask_u8_hw[idx]) > static_cast<float>(kMaskInBoxKeepByteMin)))
                        continue;
                }
            } else if (mask_ignore) {
                if (mask_f32_hw != nullptr) {
                    if (!(mask_f32_hw[idx] > 0.5f))
                        continue;
                } else if (mask_u8_hw != nullptr) {
                    if (mask_u8_hw[idx] == 0u)
                        continue;
                }
            }

            float alpha = 1.0f;
            if (alpha_hw != nullptr) {
                alpha = alpha_hw[idx];
                if (!isfinite(alpha) || alpha < 0.80f)
                    continue;
                alpha = fminf(1.0f, alpha);
            }

            const float ir = input_rgb_chw[0 * hw + idx];
            const float ig = input_rgb_chw[1 * hw + idx];
            const float ib = input_rgb_chw[2 * hw + idx];
            if (!isfinite(ir) || !isfinite(ig) || !isfinite(ib))
                continue;
            const float3 in_val = linear_light ? ppisp_srgb_to_linear(make_float3(ir, ig, ib))
                                               : make_float3(ir, ig, ib);
            const float y_in = fmaxf(0.0f, 0.2126f * in_val.x + 0.7152f * in_val.y + 0.0722f * in_val.z);
            const float min_y_in = linear_light ? 0.001f : 0.01f;
            if (y_in < min_y_in)
                continue;

            float tr = 0.0f, tg = 0.0f, tb = 0.0f;
            if (target_f32_chw != nullptr) {
                tr = target_f32_chw[0 * hw + idx];
                tg = target_f32_chw[1 * hw + idx];
                tb = target_f32_chw[2 * hw + idx];
            } else if (target_u8_chw != nullptr) {
                constexpr float kInv255 = 1.0f / 255.0f;
                tr = static_cast<float>(target_u8_chw[0 * hw + idx]) * kInv255;
                tg = static_cast<float>(target_u8_chw[1 * hw + idx]) * kInv255;
                tb = static_cast<float>(target_u8_chw[2 * hw + idx]) * kInv255;
            } else {
                continue;
            }
            if (!isfinite(tr) || !isfinite(tg) || !isfinite(tb))
                continue;

            const float3 gt_val = linear_light ? ppisp_srgb_to_linear(make_float3(tr, tg, tb))
                                               : make_float3(tr, tg, tb);
            const float y_gt = fmaxf(0.0f, 0.2126f * gt_val.x + 0.7152f * gt_val.y + 0.0722f * gt_val.z);
            // Exclude pitch-black shadows/tunnels and right-censored clipped doorways so global
            // scalar PPISP exposure anchors on well-exposed midtones.
            const float min_y_gt = linear_light ? 0.0015f : 0.02f;
            const float max_y_gt = linear_light ? 0.89f : 0.95f;
            if (y_gt < min_y_gt || y_gt > max_y_gt)
                continue;

            const float eps = linear_light ? 0.001f : 0.005f;
            local_w += alpha;
            if (linear_light) {
                // Linear-light ratio estimator avoids Jensen's inequality bias (E[log2(M)] < log2(E[M]))
                // on high-contrast scenes where BilateralGrid is constrained to unit linear-light gain.
                const float in_e = y_in + eps;
                const float gt_e = fminf(fmaxf(y_gt + eps, in_e * 0.0625f), in_e * 16.0f);
                local_a += alpha * in_e;
                local_b += alpha * gt_e;
            } else {
                const float pix_ev = fminf(fmaxf(log2f((y_gt + eps) / (y_in + eps)), -4.0f), 4.0f);
                local_a += alpha * pix_ev;
            }
        }

        const float block_w = BlockReduce(temp_w).Sum(local_w);
        const float block_a = BlockReduce(temp_a).Sum(local_a);
        const float block_b = BlockReduce(temp_b).Sum(local_b);
        if (threadIdx.x == 0 && block_w > 0.0f) {
            atomicAdd(&scratch_3[0], block_w);
            atomicAdd(&scratch_3[1], block_a);
            if (linear_light) {
                atomicAdd(&scratch_3[2], block_b);
            }
        }
    }

    __global__ void ppisp_init_frame_exposure_finalize_kernel(
        float* __restrict__ exposure_slot,
        const float* __restrict__ scratch_3,
        const bool linear_light) {
        if (threadIdx.x != 0 || blockIdx.x != 0)
            return;
        const float w = scratch_3[0];
        if (!(w > 64.0f) || !isfinite(w))
            return;
        float mean_ev = 0.0f;
        if (linear_light) {
            const float sum_in = scratch_3[1];
            const float sum_gt = scratch_3[2];
            if (!(sum_in > 1.0e-8f) || !(sum_gt > 1.0e-8f) || !isfinite(sum_in) || !isfinite(sum_gt))
                return;
            mean_ev = fminf(fmaxf(log2f(sum_gt / sum_in), -4.0f), 4.0f);
        } else {
            mean_ev = scratch_3[1] / w;
        }
        constexpr float kSupportHalf = 256.0f;
        const float conf = w / (w + kSupportHalf);
        const float damp = linear_light ? 0.90f : 0.75f;
        const float max_abs_ev = linear_light ? 3.5f : 2.5f;
        const float ev = damp * conf * mean_ev;
        if (isfinite(ev)) {
            exposure_slot[0] = fminf(fmaxf(ev, -max_abs_ev), max_abs_ev);
        }
    }

    void launch_ppisp_init_frame_exposure_from_luminance(
        float* exposure_slot,
        float* scratch_3,
        const float* input_rgb_chw,
        const float* target_f32_chw,
        const unsigned char* target_u8_chw,
        const float* alpha_hw,
        const float* mask_f32_hw,
        const unsigned char* mask_u8_hw,
        const bool mask_segment_and_ignore,
        const bool mask_ignore,
        const int h, const int w,
        cudaStream_t stream,
        const bool linear_light) {
        assert(exposure_slot != nullptr && scratch_3 != nullptr && input_rgb_chw != nullptr);
        assert(h > 0 && w > 0);
        stream = resolve_stream(stream);
        LFS_CUDA_CHECK(cudaMemsetAsync(scratch_3, 0, size_t{3} * sizeof(float), stream));
        const int hw = h * w;
        const int blocks = std::min(divUp(hw, PPISP_BLOCK_SIZE), 512);
        ppisp_init_frame_exposure_accum_kernel<<<blocks, PPISP_BLOCK_SIZE, 0, stream>>>(
            scratch_3, input_rgb_chw, target_f32_chw, target_u8_chw, alpha_hw,
            mask_f32_hw, mask_u8_hw, mask_segment_and_ignore, mask_ignore, hw, linear_light);
        LFS_CUDA_CHECK_MSG(cudaGetLastError(), "PPISP init frame exposure accum kernel launch failed");
        ppisp_init_frame_exposure_finalize_kernel<<<1, 1, 0, stream>>>(exposure_slot, scratch_3, linear_light);
        LFS_CUDA_CHECK_MSG(cudaGetLastError(), "PPISP init frame exposure finalize kernel launch failed");
    }

} // namespace geosun::splat::training::kernels
