/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
 * SPDX-License-Identifier: GPL-3.0-or-later AND Apache-2.0
 *
 * Based on NVIDIA PPISP implementation.
 */

#pragma once

#include "ppisp_math.cuh"

// Matrix backward helpers
__device__ __forceinline__ float2x2 ppisp_transpose_2x2(const float2x2& A) {
    float2x2 AT;
    AT(0, 0) = A(0, 0);
    AT(0, 1) = A(1, 0);
    AT(1, 0) = A(0, 1);
    AT(1, 1) = A(1, 1);
    return AT;
}

__device__ __forceinline__ void ppisp_cross_bwd(const float3& grad_output, const float3& a, const float3& b,
                                                float3& grad_a, float3& grad_b) {
    grad_a = ppisp_cross(b, grad_output);
    grad_b = ppisp_cross(grad_output, a);
}

__device__ __forceinline__ void ppisp_mul_bwd(const float2x2& A, const float2& x, const float2& grad_y,
                                              float2x2& grad_A, float2& grad_x) {
    grad_x = ppisp_transpose_2x2(A) * grad_y;

#pragma unroll
    for (int i = 0; i < 2; i++) {
        float grad_y_i = (i == 0) ? grad_y.x : grad_y.y;
#pragma unroll
        for (int j = 0; j < 2; j++) {
            float x_j = (j == 0) ? x.x : x.y;
            grad_A(i, j) = grad_y_i * x_j;
        }
    }
}

__device__ __forceinline__ void ppisp_mul_bwd(const float3x3& A, const float3& x, const float3& grad_y,
                                              float3x3& grad_A, float3& grad_x) {
    grad_x = ppisp_transpose(A) * grad_y;

#pragma unroll
    for (int i = 0; i < 3; i++) {
        float grad_y_i = (i == 0) ? grad_y.x : (i == 1) ? grad_y.y
                                                        : grad_y.z;
#pragma unroll
        for (int j = 0; j < 3; j++) {
            float x_j = (j == 0) ? x.x : (j == 1) ? x.y
                                                  : x.z;
            grad_A(i, j) = grad_y_i * x_j;
        }
    }
}

__device__ __forceinline__ void ppisp_mul_mat_bwd(const float3x3& A, const float3x3& B, const float3x3& grad_C,
                                                  float3x3& grad_A, float3x3& grad_B) {
    grad_A = grad_C * ppisp_transpose(B);
    grad_B = ppisp_transpose(A) * grad_C;
}

// Parameter transformation gradients
__device__ __forceinline__ float ppisp_bounded_positive_backward(float raw, float /*min_value*/, float grad_output) {
    if (!isfinite(raw) || !isfinite(grad_output) || raw >= PPISP_MAX_SHAPE_RAW)
        return 0.0f;
    return grad_output * ppisp_sigmoid(raw);
}

__device__ __forceinline__ float ppisp_clamped_backward(float raw, float grad_output) {
    if (!isfinite(raw) || !isfinite(grad_output))
        return 0.0f;
    const float sigmoid = ppisp_sigmoid(raw);
    if (sigmoid <= PPISP_CENTER_EPSILON || sigmoid >= 1.0f - PPISP_CENTER_EPSILON)
        return 0.0f;
    return grad_output * sigmoid * (1.0f - sigmoid);
}

// Exposure backward
__device__ __forceinline__ void ppisp_apply_exposure_bwd(const float3& rgb_in, float exposure_param,
                                                         const float3& grad_rgb_out, float3& grad_rgb_in,
                                                         float& grad_exposure_param) {
    const float exposure_factor = exp2f(ppisp_exposure_value(exposure_param));
    const float3 rgb_out = rgb_in * exposure_factor;
    const bool exposure_has_gradient = isfinite(exposure_param) &&
                                       exposure_param > PPISP_MIN_EXPOSURE_EV &&
                                       exposure_param < PPISP_MAX_EXPOSURE_EV;
    grad_exposure_param = exposure_has_gradient
                              ? ppisp_dot(grad_rgb_out, rgb_out) * 0.69314718f
                              : 0.0f;
    if (!isfinite(grad_exposure_param))
        grad_exposure_param = 0.0f;
    grad_rgb_in = grad_rgb_out * exposure_factor;
}

// Vignetting backward
__device__ __forceinline__ void ppisp_apply_vignetting_bwd(const float3& rgb_in,
                                                           const VignettingChannelParams* vignetting_params,
                                                           const float2& pixel_coords, float resolution_x,
                                                           float resolution_y, const float3& grad_rgb_out,
                                                           float3& grad_rgb_in,
                                                           VignettingChannelParams* grad_vignetting_params) {
    float max_res = fmaxf(resolution_x, resolution_y);
    float2 uv = make_float2(__fdividef(pixel_coords.x - resolution_x * 0.5f, max_res),
                            __fdividef(pixel_coords.y - resolution_y * 0.5f, max_res));

    float rgb_arr[3] = {rgb_in.x, rgb_in.y, rgb_in.z};
    float grad_rgb_out_arr[3] = {grad_rgb_out.x, grad_rgb_out.y, grad_rgb_out.z};
    float grad_rgb_in_arr[3] = {0, 0, 0};

#pragma unroll
    for (int i = 0; i < 3; i++) {
        const VignettingChannelParams& params = vignetting_params[i];

        const float cx = ppisp_finite_or_zero(params.cx);
        const float cy = ppisp_finite_or_zero(params.cy);
        const float alpha0 = ppisp_finite_or_zero(params.alpha0);
        const float alpha1 = ppisp_finite_or_zero(params.alpha1);
        const float alpha2 = ppisp_finite_or_zero(params.alpha2);
        float dx = uv.x - cx;
        float dy = uv.y - cy;
        float r2 = __fmaf_rn(dx, dx, dy * dy);
        float r4 = r2 * r2;
        float r6 = r4 * r2;

        float falloff = __fmaf_rn(alpha2, r6, __fmaf_rn(alpha1, r4, __fmaf_rn(alpha0, r2, 1.0f)));
        float falloff_clamped = fmaxf(0.0f, fminf(1.0f, falloff));

        grad_rgb_in_arr[i] = grad_rgb_out_arr[i] * falloff_clamped;
        float grad_falloff = grad_rgb_out_arr[i] * rgb_arr[i];

        if (falloff >= 0.0f && falloff <= 1.0f) {
            grad_vignetting_params[i].alpha0 += grad_falloff * r2;
            grad_vignetting_params[i].alpha1 += grad_falloff * r4;
            grad_vignetting_params[i].alpha2 += grad_falloff * r6;

            float grad_r2 = grad_falloff *
                            __fmaf_rn(3.0f * alpha2, r4,
                                      __fmaf_rn(2.0f * alpha1, r2, alpha0));
            grad_vignetting_params[i].cx += -grad_r2 * 2.0f * dx;
            grad_vignetting_params[i].cy += -grad_r2 * 2.0f * dy;
        }
    }

    grad_rgb_in = make_float3(grad_rgb_in_arr[0], grad_rgb_in_arr[1], grad_rgb_in_arr[2]);
}

// Homography backward helpers
__device__ __forceinline__ void ppisp_compute_homography_normalization_bwd(const float3x3& H_unnorm,
                                                                           const float3x3& grad_H_norm,
                                                                           float3x3& grad_H_unnorm) {
    float s = H_unnorm(2, 2);

    if (fabsf(s) > 1.0e-20f) {
        float inv_s = 1.0f / s;
        float inv_s2 = inv_s * inv_s;
        float grad_s = 0.0f;

#pragma unroll
        for (int i = 0; i < 9; i++) {
            grad_H_unnorm.m[i] = grad_H_norm.m[i] * inv_s;
            grad_s += -grad_H_norm.m[i] * H_unnorm.m[i] * inv_s2;
        }
        grad_H_unnorm(2, 2) += grad_s;
    } else {
#pragma unroll
        for (int i = 0; i < 9; i++) {
            grad_H_unnorm.m[i] = grad_H_norm.m[i];
        }
    }
}

__device__ __forceinline__ void ppisp_compute_homography_diagonal_matrix_bwd(const float3x3& grad_D,
                                                                             float3& grad_lambda) {
    grad_lambda.x = grad_D(0, 0);
    grad_lambda.y = grad_D(1, 1);
    grad_lambda.z = grad_D(2, 2);
}

__device__ __forceinline__ void ppisp_compute_homography_skew_matrix_construction_bwd(const float3x3& grad_skew,
                                                                                      float3& grad_t_gray) {
    grad_t_gray.x = 0.0f;
    grad_t_gray.y = 0.0f;
    grad_t_gray.z = 0.0f;

    grad_t_gray.z += -grad_skew(0, 1);
    grad_t_gray.y += grad_skew(0, 2);
    grad_t_gray.z += grad_skew(1, 0);
    grad_t_gray.x += -grad_skew(1, 2);
    grad_t_gray.y += -grad_skew(2, 0);
    grad_t_gray.x += grad_skew(2, 1);
}

__device__ __forceinline__ void ppisp_compute_homography_matrix_T_construction_bwd(const float3x3& grad_T,
                                                                                   float3& grad_t_b, float3& grad_t_r,
                                                                                   float3& grad_t_g) {
    grad_t_b.x = grad_T(0, 0);
    grad_t_b.y = grad_T(1, 0);
    grad_t_b.z = grad_T(2, 0);

    grad_t_r.x = grad_T(0, 1);
    grad_t_r.y = grad_T(1, 1);
    grad_t_r.z = grad_T(2, 1);

    grad_t_g.x = grad_T(0, 2);
    grad_t_g.y = grad_T(1, 2);
    grad_t_g.z = grad_T(2, 2);
}

__device__ __forceinline__ void ppisp_compute_homography_target_point_bwd(const float3& grad_t, float2& grad_offset) {
    grad_offset.x = grad_t.x;
    grad_offset.y = grad_t.y;
}

__device__ __forceinline__ void ppisp_compute_homography_nullspace_computation_bwd(const float3x3& M,
                                                                                   const float3& lambda_v,
                                                                                   const float3x3& grad_M_in,
                                                                                   float3x3& grad_M) {
    float3 r0 = make_float3(M(0, 0), M(0, 1), M(0, 2));
    float3 r1 = make_float3(M(1, 0), M(1, 1), M(1, 2));
    float3 r2 = make_float3(M(2, 0), M(2, 1), M(2, 2));

    float3 lambda_test = ppisp_cross(r0, r1);
    float n2 = ppisp_dot(lambda_test, lambda_test);

    float3 grad_lambda = make_float3(0.0f, 0.0f, 0.0f);
    grad_lambda.x = grad_M_in(0, 0);
    grad_lambda.y = grad_M_in(1, 1);
    grad_lambda.z = grad_M_in(2, 2);

    float3 grad_r0 = make_float3(0.0f, 0.0f, 0.0f);
    float3 grad_r1 = make_float3(0.0f, 0.0f, 0.0f);
    float3 grad_r2 = make_float3(0.0f, 0.0f, 0.0f);

    if (n2 < 1.0e-20f) {
        lambda_test = ppisp_cross(r0, r2);
        n2 = ppisp_dot(lambda_test, lambda_test);
        if (n2 < 1.0e-20f) {
            ppisp_cross_bwd(grad_lambda, r1, r2, grad_r1, grad_r2);
        } else {
            ppisp_cross_bwd(grad_lambda, r0, r2, grad_r0, grad_r2);
        }
    } else {
        ppisp_cross_bwd(grad_lambda, r0, r1, grad_r0, grad_r1);
    }

    grad_M = make_float3x3(0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f);

    grad_M(0, 0) = grad_r0.x;
    grad_M(0, 1) = grad_r0.y;
    grad_M(0, 2) = grad_r0.z;
    grad_M(1, 0) = grad_r1.x;
    grad_M(1, 1) = grad_r1.y;
    grad_M(1, 2) = grad_r1.z;
    grad_M(2, 0) = grad_r2.x;
    grad_M(2, 1) = grad_r2.y;
    grad_M(2, 2) = grad_r2.z;
}

// Cached forward homography intermediates so backward never recomputes forward homography.
struct PPISPHomographyCache {
    float3x3 H;
    float2 tb, tr, tg, tgray;
    float3 r0, r1, lambda_v;
    float inv_s;
    int branch; // 0: r0 x r1, 1: r0 x r2, 2: r1 x r2
    bool normalized;
};

__device__ __forceinline__ PPISPHomographyCache ppisp_compute_homography_cached(const ColorPPISPParams* params) {
    const float2 b_lat = ppisp_finite_or_zero(params->b);
    const float2 r_lat = ppisp_finite_or_zero(params->r);
    const float2 g_lat = ppisp_finite_or_zero(params->g);
    const float2 n_lat = ppisp_finite_or_zero(params->n);

    PPISPHomographyCache c;
    c.tb = make_float2(
        __fmaf_rn(PPISP_COLOR_PINV_BLOCKS[0][0], b_lat.x, PPISP_COLOR_PINV_BLOCKS[0][1] * b_lat.y),
        __fmaf_rn(PPISP_COLOR_PINV_BLOCKS[0][2], b_lat.x, PPISP_COLOR_PINV_BLOCKS[0][3] * b_lat.y));
    c.tr = make_float2(
        1.0f + __fmaf_rn(PPISP_COLOR_PINV_BLOCKS[1][0], r_lat.x, PPISP_COLOR_PINV_BLOCKS[1][1] * r_lat.y),
        __fmaf_rn(PPISP_COLOR_PINV_BLOCKS[1][2], r_lat.x, PPISP_COLOR_PINV_BLOCKS[1][3] * r_lat.y));
    c.tg = make_float2(
        __fmaf_rn(PPISP_COLOR_PINV_BLOCKS[2][0], g_lat.x, PPISP_COLOR_PINV_BLOCKS[2][1] * g_lat.y),
        1.0f + __fmaf_rn(PPISP_COLOR_PINV_BLOCKS[2][2], g_lat.x, PPISP_COLOR_PINV_BLOCKS[2][3] * g_lat.y));
    c.tgray = make_float2(
        (1.0f / 3.0f) + __fmaf_rn(PPISP_COLOR_PINV_BLOCKS[3][0], n_lat.x, PPISP_COLOR_PINV_BLOCKS[3][1] * n_lat.y),
        (1.0f / 3.0f) + __fmaf_rn(PPISP_COLOR_PINV_BLOCKS[3][2], n_lat.x, PPISP_COLOR_PINV_BLOCKS[3][3] * n_lat.y));

    c.r0 = make_float3(c.tgray.y - c.tb.y, c.tgray.y - c.tr.y, c.tgray.y - c.tg.y);
    c.r1 = make_float3(c.tb.x - c.tgray.x, c.tr.x - c.tgray.x, c.tg.x - c.tgray.x);

    c.lambda_v = ppisp_cross(c.r0, c.r1);
    c.branch = 0;
    float n2 = ppisp_dot(c.lambda_v, c.lambda_v);
    if (n2 < 1.0e-20f) {
        const float3 r2 = make_float3(
            c.tgray.x * c.tb.y - c.tgray.y * c.tb.x,
            c.tgray.x * c.tr.y - c.tgray.y * c.tr.x,
            c.tgray.x * c.tg.y - c.tgray.y * c.tg.x);
        c.lambda_v = ppisp_cross(c.r0, r2);
        c.branch = 1;
        n2 = ppisp_dot(c.lambda_v, c.lambda_v);
        if (n2 < 1.0e-20f) {
            c.lambda_v = ppisp_cross(c.r1, r2);
            c.branch = 2;
        }
    }

    const float td00 = c.tb.x * c.lambda_v.x, td01 = c.tr.x * c.lambda_v.y, td02 = c.tg.x * c.lambda_v.z;
    const float td10 = c.tb.y * c.lambda_v.x, td11 = c.tr.y * c.lambda_v.y, td12 = c.tg.y * c.lambda_v.z;
    const float td20 = c.lambda_v.x,          td21 = c.lambda_v.y,          td22 = c.lambda_v.z;

    c.H = make_float3x3(
        td01 - td00, td02 - td00, td00,
        td11 - td10, td12 - td10, td10,
        td21 - td20, td22 - td20, td20);

    const float s = td20;
    c.normalized = (fabsf(s) > 1.0e-20f);
    c.inv_s = c.normalized ? (1.0f / s) : 1.0f;
    if (c.normalized) {
#pragma unroll
        for (int i = 0; i < 9; i++) {
            c.H.m[i] *= c.inv_s;
        }
    }
    return c;
}

__device__ __forceinline__ void ppisp_compute_homography_bwd_cached(const PPISPHomographyCache& c,
                                                                    const float3x3& grad_H,
                                                                    ColorPPISPParams* grad_color_params) {
    float3x3 gHu;
    if (c.normalized) {
        float grad_s = 0.0f;
#pragma unroll
        for (int i = 0; i < 9; i++) {
            const float g = grad_H.m[i] * c.inv_s;
            gHu.m[i] = g;
            grad_s -= g * c.H.m[i];
        }
        gHu(2, 2) += grad_s;
    } else {
        gHu = grad_H;
    }

    // grad_TD = gHu * S_inv^T
    const float gtd00 = gHu(0, 2) - gHu(0, 0) - gHu(0, 1);
    const float gtd10 = gHu(1, 2) - gHu(1, 0) - gHu(1, 1);
    const float gtd20 = gHu(2, 2) - gHu(2, 0) - gHu(2, 1);
    const float gtd01 = gHu(0, 0), gtd11 = gHu(1, 0), gtd21 = gHu(2, 0);
    const float gtd02 = gHu(0, 1), gtd12 = gHu(1, 1), gtd22 = gHu(2, 1);

    // TD = T * D backward
    float gtbx = gtd00 * c.lambda_v.x, gtby = gtd10 * c.lambda_v.x;
    float gtrx = gtd01 * c.lambda_v.y, gtry = gtd11 * c.lambda_v.y;
    float gtgx = gtd02 * c.lambda_v.z, gtgy = gtd12 * c.lambda_v.z;
    const float3 grad_lambda = make_float3(
        __fmaf_rn(c.tb.x, gtd00, __fmaf_rn(c.tb.y, gtd10, gtd20)),
        __fmaf_rn(c.tr.x, gtd01, __fmaf_rn(c.tr.y, gtd11, gtd21)),
        __fmaf_rn(c.tg.x, gtd02, __fmaf_rn(c.tg.y, gtd12, gtd22)));

    float gtgrayx, gtgrayy;
    if (c.branch == 0) {
        const float3 grad_r0 = ppisp_cross(c.r1, grad_lambda);
        const float3 grad_r1 = ppisp_cross(grad_lambda, c.r0);
        gtbx += grad_r1.x;
        gtby -= grad_r0.x;
        gtrx += grad_r1.y;
        gtry -= grad_r0.y;
        gtgx += grad_r1.z;
        gtgy -= grad_r0.z;
        gtgrayx = -(grad_r1.x + grad_r1.y + grad_r1.z);
        gtgrayy = (grad_r0.x + grad_r0.y + grad_r0.z);
    } else {
        const float3 r2 = make_float3(
            c.tgray.x * c.tb.y - c.tgray.y * c.tb.x,
            c.tgray.x * c.tr.y - c.tgray.y * c.tr.x,
            c.tgray.x * c.tg.y - c.tgray.y * c.tg.x);
        float3 grad_r0 = make_float3(0.0f, 0.0f, 0.0f);
        float3 grad_r1 = make_float3(0.0f, 0.0f, 0.0f);
        float3 grad_r2 = make_float3(0.0f, 0.0f, 0.0f);
        if (c.branch == 1) {
            ppisp_cross_bwd(grad_lambda, c.r0, r2, grad_r0, grad_r2);
        } else {
            ppisp_cross_bwd(grad_lambda, c.r1, r2, grad_r1, grad_r2);
        }
        gtbx += grad_r1.x - c.tgray.y * grad_r2.x;
        gtby += -grad_r0.x + c.tgray.x * grad_r2.x;
        gtrx += grad_r1.y - c.tgray.y * grad_r2.y;
        gtry += -grad_r0.y + c.tgray.x * grad_r2.y;
        gtgx += grad_r1.z - c.tgray.y * grad_r2.z;
        gtgy += -grad_r0.z + c.tgray.x * grad_r2.z;
        gtgrayx = -(grad_r1.x + grad_r1.y + grad_r1.z) +
                  __fmaf_rn(c.tb.y, grad_r2.x, __fmaf_rn(c.tr.y, grad_r2.y, c.tg.y * grad_r2.z));
        gtgrayy = (grad_r0.x + grad_r0.y + grad_r0.z) -
                  __fmaf_rn(c.tb.x, grad_r2.x, __fmaf_rn(c.tr.x, grad_r2.y, c.tg.x * grad_r2.z));
    }

    grad_color_params->b.x += __fmaf_rn(PPISP_COLOR_PINV_BLOCKS[0][0], gtbx, PPISP_COLOR_PINV_BLOCKS[0][2] * gtby);
    grad_color_params->b.y += __fmaf_rn(PPISP_COLOR_PINV_BLOCKS[0][1], gtbx, PPISP_COLOR_PINV_BLOCKS[0][3] * gtby);
    grad_color_params->r.x += __fmaf_rn(PPISP_COLOR_PINV_BLOCKS[1][0], gtrx, PPISP_COLOR_PINV_BLOCKS[1][2] * gtry);
    grad_color_params->r.y += __fmaf_rn(PPISP_COLOR_PINV_BLOCKS[1][1], gtrx, PPISP_COLOR_PINV_BLOCKS[1][3] * gtry);
    grad_color_params->g.x += __fmaf_rn(PPISP_COLOR_PINV_BLOCKS[2][0], gtgx, PPISP_COLOR_PINV_BLOCKS[2][2] * gtgy);
    grad_color_params->g.y += __fmaf_rn(PPISP_COLOR_PINV_BLOCKS[2][1], gtgx, PPISP_COLOR_PINV_BLOCKS[2][3] * gtgy);
    grad_color_params->n.x += __fmaf_rn(PPISP_COLOR_PINV_BLOCKS[3][0], gtgrayx, PPISP_COLOR_PINV_BLOCKS[3][2] * gtgrayy);
    grad_color_params->n.y += __fmaf_rn(PPISP_COLOR_PINV_BLOCKS[3][1], gtgrayx, PPISP_COLOR_PINV_BLOCKS[3][3] * gtgrayy);
}

// Main homography backward
__device__ __forceinline__ void ppisp_compute_homography_bwd(const ColorPPISPParams* color_params,
                                                             const float3x3& grad_H,
                                                             ColorPPISPParams* grad_color_params) {
    const PPISPHomographyCache c = ppisp_compute_homography_cached(color_params);
    ppisp_compute_homography_bwd_cached(c, grad_H, grad_color_params);
}

// Color correction backward
__device__ __forceinline__ void ppisp_apply_color_correction_bwd(const float3& rgb_in,
                                                                 const ColorPPISPParams* color_params,
                                                                 const float3& grad_rgb_out, float3& grad_rgb_in,
                                                                 ColorPPISPParams* grad_color_params) {
    const PPISPHomographyCache hcache = ppisp_compute_homography_cached(color_params);
    const float3x3& H = hcache.H;

    const float3 rgb = make_float3(fmaxf(rgb_in.x, 0.0f), fmaxf(rgb_in.y, 0.0f), fmaxf(rgb_in.z, 0.0f));
    float intensity = rgb.x + rgb.y + rgb.z;
    float3 rgi_in = make_float3(rgb.x, rgb.y, intensity);
    float3 rgi_out = H * rgi_in;

    const float z_floor = 1.0e-4f * fabsf(intensity) + 1.0e-8f;
    const float z_safe = fmaxf(rgi_out.z, z_floor);
    const float norm_factor = __fdividef(intensity, z_safe);

    // Forward outputs (out_r, out_g, intensity - out_r - out_g), so:
    //   dL/d(out_r) = grad_rgb_out.x - grad_rgb_out.z,
    //   dL/d(out_g) = grad_rgb_out.y - grad_rgb_out.z,
    //   direct dL/d(intensity) from out_b = grad_rgb_out.z.
    const float gx = grad_rgb_out.x - grad_rgb_out.z;
    const float gy = grad_rgb_out.y - grad_rgb_out.z;

    float3 grad_rgi_out;
    grad_rgi_out.x = gx * norm_factor;
    grad_rgi_out.y = gy * norm_factor;
    const float grad_norm_factor = gx * rgi_out.x + gy * rgi_out.y;

    float grad_intensity = grad_rgb_out.z;
    if (rgi_out.z > z_floor) {
        grad_rgi_out.z = -grad_norm_factor * norm_factor / z_safe;
        grad_intensity += __fdividef(grad_norm_factor, z_safe);
    } else {
        grad_rgi_out.z = 0.0f;
        grad_intensity += grad_norm_factor * __fdividef(1.0e-8f, z_safe * z_safe);
    }

    float3x3 grad_H;
    float3 grad_rgi_in;
    ppisp_mul_bwd(H, rgi_in, grad_rgi_out, grad_H, grad_rgi_in);

    grad_rgb_in.x = grad_rgi_in.x + grad_rgi_in.z;
    grad_rgb_in.y = grad_rgi_in.y + grad_rgi_in.z;
    grad_rgb_in.z = grad_rgi_in.z;

    grad_rgb_in.x = grad_rgb_in.x + grad_intensity;
    grad_rgb_in.y = grad_rgb_in.y + grad_intensity;
    grad_rgb_in.z = grad_rgb_in.z + grad_intensity;

    // Match the lower clamp in the forward color-correction stage.
    if (rgb_in.x < 0.0f)
        grad_rgb_in.x = 0.0f;
    if (rgb_in.y < 0.0f)
        grad_rgb_in.y = 0.0f;
    if (rgb_in.z < 0.0f)
        grad_rgb_in.z = 0.0f;

    ppisp_compute_homography_bwd_cached(hcache, grad_H, grad_color_params);
}
