/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "background_sh.hpp"
#include "core/cuda_error.hpp"
#include "core/skybox_sh_snapshot.hpp"
#include "kernel_stream.hpp"
#include "training/core/warp_reduce.cuh"
#include "training/fp16_sr.cuh"
#include "training/kernels/gut_regularization.cuh"
#include "training/effective_rank.cuh"
#include "training/opacity_regularization.cuh"
#include "mask_preprocess.hpp"

namespace geosun::splat::training::kernels {
    namespace {
        __device__ __forceinline__ bool is_point_outside_cropbox(
            const GutSkyEligibilityInputs& inputs, const size_t splat_idx) {
            if (!inputs.has_cropbox || inputs.means == nullptr)
                return false;
            const float mx = inputs.means[3 * splat_idx + 0];
            const float my = inputs.means[3 * splat_idx + 1];
            const float mz = inputs.means[3 * splat_idx + 2];
            const float* r = inputs.model_to_cropbox_rows;
            const float lx = r[0] * mx + r[1] * my + r[2] * mz + r[3];
            const float ly = r[4] * mx + r[5] * my + r[6] * mz + r[7];
            const float lz = r[8] * mx + r[9] * my + r[10] * mz + r[11];
            return lx < inputs.crop_min[0] || lx > inputs.crop_max[0] ||
                   ly < inputs.crop_min[1] || ly > inputs.crop_max[1] ||
                   lz < inputs.crop_min[2] || lz > inputs.crop_max[2];
        }

        __device__ __forceinline__ bool pixel_is_semantic_sky(
            const GutSkyEligibilityInputs& inputs, const size_t px_idx) {
            if (inputs.mask_u8 != nullptr) {
                const uint8_t v = inputs.mask_u8[px_idx];
                if (inputs.mask_segment_and_ignore)
                    return v >= kMaskSegmentByteMin && v <= kMaskKeepByteMin;
                return v == 0;
            }
            if (inputs.mask_f32 != nullptr) {
                const float v = inputs.mask_f32[px_idx];
                if (inputs.mask_segment_and_ignore)
                    return v >= kMaskSegmentMin && v <= kMaskKeepMin;
                return v < 0.5f;
            }
            return false;
        }

        __device__ __forceinline__ bool pixel_is_solid_keep(
            const GutSkyEligibilityInputs& inputs, const size_t px_idx) {
            if (!inputs.mask_segment_and_ignore || !inputs.mask_solid_band_authored)
                return false;
            if (inputs.mask_u8 != nullptr)
                return inputs.mask_u8[px_idx] > kMaskSolidByteMin;
            if (inputs.mask_f32 != nullptr)
                return inputs.mask_f32[px_idx] > kMaskSolidMin;
            return false;
        }

        __global__ void capture_gut_sky_nullspace_eligibility_kernel(
            const int32_t* __restrict__ radii,
            const float* __restrict__ means2d,
            const GutSkyEligibilityInputs inputs,
            uint8_t* __restrict__ eligible_out,
            const size_t count,
            const int32_t* __restrict__ vis_gids,
            const size_t out_limit) {
            const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= count || radii[2 * i] <= 0 || radii[2 * i + 1] <= 0)
                return;
            const size_t dst = vis_gids != nullptr ? static_cast<size_t>(vis_gids[i]) : i;
            if (out_limit > 0u && dst >= out_limit)
                return;
            const bool outside_cropbox = is_point_outside_cropbox(inputs, dst);
            bool eligible = false;

            const bool has_mask =
                (inputs.mask_f32 != nullptr || inputs.mask_u8 != nullptr) &&
                inputs.width > 0 && inputs.height > 0 && means2d != nullptr;
            if (has_mask) {
                const int px = min(max(static_cast<int>(floorf(means2d[2 * i + 0])), 0), inputs.width - 1);
                const int py = min(max(static_cast<int>(floorf(means2d[2 * i + 1])), 0), inputs.height - 1);
                const size_t px_idx = static_cast<size_t>(py) * static_cast<size_t>(inputs.width) +
                                      static_cast<size_t>(px);
                const bool sky_px = pixel_is_semantic_sky(inputs, px_idx);
                const bool solid_px = pixel_is_solid_keep(inputs, px_idx);
                eligible = (inputs.mask_segment_and_ignore && inputs.mask_solid_band_authored)
                               ? sky_px
                               : (sky_px || (outside_cropbox && !solid_px));
            } else {
                eligible = true;
                if (inputs.has_cropbox && !outside_cropbox) {
                    eligible = false;
                } else if (inputs.depth_prior != nullptr && inputs.depth_metric_exact &&
                           inputs.depths != nullptr && means2d != nullptr &&
                           inputs.width > 0 && inputs.height > 0 &&
                           inputs.depth_width > 0 && inputs.depth_height > 0) {
                    const int px = min(max(static_cast<int>(floorf(means2d[2 * i + 0])), 0), inputs.width - 1);
                    const int py = min(max(static_cast<int>(floorf(means2d[2 * i + 1])), 0), inputs.height - 1);
                    const int dx = min(inputs.depth_width - 1, max(0, (px * inputs.depth_width) / inputs.width));
                    const int dy = min(inputs.depth_height - 1, max(0, (py * inputs.depth_height) / inputs.height));
                    const float t = inputs.depth_prior[static_cast<size_t>(dy) *
                                                           static_cast<size_t>(inputs.depth_width) +
                                                       static_cast<size_t>(dx)];
                    if (isfinite(t) && t >= 0.018f) {
                        const float d_gt = inputs.depth_scale * t + inputs.depth_shift;
                        const float d_splat = inputs.depths[i];
                        if (isfinite(d_gt) && d_gt >= 0.05f && isfinite(d_splat) &&
                            d_splat <= 1.25f * d_gt + 0.5f) {
                            eligible = false;
                        }
                    }
                }
            }
            if (eligible) {
                eligible_out[dst] = 1u;
            }
        }

        __global__ void capture_gut_mip_compensation_kernel(
            const int32_t* radii, const float* compensation, float* view_compensation,
            const size_t n, const int32_t* vis_gids, const size_t out_limit) {
            const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i < n && radii[2 * i] > 0 && radii[2 * i + 1] > 0) {
                const size_t dst = vis_gids != nullptr ? static_cast<size_t>(vis_gids[i]) : i;
                if (out_limit > 0u && dst >= out_limit)
                    return;
                view_compensation[dst] = compensation[i];
            }
        }

        __global__ void gut_visible_opacity_regularization_kernel(
            const float* opacity_raw, const float* coverage, const float* mip_compensation,
            float* opacity_grad, const size_t n, const float weight, const float inverse_image_area,
            const GutSkyNullspaceRegularization sky_nullspace,
            const int32_t* __restrict__ vis_gids, const size_t work_n,
            const int opacity_grad_stride) {
            __shared__ float s_sky_coeffs[3 * geosun::splat::core::kSkyboxShMaxCoeffs];
            const bool sky_null_active =
                sky_nullspace.weight > 0.0f && sky_nullspace.sky_sh_coeffs != nullptr &&
                sky_nullspace.means != nullptr && sky_nullspace.sh0 != nullptr &&
                sky_nullspace.cam_position != nullptr;
            if (sky_null_active) {
                const int deg = sky_nullspace.sky_sh_degree < 0
                                    ? 0
                                    : (sky_nullspace.sky_sh_degree > geosun::splat::core::kSkyboxShMaxDegree
                                           ? geosun::splat::core::kSkyboxShMaxDegree
                                           : sky_nullspace.sky_sh_degree);
                const int n_floats = geosun::splat::core::skybox_sh_num_coeffs(deg) * 3;
                if (static_cast<int>(threadIdx.x) < n_floats) {
                    s_sky_coeffs[threadIdx.x] = sky_nullspace.sky_sh_coeffs[threadIdx.x];
                }
                __syncthreads();
            }

            const size_t tid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (tid >= work_n)
                return;
            const size_t i = vis_gids != nullptr ? static_cast<size_t>(vis_gids[tid]) : tid;
            if (i >= n || coverage[i] <= 0.0f)
                return;

            const float vis_w = coverage[i] * inverse_image_area;
            const float opacity = 1.0f / (1.0f + expf(-opacity_raw[i]));
            float op_grad = 0.0f;

            if (weight > 0.0f) {
                const float compensation = mip_compensation ? mip_compensation[i] : 1.0f;
                if (compensation > 0.0f) {
                    op_grad += geosun::splat::training::visible_opacity_entropy_gradient(
                        weight, vis_w, opacity, compensation);
                }
            }

            if (sky_null_active &&
                (sky_nullspace.eligible_mask == nullptr || sky_nullspace.eligible_mask[i] != 0u)) {
                const float mx = sky_nullspace.means[i * 3 + 0];
                const float my = sky_nullspace.means[i * 3 + 1];
                const float mz = sky_nullspace.means[i * 3 + 2];
                const float dx_raw = mx - sky_nullspace.cam_position[0];
                const float dy_raw = my - sky_nullspace.cam_position[1];
                const float dz_raw = mz - sky_nullspace.cam_position[2];
                const float len2 = dx_raw * dx_raw + dy_raw * dy_raw + dz_raw * dz_raw;
                if (len2 > 1e-12f) {
                    const float inv_len = rsqrtf(len2);
                    const float dx = dx_raw * inv_len;
                    const float dy = dy_raw * inv_len;
                    const float dz = dz_raw * inv_len;
                    const float el_sin =
                        dx * sky_nullspace.sky_up_x + dy * sky_nullspace.sky_up_y + dz * sky_nullspace.sky_up_z;
                    bool in_sky_support = el_sin > 0.02f;
                    if (in_sky_support && sky_nullspace.sky_support != nullptr) {
                        constexpr float kPiF = 3.14159265358979323846f;
                        const float el = asinf(fminf(fmaxf(el_sin, -1.0f), 1.0f));
                        const float az = atan2f(
                            dx * sky_nullspace.sky_e2_x + dy * sky_nullspace.sky_e2_y + dz * sky_nullspace.sky_e2_z,
                            dx * sky_nullspace.sky_e1_x + dy * sky_nullspace.sky_e1_y + dz * sky_nullspace.sky_e1_z);
                        const int iel = min(max(static_cast<int>(floorf(
                                                    (el + 0.5f * kPiF) * (1.0f / kPiF) *
                                                    static_cast<float>(kBackgroundShSkySupportElBins))),
                                                0),
                                            kBackgroundShSkySupportElBins - 1);
                        const int iaz = min(max(static_cast<int>(floorf(
                                                    (az + kPiF) * (0.5f / kPiF) *
                                                    static_cast<float>(kBackgroundShSkySupportAzBins))),
                                                0),
                                            kBackgroundShSkySupportAzBins - 1);
                        in_sky_support = sky_nullspace.sky_support[iel * kBackgroundShSkySupportAzBins + iaz] != 0u;
                    }
                    if (in_sky_support) {
                        float bg[3];
                        geosun::splat::core::eval_skybox_rgb_raw(
                            s_sky_coeffs, sky_nullspace.sky_sh_degree,
                            sky_nullspace.sky_cubemap, sky_nullspace.sky_cubemap_res,
                            dx, dy, dz, bg);
                        const float bg_norm2 = bg[0] * bg[0] + bg[1] * bg[1] + bg[2] * bg[2];
                        if (bg_norm2 > 0.02f) {
                            constexpr float kSh0 = 0.28209479177387814f;
                            const float* coeff = sky_nullspace.sh0 + i * sky_nullspace.sh0_stride;
                            const float raw_r = 0.5f + kSh0 * coeff[0];
                            const float raw_g = 0.5f + kSh0 * coeff[1];
                            const float raw_b = 0.5f + kSh0 * coeff[2];
                            const float dr = fminf(fmaxf(raw_r, 0.0f), 1.0f) - fminf(bg[0], 1.0f);
                            const float dg = fminf(fmaxf(raw_g, 0.0f), 1.0f) - fminf(bg[1], 1.0f);
                            const float db = fminf(fmaxf(raw_b, 0.0f), 1.0f) - fminf(bg[2], 1.0f);
                            constexpr float kInvTwoSigmaSq = 1.0f / (2.0f * 0.12f * 0.12f);
                            const float match = expf(-(dr * dr + dg * dg + db * db) * kInvTwoSigmaSq);
                            const float op_factor =
                                sky_nullspace.linear_opacity_grad ? opacity : (opacity * (1.0f - opacity));
                            op_grad += sky_nullspace.weight * vis_w * match * op_factor;
                        }
                    }
                }
            }

            if (op_grad != 0.0f) {
                const size_t dst = (opacity_grad_stride != 1 && vis_gids != nullptr)
                                       ? (tid * static_cast<size_t>(opacity_grad_stride))
                                       : i;
                opacity_grad[dst] += op_grad;
            }
        }

        // Mirrors the scale, effective-rank and DC terms in the FastGS backward.
        __global__ void gut_param_regularization_kernel(
            const float* __restrict__ log_scales, float* __restrict__ scales_grad,
            const float* __restrict__ sh0, float* __restrict__ sh0_grad, const int sh0_stride,
            const int n, const float erank_weight, const float dc_weight,
            float* __restrict__ erank_loss_out, float* __restrict__ dc_loss_out,
            const GutShapeRegularization shape) {
            const int i = blockIdx.x * blockDim.x + threadIdx.x;
            float scale_loss = 0.0f;
            float erank_loss = 0.0f;
            float dc_loss = 0.0f;
            float opacity_loss = 0.0f;
            if (i < n) {
                const bool apply_shape = !shape.blend_peak || shape.blend_peak[i] > 0.0f;
                if (apply_shape && shape.log_scale_weight > 0.0f) {
                    constexpr float kLogScaleRegFloor = -27.631021f; // log(1e-12f), matches MRNF decay floor
                    constexpr float kLogScaleRegMinAxisLogRatio = -3.2188758f; // log(0.04f), matches NormalFlatness 25:1 surfel floor
                    const float s_max = fmaxf(log_scales[3 * i + 0], fmaxf(log_scales[3 * i + 1], log_scales[3 * i + 2]));
                    const float axis_floor = fmaxf(kLogScaleRegFloor, s_max + kLogScaleRegMinAxisLogRatio);
                    const float coef = shape.log_scale_weight / (3.0f * static_cast<float>(n));
                    for (int axis = 0; axis < 3; ++axis) {
                        const int offset = 3 * i + axis;
                        const float scale = log_scales[offset];
                        scale_loss += coef * fmaxf(scale, axis_floor);
                        if (scale > axis_floor)
                            scales_grad[offset] += coef;
                    }
                }
                if (apply_shape && erank_weight > 0.0f) {
                    const float* s = log_scales + 3 * i;
                    const auto penalty = geosun::splat::training::effective_rank_penalty(s[0], s[1], s[2]);
                    const float coef = erank_weight / static_cast<float>(n);
                    erank_loss = coef * penalty.value;
                    for (int axis = 0; axis < 3; ++axis)
                        scales_grad[3 * i + axis] += coef * penalty.gradient[axis];
                }
                if (apply_shape && shape.opacity_reg_weight > 0.0f &&
                    shape.opacity_raw != nullptr && shape.opacity_grad != nullptr) {
                    const float x = shape.opacity_raw[i];
                    const float sig = 1.0f / (1.0f + expf(-x));
                    const float deriv = (x > 0.0f) ? 0.25f : (sig * (1.0f - sig));
                    const float coef = shape.opacity_reg_weight / static_cast<float>(n);
                    shape.opacity_grad[i] += coef * deriv;
                    opacity_loss = coef * fmaxf(sig, 0.5f + 0.25f * x);
                }
                if (dc_weight > 0.0f) {
                    constexpr float kSh0 = 0.28209479177387814f;
                    const float lo_limit = -0.5f / kSh0;
                    const float hi_limit = (fmaxf(shape.dc_max_rgb, 1.0f) - 0.5f) / kSh0;
                    // The gradient stays per splat; the reported loss is the mean over splats.
                    const float reported_loss_weight = dc_weight / (3.0f * static_cast<float>(n));
                    const float* coeff = sh0 + i * sh0_stride;
                    for (int c = 0; c < 3; ++c) {
                        float delta = 0.0f;
                        if (coeff[c] > hi_limit)
                            delta = coeff[c] - hi_limit;
                        else if (coeff[c] < lo_limit)
                            delta = coeff[c] - lo_limit;
                        sh0_grad[i * sh0_stride + c] += (2.0f * dc_weight / 3.0f) * delta;
                        dc_loss += reported_loss_weight * delta * delta;
                    }
                }
            }
            if (shape.scale_loss_out != nullptr) {
                const float block_sum = geosun::splat::core::warp_ops::block_reduce_sum(scale_loss);
                if (threadIdx.x == 0 && block_sum != 0.0f)
                    atomicAdd(shape.scale_loss_out, block_sum);
            }
            if (erank_loss_out != nullptr) {
                const float block_sum = geosun::splat::core::warp_ops::block_reduce_sum(erank_loss);
                if (threadIdx.x == 0 && block_sum != 0.0f)
                    atomicAdd(erank_loss_out, block_sum);
            }
            if (dc_loss_out != nullptr) {
                const float block_sum = geosun::splat::core::warp_ops::block_reduce_sum(dc_loss);
                if (threadIdx.x == 0 && block_sum != 0.0f)
                    atomicAdd(dc_loss_out, block_sum);
            }
            if (shape.opacity_loss_out != nullptr) {
                const float block_sum = geosun::splat::core::warp_ops::block_reduce_sum(opacity_loss);
                if (threadIdx.x == 0 && block_sum != 0.0f)
                    atomicAdd(shape.opacity_loss_out, block_sum);
            }
        }
    } // namespace

    void capture_gut_mip_compensation(
        const int32_t* radii, const float* compensation, float* view_compensation,
        const size_t n, cudaStream_t stream, const int32_t* vis_gids, const size_t out_limit) {
        stream = resolve_stream(stream);
        if (n == 0 || !radii || !compensation || !view_compensation)
            return;
        constexpr int kBlock = 256;
        capture_gut_mip_compensation_kernel<<<(n + kBlock - 1) / kBlock, kBlock, 0, stream>>>(
            radii, compensation, view_compensation, n, vis_gids, out_limit);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.regularization.gut_opacity_mip");
    }

    void capture_gut_sky_nullspace_eligibility(
        const int32_t* radii, const float* means2d, const GutSkyEligibilityInputs& inputs,
        uint8_t* eligible_out, const size_t count, cudaStream_t stream, const int32_t* vis_gids,
        const size_t out_limit) {
        stream = resolve_stream(stream);
        if (count == 0 || !radii || !eligible_out)
            return;
        constexpr int kBlock = 256;
        capture_gut_sky_nullspace_eligibility_kernel<<<(count + kBlock - 1) / kBlock, kBlock, 0, stream>>>(
            radii, means2d, inputs, eligible_out, count, vis_gids, out_limit);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.regularization.gut_sky_nullspace_eligibility");
    }

    void launch_gut_visible_opacity_regularization(
        const float* opacity_raw, const float* coverage, const float* mip_compensation,
        float* opacity_grad, const size_t n, const float weight, const float inverse_image_area,
        cudaStream_t stream, const GutSkyNullspaceRegularization& sky_nullspace,
        const int32_t* vis_gids, const size_t vis_count, const int opacity_grad_stride) {
        stream = resolve_stream(stream);
        const size_t work_n = (vis_gids != nullptr) ? vis_count : n;
        if (n == 0 || work_n == 0 || (weight <= 0.0f && sky_nullspace.weight <= 0.0f) || inverse_image_area <= 0.0f ||
            !opacity_raw || !coverage || !opacity_grad)
            return;
        constexpr int kBlock = 256;
        gut_visible_opacity_regularization_kernel<<<(work_n + kBlock - 1) / kBlock, kBlock, 0, stream>>>(
            opacity_raw, coverage, mip_compensation, opacity_grad, n, weight, inverse_image_area, sky_nullspace,
            vis_gids, work_n, opacity_grad_stride);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.regularization.gut_visible_opacity");
    }

    void launch_gut_param_regularization(
        const float* log_scales, float* scales_grad, const float* sh0, float* sh0_grad,
        const int sh0_stride, const int n, const float erank_weight, const float dc_weight,
        float* erank_loss_out, float* dc_loss_out, cudaStream_t stream,
        const GutShapeRegularization& shape) {
        stream = resolve_stream(stream);
        if (n <= 0 || (erank_weight <= 0.0f && dc_weight <= 0.0f &&
                       shape.log_scale_weight <= 0.0f && shape.opacity_reg_weight <= 0.0f))
            return;
        constexpr int kBlock = 256;
        gut_param_regularization_kernel<<<(n + kBlock - 1) / kBlock, kBlock, 0, stream>>>(
            log_scales, scales_grad, sh0, sh0_grad, sh0_stride, n,
            erank_weight, dc_weight,
            erank_weight > 0.0f ? erank_loss_out : nullptr,
            dc_weight > 0.0f ? dc_loss_out : nullptr, shape);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.regularization.gut_params");
    }

    namespace {
        constexpr float kSbSoftplusBeta = 6.931471805599453f; // 10 * ln(2)
        constexpr float kSbMinRawRgb = -0.75f;
        constexpr float kSbMaxRawRgb = 1.25f;

        __device__ __forceinline__ float sb_softplus(const float x) {
            const float z = x * kSbSoftplusBeta;
            if (z > 20.0f) {
                return x;
            }
            if (z < -20.0f) {
                return expf(z) / kSbSoftplusBeta;
            }
            return log1pf(expf(z)) / kSbSoftplusBeta;
        }

        __device__ __forceinline__ float sb_softplus_deriv(const float x) {
            const float z = x * kSbSoftplusBeta;
            if (z > 20.0f) {
                return 1.0f;
            }
            if (z < -20.0f) {
                return expf(z);
            }
            return 1.0f / (1.0f + expf(-z));
        }

        __global__ void gut_sb_post_step_kernel(
            __half* __restrict__ sb_params,
            const size_t n,
            const int sb_lobes,
            const float min_beta,
            const float max_beta,
            const float color_decay,
            const float chroma_decay,
            const float* __restrict__ blend_peak,
            const bool* __restrict__ crop_damping_mask,
            const int crop_damping_mask_size,
            const float cropbox_lr_scale,
            const uint32_t sr_seed) {
            const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= n) {
                return;
            }
            float decay_scale = 1.0f;
            if (crop_damping_mask != nullptr && i < static_cast<size_t>(crop_damping_mask_size) &&
                crop_damping_mask[i]) {
                if (!(cropbox_lr_scale > 0.0f)) {
                    return;
                }
                decay_scale = cropbox_lr_scale;
            }
            const bool visible = (blend_peak == nullptr || blend_peak[i] > 0.0f);
            const size_t stride = static_cast<size_t>(sb_lobes) * 6u;
            const size_t row_base = i * stride;
            __half* const p = sb_params + row_base;
            // Decorrelate post-step SR hash from the preceding Adam step on the same iteration.
            const uint32_t post_seed = (sr_seed != 0u) ? ((sr_seed ^ 0x6b2f1d93u) | 1u) : 0u;
            for (int l = 0; l < sb_lobes; ++l) {
                const int off = l * 6;
                const __half h0 = p[off + 0];
                const __half h1 = p[off + 1];
                const __half h2 = p[off + 2];
                const __half h5 = p[off + 5];
                float rgb[3] = {__half2float(h0), __half2float(h1), __half2float(h2)};
                const float lobe_beta = fminf(fmaxf(__half2float(h5), min_beta), max_beta);
                if (visible && (color_decay > 0.0f || chroma_decay > 0.0f)) {
                    float dev[3] = {0.0f, 0.0f, 0.0f};
                    if (chroma_decay > 0.0f) {
                        const float a0 = sb_softplus(rgb[0]);
                        const float a1 = sb_softplus(rgb[1]);
                        const float a2 = sb_softplus(rgb[2]);
                        dev[0] = (2.0f * a0 - a1 - a2) * (1.0f / 3.0f);
                        dev[1] = (2.0f * a1 - a0 - a2) * (1.0f / 3.0f);
                        dev[2] = (2.0f * a2 - a0 - a1) * (1.0f / 3.0f);
                    }
                    const float pos_beta = fmaxf(lobe_beta, 0.0f);
                    const float eff_color_decay = (color_decay * decay_scale) * expf(-pos_beta);
                    const float eff_chroma_decay = chroma_decay * decay_scale;
                    for (int c = 0; c < 3; ++c) {
                        rgb[c] -= (eff_color_decay + eff_chroma_decay * dev[c]) * sb_softplus_deriv(rgb[c]);
                    }
                }
                const __half orig_rgb[3] = {h0, h1, h2};
                for (int c = 0; c < 3; ++c) {
                    const float clamped = fminf(fmaxf(rgb[c], kSbMinRawRgb), kSbMaxRawRgb);
                    const __half nh = fp16_sr::float_to_half_sr_f32(
                        clamped, post_seed, static_cast<int64_t>(row_base + static_cast<size_t>(off + c)));
                    if (__half_as_ushort(nh) != __half_as_ushort(orig_rgb[c])) {
                        p[off + c] = nh;
                    }
                }
                const __half nb = fp16_sr::float_to_half_sr_f32(
                    lobe_beta, post_seed, static_cast<int64_t>(row_base + static_cast<size_t>(off + 5)));
                if (__half_as_ushort(nb) != __half_as_ushort(h5)) {
                    p[off + 5] = nb;
                }
            }
        }
    } // namespace

    void launch_gut_sb_post_step(
        __half* sb_params,
        const size_t n,
        const int sb_lobes,
        const float min_beta,
        const float max_beta,
        const float color_decay,
        const float chroma_decay,
        const float* blend_peak,
        cudaStream_t stream,
        const bool* crop_damping_mask,
        const int crop_damping_mask_size,
        const float cropbox_lr_scale,
        const uint32_t sr_seed) {
        stream = resolve_stream(stream);
        if (n == 0 || sb_lobes <= 0 || sb_params == nullptr) {
            return;
        }
        constexpr size_t kBlock = 256;
        gut_sb_post_step_kernel<<<static_cast<unsigned int>((n + kBlock - 1) / kBlock), kBlock, 0, stream>>>(
            sb_params, n, sb_lobes, min_beta, max_beta, color_decay, chroma_decay, blend_peak,
            crop_damping_mask, crop_damping_mask_size, cropbox_lr_scale, sr_seed);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.gut_sb_post_step");
    }

} // namespace geosun::splat::training::kernels
