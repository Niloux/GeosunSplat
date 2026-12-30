/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "../rasterization/gsplat/Cameras.cuh"
#include "core/cuda_error.hpp"
#include "core/logger.hpp"
#include "depth_loss.hpp"
#include "mask_preprocess.hpp"
#include "training/core/warp_reduce.cuh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <type_traits>
#include <vector>

#include "kernel_stream.hpp"

namespace geosun::splat::training::kernels {
    namespace {
        namespace slots = depth_loss_slots;

        constexpr int kThreadsPerBlock = 256;
        constexpr size_t kMaxBlocks = 1024;

        constexpr float kMinFloorAbs = 1.0e-8f;
        constexpr double kMinVariance = 1.0e-20;

        constexpr int kPrimaryStatCount = 3;
        constexpr int kInverseStatCount = 2;
        constexpr int kLossStatCount = 2;

        [[nodiscard]] size_t depth_loss_block_count(const size_t num_pixels) {
            return std::min((num_pixels + kThreadsPerBlock - 1) / kThreadsPerBlock, kMaxBlocks);
        }

        __device__ __forceinline__ float sign_of(const float v) {
            return v > 0.0f ? 1.0f : (v < 0.0f ? -1.0f : 0.0f);
        }

        __device__ __forceinline__ float robust_rho(const float x) {
            const float x2 = x * x;
            return 0.5f * x2 / (1.0f + x2);
        }

        __device__ __forceinline__ float robust_psi(const float x) {
            const float x2 = x * x;
            const float den = 1.0f + x2;
            return x / (den * den);
        }

        __device__ __forceinline__ float deadband_signed_residual(const float r, const float delta) {
            const float excess = fabsf(r) - delta;
            return excess > 0.0f ? sign_of(r) * excess : 0.0f;
        }

        __device__ __forceinline__ bool pixel_active(
            const float target,
            const float depth_accum,
            const float alpha) {
            return target > 0.0f &&
                   alpha > kDepthLossMinAlpha &&
                   isfinite(target) &&
                   isfinite(depth_accum) &&
                   isfinite(alpha);
        }

        template <bool Weighted>
        __device__ __forceinline__ float load_pixel_weight(
            const float* __restrict__ pixel_weight,
            const size_t idx) {
            if constexpr (Weighted) {
                const float value = pixel_weight[idx];
                return isfinite(value) && value > 0.0f ? value : 0.0f;
            }
            return 1.0f;
        }

        // Sequential block reductions share warp_reduce's static shared buffer;
        // the leading __syncthreads keeps consecutive reductions from racing.
        template <int N>
        __device__ void reduce_and_store(
            double (&vals)[N],
            double* __restrict__ out,
            const int num_blocks) {
#pragma unroll
            for (int i = 0; i < N; ++i) {
                __syncthreads();
                const double reduced = geosun::splat::core::warp_ops::block_reduce_sum(vals[i]);
                if (threadIdx.x == 0) {
                    out[i * num_blocks + blockIdx.x] = reduced;
                }
            }
        }

        template <int N>
        __device__ void reduce_block_partials(
            const double* __restrict__ block_partials,
            double (&sums)[N],
            const int num_blocks) {
            for (int i = threadIdx.x; i < num_blocks; i += blockDim.x) {
#pragma unroll
                for (int k = 0; k < N; ++k) {
                    sums[k] += block_partials[k * num_blocks + i];
                }
            }
#pragma unroll
            for (int k = 0; k < N; ++k) {
                __syncthreads();
                sums[k] = geosun::splat::core::warp_ops::block_reduce_sum(sums[k]);
            }
        }

        struct RayDistanceDepth {
            const float* values;
            DepthRayGrid grid;
            int stride;

            __device__ float scale_for_ray(const float value, const size_t idx) const {
                const int x = static_cast<int>(idx % stride);
                const int y = static_cast<int>(idx / stride);
                return value * grid.ray_length(x, y);
            }

            __device__ float operator[](const size_t idx) const {
                return scale_for_ray(values[idx], idx);
            }
        };

        template <bool Weighted, typename Depth>
        __global__ void depth_loss_stats_primary_kernel(
            const Depth rendered_depth_accum,
            const float* __restrict__ rendered_alpha_accum,
            const float* __restrict__ target_depth,
            const float* __restrict__ pixel_weight,
            double* __restrict__ block_partials,
            const size_t num_pixels,
            const int num_blocks) {

            double sums[kPrimaryStatCount] = {};
            for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
                 idx < num_pixels;
                 idx += static_cast<size_t>(blockDim.x) * gridDim.x) {
                const float t = target_depth[idx];
                const float d_raw = rendered_depth_accum[idx];
                const float a = rendered_alpha_accum[idx];
                if (!pixel_active(t, d_raw, a)) {
                    continue;
                }
                const float w = load_pixel_weight<Weighted>(pixel_weight, idx);
                if (w == 0.0f) {
                    continue;
                }
                const double aw = static_cast<double>(a) * w;
                const double e = fmaxf(d_raw, 0.0f) / a;
                sums[0] += aw;
                sums[1] += aw * e;
                sums[2] += 1.0;
            }
            reduce_and_store(sums, block_partials, num_blocks);
        }

        __global__ void depth_loss_finalize_primary_kernel(
            const double* __restrict__ block_partials,
            float* __restrict__ finals,
            const int num_blocks) {

            double sums[kPrimaryStatCount] = {};
            reduce_block_partials(block_partials, sums, num_blocks);
            if (threadIdx.x != 0) {
                return;
            }

            const double sum_alpha = sums[0];
            const double count = sums[2];
            const bool valid = sum_alpha > 0.0;
            const double mean_e = valid ? sums[1] / sum_alpha : 0.0;

            finals[slots::kValid] = valid ? 1.0f : 0.0f;
            finals[slots::kFloor] = fmaxf(kMinFloorAbs,
                                          kDepthLossFloorFraction * static_cast<float>(mean_e));
            finals[slots::kSumAlpha] = static_cast<float>(sum_alpha);
            finals[slots::kCount] = static_cast<float>(count);
            finals[slots::kMeanExpectedDepth] = static_cast<float>(mean_e);
        }

        template <bool Weighted, typename Depth>
        __global__ void depth_loss_stats_inverse_kernel(
            const Depth rendered_depth_accum,
            const float* __restrict__ rendered_alpha_accum,
            const float* __restrict__ target_depth,
            const float* __restrict__ pixel_weight,
            const float* __restrict__ finals,
            double* __restrict__ block_partials,
            const size_t num_pixels,
            const int num_blocks,
            const float floor_override) {

            const float floor_f = floor_override > 0.0f ? floor_override : finals[slots::kFloor];
            const bool valid = finals[slots::kValid] > 0.5f;

            double sums[kInverseStatCount] = {};
            if (valid) {
                for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
                     idx < num_pixels;
                     idx += static_cast<size_t>(blockDim.x) * gridDim.x) {
                    const float t = target_depth[idx];
                    const float d_raw = rendered_depth_accum[idx];
                    const float a = rendered_alpha_accum[idx];
                    if (!pixel_active(t, d_raw, a)) {
                        continue;
                    }
                    const float w = load_pixel_weight<Weighted>(pixel_weight, idx);
                    if (w == 0.0f) {
                        continue;
                    }
                    const float e = fmaxf(d_raw, 0.0f) / a;
                    const double p = 1.0f / (e + floor_f);
                    const double aw = static_cast<double>(a) * w;
                    sums[0] += aw * p;
                    sums[1] += aw * p * p;
                }
            }
            reduce_and_store(sums, block_partials, num_blocks);
        }

        __global__ void depth_loss_finalize_alignment_kernel(
            const double* __restrict__ block_partials,
            float* __restrict__ finals,
            const int num_blocks,
            const int anchor_model,
            const float anchor_scale,
            const float anchor_shift,
            const float anchor_floor) {

            double sums[kInverseStatCount] = {};
            reduce_block_partials(block_partials, sums, num_blocks);
            if (threadIdx.x != 0) {
                return;
            }

            bool valid = finals[slots::kValid] > 0.5f &&
                         anchor_floor > 0.0f &&
                         isfinite(anchor_scale) &&
                         isfinite(anchor_shift);
            const double sum_alpha = finals[slots::kSumAlpha];

            double mean_p = 0.0;
            double var_p = 0.0;
            double sigma_p = 0.0;
            if (valid) {
                mean_p = sums[0] / sum_alpha;
                var_p = fmax(sums[1] / sum_alpha - mean_p * mean_p, 0.0);
                sigma_p = sqrt(fmax(var_p, kMinVariance));
            }

            if (valid) {
                finals[slots::kFloor] = anchor_floor;
            }

            finals[slots::kValid] = valid ? 1.0f : 0.0f;
            finals[slots::kModel] = static_cast<float>(anchor_model);
            finals[slots::kScale] = anchor_scale;
            finals[slots::kShift] = anchor_shift;
            finals[slots::kSigmaP] = static_cast<float>(sigma_p);
            finals[slots::kInvNorm] = valid ? static_cast<float>(1.0 / sum_alpha) : 0.0f;
        }

        struct PixelSample {
            bool ok;
            float alpha;
            float weighted_alpha;
            float e;
            float p;
            float d;
            float delta;
        };

        template <bool Weighted, typename Depth>
        __device__ __forceinline__ PixelSample load_sample(
            const size_t idx,
            const Depth rendered_depth_accum,
            const float* __restrict__ rendered_alpha_accum,
            const float* __restrict__ target_depth,
            const float* __restrict__ pixel_weight,
            const int model,
            const float a,
            const float b,
            const float floor_f,
            const float p_max,
            const float half_step) {

            PixelSample s{};
            const float t = target_depth[idx];
            const float d_raw = rendered_depth_accum[idx];
            const float alpha = rendered_alpha_accum[idx];
            if (!pixel_active(t, d_raw, alpha)) {
                return s;
            }
            const float w = load_pixel_weight<Weighted>(pixel_weight, idx);
            if (w == 0.0f) {
                return s;
            }
            s.alpha = alpha;
            s.weighted_alpha = alpha * w;
            s.e = fmaxf(d_raw, 0.0f) / alpha;
            s.p = 1.0f / (s.e + floor_f);
            const float fit = a * t + b;
            if (model == 0) {
                if (!(fit > 0.0f)) {
                    return s;
                }
                s.d = fminf(fit, p_max);
                s.delta = half_step;
            } else {
                if (!(fit > 0.0f)) {
                    return s;
                }
                s.d = 1.0f / (fit + floor_f);
                s.delta = half_step * s.d * s.d;
            }
            s.ok = true;
            return s;
        }

        template <bool Weighted, typename Depth>
        __global__ void depth_loss_grad_kernel(
            const Depth rendered_depth_accum,
            const float* __restrict__ rendered_alpha_accum,
            const float* __restrict__ target_depth,
            const float* __restrict__ pixel_weight,
            float* __restrict__ grad_depth,
            float* __restrict__ grad_alpha,
            const float* __restrict__ finals,
            double* __restrict__ block_partials,
            const int width,
            const int height,
            const float weight,
            const float lambda_grad,
            const float quantization_step,
            const int num_blocks) {

            const bool valid = finals[slots::kValid] > 0.5f;
            const int model = static_cast<int>(finals[slots::kModel]);
            const float a = finals[slots::kScale];
            const float b = finals[slots::kShift];
            const float floor_f = finals[slots::kFloor];
            const float inv_norm = finals[slots::kInvNorm];
            const float sigma_p = finals[slots::kSigmaP];
            const float inv_scaled_sigma =
                valid && sigma_p > 0.0f ? 1.0f / (kDepthLossResidualScale * sigma_p) : 0.0f;
            const float p_max = 1.0f / floor_f;
            const float half_step = 0.5f * quantization_step * fabsf(a);
            const size_t num_pixels = static_cast<size_t>(width) * height;

            double sums[kLossStatCount] = {};
            for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
                 idx < num_pixels;
                 idx += static_cast<size_t>(blockDim.x) * gridDim.x) {
                if (!valid) {
                    grad_depth[idx] = 0.0f;
                    if (grad_alpha) {
                        grad_alpha[idx] = 0.0f;
                    }
                    continue;
                }
                const int x = static_cast<int>(idx % width);
                const int y = static_cast<int>(idx / width);
                const PixelSample c = load_sample<Weighted>(
                    idx, rendered_depth_accum, rendered_alpha_accum, target_depth, pixel_weight,
                    model, a, b, floor_f, p_max, half_step);

                float gp = 0.0f;
                if (c.ok) {
                    const float x_r =
                        deadband_signed_residual(c.p - c.d, c.delta) * inv_scaled_sigma;
                    if (x_r != 0.0f) {
                        sums[0] += static_cast<double>(c.weighted_alpha) * robust_rho(x_r);
                        gp += c.weighted_alpha * robust_psi(x_r) * inv_scaled_sigma;
                    }

                    if (x + 1 < width) {
                        const PixelSample n = load_sample<Weighted>(
                            idx + 1, rendered_depth_accum, rendered_alpha_accum, target_depth, pixel_weight,
                            model, a, b, floor_f, p_max, half_step);
                        if (n.ok) {
                            const float h = (n.p - c.p) - (n.d - c.d);
                            const float x_h =
                                deadband_signed_residual(h, c.delta + n.delta) * inv_scaled_sigma;
                            if (x_h != 0.0f) {
                                const float w2 = fminf(c.weighted_alpha, n.weighted_alpha);
                                sums[1] += static_cast<double>(w2) * robust_rho(x_h);
                                gp -= lambda_grad * w2 * robust_psi(x_h) * inv_scaled_sigma;
                            }
                        }
                    }
                    if (y + 1 < height) {
                        const PixelSample n = load_sample<Weighted>(
                            idx + width, rendered_depth_accum, rendered_alpha_accum, target_depth, pixel_weight,
                            model, a, b, floor_f, p_max, half_step);
                        if (n.ok) {
                            const float v = (n.p - c.p) - (n.d - c.d);
                            const float x_v =
                                deadband_signed_residual(v, c.delta + n.delta) * inv_scaled_sigma;
                            if (x_v != 0.0f) {
                                const float w2 = fminf(c.weighted_alpha, n.weighted_alpha);
                                sums[1] += static_cast<double>(w2) * robust_rho(x_v);
                                gp -= lambda_grad * w2 * robust_psi(x_v) * inv_scaled_sigma;
                            }
                        }
                    }
                    if (x > 0) {
                        const PixelSample n = load_sample<Weighted>(
                            idx - 1, rendered_depth_accum, rendered_alpha_accum, target_depth, pixel_weight,
                            model, a, b, floor_f, p_max, half_step);
                        if (n.ok) {
                            const float h = (c.p - n.p) - (c.d - n.d);
                            const float x_h =
                                deadband_signed_residual(h, c.delta + n.delta) * inv_scaled_sigma;
                            if (x_h != 0.0f) {
                                const float w2 = fminf(n.weighted_alpha, c.weighted_alpha);
                                gp += lambda_grad * w2 * robust_psi(x_h) * inv_scaled_sigma;
                            }
                        }
                    }
                    if (y > 0) {
                        const PixelSample n = load_sample<Weighted>(
                            idx - width, rendered_depth_accum, rendered_alpha_accum, target_depth, pixel_weight,
                            model, a, b, floor_f, p_max, half_step);
                        if (n.ok) {
                            const float v = (c.p - n.p) - (c.d - n.d);
                            const float x_v =
                                deadband_signed_residual(v, c.delta + n.delta) * inv_scaled_sigma;
                            if (x_v != 0.0f) {
                                const float w2 = fminf(n.weighted_alpha, c.weighted_alpha);
                                gp += lambda_grad * w2 * robust_psi(x_v) * inv_scaled_sigma;
                            }
                        }
                    }
                }

                if (c.ok && gp != 0.0f) {
                    const float dp_de = -c.p * c.p;
                    const float g = weight * inv_norm * gp * dp_de;
                    float dz = g / c.alpha;
                    if constexpr (std::is_same_v<Depth, RayDistanceDepth>)
                        dz = rendered_depth_accum.scale_for_ray(dz, idx);
                    grad_depth[idx] = dz;
                    if (grad_alpha) {
                        grad_alpha[idx] = -g * c.e / c.alpha;
                    }
                } else {
                    grad_depth[idx] = 0.0f;
                    if (grad_alpha) {
                        grad_alpha[idx] = 0.0f;
                    }
                }
            }
            reduce_and_store(sums, block_partials, num_blocks);
        }

        constexpr size_t kMaxAnchorSamples = 262144;
        constexpr size_t kRansacScoreSubset = 16384;
        constexpr int kRansacIterations = 256;
        constexpr int kMinAnchorSamples = 256;
        constexpr float kMinAnchorCorr = 0.35f;
        constexpr float kMinAnchorInlierFraction = 0.3f;

        // Projects every stride-th point, samples the prior at the landing
        // pixel, and appends (prior value, camera-space depth) pairs.
        __device__ float2 project_anchor(const DepthCameraProjection& p, float x, float y, float z,
                                         float fx, float fy, float cx, float cy, int w, int h) {
            const glm::vec3 point(x, y, z);
            if (p.model == CameraModelType::EQUIRECTANGULAR) {
                EquirectangularCameraModel::Parameters k{};
                k.resolution = {static_cast<uint32_t>(w), static_cast<uint32_t>(h)};
                const auto uv = EquirectangularCameraModel(k).camera_ray_to_image_point(point, 0.f);
                return make_float2(uv.imagePoint.x, uv.imagePoint.y);
            }
            if (p.model == CameraModelType::FISHEYE) {
                OpenCVFisheyeCameraModel<>::Parameters k{};
                k.resolution = {static_cast<uint32_t>(w), static_cast<uint32_t>(h)};
                k.focal_length = {fx, fy};
                k.principal_point = {cx, cy};
                for (int i = 0; i < 4; ++i)
                    k.radial_coeffs[i] = p.radial[i];
                const auto uv = OpenCVFisheyeCameraModel<>(k).camera_ray_to_image_point(point, 0.f);
                return uv.valid_flag ? make_float2(uv.imagePoint.x, uv.imagePoint.y) : make_float2(-1.f, -1.f);
            }
            if (p.model == CameraModelType::THIN_PRISM_FISHEYE) {
                ThinPrismFisheyeCameraModel<>::Parameters k{};
                k.resolution = {static_cast<uint32_t>(w), static_cast<uint32_t>(h)};
                k.focal_length = {fx, fy};
                k.principal_point = {cx, cy};
                for (int i = 0; i < 4; ++i) {
                    k.radial_coeffs[i] = p.radial[i];
                    k.thin_prism_coeffs[i] = p.thin_prism[i];
                }
                const auto uv = ThinPrismFisheyeCameraModel<>(k).camera_ray_to_image_point(point, 0.f);
                return uv.valid_flag ? make_float2(uv.imagePoint.x, uv.imagePoint.y) : make_float2(-1.f, -1.f);
            }
            OpenCVPinholeCameraModel<>::Parameters k{};
            k.resolution = {static_cast<uint32_t>(w), static_cast<uint32_t>(h)};
            k.focal_length = {fx, fy};
            k.principal_point = {cx, cy};
            for (int i = 0; i < 6; ++i)
                k.radial_coeffs[i] = p.radial[i];
            for (int i = 0; i < 2; ++i)
                k.tangential_coeffs[i] = p.tangential[i];
            const auto uv = OpenCVPinholeCameraModel<>(k).camera_ray_to_image_point(point, 0.f);
            return uv.valid_flag ? make_float2(uv.imagePoint.x, uv.imagePoint.y) : make_float2(-1.f, -1.f);
        }

        __global__ void depth_anchor_collect_kernel(
            const float* __restrict__ points_xyz,
            const size_t num_samples,
            const size_t stride,
            const float* __restrict__ w2c,
            const float fx,
            const float fy,
            const float cx,
            const float cy,
            const float* __restrict__ prior,
            const int width,
            const int height,
            const float near_plane,
            const float3 aabb_lo,
            const float3 aabb_hi,
            float2* __restrict__ pairs_out,
            int* __restrict__ pair_count,
            const int pair_capacity,
            const DepthCameraProjection projection) {

            const float4 r1 = make_float4(w2c[0], w2c[1], w2c[2], w2c[3]);
            const float4 r2 = make_float4(w2c[4], w2c[5], w2c[6], w2c[7]);
            const float4 r3 = make_float4(w2c[8], w2c[9], w2c[10], w2c[11]);

            for (size_t s = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
                 s < num_samples;
                 s += static_cast<size_t>(blockDim.x) * gridDim.x) {
                const size_t idx = s * stride;
                const float x = points_xyz[idx * 3 + 0];
                const float y = points_xyz[idx * 3 + 1];
                const float zw = points_xyz[idx * 3 + 2];
                if (!isfinite(x) || !isfinite(y) || !isfinite(zw)) {
                    continue;
                }
                if (x < aabb_lo.x || x > aabb_hi.x ||
                    y < aabb_lo.y || y > aabb_hi.y ||
                    zw < aabb_lo.z || zw > aabb_hi.z) {
                    continue;
                }
                const float z = r3.x * x + r3.y * y + r3.z * zw + r3.w;
                const float xc = r1.x * x + r1.y * y + r1.z * zw + r1.w;
                const float yc = r2.x * x + r2.y * y + r2.z * zw + r2.w;
                if (projection.pinhole_ray_distance && !(z > near_plane))
                    continue;
                const float depth = projection.model == CameraModelType::PINHOLE && !projection.pinhole_ray_distance
                                        ? z
                                        : sqrtf(xc * xc + yc * yc + z * z);
                if (!(depth > near_plane) || !isfinite(depth))
                    continue;
                const float2 uv = project_anchor(projection, xc, yc, z, fx, fy, cx, cy, width, height);
                if (!isfinite(uv.x) || !isfinite(uv.y))
                    continue;
                const int u = static_cast<int>(floorf(uv.x));
                const int v = static_cast<int>(floorf(uv.y));
                if (u < 0 || u >= width || v < 0 || v >= height) {
                    continue;
                }
                const float t = prior[static_cast<size_t>(v) * width + u];
                if (!(t > 0.0f) || !isfinite(t)) {
                    continue;
                }
                const int slot = atomicAdd(pair_count, 1);
                if (slot < pair_capacity) {
                    pairs_out[slot] = make_float2(t, depth);
                }
            }
        }

        struct RobustFit {
            bool usable = false;
            double a = 0.0;
            double b = 0.0;
            double corr = 0.0;
            size_t inliers = 0;
        };

        // RANSAC affine fit y = a*t + b over (t, y) pairs, least-squares refit
        // on the consensus set. Survives the heavily contaminated sparse
        // clouds that break a plain least-squares + trim.
        [[nodiscard]] RobustFit ransac_affine_fit(
            const std::vector<float>& ts,
            const std::vector<float>& ys,
            const uint32_t seed) {
            RobustFit out;
            const size_t n = ts.size();
            if (n < static_cast<size_t>(kMinAnchorSamples)) {
                return out;
            }

            const auto ls_fit = [&](const auto& accept) {
                double st = 0.0, sy = 0.0, stt = 0.0, syy = 0.0, sty = 0.0;
                size_t m = 0;
                for (size_t i = 0; i < n; ++i) {
                    if (!accept(i)) {
                        continue;
                    }
                    const double t = ts[i];
                    const double y = ys[i];
                    st += t;
                    sy += y;
                    stt += t * t;
                    syy += y * y;
                    sty += t * y;
                    ++m;
                }
                RobustFit fit;
                if (m < static_cast<size_t>(kMinAnchorSamples)) {
                    return fit;
                }
                const double inv_m = 1.0 / static_cast<double>(m);
                const double mean_t = st * inv_m;
                const double mean_y = sy * inv_m;
                const double var_t = std::max(stt * inv_m - mean_t * mean_t, 0.0);
                const double var_y = std::max(syy * inv_m - mean_y * mean_y, 0.0);
                const double cov = sty * inv_m - mean_t * mean_y;
                fit.a = cov / (var_t + kDepthLossTargetVarRidge);
                fit.b = mean_y - fit.a * mean_t;
                if (var_t > kMinVariance && var_y > kMinVariance) {
                    fit.corr = cov / std::sqrt(var_t * var_y);
                }
                fit.inliers = m;
                fit.usable = true;
                return fit;
            };

            const RobustFit initial = ls_fit([](size_t) { return true; });
            if (!initial.usable) {
                return out;
            }

            uint32_t state = seed | 1u;
            const auto next_rand = [&state]() {
                state ^= state << 13;
                state ^= state >> 17;
                state ^= state << 5;
                return state;
            };

            // Stage 1: 50%-breakdown LMedS scale seed over a bounded stride subset so extreme
            // far SfM outliers cannot inflate the RANSAC inlier tolerance via 0%-breakdown OLS.
            constexpr size_t kLmedsSubset = 512;
            const size_t lmeds_stride = std::max<size_t>(1, n / kLmedsSubset);
            const size_t lmeds_count = (n + lmeds_stride - 1) / lmeds_stride;
            std::vector<double> sub_res(lmeds_count);
            auto eval_subset_median = [&](const double a, const double b) {
                size_t k = 0;
                for (size_t i = 0; i < n; i += lmeds_stride) {
                    const double r = std::fabs(static_cast<double>(ys[i]) - (a * static_cast<double>(ts[i]) + b));
                    if (std::isfinite(r)) {
                        sub_res[k++] = r;
                    }
                }
                if (k == 0) {
                    return std::numeric_limits<double>::infinity();
                }
                std::nth_element(sub_res.begin(), sub_res.begin() + k / 2, sub_res.begin() + k);
                return sub_res[k / 2];
            };

            double seed_a = initial.a;
            double seed_b = initial.b;
            double best_med_res = eval_subset_median(seed_a, seed_b);
            for (int it = 0; it < kRansacIterations; ++it) {
                const size_t i0 = next_rand() % n;
                const size_t i1 = next_rand() % n;
                const double dt = static_cast<double>(ts[i1]) - ts[i0];
                if (std::fabs(dt) < 1.0e-12) {
                    continue;
                }
                const double a = (static_cast<double>(ys[i1]) - ys[i0]) / dt;
                const double b = ys[i0] - a * ts[i0];
                const double med_res = eval_subset_median(a, b);
                if (std::isfinite(med_res) && med_res < best_med_res) {
                    best_med_res = med_res;
                    seed_a = a;
                    seed_b = b;
                }
            }

            // Robust residual scale from the LMedS seed MAD and median(|y|) floor.
            std::vector<double> abs_res(n);
            std::vector<double> abs_y(n);
            for (size_t i = 0; i < n; ++i) {
                abs_res[i] = std::fabs(static_cast<double>(ys[i]) - (seed_a * static_cast<double>(ts[i]) + seed_b));
                abs_y[i] = std::fabs(static_cast<double>(ys[i]));
            }
            std::nth_element(abs_res.begin(), abs_res.begin() + n / 2, abs_res.end());
            std::nth_element(abs_y.begin(), abs_y.begin() + n / 2, abs_y.end());
            const double mad_sigma = 1.4826 * abs_res[n / 2];
            const double eps = std::max(3.0 * mad_sigma, 1.0e-6 + 1.0e-4 * abs_y[n / 2]);

            const size_t score_stride = std::max<size_t>(1, n / kRansacScoreSubset);
            double best_a = seed_a;
            double best_b = seed_b;
            size_t best_score = 0;
            for (size_t i = 0; i < n; i += score_stride) {
                if (std::fabs(ys[i] - (seed_a * ts[i] + seed_b)) <= eps) {
                    ++best_score;
                }
            }
            {
                size_t init_score = 0;
                for (size_t i = 0; i < n; i += score_stride) {
                    if (std::fabs(ys[i] - (initial.a * ts[i] + initial.b)) <= eps) {
                        ++init_score;
                    }
                }
                if (init_score > best_score) {
                    best_score = init_score;
                    best_a = initial.a;
                    best_b = initial.b;
                }
            }

            for (int it = 0; it < kRansacIterations; ++it) {
                const size_t i0 = next_rand() % n;
                const size_t i1 = next_rand() % n;
                const double dt = static_cast<double>(ts[i1]) - ts[i0];
                if (std::fabs(dt) < 1.0e-12) {
                    continue;
                }
                const double a = (static_cast<double>(ys[i1]) - ys[i0]) / dt;
                const double b = ys[i0] - a * ts[i0];
                size_t score = 0;
                for (size_t i = 0; i < n; i += score_stride) {
                    if (std::fabs(ys[i] - (a * ts[i] + b)) <= eps) {
                        ++score;
                    }
                }
                if (score > best_score) {
                    best_score = score;
                    best_a = a;
                    best_b = b;
                }
            }

            const double consensus_a = best_a;
            const double consensus_b = best_b;
            RobustFit refined = ls_fit([&](size_t i) {
                return std::fabs(ys[i] - (consensus_a * ts[i] + consensus_b)) <= eps;
            });
            if (!refined.usable) {
                return out;
            }
            const double refined_a = refined.a;
            const double refined_b = refined.b;
            refined = ls_fit([&](size_t i) {
                return std::fabs(ys[i] - (refined_a * ts[i] + refined_b)) <= eps;
            });
            return refined.usable ? refined : out;
        }

        __global__ void depth_loss_finalize_loss_kernel(
            const double* __restrict__ block_partials,
            const float* __restrict__ finals,
            float* __restrict__ loss_out,
            const int num_blocks,
            const float weight,
            const float lambda_grad) {

            double sums[kLossStatCount] = {};
            reduce_block_partials(block_partials, sums, num_blocks);
            if (threadIdx.x == 0) {
                const bool valid = finals[slots::kValid] > 0.5f;
                const float inv_norm = finals[slots::kInvNorm];
                loss_out[0] = valid
                                  ? weight * inv_norm * static_cast<float>(sums[0] + lambda_grad * sums[1])
                                  : 0.0f;
            }
        }
    } // namespace

    size_t depth_loss_partial_count(const size_t num_pixels) {
        const size_t num_blocks = depth_loss_block_count(num_pixels);
        return static_cast<size_t>(slots::kSlotCount) +
               2 * static_cast<size_t>(kPrimaryStatCount) * num_blocks;
    }

    std::vector<float2> collect_depth_anchor_samples(
        const float* points_xyz,
        const size_t num_points,
        const float* w2c,
        const float fx,
        const float fy,
        const float cx,
        const float cy,
        const float* prior,
        const int width,
        const int height,
        const float near_plane,
        const float aabb_lo[3],
        const float aabb_hi[3],
        cudaStream_t stream,
        const DepthCameraProjection& projection) {
        stream = resolve_stream(stream);

        if (num_points == 0) {
            return {};
        }
        const size_t stride = std::max<size_t>(1, num_points / kMaxAnchorSamples);
        const size_t num_samples = (num_points + stride - 1) / stride;
        const int num_blocks = static_cast<int>(
            std::min((num_samples + kThreadsPerBlock - 1) / kThreadsPerBlock, kMaxBlocks));
        const int pair_capacity = static_cast<int>(kMaxAnchorSamples);

        float2* pairs_dev = nullptr;
        int* count_dev = nullptr;
        if (cudaMallocAsync(&pairs_dev, sizeof(float2) * kMaxAnchorSamples, stream) != cudaSuccess) {
            return {};
        }
        if (cudaMallocAsync(&count_dev, sizeof(int), stream) != cudaSuccess) {
            cudaFreeAsync(pairs_dev, stream);
            return {};
        }
        cudaMemsetAsync(count_dev, 0, sizeof(int), stream);

        const auto anchor_ticket =
            ::geosun::splat::core::cuda_record_range(stream, "training.depth.anchor_collect_pipeline");
        depth_anchor_collect_kernel<<<num_blocks, kThreadsPerBlock, 0, stream>>>(
            points_xyz, num_samples, stride, w2c, fx, fy, cx, cy,
            prior, width, height, near_plane,
            make_float3(aabb_lo[0], aabb_lo[1], aabb_lo[2]),
            make_float3(aabb_hi[0], aabb_hi[1], aabb_hi[2]),
            pairs_dev, count_dev, pair_capacity, projection);
        if (const cudaError_t err = cudaGetLastError(); err != cudaSuccess) {
            LOG_ERROR("depth_anchor_collect_kernel launch failed: %s", cudaGetErrorString(err));
            cudaFreeAsync(pairs_dev, stream);
            cudaFreeAsync(count_dev, stream);
            return {};
        }

        int pair_count = 0;
        cudaMemcpyAsync(&pair_count, count_dev, sizeof(int), cudaMemcpyDeviceToHost, stream);
        try {
            LFS_CUDA_AWAIT(anchor_ticket, cudaStreamSynchronize(stream), "training.depth.anchor_count_readback");
        } catch (const std::exception& e) {
            LOG_ERROR("depth anchor count readback failed: %s", e.what());
            cudaFreeAsync(pairs_dev, stream);
            cudaFreeAsync(count_dev, stream);
            return {};
        }
        pair_count = std::min(pair_count, pair_capacity);
        if (pair_count < kMinAnchorSamples) {
            cudaFreeAsync(pairs_dev, stream);
            cudaFreeAsync(count_dev, stream);
            return {};
        }

        const auto pairs_ticket =
            ::geosun::splat::core::cuda_record_range(stream, "training.depth.anchor_pairs_pipeline");
        std::vector<float2> pairs(static_cast<size_t>(pair_count));
        cudaMemcpyAsync(pairs.data(), pairs_dev, sizeof(float2) * pair_count,
                        cudaMemcpyDeviceToHost, stream);
        try {
            LFS_CUDA_AWAIT(pairs_ticket, cudaStreamSynchronize(stream), "training.depth.anchor_pairs_readback");
        } catch (const std::exception& e) {
            LOG_ERROR("depth anchor pairs readback failed: %s", e.what());
            cudaFreeAsync(pairs_dev, stream);
            cudaFreeAsync(count_dev, stream);
            return {};
        }
        cudaFreeAsync(pairs_dev, stream);
        cudaFreeAsync(count_dev, stream);
        return pairs;
    }

    DepthAnchor fit_depth_anchor_from_samples(const std::vector<float2>& pairs) {
        DepthAnchor anchor;
        const size_t n = pairs.size();
        if (n < static_cast<size_t>(kMinAnchorSamples)) {
            return anchor;
        }
        std::vector<float> ts(n);
        std::vector<float> zs(n);
        for (size_t i = 0; i < n; ++i) {
            ts[i] = pairs[i].x;
            zs[i] = pairs[i].y;
        }

        // Robust floor from the median depth: contaminated sparse clouds have
        // extreme outliers that would wreck a mean-based floor.
        std::vector<float> z_sorted = zs;
        std::nth_element(z_sorted.begin(), z_sorted.begin() + n / 2, z_sorted.end());
        const float median_z = z_sorted[n / 2];
        const float floor_f = std::max(1.0e-8f, kDepthLossFloorFraction * median_z);

        std::vector<float> qs(n);
        for (size_t i = 0; i < n; ++i) {
            qs[i] = 1.0f / (zs[i] + floor_f);
        }

        double mean_t = 0.0;
        for (const float t : ts) {
            mean_t += t;
        }
        mean_t /= static_cast<double>(n);
        double var_t = 0.0;
        for (const float t : ts) {
            var_t += (t - mean_t) * (t - mean_t);
        }
        var_t /= static_cast<double>(n);

        if (var_t <= kDepthLossFlatPriorVar) {
            return anchor;
        }

        const uint32_t seed = 0x9e3779b9u ^ static_cast<uint32_t>(n);
        const RobustFit fit_q = ransac_affine_fit(ts, qs, seed);
        const RobustFit fit_z = ransac_affine_fit(ts, zs, seed * 2654435761u);

        const auto resolvable = [&](const RobustFit& fit) {
            return fit.usable &&
                   fit.inliers >= static_cast<size_t>(kMinAnchorInlierFraction * n) &&
                   std::fabs(fit.corr) >= kMinAnchorCorr;
        };
        const bool q_ok = resolvable(fit_q);
        const bool z_ok = resolvable(fit_z);
        if (q_ok) {
            anchor.disparity.valid = true;
            anchor.disparity.scale = static_cast<float>(fit_q.a);
            anchor.disparity.shift = static_cast<float>(fit_q.b);
            anchor.disparity.corr = static_cast<float>(fit_q.corr);
            anchor.disparity.samples = static_cast<int>(fit_q.inliers);
        }
        if (z_ok) {
            anchor.depth.valid = true;
            anchor.depth.scale = static_cast<float>(fit_z.a);
            anchor.depth.shift = static_cast<float>(fit_z.b);
            anchor.depth.corr = static_cast<float>(fit_z.corr);
            anchor.depth.samples = static_cast<int>(fit_z.inliers);
        }

        if (q_ok || z_ok) {
            const bool use_q = q_ok && (!z_ok || std::fabs(fit_q.corr) >= std::fabs(fit_z.corr));
            const DepthAnchorCandidate& fit = use_q ? anchor.disparity : anchor.depth;
            anchor.valid = true;
            anchor.model = use_q ? 0 : 1;
            anchor.scale = fit.scale;
            anchor.shift = fit.shift;
            anchor.floor = floor_f;
            anchor.corr = fit.corr;
            anchor.samples = fit.samples;
            return anchor;
        }

        return anchor;
    }

    DepthAnchor fit_depth_anchor(
        const float* points_xyz,
        const size_t num_points,
        const float* w2c,
        const float fx,
        const float fy,
        const float cx,
        const float cy,
        const float* prior,
        const int width,
        const int height,
        const float near_plane,
        const float aabb_lo[3],
        const float aabb_hi[3],
        cudaStream_t stream) {
        return fit_depth_anchor_from_samples(collect_depth_anchor_samples(
            points_xyz, num_points, w2c, fx, fy, cx, cy,
            prior, width, height, near_plane, aabb_lo, aabb_hi, stream));
    }

    namespace {
        template <bool Weighted, typename Depth>
        void launch_depth_loss_impl(
            const Depth rendered_depth_accum,
            const float* rendered_alpha_accum,
            const float* target_depth,
            float* grad_depth,
            float* grad_alpha,
            float* loss_out,
            float* partial_sums,
            const int width,
            const int height,
            const float weight,
            const float gradient_term_weight,
            const float prior_quantization_step,
            const DepthAnchor* anchor,
            const float* pixel_weight,
            const cudaStream_t stream) {
            const size_t num_pixels = static_cast<size_t>(width) * height;
            const int num_blocks = static_cast<int>(depth_loss_block_count(num_pixels));
            float* finals = partial_sums;
            double* block_partials = reinterpret_cast<double*>(partial_sums + slots::kSlotCount);
            const bool use_anchor = anchor != nullptr && anchor->valid;

            depth_loss_stats_primary_kernel<Weighted><<<num_blocks, kThreadsPerBlock, 0, stream>>>(
                rendered_depth_accum,
                rendered_alpha_accum,
                target_depth,
                pixel_weight,
                block_partials,
                num_pixels,
                num_blocks);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.depth.stats_primary");
            depth_loss_finalize_primary_kernel<<<1, kThreadsPerBlock, 0, stream>>>(
                block_partials,
                finals,
                num_blocks);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.depth.finalize_primary");
            depth_loss_stats_inverse_kernel<Weighted><<<num_blocks, kThreadsPerBlock, 0, stream>>>(
                rendered_depth_accum,
                rendered_alpha_accum,
                target_depth,
                pixel_weight,
                finals,
                block_partials,
                num_pixels,
                num_blocks,
                use_anchor ? anchor->floor : 0.0f);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.depth.stats_inverse");
            depth_loss_finalize_alignment_kernel<<<1, kThreadsPerBlock, 0, stream>>>(
                block_partials,
                finals,
                num_blocks,
                use_anchor ? anchor->model : 0,
                use_anchor ? anchor->scale : 0.0f,
                use_anchor ? anchor->shift : 0.0f,
                use_anchor ? anchor->floor : 0.0f);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.depth.finalize_alignment");
            depth_loss_grad_kernel<Weighted><<<num_blocks, kThreadsPerBlock, 0, stream>>>(
                rendered_depth_accum,
                rendered_alpha_accum,
                target_depth,
                pixel_weight,
                grad_depth,
                grad_alpha,
                finals,
                block_partials,
                width,
                height,
                weight,
                gradient_term_weight,
                fmaxf(prior_quantization_step, 0.0f),
                num_blocks);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.depth.grad");
            depth_loss_finalize_loss_kernel<<<1, kThreadsPerBlock, 0, stream>>>(
                block_partials,
                finals,
                loss_out,
                num_blocks,
                weight,
                gradient_term_weight);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.depth.finalize_loss");
        }
        constexpr float kMetricMinTargetCode = 0.018f;
        constexpr float kMetricMinTargetDepth = 0.05f;
        constexpr float kMetricEdgeRelJump = 0.035f;
        constexpr float kMetricDeadbandAbsM = 0.008f;
        constexpr float kMetricDeadbandRel = 0.005f;
        constexpr float kMetricGmScale = 0.07f;
        constexpr float kMetricGradGmScale = 0.04f;
        constexpr double kMetricMinSumAlphaWeight = 64.0;
        constexpr float kMetricMedianMinAlpha = 0.5f;
        constexpr float kFreeSpaceAbsMarginM = 0.20f;
        constexpr float kFreeSpaceRelMargin = 0.10f;
        constexpr float kFreeSpaceMinLimitM = 0.15f;

        __device__ __forceinline__ float deadband_gm_val(
            const float r,
            const float deadband,
            const float c) {
            const float er = fabsf(r) - deadband;
            if (er <= 0.0f) {
                return 0.0f;
            }
            const float u = er / c;
            const float u2 = u * u;
            return c * u2 / (1.0f + u2);
        }

        __device__ __forceinline__ float deadband_gm_grad(
            const float r,
            const float deadband,
            const float c) {
            const float er = fabsf(r) - deadband;
            if (er <= 0.0f) {
                return 0.0f;
            }
            const float s = r > 0.0f ? 1.0f : -1.0f;
            const float u = er / c;
            const float denom = 1.0f + u * u;
            return s * (2.0f * u) / (denom * denom);
        }

        struct MetricSample {
            bool ok;
            bool interior;
            float alpha;
            float aw;
            float e;
            float d_gt;
        };

        template <bool Weighted, bool NeedInterior = true, typename Depth>
        __device__ __forceinline__ MetricSample load_metric_sample(
            const int x,
            const int y,
            const int width,
            const int height,
            const Depth rendered_depth_accum,
            const float* __restrict__ rendered_alpha_accum,
            const float* __restrict__ target_depth,
            const float* __restrict__ pixel_weight,
            const float a,
            const float b) {
            MetricSample s{};
            const size_t idx = static_cast<size_t>(y) * width + x;
            const float t = target_depth[idx];
            const float d_raw = rendered_depth_accum[idx];
            const float alpha = rendered_alpha_accum[idx];
            if (!(t >= kMetricMinTargetCode) || !isfinite(t) ||
                !(alpha > kDepthLossMinAlpha) || !(d_raw > 0.0f) ||
                !isfinite(d_raw) || !isfinite(alpha)) {
                return s;
            }
            const float d_gt = a * t + b;
            if (!(d_gt >= kMetricMinTargetDepth) || !isfinite(d_gt)) {
                return s;
            }
            const float w = load_pixel_weight<Weighted>(pixel_weight, idx);
            if (!(w > 0.0f)) {
                return s;
            }
            s.ok = true;
            s.alpha = alpha;
            s.aw = alpha * w;
            s.e = fmaxf(d_raw / alpha, 1.0e-4f);
            s.d_gt = d_gt;
            if constexpr (NeedInterior) {
                if (x > 0 && x + 1 < width && y > 0 && y + 1 < height) {
                    const size_t n_idx[4] = {idx - 1, idx + 1, idx - width, idx + width};
                    bool smooth = true;
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const float tn = target_depth[n_idx[k]];
                        if (!(tn >= kMetricMinTargetCode) || !isfinite(tn)) {
                            smooth = false;
                            break;
                        }
                        const float dn = a * tn + b;
                        if (!(dn >= kMetricMinTargetDepth) || !isfinite(dn) ||
                            fabsf(dn - d_gt) > kMetricEdgeRelJump * fminf(dn, d_gt)) {
                            smooth = false;
                            break;
                        }
                    }
                    s.interior = smooth;
                }
            }
            return s;
        }

        template <bool Weighted, typename Depth>
        __global__ void metric_depth_stats_kernel(
            const Depth rendered_depth_accum,
            const float* __restrict__ rendered_alpha_accum,
            const float* __restrict__ target_depth,
            const float* __restrict__ pixel_weight,
            double* __restrict__ block_partials,
            const size_t num_pixels,
            const int num_blocks,
            const float a,
            const float b) {
            double sums[1] = {};
            for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
                 idx < num_pixels;
                 idx += static_cast<size_t>(blockDim.x) * gridDim.x) {
                const float t = target_depth[idx];
                const float d_raw = rendered_depth_accum[idx];
                const float alpha = rendered_alpha_accum[idx];
                if (!(t >= kMetricMinTargetCode) || !isfinite(t) ||
                    !(alpha > kDepthLossMinAlpha) || !(d_raw > 0.0f) ||
                    !isfinite(d_raw) || !isfinite(alpha)) {
                    continue;
                }
                const float d_gt = a * t + b;
                if (!(d_gt >= kMetricMinTargetDepth) || !isfinite(d_gt)) {
                    continue;
                }
                const float w = load_pixel_weight<Weighted>(pixel_weight, idx);
                if (w > 0.0f) {
                    sums[0] += static_cast<double>(alpha) * w;
                }
            }
            reduce_and_store(sums, block_partials, num_blocks);
        }

        __global__ void metric_depth_finalize_stats_kernel(
            const double* __restrict__ block_partials,
            float* __restrict__ finals,
            const int num_blocks,
            const bool anchor_valid,
            const float a,
            const float b) {
            double sums[1] = {};
            reduce_block_partials(block_partials, sums, num_blocks);
            if (threadIdx.x != 0) {
                return;
            }
            const double sum_aw = sums[0];
            const bool valid =
                anchor_valid && (a > 0.0f) && isfinite(a) && isfinite(b) &&
                sum_aw >= kMetricMinSumAlphaWeight;
            finals[slots::kValid] = valid ? 1.0f : 0.0f;
            finals[slots::kScale] = a;
            finals[slots::kShift] = b;
            finals[slots::kSumAlpha] = static_cast<float>(sum_aw);
            finals[slots::kInvNorm] = valid ? static_cast<float>(1.0 / sum_aw) : 0.0f;
        }

        template <bool Weighted, typename Depth>
        __global__ void metric_depth_grad_kernel(
            const Depth rendered_depth_accum,
            const float* __restrict__ rendered_alpha_accum,
            const float* __restrict__ median_depth,
            const float* __restrict__ target_depth,
            const float* __restrict__ pixel_weight,
            float* __restrict__ grad_depth,
            float* __restrict__ grad_alpha,
            float* __restrict__ grad_median_depth,
            const float* __restrict__ finals,
            double* __restrict__ block_partials,
            const int width,
            const int height,
            const float weight_expected,
            const float weight_median,
            const float weight_grad,
            const float quantization_step,
            const int num_blocks) {
            const bool valid = finals[slots::kValid] > 0.5f;
            const float a = finals[slots::kScale];
            const float b = finals[slots::kShift];
            const float inv_norm = finals[slots::kInvNorm];
            const float half_q_step = 0.5f * quantization_step * fabsf(a);
            const size_t num_pixels = static_cast<size_t>(width) * height;

            double sums[3] = {};
            for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
                 idx < num_pixels;
                 idx += static_cast<size_t>(blockDim.x) * gridDim.x) {
                if (!valid) {
                    grad_depth[idx] = 0.0f;
                    if (grad_alpha) {
                        grad_alpha[idx] = 0.0f;
                    }
                    if (grad_median_depth) {
                        grad_median_depth[idx] = 0.0f;
                    }
                    continue;
                }
                const int x = static_cast<int>(idx % width);
                const int y = static_cast<int>(idx / width);
                const MetricSample c = load_metric_sample<Weighted>(
                    x, y, width, height, rendered_depth_accum, rendered_alpha_accum,
                    target_depth, pixel_weight, a, b);

                float g_e = 0.0f;
                float g_med = 0.0f;
                if (c.ok) {
                    const float deadband = fmaxf(kMetricDeadbandAbsM / c.d_gt, kMetricDeadbandRel);
                    const float log_ec = logf(c.e);
                    const float log_dc = logf(c.d_gt);
                    if (c.interior && weight_expected > 0.0f) {
                        const float r = log_ec - log_dc;
                        const float val = deadband_gm_val(r, deadband, kMetricGmScale);
                        if (val > 0.0f) {
                            sums[0] += static_cast<double>(c.aw) * val;
                            g_e += weight_expected * inv_norm * c.aw *
                                   deadband_gm_grad(r, deadband, kMetricGmScale) / c.e;
                        }
                    }

                    if (weight_grad > 0.0f) {
                        float g_log_e = 0.0f;
                        auto accum_pair = [&](const int nx, const int ny, const bool forward_pair) {
                            const MetricSample n = load_metric_sample<Weighted, false>(
                                nx, ny, width, height, rendered_depth_accum, rendered_alpha_accum,
                                target_depth, pixel_weight, a, b);
                            if (!n.ok || fabsf(n.d_gt - c.d_gt) > kMetricEdgeRelJump * fminf(n.d_gt, c.d_gt)) {
                                return;
                            }
                            const float w2 = fminf(c.aw, n.aw);
                            const float q_band = fmaxf(half_q_step * (1.0f / c.d_gt + 1.0f / n.d_gt), 1.0e-5f);
                            const float diff = forward_pair
                                                   ? ((logf(n.e) - log_ec) - (logf(n.d_gt) - log_dc))
                                                   : ((log_ec - logf(n.e)) - (log_dc - logf(n.d_gt)));
                            const float val = deadband_gm_val(diff, q_band, kMetricGradGmScale);
                            if (val > 0.0f) {
                                if (forward_pair) {
                                    sums[1] += static_cast<double>(w2) * val;
                                    g_log_e -= w2 * deadband_gm_grad(diff, q_band, kMetricGradGmScale);
                                } else {
                                    g_log_e += w2 * deadband_gm_grad(diff, q_band, kMetricGradGmScale);
                                }
                            }
                        };
                        if (x + 1 < width)
                            accum_pair(x + 1, y, true);
                        if (y + 1 < height)
                            accum_pair(x, y + 1, true);
                        if (x > 0)
                            accum_pair(x - 1, y, false);
                        if (y > 0)
                            accum_pair(x, y - 1, false);
                        if (g_log_e != 0.0f) {
                            g_e += weight_grad * inv_norm * g_log_e / c.e;
                        }
                    }

                    if (median_depth && grad_median_depth && weight_median > 0.0f &&
                        c.interior && c.alpha > kMetricMedianMinAlpha) {
                        const float d_med = [&]() {
                            if constexpr (std::is_same_v<Depth, RayDistanceDepth>)
                                return rendered_depth_accum.scale_for_ray(median_depth[idx], idx);
                            else
                                return median_depth[idx];
                        }();
                        if (d_med > 1.0e-4f && isfinite(d_med)) {
                            const float r_m = logf(d_med) - log_dc;
                            const float val_m = deadband_gm_val(r_m, deadband, kMetricGmScale);
                            if (val_m > 0.0f) {
                                sums[2] += static_cast<double>(c.aw) * val_m;
                                float gm = weight_median * inv_norm * c.aw *
                                           deadband_gm_grad(r_m, deadband, kMetricGmScale) / d_med;
                                if constexpr (std::is_same_v<Depth, RayDistanceDepth>)
                                    gm = rendered_depth_accum.scale_for_ray(gm, idx);
                                g_med = gm;
                            }
                        }
                    }
                }

                if (c.ok && g_e != 0.0f) {
                    float dz = g_e / c.alpha;
                    if constexpr (std::is_same_v<Depth, RayDistanceDepth>)
                        dz = rendered_depth_accum.scale_for_ray(dz, idx);
                    grad_depth[idx] = dz;
                    if (grad_alpha) {
                        grad_alpha[idx] = -g_e * c.e / c.alpha;
                    }
                } else {
                    grad_depth[idx] = 0.0f;
                    if (grad_alpha) {
                        grad_alpha[idx] = 0.0f;
                    }
                }
                if (grad_median_depth) {
                    grad_median_depth[idx] = g_med;
                }
            }
            reduce_and_store(sums, block_partials, num_blocks);
        }

        __global__ void metric_depth_finalize_loss_kernel(
            const double* __restrict__ block_partials,
            const float* __restrict__ finals,
            float* __restrict__ loss_out,
            const int num_blocks,
            const float weight_expected,
            const float weight_median,
            const float weight_grad) {
            double sums[3] = {};
            reduce_block_partials(block_partials, sums, num_blocks);
            if (threadIdx.x == 0) {
                const bool valid = finals[slots::kValid] > 0.5f;
                const float inv_norm = finals[slots::kInvNorm];
                loss_out[0] = valid
                                  ? inv_norm * static_cast<float>(
                                                   weight_expected * sums[0] +
                                                   weight_grad * sums[1] +
                                                   weight_median * sums[2])
                                  : 0.0f;
            }
        }

        __device__ __forceinline__ bool pixel_is_exterior_keep_band(
            const ExteriorFreeSpaceConfig& ext,
            const size_t idx) {
            if (ext.mask_u8 != nullptr) {
                const uint8_t mv = ext.mask_u8[idx];
                return mv > kMaskKeepByteMin && mv <= kMaskInBoxKeepByteMin;
            }
            if (ext.mask_f32 != nullptr) {
                const float mv = ext.mask_f32[idx];
                return mv > kMaskKeepMin && mv <= kMaskInBoxKeepMin;
            }
            return false;
        }

        __device__ __forceinline__ bool pixel_has_thin_structure(
            const ExteriorFreeSpaceConfig& ext,
            const size_t idx) {
            if (ext.thin_struct_u8 != nullptr) {
                return ext.thin_struct_u8[idx] > 4u;
            }
            if (ext.thin_struct_f32 != nullptr) {
                return ext.thin_struct_f32[idx] > 0.06f;
            }
            return false;
        }

        __device__ __forceinline__ float ray_aabb_positive_exit(
            const float3 origin,
            const float3 direction,
            const float3 bounds_min,
            const float3 bounds_max) {
            constexpr float kEps = 1.0e-8f;
            float t_enter = -1.0e30f;
            float t_exit = 1.0e30f;
            const float o[3] = {origin.x, origin.y, origin.z};
            const float d[3] = {direction.x, direction.y, direction.z};
            const float lo[3] = {bounds_min.x, bounds_min.y, bounds_min.z};
            const float hi[3] = {bounds_max.x, bounds_max.y, bounds_max.z};
#pragma unroll
            for (int axis = 0; axis < 3; ++axis) {
                if (fabsf(d[axis]) < kEps) {
                    if (o[axis] < lo[axis] || o[axis] > hi[axis])
                        return 0.0f;
                    continue;
                }
                const float inv_d = 1.0f / d[axis];
                float t0 = (lo[axis] - o[axis]) * inv_d;
                float t1 = (hi[axis] - o[axis]) * inv_d;
                if (t0 > t1) {
                    const float tmp = t0;
                    t0 = t1;
                    t1 = tmp;
                }
                t_enter = fmaxf(t_enter, t0);
                t_exit = fminf(t_exit, t1);
                if (t_exit < t_enter)
                    return 0.0f;
            }
            // Only emit [0, t_exit - margin] free-space clearing when the camera itself lies inside
            // or on the CropBox (t_enter <= 0); an outside-CropBox camera (t_enter > 0) would
            // otherwise clear legitimate exterior space [0, t_enter] in front of the box.
            return (t_enter <= 0.0f && t_exit > 0.0f && isfinite(t_exit)) ? t_exit : 0.0f;
        }

        template <bool Weighted, bool HasRayGrid, bool HasExterior>
        __global__ void build_free_space_map_kernel(
            const float* __restrict__ target_depth,
            const float* __restrict__ pixel_weight,
            float* __restrict__ free_space_limit_out,
            float* __restrict__ free_space_weight_out,
            const int width,
            const int height,
            const float a,
            const float b,
            const float base_weight,
            const DepthRayGrid ray_grid,
            const ExteriorFreeSpaceConfig ext_cfg) {
            __shared__ float s_cam_to_box[12]; // 3x3 linear (unit-world-ray -> box-dir) + origin_in_box[3]
            if constexpr (HasExterior) {
                if (threadIdx.x == 0) {
                    const float* r = ext_cfg.world_to_cropbox_rows;
                    const float* w2c = ext_cfg.world_to_camera;
                    const float wx = ext_cfg.camera_position[0];
                    const float wy = ext_cfg.camera_position[1];
                    const float wz = ext_cfg.camera_position[2];
                    s_cam_to_box[9]  = r[0] * wx + r[1] * wy + r[2] * wz + r[3];
                    s_cam_to_box[10] = r[4] * wx + r[5] * wy + r[6] * wz + r[7];
                    s_cam_to_box[11] = r[8] * wx + r[9] * wy + r[10] * wz + r[11];
                    // Camera-to-world rotation columns are rows 0..2 of orthonormal w2c.
                    for (int col = 0; col < 3; ++col) {
                        const float cx_w = w2c[col * 4 + 0];
                        const float cy_w = w2c[col * 4 + 1];
                        const float cz_w = w2c[col * 4 + 2];
                        s_cam_to_box[0 * 3 + col] = r[0] * cx_w + r[1] * cy_w + r[2] * cz_w;
                        s_cam_to_box[1 * 3 + col] = r[4] * cx_w + r[5] * cy_w + r[6] * cz_w;
                        s_cam_to_box[2 * 3 + col] = r[8] * cx_w + r[9] * cy_w + r[10] * cz_w;
                    }
                }
                __syncthreads();
            }
            const size_t num_pixels = static_cast<size_t>(width) * height;
            const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (idx >= num_pixels) {
                return;
            }
            float limit_out = 0.0f;
            float weight_out = 0.0f;
            const int x = static_cast<int>(idx % width);
            const int y = static_cast<int>(idx / width);
            const float w = load_pixel_weight<Weighted>(pixel_weight, idx);
            const bool interior_px = (x >= 1 && x + 1 < width && y >= 1 && y + 1 < height);
            const float tc = target_depth != nullptr ? target_depth[idx] : 0.0f;
            if (w > 0.0f && a > 0.0f && base_weight > 0.0f && interior_px) {
                const float dc = a * tc + b;
                if (tc >= kMetricMinTargetCode && isfinite(tc) &&
                    dc >= kMetricMinTargetDepth && isfinite(dc)) {
                    float d_min = dc;
                    int valid_cnt = 0;
                    for (int dy = -1; dy <= 1; ++dy) {
                        const int ny = y + dy;
                        for (int dx = -1; dx <= 1; ++dx) {
                            const size_t nidx = static_cast<size_t>(ny) * width + (x + dx);
                            if constexpr (Weighted) {
                                if (!(load_pixel_weight<true>(pixel_weight, nidx) > 0.0f)) {
                                    continue;
                                }
                            }
                            const float tn = target_depth[nidx];
                            if (!(tn >= kMetricMinTargetCode) || !isfinite(tn)) {
                                continue;
                            }
                            const float dn = a * tn + b;
                            if (!(dn >= kMetricMinTargetDepth) || !isfinite(dn)) {
                                continue;
                            }
                            ++valid_cnt;
                            d_min = fminf(d_min, dn);
                        }
                    }
                    if (valid_cnt == 9) {
                        float d_free =
                            d_min - fmaxf(kFreeSpaceAbsMarginM, kFreeSpaceRelMargin * d_min);
                        if constexpr (HasRayGrid) {
                            const float ray_len = ray_grid.ray_length(x, y);
                            if (ray_len > 0.0f) {
                                d_free /= ray_len;
                            }
                        }
                        if (d_free > kFreeSpaceMinLimitM && isfinite(d_free)) {
                            limit_out = d_free;
                            weight_out = base_weight * w;
                        }
                    }
                }
            }
            if constexpr (HasExterior) {
                if (limit_out == 0.0f && base_weight > 0.0f && interior_px &&
                    !(tc >= kMetricMinTargetCode) && !pixel_has_thin_structure(ext_cfg, idx)) {
                    bool all_ext_3x3 = true;
                    for (int dy = -1; dy <= 1 && all_ext_3x3; ++dy) {
                        const int ny = y + dy;
                        for (int dx = -1; dx <= 1; ++dx) {
                            const size_t nidx = static_cast<size_t>(ny) * width + (x + dx);
                            if (!pixel_is_exterior_keep_band(ext_cfg, nidx)) {
                                all_ext_3x3 = false;
                                break;
                            }
                        }
                    }
                    if (all_ext_3x3) {
                        float3 cam_dir;
                        if (ext_cfg.camera_rays != nullptr) {
                            cam_dir = make_float3(
                                ext_cfg.camera_rays[3 * idx + 0],
                                ext_cfg.camera_rays[3 * idx + 1],
                                ext_cfg.camera_rays[3 * idx + 2]);
                        } else {
                            cam_dir = make_float3(
                                (static_cast<float>(x) + 0.5f - ext_cfg.cx) / ext_cfg.fx,
                                (static_cast<float>(y) + 0.5f - ext_cfg.cy) / ext_cfg.fy,
                                1.0f);
                        }
                        const float norm2 = cam_dir.x * cam_dir.x + cam_dir.y * cam_dir.y + cam_dir.z * cam_dir.z;
                        if (isfinite(norm2) && norm2 > 1.0e-12f) {
                            const float inv_len = rsqrtf(norm2);
                            const float3 origin_in_box = make_float3(
                                s_cam_to_box[9], s_cam_to_box[10], s_cam_to_box[11]);
                            const float3 dir_in_box = make_float3(
                                s_cam_to_box[0] * cam_dir.x + s_cam_to_box[1] * cam_dir.y + s_cam_to_box[2] * cam_dir.z,
                                s_cam_to_box[3] * cam_dir.x + s_cam_to_box[4] * cam_dir.y + s_cam_to_box[5] * cam_dir.z,
                                s_cam_to_box[6] * cam_dir.x + s_cam_to_box[7] * cam_dir.y + s_cam_to_box[8] * cam_dir.z);
                            const float t_exit = ray_aabb_positive_exit(
                                origin_in_box, dir_in_box,
                                make_float3(ext_cfg.crop_min[0], ext_cfg.crop_min[1], ext_cfg.crop_min[2]),
                                make_float3(ext_cfg.crop_max[0], ext_cfg.crop_max[1], ext_cfg.crop_max[2]));
                            if (t_exit > 0.0f) {
                                // Parameter t of p(t) = origin + t * cam_dir is already in exact rasterizer
                                // depths[gid] units (Euclidean meters when camera_rays are unit vectors,
                                // camera-Z when cam_dir = ((x-cx)/fx, (y-cy)/fy, 1)); scale the 1 m physical
                                // margin by 1 / ||cam_dir|| = inv_len.
                                const float d_free = t_exit - fmaxf(1.0f * inv_len, 0.05f * t_exit);
                                const float min_t = kFreeSpaceMinLimitM * inv_len;
                                if (d_free > min_t && isfinite(d_free)) {
                                    limit_out = d_free;
                                    // Full 1x uniform free-space weight independent of zeroed 176 photometric weight.
                                    weight_out = base_weight;
                                }
                            }
                        }
                    }
                }
            }
            if (free_space_limit_out != nullptr) {
                free_space_limit_out[idx] = limit_out;
            }
            if (free_space_weight_out != nullptr) {
                free_space_weight_out[idx] = weight_out;
            }
        }

        template <bool Weighted, bool HasRayGrid>
        __global__ void build_solid_surface_guard_map_kernel(
            const float* __restrict__ target_depth,
            const float* __restrict__ rendered_depth_accum,
            const float* __restrict__ rendered_alpha_accum,
            const float* __restrict__ median_depth,
            const float* __restrict__ pixel_weight,
            const uint8_t* __restrict__ mask_u8,
            const float* __restrict__ mask_f32,
            const bool mask_segment_and_ignore,
            const bool mask_ignore,
            float* __restrict__ solid_surface_depth_out,
            float* __restrict__ solid_surface_weight_out,
            const int width,
            const int height,
            const float a,
            const float b,
            const float base_weight,
            const DepthRayGrid ray_grid) {
            const size_t num_pixels = static_cast<size_t>(width) * height;
            const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (idx >= num_pixels) {
                return;
            }
            float depth_out = 0.0f;
            float weight_out = 0.0f;
            const float w = load_pixel_weight<Weighted>(pixel_weight, idx);
            if (w > 0.0f && a > 0.0f && base_weight > 0.0f && target_depth != nullptr) {
                bool mask_ok = true;
                if (mask_segment_and_ignore) {
                    if (mask_u8 != nullptr) {
                        mask_ok = (mask_u8[idx] > kMaskSolidByteMin);
                    } else if (mask_f32 != nullptr) {
                        mask_ok = (mask_f32[idx] > kMaskSolidMin);
                    } else {
                        mask_ok = false;
                    }
                } else if (mask_ignore) {
                    if (mask_u8 != nullptr) {
                        mask_ok = (mask_u8[idx] > 0u);
                    } else if (mask_f32 != nullptr) {
                        mask_ok = (mask_f32[idx] > 0.5f);
                    }
                }
                if (mask_ok) {
                    const float tc = target_depth[idx];
                    const float dc = a * tc + b;
                    if (tc >= kMetricMinTargetCode && isfinite(tc) &&
                        dc >= kMetricMinTargetDepth && isfinite(dc)) {
                        const int x = static_cast<int>(idx % width);
                        const int y = static_cast<int>(idx / width);
                        const float nb_tol = fmaxf(0.20f, 0.12f * dc);
                        int consistent_neighbors = 0;
                        for (int dy = -1; dy <= 1; ++dy) {
                            const int ny = y + dy;
                            if (ny < 0 || ny >= height)
                                continue;
                            for (int dx = -1; dx <= 1; ++dx) {
                                if (dx == 0 && dy == 0)
                                    continue;
                                const int nx = x + dx;
                                if (nx < 0 || nx >= width)
                                    continue;
                                const size_t nidx = static_cast<size_t>(ny) * width + nx;
                                const float tn = target_depth[nidx];
                                if (!(tn >= kMetricMinTargetCode) || !isfinite(tn))
                                    continue;
                                const float dn = a * tn + b;
                                if (dn >= kMetricMinTargetDepth && isfinite(dn) &&
                                    fabsf(dn - dc) <= nb_tol) {
                                    ++consistent_neighbors;
                                }
                            }
                        }
                        if (consistent_neighbors >= 2) {
                            float d_surf = dc;
                            if constexpr (HasRayGrid) {
                                const float ray_len = ray_grid.ray_length(x, y);
                                if (ray_len > 0.0f) {
                                    d_surf /= ray_len;
                                }
                            }
                            if (d_surf >= kMetricMinTargetDepth && isfinite(d_surf)) {
                                const float alpha_raw = rendered_alpha_accum[idx];
                                const float alpha = isfinite(alpha_raw) ? fminf(fmaxf(alpha_raw, 0.0f), 1.0f) : 0.0f;
                                const float s1_raw = rendered_depth_accum[idx];
                                const float d_exp = (alpha > 0.05f && isfinite(s1_raw) && s1_raw > 0.0f)
                                                        ? (s1_raw / alpha)
                                                        : 0.0f;
                                const float d_med_raw = median_depth != nullptr ? median_depth[idx] : 0.0f;
                                const float d_med = (isfinite(d_med_raw) && d_med_raw > 0.0f) ? d_med_raw : 0.0f;
                                const float pen_tol = fmaxf(0.18f, 0.10f * d_surf);
                                const float pen_scale = fmaxf(0.30f, 0.25f * d_surf);
                                const float exp_pen =
                                    (d_exp > d_surf + pen_tol)
                                        ? fminf(1.0f, (d_exp - (d_surf + pen_tol)) / pen_scale)
                                        : 0.0f;
                                const float med_pen =
                                    (d_med > d_surf + pen_tol)
                                        ? fminf(1.0f, (d_med - (d_surf + pen_tol)) / pen_scale)
                                        : 0.0f;
                                // Only rescue severe sky-backed transparency holes (alpha < 0.65),
                                // never healthy 0.65..0.90 surfaces whose depth already matches LAS.
                                const float alpha_pen =
                                    (alpha < 0.65f) ? fminf(1.0f, (0.65f - alpha) / 0.45f) : 0.0f;
                                const float severity = fmaxf(fmaxf(exp_pen, med_pen), alpha_pen);
                                if (severity > 0.0f) {
                                    depth_out = d_surf;
                                    weight_out = base_weight * w * severity;
                                }
                            }
                        }
                    }
                }
            }
            if (solid_surface_depth_out != nullptr) {
                solid_surface_depth_out[idx] = depth_out;
            }
            if (solid_surface_weight_out != nullptr) {
                solid_surface_weight_out[idx] = weight_out;
            }
        }
    } // namespace

    void launch_depth_loss(
        const float* rendered_depth_accum,
        const float* rendered_alpha_accum,
        const float* target_depth,
        float* grad_depth,
        float* grad_alpha,
        float* loss_out,
        float* partial_sums,
        const int width,
        const int height,
        const float weight,
        const float gradient_term_weight,
        const float prior_quantization_step,
        const DepthAnchor* anchor,
        cudaStream_t stream,
        const float* pixel_weight,
        const DepthRayGrid* ray_grid) {
        stream = resolve_stream(stream);
        const auto launch = [&](const auto depth) {
            if (pixel_weight) {
                launch_depth_loss_impl<true>(
                    depth, rendered_alpha_accum, target_depth, grad_depth, grad_alpha, loss_out,
                    partial_sums, width, height, weight, gradient_term_weight, prior_quantization_step,
                    anchor, pixel_weight, stream);
            } else {
                launch_depth_loss_impl<false>(
                    depth, rendered_alpha_accum, target_depth, grad_depth, grad_alpha, loss_out,
                    partial_sums, width, height, weight, gradient_term_weight, prior_quantization_step,
                    anchor, nullptr, stream);
            }
        };
        if (ray_grid)
            launch(RayDistanceDepth{rendered_depth_accum, *ray_grid, width});
        else
            launch(rendered_depth_accum);
    }

    namespace {
        template <bool Weighted, typename Depth>
        void launch_metric_depth_loss_impl(
            const Depth rendered_depth_accum,
            const float* rendered_alpha_accum,
            const float* median_depth,
            const float* target_depth,
            float* grad_depth,
            float* grad_alpha,
            float* grad_median_depth,
            float* loss_out,
            float* partial_sums,
            const int width,
            const int height,
            const float weight_expected,
            const float weight_median,
            const float weight_grad,
            const float prior_quantization_step,
            const DepthAnchor* anchor,
            const float* pixel_weight,
            const cudaStream_t stream) {
            const size_t num_pixels = static_cast<size_t>(width) * height;
            if (num_pixels == 0) {
                return;
            }
            const int num_blocks = static_cast<int>(depth_loss_block_count(num_pixels));
            float* finals = partial_sums;
            double* block_partials = reinterpret_cast<double*>(partial_sums + slots::kSlotCount);
            const bool anchor_valid = anchor != nullptr && anchor->valid && anchor->model == 1;
            const float a = anchor_valid ? anchor->scale : 0.0f;
            const float b = anchor_valid ? anchor->shift : 0.0f;

            metric_depth_stats_kernel<Weighted><<<num_blocks, kThreadsPerBlock, 0, stream>>>(
                rendered_depth_accum,
                rendered_alpha_accum,
                target_depth,
                pixel_weight,
                block_partials,
                num_pixels,
                num_blocks,
                a,
                b);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.metric_depth.stats");
            metric_depth_finalize_stats_kernel<<<1, kThreadsPerBlock, 0, stream>>>(
                block_partials,
                finals,
                num_blocks,
                anchor_valid,
                a,
                b);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.metric_depth.finalize_stats");
            metric_depth_grad_kernel<Weighted><<<num_blocks, kThreadsPerBlock, 0, stream>>>(
                rendered_depth_accum,
                rendered_alpha_accum,
                median_depth,
                target_depth,
                pixel_weight,
                grad_depth,
                grad_alpha,
                grad_median_depth,
                finals,
                block_partials,
                width,
                height,
                weight_expected,
                weight_median,
                weight_grad,
                fmaxf(prior_quantization_step, 0.0f),
                num_blocks);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.metric_depth.grad");
            metric_depth_finalize_loss_kernel<<<1, kThreadsPerBlock, 0, stream>>>(
                block_partials,
                finals,
                loss_out,
                num_blocks,
                weight_expected,
                weight_median,
                weight_grad);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.metric_depth.finalize_loss");
        }
    } // namespace

    void launch_metric_depth_loss(
        const float* rendered_depth_accum,
        const float* rendered_alpha_accum,
        const float* median_depth,
        const float* target_depth,
        float* grad_depth,
        float* grad_alpha,
        float* grad_median_depth,
        float* loss_out,
        float* partial_sums,
        const int width,
        const int height,
        const float weight_expected,
        const float weight_median,
        const float weight_grad,
        const float prior_quantization_step,
        const DepthAnchor* anchor,
        cudaStream_t stream,
        const float* pixel_weight,
        const DepthRayGrid* ray_grid) {
        stream = resolve_stream(stream);
        const auto launch = [&](const auto depth) {
            if (pixel_weight) {
                launch_metric_depth_loss_impl<true>(
                    depth, rendered_alpha_accum, median_depth, target_depth,
                    grad_depth, grad_alpha, grad_median_depth, loss_out, partial_sums,
                    width, height, weight_expected, weight_median, weight_grad,
                    prior_quantization_step, anchor, pixel_weight, stream);
            } else {
                launch_metric_depth_loss_impl<false>(
                    depth, rendered_alpha_accum, median_depth, target_depth,
                    grad_depth, grad_alpha, grad_median_depth, loss_out, partial_sums,
                    width, height, weight_expected, weight_median, weight_grad,
                    prior_quantization_step, anchor, nullptr, stream);
            }
        };
        if (ray_grid)
            launch(RayDistanceDepth{rendered_depth_accum, *ray_grid, width});
        else
            launch(rendered_depth_accum);
    }

    void launch_build_free_space_map(
        const float* target_depth,
        const int width,
        const int height,
        const float anchor_scale,
        const float anchor_shift,
        const float weight,
        float* free_space_limit_out,
        float* free_space_weight_out,
        cudaStream_t stream,
        const float* pixel_weight,
        const DepthRayGrid* ray_grid,
        const ExteriorFreeSpaceConfig* exterior_cfg) {
        stream = resolve_stream(stream);
        const size_t num_pixels = static_cast<size_t>(width) * height;
        if (num_pixels == 0) {
            return;
        }
        const int blocks = static_cast<int>((num_pixels + kThreadsPerBlock - 1) / kThreadsPerBlock);
        const float base_weight = weight / static_cast<float>(num_pixels);
        const DepthRayGrid grid = ray_grid ? *ray_grid : DepthRayGrid{};
        const bool has_ext =
            exterior_cfg != nullptr &&
            exterior_cfg->world_to_camera != nullptr &&
            exterior_cfg->camera_position != nullptr &&
            (exterior_cfg->mask_u8 != nullptr || exterior_cfg->mask_f32 != nullptr) &&
            (exterior_cfg->camera_rays != nullptr || (exterior_cfg->fx > 0.0f && exterior_cfg->fy > 0.0f));
        const ExteriorFreeSpaceConfig ext = has_ext ? *exterior_cfg : ExteriorFreeSpaceConfig{};
        auto launch = [&]<bool kW, bool kR>() {
            if (has_ext) {
                build_free_space_map_kernel<kW, kR, true><<<blocks, kThreadsPerBlock, 0, stream>>>(
                    target_depth, kW ? pixel_weight : nullptr, free_space_limit_out, free_space_weight_out,
                    width, height, anchor_scale, anchor_shift, base_weight, grid, ext);
            } else {
                build_free_space_map_kernel<kW, kR, false><<<blocks, kThreadsPerBlock, 0, stream>>>(
                    target_depth, kW ? pixel_weight : nullptr, free_space_limit_out, free_space_weight_out,
                    width, height, anchor_scale, anchor_shift, base_weight, grid, ext);
            }
        };
        if (pixel_weight) {
            if (ray_grid) {
                launch.template operator()<true, true>();
            } else {
                launch.template operator()<true, false>();
            }
        } else {
            if (ray_grid) {
                launch.template operator()<false, true>();
            } else {
                launch.template operator()<false, false>();
            }
        }
        LFS_CUDA_LAUNCH_CHECK(stream, "training.build_free_space_map");
    }

    void launch_build_solid_surface_guard_map(
        const float* target_depth,
        const float* rendered_depth_accum,
        const float* rendered_alpha_accum,
        const float* median_depth,
        const int width,
        const int height,
        const float anchor_scale,
        const float anchor_shift,
        const float weight,
        float* solid_surface_depth_out,
        float* solid_surface_weight_out,
        cudaStream_t stream,
        const float* pixel_weight,
        const DepthRayGrid* ray_grid,
        const uint8_t* mask_u8,
        const float* mask_f32,
        const bool mask_segment_and_ignore,
        const bool mask_ignore) {
        stream = resolve_stream(stream);
        const size_t num_pixels = static_cast<size_t>(width) * height;
        if (num_pixels == 0) {
            return;
        }
        const int blocks = static_cast<int>((num_pixels + kThreadsPerBlock - 1) / kThreadsPerBlock);
        const float base_weight = weight / static_cast<float>(num_pixels);
        const DepthRayGrid grid = ray_grid ? *ray_grid : DepthRayGrid{};
        auto launch = [&]<bool kW, bool kR>() {
            build_solid_surface_guard_map_kernel<kW, kR><<<blocks, kThreadsPerBlock, 0, stream>>>(
                target_depth, rendered_depth_accum, rendered_alpha_accum, median_depth,
                kW ? pixel_weight : nullptr, mask_u8, mask_f32,
                mask_segment_and_ignore, mask_ignore,
                solid_surface_depth_out, solid_surface_weight_out,
                width, height, anchor_scale, anchor_shift, base_weight, grid);
        };
        if (pixel_weight) {
            if (ray_grid) {
                launch.template operator()<true, true>();
            } else {
                launch.template operator()<true, false>();
            }
        } else {
            if (ray_grid) {
                launch.template operator()<false, true>();
            } else {
                launch.template operator()<false, false>();
            }
        }
        LFS_CUDA_LAUNCH_CHECK(stream, "training.build_solid_surface_guard_map");
    }

} // namespace geosun::splat::training::kernels
