/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "FromWorldRay.cuh"
#include "GeometryFeatures.h"
#include "NormalFlatness.cuh"
#include "SphericalBeta.h"
#include "Utils.cuh"
#include "core/cuda_error.hpp"

namespace gsplat_lfs {
    namespace {
        __global__ void expected_depth_kernel(const float* depth, const float* alpha, float* gd, float* ga, uint32_t pixels,
                                              const bool skip_alpha_grad) {
            const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= pixels)
                return;
            const float a = fmaxf(alpha[i], 1.e-10f);
            const float g = gd[i];
            gd[i] = g / a;
            if (!skip_alpha_grad && alpha[i] >= 1.e-10f)
                ga[i] -= g * depth[i] / (a * a);
        }
        __global__ void rays_kernel(float* rays, uint32_t w, uint32_t h, const float* K,
                                    CameraModelType model, const float* radial,
                                    const float* tangential, const float* thin_prism) {
            const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= w * h)
                return;
            const float identity[16] = {1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1};
            const auto ray = from_world_pixel_ray_generic(model, ShutterType::GLOBAL, w, h,
                                                          float(i % w) + 0.5f, float(i / w) + 0.5f, identity, nullptr, K, 0, radial, tangential, thin_prism);
            const float scale = model == CameraModelType::PINHOLE ? 1.f / ray.ray_dir.z : 1.f;
            for (int c = 0; c < 3; ++c)
                rays[3 * i + c] = ray.valid_flag ? ray.ray_dir[c] * scale : nanf("");
        }
        __device__ mat3 camera_rotation(const float* v) {
            return mat3(v[0], v[4], v[8], v[1], v[5], v[9], v[2], v[6], v[10]);
        }
        __device__ int min_axis(const float* s) {
            return s[0] <= s[1] && s[0] <= s[2] ? 0 : s[1] <= s[2] ? 1
                                                                   : 2;
        }
        __device__ __forceinline__ vec3 quat_rotmat_col(const vec4 quat, const int axis) {
            float w = quat[0], x = quat[1], y = quat[2], z = quat[3];
            const float inv_norm = rsqrtf(x * x + y * y + z * z + w * w);
            x *= inv_norm;
            y *= inv_norm;
            z *= inv_norm;
            w *= inv_norm;
            if (axis == 0) {
                return vec3(1.f - 2.f * (y * y + z * z), 2.f * (x * y + w * z), 2.f * (x * z - w * y));
            }
            if (axis == 1) {
                return vec3(2.f * (x * y - w * z), 1.f - 2.f * (x * x + z * z), 2.f * (y * z + w * x));
            }
            return vec3(2.f * (x * z + w * y), 2.f * (y * z - w * x), 1.f - 2.f * (x * x + y * y));
        }

        __device__ __forceinline__ float fused_sb_softplus(const float x) {
            const float z = x * kSbSoftplusBeta;
            if (z > 20.0f) {
                return x;
            }
            return log1pf(expf(z)) / kSbSoftplusBeta;
        }

        template <bool kUseSb, uint32_t kChannels>
        __global__ void __launch_bounds__(256) eval_visible_splat_features_fwd_kernel(
            const float* __restrict__ means,
            const float* __restrict__ quats,
            const float* __restrict__ scales,
            const float* __restrict__ sh0,
            const __half* __restrict__ sb_params,
            const uint32_t sb_lobes,
            const float* __restrict__ viewmat,
            const int32_t* __restrict__ radii,
            const int32_t* __restrict__ vis_gids,
            const uint32_t active_n,
            float* __restrict__ dirs_out,
            float* __restrict__ colors_out,
            const uint32_t sb_active_count) {
            __shared__ float s_V[9];
            __shared__ float s_t[3];
            __shared__ float s_campos[3];
            if (threadIdx.x == 0) {
                const float r00 = viewmat[0], r01 = viewmat[1], r02 = viewmat[2], tx = viewmat[3];
                const float r10 = viewmat[4], r11 = viewmat[5], r12 = viewmat[6], ty = viewmat[7];
                const float r20 = viewmat[8], r21 = viewmat[9], r22 = viewmat[10], tz = viewmat[11];
                s_V[0] = r00; s_V[1] = r10; s_V[2] = r20;
                s_V[3] = r01; s_V[4] = r11; s_V[5] = r21;
                s_V[6] = r02; s_V[7] = r12; s_V[8] = r22;
                s_t[0] = tx; s_t[1] = ty; s_t[2] = tz;
                s_campos[0] = -(r00 * tx + r10 * ty + r20 * tz);
                s_campos[1] = -(r01 * tx + r11 * ty + r21 * tz);
                s_campos[2] = -(r02 * tx + r12 * ty + r22 * tz);
            }
            __syncthreads();

            const uint32_t vid = blockIdx.x * blockDim.x + threadIdx.x;
            if (vid >= active_n) {
                return;
            }
            if (radii != nullptr && (radii[2u * vid] <= 0 || radii[2u * vid + 1u] <= 0)) {
                return;
            }
            const uint32_t g = (vis_gids != nullptr) ? static_cast<uint32_t>(vis_gids[vid]) : vid;

            constexpr float kShC0 = 0.2820947917738781f;
            const float* const sh0_p = sh0 + static_cast<size_t>(g) * 3u;
            float cr = kShC0 * __ldg(sh0_p + 0) + 0.5f;
            float cg = kShC0 * __ldg(sh0_p + 1) + 0.5f;
            float cb = kShC0 * __ldg(sh0_p + 2) + 0.5f;

            float mx = 0.f, my = 0.f, mz = 0.f;
            if constexpr (kUseSb || kChannels == 8u) {
                const float* const m_p = means + static_cast<size_t>(g) * 3u;
                mx = __ldg(m_p + 0);
                my = __ldg(m_p + 1);
                mz = __ldg(m_p + 2);
            }

            if constexpr (kUseSb) {
                const float dx = mx - s_campos[0];
                const float dy = my - s_campos[1];
                const float dz = mz - s_campos[2];
                if (dirs_out != nullptr) {
                    float* const d_out = dirs_out + static_cast<size_t>(vid) * 3u;
                    d_out[0] = dx;
                    d_out[1] = dy;
                    d_out[2] = dz;
                }
                cr = fmaxf(cr, 0.0f);
                cg = fmaxf(cg, 0.0f);
                cb = fmaxf(cb, 0.0f);
                const float dir_sq = dx * dx + dy * dy + dz * dz;
                if (dir_sq > 1e-12f && (sb_active_count == 0u || g < sb_active_count)) {
                    const float inv_len = rsqrtf(dir_sq);
                    const float vx = dx * inv_len;
                    const float vy = dy * inv_len;
                    const float vz = dz * inv_len;
                    const __half* const row =
                        sb_params + static_cast<size_t>(g) * sb_lobes * kSbParamsPerLobe;
                    auto eval_sb_lobe = [&](const float r_raw, const float g_raw, const float b_raw,
                                            const float theta, const float phi, const float beta_raw) {
                        float sin_t = 0.0f, cos_t = 0.0f, sin_p = 0.0f, cos_p = 0.0f;
                        sincosf(theta, &sin_t, &cos_t);
                        sincosf(phi, &sin_p, &cos_p);
                        const float ax = sin_t * cos_p;
                        const float ay = sin_t * sin_p;
                        const float az = cos_t;
                        const float cos_sim = vx * ax + vy * ay + vz * az;
                        if (cos_sim <= 1e-7f) {
                            return;
                        }
                        const float beta_clamped = fminf(fmaxf(beta_raw, -4.0f), 4.0f);
                        const float exponent = 4.0f * expf(beta_clamped);
                        const float w = exp2f(exponent * log2f(cos_sim));
                        cr += fused_sb_softplus(r_raw) * w;
                        cg += fused_sb_softplus(g_raw) * w;
                        cb += fused_sb_softplus(b_raw) * w;
                    };
                    if (sb_lobes == 2u && ((reinterpret_cast<uintptr_t>(row) & 7u) == 0u)) {
                        const uint2* const row2 = reinterpret_cast<const uint2*>(row);
                        const uint2 p0 = __ldg(row2 + 0);
                        const uint2 p1 = __ldg(row2 + 1);
                        const uint2 p2 = __ldg(row2 + 2);
                        const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&p0.x));
                        const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&p0.y));
                        const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&p1.x));
                        const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&p1.y));
                        const float2 f4 = __half22float2(*reinterpret_cast<const __half2*>(&p2.x));
                        const float2 f5 = __half22float2(*reinterpret_cast<const __half2*>(&p2.y));
                        eval_sb_lobe(f0.x, f0.y, f1.x, f1.y, f2.x, f2.y);
                        eval_sb_lobe(f3.x, f3.y, f4.x, f4.y, f5.x, f5.y);
                    } else {
                        for (uint32_t l = 0; l < sb_lobes; ++l) {
                            const __half* const lobe = row + l * kSbParamsPerLobe;
                            eval_sb_lobe(__half2float(__ldg(lobe + 0)), __half2float(__ldg(lobe + 1)),
                                         __half2float(__ldg(lobe + 2)), __half2float(__ldg(lobe + 3)),
                                         __half2float(__ldg(lobe + 4)), __half2float(__ldg(lobe + 5)));
                        }
                    }
                }
            }

            constexpr uint32_t kColorStride = splat_color_stride_for_channels(kChannels);
            float* const out = colors_out + static_cast<size_t>(vid) * kColorStride;
            if constexpr (kChannels == 8u) {
                const mat3 V(
                    s_V[0], s_V[1], s_V[2],
                    s_V[3], s_V[4], s_V[5],
                    s_V[6], s_V[7], s_V[8]);
                const vec3 p = V * vec3(mx, my, mz) + vec3(s_t[0], s_t[1], s_t[2]);
                const float4 q4 = __ldg(reinterpret_cast<const float4*>(quats + static_cast<size_t>(g) * 4u));
                const float* const sc_p = scales + static_cast<size_t>(g) * 3u;
                const float sc0 = __ldg(sc_p + 0), sc1 = __ldg(sc_p + 1), sc2 = __ldg(sc_p + 2);
                const int axis = (sc0 <= sc1 && sc0 <= sc2) ? 0 : (sc1 <= sc2 ? 1 : 2);
                const vec3 normal = V * quat_rotmat_col(vec4(q4.x, q4.y, q4.z, q4.w), axis);
                const float sign = dot(normal, p) > 0.f ? -1.f : 1.f;
                const float nx = sign * normal.x;
                const float ny = sign * normal.y;
                const float nz = sign * normal.z;
                if ((reinterpret_cast<uintptr_t>(out) & 7u) == 0u) {
                    float2* const out2 = reinterpret_cast<float2*>(out);
                    out2[0] = make_float2(cr, cg);
                    out2[1] = make_float2(cb, nx);
                    out2[2] = make_float2(ny, nz);
                } else {
                    out[0] = cr;
                    out[1] = cg;
                    out[2] = cb;
                    out[3] = nx;
                    out[4] = ny;
                    out[5] = nz;
                }
            } else {
                out[0] = cr;
                out[1] = cg;
                out[2] = cb;
            }
        }

        template <bool Backward>
        __global__ void features_kernel(const float* means, const float* quats, const float* scales,
                                        const float* views, float* features,
                                        const float* gf, float* gm, float* gq, float* gs,
                                        const float* splat_normal_prior,
                                        uint32_t N, uint32_t C, uint32_t channels, CameraModelType /*model*/,
                                        const int32_t* radii, const int32_t* vis_gids,
                                        const uint32_t active_trainable_count) {
            if (channels != 8)
                return;
            constexpr uint32_t kColorStride = splat_color_stride_for_channels(8u);
            __shared__ float s_v0[12];
            if (C == 1u && threadIdx.x < 12) {
                s_v0[threadIdx.x] = views[threadIdx.x];
            }
            if (C == 1u) {
                __syncthreads();
            }
            const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= N * C)
                return;
            float gf0 = 0.f, gf1 = 0.f, gf2 = 0.f;
            float4 nprior = make_float4(0.f, 0.f, 0.f, 0.f);
            bool has_norm = false;
            bool has_flat = false;
            if constexpr (!Backward) {
                if (radii != nullptr && (radii[2 * i] <= 0 || radii[2 * i + 1] <= 0))
                    return;
            } else {
                if (gf != nullptr) {
                    const float* const gf_p = gf + static_cast<size_t>(i) * kColorStride;
                    gf0 = gf_p[3];
                    gf1 = gf_p[4];
                    gf2 = gf_p[5];
                    has_norm = (gf0 != 0.f || gf1 != 0.f || gf2 != 0.f);
                }
                if (splat_normal_prior != nullptr) {
                    const float* const np = splat_normal_prior + static_cast<size_t>(i) * 4u;
                    nprior = make_float4(np[0], np[1], np[2], np[3]);
                    has_flat = (nprior.w > 0.f);
                }
                if (!has_norm && !has_flat)
                    return;
            }
            const uint32_t g = (vis_gids != nullptr) ? static_cast<uint32_t>(vis_gids[i]) : (i % N);
            if constexpr (Backward) {
                if (active_trainable_count > 0u && g >= active_trainable_count) {
                    return;
                }
            }
            const float* v = (C == 1u) ? s_v0 : (views + (i / N) * 16);
            const mat3 V = camera_rotation(v);
            (void)gm;
            const float4 q4 = *reinterpret_cast<const float4*>(quats + static_cast<size_t>(g) * 4u);
            const vec4 q(q4.x, q4.y, q4.z, q4.w);
            const vec3 raw_scale(scales[3 * g + 0], scales[3 * g + 1], scales[3 * g + 2]);
            if constexpr (!Backward) {
                const vec3 p = V * vec3(means[3 * g], means[3 * g + 1], means[3 * g + 2]) + vec3(v[3], v[7], v[11]);
                const int axis = min_axis(scales + 3 * g);
                const vec3 normal = V * quat_rotmat_col(q, axis);
                const float sign = dot(normal, p) > 0 ? -1.f : 1.f;
                float* const feat_p = features + static_cast<size_t>(i) * kColorStride;
                for (int c = 0; c < 3; ++c)
                    feat_p[3 + c] = sign * normal[c];
            } else {
                const mat3 R = quat_to_rotmat(q);
                mat3 gR(0.f);
                vec3 g_log_scale(0.f);
                if (has_norm) {
                    const vec3 p = V * vec3(means[3 * g], means[3 * g + 1], means[3 * g + 2]) + vec3(v[3], v[7], v[11]);
                    const int axis = min_axis(scales + 3 * g);
                    const vec3 normal = V * (axis == 0 ? R[0] : (axis == 1 ? R[1] : R[2]));
                    const float sign = dot(normal, p) > 0 ? -1.f : 1.f;
                    const vec3 gn = sign * (transpose(V) * vec3(gf0, gf1, gf2));
                    if (axis == 0) gR[0] = gn;
                    else if (axis == 1) gR[1] = gn;
                    else gR[2] = gn;
                }
                bool has_gR = has_norm;
                if (has_flat) {
                    const float qn2 = dot(q, q);
                    if (qn2 >= 1.0e-8f && isfinite(qn2)) {
                        has_gR |= accumulate_normal_flatness_vjp(raw_scale, R, V, nprior, g_log_scale, gR);
                    }
                }
                vec4 grad(0.f);
                if (has_gR) {
                    quat_to_rotmat_vjp(q, gR, grad);
                }
                if (C == 1u) {
                    // For C == 1, g is strictly unique across i in [0, N): lock-free direct writes.
                    if (gq != nullptr && (grad[0] != 0.f || grad[1] != 0.f || grad[2] != 0.f || grad[3] != 0.f)) {
                        float* const dst = gq + static_cast<size_t>(g) * 4u;
                        dst[0] += grad[0];
                        dst[1] += grad[1];
                        dst[2] += grad[2];
                        dst[3] += grad[3];
                    }
                    if (gs != nullptr) {
                        if (g_log_scale.x != 0.f) gs[3 * g + 0] += g_log_scale.x;
                        if (g_log_scale.y != 0.f) gs[3 * g + 1] += g_log_scale.y;
                        if (g_log_scale.z != 0.f) gs[3 * g + 2] += g_log_scale.z;
                    }
                } else {
                    if (gq != nullptr) {
                        for (int c = 0; c < 4; ++c)
                            if (grad[c] != 0.f) atomicAdd(gq + 4 * g + c, grad[c]);
                    }
                    if (gs != nullptr) {
                        if (g_log_scale.x != 0.f) atomicAdd(gs + 3 * g + 0, g_log_scale.x);
                        if (g_log_scale.y != 0.f) atomicAdd(gs + 3 * g + 1, g_log_scale.y);
                        if (g_log_scale.z != 0.f) atomicAdd(gs + 3 * g + 2, g_log_scale.z);
                    }
                }
            }
        }
        __global__ void flatten_kernel(const float* s, float* gs, uint32_t N, float weight, const float* blend_peak) {
            const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= N || (blend_peak && blend_peak[i] <= 0.0f))
                return;
            const int a = min_axis(s + 3 * i);
            gs[3 * i + a] += weight * expf(s[3 * i + a]) / N;
        }
    } // namespace
    void geometry_features_fwd(const float* m, const float* q, const float* s, const float* v,
                               float* f, uint32_t N, uint32_t C, uint32_t channels,
                               CameraModelType model, cudaStream_t stream,
                               const int32_t* radii, const int32_t* vis_gids) {
        if (!N || !C)
            return;
        features_kernel<false><<<(N * C + 255) / 256, 256, 0, stream>>>(
            m, q, s, v, f, nullptr, nullptr, nullptr, nullptr, nullptr, N, C, channels, model, radii, vis_gids, 0u);
        LFS_CUDA_LAUNCH_CHECK(stream, "gut.geometry.forward");
    }
    void geometry_features_bwd(const float* m, const float* q, const float* s, const float* v,
                               const float* gf, float* gm, float* gq,
                               uint32_t N, uint32_t C, uint32_t channels, CameraModelType model, cudaStream_t stream,
                               const int32_t* vis_gids, float* gs, const float* splat_normal_prior,
                               const uint32_t active_trainable_count) {
        if (!N || !C)
            return;
        features_kernel<true><<<(N * C + 255) / 256, 256, 0, stream>>>(
            m, q, s, v, nullptr, gf, gm, gq, gs, splat_normal_prior, N, C, channels, model, nullptr, vis_gids,
            active_trainable_count);
        LFS_CUDA_LAUNCH_CHECK(stream, "gut.geometry.backward");
    }
    void flatten_scale_grad(const float* s, float* gs, uint32_t N, float weight, cudaStream_t stream,
                            const float* blend_peak) {
        if (!N || weight <= 0.f)
            return;
        flatten_kernel<<<(N + 255) / 256, 256, 0, stream>>>(s, gs, N, weight, blend_peak);
        LFS_CUDA_LAUNCH_CHECK(stream, "gut.geometry.flatten");
    }
    void geometry_camera_rays(float* rays, uint32_t w, uint32_t h, const float* K,
                              CameraModelType model, const float* radial, const float* tangential,
                              const float* thin_prism, cudaStream_t stream) {
        if (!w || !h)
            return;
        rays_kernel<<<(w * h + 255) / 256, 256, 0, stream>>>(rays, w, h, K, model, radial, tangential, thin_prism);
        LFS_CUDA_LAUNCH_CHECK(stream, "gut.geometry.rays");
    }
    void expected_depth_bwd(const float* depth, const float* alpha, float* gd, float* ga, uint32_t pixels, cudaStream_t stream,
                            const bool skip_alpha_grad) {
        if (!pixels)
            return;
        expected_depth_kernel<<<(pixels + 255) / 256, 256, 0, stream>>>(depth, alpha, gd, ga, pixels, skip_alpha_grad);
        LFS_CUDA_LAUNCH_CHECK(stream, "gut.geometry.expected_depth");
    }
    void eval_visible_splat_features_fwd(
        const float* means,
        const float* quats,
        const float* scales,
        const float* sh0,
        const __half* sb_params,
        const uint32_t sb_lobes,
        const float* viewmat,
        const int32_t* radii,
        const int32_t* vis_gids,
        const uint32_t active_n,
        const uint32_t channels,
        float* dirs_out,
        float* colors_out,
        cudaStream_t stream,
        const uint32_t sb_active_count) {
        if (active_n == 0u) {
            return;
        }
        const uint32_t blocks = (active_n + 255u) / 256u;
        const bool use_sb = (sb_lobes > 0u && sb_params != nullptr);
        auto launch = [&]<bool kUseSb, uint32_t kCh>() {
            eval_visible_splat_features_fwd_kernel<kUseSb, kCh><<<blocks, 256u, 0, stream>>>(
                means, quats, scales, sh0, sb_params, sb_lobes, viewmat, radii, vis_gids,
                active_n, dirs_out, colors_out, sb_active_count);
            LFS_CUDA_LAUNCH_CHECK(stream, "gut.eval_visible_splat_features_fwd");
        };
        if (channels == 8u) {
            if (use_sb) launch.template operator()<true, 8u>();
            else launch.template operator()<false, 8u>();
        } else {
            // channels == 4 (RGB_D) and channels == 3 (RGB) both pack stride-3 RGB colors.
            if (use_sb) launch.template operator()<true, 3u>();
            else launch.template operator()<false, 3u>();
        }
    }
} // namespace gsplat_lfs
