/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include <cuda_runtime.h>

#include "Common.h"
#include "Ops.h"
#include "SphericalHarmonics.h"
#include "Utils.cuh"

#include <stdexcept>
#include <type_traits>

namespace gsplat_lfs {

    // SH basis constants (Sloan, JCGT 2013)
    constexpr float SH_C0 = 0.2820947917738781f;
    constexpr float SH_C1 = 0.48860251190292f;
    constexpr float SH_DC_OFFSET = 0.5f; // 3DGS stores colors as (color - 0.5) / C0
    constexpr uint32_t kShStreamThreads = 256u;

    __host__ __device__ constexpr uint32_t shRestCount(const uint32_t degree) {
        return degree == 0u ? 0u : (degree + 1u) * (degree + 1u) - 1u;
    }

    // Y_k(dir) for k < (DEG + 1)^2 with the forward's signs and constants.
    template <uint32_t DEG>
    __device__ __forceinline__ void sh_basis(const vec3& dir, float (&b)[16]) {
        b[0] = SH_C0;
        if constexpr (DEG >= 1) {
            const float inorm = rsqrtf(dir.x * dir.x + dir.y * dir.y + dir.z * dir.z);
            const float x = dir.x * inorm;
            const float y = dir.y * inorm;
            const float z = dir.z * inorm;
            b[1] = -SH_C1 * y;
            b[2] = SH_C1 * z;
            b[3] = -SH_C1 * x;
            if constexpr (DEG >= 2) {
                const float z2 = z * z;
                const float fTmp0B = -1.092548430592079f * z;
                const float fC1 = x * x - y * y;
                const float fS1 = 2.f * x * y;
                b[4] = 0.5462742152960395f * fS1;
                b[5] = fTmp0B * y;
                b[6] = 0.9461746957575601f * z2 - 0.3153915652525201f;
                b[7] = fTmp0B * x;
                b[8] = 0.5462742152960395f * fC1;
                if constexpr (DEG >= 3) {
                    const float fTmp0C = -2.285228997322329f * z2 + 0.4570457994644658f;
                    const float fTmp1B = 1.445305721320277f * z;
                    const float fC2 = x * fC1 - y * fS1;
                    const float fS2 = x * fS1 + y * fC1;
                    b[9] = -0.5900435899266435f * fS2;
                    b[10] = fTmp1B * fS1;
                    b[11] = fTmp0C * y;
                    b[12] = z * (1.865881662950577f * z2 - 1.119528997770346f);
                    b[13] = fTmp0C * x;
                    b[14] = fTmp1B * fC1;
                    b[15] = -0.5900435899266435f * fC2;
                }
            }
        }
    }

    template <uint32_t DEG>
    __global__ void __launch_bounds__(kShStreamThreads) spherical_harmonics_streamed_fwd_kernel(
        const uint32_t C,
        const uint32_t N,
        const uint32_t color_stride,
        const vec3* __restrict__ dirs,
        const float* __restrict__ sh0,
        const ShRestSource src,
        float* __restrict__ colors,
        const int32_t* __restrict__ radii,
        const int32_t* __restrict__ vis_gids) {
        const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= C * N) {
            return;
        }
        if (radii != nullptr && (radii[2u * idx] <= 0 || radii[2u * idx + 1u] <= 0)) {
            return;
        }
        const uint32_t p = (vis_gids != nullptr) ? static_cast<uint32_t>(vis_gids[idx]) : (idx % N);

        float x = 0.f, y = 0.f, z = 0.f;
        float b[16];
        if constexpr (DEG >= 1) {
            const vec3 dir = dirs[idx];
            const float inorm = rsqrtf(dir.x * dir.x + dir.y * dir.y + dir.z * dir.z);
            x = dir.x * inorm;
            y = dir.y * inorm;
            z = dir.z * inorm;
            sh_basis<DEG>(dir, b);
        }

        const float* const row =
            (DEG >= 1)
                ? (src.f32_canonical + static_cast<size_t>(p) * static_cast<size_t>(src.layout_rest) * 3u)
                : nullptr;

#pragma unroll
        for (uint32_t c = 0; c < 3u; ++c) {
            const auto r = [&](const uint32_t rest_idx) {
                return row[rest_idx * 3u + c];
            };
            float result = SH_C0 * sh0[p * 3u + c];
            if constexpr (DEG >= 1) {
                result += SH_C1 * (-y * r(0) + z * r(1) - x * r(2));
            }
            if constexpr (DEG >= 2) {
                result += b[4] * r(3) + b[5] * r(4) + b[6] * r(5) + b[7] * r(6) + b[8] * r(7);
            }
            if constexpr (DEG >= 3) {
                result += b[9] * r(8) + b[10] * r(9) + b[11] * r(10) + b[12] * r(11) +
                          b[13] * r(12) + b[14] * r(13) + b[15] * r(14);
            }
            colors[static_cast<size_t>(idx) * color_stride + c] = result + SH_DC_OFFSET;
        }
    }

    // SH0-only backward (training supports SH0 + Spherical Beta).
    __global__ void __launch_bounds__(kShStreamThreads) spherical_harmonics_sh0_streamed_bwd_kernel(
        const uint32_t C,
        const uint32_t N,
        const uint32_t color_stride,
        const float* __restrict__ v_colors,
        float* __restrict__ v_sh0,
        const int32_t* __restrict__ vis_gids,
        const float* __restrict__ sh0_clamp_ref,
        const uint32_t active_trainable_count) {
        const uint32_t vid = blockIdx.x * blockDim.x + threadIdx.x;
        if (vid >= N) {
            return;
        }
        const uint32_t p = (vis_gids != nullptr) ? static_cast<uint32_t>(vis_gids[vid]) : vid;
        if (active_trainable_count > 0u && p >= active_trainable_count) {
            return;
        }

        float g0[3] = {0.f, 0.f, 0.f};
        bool any = false;
        for (uint32_t cam = 0; cam < C; ++cam) {
            const uint32_t idx = cam * N + vid;
            const float* const v = v_colors + static_cast<size_t>(idx) * color_stride;
            const float v0 = v[0], v1 = v[1], v2 = v[2];
            if (v0 == 0.f && v1 == 0.f && v2 == 0.f) {
                continue;
            }
            any = true;
            g0[0] += SH_C0 * v0;
            g0[1] += SH_C0 * v1;
            g0[2] += SH_C0 * v2;
        }
        if (!any || v_sh0 == nullptr) {
            return;
        }
        if (sh0_clamp_ref != nullptr) {
            constexpr float kSh0Floor = -SH_DC_OFFSET / SH_C0;
            const float* const ref = sh0_clamp_ref + p * 3u;
            if (ref[0] < kSh0Floor)
                g0[0] = 0.f;
            if (ref[1] < kSh0Floor)
                g0[1] = 0.f;
            if (ref[2] < kSh0Floor)
                g0[2] = 0.f;
        }
        v_sh0[p * 3u + 0u] += g0[0];
        v_sh0[p * 3u + 1u] += g0[1];
        v_sh0[p * 3u + 2u] += g0[2];
    }

    namespace {
        template <typename F>
        void dispatch_sh_fwd_degree(const uint32_t degree, F&& launch) {
            switch (degree > 3u ? 3u : degree) {
            case 0: launch(std::integral_constant<uint32_t, 0>{}); break;
            case 1: launch(std::integral_constant<uint32_t, 1>{}); break;
            case 2: launch(std::integral_constant<uint32_t, 2>{}); break;
            default: launch(std::integral_constant<uint32_t, 3>{}); break;
            }
        }
    } // namespace

    void spherical_harmonics_streamed_fwd(
        const uint32_t degrees_to_use,
        const float* dirs,
        const float* sh0,
        const ShRestSource& sh_rest,
        const uint32_t C,
        const uint32_t N,
        float* colors,
        const uint32_t color_stride,
        cudaStream_t stream,
        const int32_t* radii,
        const int32_t* vis_gids) {
        const uint64_t total = static_cast<uint64_t>(C) * N;
        if (total == 0) {
            return;
        }
        const uint32_t degree = dirs != nullptr ? degrees_to_use : 0u;
        if (degree > 0 && (sh_rest.f32_canonical == nullptr || sh_rest.layout_rest < shRestCount(degree))) {
            throw std::invalid_argument("spherical_harmonics_streamed_fwd: canonical SH-rest storage does not cover the active degree");
        }
        const uint32_t blocks = static_cast<uint32_t>((total + kShStreamThreads - 1) / kShStreamThreads);
        dispatch_sh_fwd_degree(degree, [&](auto deg) {
            constexpr uint32_t D = decltype(deg)::value;
            spherical_harmonics_streamed_fwd_kernel<D><<<blocks, kShStreamThreads, 0, stream>>>(
                C, N, color_stride, reinterpret_cast<const vec3*>(dirs), sh0, sh_rest, colors, radii, vis_gids);
        });
        LFS_CUDA_LAUNCH_CHECK(stream, "gsplat.sh_streamed_fwd");
    }

    void spherical_harmonics_streamed_bwd(
        const uint32_t degrees_to_use,
        const float* dirs,
        const float* v_colors,
        const uint32_t C,
        const uint32_t N,
        const uint32_t color_stride,
        float* v_sh0,
        float* v_shN,
        cudaStream_t stream,
        const int32_t* vis_gids,
        const float* sh0_clamp_ref,
        const uint32_t active_trainable_count) {
        (void)dirs;
        if (degrees_to_use > 0u && v_shN != nullptr) {
            throw std::invalid_argument("spherical_harmonics_streamed_bwd: SH1-3 backward has been removed; training supports SH0 (+SB) only");
        }
        if (N == 0 || C == 0 || v_sh0 == nullptr) {
            return;
        }
        const uint32_t blocks = (N + kShStreamThreads - 1) / kShStreamThreads;
        spherical_harmonics_sh0_streamed_bwd_kernel<<<blocks, kShStreamThreads, 0, stream>>>(
            C, N, color_stride, v_colors, v_sh0, vis_gids, sh0_clamp_ref, active_trainable_count);
        LFS_CUDA_LAUNCH_CHECK(stream, "gsplat.sh_streamed_bwd");
    }

    // Compute viewing directions: dir = mean - camera_position
    __global__ void compute_view_dirs_kernel(
        const float* __restrict__ means,
        const float* __restrict__ viewmats,
        const uint32_t C,
        const uint32_t N,
        float* __restrict__ dirs,
        const int32_t* __restrict__ vis_gids) {
        const uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= C * N)
            return;

        const uint32_t c = idx / N;
        const uint32_t n = (vis_gids != nullptr) ? static_cast<uint32_t>(vis_gids[idx]) : (idx % N);

        const float* vm = viewmats + c * 16;

        // Extract R and t from viewmat [4, 4] (row-major)
        const float R00 = vm[0], R01 = vm[1], R02 = vm[2], tx = vm[3];
        const float R10 = vm[4], R11 = vm[5], R12 = vm[6], ty = vm[7];
        const float R20 = vm[8], R21 = vm[9], R22 = vm[10], tz = vm[11];

        // Camera position: campos = -R^T * t
        const float campos_x = -(R00 * tx + R10 * ty + R20 * tz);
        const float campos_y = -(R01 * tx + R11 * ty + R21 * tz);
        const float campos_z = -(R02 * tx + R12 * ty + R22 * tz);

        const float mx = means[n * 3 + 0];
        const float my = means[n * 3 + 1];
        const float mz = means[n * 3 + 2];

        const uint32_t out_idx = idx * 3;
        dirs[out_idx + 0] = mx - campos_x;
        dirs[out_idx + 1] = my - campos_y;
        dirs[out_idx + 2] = mz - campos_z;
    }

    void compute_view_dirs(
        const float* means,
        const float* viewmats,
        const uint32_t C,
        const uint32_t N,
        float* dirs,
        cudaStream_t stream,
        const int32_t* vis_gids) {
        if (C * N == 0)
            return;

        constexpr uint32_t BLOCK_SIZE = 256;
        const uint32_t num_blocks = (C * N + BLOCK_SIZE - 1) / BLOCK_SIZE;

        compute_view_dirs_kernel<<<num_blocks, BLOCK_SIZE, 0, stream>>>(
            means, viewmats, C, N, dirs, vis_gids);
        LFS_CUDA_LAUNCH_CHECK(stream, "gsplat.compute_view_dirs");
    }

} // namespace gsplat_lfs
