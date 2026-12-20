/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

// Included inside namespace gsplat_lfs from RasterizeToPixelsFromWorld3DGSBwdImpl.cuh.

    // In-place 16-SHFL Butterfly Reduce-Scatter for 16 slots across 32 lanes.
    // After return, lane k (0..15) holds the full 32-lane reduction of slot k.
    // If kMaxSlot12 is true, slot 12 is combined via fmaxf (nonnegative blend_peak);
    // all other slots are summed.
    template <bool kMaxSlot12 = false>
    __device__ __forceinline__ float warp_butterfly_reduce_16(
        const uint32_t lane,
        float a[16]) {
        const bool hi3 = (lane & 8u) != 0u;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float send = hi3 ? a[i] : a[i + 8];
            const float keep = hi3 ? a[i + 8] : a[i];
            const float recv = __shfl_xor_sync(0xffffffffu, send, 8);
            if constexpr (kMaxSlot12) {
                a[i] = (i == 4 && hi3) ? fmaxf(keep, recv) : (keep + recv);
            } else {
                a[i] = keep + recv;
            }
        }

        const bool hi2 = (lane & 4u) != 0u;
        const bool max2 = (lane & 12u) == 12u;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float send = hi2 ? a[i] : a[i + 4];
            const float keep = hi2 ? a[i + 4] : a[i];
            const float recv = __shfl_xor_sync(0xffffffffu, send, 4);
            if constexpr (kMaxSlot12) {
                a[i] = (i == 0 && max2) ? fmaxf(keep, recv) : (keep + recv);
            } else {
                a[i] = keep + recv;
            }
        }

        const bool hi1 = (lane & 2u) != 0u;
        const bool max1 = (lane & 14u) == 12u;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const float send = hi1 ? a[i] : a[i + 2];
            const float keep = hi1 ? a[i + 2] : a[i];
            const float recv = __shfl_xor_sync(0xffffffffu, send, 2);
            if constexpr (kMaxSlot12) {
                a[i] = (i == 0 && max1) ? fmaxf(keep, recv) : (keep + recv);
            } else {
                a[i] = keep + recv;
            }
        }

        const bool hi0 = (lane & 1u) != 0u;
        const float send0 = hi0 ? a[0] : a[1];
        const float keep0 = hi0 ? a[1] : a[0];
        const float recv0 = __shfl_xor_sync(0xffffffffu, send0, 1);
        float v;
        if constexpr (kMaxSlot12) {
            v = ((lane & 15u) == 12u) ? fmaxf(keep0, recv0) : (keep0 + recv0);
        } else {
            v = keep0 + recv0;
        }

        const float r16 = __shfl_xor_sync(0xffffffffu, v, 16);
        if constexpr (kMaxSlot12) {
            return ((lane & 15u) == 12u) ? fmaxf(v, r16) : (v + r16);
        } else {
            return v + r16;
        }
    }

    // Row-order rolling-shutter 13-slot Butterfly Reduce-Scatter for 4x8 warps (ly = lane >> 3 in 0..3).
    // Reduces a[0..12] within each 8-lane row first, then derives slots 13..15 = sum(ly * a[9..11])
    // (vgu.xyz) before cross-row reduction — saving 3 registers and 3 FMAs/hit pixel.
    // After return:
    //   lanes  0..12 hold the full 32-lane sum of a[0..12]
    //   lanes 13..15 hold the full 32-lane sum of ly * a[9..11] (when kEmitRowWeightedGro is true).
    template <bool kEmitRowWeightedGro>
    __device__ __forceinline__ float warp_butterfly_reduce_13_rowrs(
        const uint32_t lane,
        const float a[13]) {
        const bool hi2 = (lane & 4u) != 0u;
        float b[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float send = hi2 ? a[i] : a[i + 4];
            const float keep = hi2 ? a[i + 4] : a[i];
            b[i] = keep + __shfl_xor_sync(0xffffffffu, send, 4);
        }
        float u[4];
        {
            const float u0_send = hi2 ? a[8] : a[12];
            const float u0_keep = hi2 ? a[12] : a[8];
            u[0] = u0_keep + __shfl_xor_sync(0xffffffffu, u0_send, 4);
            u[1] = a[9] + __shfl_xor_sync(0xffffffffu, a[9], 4);
            u[2] = a[10] + __shfl_xor_sync(0xffffffffu, a[10], 4);
            u[3] = a[11] + __shfl_xor_sync(0xffffffffu, a[11], 4);
        }

        const bool hi1 = (lane & 2u) != 0u;
        float b2[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const float send = hi1 ? b[i] : b[i + 2];
            const float keep = hi1 ? b[i + 2] : b[i];
            b2[i] = keep + __shfl_xor_sync(0xffffffffu, send, 2);
        }
        float u2[2];
        {
            const float u2_src = hi2 ? u[0] : u[2];
            const float send0 = hi1 ? u[0] : u2_src;
            const float keep0 = hi1 ? u2_src : u[0];
            u2[0] = keep0 + __shfl_xor_sync(0xffffffffu, send0, 2);

            const float send1 = hi1 ? u[1] : u[3];
            const float keep1 = hi1 ? u[3] : u[1];
            u2[1] = keep1 + __shfl_xor_sync(0xffffffffu, send1, 2);
        }

        const bool hi0 = (lane & 1u) != 0u;
        const float lo = (hi0 ? b2[1] : b2[0]) +
                         __shfl_xor_sync(0xffffffffu, hi0 ? b2[0] : b2[1], 1);
        const float u1_src = hi2 ? u2[0] : u2[1];
        float hi = (hi0 ? u1_src : u2[0]) +
                   __shfl_xor_sync(0xffffffffu, hi0 ? u2[0] : u1_src, 1);

        if constexpr (kEmitRowWeightedGro) {
            const float vgro_peer = __shfl_xor_sync(0xffffffffu, hi, 4);
            if ((lane & 7u) >= 5u) {
                hi = static_cast<float>(lane >> 3) * vgro_peer;
            }
        }

        const bool hi3 = (lane & 8u) != 0u;
        float v = (hi3 ? hi : lo) + __shfl_xor_sync(0xffffffffu, hi3 ? lo : hi, 8);
        return v + __shfl_xor_sync(0xffffffffu, v, 16);
    }

    // In-place 14-slot Butterfly Reduce-Scatter across 32 lanes (slots 7, 14, 15 are implicitly 0).
    // Slot 3 (blend_peak) is combined via fmaxf; all other slots are summed.
    // After return, lane k (0..13) AND lane 16+k BOTH hold the full 32-lane reduction of slot k.
    __device__ __forceinline__ float warp_butterfly_reduce_14_max3(
        const uint32_t lane,
        const float a[14]) {
        const bool hi3 = (lane & 8u) != 0u;
        float b[8];
#pragma unroll
        for (int i = 0; i < 6; ++i) {
            const float send = hi3 ? a[i] : a[i + 8];
            const float keep = hi3 ? a[i + 8] : a[i];
            const float recv = __shfl_xor_sync(0xffffffffu, send, 8);
            b[i] = (i == 3 && !hi3) ? fmaxf(keep, recv) : (keep + recv);
        }
        {
            const float recv6 = __shfl_xor_sync(0xffffffffu, a[6], 8);
            b[6] = hi3 ? 0.f : (a[6] + recv6);
            b[7] = 0.f;
        }

        const bool hi2 = (lane & 4u) != 0u;
        const bool max2 = (lane & 12u) == 0u;
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            const float send = hi2 ? b[i] : b[i + 4];
            const float keep = hi2 ? b[i + 4] : b[i];
            const float recv = __shfl_xor_sync(0xffffffffu, send, 4);
            b[i] = keep + recv;
        }
        {
            const float recv3 = __shfl_xor_sync(0xffffffffu, b[3], 4);
            b[3] = hi2 ? 0.f : (max2 ? fmaxf(b[3], recv3) : (b[3] + recv3));
        }

        const bool hi1 = (lane & 2u) != 0u;
        const bool max1 = (lane & 14u) == 2u;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const float send = hi1 ? b[i] : b[i + 2];
            const float keep = hi1 ? b[i + 2] : b[i];
            const float recv = __shfl_xor_sync(0xffffffffu, send, 2);
            b[i] = (i == 1 && max1) ? fmaxf(keep, recv) : (keep + recv);
        }

        const bool hi0 = (lane & 1u) != 0u;
        const float send0 = hi0 ? b[0] : b[1];
        const float keep0 = hi0 ? b[1] : b[0];
        const float recv0 = __shfl_xor_sync(0xffffffffu, send0, 1);
        const float v = ((lane & 15u) == 3u) ? fmaxf(keep0, recv0) : (keep0 + recv0);
        const float r16 = __shfl_xor_sync(0xffffffffu, v, 16);
        return ((lane & 15u) == 3u) ? fmaxf(v, r16) : (v + r16);
    }

    // Fast 7-slot Butterfly Reduce-Scatter across 32 lanes (slots 0..6 only; slot 3 = fmaxf).
    // Uses only 9 SHFLs (vs 15) when optional normal/behind slots are inactive.
    // After return, lane (16 + k) (and k, 8+k, 24+k) holds the full 32-lane reduction of slot k (0..6).
    __device__ __forceinline__ float warp_butterfly_reduce_7_max3(
        const uint32_t lane,
        const float a[14]) {
        const bool hi2 = (lane & 4u) != 0u;
        float b[4];
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            const float send = hi2 ? a[i] : a[i + 4];
            const float keep = hi2 ? a[i + 4] : a[i];
            const float recv = __shfl_xor_sync(0xffffffffu, send, 4);
            b[i] = keep + recv;
        }
        {
            const float recv3 = __shfl_xor_sync(0xffffffffu, a[3], 4);
            b[3] = hi2 ? 0.f : fmaxf(a[3], recv3);
        }

        const bool hi1 = (lane & 2u) != 0u;
        const bool max1 = (lane & 6u) == 2u;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const float send = hi1 ? b[i] : b[i + 2];
            const float keep = hi1 ? b[i + 2] : b[i];
            const float recv = __shfl_xor_sync(0xffffffffu, send, 2);
            b[i] = (i == 1 && max1) ? fmaxf(keep, recv) : (keep + recv);
        }

        const bool hi0 = (lane & 1u) != 0u;
        const float send0 = hi0 ? b[0] : b[1];
        const float keep0 = hi0 ? b[1] : b[0];
        const float recv0 = __shfl_xor_sync(0xffffffffu, send0, 1);
        const bool is_max = ((lane & 7u) == 3u);
        float v = is_max ? fmaxf(keep0, recv0) : (keep0 + recv0);
        const float r8 = __shfl_xor_sync(0xffffffffu, v, 8);
        v = is_max ? fmaxf(v, r8) : (v + r8);
        const float r16 = __shfl_xor_sync(0xffffffffu, v, 16);
        return is_max ? fmaxf(v, r16) : (v + r16);
    }

    inline constexpr uint32_t kBwdMicroThreads = 32u;      // 1 block = 1 4x8 warp (1 pixel/thread, ZERO __syncthreads!)
    inline constexpr uint32_t kBwdMicroBlocksPerSub = 2u;  // 2 blocks (top 4x8 + bottom 4x8) per 8x8 sub-tile
    inline constexpr uint32_t kBwdStage = 8u;              // 8 splats staged -> ~3.0 KB user SMEM (~4.0 KB total) -> 24 blocks/SM!

    // 1-Warp 4x8 (1 pixel/thread) Zero-Barrier Backward Micro-Kernel (32 threads, 24 blocks/SM, REG<=80).
    // Architecture:
    //  - Each 8x8 sub-tile spawns 2 independent 32-lane blocks: top 4x8 (half_idx=0) and bottom 4x8 (half_idx=1).
    //  - Exact per-4x8 bit in tile_keys32[24 + sub_bit*2 + half_idx] eliminates non-hitting splats before staging.
    //  - Cold per-pixel read-only planes (extra_depth, norm8, cv) sit in bank-conflict-free SMEM [slot][32],
    //    keeping hot registers within the 24-block/SM budget (80 regs/thread, 0 local stack spills).
    //  - Row-order rolling shutter (kRowShutter=true) uses warp_butterfly_reduce_13_rowrs (13 slots, 0 vgu regs).
    //  - Global shutter stages o0 - mu per splat and folds outerProduct(v_gro, o0 - mu) per pixel before
    //    warp reduction, avoiding FP32 cancellation between v_grd*ray_d and v_gro*(o - mu).
    // SM 86/87 (Ampere consumer/Orin) cap resident blocks/SM at 16; SM 80/89/90/100/120 support >= 24.
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 860 || __CUDA_ARCH__ == 870)
    inline constexpr int kBwdMicroMinBlocksPerSm = 16;
#else
    inline constexpr int kBwdMicroMinBlocksPerSm = 24;
#endif

    template <uint32_t CDIM, bool kPerfectPinhole, bool kEdgeScoring,
              bool kColorVariance = false, bool kCachedRays = false, bool kGlobalShutter = false,
              bool kExtraDepth = false, bool kValueOnlyGeom = false, bool kRowShutter = true>
    __global__ void __launch_bounds__(kBwdMicroThreads, kBwdMicroMinBlocksPerSm)
    rasterize_to_pixels_from_world_3dgs_bwd_micro_kernel(
        const vec3* __restrict__ means,
        const float* __restrict__ colors,
        const float* __restrict__ backgrounds,
        const float* __restrict__ bg_images,
        const bool* __restrict__ masks,
        const uint32_t image_width,
        const uint32_t image_height,
        const uint32_t tile_size,
        const uint32_t tile_width,
        const uint32_t tile_height,
        const float* __restrict__ viewmats0,
        const float* __restrict__ viewmats1,
        const float* __restrict__ Ks,
        const CameraModelType camera_model_type,
        const ShutterType rs_type,
        const float* __restrict__ radial_coeffs,
        const float* __restrict__ tangential_coeffs,
        const float* __restrict__ thin_prism_coeffs,
        const int32_t* __restrict__ tile_offsets,
        const int32_t* __restrict__ flatten_ids,
        const float* __restrict__ render_alphas,
        const int32_t* __restrict__ last_ids,
        const float* __restrict__ v_render_colors,
        const float* __restrict__ v_render_alphas,
        const float* __restrict__ densification_error_map,
        const void* __restrict__ edge_weight_map,
        const TileRange tiles,
        const ScreenFootprint footprint,
        const ColorVarianceRender color_variance,
        const RenderGradPlanes grad_planes,
        const bool edge_weight_fp16,
        const ExtraDepthBwd extra_depth,
        const int32_t* __restrict__ vis_gids,
        const VisibleSplat* __restrict__ visible_splats,
        CompactVjpLine* __restrict__ compact_vjp_aos,
        const bool do_dens,
        const bool want_blend_peak) {
        const uint32_t lane = threadIdx.x; // 0..31
        const uint32_t subs = tile_size / kSplatBwdSub;
        const uint32_t blocks_per_tile = subs * subs * kBwdMicroBlocksPerSub;
        const uint32_t tile_rank = blockIdx.x / blocks_per_tile;
        const uint32_t local_blk = blockIdx.x % blocks_per_tile;
        const uint32_t sub_bit = local_blk >> 1;
        const uint32_t half_idx = local_blk & 1u;
        const uint32_t half_bit = sub_bit * 2u + half_idx;
        const uint32_t tile_id =
            (footprint.tile_order != nullptr && tiles.end == UINT32_MAX)
                ? static_cast<uint32_t>(footprint.tile_order[tile_rank])
                : tile_rank;
        if (tiles.end != UINT32_MAX && (tile_id < tiles.begin || tile_id >= tiles.end)) {
            return;
        }
        if (footprint.tile_sub_masks != nullptr && !((footprint.tile_sub_masks[tile_id] >> sub_bit) & 1u)) {
            return;
        }
        if (masks != nullptr && !masks[tile_id]) {
            return;
        }
        const int32_t range_start = tile_offsets[tile_id];
        const int32_t range_end = tile_offsets[tile_id + 1];
        if (range_start >= range_end) {
            return;
        }

        const uint32_t sub_y = (tile_id / tile_width) * subs + (sub_bit / subs);
        const uint32_t sub_x = (tile_id % tile_width) * subs + (sub_bit % subs);
        const uint32_t ly = lane >> 3;  // 0..3
        const uint32_t lx = lane & 7u;  // 0..7
        const uint32_t x = sub_x * kSplatBwdSub + lx;
        const uint32_t y = sub_y * kSplatBwdSub + half_idx * 4u + ly;
        const uint32_t pixels = image_width * image_height;
        const bool have_bg = bg_images != nullptr || backgrounds != nullptr;
        const bool has_warp_hints =
            (footprint.tile_keys32 != nullptr && tile_size == 16u &&
             tiles.end == UINT32_MAX && (tile_height * tile_width) <= (1u << 20));

        constexpr bool kUseCv = kColorVariance && (CDIM >= 3);
        constexpr uint32_t kSplatColors = bwd_splat_color_count<CDIM>();
        constexpr bool kHasRayDepth = (CDIM == 1 || CDIM == 4 || CDIM == 8);
        constexpr bool kHasDepthSq = (CDIM == 8);
        constexpr uint32_t kRsSpan = kGlobalShutter ? 1u : (kRowShutter ? 4u : kSplatBwdSub);

        // Compile-time cold read-only per-pixel SMEM slot offsets (bank-conflict-free [slots][32]).
        constexpr int kOffExtra = 0;
        constexpr int kCntExtra = (kHasRayDepth && kExtraDepth) ? 7 : 0; // bk_lim, bk_w, prior, fs_lim, fs_w, v_med, v_d_vo
        constexpr int kOffNorm8 = kOffExtra + kCntExtra;
        constexpr int kCntNorm8 = (CDIM == 8) ? 4 : 0; // vn0, vn1, vn2, vd2
        constexpr int kOffCv = kOffNorm8 + kCntNorm8;
        constexpr int kCntCv = kUseCv ? 4 : 0; // cv_r, cv_g, cv_b, cv_w
        constexpr int kRoSlots = (kOffCv + kCntCv) > 0 ? (kOffCv + kCntCv) : 1;

        __shared__ float3 s_ray_o[kRsSpan];
        __shared__ int32_t s_surv[40];
        __shared__ float s_ro[kRoSlots][32];

        struct alignas(16) StageBuf {
            float4 gro0_opac[kBwdStage];  // xyz = gro0 (GS or linear_rs) or mu (nonlin_rs); w = opac
            float4 mt0_smid[kBwdStage];   // xyz = Mt col0; w = fs_s_mid
            float4 mt1_mgd[kBwdStage];    // xyz = Mt col1; w = max_grayDist
            float4 mt2_pad[kBwdStage];    // xyz = Mt col2; w = bk_enc (prepacked or staged)
            float4 rgb_vid[kBwdStage];    // xyz = r, g, b; w = int_as_float(vid)
            float4 dgro_isect[kBwdStage]; // xyz = Mt * dr (linear_rs), w = int_as_float(isect)
            float3 om[kBwdStage];         // o0 - mu (GS or linear_rs)
        };
        union alignas(16) InitOrStage {
            float R_inv[kCachedRays ? kRsSpan : 1][kCachedRays ? 9 : 1];
            StageBuf st;
        };
        __shared__ alignas(16) InitOrStage s_u;

        float cv_pw_sum = 0.f;
        if constexpr (kUseCv) {
            if (color_variance.pixel_weight != nullptr) {
                if (lane == 0u) {
                    cv_pw_sum = *color_variance.pixel_weight_sum;
                }
                cv_pw_sum = __shfl_sync(0xffffffffu, cv_pw_sum, 0);
            }
        }

        bool linear_rs = false;
        float3 o0_r = make_float3(0.f, 0.f, 0.f);
        float3 dr_r = make_float3(0.f, 0.f, 0.f);
        if constexpr (kGlobalShutter) {
            if (lane == 0u) {
                const RollingShutterParameters rs_params(viewmats0, nullptr);
                const ShutterPose pose = interpolate_shutter_pose(0.f, rs_params);
                const mat3 R_inv = glm::mat3_cast(glm::inverse(pose.q));
                const vec3 org = -(R_inv * pose.t);
                s_ray_o[0] = make_float3(org.x, org.y, org.z);
                if constexpr (kCachedRays) {
#pragma unroll
                    for (int c = 0; c < 3; ++c) {
#pragma unroll
                        for (int r = 0; r < 3; ++r) {
                            s_u.R_inv[0][c * 3 + r] = R_inv[c][r];
                        }
                    }
                }
            }
            __syncwarp();
            o0_r = s_ray_o[0];
        } else {
            if (lane < kRsSpan) {
                const uint32_t coord = kRowShutter ? (sub_y * kSplatBwdSub + half_idx * 4u + lane)
                                                   : (sub_x * kSplatBwdSub + lane);
                const uint32_t extent = kRowShutter ? image_height : image_width;
                float t_shutter = 0.f;
                if (viewmats1 != nullptr && rs_type != ShutterType::GLOBAL && extent > 1u) {
                    const float clamped = static_cast<float>(min(coord, extent - 1u));
                    const float denom = static_cast<float>(extent - 1u);
                    t_shutter = (rs_type == ShutterType::ROLLING_BOTTOM_TO_TOP ||
                                 rs_type == ShutterType::ROLLING_RIGHT_TO_LEFT)
                                    ? (denom - clamped) / denom
                                    : clamped / denom;
                }
                const RollingShutterParameters rs_params(viewmats0, viewmats1);
                const ShutterPose pose = interpolate_shutter_pose(t_shutter, rs_params);
                const mat3 R_inv = glm::mat3_cast(glm::inverse(pose.q));
                const vec3 org = -(R_inv * pose.t);
                s_ray_o[lane] = make_float3(org.x, org.y, org.z);
                if constexpr (kCachedRays) {
#pragma unroll
                    for (int c = 0; c < 3; ++c) {
#pragma unroll
                        for (int r = 0; r < 3; ++r) {
                            s_u.R_inv[lane][c * 3 + r] = R_inv[c][r];
                        }
                    }
                }
            }
            __syncwarp();
            float dx = 0.f, dy = 0.f, dz = 0.f;
            int lin_i = 0;
            if (lane == 0u) {
                const float3 o0 = s_ray_o[0];
                const float3 o_last = s_ray_o[kRsSpan - 1u];
                constexpr float kInvSpan = 1.0f / static_cast<float>(kRsSpan - 1u);
                dx = (o_last.x - o0.x) * kInvSpan;
                dy = (o_last.y - o0.y) * kInvSpan;
                dz = (o_last.z - o0.z) * kInvSpan;
                const float kThresh2 = linear_rs_threshold_sq(o0.x, o0.y, o0.z, kRsSpan == 4u);
                bool lin_ok = isfinite(o0.x) && isfinite(o0.y) && isfinite(o0.z) &&
                              isfinite(dx) && isfinite(dy) && isfinite(dz);
                if (lin_ok) {
#pragma unroll
                    for (uint32_t k = 1u; k + 1u < kRsSpan; ++k) {
                        const float kf = static_cast<float>(k);
                        const float3 ok = s_ray_o[k];
                        const float ex = ok.x - (o0.x + kf * dx);
                        const float ey = ok.y - (o0.y + kf * dy);
                        const float ez = ok.z - (o0.z + kf * dz);
                        if (!(ex * ex + ey * ey + ez * ez <= kThresh2)) {
                            lin_ok = false;
                            break;
                        }
                    }
                }
                lin_i = lin_ok ? 1 : 0;
            }
            o0_r = s_ray_o[0];
            dr_r = make_float3(
                __shfl_sync(0xffffffffu, dx, 0),
                __shfl_sync(0xffffffffu, dy, 0),
                __shfl_sync(0xffffffffu, dz, 0));
            linear_rs = (__shfl_sync(0xffffffffu, lin_i, 0) != 0);
        }

        const uint32_t rs_u = kGlobalShutter ? 0u : (kRowShutter ? ly : lx);
        const float rs_u_f = static_cast<float>(rs_u);
        const uint32_t lane_col = lane / 3u;
        const float dr_lane = (lane_col == 0u) ? dr_r.x : ((lane_col == 1u) ? dr_r.y : dr_r.z);

        // Hot per-pixel state in registers (1 pixel per lane).
        int32_t bin = -1;
        float T = 0.f;
        float buf = 0.f;
        vec3 ray_d{0.f};
        float tail = 0.f;
        float vc0 = 0.f, vc1 = 0.f, vc2 = 0.f, vc3 = 0.f;
        float err = 0.f;
        float edge = 0.f;
        float cv_buf = 0.f;
        float med_pw = 0.f;
        float med_up = 0.f;
        float bk_buf = 0.f;
        float depth_scale = 1.0f;
        int32_t med_id = -1;

        bool f_med = false;
        bool f_free = false;
        bool f_behind = false;
        bool f_prior = false;
        bool f_vdvo = false;
        bool f_cv = false;
        bool f_edge = false;
        bool f_vnorm = false;
        bool f_vd2 = false;

        if (x < image_width && y < image_height) {
            const uint32_t pix = y * image_width + x;
            const float render_alpha = render_alphas[pix];
            const int32_t last_id = last_ids[pix];
            if (render_alpha != 0.f && last_id >= range_start) {
                const float v_a = v_render_alphas[pix];
                bool has_gradient = (v_a != 0.f);
                float vc_tmp[CDIM];
#pragma unroll
                for (uint32_t k = 0; k < CDIM; ++k) {
                    vc_tmp[k] = load_grad_plane<CDIM>(
                        grad_planes, v_render_colors, 0u, k, pix, image_height, image_width);
                    has_gradient |= (vc_tmp[k] != 0.f);
                }

                int32_t med_id_l = -1;
                float v_med = 0.f;
                float fs_lim = 0.f;
                float fs_w = 0.f;
                float bk_lim = 0.f;
                float bk_w = 0.f;
                float d_prior = 0.f;
                float v_d_vo = 0.f;
                if constexpr (kExtraDepth && kHasRayDepth) {
                    if (extra_depth.has_median()) {
                        med_id_l = __ldg(extra_depth.median_ids + pix);
                        if (med_id_l >= 0) {
                            v_med = __ldg(extra_depth.v_median_depth + pix);
                            has_gradient |= (v_med != 0.f);
                        }
                    }
                    if (extra_depth.has_free_space()) {
                        fs_lim = __ldg(extra_depth.free_space_limit + pix);
                        if (fs_lim > 0.f) {
                            fs_w = __ldg(extra_depth.free_space_weight + pix);
                            has_gradient |= (fs_w != 0.f);
                        }
                    }
                    if (extra_depth.has_behind_surface()) {
                        bk_lim = __ldg(extra_depth.behind_surface_limit + pix);
                        if (bk_lim > 0.f) {
                            bk_w = __ldg(extra_depth.behind_surface_weight + pix);
                            has_gradient |= (bk_w != 0.f);
                        } else if (bk_lim < 0.f && extra_depth.behind_step_front != nullptr) {
                            has_gradient = true;
                        }
                    }
                    if (extra_depth.has_prior_depth()) {
                        d_prior = __ldg(extra_depth.prior_surface_depth + pix);
                        if (d_prior != 0.f && extra_depth.behind_step_confirm != nullptr) {
                            has_gradient = true;
                        }
                    }
                    if (extra_depth.has_value_only_depth()) {
                        v_d_vo = __ldg(extra_depth.v_depth_value_only + pix);
                        has_gradient |= (v_d_vo != 0.f);
                    }
                }

                const float err_p = do_dens ? __ldg(densification_error_map + pix) : 0.f;
                float edge_p = 0.f;
                if constexpr (kEdgeScoring) {
                    edge_p = load_edge_weight(edge_weight_map, pix, edge_weight_fp16);
                }
                const float T_final = 1.0f - render_alpha;
                float cv_pw_scale = 0.f;
                if constexpr (kUseCv) {
                    if (color_variance.enabled() && (1.0f - T_final) >= 0.5f / 255.f) {
                        if (color_variance.pixel_weight == nullptr) {
                            cv_pw_scale = color_variance.weight / static_cast<float>(pixels);
                        } else if (cv_pw_sum > 0.f) {
                            cv_pw_scale = color_variance.weight *
                                          color_variance.pixel_weight[pix] / cv_pw_sum;
                        }
                    }
                }
                if (has_gradient || (err_p > 0.f) || (edge_p > 0.f) || (cv_pw_scale > 0.f)) {
                    bool ray_ok = false;
                    if constexpr (kCachedRays) {
                        const float* const ur = footprint.unit_rays + static_cast<size_t>(pix) * 3u;
                        const float cx = ur[0];
                        const float cy = ur[1];
                        const float cz = ur[2];
                        if (isfinite(cx) && isfinite(cy) && isfinite(cz)) {
                            const float* const Rm = s_u.R_inv[rs_u];
                            ray_d = vec3{
                                Rm[0] * cx + Rm[3] * cy + Rm[6] * cz,
                                Rm[1] * cx + Rm[4] * cy + Rm[7] * cz,
                                Rm[2] * cx + Rm[5] * cy + Rm[8] * cz};
                            ray_ok = true;
                        }
                    } else {
                        const WorldRay ray = from_world_pixel_ray<kPerfectPinhole>(
                            camera_model_type, rs_type, image_width, image_height,
                            static_cast<float>(x) + 0.5f, static_cast<float>(y) + 0.5f,
                            viewmats0, viewmats1, Ks, 0u, radial_coeffs, tangential_coeffs, thin_prism_coeffs);
                        if (ray.valid_flag) {
                            ray_d = ray.ray_dir;
                            depth_scale =
                                (camera_model_type == CameraModelType::PINHOLE) ? ray.cam_ray_z : 1.0f;
                            ray_ok = true;
                        }
                    }
                    if (ray_ok) {
                        bin = last_id;
                        T = T_final;
                        if constexpr (CDIM >= 1) vc0 = vc_tmp[0];
                        if constexpr (CDIM >= 2) vc1 = vc_tmp[1];
                        if constexpr (CDIM >= 3) vc2 = vc_tmp[2];
                        if constexpr (CDIM >= 4) vc3 = vc_tmp[3];
                        float bg = 0.f;
                        if (have_bg) {
                            if constexpr (CDIM >= 1)
                                bg += (bg_images != nullptr ? bg_images[0u * pixels + pix] : backgrounds[0]) * vc_tmp[0];
                            if constexpr (CDIM >= 2)
                                bg += (bg_images != nullptr ? bg_images[1u * pixels + pix] : backgrounds[1]) * vc_tmp[1];
                            if constexpr (CDIM >= 3)
                                bg += (bg_images != nullptr ? bg_images[2u * pixels + pix] : backgrounds[2]) * vc_tmp[2];
                        }
                        tail = T_final * (v_a - bg);
                        err = err_p;
                        if constexpr (kEdgeScoring) {
                            edge = edge_p;
                            f_edge = (edge_p > 0.f);
                        }
                        if constexpr (CDIM == 8) {
                            s_ro[kOffNorm8 + 0][lane] = vc_tmp[4];
                            s_ro[kOffNorm8 + 1][lane] = vc_tmp[5];
                            s_ro[kOffNorm8 + 2][lane] = vc_tmp[6];
                            s_ro[kOffNorm8 + 3][lane] = vc_tmp[7];
                            f_vnorm = (vc_tmp[4] != 0.f || vc_tmp[5] != 0.f || vc_tmp[6] != 0.f);
                            f_vd2 = (vc_tmp[7] != 0.f);
                        }
                        if constexpr (kUseCv) {
                            if (cv_pw_scale > 0.f) {
                                const float cov = 1.0f - T_final;
                                const float* rc = color_variance.render_colors;
                                float bg0 = 0.f, bg1 = 0.f, bg2 = 0.f;
                                if (have_bg) {
                                    bg0 = bg_images != nullptr ? bg_images[0u * pixels + pix] : backgrounds[0];
                                    bg1 = bg_images != nullptr ? bg_images[1u * pixels + pix] : backgrounds[1];
                                    bg2 = bg_images != nullptr ? bg_images[2u * pixels + pix] : backgrounds[2];
                                }
                                s_ro[kOffCv + 0][lane] = (rc[chw_pix(0, pix, image_height, image_width)] - T_final * bg0) / cov;
                                s_ro[kOffCv + 1][lane] = (rc[chw_pix(1, pix, image_height, image_width)] - T_final * bg1) / cov;
                                s_ro[kOffCv + 2][lane] = (rc[chw_pix(2, pix, image_height, image_width)] - T_final * bg2) / cov;
                                s_ro[kOffCv + 3][lane] = cv_pw_scale;
                                f_cv = true;
                            } else {
                                s_ro[kOffCv + 3][lane] = 0.f;
                            }
                        }
                        if constexpr (kHasRayDepth && kExtraDepth) {
                            s_ro[kOffExtra + 0][lane] = bk_lim;
                            s_ro[kOffExtra + 1][lane] = bk_w;
                            s_ro[kOffExtra + 2][lane] = d_prior;
                            s_ro[kOffExtra + 3][lane] = fs_lim;
                            s_ro[kOffExtra + 4][lane] = fs_w;
                            s_ro[kOffExtra + 5][lane] = v_med;
                            s_ro[kOffExtra + 6][lane] = v_d_vo;
                            med_id = med_id_l;
                            f_med = (med_id_l >= 0 && v_med != 0.f);
                            f_free = (fs_lim > 0.f && fs_w != 0.f);
                            f_behind = ((bk_lim > 0.f && bk_w > 0.f) || bk_lim < 0.f);
                            f_prior = (d_prior != 0.f);
                            f_vdvo = (v_d_vo != 0.f);
                        }
                    }
                }
            }
        }

        int32_t warp_bin_max = bin;
#pragma unroll
        for (int offset = 16; offset > 0; offset /= 2) {
            warp_bin_max = max(warp_bin_max, __shfl_xor_sync(0xffffffffu, warp_bin_max, offset));
        }
        if (warp_bin_max < range_start) {
            return;
        }

        constexpr uint32_t kFlagMed = 1u << 0;
        constexpr uint32_t kFlagFree = 1u << 1;
        constexpr uint32_t kFlagBehind = 1u << 2;
        constexpr uint32_t kFlagPrior = 1u << 3;
        constexpr uint32_t kFlagVdVo = 1u << 4;
        constexpr uint32_t kFlagCv = 1u << 5;
        constexpr uint32_t kFlagEdge = 1u << 6;
        constexpr uint32_t kFlagVNorm = 1u << 7;
        constexpr uint32_t kFlagVd2 = 1u << 8;
        uint32_t warp_flags = 0u;
        if constexpr (kHasRayDepth && kExtraDepth) {
            if (__any_sync(0xffffffffu, f_med)) warp_flags |= kFlagMed;
            if (__any_sync(0xffffffffu, f_free)) warp_flags |= kFlagFree;
            if (__any_sync(0xffffffffu, f_behind)) warp_flags |= kFlagBehind;
            if (__any_sync(0xffffffffu, f_prior)) warp_flags |= kFlagPrior;
            if (__any_sync(0xffffffffu, f_vdvo)) warp_flags |= kFlagVdVo;
        }
        if constexpr (kUseCv) {
            if (__any_sync(0xffffffffu, f_cv)) warp_flags |= kFlagCv;
        }
        if constexpr (kEdgeScoring) {
            if (__any_sync(0xffffffffu, f_edge)) warp_flags |= kFlagEdge;
        }
        if constexpr (CDIM == 8) {
            if (__any_sync(0xffffffffu, f_vnorm)) warp_flags |= kFlagVNorm;
            if (__any_sync(0xffffffffu, f_vd2)) warp_flags |= kFlagVd2;
        }

        [[maybe_unused]] const bool has_behind_global = kHasRayDepth && kExtraDepth && extra_depth.has_behind_surface();
        [[maybe_unused]] const bool prepacked_bk = kHasRayDepth && kExtraDepth && extra_depth.prepacked_bk_enc;
        [[maybe_unused]] const bool need_bk_meta =
            kHasRayDepth && kExtraDepth && ((warp_flags & (kFlagBehind | kFlagPrior)) != 0u);
        [[maybe_unused]] const bool val_only_depth_ch = kExtraDepth && extra_depth.value_only_depth_channel;

        const bool cull = footprint.means2d != nullptr && footprint.conics != nullptr &&
                          footprint.radii != nullptr;
        const bool p1_has_opt = (warp_flags & (kFlagVNorm | kFlagBehind | kFlagPrior)) != 0u;

        __syncwarp(); // ensure all lanes finished reading s_u.R_inv before staging overwrites s_u.st

        auto run_loop = [&]<bool kLinRs>() {
            int32_t scan_cursor = min(range_end - 1, warp_bin_max);
            uint32_t surv_len = 0u;

            while (surv_len > 0u || scan_cursor >= range_start) {
                while (surv_len < kBwdStage && scan_cursor >= range_start) {
                    const int32_t gi = scan_cursor - static_cast<int32_t>(lane);
                    bool keep = false;
                    if (gi >= range_start) {
                        if (footprint.tile_keys32 != nullptr) {
                            const uint32_t key32 = footprint.tile_keys32[gi];
                            if (footprint.tile_keys32_exact_4x8) {
                                keep = ((key32 >> (24u + half_bit)) & 1u) != 0u;
                            } else if ((key32 >> sub_bit) & 1u) {
                                const uint32_t hint = has_warp_hints ? ((key32 >> (24u + 2u * sub_bit)) & 3u) : 0u;
                                keep = (hint == 0u) || (((hint >> half_idx) & 1u) != 0u);
                            }
                        } else if (footprint.tile_keys != nullptr) {
                            keep = ((static_cast<uint64_t>(footprint.tile_keys[gi]) >> sub_bit) & 1u) != 0u;
                        } else {
                            keep = !cull || footprint_overlaps_square(
                                                footprint.means2d, footprint.conics, footprint.radii,
                                                flatten_ids[gi],
                                                static_cast<float>(sub_x * kSplatBwdSub),
                                                static_cast<float>(sub_y * kSplatBwdSub),
                                                kSplatBwdSub);
                        }
                    }
                    const uint32_t ballot = __ballot_sync(0xffffffffu, keep);
                    if (keep) {
                        const uint32_t slot = surv_len + static_cast<uint32_t>(__popc(ballot & ((1u << lane) - 1u)));
                        s_surv[slot] = gi;
                    }
                    surv_len += static_cast<uint32_t>(__popc(ballot));
                    scan_cursor -= 32;
                }
                if (surv_len == 0u) {
                    break;
                }

                const uint32_t count = min(kBwdStage, surv_len);
                const uint32_t rem = surv_len - count;
                __syncwarp();
                const int32_t carry_gi = (lane < rem) ? s_surv[count + lane] : 0;
                if (lane < count) {
                    const int32_t gi = s_surv[lane];
                    const int32_t vid = flatten_ids[gi];
                    const float4* const vs_ptr = reinterpret_cast<const float4*>(visible_splats + vid);
                    const float4 f0 = __ldg(vs_ptr + 0);
                    const float4 f1 = __ldg(vs_ptr + 1);
                    const float4 f2 = __ldg(vs_ptr + 2);
                    float4 f3 = __ldg(vs_ptr + 3);
                    if constexpr (kHasRayDepth && kExtraDepth) {
                        if (need_bk_meta && !prepacked_bk) {
                            const int32_t g_bk = (vis_gids != nullptr) ? __ldg(vis_gids + vid) : vid;
                            float bk_k = 0.f;
                            if (has_behind_global) {
                                bk_k = (extra_depth.behind_distrust != nullptr)
                                           ? fminf(fmaxf(__ldg(extra_depth.behind_distrust + g_bk), 0.0f), 1.0f)
                                           : 1.0f;
                            }
                            const bool in_roi =
                                (extra_depth.in_roi_mask != nullptr) ? extra_depth.in_roi_mask[g_bk] : true;
                            f3.w = in_roi ? bk_k : -(bk_k + 2.0f);
                        }
                    }
                    s_u.st.mt0_smid[lane] = f1;
                    s_u.st.mt1_mgd[lane] = f2;
                    s_u.st.mt2_pad[lane] = f3;
                    if constexpr (!kGlobalShutter && kLinRs) {
                        const vec3 om{o0_r.x - f0.x, o0_r.y - f0.y, o0_r.z - f0.z};
                        const mat3 Mt(f1.x, f1.y, f1.z, f2.x, f2.y, f2.z, f3.x, f3.y, f3.z);
                        const vec3 gro0 = Mt * om;
                        const vec3 dgro = Mt * vec3{dr_r.x, dr_r.y, dr_r.z};
                        s_u.st.gro0_opac[lane] = make_float4(gro0.x, gro0.y, gro0.z, f0.w);
                        s_u.st.dgro_isect[lane] = make_float4(dgro.x, dgro.y, dgro.z, __int_as_float(gi));
                        s_u.st.om[lane] = make_float3(om.x, om.y, om.z);
                    } else {
                        s_u.st.gro0_opac[lane] = f0;
                        s_u.st.dgro_isect[lane] = make_float4(0.f, 0.f, 0.f, __int_as_float(gi));
                        if constexpr (kGlobalShutter) {
                            const int32_t g_gs = (vis_gids != nullptr) ? __ldg(vis_gids + vid) : vid;
                            const vec3 mu_gs = means[g_gs];
                            s_u.st.om[lane] = make_float3(o0_r.x - mu_gs.x, o0_r.y - mu_gs.y, o0_r.z - mu_gs.z);
                        }
                    }
                    float r_c = 0.f, g_c = 0.f, b_c = 0.f;
                    if constexpr (kSplatColors >= 3u) {
                        const float* const c_ptr = colors + static_cast<size_t>(vid) * CDIM;
                        r_c = __ldg(c_ptr + 0);
                        g_c = __ldg(c_ptr + 1);
                        b_c = __ldg(c_ptr + 2);
                    }
                    s_u.st.rgb_vid[lane] = make_float4(r_c, g_c, b_c, __int_as_float(vid));
                }
                __syncwarp();
                if (lane < rem) {
                    s_surv[lane] = carry_gi;
                }
                surv_len = rem;

                for (uint32_t t = 0u; t < count; ++t) {
                    const float4 dg_is = s_u.st.dgro_isect[t];
                    const int32_t isect_idx = __float_as_int(dg_is.w);
                    const float4 g0_op = s_u.st.gro0_opac[t];
                    const float4 mt0 = s_u.st.mt0_smid[t];
                    const float4 mt1 = s_u.st.mt1_mgd[t];
                    const float4 mt2 = s_u.st.mt2_pad[t];
                    const mat3 Mt(
                        mt0.x, mt0.y, mt0.z,
                        mt1.x, mt1.y, mt1.z,
                        mt2.x, mt2.y, mt2.z);

                    bool hit = false;
                    vec3 gro{0.f};
                    vec3 grd_n{0.f};
                    vec3 gcrod{0.f};
                    float inv_grd_len = 0.f;
                    float vis = 0.f;
                    float alpha = 0.f;
                    bool not_clamped = false;

                    if (isect_idx <= bin) {
                        if constexpr (kGlobalShutter) {
                            gro = vec3{g0_op.x, g0_op.y, g0_op.z};
                        } else if constexpr (kLinRs) {
                            gro = vec3{g0_op.x + rs_u_f * dg_is.x,
                                       g0_op.y + rs_u_f * dg_is.y,
                                       g0_op.z + rs_u_f * dg_is.z};
                        } else {
                            const float3 o3 = s_ray_o[rs_u];
                            gro = Mt * vec3{o3.x - g0_op.x, o3.y - g0_op.y, o3.z - g0_op.z};
                        }
                        float gd = 0.f;
                        ray_gaussian_power(gro, Mt * ray_d, grd_n, gcrod, inv_grd_len, gd);
                        if (gd <= mt1.w) {
                            vis = __expf(-0.5f * gd);
                            const float raw_a = g0_op.w * vis;
                            not_clamped = (raw_a <= 0.999f);
                            alpha = min(0.999f, raw_a);
                            hit = (alpha >= 1.f / 255.f);
                        }
                    }

                    if (!__any_sync(0xffffffffu, hit)) {
                        continue;
                    }

                    const float4 rgb_v = s_u.st.rgb_vid[t];
                    const int32_t vid_t = __float_as_int(rgb_v.w);
                    CompactVjpLine* const dst = compact_vjp_aos + vid_t;

                    float p1[14];
#pragma unroll
                    for (int k = 0; k < 14; ++k) p1[k] = 0.f;

                    constexpr bool kUseRowRs13 = (!kGlobalShutter && kRowShutter) || kGlobalShutter;
                    constexpr int kP2Size = kUseRowRs13 ? 13 : 16;
                    float p2[kP2Size];
#pragma unroll
                    for (int k = 0; k < kP2Size; ++k) p2[k] = 0.f;

                    bool any_p2 = false;
                    if (hit) {
                        [[maybe_unused]] float n0_c = 0.f, n1_c = 0.f, n2_c = 0.f;
                        if constexpr (CDIM == 8 && !kValueOnlyGeom) {
                            if (warp_flags & kFlagVNorm) {
                                const float* const c_ptr = colors + static_cast<size_t>(vid_t) * CDIM;
                                n0_c = __ldg(c_ptr + 4);
                                n1_c = __ldg(c_ptr + 5);
                                n2_c = __ldg(c_ptr + 6);
                            }
                        }

                        [[maybe_unused]] const float depth_scale_p = kCachedRays ? 1.0f : depth_scale;
                        float t_hit = 0.f;
                        [[maybe_unused]] float depth = 0.f;
                        if constexpr (kHasRayDepth) {
                            t_hit = inv_grd_len > 0.f ? (-glm::dot(grd_n, gro) * inv_grd_len) : 0.f;
                            depth = t_hit > 0.f ? t_hit * depth_scale_p : 0.f;
                        }
                        const float ra = 1.0f / (1.0f - alpha);
                        const float T_cur = T * ra;
                        const float fac = alpha * T_cur;
                        T = T_cur;

                        float v_depth = 0.f;
                        float v_opac_extra = 0.f;
                        [[maybe_unused]] bool detach_behind_prior = false;
                        bool suppress_ghost_meta = false;
                        [[maybe_unused]] float bk_lim_cur = 0.f;
                        [[maybe_unused]] float bk_w_cur = 0.f;
                        [[maybe_unused]] float bk_kill_scale = 0.f;
                        if constexpr (kHasRayDepth && kExtraDepth) {
                            if (warp_flags & (kFlagBehind | kFlagPrior)) {
                                const float bk_e = mt2.w;
                                const bool splat_in_roi = (bk_e >= 0.f);
                                bk_kill_scale = splat_in_roi ? bk_e : (-bk_e - 2.0f);
                                bk_lim_cur = s_ro[kOffExtra + 0][lane];
                                bk_w_cur = s_ro[kOffExtra + 1][lane];
                                const float d_prior_p = s_ro[kOffExtra + 2][lane];
                                const bool has_bk_pix = (bk_lim_cur > 0.f && bk_w_cur > 0.f);
                                const bool is_behind_surface = has_bk_pix && (depth > bk_lim_cur);
                                const float d_prior_abs = fabsf(d_prior_p);
                                const float front_tol =
                                    (d_prior_abs > 0.f)
                                        ? fmaxf(kBehindFrontConfirmAbsTolM, kBehindFrontConfirmRelTol * d_prior_abs)
                                        : 0.f;
                                const bool is_behind_prior =
                                    (d_prior_p > 0.f) &&
                                    (depth > (d_prior_p + fmaxf(kBehindPriorAbsMarginM, kBehindPriorRelMargin * d_prior_p)));
                                if (has_bk_pix) {
                                    if (depth > bk_lim_cur) {
                                        if (T_cur >= kBehindEvidenceMinT) {
                                            p1[12] = fac;
                                        }
                                    } else if (!(d_prior_p > 0.f) || (depth <= d_prior_p + front_tol)) {
                                        p1[11] = fac;
                                    }
                                } else if (bk_lim_cur < kBehindGlassSentinel) {
                                    if (T_cur >= kBehindFrontConfirmMinT) {
                                        p1[11] = fac;
                                    }
                                } else if (bk_lim_cur < 0.f && !is_behind_prior) {
                                    p1[11] = fac;
                                }
                                if (d_prior_abs > 0.f && T_cur >= kBehindFrontConfirmMinT && !is_behind_surface) {
                                    if (fabsf(depth - d_prior_abs) <= front_tol) {
                                        p1[13] = fac;
                                    }
                                }
                                detach_behind_prior =
                                    has_behind_global &&
                                    is_behind_prior && splat_in_roi &&
                                    ((T_cur < kBehindPriorOccludedMaxT) || (bk_lim_cur < kBehindGlassSentinel));
                                suppress_ghost_meta = is_behind_surface && (bk_kill_scale > 0.75f);
                            }
                        }

                        [[maybe_unused]] float v_alpha_med = 0.f;
                        float color_dot = 0.f;
                        if constexpr (kSplatColors >= 3u) {
                            p1[0] = fac * vc0;
                            p1[1] = fac * vc1;
                            p1[2] = fac * vc2;
                            color_dot += rgb_v.x * vc0 + rgb_v.y * vc1 + rgb_v.z * vc2;
                        }
                        if constexpr (CDIM == 8) {
                            if (warp_flags & kFlagVNorm) {
                                const float vn0 = s_ro[kOffNorm8 + 0][lane];
                                const float vn1 = s_ro[kOffNorm8 + 1][lane];
                                const float vn2 = s_ro[kOffNorm8 + 2][lane];
                                if (!detach_behind_prior && !suppress_ghost_meta) {
                                    p1[8] = fac * vn0;
                                    p1[9] = fac * vn1;
                                    p1[10] = fac * vn2;
                                }
                                if constexpr (!kValueOnlyGeom) {
                                    if (!(kExtraDepth && extra_depth.value_only_normal_grad)) {
                                        color_dot += n0_c * vn0 + n1_c * vn1 + n2_c * vn2;
                                    }
                                }
                            }
                        }
                        if constexpr (kHasRayDepth) {
                            const float v_d = (CDIM == 1) ? vc0 : vc3;
                            if (!val_only_depth_ch) {
                                color_dot += depth * v_d;
                            }
                            if (!detach_behind_prior) {
                                v_depth += fac * v_d;
                            }
                            if constexpr (kExtraDepth) {
                                if (warp_flags & kFlagVdVo) {
                                    const float v_d_vo = s_ro[kOffExtra + 6][lane];
                                    if (v_d_vo != 0.f && !detach_behind_prior) {
                                        v_depth += fac * v_d_vo;
                                    }
                                }
                            }
                            if constexpr (kHasDepthSq) {
                                if (warp_flags & kFlagVd2) {
                                    const float v_d2 = s_ro[kOffNorm8 + 3][lane];
                                    color_dot += (depth * depth) * v_d2;
                                    if (!detach_behind_prior) {
                                        v_depth += fac * (2.0f * depth) * v_d2;
                                    }
                                }
                            }
                            if constexpr (kExtraDepth) {
                                if (warp_flags & kFlagMed) {
                                    if (med_id >= 0 && isect_idx <= med_id) {
                                        const float v_med_p = s_ro[kOffExtra + 5][lane];
                                        if (v_med_p != 0.f) {
                                            if (isect_idx == med_id) {
                                                if (T_cur >= 0.999f) {
                                                    if (!detach_behind_prior) {
                                                        v_depth += v_med_p;
                                                    }
                                                } else {
                                                    const float denom = fmaxf(-__logf(1.0f - alpha), 1e-6f);
                                                    const float raw_w = (__logf(T_cur) + 0.69314718056f) / denom;
                                                    const float w = fminf(fmaxf(raw_w, 0.0f), 1.0f);
                                                    if (!detach_behind_prior) {
                                                        v_depth += v_med_p * w;
                                                        if constexpr (!kValueOnlyGeom) {
                                                            if (raw_w > 0.0f && raw_w < 1.0f &&
                                                                !extra_depth.value_only_median_alpha) {
                                                                const uint32_t pix = y * image_width + x;
                                                                const float med_delta_p =
                                                                    (extra_depth.median_deltas != nullptr)
                                                                        ? __ldg(extra_depth.median_deltas + pix)
                                                                        : 0.f;
                                                                const float dw_div_denom =
                                                                    (v_med_p * med_delta_p) / denom;
                                                                v_alpha_med += -(dw_div_denom * w) * ra;
                                                                med_up = -dw_div_denom;
                                                            }
                                                        }
                                                        med_pw = 1.0f - w;
                                                    }
                                                }
                                            } else {
                                                if (med_pw != 0.f) {
                                                    if (!detach_behind_prior) {
                                                        v_depth += v_med_p * med_pw;
                                                    }
                                                    med_pw = 0.f;
                                                }
                                                if constexpr (!kValueOnlyGeom) {
                                                    if (med_up != 0.f && !detach_behind_prior &&
                                                        !extra_depth.value_only_median_alpha) {
                                                        v_alpha_med += med_up * ra;
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                                float fs_lim_cur = 0.f;
                                if (warp_flags & kFlagFree) {
                                    fs_lim_cur = s_ro[kOffExtra + 3][lane];
                                    if (fs_lim_cur > 0.f && depth > 0.f && depth < fs_lim_cur) {
                                        const float fs_w_cur = s_ro[kOffExtra + 4][lane];
                                        const float fs_eff =
                                            free_space_effective_weight(depth, t_hit, fs_lim_cur, fs_w_cur, mt0.w);
                                        if (fs_eff > 0.f) {
                                            v_opac_extra += vis * fs_eff;
                                        }
                                    }
                                }
                                if (warp_flags & kFlagBehind) {
                                    if (bk_lim_cur > 0.f && bk_w_cur > 0.f) {
                                        const bool in_front_surface_band =
                                            (fs_lim_cur <= 0.f) || (depth >= fs_lim_cur);
                                        if (depth > bk_lim_cur) {
                                            if (bk_kill_scale > 0.f) {
                                                v_opac_extra += T_cur * vis * (bk_w_cur * bk_kill_scale);
                                            }
                                            const float seal_scale = fmaxf(bk_kill_scale, kBehindFrontSealMinScale);
                                            bk_buf += (0.4f * bk_w_cur * seal_scale) * fac;
                                        } else if (in_front_surface_band && not_clamped) {
                                            v_opac_extra += vis * (-bk_buf * ra);
                                        }
                                    }
                                }
                            }
                        }

                        const float old_buf = buf;
                        buf = old_buf + color_dot * fac;
                        float v_alpha = color_dot * T_cur - old_buf * ra + ra * tail;
                        if constexpr (kHasRayDepth && kExtraDepth) {
                            v_alpha += v_alpha_med;
                        }
                        if constexpr (kUseCv) {
                            if (warp_flags & kFlagCv) {
                                const float cv_w = s_ro[kOffCv + 3][lane];
                                if (cv_w > 0.f) {
                                    const float r0 = rgb_v.x - s_ro[kOffCv + 0][lane];
                                    const float r1 = rgb_v.y - s_ro[kOffCv + 1][lane];
                                    const float r2 = rgb_v.z - s_ro[kOffCv + 2][lane];
                                    const float u_cv = cv_w * (r0 * r0 + r1 * r1 + r2 * r2);
                                    if (!detach_behind_prior) {
                                        const float two_w = 2.0f * cv_w * fac;
                                        p1[0] += two_w * r0;
                                        p1[1] += two_w * r1;
                                        p1[2] += two_w * r2;
                                        v_alpha += u_cv * T_cur - cv_buf * ra;
                                    }
                                    cv_buf += u_cv * fac;
                                }
                            }
                        }

                        if (!suppress_ghost_meta) {
                            if (do_dens) {
                                p1[4] = fac;
                                p1[5] = fac * err;
                            }
                            if constexpr (kEdgeScoring) {
                                if (warp_flags & kFlagEdge) {
                                    const float ec = fac * edge;
                                    if (edge > 0.0f && isfinite(ec)) {
                                        p1[6] = ec;
                                    }
                                }
                            }
                        }
                        if (want_blend_peak) {
                            p1[3] = suppress_ghost_meta ? kBehindDeadBlendPeak : fac;
                        }

                        const bool depth_grad = kHasRayDepth && (v_depth != 0.f && t_hit > 0.f && inv_grd_len > 0.f);
                        if (not_clamped || depth_grad || (v_opac_extra != 0.f)) {
                            any_p2 = true;
                            vec3 v_gro_p{0.f};
                            vec3 v_grd_p{0.f};
                            float v_opac_p = v_opac_extra;
                            if (not_clamped) {
                                const vec3 v_gcrod = (-alpha * v_alpha) * gcrod;
                                const vec3 v_grd_n = -glm::cross(v_gcrod, gro);
                                v_gro_p = glm::cross(v_gcrod, grd_n);
                                v_grd_p = safe_normalize_bw_precomp(grd_n, inv_grd_len, v_grd_n);
                                v_opac_p += vis * v_alpha;
                            }
                            if constexpr (kHasRayDepth) {
                                if (depth_grad) {
                                    ray_gaussian_depth_vjp(gro, grd_n, inv_grd_len, t_hit,
                                                           depth_scale_p, v_depth, v_gro_p, v_grd_p);
                                }
                            }
                            if constexpr (kGlobalShutter) {
                                const float3 om3 = s_u.st.om[t];
                                p2[0] = v_grd_p.x * ray_d.x + v_gro_p.x * om3.x;
                                p2[1] = v_grd_p.y * ray_d.x + v_gro_p.y * om3.x;
                                p2[2] = v_grd_p.z * ray_d.x + v_gro_p.z * om3.x;
                                p2[3] = v_grd_p.x * ray_d.y + v_gro_p.x * om3.y;
                                p2[4] = v_grd_p.y * ray_d.y + v_gro_p.y * om3.y;
                                p2[5] = v_grd_p.z * ray_d.y + v_gro_p.z * om3.y;
                                p2[6] = v_grd_p.x * ray_d.z + v_gro_p.x * om3.z;
                                p2[7] = v_grd_p.y * ray_d.z + v_gro_p.y * om3.z;
                                p2[8] = v_grd_p.z * ray_d.z + v_gro_p.z * om3.z;
                            } else if constexpr (!kLinRs) {
                                const float3 o3 = s_ray_o[rs_u];
                                const float ox = o3.x - g0_op.x;
                                const float oy = o3.y - g0_op.y;
                                const float oz = o3.z - g0_op.z;
                                p2[0] = v_grd_p.x * ray_d.x + v_gro_p.x * ox;
                                p2[1] = v_grd_p.y * ray_d.x + v_gro_p.y * ox;
                                p2[2] = v_grd_p.z * ray_d.x + v_gro_p.z * ox;
                                p2[3] = v_grd_p.x * ray_d.y + v_gro_p.x * oy;
                                p2[4] = v_grd_p.y * ray_d.y + v_gro_p.y * oy;
                                p2[5] = v_grd_p.z * ray_d.y + v_gro_p.z * oy;
                                p2[6] = v_grd_p.x * ray_d.z + v_gro_p.x * oz;
                                p2[7] = v_grd_p.y * ray_d.z + v_gro_p.y * oz;
                                p2[8] = v_grd_p.z * ray_d.z + v_gro_p.z * oz;
                            } else {
                                p2[0] = v_grd_p.x * ray_d.x;
                                p2[1] = v_grd_p.y * ray_d.x;
                                p2[2] = v_grd_p.z * ray_d.x;
                                p2[3] = v_grd_p.x * ray_d.y;
                                p2[4] = v_grd_p.y * ray_d.y;
                                p2[5] = v_grd_p.z * ray_d.y;
                                p2[6] = v_grd_p.x * ray_d.z;
                                p2[7] = v_grd_p.y * ray_d.z;
                                p2[8] = v_grd_p.z * ray_d.z;
                            }
                            p2[9] = v_gro_p.x;
                            p2[10] = v_gro_p.y;
                            p2[11] = v_gro_p.z;
                            p2[12] = v_opac_p;
                            if constexpr (!kUseRowRs13 && kLinRs) {
                                p2[13] = rs_u_f * v_gro_p.x;
                                p2[14] = rs_u_f * v_gro_p.y;
                                p2[15] = rs_u_f * v_gro_p.z;
                            }
                        }
                    }

                    const bool splat_p1_opt =
                        p1_has_opt &&
                        __any_sync(0xffffffffu,
                                   p1[8] != 0.f || p1[9] != 0.f || p1[10] != 0.f ||
                                   p1[11] != 0.f || p1[12] != 0.f || p1[13] != 0.f);
                    const float red1 = splat_p1_opt ? warp_butterfly_reduce_14_max3(lane, p1)
                                                    : warp_butterfly_reduce_7_max3(lane, p1);

                    float red2 = 0.f;
                    if (__any_sync(0xffffffffu, any_p2)) {
                        if constexpr (kUseRowRs13) {
                            red2 = warp_butterfly_reduce_13_rowrs<!kGlobalShutter && kLinRs>(lane, p2);
                        } else {
                            red2 = warp_butterfly_reduce_16<false>(lane, p2);
                        }
                        if constexpr (!kGlobalShutter && kLinRs) {
                            const float vg_r = __shfl_sync(0xffffffffu, red2, 9u + (lane % 3u));
                            const float vgu_r = __shfl_sync(0xffffffffu, red2, 13u + (lane % 3u));
                            if (lane < 9u && (vg_r != 0.f || vgu_r != 0.f)) {
                                const float oc = (&s_u.st.om[t].x)[lane_col];
                                red2 += vg_r * oc + vgu_r * dr_lane;
                            }
                        }
                    }

                    // Sector-aligned coalesced REDG burst to CompactVjpLine:
                    //   lanes 0..12  -> dst->f[0..12]  (Phase 2: Sectors 0-1)
                    //   lanes 16..22 -> dst->f[16..22] (Phase 1 hot: Sector 2; lane 19 = atomicMax blend_peak)
                    //   lanes 24..29 -> dst->f[24..29] (Phase 1 optional: Sector 3, skipped when !splat_p1_opt)
                    const uint32_t p1_end = splat_p1_opt ? 30u : 23u;
                    const bool is_p2_lane = (lane < 13u);
                    const bool is_p1_lane = (lane >= 16u && lane < p1_end && lane != 23u);
                    if (is_p2_lane || is_p1_lane) {
                        const float out_val = is_p2_lane ? red2 : red1;
                        if (lane == 19u) {
                            if (out_val > 0.f) {
                                atomicMax(reinterpret_cast<int*>(&dst->f[19]), __float_as_int(out_val));
                            }
                        } else if (out_val != 0.f) {
                            gpuAtomicAdd(&dst->f[lane], out_val);
                        }
                    }
                }
            }
        };
        if constexpr (!kGlobalShutter) {
            if (linear_rs) {
                run_loop.template operator()<true>();
            } else {
                run_loop.template operator()<false>();
            }
        } else {
            run_loop.template operator()<false>();
        }

        if constexpr (kUseCv) {
            if (color_variance.enabled() && color_variance.loss_out != nullptr) {
                float local_loss = cv_buf;
#pragma unroll
                for (int offset = 16; offset > 0; offset /= 2) {
                    local_loss += __shfl_down_sync(0xffffffffu, local_loss, offset);
                }
                if (lane == 0u && local_loss != 0.f) {
                    gpuAtomicAdd(color_variance.loss_out, local_loss);
                }
            }
        }
    }
