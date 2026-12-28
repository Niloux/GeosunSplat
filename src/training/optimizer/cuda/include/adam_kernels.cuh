/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "adam_api.h"
#include "training/core/warp_reduce.cuh"
#include "training/effective_rank.cuh"
#include "training/fp16_sr.cuh"
#include "training/joint_adam_codec.cuh"
#include "training/mean_step_scale.cuh"
#include "training/ray_depth_step.cuh"
#include "training/screen_share.cuh"

#include <cstdint>
#include <cuda_fp16.h>
#include <limits>
#include <type_traits>

namespace fast_lfs::optimizer::kernels::adam {

    using geosun::splat::training::fp16_sr::float_to_half_sr_f32;
    using geosun::splat::training::fp16_sr::wrap_angle_pi_f32;

    inline constexpr int kMaxContiguousBatch = 6;

    __device__ __forceinline__ void atomic_min_float_guarded(float* addr, const float val) {
        const float cur = __ldcg(addr);
        if (!(val < cur))
            return;
        unsigned int* const uaddr = reinterpret_cast<unsigned int*>(addr);
        unsigned int old = __float_as_uint(cur);
        while (val < __uint_as_float(old)) {
            const unsigned int assumed = old;
            old = atomicCAS(uaddr, assumed, __float_as_uint(val));
            if (old == assumed)
                break;
        }
    }

    __device__ __forceinline__ void atomic_max_float_guarded(float* addr, const float val) {
        const float cur = __ldcg(addr);
        if (!(val > cur))
            return;
        unsigned int* const uaddr = reinterpret_cast<unsigned int*>(addr);
        unsigned int old = __float_as_uint(cur);
        while (val > __uint_as_float(old)) {
            const unsigned int assumed = old;
            old = atomicCAS(uaddr, assumed, __float_as_uint(val));
            if (old == assumed)
                break;
        }
    }

    __device__ __forceinline__ void warp_expand_aabb(
        float mx, float my, float mz,
        float Mx, float My, float Mz,
        float* __restrict__ chunk_aabb_box) {
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            mx = fminf(mx, __shfl_xor_sync(0xffffffffu, mx, offset));
            my = fminf(my, __shfl_xor_sync(0xffffffffu, my, offset));
            mz = fminf(mz, __shfl_xor_sync(0xffffffffu, mz, offset));
            Mx = fmaxf(Mx, __shfl_xor_sync(0xffffffffu, Mx, offset));
            My = fmaxf(My, __shfl_xor_sync(0xffffffffu, My, offset));
            Mz = fmaxf(Mz, __shfl_xor_sync(0xffffffffu, Mz, offset));
        }
        if ((static_cast<int>(threadIdx.x) & 31) == 0 && mx <= Mx && my <= My && mz <= Mz) {
            atomic_min_float_guarded(chunk_aabb_box + 0, mx);
            atomic_min_float_guarded(chunk_aabb_box + 1, my);
            atomic_min_float_guarded(chunk_aabb_box + 2, mz);
            atomic_max_float_guarded(chunk_aabb_box + 4, Mx);
            atomic_max_float_guarded(chunk_aabb_box + 5, My);
            atomic_max_float_guarded(chunk_aabb_box + 6, Mz);
        }
    }

    __device__ __forceinline__ void warp_expand_max(
        float val,
        float* __restrict__ out_val) {
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            val = fmaxf(val, __shfl_xor_sync(0xffffffffu, val, offset));
        }
        constexpr float kNegMax = -3.402823466e+38f;
        if ((static_cast<int>(threadIdx.x) & 31) == 0 && val > kNegMax) {
            atomic_max_float_guarded(out_val, val);
        }
    }

    struct JointContiguousBatch {
        JointContiguousBatchEntry entries[kMaxContiguousBatch];
    };

    // Non-fused joint Adam step for contiguous [n_prims, n_attr] params.
    // Launched with 256 threads/CTA (8 independent 32-splat warps); each warp owns
    // one joint-bounds row with zero shared memory and zero __syncthreads().
    // Crop-damped rows with zero lr skip the Adam update but still
    // re-encode under the new warp bounds.
    template <typename ParamT, int BITS, int MAX_ATTR = 16>
    __global__ void adam_step_joint_contiguous_cu(
        ParamT* param,
        uint8_t* packed,
        float* bounds, // float4 per 32-splat warp
        const float* param_grad,
        const bool* crop_damping_mask,
        const int crop_damping_mask_size,
        const float cropbox_lr_scale,
        const int n_prims,
        const int n_attr,
        const float lr,
        const float beta1,
        const float beta2,
        const float eps,
        const float bias_correction1_rcp,
        const float bias_correction2_sqrt_rcp,
        float* screen_share_max,
        const int screen_share_n,
        const float screen_share_limit,
        const float screen_share_penalty,
        const uint32_t sr_seed = 0u,
        const int grad_n_prims = -1) {
        using C = geosun::splat::training::joint_adam::DeviceCodec<BITS>;
        constexpr float kInf = 1e30f;
        constexpr int kBS = geosun::splat::training::joint_adam::kBlockSizeDevice;
        static_assert(kBS == 32);

        const int lane = static_cast<int>(threadIdx.x) & 31;
        const int bidx = (static_cast<int>(blockIdx.x) << 3) + (static_cast<int>(threadIdx.x) >> 5);
        if (bidx * kBS >= n_prims || n_attr <= 0) {
            return;
        }
        const int prim = bidx * kBS + lane;
        const bool in_range = prim < n_prims;

        float row_lr = lr;
        bool apply_step = in_range;
        if (in_range && crop_damping_mask != nullptr && prim < crop_damping_mask_size &&
            crop_damping_mask[prim]) {
            if (cropbox_lr_scale == 0.0f)
                apply_step = false;
            else
                row_lr *= cropbox_lr_scale;
        }
        const float4 old_mm = (bounds != nullptr)
                                  ? *reinterpret_cast<const float4*>(bounds + 4 * bidx)
                                  : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

        constexpr int kMaxAttr = MAX_ATTR;
        float us_u[kMaxAttr];
        float us_s[kMaxAttr];
        float local_u_min = kInf, local_u_max = -kInf;
        float local_s_min = kInf, local_s_max = -kInf;
        const int row = in_range ? min(n_attr, kMaxAttr) : 0;
        const float step_size = row_lr * bias_correction1_rcp;
        const float beta1_comp = 1.0f - beta1;
        const float beta2_comp = 1.0f - beta2;

        if (in_range) {
            const bool has_ss = (std::is_same_v<ParamT, float> && screen_share_max != nullptr && prim < screen_share_n);
            const float ss_val = has_ss ? screen_share_max[prim] : 0.0f;
            float ss_scale[3] = {0.0f, 0.0f, 0.0f};
            float ss_smax = 0.0f;
            if constexpr (std::is_same_v<ParamT, float>) {
                if (has_ss && row == 3) {
                    ss_scale[0] = param[static_cast<int64_t>(prim) * 3 + 0];
                    ss_scale[1] = param[static_cast<int64_t>(prim) * 3 + 1];
                    ss_scale[2] = param[static_cast<int64_t>(prim) * 3 + 2];
                    ss_smax = fmaxf(ss_scale[0], fmaxf(ss_scale[1], ss_scale[2]));
                }
            }
#pragma unroll
            for (int i = 0; i < kMaxAttr; ++i) {
                if (i >= row)
                    break;
                const int64_t cell = static_cast<int64_t>(prim) * n_attr + i;
                const float2 mv = C::decode_g1g2(packed, cell, old_mm);
                float m = mv.x;
                float v = mv.y;
                if (apply_step) {
                    float grad = (grad_n_prims < 0 || prim < grad_n_prims)
                                     ? param_grad[static_cast<int64_t>(prim) * n_attr + i]
                                     : 0.0f;
                    float hinge = 0.0f;
                    if (has_ss) {
                        hinge = geosun::splat::training::screen_share_hinge_extra_grad(
                            ss_val, screen_share_limit, screen_share_penalty,
                            mv.y, bias_correction2_sqrt_rcp, eps);
                        if (row == 3 && i < 3) {
                            hinge *= geosun::splat::training::screen_share_hinge_axis_weight(ss_scale[i], ss_smax);
                        }
                    }
                    m = beta1 * mv.x + beta1_comp * (grad + hinge);
                    v = beta2 * mv.y + beta2_comp * grad * grad;
                    const float sqrt_v = (v > 0.0f) ? sqrtf(v) : 0.0f;
                    const float denom = sqrt_v * bias_correction2_sqrt_rcp + eps;
                    const float step_delta = step_size * m / denom;
                    param[cell] -= step_delta;
                    const float2 prim_us = C::g1g2_to_us_with_sqrt(m, sqrt_v);
                    us_u[i] = prim_us.x;
                    us_s[i] = prim_us.y;
                    if (!C::kReserveZeroCode || prim_us.y > 0.0f) {
                        local_u_min = fminf(local_u_min, prim_us.x);
                        local_u_max = fmaxf(local_u_max, prim_us.x);
                        local_s_min = fminf(local_s_min, prim_us.y);
                        local_s_max = fmaxf(local_s_max, prim_us.y);
                    }
                } else {
                    const float2 prim_us = C::g1g2_to_us(m, v);
                    us_u[i] = prim_us.x;
                    us_s[i] = prim_us.y;
                    if (!C::kReserveZeroCode || prim_us.y > 0.0f) {
                        local_u_min = fminf(local_u_min, prim_us.x);
                        local_u_max = fmaxf(local_u_max, prim_us.x);
                        local_s_min = fminf(local_s_min, prim_us.y);
                        local_s_max = fmaxf(local_s_max, prim_us.y);
                    }
                }
            }
            if constexpr (std::is_same_v<ParamT, float>) {
                if (has_ss && row == 3 && apply_step && ss_val > 0.0f) {
                    const int64_t base_cell = static_cast<int64_t>(prim) * 3;
                    const float new_smax = fmaxf(
                        param[base_cell + 0], fmaxf(param[base_cell + 1], param[base_cell + 2]));
                    const float synced_ss = geosun::splat::training::screen_share_after_log_scale_change(
                        ss_val, ss_smax, new_smax);
                    if (synced_ss != ss_val) {
                        screen_share_max[prim] = synced_ss;
                    }
                }
            }
        }

        const float4 red = geosun::splat::core::warp_ops::warp_reduce_min4(
            make_float4(local_u_min, -local_u_max, local_s_min, -local_s_max));
        const float u_min = red.x;
        const float u_max = -red.y;
        const float s_min = red.z;
        const float s_max = -red.w;

        const float4 new_mm = (u_min > u_max)
                                  ? make_float4(0.0f, 0.0f, 0.0f, 0.0f)
                                  : make_float4(u_min, u_max, s_min, s_max);
        if (lane == 0 && bounds != nullptr) {
            *reinterpret_cast<float4*>(bounds + 4 * bidx) = new_mm;
        }
        const float q_inv_u = C::kQMax / fmaxf(new_mm.y - new_mm.x, geosun::splat::training::joint_adam::kEpsDevice);
        const float q_inv_s = C::kSQMax / fmaxf(new_mm.w - new_mm.z, geosun::splat::training::joint_adam::kEpsDevice);

        if (in_range) {
            const int64_t base_cell = static_cast<int64_t>(prim) * n_attr;
            bool encoded_vec4 = false;
            if constexpr (kMaxAttr >= 4) {
                if (n_attr == 4 && row == 4 && ((reinterpret_cast<uintptr_t>(packed) & (BITS == 16 ? 15u : 7u)) == 0u)) {
                    const auto w0 = C::encode_us_sr_word_scaled(base_cell + 0, us_u[0], us_s[0], new_mm.x, new_mm.z, q_inv_u, q_inv_s, sr_seed);
                    const auto w1 = C::encode_us_sr_word_scaled(base_cell + 1, us_u[1], us_s[1], new_mm.x, new_mm.z, q_inv_u, q_inv_s, sr_seed);
                    const auto w2 = C::encode_us_sr_word_scaled(base_cell + 2, us_u[2], us_s[2], new_mm.x, new_mm.z, q_inv_u, q_inv_s, sr_seed);
                    const auto w3 = C::encode_us_sr_word_scaled(base_cell + 3, us_u[3], us_s[3], new_mm.x, new_mm.z, q_inv_u, q_inv_s, sr_seed);
                    if constexpr (BITS == 16) {
                        reinterpret_cast<uint4*>(packed + base_cell * 4)[0] = make_uint4(w0, w1, w2, w3);
                    } else {
                        const uint32_t lo = static_cast<uint32_t>(w0) | (static_cast<uint32_t>(w1) << 16);
                        const uint32_t hi = static_cast<uint32_t>(w2) | (static_cast<uint32_t>(w3) << 16);
                        reinterpret_cast<uint2*>(packed + base_cell * 2)[0] = make_uint2(lo, hi);
                    }
                    encoded_vec4 = true;
                }
            }
            if (!encoded_vec4) {
#pragma unroll
                for (int i = 0; i < kMaxAttr; ++i) {
                    if (i >= row)
                        break;
                    C::encode_us_sr_scaled(packed, base_cell + i,
                                           us_u[i], us_s[i], new_mm.x, new_mm.z, q_inv_u, q_inv_s, sr_seed);
                }
            }
        }
    }

    template <int BITS, bool MEAN_STEP_ENABLED = true>
    __global__ void adam_step_joint_contiguous_batched_cu(
        const __grid_constant__ JointContiguousBatch batch,
        const bool* crop_damping_mask,
        const int crop_damping_mask_size,
        const float cropbox_lr_scale,
        const float beta1,
        const float beta2,
        const float eps,
        const float* mean_step_scale_raw,
        const int mean_step_scale_n,
        const float mean_step_median_extent,
        const bool* mean_step_far_mask,
        const int mean_step_far_mask_n,
        float* screen_share_max,
        const int screen_share_n,
        const float screen_share_limit,
        const float screen_share_penalty,
        const GutRegularizationArgs gut_reg = {},
        const bool flush_only = false) {
        using C = geosun::splat::training::joint_adam::DeviceCodec<BITS>;
        constexpr float kInf = 1e30f;
        constexpr int kBS = geosun::splat::training::joint_adam::kBlockSizeDevice;
        static_assert(kBS == 32);
        constexpr int kMaxAttr = 4;

        const int e = static_cast<int>(blockIdx.y);
        const JointContiguousBatchEntry& ent = batch.entries[e];
        float* const param = ent.param;
        uint8_t* const packed = ent.packed;
        float* const bounds = ent.bounds;
        float* const param_grad = ent.grad;
        const int n_prims = ent.n_prims;
        const int n_attr = ent.n_attr;
        const float lr = ent.lr;
        const float bias_correction1_rcp = ent.bias_correction1_rcp;
        const float bias_correction2_sqrt_rcp = ent.bias_correction2_sqrt_rcp;
        const uint32_t sr_seed = ent.sr_seed;

        const int bidx = (static_cast<int>(blockIdx.x) << 2) + (static_cast<int>(threadIdx.x) >> 5);
        const int chunk256 = bidx >> 3;
        const int warp_in_chunk = bidx & 7;
        const int lane = static_cast<int>(threadIdx.x) & 31;
        if (bidx * kBS >= n_prims || n_attr <= 0) {
            return;
        }
        const bool block_has_bp =
            (gut_reg.active_block_bp == nullptr ||
             ((gut_reg.active_block_bp[chunk256] & static_cast<uint8_t>(1u << warp_in_chunk)) != 0u));
        if (!flush_only && ent.allow_lazy && ent.lazy_step != nullptr && !block_has_bp &&
            !ent.check_grad_for_active &&
            (!ent.apply_screen_share || screen_share_penalty <= 0.0f || screen_share_max == nullptr ||
             (ent.ss_active_block != nullptr && ent.ss_active_block[bidx] == 0u)) &&
            (!ent.apply_gut_dc_reg || n_attr != 3 || gut_reg.dc_weight <= 0.0f ||
             (ent.sh0_oob_block != nullptr && ent.sh0_oob_block[bidx] == 0u))) {
            return;
        }
        const int prim = bidx * kBS + lane;
        const bool in_range = prim < n_prims;

        const int grad_stride = ent.grad_stride > 0 ? ent.grad_stride : n_attr;
        const bool has_bp = (block_has_bp && in_range && gut_reg.blend_peak != nullptr && gut_reg.blend_peak[prim] > 0.0f);
        auto resolve_grad_row = [&]() -> int32_t {
            if (!in_range)
                return -1;
            const int32_t raw = (ent.grad_index_map != nullptr) ? ent.grad_index_map[prim] : prim;
            return (raw >= 0 && (ent.grad_n_prims < 0 || raw < ent.grad_n_prims)) ? raw : -1;
        };
        const int last_step = (ent.lazy_step != nullptr) ? ent.lazy_step[bidx] : (ent.step_count - 1);
        if (flush_only) {
            if (ent.lazy_step == nullptr || last_step >= ent.step_count) {
                return;
            }
        } else if (ent.allow_lazy && ent.lazy_step != nullptr) {
            bool prim_active = has_bp;
            if (in_range) {
                if (!prim_active && ent.apply_screen_share && screen_share_penalty > 0.0f &&
                    screen_share_max != nullptr &&
                    (ent.ss_active_block == nullptr || ent.ss_active_block[bidx] != 0u) &&
                    prim < screen_share_n && screen_share_max[prim] > screen_share_limit) {
                    prim_active = true;
                }
                if (!prim_active && ent.check_grad_for_active && param_grad != nullptr) {
                    const int32_t gr = resolve_grad_row();
                    if (gr >= 0) {
#pragma unroll
                        for (int i = 0; i < kMaxAttr; ++i) {
                            if (i >= n_attr)
                                break;
                            if (param_grad[static_cast<int64_t>(gr) * grad_stride + i] != 0.0f) {
                                prim_active = true;
                            }
                        }
                    }
                }
            }
            if (!__any_sync(0xffffffffu, prim_active)) {
                if (lane == 0 && ent.apply_screen_share && screen_share_penalty > 0.0f &&
                    screen_share_max != nullptr && ent.ss_active_block != nullptr &&
                    ent.ss_active_block[bidx] != 0u) {
                    ent.ss_active_block[bidx] = 0u;
                }
                if (ent.apply_gut_dc_reg && n_attr == 3 && gut_reg.dc_weight > 0.0f) {
                    if (ent.sh0_oob_block != nullptr && ent.sh0_oob_block[bidx] == 0u) {
                        return;
                    }
                    bool dc_active = false;
                    if (in_range) {
                        constexpr float kSh0 = 0.28209479177387814f;
                        const float lo_limit = -0.5f / kSh0;
                        const float hi_limit = (fmaxf(gut_reg.dc_max_rgb, 1.0f) - 0.5f) / kSh0;
                        const float v0 = param[3 * prim + 0];
                        const float v1 = param[3 * prim + 1];
                        const float v2 = param[3 * prim + 2];
                        dc_active = (v0 > hi_limit || v0 < lo_limit ||
                                     v1 > hi_limit || v1 < lo_limit ||
                                     v2 > hi_limit || v2 < lo_limit);
                    }
                    if (!__any_sync(0xffffffffu, dc_active)) {
                        if (lane == 0 && ent.sh0_oob_block != nullptr) {
                            ent.sh0_oob_block[bidx] = 0u;
                        }
                        return;
                    }
                } else {
                    return;
                }
            }
        }

        const bool skip_grad_read =
            (ent.allow_lazy && !ent.check_grad_for_active && gut_reg.blend_peak != nullptr && !has_bp);
        const int32_t grad_row = (!flush_only && param_grad != nullptr && !skip_grad_read)
                                     ? resolve_grad_row()
                                     : -1;

        const int gap = (ent.lazy_step != nullptr)
                            ? max(0, flush_only ? (ent.step_count - last_step) : ((ent.step_count - 1) - last_step))
                            : 0;
        const bool fast_zero_ok = (beta2 > 0.0f && eps <= 1e-14f && bias_correction2_sqrt_rcp >= 1.0f);
        const float inv_bc2 = fast_zero_ok ? (1.0f / bias_correction2_sqrt_rcp) : 0.0f;
        const float rho_step = fast_zero_ok ? (beta1 * rsqrtf(beta2)) : 0.0f;
        const float half_log_b2 = fast_zero_ok ? (0.5f * __logf(beta2)) : 0.0f;
        float catchup_b1 = 1.0f;
        float catchup_b2 = 1.0f;
        float catchup_geom = 0.0f;
        float catchup_rho = 1.0f;
        float catchup_dlog_s = 0.0f;
        float catchup_bc1_rcp = bias_correction1_rcp;
        float catchup_bc2_sqrt_rcp = bias_correction2_sqrt_rcp;
        float catchup_inv_bc2 = inv_bc2;
        if (gap > 0) {
            if ((threadIdx.x & 31) == 0) {
                const float gf = static_cast<float>(gap);
                catchup_b1 = powf(beta1, gf);
                catchup_b2 = powf(beta2, gf);
                const float rho = beta1 * rsqrtf(beta2);
                const float rho_pow = powf(rho, gf);
                const float one_minus_rho = 1.0f - rho;
                catchup_geom = (fabsf(one_minus_rho) > 1e-6f)
                                   ? (rho * (1.0f - rho_pow) / one_minus_rho)
                                   : gf;
                // Evaluate bias correction at the geometric-weight center-of-mass step k_eff
                // across the skipped window [last_step+1, last_step+gap] instead of freezing
                // wake-step t (avoids early-training bias_correction2 overshoot).
                const float j_bar = (gap == 1)
                                        ? 1.0f
                                        : fminf(0.5f * static_cast<float>(gap + 1),
                                                1.0f / fmaxf(one_minus_rho, 1e-6f));
                const float k_eff = fmaxf(1.0f, static_cast<float>(last_step) + j_bar);
                const float bc2_k = fmaxf(1.0f - powf(beta2, k_eff), 1e-12f);
                catchup_bc2_sqrt_rcp = rsqrtf(bc2_k);
                catchup_inv_bc2 = sqrtf(bc2_k);
                catchup_bc1_rcp = 1.0f / fmaxf(1.0f - powf(beta1, k_eff), 1e-12f);
                if (fast_zero_ok) {
                    catchup_rho = rho_pow;
                    catchup_dlog_s = gf * half_log_b2;
                }
            }
            catchup_b1 = __shfl_sync(0xffffffffu, catchup_b1, 0);
            catchup_b2 = __shfl_sync(0xffffffffu, catchup_b2, 0);
            catchup_geom = __shfl_sync(0xffffffffu, catchup_geom, 0);
            catchup_rho = __shfl_sync(0xffffffffu, catchup_rho, 0);
            catchup_dlog_s = __shfl_sync(0xffffffffu, catchup_dlog_s, 0);
            catchup_bc1_rcp = __shfl_sync(0xffffffffu, catchup_bc1_rcp, 0);
            catchup_bc2_sqrt_rcp = __shfl_sync(0xffffffffu, catchup_bc2_sqrt_rcp, 0);
            catchup_inv_bc2 = __shfl_sync(0xffffffffu, catchup_inv_bc2, 0);
        }

        float row_lr = lr;
        bool apply_step = in_range;
        if (in_range && crop_damping_mask != nullptr && prim < crop_damping_mask_size &&
            crop_damping_mask[prim]) {
            if (cropbox_lr_scale == 0.0f)
                apply_step = false;
            else
                row_lr *= cropbox_lr_scale;
        }
        if constexpr (MEAN_STEP_ENABLED) {
            if (ent.apply_mean_step && mean_step_scale_raw != nullptr &&
                mean_step_far_mask != nullptr && prim < mean_step_far_mask_n &&
                mean_step_far_mask[prim]) {
                const int sb = prim * 3;
                if (sb + 2 < mean_step_scale_n) {
                    row_lr *= geosun::splat::training::per_splat_mean_step_ratio(
                        mean_step_scale_raw[sb],
                        mean_step_scale_raw[sb + 1],
                        mean_step_scale_raw[sb + 2],
                        mean_step_median_extent);
                }
            }
        }

        const float4 old_mm = (bounds != nullptr)
                                  ? *reinterpret_cast<const float4*>(bounds + 4 * bidx)
                                  : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const typename C::DecodeScale ds = C::make_decode_scale(old_mm);

        float us_u[kMaxAttr];
        float us_s[kMaxAttr];
        float local_u_min = kInf, local_u_max = -kInf;
        float local_s_min = kInf, local_s_max = -kInf;
        const int row = in_range ? min(n_attr, kMaxAttr) : 0;
        const float step_size = row_lr * bias_correction1_rcp;
        const float catchup_step_size = row_lr * catchup_bc1_rcp;
        const float beta1_comp = 1.0f - beta1;
        const float beta2_comp = 1.0f - beta2;

        typename C::CellWord loaded_words[kMaxAttr];
        if (in_range) {
            const int64_t base_cell = static_cast<int64_t>(prim) * n_attr;
            if (n_attr == 4 && row == 4 && ((reinterpret_cast<uintptr_t>(packed) & (BITS == 16 ? 15u : 7u)) == 0u)) {
                if constexpr (BITS == 16) {
                    const uint4 v = reinterpret_cast<const uint4*>(packed + base_cell * 4)[0];
                    loaded_words[0] = v.x;
                    loaded_words[1] = v.y;
                    loaded_words[2] = v.z;
                    loaded_words[3] = v.w;
                } else {
                    const uint2 v = reinterpret_cast<const uint2*>(packed + base_cell * 2)[0];
                    loaded_words[0] = static_cast<uint16_t>(v.x & 0xffffu);
                    loaded_words[1] = static_cast<uint16_t>(v.x >> 16);
                    loaded_words[2] = static_cast<uint16_t>(v.y & 0xffffu);
                    loaded_words[3] = static_cast<uint16_t>(v.y >> 16);
                }
            } else {
                const auto* const cw = reinterpret_cast<const typename C::CellWord*>(packed) + base_cell;
#pragma unroll
                for (int i = 0; i < kMaxAttr; ++i) {
                    if (i >= row)
                        break;
                    loaded_words[i] = cw[i];
                }
            }
        }

        float local_scale_loss = 0.0f;
        float local_erank_loss = 0.0f;
        float local_dc_loss = 0.0f;
        float local_opacity_loss = 0.0f;
        bool scale_updated = false;
        const bool track_sh0_oob =
            (!flush_only && ent.sh0_oob_block != nullptr &&
             ent.apply_gut_dc_reg && n_attr == 3 && gut_reg.dc_weight > 0.0f);
        const bool cache_sh0_vals =
            in_range && n_attr == 3 &&
            ((!flush_only && ent.apply_gut_dc_reg && gut_reg.dc_weight > 0.0f) ||
             (!flush_only && param_grad != nullptr && ent.clamp_sh0_nonneg) ||
             track_sh0_oob);
        float sh0_val[3] = {0.0f, 0.0f, 0.0f};
        if (cache_sh0_vals) {
            sh0_val[0] = param[3 * prim + 0];
            sh0_val[1] = param[3 * prim + 1];
            sh0_val[2] = param[3 * prim + 2];
        }

        if (in_range) {
            const int64_t base_cell = static_cast<int64_t>(prim) * n_attr;
            const bool has_ss =
                (ent.apply_screen_share && screen_share_max != nullptr && prim < screen_share_n && n_attr == 3);
            const float ss_val = has_ss ? screen_share_max[prim] : 0.0f;
            const bool need_scale_reg = (!flush_only && ent.apply_gut_scale_reg && n_attr == 3 &&
                                         ((gut_reg.blend_peak == nullptr) || has_bp));
            const bool need_dc_reg = (!flush_only && ent.apply_gut_dc_reg && n_attr == 3 && gut_reg.dc_weight > 0.0f);
            float ss_scale[3] = {0.0f, 0.0f, 0.0f};
            float ss_smax = 0.0f;
            if ((has_ss && ss_val > 0.0f) || need_scale_reg) {
                ss_scale[0] = param[3 * prim + 0];
                ss_scale[1] = param[3 * prim + 1];
                ss_scale[2] = param[3 * prim + 2];
                ss_smax = fmaxf(ss_scale[0], fmaxf(ss_scale[1], ss_scale[2]));
            }
            float extra_grad[3] = {0.0f, 0.0f, 0.0f};
            if (need_scale_reg) {
                const float s0 = ss_scale[0];
                const float s1 = ss_scale[1];
                const float s2 = ss_scale[2];
                if (gut_reg.log_scale_weight > 0.0f) {
                    constexpr float kLogScaleRegFloor = -27.631021f; // log(1e-12f), matches MRNF decay floor
                    constexpr float kLogScaleRegMinAxisLogRatio = -3.2188758f; // log(0.04f), matches NormalFlatness 25:1 surfel floor
                    const float axis_floor = fmaxf(kLogScaleRegFloor, ss_smax + kLogScaleRegMinAxisLogRatio);
                    const float coef = gut_reg.log_scale_weight / (3.0f * static_cast<float>(n_prims));
                    if (s0 > axis_floor)
                        extra_grad[0] += coef;
                    if (s1 > axis_floor)
                        extra_grad[1] += coef;
                    if (s2 > axis_floor)
                        extra_grad[2] += coef;
                    if (gut_reg.scale_loss_out != nullptr) {
                        local_scale_loss = coef * fmaxf(s0, axis_floor) +
                                           coef * fmaxf(s1, axis_floor) +
                                           coef * fmaxf(s2, axis_floor);
                    }
                }
                if (gut_reg.erank_weight > 0.0f) {
                    const auto pen = geosun::splat::training::effective_rank_penalty(s0, s1, s2);
                    const float coef = gut_reg.erank_weight / static_cast<float>(n_prims);
                    for (int axis = 0; axis < 3; ++axis)
                        extra_grad[axis] += coef * pen.gradient[axis];
                    if (gut_reg.erank_loss_out != nullptr) {
                        local_erank_loss = coef * pen.value;
                    }
                }
                if (gut_reg.flatten_weight > 0.0f) {
                    const int min_a = (s0 <= s1 && s0 <= s2) ? 0 : (s1 <= s2 ? 1 : 2);
                    const float s_min = (min_a == 0) ? s0 : (min_a == 1 ? s1 : s2);
                    extra_grad[min_a] += gut_reg.flatten_weight * expf(s_min) / static_cast<float>(n_prims);
                }
            }
            if (need_dc_reg) {
                constexpr float kSh0 = 0.28209479177387814f;
                const float lo_limit = -0.5f / kSh0;
                const float hi_limit = (fmaxf(gut_reg.dc_max_rgb, 1.0f) - 0.5f) / kSh0;
                const float dc_scale = 2.0f * gut_reg.dc_weight / 3.0f;
                const float dc_loss_w = (gut_reg.dc_loss_out != nullptr)
                                            ? (gut_reg.dc_weight / (3.0f * static_cast<float>(n_prims)))
                                            : 0.0f;
#pragma unroll
                for (int c = 0; c < 3; ++c) {
                    const float v = sh0_val[c];
                    const float delta = v > hi_limit ? (v - hi_limit) : (v < lo_limit ? (v - lo_limit) : 0.0f);
                    extra_grad[c] += dc_scale * delta;
                    if (gut_reg.dc_loss_out != nullptr) {
                        local_dc_loss += dc_loss_w * delta * delta;
                    }
                }
            }
            if (!flush_only && ent.apply_gut_opacity_reg && n_attr == 1 && gut_reg.opacity_reg_weight > 0.0f) {
                const bool apply_op = (gut_reg.blend_peak == nullptr) || has_bp;
                if (apply_op) {
                    const float x = param[prim];
                    const float sig = 1.0f / (1.0f + expf(-x));
                    const float deriv = (x > 0.0f) ? 0.25f : (sig * (1.0f - sig));
                    const float coef = gut_reg.opacity_reg_weight / static_cast<float>(n_prims);
                    extra_grad[0] += coef * deriv;
                    if (gut_reg.opacity_loss_out != nullptr) {
                        local_opacity_loss = coef * fmaxf(sig, 0.5f + 0.25f * x);
                    }
                }
            }

            const bool do_step = (!flush_only && param_grad != nullptr && apply_step);
            const bool ss_active_prim =
                do_step && has_ss && screen_share_limit > 0.0f && screen_share_limit < 1.0f &&
                screen_share_penalty > 0.0f && ss_val > screen_share_limit;
            const float step_dlog_s = apply_step ? (catchup_dlog_s + (do_step ? half_log_b2 : 0.0f)) : 0.0f;

#pragma unroll
            for (int i = 0; i < kMaxAttr; ++i) {
                if (i >= row)
                    break;
                const int64_t cell = base_cell + i;
                float grad = 0.0f;
                if (!flush_only && param_grad != nullptr) {
                    const float p_pre = (ent.clamp_sh0_nonneg && i < 3) ? (cache_sh0_vals ? sh0_val[i] : param[cell]) : 0.0f;
                    float raw_grad = 0.0f;
                    if (grad_row >= 0) {
                        const int64_t grad_cell = static_cast<int64_t>(grad_row) * grad_stride + i;
                        raw_grad = param_grad[grad_cell];
                        if (ent.zero_grad && raw_grad != 0.0f) {
                            param_grad[grad_cell] = 0.0f;
                        }
                    }
                    if (apply_step) {
                        grad = raw_grad * ent.grad_scale;
                        if (ent.clamp_sh0_nonneg && p_pre < (-0.5f / 0.28209479177387814f)) {
                            grad = 0.0f;
                        }
                        if (i < 3) {
                            grad += extra_grad[i];
                        }
                    }
                }

                const float2 us_in = C::decode_us_word(loaded_words[i], ds);
                float2 prim_us;
                float param_sub = 0.0f;
                if (grad == 0.0f && !ss_active_prim && us_in.y <= 0.0f) {
                    prim_us = make_float2(0.0f, 0.0f);
                } else if (grad == 0.0f && !ss_active_prim && fast_zero_ok &&
                           us_in.y <= 75.0f && (us_in.y + step_dlog_s) >= 22.0f) {
                    float u_cur = us_in.x;
                    if (gap > 0 && apply_step) {
                        if (u_cur != 0.0f) {
                            param_sub += (catchup_step_size * catchup_geom * catchup_inv_bc2) * u_cur;
                        }
                        u_cur *= catchup_rho;
                    }
                    if (do_step) {
                        u_cur *= rho_step;
                        if (u_cur != 0.0f) {
                            param_sub += (step_size * inv_bc2) * u_cur;
                        }
                    }
                    prim_us = make_float2(u_cur, us_in.y + step_dlog_s);
                } else {
                    float m, v, sqrt_v;
                    C::decode_g1g2_from_us(us_in.x, us_in.y, m, v, sqrt_v);
                    if (gap > 0 && apply_step) {
                        if (m != 0.0f) {
                            const float denom_c = sqrt_v * catchup_bc2_sqrt_rcp + eps;
                            param_sub += (catchup_step_size * catchup_geom) * m / denom_c;
                        }
                        m *= catchup_b1;
                        v *= catchup_b2;
                        sqrt_v = (v > 0.0f) ? sqrtf(v) : 0.0f;
                    }
                    if (do_step) {
                        float hinge = 0.0f;
                        if (ss_active_prim) {
                            hinge = geosun::splat::training::screen_share_hinge_extra_grad(
                                ss_val, screen_share_limit, screen_share_penalty,
                                v, bias_correction2_sqrt_rcp, eps);
                            if (has_ss && i < 3) {
                                hinge *= geosun::splat::training::screen_share_hinge_axis_weight(ss_scale[i], ss_smax);
                            }
                        }
                        if (grad != 0.0f || hinge != 0.0f || m != 0.0f || v != 0.0f) {
                            m = beta1 * m + beta1_comp * (grad + hinge);
                            v = beta2 * v + beta2_comp * grad * grad;
                            sqrt_v = (v > 0.0f) ? sqrtf(v) : 0.0f;
                            if (m != 0.0f) {
                                const float denom = sqrt_v * bias_correction2_sqrt_rcp + eps;
                                param_sub += step_size * m / denom;
                            }
                        }
                    }
                    prim_us = C::g1g2_to_us_with_sqrt(m, sqrt_v);
                }
                if (param_sub != 0.0f) {
                    if (cache_sh0_vals && i < 3) {
                        sh0_val[i] -= param_sub;
                        param[cell] = sh0_val[i];
                    } else {
                        param[cell] -= param_sub;
                    }
                    scale_updated = true;
                }
                us_u[i] = prim_us.x;
                us_s[i] = prim_us.y;
                if (!C::kReserveZeroCode || prim_us.y > 0.0f) {
                    local_u_min = fminf(local_u_min, prim_us.x);
                    local_u_max = fmaxf(local_u_max, prim_us.x);
                    local_s_min = fminf(local_s_min, prim_us.y);
                    local_s_max = fmaxf(local_s_max, prim_us.y);
                }
            }
            const bool do_axis_clamp =
                scale_updated && ent.apply_gut_scale_reg && n_attr == 3 &&
                apply_step && gut_reg.min_scale_axis_log_ratio < 0.0f;
            const bool do_ss_sync = (has_ss && scale_updated && ss_val > 0.0f);
            if (do_axis_clamp || do_ss_sync) {
                const float ns0 = param[base_cell + 0];
                const float ns1 = param[base_cell + 1];
                const float ns2 = param[base_cell + 2];
                const float ns_max = fmaxf(ns0, fmaxf(ns1, ns2));
                if (do_axis_clamp) {
                    const float ns_floor = ns_max + gut_reg.min_scale_axis_log_ratio;
                    if (ns0 < ns_floor)
                        param[base_cell + 0] = ns_floor;
                    if (ns1 < ns_floor)
                        param[base_cell + 1] = ns_floor;
                    if (ns2 < ns_floor)
                        param[base_cell + 2] = ns_floor;
                }
                if (do_ss_sync) {
                    const float synced_ss = geosun::splat::training::screen_share_after_log_scale_change(
                        ss_val, ss_smax, ns_max);
                    if (synced_ss != ss_val) {
                        screen_share_max[prim] = synced_ss;
                    }
                }
            }
        }

        if (!flush_only) {
            if (ent.apply_gut_scale_reg && n_attr == 3) {
                if (gut_reg.scale_loss_out != nullptr && gut_reg.log_scale_weight > 0.0f) {
                    const float warp_sum = geosun::splat::core::warp_ops::warp_reduce_sum(local_scale_loss);
                    if (lane == 0 && warp_sum != 0.0f) {
                        atomicAdd(gut_reg.scale_loss_out, warp_sum);
                    }
                }
                if (gut_reg.erank_loss_out != nullptr && gut_reg.erank_weight > 0.0f) {
                    const float warp_sum = geosun::splat::core::warp_ops::warp_reduce_sum(local_erank_loss);
                    if (lane == 0 && warp_sum != 0.0f) {
                        atomicAdd(gut_reg.erank_loss_out, warp_sum);
                    }
                }
            }
            if (ent.apply_gut_dc_reg && n_attr == 3 &&
                gut_reg.dc_loss_out != nullptr && gut_reg.dc_weight > 0.0f) {
                const float warp_sum = geosun::splat::core::warp_ops::warp_reduce_sum(local_dc_loss);
                if (lane == 0 && warp_sum != 0.0f) {
                    atomicAdd(gut_reg.dc_loss_out, warp_sum);
                }
            }
            if (ent.apply_gut_opacity_reg && n_attr == 1 &&
                gut_reg.opacity_loss_out != nullptr && gut_reg.opacity_reg_weight > 0.0f) {
                const float warp_sum = geosun::splat::core::warp_ops::warp_reduce_sum(local_opacity_loss);
                if (lane == 0 && warp_sum != 0.0f) {
                    atomicAdd(gut_reg.opacity_loss_out, warp_sum);
                }
            }
        }

        if (track_sh0_oob) {
            bool still_oob = false;
            if (in_range) {
                constexpr float kSh0 = 0.28209479177387814f;
                const float lo_limit = -0.5f / kSh0;
                const float hi_limit = (fmaxf(gut_reg.dc_max_rgb, 1.0f) - 0.5f) / kSh0;
                const float v0 = sh0_val[0];
                const float v1 = sh0_val[1];
                const float v2 = sh0_val[2];
                still_oob = (v0 > hi_limit || v0 < lo_limit ||
                             v1 > hi_limit || v1 < lo_limit ||
                             v2 > hi_limit || v2 < lo_limit);
            }
            const bool any_oob = (__any_sync(0xffffffffu, still_oob) != 0);
            if (lane == 0) {
                ent.sh0_oob_block[bidx] = any_oob ? 1u : 0u;
            }
        }

        if (ent.chunk_aabb != nullptr && n_attr == 3) {
            if (__any_sync(0xffffffffu, scale_updated)) {
                constexpr float kAabbMax = 3.402823466e+38f;
                float mx = kAabbMax, my = kAabbMax, mz = kAabbMax;
                float Mx = -kAabbMax, My = -kAabbMax, Mz = -kAabbMax;
                if (in_range && scale_updated) {
                    const float px = param[static_cast<int64_t>(prim) * 3 + 0];
                    const float py = param[static_cast<int64_t>(prim) * 3 + 1];
                    const float pz = param[static_cast<int64_t>(prim) * 3 + 2];
                    if (isfinite(px) && isfinite(py) && isfinite(pz)) {
                        mx = Mx = px;
                        my = My = py;
                        mz = Mz = pz;
                    }
                }
                warp_expand_aabb(mx, my, mz, Mx, My, Mz,
                                 ent.chunk_aabb + static_cast<size_t>(chunk256) * 8u);
            }
        }

        if (ent.chunk_max_log_scale != nullptr && n_attr == 3) {
            if (__any_sync(0xffffffffu, scale_updated)) {
                constexpr float kNegMax = -3.402823466e+38f;
                float smax = kNegMax;
                if (in_range && scale_updated) {
                    const float s0 = param[static_cast<int64_t>(prim) * 3 + 0];
                    const float s1 = param[static_cast<int64_t>(prim) * 3 + 1];
                    const float s2 = param[static_cast<int64_t>(prim) * 3 + 2];
                    if (!isnan(s0)) smax = fmaxf(smax, s0);
                    if (!isnan(s1)) smax = fmaxf(smax, s1);
                    if (!isnan(s2)) smax = fmaxf(smax, s2);
                }
                warp_expand_max(smax, ent.chunk_max_log_scale + chunk256);
            }
        }

        const float4 red = geosun::splat::core::warp_ops::warp_reduce_min4(
            make_float4(local_u_min, -local_u_max, local_s_min, -local_s_max));
        const float u_min = red.x;
        const float u_max = -red.y;
        const float s_min = red.z;
        const float s_max = -red.w;

        const bool all_zero = (u_min > u_max);
        const bool old_is_zero =
            (old_mm.x == 0.0f && old_mm.y == 0.0f && old_mm.z == 0.0f && old_mm.w == 0.0f);
        // Bounds hysteresis: retain existing warp bounds while all live values remain inside
        // and neither range has shrunk by >2x, eliminating redundant bounds writes and
        // re-quantization drift on unchanged/frozen lanes.
        bool keep_bounds = false;
        if (all_zero) {
            keep_bounds = old_is_zero;
        } else if (!old_is_zero && old_mm.x <= old_mm.y && old_mm.z <= old_mm.w) {
            const bool inside =
                (u_min >= old_mm.x && u_max <= old_mm.y && s_min >= old_mm.z && s_max <= old_mm.w);
            const bool u_tight_enough =
                (old_mm.y - old_mm.x) <= 2.0f * fmaxf(u_max - u_min, 1e-2f);
            const bool s_tight_enough =
                (old_mm.w - old_mm.z) <= 2.0f * fmaxf(s_max - s_min, 0.25f);
            keep_bounds = inside && u_tight_enough && s_tight_enough;
        }
        const float4 new_mm = keep_bounds
                                  ? old_mm
                                  : (all_zero
                                         ? make_float4(0.0f, 0.0f, 0.0f, 0.0f)
                                         : make_float4(u_min, u_max, s_min, s_max));
        if (lane == 0) {
            if (bounds != nullptr && !keep_bounds) {
                *reinterpret_cast<float4*>(bounds + 4 * bidx) = new_mm;
            }
            if (ent.lazy_step != nullptr) {
                ent.lazy_step[bidx] = ent.step_count;
            }
        }
        const float q_inv_u = C::kQMax / fmaxf(new_mm.y - new_mm.x, geosun::splat::training::joint_adam::kEpsDevice);
        const float q_inv_s = C::kSQMax / fmaxf(new_mm.w - new_mm.z, geosun::splat::training::joint_adam::kEpsDevice);

        if (in_range && !(keep_bounds && !apply_step)) {
            const int64_t base_cell = static_cast<int64_t>(prim) * n_attr;
            bool encoded_vec4 = false;
            if constexpr (kMaxAttr >= 4) {
                if (n_attr == 4 && row == 4 && ((reinterpret_cast<uintptr_t>(packed) & (BITS == 16 ? 15u : 7u)) == 0u)) {
                    const auto w0 = C::encode_us_sr_word_scaled(base_cell + 0, us_u[0], us_s[0], new_mm.x, new_mm.z, q_inv_u, q_inv_s, sr_seed);
                    const auto w1 = C::encode_us_sr_word_scaled(base_cell + 1, us_u[1], us_s[1], new_mm.x, new_mm.z, q_inv_u, q_inv_s, sr_seed);
                    const auto w2 = C::encode_us_sr_word_scaled(base_cell + 2, us_u[2], us_s[2], new_mm.x, new_mm.z, q_inv_u, q_inv_s, sr_seed);
                    const auto w3 = C::encode_us_sr_word_scaled(base_cell + 3, us_u[3], us_s[3], new_mm.x, new_mm.z, q_inv_u, q_inv_s, sr_seed);
                    if (w0 != loaded_words[0] || w1 != loaded_words[1] ||
                        w2 != loaded_words[2] || w3 != loaded_words[3]) {
                        if constexpr (BITS == 16) {
                            reinterpret_cast<uint4*>(packed + base_cell * 4)[0] = make_uint4(w0, w1, w2, w3);
                        } else {
                            const uint32_t lo = static_cast<uint32_t>(w0) | (static_cast<uint32_t>(w1) << 16);
                            const uint32_t hi = static_cast<uint32_t>(w2) | (static_cast<uint32_t>(w3) << 16);
                            reinterpret_cast<uint2*>(packed + base_cell * 2)[0] = make_uint2(lo, hi);
                        }
                    }
                    encoded_vec4 = true;
                }
            }
            if (!encoded_vec4) {
                auto* const cw = reinterpret_cast<typename C::CellWord*>(packed) + base_cell;
#pragma unroll
                for (int i = 0; i < kMaxAttr; ++i) {
                    if (i >= row)
                        break;
                    const auto w = C::encode_us_sr_word_scaled(
                        base_cell + i, us_u[i], us_s[i], new_mm.x, new_mm.z, q_inv_u, q_inv_s, sr_seed);
                    if (w != loaded_words[i]) {
                        cw[i] = w;
                    }
                }
            }
        }
    }

    __global__ void ray_depth_propose_cu(const RayDepthStepArgs args) {
        namespace rd = geosun::splat::training::ray_depth;
        if (args.active_block_bp != nullptr &&
            ((args.active_block_bp[blockIdx.x] & static_cast<uint8_t>(1u << (threadIdx.x >> 5))) == 0u))
            return;
        const int prim = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
        if (prim >= args.n)
            return;
        const float* grad_ptr = nullptr;
        if (args.means_grad_index_map != nullptr) {
            const int32_t vid = args.means_grad_index_map[prim];
            if (vid < 0) {
                args.proposals[prim] = rd::kNotObserved;
                return;
            }
            grad_ptr = args.means_grad + static_cast<int64_t>(vid) * args.means_grad_stride;
        } else {
            grad_ptr = args.means_grad + static_cast<int64_t>(prim) * args.means_grad_stride;
        }
        const int64_t b3 = static_cast<int64_t>(prim) * 3;
        const float lr_scale = rd::row_lr_scale(
            static_cast<unsigned>(prim),
            args.crop_damping_mask, args.crop_damping_mask_size, args.cropbox_lr_scale);
        float row_mean_lr = args.mean_lr * lr_scale;
        if (args.mean_step_far_mask != nullptr && prim < args.mean_step_far_mask_n &&
            args.mean_step_far_mask[prim]) {
            row_mean_lr *= geosun::splat::training::per_splat_mean_step_ratio(
                args.log_scales[b3], args.log_scales[b3 + 1], args.log_scales[b3 + 2],
                args.mean_step_median_extent);
        }
        const auto p = rd::propose(args.state + static_cast<int64_t>(prim) * rd::kStateStride,
                                   args.means + b3, args.log_scales + b3,
                                   args.rotations + static_cast<int64_t>(prim) * 4, args.camera,
                                   grad_ptr, args.lr * lr_scale,
                                   rd::kSidewaysSteps * row_mean_lr);
        args.proposals[prim] = p.bperp2 >= 0.0f ? p.dt : rd::kNotObserved;
    }

    __global__ void ray_depth_commit_cu(const RayDepthStepArgs args) {
        namespace rd = geosun::splat::training::ray_depth;
        if (args.active_block_bp != nullptr &&
            ((args.active_block_bp[blockIdx.x] & static_cast<uint8_t>(1u << (threadIdx.x >> 5))) == 0u))
            return;
        const int prim = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
        if (prim >= args.n)
            return;
        const float dt = args.proposals[prim];
        const int64_t b3 = static_cast<int64_t>(prim) * 3;
        const bool observed = (dt != rd::kNotObserved);
        rd::commit(args.state + static_cast<int64_t>(prim) * rd::kStateStride, args.means + b3,
                   args.log_scales + b3, args.camera, dt, observed, args.far_limit);
        if (args.chunk_aabb != nullptr && observed && dt != 0.0f) {
            const float px = args.means[b3 + 0];
            const float py = args.means[b3 + 1];
            const float pz = args.means[b3 + 2];
            if (isfinite(px) && isfinite(py) && isfinite(pz)) {
                float* const box = args.chunk_aabb + static_cast<size_t>(blockIdx.x) * 8u;
                atomic_min_float_guarded(box + 0, px);
                atomic_min_float_guarded(box + 1, py);
                atomic_min_float_guarded(box + 2, pz);
                atomic_max_float_guarded(box + 4, px);
                atomic_max_float_guarded(box + 5, py);
                atomic_max_float_guarded(box + 6, pz);
            }
        }
        if (args.chunk_max_log_scale != nullptr && observed && dt != 0.0f) {
            const float s0 = args.log_scales[b3 + 0];
            const float s1 = args.log_scales[b3 + 1];
            const float s2 = args.log_scales[b3 + 2];
            constexpr float kNegMax = -3.402823466e+38f;
            float smax = kNegMax;
            if (!isnan(s0)) smax = fmaxf(smax, s0);
            if (!isnan(s1)) smax = fmaxf(smax, s1);
            if (!isnan(s2)) smax = fmaxf(smax, s2);
            if (smax > kNegMax) {
                atomic_max_float_guarded(args.chunk_max_log_scale + blockIdx.x, smax);
            }
        }
    }

    // Expand block bounds to include (u,log_s)=(0,0) so encode_us(0,0) is
    // representable. Raw zero codes under bounds that exclude 0 decode to the
    // block minimum, not (m,v)=(0,0).
    __device__ __forceinline__ float4 joint_expand_bounds_include_zero(const float4 mm) {
        return make_float4(fminf(mm.x, 0.0f), fmaxf(mm.y, 0.0f),
                           fminf(mm.z, 0.0f), fmaxf(mm.w, 0.0f));
    }

    __device__ __forceinline__ bool joint_bounds_equal(const float4 a, const float4 b) {
        return a.x == b.x && a.y == b.y && a.z == b.z && a.w == b.w;
    }

    __global__ void joint_encode_zero_mark_cu(
        uint8_t* flags,
        uint8_t* block_touched,
        const int64_t* indices,
        const int n_indices,
        const int n_prims) {
        const int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= n_indices)
            return;
        const int64_t prim = indices[idx];
        if (prim < 0 || prim >= static_cast<int64_t>(n_prims))
            return;
        flags[prim] = 1;
        const int bidx = static_cast<int>(prim / geosun::splat::training::joint_adam::kBlockSizeDevice);
        const unsigned int word = static_cast<unsigned int>(bidx) >> 2;
        const unsigned int shift = (static_cast<unsigned int>(bidx) & 3u) * 8u;
        atomicOr(reinterpret_cast<unsigned int*>(block_touched) + word, 1u << shift);
    }

    // Each warp owns one 32-splat bounds block; each lane owns primitive p = bidx * 32 + lane.
    template <int BITS>
    __global__ void joint_encode_zero_rows_cu(
        uint8_t* packed,
        float* bounds,
        const uint8_t* flags,
        const uint8_t* block_touched,
        const int n_attr,
        const int n_prims) {
        using C = geosun::splat::training::joint_adam::DeviceCodec<BITS>;
        constexpr int kBS = geosun::splat::training::joint_adam::kBlockSizeDevice;
        static_assert(kBS == 32);
        const int lane = static_cast<int>(threadIdx.x) & 31;
        const int bidx = (static_cast<int>(blockIdx.x) << 3) + (static_cast<int>(threadIdx.x) >> 5);
        if (bidx * kBS >= n_prims || !block_touched[bidx])
            return;

        const int p = bidx * kBS + lane;
        const bool valid = p < n_prims;

        if constexpr (C::kReserveZeroCode) {
            // Reserved code 0 decodes to exact (m=0, v=0) under any warp bounds;
            // zeroing flagged rows never widens bounds or disturbs active neighbors.
            if (valid && flags[p] != 0) {
                auto* const cw = reinterpret_cast<typename C::CellWord*>(packed) + static_cast<int64_t>(p) * n_attr;
                for (int a = 0; a < n_attr; ++a) {
                    cw[a] = static_cast<typename C::CellWord>(0u);
                }
            }
            return;
        }

        const float4 old_mm = *reinterpret_cast<const float4*>(bounds + 4 * bidx);
        const float4 new_mm = joint_expand_bounds_include_zero(old_mm);

        if (valid) {
            if (flags[p] != 0) {
                for (int a = 0; a < n_attr; ++a) {
                    const int64_t cell = static_cast<int64_t>(p) * n_attr + a;
                    C::encode_us(packed, cell, 0.0f, 0.0f, new_mm);
                }
            } else if (!joint_bounds_equal(old_mm, new_mm)) {
                for (int a = 0; a < n_attr; ++a) {
                    const int64_t cell = static_cast<int64_t>(p) * n_attr + a;
                    const float2 us = C::decode_us(packed, cell, old_mm);
                    C::encode_us(packed, cell, us.x, us.y, new_mm);
                }
            }
        }
        __syncwarp();
        if (lane == 0) {
            *reinterpret_cast<float4*>(bounds + 4 * bidx) = new_mm;
        }
    }

    // After raw gather of packed codes across blocks, compute exact 32-splat warp bounds covering
    // all rows (existing tail rows + newly gathered rows) and re-encode each row under its
    // destination warp bounds.
    template <int BITS>
    __global__ void joint_transcode_gathered_rows_cu(
        uint8_t* packed,
        float* bounds,
        const int64_t* indices,
        const int n_new,
        const int old_N,
        const int n_attr,
        const int start_bidx,
        const int num_blocks) {
        using C = geosun::splat::training::joint_adam::DeviceCodec<BITS>;
        constexpr int kBS = geosun::splat::training::joint_adam::kBlockSizeDevice;
        static_assert(kBS == 32);
        constexpr float kInf = 3.402823466e+38f;
        const int local_w = (static_cast<int>(blockIdx.x) << 3) + (static_cast<int>(threadIdx.x) >> 5);
        if (local_w >= num_blocks)
            return;
        const int bidx = start_bidx + local_w;
        const int lane = static_cast<int>(threadIdx.x) & 31;
        const int new_N = old_N + n_new;
        const int p = bidx * kBS + lane;
        const bool in_range = (p < new_N);

        float4 row_mm = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        bool valid_row = false;
        if (in_range) {
            if (p < old_N) {
                row_mm = *reinterpret_cast<const float4*>(bounds + 4 * bidx);
                valid_row = true;
            } else {
                const int64_t src = indices[p - old_N];
                if (src >= 0 && src < old_N) {
                    row_mm = *reinterpret_cast<const float4*>(bounds + 4 * static_cast<int>(src / kBS));
                    valid_row = true;
                }
            }
        }

        float local_u_min = kInf, local_u_max = -kInf;
        float local_s_min = kInf, local_s_max = -kInf;
        if (valid_row) {
            const int64_t base_cell = static_cast<int64_t>(p) * n_attr;
            for (int a = 0; a < n_attr; ++a) {
                const float2 us = C::decode_us(packed, base_cell + a, row_mm);
                if (!C::kReserveZeroCode || us.y > 0.0f) {
                    local_u_min = fminf(local_u_min, us.x);
                    local_u_max = fmaxf(local_u_max, us.x);
                    local_s_min = fminf(local_s_min, us.y);
                    local_s_max = fmaxf(local_s_max, us.y);
                }
            }
        }

        const float4 red = geosun::splat::core::warp_ops::warp_reduce_min4(
            make_float4(local_u_min, -local_u_max, local_s_min, -local_s_max));
        const float u_min = red.x;
        const float u_max = -red.y;
        const float s_min = red.z;
        const float s_max = -red.w;

        const float4 new_mm = (u_min > u_max)
                                  ? make_float4(0.0f, 0.0f, 0.0f, 0.0f)
                                  : make_float4(u_min, u_max, s_min, s_max);

        if (valid_row && !joint_bounds_equal(row_mm, new_mm)) {
            const int64_t base_cell = static_cast<int64_t>(p) * n_attr;
            for (int a = 0; a < n_attr; ++a) {
                const float2 us = C::decode_us(packed, base_cell + a, row_mm);
                C::encode_us(packed, base_cell + a, us.x, us.y, new_mm);
            }
        }
        __syncwarp();
        if (lane == 0) {
            *reinterpret_cast<float4*>(bounds + 4 * bidx) = new_mm;
        }
    }

    template <int BITS>
    __global__ void joint_encode_zero_rows_range_cu(
        uint8_t* packed,
        float* bounds,
        const int start_prim,
        const int end_prim,
        const int n_attr,
        const int n_prims,
        const int b_start,
        const int num_blocks) {
        using C = geosun::splat::training::joint_adam::DeviceCodec<BITS>;
        constexpr int kBS = geosun::splat::training::joint_adam::kBlockSizeDevice;
        static_assert(kBS == 32);
        const int local_w = (static_cast<int>(blockIdx.x) << 3) + (static_cast<int>(threadIdx.x) >> 5);
        if (local_w >= num_blocks)
            return;
        const int bidx = b_start + local_w;
        const int lane = static_cast<int>(threadIdx.x) & 31;
        const int p = bidx * kBS + lane;
        if (bidx * kBS >= end_prim)
            return;

        if constexpr (C::kReserveZeroCode) {
            if (p < n_prims && p >= start_prim && p < end_prim) {
                auto* const cw = reinterpret_cast<typename C::CellWord*>(packed) + static_cast<int64_t>(p) * n_attr;
                for (int a = 0; a < n_attr; ++a) {
                    cw[a] = static_cast<typename C::CellWord>(0u);
                }
            }
            return;
        }

        const float4 old_mm = *reinterpret_cast<const float4*>(bounds + 4 * bidx);
        const float4 new_mm = joint_expand_bounds_include_zero(old_mm);
        if (old_mm.x == 0.0f && old_mm.y == 0.0f && old_mm.z == 0.0f && old_mm.w == 0.0f &&
            joint_bounds_equal(old_mm, new_mm)) {
            return;
        }
        const bool valid = p < n_prims;
        const bool is_new = (p >= start_prim && p < end_prim);
        if (valid) {
            if (is_new) {
                for (int a = 0; a < n_attr; ++a) {
                    C::encode_us(packed, static_cast<int64_t>(p) * n_attr + a, 0.0f, 0.0f, new_mm);
                }
            } else if (!joint_bounds_equal(old_mm, new_mm)) {
                for (int a = 0; a < n_attr; ++a) {
                    const int64_t cell = static_cast<int64_t>(p) * n_attr + a;
                    const float2 us = C::decode_us(packed, cell, old_mm);
                    C::encode_us(packed, cell, us.x, us.y, new_mm);
                }
            }
        }
        __syncwarp();
        if (lane == 0) {
            *reinterpret_cast<float4*>(bounds + 4 * bidx) = new_mm;
        }
    }

} // namespace fast_lfs::optimizer::kernels::adam
