/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "adam_api.h"
#include "training/core/warp_reduce.cuh"
#include "training/fp16_sr.cuh"
#include "training/joint_adam_codec.cuh"
#include "utils.h"

#include <cmath>
#include <cstdint>
#include <cuda_fp16.h>
#include <stdexcept>

namespace fast_lfs::optimizer {

    namespace {
        constexpr int kSbMaxLobes = 8;
        constexpr int kSbParamsPerLobe = 6;
        constexpr float kSbSoftplusBeta = 6.931471805599453f; // 10 * ln(2)
        constexpr float kSbMinRawRgb = -0.75f;
        constexpr float kSbMaxRawRgb = 1.25f;

        __device__ __forceinline__ float sb_wrap_angle_pi(const float x) {
            return geosun::splat::training::fp16_sr::wrap_angle_pi_f32(x);
        }

        __device__ __forceinline__ __half sb_float_to_half_sr(
            const float x,
            const std::uint32_t seed,
            const std::int64_t cell_id) {
            return geosun::splat::training::fp16_sr::float_to_half_sr_f32(x, seed, cell_id);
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

        __device__ __forceinline__ void sb_softplus_val_and_deriv(const float x, float& val, float& deriv) {
            const float z = x * kSbSoftplusBeta;
            if (z > 20.0f) {
                val = x;
                deriv = 1.0f;
                return;
            }
            const float ez = expf(z);
            val = log1pf(ez) * (1.0f / kSbSoftplusBeta);
            deriv = (z < -20.0f) ? ez : (ez / (1.0f + ez));
        }

        template <int BITS, int MAX_LOBES>
        __global__ void __launch_bounds__(256, 2) adam_step_sb_joint_from_color_cu(
            __half* __restrict__ sb_params,
            std::uint8_t* __restrict__ packed,
            float* __restrict__ bounds,
            std::int32_t* __restrict__ lazy_step,
            const float* __restrict__ v_colors,
            const float* __restrict__ dirs,
            float* __restrict__ v_means,
            const int color_stride,
            const bool* __restrict__ crop_damping_mask,
            const int crop_damping_mask_size,
            const float cropbox_lr_scale,
            const int n_prims,
            const int sb_lobes,
            const float lr,
            const float beta1,
            const float beta2,
            const float eps,
            const float bias_correction1_rcp,
            const float bias_correction2_sqrt_rcp,
            const float min_beta,
            const float max_beta,
            const float color_decay,
            const float chroma_decay,
            const float* __restrict__ blend_peak,
            const int step_count,
            const bool allow_lazy,
            const bool flush_only,
            const std::uint32_t sr_seed,
            const std::int32_t* __restrict__ gid_to_vis,
            const bool trust_blend_peak,
            const std::uint8_t* __restrict__ active_block_bp,
            const int v_means_stride) {
            using C = geosun::splat::training::joint_adam::DeviceCodec<BITS>;
            constexpr int kBS = geosun::splat::training::joint_adam::kBlockSizeDevice;
            static_assert(kBS == 32);
            constexpr int kMaxAttr = MAX_LOBES * kSbParamsPerLobe;
            constexpr float kInf = 1e30f;
            constexpr float kLn2 = 0.6931471805599453f;
            constexpr float kLog2_1e_3 = -9.965784284662087f;

            const int bidx = (static_cast<int>(blockIdx.x) << 2) + (static_cast<int>(threadIdx.x) >> 5);
            const int chunk256 = bidx >> 3;
            const int warp_in_chunk = bidx & 7;
            const int lane = static_cast<int>(threadIdx.x) & 31;
            if (bidx * kBS >= n_prims || sb_lobes <= 0 || sb_lobes > MAX_LOBES) {
                return;
            }
            if (!flush_only && allow_lazy && lazy_step != nullptr && trust_blend_peak &&
                blend_peak != nullptr && active_block_bp != nullptr &&
                ((active_block_bp[chunk256] & static_cast<std::uint8_t>(1u << warp_in_chunk)) == 0u)) {
                return;
            }
            const int prim = bidx * kBS + lane;
            const bool in_range = prim < n_prims;
            const int n_attr = (MAX_LOBES == 2 && sb_lobes == 2)
                                   ? (2 * kSbParamsPerLobe)
                                   : (sb_lobes * kSbParamsPerLobe);
            const bool has_bp = (in_range && blend_peak != nullptr && blend_peak[prim] > 0.0f);
            auto resolve_vid = [&]() -> std::int32_t {
                if (!in_range)
                    return -1;
                return (gid_to_vis != nullptr) ? gid_to_vis[prim] : prim;
            };

            const int last_step = (lazy_step != nullptr) ? lazy_step[bidx] : (step_count - 1);
            if (flush_only) {
                if (lazy_step == nullptr || last_step >= step_count) {
                    return;
                }
            } else if (allow_lazy && lazy_step != nullptr) {
                bool prim_active = false;
                if (in_range) {
                    if (trust_blend_peak && blend_peak != nullptr) {
                        prim_active = has_bp;
                    } else {
                        if ((color_decay > 0.0f || chroma_decay > 0.0f) &&
                            (blend_peak == nullptr || has_bp)) {
                            prim_active = true;
                        }
                        if (!prim_active && v_colors != nullptr) {
                            const std::int32_t vid_check = resolve_vid();
                            if (vid_check >= 0) {
                                const float* const vc = v_colors + static_cast<int64_t>(vid_check) * color_stride;
                                prim_active = (vc[0] != 0.0f || vc[1] != 0.0f || vc[2] != 0.0f);
                            }
                        }
                    }
                }
                if (!__any_sync(0xffffffffu, prim_active)) {
                    return;
                }
            }

            const int32_t vid = (!flush_only && !(trust_blend_peak && blend_peak != nullptr && !has_bp))
                                    ? resolve_vid()
                                    : -1;

            // Block-uniform catchup coefficients: compute once per warp in lane 0 and broadcast.
            const int gap = (lazy_step != nullptr)
                                ? max(0, flush_only ? (step_count - last_step) : ((step_count - 1) - last_step))
                                : 0;
            float catchup_b1 = 1.0f;
            float catchup_b2 = 1.0f;
            float catchup_geom = 0.0f;
            float catchup_bc1_rcp = bias_correction1_rcp;
            float catchup_bc2_sqrt_rcp = bias_correction2_sqrt_rcp;
            if (gap > 0) {
                if ((threadIdx.x & 31) == 0) {
                    const float gf = static_cast<float>(gap);
                    catchup_b1 = powf(beta1, gf);
                    catchup_b2 = powf(beta2, gf);
                    const float rho = beta1 * rsqrtf(beta2);
                    const float one_minus_rho = 1.0f - rho;
                    catchup_geom = (fabsf(one_minus_rho) > 1e-6f)
                                       ? (rho * (1.0f - powf(rho, gf)) / one_minus_rho)
                                       : gf;
                    const float j_bar = (gap == 1)
                                            ? 1.0f
                                            : fminf(0.5f * static_cast<float>(gap + 1),
                                                    1.0f / fmaxf(one_minus_rho, 1e-6f));
                    const float k_eff = fmaxf(1.0f, static_cast<float>(last_step) + j_bar);
                    catchup_bc2_sqrt_rcp = rsqrtf(fmaxf(1.0f - powf(beta2, k_eff), 1e-12f));
                    catchup_bc1_rcp = 1.0f / fmaxf(1.0f - powf(beta1, k_eff), 1e-12f);
                }
                catchup_b1 = __shfl_sync(0xffffffffu, catchup_b1, 0);
                catchup_b2 = __shfl_sync(0xffffffffu, catchup_b2, 0);
                catchup_geom = __shfl_sync(0xffffffffu, catchup_geom, 0);
                catchup_bc1_rcp = __shfl_sync(0xffffffffu, catchup_bc1_rcp, 0);
                catchup_bc2_sqrt_rcp = __shfl_sync(0xffffffffu, catchup_bc2_sqrt_rcp, 0);
            }

            float g_sb[kMaxAttr];
            float us_s[kMaxAttr];
#pragma unroll
            for (int k = 0; k < kMaxAttr; ++k) {
                g_sb[k] = 0.0f;
            }

            if (in_range && !flush_only && vid >= 0 && v_colors != nullptr && dirs != nullptr) {
                const float* const vc = v_colors + static_cast<int64_t>(vid) * color_stride;
                const float vr = vc[0];
                const float vg = vc[1];
                const float vb = vc[2];
                if (vr != 0.0f || vg != 0.0f || vb != 0.0f) {
                    const float dx = dirs[static_cast<int64_t>(vid) * 3 + 0];
                    const float dy = dirs[static_cast<int64_t>(vid) * 3 + 1];
                    const float dz = dirs[static_cast<int64_t>(vid) * 3 + 2];
                    const float dir_sq = dx * dx + dy * dy + dz * dz;
                    if (dir_sq > 1e-12f) {
                        const float inv_len = rsqrtf(dir_sq);
                        const float vx = dx * inv_len;
                        const float vy = dy * inv_len;
                        const float vz = dz * inv_len;

                        const __half* const row = sb_params + static_cast<int64_t>(prim) * n_attr;
                        float g_vx = 0.0f;
                        float g_vy = 0.0f;
                        float g_vz = 0.0f;

                        const auto eval_lobe_vals = [&](const int off,
                                                        const float r_raw, const float g_raw, const float b_raw,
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
                            const float log2_cos = log2f(cos_sim);
                            const float w = exp2f(exponent * log2_cos);

                            float ar, dar, ag, dag, ab, dab;
                            sb_softplus_val_and_deriv(r_raw, ar, dar);
                            sb_softplus_val_and_deriv(g_raw, ag, dag);
                            sb_softplus_val_and_deriv(b_raw, ab, dab);

                            g_sb[off + 0] += vr * w * dar;
                            g_sb[off + 1] += vg * w * dag;
                            g_sb[off + 2] += vb * w * dab;

                            const float dot_c = vr * ar + vg * ag + vb * ab;
                            const float cos_pow_m1 = (exponent < 1.0f)
                                                         ? exp2f((exponent - 1.0f) *
                                                                 ((cos_sim >= 1e-3f) ? log2_cos : kLog2_1e_3))
                                                         : (w / cos_sim);
                            const float v_cos = dot_c * exponent * cos_pow_m1;

                            if (beta_raw >= -4.0f && beta_raw <= 4.0f) {
                                g_sb[off + 5] += dot_c * w * exponent * (log2_cos * kLn2);
                            }

                            const float d_theta = vx * (cos_t * cos_p) + vy * (cos_t * sin_p) - vz * sin_t;
                            const float d_phi = vx * (-sin_t * sin_p) + vy * (sin_t * cos_p);

                            g_sb[off + 3] += v_cos * d_theta;
                            g_sb[off + 4] += v_cos * d_phi;

                            g_vx += v_cos * ax;
                            g_vy += v_cos * ay;
                            g_vz += v_cos * az;
                        };

                        if constexpr (MAX_LOBES == 2) {
                            if (sb_lobes == 2 && ((reinterpret_cast<std::uintptr_t>(row) & 7u) == 0u)) {
                                const uint2* const row2 = reinterpret_cast<const uint2*>(row);
                                const uint2 p0 = row2[0];
                                const uint2 p1 = row2[1];
                                const uint2 p2 = row2[2];
                                const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&p0.x));
                                const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&p0.y));
                                const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&p1.x));
                                const float2 f3 = __half22float2(*reinterpret_cast<const __half2*>(&p1.y));
                                const float2 f4 = __half22float2(*reinterpret_cast<const __half2*>(&p2.x));
                                const float2 f5 = __half22float2(*reinterpret_cast<const __half2*>(&p2.y));
                                eval_lobe_vals(0, f0.x, f0.y, f1.x, f1.y, f2.x, f2.y);
                                eval_lobe_vals(kSbParamsPerLobe, f3.x, f3.y, f4.x, f4.y, f5.x, f5.y);
                            } else if (sb_lobes == 2) {
                                eval_lobe_vals(0, __half2float(row[0]), __half2float(row[1]),
                                               __half2float(row[2]), __half2float(row[3]),
                                               __half2float(row[4]), __half2float(row[5]));
                                eval_lobe_vals(kSbParamsPerLobe, __half2float(row[6]), __half2float(row[7]),
                                               __half2float(row[8]), __half2float(row[9]),
                                               __half2float(row[10]), __half2float(row[11]));
                            } else {
                                eval_lobe_vals(0, __half2float(row[0]), __half2float(row[1]),
                                               __half2float(row[2]), __half2float(row[3]),
                                               __half2float(row[4]), __half2float(row[5]));
                            }
                        } else {
#pragma unroll
                            for (int l = 0; l < MAX_LOBES; ++l) {
                                if (l < sb_lobes) {
                                    const int off = l * kSbParamsPerLobe;
                                    eval_lobe_vals(off, __half2float(row[off + 0]), __half2float(row[off + 1]),
                                                   __half2float(row[off + 2]), __half2float(row[off + 3]),
                                                   __half2float(row[off + 4]), __half2float(row[off + 5]));
                                }
                            }
                        }

                        if (v_means != nullptr) {
                            const float dot_vv = g_vx * vx + g_vy * vy + g_vz * vz;
                            const int64_t vm_base = (v_means_stride == 3)
                                                        ? (static_cast<int64_t>(prim) * 3)
                                                        : (static_cast<int64_t>(vid) * v_means_stride);
                            v_means[vm_base + 0] += (g_vx - dot_vv * vx) * inv_len;
                            v_means[vm_base + 1] += (g_vy - dot_vv * vy) * inv_len;
                            v_means[vm_base + 2] += (g_vz - dot_vv * vz) * inv_len;
                        }
                    }
                }
            }

            float row_lr = lr;
            float decay_scale = 1.0f;
            bool apply_step = in_range;
            if (in_range && crop_damping_mask != nullptr && prim < crop_damping_mask_size &&
                crop_damping_mask[prim]) {
                if (cropbox_lr_scale == 0.0f) {
                    apply_step = false;
                } else {
                    row_lr *= cropbox_lr_scale;
                    decay_scale = cropbox_lr_scale;
                }
            }

            const float4 old_mm = (bounds != nullptr)
                                      ? *reinterpret_cast<const float4*>(bounds + 4 * bidx)
                                      : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            const typename C::DecodeScale ds = C::make_decode_scale(old_mm);

            float local_u_min = kInf, local_u_max = -kInf;
            float local_s_min = kInf, local_s_max = -kInf;
            const float step_size = row_lr * bias_correction1_rcp;
            const float catchup_step_size = row_lr * catchup_bc1_rcp;
            const float beta1_comp = 1.0f - beta1;
            const float beta2_comp = 1.0f - beta2;
            const bool skip_noop_clamps = allow_lazy && trust_blend_peak && (blend_peak != nullptr);

            if (in_range) {
                const bool visible = (blend_peak == nullptr || has_bp);
                const int64_t base_cell = static_cast<int64_t>(prim) * n_attr;

                const bool do_step = (!flush_only && apply_step);

                const auto step_comp_word = [&](const int idx, const typename C::CellWord word,
                                                const float lr_mult,
                                                float& out_catchup, float& out_step) {
                    const float2 us_in = C::decode_us_word(word, ds);
                    const float comp_step_size = step_size * lr_mult;
                    float m, v, sqrt_v;
                    C::decode_g1g2_from_us(us_in.x, us_in.y, m, v, sqrt_v);

                    float catchup_delta = 0.0f;
                    if (gap > 0 && apply_step) {
                        if (m != 0.0f) {
                            const float denom_c = sqrt_v * catchup_bc2_sqrt_rcp + eps;
                            catchup_delta = (catchup_step_size * lr_mult * catchup_geom) * m / denom_c;
                        }
                        m *= catchup_b1;
                        v *= catchup_b2;
                        sqrt_v = (v > 0.0f) ? sqrtf(v) : 0.0f;
                    }

                    float step_delta = 0.0f;
                    if (do_step) {
                        const float grad = g_sb[idx];
                        if (grad != 0.0f || m != 0.0f || v != 0.0f) {
                            m = beta1 * m + beta1_comp * grad;
                            v = beta2 * v + beta2_comp * grad * grad;
                            sqrt_v = (v > 0.0f) ? sqrtf(v) : 0.0f;
                            if (m != 0.0f) {
                                const float denom = sqrt_v * bias_correction2_sqrt_rcp + eps;
                                step_delta = comp_step_size * m / denom;
                            }
                        }
                    }

                    const float2 prim_us = C::g1g2_to_us_with_sqrt(m, sqrt_v);
                    g_sb[idx] = prim_us.x; // reuse g_sb buffer for encoded u values
                    us_s[idx] = prim_us.y;
                    local_u_min = fminf(local_u_min, prim_us.x);
                    local_u_max = fmaxf(local_u_max, prim_us.x);
                    local_s_min = fminf(local_s_min, prim_us.y);
                    local_s_max = fmaxf(local_s_max, prim_us.y);

                    out_catchup = catchup_delta;
                    out_step = step_delta;
                };

                const auto apply_lobe_updates = [&](const int off,
                                                    const float cd0, const float sd0,
                                                    const float cd1, const float sd1,
                                                    const float cd2, const float sd2,
                                                    const float cd3, const float sd3,
                                                    const float cd4, const float sd4,
                                                    const float cd5, const float sd5) {
                    if (!apply_step) {
                        return;
                    }
                    const bool do_decay = !flush_only && visible && (color_decay > 0.0f || chroma_decay > 0.0f);
                    const bool rgb_moved = (cd0 != 0.0f || sd0 != 0.0f ||
                                            cd1 != 0.0f || sd1 != 0.0f ||
                                            cd2 != 0.0f || sd2 != 0.0f);
                    const bool beta_moved = (cd5 != 0.0f || sd5 != 0.0f);

                    __half orig_beta_h = __float2half_rn(0.0f);
                    float orig_beta = 0.0f;
                    bool beta_loaded = false;
                    if (do_decay || beta_moved || !skip_noop_clamps) {
                        orig_beta_h = sb_params[base_cell + off + 5];
                        orig_beta = __half2float(orig_beta_h);
                        beta_loaded = true;
                    }

                    if (do_decay || rgb_moved || !skip_noop_clamps) {
                        const __half orig_r_h = sb_params[base_cell + off + 0];
                        const __half orig_g_h = sb_params[base_cell + off + 1];
                        const __half orig_b_h = sb_params[base_cell + off + 2];
                        const float orig_r = __half2float(orig_r_h);
                        const float orig_g = __half2float(orig_g_h);
                        const float orig_b = __half2float(orig_b_h);
                        float rgb_r = orig_r - cd0 - sd0;
                        float rgb_g = orig_g - cd1 - sd1;
                        float rgb_b = orig_b - cd2 - sd2;
                        if (do_decay) {
                            float dev_r = 0.0f, dev_g = 0.0f, dev_b = 0.0f;
                            float dr_sp, dg_sp, db_sp;
                            if (chroma_decay > 0.0f) {
                                float a0, a1, a2;
                                sb_softplus_val_and_deriv(rgb_r, a0, dr_sp);
                                sb_softplus_val_and_deriv(rgb_g, a1, dg_sp);
                                sb_softplus_val_and_deriv(rgb_b, a2, db_sp);
                                dev_r = (2.0f * a0 - a1 - a2) * (1.0f / 3.0f);
                                dev_g = (2.0f * a1 - a0 - a2) * (1.0f / 3.0f);
                                dev_b = (2.0f * a2 - a0 - a1) * (1.0f / 3.0f);
                            } else {
                                dr_sp = sb_softplus_deriv(rgb_r);
                                dg_sp = sb_softplus_deriv(rgb_g);
                                db_sp = sb_softplus_deriv(rgb_b);
                            }
                            const float lobe_beta = fminf(fmaxf(orig_beta - cd5 - sd5, min_beta), max_beta);
                            const float pos_beta = fmaxf(lobe_beta, 0.0f);
                            const float eff_color_decay = (color_decay * decay_scale) * expf(-pos_beta);
                            const float eff_chroma_decay = chroma_decay * decay_scale;
                            rgb_r -= (eff_color_decay + eff_chroma_decay * dev_r) * dr_sp;
                            rgb_g -= (eff_color_decay + eff_chroma_decay * dev_g) * dg_sp;
                            rgb_b -= (eff_color_decay + eff_chroma_decay * dev_b) * db_sp;
                        }
                        const __half new_r_h = sb_float_to_half_sr(
                            fminf(fmaxf(rgb_r, kSbMinRawRgb), kSbMaxRawRgb), sr_seed, base_cell + off + 0);
                        const __half new_g_h = sb_float_to_half_sr(
                            fminf(fmaxf(rgb_g, kSbMinRawRgb), kSbMaxRawRgb), sr_seed, base_cell + off + 1);
                        const __half new_b_h = sb_float_to_half_sr(
                            fminf(fmaxf(rgb_b, kSbMinRawRgb), kSbMaxRawRgb), sr_seed, base_cell + off + 2);
                        if (__half_as_ushort(new_r_h) != __half_as_ushort(orig_r_h))
                            sb_params[base_cell + off + 0] = new_r_h;
                        if (__half_as_ushort(new_g_h) != __half_as_ushort(orig_g_h))
                            sb_params[base_cell + off + 1] = new_g_h;
                        if (__half_as_ushort(new_b_h) != __half_as_ushort(orig_b_h))
                            sb_params[base_cell + off + 2] = new_b_h;
                    }

                    const float td3 = cd3 + sd3;
                    const float td4 = cd4 + sd4;
                    if (td3 != 0.0f) {
                        const __half orig_3_h = sb_params[base_cell + off + 3];
                        const float wrapped_3 = sb_wrap_angle_pi(__half2float(orig_3_h) - td3);
                        const __half new_3_h = sb_float_to_half_sr(wrapped_3, sr_seed, base_cell + off + 3);
                        if (__half_as_ushort(new_3_h) != __half_as_ushort(orig_3_h))
                            sb_params[base_cell + off + 3] = new_3_h;
                    }
                    if (td4 != 0.0f) {
                        const __half orig_4_h = sb_params[base_cell + off + 4];
                        const float wrapped_4 = sb_wrap_angle_pi(__half2float(orig_4_h) - td4);
                        const __half new_4_h = sb_float_to_half_sr(wrapped_4, sr_seed, base_cell + off + 4);
                        if (__half_as_ushort(new_4_h) != __half_as_ushort(orig_4_h))
                            sb_params[base_cell + off + 4] = new_4_h;
                    }

                    if (beta_loaded) {
                        const float clamped_beta = fminf(fmaxf(orig_beta - cd5 - sd5, min_beta), max_beta);
                        const __half new_beta_h = sb_float_to_half_sr(clamped_beta, sr_seed, base_cell + off + 5);
                        if (__half_as_ushort(new_beta_h) != __half_as_ushort(orig_beta_h))
                            sb_params[base_cell + off + 5] = new_beta_h;
                    }
                };

                const auto step_lobe_words = [&](const int off,
                                                 const typename C::CellWord w0, const typename C::CellWord w1,
                                                 const typename C::CellWord w2, const typename C::CellWord w3,
                                                 const typename C::CellWord w4, const typename C::CellWord w5) {
                    float cd0 = 0.0f, sd0 = 0.0f, cd1 = 0.0f, sd1 = 0.0f, cd2 = 0.0f, sd2 = 0.0f;
                    float cd3 = 0.0f, sd3 = 0.0f, cd4 = 0.0f, sd4 = 0.0f, cd5 = 0.0f, sd5 = 0.0f;
                    step_comp_word(off + 0, w0, 1.0f, cd0, sd0);
                    step_comp_word(off + 1, w1, 1.0f, cd1, sd1);
                    step_comp_word(off + 2, w2, 1.0f, cd2, sd2);
                    step_comp_word(off + 3, w3, 5.0f, cd3, sd3);
                    step_comp_word(off + 4, w4, 5.0f, cd4, sd4);
                    step_comp_word(off + 5, w5, 2.0f, cd5, sd5);
                    apply_lobe_updates(off, cd0, sd0, cd1, sd1, cd2, sd2, cd3, sd3, cd4, sd4, cd5, sd5);
                };

                const auto step_lobe_scalar = [&](const int off) {
                    const auto* const cw = reinterpret_cast<const typename C::CellWord*>(packed) + base_cell + off;
                    step_lobe_words(off, cw[0], cw[1], cw[2], cw[3], cw[4], cw[5]);
                };

                if constexpr (MAX_LOBES == 2) {
                    if (sb_lobes == 2) {
                        if constexpr (BITS == 8) {
                            const std::uint8_t* const row_p = packed + base_cell * 2;
                            if ((reinterpret_cast<std::uintptr_t>(row_p) & 7u) == 0u) {
                                const uint2* const p2 = reinterpret_cast<const uint2*>(row_p);
                                const uint2 v0 = p2[0];
                                const uint2 v1 = p2[1];
                                const uint2 v2 = p2[2];
                                step_lobe_words(
                                    0,
                                    static_cast<std::uint16_t>(v0.x & 0xffffu),
                                    static_cast<std::uint16_t>(v0.x >> 16),
                                    static_cast<std::uint16_t>(v0.y & 0xffffu),
                                    static_cast<std::uint16_t>(v0.y >> 16),
                                    static_cast<std::uint16_t>(v1.x & 0xffffu),
                                    static_cast<std::uint16_t>(v1.x >> 16));
                                step_lobe_words(
                                    kSbParamsPerLobe,
                                    static_cast<std::uint16_t>(v1.y & 0xffffu),
                                    static_cast<std::uint16_t>(v1.y >> 16),
                                    static_cast<std::uint16_t>(v2.x & 0xffffu),
                                    static_cast<std::uint16_t>(v2.x >> 16),
                                    static_cast<std::uint16_t>(v2.y & 0xffffu),
                                    static_cast<std::uint16_t>(v2.y >> 16));
                            } else {
                                step_lobe_scalar(0);
                                step_lobe_scalar(kSbParamsPerLobe);
                            }
                        } else {
                            const std::uint8_t* const row_p = packed + base_cell * 4;
                            if ((reinterpret_cast<std::uintptr_t>(row_p) & 15u) == 0u) {
                                const uint4 a0 = *reinterpret_cast<const uint4*>(row_p);
                                const uint2 a1 = *reinterpret_cast<const uint2*>(row_p + 16);
                                step_lobe_words(0, a0.x, a0.y, a0.z, a0.w, a1.x, a1.y);
                                const uint2 b0 = *reinterpret_cast<const uint2*>(row_p + 24);
                                const uint4 b1 = *reinterpret_cast<const uint4*>(row_p + 32);
                                step_lobe_words(kSbParamsPerLobe, b0.x, b0.y, b1.x, b1.y, b1.z, b1.w);
                            } else {
                                step_lobe_scalar(0);
                                step_lobe_scalar(kSbParamsPerLobe);
                            }
                        }
                    } else {
                        step_lobe_scalar(0);
                    }
                } else {
#pragma unroll
                    for (int l = 0; l < MAX_LOBES; ++l) {
                        if (l < sb_lobes) {
                            step_lobe_scalar(l * kSbParamsPerLobe);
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
            if (lane == 0) {
                if (bounds != nullptr) {
                    *reinterpret_cast<float4*>(bounds + 4 * bidx) = new_mm;
                }
                if (lazy_step != nullptr) {
                    lazy_step[bidx] = step_count;
                }
            }
            const float q_inv_u = C::kQMax / fmaxf(new_mm.y - new_mm.x, geosun::splat::training::joint_adam::kEpsDevice);
            const float q_inv_s = C::kQMax / fmaxf(new_mm.w - new_mm.z, geosun::splat::training::joint_adam::kEpsDevice);

            if (in_range) {
                const int64_t base_cell = static_cast<int64_t>(prim) * n_attr;
                auto enc_word = [&](const int i) -> typename C::CellWord {
                    return C::encode_us_sr_word_scaled(
                        base_cell + i, g_sb[i], us_s[i], new_mm.x, new_mm.z, q_inv_u, q_inv_s, sr_seed);
                };
                if constexpr (MAX_LOBES == 2) {
                    if (sb_lobes == 2) {
                        if constexpr (BITS == 8) {
                            std::uint8_t* const row_p = packed + base_cell * 2;
                            if ((reinterpret_cast<std::uintptr_t>(row_p) & 7u) == 0u) {
                                uint2* const p2 = reinterpret_cast<uint2*>(row_p);
                                auto pack_u32 = [](const std::uint16_t lo, const std::uint16_t hi) -> std::uint32_t {
                                    return static_cast<std::uint32_t>(lo) | (static_cast<std::uint32_t>(hi) << 16);
                                };
                                p2[0] = make_uint2(pack_u32(enc_word(0), enc_word(1)),
                                                   pack_u32(enc_word(2), enc_word(3)));
                                p2[1] = make_uint2(pack_u32(enc_word(4), enc_word(5)),
                                                   pack_u32(enc_word(6), enc_word(7)));
                                p2[2] = make_uint2(pack_u32(enc_word(8), enc_word(9)),
                                                   pack_u32(enc_word(10), enc_word(11)));
                            } else {
#pragma unroll
                                for (int i = 0; i < 2 * kSbParamsPerLobe; ++i) {
                                    C::encode_us_sr_scaled(packed, base_cell + i,
                                                           g_sb[i], us_s[i], new_mm.x, new_mm.z, q_inv_u, q_inv_s, sr_seed);
                                }
                            }
                        } else {
                            std::uint8_t* const row_p = packed + base_cell * 4;
                            if ((reinterpret_cast<std::uintptr_t>(row_p) & 15u) == 0u) {
                                *reinterpret_cast<uint4*>(row_p) = make_uint4(enc_word(0), enc_word(1), enc_word(2), enc_word(3));
                                *reinterpret_cast<uint2*>(row_p + 16) = make_uint2(enc_word(4), enc_word(5));
                                *reinterpret_cast<uint2*>(row_p + 24) = make_uint2(enc_word(6), enc_word(7));
                                *reinterpret_cast<uint4*>(row_p + 32) = make_uint4(enc_word(8), enc_word(9), enc_word(10), enc_word(11));
                            } else {
#pragma unroll
                                for (int i = 0; i < 2 * kSbParamsPerLobe; ++i) {
                                    C::encode_us_sr_scaled(packed, base_cell + i,
                                                           g_sb[i], us_s[i], new_mm.x, new_mm.z, q_inv_u, q_inv_s, sr_seed);
                                }
                            }
                        }
                    } else {
#pragma unroll
                        for (int i = 0; i < kSbParamsPerLobe; ++i) {
                            C::encode_us_sr_scaled(packed, base_cell + i,
                                                   g_sb[i], us_s[i], new_mm.x, new_mm.z, q_inv_u, q_inv_s, sr_seed);
                        }
                    }
                } else {
#pragma unroll
                    for (int i = 0; i < kMaxAttr; ++i) {
                        if (i < n_attr) {
                            C::encode_us_sr_scaled(packed, base_cell + i,
                                                   g_sb[i], us_s[i], new_mm.x, new_mm.z, q_inv_u, q_inv_s, sr_seed);
                        }
                    }
                }
            }
        }
    } // namespace

    void adam_step_sb_joint_from_color(
        __half* sb_params,
        std::uint8_t* packed,
        float* bounds,
        std::int32_t* lazy_step,
        const float* v_colors,
        const float* dirs,
        float* v_means,
        const int color_stride,
        const bool* crop_damping_mask,
        const int crop_damping_mask_size,
        const float cropbox_lr_scale,
        const int n_prims,
        const int sb_lobes,
        const int bits,
        const float lr,
        const float beta1,
        const float beta2,
        const float eps,
        const float bias_correction1_rcp,
        const float bias_correction2_sqrt_rcp,
        const float min_beta,
        const float max_beta,
        const float color_decay,
        const float chroma_decay,
        const float* blend_peak,
        const int step_count,
        const bool allow_lazy,
        const bool flush_only,
        cudaStream_t stream,
        const std::uint32_t sr_seed,
        const std::int32_t* gid_to_vis,
        const bool trust_blend_peak,
        const std::uint8_t* active_block_bp,
        const int v_means_stride) {
        if (n_prims <= 0 || sb_lobes <= 0) {
            return;
        }
        LFS_VALIDATE_CUDA_DEVICE_POINTER(sb_params, "sb_params");
        LFS_VALIDATE_CUDA_DEVICE_POINTER(packed, "joint_packed");
        LFS_VALIDATE_CUDA_DEVICE_POINTER(bounds, "joint_bounds");
        if (lazy_step != nullptr) {
            LFS_VALIDATE_CUDA_DEVICE_POINTER(lazy_step, "lazy_step");
        }
        if (gid_to_vis != nullptr) {
            LFS_VALIDATE_CUDA_DEVICE_POINTER(gid_to_vis, "gid_to_vis");
        }
        if (flush_only && lazy_step == nullptr) {
            throw std::runtime_error("adam_step_sb_joint_from_color: flush_only requires lazy_step");
        }
        if (!flush_only) {
            LFS_VALIDATE_CUDA_DEVICE_POINTER(v_colors, "v_colors");
            LFS_VALIDATE_CUDA_DEVICE_POINTER(dirs, "dirs");
            if (color_stride < 3) {
                throw std::runtime_error("adam_step_sb_joint_from_color: color_stride must be at least 3");
            }
        }
        if (v_means != nullptr) {
            LFS_VALIDATE_CUDA_DEVICE_POINTER(v_means, "v_means");
            if (v_means_stride < 3) {
                throw std::runtime_error("adam_step_sb_joint_from_color: v_means_stride must be at least 3");
            }
        }
        if (active_block_bp != nullptr) {
            LFS_VALIDATE_CUDA_DEVICE_POINTER(active_block_bp, "active_block_bp");
        }
        if (blend_peak != nullptr) {
            LFS_VALIDATE_CUDA_DEVICE_POINTER(blend_peak, "blend_peak");
        }
        if (sb_lobes > kSbMaxLobes) {
            throw std::runtime_error("adam_step_sb_joint_from_color: sb_lobes exceeds maximum");
        }
        if (bits != 8 && bits != 16) {
            throw std::runtime_error("adam_step_sb_joint_from_color: bits must be 8 or 16");
        }

        // 4 warps (128 splats) per CTA: raises SM occupancy for 94-reg SB kernels (16 -> 20 warps/SM)
        // with 4x fewer CTAs than 1-warp launch and 2x finer early-exit granularity than 8-warp launch.
        constexpr int kCtaThreads = 128;
        static_assert(kCtaThreads == 4 * geosun::splat::training::joint_adam::kBlockSizeDevice);
        const int n_blocks = (n_prims + kCtaThreads - 1) / kCtaThreads;

        auto launch = [&]<int BITS, int MAX_LOBES>() {
            adam_step_sb_joint_from_color_cu<BITS, MAX_LOBES><<<n_blocks, kCtaThreads, 0, stream>>>(
                sb_params, packed, bounds, lazy_step,
                v_colors, dirs, v_means, color_stride,
                crop_damping_mask, crop_damping_mask_size, cropbox_lr_scale,
                n_prims, sb_lobes, lr, beta1, beta2, eps,
                bias_correction1_rcp, bias_correction2_sqrt_rcp,
                min_beta, max_beta, color_decay, chroma_decay, blend_peak,
                step_count, allow_lazy, flush_only, sr_seed, gid_to_vis, trust_blend_peak,
                active_block_bp, v_means_stride);
            LFS_CUDA_LAUNCH_CHECK(stream, "adam_step_sb_joint_from_color");
        };

        auto dispatch_lobes = [&]<int BITS>() {
            if (sb_lobes <= 2)
                launch.template operator()<BITS, 2>();
            else if (sb_lobes <= 4)
                launch.template operator()<BITS, 4>();
            else
                launch.template operator()<BITS, 8>();
        };

        if (bits == 8)
            dispatch_lobes.template operator()<8>();
        else
            dispatch_lobes.template operator()<16>();
    }

} // namespace fast_lfs::optimizer
