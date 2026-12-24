/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "adam_api.h"
#include "training/fp16_sr.cuh"
#include "training/joint_adam_codec.cuh"
#include "utils.h"

#include <cmath>
#include <cstdint>
#include <cuda_fp16.h>
#include <stdexcept>

namespace fast_lfs::optimizer {

    namespace {
        using Shrank = geosun::splat::training::sb_shrank::DeviceShrank;

        constexpr int kSbMaxLobes = 8;
        constexpr int kSbParamsPerLobe = 6;
        constexpr int kSbGroupsPerLobe = 2; // v_rgb (3ch) + v_geom (theta, phi, beta 3ch)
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

        __device__ __forceinline__ std::uint16_t decay_shrank_code(
            const std::uint16_t code,
            const float delta_log2,
            const std::uint32_t sr_seed,
            const std::uint64_t cell_id) {
            if (code == 0u) {
                return 0u;
            }
            return Shrank::encode_log2_sr(Shrank::decode_log2(code) + delta_log2, sr_seed, cell_id);
        }

        __device__ __forceinline__ void step_shrank_group3(
            std::uint16_t& code,
            const float g0,
            const float g1,
            const float g2,
            const bool apply_step,
            const int gap,
            const float beta2,
            const float beta2_comp,
            const float log2_beta2,
            const float bc2_sqrt_rcp,
            const float eps,
            const float lr0,
            const float lr1,
            const float lr2,
            const std::uint32_t sr_seed,
            const std::uint64_t v_cell_id,
            float& sd0,
            float& sd1,
            float& sd2) {
            sd0 = 0.0f;
            sd1 = 0.0f;
            sd2 = 0.0f;
            if (!apply_step) {
                return;
            }
            const float f0 = isfinite(g0) ? g0 : 0.0f;
            const float f1 = isfinite(g1) ? g1 : 0.0f;
            const float f2 = isfinite(g2) ? g2 : 0.0f;
            const float g2_mean = (f0 * f0 + f1 * f1 + f2 * f2) * (1.0f / 3.0f);
            if (g2_mean > 0.0f) {
                float v_prev = 0.0f;
                if (code != 0u) {
                    const float l2_decayed = Shrank::decode_log2(code) + static_cast<float>(gap) * log2_beta2;
                    if (l2_decayed >= Shrank::kLog2Min) {
                        v_prev = exp2f(l2_decayed);
                    }
                }
                const float v_new = fmaf(beta2, v_prev, beta2_comp * g2_mean);
                const float sqrt_v = (v_new > 0.0f) ? sqrtf(v_new) : 0.0f;
                const float inv_denom = 1.0f / (sqrt_v * bc2_sqrt_rcp + eps);
                sd0 = lr0 * fminf(fmaxf(f0 * inv_denom, -Shrank::kMaxStepUnit), Shrank::kMaxStepUnit);
                sd1 = lr1 * fminf(fmaxf(f1 * inv_denom, -Shrank::kMaxStepUnit), Shrank::kMaxStepUnit);
                sd2 = lr2 * fminf(fmaxf(f2 * inv_denom, -Shrank::kMaxStepUnit), Shrank::kMaxStepUnit);
                const float l2_new = (v_new > 0.0f) ? log2f(v_new) : (Shrank::kLog2Min - 1.0f);
                code = Shrank::encode_log2_sr(l2_new, sr_seed, v_cell_id);
            } else if (code != 0u) {
                const float delta_l2 = static_cast<float>(gap + 1) * log2_beta2;
                code = Shrank::encode_log2_sr(Shrank::decode_log2(code) + delta_l2, sr_seed, v_cell_id);
            }
        }

        template <int MAX_LOBES>
        __global__ void __launch_bounds__(128, 4) adam_step_sb_shrank_from_color_cu(
            __half* __restrict__ sb_params,
            std::uint16_t* __restrict__ v_state,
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
            const float beta2,
            const float log2_beta2,
            const float eps,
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
            constexpr int kBS = geosun::splat::training::joint_adam::kBlockSizeDevice;
            static_assert(kBS == 32);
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

            // Single-lane read + warp broadcast eliminates cross-lane global WAR race on lazy_step[bidx]
            // under SM 70+ Independent Thread Scheduling.
            int last_step = step_count - 1;
            if (lazy_step != nullptr) {
                if (lane == 0) {
                    last_step = lazy_step[bidx];
                }
                last_step = __shfl_sync(0xffffffffu, last_step, 0);
            }
            const int prim = bidx * kBS + lane;
            const bool in_range = prim < n_prims;
            const int n_groups = (MAX_LOBES == 2 && sb_lobes == 2)
                                     ? (2 * kSbGroupsPerLobe)
                                     : (sb_lobes * kSbGroupsPerLobe);

            if (flush_only) {
                if (lazy_step == nullptr || last_step >= step_count) {
                    return;
                }
                const int gap = step_count - last_step;
                const float delta_l2 = static_cast<float>(gap) * log2_beta2;
                const bool frozen = in_range && crop_damping_mask != nullptr &&
                                    prim < crop_damping_mask_size && crop_damping_mask[prim] &&
                                    cropbox_lr_scale == 0.0f;
                if (in_range && !frozen) {
                    const std::int64_t v_base = static_cast<std::int64_t>(prim) * n_groups;
                    std::uint16_t* const v_row = v_state + v_base;
                    if constexpr (MAX_LOBES == 2) {
                        if (sb_lobes == 2 && ((reinterpret_cast<std::uintptr_t>(v_row) & 7u) == 0u)) {
                            uint2* const v64 = reinterpret_cast<uint2*>(v_row);
                            const uint2 old_v = *v64;
                            if ((old_v.x | old_v.y) != 0u) {
                                const auto decay_pair = [&](const std::uint32_t old_w, const std::uint64_t id0) -> std::uint32_t {
                                    if (old_w == 0u)
                                        return 0u;
                                    const std::uint16_t lo = decay_shrank_code(
                                        static_cast<std::uint16_t>(old_w & 0xffffu), delta_l2, sr_seed, id0);
                                    const std::uint16_t hi = decay_shrank_code(
                                        static_cast<std::uint16_t>(old_w >> 16), delta_l2, sr_seed, id0 + 1ull);
                                    return static_cast<std::uint32_t>(lo) | (static_cast<std::uint32_t>(hi) << 16);
                                };
                                const uint2 new_v = make_uint2(
                                    decay_pair(old_v.x, static_cast<std::uint64_t>(v_base + 0)),
                                    decay_pair(old_v.y, static_cast<std::uint64_t>(v_base + 2)));
                                if (new_v.x != old_v.x || new_v.y != old_v.y) {
                                    *v64 = new_v;
                                }
                            }
                        } else {
                            for (int g = 0; g < n_groups; ++g) {
                                const std::uint16_t old_c = v_row[g];
                                if (old_c != 0u) {
                                    const std::uint16_t new_c = decay_shrank_code(
                                        old_c, delta_l2, sr_seed, static_cast<std::uint64_t>(v_base + g));
                                    if (new_c != old_c) {
                                        v_row[g] = new_c;
                                    }
                                }
                            }
                        }
                    } else {
                        for (int g = 0; g < n_groups; ++g) {
                            const std::uint16_t old_c = v_row[g];
                            if (old_c != 0u) {
                                const std::uint16_t new_c = decay_shrank_code(
                                    old_c, delta_l2, sr_seed, static_cast<std::uint64_t>(v_base + g));
                                if (new_c != old_c) {
                                    v_row[g] = new_c;
                                }
                            }
                        }
                    }
                }
                __syncwarp();
                if (lane == 0) {
                    lazy_step[bidx] = step_count;
                }
                return;
            }

            const bool has_bp = (in_range && blend_peak != nullptr && blend_peak[prim] > 0.0f);
            auto resolve_vid = [&]() -> std::int32_t {
                if (!in_range) {
                    return -1;
                }
                return (gid_to_vis != nullptr) ? gid_to_vis[prim] : prim;
            };

            if (allow_lazy && lazy_step != nullptr) {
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
                                const float* const vc = v_colors + static_cast<std::int64_t>(vid_check) * color_stride;
                                prim_active = (vc[0] != 0.0f || vc[1] != 0.0f || vc[2] != 0.0f);
                            }
                        }
                    }
                }
                if (!__any_sync(0xffffffffu, prim_active)) {
                    return;
                }
            }

            const int gap = (lazy_step != nullptr) ? max(0, (step_count - 1) - last_step) : 0;
            const int n_attr = (MAX_LOBES == 2 && sb_lobes == 2)
                                   ? (2 * kSbParamsPerLobe)
                                   : (sb_lobes * kSbParamsPerLobe);

            if (in_range) {
                const bool visible = (blend_peak == nullptr || has_bp);
                const std::int32_t vid =
                    !(trust_blend_peak && blend_peak != nullptr && !has_bp) ? resolve_vid() : -1;

                float vr = 0.0f, vg = 0.0f, vb = 0.0f;
                float vx = 0.0f, vy = 0.0f, vz = 0.0f, inv_len = 0.0f;
                bool has_grad_dir = false;
                if (vid >= 0 && v_colors != nullptr && dirs != nullptr) {
                    const float* const vc = v_colors + static_cast<std::int64_t>(vid) * color_stride;
                    vr = isfinite(vc[0]) ? vc[0] : 0.0f;
                    vg = isfinite(vc[1]) ? vc[1] : 0.0f;
                    vb = isfinite(vc[2]) ? vc[2] : 0.0f;
                    if (vr != 0.0f || vg != 0.0f || vb != 0.0f) {
                        const float dx = dirs[static_cast<std::int64_t>(vid) * 3 + 0];
                        const float dy = dirs[static_cast<std::int64_t>(vid) * 3 + 1];
                        const float dz = dirs[static_cast<std::int64_t>(vid) * 3 + 2];
                        const float dir_sq = dx * dx + dy * dy + dz * dz;
                        if (dir_sq > 1e-12f) {
                            inv_len = rsqrtf(dir_sq);
                            vx = dx * inv_len;
                            vy = dy * inv_len;
                            vz = dz * inv_len;
                            has_grad_dir = true;
                        }
                    }
                }

                float row_lr = lr;
                float decay_scale = 1.0f;
                bool apply_step = true;
                if (crop_damping_mask != nullptr && prim < crop_damping_mask_size &&
                    crop_damping_mask[prim]) {
                    if (cropbox_lr_scale == 0.0f) {
                        apply_step = false;
                    } else {
                        row_lr *= cropbox_lr_scale;
                        decay_scale = cropbox_lr_scale;
                    }
                }

                const bool skip_noop_clamps = allow_lazy && trust_blend_peak && (blend_peak != nullptr);
                const bool do_decay = apply_step && visible && (color_decay > 0.0f || chroma_decay > 0.0f);
                const bool touch_sb = has_grad_dir || do_decay || (apply_step && !skip_noop_clamps);

                const std::int64_t v_base = static_cast<std::int64_t>(prim) * n_groups;
                std::uint16_t* const v_row = v_state + v_base;

                if (!touch_sb) {
                    if (apply_step) {
                        const float delta_l2 = static_cast<float>(gap + 1) * log2_beta2;
                        if constexpr (MAX_LOBES == 2) {
                            if (sb_lobes == 2 && ((reinterpret_cast<std::uintptr_t>(v_row) & 7u) == 0u)) {
                                uint2* const v64 = reinterpret_cast<uint2*>(v_row);
                                const uint2 old_v = *v64;
                                if ((old_v.x | old_v.y) != 0u) {
                                    const auto decay_pair = [&](const std::uint32_t old_w, const std::uint64_t id0) -> std::uint32_t {
                                        if (old_w == 0u)
                                            return 0u;
                                        const std::uint16_t lo = decay_shrank_code(
                                            static_cast<std::uint16_t>(old_w & 0xffffu), delta_l2, sr_seed, id0);
                                        const std::uint16_t hi = decay_shrank_code(
                                            static_cast<std::uint16_t>(old_w >> 16), delta_l2, sr_seed, id0 + 1ull);
                                        return static_cast<std::uint32_t>(lo) | (static_cast<std::uint32_t>(hi) << 16);
                                    };
                                    const uint2 new_v = make_uint2(
                                        decay_pair(old_v.x, static_cast<std::uint64_t>(v_base + 0)),
                                        decay_pair(old_v.y, static_cast<std::uint64_t>(v_base + 2)));
                                    if (new_v.x != old_v.x || new_v.y != old_v.y) {
                                        *v64 = new_v;
                                    }
                                }
                            } else {
                                for (int g = 0; g < n_groups; ++g) {
                                    const std::uint16_t old_c = v_row[g];
                                    if (old_c != 0u) {
                                        const std::uint16_t new_c = decay_shrank_code(
                                            old_c, delta_l2, sr_seed, static_cast<std::uint64_t>(v_base + g));
                                        if (new_c != old_c) {
                                            v_row[g] = new_c;
                                        }
                                    }
                                }
                            }
                        } else {
                            for (int g = 0; g < n_groups; ++g) {
                                const std::uint16_t old_c = v_row[g];
                                if (old_c != 0u) {
                                    const std::uint16_t new_c = decay_shrank_code(
                                        old_c, delta_l2, sr_seed, static_cast<std::uint64_t>(v_base + g));
                                    if (new_c != old_c) {
                                        v_row[g] = new_c;
                                    }
                                }
                            }
                        }
                    }
                } else {
                    const float beta2_comp = 1.0f - beta2;
                    const std::int64_t base_cell = static_cast<std::int64_t>(prim) * n_attr;
                    __half* const sb_row = sb_params + base_cell;

                    float g_vx = 0.0f;
                    float g_vy = 0.0f;
                    float g_vz = 0.0f;

                    const auto process_lobe = [&](const int l,
                                                  const __half orig_r_h, const __half orig_g_h,
                                                  const __half orig_b_h, const __half orig_t_h,
                                                  const __half orig_p_h, const __half orig_beta_h,
                                                  std::uint16_t& v_rgb_code,
                                                  std::uint16_t& v_geom_code) {
                        const int off = l * kSbParamsPerLobe;
                        const float r_raw = __half2float(orig_r_h);
                        const float g_raw = __half2float(orig_g_h);
                        const float b_raw = __half2float(orig_b_h);
                        const float theta = __half2float(orig_t_h);
                        const float phi = __half2float(orig_p_h);
                        const float beta_raw = __half2float(orig_beta_h);

                        float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f;
                        float g3 = 0.0f, g4 = 0.0f, g5 = 0.0f;
                        if (has_grad_dir) {
                            float sin_t = 0.0f, cos_t = 0.0f, sin_p = 0.0f, cos_p = 0.0f;
                            sincosf(theta, &sin_t, &cos_t);
                            sincosf(phi, &sin_p, &cos_p);

                            const float ax = sin_t * cos_p;
                            const float ay = sin_t * sin_p;
                            const float az = cos_t;
                            const float cos_sim = vx * ax + vy * ay + vz * az;
                            if (cos_sim > 1e-7f) {
                                const float beta_clamped = fminf(fmaxf(beta_raw, -4.0f), 4.0f);
                                const float exponent = 4.0f * expf(beta_clamped);
                                const float log2_cos = log2f(cos_sim);
                                const float w = exp2f(exponent * log2_cos);

                                float ar, dar, ag, dag, ab, dab;
                                sb_softplus_val_and_deriv(r_raw, ar, dar);
                                sb_softplus_val_and_deriv(g_raw, ag, dag);
                                sb_softplus_val_and_deriv(b_raw, ab, dab);

                                g0 = vr * w * dar;
                                g1 = vg * w * dag;
                                g2 = vb * w * dab;

                                const float dot_c = vr * ar + vg * ag + vb * ab;
                                const float cos_pow_m1 = (exponent < 1.0f)
                                                             ? exp2f((exponent - 1.0f) *
                                                                     ((cos_sim >= 1e-3f) ? log2_cos : kLog2_1e_3))
                                                             : (w / cos_sim);
                                const float v_cos = dot_c * exponent * cos_pow_m1;

                                if (beta_raw >= -4.0f && beta_raw <= 4.0f) {
                                    g5 = dot_c * w * exponent * (log2_cos * kLn2);
                                }

                                const float d_theta = vx * (cos_t * cos_p) + vy * (cos_t * sin_p) - vz * sin_t;
                                const float d_phi = vx * (-sin_t * sin_p) + vy * (sin_t * cos_p);

                                g3 = v_cos * d_theta;
                                g4 = v_cos * d_phi;

                                g_vx += v_cos * ax;
                                g_vy += v_cos * ay;
                                g_vz += v_cos * az;
                            }
                        }

                        float sd0, sd1, sd2, sd3, sd4, sd5;
                        const std::uint64_t v_cell_base =
                            static_cast<std::uint64_t>(v_base + static_cast<std::int64_t>(l) * kSbGroupsPerLobe);
                        step_shrank_group3(
                            v_rgb_code, g0, g1, g2,
                            apply_step, gap, beta2, beta2_comp, log2_beta2,
                            bias_correction2_sqrt_rcp, eps,
                            row_lr, row_lr, row_lr,
                            sr_seed, v_cell_base + 0ull,
                            sd0, sd1, sd2);
                        step_shrank_group3(
                            v_geom_code, g3, g4, g5,
                            apply_step, gap, beta2, beta2_comp, log2_beta2,
                            bias_correction2_sqrt_rcp, eps,
                            row_lr * 5.0f, row_lr * 5.0f, row_lr * 2.0f,
                            sr_seed, v_cell_base + 1ull,
                            sd3, sd4, sd5);

                        if (!apply_step) {
                            return;
                        }

                        const bool rgb_moved = (sd0 != 0.0f || sd1 != 0.0f || sd2 != 0.0f);
                        if (do_decay || rgb_moved || !skip_noop_clamps) {
                            float rgb_r = r_raw - sd0;
                            float rgb_g = g_raw - sd1;
                            float rgb_b = b_raw - sd2;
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
                                const float lobe_beta = fminf(fmaxf(beta_raw - sd5, min_beta), max_beta);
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
                                sb_row[off + 0] = new_r_h;
                            if (__half_as_ushort(new_g_h) != __half_as_ushort(orig_g_h))
                                sb_row[off + 1] = new_g_h;
                            if (__half_as_ushort(new_b_h) != __half_as_ushort(orig_b_h))
                                sb_row[off + 2] = new_b_h;
                        }

                        if (sd3 != 0.0f) {
                            const float wrapped_3 = sb_wrap_angle_pi(theta - sd3);
                            const __half new_3_h = sb_float_to_half_sr(wrapped_3, sr_seed, base_cell + off + 3);
                            if (__half_as_ushort(new_3_h) != __half_as_ushort(orig_t_h))
                                sb_row[off + 3] = new_3_h;
                        }
                        if (sd4 != 0.0f) {
                            const float wrapped_4 = sb_wrap_angle_pi(phi - sd4);
                            const __half new_4_h = sb_float_to_half_sr(wrapped_4, sr_seed, base_cell + off + 4);
                            if (__half_as_ushort(new_4_h) != __half_as_ushort(orig_p_h))
                                sb_row[off + 4] = new_4_h;
                        }
                        if (do_decay || sd5 != 0.0f || !skip_noop_clamps) {
                            const float clamped_beta = fminf(fmaxf(beta_raw - sd5, min_beta), max_beta);
                            const __half new_beta_h = sb_float_to_half_sr(clamped_beta, sr_seed, base_cell + off + 5);
                            if (__half_as_ushort(new_beta_h) != __half_as_ushort(orig_beta_h))
                                sb_row[off + 5] = new_beta_h;
                        }
                    };

                    if constexpr (MAX_LOBES == 2) {
                        if (sb_lobes == 2 &&
                            ((reinterpret_cast<std::uintptr_t>(sb_row) & 7u) == 0u) &&
                            ((reinterpret_cast<std::uintptr_t>(v_row) & 7u) == 0u)) {
                            const uint2* const s2 = reinterpret_cast<const uint2*>(sb_row);
                            const uint2 p0 = s2[0];
                            const uint2 p1 = s2[1];
                            const uint2 p2 = s2[2];
                            const __half* const h0 = reinterpret_cast<const __half*>(&p0);
                            const __half* const h1 = reinterpret_cast<const __half*>(&p1);
                            const __half* const h2 = reinterpret_cast<const __half*>(&p2);
                            uint2* const v64 = reinterpret_cast<uint2*>(v_row);
                            const uint2 old_v = *v64;
                            std::uint16_t c0 = static_cast<std::uint16_t>(old_v.x & 0xffffu);
                            std::uint16_t c1 = static_cast<std::uint16_t>(old_v.x >> 16);
                            std::uint16_t c2 = static_cast<std::uint16_t>(old_v.y & 0xffffu);
                            std::uint16_t c3 = static_cast<std::uint16_t>(old_v.y >> 16);
                            process_lobe(0, h0[0], h0[1], h0[2], h0[3], h1[0], h1[1], c0, c1);
                            process_lobe(1, h1[2], h1[3], h2[0], h2[1], h2[2], h2[3], c2, c3);
                            const uint2 new_v = make_uint2(
                                static_cast<std::uint32_t>(c0) | (static_cast<std::uint32_t>(c1) << 16),
                                static_cast<std::uint32_t>(c2) | (static_cast<std::uint32_t>(c3) << 16));
                            if (new_v.x != old_v.x || new_v.y != old_v.y) {
                                *v64 = new_v;
                            }
                        } else {
                            for (int l = 0; l < sb_lobes; ++l) {
                                const int off = l * kSbParamsPerLobe;
                                const int voff = l * kSbGroupsPerLobe;
                                std::uint16_t c0 = v_row[voff + 0];
                                std::uint16_t c1 = v_row[voff + 1];
                                const std::uint16_t old_c0 = c0;
                                const std::uint16_t old_c1 = c1;
                                process_lobe(l,
                                             sb_row[off + 0], sb_row[off + 1], sb_row[off + 2],
                                             sb_row[off + 3], sb_row[off + 4], sb_row[off + 5],
                                             c0, c1);
                                if (c0 != old_c0) v_row[voff + 0] = c0;
                                if (c1 != old_c1) v_row[voff + 1] = c1;
                            }
                        }
                    } else {
                        for (int l = 0; l < sb_lobes; ++l) {
                            const int off = l * kSbParamsPerLobe;
                            const int voff = l * kSbGroupsPerLobe;
                            std::uint16_t c0 = v_row[voff + 0];
                            std::uint16_t c1 = v_row[voff + 1];
                            const std::uint16_t old_c0 = c0;
                            const std::uint16_t old_c1 = c1;
                            process_lobe(l,
                                         sb_row[off + 0], sb_row[off + 1], sb_row[off + 2],
                                         sb_row[off + 3], sb_row[off + 4], sb_row[off + 5],
                                         c0, c1);
                            if (c0 != old_c0) v_row[voff + 0] = c0;
                            if (c1 != old_c1) v_row[voff + 1] = c1;
                        }
                    }

                    if (has_grad_dir && v_means != nullptr &&
                        isfinite(g_vx) && isfinite(g_vy) && isfinite(g_vz) &&
                        (g_vx != 0.0f || g_vy != 0.0f || g_vz != 0.0f)) {
                        const float dot_vv = g_vx * vx + g_vy * vy + g_vz * vz;
                        const std::int64_t vm_base = (v_means_stride == 3)
                                                         ? (static_cast<std::int64_t>(prim) * 3)
                                                         : (static_cast<std::int64_t>(vid) * v_means_stride);
                        v_means[vm_base + 0] += (g_vx - dot_vv * vx) * inv_len;
                        v_means[vm_base + 1] += (g_vy - dot_vv * vy) * inv_len;
                        v_means[vm_base + 2] += (g_vz - dot_vv * vz) * inv_len;
                    }
                }
            }

            __syncwarp();
            if (lane == 0 && lazy_step != nullptr) {
                lazy_step[bidx] = step_count;
            }
        }

        __global__ void adam_step_sb_shrank_contiguous_fp16_cu(
            __half* __restrict__ param,
            std::uint16_t* __restrict__ v_state,
            const float* __restrict__ param_grad,
            const bool* __restrict__ crop_damping_mask,
            const int crop_damping_mask_size,
            const float cropbox_lr_scale,
            const int n_prims,
            const int sb_lobes,
            const float lr,
            const float beta2,
            const float log2_beta2,
            const float eps,
            const float bias_correction2_sqrt_rcp,
            const std::uint32_t sr_seed,
            const int grad_n_prims) {
            const int prim = blockIdx.x * blockDim.x + threadIdx.x;
            if (prim >= n_prims || sb_lobes <= 0) {
                return;
            }

            float row_lr = lr;
            if (crop_damping_mask != nullptr && prim < crop_damping_mask_size &&
                crop_damping_mask[prim]) {
                if (cropbox_lr_scale == 0.0f) {
                    return;
                }
                row_lr *= cropbox_lr_scale;
            }

            const int n_attr = sb_lobes * kSbParamsPerLobe;
            const int n_groups = sb_lobes * kSbGroupsPerLobe;
            const std::int64_t base_cell = static_cast<std::int64_t>(prim) * n_attr;
            const std::int64_t v_base = static_cast<std::int64_t>(prim) * n_groups;
            const bool grad_in_range = (grad_n_prims < 0 || prim < grad_n_prims);
            const float beta2_comp = 1.0f - beta2;

            for (int l = 0; l < sb_lobes; ++l) {
                const int off = l * kSbParamsPerLobe;
                const int voff = l * kSbGroupsPerLobe;
                float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f, g4 = 0.0f, g5 = 0.0f;
                if (grad_in_range) {
                    const float* const gp = param_grad + base_cell + off;
                    g0 = gp[0];
                    g1 = gp[1];
                    g2 = gp[2];
                    g3 = gp[3];
                    g4 = gp[4];
                    g5 = gp[5];
                }
                std::uint16_t c0 = v_state[v_base + voff + 0];
                std::uint16_t c1 = v_state[v_base + voff + 1];
                const std::uint16_t old_c0 = c0;
                const std::uint16_t old_c1 = c1;
                float sd0, sd1, sd2, sd3, sd4, sd5;
                step_shrank_group3(
                    c0, g0, g1, g2, /*apply_step=*/true, /*gap=*/0, beta2, beta2_comp, log2_beta2,
                    bias_correction2_sqrt_rcp, eps, row_lr, row_lr, row_lr,
                    sr_seed, static_cast<std::uint64_t>(v_base + voff + 0),
                    sd0, sd1, sd2);
                step_shrank_group3(
                    c1, g3, g4, g5, /*apply_step=*/true, /*gap=*/0, beta2, beta2_comp, log2_beta2,
                    bias_correction2_sqrt_rcp, eps, row_lr * 5.0f, row_lr * 5.0f, row_lr * 2.0f,
                    sr_seed, static_cast<std::uint64_t>(v_base + voff + 1),
                    sd3, sd4, sd5);
                if (c0 != old_c0) v_state[v_base + voff + 0] = c0;
                if (c1 != old_c1) v_state[v_base + voff + 1] = c1;

                const float deltas[6] = {sd0, sd1, sd2, sd3, sd4, sd5};
#pragma unroll
                for (int c = 0; c < 6; ++c) {
                    if (deltas[c] != 0.0f) {
                        const std::int64_t cell = base_cell + off + c;
                        const __half orig_h = param[cell];
                        float updated = __half2float(orig_h) - deltas[c];
                        if (c == 3 || c == 4) {
                            updated = sb_wrap_angle_pi(updated);
                        }
                        const __half new_h = sb_float_to_half_sr(updated, sr_seed, cell);
                        if (__half_as_ushort(new_h) != __half_as_ushort(orig_h)) {
                            param[cell] = new_h;
                        }
                    }
                }
            }
        }

        __global__ void sb_shrank_zero_rows_at_indices_cu(
            std::uint16_t* __restrict__ v_state,
            const int64_t* __restrict__ indices,
            const int n_indices,
            const int n_groups,
            const int n_prims) {
            const int tid = blockIdx.x * blockDim.x + threadIdx.x;
            if (tid >= n_indices) {
                return;
            }
            const int64_t row = indices[tid];
            if (row < 0 || row >= static_cast<int64_t>(n_prims)) {
                return;
            }
            std::uint16_t* const dst = v_state + row * static_cast<int64_t>(n_groups);
            for (int g = 0; g < n_groups; ++g) {
                dst[g] = 0u;
            }
        }
    } // namespace

    void adam_step_sb_shrank_from_color(
        __half* sb_params,
        std::uint16_t* v_state,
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
        const float lr,
        const float beta2,
        const float eps,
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
        if (!flush_only) {
            LFS_VALIDATE_CUDA_DEVICE_POINTER(sb_params, "sb_params");
        }
        LFS_VALIDATE_CUDA_DEVICE_POINTER(v_state, "sb_shrank_v_state");
        if (lazy_step != nullptr) {
            LFS_VALIDATE_CUDA_DEVICE_POINTER(lazy_step, "lazy_step");
        }
        if (gid_to_vis != nullptr) {
            LFS_VALIDATE_CUDA_DEVICE_POINTER(gid_to_vis, "gid_to_vis");
        }
        if (flush_only && lazy_step == nullptr) {
            throw std::runtime_error("adam_step_sb_shrank_from_color: flush_only requires lazy_step");
        }
        if (!flush_only) {
            LFS_VALIDATE_CUDA_DEVICE_POINTER(v_colors, "v_colors");
            LFS_VALIDATE_CUDA_DEVICE_POINTER(dirs, "dirs");
            if (color_stride < 3) {
                throw std::runtime_error("adam_step_sb_shrank_from_color: color_stride must be at least 3");
            }
        }
        if (v_means != nullptr) {
            LFS_VALIDATE_CUDA_DEVICE_POINTER(v_means, "v_means");
            if (v_means_stride < 3) {
                throw std::runtime_error("adam_step_sb_shrank_from_color: v_means_stride must be at least 3");
            }
        }
        if (active_block_bp != nullptr) {
            LFS_VALIDATE_CUDA_DEVICE_POINTER(active_block_bp, "active_block_bp");
        }
        if (blend_peak != nullptr) {
            LFS_VALIDATE_CUDA_DEVICE_POINTER(blend_peak, "blend_peak");
        }
        if (sb_lobes > kSbMaxLobes) {
            throw std::runtime_error("adam_step_sb_shrank_from_color: sb_lobes exceeds maximum");
        }
        if (!(beta2 > 0.0f && beta2 < 1.0f)) {
            throw std::runtime_error("adam_step_sb_shrank_from_color: beta2 must be in (0, 1)");
        }
        const float log2_beta2 = std::log2(beta2);

        constexpr int kCtaThreads = 128;
        static_assert(kCtaThreads == 4 * geosun::splat::training::joint_adam::kBlockSizeDevice);
        const int n_blocks = (n_prims + kCtaThreads - 1) / kCtaThreads;

        auto launch = [&]<int MAX_LOBES>() {
            adam_step_sb_shrank_from_color_cu<MAX_LOBES><<<n_blocks, kCtaThreads, 0, stream>>>(
                sb_params, v_state, lazy_step,
                v_colors, dirs, v_means, color_stride,
                crop_damping_mask, crop_damping_mask_size, cropbox_lr_scale,
                n_prims, sb_lobes, lr, beta2, log2_beta2, eps,
                bias_correction2_sqrt_rcp,
                min_beta, max_beta, color_decay, chroma_decay, blend_peak,
                step_count, allow_lazy, flush_only, sr_seed, gid_to_vis, trust_blend_peak,
                active_block_bp, v_means_stride);
            LFS_CUDA_LAUNCH_CHECK(stream, "adam_step_sb_shrank_from_color");
        };

        if (sb_lobes <= 2)
            launch.template operator()<2>();
        else if (sb_lobes <= 4)
            launch.template operator()<4>();
        else
            launch.template operator()<8>();
    }

    void adam_step_sb_shrank_contiguous_fp16_raw(
        __half* param,
        std::uint16_t* v_state,
        const float* param_grad,
        const bool* crop_damping_mask,
        const int crop_damping_mask_size,
        const float cropbox_lr_scale,
        const int n_prims,
        const int sb_lobes,
        const float lr,
        const float beta2,
        const float eps,
        const float bias_correction2_sqrt_rcp,
        cudaStream_t stream,
        const std::uint32_t sr_seed,
        const int grad_n_prims) {
        if (n_prims <= 0 || sb_lobes <= 0) {
            return;
        }
        LFS_VALIDATE_CUDA_DEVICE_POINTER(param, "param");
        LFS_VALIDATE_CUDA_DEVICE_POINTER(v_state, "sb_shrank_v_state");
        LFS_VALIDATE_CUDA_DEVICE_POINTER(param_grad, "param_grad");
        if (sb_lobes > kSbMaxLobes) {
            throw std::runtime_error("adam_step_sb_shrank_contiguous_fp16_raw: sb_lobes exceeds maximum");
        }
        if (!(beta2 > 0.0f && beta2 < 1.0f)) {
            throw std::runtime_error("adam_step_sb_shrank_contiguous_fp16_raw: beta2 must be in (0, 1)");
        }
        const float log2_beta2 = std::log2(beta2);
        constexpr int kThreads = 256;
        const int n_blocks = (n_prims + kThreads - 1) / kThreads;
        adam_step_sb_shrank_contiguous_fp16_cu<<<n_blocks, kThreads, 0, stream>>>(
            param, v_state, param_grad,
            crop_damping_mask, crop_damping_mask_size, cropbox_lr_scale,
            n_prims, sb_lobes, lr, beta2, log2_beta2, eps,
            bias_correction2_sqrt_rcp, sr_seed, grad_n_prims);
        LFS_CUDA_LAUNCH_CHECK(stream, "adam_step_sb_shrank_contiguous_fp16_raw");
    }

    void sb_shrank_zero_rows_at_indices(
        std::uint16_t* v_state,
        const int64_t* indices_device,
        const int n_indices,
        const int n_groups,
        const int n_prims,
        cudaStream_t stream) {
        if (n_indices <= 0 || n_groups <= 0 || n_prims <= 0) {
            return;
        }
        LFS_VALIDATE_CUDA_DEVICE_POINTER(v_state, "sb_shrank_v_state");
        LFS_VALIDATE_CUDA_DEVICE_POINTER(indices_device, "indices_device");
        constexpr int kThreads = 256;
        const int n_blocks = (n_indices + kThreads - 1) / kThreads;
        sb_shrank_zero_rows_at_indices_cu<<<n_blocks, kThreads, 0, stream>>>(
            v_state, indices_device, n_indices, n_groups, n_prims);
        LFS_CUDA_LAUNCH_CHECK(stream, "sb_shrank_zero_rows_at_indices");
    }

} // namespace fast_lfs::optimizer
