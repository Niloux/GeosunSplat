/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "NormalFlatness.cuh"
#include "RasterizeToPixelsFromWorld3DGSBwdImpl.cuh"
#include "training/mrnf_fold.cuh"
#include "training/screen_share.cuh"

namespace gsplat_lfs {

    GSPLAT_INSTANTIATE_RASTERIZE_BWD(3)

    namespace {
        __global__ void visible_splat_vjp_scatter_kernel(
            const VisibleSplat* __restrict__ visible_splats,
            const float* __restrict__ means,
            const float* __restrict__ quats,
            const float* __restrict__ scales,
            const float* __restrict__ opacities,
            const float* __restrict__ compensations,
            const float* __restrict__ dilations,
            const int32_t* __restrict__ vis_gids,
            const float* __restrict__ viewmats0,
            const bool global_shutter,
            const CompactVjpGradBuf compact_vjp,
            float* __restrict__ v_means,
            float* __restrict__ v_quats,
            float* __restrict__ v_scales,
            float* __restrict__ v_opacities) {
            (void)means;
            (void)viewmats0;
            (void)global_shutter;
            const uint32_t vid = blockIdx.x * blockDim.x + threadIdx.x;
            if (vid >= compact_vjp.nnz) {
                return;
            }

            const float v_opac_in = compact_vjp.v_opac[vid];
            const float* const v_mt_p = compact_vjp.v_mt + static_cast<size_t>(vid) * 9u;
            const float* const v_gro_p = compact_vjp.v_gro + static_cast<size_t>(vid) * 3u;
            const float vg0 = v_gro_p[0];
            const float vg1 = v_gro_p[1];
            const float vg2 = v_gro_p[2];
            const float m00 = v_mt_p[0];
            const float m01 = v_mt_p[1];
            const float m02 = v_mt_p[2];
            const float m10 = v_mt_p[3];
            const float m11 = v_mt_p[4];
            const float m12 = v_mt_p[5];
            const float m20 = v_mt_p[6];
            const float m21 = v_mt_p[7];
            const float m22 = v_mt_p[8];

            const bool has_geom = (vg0 != 0.f || vg1 != 0.f || vg2 != 0.f ||
                                   m00 != 0.f || m01 != 0.f || m02 != 0.f ||
                                   m10 != 0.f || m11 != 0.f || m12 != 0.f ||
                                   m20 != 0.f || m21 != 0.f || m22 != 0.f);
            if (!has_geom && v_opac_in == 0.f) {
                return;
            }

            // g = vis_gids[vid] is strictly unique across vid in [0, nnz): lock-free direct writes.
            const int32_t g = (vis_gids != nullptr) ? vis_gids[vid] : static_cast<int32_t>(vid);
            if (compact_vjp.active_trainable_count > 0u &&
                static_cast<uint32_t>(g) >= compact_vjp.active_trainable_count) {
                return;
            }
            if (has_geom) {
                const vec3 v_gro_sum{vg0, vg1, vg2};
                mat3 v_Mt_sum(
                    m00, m01, m02,
                    m10, m11, m12,
                    m20, m21, m22);
                const vec4 quat = reinterpret_cast<const vec4*>(quats)[g];
                const vec3 raw_scale = reinterpret_cast<const vec3*>(scales)[g];
                const vec3 s0 = activated_scale(raw_scale);
                const vec3 scale_act = (dilations != nullptr) ? dilated_scale(s0, dilations[vid]) : s0;
                const mat3 R = quat_to_rotmat(quat);
                mat3 Mt;
                if (visible_splats != nullptr) {
                    const float4* const vs_ptr = reinterpret_cast<const float4*>(visible_splats + vid);
                    const float4 f1 = __ldg(vs_ptr + 1);
                    const float4 f2 = __ldg(vs_ptr + 2);
                    const float4 f3 = __ldg(vs_ptr + 3);
                    Mt = mat3(
                        f1.x, f1.y, f1.z,
                        f2.x, f2.y, f2.z,
                        f3.x, f3.y, f3.z);
                } else {
                    Mt = glm::transpose(R * inverse_scale_matrix(scale_act));
                }
                const vec3 v_mean = -(glm::transpose(Mt) * v_gro_sum);
                vec3 v_scale{0.f};
                vec4 v_quat{0.f};
                quat_scale_to_preci_half_vjp(quat, scale_act, R, glm::transpose(v_Mt_sum), v_quat, v_scale);
                const vec3 scale_chain = (dilations == nullptr) ? scale_act : (s0 * s0 / scale_act);
                const vec3 v_log_scale = v_scale * scale_chain;
                if (v_mean.x != 0.f) v_means[3 * g + 0] += v_mean.x;
                if (v_mean.y != 0.f) v_means[3 * g + 1] += v_mean.y;
                if (v_mean.z != 0.f) v_means[3 * g + 2] += v_mean.z;
                if (v_log_scale.x != 0.f) v_scales[3 * g + 0] += v_log_scale.x;
                if (v_log_scale.y != 0.f) v_scales[3 * g + 1] += v_log_scale.y;
                if (v_log_scale.z != 0.f) v_scales[3 * g + 2] += v_log_scale.z;
                if (v_quat.x != 0.f || v_quat.y != 0.f || v_quat.z != 0.f || v_quat.w != 0.f) {
                    float4* const vq4 = reinterpret_cast<float4*>(v_quats);
                    const float4 cur_q = vq4[g];
                    vq4[g] = make_float4(cur_q.x + v_quat.x, cur_q.y + v_quat.y,
                                         cur_q.z + v_quat.z, cur_q.w + v_quat.w);
                }
            }
            if (v_opac_in != 0.f) {
                float v_opac_eff = v_opac_in;
                if (compensations != nullptr) {
                    v_opac_eff *= compensations[vid];
                }
                const float v_raw_opac =
                    v_opac_eff * geosun::splat::core::sigmoid_derivative_from_logit(opacities[g]);
                if (v_raw_opac != 0.f) {
                    v_opacities[g] += v_raw_opac;
                }
            }
        }

        __global__ void __launch_bounds__(256, 4) visible_splat_aos_vjp_scatter_kernel(
            const VisibleSplat* __restrict__ visible_splats,
            const float* __restrict__ means,
            const float* __restrict__ quats,
            const float* __restrict__ scales,
            const float* __restrict__ opacities,
            const float* __restrict__ compensations,
            const float* __restrict__ dilations,
            const int32_t* __restrict__ vis_gids,
            const float* __restrict__ viewmats0,
            const bool global_shutter,
            const uint32_t channels,
            const CompactVjpGradBuf compact_vjp,
            float* __restrict__ v_means,
            float* __restrict__ v_quats,
            float* __restrict__ v_scales,
            float* __restrict__ v_colors,
            float* __restrict__ v_opacities,
            float* __restrict__ densification_weight,
            float* __restrict__ densification_error,
            float* __restrict__ edge_score_out,
            float* __restrict__ blend_peak_out,
            const bool overwrite_v_colors,
            const float* __restrict__ ref_viewmat,
            const bool v_colors_rgb_only,
            const bool skip_untouched_v_colors,
            const FusedScatterPostBwd fused) {
            (void)viewmats0;
            (void)global_shutter;
            __shared__ float s_ref_v[12];
            __shared__ float s_cam_pos[3];
            const bool need_ref = (channels == 8u && ref_viewmat != nullptr);
            const bool need_share = (fused.shares_out != nullptr && fused.cam_pos != nullptr);
            if (need_ref && threadIdx.x < 12) {
                s_ref_v[threadIdx.x] = ref_viewmat[threadIdx.x];
            }
            if (need_share && threadIdx.x < 3) {
                s_cam_pos[threadIdx.x] = fused.cam_pos[threadIdx.x];
            }
            if (need_ref || need_share) {
                __syncthreads();
            }

            const uint32_t lane = threadIdx.x & 31u;
            const uint32_t vid = blockIdx.x * blockDim.x + threadIdx.x;
            const bool in_range = (vid < compact_vjp.nnz);
            const bool do_clear = compact_vjp.clear_after_scatter;

            const float4* const line4 =
                in_range ? reinterpret_cast<const float4*>(compact_vjp.aos + vid) : nullptr;
            // Sector 2 first: v4 = (rgb0, rgb1, rgb2, blend_peak).
            // Fast path: whenever blend_peak_out is active, bwd_micro_kernel writes
            // f[19] = fac > 0 on every hitting splat. If f[19] == 0,
            // no pixel hit this splat and all slots are guaranteed zero — skip reading
            // the remaining 96 bytes of CompactVjpLine (and skip clearing it).
            const float4 v4 = in_range ? line4[4] : make_float4(0.f, 0.f, 0.f, 0.f);
            const bool is_touched = in_range && ((blend_peak_out == nullptr) || (v4.w > 0.0f));
            const uint32_t active_mask =
                do_clear ? __ballot_sync(0xffffffffu, is_touched) : 0u;

            const uint32_t v_color_stride =
                (v_colors_rgb_only && channels >= 3u) ? 3u : splat_color_stride_for_channels(channels);

            auto handle_untouched = [&]() {
                if (fused.edge_score_compact != nullptr) {
                    fused.edge_score_compact[vid] = 0.f;
                }
                if (fused.edge_weight_compact != nullptr) {
                    fused.edge_weight_compact[vid] = 0.f;
                }
                if (need_share) {
                    const int32_t g_sh = (vis_gids != nullptr) ? vis_gids[vid] : static_cast<int32_t>(vid);
                    if (compact_vjp.active_trainable_count == 0u ||
                        static_cast<uint32_t>(g_sh) < compact_vjp.active_trainable_count) {
                        const float* const mp = means + static_cast<size_t>(g_sh) * 3u;
                        const float* const sp = scales + static_cast<size_t>(g_sh) * 3u;
                        const float4 q_sh = reinterpret_cast<const float4*>(quats)[g_sh];
                        const float share = geosun::splat::training::gaussian_screen_share(
                            mp[0], mp[1], mp[2], s_cam_pos[0], s_cam_pos[1], s_cam_pos[2],
                            sp[0], sp[1], sp[2], q_sh.x, q_sh.y, q_sh.z, q_sh.w, opacities[g_sh]);
                        fused.shares_out[g_sh] = fmaxf(fused.shares_out[g_sh], share);
                    }
                }
                if (v_colors != nullptr && overwrite_v_colors && !skip_untouched_v_colors) {
                    float* const vc = v_colors + static_cast<size_t>(vid) * v_color_stride;
                    if (v_color_stride == 6u) {
                        if ((reinterpret_cast<uintptr_t>(vc) & 7u) == 0u) {
                            float2* const vc2 = reinterpret_cast<float2*>(vc);
                            vc2[0] = make_float2(0.f, 0.f);
                            vc2[1] = make_float2(0.f, 0.f);
                            vc2[2] = make_float2(0.f, 0.f);
                        } else {
                            for (uint32_t c = 0; c < 6u; ++c) vc[c] = 0.f;
                        }
                    } else if (v_color_stride == 3u) {
                        vc[0] = 0.f;
                        vc[1] = 0.f;
                        vc[2] = 0.f;
                    } else {
                        for (uint32_t c = 0; c < v_color_stride; ++c) vc[c] = 0.f;
                    }
                }
            };

            const bool compact_geom = compact_vjp.compact_geom_out;
            vec3 out_mean{0.f};
            vec4 out_quat{0.f};
            vec3 out_scale{0.f};
            float out_opac = 0.f;

            auto process_lane = [&]() {
            if (!in_range) {
                return;
            }
            if (!is_touched) {
                handle_untouched();
                return;
            }

            // Frozen external coarse proxy splats ([active_trainable_count, N_total)) participate
            // in exact depth-sorted forward & pixel-backward transmittance propagation, but receive
            // zero parameter/color/meta gradient writeback. Warp-coalesced AoS clear still runs below.
            const int32_t g = (vis_gids != nullptr) ? vis_gids[vid] : static_cast<int32_t>(vid);
            if (compact_vjp.active_trainable_count > 0u &&
                static_cast<uint32_t>(g) >= compact_vjp.active_trainable_count) {
                if (fused.edge_score_compact != nullptr) {
                    fused.edge_score_compact[vid] = 0.f;
                }
                if (fused.edge_weight_compact != nullptr) {
                    fused.edge_weight_compact[vid] = 0.f;
                }
                if (v_colors != nullptr && overwrite_v_colors) {
                    float* const vc = v_colors + static_cast<size_t>(vid) * v_color_stride;
                    for (uint32_t c = 0; c < v_color_stride; ++c) {
                        vc[c] = 0.f;
                    }
                }
                return;
            }

            const float4 v0 = line4[0]; // m00, m01, m02, m10
            const float4 v1 = line4[1]; // m11, m12, m20, m21
            const float4 v2 = line4[2]; // m22, vg0, vg1, vg2
            const float v_opac_in = compact_vjp.aos[vid].f[12];
            const float4 v5 = line4[5]; // dens_w, dens_e, edge_score, pad
            const float4 v6 = (channels == 8u) ? line4[6] : make_float4(0.f, 0.f, 0.f, 0.f); // norm0, norm1, norm2, pad
            const float4 v7 = (channels == 8u) ? line4[7] : make_float4(0.f, 0.f, 0.f, 0.f); // normal_prior: Tx, Ty, Tz, W

            if (v_colors != nullptr) {
                float* const vc = v_colors + static_cast<size_t>(vid) * v_color_stride;
                if (overwrite_v_colors) {
                    if (v_color_stride == 6u) {
                        if ((reinterpret_cast<uintptr_t>(vc) & 7u) == 0u) {
                            float2* const vc2 = reinterpret_cast<float2*>(vc);
                            vc2[0] = make_float2(v4.x, v4.y);
                            vc2[1] = make_float2(v4.z, v6.x);
                            vc2[2] = make_float2(v6.y, v6.z);
                        } else {
                            vc[0] = v4.x;
                            vc[1] = v4.y;
                            vc[2] = v4.z;
                            vc[3] = v6.x;
                            vc[4] = v6.y;
                            vc[5] = v6.z;
                        }
                    } else if (v_color_stride == 3u) {
                        vc[0] = v4.x;
                        vc[1] = v4.y;
                        vc[2] = v4.z;
                    } else {
                        for (uint32_t c = 0; c < v_color_stride; ++c) {
                            vc[c] = 0.f;
                        }
                    }
                } else {
                    if (v_color_stride == 6u) {
                        if (v4.x != 0.f) vc[0] += v4.x;
                        if (v4.y != 0.f) vc[1] += v4.y;
                        if (v4.z != 0.f) vc[2] += v4.z;
                        if (v6.x != 0.f) vc[3] += v6.x;
                        if (v6.y != 0.f) vc[4] += v6.y;
                        if (v6.z != 0.f) vc[5] += v6.z;
                    } else if (v_color_stride == 3u) {
                        if (v4.x != 0.f) vc[0] += v4.x;
                        if (v4.y != 0.f) vc[1] += v4.y;
                        if (v4.z != 0.f) vc[2] += v4.z;
                    }
                }
            }

            const bool has_geom = (v2.y != 0.f || v2.z != 0.f || v2.w != 0.f ||
                                   v0.x != 0.f || v0.y != 0.f || v0.z != 0.f ||
                                   v0.w != 0.f || v1.x != 0.f || v1.y != 0.f ||
                                   v1.z != 0.f || v1.w != 0.f || v2.x != 0.f);
            const bool has_norm_bwd = (channels == 8u && ref_viewmat != nullptr &&
                                       (v6.x != 0.f || v6.y != 0.f || v6.z != 0.f));
            const bool has_norm_flat = (channels == 8u && ref_viewmat != nullptr && v7.w > 0.f);
            const bool has_opac = (v_opac_in != 0.f);
            const bool has_meta = (v5.x != 0.f || v5.y != 0.f || v5.z != 0.f || v4.w > 0.f);
            if (!has_geom && !has_norm_bwd && !has_norm_flat && !has_opac && !has_meta && !need_share) {
                if (fused.edge_score_compact != nullptr) {
                    fused.edge_score_compact[vid] = 0.f;
                }
                if (fused.edge_weight_compact != nullptr) {
                    fused.edge_weight_compact[vid] = 0.f;
                }
                return;
            }

            // g = vis_gids[vid] already resolved above; strictly unique across vid in [0, nnz).
            vec3 cached_scale{0.f};
            bool have_scale = false;
            vec3 cached_mean{0.f};
            bool have_mean = false;
            vec4 cached_quat{1.f, 0.f, 0.f, 0.f};
            bool have_quat = false;
            if (has_geom || has_norm_bwd || has_norm_flat) {
                const vec4 quat = reinterpret_cast<const vec4*>(quats)[g];
                cached_quat = quat;
                have_quat = true;
                const vec3 raw_scale = reinterpret_cast<const vec3*>(scales)[g];
                cached_scale = raw_scale;
                have_scale = true;
                const mat3 R = quat_to_rotmat(quat);
                vec3 v_log_scale{0.f};
                vec4 v_quat{0.f};
                if (has_geom) {
                    const vec3 v_gro_sum{v2.y, v2.z, v2.w};
                    mat3 v_Mt_sum(
                        v0.x, v0.y, v0.z,
                        v0.w, v1.x, v1.y,
                        v1.z, v1.w, v2.x);
                    const vec3 s0 = activated_scale(raw_scale);
                    const vec3 scale_act = (dilations != nullptr) ? dilated_scale(s0, dilations[vid]) : s0;
                    // R and scale_act are already in registers; avoid 48 B/splat DRAM read of visible_splats.
                    (void)visible_splats;
                    const mat3 Mt = glm::transpose(R * inverse_scale_matrix(scale_act));
                    const vec3 v_mean = -(glm::transpose(Mt) * v_gro_sum);
                    vec3 v_scale{0.f};
                    quat_scale_to_preci_half_vjp(quat, scale_act, R, glm::transpose(v_Mt_sum), v_quat, v_scale);
                    const vec3 scale_chain = (dilations == nullptr) ? scale_act : (s0 * s0 / scale_act);
                    v_log_scale = v_scale * scale_chain;
                    if (compact_geom) {
                        out_mean = v_mean;
                    } else {
                        if (v_mean.x != 0.f) v_means[3 * g + 0] += v_mean.x;
                        if (v_mean.y != 0.f) v_means[3 * g + 1] += v_mean.y;
                        if (v_mean.z != 0.f) v_means[3 * g + 2] += v_mean.z;
                    }
                }
                if (has_norm_bwd || has_norm_flat) {
                    // Unified geometry_features_bwd + normal covariance flatness VJP:
                    // matches GeometryFeatures.cu features_kernel<true> exactly.
                    const mat3 V(
                        s_ref_v[0], s_ref_v[4], s_ref_v[8],
                        s_ref_v[1], s_ref_v[5], s_ref_v[9],
                        s_ref_v[2], s_ref_v[6], s_ref_v[10]);
                    mat3 gR(0.f);
                    if (has_norm_bwd) {
                        const vec3 mean_g = reinterpret_cast<const vec3*>(means)[g];
                        cached_mean = mean_g;
                        have_mean = true;
                        const vec3 p = V * mean_g + vec3(s_ref_v[3], s_ref_v[7], s_ref_v[11]);
                        const int axis = (raw_scale.x <= raw_scale.y && raw_scale.x <= raw_scale.z)
                                             ? 0
                                             : (raw_scale.y <= raw_scale.z ? 1 : 2);
                        const vec3 normal = V * (axis == 0 ? R[0] : (axis == 1 ? R[1] : R[2]));
                        const float sign = glm::dot(normal, p) > 0.f ? -1.f : 1.f;
                        const vec3 gn = sign * (glm::transpose(V) * vec3(v6.x, v6.y, v6.z));
                        if (axis == 0) gR[0] = gn;
                        else if (axis == 1) gR[1] = gn;
                        else gR[2] = gn;
                    }
                    bool has_gR = has_norm_bwd;
                    if (has_norm_flat) {
                        const float qn2 = glm::dot(quat, quat);
                        if (qn2 >= 1.0e-8f && isfinite(qn2)) {
                            has_gR |= accumulate_normal_flatness_vjp(raw_scale, R, V, v7, v_log_scale, gR);
                        }
                    }
                    if (has_gR) {
                        quat_to_rotmat_vjp(quat, gR, v_quat);
                    }
                }
                if (compact_geom) {
                    out_scale = v_log_scale;
                    out_quat = v_quat;
                } else {
                    if (v_log_scale.x != 0.f) v_scales[3 * g + 0] += v_log_scale.x;
                    if (v_log_scale.y != 0.f) v_scales[3 * g + 1] += v_log_scale.y;
                    if (v_log_scale.z != 0.f) v_scales[3 * g + 2] += v_log_scale.z;
                    if (v_quat.x != 0.f || v_quat.y != 0.f || v_quat.z != 0.f || v_quat.w != 0.f) {
                        float4* const vq4 = reinterpret_cast<float4*>(v_quats);
                        const float4 cur_q = vq4[g];
                        vq4[g] = make_float4(cur_q.x + v_quat.x, cur_q.y + v_quat.y,
                                             cur_q.z + v_quat.z, cur_q.w + v_quat.w);
                    }
                }
            }
            float cached_opac_raw = 0.f;
            bool have_opac = false;
            if (has_opac) {
                float v_opac_eff = v_opac_in;
                if (compensations != nullptr) {
                    v_opac_eff *= compensations[vid];
                }
                cached_opac_raw = opacities[g];
                have_opac = true;
                const float v_raw_opac =
                    v_opac_eff * geosun::splat::core::sigmoid_derivative_from_logit(cached_opac_raw);
                if (compact_geom) {
                    out_opac = v_raw_opac;
                } else if (v_raw_opac != 0.f) {
                    v_opacities[g] += v_raw_opac;
                }
            }
            if (need_share) {
                const vec3 m_sh = have_mean ? cached_mean : reinterpret_cast<const vec3*>(means)[g];
                const vec3 s_sh = have_scale ? cached_scale : reinterpret_cast<const vec3*>(scales)[g];
                const vec4 q_sh = have_quat ? cached_quat : reinterpret_cast<const vec4*>(quats)[g];
                const float op_sh = have_opac ? cached_opac_raw : opacities[g];
                const float share = geosun::splat::training::gaussian_screen_share(
                    m_sh.x, m_sh.y, m_sh.z, s_cam_pos[0], s_cam_pos[1], s_cam_pos[2],
                    s_sh.x, s_sh.y, s_sh.z, q_sh.x, q_sh.y, q_sh.z, q_sh.w, op_sh);
                fused.shares_out[g] = fmaxf(fused.shares_out[g], share);
            }
            if (has_meta) {
                if (fused.mrnf_fold && fused.refine_weight != nullptr && fused.dens_cov_sum != nullptr) {
                    geosun::splat::training::mrnf_fold_step_stats_at(
                        static_cast<size_t>(g), v5.x, v5.y, v4.w,
                        fused.refine_weight,
                        fused.dens_cov_sum,
                        fused.dens_err_cnt,
                        fused.coverage_views,
                        fused.coverage_peak_sum,
                        fused.coverage_sq_sum);
                } else {
                    if (densification_weight != nullptr && v5.x != 0.f) {
                        densification_weight[g] += v5.x;
                    }
                    if (densification_error != nullptr && v5.y != 0.f) {
                        densification_error[g] += v5.y;
                    }
                }
                if (fused.edge_score_compact != nullptr) {
                    float s_norm = (v5.z > 0.f && isfinite(v5.z)) ? v5.z : 0.f;
                    const bool use_cov_w = (fused.edge_min_coverage > 0.f);
                    const bool cov_ok = (v5.x > 0.f && isfinite(v5.x));
                    if (s_norm > 0.f && use_cov_w && cov_ok) {
                        s_norm /= fmaxf(v5.x, fused.edge_min_coverage);
                    }
                    fused.edge_score_compact[vid] = s_norm;
                    const float ew = use_cov_w
                                         ? (cov_ok ? v5.x : (s_norm > 0.f ? 1.0f : 0.f))
                                         : ((s_norm > 0.f || (v4.w > 0.f && isfinite(v4.w))) ? 1.0f : 0.f);
                    if (fused.edge_weight_compact != nullptr) {
                        fused.edge_weight_compact[vid] = ew;
                    }
                    if (fused.edge_view_counts != nullptr && ew > 0.f) {
                        fused.edge_view_counts[g] += ew;
                    }
                } else if (edge_score_out != nullptr && v5.z != 0.f) {
                    edge_score_out[g] += v5.z;
                }
                if (blend_peak_out != nullptr && v4.w > 0.f) {
                    blend_peak_out[g] = fused.mrnf_fold ? v4.w : fmaxf(blend_peak_out[g], v4.w);
                }
                if (fused.active_block_bp != nullptr && v4.w > 0.f) {
                    const uint32_t warp_idx = static_cast<uint32_t>(g) >> 5;
                    uint32_t* const word_ptr =
                        reinterpret_cast<uint32_t*>(fused.active_block_bp) + (warp_idx >> 5);
                    const uint32_t bit = 1u << (warp_idx & 31u);
                    if ((__ldcg(word_ptr) & bit) == 0u) {
                        atomicOr(word_ptr, bit);
                    }
                }
                if (fused.mrnf_fold && fused.blend_peak != nullptr && fused.renders != nullptr && v4.w > 0.f) {
                    fused.renders[g] = __float2half_rn(
                        fminf(__half2float(fused.renders[g]) + 1.0f, geosun::splat::training::kMrnfCountSatFp16));
                    if (fused.rendered_count != nullptr) {
                        fused.rendered_count[g] = __float2half_rn(
                            fminf(__half2float(fused.rendered_count[g]) + 1.0f,
                                  geosun::splat::training::kMrnfCountSatFp16));
                    }
                    const float scaled =
                        fminf(v4.w * fused.blend_peak_inv_scale, geosun::splat::training::kMrnfFp16Max);
                    if (scaled > __half2float(fused.blend_peak[g])) {
                        fused.blend_peak[g] = __float2half_rn(scaled);
                    }
                }
            } else {
                if (fused.edge_score_compact != nullptr) {
                    fused.edge_score_compact[vid] = 0.f;
                }
                if (fused.edge_weight_compact != nullptr) {
                    fused.edge_weight_compact[vid] = 0.f;
                }
            }
            }; // process_lane
            process_lane();

            // Reconverge all warp lanes before any lane clears f[12..31] or overwrites f[0..11]
            // (required under Volta+ Independent Thread Scheduling so untouched lanes cannot
            // zero aos[base_vid + k].f[lane] while touched lane k is still reading it).
            if (do_clear || compact_geom) {
                __syncwarp();
            }

            // Warp-coalesced 128B full-line zero clear of touched CompactVjpLine entries,
            // maintaining the all-zero invariant for persistent AoS reuse without a full memset.
            // In compact_geom_out mode, f[12..31] are cleared here and f[0..11] are overwritten
            // in-place with compact geometry gradients (v_mean, v_quat, v_scale, v_opac).
            if (do_clear && active_mask != 0u) {
                if (!compact_geom || lane >= 12u) {
                    uint32_t m = active_mask;
                    const uint32_t base_vid = vid - lane;
                    while (m != 0u) {
                        const uint32_t k = static_cast<uint32_t>(__ffs(static_cast<int>(m)) - 1);
                        m &= m - 1u;
                        compact_vjp.aos[base_vid + k].f[lane] = 0.0f;
                    }
                }
            }
            if (compact_geom && is_touched) {
                float4* const out4 = reinterpret_cast<float4*>(compact_vjp.aos + vid);
                out4[0] = make_float4(out_mean.x, out_mean.y, out_mean.z, 0.0f);
                out4[1] = make_float4(out_quat.x, out_quat.y, out_quat.z, out_quat.w);
                out4[2] = make_float4(out_scale.x, out_scale.y, out_scale.z, out_opac);
            }
        }

        // Coalesced clear of aos[0..nnz-1].f[0..11]: 4 threads per CompactVjpLine (lanes 0..2
        // write the 3 contiguous float4s = 48B; 64 lines per 256-thread block) so every
        // store group hits consecutive sectors instead of striding 128B per thread.
        __global__ void clear_compact_geom_aos_kernel(
            CompactVjpLine* __restrict__ aos,
            const uint32_t nnz) {
            const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
            const uint32_t vid = tid >> 2;
            const uint32_t vec = tid & 3u;
            if (vid >= nnz || vec >= 3u) {
                return;
            }
            reinterpret_cast<float4*>(aos + vid)[vec] = make_float4(0.f, 0.f, 0.f, 0.f);
        }

        __global__ void clear_gid_to_vis_sparse_kernel(
            const int32_t* __restrict__ vis_gids,
            const uint32_t nnz,
            int32_t* __restrict__ gid_to_vis,
            const uint32_t model_n) {
            const uint32_t vid = blockIdx.x * blockDim.x + threadIdx.x;
            if (vid >= nnz) {
                return;
            }
            const int32_t g = vis_gids[vid];
            if (g >= 0 && static_cast<uint32_t>(g) < model_n) {
                gid_to_vis[g] = -1;
            }
        }
    } // namespace

    void launch_visible_splat_vjp_scatter_kernel(
        const VisibleSplat* visible_splats,
        const float* means, const float* quats, const float* scales, const float* opacities,
        const float* compensations, const float* dilations,
        const int32_t* vis_gids,
        const float* viewmats0, bool global_shutter,
        const CompactVjpGradBuf& compact_vjp,
        float* v_means, float* v_quats, float* v_scales, float* v_opacities,
        cudaStream_t stream) {
        if (!compact_vjp.enabled()) {
            return;
        }
        const uint32_t blocks = (compact_vjp.nnz + 255u) / 256u;
        visible_splat_vjp_scatter_kernel<<<blocks, 256u, 0, stream>>>(
            visible_splats, means, quats, scales, opacities,
            compensations, dilations, vis_gids, viewmats0, global_shutter,
            compact_vjp, v_means, v_quats, v_scales, v_opacities);
        LFS_CUDA_LAUNCH_CHECK(stream, "gsplat.visible_splat_vjp_scatter");
    }

    void launch_visible_splat_aos_vjp_scatter_kernel(
        const VisibleSplat* visible_splats,
        const float* means, const float* quats, const float* scales, const float* opacities,
        const float* compensations, const float* dilations,
        const int32_t* vis_gids,
        const float* viewmats0, bool global_shutter,
        const uint32_t channels,
        const CompactVjpGradBuf& compact_vjp,
        float* v_means, float* v_quats, float* v_scales, float* v_colors, float* v_opacities,
        float* densification_weight, float* densification_error,
        float* edge_score_out, float* blend_peak_out,
        const bool overwrite_v_colors,
        cudaStream_t stream,
        const float* ref_viewmat,
        const bool v_colors_rgb_only,
        const bool skip_untouched_v_colors,
        const FusedScatterPostBwd& fused_post_bwd) {
        if (!compact_vjp.aos_enabled()) {
            return;
        }
        const uint32_t blocks = (compact_vjp.nnz + 255u) / 256u;
        visible_splat_aos_vjp_scatter_kernel<<<blocks, 256u, 0, stream>>>(
            visible_splats, means, quats, scales, opacities,
            compensations, dilations, vis_gids, viewmats0, global_shutter,
            channels, compact_vjp, v_means, v_quats, v_scales, v_colors, v_opacities,
            densification_weight, densification_error, edge_score_out, blend_peak_out,
            overwrite_v_colors,
            ref_viewmat, v_colors_rgb_only, skip_untouched_v_colors, fused_post_bwd);
        LFS_CUDA_LAUNCH_CHECK(stream, "gsplat.visible_splat_aos_vjp_scatter");
    }

    void launch_clear_compact_geom_and_gid_to_vis(
        CompactVjpLine* aos,
        const int32_t* vis_gids,
        const uint32_t nnz,
        int32_t* gid_to_vis,
        const uint32_t model_n,
        cudaStream_t stream) {
        if (aos != nullptr && nnz > 0u) {
            const uint32_t blocks = (nnz + 63u) / 64u;
            clear_compact_geom_aos_kernel<<<blocks, 256u, 0, stream>>>(aos, nnz);
            LFS_CUDA_LAUNCH_CHECK(stream, "gsplat.clear_compact_geom_aos");
        }
        if (gid_to_vis != nullptr && model_n > 0u) {
            // When nnz is a substantial fraction of model_n, a sequential memset of gid_to_vis
            // (~0.09 ms for 96 MB on RTX 4090) avoids scattered random writes across L2.
            if (static_cast<uint64_t>(nnz) * 16u >= static_cast<uint64_t>(model_n)) {
                LFS_CUDA_CHECK(cudaMemsetAsync(
                    gid_to_vis, 0xff, static_cast<size_t>(model_n) * sizeof(int32_t), stream));
            } else if (vis_gids != nullptr && nnz > 0u) {
                const uint32_t blocks = (nnz + 255u) / 256u;
                clear_gid_to_vis_sparse_kernel<<<blocks, 256u, 0, stream>>>(
                    vis_gids, nnz, gid_to_vis, model_n);
                LFS_CUDA_LAUNCH_CHECK(stream, "gsplat.clear_gid_to_vis_sparse");
            }
        }
    }

} // namespace gsplat_lfs
