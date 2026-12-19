/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "RasterizeToPixelsFromWorld3DGSBwdImpl.cuh"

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
            __shared__ float3 s_cam_o;
            if (global_shutter && threadIdx.x == 0) {
                const RollingShutterParameters rs_params(viewmats0, nullptr);
                const ShutterPose pose = interpolate_shutter_pose(0.f, rs_params);
                const mat3 R_inv = glm::mat3_cast(glm::inverse(pose.q));
                const vec3 org = -(R_inv * pose.t);
                s_cam_o = make_float3(org.x, org.y, org.z);
            }
            if (global_shutter) {
                __syncthreads();
            }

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
                if (global_shutter) {
                    const vec3 mean_g = reinterpret_cast<const vec3*>(means)[g];
                    const vec3 o_minus_mu = vec3{s_cam_o.x, s_cam_o.y, s_cam_o.z} - mean_g;
                    v_Mt_sum += glm::outerProduct(v_gro_sum, o_minus_mu);
                }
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
                if (v_quat.x != 0.f) v_quats[4 * g + 0] += v_quat.x;
                if (v_quat.y != 0.f) v_quats[4 * g + 1] += v_quat.y;
                if (v_quat.z != 0.f) v_quats[4 * g + 2] += v_quat.z;
                if (v_quat.w != 0.f) v_quats[4 * g + 3] += v_quat.w;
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

} // namespace gsplat_lfs
