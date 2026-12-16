/* Copyright (c) 2026 Geosun. All rights reserved. */

#include "raster_api.hpp"
#include "raster_kernels.cuh"
#include "raster_math.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <type_traits>

namespace geosun::splat::raster {
namespace {

using namespace detail;

constexpr int kMicroTile = 8;
constexpr int kMaxMicroPixels = 64;
constexpr int kMaxInlineSbBwd = 2;
constexpr float kVjpClamp = 1e6f;

__device__ __forceinline__ float safe_clamp_grad(float g) {
    if (!isfinite(g)) {
        return 0.0f;
    }
    return fminf(fmaxf(g, -kVjpClamp), kVjpClamp);
}

__device__ __forceinline__ void flush_atomic(float* dst_global, float val) {
    if (val != 0.0f && isfinite(val)) {
        atomicAdd(dst_global, safe_clamp_grad(val));
    }
}

__global__ void raster_backward_empty_kernel(
    int width,
    int height,
    const SavedMeta* __restrict__ meta,
    const float* __restrict__ v_rgb,
    float* __restrict__ v_bg_rgb) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height || v_bg_rgb == nullptr) {
        return;
    }
    const int pix = y * width + x;
    const int plane = width * height;
    const bool write_bg = (meta != nullptr && meta->bg_is_image != 0u && v_rgb != nullptr);
    if (write_bg) {
        v_bg_rgb[0 * plane + pix] += v_rgb[0 * plane + pix];
        v_bg_rgb[1 * plane + pix] += v_rgb[1 * plane + pix];
        v_bg_rgb[2 * plane + pix] += v_rgb[2 * plane + pix];
    }
}

struct BackwardSmemBase {
    float pix_o_w[4][kMaxMicroPixels][3];
    float pix_d_w[4][kMaxMicroPixels][3];
    int32_t pix_last_c[4][kMaxMicroPixels];
    int32_t pix_med_c[4][kMaxMicroPixels];
    float pix_T[4][kMaxMicroPixels];
    float pix_S[4][kMaxMicroPixels];
    float pix_v_rgb[4][kMaxMicroPixels][3];
    float pix_v_alpha[4][kMaxMicroPixels];
    float pix_v_dc[4][kMaxMicroPixels];
    float pix_v_dvo[4][kMaxMicroPixels];
    float pix_v_med[4][kMaxMicroPixels];
    float pix_v_dm2[4][kMaxMicroPixels];
    float pix_err[4][kMaxMicroPixels];
    float pix_behind[4][kMaxMicroPixels];
    int32_t surv_off[4][64];
};

struct BackwardSmemWithNormal : BackwardSmemBase {
    float pix_v_nc[4][kMaxMicroPixels][3];
};

template <bool HasSb, bool HasNormal>
__global__ void __launch_bounds__(128, 3) raster_backward_kernel(
    const CameraViewPod cam,
    const GaussianViewPod gaussians,
    int num_tiles_x,
    const SavedMeta* __restrict__ meta,
    const uint32_t* __restrict__ tile_ranges,
    const int32_t* __restrict__ sorted_ids,
    const float* __restrict__ final_T_buf,
    const int32_t* __restrict__ last_contrib_buf,
    const int32_t* __restrict__ median_contrib_buf,
    const float* __restrict__ bg_copy_buf,
    const RasterBackwardIn grad_in,
    const GaussianGradOut grad_out) {
    extern __shared__ uint8_t smem_raw[];
    using SmemType = std::conditional_t<HasNormal, BackwardSmemWithNormal, BackwardSmemBase>;
    SmemType& smem = *reinterpret_cast<SmemType*>(smem_raw);

    const int tx = blockIdx.x;
    const int ty = blockIdx.y;
    const uint32_t lane = threadIdx.x; // 0..31
    const uint32_t q = threadIdx.y;    // 0..3 (quadrant warp inside 16x16 macro-tile)

    const int mx = tx * 2 + int(q & 1u);
    const int my = ty * 2 + int(q >> 1);
    if (mx * kMicroTile >= cam.width || my * kMicroTile >= cam.height) {
        return;
    }

    const int plane = cam.width * cam.height;
    const bool bg_is_image = (meta->bg_is_image != 0u);
    const PrecompSplat* __restrict__ precomp_splats = meta->precomp_splats;
    const PrecompSb* __restrict__ precomp_sb = meta->precomp_sb;
    const bool mip_filter = (meta->mip_filter != 0u) || gaussians.mip_filter;
    const int inline_sb = HasSb ? min(gaussians.num_sb_lobes, kMaxInlineSbBwd) : 0;
    const float beta_lo = fmaxf(-4.0f, gaussians.sb_min_beta);
    const float f_avg = fmaxf(sqrtf(fabsf(cam.fx * cam.fy)), 1.0f);
    const float inv_f_avg2 = 1.0f / (f_avg * f_avg);

    // Step A: Write v_bg_rgb and compact active pixels (inside && last_c >= 0) per warp
    int n_active = 0;
    int32_t subtile_max_last = -1;

    for (int pass = 0; pass < 2; ++pass) {
        const int sub_tid = pass * 32 + int(lane);
        const int lx = sub_tid & 7;
        const int ly = sub_tid >> 3;
        const int x = mx * kMicroTile + lx;
        const int y = my * kMicroTile + ly;
        const bool inside = (x < cam.width && y < cam.height);
        const int pix = y * cam.width + x;

        const int32_t last_c = inside ? last_contrib_buf[pix] : -1;
        const float T_final = inside ? final_T_buf[pix] : 1.0f;

        float v_rgb0 = 0.0f, v_rgb1 = 0.0f, v_rgb2 = 0.0f;
        if (inside && grad_in.v_rgb != nullptr) {
            v_rgb0 = grad_in.v_rgb[0 * plane + pix];
            v_rgb1 = grad_in.v_rgb[1 * plane + pix];
            v_rgb2 = grad_in.v_rgb[2 * plane + pix];
        }
        if (inside && grad_out.v_bg_rgb != nullptr && bg_is_image) {
            grad_out.v_bg_rgb[0 * plane + pix] += T_final * v_rgb0;
            grad_out.v_bg_rgb[1 * plane + pix] += T_final * v_rgb1;
            grad_out.v_bg_rgb[2 * plane + pix] += T_final * v_rgb2;
        }

        const bool is_active = inside && (last_c >= 0);
        const unsigned int act_mask = __ballot_sync(0xFFFFFFFFu, is_active);
        if (is_active) {
            const int dst = n_active + __popc(act_mask & ((1u << lane) - 1u));
            f3 o_w, d_w;
            generate_pixel_ray(cam, x, y, o_w, d_w);
            smem.pix_o_w[q][dst][0] = o_w.x;
            smem.pix_o_w[q][dst][1] = o_w.y;
            smem.pix_o_w[q][dst][2] = o_w.z;
            smem.pix_d_w[q][dst][0] = d_w.x;
            smem.pix_d_w[q][dst][1] = d_w.y;
            smem.pix_d_w[q][dst][2] = d_w.z;

            smem.pix_last_c[q][dst] = last_c;
            smem.pix_med_c[q][dst] = median_contrib_buf[pix];
            smem.pix_T[q][dst] = T_final;

            float bg_r = meta->bg_solid[0];
            float bg_g = meta->bg_solid[1];
            float bg_b = meta->bg_solid[2];
            if (bg_is_image && bg_copy_buf != nullptr) {
                bg_r = bg_copy_buf[0 * plane + pix];
                bg_g = bg_copy_buf[1 * plane + pix];
                bg_b = bg_copy_buf[2 * plane + pix];
            }
            smem.pix_S[q][dst] = T_final * (v_rgb0 * bg_r + v_rgb1 * bg_g + v_rgb2 * bg_b);

            smem.pix_v_rgb[q][dst][0] = v_rgb0;
            smem.pix_v_rgb[q][dst][1] = v_rgb1;
            smem.pix_v_rgb[q][dst][2] = v_rgb2;
            smem.pix_v_alpha[q][dst] = grad_in.v_alpha ? grad_in.v_alpha[pix] : 0.0f;
            smem.pix_v_dc[q][dst] = grad_in.v_expected_depth_coupled ? grad_in.v_expected_depth_coupled[pix] : 0.0f;
            smem.pix_v_dvo[q][dst] = grad_in.v_expected_depth_value_only ? grad_in.v_expected_depth_value_only[pix] : 0.0f;
            smem.pix_v_med[q][dst] = grad_in.v_median_depth ? grad_in.v_median_depth[pix] : 0.0f;
            smem.pix_v_dm2[q][dst] = grad_in.v_depth_m2 ? grad_in.v_depth_m2[pix] : 0.0f;

            if constexpr (HasNormal) {
                smem.pix_v_nc[q][dst][0] = grad_in.v_normal_cam_value_only[0 * plane + pix];
                smem.pix_v_nc[q][dst][1] = grad_in.v_normal_cam_value_only[1 * plane + pix];
                smem.pix_v_nc[q][dst][2] = grad_in.v_normal_cam_value_only[2 * plane + pix];
            }
            smem.pix_err[q][dst] = grad_in.pixel_error_map ? grad_in.pixel_error_map[pix] : 0.0f;
            smem.pix_behind[q][dst] = grad_in.behind_surface_limit ? grad_in.behind_surface_limit[pix] : 0.0f;
        }
        n_active += __popc(act_mask);

        int32_t local_last = is_active ? last_c : -1;
        for (int off = 16; off > 0; off >>= 1) {
            local_last = max(local_last, __shfl_xor_sync(0xFFFFFFFFu, local_last, off));
        }
        subtile_max_last = max(subtile_max_last, local_last);
    }

    if (n_active == 0 || subtile_max_last < 0) {
        return;
    }

    const uint32_t tile_id = uint32_t(ty) * uint32_t(num_tiles_x) + uint32_t(tx);
    const uint32_t quad_bit = 1u << q;
    const bool pack_mask = (gaussians.count < (1 << 28));

    const uint32_t range_start = tile_ranges[tile_id * 2 + 0];
    const uint32_t range_end = tile_ranges[tile_id * 2 + 1];
    const int32_t tile_len = int32_t(range_end - range_start);
    const int32_t loop_end = min(tile_len, subtile_max_last + 1);

    const bool need_means = (grad_out.v_means != nullptr);
    const bool need_quats = (grad_out.v_quats != nullptr);
    const bool need_ls = (grad_out.v_log_scales != nullptr);
    const bool need_opac = (grad_out.v_logit_opacities != nullptr);
    const bool need_sh0 = (grad_out.v_sh0 != nullptr);
    const bool need_sb_grad = HasSb && (grad_out.v_sb_lobes != nullptr);
    const bool need_err = (grad_out.splat_error_accum != nullptr && grad_in.pixel_error_map != nullptr);
    const bool need_w = (grad_out.splat_weight_accum != nullptr);
    const bool need_behind = (grad_out.behind_distrust_accum != nullptr && grad_in.behind_surface_limit != nullptr);
    const bool need_front = (grad_out.front_confirm_accum != nullptr && grad_in.behind_surface_limit != nullptr);
    const bool need_blend_peak = (grad_out.blend_peak_accum != nullptr);

    int32_t scan_pos = loop_end - 1;
    while (scan_pos >= 0) {
        // Step B: Back-to-front survivor compaction (32 entries/cycle, up to 64 survivors)
        int surv_count = 0;
        while (surv_count <= 32 && scan_pos >= 0) {
            const int32_t off = scan_pos - int32_t(lane);
            bool match = false;
            if (off >= 0) {
                const uint32_t packed = uint32_t(sorted_ids[range_start + uint32_t(off)]);
                match = pack_mask ? (((packed >> 28) & quad_bit) != 0u) : true;
            }
            const unsigned int m_mask = __ballot_sync(0xFFFFFFFFu, match);
            if (match) {
                const int pos = surv_count + __popc(m_mask & ((1u << lane) - 1u));
                smem.surv_off[q][pos] = off;
            }
            surv_count += __popc(m_mask);
            scan_pos -= 32;
        }

        if (surv_count == 0) {
            continue;
        }

        // Step C: Systolic splat-major wavefront in chunks of <= 32 survivors
        for (int base = 0; base < surv_count; base += 32) {
            const int batch_splats = min(32, surv_count - base);
            const bool active = (int(lane) < batch_splats);
            int32_t my_off = -1;
            int32_t sid = 0;

            float mw0 = 0.0f, mw1 = 0.0f, mw2 = 0.0f;
            float opac = 0.0f;
            float M0 = 0.0f, M1 = 0.0f, M2 = 0.0f;
            float M3 = 0.0f, M4 = 0.0f, M5 = 0.0f;
            float M6 = 0.0f, M7 = 0.0f, M8 = 0.0f;
            float q_mip0 = 1.0f, q_mip1 = 1.0f, q_mip2 = 1.0f;
            float sh0_r = 0.0f, sh0_g = 0.0f, sh0_b = 0.0f;

            float sb_axis[kMaxInlineSbBwd][3] = {};
            float sb_exp[kMaxInlineSbBwd] = {};
            float sb_amp[kMaxInlineSbBwd][3] = {};
            uint32_t sb_beta_mask = 0u;

            if (active) {
                my_off = smem.surv_off[q][base + int(lane)];
                const uint32_t packed = uint32_t(sorted_ids[range_start + uint32_t(my_off)]);
                sid = pack_mask ? int32_t(packed & 0x0FFFFFFFu) : int32_t(packed);

                const PrecompSplat ps = precomp_splats[sid];
                mw0 = ps.mean_w[0];
                mw1 = ps.mean_w[1];
                mw2 = ps.mean_w[2];
                opac = ps.opac;
                M0 = ps.M[0];
                M1 = ps.M[1];
                M2 = ps.M[2];
                M3 = ps.M[3];
                M4 = ps.M[4];
                M5 = ps.M[5];
                M6 = ps.M[6];
                M7 = ps.M[7];
                M8 = ps.M[8];
                q_mip0 = ps.q_mip[0];
                q_mip1 = ps.q_mip[1];
                q_mip2 = ps.q_mip[2];
                sh0_r = fmaxf(ps.sh0_raw[0], 0.0f);
                sh0_g = fmaxf(ps.sh0_raw[1], 0.0f);
                sh0_b = fmaxf(ps.sh0_raw[2], 0.0f);

                if constexpr (HasSb) {
                    const PrecompSb sb = precomp_sb[sid];
                    #pragma unroll
                    for (int l = 0; l < kMaxInlineSbBwd; ++l) {
                        sb_axis[l][0] = sb.axis[l][0];
                        sb_axis[l][1] = sb.axis[l][1];
                        sb_axis[l][2] = sb.axis[l][2];
                        sb_exp[l] = sb.exp[l];
                        sb_amp[l][0] = sb.amp[l][0];
                        sb_amp[l][1] = sb.amp[l][1];
                        sb_amp[l][2] = sb.amp[l][2];
                    }
                    sb_beta_mask = sb.beta_mask;
                }
            }

            bool touched = false;
            float G_M0 = 0.0f, G_M1 = 0.0f, G_M2 = 0.0f;
            float G_M3 = 0.0f, G_M4 = 0.0f, G_M5 = 0.0f;
            float G_M6 = 0.0f, G_M7 = 0.0f, G_M8 = 0.0f;
            float g_ml0 = 0.0f, g_ml1 = 0.0f, g_ml2 = 0.0f;
            float g_q_mip0 = 0.0f, g_q_mip1 = 0.0f, g_q_mip2 = 0.0f;
            float g_logit_opac = 0.0f;
            float g_vc0 = 0.0f, g_vc1 = 0.0f, g_vc2 = 0.0f;
            float g_err = 0.0f, g_w = 0.0f, g_behind = 0.0f, g_front = 0.0f, g_blend_peak = 0.0f;
            float g_vnc0 = 0.0f, g_vnc1 = 0.0f, g_vnc2 = 0.0f;

            float g_mean_sb0 = 0.0f, g_mean_sb1 = 0.0f, g_mean_sb2 = 0.0f;
            float g_sb_amp_w[kMaxInlineSbBwd][3] = {};
            float g_sb_vaxis[kMaxInlineSbBwd][3] = {};
            float g_sb_beta[kMaxInlineSbBwd] = {};

            const int total_steps = batch_splats + n_active - 1;
            for (int t = 0; t < total_steps; ++t, __syncwarp(0xFFFFFFFFu)) {
                const int p = t - int(lane);
                if (active && p >= 0 && p < n_active && my_off <= smem.pix_last_c[q][p]) {
                    const float ox = smem.pix_o_w[q][p][0];
                    const float oy = smem.pix_o_w[q][p][1];
                    const float oz = smem.pix_o_w[q][p][2];
                    const float dx = smem.pix_d_w[q][p][0];
                    const float dy = smem.pix_d_w[q][p][1];
                    const float dz = smem.pix_d_w[q][p][2];

                    const float dox = ox - mw0;
                    const float doy = oy - mw1;
                    const float doz = oz - mw2;

                    const float ogx = M0 * dox + M1 * doy + M2 * doz;
                    const float ogy = M3 * dox + M4 * doy + M5 * doz;
                    const float ogz = M6 * dox + M7 * doy + M8 * doz;

                    const float dgx = M0 * dx + M1 * dy + M2 * dz;
                    const float dgy = M3 * dx + M4 * dy + M5 * dz;
                    const float dgz = M6 * dx + M7 * dy + M8 * dz;

                    const float a_raw = dgx * dgx + dgy * dgy + dgz * dgz;
                    const float a = fmaxf(a_raw, kMinRaySq);
                    const float b = ogx * dgx + ogy * dgy + ogz * dgz;
                    const float tau = -b / a;

                    if (tau > cam.near_plane) {
                        const float xgx = ogx + tau * dgx;
                        const float xgy = ogy + tau * dgy;
                        const float xgz = ogz + tau * dgz;
                        const float rho2 = xgx * xgx + xgy * xgy + xgz * xgz;
                        if (rho2 <= 11.10f) {
                            const float gauss_w = expf(-0.5f * rho2);

                            float c_mip = 1.0f;
                            float N_mip = a_raw;
                            if (mip_filter) {
                                N_mip = q_mip0 * (dgx * dgx) + q_mip1 * (dgy * dgy) + q_mip2 * (dgz * dgz);
                                c_mip = sqrtf(fmaxf(N_mip, 1e-30f) / fmaxf(a_raw, 1e-30f));
                            }

                            const float raw_alpha = opac * c_mip * gauss_w;
                            const float alpha = fminf(kMaxAlpha, raw_alpha);

                            if (alpha >= kMinAlpha) {
                            touched = true;
                            const float one_m_alpha = 1.0f - alpha;
                            const float T_i = smem.pix_T[q][p] / one_m_alpha;
                            const float w_i = T_i * alpha;

                            const float bk_lim = smem.pix_behind[q][p];
                            const bool firewall_color = (bk_lim > 0.0f && tau > bk_lim && T_i < 0.85f);

                            const float vr0 = smem.pix_v_rgb[q][p][0];
                            const float vr1 = smem.pix_v_rgb[q][p][1];
                            const float vr2 = smem.pix_v_rgb[q][p][2];

                            const float vc0 = firewall_color ? 0.0f : (w_i * vr0);
                            const float vc1 = firewall_color ? 0.0f : (w_i * vr1);
                            const float vc2 = firewall_color ? 0.0f : (w_i * vr2);
                            g_vc0 += vc0;
                            g_vc1 += vc1;
                            g_vc2 += vc2;

                            float cr = sh0_r;
                            float cg = sh0_g;
                            float cb = sh0_b;

                            if constexpr (HasSb) {
                                const float dcx = mw0 - ox;
                                const float dcy = mw1 - oy;
                                const float dcz = mw2 - oz;
                                const float dist = sqrtf(dcx * dcx + dcy * dcy + dcz * dcz);
                                if (dist > 1e-8f) {
                                    const float inv_dist = 1.0f / dist;
                                    const float vx = dcx * inv_dist;
                                    const float vy = dcy * inv_dist;
                                    const float vz = dcz * inv_dist;
                                    float v_vx = 0.0f, v_vy = 0.0f, v_vz = 0.0f;

                                    #pragma unroll
                                    for (int l = 0; l < kMaxInlineSbBwd; ++l) {
                                        if (l >= inline_sb) break;
                                        const float cos_sim = vx * sb_axis[l][0] + vy * sb_axis[l][1] + vz * sb_axis[l][2];
                                        if (cos_sim > 1e-7f) {
                                            const float exponent = sb_exp[l];
                                            const float lobe_w = powf(cos_sim, exponent);
                                            cr += sb_amp[l][0] * lobe_w;
                                            cg += sb_amp[l][1] * lobe_w;
                                            cb += sb_amp[l][2] * lobe_w;

                                            if (need_sb_grad) {
                                                g_sb_amp_w[l][0] += vc0 * lobe_w;
                                                g_sb_amp_w[l][1] += vc1 * lobe_w;
                                                g_sb_amp_w[l][2] += vc2 * lobe_w;
                                            }

                                            const float v_lw = vc0 * sb_amp[l][0] + vc1 * sb_amp[l][1] + vc2 * sb_amp[l][2];
                                            const float v_cos = v_lw * exponent * powf(cos_sim, exponent - 1.0f);

                                            if (need_sb_grad) {
                                                g_sb_vaxis[l][0] += v_cos * vx;
                                                g_sb_vaxis[l][1] += v_cos * vy;
                                                g_sb_vaxis[l][2] += v_cos * vz;
                                                if ((sb_beta_mask & (1u << l)) != 0u) {
                                                    g_sb_beta[l] += v_lw * lobe_w * logf(cos_sim) * exponent;
                                                }
                                            }

                                            v_vx += v_cos * sb_axis[l][0];
                                            v_vy += v_cos * sb_axis[l][1];
                                            v_vz += v_cos * sb_axis[l][2];
                                        }
                                    }

                                    if (gaussians.num_sb_lobes > kMaxInlineSbBwd) {
                                        const int base_sb = sid * gaussians.num_sb_lobes * 6;
                                        for (int l = kMaxInlineSbBwd; l < gaussians.num_sb_lobes; ++l) {
                                            const int off = base_sb + l * 6;
                                            const float theta = gaussians.sb_lobes[off + 3];
                                            const float phi = gaussians.sb_lobes[off + 4];
                                            const float sin_t = sinf(theta);
                                            const float cos_t = cosf(theta);
                                            const float sin_p = sinf(phi);
                                            const float cos_p = cosf(phi);
                                            const float ax_x = sin_t * cos_p;
                                            const float ax_y = sin_t * sin_p;
                                            const float ax_z = cos_t;
                                            const float cos_sim = vx * ax_x + vy * ax_y + vz * ax_z;
                                            if (cos_sim > 1e-7f) {
                                                const float raw_r = gaussians.sb_lobes[off + 0];
                                                const float raw_g = gaussians.sb_lobes[off + 1];
                                                const float raw_b = gaussians.sb_lobes[off + 2];
                                                const float raw_beta = gaussians.sb_lobes[off + 5];
                                                const float beta = fminf(fmaxf(raw_beta, beta_lo), 4.0f);
                                                const float exponent = 4.0f * expf(beta);
                                                const float lobe_w = powf(cos_sim, exponent);

                                                const float amp_r = sb_softplus(raw_r);
                                                const float amp_g = sb_softplus(raw_g);
                                                const float amp_b = sb_softplus(raw_b);
                                                cr += amp_r * lobe_w;
                                                cg += amp_g * lobe_w;
                                                cb += amp_b * lobe_w;

                                                const float v_lw = vc0 * amp_r + vc1 * amp_g + vc2 * amp_b;
                                                const float v_cos = v_lw * exponent * powf(cos_sim, exponent - 1.0f);

                                                if (need_sb_grad) {
                                                    flush_atomic(&grad_out.v_sb_lobes[off + 0], vc0 * lobe_w * sb_softplus_deriv(raw_r));
                                                    flush_atomic(&grad_out.v_sb_lobes[off + 1], vc1 * lobe_w * sb_softplus_deriv(raw_g));
                                                    flush_atomic(&grad_out.v_sb_lobes[off + 2], vc2 * lobe_w * sb_softplus_deriv(raw_b));
                                                    flush_atomic(&grad_out.v_sb_lobes[off + 3],
                                                                 v_cos * (vx * cos_t * cos_p + vy * cos_t * sin_p - vz * sin_t));
                                                    flush_atomic(&grad_out.v_sb_lobes[off + 4],
                                                                 v_cos * (-vx * sin_t * sin_p + vy * sin_t * cos_p));
                                                    if (raw_beta > beta_lo && raw_beta < 4.0f) {
                                                        flush_atomic(&grad_out.v_sb_lobes[off + 5], v_lw * lobe_w * logf(cos_sim) * exponent);
                                                    }
                                                }

                                                v_vx += v_cos * ax_x;
                                                v_vy += v_cos * ax_y;
                                                v_vz += v_cos * ax_z;
                                            }
                                        }
                                    }

                                    const float vv_dot = v_vx * vx + v_vy * vy + v_vz * vz;
                                    g_mean_sb0 += inv_dist * (v_vx - vv_dot * vx);
                                    g_mean_sb1 += inv_dist * (v_vy - vv_dot * vy);
                                    g_mean_sb2 += inv_dist * (v_vz - vv_dot * vz);
                                }
                            }

                            const float v_dc = smem.pix_v_dc[q][p];
                            const float v_dm2 = smem.pix_v_dm2[q][p];
                            const float v_tau =
                                w_i * (v_dc + smem.pix_v_dvo[q][p] + 2.0f * v_dm2 * tau) +
                                ((my_off == smem.pix_med_c[q][p]) ? smem.pix_v_med[q][p] : 0.0f);

                            const float u_i =
                                vr0 * cr + vr1 * cg + vr2 * cb +
                                smem.pix_v_alpha[q][p] +
                                v_dc * tau +
                                v_dm2 * (tau * tau);

                            const float S_cur = smem.pix_S[q][p];
                            const float v_alpha = T_i * u_i - S_cur / one_m_alpha;
                            smem.pix_S[q][p] = S_cur + w_i * u_i;
                            smem.pix_T[q][p] = T_i;

                            const float v_raw_alpha = (raw_alpha < kMaxAlpha) ? v_alpha : 0.0f;
                            g_logit_opac += v_raw_alpha * c_mip * gauss_w * opac * (1.0f - opac);
                            const float v_gauss_w = v_raw_alpha * opac * c_mip;
                            const float v_rho2 = -0.5f * gauss_w * v_gauss_w;
                            const float v_c_mip = v_raw_alpha * opac * gauss_w;

                            const float inv_a = 1.0f / a;
                            const float two_vrho2 = 2.0f * v_rho2;
                            const float v_tau_over_a = v_tau * inv_a;

                            const float vogx = two_vrho2 * xgx - v_tau_over_a * dgx;
                            const float vogy = two_vrho2 * xgy - v_tau_over_a * dgy;
                            const float vogz = two_vrho2 * xgz - v_tau_over_a * dgz;

                            float vdgx = two_vrho2 * tau * xgx - v_tau_over_a * (xgx + tau * dgx);
                            float vdgy = two_vrho2 * tau * xgy - v_tau_over_a * (xgy + tau * dgy);
                            float vdgz = two_vrho2 * tau * xgz - v_tau_over_a * (xgz + tau * dgz);

                            if (mip_filter) {
                                const float N_safe = fmaxf(N_mip, 1e-30f);
                                const float a_safe = fmaxf(a_raw, 1e-30f);
                                const float dL_dN = (N_mip > 1e-30f) ? (0.5f * c_mip * v_c_mip / N_safe) : 0.0f;
                                const float dL_da = (a_raw > 1e-30f) ? (-0.5f * c_mip * v_c_mip / a_safe) : 0.0f;
                                vdgx += 2.0f * (dL_dN * q_mip0 + dL_da) * dgx;
                                vdgy += 2.0f * (dL_dN * q_mip1 + dL_da) * dgy;
                                vdgz += 2.0f * (dL_dN * q_mip2 + dL_da) * dgz;
                                g_q_mip0 += dL_dN * (dgx * dgx);
                                g_q_mip1 += dL_dN * (dgy * dgy);
                                g_q_mip2 += dL_dN * (dgz * dgz);
                            }

                            g_ml0 += vogx;
                            g_ml1 += vogy;
                            g_ml2 += vogz;

                            G_M0 += vogx * dox + vdgx * dx;
                            G_M1 += vogx * doy + vdgx * dy;
                            G_M2 += vogx * doz + vdgx * dz;
                            G_M3 += vogy * dox + vdgy * dx;
                            G_M4 += vogy * doy + vdgy * dy;
                            G_M5 += vogy * doz + vdgy * dz;
                            G_M6 += vogz * dox + vdgz * dx;
                            G_M7 += vogz * doy + vdgz * dy;
                            G_M8 += vogz * doz + vdgz * dz;

                            if constexpr (HasNormal) {
                                g_vnc0 += w_i * smem.pix_v_nc[q][p][0];
                                g_vnc1 += w_i * smem.pix_v_nc[q][p][1];
                                g_vnc2 += w_i * smem.pix_v_nc[q][p][2];
                            }

                            g_err += w_i * smem.pix_err[q][p];
                            g_w += w_i;
                            g_blend_peak = fmaxf(g_blend_peak, w_i);
                            if (bk_lim > 0.0f && T_i >= 0.02f) {
                                if (tau > bk_lim) {
                                    g_behind += w_i;
                                } else {
                                    g_front += w_i;
                                }
                            }
                            }
                        }
                    }
                }
            }

            if (active && touched) {
                const PrecompSplat ps = precomp_splats[sid];

                float g_mean0 = -(M0 * g_ml0 + M3 * g_ml1 + M6 * g_ml2);
                float g_mean1 = -(M1 * g_ml0 + M4 * g_ml1 + M7 * g_ml2);
                float g_mean2 = -(M2 * g_ml0 + M5 * g_ml1 + M8 * g_ml2);
                if constexpr (HasSb) {
                    g_mean0 += g_mean_sb0;
                    g_mean1 += g_mean_sb1;
                    g_mean2 += g_mean_sb2;
                }

                // Reconstruct R_g, q_norm, inv_qn, s_raw, s_eff, s_inv ONCE per touched splat
                const float q_raw[4] = {
                    gaussians.quats[sid * 4 + 0],
                    gaussians.quats[sid * 4 + 1],
                    gaussians.quats[sid * 4 + 2],
                    gaussians.quats[sid * 4 + 3]
                };
                float q_norm[4], inv_qn;
                m3 R_g;
                quat_to_rotmat(q_raw, q_norm, inv_qn, R_g);

                const float ls[3] = {
                    gaussians.log_scales[sid * 3 + 0],
                    gaussians.log_scales[sid * 3 + 1],
                    gaussians.log_scales[sid * 3 + 2]
                };
                f3 mc = {0.0f, 0.0f, 0.0f};
                if (mip_filter) {
                    mc = mul_mat3(cam.R_w2c, make_f3(mw0, mw1, mw2)) +
                         make_f3(cam.t_w2c[0], cam.t_w2c[1], cam.t_w2c[2]);
                }
                const float v_mip = mip_filter ? (kMipFilterVar * dot3(mc, mc) * inv_f_avg2) : 0.0f;

                float s_raw[3], s_eff[3], s_inv[3];
                for (int k = 0; k < 3; ++k) {
                    s_raw[k] = fmaxf(expf(ls[k]), kMinScale);
                    s_eff[k] = mip_filter ? sqrtf(s_raw[k] * s_raw[k] + v_mip) : s_raw[k];
                    s_inv[k] = fminf(1.0f / s_eff[k], kMaxInvScale);
                }

                // v_s_inv[k] = dot(G_M[k, :], R_g[:, k])
                const float v_s_inv[3] = {
                    G_M0 * R_g.m[0] + G_M1 * R_g.m[3] + G_M2 * R_g.m[6],
                    G_M3 * R_g.m[1] + G_M4 * R_g.m[4] + G_M5 * R_g.m[7],
                    G_M6 * R_g.m[2] + G_M7 * R_g.m[5] + G_M8 * R_g.m[8]
                };

                float g_ls[3] = {0.0f, 0.0f, 0.0f};
                if (!mip_filter) {
                    for (int k = 0; k < 3; ++k) {
                        const bool above_min = (expf(ls[k]) > kMinScale) && ((1.0f / s_eff[k]) <= kMaxInvScale);
                        g_ls[k] = above_min ? (-v_s_inv[k] * s_inv[k]) : 0.0f;
                    }
                } else {
                    const float dlnr[3] = {
                        q_mip1 * g_q_mip1 + q_mip2 * g_q_mip2,
                        q_mip0 * g_q_mip0 + q_mip2 * g_q_mip2,
                        q_mip0 * g_q_mip0 + q_mip1 * g_q_mip1
                    };
                    float v_vmip = 0.0f;
                    for (int k = 0; k < 3; ++k) {
                        const float sr2 = s_raw[k] * s_raw[k];
                        const float si = s_inv[k];
                        const float v_ek_sq = -0.5f * v_s_inv[k] * (si * si * si) - dlnr[k] * (si * si);
                        v_vmip += v_ek_sq;
                        if (expf(ls[k]) > kMinScale) {
                            g_ls[k] = 2.0f * sr2 * v_ek_sq + 2.0f * dlnr[k];
                        }
                    }
                    const float scale_vmip = 2.0f * kMipFilterVar * v_vmip * inv_f_avg2;
                    const f3 v_mean_mip = mul_mat3_t(cam.R_w2c, scale_vmip * mc);
                    g_mean0 += v_mean_mip.x;
                    g_mean1 += v_mean_mip.y;
                    g_mean2 += v_mean_mip.z;
                }

                // G_R[m*3 + k] = G_M[k*3 + m] * s_inv[k]
                float G_R[9] = {
                    G_M0 * s_inv[0], G_M3 * s_inv[1], G_M6 * s_inv[2],
                    G_M1 * s_inv[0], G_M4 * s_inv[1], G_M7 * s_inv[2],
                    G_M2 * s_inv[0], G_M5 * s_inv[1], G_M8 * s_inv[2]
                };

                if constexpr (HasNormal) {
                    const int k_min = int(ps.k_min_f + 0.5f);
                    const f3 v_nc_w = ps.flip_sign * mul_mat3_t(cam.R_w2c, make_f3(g_vnc0, g_vnc1, g_vnc2));
                    G_R[0 * 3 + k_min] += v_nc_w.x;
                    G_R[1 * 3 + k_min] += v_nc_w.y;
                    G_R[2 * 3 + k_min] += v_nc_w.z;
                }

                float g_quat[4];
                quat_to_rotmat_vjp(q_norm, inv_qn, G_R, g_quat);

                if (need_means) {
                    flush_atomic(&grad_out.v_means[sid * 3 + 0], g_mean0);
                    flush_atomic(&grad_out.v_means[sid * 3 + 1], g_mean1);
                    flush_atomic(&grad_out.v_means[sid * 3 + 2], g_mean2);
                }
                if (need_quats) {
                    flush_atomic(&grad_out.v_quats[sid * 4 + 0], g_quat[0]);
                    flush_atomic(&grad_out.v_quats[sid * 4 + 1], g_quat[1]);
                    flush_atomic(&grad_out.v_quats[sid * 4 + 2], g_quat[2]);
                    flush_atomic(&grad_out.v_quats[sid * 4 + 3], g_quat[3]);
                }
                if (need_ls) {
                    flush_atomic(&grad_out.v_log_scales[sid * 3 + 0], g_ls[0]);
                    flush_atomic(&grad_out.v_log_scales[sid * 3 + 1], g_ls[1]);
                    flush_atomic(&grad_out.v_log_scales[sid * 3 + 2], g_ls[2]);
                }
                if (need_opac) {
                    flush_atomic(&grad_out.v_logit_opacities[sid], g_logit_opac);
                }
                if (need_sh0) {
                    flush_atomic(&grad_out.v_sh0[sid * 3 + 0], (ps.sh0_raw[0] > 0.0f) ? (g_vc0 * kShC0) : 0.0f);
                    flush_atomic(&grad_out.v_sh0[sid * 3 + 1], (ps.sh0_raw[1] > 0.0f) ? (g_vc1 * kShC0) : 0.0f);
                    flush_atomic(&grad_out.v_sh0[sid * 3 + 2], (ps.sh0_raw[2] > 0.0f) ? (g_vc2 * kShC0) : 0.0f);
                }
                if constexpr (HasSb) {
                    if (need_sb_grad && inline_sb > 0) {
                        const int base_sb = sid * gaussians.num_sb_lobes * 6;
                        #pragma unroll
                        for (int l = 0; l < kMaxInlineSbBwd; ++l) {
                            if (l >= inline_sb) break;
                            const int off = base_sb + l * 6;
                            const float raw_r = gaussians.sb_lobes[off + 0];
                            const float raw_g = gaussians.sb_lobes[off + 1];
                            const float raw_b = gaussians.sb_lobes[off + 2];
                            const float theta = gaussians.sb_lobes[off + 3];
                            const float phi = gaussians.sb_lobes[off + 4];
                            const float sin_t = sinf(theta);
                            const float cos_t = cosf(theta);
                            const float sin_p = sinf(phi);
                            const float cos_p = cosf(phi);

                            flush_atomic(&grad_out.v_sb_lobes[off + 0], g_sb_amp_w[l][0] * sb_softplus_deriv(raw_r));
                            flush_atomic(&grad_out.v_sb_lobes[off + 1], g_sb_amp_w[l][1] * sb_softplus_deriv(raw_g));
                            flush_atomic(&grad_out.v_sb_lobes[off + 2], g_sb_amp_w[l][2] * sb_softplus_deriv(raw_b));
                            flush_atomic(&grad_out.v_sb_lobes[off + 3],
                                         g_sb_vaxis[l][0] * (cos_t * cos_p) +
                                             g_sb_vaxis[l][1] * (cos_t * sin_p) +
                                             g_sb_vaxis[l][2] * (-sin_t));
                            flush_atomic(&grad_out.v_sb_lobes[off + 4],
                                         g_sb_vaxis[l][0] * (-sin_t * sin_p) +
                                             g_sb_vaxis[l][1] * (sin_t * cos_p));
                            flush_atomic(&grad_out.v_sb_lobes[off + 5], g_sb_beta[l]);
                        }
                    }
                }
                if (need_err) {
                    flush_atomic(&grad_out.splat_error_accum[sid], g_err);
                }
                if (need_w) {
                    flush_atomic(&grad_out.splat_weight_accum[sid], g_w);
                }
                if (need_behind) {
                    flush_atomic(&grad_out.behind_distrust_accum[sid], g_behind);
                }
                if (need_front && g_front > 0.0f) {
                    flush_atomic(&grad_out.front_confirm_accum[sid], g_front);
                }
                if (need_blend_peak && g_blend_peak > 0.0f) {
                    atomicMaxFloat(&grad_out.blend_peak_accum[sid], g_blend_peak);
                }
                if (grad_out.splat_touched != nullptr) {
                    grad_out.splat_touched[sid] = 1;
                }
            }
        }
    }
}

template <bool HasSb, bool HasNormal>
void launch_backward_variant(
    dim3 grid,
    dim3 block,
    cudaStream_t stream,
    const CameraViewPod& cam,
    const GaussianViewPod& gaussians,
    int num_tiles_x,
    const SavedMeta* meta,
    const uint32_t* tile_ranges,
    const int32_t* sorted_ids,
    const float* final_T_buf,
    const int32_t* last_contrib_buf,
    const int32_t* median_contrib_buf,
    const float* bg_copy_buf,
    const RasterBackwardIn& grad_in,
    const GaussianGradOut& grad_out) {
    using SmemType = std::conditional_t<HasNormal, BackwardSmemWithNormal, BackwardSmemBase>;
    constexpr size_t smem_bytes = sizeof(SmemType);
    static const bool configured = []() {
        auto* fn = &raster_backward_kernel<HasSb, HasNormal>;
        cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem_bytes));
        cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        return true;
    }();
    (void)configured;

    raster_backward_kernel<HasSb, HasNormal><<<grid, block, smem_bytes, stream>>>(
        cam, gaussians, num_tiles_x, meta, tile_ranges, sorted_ids,
        final_T_buf, last_contrib_buf, median_contrib_buf, bg_copy_buf,
        grad_in, grad_out);
}

} // namespace

bool rasterize_backward(
    const CameraViewPod& cam,
    const GaussianViewPod& gaussians,
    const RasterSavedState& saved,
    ScratchAllocator /*scratch*/,
    const RasterBackwardIn& grad_in,
    const GaussianGradOut& grad_out,
    cudaStream_t stream) {
    if (cam.width <= 0 || cam.height <= 0 || cam.fx <= 0.0f || cam.fy <= 0.0f) {
        return false;
    }
    if (cam.model_id != 1 && cam.model_id != 5) {
        return false;
    }

    const int N = gaussians.count;
    if (N > 0) {
        if (grad_out.v_means && cudaMemsetAsync(grad_out.v_means, 0, size_t(N) * 3 * sizeof(float), stream) != cudaSuccess) return false;
        if (grad_out.v_quats && cudaMemsetAsync(grad_out.v_quats, 0, size_t(N) * 4 * sizeof(float), stream) != cudaSuccess) return false;
        if (grad_out.v_log_scales && cudaMemsetAsync(grad_out.v_log_scales, 0, size_t(N) * 3 * sizeof(float), stream) != cudaSuccess) return false;
        if (grad_out.v_logit_opacities && cudaMemsetAsync(grad_out.v_logit_opacities, 0, size_t(N) * sizeof(float), stream) != cudaSuccess) return false;
        if (grad_out.v_sh0 && cudaMemsetAsync(grad_out.v_sh0, 0, size_t(N) * 3 * sizeof(float), stream) != cudaSuccess) return false;
        if (grad_out.v_sb_lobes && gaussians.num_sb_lobes > 0) {
            if (cudaMemsetAsync(grad_out.v_sb_lobes, 0, size_t(N) * size_t(gaussians.num_sb_lobes) * 6 * sizeof(float), stream) != cudaSuccess) {
                return false;
            }
        }
        if (grad_out.splat_touched && cudaMemsetAsync(grad_out.splat_touched, 0, size_t(N), stream) != cudaSuccess) return false;
    }

    const int num_tiles_x = (cam.width + kTileSize - 1) / kTileSize;
    const int num_tiles_y = (cam.height + kTileSize - 1) / kTileSize;

    if (N <= 0 || saved.num_intersections <= 0 || saved.opaque == nullptr) {
        const SavedMeta* meta_ptr =
            (saved.opaque != nullptr && saved.opaque_bytes >= sizeof(SavedMeta))
                ? SavedLayout::compute(cam.width, cam.height, 0, false).meta(saved.opaque)
                : nullptr;
        if (grad_out.v_bg_rgb != nullptr) {
            dim3 block(kTileSize, kTileSize);
            dim3 grid(num_tiles_x, num_tiles_y);
            raster_backward_empty_kernel<<<grid, block, 0, stream>>>(
                cam.width, cam.height, meta_ptr, grad_in.v_rgb, grad_out.v_bg_rgb);
        }
        return cudaGetLastError() == cudaSuccess;
    }

    SavedLayout layout = SavedLayout::compute(cam.width, cam.height, saved.num_intersections, false);
    if (saved.opaque_bytes < layout.total_bytes) {
        return false;
    }
    const bool has_bg_copy = (saved.opaque_bytes > layout.total_bytes);

    dim3 block(32, 4, 1);
    dim3 grid(num_tiles_x, num_tiles_y);

    const bool has_sb = (gaussians.num_sb_lobes > 0 && gaussians.sb_lobes != nullptr);
    const bool has_normal = (grad_in.v_normal_cam_value_only != nullptr);

    const SavedMeta* meta_ptr = layout.meta(saved.opaque);
    const uint32_t* tile_ranges = layout.tile_ranges(saved.opaque);
    const int32_t* sorted_ids = layout.sorted_ids(saved.opaque);
    const float* final_T_buf = layout.final_T(saved.opaque);
    const int32_t* last_contrib_buf = layout.last_contrib(saved.opaque);
    const int32_t* median_contrib_buf = layout.median_contrib(saved.opaque);
    const float* bg_copy_buf = has_bg_copy ? layout.bg_copy(saved.opaque) : nullptr;

    if (has_sb) {
        if (has_normal) {
            launch_backward_variant<true, true>(
                grid, block, stream, cam, gaussians, num_tiles_x, meta_ptr,
                tile_ranges, sorted_ids, final_T_buf, last_contrib_buf, median_contrib_buf,
                bg_copy_buf, grad_in, grad_out);
        } else {
            launch_backward_variant<true, false>(
                grid, block, stream, cam, gaussians, num_tiles_x, meta_ptr,
                tile_ranges, sorted_ids, final_T_buf, last_contrib_buf, median_contrib_buf,
                bg_copy_buf, grad_in, grad_out);
        }
    } else {
        if (has_normal) {
            launch_backward_variant<false, true>(
                grid, block, stream, cam, gaussians, num_tiles_x, meta_ptr,
                tile_ranges, sorted_ids, final_T_buf, last_contrib_buf, median_contrib_buf,
                bg_copy_buf, grad_in, grad_out);
        } else {
            launch_backward_variant<false, false>(
                grid, block, stream, cam, gaussians, num_tiles_x, meta_ptr,
                tile_ranges, sorted_ids, final_T_buf, last_contrib_buf, median_contrib_buf,
                bg_copy_buf, grad_in, grad_out);
        }
    }

    return cudaGetLastError() == cudaSuccess;
}

} // namespace geosun::splat::raster
