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
constexpr int kMaxSurvBwd = 64;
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
    float pix_o_w[kMaxMicroPixels][3];
    float pix_d_w[kMaxMicroPixels][3];
    int32_t pix_last_c[kMaxMicroPixels];
    int32_t pix_med_c[kMaxMicroPixels];
    float pix_T[kMaxMicroPixels];
    float pix_T_final[kMaxMicroPixels];
    float pix_S[kMaxMicroPixels];
    float pix_A_after[kMaxMicroPixels][3];
    float pix_v_rgb[kMaxMicroPixels][3];
    float pix_v_alpha[kMaxMicroPixels];
    float pix_v_dc[kMaxMicroPixels];
    float pix_v_dvo[kMaxMicroPixels];
    float pix_v_med[kMaxMicroPixels];
    float pix_v_dm2[kMaxMicroPixels];
    float pix_err[kMaxMicroPixels];
    float pix_fs_lim[kMaxMicroPixels];
    float pix_fs_w[kMaxMicroPixels];
    float pix_bk_lim[kMaxMicroPixels];
    float pix_bk_w[kMaxMicroPixels];
    float pix_d_prior[kMaxMicroPixels];
    float pix_behind_buf[kMaxMicroPixels];
    int32_t surv_off[kMaxSurvBwd];
};

struct BackwardSmemWithNormal : BackwardSmemBase {
    float pix_v_nc[kMaxMicroPixels][3];
};

static_assert(sizeof(BackwardSmemWithNormal) <= 8448,
              "BackwardSmemWithNormal must fit 12 blocks/SM in 100 KiB shared memory");

template <bool HasNormal, bool HasExtraDepth>
__global__ void __launch_bounds__(32, 12) raster_backward_kernel(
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
    const GaussianGradOut grad_out,
    float* __restrict__ v_color_vis) {
    extern __shared__ uint8_t smem_raw[];
    using SmemType = std::conditional_t<HasNormal, BackwardSmemWithNormal, BackwardSmemBase>;
    SmemType& smem = *reinterpret_cast<SmemType*>(smem_raw);

    // 1 warp per 8x8 sub-tile, scheduled in descending tile splat-count order
    const uint32_t tile_rank = blockIdx.x >> 2;
    const uint32_t q = blockIdx.x & 3u;
    const uint32_t tile_id =
        (meta->tile_order != nullptr) ? meta->tile_order[tile_rank] : tile_rank;
    const uint32_t tx = tile_id % uint32_t(num_tiles_x);
    const uint32_t ty = tile_id / uint32_t(num_tiles_x);
    const int mx = int(tx * 2u + (q & 1u));
    const int my = int(ty * 2u + (q >> 1));
    if (mx * kMicroTile >= cam.width || my * kMicroTile >= cam.height) {
        return;
    }

    const uint32_t lane = threadIdx.x; // 0..31
    const int plane = cam.width * cam.height;
    const bool bg_is_image = (meta->bg_is_image != 0u);
    const PrecompSplat* __restrict__ precomp_splats = meta->precomp_splats;
    const int32_t* __restrict__ vis_gids = meta->vis_gids;
    const int visible_count = int(meta->visible_count);
    const bool mip_filter = (meta->mip_filter != 0u) || gaussians.mip_filter;
    const float f_avg = fmaxf(sqrtf(fabsf(cam.fx * cam.fy)), 1.0f);
    const float inv_f_avg2 = 1.0f / (f_avg * f_avg);

    const bool has_free_space =
        (grad_in.free_space_limit != nullptr && grad_in.free_space_weight != nullptr);
    const bool has_behind =
        (grad_in.behind_surface_limit != nullptr && grad_in.behind_surface_weight != nullptr);
    const bool need_front_any = (grad_out.front_confirm_accum != nullptr);
    const bool need_sens = (grad_out.frame_marginal_sens != nullptr);
    const bool need_trans = (grad_out.frame_transition_weight != nullptr);
    const bool need_fg_w = (grad_out.frame_fg_weight != nullptr);
    const bool need_fg_stats = need_sens || need_trans || need_fg_w;
    const float hole_sens_w = fmaxf(grad_in.hole_sens_weight, 0.0f);
    float* const err_out_ptr =
        (grad_out.frame_splat_error != nullptr) ? grad_out.frame_splat_error : grad_out.splat_error_accum;

    // Step A: Write v_bg_rgb and compact ONLY supervised active pixels in this 8x8 sub-tile
    int n_active = 0;
    int32_t subtile_max_last = -1;
    uint64_t fg_mask_bits = 0ull;
    uint64_t trans_mask_bits = 0ull;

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

        float va = 0.0f, vdc = 0.0f, vdvo = 0.0f, vmed = 0.0f, vdm2 = 0.0f;
        float vnc0 = 0.0f, vnc1 = 0.0f, vnc2 = 0.0f;
        float err_p = 0.0f;
        float fs_lim = 0.0f, fs_w = 0.0f, bk_lim = 0.0f, bk_w = 0.0f, d_prior = 0.0f;
        bool has_pix_sup = false;
        bool pix_is_fg = false;
        bool pix_is_trans = false;

        if (inside && last_c >= 0) {
            // MaskBand encoding: 0=Ignore, 1=Sky, 2=Transition, 3=Solid (nullptr => all Solid)
            const uint8_t band = (grad_in.mask_band != nullptr) ? grad_in.mask_band[pix] : 3u;
            pix_is_fg = (band == 3u || band == 2u);
            pix_is_trans = (band == 2u);

            va = grad_in.v_alpha ? grad_in.v_alpha[pix] : 0.0f;
            vdc = grad_in.v_expected_depth_coupled ? grad_in.v_expected_depth_coupled[pix] : 0.0f;
            vdvo = grad_in.v_expected_depth_value_only ? grad_in.v_expected_depth_value_only[pix] : 0.0f;
            vmed = grad_in.v_median_depth ? grad_in.v_median_depth[pix] : 0.0f;
            vdm2 = grad_in.v_depth_m2 ? grad_in.v_depth_m2[pix] : 0.0f;
            if constexpr (HasNormal) {
                vnc0 = grad_in.v_normal_cam_value_only[0 * plane + pix];
                vnc1 = grad_in.v_normal_cam_value_only[1 * plane + pix];
                vnc2 = grad_in.v_normal_cam_value_only[2 * plane + pix];
            }
            err_p = (err_out_ptr != nullptr && grad_in.pixel_error_map != nullptr)
                        ? grad_in.pixel_error_map[pix]
                        : 0.0f;
            if constexpr (HasExtraDepth) {
                fs_lim = has_free_space ? grad_in.free_space_limit[pix] : 0.0f;
                fs_w = (fs_lim > 0.0f) ? grad_in.free_space_weight[pix] : 0.0f;
                bk_lim = grad_in.behind_surface_limit ? grad_in.behind_surface_limit[pix] : 0.0f;
                bk_w = (bk_lim > 0.0f && grad_in.behind_surface_weight != nullptr)
                           ? grad_in.behind_surface_weight[pix]
                           : 0.0f;
                d_prior = grad_in.prior_surface_depth ? grad_in.prior_surface_depth[pix] : 0.0f;
            } else {
                bk_lim = grad_in.behind_surface_limit ? grad_in.behind_surface_limit[pix] : 0.0f;
            }

            // Skip completely unsupervised / Ignore-mask pixels (keep converged foreground pixels active for sensitivity)
            has_pix_sup =
                (v_rgb0 != 0.0f) || (v_rgb1 != 0.0f) || (v_rgb2 != 0.0f) ||
                (va != 0.0f) || (vdc != 0.0f) || (vdvo != 0.0f) || (vmed != 0.0f) || (vdm2 != 0.0f) ||
                (vnc0 != 0.0f) || (vnc1 != 0.0f) || (vnc2 != 0.0f) ||
                (err_p > 0.0f) ||
                (need_fg_stats && pix_is_fg) ||
                (fs_lim > 0.0f && fs_w != 0.0f) ||
                (bk_lim != 0.0f) ||
                (d_prior != 0.0f && need_front_any);
        }

        const bool is_active = inside && (last_c >= 0) && has_pix_sup;
        const unsigned int act_mask = __ballot_sync(0xFFFFFFFFu, is_active);
        int dst = -1;
        if (is_active) {
            dst = n_active + __popc(act_mask & ((1u << lane) - 1u));
            f3 o_w, d_w;
            generate_pixel_ray(cam, x, y, o_w, d_w);
            smem.pix_o_w[dst][0] = o_w.x;
            smem.pix_o_w[dst][1] = o_w.y;
            smem.pix_o_w[dst][2] = o_w.z;
            smem.pix_d_w[dst][0] = d_w.x;
            smem.pix_d_w[dst][1] = d_w.y;
            smem.pix_d_w[dst][2] = d_w.z;

            smem.pix_last_c[dst] = last_c;
            smem.pix_med_c[dst] = median_contrib_buf[pix];
            smem.pix_T[dst] = T_final;
            smem.pix_T_final[dst] = T_final;

            float bg_r = meta->bg_solid[0];
            float bg_g = meta->bg_solid[1];
            float bg_b = meta->bg_solid[2];
            if (bg_is_image && bg_copy_buf != nullptr) {
                bg_r = bg_copy_buf[0 * plane + pix];
                bg_g = bg_copy_buf[1 * plane + pix];
                bg_b = bg_copy_buf[2 * plane + pix];
            }
            smem.pix_S[dst] = T_final * (v_rgb0 * bg_r + v_rgb1 * bg_g + v_rgb2 * bg_b);
            smem.pix_A_after[dst][0] = T_final * bg_r;
            smem.pix_A_after[dst][1] = T_final * bg_g;
            smem.pix_A_after[dst][2] = T_final * bg_b;

            smem.pix_v_rgb[dst][0] = v_rgb0;
            smem.pix_v_rgb[dst][1] = v_rgb1;
            smem.pix_v_rgb[dst][2] = v_rgb2;
            smem.pix_v_alpha[dst] = va;
            smem.pix_v_dc[dst] = vdc;
            smem.pix_v_dvo[dst] = vdvo;
            smem.pix_v_med[dst] = vmed;
            smem.pix_v_dm2[dst] = vdm2;

            if constexpr (HasNormal) {
                smem.pix_v_nc[dst][0] = vnc0;
                smem.pix_v_nc[dst][1] = vnc1;
                smem.pix_v_nc[dst][2] = vnc2;
            }
            smem.pix_err[dst] = err_p;
            smem.pix_fs_lim[dst] = fs_lim;
            smem.pix_fs_w[dst] = fs_w;
            smem.pix_bk_lim[dst] = bk_lim;
            smem.pix_bk_w[dst] = bk_w;
            smem.pix_d_prior[dst] = d_prior;
            smem.pix_behind_buf[dst] = 0.0f;
        }
        uint64_t fg_bit = (is_active && pix_is_fg) ? (1ull << uint32_t(dst)) : 0ull;
        uint64_t tr_bit = (is_active && pix_is_trans) ? (1ull << uint32_t(dst)) : 0ull;
        for (int off = 16; off > 0; off >>= 1) {
            fg_bit |= __shfl_xor_sync(0xFFFFFFFFu, fg_bit, off);
            tr_bit |= __shfl_xor_sync(0xFFFFFFFFu, tr_bit, off);
        }
        fg_mask_bits |= fg_bit;
        trans_mask_bits |= tr_bit;
        n_active += __popc(act_mask);

        int32_t local_last = is_active ? last_c : -1;
        for (int off = 16; off > 0; off >>= 1) {
            local_last = max(local_last, __shfl_xor_sync(0xFFFFFFFFu, local_last, off));
        }
        subtile_max_last = max(subtile_max_last, local_last);
    }
    __syncwarp(0xFFFFFFFFu);

    if (n_active == 0 || subtile_max_last < 0) {
        return;
    }

    const uint32_t quad_bit = 1u << q;
    const bool pack_mask = (visible_count < (1 << 28));

    const uint32_t range_start = tile_ranges[tile_id * 2 + 0];
    const uint32_t range_end = tile_ranges[tile_id * 2 + 1];
    const int32_t tile_len = int32_t(range_end - range_start);
    const int32_t loop_end = min(tile_len, subtile_max_last + 1);

    const bool need_means = (grad_out.v_means != nullptr);
    const bool need_quats = (grad_out.v_quats != nullptr);
    const bool need_ls = (grad_out.v_log_scales != nullptr);
    const bool need_opac = (grad_out.v_logit_opacities != nullptr);
    const bool need_color_vis = (v_color_vis != nullptr);
    const bool need_err = (err_out_ptr != nullptr && grad_in.pixel_error_map != nullptr);
    const bool need_w = (grad_out.splat_weight_accum != nullptr);
    const bool need_frame_w = (grad_out.frame_blend_weight != nullptr);
    const bool need_behind = (grad_out.behind_distrust_accum != nullptr && grad_in.behind_surface_limit != nullptr);
    const bool need_front = (grad_out.front_confirm_accum != nullptr &&
                             (grad_in.behind_surface_limit != nullptr || grad_in.prior_surface_depth != nullptr));
    const bool need_blend_peak = (grad_out.blend_peak_accum != nullptr);

    // Step B + C with kMaxSurvBwd=96 survivor tail carry across scans
    int32_t scan_pos = loop_end - 1;
    int surv_count = 0;

    while (scan_pos >= 0 || surv_count > 0) {
        while (surv_count <= (kMaxSurvBwd - 32) && scan_pos >= 0) {
            const int32_t off = scan_pos - int32_t(lane);
            bool match = false;
            if (off >= 0) {
                const uint32_t packed = uint32_t(sorted_ids[range_start + uint32_t(off)]);
                match = pack_mask ? (((packed >> 28) & quad_bit) != 0u) : true;
            }
            const unsigned int m_mask = __ballot_sync(0xFFFFFFFFu, match);
            if (match) {
                const int pos = surv_count + __popc(m_mask & ((1u << lane) - 1u));
                smem.surv_off[pos] = off;
            }
            surv_count += __popc(m_mask);
            scan_pos -= 32;
        }

        if (surv_count == 0) {
            break;
        }

        // Carry partial <32 tail into next scan so partial wavefront bubbles only occur once
        const int process = (scan_pos >= 0) ? (surv_count & ~31) : surv_count;
        if (process == 0) {
            continue;
        }

        for (int base = 0; base < process; base += 32) {
            const int batch_splats = min(32, process - base);
            const int32_t batch_min_off = smem.surv_off[base + batch_splats - 1];

            // Tighten pixel span [p_lo, p_hi] to only active pixels whose pix_last_c >= batch_min_off
            const unsigned int m0 = __ballot_sync(
                0xFFFFFFFFu, (int(lane) < n_active) && (smem.pix_last_c[lane] >= batch_min_off));
            const unsigned int m1 = __ballot_sync(
                0xFFFFFFFFu, (int(lane) + 32 < n_active) && (smem.pix_last_c[lane + 32] >= batch_min_off));
            if ((m0 | m1) == 0u) {
                continue;
            }
            const int p_lo = (m0 != 0u) ? (__ffs(int(m0)) - 1) : (32 + __ffs(int(m1)) - 1);
            const int p_hi = (m1 != 0u) ? (63 - __clz(m1)) : (31 - __clz(m0));

            const bool active = (int(lane) < batch_splats);
            int32_t my_off = -1;
            int32_t vid = 0;
            int32_t g = 0;

            float mw0 = 0.0f, mw1 = 0.0f, mw2 = 0.0f;
            float opac = 0.0f, rs_s = 0.0f, flip_sign = 1.0f, k_min_f = 0.0f;
            float M0 = 0.0f, M1 = 0.0f, M2 = 0.0f;
            float M3 = 0.0f, M4 = 0.0f, M5 = 0.0f;
            float M6 = 0.0f, M7 = 0.0f, M8 = 0.0f;
            float q_mip0 = 1.0f, q_mip1 = 1.0f, q_mip2 = 1.0f;
            float c_r = 0.0f, c_g = 0.0f, c_b = 0.0f;
            float fs_s_mid = 0.0f;
            float bk_kill_scale = 0.0f;
            bool splat_in_roi = true;

            if (active) {
                my_off = smem.surv_off[base + int(lane)];
                const uint32_t packed = uint32_t(sorted_ids[range_start + uint32_t(my_off)]);
                vid = pack_mask ? int32_t(packed & 0x0FFFFFFFu) : int32_t(packed);
                g = (vis_gids != nullptr) ? vis_gids[vid] : vid;

                const PrecompSplat ps = precomp_splats[vid];
                mw0 = ps.mean_w[0];
                mw1 = ps.mean_w[1];
                mw2 = ps.mean_w[2];
                opac = ps.opac;
                M0 = ps.M[0]; M1 = ps.M[1]; M2 = ps.M[2];
                M3 = ps.M[3]; M4 = ps.M[4]; M5 = ps.M[5];
                M6 = ps.M[6]; M7 = ps.M[7]; M8 = ps.M[8];
                rs_s = ps.rs_s;
                c_r = ps.rgb[0];
                c_g = ps.rgb[1];
                c_b = ps.rgb[2];
                flip_sign = ps.flip_sign;
                q_mip0 = ps.q_mip[0];
                q_mip1 = ps.q_mip[1];
                q_mip2 = ps.q_mip[2];
                k_min_f = ps.k_min_f;

                if constexpr (HasExtraDepth) {
                    if (has_free_space) {
                        const float sx = expf(gaussians.log_scales[g * 3 + 0]);
                        const float sy = expf(gaussians.log_scales[g * 3 + 1]);
                        const float sz = expf(gaussians.log_scales[g * 3 + 2]);
                        fs_s_mid = free_space_mid_scale(sx, sy, sz);
                    }
                    if (has_behind) {
                        bk_kill_scale = (grad_in.behind_distrust != nullptr)
                                            ? fminf(fmaxf(grad_in.behind_distrust[g], 0.0f), 1.0f)
                                            : 1.0f;
                        if (grad_in.in_roi_mask != nullptr) {
                            splat_in_roi = (grad_in.in_roi_mask[g] != 0u);
                        }
                    }
                }
            }

            bool touched = false;
            float G_M0 = 0.0f, G_M1 = 0.0f, G_M2 = 0.0f;
            float G_M3 = 0.0f, G_M4 = 0.0f, G_M5 = 0.0f;
            float G_M6 = 0.0f, G_M7 = 0.0f, G_M8 = 0.0f;
            float g_ml0 = 0.0f, g_ml1 = 0.0f, g_ml2 = 0.0f;
            float g_q_mip0 = 0.0f, g_q_mip1 = 0.0f, g_q_mip2 = 0.0f;
            float g_logit_opac = 0.0f;
            float g_opac_direct = 0.0f;
            float g_vc0 = 0.0f, g_vc1 = 0.0f, g_vc2 = 0.0f;
            float g_err = 0.0f, g_w = 0.0f, g_behind = 0.0f, g_front = 0.0f, g_blend_peak = 0.0f;
            float g_sens = 0.0f, g_trans = 0.0f, g_fg_w = 0.0f;
            float g_vnc0 = 0.0f, g_vnc1 = 0.0f, g_vnc2 = 0.0f;

            const int t_begin = p_lo;
            const int t_end = batch_splats + p_hi;
            for (int t = t_begin; t < t_end; ++t, __syncwarp(0xFFFFFFFFu)) {
                const int p = t - int(lane);
                if (active && p >= p_lo && p <= p_hi && my_off <= smem.pix_last_c[p]) {
                    const float ox = smem.pix_o_w[p][0];
                    const float oy = smem.pix_o_w[p][1];
                    const float oz = smem.pix_o_w[p][2];
                    const float dx = smem.pix_d_w[p][0];
                    const float dy = smem.pix_d_w[p][1];
                    const float dz = smem.pix_d_w[p][2];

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
                                const float T_i = fminf(smem.pix_T[p] / one_m_alpha, 1.0f);
                                const float w_i = T_i * alpha;

                                const float vr0 = smem.pix_v_rgb[p][0];
                                const float vr1 = smem.pix_v_rgb[p][1];
                                const float vr2 = smem.pix_v_rgb[p][2];

                                // Phase 1-v8 firewall: keep photometric RGB active ALWAYS;
                                // detach ONLY external 2.5D depth/normal priors when behind solid prior!
                                g_vc0 += w_i * vr0;
                                g_vc1 += w_i * vr1;
                                g_vc2 += w_i * vr2;

                                const float bk_lim = smem.pix_bk_lim[p];
                                const float bk_w = smem.pix_bk_w[p];
                                const float fs_lim = smem.pix_fs_lim[p];
                                const float fs_w = smem.pix_fs_w[p];
                                const float d_prior = smem.pix_d_prior[p];

                                const bool has_bk_lim = (bk_lim > 0.0f);
                                const bool has_bk_kill = (bk_lim > 0.0f && bk_w > 0.0f);
                                const bool is_behind_surface = has_bk_lim && (tau > bk_lim);
                                const float d_prior_back =
                                    (d_prior > 0.0f)
                                        ? (d_prior + fmaxf(kBehindPriorAbsMarginM, kBehindPriorRelMargin * d_prior))
                                        : 0.0f;
                                const bool is_behind_prior = (d_prior > 0.0f) && (tau > d_prior_back);
                                const bool detach_behind_prior =
                                    HasExtraDepth && (has_behind || bk_lim < kBehindGlassSentinel) &&
                                    is_behind_prior && splat_in_roi &&
                                    ((T_i < kBehindPriorOccludedMaxT) || (bk_lim < kBehindGlassSentinel));
                                const bool suppress_ghost_meta =
                                    has_bk_kill && is_behind_surface &&
                                    (grad_in.behind_distrust != nullptr) && (bk_kill_scale > 0.75f);

                                if (has_bk_lim && T_i >= kBehindEvidenceMinT && tau > bk_lim) {
                                    g_behind += w_i;
                                }
                                if (need_front && T_i >= kBehindFrontConfirmMinT && !is_behind_surface) {
                                    if (d_prior != 0.0f) {
                                        const float d_prior_abs = fabsf(d_prior);
                                        const float front_tol =
                                            fmaxf(kBehindFrontConfirmAbsTolM, kBehindFrontConfirmRelTol * d_prior_abs);
                                        if (fabsf(tau - d_prior_abs) <= front_tol) {
                                            g_front += w_i;
                                        }
                                    } else if (grad_in.prior_surface_depth == nullptr && has_bk_lim && tau <= bk_lim) {
                                        g_front += w_i;
                                    }
                                }

                                const float v_dc = detach_behind_prior ? 0.0f : smem.pix_v_dc[p];
                                const float v_dm2 = detach_behind_prior ? 0.0f : smem.pix_v_dm2[p];
                                const float v_dvo = detach_behind_prior ? 0.0f : smem.pix_v_dvo[p];
                                const float v_med =
                                    (!detach_behind_prior && my_off == smem.pix_med_c[p])
                                        ? smem.pix_v_med[p]
                                        : 0.0f;

                                const float v_tau =
                                    w_i * (v_dc + v_dvo + 2.0f * v_dm2 * tau) + v_med;

                                const float u_i =
                                    vr0 * c_r + vr1 * c_g + vr2 * c_b +
                                    smem.pix_v_alpha[p] +
                                    v_dc * tau +
                                    v_dm2 * (tau * tau);

                                const float S_cur = smem.pix_S[p];
                                const float v_alpha = T_i * u_i - S_cur / one_m_alpha;
                                smem.pix_S[p] = S_cur + w_i * u_i;
                                smem.pix_T[p] = T_i;

                                // Behind-surface opacity kill & front-surface sealing
                                if constexpr (HasExtraDepth) {
                                    if (has_bk_kill) {
                                        const bool in_front_band = (fs_lim <= 0.0f) || (tau >= fs_lim);
                                        if (tau > bk_lim) {
                                            if (bk_kill_scale > 0.0f) {
                                                g_opac_direct += T_i * gauss_w * (bk_w * bk_kill_scale);
                                            }
                                            const float seal_scale = fmaxf(bk_kill_scale, kBehindFrontSealMinScale);
                                            smem.pix_behind_buf[p] += (0.4f * bk_w * seal_scale) * w_i;
                                        } else if (in_front_band && raw_alpha < kMaxAlpha) {
                                            g_opac_direct += gauss_w * (-smem.pix_behind_buf[p] / one_m_alpha);
                                        }
                                    }
                                    // Free-space floater opacity suppression
                                    if (fs_lim > 0.0f && tau > 0.0f && tau < fs_lim && fs_w > 0.0f) {
                                        const float fs_eff =
                                            free_space_effective_weight(tau, tau, fs_lim, fs_w, fs_s_mid);
                                        g_opac_direct += gauss_w * fs_eff;
                                    }
                                }

                                const float v_raw_alpha = (raw_alpha < kMaxAlpha) ? v_alpha : 0.0f;
                                g_logit_opac += (v_raw_alpha * c_mip * gauss_w + g_opac_direct * c_mip) *
                                                opac * (1.0f - opac);
                                g_opac_direct = 0.0f;

                                if (v_raw_alpha != 0.0f || v_tau != 0.0f) {
                                    const float v_gauss_w = v_raw_alpha * opac * c_mip;
                                    const float v_rho2 = -0.5f * gauss_w * v_gauss_w;
                                    const float v_c_mip = v_raw_alpha * opac * gauss_w;

                                    const float inv_a = 1.0f / a;
                                    const float two_vrho2 = 2.0f * v_rho2;
                                    const float v_tau_over_a = (a_raw >= kMinRaySq) ? (v_tau * inv_a) : 0.0f;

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
                                }

                                if constexpr (HasNormal) {
                                    if (!detach_behind_prior && !suppress_ghost_meta) {
                                        g_vnc0 += w_i * smem.pix_v_nc[p][0];
                                        g_vnc1 += w_i * smem.pix_v_nc[p][1];
                                        g_vnc2 += w_i * smem.pix_v_nc[p][2];
                                    }
                                }

                                if (!suppress_ghost_meta) {
                                    g_err += w_i * smem.pix_err[p];
                                    g_w += w_i;
                                }
                                if (need_fg_stats) {
                                    const bool p_fg = ((fg_mask_bits >> uint32_t(p)) & 1ull) != 0ull;
                                    const bool p_trans = ((trans_mask_bits >> uint32_t(p)) & 1ull) != 0ull;
                                    if (need_sens) {
                                        const float inv_oma = 1.0f / one_m_alpha;
                                        const float a0 = smem.pix_A_after[p][0];
                                        const float a1 = smem.pix_A_after[p][1];
                                        const float a2 = smem.pix_A_after[p][2];
                                        if (p_fg && !suppress_ghost_meta) {
                                            const float dc0 = alpha * (T_i * c_r - a0 * inv_oma);
                                            const float dc1 = alpha * (T_i * c_g - a1 * inv_oma);
                                            const float dc2 = alpha * (T_i * c_b - a2 * inv_oma);
                                            const float dt = alpha * smem.pix_T_final[p] * inv_oma;
                                            g_sens += ((dc0 * dc0 + dc1 * dc1 + dc2 * dc2) * (1.0f / 3.0f) +
                                                       hole_sens_w * dt * dt) *
                                                      T_i;
                                        }
                                        smem.pix_A_after[p][0] = a0 + w_i * c_r;
                                        smem.pix_A_after[p][1] = a1 + w_i * c_g;
                                        smem.pix_A_after[p][2] = a2 + w_i * c_b;
                                    }
                                    if (p_fg && !suppress_ghost_meta) {
                                        g_fg_w += w_i;
                                        if (p_trans) {
                                            g_trans += w_i;
                                        }
                                    }
                                }
                                const float bp_step = suppress_ghost_meta ? kBehindDeadBlendPeak : w_i;
                                g_blend_peak = fmaxf(g_blend_peak, bp_step);
                            }
                        }
                    }
                }
            }

            if (active && touched) {
                float g_mean0 = -(M0 * g_ml0 + M3 * g_ml1 + M6 * g_ml2);
                float g_mean1 = -(M1 * g_ml0 + M4 * g_ml1 + M7 * g_ml2);
                float g_mean2 = -(M2 * g_ml0 + M5 * g_ml1 + M8 * g_ml2);

                const float q_raw[4] = {
                    gaussians.quats[g * 4 + 0],
                    gaussians.quats[g * 4 + 1],
                    gaussians.quats[g * 4 + 2],
                    gaussians.quats[g * 4 + 3]
                };
                float q_norm[4], inv_qn;
                m3 R_g;
                quat_to_rotmat(q_raw, q_norm, inv_qn, R_g);

                const float ls[3] = {
                    gaussians.log_scales[g * 3 + 0],
                    gaussians.log_scales[g * 3 + 1],
                    gaussians.log_scales[g * 3 + 2]
                };
                f3 mc0 = {0.0f, 0.0f, 0.0f};
                if (mip_filter) {
                    mc0 = mul_mat3(cam.R_w2c, make_f3(mw0, mw1, mw2)) +
                          make_f3(cam.t_w2c[0], cam.t_w2c[1], cam.t_w2c[2]);
                }
                const float v_mip = mip_filter ? (kMipFilterVar * dot3(mc0, mc0) * inv_f_avg2) : 0.0f;

                float s_raw[3], s_eff[3], s_inv[3];
                for (int k = 0; k < 3; ++k) {
                    s_raw[k] = fmaxf(expf(ls[k]), kMinScale);
                    s_eff[k] = mip_filter ? sqrtf(s_raw[k] * s_raw[k] + v_mip) : s_raw[k];
                    s_inv[k] = fminf(1.0f / s_eff[k], kMaxInvScale);
                }

                const float v_s_inv[3] = {
                    G_M0 * R_g.m[0] + G_M1 * R_g.m[3] + G_M2 * R_g.m[6],
                    G_M3 * R_g.m[1] + G_M4 * R_g.m[4] + G_M5 * R_g.m[7],
                    G_M6 * R_g.m[2] + G_M7 * R_g.m[5] + G_M8 * R_g.m[8]
                };

                float g_ls[3] = {0.0f, 0.0f, 0.0f};
                if (!mip_filter) {
                    for (int k = 0; k < 3; ++k) {
                        const bool active_k = (expf(ls[k]) > kMinScale) && ((1.0f / s_eff[k]) <= kMaxInvScale);
                        g_ls[k] = active_k ? (-v_s_inv[k] * s_inv[k]) : 0.0f;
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
                        const bool within_inv_cap = (1.0f / s_eff[k]) <= kMaxInvScale;
                        const float v_si_term = within_inv_cap ? (-0.5f * v_s_inv[k] * (si * si * si)) : 0.0f;
                        const float v_ek_sq = v_si_term - dlnr[k] * (si * si);
                        v_vmip += v_ek_sq;
                        if (expf(ls[k]) > kMinScale) {
                            g_ls[k] = 2.0f * sr2 * v_ek_sq + 2.0f * dlnr[k];
                        }
                    }
                    const float scale_vmip = 2.0f * kMipFilterVar * v_vmip * inv_f_avg2;
                    const f3 v_mean_mip = mul_mat3_t(cam.R_w2c, scale_vmip * mc0);
                    g_mean0 += v_mean_mip.x;
                    g_mean1 += v_mean_mip.y;
                    g_mean2 += v_mean_mip.z;
                }

                // Register-scalar G_R[m*3 + k] (eliminates stack spill!)
                float GR0 = G_M0 * s_inv[0], GR1 = G_M3 * s_inv[1], GR2 = G_M6 * s_inv[2];
                float GR3 = G_M1 * s_inv[0], GR4 = G_M4 * s_inv[1], GR5 = G_M7 * s_inv[2];
                float GR6 = G_M2 * s_inv[0], GR7 = G_M5 * s_inv[1], GR8 = G_M8 * s_inv[2];

                if constexpr (HasNormal) {
                    const int k_min = int(k_min_f + 0.5f);
                    f3 g_nc_c0 = {g_vnc0, g_vnc1, g_vnc2};
                    if (cam.has_rolling_shutter && rs_s != 0.0f) {
                        const f3 sw_neg = make_f3(-rs_s * cam.rs_rot[0],
                                                  -rs_s * cam.rs_rot[1],
                                                  -rs_s * cam.rs_rot[2]);
                        g_nc_c0 = so3_exp_vec(sw_neg, g_nc_c0);
                    }
                    const f3 v_nc_w = flip_sign * mul_mat3_t(cam.R_w2c, g_nc_c0);
                    if (k_min == 0) {
                        GR0 += v_nc_w.x; GR3 += v_nc_w.y; GR6 += v_nc_w.z;
                    } else if (k_min == 1) {
                        GR1 += v_nc_w.x; GR4 += v_nc_w.y; GR7 += v_nc_w.z;
                    } else {
                        GR2 += v_nc_w.x; GR5 += v_nc_w.y; GR8 += v_nc_w.z;
                    }
                }

                const float G_R[9] = {GR0, GR1, GR2, GR3, GR4, GR5, GR6, GR7, GR8};
                float g_quat[4];
                quat_to_rotmat_vjp(q_norm, inv_qn, G_R, g_quat);

                if (need_means) {
                    flush_atomic(&grad_out.v_means[g * 3 + 0], g_mean0);
                    flush_atomic(&grad_out.v_means[g * 3 + 1], g_mean1);
                    flush_atomic(&grad_out.v_means[g * 3 + 2], g_mean2);
                }
                if (need_quats) {
                    flush_atomic(&grad_out.v_quats[g * 4 + 0], g_quat[0]);
                    flush_atomic(&grad_out.v_quats[g * 4 + 1], g_quat[1]);
                    flush_atomic(&grad_out.v_quats[g * 4 + 2], g_quat[2]);
                    flush_atomic(&grad_out.v_quats[g * 4 + 3], g_quat[3]);
                }
                if (need_ls) {
                    flush_atomic(&grad_out.v_log_scales[g * 3 + 0], g_ls[0]);
                    flush_atomic(&grad_out.v_log_scales[g * 3 + 1], g_ls[1]);
                    flush_atomic(&grad_out.v_log_scales[g * 3 + 2], g_ls[2]);
                }
                if (need_opac) {
                    flush_atomic(&grad_out.v_logit_opacities[g], g_logit_opac);
                }
                if (need_color_vis) {
                    flush_atomic(&v_color_vis[vid * 3 + 0], g_vc0);
                    flush_atomic(&v_color_vis[vid * 3 + 1], g_vc1);
                    flush_atomic(&v_color_vis[vid * 3 + 2], g_vc2);
                }
                if (need_err) {
                    flush_atomic(&err_out_ptr[g], g_err);
                }
                if (need_w) {
                    flush_atomic(&grad_out.splat_weight_accum[g], g_w);
                }
                if (need_frame_w && g_w > 0.0f) {
                    flush_atomic(&grad_out.frame_blend_weight[g], g_w);
                }
                if (need_sens && g_sens > 0.0f) {
                    flush_atomic(&grad_out.frame_marginal_sens[g], g_sens);
                }
                if (need_trans && g_trans > 0.0f) {
                    flush_atomic(&grad_out.frame_transition_weight[g], g_trans);
                }
                if (need_fg_w && g_fg_w > 0.0f) {
                    flush_atomic(&grad_out.frame_fg_weight[g], g_fg_w);
                }
                if (need_behind && g_behind > 0.0f) {
                    flush_atomic(&grad_out.behind_distrust_accum[g], g_behind);
                }
                if (need_front && g_front > 0.0f) {
                    flush_atomic(&grad_out.front_confirm_accum[g], g_front);
                }
                if (need_blend_peak && g_blend_peak > 0.0f) {
                    atomicMaxFloat(&grad_out.blend_peak_accum[g], g_blend_peak);
                }
                if (grad_out.splat_touched != nullptr) {
                    grad_out.splat_touched[g] = 1u;
                }
            }
        }

        const int rem = surv_count - process;
        for (int k = int(lane); k < rem; k += 32) {
            smem.surv_off[k] = smem.surv_off[process + k];
        }
        surv_count = rem;
        __syncwarp(0xFFFFFFFFu);
    }
}

// Per-visible-splat color/SH0/Spherical-Beta backward (zero per-pixel powf/logf, non-atomic stores!)
__global__ void eval_vis_colors_bwd_kernel(
    int visible_count,
    const CameraViewPod cam,
    const GaussianViewPod gaussians,
    const int32_t* __restrict__ vis_gids,
    const float* __restrict__ v_color_vis,
    float* __restrict__ v_sh0,
    float* __restrict__ v_sb_lobes,
    float* __restrict__ v_means) {
    const int vid = blockIdx.x * blockDim.x + threadIdx.x;
    if (vid >= visible_count) {
        return;
    }
    const float vc0 = v_color_vis[vid * 3 + 0];
    const float vc1 = v_color_vis[vid * 3 + 1];
    const float vc2 = v_color_vis[vid * 3 + 2];
    if (vc0 == 0.0f && vc1 == 0.0f && vc2 == 0.0f) {
        return;
    }

    const int g = vis_gids[vid];
    if (v_sh0 != nullptr) {
        if ((gaussians.sh0[g * 3 + 0] * kShC0 + 0.5f) > 0.0f) v_sh0[g * 3 + 0] += vc0 * kShC0;
        if ((gaussians.sh0[g * 3 + 1] * kShC0 + 0.5f) > 0.0f) v_sh0[g * 3 + 1] += vc1 * kShC0;
        if ((gaussians.sh0[g * 3 + 2] * kShC0 + 0.5f) > 0.0f) v_sh0[g * 3 + 2] += vc2 * kShC0;
    }

    if (gaussians.num_sb_lobes <= 0 || gaussians.sb_lobes == nullptr) {
        return;
    }

    const f3 mean_w = {
        gaussians.means[g * 3 + 0],
        gaussians.means[g * 3 + 1],
        gaussians.means[g * 3 + 2]
    };
    const f3 t0 = make_f3(cam.t_w2c[0], cam.t_w2c[1], cam.t_w2c[2]);
    const f3 cam_o = mul_mat3_t(cam.R_w2c, -t0);
    const f3 diff_cam = mean_w - cam_o;
    const float dist_sq = dot3(diff_cam, diff_cam);
    if (dist_sq <= 1e-12f) {
        return;
    }
    const float inv_dist = rsqrtf(dist_sq);
    const f3 v_dir = diff_cam * inv_dist;
    const float beta_lo = fmaxf(-4.0f, gaussians.sb_min_beta);
    const int base_sb = g * gaussians.num_sb_lobes * 6;

    float v_vx = 0.0f, v_vy = 0.0f, v_vz = 0.0f;
    for (int l = 0; l < gaussians.num_sb_lobes; ++l) {
        const int off = base_sb + l * 6;
        const float theta = gaussians.sb_lobes[off + 3];
        const float phi = gaussians.sb_lobes[off + 4];
        float sin_t = 0.0f, cos_t = 0.0f, sin_p = 0.0f, cos_p = 0.0f;
        sincosf(theta, &sin_t, &cos_t);
        sincosf(phi, &sin_p, &cos_p);
        const float ax = sin_t * cos_p;
        const float ay = sin_t * sin_p;
        const float az = cos_t;
        const float cos_sim = v_dir.x * ax + v_dir.y * ay + v_dir.z * az;
        if (cos_sim <= 1e-7f) {
            continue;
        }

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
        const float v_lw = vc0 * amp_r + vc1 * amp_g + vc2 * amp_b;
        const float d_safe = (exponent < 1.0f) ? fmaxf(cos_sim, 1e-3f) : cos_sim;
        const float v_cos = v_lw * exponent * powf(d_safe, exponent - 1.0f);

        if (v_sb_lobes != nullptr) {
            v_sb_lobes[off + 0] += safe_clamp_grad(vc0 * lobe_w * sb_softplus_deriv(raw_r));
            v_sb_lobes[off + 1] += safe_clamp_grad(vc1 * lobe_w * sb_softplus_deriv(raw_g));
            v_sb_lobes[off + 2] += safe_clamp_grad(vc2 * lobe_w * sb_softplus_deriv(raw_b));
            v_sb_lobes[off + 3] += safe_clamp_grad(
                v_cos * (v_dir.x * cos_t * cos_p + v_dir.y * cos_t * sin_p - v_dir.z * sin_t));
            v_sb_lobes[off + 4] += safe_clamp_grad(
                v_cos * (-v_dir.x * sin_t * sin_p + v_dir.y * sin_t * cos_p));
            const float g_beta = v_lw * lobe_w * logf(fmaxf(cos_sim, 1e-7f)) * exponent;
            // Allow gradient to recover if pushing beta back inside [beta_lo, 4.0f]
            if ((raw_beta > beta_lo && raw_beta < 4.0f) ||
                (raw_beta <= beta_lo && g_beta < 0.0f) ||
                (raw_beta >= 4.0f && g_beta > 0.0f)) {
                v_sb_lobes[off + 5] += safe_clamp_grad(g_beta);
            }
        }

        v_vx += v_cos * ax;
        v_vy += v_cos * ay;
        v_vz += v_cos * az;
    }

    if (v_means != nullptr && (v_vx != 0.0f || v_vy != 0.0f || v_vz != 0.0f)) {
        const float vv_dot = v_vx * v_dir.x + v_vy * v_dir.y + v_vz * v_dir.z;
        v_means[g * 3 + 0] += safe_clamp_grad(inv_dist * (v_vx - vv_dot * v_dir.x));
        v_means[g * 3 + 1] += safe_clamp_grad(inv_dist * (v_vy - vv_dot * v_dir.y));
        v_means[g * 3 + 2] += safe_clamp_grad(inv_dist * (v_vz - vv_dot * v_dir.z));
    }
}

template <bool HasNormal, bool HasExtraDepth>
void launch_backward_variant(
    uint32_t num_micro_tiles,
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
    const GaussianGradOut& grad_out,
    float* v_color_vis) {
    using SmemType = std::conditional_t<HasNormal, BackwardSmemWithNormal, BackwardSmemBase>;
    constexpr size_t smem_bytes = sizeof(SmemType);
    static const bool configured = []() {
        auto* fn = &raster_backward_kernel<HasNormal, HasExtraDepth>;
        cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem_bytes));
        cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        return true;
    }();
    (void)configured;

    raster_backward_kernel<HasNormal, HasExtraDepth><<<dim3(num_micro_tiles), dim3(32, 1, 1), smem_bytes, stream>>>(
        cam, gaussians, num_tiles_x, meta, tile_ranges, sorted_ids,
        final_T_buf, last_contrib_buf, median_contrib_buf, bg_copy_buf,
        grad_in, grad_out, v_color_vis);
}

__global__ void zero_vis_grads_kernel(
    int vis_count,
    int sb_dim,
    const int32_t* __restrict__ vis_gids,
    GaussianGradOut grad_out) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= vis_count) return;
  const int g = vis_gids[t];
  if (g < 0) return;

  if (grad_out.v_means) {
    grad_out.v_means[g * 3 + 0] = 0.0f;
    grad_out.v_means[g * 3 + 1] = 0.0f;
    grad_out.v_means[g * 3 + 2] = 0.0f;
  }
  if (grad_out.v_quats) {
    grad_out.v_quats[g * 4 + 0] = 0.0f;
    grad_out.v_quats[g * 4 + 1] = 0.0f;
    grad_out.v_quats[g * 4 + 2] = 0.0f;
    grad_out.v_quats[g * 4 + 3] = 0.0f;
  }
  if (grad_out.v_log_scales) {
    grad_out.v_log_scales[g * 3 + 0] = 0.0f;
    grad_out.v_log_scales[g * 3 + 1] = 0.0f;
    grad_out.v_log_scales[g * 3 + 2] = 0.0f;
  }
  if (grad_out.v_logit_opacities) {
    grad_out.v_logit_opacities[g] = 0.0f;
  }
  if (grad_out.v_sh0) {
    grad_out.v_sh0[g * 3 + 0] = 0.0f;
    grad_out.v_sh0[g * 3 + 1] = 0.0f;
    grad_out.v_sh0[g * 3 + 2] = 0.0f;
  }
  if (grad_out.v_sb_lobes && sb_dim > 0) {
    const size_t base = size_t(g) * size_t(sb_dim);
    for (int d = 0; d < sb_dim; ++d) {
      grad_out.v_sb_lobes[base + d] = 0.0f;
    }
  }
  if (grad_out.splat_touched) {
    grad_out.splat_touched[g] = 0u;
  }
  if (grad_out.frame_blend_weight) {
    grad_out.frame_blend_weight[g] = 0.0f;
  }
  if (grad_out.frame_splat_error) {
    grad_out.frame_splat_error[g] = 0.0f;
  }
  if (grad_out.frame_marginal_sens) {
    grad_out.frame_marginal_sens[g] = 0.0f;
  }
  if (grad_out.frame_transition_weight) {
    grad_out.frame_transition_weight[g] = 0.0f;
  }
  if (grad_out.frame_fg_weight) {
    grad_out.frame_fg_weight[g] = 0.0f;
  }
}

} // namespace

bool rasterize_backward(
    const CameraViewPod& cam_in,
    const GaussianViewPod& gaussians,
    const RasterSavedState& saved,
    ScratchAllocator scratch,
    const RasterBackwardIn& grad_in,
    const GaussianGradOut& grad_out,
    cudaStream_t stream) {
    if (cam_in.width <= 0 || cam_in.height <= 0 || cam_in.fx <= 0.0f || cam_in.fy <= 0.0f) {
        return false;
    }
    if (cam_in.model_id != 1 && cam_in.model_id != 5) {
        return false;
    }

    CameraViewPod cam = cam_in;
    if (cam.model_id == 5 && cam.max_theta <= 0.0f) {
        cam.max_theta = fisheye_max_theta(cam.dist);
    } else if (cam.model_id != 5) {
        cam.max_theta = kPi;
    }

    const int N = gaussians.count;
    if (N > 0 && !grad_out.skip_dense_zero) {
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
        if (grad_out.frame_blend_weight && cudaMemsetAsync(grad_out.frame_blend_weight, 0, size_t(N) * sizeof(float), stream) != cudaSuccess) return false;
        if (grad_out.frame_splat_error && cudaMemsetAsync(grad_out.frame_splat_error, 0, size_t(N) * sizeof(float), stream) != cudaSuccess) return false;
        if (grad_out.frame_marginal_sens && cudaMemsetAsync(grad_out.frame_marginal_sens, 0, size_t(N) * sizeof(float), stream) != cudaSuccess) return false;
        if (grad_out.frame_transition_weight && cudaMemsetAsync(grad_out.frame_transition_weight, 0, size_t(N) * sizeof(float), stream) != cudaSuccess) return false;
        if (grad_out.frame_fg_weight && cudaMemsetAsync(grad_out.frame_fg_weight, 0, size_t(N) * sizeof(float), stream) != cudaSuccess) return false;
    }

    const int num_tiles_x = (cam.width + kTileSize - 1) / kTileSize;
    const int num_tiles_y = (cam.height + kTileSize - 1) / kTileSize;
    const uint32_t num_tiles = uint32_t(num_tiles_x) * uint32_t(num_tiles_y);

    if (N <= 0 || saved.num_intersections <= 0 || saved.visible_count <= 0 || saved.opaque == nullptr) {
        const SavedMeta* meta_ptr =
            (saved.opaque != nullptr && saved.opaque_bytes >= sizeof(SavedMeta))
                ? SavedLayout::compute(cam.width, cam.height, 0, 0, false).meta(saved.opaque)
                : nullptr;
        if (grad_out.v_bg_rgb != nullptr) {
            dim3 block(kTileSize, kTileSize);
            dim3 grid(num_tiles_x, num_tiles_y);
            raster_backward_empty_kernel<<<grid, block, 0, stream>>>(
                cam.width, cam.height, meta_ptr, grad_in.v_rgb, grad_out.v_bg_rgb);
        }
        return cudaGetLastError() == cudaSuccess;
    }

    SavedLayout layout = SavedLayout::compute(
        cam.width, cam.height, saved.visible_count, saved.num_intersections, false);
    if (saved.opaque_bytes < layout.total_bytes) {
        return false;
    }
    const bool has_bg_copy = (saved.opaque_bytes > layout.total_bytes);

    const SavedMeta* meta_ptr = layout.meta(saved.opaque);
    const int32_t* vis_gids = layout.vis_gids(saved.opaque);
    const uint32_t* tile_ranges = layout.tile_ranges(saved.opaque);
    const int32_t* sorted_ids = layout.sorted_ids(saved.opaque);
    const float* final_T_buf = layout.final_T(saved.opaque);
    const int32_t* last_contrib_buf = layout.last_contrib(saved.opaque);
    const int32_t* median_contrib_buf = layout.median_contrib(saved.opaque);
    const float* bg_copy_buf = has_bg_copy ? layout.bg_copy(saved.opaque) : nullptr;

    const bool need_color_vis =
        (grad_out.v_sh0 != nullptr) ||
        (grad_out.v_sb_lobes != nullptr && gaussians.num_sb_lobes > 0) ||
        (grad_out.v_means != nullptr && gaussians.num_sb_lobes > 0 && gaussians.sb_lobes != nullptr);
    float* v_color_vis = nullptr;
    if (need_color_vis) {
        v_color_vis = alloc_scratch<float>(scratch, size_t(saved.visible_count) * 3u);
        if (!v_color_vis) {
            return false;
        }
        if (cudaMemsetAsync(v_color_vis, 0, size_t(saved.visible_count) * 3u * sizeof(float), stream) != cudaSuccess) {
            return false;
        }
    }

    const bool has_normal = (grad_in.v_normal_cam_value_only != nullptr);
    const bool has_extra_depth =
        (grad_in.free_space_limit != nullptr && grad_in.free_space_weight != nullptr) ||
        (grad_in.behind_surface_limit != nullptr && grad_in.behind_surface_weight != nullptr) ||
        (grad_in.prior_surface_depth != nullptr);

    if (N > 0 && grad_out.skip_dense_zero && saved.visible_count > 0 && saved.vis_gids != nullptr) {
        const int sb_dim = (gaussians.num_sb_lobes > 0) ? (gaussians.num_sb_lobes * 6) : 0;
        zero_vis_grads_kernel<<<(saved.visible_count + 255) / 256, 256, 0, stream>>>(
            saved.visible_count, sb_dim, saved.vis_gids, grad_out);
        if (cudaGetLastError() != cudaSuccess) {
            return false;
        }
    }

    const uint32_t num_micro_tiles = num_tiles * 4u;
    if (has_normal) {
        if (has_extra_depth) {
            launch_backward_variant<true, true>(
                num_micro_tiles, stream, cam, gaussians, num_tiles_x, meta_ptr,
                tile_ranges, sorted_ids, final_T_buf, last_contrib_buf, median_contrib_buf,
                bg_copy_buf, grad_in, grad_out, v_color_vis);
        } else {
            launch_backward_variant<true, false>(
                num_micro_tiles, stream, cam, gaussians, num_tiles_x, meta_ptr,
                tile_ranges, sorted_ids, final_T_buf, last_contrib_buf, median_contrib_buf,
                bg_copy_buf, grad_in, grad_out, v_color_vis);
        }
    } else {
        if (has_extra_depth) {
            launch_backward_variant<false, true>(
                num_micro_tiles, stream, cam, gaussians, num_tiles_x, meta_ptr,
                tile_ranges, sorted_ids, final_T_buf, last_contrib_buf, median_contrib_buf,
                bg_copy_buf, grad_in, grad_out, v_color_vis);
        } else {
            launch_backward_variant<false, false>(
                num_micro_tiles, stream, cam, gaussians, num_tiles_x, meta_ptr,
                tile_ranges, sorted_ids, final_T_buf, last_contrib_buf, median_contrib_buf,
                bg_copy_buf, grad_in, grad_out, v_color_vis);
        }
    }
    if (cudaGetLastError() != cudaSuccess) {
        return false;
    }

    if (need_color_vis) {
        const int vis_blocks = (saved.visible_count + 255) / 256;
        eval_vis_colors_bwd_kernel<<<vis_blocks, 256, 0, stream>>>(
            saved.visible_count, cam, gaussians, vis_gids, v_color_vis,
            grad_out.v_sh0, grad_out.v_sb_lobes, grad_out.v_means);
        if (cudaGetLastError() != cudaSuccess) {
            return false;
        }
    }

    return true;
}

} // namespace geosun::splat::raster
