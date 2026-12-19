/* Copyright (c) 2026 Geosun. All rights reserved. */

#include "raster_api.hpp"
#include "raster_kernels.cuh"
#include "raster_math.cuh"

#include <cuda_fp16.h>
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
    float rs_o_w[8][3];
    float pix_d_w[kMaxMicroPixels][3];
    int32_t pix_last_c[kMaxMicroPixels];
    int32_t pix_med_c[kMaxMicroPixels];
    float pix_T[kMaxMicroPixels];
    float pix_S[kMaxMicroPixels];
    float pix_v_rgb[kMaxMicroPixels][3];
    float pix_v_alpha[kMaxMicroPixels];
    float pix_v_dc[kMaxMicroPixels];
    float pix_v_dvo[kMaxMicroPixels];
    float pix_v_med[kMaxMicroPixels];
    float pix_v_dm2[kMaxMicroPixels];
    float pix_err[kMaxMicroPixels];
    float pix_cv_w[kMaxMicroPixels];
    float pix_behind_buf[kMaxMicroPixels];
    int32_t surv_off[kMaxSurvBwd];
    __half pix_A_after[kMaxMicroPixels][3];
    __half pix_cv_rgb[kMaxMicroPixels][3];
    __half pix_T_final[kMaxMicroPixels];
    __half pix_med_prev_w[kMaxMicroPixels];
    uint8_t pix_local_xy[kMaxMicroPixels];
};

template <bool HasNormal>
struct BackwardSmem : BackwardSmemBase {};

template <>
struct BackwardSmem<true> : BackwardSmemBase {
    float pix_v_nc[kMaxMicroPixels][3];
};

static_assert(sizeof(BackwardSmem<true>) <= 7168,
              "BackwardSmem<true> must fit 12+ blocks/SM in 100 KiB SMEM including 1 KiB HW overhead");

template <bool HasNormal, bool MipFilter>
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
    const RasterBackwardIn grad_in,
    const GaussianGradOut grad_out,
    float* __restrict__ v_color_vis) {
    extern __shared__ uint8_t smem_raw[];
    using SmemType = BackwardSmem<HasNormal>;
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
    const float* __restrict__ bg_rgb_buf = meta->bg_rgb;
    const PrecompSplat* __restrict__ precomp_splats = meta->precomp_splats;
    const int32_t* __restrict__ vis_gids = meta->vis_gids;
    const int visible_count = int(meta->visible_count);

    const f3 t0_cam = make_f3(cam.t_w2c[0], cam.t_w2c[1], cam.t_w2c[2]);
    const f3 cam_o_w = mul_mat3_t(cam.R_w2c, -t0_cam);
    if (cam.has_rolling_shutter && lane < 8u) {
        const int coord = cam.rs_readout_rows
                              ? (my * kMicroTile + int(lane))
                              : (mx * kMicroTile + int(lane));
        const float dim = float(cam.rs_readout_rows ? cam.height : cam.width);
        const float s_rs = (float(coord) + 0.5f - 0.5f * dim) / dim;
        const f3 rs_d = make_f3(cam.rs_trans[0], cam.rs_trans[1], cam.rs_trans[2]);
        const f3 ro = mul_mat3_t(cam.R_w2c, s_rs * rs_d - t0_cam);
        smem.rs_o_w[lane][0] = ro.x;
        smem.rs_o_w[lane][1] = ro.y;
        smem.rs_o_w[lane][2] = ro.z;
    }

    const bool need_sens = (grad_out.frame_marginal_sens != nullptr);
    const bool need_trans = (grad_out.frame_transition_weight != nullptr);
    const bool need_fg_w = (grad_out.frame_fg_weight != nullptr);
    const bool need_fg_stats = need_sens || need_trans || need_fg_w;
    const bool has_fs_map = (grad_in.free_space_limit != nullptr && grad_in.free_space_weight != nullptr);
    const bool has_bk_map = (grad_in.behind_surface_limit != nullptr && grad_in.behind_surface_weight != nullptr);
    const bool has_prior_map = (grad_in.prior_surface_depth != nullptr);
    const bool has_ray_priors = has_fs_map || has_bk_map || has_prior_map;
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
        float cv_w = 0.0f;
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
            if (grad_in.color_variance_weight > 0.0f && grad_in.render_rgb != nullptr && pix_is_fg) {
                const float cov = 1.0f - T_final;
                if (cov >= 0.5f / 255.0f) {
                    const float pw = grad_in.color_variance_weight_map
                                         ? grad_in.color_variance_weight_map[pix]
                                         : 1.0f;
                    if (pw > 0.0f) {
                        const float norm_n = grad_in.color_variance_valid_count
                                                 ? fmaxf(*grad_in.color_variance_valid_count, 1.0f)
                                                 : float(plane);
                        cv_w = grad_in.color_variance_weight * pw / norm_n;
                    }
                }
            }

            // Skip completely unsupervised / Ignore-mask pixels (keep converged foreground pixels active for sensitivity)
            bool has_prior_sup = false;
            if (has_ray_priors) {
                if (has_fs_map) {
                    const float fl = grad_in.free_space_limit[pix];
                    if (fl > 0.0f && grad_in.free_space_weight[pix] != 0.0f) {
                        has_prior_sup = true;
                    }
                }
                if (!has_prior_sup && has_bk_map) {
                    const float bl = grad_in.behind_surface_limit[pix];
                    if ((bl > 0.0f && grad_in.behind_surface_weight[pix] != 0.0f) ||
                        (bl < 0.0f && grad_out.behind_step_front != nullptr)) {
                        has_prior_sup = true;
                    }
                }
                if (!has_prior_sup && has_prior_map && grad_out.behind_step_confirm != nullptr) {
                    if (grad_in.prior_surface_depth[pix] != 0.0f) {
                        has_prior_sup = true;
                    }
                }
            }

            has_pix_sup =
                (v_rgb0 != 0.0f) || (v_rgb1 != 0.0f) || (v_rgb2 != 0.0f) ||
                (va != 0.0f) || (vdc != 0.0f) || (vdvo != 0.0f) || (vmed != 0.0f) || (vdm2 != 0.0f) ||
                (vnc0 != 0.0f) || (vnc1 != 0.0f) || (vnc2 != 0.0f) ||
                (cv_w > 0.0f) ||
                has_prior_sup ||
                (err_p > 0.0f) ||
                (need_fg_stats && pix_is_fg);
        }

        const bool is_active = inside && (last_c >= 0) && has_pix_sup;
        const unsigned int act_mask = __ballot_sync(0xFFFFFFFFu, is_active);
        int dst = -1;
        if (is_active) {
            dst = n_active + __popc(act_mask & ((1u << lane) - 1u));
            f3 d_w;
            if (!cam.has_rolling_shutter) {
                d_w = mul_mat3_t(cam.R_w2c, unproject_pixel_dir(cam, x, y));
            } else {
                f3 o_unused;
                generate_pixel_ray(cam, x, y, o_unused, d_w);
            }
            smem.pix_local_xy[dst] = uint8_t((ly << 3) | lx);
            smem.pix_behind_buf[dst] = 0.0f;
            smem.pix_d_w[dst][0] = d_w.x;
            smem.pix_d_w[dst][1] = d_w.y;
            smem.pix_d_w[dst][2] = d_w.z;

            smem.pix_last_c[dst] = last_c;
            smem.pix_med_c[dst] = median_contrib_buf[pix];
            smem.pix_T[dst] = T_final;
            smem.pix_T_final[dst] = __float2half(fminf(fmaxf(T_final, 0.0f), 1.0f));

            float bg_r = meta->bg_solid[0];
            float bg_g = meta->bg_solid[1];
            float bg_b = meta->bg_solid[2];
            if (bg_is_image && bg_rgb_buf != nullptr) {
                bg_r = bg_rgb_buf[0 * plane + pix];
                bg_g = bg_rgb_buf[1 * plane + pix];
                bg_b = bg_rgb_buf[2 * plane + pix];
            }
            smem.pix_S[dst] = T_final * (v_rgb0 * bg_r + v_rgb1 * bg_g + v_rgb2 * bg_b);
            smem.pix_A_after[dst][0] = __float2half(T_final * bg_r);
            smem.pix_A_after[dst][1] = __float2half(T_final * bg_g);
            smem.pix_A_after[dst][2] = __float2half(T_final * bg_b);
            if (cv_w > 0.0f) {
                const float inv_cov = 1.0f / (1.0f - T_final);
                smem.pix_cv_rgb[dst][0] = __float2half((grad_in.render_rgb[0 * plane + pix] - T_final * bg_r) * inv_cov);
                smem.pix_cv_rgb[dst][1] = __float2half((grad_in.render_rgb[1 * plane + pix] - T_final * bg_g) * inv_cov);
                smem.pix_cv_rgb[dst][2] = __float2half((grad_in.render_rgb[2 * plane + pix] - T_final * bg_b) * inv_cov);
            } else {
                smem.pix_cv_rgb[dst][0] = __float2half(0.0f);
                smem.pix_cv_rgb[dst][1] = __float2half(0.0f);
                smem.pix_cv_rgb[dst][2] = __float2half(0.0f);
            }
            smem.pix_cv_w[dst] = cv_w;
            smem.pix_med_prev_w[dst] = __float2half(0.0f);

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

            // Holds precomputed o_g = M*(cam_o_w - mean_w) for global shutter, or mean_w for rolling shutter
            float reg_o0 = 0.0f, reg_o1 = 0.0f, reg_o2 = 0.0f;
            float opac = 0.0f;
            float M0 = 0.0f, M1 = 0.0f, M2 = 0.0f;
            float M3 = 0.0f, M4 = 0.0f, M5 = 0.0f;
            float M6 = 0.0f, M7 = 0.0f, M8 = 0.0f;
            float c_r = 0.0f, c_g = 0.0f, c_b = 0.0f;
            float s_mid = 0.0f;
            float bk_kill_scale = 0.0f;
            bool splat_in_roi = true;

            if (active) {
                my_off = smem.surv_off[base + int(lane)];
                const uint32_t packed = uint32_t(sorted_ids[range_start + uint32_t(my_off)]);
                vid = pack_mask ? int32_t(packed & 0x0FFFFFFFu) : int32_t(packed);
                g = (vis_gids != nullptr) ? vis_gids[vid] : vid;

                const PrecompSplat ps = precomp_splats[vid];
                opac = ps.opac;
                s_mid = ps.s_mid;
                if (has_bk_map) {
                    bk_kill_scale = (grad_in.behind_distrust != nullptr)
                                        ? fminf(fmaxf(grad_in.behind_distrust[g], 0.0f), 1.0f)
                                        : 1.0f;
                    splat_in_roi = (grad_in.splat_in_roi_mask == nullptr) ||
                                   (grad_in.splat_in_roi_mask[g] != 0u);
                }
                M0 = ps.M[0]; M1 = ps.M[1]; M2 = ps.M[2];
                M3 = ps.M[3]; M4 = ps.M[4]; M5 = ps.M[5];
                M6 = ps.M[6]; M7 = ps.M[7]; M8 = ps.M[8];
                if (!cam.has_rolling_shutter) {
                    const float dox0 = cam_o_w.x - ps.mean_w[0];
                    const float doy0 = cam_o_w.y - ps.mean_w[1];
                    const float doz0 = cam_o_w.z - ps.mean_w[2];
                    reg_o0 = M0 * dox0 + M1 * doy0 + M2 * doz0;
                    reg_o1 = M3 * dox0 + M4 * doy0 + M5 * doz0;
                    reg_o2 = M6 * dox0 + M7 * doy0 + M8 * doz0;
                } else {
                    reg_o0 = ps.mean_w[0];
                    reg_o1 = ps.mean_w[1];
                    reg_o2 = ps.mean_w[2];
                }
                c_r = ps.rgb[0];
                c_g = ps.rgb[1];
                c_b = ps.rgb[2];
            }

            bool touched = false;
            float G_M0 = 0.0f, G_M1 = 0.0f, G_M2 = 0.0f;
            float G_M3 = 0.0f, G_M4 = 0.0f, G_M5 = 0.0f;
            float G_M6 = 0.0f, G_M7 = 0.0f, G_M8 = 0.0f;
            float g_ml0 = 0.0f, g_ml1 = 0.0f, g_ml2 = 0.0f;
            float g_opac_photo = 0.0f;
            float g_vc0 = 0.0f, g_vc1 = 0.0f, g_vc2 = 0.0f;
            float g_err = 0.0f, g_w = 0.0f, g_blend_peak = 0.0f;
            float g_sens = 0.0f, g_trans = 0.0f, g_fg_w = 0.0f;
            float g_vnc0 = 0.0f, g_vnc1 = 0.0f, g_vnc2 = 0.0f;
            float g_bk_front = 0.0f, g_bk_back = 0.0f, g_bk_confirm = 0.0f;

            const int t_begin = p_lo;
            const int t_end = batch_splats + p_hi;
            for (int t = t_begin; t < t_end; ++t, __syncwarp(0xFFFFFFFFu)) {
                const int p = t - int(lane);
                if (active && p >= p_lo && p <= p_hi && my_off <= smem.pix_last_c[p]) {
                    const float dx = smem.pix_d_w[p][0];
                    const float dy = smem.pix_d_w[p][1];
                    const float dz = smem.pix_d_w[p][2];

                    float dox = 0.0f, doy = 0.0f, doz = 0.0f;
                    float ogx, ogy, ogz;
                    if (!cam.has_rolling_shutter) {
                        ogx = reg_o0;
                        ogy = reg_o1;
                        ogz = reg_o2;
                    } else {
                        const uint8_t lxy_rs = smem.pix_local_xy[p];
                        const uint8_t ridx = cam.rs_readout_rows ? uint8_t(lxy_rs >> 3) : uint8_t(lxy_rs & 7u);
                        dox = smem.rs_o_w[ridx][0] - reg_o0;
                        doy = smem.rs_o_w[ridx][1] - reg_o1;
                        doz = smem.rs_o_w[ridx][2] - reg_o2;
                        ogx = M0 * dox + M1 * doy + M2 * doz;
                        ogy = M3 * dox + M4 * doy + M5 * doz;
                        ogz = M6 * dox + M7 * doy + M8 * doz;
                    }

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
                            const float raw_alpha = opac * gauss_w;
                            const float alpha = fminf(kMaxAlpha, raw_alpha);

                            if (alpha >= kMinAlpha) {
                                touched = true;
                                const float one_m_alpha = 1.0f - alpha;
                                const float inv_oma = __fdiv_rn(1.0f, one_m_alpha);
                                const float T_i = fminf(smem.pix_T[p] * inv_oma, 1.0f);
                                const float w_i = T_i * alpha;

                                float fs_lim = 0.0f;
                                float fs_w = 0.0f;
                                float bk_lim = 0.0f;
                                float bk_w = 0.0f;
                                float d_prior = 0.0f;
                                bool has_bk_pix = false;
                                bool is_behind_surface = false;
                                bool detach_behind_prior = false;
                                bool suppress_ghost_meta = false;
                                if (has_ray_priors) {
                                    const uint8_t lxy_p = smem.pix_local_xy[p];
                                    const int pix_p = (my * kMicroTile + int(lxy_p >> 3)) * cam.width +
                                                      (mx * kMicroTile + int(lxy_p & 7u));
                                    if (has_fs_map) {
                                        fs_lim = __ldg(&grad_in.free_space_limit[pix_p]);
                                        if (fs_lim > 0.0f) {
                                            fs_w = __ldg(&grad_in.free_space_weight[pix_p]);
                                        }
                                    }
                                    if (has_bk_map) {
                                        bk_lim = __ldg(&grad_in.behind_surface_limit[pix_p]);
                                        if (bk_lim > 0.0f) {
                                            bk_w = __ldg(&grad_in.behind_surface_weight[pix_p]);
                                        }
                                    }
                                    if (has_prior_map) {
                                        d_prior = __ldg(&grad_in.prior_surface_depth[pix_p]);
                                    }
                                    has_bk_pix = (bk_lim > 0.0f && bk_w > 0.0f);
                                    is_behind_surface = has_bk_pix && (tau > bk_lim);
                                    const float d_prior_back =
                                        (d_prior > 0.0f)
                                            ? (d_prior + fmaxf(kBehindPriorAbsMarginM, kBehindPriorRelMargin * d_prior))
                                            : 0.0f;
                                    const bool is_behind_prior = (d_prior > 0.0f) && (tau > d_prior_back);
                                    detach_behind_prior =
                                        has_bk_map && is_behind_prior && splat_in_roi &&
                                        ((T_i < kBehindPriorOccludedMaxT) || (bk_lim < kBehindGlassSentinel));
                                    const float d_prior_abs = fabsf(d_prior);
                                    const float front_tol =
                                        (d_prior_abs > 0.0f)
                                            ? fmaxf(kBehindFrontConfirmAbsTolM, kBehindFrontConfirmRelTol * d_prior_abs)
                                            : 0.0f;
                                    if (has_bk_pix) {
                                        if (tau > bk_lim) {
                                            if (T_i >= kBehindEvidenceMinT) {
                                                g_bk_back += w_i;
                                            }
                                        } else if (!(d_prior > 0.0f) || (tau <= d_prior + front_tol)) {
                                            g_bk_front += w_i;
                                        }
                                    } else if (bk_lim < kBehindGlassSentinel) {
                                        if (T_i >= kBehindFrontConfirmMinT) {
                                            g_bk_front += w_i;
                                        }
                                    } else if (bk_lim < 0.0f && !is_behind_prior) {
                                        g_bk_front += w_i;
                                    }
                                    if (d_prior_abs > 0.0f && T_i >= kBehindFrontConfirmMinT && !is_behind_surface) {
                                        if (fabsf(tau - d_prior_abs) <= front_tol) {
                                            g_bk_confirm += w_i;
                                        }
                                    }
                                    suppress_ghost_meta =
                                        is_behind_surface &&
                                        ((grad_in.behind_distrust != nullptr) ? (bk_kill_scale > 0.75f) : true);
                                }

                                const float vr0 = smem.pix_v_rgb[p][0];
                                const float vr1 = smem.pix_v_rgb[p][1];
                                const float vr2 = smem.pix_v_rgb[p][2];

                                g_vc0 += w_i * vr0;
                                g_vc1 += w_i * vr1;
                                g_vc2 += w_i * vr2;

                                float u_cv = 0.0f;
                                const float cv_w = smem.pix_cv_w[p];
                                if (cv_w > 0.0f) {
                                    const float dr0 = c_r - __half2float(smem.pix_cv_rgb[p][0]);
                                    const float dr1 = c_g - __half2float(smem.pix_cv_rgb[p][1]);
                                    const float dr2 = c_b - __half2float(smem.pix_cv_rgb[p][2]);
                                    if (!detach_behind_prior) {
                                        const float two_w = 2.0f * cv_w * w_i;
                                        g_vc0 += two_w * dr0;
                                        g_vc1 += two_w * dr1;
                                        g_vc2 += two_w * dr2;
                                    }
                                    u_cv = cv_w * (dr0 * dr0 + dr1 * dr1 + dr2 * dr2);
                                }

                                const float v_dc = smem.pix_v_dc[p];
                                const float v_dm2 = smem.pix_v_dm2[p];
                                const float v_dvo = smem.pix_v_dvo[p];
                                const int32_t med_c = smem.pix_med_c[p];
                                const float v_med_p = smem.pix_v_med[p];
                                float v_med = 0.0f;
                                if (med_c >= 0 && v_med_p != 0.0f) {
                                    if (my_off == med_c) {
                                        if (T_i >= 0.9999f) {
                                            if (!detach_behind_prior) {
                                                v_med = v_med_p;
                                            }
                                            smem.pix_med_prev_w[p] = __float2half(0.0f);
                                        } else {
                                            const float denom = fmaxf(-__logf(one_m_alpha), 1e-6f);
                                            const float w_med = fminf(fmaxf((__logf(T_i) + 0.69314718056f) / denom, 0.0f), 1.0f);
                                            if (!detach_behind_prior) {
                                                v_med = v_med_p * w_med;
                                                smem.pix_med_prev_w[p] = __float2half(1.0f - w_med);
                                            } else {
                                                smem.pix_med_prev_w[p] = __float2half(0.0f);
                                            }
                                        }
                                    } else if (my_off < med_c) {
                                        const float prev_w = __half2float(smem.pix_med_prev_w[p]);
                                        if (prev_w != 0.0f) {
                                            if (!detach_behind_prior) {
                                                v_med = v_med_p * prev_w;
                                            }
                                            smem.pix_med_prev_w[p] = __float2half(0.0f);
                                        }
                                    }
                                }

                                const float v_tau = detach_behind_prior
                                                        ? 0.0f
                                                        : (w_i * (v_dc + v_dvo + 2.0f * v_dm2 * tau) + v_med);

                                const float u_base =
                                    vr0 * c_r + vr1 * c_g + vr2 * c_b +
                                    smem.pix_v_alpha[p] +
                                    v_dc * tau +
                                    v_dm2 * (tau * tau);
                                const float u_i_self = u_base + (detach_behind_prior ? 0.0f : u_cv);
                                const float u_i_buf = u_base + u_cv;

                                const float S_cur = smem.pix_S[p];
                                const float v_alpha = T_i * u_i_self - S_cur * inv_oma;
                                smem.pix_S[p] = S_cur + w_i * u_i_buf;
                                smem.pix_T[p] = T_i;

                                if (has_bk_pix) {
                                    const bool in_front_surface_band = (fs_lim <= 0.0f) || (tau >= fs_lim);
                                    const float bk_buf = smem.pix_behind_buf[p];
                                    if (tau > bk_lim) {
                                        if (bk_kill_scale > 0.0f) {
                                            g_opac_photo += T_i * gauss_w * (bk_w * bk_kill_scale);
                                        }
                                        const float seal_scale = fmaxf(bk_kill_scale, kBehindFrontSealMinScale);
                                        smem.pix_behind_buf[p] = bk_buf + (0.4f * bk_w * seal_scale) * w_i;
                                    } else if (in_front_surface_band && raw_alpha < kMaxAlpha) {
                                        g_opac_photo += gauss_w * (-bk_buf * inv_oma);
                                    }
                                }

                                const float v_raw_alpha = (raw_alpha < kMaxAlpha) ? v_alpha : 0.0f;
                                g_opac_photo += v_raw_alpha * gauss_w;

                                if (v_raw_alpha != 0.0f || v_tau != 0.0f) {
                                    const float v_gauss_w = v_raw_alpha * opac;
                                    const float v_rho2 = -0.5f * gauss_w * v_gauss_w;

                                    const float inv_a = 1.0f / a;
                                    const float two_vrho2 = 2.0f * v_rho2;
                                    const float v_tau_over_a = (a_raw >= kMinRaySq) ? (v_tau * inv_a) : 0.0f;

                                    const float vogx = two_vrho2 * xgx - v_tau_over_a * dgx;
                                    const float vogy = two_vrho2 * xgy - v_tau_over_a * dgy;
                                    const float vogz = two_vrho2 * xgz - v_tau_over_a * dgz;

                                    const float vdgx = two_vrho2 * tau * xgx - v_tau_over_a * (xgx + tau * dgx);
                                    const float vdgy = two_vrho2 * tau * xgy - v_tau_over_a * (xgy + tau * dgy);
                                    const float vdgz = two_vrho2 * tau * xgz - v_tau_over_a * (xgz + tau * dgz);

                                    g_ml0 += vogx;
                                    g_ml1 += vogy;
                                    g_ml2 += vogz;

                                    if (!cam.has_rolling_shutter) {
                                        G_M0 += vdgx * dx;
                                        G_M1 += vdgx * dy;
                                        G_M2 += vdgx * dz;
                                        G_M3 += vdgy * dx;
                                        G_M4 += vdgy * dy;
                                        G_M5 += vdgy * dz;
                                        G_M6 += vdgz * dx;
                                        G_M7 += vdgz * dy;
                                        G_M8 += vdgz * dz;
                                    } else {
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
                                }

                                if (fs_lim > 0.0f && tau > 0.0f && tau < fs_lim && fs_w > 0.0f) {
                                    const float fs_eff = free_space_effective_weight(tau, tau, fs_lim, fs_w, s_mid);
                                    g_opac_photo += gauss_w * fs_eff;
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
                                }
                                g_w += w_i;
                                if (need_fg_stats) {
                                    const bool p_fg = ((fg_mask_bits >> uint32_t(p)) & 1ull) != 0ull;
                                    const bool p_trans = ((trans_mask_bits >> uint32_t(p)) & 1ull) != 0ull;
                                    if (need_sens) {
                                        const float a0 = __half2float(smem.pix_A_after[p][0]);
                                        const float a1 = __half2float(smem.pix_A_after[p][1]);
                                        const float a2 = __half2float(smem.pix_A_after[p][2]);
                                        if (p_fg) {
                                            const float dc0 = alpha * (T_i * c_r - a0 * inv_oma);
                                            const float dc1 = alpha * (T_i * c_g - a1 * inv_oma);
                                            const float dc2 = alpha * (T_i * c_b - a2 * inv_oma);
                                            const float T_fin = __half2float(smem.pix_T_final[p]);
                                            const float dt = alpha * T_fin * inv_oma;
                                            g_sens += ((dc0 * dc0 + dc1 * dc1 + dc2 * dc2) * (1.0f / 3.0f) +
                                                       hole_sens_w * dt * dt) *
                                                      T_i;
                                        }
                                        smem.pix_A_after[p][0] = __float2half(a0 + w_i * c_r);
                                        smem.pix_A_after[p][1] = __float2half(a1 + w_i * c_g);
                                        smem.pix_A_after[p][2] = __float2half(a2 + w_i * c_b);
                                    }
                                    if (p_fg) {
                                        g_fg_w += w_i;
                                        if (p_trans) {
                                            g_trans += w_i;
                                        }
                                    }
                                }
                                const float bp_hit = suppress_ghost_meta ? kBehindDeadBlendPeak : w_i;
                                g_blend_peak = fmaxf(g_blend_peak, bp_hit);
                            }
                        }
                    }
                }
            }

            if (active && touched) {
                const PrecompSplat& ps_post = precomp_splats[vid];
                const float mw0 = ps_post.mean_w[0];
                const float mw1 = ps_post.mean_w[1];
                const float mw2 = ps_post.mean_w[2];
                if (!cam.has_rolling_shutter) {
                    const float gs_dox = cam_o_w.x - mw0;
                    const float gs_doy = cam_o_w.y - mw1;
                    const float gs_doz = cam_o_w.z - mw2;
                    G_M0 += g_ml0 * gs_dox;
                    G_M1 += g_ml0 * gs_doy;
                    G_M2 += g_ml0 * gs_doz;
                    G_M3 += g_ml1 * gs_dox;
                    G_M4 += g_ml1 * gs_doy;
                    G_M5 += g_ml1 * gs_doz;
                    G_M6 += g_ml2 * gs_dox;
                    G_M7 += g_ml2 * gs_doy;
                    G_M8 += g_ml2 * gs_doz;
                }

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

                float s_raw[3];
                bool above_min_scale[3];
                #pragma unroll
                for (int k = 0; k < 3; ++k) {
                    const float exp_ls = expf(ls[k]);
                    above_min_scale[k] = (exp_ls > kMinScale);
                    s_raw[k] = fmaxf(exp_ls, kMinScale);
                }

                float g_logit_opac = 0.0f;
                float g_ls[3] = {0.0f, 0.0f, 0.0f};
                float GR0 = 0.0f, GR1 = 0.0f, GR2 = 0.0f;
                float GR3 = 0.0f, GR4 = 0.0f, GR5 = 0.0f;
                float GR6 = 0.0f, GR7 = 0.0f, GR8 = 0.0f;

                if constexpr (!MipFilter) {
                    g_logit_opac = g_opac_photo * opac * (1.0f - opac);
                    float s_inv[3];
                    #pragma unroll
                    for (int k = 0; k < 3; ++k) {
                        s_inv[k] = fminf(1.0f / s_raw[k], kMaxInvScale);
                    }
                    const float v_s_inv[3] = {
                        G_M0 * R_g.m[0] + G_M1 * R_g.m[3] + G_M2 * R_g.m[6],
                        G_M3 * R_g.m[1] + G_M4 * R_g.m[4] + G_M5 * R_g.m[7],
                        G_M6 * R_g.m[2] + G_M7 * R_g.m[5] + G_M8 * R_g.m[8]
                    };
                    #pragma unroll
                    for (int k = 0; k < 3; ++k) {
                        const bool active_k = above_min_scale[k] && ((1.0f / s_raw[k]) <= kMaxInvScale);
                        g_ls[k] = active_k ? (-v_s_inv[k] * s_inv[k]) : 0.0f;
                    }
                    // Register-scalar G_R[m*3 + k] (eliminates stack spill!)
                    GR0 = G_M0 * s_inv[0]; GR1 = G_M3 * s_inv[1]; GR2 = G_M6 * s_inv[2];
                    GR3 = G_M1 * s_inv[0]; GR4 = G_M4 * s_inv[1]; GR5 = G_M7 * s_inv[2];
                    GR6 = G_M2 * s_inv[0]; GR7 = G_M5 * s_inv[1]; GR8 = G_M8 * s_inv[2];
                } else {
                    // Calibrated transverse Mip VJP (J_w, F_w detached wrt mean to prevent spurious depth pull):
                    //   C_w = Sigma_w + F_w,  M^T M = Q = C_w^-1,  opac_eff = opac_raw * m_iv
                    const float opac_raw = sigmoidf(gaussians.logit_opacities[g]);
                    const float m_iv = ps_post.mip_scale;
                    g_logit_opac = g_opac_photo * m_iv * opac_raw * (1.0f - opac_raw);

                    // 1) G_C = -0.25 * (H * Q + (H * Q)^T), where H = M^T * G_M and Q = M^T * M
                    double gc0 = 0.0, gc1 = 0.0, gc2 = 0.0, gc3 = 0.0, gc4 = 0.0, gc5 = 0.0;
                    {
                        const double dm0 = double(M0), dm1 = double(M1), dm2 = double(M2);
                        const double dm3 = double(M3), dm4 = double(M4), dm5 = double(M5);
                        const double dm6 = double(M6), dm7 = double(M7), dm8 = double(M8);
                        const double gm0 = double(G_M0), gm1 = double(G_M1), gm2 = double(G_M2);
                        const double gm3 = double(G_M3), gm4 = double(G_M4), gm5 = double(G_M5);
                        const double gm6 = double(G_M6), gm7 = double(G_M7), gm8 = double(G_M8);

                        const double h00 = dm0 * gm0 + dm3 * gm3 + dm6 * gm6;
                        const double h01 = dm0 * gm1 + dm3 * gm4 + dm6 * gm7;
                        const double h02 = dm0 * gm2 + dm3 * gm5 + dm6 * gm8;
                        const double h10 = dm1 * gm0 + dm4 * gm3 + dm7 * gm6;
                        const double h11 = dm1 * gm1 + dm4 * gm4 + dm7 * gm7;
                        const double h12 = dm1 * gm2 + dm4 * gm5 + dm7 * gm8;
                        const double h20 = dm2 * gm0 + dm5 * gm3 + dm8 * gm6;
                        const double h21 = dm2 * gm1 + dm5 * gm4 + dm8 * gm7;
                        const double h22 = dm2 * gm2 + dm5 * gm5 + dm8 * gm8;

                        const double q00 = dm0 * dm0 + dm3 * dm3 + dm6 * dm6;
                        const double q01 = dm0 * dm1 + dm3 * dm4 + dm6 * dm7;
                        const double q02 = dm0 * dm2 + dm3 * dm5 + dm6 * dm8;
                        const double q11 = dm1 * dm1 + dm4 * dm4 + dm7 * dm7;
                        const double q12 = dm1 * dm2 + dm4 * dm5 + dm7 * dm8;
                        const double q22 = dm2 * dm2 + dm5 * dm5 + dm8 * dm8;

                        const double p00 = h00 * q00 + h01 * q01 + h02 * q02;
                        const double p01 = h00 * q01 + h01 * q11 + h02 * q12;
                        const double p02 = h00 * q02 + h01 * q12 + h02 * q22;
                        const double p10 = h10 * q00 + h11 * q01 + h12 * q02;
                        const double p11 = h10 * q01 + h11 * q11 + h12 * q12;
                        const double p12 = h10 * q02 + h11 * q12 + h12 * q22;
                        const double p20 = h20 * q00 + h21 * q01 + h22 * q02;
                        const double p21 = h20 * q01 + h21 * q11 + h22 * q12;
                        const double p22 = h20 * q02 + h21 * q12 + h22 * q22;

                        gc0 = -0.5 * p00;
                        gc1 = -0.25 * (p01 + p10);
                        gc2 = -0.25 * (p02 + p20);
                        gc3 = -0.5 * p11;
                        gc4 = -0.25 * (p12 + p21);
                        gc5 = -0.5 * p22;
                    }

                    // 2) Add G_Sigma^(m) = J_w^T * G_S * J_w from m_iv = sqrt(det(S) / det(S + gamma*I))
                    if (g_opac_photo != 0.0f) {
                        f3 mc_s = mul_mat3(cam.R_w2c, make_f3(mw0, mw1, mw2)) + t0_cam;
                        const float rs_s = ps_post.rs_s;
                        if (cam.has_rolling_shutter && rs_s != 0.0f) {
                            const f3 sw = make_f3(rs_s * cam.rs_rot[0], rs_s * cam.rs_rot[1], rs_s * cam.rs_rot[2]);
                            const f3 sd = make_f3(rs_s * cam.rs_trans[0], rs_s * cam.rs_trans[1], rs_s * cam.rs_trans[2]);
                            mc_s = so3_exp_vec(sw, mc_s - sd);
                        }
                        MipJac Jw{};
                        if (compute_calibrated_mip_jacobian<false>(cam, mc_s, rs_s, Jw)) {
                            double S00 = 0.0, S01 = 0.0, S11 = 0.0;
                            #pragma unroll
                            for (int k = 0; k < 3; ++k) {
                                const double sk = double(s_raw[k]);
                                const double rx = double(R_g.m[0 * 3 + k]) * sk;
                                const double ry = double(R_g.m[1 * 3 + k]) * sk;
                                const double rz = double(R_g.m[2 * 3 + k]) * sk;
                                const double a = Jw.a0 * rx + Jw.a1 * ry + Jw.a2 * rz;
                                const double b = Jw.b0 * rx + Jw.b1 * ry + Jw.b2 * rz;
                                S00 += a * a;
                                S01 += a * b;
                                S11 += b * b;
                            }
                            const double g_var = double(kMipFilterVar);
                            const double det_S = S00 * S11 - S01 * S01;
                            const double Se00 = S00 + g_var;
                            const double Se11 = S11 + g_var;
                            const double det_Se = Se00 * Se11 - S01 * S01;
                            if (det_S > 1e-18 && det_Se > 1e-18) {
                                const double inv_detS = 1.0 / det_S;
                                const double inv_detSe = 1.0 / det_Se;
                                const double m_d = sqrt(fmin(fmax(det_S * inv_detSe, 0.0), 1.0));
                                const double coeff = 0.5 * double(g_opac_photo) * double(opac_raw) * m_d;
                                const double gs00 = coeff * (S11 * inv_detS - Se11 * inv_detSe);
                                const double gs01 = coeff * (-S01 * inv_detS + S01 * inv_detSe);
                                const double gs11 = coeff * (S00 * inv_detS - Se00 * inv_detSe);

                                const double a0 = Jw.a0, a1 = Jw.a1, a2 = Jw.a2;
                                const double b0 = Jw.b0, b1 = Jw.b1, b2 = Jw.b2;
                                const double t00 = gs00 * a0 + gs01 * b0;
                                const double t10 = gs01 * a0 + gs11 * b0;
                                const double t01 = gs00 * a1 + gs01 * b1;
                                const double t11 = gs01 * a1 + gs11 * b1;
                                const double t02 = gs00 * a2 + gs01 * b2;
                                const double t12 = gs01 * a2 + gs11 * b2;

                                gc0 += a0 * t00 + b0 * t10;
                                gc1 += a0 * t01 + b0 * t11;
                                gc2 += a0 * t02 + b0 * t12;
                                gc3 += a1 * t01 + b1 * t11;
                                gc4 += a1 * t02 + b1 * t12;
                                gc5 += a2 * t02 + b2 * t12;
                            }
                        }
                    }

                    // 3) Pull back symmetric G_Sigma = G_C + G_Sigma^(m) to log_scales & G_R
                    {
                        const double two_s0 = 2.0 * double(s_raw[0]) * double(s_raw[0]);
                        const double r00 = double(R_g.m[0]), r10 = double(R_g.m[3]), r20 = double(R_g.m[6]);
                        const double w00 = gc0 * r00 + gc1 * r10 + gc2 * r20;
                        const double w10 = gc1 * r00 + gc3 * r10 + gc4 * r20;
                        const double w20 = gc2 * r00 + gc4 * r10 + gc5 * r20;
                        g_ls[0] = above_min_scale[0] ? float(two_s0 * (r00 * w00 + r10 * w10 + r20 * w20)) : 0.0f;
                        GR0 = float(two_s0 * w00);
                        GR3 = float(two_s0 * w10);
                        GR6 = float(two_s0 * w20);
                    }
                    {
                        const double two_s1 = 2.0 * double(s_raw[1]) * double(s_raw[1]);
                        const double r01 = double(R_g.m[1]), r11 = double(R_g.m[4]), r21 = double(R_g.m[7]);
                        const double w01 = gc0 * r01 + gc1 * r11 + gc2 * r21;
                        const double w11 = gc1 * r01 + gc3 * r11 + gc4 * r21;
                        const double w21 = gc2 * r01 + gc4 * r11 + gc5 * r21;
                        g_ls[1] = above_min_scale[1] ? float(two_s1 * (r01 * w01 + r11 * w11 + r21 * w21)) : 0.0f;
                        GR1 = float(two_s1 * w01);
                        GR4 = float(two_s1 * w11);
                        GR7 = float(two_s1 * w21);
                    }
                    {
                        const double two_s2 = 2.0 * double(s_raw[2]) * double(s_raw[2]);
                        const double r02 = double(R_g.m[2]), r12 = double(R_g.m[5]), r22 = double(R_g.m[8]);
                        const double w02 = gc0 * r02 + gc1 * r12 + gc2 * r22;
                        const double w12 = gc1 * r02 + gc3 * r12 + gc4 * r22;
                        const double w22 = gc2 * r02 + gc4 * r12 + gc5 * r22;
                        g_ls[2] = above_min_scale[2] ? float(two_s2 * (r02 * w02 + r12 * w12 + r22 * w22)) : 0.0f;
                        GR2 = float(two_s2 * w02);
                        GR5 = float(two_s2 * w12);
                        GR8 = float(two_s2 * w22);
                    }
                }

                if constexpr (HasNormal) {
                    const int k_min = int(ps_post.k_min_f + 0.5f);
                    const float rs_s = ps_post.rs_s;
                    const float flip_sign = ps_post.flip_sign;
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
                if (need_blend_peak && g_blend_peak > 0.0f) {
                    atomicMaxFloat(&grad_out.blend_peak_accum[g], g_blend_peak);
                }
                if (grad_out.behind_step_front != nullptr && g_bk_front > 0.0f) {
                    flush_atomic(&grad_out.behind_step_front[g], g_bk_front);
                }
                if (grad_out.behind_step_back != nullptr && g_bk_back > 0.0f) {
                    flush_atomic(&grad_out.behind_step_back[g], g_bk_back);
                }
                if (grad_out.behind_step_confirm != nullptr && g_bk_confirm > 0.0f) {
                    flush_atomic(&grad_out.behind_step_confirm[g], g_bk_confirm);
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
        if ((gaussians.sh0[g * 3 + 0] * kShC0 + 0.5f) > 0.0f || vc0 < 0.0f) v_sh0[g * 3 + 0] += vc0 * kShC0;
        if ((gaussians.sh0[g * 3 + 1] * kShC0 + 0.5f) > 0.0f || vc1 < 0.0f) v_sh0[g * 3 + 1] += vc1 * kShC0;
        if ((gaussians.sh0[g * 3 + 2] * kShC0 + 0.5f) > 0.0f || vc2 < 0.0f) v_sh0[g * 3 + 2] += vc2 * kShC0;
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

template <bool HasNormal, bool MipFilter>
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
    const RasterBackwardIn& grad_in,
    const GaussianGradOut& grad_out,
    float* v_color_vis) {
    using SmemType = BackwardSmem<HasNormal>;
    constexpr size_t smem_bytes = sizeof(SmemType);
    static const bool configured = []() {
        auto* fn = &raster_backward_kernel<HasNormal, MipFilter>;
        cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, int(smem_bytes));
        cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        return true;
    }();
    (void)configured;

    raster_backward_kernel<HasNormal, MipFilter><<<dim3(num_micro_tiles), dim3(32, 1, 1), smem_bytes, stream>>>(
        cam, gaussians, num_tiles_x, meta, tile_ranges, sorted_ids,
        final_T_buf, last_contrib_buf, median_contrib_buf,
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
  if (grad_out.behind_step_front) {
    grad_out.behind_step_front[g] = 0.0f;
  }
  if (grad_out.behind_step_back) {
    grad_out.behind_step_back[g] = 0.0f;
  }
  if (grad_out.behind_step_confirm) {
    grad_out.behind_step_confirm[g] = 0.0f;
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
        if (grad_out.behind_step_front && cudaMemsetAsync(grad_out.behind_step_front, 0, size_t(N) * sizeof(float), stream) != cudaSuccess) return false;
        if (grad_out.behind_step_back && cudaMemsetAsync(grad_out.behind_step_back, 0, size_t(N) * sizeof(float), stream) != cudaSuccess) return false;
        if (grad_out.behind_step_confirm && cudaMemsetAsync(grad_out.behind_step_confirm, 0, size_t(N) * sizeof(float), stream) != cudaSuccess) return false;
    }

    const int num_tiles_x = (cam.width + kTileSize - 1) / kTileSize;
    const int num_tiles_y = (cam.height + kTileSize - 1) / kTileSize;
    const uint32_t num_tiles = uint32_t(num_tiles_x) * uint32_t(num_tiles_y);

    if (N <= 0 || saved.num_intersections <= 0 || saved.visible_count <= 0 || saved.opaque == nullptr) {
        const SavedMeta* meta_ptr =
            (saved.opaque != nullptr && saved.opaque_bytes >= sizeof(SavedMeta))
                ? SavedLayout::compute(cam.width, cam.height, 0, 0).meta(saved.opaque)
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
        cam.width, cam.height, saved.visible_count, saved.num_intersections);
    if (saved.opaque_bytes < layout.total_bytes) {
        return false;
    }

    const SavedMeta* meta_ptr = layout.meta(saved.opaque);
    const int32_t* vis_gids = layout.vis_gids(saved.opaque);
    const uint32_t* tile_ranges = layout.tile_ranges(saved.opaque);
    const int32_t* sorted_ids = layout.sorted_ids(saved.opaque);
    const float* final_T_buf = layout.final_T(saved.opaque);
    const int32_t* last_contrib_buf = layout.last_contrib(saved.opaque);
    const int32_t* median_contrib_buf = layout.median_contrib(saved.opaque);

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

    if (N > 0 && grad_out.skip_dense_zero && saved.visible_count > 0 && saved.vis_gids != nullptr) {
        const int sb_dim = (gaussians.num_sb_lobes > 0) ? (gaussians.num_sb_lobes * 6) : 0;
        zero_vis_grads_kernel<<<(saved.visible_count + 255) / 256, 256, 0, stream>>>(
            saved.visible_count, sb_dim, saved.vis_gids, grad_out);
        if (cudaGetLastError() != cudaSuccess) {
            return false;
        }
    }

    const uint32_t num_micro_tiles = num_tiles * 4u;
    auto launch_bwd = [&](auto has_n, auto has_m) {
        launch_backward_variant<decltype(has_n)::value, decltype(has_m)::value>(
            num_micro_tiles, stream, cam, gaussians, num_tiles_x, meta_ptr,
            tile_ranges, sorted_ids, final_T_buf, last_contrib_buf, median_contrib_buf,
            grad_in, grad_out, v_color_vis);
    };
    const bool mip_filter = saved.mip_filter || gaussians.mip_filter;
    if (has_normal) {
        if (mip_filter) launch_bwd(std::true_type{}, std::true_type{});
        else launch_bwd(std::true_type{}, std::false_type{});
    } else {
        if (mip_filter) launch_bwd(std::false_type{}, std::true_type{});
        else launch_bwd(std::false_type{}, std::false_type{});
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
