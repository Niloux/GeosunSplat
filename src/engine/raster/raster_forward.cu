/* Copyright (c) 2026 Geosun. All rights reserved. */

#include "raster_api.hpp"
#include "raster_kernels.cuh"
#include "raster_math.cuh"

#include <cub/cub.cuh>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <type_traits>

namespace geosun::splat::raster {
namespace {

using namespace detail;

constexpr int kMicroTile = 8;
constexpr int kFwdBatchSize = 64;
constexpr uint32_t kSplitKThreshold = 4096u;
constexpr uint32_t kSplitKChunkSize = 2048u;

struct TilePositiveOp {
    __host__ __device__ __forceinline__ uint32_t operator()(uint32_t cnt) const {
        return (cnt > 0u) ? 1u : 0u;
    }
};

struct SplitKWorkItem {
    uint32_t tile_id;
    uint32_t range_start;
    uint32_t range_end;
    uint32_t chunk_idx;
    uint32_t num_chunks;
    uint32_t chunk_base; // offset in seg_* arrays for this tile's chunk 0
};

struct SplitKHeavyTile {
    uint32_t tile_id;
    uint32_t range_start;
    uint32_t range_end;
    uint32_t num_chunks;
    uint32_t chunk_base;
};

__global__ void project_count_kernel(
    const CameraViewPod cam,
    const GaussianViewPod gaussians,
    float sensor_max_theta,
    uint32_t* __restrict__ tile_counts,
    TileBbox* __restrict__ tile_bboxes,
    TileEllipse* __restrict__ tile_ellipses,
    float* __restrict__ sort_depths,
    float* __restrict__ rs_s_out,
    float* __restrict__ max_screen_share_accum,
    float* __restrict__ frame_screen_share) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gaussians.count) {
        return;
    }

    if (frame_screen_share != nullptr) {
        frame_screen_share[idx] = 0.0f;
    }

    if (gaussians.free_mask != nullptr && gaussians.free_mask[idx] != 0) {
        tile_counts[idx] = 0u;
        return;
    }

    const float logit_opac = gaussians.logit_opacities[idx];
    const float opac = sigmoidf(logit_opac);
    if (!(opac >= kMinAlpha) || !isfinite(opac)) {
        tile_counts[idx] = 0u;
        return;
    }

    const f3 mean_w = {
        gaussians.means[idx * 3 + 0],
        gaussians.means[idx * 3 + 1],
        gaussians.means[idx * 3 + 2]
    };
    const f3 mean_c0 = mul_mat3(cam.R_w2c, mean_w) +
                       make_f3(cam.t_w2c[0], cam.t_w2c[1], cam.t_w2c[2]);
    const float r_sort0 = len3(mean_c0);

    const float ls[3] = {
        gaussians.log_scales[idx * 3 + 0],
        gaussians.log_scales[idx * 3 + 1],
        gaussians.log_scales[idx * 3 + 2]
    };
    float s_raw[3];
    float max_scale = 0.0f;
    for (int k = 0; k < 3; ++k) {
        s_raw[k] = fmaxf(expf(ls[k]), kMinScale);
        max_scale = fmaxf(max_scale, s_raw[k]);
    }
    if (!isfinite(max_scale)) {
        max_scale = 1e6f;
    }

    const float rxy_c0 = sqrtf(mean_c0.x * mean_c0.x + mean_c0.y * mean_c0.y);
    const float k_sigma_raw = sqrtf(2.0f * logf(fmaxf(255.0f * opac, 1.0f)));
    const float r_gauss = max_scale * k_sigma_raw;

    float rs_trans_pad = 0.0f;
    float rs_ang_pad = 0.0f;
    if (cam.has_rolling_shutter) {
        const float rs_t_len = sqrtf(
            cam.rs_trans[0] * cam.rs_trans[0] +
            cam.rs_trans[1] * cam.rs_trans[1] +
            cam.rs_trans[2] * cam.rs_trans[2]);
        const float rs_r_len = sqrtf(
            cam.rs_rot[0] * cam.rs_rot[0] +
            cam.rs_rot[1] * cam.rs_rot[1] +
            cam.rs_rot[2] * cam.rs_rot[2]);
        rs_trans_pad = 0.65f * rs_t_len;
        rs_ang_pad = 0.65f * rs_r_len;
    }

    const bool in_fisheye_fov =
        (cam.model_id != 5) ||
        (r_sort0 <= r_gauss + rs_trans_pad) ||
        (atan2f(rxy_c0, mean_c0.z) <=
         sensor_max_theta + rs_ang_pad +
             asinf(fminf((r_gauss + rs_trans_pad) / fmaxf(r_sort0, 1e-6f), 1.0f)));

    // Record max_screen_share_accum / frame_screen_share BEFORE opac_eff_max culling
    if (max_screen_share_accum != nullptr || frame_screen_share != nullptr) {
        const bool is_front_or_fisheye =
            (cam.model_id == 1) ? (mean_c0.z > -(r_gauss + rs_trans_pad)) : in_fisheye_fov;
        if (is_front_or_fisheye && isfinite(r_sort0) && r_sort0 < cam.far_plane) {
            float share = 1.0f;
            if (isfinite(r_gauss) && r_gauss < r_sort0) {
                const float denom = r_sort0 + sqrtf(fmaxf(r_sort0 * r_sort0 - r_gauss * r_gauss, 0.0f));
                share = (denom > 0.0f) ? fminf(fmaxf(r_gauss / denom, 0.0f), 1.0f) : 1.0f;
            }
            if (frame_screen_share != nullptr) {
                frame_screen_share[idx] = share;
            }
            if (max_screen_share_accum != nullptr) {
                atomicMaxFloat(&max_screen_share_accum[idx], share);
            }
        }
    }

    if (!(r_sort0 + rs_trans_pad > cam.near_plane && r_sort0 - rs_trans_pad < cam.far_plane)) {
        tile_counts[idx] = 0u;
        return;
    }
    if (cam.model_id == 5 && !in_fisheye_fov) {
        tile_counts[idx] = 0u;
        return;
    }

    float s_eff[3];
    float c_mip_max = 1.0f;
    if (gaussians.mip_filter) {
        const float f_avg = fmaxf(sqrtf(fabsf(cam.fx * cam.fy)), 1.0f);
        const float v_mip = kMipFilterVar * ((r_sort0 * r_sort0) / (f_avg * f_avg));
        float r_ratio[3];
        for (int k = 0; k < 3; ++k) {
            const float sr2 = s_raw[k] * s_raw[k];
            const float se2 = sr2 + v_mip;
            s_eff[k] = sqrtf(se2);
            r_ratio[k] = sr2 / se2;
        }
        const float q0 = r_ratio[1] * r_ratio[2];
        const float q1 = r_ratio[0] * r_ratio[2];
        const float q2 = r_ratio[0] * r_ratio[1];
        c_mip_max = sqrtf(fmaxf(q0, fmaxf(q1, q2)));
    } else {
        for (int k = 0; k < 3; ++k) {
            s_eff[k] = s_raw[k];
        }
    }

    const float opac_eff_max = opac * c_mip_max;
    if (!(opac_eff_max >= kMinAlpha) || !isfinite(opac_eff_max)) {
        tile_counts[idx] = 0u;
        return;
    }
    const float k_sigma = sqrtf(2.0f * logf(fmaxf(255.0f * opac_eff_max, 1.0f)));

    const float q_raw[4] = {
        gaussians.quats[idx * 4 + 0],
        gaussians.quats[idx * 4 + 1],
        gaussians.quats[idx * 4 + 2],
        gaussians.quats[idx * 4 + 3]
    };
    float q_norm[4];
    float inv_qn = 1.0f;
    m3 R_g;
    quat_to_rotmat(q_raw, q_norm, inv_qn, R_g);

    const float max_theta = cam.max_theta;
    float u0 = 0.0f, v0 = 0.0f;
    f3 mean_c_s = mean_c0;
    float s_splat = 0.0f;
    if (!project_cam0_point_rs(cam, mean_c0, max_theta, u0, v0, 0.0f, &mean_c_s, &s_splat, false)) {
        tile_counts[idx] = 0u;
        return;
    }
    const float r_sort = len3(mean_c_s);
    if (!(r_sort > cam.near_plane && r_sort < cam.far_plane)) {
        tile_counts[idx] = 0u;
        return;
    }
    if (cam.model_id == 1 && !(mean_c_s.z > cam.near_plane)) {
        tile_counts[idx] = 0u;
        return;
    }

    // Transform principal axes into reference camera space once (eliminates FP32
    // cancellation on large world coordinates and saves 6-12 mat3 muls per splat).
    f3 axis_c[3];
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        const f3 col_w = {R_g.m[0 * 3 + k], R_g.m[1 * 3 + k], R_g.m[2 * 3 + k]};
        axis_c[k] = s_eff[k] * mul_mat3(cam.R_w2c, col_w);
    }

    // Standard 3DGUT UT: alpha = 0.10 strict first; fallback alpha = 0.05 with soft
    // fisheye rim clamping so valid FOV-rim splats do not flicker or pop out.
    constexpr float kAlphas[2] = {0.1f, 0.05f};
    bool ut_ok = false;
    float mu_u = u0;
    float mu_v = v0;
    float cov_xx = 0.0f;
    float cov_xy = 0.0f;
    float cov_yy = 0.0f;

    for (int a_idx = 0; a_idx < 2; ++a_idx) {
        const float alpha = kAlphas[a_idx];
        const float gamma = alpha * 1.7320508075688772f;
        const bool soft_rim = (a_idx == 1 && cam.model_id == 5);
        float sum_dx = 0.0f, sum_dy = 0.0f;
        float sum_xx = 0.0f, sum_xy = 0.0f, sum_yy = 0.0f;
        bool all_ok = true;
        for (int k = 0; k < 3; ++k) {
            const f3 dc = gamma * axis_c[k];
            float up = 0.0f, vp = 0.0f, un = 0.0f, vn = 0.0f;
            if (!project_cam0_point_rs(cam, mean_c0 + dc, max_theta, up, vp, s_splat, nullptr, nullptr, soft_rim) ||
                !project_cam0_point_rs(cam, mean_c0 - dc, max_theta, un, vn, s_splat, nullptr, nullptr, soft_rim)) {
                all_ok = false;
                break;
            }
            const float dxp = up - u0, dyp = vp - v0;
            const float dxn = un - u0, dyn = vn - v0;
            sum_dx += dxp + dxn;
            sum_dy += dyp + dyn;
            sum_xx += dxp * dxp + dxn * dxn;
            sum_xy += dxp * dyp + dxn * dyn;
            sum_yy += dyp * dyp + dyn * dyn;
        }
        if (all_ok) {
            const float w = 1.0f / (6.0f * alpha * alpha);
            const float dmx = w * sum_dx;
            const float dmy = w * sum_dy;
            const float w_delta = 2.0f - alpha * alpha;
            mu_u = u0 + dmx;
            mu_v = v0 + dmy;
            cov_xx = w * sum_xx + w_delta * dmx * dmx;
            cov_xy = w * sum_xy + w_delta * dmx * dmy;
            cov_yy = w * sum_yy + w_delta * dmy * dmy;
            ut_ok = isfinite(mu_u) && isfinite(mu_v) &&
                    isfinite(cov_xx) && isfinite(cov_xy) && isfinite(cov_yy);
            if (ut_ok) {
                break;
            }
        }
    }

    if (!ut_ok) {
        tile_counts[idx] = 0u;
        return;
    }

    // Tight footprint matching 3DGUT unfiltered vs mip-filtered regime.
    // Cap 2x2 covariance eigenvalues individually BEFORE multiplying by k_sigma_sq so:
    //  1) FP32 never overflows to +inf on extreme close-range splats, and
    //  2) elongated splats bound only their major axis to 2*max(W,H) while preserving
    //     their true minor-axis screen thickness (no isotropic crushing).
    const float k_sigma_sq = k_sigma * k_sigma;
    const float max_screen_rad = 2.0f * float(max(cam.width, cam.height));
    const float max_foot_var = max_screen_rad * max_screen_rad;
    const float scale_mult = gaussians.mip_filter ? k_sigma_sq : (k_sigma_sq * 1.04f);
    const float max_cov_var = max_foot_var / fmaxf(scale_mult, 1.0f);

    float cxx_c = fmaxf(cov_xx, 0.0f);
    float cyy_c = fmaxf(cov_yy, 0.0f);
    const float max_xy_r = 0.999f * sqrtf(cxx_c) * sqrtf(cyy_c);
    float cxy_c = fminf(fmaxf(cov_xy, -max_xy_r), max_xy_r);

    const float half_tr = 0.5f * (cxx_c + cyy_c);
    const float half_diff = 0.5f * (cxx_c - cyy_c);
    const float disc = hypotf(half_diff, cxy_c);
    const float lam1 = half_tr + disc;
    if (!isfinite(lam1) || lam1 > max_cov_var) {
        const float lam2 = fminf(fmaxf(half_tr - disc, 0.0f), max_cov_var);
        float ex = 1.0f, ey = 0.0f;
        if (isfinite(disc) && disc > 1e-12f) {
            const float vx = (half_diff >= 0.0f) ? (half_diff + disc) : cxy_c;
            const float vy = (half_diff >= 0.0f) ? cxy_c : (disc - half_diff);
            const float vn = hypotf(vx, vy);
            if (isfinite(vn) && vn > 1e-12f) {
                ex = vx / vn;
                ey = vy / vn;
            }
        }
        const float dl = max_cov_var - lam2;
        cxx_c = lam2 + dl * (ex * ex);
        cxy_c = dl * (ex * ey);
        cyy_c = lam2 + dl * (ey * ey);
    }

    float foot_xx = 0.0f, foot_xy = 0.0f, foot_yy = 0.0f;
    if (gaussians.mip_filter) {
        const float blur = 0.1f;
        foot_xx = scale_mult * (cxx_c + blur);
        foot_xy = scale_mult * cxy_c;
        foot_yy = scale_mult * (cyy_c + blur);
    } else {
        constexpr float kUnfilteredMarginVar = 0.08f * 0.08f;
        foot_xx = scale_mult * cxx_c + kUnfilteredMarginVar;
        foot_xy = scale_mult * cxy_c;
        foot_yy = scale_mult * cyy_c + kUnfilteredMarginVar;
    }

    const float det = foot_xx * foot_yy - foot_xy * foot_xy;
    if (!isfinite(det) || det <= 1e-12f) {
        tile_counts[idx] = 0u;
        return;
    }
    const float inv_det = 1.0f / det;

    // Ellipse represented in unit quadratic form: cxx*dx^2 + 2*cxy*dx*dy + cyy*dy^2 <= 1.0
    TileEllipse ellipse{
        mu_u,
        mu_v,
        foot_yy * inv_det,
        -foot_xy * inv_det,
        foot_xx * inv_det,
        1.0f
    };
    if (!(ellipse.cxx > 1e-18f && ellipse.cyy > 1e-18f &&
          isfinite(ellipse.cxx) && isfinite(ellipse.cxy) && isfinite(ellipse.cyy))) {
        tile_counts[idx] = 0u;
        return;
    }

    const float ext_x = sqrtf(fmaxf(foot_xx, 0.0f));
    const float ext_y = sqrtf(fmaxf(foot_yy, 0.0f));

    // Pixel centers hit test: j + 0.5 in [mu_u - ext_x, mu_u + ext_x]
    int px_min = max(0, int(ceilf(mu_u - ext_x - 0.5f)));
    int px_max = min(cam.width - 1, int(floorf(mu_u + ext_x - 0.5f)));
    int py_min = max(0, int(ceilf(mu_v - ext_y - 0.5f)));
    int py_max = min(cam.height - 1, int(floorf(mu_v + ext_y - 0.5f)));

    // 3D sphere-cone angular radius bound (clips UT distortion blow-up without ruining diagonal ellipses)
    const float s_eff_max = fmaxf(s_eff[0], fmaxf(s_eff[1], s_eff[2]));
    float r_bound = k_sigma * s_eff_max;
    float rs_ang_pad_cone = 0.0f;
    if (cam.has_rolling_shutter) {
        const float rs_t_len = sqrtf(
            cam.rs_trans[0] * cam.rs_trans[0] +
            cam.rs_trans[1] * cam.rs_trans[1] +
            cam.rs_trans[2] * cam.rs_trans[2]);
        const float rs_r_len = sqrtf(
            cam.rs_rot[0] * cam.rs_rot[0] +
            cam.rs_rot[1] * cam.rs_rot[1] +
            cam.rs_rot[2] * cam.rs_rot[2]);
        r_bound += 0.65f * rs_t_len;
        rs_ang_pad_cone = 0.65f * rs_r_len;
    }

    if (cam.model_id == 5 && r_bound < r_sort * 0.999f) {
        const float rxy = sqrtf(mean_c_s.x * mean_c_s.x + mean_c_s.y * mean_c_s.y);
        const float theta = atan2f(rxy, mean_c_s.z);
        const float delta_theta = asinf(fminf(r_bound / r_sort, 0.999f)) + rs_ang_pad_cone;
        const float theta_hi = fminf(theta + delta_theta, max_theta);
        const float theta_lo = fmaxf(theta - delta_theta, 0.0f);
        const float r_d0 = fisheye_theta_d(fminf(theta, max_theta), cam.dist);
        const float r_hi = fisheye_theta_d(theta_hi, cam.dist);
        const float r_lo = fisheye_theta_d(theta_lo, cam.dist);
        float max_d_norm = 0.0f;
        if (theta <= delta_theta || theta + delta_theta >= kPi - 1e-3f) {
            max_d_norm = r_hi + r_d0;
        } else {
            const float sin_dphi = fminf(1.0f, sinf(delta_theta) / fmaxf(sinf(theta), 1e-6f));
            const float cos_dphi = sqrtf(fmaxf(0.0f, 1.0f - sin_dphi * sin_dphi));
            const float d_hi_sq = fmaxf(0.0f, r_hi * r_hi + r_d0 * r_d0 - 2.0f * r_hi * r_d0 * cos_dphi);
            const float d_lo_sq = fmaxf(0.0f, r_lo * r_lo + r_d0 * r_d0 - 2.0f * r_lo * r_d0 * cos_dphi);
            max_d_norm = sqrtf(fmaxf(d_hi_sq, d_lo_sq));
        }
        const float cone_ext_x = cam.fx * max_d_norm + 2.5f;
        const float cone_ext_y = cam.fy * max_d_norm + 2.5f;
        if (isfinite(cone_ext_x) && isfinite(cone_ext_y)) {
            const int c_px_min = max(0, int(floorf(u0 - cone_ext_x)));
            const int c_px_max = min(cam.width - 1, int(ceilf(u0 + cone_ext_x)));
            const int c_py_min = max(0, int(floorf(v0 - cone_ext_y)));
            const int c_py_max = min(cam.height - 1, int(ceilf(v0 + cone_ext_y)));
            // Keep tight intersection WITHOUT overwriting thin ellipse shape unless UT blew up
            if (ext_x > cone_ext_x * 2.0f && ext_y > cone_ext_y * 2.0f) {
                const float rx_c = fmaxf(cone_ext_x, 1.0f);
                const float ry_c = fmaxf(cone_ext_y, 1.0f);
                ellipse = TileEllipse{
                    u0, v0, 1.0f / (rx_c * rx_c), 0.0f, 1.0f / (ry_c * ry_c), 1.0f
                };
                px_min = c_px_min;
                px_max = c_px_max;
                py_min = c_py_min;
                py_max = c_py_max;
            } else {
                px_min = max(px_min, c_px_min);
                px_max = min(px_max, c_px_max);
                py_min = max(py_min, c_py_min);
                py_max = min(py_max, c_py_max);
            }
        }
    } else if (cam.model_id == 1 && mean_c_s.z > r_bound * 1.05f) {
        const float z_min = mean_c_s.z - r_bound;
        const float tan_x = fabsf(mean_c_s.x / mean_c_s.z);
        const float tan_y = fabsf(mean_c_s.y / mean_c_s.z);
        const float cone_ext_x = cam.fx * (r_bound / z_min) * (1.0f + tan_x) + 2.5f;
        const float cone_ext_y = cam.fy * (r_bound / z_min) * (1.0f + tan_y) + 2.5f;
        if (isfinite(cone_ext_x) && isfinite(cone_ext_y)) {
            px_min = max(px_min, max(0, int(floorf(u0 - cone_ext_x))));
            px_max = min(px_max, min(cam.width - 1, int(ceilf(u0 + cone_ext_x))));
            py_min = max(py_min, max(0, int(floorf(v0 - cone_ext_y))));
            py_max = min(py_max, min(cam.height - 1, int(ceilf(v0 + cone_ext_y))));
        }
    }

    if (px_min > px_max || py_min > py_max) {
        tile_counts[idx] = 0u;
        return;
    }

    const int tx_min = px_min / kTileSize;
    const int tx_max = px_max / kTileSize + 1;
    const int ty_min = py_min / kTileSize;
    const int ty_max = py_max / kTileSize + 1;

    // Analytic row-span tile counting: skips O(tiles^2) corner dead space
    uint32_t count_tiles = 0u;
    for (int ty = ty_min; ty < ty_max; ++ty) {
        const float y0_rel = float(ty * kTileSize) - ellipse.mu_v;
        const float y1_rel = float((ty + 1) * kTileSize) - ellipse.mu_v;
        float x_lo_rel = 0.0f, x_hi_rel = 0.0f;
        if (!ellipse_band_x_span(ellipse, y0_rel, y1_rel, x_lo_rel, x_hi_rel)) {
            continue;
        }
        const int row_tx_min = max(tx_min, int(floorf((ellipse.mu_u + x_lo_rel) / float(kTileSize))));
        const int row_tx_max = min(tx_max, int(floorf((ellipse.mu_u + x_hi_rel) / float(kTileSize))) + 1);
        for (int tx = row_tx_min; tx < row_tx_max; ++tx) {
            if (compute_quad_mask(ellipse, tx, ty) != 0u) {
                ++count_tiles;
            }
        }
    }

    tile_counts[idx] = count_tiles;
    if (count_tiles > 0u) {
        tile_bboxes[idx] = TileBbox{
            uint16_t(tx_min),
            uint16_t(ty_min),
            uint16_t(tx_max),
            uint16_t(ty_max)
        };
        tile_ellipses[idx] = ellipse;
        sort_depths[idx] = r_sort;
        if (rs_s_out != nullptr) {
            rs_s_out[idx] = s_splat;
        }
    }
}

__global__ void scatter_vis_gids_kernel(
    int N,
    const uint32_t* __restrict__ tile_counts,
    const uint32_t* __restrict__ vis_offsets,
    int32_t* __restrict__ vis_gids) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < N && tile_counts[idx] > 0u) {
        vis_gids[vis_offsets[idx]] = int32_t(idx);
    }
}

__global__ void bake_vis_splats_and_emit_keys_kernel(
    int visible_count,
    int num_tiles_x,
    uint32_t num_tiles,
    const CameraViewPod cam,
    const GaussianViewPod gaussians,
    bool need_normal,
    const int32_t* __restrict__ vis_gids,
    const uint32_t* __restrict__ tile_offsets,
    const uint32_t* __restrict__ tile_counts,
    const TileBbox* __restrict__ tile_bboxes,
    const TileEllipse* __restrict__ tile_ellipses,
    const float* __restrict__ sort_depths,
    const float* __restrict__ rs_s_in,
    PrecompSplat* __restrict__ precomp_splats,
    uint64_t* __restrict__ keys_out,
    int32_t* __restrict__ vals_out) {
    const int vid = blockIdx.x * blockDim.x + threadIdx.x;
    if (vid >= visible_count) {
        return;
    }
    const int g = vis_gids[vid];

    // 1) Precompute PrecompSplat[vid] ONCE per visible splat (incl. SH0 + Spherical Beta baking)
    const f3 mean_w = {
        gaussians.means[g * 3 + 0],
        gaussians.means[g * 3 + 1],
        gaussians.means[g * 3 + 2]
    };
    const float opac = sigmoidf(gaussians.logit_opacities[g]);
    const float s_splat = (rs_s_in != nullptr) ? rs_s_in[g] : 0.0f;

    // Compute camera-space mean at shutter coordinate s_splat
    const f3 t0 = make_f3(cam.t_w2c[0], cam.t_w2c[1], cam.t_w2c[2]);
    f3 mean_c_s = mul_mat3(cam.R_w2c, mean_w) + t0;
    if (cam.has_rolling_shutter && s_splat != 0.0f) {
        const f3 sw = make_f3(s_splat * cam.rs_rot[0], s_splat * cam.rs_rot[1], s_splat * cam.rs_rot[2]);
        const f3 sd = make_f3(s_splat * cam.rs_trans[0], s_splat * cam.rs_trans[1], s_splat * cam.rs_trans[2]);
        mean_c_s = so3_exp_vec(sw, mean_c_s - sd);
    }
    const float r_sort_c0 = len3(mul_mat3(cam.R_w2c, mean_w) + t0);

    const float ls[3] = {
        gaussians.log_scales[g * 3 + 0],
        gaussians.log_scales[g * 3 + 1],
        gaussians.log_scales[g * 3 + 2]
    };
    float s_raw[3], s_inv[3];
    float q_mip[3] = {1.0f, 1.0f, 1.0f};
    if (gaussians.mip_filter) {
        const float f_avg = fmaxf(sqrtf(fabsf(cam.fx * cam.fy)), 1.0f);
        const float v_mip = kMipFilterVar * ((r_sort_c0 * r_sort_c0) / (f_avg * f_avg));
        float r_ratio[3];
        for (int k = 0; k < 3; ++k) {
            s_raw[k] = fmaxf(expf(ls[k]), kMinScale);
            const float sr2 = s_raw[k] * s_raw[k];
            const float se2 = sr2 + v_mip;
            s_inv[k] = fminf(rsqrtf(se2), kMaxInvScale);
            r_ratio[k] = sr2 / se2;
        }
        q_mip[0] = r_ratio[1] * r_ratio[2];
        q_mip[1] = r_ratio[0] * r_ratio[2];
        q_mip[2] = r_ratio[0] * r_ratio[1];
    } else {
        for (int k = 0; k < 3; ++k) {
            s_raw[k] = fmaxf(expf(ls[k]), kMinScale);
            s_inv[k] = fminf(1.0f / s_raw[k], kMaxInvScale);
        }
    }

    const float q_raw[4] = {
        gaussians.quats[g * 4 + 0],
        gaussians.quats[g * 4 + 1],
        gaussians.quats[g * 4 + 2],
        gaussians.quats[g * 4 + 3]
    };
    float q_norm[4];
    float inv_qn = 1.0f;
    m3 R_g;
    quat_to_rotmat(q_raw, q_norm, inv_qn, R_g);

    PrecompSplat ps{};
    ps.mean_w[0] = mean_w.x;
    ps.mean_w[1] = mean_w.y;
    ps.mean_w[2] = mean_w.z;
    ps.opac = opac;
    for (int k = 0; k < 3; ++k) {
        ps.M[k * 3 + 0] = s_inv[k] * R_g.m[0 * 3 + k];
        ps.M[k * 3 + 1] = s_inv[k] * R_g.m[1 * 3 + k];
        ps.M[k * 3 + 2] = s_inv[k] * R_g.m[2 * 3 + k];
    }
    ps.rs_s = s_splat;

    // View-dependent color: max(sh0 * C0 + 0.5, 0) + Spherical Beta specular lobes
    float cr = fmaxf(gaussians.sh0[g * 3 + 0] * kShC0 + 0.5f, 0.0f);
    float cg = fmaxf(gaussians.sh0[g * 3 + 1] * kShC0 + 0.5f, 0.0f);
    float cb = fmaxf(gaussians.sh0[g * 3 + 2] * kShC0 + 0.5f, 0.0f);
    if (gaussians.num_sb_lobes > 0 && gaussians.sb_lobes != nullptr) {
        const f3 cam_o = mul_mat3_t(cam.R_w2c, -t0);
        const f3 diff_cam = mean_w - cam_o;
        const float dist_sq = dot3(diff_cam, diff_cam);
        if (dist_sq > 1e-12f) {
            const float inv_dist = rsqrtf(dist_sq);
            const f3 v_dir = diff_cam * inv_dist;
            const float beta_lo = fmaxf(-4.0f, gaussians.sb_min_beta);
            const int base_sb = g * gaussians.num_sb_lobes * 6;
            for (int l = 0; l < gaussians.num_sb_lobes; ++l) {
                const int off = base_sb + l * 6;
                const float theta = gaussians.sb_lobes[off + 3];
                const float phi = gaussians.sb_lobes[off + 4];
                float sin_t = 0.0f, cos_t = 0.0f, sin_p = 0.0f, cos_p = 0.0f;
                sincosf(theta, &sin_t, &cos_t);
                sincosf(phi, &sin_p, &cos_p);
                const float cos_sim = v_dir.x * (sin_t * cos_p) +
                                      v_dir.y * (sin_t * sin_p) +
                                      v_dir.z * cos_t;
                if (cos_sim > 1e-7f) {
                    const float beta = fminf(fmaxf(gaussians.sb_lobes[off + 5], beta_lo), 4.0f);
                    const float exponent = 4.0f * expf(beta);
                    const float lobe_w = powf(cos_sim, exponent);
                    cr += sb_softplus(gaussians.sb_lobes[off + 0]) * lobe_w;
                    cg += sb_softplus(gaussians.sb_lobes[off + 1]) * lobe_w;
                    cb += sb_softplus(gaussians.sb_lobes[off + 2]) * lobe_w;
                }
            }
        }
    }
    ps.rgb[0] = cr;
    ps.rgb[1] = cg;
    ps.rgb[2] = cb;
    ps.q_mip[0] = q_mip[0];
    ps.q_mip[1] = q_mip[1];
    ps.q_mip[2] = q_mip[2];

    if (need_normal) {
        int k_min = 0;
        float flip_sign = 1.0f;
        f3 nc;
        compute_normal_cam(cam, R_g, ls, mean_c_s, s_splat, k_min, flip_sign, nc);
        ps.k_min_f = float(k_min);
        ps.flip_sign = flip_sign;
        ps.nc_cam[0] = nc.x;
        ps.nc_cam[1] = nc.y;
        ps.nc_cam[2] = nc.z;
    } else {
        ps.k_min_f = 0.0f;
        ps.flip_sign = 1.0f;
        ps.nc_cam[0] = 0.0f;
        ps.nc_cam[1] = 0.0f;
        ps.nc_cam[2] = 0.0f;
    }
    precomp_splats[vid] = ps;

    // 2) Emit (tile_id | depth_bits, quad_mask | vid) using exact analytic row-span
    const uint32_t n = tile_counts[g];
    const TileBbox bb = tile_bboxes[g];
    const TileEllipse ellipse = tile_ellipses[g];
    const uint32_t depth_bits = __float_as_uint(sort_depths[g]);
    uint32_t cur = tile_offsets[g];
    const uint32_t end_cur = cur + n;
    const bool pack_mask = (visible_count < (1 << 28));

    for (uint16_t ty = bb.ty_min; ty < bb.ty_max; ++ty) {
        const float y0_rel = float(ty * kTileSize) - ellipse.mu_v;
        const float y1_rel = float((int(ty) + 1) * kTileSize) - ellipse.mu_v;
        float x_lo_rel = 0.0f, x_hi_rel = 0.0f;
        if (!ellipse_band_x_span(ellipse, y0_rel, y1_rel, x_lo_rel, x_hi_rel)) {
            continue;
        }
        const int row_tx_min = max(int(bb.tx_min), int(floorf((ellipse.mu_u + x_lo_rel) / float(kTileSize))));
        const int row_tx_max = min(int(bb.tx_max), int(floorf((ellipse.mu_u + x_hi_rel) / float(kTileSize))) + 1);
        for (int tx = row_tx_min; tx < row_tx_max; ++tx) {
            const uint32_t qm = compute_quad_mask(ellipse, tx, int(ty));
            if (qm != 0u && cur < end_cur) {
                const uint32_t tile_id = uint32_t(ty) * uint32_t(num_tiles_x) + uint32_t(tx);
                keys_out[cur] = (uint64_t(tile_id) << 32) | uint64_t(depth_bits);
                vals_out[cur] = pack_mask ? int32_t((qm << 28) | uint32_t(vid)) : int32_t(vid);
                ++cur;
            }
        }
    }

    while (cur < end_cur) {
        keys_out[cur] = (uint64_t(num_tiles) << 32);
        vals_out[cur] = 0;
        ++cur;
    }
}

__global__ void identify_tile_ranges_kernel(
    int num_intersections,
    uint32_t num_tiles,
    const uint64_t* __restrict__ sorted_keys,
    uint32_t* __restrict__ tile_ranges) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= num_intersections) {
        return;
    }
    const uint32_t cur_tile = uint32_t(sorted_keys[idx] >> 32);
    if (idx == 0) {
        if (cur_tile < num_tiles) {
            tile_ranges[cur_tile * 2 + 0] = 0u;
        }
    } else {
        const uint32_t prev_tile = uint32_t(sorted_keys[idx - 1] >> 32);
        if (cur_tile != prev_tile) {
            if (prev_tile < num_tiles) {
                tile_ranges[prev_tile * 2 + 1] = uint32_t(idx);
            }
            if (cur_tile < num_tiles) {
                tile_ranges[cur_tile * 2 + 0] = uint32_t(idx);
            }
        }
    }
    if (idx == num_intersections - 1) {
        if (cur_tile < num_tiles) {
            tile_ranges[cur_tile * 2 + 1] = uint32_t(num_intersections);
        }
    }
}

__global__ void compute_tile_lengths_kernel(
    int num_tiles,
    const uint32_t* __restrict__ tile_ranges,
    uint32_t* __restrict__ tile_lengths,
    uint32_t* __restrict__ tile_ids) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < num_tiles) {
        const uint32_t s = tile_ranges[tid * 2 + 0];
        const uint32_t e = tile_ranges[tid * 2 + 1];
        tile_lengths[tid] = (e > s) ? (e - s) : 0u;
        tile_ids[tid] = uint32_t(tid);
    }
}

__global__ void build_splitk_manifest_kernel(
    int num_tiles,
    const uint32_t* __restrict__ sorted_lengths,
    const uint32_t* __restrict__ sorted_tile_order,
    const uint32_t* __restrict__ tile_ranges,
    SplitKHeavyTile* __restrict__ heavy_tiles,
    uint32_t* __restrict__ counts_out) {
    // Sorted lengths are strictly descending, so heavy tiles are a contiguous prefix.
    if (blockIdx.x != 0 || threadIdx.x != 0) {
        return;
    }
    uint32_t n_heavy = 0u;
    uint32_t n_chunks = 0u;
    for (int r = 0; r < num_tiles; ++r) {
        const uint32_t len = sorted_lengths[r];
        if (len <= kSplitKThreshold) {
            break;
        }
        const uint32_t tid = sorted_tile_order[r];
        const uint32_t s = tile_ranges[tid * 2 + 0];
        const uint32_t e = tile_ranges[tid * 2 + 1];
        const uint32_t k = (len + kSplitKChunkSize - 1u) / kSplitKChunkSize;
        if (heavy_tiles != nullptr) {
            heavy_tiles[n_heavy] = SplitKHeavyTile{tid, s, e, k, n_chunks};
        }
        ++n_heavy;
        n_chunks += k;
    }
    counts_out[0] = n_heavy;
    counts_out[1] = n_chunks;
}

__global__ void emit_splitk_work_kernel(
    uint32_t n_heavy,
    const SplitKHeavyTile* __restrict__ heavy_tiles,
    SplitKWorkItem* __restrict__ work_items) {
    const uint32_t h = blockIdx.x * blockDim.x + threadIdx.x;
    if (h >= n_heavy) {
        return;
    }
    const SplitKHeavyTile ht = heavy_tiles[h];
    for (uint32_t c = 0; c < ht.num_chunks; ++c) {
        work_items[ht.chunk_base + c] = SplitKWorkItem{
            ht.tile_id, ht.range_start, ht.range_end, c, ht.num_chunks, ht.chunk_base
        };
    }
}

__global__ void write_saved_meta_kernel(
    SavedMeta* meta,
    const PrecompSplat* precomp_splats,
    const int32_t* vis_gids,
    const uint32_t* tile_order,
    const float* bg_rgb,
    uint32_t num_tiles,
    uint32_t visible_count,
    bool bg_is_image,
    float bg_r,
    float bg_g,
    float bg_b,
    bool mip_filter) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        meta->precomp_splats = precomp_splats;
        meta->vis_gids = vis_gids;
        meta->tile_order = tile_order;
        meta->bg_rgb = bg_rgb;
        meta->bg_is_image = bg_is_image ? 1u : 0u;
        meta->bg_solid[0] = bg_r;
        meta->bg_solid[1] = bg_g;
        meta->bg_solid[2] = bg_b;
        meta->mip_filter = mip_filter ? 1u : 0u;
        meta->num_tiles = num_tiles;
        meta->visible_count = visible_count;
    }
}

__global__ void fill_empty_forward_kernel(
    int width,
    int height,
    RasterForwardOut out,
    float* __restrict__ final_T,
    int32_t* __restrict__ last_contrib,
    int32_t* __restrict__ median_contrib) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) {
        return;
    }
    const int pix = y * width + x;
    const int plane = width * height;

    if (out.rgb != nullptr) {
        const float r = out.bg_is_image && out.bg_rgb ? out.bg_rgb[0 * plane + pix] : out.bg_solid[0];
        const float g = out.bg_is_image && out.bg_rgb ? out.bg_rgb[1 * plane + pix] : out.bg_solid[1];
        const float b = out.bg_is_image && out.bg_rgb ? out.bg_rgb[2 * plane + pix] : out.bg_solid[2];
        out.rgb[0 * plane + pix] = r;
        out.rgb[1 * plane + pix] = g;
        out.rgb[2 * plane + pix] = b;
    }
    if (out.alpha != nullptr) out.alpha[pix] = 0.0f;
    if (out.expected_depth != nullptr) out.expected_depth[pix] = 0.0f;
    if (out.median_depth != nullptr) out.median_depth[pix] = 0.0f;
    if (out.depth_m2 != nullptr) out.depth_m2[pix] = 0.0f;
    if (out.normal_cam != nullptr) {
        out.normal_cam[0 * plane + pix] = 0.0f;
        out.normal_cam[1 * plane + pix] = 0.0f;
        out.normal_cam[2 * plane + pix] = 0.0f;
    }
    if (final_T != nullptr) final_T[pix] = 1.0f;
    if (last_contrib != nullptr) last_contrib[pix] = -1;
    if (median_contrib != nullptr) median_contrib[pix] = -1;
}

// Compact shared-memory forward splat (64B/76B/88B vs 112B global).
// Omits unused q_mip/nc_cam and reuses surv_sid[j]/surv_off[j] already in SMEM.
// On global-shutter frames, mean_w holds precomputed o_g = M * (cam_o_w - mean_w).
struct alignas(4) SharedFwdSplatBase {
    float mean_w[3];
    float opac;
    float M[9];
    float rgb[3];
};

template <bool HasNormal, bool MipFilter>
struct alignas(4) SharedFwdSplat : SharedFwdSplatBase {};

template <>
struct alignas(4) SharedFwdSplat<true, false> : SharedFwdSplatBase {
    float nc_cam[3];
};

template <>
struct alignas(4) SharedFwdSplat<false, true> : SharedFwdSplatBase {
    float q_mip[3];
};

template <>
struct alignas(4) SharedFwdSplat<true, true> : SharedFwdSplatBase {
    float q_mip[3];
    float nc_cam[3];
};

static_assert(sizeof(SharedFwdSplat<false, false>) == 64, "SharedFwdSplat<0,0> must be 64B");
static_assert(sizeof(SharedFwdSplat<true, false>) == 76, "SharedFwdSplat<1,0> must be 76B");
static_assert(sizeof(SharedFwdSplat<false, true>) == 76, "SharedFwdSplat<0,1> must be 76B");
static_assert(sizeof(SharedFwdSplat<true, true>) == 88, "SharedFwdSplat<1,1> must be 88B");

template <bool HasNormal, bool MipFilter, bool HasSplitK>
__global__ void raster_forward_kernel(
    const CameraViewPod cam,
    int visible_count,
    int num_tiles_x,
    const uint32_t* __restrict__ tile_order,
    const uint32_t* __restrict__ tile_ranges,
    const int32_t* __restrict__ sorted_ids,
    const int32_t* __restrict__ vis_gids,
    const PrecompSplat* __restrict__ precomp_splats,
    const RasterForwardOut out,
    float* __restrict__ final_T_out,
    int32_t* __restrict__ last_contrib_out,
    int32_t* __restrict__ median_contrib_out) {
    // Grid launched as dim3(num_tiles * 4): sorted descending by tile splat count
    const uint32_t micro_linear = blockIdx.x;
    const uint32_t tile_rank = micro_linear >> 2;
    const uint32_t q = micro_linear & 3u;
    const uint32_t tile_id = tile_order[tile_rank];
    const uint32_t tx = tile_id % uint32_t(num_tiles_x);
    const uint32_t ty = tile_id / uint32_t(num_tiles_x);
    const int mx = int(tx * 2u + (q & 1u));
    const int my = int(ty * 2u + (q >> 1));

    const uint32_t range_start = tile_ranges[tile_id * 2 + 0];
    const uint32_t range_end = tile_ranges[tile_id * 2 + 1];
    if constexpr (HasSplitK) {
        if ((range_end - range_start) > kSplitKThreshold) {
            return;
        }
    }

    const int lx = threadIdx.x;
    const int ly = threadIdx.y;
    const int tid = ly * kMicroTile + lx;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int x = mx * kMicroTile + lx;
    const int y = my * kMicroTile + ly;
    const bool inside = (x < cam.width && y < cam.height);
    const int pix = y * cam.width + x;
    const int plane = cam.width * cam.height;

    const uint32_t quad_bit = 1u << q;
    const bool pack_mask = (visible_count < (1 << 28));

    const f3 t0_cam = make_f3(cam.t_w2c[0], cam.t_w2c[1], cam.t_w2c[2]);
    const f3 cam_o_w = mul_mat3_t(cam.R_w2c, -t0_cam);
    f3 o_w = cam_o_w;
    f3 d_w = {0.0f, 0.0f, 1.0f};
    if (inside) {
        if (!cam.has_rolling_shutter) {
            d_w = mul_mat3_t(cam.R_w2c, unproject_pixel_dir(cam, x, y));
        } else {
            generate_pixel_ray(cam, x, y, o_w, d_w);
        }
    }

    __shared__ SharedFwdSplat<HasNormal, MipFilter> smem[kFwdBatchSize];
    __shared__ int32_t surv_sid[kFwdBatchSize];
    __shared__ int32_t surv_off[kFwdBatchSize];
    __shared__ uint32_t s_w_cnt[2];

    float T = 1.0f;
    bool done = !inside;
    float accum_r = 0.0f, accum_g = 0.0f, accum_b = 0.0f;
    float accum_alpha = 0.0f;
    float accum_depth = 0.0f;
    float accum_depth_m2 = 0.0f;
    float median_depth = 0.0f;
    float accum_nx = 0.0f, accum_ny = 0.0f, accum_nz = 0.0f;
    int32_t last_contrib = -1;
    int32_t median_contrib = -1;

    const bool need_accum = (out.blend_peak_accum != nullptr) || (out.rendered_count_accum != nullptr);

    uint32_t gi = range_start;
    while (gi < range_end) {
        if (__syncthreads_or(!done) == 0) {
            break;
        }

        const uint32_t chunk = min(uint32_t(kFwdBatchSize), range_end - gi);
        const uint32_t g_idx = gi + uint32_t(tid);
        uint32_t packed = 0u;
        bool match = false;
        if (uint32_t(tid) < chunk) {
            packed = uint32_t(sorted_ids[g_idx]);
            match = pack_mask ? (((packed >> 28) & quad_bit) != 0u) : true;
        }

        const unsigned int w_mask = __ballot_sync(0xFFFFFFFFu, match);
        if (lane == 0) {
            s_w_cnt[warp_id] = uint32_t(__popc(w_mask));
        }
        __syncthreads();

        if (match) {
            const uint32_t pos =
                ((warp_id == 0) ? 0u : s_w_cnt[0]) +
                uint32_t(__popc(w_mask & ((1u << lane) - 1u)));
            surv_sid[pos] = pack_mask ? int32_t(packed & 0x0FFFFFFFu) : int32_t(packed);
            surv_off[pos] = int32_t(g_idx - range_start);
        }
        const uint32_t surv_count = s_w_cnt[0] + s_w_cnt[1];
        gi += chunk;
        __syncthreads();

        if (surv_count == 0u) {
            continue;
        }

        if (uint32_t(tid) < surv_count) {
            const int32_t vid = surv_sid[tid];
            const PrecompSplat ps = precomp_splats[vid];
            auto& dst = smem[tid];
            if (!cam.has_rolling_shutter) {
                const f3 delta_o = {
                    cam_o_w.x - ps.mean_w[0],
                    cam_o_w.y - ps.mean_w[1],
                    cam_o_w.z - ps.mean_w[2]
                };
                dst.mean_w[0] = ps.M[0] * delta_o.x + ps.M[1] * delta_o.y + ps.M[2] * delta_o.z;
                dst.mean_w[1] = ps.M[3] * delta_o.x + ps.M[4] * delta_o.y + ps.M[5] * delta_o.z;
                dst.mean_w[2] = ps.M[6] * delta_o.x + ps.M[7] * delta_o.y + ps.M[8] * delta_o.z;
            } else {
                dst.mean_w[0] = ps.mean_w[0];
                dst.mean_w[1] = ps.mean_w[1];
                dst.mean_w[2] = ps.mean_w[2];
            }
            dst.opac = ps.opac;
            #pragma unroll
            for (int m = 0; m < 9; ++m) {
                dst.M[m] = ps.M[m];
            }
            dst.rgb[0] = ps.rgb[0];
            dst.rgb[1] = ps.rgb[1];
            dst.rgb[2] = ps.rgb[2];
            if constexpr (MipFilter) {
                dst.q_mip[0] = ps.q_mip[0];
                dst.q_mip[1] = ps.q_mip[1];
                dst.q_mip[2] = ps.q_mip[2];
            }
            if constexpr (HasNormal) {
                dst.nc_cam[0] = ps.nc_cam[0];
                dst.nc_cam[1] = ps.nc_cam[1];
                dst.nc_cam[2] = ps.nc_cam[2];
            }
        }
        __syncthreads();

        for (uint32_t j = 0; j < surv_count; ++j) {
            if (__ballot_sync(0xFFFFFFFFu, !done) == 0u) {
                break;
            }

            const auto& s = smem[j];
            bool hit = false;
            float w_hit = 0.0f;

            if (!done) {
                f3 o_g;
                if (!cam.has_rolling_shutter) {
                    o_g = {s.mean_w[0], s.mean_w[1], s.mean_w[2]};
                } else {
                    const f3 delta_o = {
                        o_w.x - s.mean_w[0],
                        o_w.y - s.mean_w[1],
                        o_w.z - s.mean_w[2]
                    };
                    o_g = {
                        s.M[0] * delta_o.x + s.M[1] * delta_o.y + s.M[2] * delta_o.z,
                        s.M[3] * delta_o.x + s.M[4] * delta_o.y + s.M[5] * delta_o.z,
                        s.M[6] * delta_o.x + s.M[7] * delta_o.y + s.M[8] * delta_o.z
                    };
                }
                const f3 d_g = {
                    s.M[0] * d_w.x + s.M[1] * d_w.y + s.M[2] * d_w.z,
                    s.M[3] * d_w.x + s.M[4] * d_w.y + s.M[5] * d_w.z,
                    s.M[6] * d_w.x + s.M[7] * d_w.y + s.M[8] * d_w.z
                };

                const float a_raw = dot3(d_g, d_g);
                const float a = fmaxf(a_raw, kMinRaySq);
                const float b = dot3(o_g, d_g);
                const float tau = -b / a;
                if (tau > cam.near_plane) {
                    const f3 x_g = o_g + tau * d_g;
                    const float rho2 = dot3(x_g, x_g);
                    if (rho2 <= 11.10f) {
                        const float gauss_w = expf(-0.5f * rho2);

                        float c_mip = 1.0f;
                        if constexpr (MipFilter) {
                            const float N_mip = s.q_mip[0] * (d_g.x * d_g.x) +
                                                s.q_mip[1] * (d_g.y * d_g.y) +
                                                s.q_mip[2] * (d_g.z * d_g.z);
                            c_mip = sqrtf(fmaxf(N_mip, 1e-30f) / fmaxf(a_raw, 1e-30f));
                        }

                        const float alpha = fminf(kMaxAlpha, s.opac * c_mip * gauss_w);
                        if (alpha >= kMinAlpha) {
                            const float w = T * alpha;
                            const float T_next = T * (1.0f - alpha);
                            hit = true;
                            w_hit = w;

                            accum_r += w * s.rgb[0];
                            accum_g += w * s.rgb[1];
                            accum_b += w * s.rgb[2];
                            accum_alpha += w;
                            accum_depth += w * tau;
                            accum_depth_m2 += w * tau * tau;

                            if constexpr (HasNormal) {
                                accum_nx += w * s.nc_cam[0];
                                accum_ny += w * s.nc_cam[1];
                                accum_nz += w * s.nc_cam[2];
                            }

                            const int32_t orig_off = surv_off[j];
                            if (T > 0.5f && T_next <= 0.5f) {
                                median_depth = tau;
                                median_contrib = orig_off;
                            }

                            last_contrib = orig_off;
                            T = T_next;
                            if (T < kStopTransmittance) {
                                done = true;
                            }
                        }
                    }
                }
            }

            if (need_accum) {
                const unsigned int hit_mask = __ballot_sync(0xFFFFFFFFu, hit);
                if (hit_mask != 0u) {
                    const int32_t g_splat = vis_gids[surv_sid[j]];
                    if (out.rendered_count_accum != nullptr && lane == 0) {
                        atomicAdd(&out.rendered_count_accum[g_splat], uint32_t(__popc(hit_mask)));
                    }
                    if (out.blend_peak_accum != nullptr) {
                        float w_max = hit ? w_hit : 0.0f;
                        for (int off = 16; off > 0; off >>= 1) {
                            w_max = fmaxf(w_max, __shfl_down_sync(0xFFFFFFFFu, w_max, off));
                        }
                        if (lane == 0 && w_max > 0.0f) {
                            atomicMaxFloat(&out.blend_peak_accum[g_splat], w_max);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    if (!inside) {
        return;
    }

    if (out.rgb != nullptr) {
        const float bg_r = (out.bg_is_image && out.bg_rgb) ? out.bg_rgb[0 * plane + pix] : out.bg_solid[0];
        const float bg_g = (out.bg_is_image && out.bg_rgb) ? out.bg_rgb[1 * plane + pix] : out.bg_solid[1];
        const float bg_b = (out.bg_is_image && out.bg_rgb) ? out.bg_rgb[2 * plane + pix] : out.bg_solid[2];
        out.rgb[0 * plane + pix] = accum_r + T * bg_r;
        out.rgb[1 * plane + pix] = accum_g + T * bg_g;
        out.rgb[2 * plane + pix] = accum_b + T * bg_b;
    }
    if (out.alpha != nullptr) out.alpha[pix] = accum_alpha;
    if (out.expected_depth != nullptr) out.expected_depth[pix] = accum_depth;
    if (out.median_depth != nullptr) out.median_depth[pix] = median_depth;
    if (out.depth_m2 != nullptr) out.depth_m2[pix] = accum_depth_m2;
    if (out.normal_cam != nullptr) {
        out.normal_cam[0 * plane + pix] = accum_nx;
        out.normal_cam[1 * plane + pix] = accum_ny;
        out.normal_cam[2 * plane + pix] = accum_nz;
    }

    if (final_T_out != nullptr) final_T_out[pix] = T;
    if (last_contrib_out != nullptr) last_contrib_out[pix] = last_contrib;
    if (median_contrib_out != nullptr) median_contrib_out[pix] = median_contrib;
}

struct alignas(4) SharedSplatRgbFastBase {
    float o_g[3];
    float opac;
    float M[9];
    float rgb[3];
};

template <bool kMipFilter>
struct alignas(4) SharedSplatRgbFast : SharedSplatRgbFastBase {};

template <>
struct alignas(4) SharedSplatRgbFast<true> : SharedSplatRgbFastBase {
    float q_mip[3];
};

template <bool kMipFilter, bool HasSplitK>
__global__ void raster_forward_rgb_fast_kernel(
    const CameraViewPod cam,
    int visible_count,
    int num_tiles_x,
    const uint32_t* __restrict__ tile_order,
    const uint32_t* __restrict__ tile_ranges,
    const int32_t* __restrict__ sorted_ids,
    const PrecompSplat* __restrict__ precomp_splats,
    const RasterForwardOut out) {
    const uint32_t micro_linear = blockIdx.x;
    const uint32_t tile_rank = micro_linear >> 2;
    const uint32_t q = micro_linear & 3u;
    const uint32_t tile_id = tile_order[tile_rank];
    const uint32_t tx = tile_id % uint32_t(num_tiles_x);
    const uint32_t ty = tile_id / uint32_t(num_tiles_x);
    const int mx = int(tx * 2u + (q & 1u));
    const int my = int(ty * 2u + (q >> 1));

    const uint32_t range_start = tile_ranges[tile_id * 2 + 0];
    const uint32_t range_end = tile_ranges[tile_id * 2 + 1];
    if constexpr (HasSplitK) {
        if ((range_end - range_start) > kSplitKThreshold) {
            return;
        }
    }

    const int lx = threadIdx.x;
    const int ly = threadIdx.y;
    const int tid = ly * kMicroTile + lx;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int x = mx * kMicroTile + lx;
    const int y = my * kMicroTile + ly;
    const bool inside = (x < cam.width && y < cam.height);
    const int pix = y * cam.width + x;
    const int plane = cam.width * cam.height;

    const uint32_t quad_bit = 1u << q;
    const bool pack_mask = (visible_count < (1 << 28));

    const f3 t0 = make_f3(cam.t_w2c[0], cam.t_w2c[1], cam.t_w2c[2]);
    const f3 o_w = mul_mat3_t(cam.R_w2c, -t0);
    f3 d_w = {0.0f, 0.0f, 1.0f};
    if (inside) {
        const f3 d_cam = unproject_pixel_dir(cam, x, y);
        d_w = mul_mat3_t(cam.R_w2c, d_cam);
    }

    __shared__ SharedSplatRgbFast<kMipFilter> smem[kFwdBatchSize];
    __shared__ int32_t surv_sid[kFwdBatchSize];
    __shared__ uint32_t s_w_cnt[2];

    float T = 1.0f;
    bool done = !inside;
    float accum_r = 0.0f, accum_g = 0.0f, accum_b = 0.0f;

    uint32_t gi = range_start;
    while (gi < range_end) {
        if (__syncthreads_or(!done) == 0) {
            break;
        }

        const uint32_t chunk = min(uint32_t(kFwdBatchSize), range_end - gi);
        const uint32_t g_idx = gi + uint32_t(tid);
        uint32_t packed = 0u;
        bool match = false;
        if (uint32_t(tid) < chunk) {
            packed = uint32_t(sorted_ids[g_idx]);
            match = pack_mask ? (((packed >> 28) & quad_bit) != 0u) : true;
        }

        const unsigned int w_mask = __ballot_sync(0xFFFFFFFFu, match);
        if (lane == 0) {
            s_w_cnt[warp_id] = uint32_t(__popc(w_mask));
        }
        __syncthreads();

        if (match) {
            const uint32_t pos =
                ((warp_id == 0) ? 0u : s_w_cnt[0]) +
                uint32_t(__popc(w_mask & ((1u << lane) - 1u)));
            surv_sid[pos] = pack_mask ? int32_t(packed & 0x0FFFFFFFu) : int32_t(packed);
        }
        const uint32_t surv_count = s_w_cnt[0] + s_w_cnt[1];
        gi += chunk;
        __syncthreads();

        if (surv_count == 0u) {
            continue;
        }

        if (uint32_t(tid) < surv_count) {
            const int32_t vid = surv_sid[tid];
            const PrecompSplat ps = precomp_splats[vid];
            SharedSplatRgbFast<kMipFilter>& dst = smem[tid];
            const f3 delta_o = {
                o_w.x - ps.mean_w[0],
                o_w.y - ps.mean_w[1],
                o_w.z - ps.mean_w[2]
            };
            dst.o_g[0] = ps.M[0] * delta_o.x + ps.M[1] * delta_o.y + ps.M[2] * delta_o.z;
            dst.o_g[1] = ps.M[3] * delta_o.x + ps.M[4] * delta_o.y + ps.M[5] * delta_o.z;
            dst.o_g[2] = ps.M[6] * delta_o.x + ps.M[7] * delta_o.y + ps.M[8] * delta_o.z;
            dst.opac = ps.opac;
            #pragma unroll
            for (int m = 0; m < 9; ++m) {
                dst.M[m] = ps.M[m];
            }
            dst.rgb[0] = ps.rgb[0];
            dst.rgb[1] = ps.rgb[1];
            dst.rgb[2] = ps.rgb[2];
            if constexpr (kMipFilter) {
                dst.q_mip[0] = ps.q_mip[0];
                dst.q_mip[1] = ps.q_mip[1];
                dst.q_mip[2] = ps.q_mip[2];
            }
        }
        __syncthreads();

        for (uint32_t j = 0; j < surv_count; ++j) {
            if (__ballot_sync(0xFFFFFFFFu, !done) == 0u) {
                break;
            }

            if (!done) {
                const SharedSplatRgbFast<kMipFilter>& s = smem[j];
                const f3 d_g = {
                    s.M[0] * d_w.x + s.M[1] * d_w.y + s.M[2] * d_w.z,
                    s.M[3] * d_w.x + s.M[4] * d_w.y + s.M[5] * d_w.z,
                    s.M[6] * d_w.x + s.M[7] * d_w.y + s.M[8] * d_w.z
                };
                const float a_raw = dot3(d_g, d_g);
                const float a = fmaxf(a_raw, kMinRaySq);
                const float b = s.o_g[0] * d_g.x + s.o_g[1] * d_g.y + s.o_g[2] * d_g.z;
                const float tau = -b / a;
                if (tau > cam.near_plane) {
                    const float xg = s.o_g[0] + tau * d_g.x;
                    const float yg = s.o_g[1] + tau * d_g.y;
                    const float zg = s.o_g[2] + tau * d_g.z;
                    const float rho2 = xg * xg + yg * yg + zg * zg;
                    if (rho2 <= 11.10f) {
                        const float gauss_w = expf(-0.5f * rho2);

                        float c_mip = 1.0f;
                        if constexpr (kMipFilter) {
                            const float N_mip = s.q_mip[0] * (d_g.x * d_g.x) +
                                                s.q_mip[1] * (d_g.y * d_g.y) +
                                                s.q_mip[2] * (d_g.z * d_g.z);
                            c_mip = sqrtf(fmaxf(N_mip, 1e-30f) / fmaxf(a_raw, 1e-30f));
                        }

                        const float alpha = fminf(kMaxAlpha, s.opac * c_mip * gauss_w);
                        if (alpha >= kMinAlpha) {
                            const float w = T * alpha;
                            accum_r += w * s.rgb[0];
                            accum_g += w * s.rgb[1];
                            accum_b += w * s.rgb[2];
                            T *= (1.0f - alpha);
                            if (T < kStopTransmittance) {
                                done = true;
                            }
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    if (!inside) {
        return;
    }

    const float bg_r = (out.bg_is_image && out.bg_rgb) ? out.bg_rgb[0 * plane + pix] : out.bg_solid[0];
    const float bg_g = (out.bg_is_image && out.bg_rgb) ? out.bg_rgb[1 * plane + pix] : out.bg_solid[1];
    const float bg_b = (out.bg_is_image && out.bg_rgb) ? out.bg_rgb[2 * plane + pix] : out.bg_solid[2];
    out.rgb[0 * plane + pix] = accum_r + T * bg_r;
    out.rgb[1 * plane + pix] = accum_g + T * bg_g;
    out.rgb[2 * plane + pix] = accum_b + T * bg_b;
}

// Heavy-tile Split-K chunk pass: 11 floats/pixel/micro-tile chunk:
// [rgb(3), T(1), alpha(1), depth(1), depth_m2(1), normal(3), last_contrib_f/int]
template <bool HasNormal, bool MipFilter>
__global__ void raster_forward_splitk_chunk_kernel(
    const CameraViewPod cam,
    int visible_count,
    int num_tiles_x,
    const SplitKWorkItem* __restrict__ work_items,
    const int32_t* __restrict__ sorted_ids,
    const int32_t* __restrict__ vis_gids,
    const PrecompSplat* __restrict__ precomp_splats,
    uint32_t* __restrict__ rendered_count_accum,
    float* __restrict__ seg_data,          // [total_chunks * 4 * 64 * 10]
    int32_t* __restrict__ seg_last_contrib // [total_chunks * 4 * 64]
) {
    const uint32_t micro_work = blockIdx.x;
    const uint32_t work_idx = micro_work >> 2;
    const uint32_t q = micro_work & 3u;
    const SplitKWorkItem item = work_items[work_idx];

    const uint32_t tx = item.tile_id % uint32_t(num_tiles_x);
    const uint32_t ty = item.tile_id / uint32_t(num_tiles_x);
    const int mx = int(tx * 2u + (q & 1u));
    const int my = int(ty * 2u + (q >> 1));

    const int lx = threadIdx.x;
    const int ly = threadIdx.y;
    const int tid = ly * kMicroTile + lx;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int x = mx * kMicroTile + lx;
    const int y = my * kMicroTile + ly;
    const bool inside = (x < cam.width && y < cam.height);

    const uint32_t quad_bit = 1u << q;
    const bool pack_mask = (visible_count < (1 << 28));

    const uint32_t c_start = item.range_start + item.chunk_idx * kSplitKChunkSize;
    const uint32_t c_end = min(item.range_end, c_start + kSplitKChunkSize);

    const f3 t0_cam = make_f3(cam.t_w2c[0], cam.t_w2c[1], cam.t_w2c[2]);
    const f3 cam_o_w = mul_mat3_t(cam.R_w2c, -t0_cam);
    f3 o_w = cam_o_w;
    f3 d_w = {0.0f, 0.0f, 1.0f};
    if (inside) {
        if (!cam.has_rolling_shutter) {
            d_w = mul_mat3_t(cam.R_w2c, unproject_pixel_dir(cam, x, y));
        } else {
            generate_pixel_ray(cam, x, y, o_w, d_w);
        }
    }

    __shared__ SharedFwdSplat<HasNormal, MipFilter> smem[kFwdBatchSize];
    __shared__ int32_t surv_sid[kFwdBatchSize];
    __shared__ int32_t surv_off[kFwdBatchSize];
    __shared__ uint32_t s_w_cnt[2];

    float T = 1.0f;
    bool done = !inside;
    float accum_r = 0.0f, accum_g = 0.0f, accum_b = 0.0f;
    float accum_alpha = 0.0f;
    float accum_depth = 0.0f;
    float accum_depth_m2 = 0.0f;
    float accum_nx = 0.0f, accum_ny = 0.0f, accum_nz = 0.0f;
    int32_t last_c = -1;

    uint32_t gi = c_start;
    while (gi < c_end) {
        if (__syncthreads_or(!done) == 0) {
            break;
        }
        const uint32_t chunk = min(uint32_t(kFwdBatchSize), c_end - gi);
        const uint32_t g_idx = gi + uint32_t(tid);
        uint32_t packed = 0u;
        bool match = false;
        if (uint32_t(tid) < chunk) {
            packed = uint32_t(sorted_ids[g_idx]);
            match = pack_mask ? (((packed >> 28) & quad_bit) != 0u) : true;
        }
        const unsigned int w_mask = __ballot_sync(0xFFFFFFFFu, match);
        if (lane == 0) {
            s_w_cnt[warp_id] = uint32_t(__popc(w_mask));
        }
        __syncthreads();
        if (match) {
            const uint32_t pos =
                ((warp_id == 0) ? 0u : s_w_cnt[0]) +
                uint32_t(__popc(w_mask & ((1u << lane) - 1u)));
            surv_sid[pos] = pack_mask ? int32_t(packed & 0x0FFFFFFFu) : int32_t(packed);
            surv_off[pos] = int32_t(g_idx - item.range_start);
        }
        const uint32_t surv_count = s_w_cnt[0] + s_w_cnt[1];
        gi += chunk;
        __syncthreads();

        if (surv_count == 0u) {
            continue;
        }

        if (uint32_t(tid) < surv_count) {
            const int32_t vid = surv_sid[tid];
            const PrecompSplat ps = precomp_splats[vid];
            auto& dst = smem[tid];
            if (!cam.has_rolling_shutter) {
                const f3 delta_o = {
                    cam_o_w.x - ps.mean_w[0],
                    cam_o_w.y - ps.mean_w[1],
                    cam_o_w.z - ps.mean_w[2]
                };
                dst.mean_w[0] = ps.M[0] * delta_o.x + ps.M[1] * delta_o.y + ps.M[2] * delta_o.z;
                dst.mean_w[1] = ps.M[3] * delta_o.x + ps.M[4] * delta_o.y + ps.M[5] * delta_o.z;
                dst.mean_w[2] = ps.M[6] * delta_o.x + ps.M[7] * delta_o.y + ps.M[8] * delta_o.z;
            } else {
                dst.mean_w[0] = ps.mean_w[0];
                dst.mean_w[1] = ps.mean_w[1];
                dst.mean_w[2] = ps.mean_w[2];
            }
            dst.opac = ps.opac;
            #pragma unroll
            for (int m = 0; m < 9; ++m) dst.M[m] = ps.M[m];
            dst.rgb[0] = ps.rgb[0];
            dst.rgb[1] = ps.rgb[1];
            dst.rgb[2] = ps.rgb[2];
            if constexpr (MipFilter) {
                dst.q_mip[0] = ps.q_mip[0];
                dst.q_mip[1] = ps.q_mip[1];
                dst.q_mip[2] = ps.q_mip[2];
            }
            if constexpr (HasNormal) {
                dst.nc_cam[0] = ps.nc_cam[0];
                dst.nc_cam[1] = ps.nc_cam[1];
                dst.nc_cam[2] = ps.nc_cam[2];
            }
        }
        __syncthreads();

        for (uint32_t j = 0; j < surv_count; ++j) {
            if (__ballot_sync(0xFFFFFFFFu, !done) == 0u) {
                break;
            }
            const auto& s = smem[j];
            bool hit = false;
            if (!done) {
                f3 o_g;
                if (!cam.has_rolling_shutter) {
                    o_g = {s.mean_w[0], s.mean_w[1], s.mean_w[2]};
                } else {
                    const f3 delta_o = {
                        o_w.x - s.mean_w[0],
                        o_w.y - s.mean_w[1],
                        o_w.z - s.mean_w[2]
                    };
                    o_g = {
                        s.M[0] * delta_o.x + s.M[1] * delta_o.y + s.M[2] * delta_o.z,
                        s.M[3] * delta_o.x + s.M[4] * delta_o.y + s.M[5] * delta_o.z,
                        s.M[6] * delta_o.x + s.M[7] * delta_o.y + s.M[8] * delta_o.z
                    };
                }
                const f3 d_g = {
                    s.M[0] * d_w.x + s.M[1] * d_w.y + s.M[2] * d_w.z,
                    s.M[3] * d_w.x + s.M[4] * d_w.y + s.M[5] * d_w.z,
                    s.M[6] * d_w.x + s.M[7] * d_w.y + s.M[8] * d_w.z
                };
                const float a_raw = dot3(d_g, d_g);
                const float a = fmaxf(a_raw, kMinRaySq);
                const float b = dot3(o_g, d_g);
                const float tau = -b / a;
                if (tau > cam.near_plane) {
                    const f3 x_g = o_g + tau * d_g;
                    const float rho2 = dot3(x_g, x_g);
                    if (rho2 <= 11.10f) {
                        const float gauss_w = expf(-0.5f * rho2);
                        float c_mip = 1.0f;
                        if constexpr (MipFilter) {
                            const float N_mip = s.q_mip[0] * (d_g.x * d_g.x) +
                                                s.q_mip[1] * (d_g.y * d_g.y) +
                                                s.q_mip[2] * (d_g.z * d_g.z);
                            c_mip = sqrtf(fmaxf(N_mip, 1e-30f) / fmaxf(a_raw, 1e-30f));
                        }
                        const float alpha = fminf(kMaxAlpha, s.opac * c_mip * gauss_w);
                        if (alpha >= kMinAlpha) {
                            const float w = T * alpha;
                            hit = true;
                            accum_r += w * s.rgb[0];
                            accum_g += w * s.rgb[1];
                            accum_b += w * s.rgb[2];
                            accum_alpha += w;
                            accum_depth += w * tau;
                            accum_depth_m2 += w * tau * tau;
                            if constexpr (HasNormal) {
                                accum_nx += w * s.nc_cam[0];
                                accum_ny += w * s.nc_cam[1];
                                accum_nz += w * s.nc_cam[2];
                            }
                            last_c = surv_off[j];
                            T *= (1.0f - alpha);
                            if (T < kStopTransmittance) {
                                done = true;
                            }
                        }
                    }
                }
            }
            if (rendered_count_accum != nullptr) {
                const unsigned int hm = __ballot_sync(0xFFFFFFFFu, hit);
                if (hm != 0u && lane == 0) {
                    atomicAdd(&rendered_count_accum[vis_gids[surv_sid[j]]], uint32_t(__popc(hm)));
                }
            }
        }
        __syncthreads();
    }

    const size_t base = (size_t(micro_work) * 64u + size_t(tid)) * 10u;
    seg_data[base + 0] = accum_r;
    seg_data[base + 1] = accum_g;
    seg_data[base + 2] = accum_b;
    seg_data[base + 3] = T;
    seg_data[base + 4] = accum_alpha;
    seg_data[base + 5] = accum_depth;
    seg_data[base + 6] = accum_depth_m2;
    seg_data[base + 7] = accum_nx;
    seg_data[base + 8] = accum_ny;
    seg_data[base + 9] = accum_nz;
    seg_last_contrib[size_t(micro_work) * 64u + size_t(tid)] = last_c;
}

template <bool HasNormal, bool MipFilter>
__global__ void raster_forward_splitk_reduce_kernel(
    const CameraViewPod cam,
    int visible_count,
    int num_tiles_x,
    const SplitKHeavyTile* __restrict__ heavy_tiles,
    const int32_t* __restrict__ sorted_ids,
    const int32_t* __restrict__ vis_gids,
    const PrecompSplat* __restrict__ precomp_splats,
    const float* __restrict__ seg_data,
    const int32_t* __restrict__ seg_last_contrib,
    const RasterForwardOut out,
    float* __restrict__ final_T_out,
    int32_t* __restrict__ last_contrib_out,
    int32_t* __restrict__ median_contrib_out) {
    const uint32_t micro_heavy = blockIdx.x;
    const uint32_t h = micro_heavy >> 2;
    const uint32_t q = micro_heavy & 3u;
    const SplitKHeavyTile ht = heavy_tiles[h];

    const uint32_t tx = ht.tile_id % uint32_t(num_tiles_x);
    const uint32_t ty = ht.tile_id / uint32_t(num_tiles_x);
    const int mx = int(tx * 2u + (q & 1u));
    const int my = int(ty * 2u + (q >> 1));

    const int lx = threadIdx.x;
    const int ly = threadIdx.y;
    const int tid = ly * kMicroTile + lx;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int x = mx * kMicroTile + lx;
    const int y = my * kMicroTile + ly;
    const bool inside = (x < cam.width && y < cam.height);
    const int pix = y * cam.width + x;
    const int plane = cam.width * cam.height;

    float T = 1.0f;
    float accum_r = 0.0f, accum_g = 0.0f, accum_b = 0.0f;
    float accum_alpha = 0.0f;
    float accum_depth = 0.0f;
    float accum_depth_m2 = 0.0f;
    float accum_nx = 0.0f, accum_ny = 0.0f, accum_nz = 0.0f;
    int32_t last_c = -1;
    int32_t median_chunk = -1;
    float T_before_med = 1.0f;
    int32_t stop_chunk = -1;
    float T_before_stop = 1.0f;

    if (inside) {
        for (uint32_t c = 0; c < ht.num_chunks; ++c) {
            if (T < kStopTransmittance) {
                break;
            }
            const size_t mw = size_t(ht.chunk_base + c) * 4u + size_t(q);
            const size_t base = (mw * 64u + size_t(tid)) * 10u;
            const float seg_T = seg_data[base + 3];
            const float T_after = T * seg_T;
            if (median_chunk < 0 && T > 0.5f && T_after <= 0.5f) {
                median_chunk = int32_t(c);
                T_before_med = T;
            }
            // Chunks with c > 0 start from local T=1.0 and do not stop at global
            // kStopTransmittance; defer exact accumulation of the single crossing
            // boundary chunk to the replay loop below so final_T/last_c/accum match
            // single-pass forward exactly.
            if (c > 0u && T_after < kStopTransmittance) {
                stop_chunk = int32_t(c);
                T_before_stop = T;
                break;
            }
            const int32_t seg_lc = seg_last_contrib[mw * 64u + size_t(tid)];
            if (seg_lc >= 0) {
                last_c = max(last_c, seg_lc);
            }
            accum_r += T * seg_data[base + 0];
            accum_g += T * seg_data[base + 1];
            accum_b += T * seg_data[base + 2];
            accum_alpha += T * seg_data[base + 4];
            accum_depth += T * seg_data[base + 5];
            accum_depth_m2 += T * seg_data[base + 6];
            if constexpr (HasNormal) {
                accum_nx += T * seg_data[base + 7];
                accum_ny += T * seg_data[base + 8];
                accum_nz += T * seg_data[base + 9];
            }
            T = T_after;
        }
    }

    float median_depth = 0.0f;
    int32_t median_contrib = -1;

    // Exact boundary chunk replay:
    //  - stop_chunk: at most 1 chunk per pixel where c > 0 crosses kStopTransmittance
    //  - median_chunk: at most 1 chunk per pixel when median is requested
    //  - need_peak: front-to-back until T_peak_prefix < kStopTransmittance (O(C) prefix)
    const bool need_median = (out.median_depth != nullptr || median_contrib_out != nullptr);
    const bool need_peak = (out.blend_peak_accum != nullptr);
    const bool any_stop = (__syncthreads_or(inside && (stop_chunk >= 0)) != 0);
    if (need_median || need_peak || any_stop) {
        const f3 t0_cam = make_f3(cam.t_w2c[0], cam.t_w2c[1], cam.t_w2c[2]);
        const f3 cam_o_w = mul_mat3_t(cam.R_w2c, -t0_cam);
        f3 o_w = cam_o_w;
        f3 d_w = {0.0f, 0.0f, 1.0f};
        if (inside) {
            if (!cam.has_rolling_shutter) {
                d_w = mul_mat3_t(cam.R_w2c, unproject_pixel_dir(cam, x, y));
            } else {
                generate_pixel_ray(cam, x, y, o_w, d_w);
            }
        }
        const uint32_t quad_bit = 1u << q;
        const bool pack_mask = (visible_count < (1 << 28));
        __shared__ SharedFwdSplat<HasNormal, MipFilter> smem[kFwdBatchSize];
        __shared__ int32_t surv_sid[kFwdBatchSize];
        __shared__ int32_t surv_off[kFwdBatchSize];
        __shared__ uint32_t s_w_cnt[2];

        float T_peak_prefix = 1.0f;
        for (uint32_t c = 0u; c < ht.num_chunks; ++c) {
            const bool stop_active_c = inside && (stop_chunk == int32_t(c));
            const bool med_active_c = inside && need_median && (median_chunk == int32_t(c));
            const bool peak_active_c = inside && need_peak && (T_peak_prefix >= kStopTransmittance);
            const bool pix_wants_c = stop_active_c || med_active_c || peak_active_c;
            if (__syncthreads_or(pix_wants_c) == 0) {
                continue;
            }
            float T_run = stop_active_c
                              ? T_before_stop
                              : (peak_active_c ? T_peak_prefix : T_before_med);
            const bool started_below_half = (T_run <= 0.5f);
            bool done_r = !pix_wants_c || (T_run < kStopTransmittance);
            float med_fallback_tau = 0.0f;
            int32_t med_fallback_off = -1;

            const uint32_t c_start = ht.range_start + c * kSplitKChunkSize;
            const uint32_t c_end = min(ht.range_end, c_start + kSplitKChunkSize);
            uint32_t gi = c_start;
            while (gi < c_end) {
                if (__syncthreads_or(!done_r) == 0) {
                    break;
                }
                const uint32_t chunk = min(uint32_t(kFwdBatchSize), c_end - gi);
                const uint32_t g_idx = gi + uint32_t(tid);
                uint32_t packed = 0u;
                bool match = false;
                if (uint32_t(tid) < chunk) {
                    packed = uint32_t(sorted_ids[g_idx]);
                    match = pack_mask ? (((packed >> 28) & quad_bit) != 0u) : true;
                }
                const unsigned int w_mask = __ballot_sync(0xFFFFFFFFu, match);
                if (lane == 0) s_w_cnt[warp_id] = uint32_t(__popc(w_mask));
                __syncthreads();
                if (match) {
                    const uint32_t pos =
                        ((warp_id == 0) ? 0u : s_w_cnt[0]) +
                        uint32_t(__popc(w_mask & ((1u << lane) - 1u)));
                    surv_sid[pos] = pack_mask ? int32_t(packed & 0x0FFFFFFFu) : int32_t(packed);
                    surv_off[pos] = int32_t(g_idx - ht.range_start);
                }
                const uint32_t surv_count = s_w_cnt[0] + s_w_cnt[1];
                gi += chunk;
                __syncthreads();
                if (surv_count == 0u) continue;
                if (uint32_t(tid) < surv_count) {
                    const int32_t vid = surv_sid[tid];
                    const PrecompSplat ps = precomp_splats[vid];
                    auto& dst = smem[tid];
                    if (!cam.has_rolling_shutter) {
                        const f3 delta_o = {
                            cam_o_w.x - ps.mean_w[0],
                            cam_o_w.y - ps.mean_w[1],
                            cam_o_w.z - ps.mean_w[2]
                        };
                        dst.mean_w[0] = ps.M[0] * delta_o.x + ps.M[1] * delta_o.y + ps.M[2] * delta_o.z;
                        dst.mean_w[1] = ps.M[3] * delta_o.x + ps.M[4] * delta_o.y + ps.M[5] * delta_o.z;
                        dst.mean_w[2] = ps.M[6] * delta_o.x + ps.M[7] * delta_o.y + ps.M[8] * delta_o.z;
                    } else {
                        dst.mean_w[0] = ps.mean_w[0];
                        dst.mean_w[1] = ps.mean_w[1];
                        dst.mean_w[2] = ps.mean_w[2];
                    }
                    dst.opac = ps.opac;
                    #pragma unroll
                    for (int m = 0; m < 9; ++m) dst.M[m] = ps.M[m];
                    dst.rgb[0] = ps.rgb[0];
                    dst.rgb[1] = ps.rgb[1];
                    dst.rgb[2] = ps.rgb[2];
                    if constexpr (MipFilter) {
                        dst.q_mip[0] = ps.q_mip[0];
                        dst.q_mip[1] = ps.q_mip[1];
                        dst.q_mip[2] = ps.q_mip[2];
                    }
                    if constexpr (HasNormal) {
                        dst.nc_cam[0] = ps.nc_cam[0];
                        dst.nc_cam[1] = ps.nc_cam[1];
                        dst.nc_cam[2] = ps.nc_cam[2];
                    }
                }
                __syncthreads();

                for (uint32_t j = 0; j < surv_count; ++j) {
                    if (__ballot_sync(0xFFFFFFFFu, !done_r) == 0u) break;
                    const auto& s = smem[j];
                    bool hit = false;
                    float w_hit = 0.0f;
                    if (!done_r) {
                        f3 o_g;
                        if (!cam.has_rolling_shutter) {
                            o_g = {s.mean_w[0], s.mean_w[1], s.mean_w[2]};
                        } else {
                            const f3 delta_o = {
                                o_w.x - s.mean_w[0],
                                o_w.y - s.mean_w[1],
                                o_w.z - s.mean_w[2]
                            };
                            o_g = {
                                s.M[0] * delta_o.x + s.M[1] * delta_o.y + s.M[2] * delta_o.z,
                                s.M[3] * delta_o.x + s.M[4] * delta_o.y + s.M[5] * delta_o.z,
                                s.M[6] * delta_o.x + s.M[7] * delta_o.y + s.M[8] * delta_o.z
                            };
                        }
                        const f3 d_g = {
                            s.M[0] * d_w.x + s.M[1] * d_w.y + s.M[2] * d_w.z,
                            s.M[3] * d_w.x + s.M[4] * d_w.y + s.M[5] * d_w.z,
                            s.M[6] * d_w.x + s.M[7] * d_w.y + s.M[8] * d_w.z
                        };
                        const float a_raw = dot3(d_g, d_g);
                        const float a = fmaxf(a_raw, kMinRaySq);
                        const float tau = -dot3(o_g, d_g) / a;
                        if (tau > cam.near_plane) {
                            const f3 x_g = o_g + tau * d_g;
                            const float rho2 = dot3(x_g, x_g);
                            if (rho2 <= 11.10f) {
                                float c_mip = 1.0f;
                                if constexpr (MipFilter) {
                                    const float N_mip = s.q_mip[0] * (d_g.x * d_g.x) +
                                                        s.q_mip[1] * (d_g.y * d_g.y) +
                                                        s.q_mip[2] * (d_g.z * d_g.z);
                                    c_mip = sqrtf(fmaxf(N_mip, 1e-30f) / fmaxf(a_raw, 1e-30f));
                                }
                                const float alpha = fminf(kMaxAlpha, s.opac * c_mip * expf(-0.5f * rho2));
                                if (alpha >= kMinAlpha) {
                                    hit = true;
                                    w_hit = T_run * alpha;
                                    const int32_t orig_off = surv_off[j];
                                    if (stop_active_c) {
                                        accum_r += w_hit * s.rgb[0];
                                        accum_g += w_hit * s.rgb[1];
                                        accum_b += w_hit * s.rgb[2];
                                        accum_alpha += w_hit;
                                        accum_depth += w_hit * tau;
                                        accum_depth_m2 += w_hit * tau * tau;
                                        if constexpr (HasNormal) {
                                            accum_nx += w_hit * s.nc_cam[0];
                                            accum_ny += w_hit * s.nc_cam[1];
                                            accum_nz += w_hit * s.nc_cam[2];
                                        }
                                        last_c = orig_off;
                                    }
                                    const float T_next = T_run * (1.0f - alpha);
                                    if (med_active_c) {
                                        if (!started_below_half || med_fallback_off < 0) {
                                            med_fallback_tau = tau;
                                            med_fallback_off = orig_off;
                                        }
                                        if (T_run > 0.5f && T_next <= 0.5f) {
                                            median_depth = tau;
                                            median_contrib = orig_off;
                                            if (!peak_active_c && !stop_active_c) {
                                                done_r = true;
                                            }
                                        }
                                    }
                                    T_run = T_next;
                                    if (T_run < kStopTransmittance) done_r = true;
                                }
                            }
                        }
                    }
                    if (need_peak) {
                        const bool peak_hit = peak_active_c && hit;
                        const unsigned int hm = __ballot_sync(0xFFFFFFFFu, peak_hit);
                        if (hm != 0u) {
                            float wm = peak_hit ? w_hit : 0.0f;
                            for (int off = 16; off > 0; off >>= 1) {
                                wm = fmaxf(wm, __shfl_down_sync(0xFFFFFFFFu, wm, off));
                            }
                            if (lane == 0 && wm > 0.0f) {
                                atomicMaxFloat(&out.blend_peak_accum[vis_gids[surv_sid[j]]], wm);
                            }
                        }
                    }
                }
                __syncthreads();
            }
            if (med_active_c && median_contrib < 0 && med_fallback_off >= 0) {
                median_depth = med_fallback_tau;
                median_contrib = med_fallback_off;
            }
            if (stop_active_c) {
                T = T_run;
            }
            if (peak_active_c) {
                T_peak_prefix = T_run;
            }
        }
    }

    if (!inside) {
        return;
    }

    if (out.rgb != nullptr) {
        const float bg_r = (out.bg_is_image && out.bg_rgb) ? out.bg_rgb[0 * plane + pix] : out.bg_solid[0];
        const float bg_g = (out.bg_is_image && out.bg_rgb) ? out.bg_rgb[1 * plane + pix] : out.bg_solid[1];
        const float bg_b = (out.bg_is_image && out.bg_rgb) ? out.bg_rgb[2 * plane + pix] : out.bg_solid[2];
        out.rgb[0 * plane + pix] = accum_r + T * bg_r;
        out.rgb[1 * plane + pix] = accum_g + T * bg_g;
        out.rgb[2 * plane + pix] = accum_b + T * bg_b;
    }
    if (out.alpha != nullptr) out.alpha[pix] = accum_alpha;
    if (out.expected_depth != nullptr) out.expected_depth[pix] = accum_depth;
    if (out.median_depth != nullptr) out.median_depth[pix] = median_depth;
    if (out.depth_m2 != nullptr) out.depth_m2[pix] = accum_depth_m2;
    if (out.normal_cam != nullptr) {
        out.normal_cam[0 * plane + pix] = accum_nx;
        out.normal_cam[1 * plane + pix] = accum_ny;
        out.normal_cam[2 * plane + pix] = accum_nz;
    }

    if (final_T_out != nullptr) final_T_out[pix] = T;
    if (last_contrib_out != nullptr) last_contrib_out[pix] = last_c;
    if (median_contrib_out != nullptr) median_contrib_out[pix] = median_contrib;
}

template <bool HasNormal, bool MipFilter, bool HasSplitK>
void launch_fwd_variant(
    uint32_t num_micro_tiles,
    cudaStream_t stream,
    const CameraViewPod& cam,
    int visible_count,
    int num_tiles_x,
    const uint32_t* tile_order,
    const uint32_t* tile_ranges,
    const int32_t* sorted_ids,
    const int32_t* vis_gids,
    const PrecompSplat* precomp_splats,
    const RasterForwardOut& out,
    float* final_T_out,
    int32_t* last_contrib_out,
    int32_t* median_contrib_out) {
    static const bool configured = []() {
        cudaFuncSetAttribute(
            &raster_forward_kernel<HasNormal, MipFilter, HasSplitK>,
            cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        return true;
    }();
    (void)configured;
    dim3 block(kMicroTile, kMicroTile);
    dim3 grid(num_micro_tiles);
    raster_forward_kernel<HasNormal, MipFilter, HasSplitK><<<grid, block, 0, stream>>>(
        cam, visible_count, num_tiles_x, tile_order, tile_ranges, sorted_ids, vis_gids,
        precomp_splats, out, final_T_out, last_contrib_out, median_contrib_out);
}

template <bool kMipFilter>
void launch_fwd_rgb_fast(
    uint32_t num_micro_tiles,
    cudaStream_t stream,
    const CameraViewPod& cam,
    int visible_count,
    int num_tiles_x,
    const uint32_t* tile_order,
    const uint32_t* tile_ranges,
    const int32_t* sorted_ids,
    const PrecompSplat* precomp_splats,
    const RasterForwardOut& out) {
    static const bool configured = []() {
        cudaFuncSetAttribute(
            &raster_forward_rgb_fast_kernel<kMipFilter, false>,
            cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        return true;
    }();
    (void)configured;
    dim3 block(kMicroTile, kMicroTile);
    dim3 grid(num_micro_tiles);
    raster_forward_rgb_fast_kernel<kMipFilter, false><<<grid, block, 0, stream>>>(
        cam, visible_count, num_tiles_x, tile_order, tile_ranges, sorted_ids, precomp_splats, out);
}

template <bool HasNormal, bool MipFilter>
void launch_splitk_pair(
    uint32_t total_chunks,
    uint32_t n_heavy,
    cudaStream_t stream,
    const CameraViewPod& cam,
    int visible_count,
    int num_tiles_x,
    const SplitKHeavyTile* heavy_tiles,
    const SplitKWorkItem* work_items,
    const int32_t* sorted_ids,
    const int32_t* vis_gids,
    const PrecompSplat* precomp_splats,
    float* seg_data,
    int32_t* seg_last_contrib,
    const RasterForwardOut& out,
    float* final_T_out,
    int32_t* last_contrib_out,
    int32_t* median_contrib_out) {
    static const bool configured = []() {
        cudaFuncSetAttribute(
            &raster_forward_splitk_chunk_kernel<HasNormal, MipFilter>,
            cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(
            &raster_forward_splitk_reduce_kernel<HasNormal, MipFilter>,
            cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        return true;
    }();
    (void)configured;
    dim3 block(kMicroTile, kMicroTile);
    raster_forward_splitk_chunk_kernel<HasNormal, MipFilter><<<dim3(total_chunks * 4u), block, 0, stream>>>(
        cam, visible_count, num_tiles_x, work_items, sorted_ids, vis_gids, precomp_splats,
        out.rendered_count_accum, seg_data, seg_last_contrib);
    raster_forward_splitk_reduce_kernel<HasNormal, MipFilter><<<dim3(n_heavy * 4u), block, 0, stream>>>(
        cam, visible_count, num_tiles_x, heavy_tiles, sorted_ids, vis_gids, precomp_splats,
        seg_data, seg_last_contrib, out, final_T_out, last_contrib_out, median_contrib_out);
}

void compute_fisheye_theta_bounds(const CameraViewPod& cam, float& max_theta_out, float& sensor_max_theta_out) {
    max_theta_out = (cam.model_id == 5)
                        ? ((cam.max_theta > 0.0f) ? cam.max_theta : fisheye_max_theta(cam.dist))
                        : kPi;
    sensor_max_theta_out = max_theta_out;
    if (cam.model_id == 5) {
        const float u_lo = -cam.cx / fmaxf(cam.fx, 1e-4f);
        const float u_hi = (float(cam.width) - cam.cx) / fmaxf(cam.fx, 1e-4f);
        const float v_lo = -cam.cy / fmaxf(cam.fy, 1e-4f);
        const float v_hi = (float(cam.height) - cam.cy) / fmaxf(cam.fy, 1e-4f);
        const float u_m = fmaxf(fabsf(u_lo), fabsf(u_hi));
        const float v_m = fmaxf(fabsf(v_lo), fabsf(v_hi));
        const float td_corner = sqrtf(u_m * u_m + v_m * v_m);
        float t = fminf(td_corner, max_theta_out);
        for (int it = 0; it < 12; ++it) {
            const float f = fisheye_theta_d(t, cam.dist) - td_corner;
            const float fp = fisheye_dtheta_d(t, cam.dist);
            if (fabsf(fp) < 1e-6f) break;
            t = fminf(fmaxf(t - f / fp, 0.0f), max_theta_out);
        }
        sensor_max_theta_out = t;
    }
}

} // namespace

float compute_fisheye_max_theta(const float dist[4]) noexcept {
    return fisheye_max_theta(dist);
}

bool rasterize_forward(
    const CameraViewPod& cam_in,
    const GaussianViewPod& gaussians,
    ScratchAllocator scratch,
    const RasterForwardOut& out,
    RasterSavedState* saved_for_bwd,
    cudaStream_t stream) {
    if (cam_in.width <= 0 || cam_in.height <= 0 || cam_in.fx <= 0.0f || cam_in.fy <= 0.0f) {
        return false;
    }
    if (cam_in.model_id != 1 && cam_in.model_id != 5) {
        return false;
    }
    if (!scratch.allocate) {
        return false;
    }

    float max_theta = 0.0f;
    float sensor_max_theta = 0.0f;
    compute_fisheye_theta_bounds(cam_in, max_theta, sensor_max_theta);
    CameraViewPod cam = cam_in;
    cam.max_theta = max_theta;

    const int num_tiles_x = (cam.width + kTileSize - 1) / kTileSize;
    const int num_tiles_y = (cam.height + kTileSize - 1) / kTileSize;
    const int num_tiles = num_tiles_x * num_tiles_y;
    const bool bg_is_image = out.bg_is_image && (out.bg_rgb != nullptr);
    const float* bg_rgb_ptr = bg_is_image ? out.bg_rgb : nullptr;

    const bool is_inference = (saved_for_bwd == nullptr);
    const bool need_normal = !is_inference || (out.normal_cam != nullptr);

    if (gaussians.count <= 0) {
        float* final_T_out = nullptr;
        int32_t* last_contrib_out = nullptr;
        int32_t* median_contrib_out = nullptr;
        if (saved_for_bwd != nullptr) {
            SavedLayout layout = SavedLayout::compute(cam.width, cam.height, 0, 0);
            void* opaque = scratch.allocate(scratch.ctx, layout.total_bytes, 256);
            if (!opaque) {
                return false;
            }
            write_saved_meta_kernel<<<1, 1, 0, stream>>>(
                layout.meta(opaque), nullptr, nullptr, nullptr, bg_rgb_ptr,
                uint32_t(num_tiles), 0u, bg_is_image,
                out.bg_solid[0], out.bg_solid[1], out.bg_solid[2],
                gaussians.mip_filter);
            final_T_out = layout.final_T(opaque);
            last_contrib_out = layout.last_contrib(opaque);
            median_contrib_out = layout.median_contrib(opaque);
            saved_for_bwd->opaque = opaque;
            saved_for_bwd->opaque_bytes = layout.total_bytes;
            saved_for_bwd->visible_count = 0;
            saved_for_bwd->num_intersections = 0;
            saved_for_bwd->vis_gids = nullptr;
            saved_for_bwd->mip_filter = gaussians.mip_filter;
        }
        dim3 block(kTileSize, kTileSize);
        dim3 grid(num_tiles_x, num_tiles_y);
        fill_empty_forward_kernel<<<grid, block, 0, stream>>>(
            cam.width, cam.height, out, final_T_out, last_contrib_out, median_contrib_out);
        return cudaGetLastError() == cudaSuccess;
    }

    const int N = gaussians.count;
    uint32_t* tile_counts = alloc_scratch<uint32_t>(scratch, size_t(N) + 1);
    uint32_t* tile_offsets = alloc_scratch<uint32_t>(scratch, size_t(N) + 1);
    uint32_t* vis_offsets = alloc_scratch<uint32_t>(scratch, size_t(N) + 1);
    TileBbox* tile_bboxes = alloc_scratch<TileBbox>(scratch, size_t(N));
    TileEllipse* tile_ellipses = alloc_scratch<TileEllipse>(scratch, size_t(N));
    float* sort_depths = alloc_scratch<float>(scratch, size_t(N));
    float* rs_s_buf = cam.has_rolling_shutter ? alloc_scratch<float>(scratch, size_t(N)) : nullptr;
    if (!tile_counts || !tile_offsets || !vis_offsets || !tile_bboxes ||
        !tile_ellipses || !sort_depths || (cam.has_rolling_shutter && !rs_s_buf)) {
        return false;
    }

    if (cudaMemsetAsync(tile_counts + N, 0, sizeof(uint32_t), stream) != cudaSuccess) {
        return false;
    }

    const int proj_blocks = (N + 255) / 256;
    project_count_kernel<<<proj_blocks, 256, 0, stream>>>(
        cam, gaussians, sensor_max_theta,
        tile_counts, tile_bboxes, tile_ellipses, sort_depths, rs_s_buf,
        out.max_screen_share_accum, out.frame_screen_share);
    if (cudaGetLastError() != cudaSuccess) {
        return false;
    }

    // ExclusiveSum over tile_counts (num_intersections) and (tile_counts > 0) (visible_count)
    size_t scan_isects_bytes = 0;
    size_t scan_vis_bytes = 0;
    cub::TransformInputIterator<uint32_t, TilePositiveOp, const uint32_t*> vis_flag_iter(
        tile_counts, TilePositiveOp{});
    if (cub::DeviceScan::ExclusiveSum(nullptr, scan_isects_bytes, tile_counts, tile_offsets, N + 1, stream) != cudaSuccess ||
        cub::DeviceScan::ExclusiveSum(nullptr, scan_vis_bytes, vis_flag_iter, vis_offsets, N + 1, stream) != cudaSuccess) {
        return false;
    }
    void* scan_temp = scratch.allocate(
        scratch.ctx, std::max<size_t>({scan_isects_bytes, scan_vis_bytes, size_t{16}}), 256);
    if (!scan_temp) {
        return false;
    }
    if (cub::DeviceScan::ExclusiveSum(scan_temp, scan_isects_bytes, tile_counts, tile_offsets, N + 1, stream) != cudaSuccess ||
        cub::DeviceScan::ExclusiveSum(scan_temp, scan_vis_bytes, vis_flag_iter, vis_offsets, N + 1, stream) != cudaSuccess) {
        return false;
    }

    uint32_t stack_isects_u = 0;
    uint32_t stack_vis_u = 0;
    uint32_t* read_isects = scratch.pinned_u32 ? &scratch.pinned_u32[0] : &stack_isects_u;
    uint32_t* read_vis = scratch.pinned_u32 ? &scratch.pinned_u32[1] : &stack_vis_u;
    if (cudaMemcpyAsync(read_isects, tile_offsets + N, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
        cudaMemcpyAsync(read_vis, vis_offsets + N, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
        cudaStreamSynchronize(stream) != cudaSuccess) {
        return false;
    }

    const int num_intersections = static_cast<int>(*read_isects);
    const int visible_count = static_cast<int>(*read_vis);

    SavedLayout layout{};
    void* opaque = nullptr;
    int32_t* vis_gids = nullptr;
    PrecompSplat* precomp_splats = nullptr;
    uint32_t* tile_ranges = nullptr;
    uint32_t* tile_order = nullptr;
    int32_t* vals_out = nullptr;
    float* final_T_out = nullptr;
    int32_t* last_contrib_out = nullptr;
    int32_t* median_contrib_out = nullptr;

    if (saved_for_bwd != nullptr) {
        layout = SavedLayout::compute(cam.width, cam.height, visible_count, num_intersections);
        opaque = scratch.allocate(scratch.ctx, layout.total_bytes, 256);
        if (!opaque) {
            return false;
        }
        vis_gids = (visible_count > 0) ? layout.vis_gids(opaque) : nullptr;
        precomp_splats = (visible_count > 0) ? layout.precomp_splats(opaque) : nullptr;
        tile_ranges = layout.tile_ranges(opaque);
        tile_order = layout.tile_order(opaque);
        vals_out = layout.sorted_ids(opaque);
        final_T_out = layout.final_T(opaque);
        last_contrib_out = layout.last_contrib(opaque);
        median_contrib_out = layout.median_contrib(opaque);

        write_saved_meta_kernel<<<1, 1, 0, stream>>>(
            layout.meta(opaque), precomp_splats, vis_gids, tile_order, bg_rgb_ptr,
            uint32_t(num_tiles), uint32_t(visible_count), bg_is_image,
            out.bg_solid[0], out.bg_solid[1], out.bg_solid[2],
            gaussians.mip_filter);
    }

    if (num_intersections <= 0 || visible_count <= 0) {
        if (tile_ranges != nullptr &&
            cudaMemsetAsync(tile_ranges, 0, size_t(num_tiles) * 2 * sizeof(uint32_t), stream) != cudaSuccess) {
            return false;
        }
        dim3 block(kTileSize, kTileSize);
        dim3 grid(num_tiles_x, num_tiles_y);
        fill_empty_forward_kernel<<<grid, block, 0, stream>>>(
            cam.width, cam.height, out, final_T_out, last_contrib_out, median_contrib_out);
        if (saved_for_bwd != nullptr) {
            saved_for_bwd->opaque = opaque;
            saved_for_bwd->opaque_bytes = layout.total_bytes;
            saved_for_bwd->visible_count = 0;
            saved_for_bwd->num_intersections = 0;
            saved_for_bwd->vis_gids = nullptr;
            saved_for_bwd->mip_filter = gaussians.mip_filter;
        }
        return cudaGetLastError() == cudaSuccess;
    }

    if (saved_for_bwd == nullptr) {
        vis_gids = alloc_scratch<int32_t>(scratch, size_t(visible_count));
        precomp_splats = alloc_scratch<PrecompSplat>(scratch, size_t(visible_count));
        tile_ranges = alloc_scratch<uint32_t>(scratch, size_t(num_tiles) * 2);
        tile_order = alloc_scratch<uint32_t>(scratch, size_t(num_tiles));
        vals_out = alloc_scratch<int32_t>(scratch, size_t(num_intersections));
        if (!vis_gids || !precomp_splats || !tile_ranges || !tile_order || !vals_out) {
            return false;
        }
    }

    scatter_vis_gids_kernel<<<proj_blocks, 256, 0, stream>>>(
        N, tile_counts, vis_offsets, vis_gids);

    uint64_t* keys_in = alloc_scratch<uint64_t>(scratch, size_t(num_intersections));
    uint64_t* keys_out = alloc_scratch<uint64_t>(scratch, size_t(num_intersections));
    int32_t* vals_in = alloc_scratch<int32_t>(scratch, size_t(num_intersections));
    if (!keys_in || !keys_out || !vals_in) {
        return false;
    }

    const int vis_blocks = (visible_count + 255) / 256;
    bake_vis_splats_and_emit_keys_kernel<<<vis_blocks, 256, 0, stream>>>(
        visible_count, num_tiles_x, uint32_t(num_tiles),
        cam, gaussians, need_normal, vis_gids,
        tile_offsets, tile_counts, tile_bboxes, tile_ellipses, sort_depths, rs_s_buf,
        precomp_splats, keys_in, vals_in);
    if (cudaGetLastError() != cudaSuccess) {
        return false;
    }

    int tile_bits = 1;
    while ((1ULL << tile_bits) <= uint64_t(num_tiles) && tile_bits < 32) {
        ++tile_bits;
    }
    const int end_bit = 32 + tile_bits;

    size_t sort_temp_bytes = 0;
    if (cub::DeviceRadixSort::SortPairs(
            nullptr, sort_temp_bytes,
            keys_in, keys_out,
            vals_in, vals_out,
            num_intersections, 0, end_bit, stream) != cudaSuccess) {
        return false;
    }
    void* sort_temp = scratch.allocate(scratch.ctx, std::max<size_t>(sort_temp_bytes, 16), 256);
    if (!sort_temp) {
        return false;
    }
    if (cub::DeviceRadixSort::SortPairs(
            sort_temp, sort_temp_bytes,
            keys_in, keys_out,
            vals_in, vals_out,
            num_intersections, 0, end_bit, stream) != cudaSuccess) {
        return false;
    }

    if (cudaMemsetAsync(tile_ranges, 0, size_t(num_tiles) * 2 * sizeof(uint32_t), stream) != cudaSuccess) {
        return false;
    }
    const int range_blocks = (num_intersections + 255) / 256;
    identify_tile_ranges_kernel<<<range_blocks, 256, 0, stream>>>(
        num_intersections, uint32_t(num_tiles), keys_out, tile_ranges);

    // Sort tile_order descending by tile splat count so heavy tiles run first in both fwd and bwd
    uint32_t* tile_len_in = alloc_scratch<uint32_t>(scratch, size_t(num_tiles));
    uint32_t* tile_len_out = alloc_scratch<uint32_t>(scratch, size_t(num_tiles));
    uint32_t* tile_id_in = alloc_scratch<uint32_t>(scratch, size_t(num_tiles));
    if (!tile_len_in || !tile_len_out || !tile_id_in) {
        return false;
    }
    const int tile_blocks = (num_tiles + 255) / 256;
    compute_tile_lengths_kernel<<<tile_blocks, 256, 0, stream>>>(
        num_tiles, tile_ranges, tile_len_in, tile_id_in);

    size_t tile_sort_bytes = 0;
    if (cub::DeviceRadixSort::SortPairsDescending(
            nullptr, tile_sort_bytes, tile_len_in, tile_len_out, tile_id_in, tile_order, num_tiles,
            0, 32, stream) != cudaSuccess) {
        return false;
    }
    void* tile_sort_temp = (tile_sort_bytes <= sort_temp_bytes)
                               ? sort_temp
                               : scratch.allocate(scratch.ctx, std::max<size_t>(tile_sort_bytes, 16), 256);
    if (!tile_sort_temp) {
        return false;
    }
    if (cub::DeviceRadixSort::SortPairsDescending(
            tile_sort_temp, tile_sort_bytes, tile_len_in, tile_len_out, tile_id_in, tile_order, num_tiles,
            0, 32, stream) != cudaSuccess) {
        return false;
    }

    // Check heavy-tile Split-K eligibility only when a single tile can exceed kSplitKThreshold
    bool splitk_active = false;
    uint32_t n_heavy = 0u;
    uint32_t total_chunks = 0u;
    SplitKHeavyTile* heavy_tiles = nullptr;
    SplitKWorkItem* work_items = nullptr;
    float* seg_data = nullptr;
    int32_t* seg_last_contrib = nullptr;

    if (uint32_t(visible_count) > kSplitKThreshold && uint32_t(num_intersections) > kSplitKThreshold) {
        uint32_t* heavy_counts_dev = alloc_scratch<uint32_t>(scratch, 2);
        // Upper bound on heavy tiles: total intersections / kSplitKThreshold
        const uint32_t max_heavy_ub = std::min<uint32_t>(
            uint32_t(num_tiles), uint32_t(num_intersections) / kSplitKThreshold);
        heavy_tiles = alloc_scratch<SplitKHeavyTile>(scratch, std::max<uint32_t>(max_heavy_ub, 1u));
        if (!heavy_counts_dev || !heavy_tiles) {
            return false;
        }
        build_splitk_manifest_kernel<<<1, 1, 0, stream>>>(
            num_tiles, tile_len_out, tile_order, tile_ranges, heavy_tiles, heavy_counts_dev);
        uint32_t stack_hc[2] = {0u, 0u};
        uint32_t* read_hc = scratch.pinned_u32 ? scratch.pinned_u32 : stack_hc;
        if (cudaMemcpyAsync(read_hc, heavy_counts_dev, 2 * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
            cudaStreamSynchronize(stream) != cudaSuccess) {
            return false;
        }
        n_heavy = read_hc[0];
        total_chunks = read_hc[1];
        if (n_heavy > 0u && total_chunks > 0u) {
            splitk_active = true;
            work_items = alloc_scratch<SplitKWorkItem>(scratch, size_t(total_chunks));
            seg_data = alloc_scratch<float>(scratch, size_t(total_chunks) * 4u * 64u * 10u);
            seg_last_contrib = alloc_scratch<int32_t>(scratch, size_t(total_chunks) * 4u * 64u);
            if (!work_items || !seg_data || !seg_last_contrib) {
                return false;
            }
            emit_splitk_work_kernel<<<(n_heavy + 255u) / 256u, 256u, 0, stream>>>(
                n_heavy, heavy_tiles, work_items);
        }
    }

    const uint32_t num_micro_tiles = uint32_t(num_tiles) * 4u;
    const bool use_rgb_fast =
        is_inference && !cam.has_rolling_shutter && !splitk_active &&
        out.rgb != nullptr &&
        out.alpha == nullptr &&
        out.expected_depth == nullptr &&
        out.median_depth == nullptr &&
        out.depth_m2 == nullptr &&
        out.normal_cam == nullptr &&
        out.blend_peak_accum == nullptr &&
        out.rendered_count_accum == nullptr;

    if (use_rgb_fast) {
        if (gaussians.mip_filter) {
            launch_fwd_rgb_fast<true>(
                num_micro_tiles, stream, cam, visible_count, num_tiles_x,
                tile_order, tile_ranges, vals_out, precomp_splats, out);
        } else {
            launch_fwd_rgb_fast<false>(
                num_micro_tiles, stream, cam, visible_count, num_tiles_x,
                tile_order, tile_ranges, vals_out, precomp_splats, out);
        }
    } else {
        auto launch_main = [&](auto has_n, auto has_m, auto has_sk) {
            constexpr bool kN = decltype(has_n)::value;
            constexpr bool kM = decltype(has_m)::value;
            constexpr bool kSK = decltype(has_sk)::value;
            launch_fwd_variant<kN, kM, kSK>(
                num_micro_tiles, stream, cam, visible_count, num_tiles_x,
                tile_order, tile_ranges, vals_out, vis_gids, precomp_splats, out,
                final_T_out, last_contrib_out, median_contrib_out);
            if constexpr (kSK) {
                launch_splitk_pair<kN, kM>(
                    total_chunks, n_heavy, stream, cam, visible_count, num_tiles_x,
                    heavy_tiles, work_items, vals_out, vis_gids, precomp_splats,
                    seg_data, seg_last_contrib, out, final_T_out, last_contrib_out, median_contrib_out);
            }
        };

        if (need_normal) {
            if (gaussians.mip_filter) {
                if (splitk_active) launch_main(std::true_type{}, std::true_type{}, std::true_type{});
                else launch_main(std::true_type{}, std::true_type{}, std::false_type{});
            } else {
                if (splitk_active) launch_main(std::true_type{}, std::false_type{}, std::true_type{});
                else launch_main(std::true_type{}, std::false_type{}, std::false_type{});
            }
        } else {
            if (gaussians.mip_filter) {
                if (splitk_active) launch_main(std::false_type{}, std::true_type{}, std::true_type{});
                else launch_main(std::false_type{}, std::true_type{}, std::false_type{});
            } else {
                if (splitk_active) launch_main(std::false_type{}, std::false_type{}, std::true_type{});
                else launch_main(std::false_type{}, std::false_type{}, std::false_type{});
            }
        }
    }

    if (cudaGetLastError() != cudaSuccess) {
        return false;
    }

    if (saved_for_bwd != nullptr) {
        saved_for_bwd->opaque = opaque;
        saved_for_bwd->opaque_bytes = layout.total_bytes;
        saved_for_bwd->visible_count = visible_count;
        saved_for_bwd->num_intersections = num_intersections;
        saved_for_bwd->vis_gids = vis_gids;
        saved_for_bwd->mip_filter = gaussians.mip_filter;
    }
    return true;
}

} // namespace geosun::splat::raster
