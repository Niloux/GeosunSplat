/* Copyright (c) 2026 Geosun. All rights reserved. */

#include "raster_api.hpp"
#include "raster_kernels.cuh"
#include "raster_math.cuh"

#include <cub/cub.cuh>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace geosun::splat::raster {
namespace {

using namespace detail;

constexpr int kMicroTile = 8;
constexpr int kFwdBatchSize = 64;
constexpr int kMaxInlineSbFwd = 2;

__global__ void project_count_kernel(
    const CameraViewPod cam,
    const GaussianViewPod gaussians,
    float max_theta,
    float sensor_max_theta,
    bool need_normal,
    bool bake_sb_per_splat,
    uint32_t* __restrict__ tile_counts,
    TileBbox* __restrict__ tile_bboxes,
    TileEllipse* __restrict__ tile_ellipses,
    float* __restrict__ sort_depths,
    int32_t* __restrict__ visible_count_dev,
    float* __restrict__ max_screen_share_accum,
    float* __restrict__ frame_screen_share,
    PrecompSplat* __restrict__ precomp_splats,
    PrecompSb* __restrict__ precomp_sb) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= gaussians.count) {
        return;
    }

    if (frame_screen_share != nullptr) {
        frame_screen_share[idx] = 0.0f;
    }

    if (gaussians.free_mask != nullptr && gaussians.free_mask[idx] != 0) {
        tile_counts[idx] = 0;
        return;
    }

    const float logit_opac = gaussians.logit_opacities[idx];
    const float opac = sigmoidf(logit_opac);
    if (opac < kMinAlpha) {
        tile_counts[idx] = 0;
        return;
    }

    const f3 mean_w = {
        gaussians.means[idx * 3 + 0],
        gaussians.means[idx * 3 + 1],
        gaussians.means[idx * 3 + 2]
    };
    const f3 mean_c = mul_mat3(cam.R_w2c, mean_w) +
                      make_f3(cam.t_w2c[0], cam.t_w2c[1], cam.t_w2c[2]);
    const float r_sort = len3(mean_c);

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

    const float rxy_c = sqrtf(mean_c.x * mean_c.x + mean_c.y * mean_c.y);
    const float k_sigma_raw = sqrtf(2.0f * logf(fmaxf(255.0f * opac, 1.0f)));
    const float r_gauss = max_scale * k_sigma_raw;
    const bool in_fisheye_fov =
        (cam.model_id != 5) || (r_sort <= r_gauss) ||
        (atan2f(rxy_c, mean_c.z) <= sensor_max_theta + asinf(fminf(r_gauss / fmaxf(r_sort, 1e-6f), 1.0f)));

    // Record max_screen_share_accum / frame_screen_share BEFORE opac_eff_max culling
    if (max_screen_share_accum != nullptr || frame_screen_share != nullptr) {
        const bool is_front_or_fisheye = (cam.model_id == 1) ? (mean_c.z > -r_gauss) : in_fisheye_fov;
        if (is_front_or_fisheye && r_sort < cam.far_plane) {
            const float d = r_sort;
            const float denom = fmaxf(d, r_gauss) + sqrtf(fmaxf(d * d - r_gauss * r_gauss, 0.0f));
            const float share = (denom > 0.0f) ? fminf(fmaxf(r_gauss / denom, 0.0f), 1.0f) : 1.0f;
            if (frame_screen_share != nullptr) {
                frame_screen_share[idx] = share;
            }
            if (max_screen_share_accum != nullptr) {
                atomicMaxFloat(&max_screen_share_accum[idx], share);
            }
        }
    }

    if (r_sort <= cam.near_plane || r_sort >= cam.far_plane) {
        tile_counts[idx] = 0;
        return;
    }
    if (cam.model_id == 1 && mean_c.z <= cam.near_plane) {
        tile_counts[idx] = 0;
        return;
    }
    if (cam.model_id == 5 && !in_fisheye_fov) {
        tile_counts[idx] = 0;
        return;
    }

    float s_eff[3];
    float s_inv[3];
    float q_mip[3] = {1.0f, 1.0f, 1.0f};
    float c_mip_max = 1.0f;
    if (gaussians.mip_filter) {
        const float f_avg = fmaxf(sqrtf(fabsf(cam.fx * cam.fy)), 1.0f);
        const float v_mip = kMipFilterVar * ((r_sort * r_sort) / (f_avg * f_avg));
        float r_ratio[3];
        for (int k = 0; k < 3; ++k) {
            const float sr2 = s_raw[k] * s_raw[k];
            const float se2 = sr2 + v_mip;
            s_eff[k] = sqrtf(se2);
            s_inv[k] = fminf(rsqrtf(se2), kMaxInvScale);
            r_ratio[k] = sr2 / se2;
        }
        q_mip[0] = r_ratio[1] * r_ratio[2];
        q_mip[1] = r_ratio[0] * r_ratio[2];
        q_mip[2] = r_ratio[0] * r_ratio[1];
        c_mip_max = sqrtf(fmaxf(q_mip[0], fmaxf(q_mip[1], q_mip[2])));
    } else {
        for (int k = 0; k < 3; ++k) {
            s_eff[k] = s_raw[k];
            s_inv[k] = fminf(1.0f / s_raw[k], kMaxInvScale);
        }
    }

    const float opac_eff_max = opac * c_mip_max;
    if (opac_eff_max < kMinAlpha) {
        tile_counts[idx] = 0;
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

    float u0 = 0.0f, v0 = 0.0f;
    if (!project_world_point_rs(cam, mean_w, max_theta, u0, v0)) {
        tile_counts[idx] = 0;
        return;
    }

    constexpr float kAlphas[4] = {1.0f, 0.5f, 0.25f, 0.05f};
    bool ut_ok = false;
    float mu_u = u0;
    float mu_v = v0;
    float cov_xx = 0.0f;
    float cov_xy = 0.0f;
    float cov_yy = 0.0f;

    for (int a_idx = 0; a_idx < 4; ++a_idx) {
        const float alpha = kAlphas[a_idx];
        const float gamma = alpha * 1.7320508075688772f;
        float su[6], sv[6];
        bool all_ok = true;
        for (int k = 0; k < 3; ++k) {
            const f3 axis = {
                R_g.m[0 * 3 + k] * (gamma * s_eff[k]),
                R_g.m[1 * 3 + k] * (gamma * s_eff[k]),
                R_g.m[2 * 3 + k] * (gamma * s_eff[k])
            };
            if (!project_world_point_rs(cam, mean_w + axis, max_theta, su[2 * k], sv[2 * k]) ||
                !project_world_point_rs(cam, mean_w - axis, max_theta, su[2 * k + 1], sv[2 * k + 1])) {
                all_ok = false;
                break;
            }
        }
        if (all_ok) {
            float sum_u = 0.0f, sum_v = 0.0f;
            for (int j = 0; j < 6; ++j) {
                sum_u += su[j];
                sum_v += sv[j];
            }
            const float mean_u = sum_u / 6.0f;
            const float mean_v = sum_v / 6.0f;

            const float du0 = u0 - mean_u;
            const float dv0 = v0 - mean_v;
            float cxx = 2.0f * du0 * du0;
            float cxy = 2.0f * du0 * dv0;
            float cyy = 2.0f * dv0 * dv0;
            for (int j = 0; j < 6; ++j) {
                const float du = su[j] - mean_u;
                const float dv = sv[j] - mean_v;
                cxx += (1.0f / 6.0f) * du * du;
                cxy += (1.0f / 6.0f) * du * dv;
                cyy += (1.0f / 6.0f) * dv * dv;
            }
            const float inv_a2 = 1.0f / (alpha * alpha);
            mu_u = mean_u;
            mu_v = mean_v;
            cov_xx = cxx * inv_a2;
            cov_xy = cxy * inv_a2;
            cov_yy = cyy * inv_a2;
            ut_ok = isfinite(mu_u) && isfinite(mu_v) &&
                    isfinite(cov_xx) && isfinite(cov_xy) && isfinite(cov_yy);
            if (ut_ok) {
                break;
            }
        }
    }

    if (!ut_ok) {
        tile_counts[idx] = 0;
        return;
    }

    const float pad_var = (cam.model_id == 5) ? 4.0f : 1.0f;
    const float s_xx = fminf(fmaxf(cov_xx, 0.0f) + pad_var, 1e12f);
    const float s_yy = fminf(fmaxf(cov_yy, 0.0f) + pad_var, 1e12f);
    const float max_xy = 0.999f * sqrtf(s_xx * s_yy);
    const float s_xy = fminf(fmaxf(cov_xy, -max_xy), max_xy);
    const float det = s_xx * s_yy - s_xy * s_xy;
    if (!isfinite(det) || det <= 1e-6f) {
        tile_counts[idx] = 0;
        return;
    }
    const float inv_det = 1.0f / det;

    TileEllipse ellipse{
        mu_u,
        mu_v,
        s_yy * inv_det,
        -s_xy * inv_det,
        s_xx * inv_det,
        k_sigma * k_sigma
    };
    if (!(ellipse.cxx > 1e-18f && ellipse.cyy > 1e-18f &&
          isfinite(ellipse.cxx) && isfinite(ellipse.cxy) && isfinite(ellipse.cyy))) {
        tile_counts[idx] = 0;
        return;
    }

    const float ext_x = k_sigma * sqrtf(fmaxf(s_xx, 0.0f)) + 0.5f;
    const float ext_y = k_sigma * sqrtf(fmaxf(s_yy, 0.0f)) + 0.5f;

    int px_min = max(0, int(floorf(mu_u - ext_x)));
    int px_max = min(cam.width, int(ceilf(mu_u + ext_x)));
    int py_min = max(0, int(floorf(mu_v - ext_y)));
    int py_max = min(cam.height, int(ceilf(mu_v + ext_y)));

    // 3D sphere-cone angular radius bound: prevents fisheye UT alpha=0.05 covariance explosion.
    const float s_eff_max = fmaxf(s_eff[0], fmaxf(s_eff[1], s_eff[2]));
    float r_bound = k_sigma * s_eff_max;
    float rs_ang_pad = 0.0f;
    if (cam.has_rolling_shutter) {
        const float rs_trans_len = sqrtf(
            cam.rs_trans[0] * cam.rs_trans[0] +
            cam.rs_trans[1] * cam.rs_trans[1] +
            cam.rs_trans[2] * cam.rs_trans[2]);
        const float rs_rot_len = sqrtf(
            cam.rs_rot[0] * cam.rs_rot[0] +
            cam.rs_rot[1] * cam.rs_rot[1] +
            cam.rs_rot[2] * cam.rs_rot[2]);
        r_bound += 1.3f * rs_trans_len;
        rs_ang_pad = 1.3f * rs_rot_len;
    }

    bool has_cone_bound = false;
    float cone_ext_x = 0.0f;
    float cone_ext_y = 0.0f;
    if (cam.model_id == 5 && r_bound < r_sort * 0.999f) {
        const float rxy = sqrtf(mean_c.x * mean_c.x + mean_c.y * mean_c.y);
        const float theta = atan2f(rxy, mean_c.z);
        const float delta_theta = asinf(fminf(r_bound / r_sort, 0.999f)) + rs_ang_pad;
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
        cone_ext_x = cam.fx * max_d_norm + 2.5f;
        cone_ext_y = cam.fy * max_d_norm + 2.5f;
        has_cone_bound = isfinite(cone_ext_x) && isfinite(cone_ext_y);
    } else if (cam.model_id == 1 && mean_c.z > r_bound * 1.05f && !cam.has_rolling_shutter) {
        const float z_min = mean_c.z - r_bound;
        const float tan_x = fabsf(mean_c.x / mean_c.z);
        const float tan_y = fabsf(mean_c.y / mean_c.z);
        cone_ext_x = cam.fx * (r_bound / z_min) * (1.0f + tan_x) + 2.5f;
        cone_ext_y = cam.fy * (r_bound / z_min) * (1.0f + tan_y) + 2.5f;
        has_cone_bound = isfinite(cone_ext_x) && isfinite(cone_ext_y);
    }

    if (has_cone_bound) {
        const int cone_px_min = max(0, int(floorf(u0 - cone_ext_x)));
        const int cone_px_max = min(cam.width, int(ceilf(u0 + cone_ext_x)));
        const int cone_py_min = max(0, int(floorf(v0 - cone_ext_y)));
        const int cone_py_max = min(cam.height, int(ceilf(v0 + cone_ext_y)));
        if (ext_x > cone_ext_x || ext_y > cone_ext_y) {
            const float rx_c = fmaxf(cone_ext_x, 1.0f);
            const float ry_c = fmaxf(cone_ext_y, 1.0f);
            const float ks2 = fmaxf(k_sigma * k_sigma, 1e-4f);
            ellipse = TileEllipse{
                u0,
                v0,
                ks2 / (rx_c * rx_c),
                0.0f,
                ks2 / (ry_c * ry_c),
                ks2
            };
        }
        px_min = (ext_x > cone_ext_x) ? cone_px_min : max(px_min, cone_px_min);
        px_max = (ext_x > cone_ext_x) ? cone_px_max : min(px_max, cone_px_max);
        py_min = (ext_y > cone_ext_y) ? cone_py_min : max(py_min, cone_py_min);
        py_max = (ext_y > cone_ext_y) ? cone_py_max : min(py_max, cone_py_max);
    }

    if (px_min >= px_max || py_min >= py_max) {
        tile_counts[idx] = 0;
        return;
    }

    const int tx_min = px_min / kTileSize;
    const int tx_max = (px_max + kTileSize - 1) / kTileSize;
    const int ty_min = py_min / kTileSize;
    const int ty_max = (py_max + kTileSize - 1) / kTileSize;

    uint32_t count_tiles = 0;
    for (int ty = ty_min; ty < ty_max; ++ty) {
        for (int tx = tx_min; tx < tx_max; ++tx) {
            if (compute_quad_mask(ellipse, tx, ty) != 0u) {
                ++count_tiles;
            }
        }
    }

    tile_counts[idx] = count_tiles;
    if (count_tiles > 0) {
        tile_bboxes[idx] = TileBbox{
            uint16_t(tx_min),
            uint16_t(ty_min),
            uint16_t(tx_max),
            uint16_t(ty_max)
        };
        tile_ellipses[idx] = ellipse;
        sort_depths[idx] = r_sort;
        atomicAdd(visible_count_dev, 1);

        // Precompute PrecompSplat (+ optional PrecompSb) for forward & backward
        PrecompSplat ps;
        ps.mean_w[0] = mean_w.x;
        ps.mean_w[1] = mean_w.y;
        ps.mean_w[2] = mean_w.z;
        ps.opac = opac;
        for (int k = 0; k < 3; ++k) {
            ps.M[k * 3 + 0] = s_inv[k] * R_g.m[0 * 3 + k];
            ps.M[k * 3 + 1] = s_inv[k] * R_g.m[1 * 3 + k];
            ps.M[k * 3 + 2] = s_inv[k] * R_g.m[2 * 3 + k];
        }
        const float sh0_r = gaussians.sh0[idx * 3 + 0] * kShC0 + 0.5f;
        const float sh0_g = gaussians.sh0[idx * 3 + 1] * kShC0 + 0.5f;
        const float sh0_b = gaussians.sh0[idx * 3 + 2] * kShC0 + 0.5f;
        if (bake_sb_per_splat) {
            float cr = fmaxf(sh0_r, 0.0f);
            float cg = fmaxf(sh0_g, 0.0f);
            float cb = fmaxf(sh0_b, 0.0f);
            if (gaussians.num_sb_lobes > 0 && gaussians.sb_lobes != nullptr) {
                const f3 t0 = make_f3(cam.t_w2c[0], cam.t_w2c[1], cam.t_w2c[2]);
                const f3 o_w = mul_mat3_t(cam.R_w2c, -t0);
                const f3 diff_cam = mean_w - o_w;
                const float dist = len3(diff_cam);
                if (dist > 1e-8f) {
                    const f3 v_dir = (1.0f / dist) * diff_cam;
                    const float beta_lo = fmaxf(-4.0f, gaussians.sb_min_beta);
                    const int base_sb = idx * gaussians.num_sb_lobes * 6;
                    for (int l = 0; l < gaussians.num_sb_lobes; ++l) {
                        const int off = base_sb + l * 6;
                        const float theta = gaussians.sb_lobes[off + 3];
                        const float phi = gaussians.sb_lobes[off + 4];
                        const float sin_t = sinf(theta);
                        const f3 axis = {sin_t * cosf(phi), sin_t * sinf(phi), cosf(theta)};
                        const float cos_sim = dot3(v_dir, axis);
                        if (cos_sim > 1e-7f) {
                            const float raw_beta = gaussians.sb_lobes[off + 5];
                            const float beta = fminf(fmaxf(raw_beta, beta_lo), 4.0f);
                            const float exponent = 4.0f * expf(beta);
                            const float lobe_w = powf(cos_sim, exponent);
                            cr += sb_softplus(gaussians.sb_lobes[off + 0]) * lobe_w;
                            cg += sb_softplus(gaussians.sb_lobes[off + 1]) * lobe_w;
                            cb += sb_softplus(gaussians.sb_lobes[off + 2]) * lobe_w;
                        }
                    }
                }
            }
            ps.sh0_raw[0] = cr;
            ps.sh0_raw[1] = cg;
            ps.sh0_raw[2] = cb;
        } else {
            ps.sh0_raw[0] = sh0_r;
            ps.sh0_raw[1] = sh0_g;
            ps.sh0_raw[2] = sh0_b;
        }
        ps.q_mip[0] = q_mip[0];
        ps.q_mip[1] = q_mip[1];
        ps.q_mip[2] = q_mip[2];

        if (need_normal) {
            int k_min = 0;
            float flip_sign = 1.0f;
            f3 nc;
            compute_normal_cam(cam, R_g, ls, mean_c, k_min, flip_sign, nc);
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
        precomp_splats[idx] = ps;

        if (precomp_sb != nullptr) {
            PrecompSb sb{};
            const int inline_sb = min(gaussians.num_sb_lobes, kMaxInlineSbFwd);
            const float beta_lo = fmaxf(-4.0f, gaussians.sb_min_beta);
            const int base_sb = idx * gaussians.num_sb_lobes * 6;
            uint32_t beta_mask = 0u;
            for (int l = 0; l < inline_sb; ++l) {
                const int off = base_sb + l * 6;
                const float theta = gaussians.sb_lobes[off + 3];
                const float phi = gaussians.sb_lobes[off + 4];
                const float sin_t = sinf(theta);
                sb.axis[l][0] = sin_t * cosf(phi);
                sb.axis[l][1] = sin_t * sinf(phi);
                sb.axis[l][2] = cosf(theta);
                const float raw_beta = gaussians.sb_lobes[off + 5];
                const float beta = fminf(fmaxf(raw_beta, beta_lo), 4.0f);
                sb.exp[l] = 4.0f * expf(beta);
                if (raw_beta > beta_lo && raw_beta < 4.0f) {
                    beta_mask |= (1u << l);
                }
                sb.amp[l][0] = sb_softplus(gaussians.sb_lobes[off + 0]);
                sb.amp[l][1] = sb_softplus(gaussians.sb_lobes[off + 1]);
                sb.amp[l][2] = sb_softplus(gaussians.sb_lobes[off + 2]);
            }
            sb.beta_mask = beta_mask;
            precomp_sb[idx] = sb;
        }
    }
}

__global__ void emit_tile_keys_kernel(
    int count,
    int num_tiles_x,
    uint32_t num_tiles,
    const uint32_t* __restrict__ tile_offsets,
    const uint32_t* __restrict__ tile_counts,
    const TileBbox* __restrict__ tile_bboxes,
    const TileEllipse* __restrict__ tile_ellipses,
    const float* __restrict__ sort_depths,
    uint64_t* __restrict__ keys_out,
    int32_t* __restrict__ vals_out) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count) {
        return;
    }
    const uint32_t n = tile_counts[idx];
    if (n == 0) {
        return;
    }

    const TileBbox bb = tile_bboxes[idx];
    const TileEllipse ellipse = tile_ellipses[idx];
    const uint32_t depth_bits = __float_as_uint(sort_depths[idx]);
    uint32_t cur = tile_offsets[idx];
    const uint32_t end_cur = cur + n;
    const bool pack_mask = (count < (1 << 28));

    for (uint16_t ty = bb.ty_min; ty < bb.ty_max; ++ty) {
        for (uint16_t tx = bb.tx_min; tx < bb.tx_max; ++tx) {
            const uint32_t qm = compute_quad_mask(ellipse, int(tx), int(ty));
            if (qm != 0u && cur < end_cur) {
                const uint32_t tile_id = uint32_t(ty) * uint32_t(num_tiles_x) + uint32_t(tx);
                keys_out[cur] = (uint64_t(tile_id) << 32) | uint64_t(depth_bits);
                vals_out[cur] = pack_mask ? int32_t((qm << 28) | uint32_t(idx)) : idx;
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
            tile_ranges[cur_tile * 2 + 0] = 0;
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

__global__ void write_saved_meta_kernel(
    SavedMeta* meta,
    const PrecompSplat* precomp_splats,
    const PrecompSb* precomp_sb,
    bool bg_is_image,
    float bg_r,
    float bg_g,
    float bg_b,
    bool mip_filter) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        meta->precomp_splats = precomp_splats;
        meta->precomp_sb = precomp_sb;
        meta->bg_is_image = bg_is_image ? 1u : 0u;
        meta->bg_solid[0] = bg_r;
        meta->bg_solid[1] = bg_g;
        meta->bg_solid[2] = bg_b;
        meta->mip_filter = mip_filter ? 1u : 0u;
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

struct SharedSplatFwd {
    PrecompSplat ps;
    int32_t id;
    int32_t orig_offset;
};

__global__ void raster_forward_kernel(
    const CameraViewPod cam,
    const GaussianViewPod gaussians,
    int num_tiles_x,
    const uint32_t* __restrict__ tile_ranges,
    const int32_t* __restrict__ sorted_ids,
    const PrecompSplat* __restrict__ precomp_splats,
    const PrecompSb* __restrict__ precomp_sb,
    const RasterForwardOut out,
    float* __restrict__ final_T_out,
    int32_t* __restrict__ last_contrib_out,
    int32_t* __restrict__ median_contrib_out) {
    const int mx = blockIdx.x;
    const int my = blockIdx.y;
    const int lx = threadIdx.x;
    const int ly = threadIdx.y;
    const int tid = ly * kMicroTile + lx; // 0..63
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int x = mx * kMicroTile + lx;
    const int y = my * kMicroTile + ly;
    const bool inside = (x < cam.width && y < cam.height);
    const int pix = y * cam.width + x;
    const int plane = cam.width * cam.height;

    const int tx = mx >> 1;
    const int ty = my >> 1;
    const uint32_t tile_id = uint32_t(ty) * uint32_t(num_tiles_x) + uint32_t(tx);
    const uint32_t quad_bit = 1u << (((my & 1) << 1) | (mx & 1));
    const bool pack_mask = (gaussians.count < (1 << 28));

    const uint32_t range_start = tile_ranges[tile_id * 2 + 0];
    const uint32_t range_end = tile_ranges[tile_id * 2 + 1];

    f3 o_w = {0.0f, 0.0f, 0.0f};
    f3 d_w = {0.0f, 0.0f, 1.0f};
    if (inside) {
        generate_pixel_ray(cam, x, y, o_w, d_w);
    }

    __shared__ SharedSplatFwd smem[kFwdBatchSize];
    __shared__ PrecompSb smem_sb[kFwdBatchSize];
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

    const bool need_normal = (out.normal_cam != nullptr);
    const bool has_sb = (precomp_sb != nullptr && gaussians.num_sb_lobes > 0 && gaussians.sb_lobes != nullptr);
    const int inline_sb = has_sb ? min(gaussians.num_sb_lobes, kMaxInlineSbFwd) : 0;
    const float beta_lo = fmaxf(-4.0f, gaussians.sb_min_beta);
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

        if (surv_count == 0) {
            continue;
        }

        if (uint32_t(tid) < surv_count) {
            const int32_t sid = surv_sid[tid];
            smem[tid].ps = precomp_splats[sid];
            smem[tid].id = sid;
            smem[tid].orig_offset = surv_off[tid];
            if (has_sb) {
                smem_sb[tid] = precomp_sb[sid];
            }
        }
        __syncthreads();

        for (uint32_t j = 0; j < surv_count; ++j) {
            if (__ballot_sync(0xFFFFFFFFu, !done) == 0u) {
                break;
            }

            const SharedSplatFwd& s = smem[j];
            const PrecompSplat& ps = s.ps;
            bool hit = false;
            float w_hit = 0.0f;

            if (!done) {
                const f3 mean_w = {ps.mean_w[0], ps.mean_w[1], ps.mean_w[2]};
                const f3 delta_o = o_w - mean_w;
                const f3 o_g = {
                    ps.M[0] * delta_o.x + ps.M[1] * delta_o.y + ps.M[2] * delta_o.z,
                    ps.M[3] * delta_o.x + ps.M[4] * delta_o.y + ps.M[5] * delta_o.z,
                    ps.M[6] * delta_o.x + ps.M[7] * delta_o.y + ps.M[8] * delta_o.z
                };
                const f3 d_g = {
                    ps.M[0] * d_w.x + ps.M[1] * d_w.y + ps.M[2] * d_w.z,
                    ps.M[3] * d_w.x + ps.M[4] * d_w.y + ps.M[5] * d_w.z,
                    ps.M[6] * d_w.x + ps.M[7] * d_w.y + ps.M[8] * d_w.z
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
                        if (gaussians.mip_filter) {
                            const float N_mip = ps.q_mip[0] * (d_g.x * d_g.x) +
                                                ps.q_mip[1] * (d_g.y * d_g.y) +
                                                ps.q_mip[2] * (d_g.z * d_g.z);
                            c_mip = sqrtf(fmaxf(N_mip, 1e-30f) / fmaxf(a_raw, 1e-30f));
                        }

                        const float alpha = fminf(kMaxAlpha, ps.opac * c_mip * gauss_w);
                        if (alpha >= kMinAlpha) {
                        const float w = T * alpha;
                        const float T_next = T * (1.0f - alpha);
                        const int32_t offset_in_tile = s.orig_offset;

                        hit = true;
                        w_hit = w;

                        float cr = fmaxf(ps.sh0_raw[0], 0.0f);
                        float cg = fmaxf(ps.sh0_raw[1], 0.0f);
                        float cb = fmaxf(ps.sh0_raw[2], 0.0f);

                        if (has_sb) {
                            const PrecompSb& sb = smem_sb[j];
                            const f3 diff_cam = mean_w - o_w;
                            const float dist = len3(diff_cam);
                            if (dist > 1e-8f) {
                                const f3 v_dir = (1.0f / dist) * diff_cam;
                                for (int l = 0; l < inline_sb; ++l) {
                                    const f3 axis = {sb.axis[l][0], sb.axis[l][1], sb.axis[l][2]};
                                    const float cos_sim = dot3(v_dir, axis);
                                    if (cos_sim > 1e-7f) {
                                        const float lobe_w = powf(cos_sim, sb.exp[l]);
                                        cr += sb.amp[l][0] * lobe_w;
                                        cg += sb.amp[l][1] * lobe_w;
                                        cb += sb.amp[l][2] * lobe_w;
                                    }
                                }
                                if (gaussians.num_sb_lobes > kMaxInlineSbFwd) {
                                    const int base_sb = s.id * gaussians.num_sb_lobes * 6;
                                    for (int l = kMaxInlineSbFwd; l < gaussians.num_sb_lobes; ++l) {
                                        const int off = base_sb + l * 6;
                                        const float theta = gaussians.sb_lobes[off + 3];
                                        const float phi = gaussians.sb_lobes[off + 4];
                                        const float sin_t = sinf(theta);
                                        const f3 axis = {sin_t * cosf(phi), sin_t * sinf(phi), cosf(theta)};
                                        const float cos_sim = dot3(v_dir, axis);
                                        if (cos_sim > 1e-7f) {
                                            const float raw_beta = gaussians.sb_lobes[off + 5];
                                            const float beta = fminf(fmaxf(raw_beta, beta_lo), 4.0f);
                                            const float exponent = 4.0f * expf(beta);
                                            const float lobe_w = powf(cos_sim, exponent);
                                            cr += sb_softplus(gaussians.sb_lobes[off + 0]) * lobe_w;
                                            cg += sb_softplus(gaussians.sb_lobes[off + 1]) * lobe_w;
                                            cb += sb_softplus(gaussians.sb_lobes[off + 2]) * lobe_w;
                                        }
                                    }
                                }
                            }
                        }

                        accum_r += w * cr;
                        accum_g += w * cg;
                        accum_b += w * cb;
                        accum_alpha += w;
                        accum_depth += w * tau;
                        accum_depth_m2 += w * tau * tau;

                        if (need_normal) {
                            accum_nx += w * ps.nc_cam[0];
                            accum_ny += w * ps.nc_cam[1];
                            accum_nz += w * ps.nc_cam[2];
                        }

                        if (T > 0.5f && T_next <= 0.5f) {
                            median_depth = tau;
                            median_contrib = offset_in_tile;
                        }

                        last_contrib = offset_in_tile;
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
                    if (out.rendered_count_accum != nullptr && lane == 0) {
                        atomicAdd(&out.rendered_count_accum[s.id], uint32_t(__popc(hit_mask)));
                    }
                    if (out.blend_peak_accum != nullptr) {
                        float w_max = hit ? w_hit : 0.0f;
                        for (int off = 16; off > 0; off >>= 1) {
                            w_max = fmaxf(w_max, __shfl_down_sync(0xFFFFFFFFu, w_max, off));
                        }
                        if (lane == 0 && w_max > 0.0f) {
                            atomicMaxFloat(&out.blend_peak_accum[s.id], w_max);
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
    if (out.alpha != nullptr) {
        out.alpha[pix] = accum_alpha;
    }
    if (out.expected_depth != nullptr) {
        out.expected_depth[pix] = accum_depth;
    }
    if (out.median_depth != nullptr) {
        out.median_depth[pix] = median_depth;
    }
    if (out.depth_m2 != nullptr) {
        out.depth_m2[pix] = accum_depth_m2;
    }
    if (out.normal_cam != nullptr) {
        out.normal_cam[0 * plane + pix] = accum_nx;
        out.normal_cam[1 * plane + pix] = accum_ny;
        out.normal_cam[2 * plane + pix] = accum_nz;
    }

    if (final_T_out != nullptr) final_T_out[pix] = T;
    if (last_contrib_out != nullptr) last_contrib_out[pix] = last_contrib;
    if (median_contrib_out != nullptr) median_contrib_out[pix] = median_contrib;
}

struct SharedSplatRgbFast {
    float o_g[3];
    float opac;
    float M[9];
    float rgb[3];
    float q_mip[3];
};

template <bool kMipFilter>
__global__ void raster_forward_rgb_fast_kernel(
    const CameraViewPod cam,
    const GaussianViewPod gaussians,
    int num_tiles_x,
    const uint32_t* __restrict__ tile_ranges,
    const int32_t* __restrict__ sorted_ids,
    const PrecompSplat* __restrict__ precomp_splats,
    const RasterForwardOut out) {
    const int mx = blockIdx.x;
    const int my = blockIdx.y;
    const int lx = threadIdx.x;
    const int ly = threadIdx.y;
    const int tid = ly * kMicroTile + lx; // 0..63
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int x = mx * kMicroTile + lx;
    const int y = my * kMicroTile + ly;
    const bool inside = (x < cam.width && y < cam.height);
    const int pix = y * cam.width + x;
    const int plane = cam.width * cam.height;

    const int tx = mx >> 1;
    const int ty = my >> 1;
    const uint32_t tile_id = uint32_t(ty) * uint32_t(num_tiles_x) + uint32_t(tx);
    const uint32_t quad_bit = 1u << (((my & 1) << 1) | (mx & 1));
    const bool pack_mask = (gaussians.count < (1 << 28));

    const uint32_t range_start = tile_ranges[tile_id * 2 + 0];
    const uint32_t range_end = tile_ranges[tile_id * 2 + 1];

    const f3 t0 = make_f3(cam.t_w2c[0], cam.t_w2c[1], cam.t_w2c[2]);
    const f3 o_w = mul_mat3_t(cam.R_w2c, -t0);
    f3 d_w = {0.0f, 0.0f, 1.0f};
    if (inside) {
        const f3 d_cam = unproject_pixel_dir(cam, x, y);
        d_w = mul_mat3_t(cam.R_w2c, d_cam);
    }

    __shared__ SharedSplatRgbFast smem[kFwdBatchSize];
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

        if (surv_count == 0) {
            continue;
        }

        if (uint32_t(tid) < surv_count) {
            const int32_t sid = surv_sid[tid];
            const PrecompSplat ps = precomp_splats[sid];
            SharedSplatRgbFast& dst = smem[tid];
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
            dst.rgb[0] = ps.sh0_raw[0];
            dst.rgb[1] = ps.sh0_raw[1];
            dst.rgb[2] = ps.sh0_raw[2];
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
                const SharedSplatRgbFast& s = smem[j];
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

} // namespace

bool rasterize_forward(
    const CameraViewPod& cam,
    const GaussianViewPod& gaussians,
    ScratchAllocator scratch,
    const RasterForwardOut& out,
    RasterSavedState* saved_for_bwd,
    cudaStream_t stream) {
    if (cam.width <= 0 || cam.height <= 0 || cam.fx <= 0.0f || cam.fy <= 0.0f) {
        return false;
    }
    if (cam.model_id != 1 && cam.model_id != 5) {
        return false;
    }
    if (!scratch.allocate) {
        return false;
    }

    const int num_tiles_x = (cam.width + kTileSize - 1) / kTileSize;
    const int num_tiles_y = (cam.height + kTileSize - 1) / kTileSize;
    const int num_tiles = num_tiles_x * num_tiles_y;
    const size_t num_pixels = size_t(cam.width) * size_t(cam.height);
    const bool bg_is_image = out.bg_is_image && (out.bg_rgb != nullptr);

    const int num_micro_x = (cam.width + kMicroTile - 1) / kMicroTile;
    const int num_micro_y = (cam.height + kMicroTile - 1) / kMicroTile;

    const bool is_inference = (saved_for_bwd == nullptr);
    const bool need_normal = !is_inference || (out.normal_cam != nullptr);
    const bool bake_sb_per_splat = is_inference && !cam.has_rolling_shutter;

    if (gaussians.count <= 0) {
        float* final_T_out = nullptr;
        int32_t* last_contrib_out = nullptr;
        int32_t* median_contrib_out = nullptr;
        if (saved_for_bwd != nullptr) {
            SavedLayout layout = SavedLayout::compute(cam.width, cam.height, 0, bg_is_image);
            void* opaque = scratch.allocate(scratch.ctx, layout.total_bytes, 256);
            if (!opaque) {
                return false;
            }
            write_saved_meta_kernel<<<1, 1, 0, stream>>>(
                layout.meta(opaque), nullptr, nullptr, bg_is_image,
                out.bg_solid[0], out.bg_solid[1], out.bg_solid[2],
                gaussians.mip_filter);
            if (bg_is_image) {
                cudaMemcpyAsync(
                    layout.bg_copy(opaque), out.bg_rgb,
                    num_pixels * 3 * sizeof(float), cudaMemcpyDeviceToDevice, stream);
            }
            final_T_out = layout.final_T(opaque);
            last_contrib_out = layout.last_contrib(opaque);
            median_contrib_out = layout.median_contrib(opaque);
            saved_for_bwd->opaque = opaque;
            saved_for_bwd->opaque_bytes = layout.total_bytes;
            saved_for_bwd->visible_count = 0;
            saved_for_bwd->num_intersections = 0;
        }
        dim3 block(kTileSize, kTileSize);
        dim3 grid(num_tiles_x, num_tiles_y);
        fill_empty_forward_kernel<<<grid, block, 0, stream>>>(
            cam.width, cam.height, out, final_T_out, last_contrib_out, median_contrib_out);
        return cudaGetLastError() == cudaSuccess;
    }

    const int N = gaussians.count;
    const bool has_sb = (gaussians.num_sb_lobes > 0 && gaussians.sb_lobes != nullptr);
    uint32_t* tile_counts = alloc_scratch<uint32_t>(scratch, size_t(N) + 1);
    uint32_t* tile_offsets = alloc_scratch<uint32_t>(scratch, size_t(N) + 1);
    TileBbox* tile_bboxes = alloc_scratch<TileBbox>(scratch, size_t(N));
    TileEllipse* tile_ellipses = alloc_scratch<TileEllipse>(scratch, size_t(N));
    float* sort_depths = alloc_scratch<float>(scratch, size_t(N));
    int32_t* visible_count_dev = alloc_scratch<int32_t>(scratch, 1);
    PrecompSplat* precomp_splats = alloc_scratch<PrecompSplat>(scratch, size_t(N));
    PrecompSb* precomp_sb = (has_sb && !bake_sb_per_splat) ? alloc_scratch<PrecompSb>(scratch, size_t(N)) : nullptr;
    if (!tile_counts || !tile_offsets || !tile_bboxes || !tile_ellipses ||
        !sort_depths || !visible_count_dev || !precomp_splats || (has_sb && !bake_sb_per_splat && !precomp_sb)) {
        return false;
    }

    if (cudaMemsetAsync(visible_count_dev, 0, sizeof(int32_t), stream) != cudaSuccess) {
        return false;
    }
    if (cudaMemsetAsync(tile_counts + N, 0, sizeof(uint32_t), stream) != cudaSuccess) {
        return false;
    }

    const float max_theta = (cam.model_id == 5) ? fisheye_max_theta(cam.dist) : kPi;
    float sensor_max_theta = max_theta;
    if (cam.model_id == 5) {
        const float u_lo = -cam.cx / fmaxf(cam.fx, 1e-4f);
        const float u_hi = (float(cam.width) - cam.cx) / fmaxf(cam.fx, 1e-4f);
        const float v_lo = -cam.cy / fmaxf(cam.fy, 1e-4f);
        const float v_hi = (float(cam.height) - cam.cy) / fmaxf(cam.fy, 1e-4f);
        const float u_m = fmaxf(fabsf(u_lo), fabsf(u_hi));
        const float v_m = fmaxf(fabsf(v_lo), fabsf(v_hi));
        const float td_corner = sqrtf(u_m * u_m + v_m * v_m);
        float t = fminf(td_corner, max_theta);
        for (int it = 0; it < 12; ++it) {
            const float f = fisheye_theta_d(t, cam.dist) - td_corner;
            const float fp = fisheye_dtheta_d(t, cam.dist);
            if (fabsf(fp) < 1e-6f) break;
            t = fminf(fmaxf(t - f / fp, 0.0f), max_theta);
        }
        sensor_max_theta = t;
    }
    const int proj_blocks = (N + 255) / 256;
    project_count_kernel<<<proj_blocks, 256, 0, stream>>>(
        cam, gaussians, max_theta, sensor_max_theta, need_normal, bake_sb_per_splat,
        tile_counts, tile_bboxes, tile_ellipses, sort_depths, visible_count_dev,
        out.max_screen_share_accum, out.frame_screen_share, precomp_splats, precomp_sb);
    if (cudaGetLastError() != cudaSuccess) {
        return false;
    }

    size_t scan_temp_bytes = 0;
    if (cub::DeviceScan::ExclusiveSum(nullptr, scan_temp_bytes, tile_counts, tile_offsets, N + 1, stream) != cudaSuccess) {
        return false;
    }
    void* scan_temp = scratch.allocate(scratch.ctx, std::max<size_t>(scan_temp_bytes, 16), 256);
    if (!scan_temp) {
        return false;
    }
    if (cub::DeviceScan::ExclusiveSum(scan_temp, scan_temp_bytes, tile_counts, tile_offsets, N + 1, stream) != cudaSuccess) {
        return false;
    }

    uint32_t stack_isects_u = 0;
    uint32_t stack_vis_u = 0;
    uint32_t* read_isects = scratch.pinned_u32 ? &scratch.pinned_u32[0] : &stack_isects_u;
    uint32_t* read_vis = scratch.pinned_u32 ? &scratch.pinned_u32[1] : &stack_vis_u;
    if (cudaMemcpyAsync(read_isects, tile_offsets + N, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
        cudaMemcpyAsync(read_vis, visible_count_dev, sizeof(uint32_t), cudaMemcpyDeviceToHost, stream) != cudaSuccess ||
        cudaStreamSynchronize(stream) != cudaSuccess) {
        return false;
    }

    const int num_intersections = static_cast<int>(*read_isects);
    const int visible_count = static_cast<int>(static_cast<int32_t>(*read_vis));

    SavedLayout layout{};
    void* opaque = nullptr;
    uint32_t* tile_ranges = nullptr;
    int32_t* vals_out = nullptr;
    float* final_T_out = nullptr;
    int32_t* last_contrib_out = nullptr;
    int32_t* median_contrib_out = nullptr;

    if (saved_for_bwd != nullptr) {
        layout = SavedLayout::compute(cam.width, cam.height, num_intersections, bg_is_image);
        opaque = scratch.allocate(scratch.ctx, layout.total_bytes, 256);
        if (!opaque) {
            return false;
        }

        write_saved_meta_kernel<<<1, 1, 0, stream>>>(
            layout.meta(opaque), precomp_splats, precomp_sb, bg_is_image,
            out.bg_solid[0], out.bg_solid[1], out.bg_solid[2],
            gaussians.mip_filter);
        if (bg_is_image) {
            if (cudaMemcpyAsync(
                    layout.bg_copy(opaque), out.bg_rgb,
                    num_pixels * 3 * sizeof(float), cudaMemcpyDeviceToDevice, stream) != cudaSuccess) {
                return false;
            }
        }
        tile_ranges = layout.tile_ranges(opaque);
        vals_out = layout.sorted_ids(opaque);
        final_T_out = layout.final_T(opaque);
        last_contrib_out = layout.last_contrib(opaque);
        median_contrib_out = layout.median_contrib(opaque);
    }

    if (num_intersections == 0) {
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
            saved_for_bwd->visible_count = visible_count;
            saved_for_bwd->num_intersections = 0;
        }
        return cudaGetLastError() == cudaSuccess;
    }

    if (saved_for_bwd == nullptr) {
        tile_ranges = alloc_scratch<uint32_t>(scratch, size_t(num_tiles) * 2);
        vals_out = alloc_scratch<int32_t>(scratch, size_t(num_intersections));
        if (!tile_ranges || !vals_out) {
            return false;
        }
    }

    uint64_t* keys_in = alloc_scratch<uint64_t>(scratch, size_t(num_intersections));
    uint64_t* keys_out = alloc_scratch<uint64_t>(scratch, size_t(num_intersections));
    int32_t* vals_in = alloc_scratch<int32_t>(scratch, size_t(num_intersections));
    if (!keys_in || !keys_out || !vals_in) {
        return false;
    }

    emit_tile_keys_kernel<<<proj_blocks, 256, 0, stream>>>(
        N, num_tiles_x, uint32_t(num_tiles),
        tile_offsets, tile_counts, tile_bboxes, tile_ellipses, sort_depths, keys_in, vals_in);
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
    if (cudaGetLastError() != cudaSuccess) {
        return false;
    }

    dim3 block(kMicroTile, kMicroTile);
    dim3 grid(num_micro_x, num_micro_y);
    const bool use_rgb_fast =
        is_inference && !cam.has_rolling_shutter &&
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
            raster_forward_rgb_fast_kernel<true><<<grid, block, 0, stream>>>(
                cam, gaussians, num_tiles_x, tile_ranges, vals_out, precomp_splats, out);
        } else {
            raster_forward_rgb_fast_kernel<false><<<grid, block, 0, stream>>>(
                cam, gaussians, num_tiles_x, tile_ranges, vals_out, precomp_splats, out);
        }
    } else {
        raster_forward_kernel<<<grid, block, 0, stream>>>(
            cam, gaussians, num_tiles_x,
            tile_ranges, vals_out, precomp_splats, precomp_sb, out,
            final_T_out, last_contrib_out, median_contrib_out);
    }
    if (cudaGetLastError() != cudaSuccess) {
        return false;
    }

    if (saved_for_bwd) {
        saved_for_bwd->opaque = opaque;
        saved_for_bwd->opaque_bytes = layout.total_bytes;
        saved_for_bwd->visible_count = visible_count;
        saved_for_bwd->num_intersections = num_intersections;
    }
    return true;
}

} // namespace geosun::splat::raster
