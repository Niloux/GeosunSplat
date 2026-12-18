/* Copyright (c) 2026 Geosun. All rights reserved. */

#include "engine/losses/geometry_losses.hpp"

#include "base/cuda_check.hpp"
#include "engine/raster/raster_math.cuh"

#include <algorithm>
#include <cmath>
#include <vector>

namespace geosun::splat {
namespace {

using raster::detail::cross3;
using raster::detail::dot3;
using raster::detail::f3;
using raster::detail::generate_pixel_ray;
using raster::detail::len3;
using raster::detail::make_f3;
using raster::detail::mul_mat3;
using raster::detail::mul_mat3_t;
using raster::detail::so3_exp_vec;

constexpr float kPiF = 3.14159265358979323846f;

__device__ __forceinline__ float clampf(float x, float lo, float hi) {
  return fminf(fmaxf(x, lo), hi);
}

__device__ __forceinline__ int sup_coord(int px, int dim, int sup_dim) {
  if (sup_dim <= 0 || dim <= 0) return 0;
  int s = int((float(px) + 0.5f) * float(sup_dim) / float(dim));
  return max(0, min(sup_dim - 1, s));
}

__device__ __forceinline__ bool decode_depth_u16(
    uint16_t q, float d_min, float d_max, float& out_d) {
  if (q < 1311u || d_max <= d_min || d_max <= 0.0f) return false;
  const float u = float(q) / 65535.0f;
  const float t = clampf((u - 0.02f) / 0.98f, 0.0f, 1.0f);
  out_d = d_min + t * (d_max - d_min);
  return true;
}

__device__ __forceinline__ bool decode_oct16_normal(
    uint16_t code, float& nx, float& ny, float& nz) {
  if (code == 0u) return false;
  const uint32_t qx = code & 0xFFu;
  const uint32_t qy = (code >> 8) & 0xFFu;
  if (qx == 0u || qy == 0u) return false;

  float px = (float(qx - 1u) / 254.0f) * 2.0f - 1.0f;
  float py = (float(qy - 1u) / 254.0f) * 2.0f - 1.0f;
  const float pz = 1.0f - fabsf(px) - fabsf(py);
  if (pz < 0.0f) {
    const float rx = (1.0f - fabsf(py)) * (px >= 0.0f ? 1.0f : -1.0f);
    const float ry = (1.0f - fabsf(px)) * (py >= 0.0f ? 1.0f : -1.0f);
    px = rx;
    py = ry;
  }
  const float inv_len = rsqrtf(px * px + py * py + pz * pz + 1e-12f);
  nx = px * inv_len;
  ny = py * inv_len;
  nz = pz * inv_len;
  return true;
}

__device__ __forceinline__ float sample_luma(
    const float* __restrict__ gt_rgb, int x, int y, int W, int H, int hw) {
  const int cx = max(0, min(W - 1, x));
  const int cy = max(0, min(H - 1, y));
  const int p = cy * W + cx;
  return 0.299f * gt_rgb[0 * hw + p] +
         0.587f * gt_rgb[1 * hw + p] +
         0.114f * gt_rgb[2 * hw + p];
}

// 3x3 luminance Sobel gradient magnitude normalized to [0, 1] (0 when gt_rgb == nullptr).
__device__ __forceinline__ float rgb_sobel_grad_mag(
    const float* __restrict__ gt_rgb, int x, int y, int W, int H, int hw) {
  if (gt_rgb == nullptr) return 0.0f;
  const float l00 = sample_luma(gt_rgb, x - 1, y - 1, W, H, hw);
  const float l10 = sample_luma(gt_rgb, x,     y - 1, W, H, hw);
  const float l20 = sample_luma(gt_rgb, x + 1, y - 1, W, H, hw);
  const float l01 = sample_luma(gt_rgb, x - 1, y,     W, H, hw);
  const float l21 = sample_luma(gt_rgb, x + 1, y,     W, H, hw);
  const float l02 = sample_luma(gt_rgb, x - 1, y + 1, W, H, hw);
  const float l12 = sample_luma(gt_rgb, x,     y + 1, W, H, hw);
  const float l22 = sample_luma(gt_rgb, x + 1, y + 1, W, H, hw);
  const float gx = (-l00 + l20 - 2.0f * l01 + 2.0f * l21 - l02 + l22) * 0.25f;
  const float gy = (-l00 - 2.0f * l10 - l20 + l02 + 2.0f * l12 + l22) * 0.25f;
  return fminf(sqrtf(gx * gx + gy * gy), 1.0f);
}

// Unit-curvature redescending Cauchy M-estimator:
//   rho_c(e) = (c^2 / 2) * ln(1 + (e / c)^2)
//   psi_c(e) = e / (1 + (e / c)^2)
__device__ __forceinline__ float cauchy_loss_grad(float e, float c, float& out_psi) {
  const float cs = fmaxf(c, 1e-4f);
  const float u = e / cs;
  const float u2 = u * u;
  out_psi = e / (1.0f + u2);
  return 0.5f * cs * cs * log1pf(u2);
}

// Sparse 3x3 jump check: ignores empty (0) and out-of-bounds neighbors so isolated
// observed LAS/SfM anchors survive; counts coherent non-zero neighbors for free_space.
__device__ __forceinline__ bool check_sparse_depth_neighborhood(
    int sx, int sy, int sup_W, int sup_H,
    float d_obs, float d_min, float d_max,
    const uint16_t* __restrict__ depth_u16,
    int& out_n_coh, float& out_d_min_nbr) {
  bool is_edge = false;
  int n_coh = 0;
  float mn = d_obs;
  const float edge_tol = fmaxf(0.05f, 0.05f * d_obs);
  for (int oy = -1; oy <= 1; ++oy) {
    const int ny = sy + oy;
    if (ny < 0 || ny >= sup_H) continue;
    for (int ox = -1; ox <= 1; ++ox) {
      if (ox == 0 && oy == 0) continue;
      const int nx = sx + ox;
      if (nx < 0 || nx >= sup_W) continue;
      float d_n = 0.0f;
      if (!decode_depth_u16(depth_u16[ny * sup_W + nx], d_min, d_max, d_n)) {
        continue;
      }
      if (fabsf(d_n - d_obs) > edge_tol) {
        is_edge = true;
      } else {
        ++n_coh;
        mn = fminf(mn, d_n);
      }
    }
  }
  out_n_coh = n_coh;
  out_d_min_nbr = mn;
  return is_edge;
}

__device__ __forceinline__ float pixel_rs_time(
    const raster::CameraViewPod& cam, int x, int y) {
  if (!cam.has_rolling_shutter) return 0.0f;
  const float s_raw = cam.rs_readout_rows
                          ? (((float(y) + 0.5f) - 0.5f * float(cam.height)) / float(cam.height))
                          : (((float(x) + 0.5f) - 0.5f * float(cam.width)) / float(cam.width));
  return clampf(s_raw, -0.5f, 0.5f);
}

// Pass 1:
//   - Layer 1: sparse observed log-Cauchy depth (expected_depth value_only + median_depth)
//              + early ray-only free_space map (n_coh >= 2, 8%->35% fade)
//   - Layer 2a: decoupled external camera-space normal -> rendered splat normal n_r
//   - Layer 3b: rendered-depth-smooth saturated depth distortion + mean-median consistency
//   - MRNF geometry error map (decoupled Solid normal defect + sparse depth defect)
__global__ void geometry_loss_kernel(
    int iter,
    int W, int H,
    int sup_W, int sup_H,
    float d_min, float d_max,
    float depth_sched,
    float fs_sched,
    float norm_sched,
    float dist_sched,
    GeometryLossConfig cfg,
    const float* __restrict__ gt_rgb,
    const float* __restrict__ alpha,
    const float* __restrict__ expected_depth,
    const float* __restrict__ median_depth,
    const float* __restrict__ depth_m2,
    const float* __restrict__ normal_cam,
    const float* __restrict__ roi_weight,
    const float* __restrict__ valid_count_dev,
    const uint8_t* __restrict__ mask_band,
    const uint16_t* __restrict__ depth_u16,
    const uint16_t* __restrict__ normal_oct16,
    float* __restrict__ v_alpha,
    float* __restrict__ v_depth_coupled,
    float* __restrict__ v_depth_value_only,
    float* __restrict__ v_median_depth,
    float* __restrict__ v_depth_m2,
    float* __restrict__ v_normal_cam_value_only,
    float* __restrict__ free_space_limit,
    float* __restrict__ free_space_weight_map,
    float* __restrict__ pixel_error_map,
    float* __restrict__ scalar_accum) {
  __shared__ float s_l[4][256];
  const int tid = threadIdx.y * blockDim.x + threadIdx.x;
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;

  float l_depth = 0.0f;
  const float l_fs = 0.0f;  // Pixel-level non-redescending free_space log pull deleted in Route B
  float l_norm = 0.0f;
  float l_dist = 0.0f;

  if (x < W && y < H) {
    const int idx = y * W + x;
    const int hw = W * H;
    const float inv_norm =
        (valid_count_dev != nullptr) ? (1.0f / fmaxf(*valid_count_dev, 1.0f)) : (1.0f / float(hw));

    float v_dc = 0.0f;
    float v_dv = 0.0f;
    float v_med = 0.0f;
    float v_dm2 = 0.0f;
    float v_n0 = 0.0f, v_n1 = 0.0f, v_n2 = 0.0f;
    float fs_lim = 0.0f;
    float fs_w_eff = 0.0f;
    float geom_err = 0.0f;

    const uint8_t band =
        (cfg.use_mask && mask_band) ? mask_band[idx] : static_cast<uint8_t>(MaskBand::Solid);
    const bool is_ignore = (band == static_cast<uint8_t>(MaskBand::Ignore));
    const bool is_sky = (band == static_cast<uint8_t>(MaskBand::Sky));
    const bool is_solid = (band == static_cast<uint8_t>(MaskBand::Solid));

    const float a = alpha ? alpha[idx] : 1.0f;
    const float ed = expected_depth ? expected_depth[idx] : 0.0f;
    const float roi_w = roi_weight ? roi_weight[idx] : 1.0f;

    const int sx = sup_coord(x, W, sup_W);
    const int sy = sup_coord(y, H, sup_H);

    // RGB Sobel edge gate (computed once for foreground pixels)
    float w_edge = 1.0f;
    if (!is_ignore && !is_sky && gt_rgb != nullptr && cfg.edge_beta > 0.0f) {
      const float grad_mag = rgb_sobel_grad_mag(gt_rgb, x, y, W, H, hw);
      w_edge = expf(-cfg.edge_beta * grad_mag);
    }

    // ------------------------------------------------------------------
    // Layer 1: Sparse observed LAS/SfM log-Cauchy depth + ray-only free_space
    // ------------------------------------------------------------------
    if (!is_ignore && !is_sky && depth_u16 && sup_W > 0 && sup_H > 0) {
      float d_obs = 0.0f;
      if (decode_depth_u16(depth_u16[sy * sup_W + sx], d_min, d_max, d_obs)) {
        int n_coh = 0;
        float d_min_nbr = d_obs;
        const bool is_depth_edge = check_sparse_depth_neighborhood(
            sx, sy, sup_W, sup_H, d_obs, d_min, d_max, depth_u16, n_coh, d_min_nbr);

        // Early ray-only free_space map (requires >= 2 consistent non-zero LAS neighbors)
        if (is_solid && !is_depth_edge && n_coh >= 2 &&
            cfg.free_space_weight > 0.0f && fs_sched > 0.0f && roi_w > 0.0f) {
          fs_lim = fmaxf(0.05f, d_min_nbr - fmaxf(0.08f, 0.05f * d_min_nbr));
          fs_w_eff = cfg.free_space_weight * fs_sched * roi_w * inv_norm;
        }

        if (!is_depth_edge && cfg.use_depth_loss && cfg.depth_loss_weight > 0.0f &&
            depth_sched > 0.0f && roi_w > 0.0f && a > 0.05f) {
          const float a_safe = fmaxf(a, 1e-4f);
          const float d_pred = ed / a_safe;
          const float d_safe = fmaxf(d_pred, 1e-3f);
          const float log_d_obs = logf(fmaxf(d_obs, 1e-3f));
          const float r = logf(d_safe) - log_d_obs;

          // MRNF sparse depth defect
          if (pixel_error_map != nullptr && is_solid &&
              iter >= cfg.normal_start_iter && a >= 0.50f &&
              cfg.depth_error_map_weight > 0.0f) {
            const float err_map_db = fmaxf(0.030f / fmaxf(d_obs, 0.25f), 0.020f);
            const float d_exc = fmaxf(0.0f, fabsf(r) - err_map_db);
            if (d_exc > 0.0f) {
              geom_err += cfg.depth_error_map_weight * sqrtf(depth_sched) * fminf(d_exc, 0.15f);
            }
          }

          const float base_w = cfg.depth_loss_weight * depth_sched * w_edge * roi_w * inv_norm;
          const float deadband = fmaxf(0.020f / fmaxf(d_obs, 0.25f), 0.010f);

          // Deadzoned log-Cauchy on expected_depth
          float e_exp = 0.0f;
          if (r > deadband) e_exp = r - deadband;
          else if (r < -deadband) e_exp = r + deadband;
          if (e_exp != 0.0f) {
            float psi = 0.0f;
            const float rho = cauchy_loss_grad(e_exp, cfg.depth_cauchy_scale, psi);
            const float w_exp = 0.10f * base_w;
            l_depth += w_exp * rho;
            const float g_dpred = (d_pred > 1e-3f) ? (w_exp * psi / d_safe) : 0.0f;
            if (cfg.value_only_geometry_grad) {
              v_dv += g_dpred / a_safe;
            } else {
              v_dc += g_dpred / a_safe;
              if (v_alpha) v_alpha[idx] += -g_dpred * (d_pred / a_safe);
            }
          }

          // Deadzoned log-Cauchy on median_depth
          if (median_depth && iter >= cfg.normal_start_iter && a > 0.50f) {
            const float dm_raw = median_depth[idx];
            if (dm_raw > 1e-3f) {
              const float rm = logf(dm_raw) - log_d_obs;
              float e_med = 0.0f;
              if (rm > deadband) e_med = rm - deadband;
              else if (rm < -deadband) e_med = rm + deadband;
              if (e_med != 0.0f) {
                float psi_m = 0.0f;
                const float rho_m = cauchy_loss_grad(e_med, cfg.depth_cauchy_scale, psi_m);
                const float w_med = 0.08f * base_w;
                l_depth += w_med * rho_m;
                v_med += w_med * psi_m / dm_raw;
              }
            }
          }
        }
      }
    }

    // ------------------------------------------------------------------
    // Layer 2a: Decoupled external camera-space normal -> splat normal n_r
    //           (completely independent of depth_u16!)
    // ------------------------------------------------------------------
    if (!is_ignore && !is_sky &&
        cfg.use_normal_loss && cfg.normal_loss_weight > 0.0f && norm_sched > 0.0f &&
        roi_w > 0.0f && normal_cam && normal_oct16 && sup_W > 0 && sup_H > 0 && a >= 0.50f) {
      float gx, gy, gz;
      if (decode_oct16_normal(normal_oct16[sy * sup_W + sx], gx, gy, gz)) {
        const float px = normal_cam[0 * hw + idx];
        const float py = normal_cam[1 * hw + idx];
        const float pz = normal_cam[2 * hw + idx];
        const float norm_sq = px * px + py * py + pz * pz;
        if (norm_sq > 1e-8f) {
          const float inv_len = rsqrtf(norm_sq);
          const float nx = px * inv_len;
          const float ny = py * inv_len;
          const float nz = pz * inv_len;
          const float dot_ng = nx * gx + ny * gy + nz * gz;
          const float band_scale = is_solid ? 1.0f : cfg.transition_normal_scale;
          const float w_n = cfg.normal_loss_weight * norm_sched * band_scale *
                            sqrtf(w_edge) * roi_w * inv_norm;
          l_norm += w_n * (1.0f - dot_ng);

          v_n0 = -w_n * (gx - dot_ng * nx) * inv_len;
          v_n1 = -w_n * (gy - dot_ng * ny) * inv_len;
          v_n2 = -w_n * (gz - dot_ng * nz) * inv_len;

          // MRNF decoupled Solid normal defect (works inside LAS holes too!)
          if (pixel_error_map != nullptr && is_solid && cfg.normal_error_map_weight > 0.0f) {
            const float n_err = clampf(1.0f - dot_ng, 0.0f, 1.0f);
            const float n_exc = fmaxf(0.0f, n_err - cfg.normal_error_map_deadband);
            if (n_exc > 0.0f) {
              geom_err += cfg.normal_error_map_weight * n_exc;
            }
          }
        }
      }
    }

    // ------------------------------------------------------------------
    // Layer 3b: Rendered-depth-smooth saturated depth distortion + mean-median
    //           (completely independent of depth_u16; active inside LAS holes!)
    // ------------------------------------------------------------------
    if (!is_ignore && !is_sky &&
        cfg.depth_distortion_weight > 0.0f && dist_sched > 0.0f && roi_w > 0.0f &&
        depth_m2 && expected_depth && a >= cfg.distortion_alpha_floor && ed > 1e-3f) {
      const float d_c = ed / a;
      const float d_tol = 0.06f * fmaxf(d_c, 0.1f);
      bool rendered_jump = false;
      for (int oy = -1; oy <= 1 && !rendered_jump; ++oy) {
        const int ny = y + oy;
        if (ny < 0 || ny >= H) continue;
        for (int ox = -1; ox <= 1; ++ox) {
          if (ox == 0 && oy == 0) continue;
          const int nx = x + ox;
          if (nx < 0 || nx >= W) continue;
          const int nidx = ny * W + nx;
          const float an = alpha ? alpha[nidx] : 1.0f;
          if (an < 0.50f) continue;
          const float edn = expected_depth[nidx];
          if (edn <= 1e-3f) continue;
          const float dn = edn / an;
          if (fabsf(dn - d_c) > d_tol) {
            rendered_jump = true;
            break;
          }
        }
      }

      if (!rendered_jump) {
        const float band_dist = is_solid ? 1.0f : cfg.transition_distortion_scale;
        const float m2 = depth_m2[idx];
        const float num = fmaxf(0.0f, m2 * a - ed * ed);
        const float den = ed * ed + 1e-4f * a * a;
        const float ratio = num / den;
        const float sat_s = fmaxf(cfg.distortion_saturation, 1e-4f);
        const float sat = (sat_s * ratio) / (sat_s + ratio);
        const float dsat_dratio = (sat_s / (sat_s + ratio)) * (sat_s / (sat_s + ratio));
        const float w_dist = 6.0f * cfg.depth_distortion_weight * dist_sched * band_dist * roi_w * inv_norm;
        l_dist += w_dist * sat;

        if (num > 0.0f) {
          const float w_eff = w_dist * dsat_dratio;
          v_dm2 += w_eff * (a / den);
          const float inv_den2 = 1.0f / (den * den);
          v_dc += w_eff * (-2.0f * ed * (den + num) * inv_den2);
          if (v_alpha) {
            v_alpha[idx] += w_eff * ((m2 * den - num * (2e-4f * a)) * inv_den2);
          }
        }

        // Mean-median ray consistency
        if (median_depth) {
          const float dm = median_depth[idx];
          if (dm > 1e-3f) {
            const float d_mean = ed / a;
            const float sigma = fmaxf(0.05f * dm, 0.02f);
            const float u = (d_mean - dm) / sigma;
            const float w_mm = 1.5f * cfg.depth_distortion_weight * dist_sched * band_dist * roi_w * inv_norm;
            const float log_t = log1pf(u * u);
            l_dist += w_mm * log_t;
            const float dloss_du = w_mm * (2.0f * u) / (1.0f + u * u);
            const float dloss_dmean = dloss_du / sigma;
            v_dc += dloss_dmean / a;
            if (v_alpha) {
              v_alpha[idx] += -dloss_dmean * (d_mean / a);
            }
            const float dsigma_ddm = (0.05f * dm > 0.02f) ? 0.05f : 0.0f;
            const float du_ddm = (-1.0f / sigma) - u * (dsigma_ddm / sigma);
            v_med += dloss_du * du_ddm;
          }
        }
      }
    }

    if (free_space_limit) free_space_limit[idx] = fs_lim;
    if (free_space_weight_map) free_space_weight_map[idx] = fs_w_eff;
    if (v_depth_coupled) v_depth_coupled[idx] = v_dc;
    if (v_depth_value_only) v_depth_value_only[idx] = v_dv;
    if (v_median_depth) v_median_depth[idx] = v_med;
    if (v_depth_m2) v_depth_m2[idx] = v_dm2;
    if (v_normal_cam_value_only) {
      v_normal_cam_value_only[0 * hw + idx] = v_n0;
      v_normal_cam_value_only[1 * hw + idx] = v_n1;
      v_normal_cam_value_only[2 * hw + idx] = v_n2;
    }
    if (pixel_error_map != nullptr && geom_err > 0.0f) {
      pixel_error_map[idx] += roi_w * geom_err;
    }
  }

  if (scalar_accum) {
    s_l[0][tid] = l_depth;
    s_l[1][tid] = l_fs;
    s_l[2][tid] = l_norm;
    s_l[3][tid] = l_dist;
    __syncthreads();

    for (int stride = 128; stride > 0; stride >>= 1) {
      if (tid < stride) {
        for (int k = 0; k < 4; ++k) s_l[k][tid] += s_l[k][tid + stride];
      }
      __syncthreads();
    }
    if (tid == 0) {
      for (int k = 0; k < 4; ++k) {
        if (s_l[k][0] != 0.0f) atomicAdd(&scalar_accum[k], s_l[k][0]);
      }
    }
  }
}

// Compute camera-space ray depth normal n_d from 4 stencil endpoints around (x, y) at stride s.
// Returns false on degenerate / grazing / back-facing stencils.
__device__ __forceinline__ bool compute_ray_depth_normal(
    const raster::CameraViewPod& cam,
    const f3& rs_d_w,
    const f3& rs_w,
    float s0, float sL, float sR, float sU, float sD,
    float d0, float dL, float dR, float dU, float dD,
    const f3& dw0, const f3& dwL, const f3& dwR, const f3& dwU, const f3& dwD,
    f3& out_tu, f3& out_tv, float& out_n_len, f3& out_nd_w, f3& out_nd_cam) {
  const float inv_d0 = 1.0f / d0;
  const f3 pL = ((sL - s0) * rs_d_w + dL * dwL) * inv_d0;
  const f3 pR = ((sR - s0) * rs_d_w + dR * dwR) * inv_d0;
  const f3 pU = ((sU - s0) * rs_d_w + dU * dwU) * inv_d0;
  const f3 pD = ((sD - s0) * rs_d_w + dD * dwD) * inv_d0;

  const f3 tu = pR - pL;
  const f3 tv = pD - pU;
  const f3 n_tilde = cross3(tv, tu);
  const float n_len2 = dot3(n_tilde, n_tilde);
  if (!(n_len2 > 1e-14f) || !isfinite(n_len2)) return false;
  const float n_len = sqrtf(n_len2);
  if (dot3(n_tilde, dw0) >= -0.10f * n_len) return false;

  const f3 nd_w = n_tilde * (1.0f / n_len);
  f3 nd_cam = mul_mat3(cam.R_w2c, nd_w);
  if (cam.has_rolling_shutter && s0 != 0.0f) {
    nd_cam = so3_exp_vec(s0 * rs_w, nd_cam);
  }
  out_tu = tu;
  out_tv = tv;
  out_n_len = n_len;
  out_nd_w = nd_w;
  out_nd_cam = nd_cam;
  return true;
}

// Pass 2: Native fisheye / SO(3) rolling-shutter ray-space depth normal loop.
//   - Cooperative 24x24 shared-memory tile (16x16 block + 4-pixel halo) reduces
//     unprojection calls by 4x and coalesces depth/alpha loads.
//   - Layer 2b: dual-scale (s=1,4) angular-baseline-normalized n_d^exp <-> n_gt (value_only).
//   - Layer 2c: intrinsic n_r <-> sg(n_d^med) alignment (s=1).
__global__ void depth_normal_loss_kernel(
    int W, int H,
    int sup_W, int sup_H,
    float norm_sched,
    float nc_sched,
    bool run_2b,
    bool run_2c,
    GeometryLossConfig cfg,
    raster::CameraViewPod cam,
    const float* __restrict__ gt_rgb,
    const float* __restrict__ alpha,
    const float* __restrict__ expected_depth,
    const float* __restrict__ median_depth,
    const float* __restrict__ normal_cam,
    const float* __restrict__ roi_weight,
    const float* __restrict__ valid_count_dev,
    const uint8_t* __restrict__ mask_band,
    const uint16_t* __restrict__ normal_oct16,
    float* __restrict__ v_depth_value_only,
    float* __restrict__ v_normal_cam_value_only,
    float* __restrict__ scalar_accum) {
  constexpr int kPad = 4;
  constexpr int kTile = 16 + 2 * kPad;  // 24
  constexpr int kTileArea = kTile * kTile;  // 576

  __shared__ float s_dw[kTileArea][3];
  __shared__ float s_dexp[kTileArea];
  __shared__ float s_dmed[kTileArea];
  __shared__ float s_alpha[kTileArea];
  __shared__ float s_l_norm[256];

  const int tid = threadIdx.y * blockDim.x + threadIdx.x;
  const int bx = blockIdx.x * 16;
  const int by = blockIdx.y * 16;

  // Cooperative tile load (576 slots across 256 threads = 2.25 pixels/thread)
  for (int k = tid; k < kTileArea; k += 256) {
    const int lx = k % kTile;
    const int ly = k / kTile;
    const int gx = bx + lx - kPad;
    const int gy = by + ly - kPad;

    float d_exp_val = 0.0f;
    float d_med_val = 0.0f;
    float a_val = 0.0f;
    f3 dw = {0.0f, 0.0f, 1.0f};

    if (gx >= 0 && gx < W && gy >= 0 && gy < H) {
      const int gidx = gy * W + gx;
      const uint8_t band =
          (cfg.use_mask && mask_band) ? mask_band[gidx] : static_cast<uint8_t>(MaskBand::Solid);
      if (band == static_cast<uint8_t>(MaskBand::Solid)) {
        const float a = alpha ? alpha[gidx] : 1.0f;
        if (a >= 0.85f) {
          a_val = a;
          f3 o_tmp;
          generate_pixel_ray(cam, gx, gy, o_tmp, dw);
          if (run_2b && expected_depth != nullptr) {
            const float d = expected_depth[gidx] / a;
            if (d > 1e-3f && isfinite(d)) d_exp_val = d;
          }
          if (run_2c && median_depth != nullptr) {
            const float dm = median_depth[gidx];
            if (dm > 1e-3f && isfinite(dm)) d_med_val = dm;
          }
        }
      }
    }

    s_dw[k][0] = dw.x;
    s_dw[k][1] = dw.y;
    s_dw[k][2] = dw.z;
    s_dexp[k] = d_exp_val;
    s_dmed[k] = d_med_val;
    s_alpha[k] = a_val;
  }
  __syncthreads();

  const int x = bx + threadIdx.x;
  const int y = by + threadIdx.y;
  float l_norm_add = 0.0f;

  if (x < W && y < H) {
    const int idx0 = y * W + x;
    const int hw = W * H;
    const int tx = threadIdx.x + kPad;
    const int ty = threadIdx.y + kPad;
    const int c_slot = ty * kTile + tx;

    const float d0_exp = s_dexp[c_slot];
    const float d0_med = s_dmed[c_slot];
    const float roi_w = roi_weight ? roi_weight[idx0] : 1.0f;

    if (roi_w > 0.0f && (d0_exp > 0.0f || d0_med > 0.0f)) {
      const float inv_norm =
          (valid_count_dev != nullptr) ? (1.0f / fmaxf(*valid_count_dev, 1.0f)) : (1.0f / float(hw));
      const float grad_mag = (gt_rgb != nullptr) ? rgb_sobel_grad_mag(gt_rgb, x, y, W, H, hw) : 0.0f;
      const f3 dw0 = make_f3(s_dw[c_slot][0], s_dw[c_slot][1], s_dw[c_slot][2]);
      const float s0 = pixel_rs_time(cam, x, y);
      const f3 rs_w = make_f3(cam.rs_rot[0], cam.rs_rot[1], cam.rs_rot[2]);
      const f3 rs_d_w = cam.has_rolling_shutter
                            ? mul_mat3_t(cam.R_w2c, make_f3(cam.rs_trans[0], cam.rs_trans[1], cam.rs_trans[2]))
                            : make_f3(0.0f, 0.0f, 0.0f);

      // ----------------------------------------------------------------
      // Layer 2b: Dual-scale (s=1, 4) n_d^exp <-> n_gt (value_only)
      // ----------------------------------------------------------------
      if (run_2b && d0_exp > 0.0f) {
        const int sx0 = sup_coord(x, W, sup_W);
        const int sy0 = sup_coord(y, H, sup_H);
        f3 n_gt0{};
        if (decode_oct16_normal(normal_oct16[sy0 * sup_W + sx0], n_gt0.x, n_gt0.y, n_gt0.z)) {
          const float w_edge = (cfg.edge_beta > 0.0f) ? expf(-cfg.edge_beta * grad_mag) : 1.0f;
          constexpr float kCn = 0.25f;
          const int strides[2] = {1, 4};
          const float gammas[2] = {0.50f, 0.50f};
          const float jump_rels[2] = {0.06f, 0.12f};

#pragma unroll
          for (int si = 0; si < 2; ++si) {
            const int s = strides[si];
            if (x - s < 0 || x + s >= W || y - s < 0 || y + s >= H) continue;

            const int slotL = c_slot - s;
            const int slotR = c_slot + s;
            const int slotU = c_slot - s * kTile;
            const int slotD = c_slot + s * kTile;

            const float dL = s_dexp[slotL];
            const float dR = s_dexp[slotR];
            const float dU = s_dexp[slotU];
            const float dD = s_dexp[slotD];
            if (!(dL > 0.0f && dR > 0.0f && dU > 0.0f && dD > 0.0f)) continue;

            const float tol = jump_rels[si] * fmaxf(d0_exp, 0.1f);
            if (fabsf(dL - d0_exp) > tol || fabsf(dR - d0_exp) > tol ||
                fabsf(dU - d0_exp) > tol || fabsf(dD - d0_exp) > tol) {
              continue;
            }

            // Crease check on prior normal at the 4 endpoints (dot >= 0.88)
            auto prior_ok = [&](int px, int py, float min_dot) -> bool {
              const int sxq = sup_coord(px, W, sup_W);
              const int syq = sup_coord(py, H, sup_H);
              f3 nq{};
              if (!decode_oct16_normal(normal_oct16[syq * sup_W + sxq], nq.x, nq.y, nq.z)) {
                return false;
              }
              return dot3(n_gt0, nq) >= min_dot;
            };
            if (!prior_ok(x - s, y, 0.88f) || !prior_ok(x + s, y, 0.88f) ||
                !prior_ok(x, y - s, 0.88f) || !prior_ok(x, y + s, 0.88f)) {
              continue;
            }

            // For s = 4, also verify the 4 midpoints (x+-2, y), (x, y+-2) are Solid,
            // continuous in depth (<= 8%), and continuous in prior normal (dot >= 0.90)
            if (s == 4) {
              const float dmL = s_dexp[c_slot - 2];
              const float dmR = s_dexp[c_slot + 2];
              const float dmU = s_dexp[c_slot - 2 * kTile];
              const float dmD = s_dexp[c_slot + 2 * kTile];
              const float tol_mid = 0.08f * fmaxf(d0_exp, 0.1f);
              if (!(dmL > 0.0f && dmR > 0.0f && dmU > 0.0f && dmD > 0.0f)) continue;
              if (fabsf(dmL - d0_exp) > tol_mid || fabsf(dmR - d0_exp) > tol_mid ||
                  fabsf(dmU - d0_exp) > tol_mid || fabsf(dmD - d0_exp) > tol_mid) {
                continue;
              }
              if (!prior_ok(x - 2, y, 0.90f) || !prior_ok(x + 2, y, 0.90f) ||
                  !prior_ok(x, y - 2, 0.90f) || !prior_ok(x, y + 2, 0.90f)) {
                continue;
              }
            }

            const f3 dwL = make_f3(s_dw[slotL][0], s_dw[slotL][1], s_dw[slotL][2]);
            const f3 dwR = make_f3(s_dw[slotR][0], s_dw[slotR][1], s_dw[slotR][2]);
            const f3 dwU = make_f3(s_dw[slotU][0], s_dw[slotU][1], s_dw[slotU][2]);
            const f3 dwD = make_f3(s_dw[slotD][0], s_dw[slotD][1], s_dw[slotD][2]);

            const float sL = pixel_rs_time(cam, x - s, y);
            const float sR = pixel_rs_time(cam, x + s, y);
            const float sU = pixel_rs_time(cam, x, y - s);
            const float sD = pixel_rs_time(cam, x, y + s);

            f3 tu, tv, nd_w, nd_cam;
            float n_len = 0.0f;
            if (!compute_ray_depth_normal(
                    cam, rs_d_w, rs_w,
                    s0, sL, sR, sU, sD,
                    d0_exp, dL, dR, dU, dD,
                    dw0, dwL, dwR, dwU, dwD,
                    tu, tv, n_len, nd_w, nd_cam)) {
              continue;
            }

            const float alpha_bar = 0.5f * (len3(dwR - dwL) + len3(dwD - dwU));
            const float w_base =
                cfg.depth_normal_weight * gammas[si] * norm_sched * w_edge * roi_w * inv_norm;
            const float w_eff = alpha_bar * w_base;

            const float dot_nd = dot3(nd_cam, n_gt0);
            const float u = fmaxf(0.0f, 1.0f - dot_nd);
            l_norm_add += w_eff * kCn * log1pf(u / kCn);

            const float scale_g = -(w_eff * kCn) / (kCn + u);
            const f3 g_cam = scale_g * n_gt0;
            const f3 g_cam0 = (cam.has_rolling_shutter && s0 != 0.0f)
                                  ? so3_exp_vec((-s0) * rs_w, g_cam)
                                  : g_cam;
            const f3 g_w = mul_mat3_t(cam.R_w2c, g_cam0);
            const f3 g_ntilde = (g_w - dot3(g_w, nd_w) * nd_w) * (1.0f / n_len);
            const f3 g_tu = cross3(g_ntilde, tv);
            const f3 g_tv = cross3(tu, g_ntilde);

            const float inv_d0 = 1.0f / d0_exp;
            const float g_max = 4.0f * w_base / fmaxf(d0_exp, 0.25f);
            const float gR = clampf(+dot3(g_tu, dwR) * inv_d0, -g_max, g_max);
            const float gL = clampf(-dot3(g_tu, dwL) * inv_d0, -g_max, g_max);
            const float gD = clampf(+dot3(g_tv, dwD) * inv_d0, -g_max, g_max);
            const float gU = clampf(-dot3(g_tv, dwU) * inv_d0, -g_max, g_max);

            atomicAdd(&v_depth_value_only[idx0 + s], gR / s_alpha[slotR]);
            atomicAdd(&v_depth_value_only[idx0 - s], gL / s_alpha[slotL]);
            atomicAdd(&v_depth_value_only[idx0 + s * W], gD / s_alpha[slotD]);
            atomicAdd(&v_depth_value_only[idx0 - s * W], gU / s_alpha[slotU]);
          }
        }
      }

      // ----------------------------------------------------------------
      // Layer 2c: Intrinsic normal consistency n_r <-> sg(n_d^med) (s=1)
      // ----------------------------------------------------------------
      if (run_2c && d0_med > 0.0f && x >= 1 && x + 1 < W && y >= 1 && y + 1 < H) {
        const int slotL = c_slot - 1;
        const int slotR = c_slot + 1;
        const int slotU = c_slot - kTile;
        const int slotD = c_slot + kTile;

        const float dL = s_dmed[slotL];
        const float dR = s_dmed[slotR];
        const float dU = s_dmed[slotU];
        const float dD = s_dmed[slotD];
        const float tol = 0.06f * fmaxf(d0_med, 0.1f);
        if (dL > 0.0f && dR > 0.0f && dU > 0.0f && dD > 0.0f &&
            fabsf(dL - d0_med) <= tol && fabsf(dR - d0_med) <= tol &&
            fabsf(dU - d0_med) <= tol && fabsf(dD - d0_med) <= tol) {
          const f3 dwL = make_f3(s_dw[slotL][0], s_dw[slotL][1], s_dw[slotL][2]);
          const f3 dwR = make_f3(s_dw[slotR][0], s_dw[slotR][1], s_dw[slotR][2]);
          const f3 dwU = make_f3(s_dw[slotU][0], s_dw[slotU][1], s_dw[slotU][2]);
          const f3 dwD = make_f3(s_dw[slotD][0], s_dw[slotD][1], s_dw[slotD][2]);

          const float sL = pixel_rs_time(cam, x - 1, y);
          const float sR = pixel_rs_time(cam, x + 1, y);
          const float sU = pixel_rs_time(cam, x, y - 1);
          const float sD = pixel_rs_time(cam, x, y + 1);

          f3 tu, tv, nd_w, nd_med_cam;
          float n_len = 0.0f;
          if (compute_ray_depth_normal(
                  cam, rs_d_w, rs_w,
                  s0, sL, sR, sU, sD,
                  d0_med, dL, dR, dU, dD,
                  dw0, dwL, dwR, dwU, dwD,
                  tu, tv, n_len, nd_w, nd_med_cam)) {
            const float px = normal_cam[0 * hw + idx0];
            const float py = normal_cam[1 * hw + idx0];
            const float pz = normal_cam[2 * hw + idx0];
            const float norm_sq = px * px + py * py + pz * pz;
            if (norm_sq > 1e-8f) {
              const float inv_nr = rsqrtf(norm_sq);
              const float nx = px * inv_nr;
              const float ny = py * inv_nr;
              const float nz = pz * inv_nr;
              const float dot_nc = nx * nd_med_cam.x + ny * nd_med_cam.y + nz * nd_med_cam.z;
              const float w_edge_mild =
                  (cfg.edge_beta > 0.0f) ? expf(-0.5f * cfg.edge_beta * grad_mag) : 1.0f;
              const float w_nc =
                  cfg.normal_consistency_weight * nc_sched * w_edge_mild * roi_w * inv_norm;
              l_norm_add += w_nc * (1.0f - dot_nc);

              v_normal_cam_value_only[0 * hw + idx0] += -w_nc * (nd_med_cam.x - dot_nc * nx) * inv_nr;
              v_normal_cam_value_only[1 * hw + idx0] += -w_nc * (nd_med_cam.y - dot_nc * ny) * inv_nr;
              v_normal_cam_value_only[2 * hw + idx0] += -w_nc * (nd_med_cam.z - dot_nc * nz) * inv_nr;
            }
          }
        }
      }
    }
  }

  if (scalar_accum) {
    s_l_norm[tid] = l_norm_add;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
      if (tid < stride) s_l_norm[tid] += s_l_norm[tid + stride];
      __syncthreads();
    }
    if (tid == 0 && s_l_norm[0] != 0.0f) {
      atomicAdd(&scalar_accum[2], s_l_norm[0]);
    }
  }
}

}  // namespace

void GeometryLossRunner::compute(
    const GeometryLossConfig& cfg,
    const GeometryLossInput& in,
    GeometryLossOutput& out,
    cudaStream_t stream) {
  if (in.width <= 0 || in.height <= 0) return;

  const bool has_schedule = (cfg.total_iterations > 0);
  const float progress =
      has_schedule ? std::clamp(float(in.iter) / float(cfg.total_iterations), 0.0f, 1.0f) : 0.0f;

  // 1) Layer 1 sparse depth schedule: cosine fade 0% -> depth_end_fraction (50%)
  float depth_sched = 1.0f;
  if (has_schedule) {
    if (cfg.depth_end_fraction <= 0.0f || progress >= cfg.depth_end_fraction) {
      depth_sched = 0.0f;
    } else {
      depth_sched = 0.5f * (1.0f + std::cos(kPiF * progress / cfg.depth_end_fraction));
    }
  }

  // 2) Common 8%->15% linear ramp (shared by free_space, external normal, and distortion)
  float ramp_fs = 1.0f;
  if (in.iter < cfg.free_space_start_iter) {
    ramp_fs = 0.0f;
  } else if (cfg.free_space_ramp_iters > 0) {
    ramp_fs = std::clamp(
        float(in.iter - cfg.free_space_start_iter) / float(cfg.free_space_ramp_iters), 0.0f, 1.0f);
  }

  // 3) Early ray-only free_space schedule: ramp 8%->15%, hold 15%->20%, cosine fade 20%->35%
  float fs_sched = ramp_fs;
  if (has_schedule) {
    if (progress >= cfg.free_space_end_fraction) {
      fs_sched = 0.0f;
    } else if (progress > cfg.free_space_fade_start_fraction) {
      const float span = std::max(cfg.free_space_end_fraction - cfg.free_space_fade_start_fraction, 1e-6f);
      const float t = std::clamp((progress - cfg.free_space_fade_start_fraction) / span, 0.0f, 1.0f);
      fs_sched *= 0.5f * (1.0f + std::cos(kPiF * t));
    }
  }

  // 4) Layer 2a & 2b external normal schedule: 8%->15% ramp, 15%->60% full, 60%->100% cosine to 0.25 floor
  float norm_sched = (in.iter >= cfg.normal_start_iter) ? 1.0f : 0.0f;
  if (has_schedule && norm_sched > 0.0f) {
    const float norm_ramp =
        (cfg.free_space_ramp_iters > 0)
            ? std::clamp(float(in.iter - cfg.normal_start_iter) / float(cfg.free_space_ramp_iters),
                         0.0f, 1.0f)
            : 1.0f;
    float norm_tail = 1.0f;
    if (progress > cfg.normal_fade_start_fraction) {
      const float span = std::max(1.0f - cfg.normal_fade_start_fraction, 1e-6f);
      const float t = std::clamp((progress - cfg.normal_fade_start_fraction) / span, 0.0f, 1.0f);
      const float fl = std::clamp(cfg.normal_late_floor, 0.0f, 1.0f);
      norm_tail = fl + (1.0f - fl) * 0.5f * (1.0f + std::cos(kPiF * t));
    }
    norm_sched = norm_ramp * norm_tail;
  }

  // 5) Layer 2c intrinsic normal consistency schedule: 15%->25% linear ramp, held 1.0 to 100%
  float nc_sched = (in.iter >= cfg.normal_start_iter) ? 1.0f : 0.0f;
  if (has_schedule) {
    nc_sched = std::clamp((progress - 0.15f) / 0.10f, 0.0f, 1.0f);
  }

  // 6) Layer 3b distortion schedule: 8%->15% ramp to 1.0x, hold 15%->35%, linear 1.0x->2.0x from 35%->100%
  float dist_sched = ramp_fs;
  if (has_schedule && progress > 0.35f) {
    const float t = std::clamp((progress - 0.35f) / 0.65f, 0.0f, 1.0f);
    dist_sched *= 1.0f + (std::max(cfg.distortion_late_multiplier, 1.0f) - 1.0f) * t;
  }

  out.effective_free_space_weight = cfg.free_space_weight * fs_sched;

  const bool record_scalars = cfg.download_scalars || (cfg.async_scalar_dst != nullptr);
  if (record_scalars) {
    scalar_accum_.resize(4, stream);
    scalar_accum_.zero(stream);
  }

  const dim3 block(16, 16);
  const dim3 grid((in.width + 15) / 16, (in.height + 15) / 16);

  // Pass 1: sparse depth, ray-only free_space, decoupled n_r, rendered-depth-smooth distortion
  geometry_loss_kernel<<<grid, block, 0, stream>>>(
      in.iter,
      in.width, in.height,
      in.sup_width, in.sup_height,
      in.depth_min_m, in.depth_max_m,
      depth_sched,
      fs_sched,
      norm_sched,
      dist_sched,
      cfg,
      in.gt_rgb,
      in.alpha, in.expected_depth, in.median_depth, in.depth_m2, in.normal_cam,
      in.roi_weight, in.valid_count_dev, in.mask_band, in.depth_u16, in.normal_oct16,
      out.v_alpha, out.v_expected_depth_coupled, out.v_expected_depth_value_only,
      out.v_median_depth, out.v_depth_m2, out.v_normal_cam_value_only,
      out.free_space_limit, out.free_space_weight,
      out.pixel_error_map,
      record_scalars ? scalar_accum_.data() : nullptr);
  GSPLAT_CUDA_CHECK(cudaGetLastError());

  // Pass 2: native fisheye/SO(3)-RS ray-space depth normal loop (Layer 2b + Layer 2c)
  const bool run_2b = cfg.use_normal_loss && cfg.depth_normal_weight > 0.0f && norm_sched > 0.0f &&
                      in.normal_oct16 != nullptr && in.expected_depth != nullptr &&
                      in.alpha != nullptr && out.v_expected_depth_value_only != nullptr &&
                      in.sup_width > 0 && in.sup_height > 0;
  const bool run_2c = cfg.normal_consistency_weight > 0.0f && nc_sched > 0.0f &&
                      in.median_depth != nullptr && in.normal_cam != nullptr &&
                      in.alpha != nullptr && out.v_normal_cam_value_only != nullptr;
  const bool cam_valid = (in.cam.width == in.width && in.cam.height == in.height &&
                          in.cam.fx > 0.0f && in.cam.fy > 0.0f);
  if (cam_valid && (run_2b || run_2c)) {
    raster::CameraViewPod cam_local = in.cam;
    if (cam_local.model_id != 1 && cam_local.max_theta <= 0.0f) {
      cam_local.max_theta = raster::detail::fisheye_max_theta(cam_local.dist);
    }
    depth_normal_loss_kernel<<<grid, block, 0, stream>>>(
        in.width, in.height,
        in.sup_width, in.sup_height,
        norm_sched,
        nc_sched,
        run_2b,
        run_2c,
        cfg,
        cam_local,
        in.gt_rgb,
        in.alpha, in.expected_depth, in.median_depth, in.normal_cam,
        in.roi_weight, in.valid_count_dev, in.mask_band, in.normal_oct16,
        out.v_expected_depth_value_only,
        out.v_normal_cam_value_only,
        record_scalars ? scalar_accum_.data() : nullptr);
    GSPLAT_CUDA_CHECK(cudaGetLastError());
  }

  if (cfg.async_scalar_dst != nullptr) {
    GSPLAT_CUDA_CHECK(cudaMemcpyAsync(
        cfg.async_scalar_dst, scalar_accum_.data(), 4 * sizeof(float),
        cudaMemcpyDeviceToHost, stream));
  } else if (cfg.download_scalars) {
    h_scalars_.resize(4);
    GSPLAT_CUDA_CHECK(cudaMemcpyAsync(
        h_scalars_.data(), scalar_accum_.data(), 4 * sizeof(float),
        cudaMemcpyDeviceToHost, stream));
    GSPLAT_CUDA_CHECK(cudaStreamSynchronize(stream));
    out.depth_loss = h_scalars_.data()[0];
    out.free_space_loss = h_scalars_.data()[1];
    out.normal_loss = h_scalars_.data()[2];
    out.distortion_loss = h_scalars_.data()[3];
  }
}

}  // namespace geosun::splat
