/* Copyright (c) 2026 Geosun. All rights reserved. */

#include "engine/losses/geometry_losses.hpp"

#include "base/cuda_check.hpp"

#include <cmath>
#include <vector>

namespace geosun::splat {
namespace {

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
  float u = float(q) / 65535.0f;
  float t = clampf((u - 0.02f) / 0.98f, 0.0f, 1.0f);
  out_d = d_min + t * (d_max - d_min);
  return true;
}

// Edge-aware bilinear depth lookup for W != sup_W (eliminates zero-slope staircasing on slanted
// surfaces when training resolution exceeds supervision resolution, without bleeding across edges).
__device__ __forceinline__ bool sample_depth_bilinear_edge_aware(
    int px, int py, int W, int H, int sup_W, int sup_H,
    float d_min, float d_max, const uint16_t* depth_u16, float& out_d) {
  if (!depth_u16 || sup_W <= 0 || sup_H <= 0 || W <= 0 || H <= 0) return false;
  if (sup_W == W && sup_H == H) {
    return decode_depth_u16(depth_u16[py * sup_W + px], d_min, d_max, out_d);
  }
  const float u = clampf((float(px) + 0.5f) * float(sup_W) / float(W) - 0.5f,
                         0.0f, float(sup_W - 1));
  const float v = clampf((float(py) + 0.5f) * float(sup_H) / float(H) - 0.5f,
                         0.0f, float(sup_H - 1));
  const int x0 = int(floorf(u));
  const int y0 = int(floorf(v));
  const int x1 = min(sup_W - 1, x0 + 1);
  const int y1 = min(sup_H - 1, y0 + 1);
  const float fx = u - float(x0);
  const float fy = v - float(y0);

  float d00 = 0.0f, d10 = 0.0f, d01 = 0.0f, d11 = 0.0f;
  if (decode_depth_u16(depth_u16[y0 * sup_W + x0], d_min, d_max, d00) &&
      decode_depth_u16(depth_u16[y0 * sup_W + x1], d_min, d_max, d10) &&
      decode_depth_u16(depth_u16[y1 * sup_W + x0], d_min, d_max, d01) &&
      decode_depth_u16(depth_u16[y1 * sup_W + x1], d_min, d_max, d11)) {
    const float d_lo = fminf(fminf(d00, d10), fminf(d01, d11));
    const float d_hi = fmaxf(fmaxf(d00, d10), fmaxf(d01, d11));
    if ((d_hi - d_lo) <= fmaxf(0.05f, 0.05f * d_lo)) {
      const float top = d00 + fx * (d10 - d00);
      const float bot = d01 + fx * (d11 - d01);
      out_d = top + fy * (bot - top);
      return true;
    }
  }
  const int sx = sup_coord(px, W, sup_W);
  const int sy = sup_coord(py, H, sup_H);
  return decode_depth_u16(depth_u16[sy * sup_W + sx], d_min, d_max, out_d);
}

__device__ __forceinline__ bool decode_oct16_normal(
    uint16_t code, float& nx, float& ny, float& nz) {
  if (code == 0u) return false;
  uint32_t qx = code & 0xFFu;
  uint32_t qy = (code >> 8) & 0xFFu;
  if (qx == 0u || qy == 0u) return false;

  float px = (float(qx - 1u) / 254.0f) * 2.0f - 1.0f;
  float py = (float(qy - 1u) / 254.0f) * 2.0f - 1.0f;
  float pz = 1.0f - fabsf(px) - fabsf(py);
  if (pz < 0.0f) {
    float rx = (1.0f - fabsf(py)) * (px >= 0.0f ? 1.0f : -1.0f);
    float ry = (1.0f - fabsf(px)) * (py >= 0.0f ? 1.0f : -1.0f);
    px = rx;
    py = ry;
  }
  float inv_len = rsqrtf(px * px + py * py + pz * pz + 1e-12f);
  nx = px * inv_len;
  ny = py * inv_len;
  nz = pz * inv_len;
  return true;
}

__device__ __forceinline__ float huber_loss_grad(float err, float kappa, float& out_grad) {
  float a = fabsf(err);
  if (a <= kappa) {
    out_grad = err;
    return 0.5f * err * err;
  }
  out_grad = kappa * (err >= 0.0f ? 1.0f : -1.0f);
  return kappa * (a - 0.5f * kappa);
}

__device__ __forceinline__ bool is_boundary_deadzone(
    int sx, int sy, int sup_W, int sup_H,
    float d_gt, float d_min, float d_max,
    const uint16_t* depth_u16,
    float& out_d_min_nbr, float& out_d_max_nbr) {
  bool deadzone = false;
  float mn = d_gt;
  float mx = d_gt;
  const float edge_tol = fmaxf(0.05f, 0.05f * d_gt);
  for (int oy = -1; oy <= 1; ++oy) {
    int ny = sy + oy;
    if (ny < 0 || ny >= sup_H) {
      deadzone = true;
      continue;
    }
    for (int ox = -1; ox <= 1; ++ox) {
      int nx = sx + ox;
      if (nx < 0 || nx >= sup_W) {
        deadzone = true;
        continue;
      }
      float d_n = 0.0f;
      if (!decode_depth_u16(depth_u16[ny * sup_W + nx], d_min, d_max, d_n)) {
        deadzone = true;
      } else {
        mn = fminf(mn, d_n);
        mx = fmaxf(mx, d_n);
        if (fabsf(d_n - d_gt) > edge_tol) {
          deadzone = true;
        }
      }
    }
  }
  out_d_min_nbr = mn;
  out_d_max_nbr = mx;
  return deadzone;
}

__global__ void geometry_loss_kernel(
    int iter,
    int W, int H,
    int sup_W, int sup_H,
    float d_min, float d_max,
    float metric_decay,
    float ramp_fs,
    GeometryLossConfig cfg,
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
    float* __restrict__ behind_surface_limit,
    float* __restrict__ free_space_limit,
    float* __restrict__ free_space_weight_map,
    float* __restrict__ behind_surface_weight_map,
    float* __restrict__ prior_surface_depth,
    float* __restrict__ pixel_error_map,
    float* __restrict__ scalar_accum) {
  __shared__ float s_l[4][256];
  int tid = threadIdx.y * blockDim.x + threadIdx.x;
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;

  float l_depth = 0.0f;
  float l_fs = 0.0f;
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
    float bk_lim = 0.0f;
    float fs_lim = 0.0f;
    float d_prior_out = 0.0f;
    float geom_err = 0.0f;
    bool boundary_deadzone = false;
    bool d_gt_valid = false;
    float d_gt = 0.0f;

    uint8_t band = (cfg.use_mask && mask_band) ? mask_band[idx] : static_cast<uint8_t>(MaskBand::Solid);
    const bool is_ignore = (band == static_cast<uint8_t>(MaskBand::Ignore));
    const bool is_sky = (band == static_cast<uint8_t>(MaskBand::Sky));
    const bool is_solid = (band == static_cast<uint8_t>(MaskBand::Solid));

    const float a = alpha ? alpha[idx] : 1.0f;
    const float ed = expected_depth ? expected_depth[idx] : 0.0f;
    const float roi_w = roi_weight ? roi_weight[idx] : 1.0f;

    const int sx = sup_coord(x, W, sup_W);
    const int sy = sup_coord(y, H, sup_H);

    // (a) Metric ray depth + boundary deadzone + free_space + behind_surface maps
    if (!is_ignore && !is_sky && depth_u16 && sup_W > 0 && sup_H > 0) {
      float d_gt_nearest = 0.0f;
      if (decode_depth_u16(depth_u16[sy * sup_W + sx], d_min, d_max, d_gt_nearest)) {
        d_gt_valid = true;
        float d_min_nbr = d_gt_nearest;
        float d_max_nbr = d_gt_nearest;
        boundary_deadzone = is_boundary_deadzone(
            sx, sy, sup_W, sup_H, d_gt_nearest, d_min, d_max, depth_u16, d_min_nbr, d_max_nbr);
        d_gt = d_gt_nearest;
        if (!boundary_deadzone) {
          float d_interp = d_gt_nearest;
          if (sample_depth_bilinear_edge_aware(
                  x, y, W, H, sup_W, sup_H, d_min, d_max, depth_u16, d_interp)) {
            d_gt = d_interp;
          }
        }

        // Tightened behind_surface and free_space limits
        float bk_prior = d_gt + fmaxf(0.08f, 0.05f * d_gt);
        float bk_nbr = d_max_nbr + fmaxf(0.06f, 0.035f * d_max_nbr);
        bk_lim = fmaxf(bk_prior, bk_nbr);

        if (is_solid && !boundary_deadzone) {
          fs_lim = fmaxf(0.05f, d_min_nbr - fmaxf(0.05f, 0.05f * d_min_nbr));
        }
        if (!boundary_deadzone) {
          d_prior_out = is_solid ? d_gt : -d_gt;
        }

        if (cfg.use_depth_loss && cfg.depth_loss_weight > 0.0f && roi_w > 0.0f && a > 0.05f) {
          const float a_safe = fmaxf(a, 1e-4f);
          const float d_pred = ed / a_safe;
          const float base_w = cfg.depth_loss_weight * metric_decay * roi_w * inv_norm;

          // Scale-invariant log-depth deadband Huber (kappa = 0.05) on expected depth
          if (!boundary_deadzone) {
            const float d_safe = fmaxf(d_pred, 1e-3f);
            const float err = logf(d_safe) - logf(fmaxf(d_gt, 1e-3f));
            if (pixel_error_map != nullptr && is_solid &&
                iter >= cfg.normal_start_iter && a >= 0.50f &&
                cfg.depth_error_map_weight > 0.0f) {
              const float err_map_db = fmaxf(0.030f / fmaxf(d_gt, 0.25f), 0.020f);
              const float d_exc = fmaxf(0.0f, fabsf(err) - err_map_db);
              if (d_exc > 0.0f) {
                geom_err += cfg.depth_error_map_weight * sqrtf(fmaxf(metric_decay, 0.0f)) *
                            fminf(d_exc, 0.15f);
              }
            }
            const float deadband = fmaxf(0.015f / fmaxf(d_gt, 0.25f), 0.008f);
            float err_db = 0.0f;
            if (err > deadband) err_db = err - deadband;
            else if (err < -deadband) err_db = err + deadband;

            if (err_db != 0.0f) {
              float h_grad = 0.0f;
              const float h_val = huber_loss_grad(err_db, 0.05f, h_grad);
              const float w_exp = 0.10f * base_w;
              l_depth += w_exp * h_val;
              const float g_dpred = (d_pred > 1e-3f) ? (w_exp * h_grad / d_safe) : 0.0f;
              if (cfg.value_only_geometry_grad) {
                v_dv += g_dpred / a_safe;
              } else {
                v_dc += g_dpred / a_safe;
                if (v_alpha) v_alpha[idx] += -g_dpred * (d_pred / a_safe);
              }
            }

            // Median depth loss (w_med = 0.08 * w * decay after normal_start_iter when alpha > 0.5)
            if (median_depth && iter >= cfg.normal_start_iter && a > 0.50f) {
              const float dm_raw = median_depth[idx];
              if (dm_raw > 1e-3f) {
                const float err_m = logf(dm_raw) - logf(fmaxf(d_gt, 1e-3f));
                float err_mdb = 0.0f;
                if (err_m > deadband) err_mdb = err_m - deadband;
                else if (err_m < -deadband) err_mdb = err_m + deadband;
                if (err_mdb != 0.0f) {
                  float hm_grad = 0.0f;
                  const float hm_val = huber_loss_grad(err_mdb, 0.05f, hm_grad);
                  const float w_med = 0.08f * base_w;
                  l_depth += w_med * hm_val;
                  v_med += w_med * hm_grad / dm_raw;
                }
              }
            }

            // Symmetric 4-neighbor log-depth gradient consistency (edge-aware)
            const int dx_n[4] = {1, -1, 0, 0};
            const int dy_n[4] = {0, 0, 1, -1};
            const float log_dp = logf(d_safe);
            const float log_gp = logf(fmaxf(d_gt, 1e-3f));
            for (int k = 0; k < 4; ++k) {
              const int qx = x + dx_n[k];
              const int qy = y + dy_n[k];
              if (qx < 0 || qx >= W || qy < 0 || qy >= H) continue;
              const int qidx = qy * W + qx;
              if (cfg.use_mask && mask_band) {
                const uint8_t qb = mask_band[qidx];
                if (qb == static_cast<uint8_t>(MaskBand::Ignore) ||
                    qb == static_cast<uint8_t>(MaskBand::Sky)) {
                  continue;
                }
              }
              const float aq = alpha ? alpha[qidx] : 1.0f;
              if (aq <= 0.05f) continue;
              float d_gq = 0.0f;
              if (!sample_depth_bilinear_edge_aware(
                      qx, qy, W, H, sup_W, sup_H, d_min, d_max, depth_u16, d_gq)) continue;
              if (fabsf(d_gq - d_gt) > fmaxf(0.05f, 0.05f * fminf(d_gt, d_gq))) continue;

              const float edq = expected_depth ? expected_depth[qidx] : 0.0f;
              const float dq = edq / fmaxf(aq, 1e-4f);
              const float e_pq = (log_dp - logf(fmaxf(dq, 1e-3f))) - (log_gp - logf(fmaxf(d_gq, 1e-3f)));
              float g_edge = 0.0f;
              const float l_edge = huber_loss_grad(e_pq, 0.05f, g_edge);
              const float q_roi = roi_weight ? roi_weight[qidx] : 1.0f;
              const float w_e = 0.5f * 0.08f * cfg.depth_loss_weight * metric_decay *
                                (0.5f * (roi_w + q_roi)) * inv_norm;
              // Split undirected edge energy 0.5 each endpoint; full dE/d(log_dp) locally
              l_depth += w_e * l_edge;
              if (d_pred > 1e-3f) {
                const float g_dpred_e = (2.0f * w_e) * g_edge / d_safe;
                if (cfg.value_only_geometry_grad) {
                  v_dv += g_dpred_e / a_safe;
                } else {
                  v_dc += g_dpred_e / a_safe;
                  if (v_alpha) v_alpha[idx] += -g_dpred_e * (d_pred / a_safe);
                }
              }
            }
          }

          // Free-space floater log penalty (ramped by ramp_fs; Solid & non-boundary only)
          if (is_solid && !boundary_deadzone && cfg.free_space_weight > 0.0f && ramp_fs > 0.0f) {
            const float front_tol = fmaxf(0.05f, 0.03f * d_gt);
            const float d_fs = fmaxf(0.05f, d_gt - front_tol);
            if (d_pred < d_fs) {
              const float d_safe = fmaxf(d_pred, 1e-3f);
              const float viol = logf(d_fs) - logf(d_safe);
              const float w_fs =
                  0.25f * cfg.free_space_weight * cfg.depth_loss_weight * ramp_fs * roi_w * inv_norm;
              l_fs += w_fs * viol;
              if (d_pred > 1e-3f) {
                const float g_dpred = -w_fs / d_safe;
                if (cfg.value_only_geometry_grad) {
                  v_dv += g_dpred / a_safe;
                } else {
                  v_dc += g_dpred / a_safe;
                  if (v_alpha) v_alpha[idx] += -g_dpred * (d_pred / a_safe);
                }
              }
            }
          }

          // Tightened behind_surface firewall: front_seal opacity boost
          if (is_solid && !boundary_deadzone && d_pred > bk_lim && a < 0.98f &&
              cfg.behind_surface_weight > 0.0f && ramp_fs > 0.0f) {
            const float seal_scale = fmaxf(cfg.front_seal_min_scale, 0.50f);
            const float deficit = 1.0f - a;
            const float w_seal = seal_scale * cfg.behind_surface_weight * ramp_fs * roi_w * inv_norm;
            l_fs += 0.5f * w_seal * deficit * deficit;
            if (v_alpha) {
              v_alpha[idx] += -w_seal * deficit;
            }
          }
        }
      }
    }

    // (c) Gated OpenCV camera-space normal loss (iter >= normal_start_iter, alpha >= 0.50, !boundary_deadzone)
    if (!is_ignore && !is_sky && !boundary_deadzone &&
        iter >= cfg.normal_start_iter &&
        cfg.use_normal_loss && cfg.normal_loss_weight > 0.0f && roi_w > 0.0f &&
        normal_cam && normal_oct16 && sup_W > 0 && sup_H > 0 && a >= 0.50f) {
      float gx, gy, gz;
      if (decode_oct16_normal(normal_oct16[sy * sup_W + sx], gx, gy, gz)) {
        float px = normal_cam[0 * hw + idx];
        float py = normal_cam[1 * hw + idx];
        float pz = normal_cam[2 * hw + idx];
        float norm_sq = px * px + py * py + pz * pz;
        if (norm_sq > 1e-8f) {
          float inv_len = rsqrtf(norm_sq);
          float nx = px * inv_len;
          float ny = py * inv_len;
          float nz = pz * inv_len;
          float dot_ng = nx * gx + ny * gy + nz * gz;
          const float band_scale = is_solid ? 1.0f : cfg.transition_normal_scale;
          float w_n = cfg.normal_loss_weight * band_scale * roi_w * inv_norm;
          l_norm = w_n * (1.0f - dot_ng);

          v_n0 = -w_n * (gx - dot_ng * nx) * inv_len;
          v_n1 = -w_n * (gy - dot_ng * ny) * inv_len;
          v_n2 = -w_n * (gz - dot_ng * nz) * inv_len;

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

    // (d) Edge-masked, alpha-floored, saturated depth distortion + mean-median consistency
    if (!is_ignore && !is_sky && !boundary_deadzone &&
        cfg.depth_distortion_weight > 0.0f && roi_w > 0.0f && ramp_fs > 0.0f &&
        depth_m2 && expected_depth && a >= cfg.distortion_alpha_floor && ed > 1e-3f) {
      const float m2 = depth_m2[idx];
      const float num = fmaxf(0.0f, m2 * a - ed * ed);
      const float den = ed * ed + 1e-4f * a * a;
      const float ratio = num / den;
      const float sat_s = fmaxf(cfg.distortion_saturation, 1e-4f);
      const float sat = (sat_s * ratio) / (sat_s + ratio);
      const float dsat_dratio = (sat_s / (sat_s + ratio)) * (sat_s / (sat_s + ratio));
      const float w_dist = 6.0f * cfg.depth_distortion_weight * ramp_fs * roi_w * inv_norm;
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
          const float w_mm = 1.5f * cfg.depth_distortion_weight * ramp_fs * roi_w * inv_norm;
          const float log_t = log1pf(u * u);
          l_dist += w_mm * log_t;
          const float dloss_du = w_mm * (2.0f * u) / (1.0f + u * u);
          const float dloss_dmean = dloss_du / sigma;
          v_dc += dloss_dmean / a;
          if (v_alpha) {
            v_alpha[idx] += -dloss_dmean * (d_mean / a);
          }
          // du/ddm = (-1/sigma) - (d_mean - dm) * (0.05/sigma^2) when 0.05*dm > 0.02
          const float dsigma_ddm = (0.05f * dm > 0.02f) ? 0.05f : 0.0f;
          const float du_ddm = (-1.0f / sigma) - u * (dsigma_ddm / sigma);
          v_med += dloss_du * du_ddm;
        }
      }
    }

    const bool is_glass_sentinel =
        is_solid && !boundary_deadzone && d_gt_valid && (iter >= cfg.behind_start_iter) &&
        (median_depth != nullptr && median_depth[idx] > bk_lim);
    const bool emit_behind =
        is_solid && !boundary_deadzone && d_gt_valid && !is_glass_sentinel &&
        (a >= 0.85f) && (iter >= cfg.behind_start_iter);
    const float fs_w_eff =
        (is_solid && !boundary_deadzone && d_gt_valid && cfg.free_space_weight > 0.0f && ramp_fs > 0.0f)
            ? (cfg.free_space_weight * ramp_fs * roi_w * inv_norm)
            : 0.0f;
    const float bk_w_eff =
        (emit_behind && cfg.behind_surface_weight > 0.0f && ramp_fs > 0.0f)
            ? (cfg.behind_surface_weight * ramp_fs * roi_w * inv_norm)
            : 0.0f;

    if (behind_surface_limit) {
      behind_surface_limit[idx] = is_glass_sentinel ? -2.0f : (emit_behind ? bk_lim : 0.0f);
    }
    if (free_space_limit) free_space_limit[idx] = fs_lim;
    if (free_space_weight_map) free_space_weight_map[idx] = fs_w_eff;
    if (behind_surface_weight_map) behind_surface_weight_map[idx] = bk_w_eff;
    if (prior_surface_depth) prior_surface_depth[idx] = d_prior_out;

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

}  // namespace

void GeometryLossRunner::compute(
    const GeometryLossConfig& cfg,
    const GeometryLossInput& in,
    GeometryLossOutput& out,
    cudaStream_t stream) {
  if (in.width <= 0 || in.height <= 0) return;

  const float progress = (cfg.total_iterations > 0)
                             ? std::min(1.0f, std::max(0.0f, float(in.iter) / float(cfg.total_iterations)))
                             : 0.0f;
  const float metric_decay = std::pow(0.05f, progress);
  float ramp_fs = 1.0f;
  if (in.iter < cfg.free_space_start_iter) {
    ramp_fs = 0.0f;
  } else if (cfg.free_space_ramp_iters > 0) {
    ramp_fs = std::min(1.0f, std::max(0.0f, float(in.iter - cfg.free_space_start_iter) / float(cfg.free_space_ramp_iters)));
  }

  out.effective_free_space_weight = cfg.free_space_weight * ramp_fs;
  out.effective_behind_surface_weight = cfg.behind_surface_weight * ramp_fs;

  const bool record_scalars = cfg.download_scalars || (cfg.async_scalar_dst != nullptr);
  if (record_scalars) {
    scalar_accum_.resize(4, stream);
    scalar_accum_.zero(stream);
  }

  dim3 block(16, 16);
  dim3 grid((in.width + 15) / 16, (in.height + 15) / 16);
  geometry_loss_kernel<<<grid, block, 0, stream>>>(
      in.iter,
      in.width, in.height,
      in.sup_width, in.sup_height,
      in.depth_min_m, in.depth_max_m,
      metric_decay,
      ramp_fs,
      cfg,
      in.alpha, in.expected_depth, in.median_depth, in.depth_m2, in.normal_cam,
      in.roi_weight, in.valid_count_dev, in.mask_band, in.depth_u16, in.normal_oct16,
      out.v_alpha, out.v_expected_depth_coupled, out.v_expected_depth_value_only,
      out.v_median_depth, out.v_depth_m2, out.v_normal_cam_value_only,
      out.behind_surface_limit, out.free_space_limit,
      out.free_space_weight, out.behind_surface_weight, out.prior_surface_depth,
      out.pixel_error_map,
      record_scalars ? scalar_accum_.data() : nullptr);
  GSPLAT_CUDA_CHECK(cudaGetLastError());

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
