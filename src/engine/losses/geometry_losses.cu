/* Copyright (c) 2026 Geosun. All rights reserved. */

#include "engine/losses/geometry_losses.hpp"

#include "base/cuda_check.hpp"
#include "engine/raster/raster_math.cuh"
#include "io/scene_bundle.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace geosun::splat {
namespace {

using raster::detail::cross3;
using raster::detail::dot3;
using raster::detail::f3;
using raster::detail::generate_pixel_ray;
using raster::detail::make_f3;
using raster::detail::mul_mat3;
using raster::detail::mul_mat3_t;
using raster::detail::so3_exp_vec;

constexpr float kPiF = 3.14159265358979323846f;

__host__ __device__ __forceinline__ float clampf(float x, float lo, float hi) {
  return fminf(fmaxf(x, lo), hi);
}

__host__ __device__ __forceinline__ int sup_coord(int px, int dim, int sup_dim) {
  if (sup_dim <= 0 || dim <= 0) return 0;
  int s = int((float(px) + 0.5f) * float(sup_dim) / float(dim));
  return (s < 0) ? 0 : ((s >= sup_dim) ? (sup_dim - 1) : s);
}

__host__ __device__ __forceinline__ bool decode_depth_u16(
    uint16_t q, float d_min, float d_max, float& out_d) {
  if (q < 1311u || d_max <= d_min || d_max <= 0.0f) return false;
  const float u = float(q) / 65535.0f;
  const float t = clampf((u - 0.02f) / 0.98f, 0.0f, 1.0f);
  out_d = d_min + t * (d_max - d_min);
  return true;
}

// Edge-respecting smooth depth sampler:
// - Exact 1:1 lookup when sup == render resolution.
// - Requires nearest supervision texel to be valid (never bleeds into 0 holes).
// - When render resolution > supervision resolution, bilinearly interpolates valid 2x2 corners
//   within 5% of d_near so smooth surfaces have zero staircase artifacts in gradient alignment.
__device__ __forceinline__ bool sample_depth_u16_smooth(
    int x, int y, int W, int H, int sup_W, int sup_H,
    float d_min, float d_max,
    const uint16_t* __restrict__ depth_u16,
    float& out_d) {
  if (!depth_u16 || sup_W <= 0 || sup_H <= 0 || W <= 0 || H <= 0) return false;
  const int sx_near = sup_coord(x, W, sup_W);
  const int sy_near = sup_coord(y, H, sup_H);
  float d_near = 0.0f;
  if (!decode_depth_u16(depth_u16[sy_near * sup_W + sx_near], d_min, d_max, d_near)) {
    return false;
  }
  if (sup_W == W && sup_H == H) {
    out_d = d_near;
    return true;
  }
  const float u = (float(x) + 0.5f) * float(sup_W) / float(W) - 0.5f;
  const float v = (float(y) + 0.5f) * float(sup_H) / float(H) - 0.5f;
  const int x0 = int(floorf(u));
  const int y0 = int(floorf(v));
  const float fx = u - float(x0);
  const float fy = v - float(y0);
  const int cx0 = max(0, min(sup_W - 1, x0));
  const int cx1 = max(0, min(sup_W - 1, x0 + 1));
  const int cy0 = max(0, min(sup_H - 1, y0));
  const int cy1 = max(0, min(sup_H - 1, y0 + 1));

  const float w[4] = {(1.0f - fx) * (1.0f - fy), fx * (1.0f - fy),
                      (1.0f - fx) * fy,          fx * fy};
  const uint16_t q[4] = {
      depth_u16[cy0 * sup_W + cx0], depth_u16[cy0 * sup_W + cx1],
      depth_u16[cy1 * sup_W + cx0], depth_u16[cy1 * sup_W + cx1]};
  float sum_w = 0.0f;
  float sum_d = 0.0f;
  const float tol = 0.05f * d_near;
  for (int k = 0; k < 4; ++k) {
    float dk = 0.0f;
    if (w[k] > 0.0f && decode_depth_u16(q[k], d_min, d_max, dk) &&
        fabsf(dk - d_near) <= tol) {
      sum_w += w[k];
      sum_d += w[k] * dk;
    }
  }
  out_d = (sum_w > 1e-6f) ? (sum_d / sum_w) : d_near;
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

// Strictly redescending Geman-McClure M-estimator:
//   rho(x) = 0.5 * x^2 / (1 + x^2)
//   psi(x) = x / (1 + x^2)^2   (peaks at |x| = 1/sqrt(3) ~ 0.577, decays to 0 for gross outliers)
__device__ __forceinline__ float gm_rho(float x) {
  const float x2 = x * x;
  return 0.5f * x2 / (1.0f + x2);
}

__device__ __forceinline__ float gm_psi(float x) {
  const float x2 = x * x;
  const float den = 1.0f + x2;
  return x / (den * den);
}

__device__ __forceinline__ float deadband_residual(float r, float delta) {
  const float ar = fabsf(r);
  if (ar <= delta) return 0.0f;
  return (r > 0.0f) ? (ar - delta) : -(ar - delta);
}

struct DepthPixelSample {
  bool ok = false;
  float a_safe = 1.0f;
  float d_pred = 0.0f;
  float z_prior = 0.0f;
  float p = 0.0f;
  float d = 0.0f;
  float delta_q = 0.0f;
  float sigma_eff = 1.0f;
  float w_pix = 0.0f;
};

__device__ __forceinline__ DepthPixelSample load_depth_pixel(
    int x, int y, int W, int H,
    int sup_W, int sup_H,
    float d_min, float d_max,
    float anc_a, float anc_b,
    float floor_f, float sigma_d_frame,
    float inv_norm,
    bool use_mask,
    const float* __restrict__ alpha,
    const float* __restrict__ expected_depth,
    const float* __restrict__ roi_weight,
    const uint8_t* __restrict__ mask_band,
    const uint16_t* __restrict__ depth_u16) {
  DepthPixelSample s{};
  if (x < 0 || x >= W || y < 0 || y >= H) return s;
  const int idx = y * W + x;
  const uint8_t band =
      (use_mask && mask_band) ? mask_band[idx] : static_cast<uint8_t>(MaskBand::Solid);
  if (band == static_cast<uint8_t>(MaskBand::Ignore) ||
      band == static_cast<uint8_t>(MaskBand::Sky)) {
    return s;
  }
  const float roi_w = roi_weight ? roi_weight[idx] : 1.0f;
  if (!(roi_w > 0.0f)) return s;
  const float a = alpha ? alpha[idx] : 1.0f;
  if (!(a > 0.05f) || !isfinite(a)) return s;
  const float ed = expected_depth ? expected_depth[idx] : 0.0f;
  if (!isfinite(ed)) return s;

  float z_prior = 0.0f;
  if (!sample_depth_u16_smooth(x, y, W, H, sup_W, sup_H, d_min, d_max, depth_u16, z_prior)) {
    return s;
  }
  const float inv_z_f = 1.0f / (z_prior + floor_f);
  const float d_raw = anc_a * inv_z_f + anc_b;
  if (!(d_raw > 0.0f) || !isfinite(d_raw)) return s;

  const float p_max = 1.0f / floor_f;
  const float d = fminf(d_raw, p_max);
  const float a_safe = fmaxf(a, 1e-4f);
  const float d_pred = fmaxf(ed, 0.0f) / a_safe;
  const float p = 1.0f / (d_pred + floor_f);
  const float dz_step = (d_max > d_min) ? ((d_max - d_min) / 64224.0f) : 0.0f;
  const float delta_q = 0.5f * dz_step * fabsf(anc_a) * (inv_z_f * inv_z_f);
  const float metric_floor = (0.05f + 0.01f * z_prior) * d * d;
  const float sigma_eff = fmaxf(fmaxf(sigma_d_frame, metric_floor), 1e-5f);

  s.ok = true;
  s.a_safe = a_safe;
  s.d_pred = d_pred;
  s.z_prior = z_prior;
  s.p = p;
  s.d = d;
  s.delta_q = delta_q;
  s.sigma_eff = sigma_eff;
  s.w_pix = roi_w * inv_norm;
  return s;
}

// Pass 1A (Identity-fallback floor_f): reduces mean z_prior over valid foreground depth pixels.
__global__ void depth_stats_pass1_kernel(
    int W, int H, int sup_W, int sup_H,
    float d_min, float d_max,
    bool use_mask,
    const float* __restrict__ alpha,
    const float* __restrict__ roi_weight,
    const uint8_t* __restrict__ mask_band,
    const uint16_t* __restrict__ depth_u16,
    double* __restrict__ stats_accum) {
  __shared__ double s_w[256];
  __shared__ double s_wz[256];
  const int tid = threadIdx.x;
  const int hw = W * H;
  double loc_w = 0.0;
  double loc_wz = 0.0;
  for (int idx = blockIdx.x * blockDim.x + tid; idx < hw; idx += blockDim.x * gridDim.x) {
    const uint8_t band =
        (use_mask && mask_band) ? mask_band[idx] : static_cast<uint8_t>(MaskBand::Solid);
    if (band == static_cast<uint8_t>(MaskBand::Ignore) ||
        band == static_cast<uint8_t>(MaskBand::Sky)) {
      continue;
    }
    const float roi_w = roi_weight ? roi_weight[idx] : 1.0f;
    if (!(roi_w > 0.0f)) continue;
    const float a = alpha ? alpha[idx] : 1.0f;
    if (!(a > 0.05f) || !isfinite(a)) continue;
    const int x = idx % W;
    const int y = idx / W;
    float zp = 0.0f;
    if (!sample_depth_u16_smooth(x, y, W, H, sup_W, sup_H, d_min, d_max, depth_u16, zp)) {
      continue;
    }
    loc_w += double(roi_w);
    loc_wz += double(roi_w) * double(zp);
  }
  s_w[tid] = loc_w;
  s_wz[tid] = loc_wz;
  __syncthreads();
  for (int stride = 128; stride > 0; stride >>= 1) {
    if (tid < stride) {
      s_w[tid] += s_w[tid + stride];
      s_wz[tid] += s_wz[tid + stride];
    }
    __syncthreads();
  }
  if (tid == 0) {
    if (s_w[0] > 0.0) {
      atomicAdd(&stats_accum[0], s_w[0]);
      atomicAdd(&stats_accum[1], s_wz[0]);
    }
  }
}

__global__ void depth_stats_finalize1_kernel(
    const double* __restrict__ stats_accum,
    float* __restrict__ finals,
    float fixed_floor) {
  if (threadIdx.x != 0) return;
  if (fixed_floor > 0.0f) {
    finals[1] = fixed_floor;
    return;
  }
  const double sw = stats_accum[0];
  const float mean_z = (sw > 0.0) ? float(stats_accum[1] / sw) : 1.0f;
  finals[1] = fmaxf(0.05f * mean_z, 0.05f);
}

// Pass 1B: computes weighted mean_d and std_d of target inverse depth d = clamp(a/(z_prior+floor)+b, 0, 1/floor).
__global__ void depth_stats_pass2_kernel(
    int W, int H, int sup_W, int sup_H,
    float d_min, float d_max,
    float anc_a, float anc_b,
    bool use_mask,
    const float* __restrict__ alpha,
    const float* __restrict__ roi_weight,
    const uint8_t* __restrict__ mask_band,
    const uint16_t* __restrict__ depth_u16,
    const float* __restrict__ finals,
    double* __restrict__ stats_accum) {
  __shared__ double s_w[256];
  __shared__ double s_wd[256];
  __shared__ double s_wd2[256];
  const int tid = threadIdx.x;
  const int hw = W * H;
  const float floor_f = fmaxf(finals[1], 0.05f);
  const float p_max = 1.0f / floor_f;

  double loc_w = 0.0;
  double loc_wd = 0.0;
  double loc_wd2 = 0.0;
  for (int idx = blockIdx.x * blockDim.x + tid; idx < hw; idx += blockDim.x * gridDim.x) {
    const uint8_t band =
        (use_mask && mask_band) ? mask_band[idx] : static_cast<uint8_t>(MaskBand::Solid);
    if (band == static_cast<uint8_t>(MaskBand::Ignore) ||
        band == static_cast<uint8_t>(MaskBand::Sky)) {
      continue;
    }
    const float roi_w = roi_weight ? roi_weight[idx] : 1.0f;
    if (!(roi_w > 0.0f)) continue;
    const float a = alpha ? alpha[idx] : 1.0f;
    if (!(a > 0.05f) || !isfinite(a)) continue;
    const int x = idx % W;
    const int y = idx / W;
    float zp = 0.0f;
    if (!sample_depth_u16_smooth(x, y, W, H, sup_W, sup_H, d_min, d_max, depth_u16, zp)) {
      continue;
    }
    const float d_raw = anc_a / (zp + floor_f) + anc_b;
    if (!(d_raw > 0.0f) || !isfinite(d_raw)) continue;
    const double d = double(fminf(d_raw, p_max));
    const double w = double(roi_w);
    loc_w += w;
    loc_wd += w * d;
    loc_wd2 += w * d * d;
  }
  s_w[tid] = loc_w;
  s_wd[tid] = loc_wd;
  s_wd2[tid] = loc_wd2;
  __syncthreads();
  for (int stride = 128; stride > 0; stride >>= 1) {
    if (tid < stride) {
      s_w[tid] += s_w[tid + stride];
      s_wd[tid] += s_wd[tid + stride];
      s_wd2[tid] += s_wd2[tid + stride];
    }
    __syncthreads();
  }
  if (tid == 0) {
    if (s_w[0] > 0.0) {
      atomicAdd(&stats_accum[2], s_w[0]);
      atomicAdd(&stats_accum[3], s_wd[0]);
      atomicAdd(&stats_accum[4], s_wd2[0]);
    }
  }
}

__global__ void depth_stats_finalize2_kernel(
    const double* __restrict__ stats_accum,
    float* __restrict__ finals) {
  if (threadIdx.x != 0) return;
  const double sw = stats_accum[2];
  if (!(sw > 0.0)) {
    finals[0] = 0.0f;
    finals[2] = 0.0f;
    finals[3] = 0.0f;
    finals[4] = 1.0f;
    return;
  }
  const double mean_d = stats_accum[3] / sw;
  const double var_d = fmax(stats_accum[4] / sw - mean_d * mean_d, 0.0);
  const double std_d = sqrt(var_d);
  const float sigma_frame = float(fmax(0.5 * std_d, 0.02 * mean_d));
  finals[0] = 1.0f;
  finals[2] = float(mean_d);
  finals[3] = float(std_d);
  finals[4] = fmaxf(sigma_frame, 1e-5f);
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
//   - Layer 1: Anchored-SSI inverse-depth Geman-McClure + 4-neighbor gradient alignment
//   - Layer 2a: decoupled external camera-space normal -> rendered splat normal n_r
//   - Layer 3b: rendered-depth-smooth saturated depth distortion + mean-median consistency
//   - MRNF geometry error map (decoupled Solid normal defect)
__global__ void geometry_loss_kernel(
    int W, int H,
    int sup_W, int sup_H,
    float d_min, float d_max,
    float anc_a, float anc_b,
    float depth_sched,
    float norm_sched,
    float dist_sched,
    GeometryLossConfig cfg,
    const float* __restrict__ depth_finals,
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
    float* __restrict__ pixel_error_map,
    float* __restrict__ scalar_accum) {
  __shared__ float s_l[4][256];
  const int tid = threadIdx.y * blockDim.x + threadIdx.x;
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;

  float l_depth = 0.0f;
  float l_depth_grad = 0.0f;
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
    // Layer 1: Anchored-SSI inverse-depth Geman-McClure + 4-neighbor gradient alignment
    // ------------------------------------------------------------------
    if (cfg.use_depth_loss && cfg.depth_loss_weight > 0.0f && depth_sched > 0.0f &&
        depth_finals != nullptr && depth_finals[0] > 0.5f &&
        depth_u16 != nullptr && sup_W > 0 && sup_H > 0) {
      const float floor_f = fmaxf(depth_finals[1], 0.05f);
      const float sigma_d_frame = fmaxf(depth_finals[4], 1e-5f);
      const DepthPixelSample c = load_depth_pixel(
          x, y, W, H, sup_W, sup_H, d_min, d_max, anc_a, anc_b,
          floor_f, sigma_d_frame, inv_norm, cfg.use_mask,
          alpha, expected_depth, roi_weight, mask_band, depth_u16);
      if (c.ok) {
        const float w_scale = cfg.depth_loss_weight * depth_sched;
        float g_p = 0.0f;

        // Data term: strictly redescending Geman-McClure with quantization half-step deadband
        const float inv_2sig = 1.0f / (2.0f * c.sigma_eff);
        const float x_r = deadband_residual(c.p - c.d, c.delta_q) * inv_2sig;
        if (x_r != 0.0f) {
          const float w_data = w_scale * c.w_pix;
          l_depth += w_data * gm_rho(x_r);
          g_p += w_data * gm_psi(x_r) * inv_2sig;
        }

        // Spatial 4-neighbor inverse-depth gradient alignment (skips >5% depth jumps)
        if (cfg.depth_grad_weight > 0.0f) {
          const int ox[4] = {1, 0, -1, 0};
          const int oy[4] = {0, 1, 0, -1};
          for (int dir = 0; dir < 4; ++dir) {
            const DepthPixelSample n = load_depth_pixel(
                x + ox[dir], y + oy[dir], W, H, sup_W, sup_H, d_min, d_max, anc_a, anc_b,
                floor_f, sigma_d_frame, inv_norm, cfg.use_mask,
                alpha, expected_depth, roi_weight, mask_band, depth_u16);
            if (!n.ok) continue;
            const float z_mid = 0.5f * (c.z_prior + n.z_prior);
            if (fabsf(n.z_prior - c.z_prior) > cfg.depth_grad_jump_rel * z_mid) continue;
            const float sigma_pair = 0.5f * (c.sigma_eff + n.sigma_eff);
            const float inv_2sig_pair = 1.0f / (2.0f * sigma_pair);
            const float w_pair = w_scale * cfg.depth_grad_weight * fminf(c.w_pix, n.w_pix);
            if (dir < 2) {
              // Forward edges (+x, +y): count undirected edge loss once; dh/dp_c = -1
              const float h = (n.p - c.p) - (n.d - c.d);
              const float x_h = deadband_residual(h, c.delta_q + n.delta_q) * inv_2sig_pair;
              if (x_h != 0.0f) {
                l_depth_grad += w_pair * gm_rho(x_h);
                g_p -= w_pair * gm_psi(x_h) * inv_2sig_pair;
              }
            } else {
              // Backward edges (-x, -y): gradient contribution only; dh/dp_c = +1
              const float h = (c.p - n.p) - (c.d - n.d);
              const float x_h = deadband_residual(h, c.delta_q + n.delta_q) * inv_2sig_pair;
              if (x_h != 0.0f) {
                g_p += w_pair * gm_psi(x_h) * inv_2sig_pair;
              }
            }
          }
        }

        if (g_p != 0.0f) {
          const float g_dpred = g_p * (-c.p * c.p);
          if (cfg.value_only_geometry_grad) {
            v_dv += g_dpred / c.a_safe;
          } else {
            v_dc += g_dpred / c.a_safe;
            if (v_alpha) v_alpha[idx] += -g_dpred * (c.d_pred / c.a_safe);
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
    s_l[1][tid] = l_depth_grad;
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
    f3& out_nd_cam) {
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
  out_nd_cam = nd_cam;
  return true;
}

// Pass 2: Native fisheye / SO(3) rolling-shutter intrinsic normal consistency kernel.
//   - Cooperative 20x20 shared-memory tile (16x16 block + 2-pixel halo) for s=2 smooth n_d^exp.
//   - Intrinsic n_r <-> sg(n_d^exp(s=2)) with tight continuity & single-surface coherence gate
//     (|d_exp - d_med| <= max(3%, 1.5 cm)), zero external depth/normal dependency.
__global__ void normal_consistency_kernel(
    int W, int H,
    float nc_sched,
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
    float* __restrict__ v_normal_cam_value_only,
    float* __restrict__ scalar_accum) {
  constexpr int kPad = 2;
  constexpr int kTile = 16 + 2 * kPad;      // 20
  constexpr int kTileArea = kTile * kTile;  // 400

  __shared__ float s_dw[kTileArea][3];
  __shared__ float s_dexp[kTileArea];
  __shared__ float s_l_norm[256];

  const int tid = threadIdx.y * blockDim.x + threadIdx.x;
  const int bx = blockIdx.x * 16;
  const int by = blockIdx.y * 16;

  // Cooperative tile load (400 slots across 256 threads)
  for (int k = tid; k < kTileArea; k += 256) {
    const int lx = k % kTile;
    const int ly = k / kTile;
    const int gx = bx + lx - kPad;
    const int gy = by + ly - kPad;

    float d_exp_val = 0.0f;
    f3 dw = {0.0f, 0.0f, 1.0f};

    if (gx >= 0 && gx < W && gy >= 0 && gy < H) {
      const int gidx = gy * W + gx;
      const uint8_t band =
          (cfg.use_mask && mask_band) ? mask_band[gidx] : static_cast<uint8_t>(MaskBand::Solid);
      if (band == static_cast<uint8_t>(MaskBand::Solid)) {
        const float a = alpha ? alpha[gidx] : 1.0f;
        if (a >= 0.85f && expected_depth != nullptr) {
          const float d = expected_depth[gidx] / a;
          if (d > 1e-3f && isfinite(d)) {
            d_exp_val = d;
            f3 o_tmp;
            generate_pixel_ray(cam, gx, gy, o_tmp, dw);
          }
        }
      }
    }

    s_dw[k][0] = dw.x;
    s_dw[k][1] = dw.y;
    s_dw[k][2] = dw.z;
    s_dexp[k] = d_exp_val;
  }
  __syncthreads();

  const int x = bx + threadIdx.x;
  const int y = by + threadIdx.y;
  float l_norm_add = 0.0f;

  if (x >= 2 && x + 2 < W && y >= 2 && y + 2 < H) {
    const int idx0 = y * W + x;
    const int hw = W * H;
    const int tx = threadIdx.x + kPad;
    const int ty = threadIdx.y + kPad;
    const int c_slot = ty * kTile + tx;

    const float d0_exp = s_dexp[c_slot];
    const float roi_w = roi_weight ? roi_weight[idx0] : 1.0f;

    if (roi_w > 0.0f && d0_exp > 0.0f) {
      constexpr int s = 2;
      const int slotL = c_slot - s;
      const int slotR = c_slot + s;
      const int slotU = c_slot - s * kTile;
      const int slotD = c_slot + s * kTile;

      const float dL = s_dexp[slotL];
      const float dR = s_dexp[slotR];
      const float dU = s_dexp[slotU];
      const float dD = s_dexp[slotD];
      const float dmL = s_dexp[c_slot - 1];
      const float dmR = s_dexp[c_slot + 1];
      const float dmU = s_dexp[c_slot - kTile];
      const float dmD = s_dexp[c_slot + kTile];

      if (dL > 0.0f && dR > 0.0f && dU > 0.0f && dD > 0.0f &&
          dmL > 0.0f && dmR > 0.0f && dmU > 0.0f && dmD > 0.0f) {
        const float d_ref = fmaxf(d0_exp, 0.1f);
        const float max_end_diff = fmaxf(fmaxf(fabsf(dL - d0_exp), fabsf(dR - d0_exp)),
                                         fmaxf(fabsf(dU - d0_exp), fabsf(dD - d0_exp)));
        const float max_mid_diff = fmaxf(fmaxf(fabsf(dmL - d0_exp), fabsf(dmR - d0_exp)),
                                         fmaxf(fabsf(dmU - d0_exp), fabsf(dmD - d0_exp)));

        if (max_end_diff <= 0.04f * d_ref && max_mid_diff <= 0.03f * d_ref) {
          bool single_surface_ok = true;
          if (median_depth != nullptr) {
            const float dm = median_depth[idx0];
            single_surface_ok =
                (dm > 1e-3f) && (fabsf(d0_exp - dm) <= fmaxf(0.03f * d0_exp, 0.015f));
          }
          if (single_surface_ok) {
            const f3 dw0 = make_f3(s_dw[c_slot][0], s_dw[c_slot][1], s_dw[c_slot][2]);
            const f3 dwL = make_f3(s_dw[slotL][0], s_dw[slotL][1], s_dw[slotL][2]);
            const f3 dwR = make_f3(s_dw[slotR][0], s_dw[slotR][1], s_dw[slotR][2]);
            const f3 dwU = make_f3(s_dw[slotU][0], s_dw[slotU][1], s_dw[slotU][2]);
            const f3 dwD = make_f3(s_dw[slotD][0], s_dw[slotD][1], s_dw[slotD][2]);

            const float s0 = pixel_rs_time(cam, x, y);
            const float sL = pixel_rs_time(cam, x - s, y);
            const float sR = pixel_rs_time(cam, x + s, y);
            const float sU = pixel_rs_time(cam, x, y - s);
            const float sD = pixel_rs_time(cam, x, y + s);
            const f3 rs_w = make_f3(cam.rs_rot[0], cam.rs_rot[1], cam.rs_rot[2]);
            const f3 rs_d_w = cam.has_rolling_shutter
                                  ? mul_mat3_t(cam.R_w2c, make_f3(cam.rs_trans[0], cam.rs_trans[1], cam.rs_trans[2]))
                                  : make_f3(0.0f, 0.0f, 0.0f);

            f3 nd_cam;
            if (compute_ray_depth_normal(
                    cam, rs_d_w, rs_w,
                    s0, sL, sR, sU, sD,
                    d0_exp, dL, dR, dU, dD,
                    dw0, dwL, dwR, dwU, dwD,
                    nd_cam)) {
              const float px = normal_cam[0 * hw + idx0];
              const float py = normal_cam[1 * hw + idx0];
              const float pz = normal_cam[2 * hw + idx0];
              const float norm_sq = px * px + py * py + pz * pz;
              if (norm_sq > 1e-8f) {
                const float inv_norm =
                    (valid_count_dev != nullptr) ? (1.0f / fmaxf(*valid_count_dev, 1.0f)) : (1.0f / float(hw));
                const float grad_mag = (gt_rgb != nullptr) ? rgb_sobel_grad_mag(gt_rgb, x, y, W, H, hw) : 0.0f;
                const float inv_nr = rsqrtf(norm_sq);
                const float nx = px * inv_nr;
                const float ny = py * inv_nr;
                const float nz = pz * inv_nr;
                const float dot_nc = nx * nd_cam.x + ny * nd_cam.y + nz * nd_cam.z;
                const float u_nc = fmaxf(0.0f, 1.0f - dot_nc);
                constexpr float kCc = 0.25f;
                const float w_edge_mild =
                    (cfg.edge_beta > 0.0f) ? expf(-0.5f * cfg.edge_beta * grad_mag) : 1.0f;
                const float w_nc =
                    cfg.normal_consistency_weight * nc_sched * w_edge_mild * roi_w * inv_norm;
                l_norm_add += w_nc * kCc * log1pf(u_nc / kCc);

                const float scale_nc = (w_nc * kCc) / (kCc + u_nc);
                v_normal_cam_value_only[0 * hw + idx0] += -scale_nc * (nd_cam.x - dot_nc * nx) * inv_nr;
                v_normal_cam_value_only[1 * hw + idx0] += -scale_nc * (nd_cam.y - dot_nc * ny) * inv_nr;
                v_normal_cam_value_only[2 * hw + idx0] += -scale_nc * (nd_cam.z - dot_nc * nz) * inv_nr;
              }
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

DepthAnchor fit_depth_anchor_from_samples(const std::vector<std::pair<float, float>>& pairs,
                                          size_t min_samples) {
  DepthAnchor identity{};
  min_samples = std::max<size_t>(3, min_samples);

  std::vector<float> z_priors;
  std::vector<float> z_anchors;
  z_priors.reserve(pairs.size());
  z_anchors.reserve(pairs.size());
  for (const auto& [zp, za] : pairs) {
    if (std::isfinite(zp) && std::isfinite(za) && zp > 0.05f && za > 0.05f) {
      z_priors.push_back(zp);
      z_anchors.push_back(za);
    }
  }
  const size_t n = z_priors.size();
  identity.samples = static_cast<int>(n);
  if (n < min_samples) {
    return identity;
  }

  std::vector<float> z_sorted = z_anchors;
  std::nth_element(z_sorted.begin(), z_sorted.begin() + ptrdiff_t(n / 2), z_sorted.end());
  const float median_z = z_sorted[n / 2];
  const float floor_f = std::max(0.05f, 0.05f * median_z);

  std::vector<double> ts(n);
  std::vector<double> ys(n);
  double sum_t = 0.0;
  double sum_y = 0.0;
  for (size_t i = 0; i < n; ++i) {
    ts[i] = 1.0 / (double(z_priors[i]) + double(floor_f));
    ys[i] = 1.0 / (double(z_anchors[i]) + double(floor_f));
    sum_t += ts[i];
    sum_y += ys[i];
  }
  const double mean_t_all = sum_t / double(n);
  const double mean_y_all = sum_y / double(n);
  double var_t_all = 0.0;
  for (size_t i = 0; i < n; ++i) {
    const double dt = ts[i] - mean_t_all;
    var_t_all += dt * dt;
  }
  var_t_all /= double(n);
  if (!(var_t_all > 1e-8)) {
    return identity;
  }

  struct LsFit {
    bool usable = false;
    double a = 1.0;
    double b = 0.0;
    double corr = 0.0;
    size_t inliers = 0;
  };
  auto run_ls = [&](const auto& accept) -> LsFit {
    double st = 0.0, sy = 0.0, stt = 0.0, syy = 0.0, sty = 0.0;
    size_t m = 0;
    for (size_t i = 0; i < n; ++i) {
      if (!accept(i)) continue;
      st += ts[i];
      sy += ys[i];
      stt += ts[i] * ts[i];
      syy += ys[i] * ys[i];
      sty += ts[i] * ys[i];
      ++m;
    }
    LsFit fit{};
    if (m < min_samples) return fit;
    const double inv_m = 1.0 / double(m);
    const double mt = st * inv_m;
    const double my = sy * inv_m;
    const double vt = std::max(stt * inv_m - mt * mt, 0.0);
    const double vy = std::max(syy * inv_m - my * my, 0.0);
    const double cov = sty * inv_m - mt * my;
    if (!(vt > 1e-12) || !(vy > 1e-12)) return fit;
    fit.a = cov / (vt + 1.5e-5);
    fit.b = my - fit.a * mt;
    fit.corr = cov / std::sqrt(vt * vy);
    fit.inliers = m;
    fit.usable = std::isfinite(fit.a) && std::isfinite(fit.b) && std::isfinite(fit.corr);
    return fit;
  };

  // Deterministic LMedS consensus on up to 512 evenly spaced points (50% breakdown point)
  std::vector<size_t> score_idx;
  const size_t stride = std::max<size_t>(1, n / 512);
  score_idx.reserve(std::min<size_t>(n, 512) + 1);
  for (size_t i = 0; i < n; i += stride) score_idx.push_back(i);
  std::vector<double> scratch_res(score_idx.size());

  auto median_abs_residual = [&](double a, double b) -> double {
    const size_t m = score_idx.size();
    for (size_t k = 0; k < m; ++k) {
      const size_t idx = score_idx[k];
      scratch_res[k] = std::abs(ys[idx] - (a * ts[idx] + b));
    }
    std::nth_element(scratch_res.begin(), scratch_res.begin() + ptrdiff_t(m / 2), scratch_res.end());
    return scratch_res[m / 2];
  };

  double best_a = 1.0;
  double best_b = 0.0;
  double best_med = median_abs_residual(1.0, 0.0);

  const LsFit initial = run_ls([](size_t) { return true; });
  if (initial.usable && initial.a >= 0.5 && initial.a <= 2.0) {
    const double m_init = median_abs_residual(initial.a, initial.b);
    if (m_init < best_med) {
      best_med = m_init;
      best_a = initial.a;
      best_b = initial.b;
    }
  }

  uint32_t rng = (0x9e3779b9u ^ static_cast<uint32_t>(n)) | 1u;
  auto next_u32 = [&rng]() {
    rng ^= rng << 13;
    rng ^= rng >> 17;
    rng ^= rng << 5;
    return rng;
  };
  constexpr int kRansacTrials = 192;
  for (int it = 0; it < kRansacTrials; ++it) {
    const size_t i0 = next_u32() % n;
    const size_t i1 = next_u32() % n;
    const double dt = ts[i1] - ts[i0];
    if (std::abs(dt) < 1e-6) continue;
    const double a = (ys[i1] - ys[i0]) / dt;
    if (!(a >= 0.5 && a <= 2.0)) continue;
    const double b = ys[i0] - a * ts[i0];
    const double med = median_abs_residual(a, b);
    if (med < best_med) {
      best_med = med;
      best_a = a;
      best_b = b;
    }
  }

  // Two-round MAD-trimmed least-squares refit
  std::vector<double> abs_res(n);
  double cur_a = best_a;
  double cur_b = best_b;
  LsFit refined{};
  for (int round = 0; round < 2; ++round) {
    for (size_t i = 0; i < n; ++i) {
      abs_res[i] = std::abs(ys[i] - (cur_a * ts[i] + cur_b));
    }
    std::nth_element(abs_res.begin(), abs_res.begin() + ptrdiff_t(n / 2), abs_res.end());
    const double mad_sigma = 1.4826 * abs_res[n / 2];
    const double eps = std::max(3.0 * mad_sigma, 1e-4 * std::max(1.0, mean_y_all));
    refined = run_ls([&](size_t i) {
      return std::abs(ys[i] - (cur_a * ts[i] + cur_b)) <= eps;
    });
    if (!refined.usable) return identity;
    cur_a = refined.a;
    cur_b = refined.b;
  }

  const size_t min_inliers = std::max(min_samples, n / 2);
  if (!refined.usable || refined.inliers < min_inliers ||
      refined.corr < 0.80 || refined.a < 0.75 || refined.a > 1.35) {
    identity.corr = static_cast<float>(refined.corr);
    identity.samples = static_cast<int>(refined.inliers);
    return identity;
  }

  // Sanity check: median target inverse depth must stay strictly positive
  std::vector<double> t_sorted = ts;
  std::nth_element(t_sorted.begin(), t_sorted.begin() + ptrdiff_t(n / 2), t_sorted.end());
  const double pred_mid = refined.a * t_sorted[n / 2] + refined.b;
  if (!(pred_mid > 0.05 * mean_y_all)) {
    return identity;
  }

  DepthAnchor out{};
  out.a = static_cast<float>(refined.a);
  out.b = static_cast<float>(refined.b);
  out.floor = floor_f;
  out.corr = static_cast<float>(refined.corr);
  out.samples = static_cast<int>(refined.inliers);
  out.valid = true;
  return out;
}

DepthAnchor fit_camera_depth_anchor_fisheye(const CameraFrameMeta& cam,
                                            std::span<const float> sfm_xyz,
                                            int sup_w,
                                            int sup_h,
                                            const uint16_t* depth_u16,
                                            const uint8_t* mask_band_sup,
                                            float d_min,
                                            float d_max,
                                            size_t min_samples,
                                            const uint8_t* mask_packed_2bit,
                                            int mask_w,
                                            int mask_h) {
  DepthAnchor identity{};
  if (depth_u16 == nullptr || sup_w <= 0 || sup_h <= 0 ||
      cam.width <= 0 || cam.height <= 0 || cam.fx <= 0.0f || cam.fy <= 0.0f ||
      !(d_max > d_min) || !(d_max > 0.0f)) {
    return identity;
  }
  const size_t num_pts = sfm_xyz.size() / 3;
  if (num_pts < min_samples) {
    return identity;
  }

  const double sx = double(sup_w) / double(cam.width);
  const double sy = double(sup_h) / double(cam.height);
  const bool is_fisheye = (cam.model_id != 1);
  const float max_theta = is_fisheye ? raster::detail::fisheye_max_theta(cam.dist) : 1.55f;
  const float max_dist = std::max(d_max * 2.0f, 5.0f);

  const int cell_w = (sup_w + 3) / 4;
  const int cell_h = (sup_h + 3) / 4;
  std::vector<float> cell_front(size_t(cell_w) * size_t(cell_h),
                                std::numeric_limits<float>::infinity());
  struct Candidate {
    int cell_idx;
    float z_prior;
    float z_ray;
  };
  std::vector<Candidate> cands;
  cands.reserve(std::min<size_t>(num_pts, 8192));

  const float* R = cam.R_w2c;
  const float* t = cam.t_w2c;
  const double k1 = cam.dist[0], k2 = cam.dist[1], k3 = cam.dist[2], k4 = cam.dist[3];

  const size_t pt_stride = std::max<size_t>(1, num_pts / 250000);
  for (size_t i = 0; i < num_pts; i += pt_stride) {
    const double wx = sfm_xyz[i * 3 + 0];
    const double wy = sfm_xyz[i * 3 + 1];
    const double wz = sfm_xyz[i * 3 + 2];
    const double cx = R[0] * wx + R[1] * wy + R[2] * wz + t[0];
    const double cy = R[3] * wx + R[4] * wy + R[5] * wz + t[1];
    const double cz = R[6] * wx + R[7] * wy + R[8] * wz + t[2];

    const double r_ray = std::sqrt(cx * cx + cy * cy + cz * cz);
    if (!(r_ray > 0.10) || r_ray > double(max_dist)) continue;

    double u_img = 0.0;
    double v_img = 0.0;
    if (is_fisheye) {
      const double r_xy = std::hypot(cx, cy);
      const double theta = std::atan2(r_xy, cz);
      if (!(theta >= 0.0) || theta > double(max_theta)) continue;
      const double t2 = theta * theta;
      const double t4 = t2 * t2;
      const double t6 = t4 * t2;
      const double t8 = t4 * t4;
      const double theta_d = theta * (1.0 + k1 * t2 + k2 * t4 + k3 * t6 + k4 * t8);
      const double inv_r = (r_xy > 1e-12) ? (theta_d / r_xy) : 1.0;
      u_img = double(cam.fx) * (cx * inv_r) + double(cam.cx);
      v_img = double(cam.fy) * (cy * inv_r) + double(cam.cy);
    } else {
      if (!(cz > 0.05)) continue;
      u_img = double(cam.fx) * (cx / cz) + double(cam.cx);
      v_img = double(cam.fy) * (cy / cz) + double(cam.cy);
    }

    const int u_sup = static_cast<int>(std::floor(u_img * sx));
    const int v_sup = static_cast<int>(std::floor(v_img * sy));
    if (u_sup < 0 || u_sup >= sup_w || v_sup < 0 || v_sup >= sup_h) continue;

    // Mask gate (skip Ignore and Sky)
    uint8_t band = static_cast<uint8_t>(MaskBand::Solid);
    if (mask_band_sup != nullptr) {
      band = mask_band_sup[v_sup * sup_w + u_sup];
    } else if (mask_packed_2bit != nullptr && mask_w > 0 && mask_h > 0) {
      const int mx = sup_coord(u_sup, sup_w, mask_w);
      const int my = sup_coord(v_sup, sup_h, mask_h);
      band = geosun::UnpackMaskBand2Bit(mask_packed_2bit, size_t(my) * size_t(mask_w) + size_t(mx));
    }
    if (band == static_cast<uint8_t>(MaskBand::Ignore) ||
        band == static_cast<uint8_t>(MaskBand::Sky)) {
      continue;
    }

    float z_prior = 0.0f;
    if (!decode_depth_u16(depth_u16[v_sup * sup_w + u_sup], d_min, d_max, z_prior)) {
      continue;
    }
    // Skip >5% depth jump boundaries in the monocular prior
    bool is_edge = false;
    const int ox[4] = {-1, 1, 0, 0};
    const int oy[4] = {0, 0, -1, 1};
    for (int k = 0; k < 4; ++k) {
      const int nu = u_sup + ox[k];
      const int nv = v_sup + oy[k];
      if (nu < 0 || nu >= sup_w || nv < 0 || nv >= sup_h) continue;
      float zn = 0.0f;
      if (decode_depth_u16(depth_u16[nv * sup_w + nu], d_min, d_max, zn)) {
        if (std::abs(zn - z_prior) > 0.05f * z_prior) {
          is_edge = true;
          break;
        }
      }
    }
    if (is_edge) continue;

    const int cell_idx = (v_sup >> 2) * cell_w + (u_sup >> 2);
    const float zr = static_cast<float>(r_ray);
    if (zr < cell_front[size_t(cell_idx)]) {
      cell_front[size_t(cell_idx)] = zr;
    }
    cands.push_back(Candidate{cell_idx, z_prior, zr});
  }

  std::vector<std::pair<float, float>> pairs;
  pairs.reserve(cands.size());
  for (const auto& c : cands) {
    if (c.z_ray <= 1.15f * cell_front[size_t(c.cell_idx)]) {
      pairs.emplace_back(c.z_prior, c.z_ray);
    }
  }
  return fit_depth_anchor_from_samples(pairs, min_samples);
}

void GeometryLossRunner::compute(
    const GeometryLossConfig& cfg,
    const GeometryLossInput& in,
    GeometryLossOutput& out,
    cudaStream_t stream) {
  if (in.width <= 0 || in.height <= 0) return;

  const bool has_schedule = (cfg.total_iterations > 0);
  const float progress =
      has_schedule ? std::clamp(float(in.iter) / float(cfg.total_iterations), 0.0f, 1.0f) : 0.0f;

  // 1) Layer 1 Anchored-SSI depth schedule: smooth exponential decay 1.0 -> depth_late_floor (0.10x)
  float depth_sched = 1.0f;
  if (has_schedule) {
    const float fl = std::clamp(cfg.depth_late_floor, 1e-4f, 1.0f);
    depth_sched = std::pow(fl, progress);
  }

  // 2) Common 8%->15% linear ramp (shared by external normal and distortion)
  float ramp_geom = 1.0f;
  if (in.iter < cfg.geom_ramp_start_iter) {
    ramp_geom = 0.0f;
  } else if (cfg.geom_ramp_iters > 0) {
    ramp_geom = std::clamp(
        float(in.iter - cfg.geom_ramp_start_iter) / float(cfg.geom_ramp_iters), 0.0f, 1.0f);
  }

  // 3) Layer 2a external splat-normal schedule: 8%->15% ramp, 15%->60% full, 60%->100% cosine to 0.25 floor
  float norm_ramp = (in.iter >= cfg.normal_start_iter) ? 1.0f : 0.0f;
  if (has_schedule && norm_ramp > 0.0f && cfg.geom_ramp_iters > 0) {
    norm_ramp = std::clamp(
        float(in.iter - cfg.normal_start_iter) / float(cfg.geom_ramp_iters), 0.0f, 1.0f);
  }
  float norm_sched = norm_ramp;
  if (has_schedule && norm_sched > 0.0f && progress > cfg.normal_fade_start_fraction) {
    const float span = std::max(1.0f - cfg.normal_fade_start_fraction, 1e-6f);
    const float t = std::clamp((progress - cfg.normal_fade_start_fraction) / span, 0.0f, 1.0f);
    const float fl = std::clamp(cfg.normal_late_floor, 0.0f, 1.0f);
    norm_sched *= fl + (1.0f - fl) * 0.5f * (1.0f + std::cos(kPiF * t));
  }

  // 4) Layer 2c intrinsic normal consistency schedule: 15%->25% linear ramp, held 1.0 to 100%
  float nc_sched = (in.iter >= cfg.normal_start_iter) ? 1.0f : 0.0f;
  if (has_schedule) {
    nc_sched = std::clamp((progress - 0.15f) / 0.10f, 0.0f, 1.0f);
  }

  // 5) Layer 3b distortion schedule: 8%->15% ramp to 1.0x, hold 15%->35%, linear 1.0x->1.5x from 35%->100%
  float dist_sched = ramp_geom;
  if (has_schedule && progress > 0.35f) {
    const float t = std::clamp((progress - 0.35f) / 0.65f, 0.0f, 1.0f);
    dist_sched *= 1.0f + (std::max(cfg.distortion_late_multiplier, 1.0f) - 1.0f) * t;
  }

  const bool record_scalars = cfg.download_scalars || (cfg.async_scalar_dst != nullptr);
  if (record_scalars) {
    scalar_accum_.resize(4, stream);
    scalar_accum_.zero(stream);
  }

  const bool do_depth =
      cfg.use_depth_loss && cfg.depth_loss_weight > 0.0f && depth_sched > 0.0f &&
      in.depth_u16 != nullptr && in.sup_width > 0 && in.sup_height > 0 &&
      in.depth_max_m > in.depth_min_m && in.depth_max_m > 0.0f;
  const float anc_a = in.depth_anchor.valid ? in.depth_anchor.a : 1.0f;
  const float anc_b = in.depth_anchor.valid ? in.depth_anchor.b : 0.0f;
  const float fixed_floor = (in.depth_anchor.valid && in.depth_anchor.floor > 0.0f)
                                ? in.depth_anchor.floor
                                : 0.0f;

  if (do_depth) {
    depth_stats_accum_.resize(6, stream);
    depth_stats_accum_.zero(stream);
    depth_finals_.resize(6, stream);
    const int hw = in.width * in.height;
    const int stat_blocks = std::min((hw + 255) / 256, 256);

    if (fixed_floor <= 0.0f) {
      depth_stats_pass1_kernel<<<stat_blocks, 256, 0, stream>>>(
          in.width, in.height, in.sup_width, in.sup_height,
          in.depth_min_m, in.depth_max_m, cfg.use_mask,
          in.alpha, in.roi_weight, in.mask_band, in.depth_u16,
          depth_stats_accum_.data());
      GSPLAT_CUDA_CHECK(cudaGetLastError());
    }
    depth_stats_finalize1_kernel<<<1, 1, 0, stream>>>(
        depth_stats_accum_.data(), depth_finals_.data(), fixed_floor);
    GSPLAT_CUDA_CHECK(cudaGetLastError());

    depth_stats_pass2_kernel<<<stat_blocks, 256, 0, stream>>>(
        in.width, in.height, in.sup_width, in.sup_height,
        in.depth_min_m, in.depth_max_m, anc_a, anc_b, cfg.use_mask,
        in.alpha, in.roi_weight, in.mask_band, in.depth_u16,
        depth_finals_.data(), depth_stats_accum_.data());
    GSPLAT_CUDA_CHECK(cudaGetLastError());

    depth_stats_finalize2_kernel<<<1, 1, 0, stream>>>(
        depth_stats_accum_.data(), depth_finals_.data());
    GSPLAT_CUDA_CHECK(cudaGetLastError());
  }

  const dim3 block(16, 16);
  const dim3 grid((in.width + 15) / 16, (in.height + 15) / 16);

  // Pass 1: Anchored-SSI depth + gradient alignment, decoupled n_r, rendered-depth-smooth distortion
  geometry_loss_kernel<<<grid, block, 0, stream>>>(
      in.width, in.height,
      in.sup_width, in.sup_height,
      in.depth_min_m, in.depth_max_m,
      anc_a, anc_b,
      depth_sched,
      norm_sched,
      dist_sched,
      cfg,
      do_depth ? depth_finals_.data() : nullptr,
      in.gt_rgb,
      in.alpha, in.expected_depth, in.median_depth, in.depth_m2, in.normal_cam,
      in.roi_weight, in.valid_count_dev, in.mask_band, in.depth_u16, in.normal_oct16,
      out.v_alpha, out.v_expected_depth_coupled, out.v_expected_depth_value_only,
      out.v_median_depth, out.v_depth_m2, out.v_normal_cam_value_only,
      out.pixel_error_map,
      record_scalars ? scalar_accum_.data() : nullptr);
  GSPLAT_CUDA_CHECK(cudaGetLastError());

  // Pass 2: native fisheye/SO(3)-RS intrinsic normal consistency n_r <-> sg(n_d^exp(s=2))
  const bool run_2c = cfg.normal_consistency_weight > 0.0f && nc_sched > 0.0f &&
                      in.expected_depth != nullptr && in.normal_cam != nullptr &&
                      in.alpha != nullptr && out.v_normal_cam_value_only != nullptr;
  const bool cam_valid = (in.cam.width == in.width && in.cam.height == in.height &&
                          in.cam.fx > 0.0f && in.cam.fy > 0.0f);
  if (cam_valid && run_2c) {
    raster::CameraViewPod cam_local = in.cam;
    if (cam_local.model_id != 1 && cam_local.max_theta <= 0.0f) {
      cam_local.max_theta = raster::detail::fisheye_max_theta(cam_local.dist);
    }
    normal_consistency_kernel<<<grid, block, 0, stream>>>(
        in.width, in.height,
        nc_sched,
        cfg,
        cam_local,
        in.gt_rgb,
        in.alpha, in.expected_depth, in.median_depth, in.normal_cam,
        in.roi_weight, in.valid_count_dev, in.mask_band,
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
    out.depth_loss = h_scalars_.data()[0] + h_scalars_.data()[1];
    out.normal_loss = h_scalars_.data()[2];
    out.distortion_loss = h_scalars_.data()[3];
  }
}

}  // namespace geosun::splat
