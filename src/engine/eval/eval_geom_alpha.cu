/* Copyright (c) 2026 Geosun. All rights reserved. */

#include "engine/eval/eval_geom_alpha.hpp"

#include "base/cuda_check.hpp"
#include "model/types.hpp"

#include <algorithm>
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
  const float u = float(q) / 65535.0f;
  const float t = clampf((u - 0.02f) / 0.98f, 0.0f, 1.0f);
  out_d = d_min + t * (d_max - d_min);
  return true;
}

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

__device__ __forceinline__ bool is_boundary_deadzone(
    int sx, int sy, int sup_W, int sup_H,
    float d_gt, float d_min, float d_max,
    const uint16_t* depth_u16) {
  const float edge_tol = fmaxf(0.05f, 0.05f * d_gt);
  for (int oy = -1; oy <= 1; ++oy) {
    const int ny = sy + oy;
    if (ny < 0 || ny >= sup_H) return true;
    for (int ox = -1; ox <= 1; ++ox) {
      const int nx = sx + ox;
      if (nx < 0 || nx >= sup_W) return true;
      float d_n = 0.0f;
      if (!decode_depth_u16(depth_u16[ny * sup_W + nx], d_min, d_max, d_n)) {
        return true;
      }
      if (fabsf(d_n - d_gt) > edge_tol) {
        return true;
      }
    }
  }
  return false;
}

// accum[0..9]:
//   0: alpha_sum, 1: hole95_cnt, 2: hole50_cnt, 3: solid_cnt,
//   4: mae_sum, 5: absrel_sum, 6: sqerr_sum, 7: depth_cnt,
//   8: floater_sum, 9: floater_cnt
__global__ void eval_geom_alpha_kernel(
    int W, int H,
    const float* __restrict__ alpha_hw,
    const float* __restrict__ expected_depth_hw,
    const float* __restrict__ median_depth_hw,
    const uint8_t* __restrict__ mask_band,
    bool use_mask,
    int sup_W, int sup_H,
    const uint16_t* __restrict__ depth_u16,
    float d_min, float d_max,
    double* __restrict__ accum) {
  __shared__ double s_red[10][256];
  const int tid = threadIdx.y * blockDim.x + threadIdx.x;
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;

  double v[10] = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

  if (x < W && y < H) {
    const int idx = y * W + x;
    bool is_solid = true;
    if (use_mask && mask_band != nullptr) {
      is_solid = (mask_band[idx] == static_cast<uint8_t>(MaskBand::Solid));
    }

    if (is_solid) {
      const float a = clampf(alpha_hw[idx], 0.0f, 1.0f);
      v[0] = double(a);
      v[1] = (a < 0.95f) ? 1.0 : 0.0;
      v[2] = (a < 0.50f) ? 1.0 : 0.0;
      v[3] = 1.0;

      if (depth_u16 != nullptr && median_depth_hw != nullptr &&
          sup_W > 0 && sup_H > 0 && d_max > d_min && d_max > 0.0f && a >= 0.50f) {
        const float d_med = median_depth_hw[idx];
        if (d_med > 0.0f && isfinite(d_med)) {
          float d_gt = 0.0f;
          if (sample_depth_bilinear_edge_aware(
                  x, y, W, H, sup_W, sup_H, d_min, d_max, depth_u16, d_gt) &&
              d_gt > 0.0f) {
            const int sx = sup_coord(x, W, sup_W);
            const int sy = sup_coord(y, H, sup_H);
            if (!is_boundary_deadzone(sx, sy, sup_W, sup_H, d_gt, d_min, d_max, depth_u16)) {
              const double err = fabs(double(d_med) - double(d_gt));
              v[4] = err;
              v[5] = err / double(d_gt);
              v[6] = err * err;
              v[7] = 1.0;

              if (expected_depth_hw != nullptr) {
                const float d_exp_pre = expected_depth_hw[idx];
                if (d_exp_pre > 0.0f && isfinite(d_exp_pre)) {
                  const double d_exp_norm = double(d_exp_pre) / double(a);
                  v[8] = fabs(d_exp_norm - double(d_med));
                  v[9] = 1.0;
                }
              }
            }
          }
        }
      }
    }
  }

#pragma unroll
  for (int k = 0; k < 10; ++k) s_red[k][tid] = v[k];
  __syncthreads();

  for (int stride = 128; stride > 0; stride >>= 1) {
    if (tid < stride) {
#pragma unroll
      for (int k = 0; k < 10; ++k) s_red[k][tid] += s_red[k][tid + stride];
    }
    __syncthreads();
  }
  if (tid == 0) {
#pragma unroll
    for (int k = 0; k < 10; ++k) {
      if (s_red[k][0] != 0.0) atomicAdd(&accum[k], s_red[k][0]);
    }
  }
}

}  // namespace

GeomAlphaMetrics compute_geom_alpha_metrics(
    int width,
    int height,
    const float* alpha_hw,
    const float* expected_depth_hw,
    const float* median_depth_hw,
    const uint8_t* mask_band,
    bool use_mask,
    int sup_w,
    int sup_h,
    const uint16_t* depth_u16,
    float depth_min_m,
    float depth_max_m,
    GpuBuffer<double>& accum_buf,
    cudaStream_t stream) {
  GeomAlphaMetrics out{};
  if (width <= 0 || height <= 0 || alpha_hw == nullptr) return out;

  accum_buf.resize(10, stream);
  accum_buf.zero(stream);

  const dim3 block(16, 16);
  const dim3 grid((width + 15) / 16, (height + 15) / 16);
  eval_geom_alpha_kernel<<<grid, block, 0, stream>>>(
      width, height, alpha_hw, expected_depth_hw, median_depth_hw,
      mask_band, use_mask, sup_w, sup_h, depth_u16, depth_min_m, depth_max_m,
      accum_buf.data());
  GSPLAT_CUDA_CHECK(cudaGetLastError());

  std::vector<double> h;
  accum_buf.download(h, stream);
  if (h.size() < 10) return out;

  if (h[3] > 0.5) {
    out.has_alpha = true;
    out.alpha_mean = static_cast<float>(h[0] / h[3]);
    out.hole_ratio_95 = static_cast<float>(h[1] / h[3]);
    out.hole_ratio_50 = static_cast<float>(h[2] / h[3]);
  }
  if (h[7] > 0.5) {
    out.has_depth = true;
    out.depth_valid_pixels = static_cast<uint64_t>(std::llround(h[7]));
    out.depth_mae_m = static_cast<float>(h[4] / h[7]);
    out.depth_absrel = static_cast<float>(h[5] / h[7]);
    out.depth_rmse_m = static_cast<float>(std::sqrt(std::max(0.0, h[6] / h[7])));
    if (h[9] > 0.5) {
      out.depth_floater_gap_m = static_cast<float>(h[8] / h[9]);
    }
  }
  return out;
}

}  // namespace geosun::splat
