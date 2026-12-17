/* Copyright (c) 2026 Geosun. All rights reserved. */

#include "engine/appearance/physical_appearance_chain.hpp"

#include "base/cuda_check.hpp"
#include "model/types.hpp"

#include <algorithm>
#include <cmath>

namespace geosun::splat {
namespace {

constexpr float kLn2 = 0.6931471805599453f;
constexpr float kAdamBeta1 = 0.7f;
constexpr float kAdamBeta2 = 0.85f;
constexpr float kGlareBeta1 = 0.92f;
constexpr float kGlareBeta2 = 0.999f;
constexpr float kExposureAdamEps = 1e-4f;
constexpr float kGridAdamEps = 1e-6f;

__device__ __forceinline__ float clampf(float x, float lo, float hi) {
  return fminf(fmaxf(x, lo), hi);
}

__device__ __forceinline__ float compute_log_depth_norm(float d_fg, float log_d_min, float inv_log_span) {
  float ld = logf(fmaxf(d_fg, 1e-4f));
  return clampf((ld - log_d_min) * inv_log_span, 0.0f, 1.0f);
}

__device__ __forceinline__ bool resolve_bilat_depth_m(
    int x, int y, int W, int H,
    const uint16_t* __restrict__ depth_u16,
    int sup_w, int sup_h,
    float d_min, float d_max,
    const float* __restrict__ expected_depth,
    const float* __restrict__ alpha,
    float& out_d) {
  if (depth_u16 && sup_w > 0 && sup_h > 0 && d_max > d_min && d_max > 0.0f) {
    const int sx = max(0, min(sup_w - 1, int((float(x) + 0.5f) * float(sup_w) / float(W))));
    const int sy = max(0, min(sup_h - 1, int((float(y) + 0.5f) * float(sup_h) / float(H))));
    const uint16_t q = depth_u16[sy * sup_w + sx];
    if (q >= 1311u) {
      const float t = clampf((float(q) / 65535.0f - 0.02f) / 0.98f, 0.0f, 1.0f);
      const float d = d_min + t * (d_max - d_min);
      if (d > 1e-3f && isfinite(d)) {
        out_d = d;
        return true;
      }
    }
  }
  if (expected_depth && alpha) {
    const int idx = y * W + x;
    const float a = alpha[idx];
    const float dr = expected_depth[idx];
    if (a > 0.1f && dr > 0.0f && isfinite(a) && isfinite(dr)) {
      const float rd = dr / a;
      if (rd > 1e-3f && isfinite(rd)) {
        out_d = rd;
        return true;
      }
    }
  }
  return false;
}

__global__ void bilat_auto_depth_stage1_kernel(
    int W, int H,
    const uint16_t* __restrict__ depth_u16,
    int sup_w, int sup_h,
    float d_min, float d_max,
    const float* __restrict__ expected_depth,
    const float* __restrict__ alpha,
    const uint8_t* __restrict__ mask_band,
    float* __restrict__ reduce_buf) {
  __shared__ double s_cnt[256];
  __shared__ double s_sum[256];
  __shared__ double s_sq[256];

  const bool has_sup_depth =
      (depth_u16 != nullptr && sup_w > 0 && sup_h > 0 && d_max > d_min && d_max > 0.0f);
  double l_cnt = 0.0, l_sum = 0.0, l_sq = 0.0;
  const int hw = W * H;
  const int stride = gridDim.x * blockDim.x;
  for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < hw; idx += stride) {
    if (mask_band != nullptr) {
      const uint8_t band = mask_band[idx];
      if (band == static_cast<uint8_t>(MaskBand::Ignore) ||
          band == static_cast<uint8_t>(MaskBand::Sky)) {
        continue;
      }
    }
    const int x = idx % W;
    const int y = idx / W;
    float d = 0.0f;
    bool valid = false;
    if (has_sup_depth) {
      // Never silently fall back to noisy rendered depth when supervision depth is present
      // (invalid q < 1311 pixels are OOB/sky/unsupervised and must be excluded).
      const int sx = max(0, min(sup_w - 1, int((float(x) + 0.5f) * float(sup_w) / float(W))));
      const int sy = max(0, min(sup_h - 1, int((float(y) + 0.5f) * float(sup_h) / float(H))));
      const uint16_t q = depth_u16[sy * sup_w + sx];
      if (q >= 1311u) {
        const float t = clampf((float(q) / 65535.0f - 0.02f) / 0.98f, 0.0f, 1.0f);
        d = d_min + t * (d_max - d_min);
        valid = (d > 1e-3f && isfinite(d));
      }
    } else if (expected_depth && alpha) {
      const float a = alpha[idx];
      const float dr = expected_depth[idx];
      if (a > 0.1f && dr > 0.0f && isfinite(a) && isfinite(dr)) {
        d = dr / a;
        valid = (d > 1e-3f && isfinite(d));
      }
    }
    if (valid) {
      const double ld = double(logf(fmaxf(d, 0.05f)));
      l_cnt += 1.0;
      l_sum += ld;
      l_sq += ld * ld;
    }
  }
  s_cnt[threadIdx.x] = l_cnt;
  s_sum[threadIdx.x] = l_sum;
  s_sq[threadIdx.x] = l_sq;
  __syncthreads();

  for (int offset = 128; offset > 0; offset >>= 1) {
    if (threadIdx.x < offset) {
      s_cnt[threadIdx.x] += s_cnt[threadIdx.x + offset];
      s_sum[threadIdx.x] += s_sum[threadIdx.x + offset];
      s_sq[threadIdx.x] += s_sq[threadIdx.x + offset];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    reduce_buf[blockIdx.x * 3 + 0] = float(s_cnt[0]);
    reduce_buf[blockIdx.x * 3 + 1] = float(s_sum[0]);
    reduce_buf[blockIdx.x * 3 + 2] = float(s_sq[0]);
  }
}

__global__ void bilat_auto_depth_stage2_kernel(
    const float* __restrict__ reduce_buf,
    int num_blocks,
    float* __restrict__ bounds_out) {
  __shared__ double s_cnt[256];
  __shared__ double s_sum[256];
  __shared__ double s_sq[256];

  double cnt = 0.0, sum = 0.0, sq = 0.0;
  for (int i = threadIdx.x; i < num_blocks; i += blockDim.x) {
    cnt += double(reduce_buf[i * 3 + 0]);
    sum += double(reduce_buf[i * 3 + 1]);
    sq += double(reduce_buf[i * 3 + 2]);
  }
  s_cnt[threadIdx.x] = cnt;
  s_sum[threadIdx.x] = sum;
  s_sq[threadIdx.x] = sq;
  __syncthreads();

  for (int offset = 128; offset > 0; offset >>= 1) {
    if (threadIdx.x < offset) {
      s_cnt[threadIdx.x] += s_cnt[threadIdx.x + offset];
      s_sum[threadIdx.x] += s_sum[threadIdx.x + offset];
      s_sq[threadIdx.x] += s_sq[threadIdx.x + offset];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    if (s_cnt[0] >= 16.0) {
      const double mean = s_sum[0] / s_cnt[0];
      const double var = fmax(0.0, s_sq[0] / s_cnt[0] - mean * mean);
      const float std_dev = float(sqrt(var));
      const float lo = float(mean) - 2.0f * std_dev;
      const float span = fmaxf(4.0f * std_dev, 0.25f);
      bounds_out[0] = lo;
      bounds_out[1] = 1.0f / span;
    } else {
      const float lo = logf(0.5f);
      bounds_out[0] = lo;
      bounds_out[1] = 1.0f / (logf(20.0f) - lo);
    }
  }
}

__device__ __forceinline__ float sample_trilinear(
    const float* __restrict__ grid, int nx, int ny, int nz, float u, float v, float w) {
  float fx = clampf(u, 0.0f, 1.0f) * float(nx - 1);
  float fy = clampf(v, 0.0f, 1.0f) * float(ny - 1);
  float fz = clampf(w, 0.0f, 1.0f) * float(nz - 1);

  int x0 = min(int(floorf(fx)), nx - 1);
  int y0 = min(int(floorf(fy)), ny - 1);
  int z0 = min(int(floorf(fz)), nz - 1);
  int x1 = min(x0 + 1, nx - 1);
  int y1 = min(y0 + 1, ny - 1);
  int z1 = min(z0 + 1, nz - 1);

  float dx = fx - float(x0);
  float dy = fy - float(y0);
  float dz = fz - float(z0);

  auto at = [&](int x, int y, int z) -> float {
    return grid[(z * ny + y) * nx + x];
  };

  float c000 = at(x0, y0, z0), c100 = at(x1, y0, z0);
  float c010 = at(x0, y1, z0), c110 = at(x1, y1, z0);
  float c001 = at(x0, y0, z1), c101 = at(x1, y0, z1);
  float c011 = at(x0, y1, z1), c111 = at(x1, y1, z1);

  float c00 = c000 * (1.0f - dx) + c100 * dx;
  float c10 = c010 * (1.0f - dx) + c110 * dx;
  float c01 = c001 * (1.0f - dx) + c101 * dx;
  float c11 = c011 * (1.0f - dx) + c111 * dx;

  float c0 = c00 * (1.0f - dy) + c10 * dy;
  float c1 = c01 * (1.0f - dy) + c11 * dy;
  return c0 * (1.0f - dz) + c1 * dz;
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) {
    val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
  }
  return val;
}

__device__ __forceinline__ void accum_trilinear_grad_warp(
    bool active,
    float* __restrict__ v_grid,
    int nx, int ny, int nz,
    float u, float v, float w,
    float grad) {
  unsigned todo = __ballot_sync(0xFFFFFFFFu, active && grad != 0.0f);
  if (todo == 0u) return;

  int x0 = 0, y0 = 0, z0 = 0;
  float dx = 0.0f, dy = 0.0f, dz = 0.0f;
  int cell_key = -1;
  if (active && grad != 0.0f) {
    float fx = clampf(u, 0.0f, 1.0f) * float(nx - 1);
    float fy = clampf(v, 0.0f, 1.0f) * float(ny - 1);
    float fz = clampf(w, 0.0f, 1.0f) * float(nz - 1);
    x0 = min(int(floorf(fx)), nx - 1);
    y0 = min(int(floorf(fy)), ny - 1);
    z0 = min(int(floorf(fz)), nz - 1);
    dx = fx - float(x0);
    dy = fy - float(y0);
    dz = fz - float(z0);
    cell_key = (z0 << 16) | (y0 << 8) | x0;
  }

  const int lane = (threadIdx.y * blockDim.x + threadIdx.x) & 31;
  while (todo != 0u) {
    int leader = __ffs(int(todo)) - 1;
    int target_key = __shfl_sync(0xFFFFFFFFu, cell_key, leader);
    bool match = active && (grad != 0.0f) && (cell_key == target_key);
    unsigned match_mask = __ballot_sync(0xFFFFFFFFu, match);

    float wx0 = 1.0f - dx, wx1 = dx;
    float wy0 = 1.0f - dy, wy1 = dy;
    float wz0 = 1.0f - dz, wz1 = dz;
    float mgrad = match ? grad : 0.0f;

    float g000 = warp_reduce_sum(mgrad * wx0 * wy0 * wz0);
    float g100 = warp_reduce_sum(mgrad * wx1 * wy0 * wz0);
    float g010 = warp_reduce_sum(mgrad * wx0 * wy1 * wz0);
    float g110 = warp_reduce_sum(mgrad * wx1 * wy1 * wz0);
    float g001 = warp_reduce_sum(mgrad * wx0 * wy0 * wz1);
    float g101 = warp_reduce_sum(mgrad * wx1 * wy0 * wz1);
    float g011 = warp_reduce_sum(mgrad * wx0 * wy1 * wz1);
    float g111 = warp_reduce_sum(mgrad * wx1 * wy1 * wz1);

    if (lane == 0) {
      int tx0 = target_key & 0xFF;
      int ty0 = (target_key >> 8) & 0xFF;
      int tz0 = (target_key >> 16) & 0xFF;
      int tx1 = min(tx0 + 1, nx - 1);
      int ty1 = min(ty0 + 1, ny - 1);
      int tz1 = min(tz0 + 1, nz - 1);
      auto add_at = [&](int x, int y, int z, float val) {
        if (val != 0.0f) atomicAdd(&v_grid[(z * ny + y) * nx + x], val);
      };
      add_at(tx0, ty0, tz0, g000);
      add_at(tx1, ty0, tz0, g100);
      add_at(tx0, ty1, tz0, g010);
      add_at(tx1, ty1, tz0, g110);
      add_at(tx0, ty0, tz1, g001);
      add_at(tx1, ty0, tz1, g101);
      add_at(tx0, ty1, tz1, g011);
      add_at(tx1, ty1, tz1, g111);
    }

    todo &= ~match_mask;
  }
}

__device__ __forceinline__ float sample_bilinear(
    const float* __restrict__ grid, int nx, int ny, float u, float v) {
  float fx = clampf(u, 0.0f, 1.0f) * float(nx - 1);
  float fy = clampf(v, 0.0f, 1.0f) * float(ny - 1);
  int x0 = min(int(floorf(fx)), nx - 1);
  int y0 = min(int(floorf(fy)), ny - 1);
  int x1 = min(x0 + 1, nx - 1);
  int y1 = min(y0 + 1, ny - 1);
  float dx = fx - float(x0);
  float dy = fy - float(y0);

  float c00 = grid[y0 * nx + x0];
  float c10 = grid[y0 * nx + x1];
  float c01 = grid[y1 * nx + x0];
  float c11 = grid[y1 * nx + x1];
  return (c00 * (1.0f - dx) + c10 * dx) * (1.0f - dy) +
         (c01 * (1.0f - dx) + c11 * dx) * dy;
}

__device__ __forceinline__ void accum_bilinear_grad_warp(
    bool active,
    float* __restrict__ v_grid,
    int nx, int ny,
    float u, float v,
    float grad) {
  unsigned todo = __ballot_sync(0xFFFFFFFFu, active && grad != 0.0f);
  if (todo == 0u) return;

  int x0 = 0, y0 = 0;
  float dx = 0.0f, dy = 0.0f;
  int cell_key = -1;
  if (active && grad != 0.0f) {
    float fx = clampf(u, 0.0f, 1.0f) * float(nx - 1);
    float fy = clampf(v, 0.0f, 1.0f) * float(ny - 1);
    x0 = min(int(floorf(fx)), nx - 1);
    y0 = min(int(floorf(fy)), ny - 1);
    dx = fx - float(x0);
    dy = fy - float(y0);
    cell_key = (y0 << 8) | x0;
  }

  const int lane = (threadIdx.y * blockDim.x + threadIdx.x) & 31;
  while (todo != 0u) {
    int leader = __ffs(int(todo)) - 1;
    int target_key = __shfl_sync(0xFFFFFFFFu, cell_key, leader);
    bool match = active && (grad != 0.0f) && (cell_key == target_key);
    unsigned match_mask = __ballot_sync(0xFFFFFFFFu, match);

    float mgrad = match ? grad : 0.0f;
    float g00 = warp_reduce_sum(mgrad * (1.0f - dx) * (1.0f - dy));
    float g10 = warp_reduce_sum(mgrad * dx * (1.0f - dy));
    float g01 = warp_reduce_sum(mgrad * (1.0f - dx) * dy);
    float g11 = warp_reduce_sum(mgrad * dx * dy);

    if (lane == 0) {
      int tx0 = target_key & 0xFF;
      int ty0 = (target_key >> 8) & 0xFF;
      int tx1 = min(tx0 + 1, nx - 1);
      int ty1 = min(ty0 + 1, ny - 1);
      if (g00 != 0.0f) atomicAdd(&v_grid[ty0 * nx + tx0], g00);
      if (g10 != 0.0f) atomicAdd(&v_grid[ty0 * nx + tx1], g10);
      if (g01 != 0.0f) atomicAdd(&v_grid[ty1 * nx + tx0], g01);
      if (g11 != 0.0f) atomicAdd(&v_grid[ty1 * nx + tx1], g11);
    }

    todo &= ~match_mask;
  }
}

__global__ void appearance_forward_kernel(
    int W, int H,
    const float* __restrict__ raw_rgb,
    const float* __restrict__ alpha,
    const float* __restrict__ expected_depth,
    const float* __restrict__ bg_rgb,
    bool bg_is_image,
    float bg_solid0, float bg_solid1, float bg_solid2,
    const float* __restrict__ light_grid,   // [8, 16, 16] or nullptr
    const float* __restrict__ bilat_grid,   // [3, 8, 16, 16] or nullptr
    const float* __restrict__ glare_grid,   // [3, 32, 32] or nullptr
    const float* __restrict__ exposure_ev_ptr,
    const float* __restrict__ color_offset_ptr,
    float log_d_min_light, float inv_log_span_light,
    float log_d_min_frame, float inv_log_span_frame,
    const uint16_t* __restrict__ depth_u16,
    int sup_w, int sup_h,
    float d_min_frame, float d_max_frame,
    const float* __restrict__ bilat_depth_bounds,
    bool clamp_output,
    float* __restrict__ corrected_rgb,
    float* __restrict__ spatially_lit_rgb) {
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= W || y >= H) return;

  const int idx = y * W + x;
  const int hw = W * H;

  const float u = (float(x) + 0.5f) / float(W);
  const float v = (float(y) + 0.5f) / float(H);

  const float a = alpha ? alpha[idx] : 1.0f;
  const float T_bg = fmaxf(0.0f, 1.0f - a);
  const float exposure_ev = exposure_ev_ptr ? exposure_ev_ptr[0] : 0.0f;
  const float col_off[3] = {
      color_offset_ptr ? color_offset_ptr[0] : 0.0f,
      color_offset_ptr ? color_offset_ptr[1] : 0.0f,
      color_offset_ptr ? color_offset_ptr[2] : 0.0f};

  float gain_light = 1.0f;
  float z_light = 0.0f;
  float z_bilat = 0.0f;
  if (light_grid || bilat_grid) {
    float d_raw = expected_depth ? expected_depth[idx] : 1.0f;
    float d_fg = fmaxf(d_raw / fmaxf(a, 1e-4f), 1e-4f);
    float d_resolved = 0.0f;
    const bool has_resolved = resolve_bilat_depth_m(
        x, y, W, H, depth_u16, sup_w, sup_h, d_min_frame, d_max_frame,
        expected_depth, alpha, d_resolved);
    if (light_grid) {
      const float d_l = (depth_u16 && has_resolved) ? d_resolved : d_fg;
      z_light = compute_log_depth_norm(d_l, log_d_min_light, inv_log_span_light);
      float ev_l = sample_trilinear(
          light_grid, AppearanceConfig::kLightGridX, AppearanceConfig::kLightGridY,
          AppearanceConfig::kLightGridZ, u, v, z_light);
      gain_light = exp2f(clampf(ev_l, -8.0f, 8.0f));
    }
    if (bilat_grid) {
      if (bilat_depth_bounds) {
        if (has_resolved) {
          const float norm = (logf(fmaxf(d_resolved, 0.05f)) - bilat_depth_bounds[0]) * bilat_depth_bounds[1];
          z_bilat = isfinite(norm) ? clampf(norm, 0.0f, 1.0f) : 1.0f;
        } else {
          z_bilat = 1.0f;
        }
      } else {
        z_bilat = compute_log_depth_norm(d_fg, log_d_min_frame, inv_log_span_frame);
      }
    }
  }

  const float bg_c[3] = {
      bg_is_image && bg_rgb ? bg_rgb[0 * hw + idx] : bg_solid0,
      bg_is_image && bg_rgb ? bg_rgb[1 * hw + idx] : bg_solid1,
      bg_is_image && bg_rgb ? bg_rgb[2 * hw + idx] : bg_solid2};

  constexpr int kBilatVol =
      AppearanceConfig::kBilatGridX * AppearanceConfig::kBilatGridY * AppearanceConfig::kBilatGridZ;
  constexpr int kGlareArea = AppearanceConfig::kGlareGridW * AppearanceConfig::kGlareGridH;

#pragma unroll
  for (int c = 0; c < 3; ++c) {
    float raw_c = raw_rgb[c * hw + idx];
    float fg_c = fmaxf(raw_c - T_bg * bg_c[c], 0.0f);

    float gain_bilat = 1.0f;
    if (bilat_grid) {
      float ev_b = sample_trilinear(
          bilat_grid + c * kBilatVol,
          AppearanceConfig::kBilatGridX, AppearanceConfig::kBilatGridY,
          AppearanceConfig::kBilatGridZ, u, v, z_bilat);
      gain_bilat = exp2f(clampf(ev_b, -6.0f, 6.0f));
    }

    float lit_c = fg_c * (gain_light * gain_bilat) + T_bg * bg_c[c];
    if (spatially_lit_rgb) {
      spatially_lit_rgb[c * hw + idx] = lit_c;
    }

    float glare_c = 0.0f;
    if (glare_grid) {
      glare_c = fmaxf(0.0f, sample_bilinear(
                                glare_grid + c * kGlareArea,
                                AppearanceConfig::kGlareGridW,
                                AppearanceConfig::kGlareGridH, u, v));
    }

    float exp_scale = exp2f(clampf(exposure_ev + col_off[c], -8.0f, 8.0f));
    const float out_raw = (lit_c + glare_c) * exp_scale;
    corrected_rgb[c * hw + idx] = clamp_output ? clampf(out_raw, 0.0f, 1.0f) : out_raw;
  }
}

__global__ void appearance_backward_kernel(
    int W, int H,
    const float* __restrict__ raw_rgb,
    const float* __restrict__ alpha,
    const float* __restrict__ expected_depth,
    const float* __restrict__ bg_rgb,
    bool bg_is_image,
    float bg_solid0, float bg_solid1, float bg_solid2,
    const float* __restrict__ light_grid,
    const float* __restrict__ bilat_grid,
    const float* __restrict__ glare_grid,
    const float* __restrict__ exposure_ev_ptr,
    const float* __restrict__ color_offset_ptr,
    float log_d_min_light, float inv_log_span_light,
    float log_d_min_frame, float inv_log_span_frame,
    const uint16_t* __restrict__ depth_u16,
    int sup_w, int sup_h,
    float d_min_frame, float d_max_frame,
    const float* __restrict__ bilat_depth_bounds,
    bool clamp_output,
    const uint8_t* __restrict__ mask_band,
    const float* __restrict__ v_corrected_rgb,
    const float* __restrict__ v_spatially_lit_rgb,
    float* __restrict__ v_raw_rgb,
    float* __restrict__ v_alpha_accum,
    float* __restrict__ v_bg_rgb_accum,
    float* __restrict__ v_bg_solid_dev,
    float* __restrict__ v_light_grid,
    float* __restrict__ v_bilat_grid,
    float* __restrict__ v_glare_grid,
    float* __restrict__ v_exposure_ev,
    float* __restrict__ v_color_offset) {
  __shared__ float s_exp_ev[256];
  __shared__ float s_col0[256];
  __shared__ float s_col1[256];
  __shared__ float s_col2[256];

  const int tid = threadIdx.y * blockDim.x + threadIdx.x;
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;
  bool in_bounds = (x < W && y < H);

  float local_v_exp = 0.0f;
  float local_v_col[3] = {0.0f, 0.0f, 0.0f};
  float u = 0.0f, v = 0.0f;
  float z_light = 0.0f, z_bilat = 0.0f;
  float v_ev_light_total = 0.0f;
  float v_ev_bilat[3] = {0.0f, 0.0f, 0.0f};
  float v_glare_val[3] = {0.0f, 0.0f, 0.0f};

  constexpr int kBilatVol =
      AppearanceConfig::kBilatGridX * AppearanceConfig::kBilatGridY * AppearanceConfig::kBilatGridZ;
  constexpr int kGlareArea = AppearanceConfig::kGlareGridW * AppearanceConfig::kGlareGridH;

  if (in_bounds) {
    const int idx = y * W + x;
    const int hw = W * H;
    u = (float(x) + 0.5f) / float(W);
    v = (float(y) + 0.5f) / float(H);

    const float a = alpha ? alpha[idx] : 1.0f;
    const float T_bg = fmaxf(0.0f, 1.0f - a);
    const float dT_da = (a < 1.0f) ? -1.0f : 0.0f;
    const float exposure_ev = exposure_ev_ptr ? exposure_ev_ptr[0] : 0.0f;
    const float col_off[3] = {
        color_offset_ptr ? color_offset_ptr[0] : 0.0f,
        color_offset_ptr ? color_offset_ptr[1] : 0.0f,
        color_offset_ptr ? color_offset_ptr[2] : 0.0f};

    float gain_light = 1.0f;
    float ev_l_clamped = 0.0f;
    if (light_grid || bilat_grid) {
      float d_raw = expected_depth ? expected_depth[idx] : 1.0f;
      float d_fg = fmaxf(d_raw / fmaxf(a, 1e-4f), 1e-4f);
      float d_resolved = 0.0f;
      const bool has_resolved = resolve_bilat_depth_m(
          x, y, W, H, depth_u16, sup_w, sup_h, d_min_frame, d_max_frame,
          expected_depth, alpha, d_resolved);
      if (light_grid) {
        const float d_l = (depth_u16 && has_resolved) ? d_resolved : d_fg;
        z_light = compute_log_depth_norm(d_l, log_d_min_light, inv_log_span_light);
        float ev_l = sample_trilinear(
            light_grid, AppearanceConfig::kLightGridX, AppearanceConfig::kLightGridY,
            AppearanceConfig::kLightGridZ, u, v, z_light);
        ev_l_clamped = clampf(ev_l, -8.0f, 8.0f);
        gain_light = exp2f(ev_l_clamped);
      }
      if (bilat_grid) {
        if (bilat_depth_bounds) {
          if (has_resolved) {
            const float norm = (logf(fmaxf(d_resolved, 0.05f)) - bilat_depth_bounds[0]) * bilat_depth_bounds[1];
            z_bilat = isfinite(norm) ? clampf(norm, 0.0f, 1.0f) : 1.0f;
          } else {
            z_bilat = 1.0f;
          }
        } else {
          z_bilat = compute_log_depth_norm(d_fg, log_d_min_frame, inv_log_span_frame);
        }
      }
    }

    const float bg_c[3] = {
        bg_is_image && bg_rgb ? bg_rgb[0 * hw + idx] : bg_solid0,
        bg_is_image && bg_rgb ? bg_rgb[1 * hw + idx] : bg_solid1,
        bg_is_image && bg_rgb ? bg_rgb[2 * hw + idx] : bg_solid2};

    const bool masked_out =
        (mask_band != nullptr) &&
        (mask_band[idx] == uint8_t(MaskBand::Ignore) || mask_band[idx] == uint8_t(MaskBand::Sky));

    float v_alpha_total = 0.0f;

#pragma unroll
    for (int c = 0; c < 3; ++c) {
      float raw_c = raw_rgb[c * hw + idx];
      float diff_fg = raw_c - T_bg * bg_c[c];
      float fg_active = (diff_fg > 0.0f) ? 1.0f : 0.0f;
      float fg_c = fg_active * diff_fg;

      float ev_b = 0.0f;
      float gain_bilat = 1.0f;
      if (bilat_grid) {
        ev_b = sample_trilinear(
            bilat_grid + c * kBilatVol,
            AppearanceConfig::kBilatGridX, AppearanceConfig::kBilatGridY,
            AppearanceConfig::kBilatGridZ, u, v, z_bilat);
        gain_bilat = exp2f(clampf(ev_b, -6.0f, 6.0f));
      }

      float gain_tot = gain_light * gain_bilat;
      float lit_c = fg_c * gain_tot + T_bg * bg_c[c];

      float glare_raw = 0.0f;
      float glare_c = 0.0f;
      if (glare_grid) {
        glare_raw = sample_bilinear(
            glare_grid + c * kGlareArea,
            AppearanceConfig::kGlareGridW,
            AppearanceConfig::kGlareGridH, u, v);
        glare_c = fmaxf(0.0f, glare_raw);
      }

      float exp_arg = exposure_ev + col_off[c];
      float exp_scale = exp2f(clampf(exp_arg, -8.0f, 8.0f));
      float post_glare = lit_c + glare_c;
      const float out_raw = post_glare * exp_scale;

      float v_corr = masked_out ? 0.0f : v_corrected_rgb[c * hw + idx];
      float v_spat = (!masked_out && v_spatially_lit_rgb) ? v_spatially_lit_rgb[c * hw + idx] : 0.0f;
      if (clamp_output) {
        if ((out_raw <= 0.0f && v_corr > 0.0f) || (out_raw >= 1.0f && v_corr < 0.0f)) v_corr = 0.0f;
        if ((out_raw <= 0.0f && v_spat > 0.0f) || (out_raw >= 1.0f && v_spat < 0.0f)) v_spat = 0.0f;
      }
      float v_post = v_corr * exp_scale;

      if (!masked_out && exp_arg > -8.0f && exp_arg < 8.0f) {
        float v_exp_c = v_corr * post_glare * exp_scale * kLn2;
        local_v_exp += v_exp_c;
        local_v_col[c] += v_exp_c;
      }

      if (!masked_out && glare_grid && v_glare_grid &&
          ((glare_raw > 0.0f) || (glare_raw >= 0.0f && v_post < 0.0f))) {
        v_glare_val[c] = v_post;
      }

      // Decoupled SSIM/Sobel (v_spat) is stop-grad on ALL appearance fields (master parity);
      // it flows only through exp_scale into scene raw_rgb, alpha, and skybox.
      const float v_lit_scene = v_post + v_spat * exp_scale;
      if (!masked_out && light_grid && v_light_grid && fg_c > 0.0f && ev_l_clamped > -8.0f && ev_l_clamped < 8.0f) {
        v_ev_light_total += v_post * fg_c * gain_tot * kLn2;
      }
      if (!masked_out && bilat_grid && v_bilat_grid && fg_c > 0.0f && ev_b > -6.0f && ev_b < 6.0f) {
        v_ev_bilat[c] = v_post * fg_c * gain_tot * kLn2;
      }

      // Subgradient boundary recovery: allow brightening gradient (v_lit_scene < 0)
      // when foreground is at/near zero (including FP32 raw - T_bg*bg cancellation).
      const float fg_grad_active =
          (diff_fg > 0.0f || (diff_fg >= -1e-6f && v_lit_scene < 0.0f)) ? 1.0f : 0.0f;
      if (v_raw_rgb) {
        v_raw_rgb[c * hw + idx] = v_lit_scene * gain_tot * fg_grad_active;
      }

      float bg_factor = 1.0f - fg_grad_active * gain_tot;
      v_alpha_total += v_lit_scene * bg_c[c] * bg_factor * dT_da;

      float v_bg_c = v_lit_scene * T_bg * bg_factor;
      if (bg_is_image && v_bg_rgb_accum) {
        if (v_bg_c != 0.0f) v_bg_rgb_accum[c * hw + idx] += v_bg_c;
      } else if (!bg_is_image && v_bg_solid_dev) {
        if (v_bg_c != 0.0f) atomicAdd(&v_bg_solid_dev[c], v_bg_c);
      }
    }

    if (v_alpha_accum) {
      v_alpha_accum[idx] += v_alpha_total;
    }
  }

  // Uniform warp-coalesced grid atomic accumulation (up to 32x fewer global atomics)
  if (light_grid && v_light_grid) {
    accum_trilinear_grad_warp(
        in_bounds, v_light_grid,
        AppearanceConfig::kLightGridX, AppearanceConfig::kLightGridY,
        AppearanceConfig::kLightGridZ, u, v, z_light, v_ev_light_total);
  }
  if (bilat_grid && v_bilat_grid) {
#pragma unroll
    for (int c = 0; c < 3; ++c) {
      accum_trilinear_grad_warp(
          in_bounds, v_bilat_grid + c * kBilatVol,
          AppearanceConfig::kBilatGridX, AppearanceConfig::kBilatGridY,
          AppearanceConfig::kBilatGridZ, u, v, z_bilat, v_ev_bilat[c]);
    }
  }
  if (glare_grid && v_glare_grid) {
#pragma unroll
    for (int c = 0; c < 3; ++c) {
      accum_bilinear_grad_warp(
          in_bounds, v_glare_grid + c * kGlareArea,
          AppearanceConfig::kGlareGridW, AppearanceConfig::kGlareGridH,
          u, v, v_glare_val[c]);
    }
  }

  s_exp_ev[tid] = local_v_exp;
  s_col0[tid] = local_v_col[0];
  s_col1[tid] = local_v_col[1];
  s_col2[tid] = local_v_col[2];
  __syncthreads();

  for (int stride = 128; stride > 0; stride >>= 1) {
    if (tid < stride) {
      s_exp_ev[tid] += s_exp_ev[tid + stride];
      s_col0[tid] += s_col0[tid + stride];
      s_col1[tid] += s_col1[tid + stride];
      s_col2[tid] += s_col2[tid + stride];
    }
    __syncthreads();
  }

  if (tid == 0) {
    if (v_exposure_ev) atomicAdd(v_exposure_ev, s_exp_ev[0]);
    if (v_color_offset) {
      atomicAdd(&v_color_offset[0], s_col0[0]);
      atomicAdd(&v_color_offset[1], s_col1[0]);
      atomicAdd(&v_color_offset[2], s_col2[0]);
    }
  }
}

__global__ void appearance_disabled_backward_kernel(
    int W, int H,
    const uint8_t* __restrict__ mask_band,
    const float* __restrict__ v_corrected_rgb,
    const float* __restrict__ v_spatially_lit_rgb,
    float* __restrict__ v_raw_rgb) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= W || y >= H) return;

  const int idx = y * W + x;
  const int hw = W * H;
  const bool masked_out =
      (mask_band != nullptr) &&
      (mask_band[idx] == uint8_t(MaskBand::Ignore) || mask_band[idx] == uint8_t(MaskBand::Sky));
  if (masked_out) {
    v_raw_rgb[0 * hw + idx] = 0.0f;
    v_raw_rgb[1 * hw + idx] = 0.0f;
    v_raw_rgb[2 * hw + idx] = 0.0f;
    return;
  }

#pragma unroll
  for (int c = 0; c < 3; ++c) {
    const float vc = v_corrected_rgb[c * hw + idx];
    const float vs = v_spatially_lit_rgb ? v_spatially_lit_rgb[c * hw + idx] : 0.0f;
    v_raw_rgb[c * hw + idx] = vc + vs;
  }
}

__global__ void light_grid_reg_kernel(
    int num_lenses,
    const float* __restrict__ light_grids,
    float* __restrict__ v_light_grids,
    float z_ref_coord,
    float anchor_near_weight,
    float anchor_monotonic_weight,
    float anchor_far_weight,
    float anchor_far_sigma,
    float smooth_weight,
    float light_l2_weight,
    float depth_smooth_weight) {
  constexpr int NX = AppearanceConfig::kLightGridX;
  constexpr int NY = AppearanceConfig::kLightGridY;
  constexpr int NZ = AppearanceConfig::kLightGridZ;
  constexpr int kVol = NX * NY * NZ;

  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total = num_lenses * kVol;
  if (idx >= total) return;

  int lens = idx / kVol;
  int rem = idx % kVol;
  int z = rem / (NX * NY);
  int yx = rem % (NX * NY);
  int y = yx / NX;
  int x = yx % NX;

  const float* g = light_grids + lens * kVol;
  float ev = g[rem];
  float grad = 0.0f;

  // Gauge Anchor (b1): Near-zone working-distance 0 EV soft anchor.
  int z0 = min(max(int(floorf(z_ref_coord)), 0), NZ - 1);
  int z1 = min(z0 + 1, NZ - 1);
  float fz = z_ref_coord - float(z0);
  float w_near = 0.0f;
  if (z == z0) {
    w_near = (z0 == z1) ? 1.0f : (1.0f - fz);
    grad += 2.0f * anchor_near_weight * w_near * ev;
  } else if (z == z1) {
    w_near = fz;
    grad += 2.0f * anchor_near_weight * w_near * ev;
  }

  // Gauge Anchor (b2): Depth-axis monotonic falloff hinge max(0, ev[z+1] - ev[z])^2.
  if (z + 1 < NZ) {
    float diff_up = g[((z + 1) * NY + y) * NX + x] - ev;
    if (diff_up > 0.0f) {
      grad -= 2.0f * anchor_monotonic_weight * diff_up;
    }
  }
  if (z > 0) {
    float diff_dn = ev - g[((z - 1) * NY + y) * NX + x];
    if (diff_dn > 0.0f) {
      grad += 2.0f * anchor_monotonic_weight * diff_dn;
    }
  }

  // Spatial smoothness in (x, y).
  if (smooth_weight > 0.0f) {
    if (x + 1 < NX) grad += 2.0f * smooth_weight * (ev - g[(z * NY + y) * NX + (x + 1)]);
    if (x > 0) grad += 2.0f * smooth_weight * (ev - g[(z * NY + y) * NX + (x - 1)]);
    if (y + 1 < NY) grad += 2.0f * smooth_weight * (ev - g[(z * NY + (y + 1)) * NX + x]);
    if (y > 0) grad += 2.0f * smooth_weight * (ev - g[(z * NY + (y - 1)) * NX + x]);
  }

  // Depth smoothness in z and gentle 0 EV ambient prior across the volume.
  if (depth_smooth_weight > 0.0f) {
    if (z + 1 < NZ) grad += 2.0f * depth_smooth_weight * (ev - g[((z + 1) * NY + y) * NX + x]);
    if (z > 0) grad += 2.0f * depth_smooth_weight * (ev - g[((z - 1) * NY + y) * NX + x]);
  }
  if (light_l2_weight > 0.0f) {
    grad += 2.0f * light_l2_weight * ev;
  }

  // Geman-McClure 0 EV soft anchor on non-near depth slices: strongly resists ambient drift
  // and monotonic-ratchet brightness theft in [-0.5, +0.5] EV while releasing at large headlamp falloff.
  if (anchor_far_weight > 0.0f) {
    float w_far_slice = 1.0f - w_near;
    if (w_far_slice > 0.0f) {
      float inv_sig = 1.0f / fmaxf(anchor_far_sigma, 1e-3f);
      float ratio = ev * inv_sig;
      float denom = 1.0f + ratio * ratio;
      grad += anchor_far_weight * w_far_slice * ev / (denom * denom);
    }
  }

  v_light_grids[idx] += grad / float(NX * NY);
}

__global__ void glare_reg_kernel(
    int num_lenses,
    const float* __restrict__ glare_grids,
    float* __restrict__ v_glare_grids,
    float tv_weight) {
  constexpr int GW = AppearanceConfig::kGlareGridW;
  constexpr int GH = AppearanceConfig::kGlareGridH;
  constexpr int kArea = GW * GH;
  constexpr int kSlice = 3 * kArea;

  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total = num_lenses * kSlice;
  if (idx >= total || tv_weight <= 0.0f) return;

  int chan_slice = idx / kArea;
  int rem = idx % kArea;
  int y = rem / GW;
  int x = rem % GW;

  const float* g = glare_grids + chan_slice * kArea;
  float val = g[rem];
  float grad = 0.0f;
  if (x + 1 < GW) grad += (val - g[y * GW + (x + 1)]);
  if (x > 0) grad += (val - g[y * GW + (x - 1)]);
  if (y + 1 < GH) grad += (val - g[(y + 1) * GW + x]);
  if (y > 0) grad += (val - g[(y - 1) * GW + x]);

  v_glare_grids[idx] += (2.0f * tv_weight / float(kArea)) * grad;
}

__device__ __forceinline__ float charbonnier_grad(float d, float eps) {
  return d * rsqrtf(d * d + eps * eps);
}

__device__ __forceinline__ float ev_to_tv_coord(float ev) {
  constexpr float kGainEvMin = -12.0f;
  constexpr float kGainEvMax = 8.0f;
  const float clamped = clampf(ev, kGainEvMin, kGainEvMax);
  return (clamped <= 0.0f) ? (exp2f(clamped) - 1.0f) : (clamped * kLn2);
}

__device__ __forceinline__ float ev_to_tv_deriv(float ev) {
  if (ev <= -12.0f || ev >= 8.0f) return 0.0f;
  return (ev <= 0.0f) ? (exp2f(ev) * kLn2) : kLn2;
}

__global__ void bilateral_charbonnier_tv_reg_kernel(
    int num_frames,
    const float* __restrict__ bilat_grids,
    float* __restrict__ v_bilat_grids,
    float tv_weight,
    float zero_prior_weight,
    float chroma_weight) {
  constexpr int NX = AppearanceConfig::kBilatGridX;
  constexpr int NY = AppearanceConfig::kBilatGridY;
  constexpr int NZ = AppearanceConfig::kBilatGridZ;
  constexpr int kVol = NX * NY * NZ;
  constexpr float kCharbScale = 0.015f;
  constexpr float kEps = 0.05f;
  constexpr float kZWeight = 0.5f;

  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = num_frames * 3 * kVol;
  if (idx >= total) return;

  const int slice = idx / kVol;
  const int frame = slice / 3;
  const int rem = idx % kVol;
  const int z = rem / (NX * NY);
  const int yx = rem % (NX * NY);
  const int y = yx / NX;
  const int x = yx % NX;

  const float s = (tv_weight * kCharbScale) / 3.0f;
  const float sx = s / float(NZ * NY * (NX - 1));
  const float sy = s / float(NZ * (NY - 1) * NX);
  const float sz = (s * kZWeight) / float((NZ - 1) * NY * NX);
  const float s0 = (s * (zero_prior_weight / kCharbScale)) / float(kVol);

  const float* g = bilat_grids + slice * kVol;
  const float raw_val = g[rem];
  const float val = ev_to_tv_coord(raw_val);
  float g_acc = 0.0f;
  if (x + 1 < NX) g_acc += charbonnier_grad(val - ev_to_tv_coord(g[(z * NY + y) * NX + (x + 1)]), kEps) * sx;
  if (x > 0) g_acc += charbonnier_grad(val - ev_to_tv_coord(g[(z * NY + y) * NX + (x - 1)]), kEps) * sx;
  if (y + 1 < NY) g_acc += charbonnier_grad(val - ev_to_tv_coord(g[(z * NY + (y + 1)) * NX + x]), kEps) * sy;
  if (y > 0) g_acc += charbonnier_grad(val - ev_to_tv_coord(g[(z * NY + (y - 1)) * NX + x]), kEps) * sy;
  if (z + 1 < NZ) g_acc += charbonnier_grad(val - ev_to_tv_coord(g[((z + 1) * NY + y) * NX + x]), kEps) * sz;
  if (z > 0) g_acc += charbonnier_grad(val - ev_to_tv_coord(g[((z - 1) * NY + y) * NX + x]), kEps) * sz;
  if (s0 > 0.0f) g_acc += charbonnier_grad(val, kEps) * s0;

  float total_grad = g_acc * ev_to_tv_deriv(raw_val);
  if (chroma_weight > 0.0f) {
    const int ch = slice % 3;
    const float* fb = bilat_grids + size_t(frame) * AppearanceConfig::kBilatGridSliceSize;
    const float r = fb[0 * kVol + rem];
    const float gv = fb[1 * kVol + rem];
    const float b = fb[2 * kVol + rem];
    const float mean_c = (r + gv + b) * (1.0f / 3.0f);
    const float dr = charbonnier_grad(r - mean_c, kEps);
    const float dg = charbonnier_grad(gv - mean_c, kEps);
    const float db = charbonnier_grad(b - mean_c, kEps);
    const float dm = (dr + dg + db) * (1.0f / 3.0f);
    const float dc = (ch == 0) ? dr : ((ch == 1) ? dg : db);
    const float s_chroma = (chroma_weight / 3.0f) / float(kVol);
    total_grad += s_chroma * (dc - dm);
  }
  v_bilat_grids[idx] += total_grad;
}

__global__ void bilateral_smooth_reg_kernel(
    int num_frames,
    const float* __restrict__ bilat_grids,
    float* __restrict__ v_bilat_grids,
    float smooth_weight,
    float zero_prior_weight) {
  constexpr int NX = AppearanceConfig::kBilatGridX;
  constexpr int NY = AppearanceConfig::kBilatGridY;
  constexpr int NZ = AppearanceConfig::kBilatGridZ;
  constexpr int kVol = NX * NY * NZ;

  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  int total = num_frames * 3 * kVol;
  if (idx >= total) return;

  int slice = idx / kVol;
  int rem = idx % kVol;
  int z = rem / (NX * NY);
  int yx = rem % (NX * NY);
  int y = yx / NX;
  int x = yx % NX;

  const float* g = bilat_grids + slice * kVol;
  float val = g[rem];
  float grad = 0.0f;
  if (x + 1 < NX) grad += (val - g[(z * NY + y) * NX + (x + 1)]);
  if (x > 0) grad += (val - g[(z * NY + y) * NX + (x - 1)]);
  if (y + 1 < NY) grad += (val - g[(z * NY + (y + 1)) * NX + x]);
  if (y > 0) grad += (val - g[(z * NY + (y - 1)) * NX + x]);
  if (z + 1 < NZ) grad += (val - g[((z + 1) * NY + y) * NX + x]);
  if (z > 0) grad += (val - g[((z - 1) * NY + y) * NX + x]);

  const float g_smooth = (2.0f * smooth_weight / float(kVol)) * grad;
  const float g_zero = (2.0f * zero_prior_weight / float(kVol)) * val;
  v_bilat_grids[idx] += g_smooth + g_zero;
}

__global__ void adam_update_kernel(
    int n, float* __restrict__ params, const float* __restrict__ grads,
    float* __restrict__ m, float* __restrict__ v,
    float lr, float beta1, float beta2, float eps,
    float bc1, float bc2, float clamp_lo, float clamp_hi) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n) return;
  float g = grads[idx];
  if (!isfinite(g)) return;
  float mi = beta1 * m[idx] + (1.0f - beta1) * g;
  float vi = beta2 * v[idx] + (1.0f - beta2) * g * g;
  m[idx] = mi;
  v[idx] = vi;
  float m_hat = mi / bc1;
  float v_hat = vi / bc2;
  float p = params[idx] - lr * m_hat / (sqrtf(v_hat) + eps);
  params[idx] = clampf(p, clamp_lo, clamp_hi);
}

__global__ void adam_prox_glare_kernel(
    int n, float* __restrict__ params, const float* __restrict__ grads,
    float* __restrict__ m, float* __restrict__ v,
    float lr, float beta1, float beta2, float eps,
    float bc1, float bc2, float l1_weight, float tau, float glare_max_val) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n) return;
  constexpr float kInvGlareCells = 1.0f / float(AppearanceConfig::kGlareGridSize);
  float p_cur = fmaxf(params[idx], 0.0f);
  float g = grads[idx];
  if (!isfinite(g)) return;
  // Apply reweighted L1 sparsity penalty BEFORE Adam normalization so only genuine
  // photometric residuals exceeding the threshold can open a glare cell.
  if (l1_weight > 0.0f) {
    g += (l1_weight * kInvGlareCells) / (1.0f + p_cur / fmaxf(tau, 1e-4f));
  }
  float mi = beta1 * m[idx] + (1.0f - beta1) * g;
  float vi = beta2 * v[idx] + (1.0f - beta2) * g * g;
  m[idx] = mi;
  v[idx] = vi;
  float m_hat = mi / bc1;
  float v_hat = vi / bc2;

  float p_new = p_cur - lr * m_hat / (sqrtf(v_hat) + eps);
  params[idx] = clampf(p_new, 0.0f, glare_max_val);
}

__global__ void zero_mean_frames_kernel(
    int num_frames,
    const uint8_t* __restrict__ train_mask,
    float col_clamp,
    float* __restrict__ exposure_ev,
    float* __restrict__ color_offset) {
  if (num_frames <= 0) return;

  __shared__ float s_sum[4][256];
  __shared__ int s_cnt[256];
  const int tid = threadIdx.x;

  // Gauge Anchor (a): Parallel cross-frame zero-mean projection over training frames only.
  float le = 0.0f, lc0 = 0.0f, lc1 = 0.0f, lc2 = 0.0f;
  int lcnt = 0;
  for (int f = tid; f < num_frames; f += blockDim.x) {
    if (!train_mask || train_mask[f] != 0) {
      le += exposure_ev[f];
      lc0 += color_offset[f * 3 + 0];
      lc1 += color_offset[f * 3 + 1];
      lc2 += color_offset[f * 3 + 2];
      ++lcnt;
    }
  }
  s_sum[0][tid] = le;
  s_sum[1][tid] = lc0;
  s_sum[2][tid] = lc1;
  s_sum[3][tid] = lc2;
  s_cnt[tid] = lcnt;
  __syncthreads();

  for (int stride = 128; stride > 0; stride >>= 1) {
    if (tid < stride) {
      s_sum[0][tid] += s_sum[0][tid + stride];
      s_sum[1][tid] += s_sum[1][tid + stride];
      s_sum[2][tid] += s_sum[2][tid + stride];
      s_sum[3][tid] += s_sum[3][tid + stride];
      s_cnt[tid] += s_cnt[tid + stride];
    }
    __syncthreads();
  }

  const int n_train = s_cnt[0];
  const float inv_n = (n_train > 0) ? (1.0f / float(n_train)) : 0.0f;
  const float mean_e = s_sum[0][0] * inv_n;
  const float mean_c0 = s_sum[1][0] * inv_n;
  const float mean_c1 = s_sum[2][0] * inv_n;
  const float mean_c2 = s_sum[3][0] * inv_n;

  for (int f = tid; f < num_frames; f += blockDim.x) {
    if (train_mask && train_mask[f] == 0) {
      exposure_ev[f] = 0.0f;
      color_offset[f * 3 + 0] = 0.0f;
      color_offset[f * 3 + 1] = 0.0f;
      color_offset[f * 3 + 2] = 0.0f;
    } else {
      exposure_ev[f] = clampf(exposure_ev[f] - mean_e, -6.0f, 6.0f);
      float c0 = color_offset[f * 3 + 0] - mean_c0;
      float c1 = color_offset[f * 3 + 1] - mean_c1;
      float c2 = color_offset[f * 3 + 2] - mean_c2;
      // Also keep per-frame chromaticity zero-sum orthogonal to scalar exposure_ev.
      float cm = (c0 + c1 + c2) / 3.0f;
      color_offset[f * 3 + 0] = clampf(c0 - cm, -col_clamp, col_clamp);
      color_offset[f * 3 + 1] = clampf(c1 - cm, -col_clamp, col_clamp);
      color_offset[f * 3 + 2] = clampf(c2 - cm, -col_clamp, col_clamp);
    }
  }
}

__global__ void zero_mean_bilateral_slices_kernel(int num_slices, float* __restrict__ bilat_grids) {
  constexpr int kVol =
      AppearanceConfig::kBilatGridX * AppearanceConfig::kBilatGridY * AppearanceConfig::kBilatGridZ;
  int slice = blockIdx.x;
  if (slice >= num_slices) return;

  __shared__ float s_sum[256];
  float* ptr = bilat_grids + slice * kVol;

  float local = 0.0f;
  for (int i = threadIdx.x; i < kVol; i += blockDim.x) {
    local += ptr[i];
  }
  s_sum[threadIdx.x] = local;
  __syncthreads();

  for (int stride = 128; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      s_sum[threadIdx.x] += s_sum[threadIdx.x + stride];
    }
    __syncthreads();
  }
  float mean = s_sum[0] / float(kVol);

  for (int i = threadIdx.x; i < kVol; i += blockDim.x) {
    ptr[i] -= mean;
  }
}

__global__ void anchor_mid_depth_light_grid_kernel(
    int num_lenses,
    int z_lo,
    int z_hi,
    float light_ev_clamp,
    float* __restrict__ light_grids) {
  constexpr int kPlane = AppearanceConfig::kLightGridX * AppearanceConfig::kLightGridY;
  constexpr int kVol = kPlane * AppearanceConfig::kLightGridZ;
  const int band_slices = max(1, z_hi - z_lo);
  const int band_count = band_slices * kPlane;

  const int lens = blockIdx.x;
  if (lens >= num_lenses) return;

  __shared__ float s_sum[256];
  float* ptr = light_grids + size_t(lens) * size_t(kVol);

  float local = 0.0f;
  for (int k = threadIdx.x; k < band_count; k += blockDim.x) {
    local += ptr[z_lo * kPlane + k];
  }
  s_sum[threadIdx.x] = local;
  __syncthreads();

  for (int stride = 128; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride) {
      s_sum[threadIdx.x] += s_sum[threadIdx.x + stride];
    }
    __syncthreads();
  }
  const float mean = s_sum[0] / float(band_count);

  for (int i = threadIdx.x; i < kVol; i += blockDim.x) {
    ptr[i] = clampf(ptr[i] - mean, -light_ev_clamp, light_ev_clamp);
  }
}

}  // namespace

void PhysicalAppearanceChain::init(
    int num_frames,
    int num_lenses,
    const AppearanceConfig& cfg,
    cudaStream_t stream,
    const std::vector<uint8_t>* train_frame_mask) {
  cfg_ = cfg;
  num_frames_ = std::max(num_frames, 1);
  num_lenses_ = std::max(num_lenses, 1);
  adam_step_ = 0;
  bilat_global_step_ = 0;
  glare_global_step_ = 0;
  frame_steps_.assign(size_t(num_frames_), 0);
  bilat_steps_.assign(size_t(num_frames_), 0);
  lens_steps_.assign(size_t(num_lenses_), 0);
  glare_steps_.assign(size_t(num_lenses_), 0);

  std::vector<uint8_t> h_mask(size_t(num_frames_), 1);
  if (train_frame_mask != nullptr && !train_frame_mask->empty()) {
    const size_t n_copy = std::min(h_mask.size(), train_frame_mask->size());
    for (size_t i = 0; i < n_copy; ++i) {
      h_mask[i] = ((*train_frame_mask)[i] != 0) ? 1 : 0;
    }
  }
  train_frame_mask_.upload(h_mask, stream);

  const size_t light_n = size_t(num_lenses_) * AppearanceConfig::kLightGridSize;
  const size_t bilat_n = size_t(num_frames_) * AppearanceConfig::kBilatGridSliceSize;
  const size_t glare_n = size_t(num_lenses_) * AppearanceConfig::kGlareGridSize;
  const size_t exp_n = size_t(num_frames_);
  const size_t col_n = size_t(num_frames_) * 3;

  light_grids_.resize(light_n, stream);
  light_grids_.zero(stream);
  bilateral_grids_.resize(bilat_n, stream);
  bilateral_grids_.zero(stream);
  glare_grids_.resize(glare_n, stream);
  glare_grids_.zero(stream);
  exposure_ev_.resize(exp_n, stream);
  exposure_ev_.zero(stream);
  color_offset_.resize(col_n, stream);
  color_offset_.zero(stream);

  v_light_grids_.resize(light_n, stream);
  v_bilateral_grids_.resize(bilat_n, stream);
  v_glare_grids_.resize(glare_n, stream);
  v_exposure_ev_.resize(exp_n, stream);
  v_color_offset_.resize(col_n, stream);

  m_light_.resize(light_n, stream);
  v_light_.resize(light_n, stream);
  m_bilat_.resize(bilat_n, stream);
  v_bilat_.resize(bilat_n, stream);
  m_glare_.resize(glare_n, stream);
  v_glare_.resize(glare_n, stream);
  m_exp_.resize(exp_n, stream);
  v_exp_.resize(exp_n, stream);
  m_col_.resize(col_n, stream);
  v_col_.resize(col_n, stream);

  m_light_.zero(stream);
  v_light_.zero(stream);
  m_bilat_.zero(stream);
  v_bilat_.zero(stream);
  m_glare_.zero(stream);
  v_glare_.zero(stream);
  m_exp_.zero(stream);
  v_exp_.zero(stream);
  m_col_.zero(stream);
  v_col_.zero(stream);

  bilat_depth_reduce_.resize(128 * 3, stream);
  bilat_depth_bounds_.resize(2, stream);

  zero_grads(stream);
}

void PhysicalAppearanceChain::zero_grads(
    cudaStream_t stream, int active_frame, int active_lens) {
  if (active_lens >= 0 && active_lens < num_lenses_) {
    const size_t l_off = size_t(active_lens) * AppearanceConfig::kLightGridSize;
    const size_t g_off = size_t(active_lens) * AppearanceConfig::kGlareGridSize;
    GSPLAT_CUDA_CHECK(cudaMemsetAsync(
        v_light_grids_.data() + l_off, 0,
        AppearanceConfig::kLightGridSize * sizeof(float), stream));
    GSPLAT_CUDA_CHECK(cudaMemsetAsync(
        v_glare_grids_.data() + g_off, 0,
        AppearanceConfig::kGlareGridSize * sizeof(float), stream));
  } else {
    v_light_grids_.zero(stream);
    v_glare_grids_.zero(stream);
  }

  if (active_frame >= 0 && active_frame < num_frames_) {
    const size_t b_off = size_t(active_frame) * AppearanceConfig::kBilatGridSliceSize;
    GSPLAT_CUDA_CHECK(cudaMemsetAsync(
        v_bilateral_grids_.data() + b_off, 0,
        AppearanceConfig::kBilatGridSliceSize * sizeof(float), stream));
    GSPLAT_CUDA_CHECK(cudaMemsetAsync(
        v_exposure_ev_.data() + active_frame, 0, sizeof(float), stream));
    GSPLAT_CUDA_CHECK(cudaMemsetAsync(
        v_color_offset_.data() + size_t(active_frame) * 3, 0, 3 * sizeof(float), stream));
  } else {
    v_bilateral_grids_.zero(stream);
    v_exposure_ev_.zero(stream);
    v_color_offset_.zero(stream);
  }
}

void PhysicalAppearanceChain::forward(
    const AppearanceForwardInput& in,
    const AppearanceForwardOutput& out,
    cudaStream_t stream) const {
  if (in.width <= 0 || in.height <= 0 || !in.raw_rgb || !out.corrected_rgb) return;

  if (!cfg_.enabled) {
    const size_t bytes = size_t(3) * size_t(in.width) * size_t(in.height) * sizeof(float);
    GSPLAT_CUDA_CHECK(cudaMemcpyAsync(out.corrected_rgb, in.raw_rgb, bytes, cudaMemcpyDeviceToDevice, stream));
    if (out.spatially_lit_rgb) {
      GSPLAT_CUDA_CHECK(cudaMemcpyAsync(out.spatially_lit_rgb, in.raw_rgb, bytes, cudaMemcpyDeviceToDevice, stream));
    }
    return;
  }

  const int f = std::clamp(in.frame_idx, 0, num_frames_ - 1);
  const int l = std::clamp(in.lens_idx, 0, num_lenses_ - 1);

  float d_min_l = std::max(cfg_.d_min_light, 1e-3f);
  float d_max_l = std::max(cfg_.d_max_light, d_min_l * 1.1f);
  float log_d_min_l = std::log(d_min_l);
  float inv_span_l = 1.0f / (std::log(d_max_l) - log_d_min_l);

  float d_min_f = (in.depth_max_m > in.depth_min_m && in.depth_min_m > 0.0f) ? in.depth_min_m : d_min_l;
  float d_max_f = (in.depth_max_m > in.depth_min_m && in.depth_min_m > 0.0f) ? in.depth_max_m : d_max_l;
  float log_d_min_f = std::log(d_min_f);
  float inv_span_f = 1.0f / std::max(std::log(d_max_f) - log_d_min_f, 1e-4f);

  const float* light_ptr = light_grids_.data() + size_t(l) * AppearanceConfig::kLightGridSize;
  const float* bilat_ptr = (in.iter >= cfg_.grid_start_iter)
                               ? (bilateral_grids_.data() + size_t(f) * AppearanceConfig::kBilatGridSliceSize)
                               : nullptr;
  const float* glare_ptr = (in.iter >= cfg_.glare_start_iter)
                               ? (glare_grids_.data() + size_t(l) * AppearanceConfig::kGlareGridSize)
                               : nullptr;

  const float* bilat_bounds_ptr = nullptr;
  if (cfg_.auto_lr && bilat_ptr != nullptr) {
    constexpr int kRedBlocks = 128;
    bilat_depth_reduce_.resize(kRedBlocks * 3, stream);
    bilat_depth_bounds_.resize(2, stream);
    bilat_auto_depth_stage1_kernel<<<kRedBlocks, 256, 0, stream>>>(
        in.width, in.height,
        in.depth_u16, in.sup_width, in.sup_height, in.depth_min_m, in.depth_max_m,
        in.expected_depth, in.alpha, in.mask_band, bilat_depth_reduce_.data());
    bilat_auto_depth_stage2_kernel<<<1, 256, 0, stream>>>(
        bilat_depth_reduce_.data(), kRedBlocks, bilat_depth_bounds_.data());
    bilat_bounds_ptr = bilat_depth_bounds_.data();
  }

  dim3 block(16, 16);
  dim3 grid((in.width + 15) / 16, (in.height + 15) / 16);
  appearance_forward_kernel<<<grid, block, 0, stream>>>(
      in.width, in.height,
      in.raw_rgb, in.alpha, in.expected_depth,
      in.bg_rgb, in.bg_is_image, in.bg_solid[0], in.bg_solid[1], in.bg_solid[2],
      light_ptr, bilat_ptr, glare_ptr,
      exposure_ev_.data() + f, color_offset_.data() + size_t(f) * 3,
      log_d_min_l, inv_span_l, log_d_min_f, inv_span_f,
      in.depth_u16, in.sup_width, in.sup_height, in.depth_min_m, in.depth_max_m, bilat_bounds_ptr,
      cfg_.clamp_output,
      out.corrected_rgb, out.spatially_lit_rgb);
  GSPLAT_CUDA_CHECK(cudaGetLastError());
}

void PhysicalAppearanceChain::backward(
    const AppearanceBackwardInput& in,
    const AppearanceBackwardOutput& out,
    cudaStream_t stream) {
  if (in.width <= 0 || in.height <= 0 || !in.v_corrected_rgb) return;

  if (!cfg_.enabled) {
    if (out.v_raw_rgb) {
      if (!in.v_spatially_lit_rgb && !in.mask_band) {
        const size_t bytes = size_t(3) * size_t(in.width) * size_t(in.height) * sizeof(float);
        GSPLAT_CUDA_CHECK(cudaMemcpyAsync(
            out.v_raw_rgb, in.v_corrected_rgb, bytes, cudaMemcpyDeviceToDevice, stream));
      } else {
        dim3 block(16, 16);
        dim3 grid((in.width + 15) / 16, (in.height + 15) / 16);
        appearance_disabled_backward_kernel<<<grid, block, 0, stream>>>(
            in.width, in.height,
            in.mask_band,
            in.v_corrected_rgb, in.v_spatially_lit_rgb,
            out.v_raw_rgb);
        GSPLAT_CUDA_CHECK(cudaGetLastError());
      }
    }
    return;
  }

  const int f = std::clamp(in.frame_idx, 0, num_frames_ - 1);
  const int l = std::clamp(in.lens_idx, 0, num_lenses_ - 1);

  float d_min_l = std::max(cfg_.d_min_light, 1e-3f);
  float d_max_l = std::max(cfg_.d_max_light, d_min_l * 1.1f);
  float log_d_min_l = std::log(d_min_l);
  float inv_span_l = 1.0f / (std::log(d_max_l) - log_d_min_l);

  float d_min_f = (in.depth_max_m > in.depth_min_m && in.depth_min_m > 0.0f) ? in.depth_min_m : d_min_l;
  float d_max_f = (in.depth_max_m > in.depth_min_m && in.depth_min_m > 0.0f) ? in.depth_max_m : d_max_l;
  float log_d_min_f = std::log(d_min_f);
  float inv_span_f = 1.0f / std::max(std::log(d_max_f) - log_d_min_f, 1e-4f);

  const float* light_ptr = light_grids_.data() + size_t(l) * AppearanceConfig::kLightGridSize;
  const float* bilat_ptr = (in.iter >= cfg_.grid_start_iter)
                               ? (bilateral_grids_.data() + size_t(f) * AppearanceConfig::kBilatGridSliceSize)
                               : nullptr;
  const float* glare_ptr = (in.iter >= cfg_.glare_start_iter)
                               ? (glare_grids_.data() + size_t(l) * AppearanceConfig::kGlareGridSize)
                               : nullptr;

  float* v_light_ptr = v_light_grids_.data() + size_t(l) * AppearanceConfig::kLightGridSize;
  float* v_bilat_ptr = (in.iter >= cfg_.grid_start_iter)
                           ? (v_bilateral_grids_.data() + size_t(f) * AppearanceConfig::kBilatGridSliceSize)
                           : nullptr;
  float* v_glare_ptr = (in.iter >= cfg_.glare_start_iter)
                           ? (v_glare_grids_.data() + size_t(l) * AppearanceConfig::kGlareGridSize)
                           : nullptr;

  const float* bilat_bounds_ptr =
      (cfg_.auto_lr && bilat_ptr != nullptr && bilat_depth_bounds_.size() >= 2)
          ? bilat_depth_bounds_.data()
          : nullptr;

  dim3 block(16, 16);
  dim3 grid((in.width + 15) / 16, (in.height + 15) / 16);
  appearance_backward_kernel<<<grid, block, 0, stream>>>(
      in.width, in.height,
      in.raw_rgb, in.alpha, in.expected_depth,
      in.bg_rgb, in.bg_is_image, in.bg_solid[0], in.bg_solid[1], in.bg_solid[2],
      light_ptr, bilat_ptr, glare_ptr,
      exposure_ev_.data() + f, color_offset_.data() + size_t(f) * 3,
      log_d_min_l, inv_span_l, log_d_min_f, inv_span_f,
      in.depth_u16, in.sup_width, in.sup_height, in.depth_min_m, in.depth_max_m, bilat_bounds_ptr,
      cfg_.clamp_output,
      in.mask_band,
      in.v_corrected_rgb,
      in.v_spatially_lit_rgb,
      out.v_raw_rgb, out.v_alpha_accum, out.v_bg_rgb_accum, out.v_bg_solid_dev,
      v_light_ptr, v_bilat_ptr, v_glare_ptr,
      v_exposure_ev_.data() + f,
      v_color_offset_.data() + size_t(f) * 3);
  GSPLAT_CUDA_CHECK(cudaGetLastError());
}

void PhysicalAppearanceChain::accumulate_regularizers(
    int iter, cudaStream_t stream, int active_frame, int active_lens) {
  if (!cfg_.enabled) return;

  float d_min_l = std::max(cfg_.d_min_light, 1e-3f);
  float d_max_l = std::max(cfg_.d_max_light, d_min_l * 1.1f);
  float z_ref_norm = (std::log(std::max(cfg_.d_ref_light, d_min_l)) - std::log(d_min_l)) /
                     (std::log(d_max_l) - std::log(d_min_l));
  z_ref_norm = std::clamp(z_ref_norm, 0.0f, 1.0f);
  float z_ref_coord = z_ref_norm * float(AppearanceConfig::kLightGridZ - 1);

  if (active_lens >= 0 && active_lens < num_lenses_) {
    const size_t l_off = size_t(active_lens) * AppearanceConfig::kLightGridSize;
    light_grid_reg_kernel<<<(AppearanceConfig::kLightGridSize + 255) / 256, 256, 0, stream>>>(
        1, light_grids_.data() + l_off, v_light_grids_.data() + l_off,
        z_ref_coord, cfg_.anchor_near_weight, cfg_.anchor_monotonic_weight,
        cfg_.anchor_far_weight, cfg_.anchor_far_sigma,
        cfg_.light_smooth_weight, cfg_.light_l2_weight, cfg_.light_depth_smooth_weight);
  } else {
    int total_light = num_lenses_ * AppearanceConfig::kLightGridSize;
    light_grid_reg_kernel<<<(total_light + 255) / 256, 256, 0, stream>>>(
        num_lenses_, light_grids_.data(), v_light_grids_.data(),
        z_ref_coord, cfg_.anchor_near_weight, cfg_.anchor_monotonic_weight,
        cfg_.anchor_far_weight, cfg_.anchor_far_sigma,
        cfg_.light_smooth_weight, cfg_.light_l2_weight, cfg_.light_depth_smooth_weight);
  }
  GSPLAT_CUDA_CHECK(cudaGetLastError());

  if (iter >= cfg_.glare_start_iter && cfg_.glare_tv_weight > 0.0f) {
    if (active_lens >= 0 && active_lens < num_lenses_) {
      const size_t g_off = size_t(active_lens) * AppearanceConfig::kGlareGridSize;
      glare_reg_kernel<<<(AppearanceConfig::kGlareGridSize + 255) / 256, 256, 0, stream>>>(
          1, glare_grids_.data() + g_off, v_glare_grids_.data() + g_off, cfg_.glare_tv_weight);
    } else {
      int total_glare = num_lenses_ * AppearanceConfig::kGlareGridSize;
      glare_reg_kernel<<<(total_glare + 255) / 256, 256, 0, stream>>>(
          num_lenses_, glare_grids_.data(), v_glare_grids_.data(), cfg_.glare_tv_weight);
    }
    GSPLAT_CUDA_CHECK(cudaGetLastError());
  }

  if (iter >= cfg_.grid_start_iter &&
      (cfg_.bilateral_smooth_weight > 0.0f || cfg_.bilateral_zero_prior_weight > 0.0f ||
       (cfg_.auto_lr && (cfg_.bilateral_tv_weight > 0.0f || cfg_.bilateral_chroma_weight > 0.0f)))) {
    if (cfg_.auto_lr) {
      if (active_frame >= 0 && active_frame < num_frames_) {
        const size_t b_off = size_t(active_frame) * AppearanceConfig::kBilatGridSliceSize;
        bilateral_charbonnier_tv_reg_kernel<<<(AppearanceConfig::kBilatGridSliceSize + 255) / 256, 256, 0, stream>>>(
            1, bilateral_grids_.data() + b_off, v_bilateral_grids_.data() + b_off,
            cfg_.bilateral_tv_weight, cfg_.bilateral_zero_prior_weight, cfg_.bilateral_chroma_weight);
      } else {
        int total_bilat = num_frames_ * AppearanceConfig::kBilatGridSliceSize;
        bilateral_charbonnier_tv_reg_kernel<<<(total_bilat + 255) / 256, 256, 0, stream>>>(
            num_frames_, bilateral_grids_.data(), v_bilateral_grids_.data(),
            cfg_.bilateral_tv_weight, cfg_.bilateral_zero_prior_weight, cfg_.bilateral_chroma_weight);
      }
    } else if (active_frame >= 0 && active_frame < num_frames_) {
      const size_t b_off = size_t(active_frame) * AppearanceConfig::kBilatGridSliceSize;
      bilateral_smooth_reg_kernel<<<(AppearanceConfig::kBilatGridSliceSize + 255) / 256, 256, 0, stream>>>(
          1, bilateral_grids_.data() + b_off, v_bilateral_grids_.data() + b_off,
          cfg_.bilateral_smooth_weight, cfg_.bilateral_zero_prior_weight);
    } else {
      int total_bilat = num_frames_ * AppearanceConfig::kBilatGridSliceSize;
      bilateral_smooth_reg_kernel<<<(total_bilat + 255) / 256, 256, 0, stream>>>(
          num_frames_, bilateral_grids_.data(), v_bilateral_grids_.data(),
          cfg_.bilateral_smooth_weight, cfg_.bilateral_zero_prior_weight);
    }
    GSPLAT_CUDA_CHECK(cudaGetLastError());
  }
}

void PhysicalAppearanceChain::step(
    int iter, float lr, cudaStream_t stream, int active_frame, int active_lens) {
  if (!cfg_.enabled || lr <= 0.0f) return;

  accumulate_regularizers(iter, stream, active_frame, active_lens);

  float lr_exp = lr;
  float lr_light = lr;
  float lr_bilat = lr;
  float lr_glare = lr * cfg_.glare_lr_scale;

  // Compute component step counters first so glare warmup can track per-camera steps.
  int step_lens = 1;
  if (active_lens >= 0 && active_lens < num_lenses_) {
    step_lens = ++lens_steps_[size_t(active_lens)];
  } else {
    step_lens = ++adam_step_;
  }
  const float bc1_l = 1.0f - std::pow(kAdamBeta1, float(step_lens));
  const float bc2_l = 1.0f - std::pow(kAdamBeta2, float(step_lens));

  int step_frame = step_lens;
  if (active_frame >= 0 && active_frame < num_frames_) {
    step_frame = ++frame_steps_[size_t(active_frame)];
  } else if (active_lens >= 0) {
    step_frame = ++adam_step_;
  }
  const float bc1_f = 1.0f - std::pow(kAdamBeta1, float(step_frame));
  const float bc2_f = 1.0f - std::pow(kAdamBeta2, float(step_frame));

  const bool run_bilat = (iter >= cfg_.grid_start_iter);
  const bool run_glare = (iter >= cfg_.glare_start_iter);

  int step_bilat = 1;
  if (run_bilat) {
    if (active_frame >= 0 && active_frame < num_frames_) {
      step_bilat = ++bilat_steps_[size_t(active_frame)];
    } else {
      step_bilat = ++bilat_global_step_;
    }
  }
  const float bc1_b = 1.0f - std::pow(kAdamBeta1, float(std::max(1, step_bilat)));
  const float bc2_b = 1.0f - std::pow(kAdamBeta2, float(std::max(1, step_bilat)));

  int step_glare = 1;
  if (run_glare) {
    if (active_lens >= 0 && active_lens < num_lenses_) {
      step_glare = ++glare_steps_[size_t(active_lens)];
    } else {
      step_glare = ++glare_global_step_;
    }
  }
  const float bc1_g = 1.0f - std::pow(kGlareBeta1, float(std::max(1, step_glare)));
  const float bc2_g = 1.0f - std::pow(kGlareBeta2, float(std::max(1, step_glare)));

  if (cfg_.auto_lr) {
    const int total = std::max(cfg_.total_iterations, 1);
    const float n_train = float(std::max(cfg_.num_train_views, 1));
    const float lr_scale = (cfg_.reference_lr > 0.0f) ? (lr / cfg_.reference_lr) : 1.0f;

    const float v_est_exp = std::max(8.0f, float(total) / n_train);
    const float base_exp = std::clamp(0.15f * (50.0f / v_est_exp), 0.02f, 0.25f) * lr_scale;
    const float t_exp = std::clamp(float(iter) / float(total), 0.0f, 1.0f);
    lr_exp = base_exp * std::pow(0.05f, t_exp);

    const float base_light = std::clamp(0.04f * float(num_lenses_), 0.05f, 0.20f) * lr_scale;
    lr_light = base_light * std::pow(0.05f, t_exp);

    const int bilat_sched = std::max(1, total - cfg_.grid_start_iter);
    const float v_est_bilat = std::max(8.0f, float(bilat_sched) / n_train);
    const float base_bilat = std::clamp(0.15f * (50.0f / v_est_bilat), 0.02f, 0.20f) * lr_scale;
    const float t_bilat = std::clamp(float(std::max(0, iter - cfg_.grid_start_iter)) / float(bilat_sched), 0.0f, 1.0f);
    lr_bilat = base_bilat * std::pow(0.05f, t_bilat);

    const int glare_sched = std::max(1, total - cfg_.glare_start_iter);
    const int gap_per_cam = std::max(1, (cfg_.grid_start_iter - cfg_.glare_start_iter) / std::max(1, num_lenses_));
    const int glare_warmup = std::clamp(gap_per_cam / 3, 4, 15);
    const float glare_warm = std::min(1.0f, float(std::max(1, step_glare)) / float(glare_warmup));
    const float base_glare = std::clamp(0.025f * float(num_lenses_), 0.04f, 0.10f) * lr_scale;
    const float t_glare = std::clamp(float(std::max(0, iter - cfg_.glare_start_iter)) / float(glare_sched), 0.0f, 1.0f);
    lr_glare = base_glare * glare_warm * std::pow(0.05f, t_glare);
  } else if (cfg_.total_iterations > 0) {
    const int total = std::max(cfg_.total_iterations, 1);
    const float t = std::clamp(float(iter) / float(total), 0.0f, 1.0f);
    const int warmup = std::min(500, std::max(1, total / 10));
    const float warm = (iter < warmup) ? std::max(float(iter + 1) / float(warmup), 0.05f) : 1.0f;
    lr_exp = lr * warm * std::pow(0.05f, t);
    lr_light = lr * warm * std::pow(0.05f, t);
    lr_bilat = lr * warm * std::pow(0.05f, t);
    lr_glare = lr_light * cfg_.glare_lr_scale;
  }

  const float lclamp = cfg_.light_ev_clamp;
  if (active_lens >= 0 && active_lens < num_lenses_) {
    const size_t l_off = size_t(active_lens) * AppearanceConfig::kLightGridSize;
    constexpr int nl = AppearanceConfig::kLightGridSize;
    adam_update_kernel<<<(nl + 255) / 256, 256, 0, stream>>>(
        nl, light_grids_.data() + l_off, v_light_grids_.data() + l_off,
        m_light_.data() + l_off, v_light_.data() + l_off,
        lr_light, kAdamBeta1, kAdamBeta2, kGridAdamEps, bc1_l, bc2_l, -lclamp, lclamp);
    if (run_glare) {
      const size_t g_off = size_t(active_lens) * AppearanceConfig::kGlareGridSize;
      constexpr int ng = AppearanceConfig::kGlareGridSize;
      adam_prox_glare_kernel<<<(ng + 255) / 256, 256, 0, stream>>>(
          ng, glare_grids_.data() + g_off, v_glare_grids_.data() + g_off,
          m_glare_.data() + g_off, v_glare_.data() + g_off,
          lr_glare, kGlareBeta1, kGlareBeta2, kGridAdamEps, bc1_g, bc2_g,
          cfg_.glare_l1, cfg_.glare_tau, cfg_.glare_max_val);
    }
  } else {
    int nl = int(light_grids_.size());
    adam_update_kernel<<<(nl + 255) / 256, 256, 0, stream>>>(
        nl, light_grids_.data(), v_light_grids_.data(), m_light_.data(), v_light_.data(),
        lr_light, kAdamBeta1, kAdamBeta2, kGridAdamEps, bc1_l, bc2_l, -lclamp, lclamp);
    if (run_glare) {
      int ng = int(glare_grids_.size());
      adam_prox_glare_kernel<<<(ng + 255) / 256, 256, 0, stream>>>(
          ng, glare_grids_.data(), v_glare_grids_.data(), m_glare_.data(), v_glare_.data(),
          lr_glare, kGlareBeta1, kGlareBeta2, kGridAdamEps, bc1_g, bc2_g,
          cfg_.glare_l1, cfg_.glare_tau, cfg_.glare_max_val);
    }
  }

  const float bclamp = cfg_.bilateral_ev_clamp;
  const float lr_col = cfg_.auto_lr ? (lr_exp * 0.25f) : lr_exp;
  const float col_clamp = cfg_.auto_lr ? 0.5f : 4.0f;
  if (active_frame >= 0 && active_frame < num_frames_) {
    if (run_bilat) {
      const size_t b_off = size_t(active_frame) * AppearanceConfig::kBilatGridSliceSize;
      constexpr int nb = AppearanceConfig::kBilatGridSliceSize;
      adam_update_kernel<<<(nb + 255) / 256, 256, 0, stream>>>(
          nb, bilateral_grids_.data() + b_off, v_bilateral_grids_.data() + b_off,
          m_bilat_.data() + b_off, v_bilat_.data() + b_off,
          lr_bilat, kAdamBeta1, kAdamBeta2, kGridAdamEps, bc1_b, bc2_b, -bclamp, bclamp);
    }
    adam_update_kernel<<<1, 1, 0, stream>>>(
        1, exposure_ev_.data() + active_frame, v_exposure_ev_.data() + active_frame,
        m_exp_.data() + active_frame, v_exp_.data() + active_frame,
        lr_exp, kAdamBeta1, kAdamBeta2, kExposureAdamEps, bc1_f, bc2_f, -6.0f, 6.0f);
    const size_t c_off = size_t(active_frame) * 3;
    adam_update_kernel<<<1, 3, 0, stream>>>(
        3, color_offset_.data() + c_off, v_color_offset_.data() + c_off,
        m_col_.data() + c_off, v_col_.data() + c_off,
        lr_col, kAdamBeta1, kAdamBeta2, kExposureAdamEps, bc1_f, bc2_f, -col_clamp, col_clamp);
  } else {
    if (run_bilat) {
      int nb = int(bilateral_grids_.size());
      adam_update_kernel<<<(nb + 255) / 256, 256, 0, stream>>>(
          nb, bilateral_grids_.data(), v_bilateral_grids_.data(), m_bilat_.data(), v_bilat_.data(),
          lr_bilat, kAdamBeta1, kAdamBeta2, kGridAdamEps, bc1_b, bc2_b, -bclamp, bclamp);
    }
    int ne = int(exposure_ev_.size());
    adam_update_kernel<<<(ne + 255) / 256, 256, 0, stream>>>(
        ne, exposure_ev_.data(), v_exposure_ev_.data(), m_exp_.data(), v_exp_.data(),
        lr_exp, kAdamBeta1, kAdamBeta2, kExposureAdamEps, bc1_f, bc2_f, -6.0f, 6.0f);
    int nc = int(color_offset_.size());
    adam_update_kernel<<<(nc + 255) / 256, 256, 0, stream>>>(
        nc, color_offset_.data(), v_color_offset_.data(), m_col_.data(), v_col_.data(),
        lr_col, kAdamBeta1, kAdamBeta2, kExposureAdamEps, bc1_f, bc2_f, -col_clamp, col_clamp);
  }
  GSPLAT_CUDA_CHECK(cudaGetLastError());

  apply_gauge_projections(stream, active_frame, active_lens);
}

void PhysicalAppearanceChain::apply_gauge_projections(
    cudaStream_t stream, int active_frame, int active_lens) {
  // Align hard-projected slices [z_lo, z_hi) directly with the soft anchor z_ref_coord
  // computed from (d_min_light, d_max_light, d_ref_light) so they reinforce instead of fighting.
  const float d_min_l = std::max(cfg_.d_min_light, 1e-3f);
  const float d_max_l = std::max(cfg_.d_max_light, d_min_l * 1.1f);
  const float z_ref_norm = std::clamp(
      (std::log(std::max(cfg_.d_ref_light, d_min_l)) - std::log(d_min_l)) /
          (std::log(d_max_l) - std::log(d_min_l)),
      0.0f, 1.0f);
  const float z_ref_coord = z_ref_norm * float(AppearanceConfig::kLightGridZ - 1);
  const int z_lo = std::clamp(int(std::floor(z_ref_coord)), 0, AppearanceConfig::kLightGridZ - 2);
  const int z_hi = z_lo + 2;

  if (active_lens >= 0 && active_lens < num_lenses_) {
    const size_t l_off = size_t(active_lens) * AppearanceConfig::kLightGridSize;
    anchor_mid_depth_light_grid_kernel<<<1, 256, 0, stream>>>(
        1, z_lo, z_hi, cfg_.light_ev_clamp, light_grids_.data() + l_off);
  } else if (num_lenses_ > 0) {
    anchor_mid_depth_light_grid_kernel<<<num_lenses_, 256, 0, stream>>>(
        num_lenses_, z_lo, z_hi, cfg_.light_ev_clamp, light_grids_.data());
  }
  const float col_clamp = cfg_.auto_lr ? 0.5f : 4.0f;
  zero_mean_frames_kernel<<<1, 256, 0, stream>>>(
      num_frames_, train_frame_mask_.data(), col_clamp, exposure_ev_.data(), color_offset_.data());
  if (active_frame >= 0 && active_frame < num_frames_) {
    const size_t b_off = size_t(active_frame) * AppearanceConfig::kBilatGridSliceSize;
    zero_mean_bilateral_slices_kernel<<<3, 256, 0, stream>>>(
        3, bilateral_grids_.data() + b_off);
  } else {
    int num_slices = num_frames_ * 3;
    zero_mean_bilateral_slices_kernel<<<num_slices, 256, 0, stream>>>(
        num_slices, bilateral_grids_.data());
  }
  GSPLAT_CUDA_CHECK(cudaGetLastError());
}

void PhysicalAppearanceChain::download_exposure_ev(std::vector<float>& out, cudaStream_t stream) const {
  exposure_ev_.download(out, stream);
}
void PhysicalAppearanceChain::download_color_offset(std::vector<float>& out, cudaStream_t stream) const {
  color_offset_.download(out, stream);
}
void PhysicalAppearanceChain::download_light_grids(std::vector<float>& out, cudaStream_t stream) const {
  light_grids_.download(out, stream);
}
void PhysicalAppearanceChain::download_bilateral_grids(std::vector<float>& out, cudaStream_t stream) const {
  bilateral_grids_.download(out, stream);
}
void PhysicalAppearanceChain::download_glare_grids(std::vector<float>& out, cudaStream_t stream) const {
  glare_grids_.download(out, stream);
}

void PhysicalAppearanceChain::export_state(
    AppearanceStateSnapshot& out, cudaStream_t stream) const {
  out.num_frames = num_frames_;
  out.num_lenses = num_lenses_;
  out.adam_step = adam_step_;
  out.bilat_global_step = bilat_global_step_;
  out.glare_global_step = glare_global_step_;
  out.frame_steps.assign(frame_steps_.begin(), frame_steps_.end());
  out.bilat_steps.assign(bilat_steps_.begin(), bilat_steps_.end());
  out.lens_steps.assign(lens_steps_.begin(), lens_steps_.end());
  out.glare_steps.assign(glare_steps_.begin(), glare_steps_.end());

  light_grids_.download(out.light_grids, stream);
  m_light_.download(out.m_light, stream);
  v_light_.download(out.v_light, stream);
  bilateral_grids_.download(out.bilateral_grids, stream);
  m_bilat_.download(out.m_bilat, stream);
  v_bilat_.download(out.v_bilat, stream);
  glare_grids_.download(out.glare_grids, stream);
  m_glare_.download(out.m_glare, stream);
  v_glare_.download(out.v_glare, stream);
  exposure_ev_.download(out.exposure_ev, stream);
  m_exp_.download(out.m_exp, stream);
  v_exp_.download(out.v_exp, stream);
  color_offset_.download(out.color_offset, stream);
  m_col_.download(out.m_col, stream);
  v_col_.download(out.v_col, stream);
  GSPLAT_CUDA_CHECK(cudaStreamSynchronize(stream));
}

bool PhysicalAppearanceChain::import_state(
    const AppearanceStateSnapshot& in, cudaStream_t stream) {
  if (in.num_frames != num_frames_ || in.num_lenses != num_lenses_) return false;
  const size_t nf = size_t(num_frames_);
  const size_t nl = size_t(num_lenses_);
  const size_t light_n = nl * AppearanceConfig::kLightGridSize;
  const size_t bilat_n = nf * AppearanceConfig::kBilatGridSliceSize;
  const size_t glare_n = nl * AppearanceConfig::kGlareGridSize;
  if (in.frame_steps.size() != nf || in.bilat_steps.size() != nf ||
      in.lens_steps.size() != nl || in.glare_steps.size() != nl ||
      in.light_grids.size() != light_n || in.m_light.size() != light_n || in.v_light.size() != light_n ||
      in.bilateral_grids.size() != bilat_n || in.m_bilat.size() != bilat_n || in.v_bilat.size() != bilat_n ||
      in.glare_grids.size() != glare_n || in.m_glare.size() != glare_n || in.v_glare.size() != glare_n ||
      in.exposure_ev.size() != nf || in.m_exp.size() != nf || in.v_exp.size() != nf ||
      in.color_offset.size() != nf * 3u || in.m_col.size() != nf * 3u || in.v_col.size() != nf * 3u) {
    return false;
  }

  adam_step_ = in.adam_step;
  bilat_global_step_ = in.bilat_global_step;
  glare_global_step_ = in.glare_global_step;
  frame_steps_.assign(in.frame_steps.begin(), in.frame_steps.end());
  bilat_steps_.assign(in.bilat_steps.begin(), in.bilat_steps.end());
  lens_steps_.assign(in.lens_steps.begin(), in.lens_steps.end());
  glare_steps_.assign(in.glare_steps.begin(), in.glare_steps.end());

  light_grids_.upload(in.light_grids, stream);
  m_light_.upload(in.m_light, stream);
  v_light_.upload(in.v_light, stream);
  bilateral_grids_.upload(in.bilateral_grids, stream);
  m_bilat_.upload(in.m_bilat, stream);
  v_bilat_.upload(in.v_bilat, stream);
  glare_grids_.upload(in.glare_grids, stream);
  m_glare_.upload(in.m_glare, stream);
  v_glare_.upload(in.v_glare, stream);
  exposure_ev_.upload(in.exposure_ev, stream);
  m_exp_.upload(in.m_exp, stream);
  v_exp_.upload(in.v_exp, stream);
  color_offset_.upload(in.color_offset, stream);
  m_col_.upload(in.m_col, stream);
  v_col_.upload(in.v_col, stream);
  zero_grads(stream);
  GSPLAT_CUDA_CHECK(cudaStreamSynchronize(stream));
  return true;
}

}  // namespace geosun::splat
