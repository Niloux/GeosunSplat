/* Copyright (c) 2026 Geosun. All rights reserved. */

#include "engine/losses/photometric_losses.hpp"

#include "base/cuda_check.hpp"
#include "engine/raster/raster_math.cuh"

#include <algorithm>
#include <cmath>
#include <vector>

namespace geosun::splat {
namespace {

constexpr int kSsimRadius = 5;  // 11x11 window
constexpr int kSsimBlock = 16;
constexpr int kSsimTile = kSsimBlock + 2 * kSsimRadius;  // 26

// Precomputed 11-tap 1D Gaussian kernel LUT for sigma = 1.5 (d = -5 .. +5).
__device__ constexpr float kGauss1D[11] = {
    0.0038659201f, 0.0285655008f, 0.1353352832f, 0.4111122905f, 0.8007374029f,
    1.0000000000f,
    0.8007374029f, 0.4111122905f, 0.1353352832f, 0.0285655008f, 0.0038659201f};

__device__ __forceinline__ float clampf(float x, float lo, float hi) {
  return fminf(fmaxf(x, lo), hi);
}

__device__ __forceinline__ bool is_inside_cropbox(
    int x, int y, float d,
    const raster::CameraViewPod& cam,
    const OrientedCropBox& box) {
  if (!box.enabled || d <= 0.0f) return true;

  raster::detail::f3 o_w, d_w;
  raster::detail::generate_pixel_ray(cam, x, y, o_w, d_w);
  const float pw[3] = {
      o_w.x + d * d_w.x,
      o_w.y + d * d_w.y,
      o_w.z + d * d_w.z};

  const float rel[3] = {pw[0] - box.center[0], pw[1] - box.center[1], pw[2] - box.center[2]};
  for (int i = 0; i < 3; ++i) {
    const float proj = box.R_world_to_box[i * 3 + 0] * rel[0] +
                       box.R_world_to_box[i * 3 + 1] * rel[1] +
                       box.R_world_to_box[i * 3 + 2] * rel[2];
    if (fabsf(proj) > box.half_extent[i]) return false;
  }
  return true;
}

__global__ void roi_and_mask_kernel(
    int W, int H,
    float blur_weight,
    bool use_mask,
    bool bg_is_image,
    float sky_opacity_weight,
    float solid_alpha_weight,
    bool crop_to_cropbox,
    float cropbox_loss_weight,
    raster::CameraViewPod cam,
    OrientedCropBox box,
    const uint8_t* __restrict__ mask_band,
    const float* __restrict__ alpha,
    const float* __restrict__ expected_depth,
    const float* __restrict__ bg_rgb,
    const float* __restrict__ gt_rgb,
    const float* __restrict__ exposure_ev_ptr,
    const float* __restrict__ color_offset_ptr,
    float* __restrict__ roi_weights,
    float* __restrict__ solid_hole_map,
    float* __restrict__ v_alpha,
    float* __restrict__ v_bg_rgb,
    float* __restrict__ valid_count_dev,
    float* __restrict__ scalar_accum) {
  __shared__ float s_mask_loss[256];
  __shared__ float s_valid_cnt[256];
  const int tid = threadIdx.y * blockDim.x + threadIdx.x;
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;

  float local_mask_loss = 0.0f;
  float local_valid = 0.0f;
  if (x < W && y < H) {
    const int idx = y * W + x;
    const int hw = W * H;
    const uint8_t band = (use_mask && mask_band) ? mask_band[idx] : static_cast<uint8_t>(MaskBand::Solid);

    float w = 0.0f;
    float hole_def = 0.0f;
    const float a = alpha ? alpha[idx] : 1.0f;
    const float inv_hw = 1.0f / float(hw);

    if (band != static_cast<uint8_t>(MaskBand::Ignore)) {
      const bool is_sky = (use_mask && mask_band && band == static_cast<uint8_t>(MaskBand::Sky));
      if (!is_sky) {
        w = fmaxf(blur_weight, 0.0f);
        local_valid = 1.0f;

        // Only damp strictly converged rays outside the oriented cropbox (never damp empty/unconverged rays)
        if (w > 0.0f && crop_to_cropbox && box.enabled && a > 0.10f && expected_depth) {
          const float d_fg = expected_depth[idx] / fmaxf(a, 1e-4f);
          if (!is_inside_cropbox(x, y, d_fg, cam, box)) {
            w *= cropbox_loss_weight;
          }
        }
      }

      if (use_mask && mask_band) {
        constexpr float kBarrierEps = 0.05f;
        if (is_sky) {
          // Foreground splats receive zero photometric weight in Sky pixels (even when bg_is_image)
          w = 0.0f;
          const float u = 1.0f - a;
          if (u >= kBarrierEps) {
            local_mask_loss = sky_opacity_weight * (-logf(u)) * inv_hw;
            if (v_alpha) v_alpha[idx] += sky_opacity_weight * inv_hw / u;
          } else {
            local_mask_loss =
                sky_opacity_weight * (-logf(kBarrierEps) + (kBarrierEps - u) / kBarrierEps) * inv_hw;
            if (v_alpha) v_alpha[idx] += sky_opacity_weight * inv_hw / kBarrierEps;
          }

          // Skybox learns Sky pixels directly via smooth L1 on exposure-inverted gt_rgb
          if (bg_is_image && bg_rgb && gt_rgb && v_bg_rgb) {
            const float w_sky = fmaxf(blur_weight, 0.0f) / float(3 * hw);
            if (w_sky > 0.0f) {
              const float ev = exposure_ev_ptr ? exposure_ev_ptr[0] : 0.0f;
#pragma unroll
              for (int c = 0; c < 3; ++c) {
                const float col = color_offset_ptr ? color_offset_ptr[c] : 0.0f;
                const float inv_exp = exp2f(-clampf(ev + col, -8.0f, 8.0f));
                const float target_c = fminf(gt_rgb[c * hw + idx] * inv_exp, 8.0f);
                const float diff = bg_rgb[c * hw + idx] - target_c;
                const float denom = sqrtf(diff * diff + 1e-8f);
                v_bg_rgb[c * hw + idx] += w_sky * (diff / denom);
              }
            }
          }
        } else if (band == static_cast<uint8_t>(MaskBand::Solid)) {
          const float gap = fmaxf(0.0f, 0.98f - a);
          float bar_loss = 0.0f;
          float dbar_da = 0.0f;
          if (a >= kBarrierEps) {
            bar_loss = -logf(a);
            dbar_da = -1.0f / a;
          } else {
            bar_loss = -logf(kBarrierEps) + (kBarrierEps - a) / kBarrierEps;
            dbar_da = -1.0f / kBarrierEps;
          }
          // C1 log barrier continuation + quadratic gap hinge: max(0, 0.98 - a)^2
          local_mask_loss = solid_alpha_weight * (bar_loss + 5.0f * gap * gap) * inv_hw;
          if (v_alpha) {
            v_alpha[idx] += solid_alpha_weight * (dbar_da - 10.0f * gap) * inv_hw;
          }
          if (a < 0.85f) {
            hole_def = fmaxf(0.0f, 1.0f - a);
          }
        }
      }
    }

    roi_weights[idx] = w;
    solid_hole_map[idx] = hole_def;
  }

  s_valid_cnt[tid] = local_valid;
  if (scalar_accum) s_mask_loss[tid] = local_mask_loss;
  __syncthreads();
  for (int stride = 128; stride > 0; stride >>= 1) {
    if (tid < stride) {
      s_valid_cnt[tid] += s_valid_cnt[tid + stride];
      if (scalar_accum) s_mask_loss[tid] += s_mask_loss[tid + stride];
    }
    __syncthreads();
  }
  if (tid == 0) {
    if (valid_count_dev && s_valid_cnt[0] != 0.0f) {
      atomicAdd(valid_count_dev, s_valid_cnt[0]);
    }
    if (scalar_accum && s_mask_loss[0] != 0.0f) {
      atomicAdd(&scalar_accum[3], s_mask_loss[0]);
    }
  }
}

__device__ __forceinline__ float sobel_x(const float* img, int W, int H, int c, int x, int y) {
  int hw = W * H;
  const float* ch = img + c * hw;
  float r0 = ch[(y - 1) * W + (x + 1)] - ch[(y - 1) * W + (x - 1)];
  float r1 = ch[y * W + (x + 1)] - ch[y * W + (x - 1)];
  float r2 = ch[(y + 1) * W + (x + 1)] - ch[(y + 1) * W + (x - 1)];
  return (r0 + 2.0f * r1 + r2) * 0.125f;
}

__device__ __forceinline__ float sobel_y(const float* img, int W, int H, int c, int x, int y) {
  int hw = W * H;
  const float* ch = img + c * hw;
  float c0 = ch[(y + 1) * W + (x - 1)] - ch[(y - 1) * W + (x - 1)];
  float c1 = ch[(y + 1) * W + x] - ch[(y - 1) * W + x];
  float c2 = ch[(y + 1) * W + (x + 1)] - ch[(y - 1) * W + (x + 1)];
  return (c0 + 2.0f * c1 + c2) * 0.125f;
}

__global__ void l1_and_error_map_kernel(
    int W, int H,
    float l1_weight,
    float thin_structure_weight,
    float solid_hole_boost,
    const float* __restrict__ pred_rgb,
    const float* __restrict__ spatially_lit_rgb,
    const float* __restrict__ gt_rgb,
    const float* __restrict__ roi_weights,
    const float* __restrict__ solid_hole_map,
    const float* __restrict__ valid_count_dev,
    float* __restrict__ v_pred_rgb,
    float* __restrict__ pixel_error_map,
    float* __restrict__ scalar_accum) {
  constexpr int kHoleTile = 20;  // 16 + 2*2 halo for shared 5x5 dilation
  __shared__ float s_hole[kHoleTile][kHoleTile];
  __shared__ float s_l1[256];

  const int bx = blockIdx.x * 16;
  const int by = blockIdx.y * 16;
  const int tid = threadIdx.y * 16 + threadIdx.x;
  const int x = bx + threadIdx.x;
  const int y = by + threadIdx.y;

  const bool need_hole_tile = (pixel_error_map != nullptr && solid_hole_map != nullptr && solid_hole_boost > 0.0f);
  if (need_hole_tile) {
    for (int i = tid; i < kHoleTile * kHoleTile; i += 256) {
      const int ly = i / kHoleTile;
      const int lx = i % kHoleTile;
      const int gx = bx + lx - 2;
      const int gy = by + ly - 2;
      s_hole[ly][lx] = (gx >= 0 && gx < W && gy >= 0 && gy < H) ? solid_hole_map[gy * W + gx] : 0.0f;
    }
    __syncthreads();
  }

  float local_l1 = 0.0f;
  if (x < W && y < H) {
    const int idx = y * W + x;
    const int hw = W * H;
    const float w = roi_weights[idx];
    const float norm_pix = valid_count_dev ? fmaxf(*valid_count_dev, 1.0f) : float(hw);
    const float inv_norm = 1.0f / (3.0f * norm_pix);

    float ridge_boost = 1.0f;
    if (w > 0.0f && thin_structure_weight > 0.0f && x > 0 && x + 1 < W && y > 0 && y + 1 < H) {
      float g_sq = 0.0f;
#pragma unroll
      for (int c = 0; c < 3; ++c) {
        float gx = sobel_x(gt_rgb, W, H, c, x, y);
        float gy = sobel_y(gt_rgb, W, H, c, x, y);
        g_sq += gx * gx + gy * gy;
      }
      float g_mag = sqrtf(g_sq / 3.0f);
      ridge_boost = 1.0f + thin_structure_weight * fminf(g_mag * 4.0f, 1.0f);
    }

    float err_sum = 0.0f;
    float lit_contrast = 0.0f;
    const float w_eff = l1_weight * w * ridge_boost * inv_norm;
#pragma unroll
    for (int c = 0; c < 3; ++c) {
      const float p = pred_rgb[c * hw + idx];
      const float g = gt_rgb[c * hw + idx];
      const float diff = p - g;
      err_sum += fabsf(diff);

      constexpr float kEpsSq = 1e-8f;
      const float denom = sqrtf(diff * diff + kEpsSq);
      local_l1 += w_eff * (denom - 1e-4f);
      v_pred_rgb[c * hw + idx] += w_eff * (diff / denom);

      if (pixel_error_map && spatially_lit_rgb && x > 0 && x + 1 < W && y > 0 && y + 1 < H) {
        float lap = fabsf(4.0f * spatially_lit_rgb[c * hw + idx] -
                          spatially_lit_rgb[c * hw + (y * W + x - 1)] -
                          spatially_lit_rgb[c * hw + (y * W + x + 1)] -
                          spatially_lit_rgb[c * hw + ((y - 1) * W + x)] -
                          spatially_lit_rgb[c * hw + ((y + 1) * W + x)]);
        lit_contrast += lap;
      }
    }

    if (pixel_error_map) {
      float hole_bonus = 0.0f;
      if (w > 0.0f && need_hole_tile) {
        float max_hole = 0.0f;
        const int cy = threadIdx.y + 2;
        const int cx = threadIdx.x + 2;
#pragma unroll
        for (int dy = -2; dy <= 2; ++dy) {
#pragma unroll
          for (int dx = -2; dx <= 2; ++dx) {
            const float hd = s_hole[cy + dy][cx + dx];
            if (hd > 0.0f) {
              const int d_cheb = max(abs(dx), abs(dy));
              const float ring_w = (d_cheb == 0) ? 1.0f : ((d_cheb == 1) ? 0.85f : 0.40f);
              max_hole = fmaxf(max_hole, hd * ring_w);
            }
          }
        }
        hole_bonus = solid_hole_boost * max_hole;
      }
      pixel_error_map[idx] =
          w * ((err_sum / 3.0f) * ridge_boost + 0.05f * (lit_contrast / 3.0f) + hole_bonus);
    }
  }

  if (scalar_accum) {
    s_l1[tid] = local_l1;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
      if (tid < stride) s_l1[tid] += s_l1[tid + stride];
      __syncthreads();
    }
    if (tid == 0 && s_l1[0] != 0.0f) {
      atomicAdd(&scalar_accum[0], s_l1[0]);
    }
  }
}

// Luminance Sobel gradient residual (3x faster than 3-channel & suppresses chroma noise)
__global__ void sobel_grad_loss_kernel(
    int W, int H,
    float grad_weight,
    float thin_structure_weight,
    const float* __restrict__ pred_rgb,
    const float* __restrict__ gt_rgb,
    const float* __restrict__ roi_weights,
    const float* __restrict__ valid_count_dev,
    float* __restrict__ v_pred_rgb,
    float* __restrict__ scalar_accum) {
  constexpr int kTileIn = 20;   // [-2 .. 17]
  constexpr int kTileMid = 18;  // [-1 .. 16] patch centers

  __shared__ float s_roi[kTileIn][kTileIn];
  __shared__ float s_pred[kTileIn][kTileIn];
  __shared__ float s_gt[kTileIn][kTileIn];
  __shared__ float s_ax[kTileMid][kTileMid];
  __shared__ float s_ay[kTileMid][kTileMid];
  __shared__ float s_w_eff[kTileMid][kTileMid];
  __shared__ float s_loss_cell[kTileMid][kTileMid];
  __shared__ float s_grad[256];

  const int bx = blockIdx.x * 16;
  const int by = blockIdx.y * 16;
  const int tid = threadIdx.y * 16 + threadIdx.x;
  const int hw = W * H;
  const float norm_pix = valid_count_dev ? fmaxf(*valid_count_dev, 1.0f) : float(hw);
  // Divide by (2 * valid_pixels) for dx + dy luminance components
  const float inv_norm = 1.0f / (2.0f * norm_pix);
  constexpr float kEpsSq = 1e-6f;

  for (int i = tid; i < kTileIn * kTileIn; i += 256) {
    const int iy = i / kTileIn;
    const int ix = i % kTileIn;
    const int gx = bx + ix - 2;
    const int gy = by + iy - 2;
    if (gx >= 0 && gx < W && gy >= 0 && gy < H) {
      const int idx = gy * W + gx;
      s_roi[iy][ix] = roi_weights[idx];
      s_pred[iy][ix] = 0.2126f * pred_rgb[0 * hw + idx] +
                       0.7152f * pred_rgb[1 * hw + idx] +
                       0.0722f * pred_rgb[2 * hw + idx];
      s_gt[iy][ix] = 0.2126f * gt_rgb[0 * hw + idx] +
                     0.7152f * gt_rgb[1 * hw + idx] +
                     0.0722f * gt_rgb[2 * hw + idx];
    } else {
      s_roi[iy][ix] = 0.0f;
      s_pred[iy][ix] = 0.0f;
      s_gt[iy][ix] = 0.0f;
    }
  }
  __syncthreads();

  auto sobel_shared_x = [](const float arr[kTileIn][kTileIn], int cy, int cx) -> float {
    const float r0 = arr[cy - 1][cx + 1] - arr[cy - 1][cx - 1];
    const float r1 = arr[cy][cx + 1] - arr[cy][cx - 1];
    const float r2 = arr[cy + 1][cx + 1] - arr[cy + 1][cx - 1];
    return (r0 + 2.0f * r1 + r2) * 0.125f;
  };
  auto sobel_shared_y = [](const float arr[kTileIn][kTileIn], int cy, int cx) -> float {
    const float c0 = arr[cy + 1][cx - 1] - arr[cy - 1][cx - 1];
    const float c1 = arr[cy + 1][cx] - arr[cy - 1][cx];
    const float c2 = arr[cy + 1][cx + 1] - arr[cy - 1][cx + 1];
    return (c0 + 2.0f * c1 + c2) * 0.125f;
  };

  for (int i = tid; i < kTileMid * kTileMid; i += 256) {
    const int py_l = i / kTileMid;
    const int px_l = i % kTileMid;
    const int px = bx + px_l - 1;
    const int py = by + py_l - 1;
    bool valid = (px > 0 && px < W - 1 && py > 0 && py < H - 1);
    const int cy = py_l + 1;
    const int cx = px_l + 1;
    if (valid) {
      for (int oy = -1; oy <= 1 && valid; ++oy) {
        for (int ox = -1; ox <= 1; ++ox) {
          if (s_roi[cy + oy][cx + ox] <= 0.0f) {
            valid = false;
            break;
          }
        }
      }
    }
    if (valid) {
      const float gx_gt = sobel_shared_x(s_gt, cy, cx);
      const float gy_gt = sobel_shared_y(s_gt, cy, cx);
      const float dx = sobel_shared_x(s_pred, cy, cx) - gx_gt;
      const float dy = sobel_shared_y(s_pred, cy, cx) - gy_gt;
      const float rx = sqrtf(dx * dx + kEpsSq);
      const float ry = sqrtf(dy * dy + kEpsSq);
      s_ax[py_l][px_l] = dx / rx;
      s_ay[py_l][px_l] = dy / ry;
      s_loss_cell[py_l][px_l] = rx + ry - 2.0f * 1e-3f;

      (void)gx_gt;
      (void)gy_gt;
      (void)thin_structure_weight;
      const float w_c = s_roi[cy][cx];
      s_w_eff[py_l][px_l] = 0.5f * grad_weight * w_c * inv_norm;
    } else {
      s_ax[py_l][px_l] = 0.0f;
      s_ay[py_l][px_l] = 0.0f;
      s_loss_cell[py_l][px_l] = 0.0f;
      s_w_eff[py_l][px_l] = 0.0f;
    }
  }
  __syncthreads();

  const int x = bx + threadIdx.x;
  const int y = by + threadIdx.y;
  float local_loss = 0.0f;
  if (x < W && y < H) {
    const int cy_l = threadIdx.y + 1;
    const int cx_l = threadIdx.x + 1;
    local_loss = s_w_eff[cy_l][cx_l] * s_loss_cell[cy_l][cx_l];

    static constexpr float kSx[3][3] = {
        {-0.125f, 0.0f, 0.125f},
        {-0.250f, 0.0f, 0.250f},
        {-0.125f, 0.0f, 0.125f}};
    static constexpr float kSy[3][3] = {
        {-0.125f, -0.250f, -0.125f},
        {0.0f, 0.0f, 0.0f},
        {0.125f, 0.250f, 0.125f}};

    float acc_lum = 0.0f;
#pragma unroll
    for (int ky = 0; ky < 3; ++ky) {
      const int py_l = cy_l - (ky - 1);
#pragma unroll
      for (int kx = 0; kx < 3; ++kx) {
        const int px_l = cx_l - (kx - 1);
        const float w_eff = s_w_eff[py_l][px_l];
        if (w_eff <= 0.0f) continue;
        acc_lum += w_eff * (s_ax[py_l][px_l] * kSx[ky][kx] + s_ay[py_l][px_l] * kSy[ky][kx]);
      }
    }
    const int idx = y * W + x;
    v_pred_rgb[0 * hw + idx] += 0.2126f * acc_lum;
    v_pred_rgb[1 * hw + idx] += 0.7152f * acc_lum;
    v_pred_rgb[2 * hw + idx] += 0.0722f * acc_lum;
  }

  if (scalar_accum) {
    s_grad[tid] = local_loss;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
      if (tid < stride) s_grad[tid] += s_grad[tid + stride];
      __syncthreads();
    }
    if (tid == 0 && s_grad[0] != 0.0f) {
      atomicAdd(&scalar_accum[2], s_grad[0]);
    }
  }
}

// 2-stage separable 1D horizontal + vertical shared-memory SSIM forward pass
// with 1-bit/pixel shared-memory mask cache (mathematically identical to 11x11 2D masked sum).
__global__ void ssim_forward_pass_kernel(
    int W, int H,
    float ssim_weight,
    float blur_weight,
    const float* __restrict__ pred_rgb,
    const float* __restrict__ gt_rgb,
    const float* __restrict__ roi_weights,
    const float* __restrict__ valid_count_dev,
    float* __restrict__ d_app_mux_buf,  // [3, H, W] (SSIM-L mean partial)
    float* __restrict__ d_cs_mux_buf,   // [3, H, W] (SSIM-CS mean partial)
    float* __restrict__ d_ex2_buf,      // [3, H, W]
    float* __restrict__ d_exy_buf,      // [3, H, W]
    float* __restrict__ scalar_accum) {
  __shared__ uint32_t s_mask_bits[kSsimTile];
  __shared__ float s_pred[kSsimTile][kSsimTile];
  __shared__ float s_gt[kSsimTile][kSsimTile];

  __shared__ float s_hw[kSsimTile][kSsimBlock];
  __shared__ float s_hx[kSsimTile][kSsimBlock];
  __shared__ float s_hy[kSsimTile][kSsimBlock];
  __shared__ float s_hx2[kSsimTile][kSsimBlock];
  __shared__ float s_hy2[kSsimTile][kSsimBlock];
  __shared__ float s_hxy[kSsimTile][kSsimBlock];
  __shared__ float s_loss[256];

  const int c = blockIdx.z;
  const int bx = blockIdx.x * kSsimBlock;
  const int by = blockIdx.y * kSsimBlock;
  const int tid = threadIdx.y * kSsimBlock + threadIdx.x;
  const int hw = W * H;
  const float norm_pix = valid_count_dev ? fmaxf(*valid_count_dev, 1.0f) : float(hw);

  if (tid < kSsimTile) {
    s_mask_bits[tid] = 0u;
  }
  __syncthreads();

  for (int i = tid; i < kSsimTile * kSsimTile; i += 256) {
    const int ly = i / kSsimTile;
    const int lx = i % kSsimTile;
    const int gx = bx + lx - kSsimRadius;
    const int gy = by + ly - kSsimRadius;
    const bool valid = (gx >= 0 && gx < W && gy >= 0 && gy < H && roi_weights[gy * W + gx] > 0.0f);
    if (valid) {
      atomicOr(&s_mask_bits[ly], 1u << lx);
      const int idx = gy * W + gx;
      s_pred[ly][lx] = pred_rgb[c * hw + idx];
      s_gt[ly][lx] = gt_rgb[c * hw + idx];
    } else {
      s_pred[ly][lx] = 0.0f;
      s_gt[ly][lx] = 0.0f;
    }
  }
  __syncthreads();

  for (int i = tid; i < kSsimTile * kSsimBlock; i += 256) {
    const int ly = i / kSsimBlock;
    const int tx = i % kSsimBlock;
    const int cx = tx + kSsimRadius;
    const uint32_t row_bits = s_mask_bits[ly];

    float hw_s = 0.0f, hx_s = 0.0f, hy_s = 0.0f, hx2_s = 0.0f, hy2_s = 0.0f, hxy_s = 0.0f;
#pragma unroll
    for (int dx = -kSsimRadius; dx <= kSsimRadius; ++dx) {
      if ((row_bits >> (cx + dx)) & 1u) {
        const float w = kGauss1D[dx + kSsimRadius];
        const float px_v = s_pred[ly][cx + dx];
        const float py_v = s_gt[ly][cx + dx];
        hw_s += w;
        hx_s += w * px_v;
        hy_s += w * py_v;
        hx2_s += w * px_v * px_v;
        hy2_s += w * py_v * py_v;
        hxy_s += w * px_v * py_v;
      }
    }
    s_hw[ly][tx] = hw_s;
    s_hx[ly][tx] = hx_s;
    s_hy[ly][tx] = hy_s;
    s_hx2[ly][tx] = hx2_s;
    s_hy2[ly][tx] = hy2_s;
    s_hxy[ly][tx] = hxy_s;
  }
  __syncthreads();

  const int x = bx + threadIdx.x;
  const int y = by + threadIdx.y;
  float local_loss = 0.0f;

  if (x < W && y < H) {
    const int idx = y * W + x;
    const int cx = threadIdx.x + kSsimRadius;
    const int cy = threadIdx.y + kSsimRadius;
    const bool center_valid = ((s_mask_bits[cy] >> cx) & 1u) != 0u;

    if (!center_valid) {
      d_app_mux_buf[c * hw + idx] = 0.0f;
      d_cs_mux_buf[c * hw + idx] = 0.0f;
      d_ex2_buf[c * hw + idx] = 0.0f;
      d_exy_buf[c * hw + idx] = 0.0f;
    } else {
      float w_sum = 0.0f, ex = 0.0f, ey = 0.0f, ex2 = 0.0f, ey2 = 0.0f, exy = 0.0f;
#pragma unroll
      for (int dy = -kSsimRadius; dy <= kSsimRadius; ++dy) {
        const float wy = kGauss1D[dy + kSsimRadius];
        const int ry = cy + dy;
        w_sum += wy * s_hw[ry][threadIdx.x];
        ex += wy * s_hx[ry][threadIdx.x];
        ey += wy * s_hy[ry][threadIdx.x];
        ex2 += wy * s_hx2[ry][threadIdx.x];
        ey2 += wy * s_hy2[ry][threadIdx.x];
        exy += wy * s_hxy[ry][threadIdx.x];
      }

      if (w_sum <= 1e-6f) {
        d_app_mux_buf[c * hw + idx] = 0.0f;
        d_cs_mux_buf[c * hw + idx] = 0.0f;
        d_ex2_buf[c * hw + idx] = 0.0f;
        d_exy_buf[c * hw + idx] = 0.0f;
      } else {
        const float inv_w = 1.0f / w_sum;
        const float mux = ex * inv_w;
        const float muy = ey * inv_w;
        const float sx2 = ex2 * inv_w - mux * mux;
        const float sy2 = ey2 * inv_w - muy * muy;
        const float sxy = exy * inv_w - mux * muy;

        constexpr float kC1 = 0.01f * 0.01f;
        const float c2_base = 0.03f * 0.03f;
        const float c2 = c2_base * (1.0f + 2.0f * clampf(1.0f - blur_weight, 0.0f, 1.0f));

        const float A = 2.0f * mux * muy + kC1;
        const float B = 2.0f * sxy + c2;
        const float C = mux * mux + muy * muy + kC1;
        const float D = sx2 + sy2 + c2;

        const float ssim = (A * B) / (C * D);
        const float w_pix = ssim_weight * roi_weights[idx] / (3.0f * norm_pix);
        local_loss = w_pix * (1.0f - ssim);

        const float inv_cd = 1.0f / (C * D);
        const float d_ssim_dA = B * inv_cd;
        const float d_ssim_dB = A * inv_cd;
        const float d_ssim_dC = -(A * B) * inv_cd / C;
        const float d_ssim_dD = -(A * B) * inv_cd / D;

        const float d_loss_dmux_direct = -w_pix * (2.0f * muy * d_ssim_dA + 2.0f * mux * d_ssim_dC);
        const float d_loss_dsx2 = -w_pix * d_ssim_dD;
        const float d_loss_dsxy = -w_pix * 2.0f * d_ssim_dB;

        const float d_cs_ex = -2.0f * mux * d_loss_dsx2 - muy * d_loss_dsxy;
        d_app_mux_buf[c * hw + idx] = d_loss_dmux_direct * inv_w;
        d_cs_mux_buf[c * hw + idx] = d_cs_ex * inv_w;
        d_ex2_buf[c * hw + idx] = d_loss_dsx2 * inv_w;
        d_exy_buf[c * hw + idx] = d_loss_dsxy * inv_w;
      }
    }
  }

  if (scalar_accum) {
    s_loss[tid] = local_loss;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
      if (tid < stride) s_loss[tid] += s_loss[tid + stride];
      __syncthreads();
    }
    if (tid == 0 && s_loss[0] != 0.0f) {
      atomicAdd(&scalar_accum[1], s_loss[0]);
    }
  }
}

__global__ void ssim_backward_gather_kernel(
    int W, int H,
    const float* __restrict__ pred_rgb,
    const float* __restrict__ gt_rgb,
    const float* __restrict__ roi_weights,
    const float* __restrict__ d_app_mux_buf,
    const float* __restrict__ d_cs_mux_buf,
    const float* __restrict__ d_ex2_buf,
    const float* __restrict__ d_exy_buf,
    float* __restrict__ v_app_rgb,
    float* __restrict__ v_cs_rgb) {
  __shared__ uint32_t s_mask_bits[kSsimTile];
  __shared__ float s_dapp[kSsimTile][kSsimTile];
  __shared__ float s_dcs[kSsimTile][kSsimTile];
  __shared__ float s_dex2[kSsimTile][kSsimTile];
  __shared__ float s_dexy[kSsimTile][kSsimTile];

  __shared__ float s_hdapp[kSsimTile][kSsimBlock];
  __shared__ float s_hdcs[kSsimTile][kSsimBlock];
  __shared__ float s_hde2[kSsimTile][kSsimBlock];
  __shared__ float s_hdey[kSsimTile][kSsimBlock];

  const int c = blockIdx.z;
  const int bx = blockIdx.x * kSsimBlock;
  const int by = blockIdx.y * kSsimBlock;
  const int tid = threadIdx.y * kSsimBlock + threadIdx.x;
  const int hw = W * H;

  if (tid < kSsimTile) {
    s_mask_bits[tid] = 0u;
  }
  __syncthreads();

  for (int i = tid; i < kSsimTile * kSsimTile; i += 256) {
    const int ly = i / kSsimTile;
    const int lx = i % kSsimTile;
    const int gx = bx + lx - kSsimRadius;
    const int gy = by + ly - kSsimRadius;
    if (gx >= 0 && gx < W && gy >= 0 && gy < H && roi_weights[gy * W + gx] > 0.0f) {
      atomicOr(&s_mask_bits[ly], 1u << lx);
      const int idx = gy * W + gx;
      s_dapp[ly][lx] = d_app_mux_buf[c * hw + idx];
      s_dcs[ly][lx] = d_cs_mux_buf[c * hw + idx];
      s_dex2[ly][lx] = d_ex2_buf[c * hw + idx];
      s_dexy[ly][lx] = d_exy_buf[c * hw + idx];
    } else {
      s_dapp[ly][lx] = 0.0f;
      s_dcs[ly][lx] = 0.0f;
      s_dex2[ly][lx] = 0.0f;
      s_dexy[ly][lx] = 0.0f;
    }
  }
  __syncthreads();

  for (int i = tid; i < kSsimTile * kSsimBlock; i += 256) {
    const int ly = i / kSsimBlock;
    const int tx = i % kSsimBlock;
    const int cx = tx + kSsimRadius;
    const uint32_t row_bits = s_mask_bits[ly];

    float dapp_s = 0.0f, dcs_s = 0.0f, de2_s = 0.0f, dey_s = 0.0f;
#pragma unroll
    for (int dx = -kSsimRadius; dx <= kSsimRadius; ++dx) {
      if ((row_bits >> (cx + dx)) & 1u) {
        const float w = kGauss1D[dx + kSsimRadius];
        dapp_s += w * s_dapp[ly][cx + dx];
        dcs_s += w * s_dcs[ly][cx + dx];
        de2_s += w * s_dex2[ly][cx + dx];
        dey_s += w * s_dexy[ly][cx + dx];
      }
    }
    s_hdapp[ly][tx] = dapp_s;
    s_hdcs[ly][tx] = dcs_s;
    s_hde2[ly][tx] = de2_s;
    s_hdey[ly][tx] = dey_s;
  }
  __syncthreads();

  const int x = bx + threadIdx.x;
  const int y = by + threadIdx.y;
  if (x >= W || y >= H) return;

  const int cx = threadIdx.x + kSsimRadius;
  const int cy = threadIdx.y + kSsimRadius;
  if (((s_mask_bits[cy] >> cx) & 1u) == 0u) return;

  float sum_dapp = 0.0f, sum_dcs = 0.0f, sum_de2 = 0.0f, sum_dey = 0.0f;
#pragma unroll
  for (int dy = -kSsimRadius; dy <= kSsimRadius; ++dy) {
    const float wy = kGauss1D[dy + kSsimRadius];
    const int ry = cy + dy;
    sum_dapp += wy * s_hdapp[ry][threadIdx.x];
    sum_dcs += wy * s_hdcs[ry][threadIdx.x];
    sum_de2 += wy * s_hde2[ry][threadIdx.x];
    sum_dey += wy * s_hdey[ry][threadIdx.x];
  }

  const int idx = y * W + x;
  const float px_val = pred_rgb[c * hw + idx];
  const float gy_val = gt_rgb[c * hw + idx];
  if (v_app_rgb) {
    v_app_rgb[c * hw + idx] += sum_dapp;
  }
  if (v_cs_rgb) {
    v_cs_rgb[c * hw + idx] += sum_dcs + 2.0f * px_val * sum_de2 + gy_val * sum_dey;
  }
}

__global__ void color_variance_loss_kernel(
    int W, int H,
    float weight,
    const float* __restrict__ pred_rgb,
    const float* __restrict__ gt_rgb,
    const float* __restrict__ roi_weights,
    const float* __restrict__ valid_count_dev,
    float* __restrict__ v_pred_rgb,
    float* __restrict__ scalar_accum) {
  constexpr int kTileIn = 20;   // [-2 .. 17]
  constexpr int kTileMid = 18;  // [-1 .. 16] patch centers

  __shared__ float s_pred[kTileIn][kTileIn];
  __shared__ float s_gt[kTileIn][kTileIn];
  __shared__ float s_roi[kTileIn][kTileIn];
  __shared__ float s_scale[kTileMid][kTileMid];
  __shared__ float s_mp[kTileMid][kTileMid];
  __shared__ float s_loss[kTileMid][kTileMid];
  __shared__ float s_cvar[256];

  const int c = blockIdx.z;
  const int bx = blockIdx.x * 16;
  const int by = blockIdx.y * 16;
  const int tid = threadIdx.y * 16 + threadIdx.x;
  const int hw = W * H;
  const float norm_pix = valid_count_dev ? fmaxf(*valid_count_dev, 1.0f) : float(hw);
  const float inv_norm = 1.0f / (3.0f * norm_pix);

  for (int i = tid; i < kTileIn * kTileIn; i += 256) {
    const int iy = i / kTileIn;
    const int ix = i % kTileIn;
    const int gx = bx + ix - 2;
    const int gy = by + iy - 2;
    if (gx >= 0 && gx < W && gy >= 0 && gy < H) {
      const int idx = gy * W + gx;
      s_pred[iy][ix] = pred_rgb[c * hw + idx];
      s_gt[iy][ix] = gt_rgb[c * hw + idx];
      s_roi[iy][ix] = roi_weights[idx];
    } else {
      s_pred[iy][ix] = 0.0f;
      s_gt[iy][ix] = 0.0f;
      s_roi[iy][ix] = 0.0f;
    }
  }
  __syncthreads();

  for (int i = tid; i < kTileMid * kTileMid; i += 256) {
    const int py_l = i / kTileMid;
    const int px_l = i % kTileMid;
    const int px = bx + px_l - 1;
    const int py = by + py_l - 1;

    float scale_v = 0.0f;
    float mp_v = 0.0f;
    float loss_v = 0.0f;
    if (px > 0 && px < W - 1 && py > 0 && py < H - 1) {
      const int cy = py_l + 1;
      const int cx = px_l + 1;
      bool valid = true;
      for (int oy = -1; oy <= 1 && valid; ++oy) {
        for (int ox = -1; ox <= 1; ++ox) {
          if (s_roi[cy + oy][cx + ox] <= 0.0f) {
            valid = false;
            break;
          }
        }
      }
      if (valid) {
        float mp = 0.0f, mg = 0.0f;
        for (int oy = -1; oy <= 1; ++oy) {
          for (int ox = -1; ox <= 1; ++ox) {
            mp += s_pred[cy + oy][cx + ox];
            mg += s_gt[cy + oy][cx + ox];
          }
        }
        mp /= 9.0f;
        mg /= 9.0f;
        float vp = 0.0f, vg = 0.0f;
        for (int oy = -1; oy <= 1; ++oy) {
          for (int ox = -1; ox <= 1; ++ox) {
            const float dp = s_pred[cy + oy][cx + ox] - mp;
            const float dg = s_gt[cy + oy][cx + ox] - mg;
            vp += dp * dp;
            vg += dg * dg;
          }
        }
        vp /= 9.0f;
        vg /= 9.0f;
        const float deficit = fmaxf(0.0f, vg - vp);
        if (deficit > 0.0f) {
          const float w_eff = weight * s_roi[cy][cx] * inv_norm;
          loss_v = w_eff * deficit * deficit;
          scale_v = w_eff * (-2.0f * deficit) * (2.0f / 9.0f);
          mp_v = mp;
        }
      }
    }
    s_scale[py_l][px_l] = scale_v;
    s_mp[py_l][px_l] = mp_v;
    s_loss[py_l][px_l] = loss_v;
  }
  __syncthreads();

  const int x = bx + threadIdx.x;
  const int y = by + threadIdx.y;
  float local_loss = 0.0f;
  if (x < W && y < H) {
    const int cy_l = threadIdx.y + 1;
    const int cx_l = threadIdx.x + 1;
    local_loss = s_loss[cy_l][cx_l];
    const float p_xy = s_pred[threadIdx.y + 2][threadIdx.x + 2];

    float acc_g = 0.0f;
#pragma unroll
    for (int py_l = cy_l - 1; py_l <= cy_l + 1; ++py_l) {
#pragma unroll
      for (int px_l = cx_l - 1; px_l <= cx_l + 1; ++px_l) {
        const float sc = s_scale[py_l][px_l];
        if (sc != 0.0f) {
          acc_g += sc * (p_xy - s_mp[py_l][px_l]);
        }
      }
    }
    v_pred_rgb[c * hw + (y * W + x)] += acc_g;
  }

  if (scalar_accum) {
    s_cvar[tid] = local_loss;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
      if (tid < stride) s_cvar[tid] += s_cvar[tid + stride];
      __syncthreads();
    }
    if (tid == 0 && s_cvar[0] != 0.0f) {
      atomicAdd(&scalar_accum[4], s_cvar[0]);
    }
  }
}

}  // namespace

void PhotometricLossRunner::compute(
    const PhotometricLossConfig& cfg,
    const PhotometricLossInput& in,
    PhotometricLossOutput& out,
    cudaStream_t stream) {
  if (in.width <= 0 || in.height <= 0 || !in.corrected_rgb || !in.gt_rgb || !out.v_corrected_rgb) {
    return;
  }

  const size_t hw = size_t(in.width) * size_t(in.height);
  roi_weights_.resize(hw, stream);
  solid_hole_map_.resize(hw, stream);
  valid_count_dev_.resize(1, stream);
  valid_count_dev_.zero(stream);

  const bool record_scalars = cfg.download_scalars || (cfg.async_scalar_dst != nullptr);
  if (record_scalars) {
    scalar_accum_.resize(5, stream);
    scalar_accum_.zero(stream);
  }
  float* scalar_ptr = record_scalars ? scalar_accum_.data() : nullptr;

  GSPLAT_CUDA_CHECK(cudaMemsetAsync(out.v_corrected_rgb, 0, 3 * hw * sizeof(float), stream));
  if (out.v_spatially_lit_rgb && out.v_spatially_lit_rgb != out.v_corrected_rgb) {
    GSPLAT_CUDA_CHECK(cudaMemsetAsync(out.v_spatially_lit_rgb, 0, 3 * hw * sizeof(float), stream));
  }
  if (out.v_alpha) {
    GSPLAT_CUDA_CHECK(cudaMemsetAsync(out.v_alpha, 0, hw * sizeof(float), stream));
  }

  dim3 block(16, 16);
  dim3 grid((in.width + 15) / 16, (in.height + 15) / 16);

  roi_and_mask_kernel<<<grid, block, 0, stream>>>(
      in.width, in.height,
      in.blur_weight, cfg.use_mask, in.bg_is_image,
      cfg.sky_opacity_weight, cfg.solid_alpha_weight,
      cfg.crop_to_cropbox, cfg.cropbox_loss_weight,
      in.camera, in.cropbox,
      in.mask_band, in.alpha, in.expected_depth,
      in.bg_rgb, in.gt_rgb, in.exposure_ev_ptr, in.color_offset_ptr,
      roi_weights_.data(), solid_hole_map_.data(),
      out.v_alpha, out.v_bg_rgb, valid_count_dev_.data(), scalar_ptr);

  const float l1_weight = std::max(0.0f, 1.0f - cfg.lambda_dssim);
  l1_and_error_map_kernel<<<grid, block, 0, stream>>>(
      in.width, in.height,
      l1_weight, cfg.thin_structure_weight, cfg.solid_hole_boost,
      in.corrected_rgb, in.corrected_rgb, in.gt_rgb,
      roi_weights_.data(), solid_hole_map_.data(), valid_count_dev_.data(),
      out.v_corrected_rgb, out.pixel_error_map, scalar_ptr);

  // Decoupled SSIM-L -> v_corrected_rgb (exposure/color), while SSIM-CS & Sobel -> v_spatially_lit_rgb (stop-grad on appearance).
  const float* lit_rgb = in.corrected_rgb;
  float* v_lit_rgb = out.v_spatially_lit_rgb ? out.v_spatially_lit_rgb : out.v_corrected_rgb;

  if (cfg.gradient_loss_weight > 0.0f && in.iter >= cfg.grad_loss_start_iter) {
    sobel_grad_loss_kernel<<<grid, block, 0, stream>>>(
        in.width, in.height,
        cfg.gradient_loss_weight, cfg.thin_structure_weight,
        lit_rgb, in.gt_rgb, roi_weights_.data(), valid_count_dev_.data(),
        v_lit_rgb, scalar_ptr);
  }

  if (cfg.lambda_dssim > 0.0f) {
    ssim_scratch_.resize(12 * hw, stream);
    float* d_app_mux = ssim_scratch_.data();
    float* d_cs_mux = d_app_mux + 3 * hw;
    float* d_ex2 = d_cs_mux + 3 * hw;
    float* d_exy = d_ex2 + 3 * hw;

    dim3 ssim_grid((in.width + kSsimBlock - 1) / kSsimBlock,
                   (in.height + kSsimBlock - 1) / kSsimBlock, 3);
    dim3 ssim_block(kSsimBlock, kSsimBlock);

    ssim_forward_pass_kernel<<<ssim_grid, ssim_block, 0, stream>>>(
        in.width, in.height,
        cfg.lambda_dssim, in.blur_weight,
        lit_rgb, in.gt_rgb, roi_weights_.data(), valid_count_dev_.data(),
        d_app_mux, d_cs_mux, d_ex2, d_exy, scalar_ptr);

    ssim_backward_gather_kernel<<<ssim_grid, ssim_block, 0, stream>>>(
        in.width, in.height,
        lit_rgb, in.gt_rgb, roi_weights_.data(),
        d_app_mux, d_cs_mux, d_ex2, d_exy, out.v_corrected_rgb, v_lit_rgb);
  }

  if (cfg.color_variance_weight > 0.0f && in.iter >= cfg.color_variance_warmup) {
    dim3 cvar_grid((in.width + 15) / 16, (in.height + 15) / 16, 3);
    color_variance_loss_kernel<<<cvar_grid, block, 0, stream>>>(
        in.width, in.height,
        cfg.color_variance_weight,
        in.corrected_rgb, in.gt_rgb, roi_weights_.data(), valid_count_dev_.data(),
        out.v_corrected_rgb, scalar_ptr);
  }

  GSPLAT_CUDA_CHECK(cudaGetLastError());

  if (cfg.async_scalar_dst != nullptr) {
    GSPLAT_CUDA_CHECK(cudaMemcpyAsync(
        cfg.async_scalar_dst, scalar_accum_.data(), 5 * sizeof(float),
        cudaMemcpyDeviceToHost, stream));
  } else if (cfg.download_scalars) {
    h_scalars_.resize(5);
    GSPLAT_CUDA_CHECK(cudaMemcpyAsync(
        h_scalars_.data(), scalar_accum_.data(), 5 * sizeof(float),
        cudaMemcpyDeviceToHost, stream));
    GSPLAT_CUDA_CHECK(cudaStreamSynchronize(stream));
    out.l1_loss = h_scalars_.data()[0];
    out.ssim_loss = h_scalars_.data()[1];
    out.grad_loss = h_scalars_.data()[2];
    out.mask_loss = h_scalars_.data()[3];
    out.color_var_loss = h_scalars_.data()[4];
    out.total_loss = out.l1_loss + out.ssim_loss + out.grad_loss + out.mask_loss + out.color_var_loss;
  }
}

}  // namespace geosun::splat
