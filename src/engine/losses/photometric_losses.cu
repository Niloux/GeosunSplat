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
    float* __restrict__ roi_weights,
    float* __restrict__ solid_hole_map,
    float* __restrict__ v_alpha,
    float* __restrict__ scalar_accum) {
  __shared__ float s_mask_loss[256];
  int tid = threadIdx.y * blockDim.x + threadIdx.x;
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;

  float local_mask_loss = 0.0f;
  if (x < W && y < H) {
    int idx = y * W + x;
    uint8_t band = (use_mask && mask_band) ? mask_band[idx] : static_cast<uint8_t>(MaskBand::Solid);

    float w = 0.0f;
    float hole_def = 0.0f;
    float a = alpha ? alpha[idx] : 1.0f;
    float inv_hw = 1.0f / float(W * H);

    if (band != static_cast<uint8_t>(MaskBand::Ignore)) {
      w = fmaxf(blur_weight, 0.0f);
      if (use_mask && mask_band && band == static_cast<uint8_t>(MaskBand::Sky) && !bg_is_image) {
        w = 0.0f;
      }
      if (w > 0.0f && crop_to_cropbox && box.enabled && a > 0.05f && expected_depth) {
        float d_fg = expected_depth[idx] / fmaxf(a, 1e-4f);
        if (!is_inside_cropbox(x, y, d_fg, cam, box)) {
          w *= cropbox_loss_weight;
        }
      }

      if (use_mask && mask_band) {
        constexpr float kBarrierEps = 0.05f;
        if (band == static_cast<uint8_t>(MaskBand::Sky)) {
          float u = 1.0f - a;
          if (u >= kBarrierEps) {
            local_mask_loss = sky_opacity_weight * (-logf(u)) * inv_hw;
            if (v_alpha) v_alpha[idx] += sky_opacity_weight * inv_hw / u;
          } else {
            local_mask_loss = sky_opacity_weight * (-logf(kBarrierEps) + (kBarrierEps - u) / kBarrierEps) * inv_hw;
            if (v_alpha) v_alpha[idx] += sky_opacity_weight * inv_hw / kBarrierEps;
          }
        } else if (band == static_cast<uint8_t>(MaskBand::Solid)) {
          float gap = fmaxf(0.0f, 0.98f - a);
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

  if (scalar_accum) {
    s_mask_loss[tid] = local_mask_loss;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
      if (tid < stride) s_mask_loss[tid] += s_mask_loss[tid + stride];
      __syncthreads();
    }
    if (tid == 0 && s_mask_loss[0] != 0.0f) {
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
    float* __restrict__ v_pred_rgb,
    float* __restrict__ pixel_error_map,
    float* __restrict__ scalar_accum) {
  __shared__ float s_l1[256];
  int tid = threadIdx.y * blockDim.x + threadIdx.x;
  int x = blockIdx.x * blockDim.x + threadIdx.x;
  int y = blockIdx.y * blockDim.y + threadIdx.y;

  float local_l1 = 0.0f;
  if (x < W && y < H) {
    int idx = y * W + x;
    int hw = W * H;
    float w = roi_weights[idx];
    float inv_norm = 1.0f / float(3 * hw);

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
#pragma unroll
    for (int c = 0; c < 3; ++c) {
      float p = pred_rgb[c * hw + idx];
      float g = gt_rgb[c * hw + idx];
      float diff = p - g;
      float abs_d = fabsf(diff);
      err_sum += abs_d;

      // Smooth L1 (Charbonnier eps = 1e-4)
      constexpr float kEpsSq = 1e-8f;
      float denom = sqrtf(diff * diff + kEpsSq);
      float w_eff = l1_weight * w * ridge_boost * inv_norm;
      local_l1 += w_eff * (denom - 1e-4f);
      v_pred_rgb[c * hw + idx] += w_eff * (diff / denom);

      if (spatially_lit_rgb && x > 0 && x + 1 < W && y > 0 && y + 1 < H) {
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
      if (w > 0.0f && solid_hole_map && solid_hole_boost > 0.0f) {
        int x0 = max(0, x - 2), x1 = min(W - 1, x + 2);
        int y0 = max(0, y - 2), y1 = min(H - 1, y + 2);
        float max_hole = 0.0f;
        for (int yy = y0; yy <= y1; ++yy) {
          for (int xx = x0; xx <= x1; ++xx) {
            float hd = solid_hole_map[yy * W + xx];
            if (hd > 0.0f) {
              int d_cheb = max(abs(xx - x), abs(yy - y));
              float ring_w = (d_cheb == 0) ? 1.0f : ((d_cheb == 1) ? 0.85f : 0.40f);
              max_hole = fmaxf(max_hole, hd * ring_w);
            }
          }
        }
        hole_bonus = solid_hole_boost * max_hole;
      }
      pixel_error_map[idx] = w * ((err_sum / 3.0f) * ridge_boost + 0.05f * (lit_contrast / 3.0f) + hole_bonus);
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

__global__ void sobel_grad_loss_kernel(
    int W, int H,
    float grad_weight,
    float thin_structure_weight,
    const float* __restrict__ pred_rgb,
    const float* __restrict__ gt_rgb,
    const float* __restrict__ roi_weights,
    float* __restrict__ v_pred_rgb,
    float* __restrict__ scalar_accum) {
  constexpr int kTileIn = 20;   // [-2 .. 17]
  constexpr int kTileMid = 18;  // [-1 .. 16] patch centers

  __shared__ float s_roi[kTileIn][kTileIn];
  __shared__ float s_pred[kTileIn][kTileIn];
  __shared__ float s_gt[kTileIn][kTileIn];
  __shared__ uint8_t s_valid[kTileMid][kTileMid];
  __shared__ float s_gsq[kTileMid][kTileMid];
  __shared__ float s_ax[3][kTileMid][kTileMid];
  __shared__ float s_ay[3][kTileMid][kTileMid];
  __shared__ float s_w_eff[kTileMid][kTileMid];
  __shared__ float s_loss_cell[kTileMid][kTileMid];
  __shared__ float s_grad[256];

  const int bx = blockIdx.x * 16;
  const int by = blockIdx.y * 16;
  const int tid = threadIdx.y * 16 + threadIdx.x;
  const int hw = W * H;
  const float inv_norm = 1.0f / float(3 * hw);
  constexpr float kEpsSq = 1e-6f;

  for (int i = tid; i < kTileIn * kTileIn; i += 256) {
    int iy = i / kTileIn;
    int ix = i % kTileIn;
    int gx = bx + ix - 2;
    int gy = by + iy - 2;
    s_roi[iy][ix] = (gx >= 0 && gx < W && gy >= 0 && gy < H) ? roi_weights[gy * W + gx] : 0.0f;
  }
  for (int i = tid; i < kTileMid * kTileMid; i += 256) {
    int py_l = i / kTileMid;
    int px_l = i % kTileMid;
    s_gsq[py_l][px_l] = 0.0f;
    s_loss_cell[py_l][px_l] = 0.0f;
  }
  __syncthreads();

  for (int i = tid; i < kTileMid * kTileMid; i += 256) {
    int py_l = i / kTileMid;
    int px_l = i % kTileMid;
    int px = bx + px_l - 1;
    int py = by + py_l - 1;
    bool valid = (px > 0 && px < W - 1 && py > 0 && py < H - 1);
    if (valid) {
      int cy = py_l + 1;
      int cx = px_l + 1;
      for (int oy = -1; oy <= 1 && valid; ++oy) {
        for (int ox = -1; ox <= 1; ++ox) {
          if (s_roi[cy + oy][cx + ox] <= 0.0f) {
            valid = false;
            break;
          }
        }
      }
    }
    s_valid[py_l][px_l] = valid ? 1 : 0;
  }
  __syncthreads();

  auto sobel_shared_x = [](const float arr[kTileIn][kTileIn], int cy, int cx) -> float {
    float r0 = arr[cy - 1][cx + 1] - arr[cy - 1][cx - 1];
    float r1 = arr[cy][cx + 1] - arr[cy][cx - 1];
    float r2 = arr[cy + 1][cx + 1] - arr[cy + 1][cx - 1];
    return (r0 + 2.0f * r1 + r2) * 0.125f;
  };
  auto sobel_shared_y = [](const float arr[kTileIn][kTileIn], int cy, int cx) -> float {
    float c0 = arr[cy + 1][cx - 1] - arr[cy - 1][cx - 1];
    float c1 = arr[cy + 1][cx] - arr[cy - 1][cx];
    float c2 = arr[cy + 1][cx + 1] - arr[cy - 1][cx + 1];
    return (c0 + 2.0f * c1 + c2) * 0.125f;
  };

  for (int c = 0; c < 3; ++c) {
    for (int i = tid; i < kTileIn * kTileIn; i += 256) {
      int iy = i / kTileIn;
      int ix = i % kTileIn;
      int gx = bx + ix - 2;
      int gy = by + iy - 2;
      if (gx >= 0 && gx < W && gy >= 0 && gy < H) {
        int idx = gy * W + gx;
        s_pred[iy][ix] = pred_rgb[c * hw + idx];
        s_gt[iy][ix] = gt_rgb[c * hw + idx];
      } else {
        s_pred[iy][ix] = 0.0f;
        s_gt[iy][ix] = 0.0f;
      }
    }
    __syncthreads();

    for (int i = tid; i < kTileMid * kTileMid; i += 256) {
      int py_l = i / kTileMid;
      int px_l = i % kTileMid;
      if (s_valid[py_l][px_l] != 0) {
        int cy = py_l + 1;
        int cx = px_l + 1;
        float gx_gt = sobel_shared_x(s_gt, cy, cx);
        float gy_gt = sobel_shared_y(s_gt, cy, cx);
        s_gsq[py_l][px_l] += gx_gt * gx_gt + gy_gt * gy_gt;

        float dx = sobel_shared_x(s_pred, cy, cx) - gx_gt;
        float dy = sobel_shared_y(s_pred, cy, cx) - gy_gt;
        float rx = sqrtf(dx * dx + kEpsSq);
        float ry = sqrtf(dy * dy + kEpsSq);
        s_ax[c][py_l][px_l] = dx / rx;
        s_ay[c][py_l][px_l] = dy / ry;
        s_loss_cell[py_l][px_l] += (rx + ry - 2.0f * 1e-3f);
      } else {
        s_ax[c][py_l][px_l] = 0.0f;
        s_ay[c][py_l][px_l] = 0.0f;
      }
    }
    __syncthreads();
  }

  for (int i = tid; i < kTileMid * kTileMid; i += 256) {
    int py_l = i / kTileMid;
    int px_l = i % kTileMid;
    if (s_valid[py_l][px_l] != 0) {
      float w_c = s_roi[py_l + 1][px_l + 1];
      float ridge = 1.0f;
      if (thin_structure_weight > 0.0f) {
        ridge += thin_structure_weight * fminf(sqrtf(s_gsq[py_l][px_l] / 3.0f) * 4.0f, 1.0f);
      }
      s_w_eff[py_l][px_l] = grad_weight * w_c * ridge * inv_norm;
    } else {
      s_w_eff[py_l][px_l] = 0.0f;
    }
  }
  __syncthreads();

  int x = bx + threadIdx.x;
  int y = by + threadIdx.y;
  float local_loss = 0.0f;
  if (x < W && y < H) {
    int cy_l = threadIdx.y + 1;
    int cx_l = threadIdx.x + 1;
    local_loss = s_w_eff[cy_l][cx_l] * s_loss_cell[cy_l][cx_l];

    static constexpr float kSx[3][3] = {
        {-0.125f, 0.0f, 0.125f},
        {-0.250f, 0.0f, 0.250f},
        {-0.125f, 0.0f, 0.125f}};
    static constexpr float kSy[3][3] = {
        {-0.125f, -0.250f, -0.125f},
        {0.0f, 0.0f, 0.0f},
        {0.125f, 0.250f, 0.125f}};

    float acc_g[3] = {0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int ky = 0; ky < 3; ++ky) {
      int py_l = cy_l - (ky - 1);
#pragma unroll
      for (int kx = 0; kx < 3; ++kx) {
        int px_l = cx_l - (kx - 1);
        float w_eff = s_w_eff[py_l][px_l];
        if (w_eff <= 0.0f) continue;
        float sx_tap = kSx[ky][kx];
        float sy_tap = kSy[ky][kx];
#pragma unroll
        for (int c = 0; c < 3; ++c) {
          acc_g[c] += w_eff * (s_ax[c][py_l][px_l] * sx_tap + s_ay[c][py_l][px_l] * sy_tap);
        }
      }
    }
#pragma unroll
    for (int c = 0; c < 3; ++c) {
      v_pred_rgb[c * hw + (y * W + x)] += acc_g[c];
    }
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
    float* __restrict__ d_mux_buf,   // [3, H, W]
    float* __restrict__ d_ex2_buf,   // [3, H, W]
    float* __restrict__ d_exy_buf,   // [3, H, W]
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

  int c = blockIdx.z;
  int bx = blockIdx.x * kSsimBlock;
  int by = blockIdx.y * kSsimBlock;
  int tid = threadIdx.y * kSsimBlock + threadIdx.x;
  int hw = W * H;

  if (tid < kSsimTile) {
    s_mask_bits[tid] = 0u;
  }
  __syncthreads();

  for (int i = tid; i < kSsimTile * kSsimTile; i += 256) {
    int ly = i / kSsimTile;
    int lx = i % kSsimTile;
    int gx = bx + lx - kSsimRadius;
    int gy = by + ly - kSsimRadius;
    bool valid = (gx >= 0 && gx < W && gy >= 0 && gy < H && roi_weights[gy * W + gx] > 0.0f);
    if (valid) {
      atomicOr(&s_mask_bits[ly], 1u << lx);
      int idx = gy * W + gx;
      s_pred[ly][lx] = pred_rgb[c * hw + idx];
      s_gt[ly][lx] = gt_rgb[c * hw + idx];
    } else {
      s_pred[ly][lx] = 0.0f;
      s_gt[ly][lx] = 0.0f;
    }
  }
  __syncthreads();

  // Stage 1: Separable 1D horizontal pass over 26 rows x 16 block columns.
  for (int i = tid; i < kSsimTile * kSsimBlock; i += 256) {
    int ly = i / kSsimBlock;
    int tx = i % kSsimBlock;
    int cx = tx + kSsimRadius;
    uint32_t row_bits = s_mask_bits[ly];

    float hw_s = 0.0f, hx_s = 0.0f, hy_s = 0.0f, hx2_s = 0.0f, hy2_s = 0.0f, hxy_s = 0.0f;
#pragma unroll
    for (int dx = -kSsimRadius; dx <= kSsimRadius; ++dx) {
      if ((row_bits >> (cx + dx)) & 1u) {
        float w = kGauss1D[dx + kSsimRadius];
        float px_v = s_pred[ly][cx + dx];
        float py_v = s_gt[ly][cx + dx];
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

  // Stage 2: Separable 1D vertical pass (11 taps).
  int x = bx + threadIdx.x;
  int y = by + threadIdx.y;
  float local_loss = 0.0f;

  if (x < W && y < H) {
    int idx = y * W + x;
    int cx = threadIdx.x + kSsimRadius;
    int cy = threadIdx.y + kSsimRadius;
    bool center_valid = ((s_mask_bits[cy] >> cx) & 1u) != 0u;

    if (!center_valid) {
      d_mux_buf[c * hw + idx] = 0.0f;
      d_ex2_buf[c * hw + idx] = 0.0f;
      d_exy_buf[c * hw + idx] = 0.0f;
    } else {
      float w_sum = 0.0f, ex = 0.0f, ey = 0.0f, ex2 = 0.0f, ey2 = 0.0f, exy = 0.0f;
#pragma unroll
      for (int dy = -kSsimRadius; dy <= kSsimRadius; ++dy) {
        float wy = kGauss1D[dy + kSsimRadius];
        int ry = cy + dy;
        w_sum += wy * s_hw[ry][threadIdx.x];
        ex += wy * s_hx[ry][threadIdx.x];
        ey += wy * s_hy[ry][threadIdx.x];
        ex2 += wy * s_hx2[ry][threadIdx.x];
        ey2 += wy * s_hy2[ry][threadIdx.x];
        exy += wy * s_hxy[ry][threadIdx.x];
      }

      if (w_sum <= 1e-6f) {
        d_mux_buf[c * hw + idx] = 0.0f;
        d_ex2_buf[c * hw + idx] = 0.0f;
        d_exy_buf[c * hw + idx] = 0.0f;
      } else {
        float inv_w = 1.0f / w_sum;
        float mux = ex * inv_w;
        float muy = ey * inv_w;
        float sx2 = ex2 * inv_w - mux * mux;
        float sy2 = ey2 * inv_w - muy * muy;
        float sxy = exy * inv_w - mux * muy;

        constexpr float kC1 = 0.01f * 0.01f;
        float c2_base = 0.03f * 0.03f;
        float c2 = c2_base * (1.0f + 2.0f * clampf(1.0f - blur_weight, 0.0f, 1.0f));

        float A = 2.0f * mux * muy + kC1;
        float B = 2.0f * sxy + c2;
        float C = mux * mux + muy * muy + kC1;
        float D = sx2 + sy2 + c2;

        float ssim = (A * B) / (C * D);
        float w_pix = ssim_weight * roi_weights[idx] / float(3 * hw);
        local_loss = w_pix * (1.0f - ssim);

        float inv_cd = 1.0f / (C * D);
        float d_ssim_dA = B * inv_cd;
        float d_ssim_dB = A * inv_cd;
        float d_ssim_dC = -(A * B) * inv_cd / C;
        float d_ssim_dD = -(A * B) * inv_cd / D;

        float d_loss_dmux_direct = -w_pix * (2.0f * muy * d_ssim_dA + 2.0f * mux * d_ssim_dC);
        float d_loss_dsx2 = -w_pix * d_ssim_dD;
        float d_loss_dsxy = -w_pix * 2.0f * d_ssim_dB;

        float d_ex = d_loss_dmux_direct - 2.0f * mux * d_loss_dsx2 - muy * d_loss_dsxy;
        d_mux_buf[c * hw + idx] = d_ex * inv_w;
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
    const float* __restrict__ d_mux_buf,
    const float* __restrict__ d_ex2_buf,
    const float* __restrict__ d_exy_buf,
    float* __restrict__ v_pred_rgb) {
  __shared__ uint32_t s_mask_bits[kSsimTile];
  __shared__ float s_dmux[kSsimTile][kSsimTile];
  __shared__ float s_dex2[kSsimTile][kSsimTile];
  __shared__ float s_dexy[kSsimTile][kSsimTile];

  __shared__ float s_hdm[kSsimTile][kSsimBlock];
  __shared__ float s_hde2[kSsimTile][kSsimBlock];
  __shared__ float s_hdey[kSsimTile][kSsimBlock];

  int c = blockIdx.z;
  int bx = blockIdx.x * kSsimBlock;
  int by = blockIdx.y * kSsimBlock;
  int tid = threadIdx.y * kSsimBlock + threadIdx.x;
  int hw = W * H;

  if (tid < kSsimTile) {
    s_mask_bits[tid] = 0u;
  }
  __syncthreads();

  for (int i = tid; i < kSsimTile * kSsimTile; i += 256) {
    int ly = i / kSsimTile;
    int lx = i % kSsimTile;
    int gx = bx + lx - kSsimRadius;
    int gy = by + ly - kSsimRadius;
    if (gx >= 0 && gx < W && gy >= 0 && gy < H && roi_weights[gy * W + gx] > 0.0f) {
      atomicOr(&s_mask_bits[ly], 1u << lx);
      int idx = gy * W + gx;
      s_dmux[ly][lx] = d_mux_buf[c * hw + idx];
      s_dex2[ly][lx] = d_ex2_buf[c * hw + idx];
      s_dexy[ly][lx] = d_exy_buf[c * hw + idx];
    } else {
      s_dmux[ly][lx] = 0.0f;
      s_dex2[ly][lx] = 0.0f;
      s_dexy[ly][lx] = 0.0f;
    }
  }
  __syncthreads();

  // Stage 1: Separable 1D horizontal gather over 26 rows x 16 block cols.
  for (int i = tid; i < kSsimTile * kSsimBlock; i += 256) {
    int ly = i / kSsimBlock;
    int tx = i % kSsimBlock;
    int cx = tx + kSsimRadius;
    uint32_t row_bits = s_mask_bits[ly];

    float dm_s = 0.0f, de2_s = 0.0f, dey_s = 0.0f;
#pragma unroll
    for (int dx = -kSsimRadius; dx <= kSsimRadius; ++dx) {
      if ((row_bits >> (cx + dx)) & 1u) {
        float w = kGauss1D[dx + kSsimRadius];
        dm_s += w * s_dmux[ly][cx + dx];
        de2_s += w * s_dex2[ly][cx + dx];
        dey_s += w * s_dexy[ly][cx + dx];
      }
    }
    s_hdm[ly][tx] = dm_s;
    s_hde2[ly][tx] = de2_s;
    s_hdey[ly][tx] = dey_s;
  }
  __syncthreads();

  int x = bx + threadIdx.x;
  int y = by + threadIdx.y;
  if (x >= W || y >= H) return;

  int cx = threadIdx.x + kSsimRadius;
  int cy = threadIdx.y + kSsimRadius;
  if (((s_mask_bits[cy] >> cx) & 1u) == 0u) return;

  // Stage 2: Separable 1D vertical gather (11 taps).
  float sum_dm = 0.0f, sum_de2 = 0.0f, sum_dey = 0.0f;
#pragma unroll
  for (int dy = -kSsimRadius; dy <= kSsimRadius; ++dy) {
    float wy = kGauss1D[dy + kSsimRadius];
    int ry = cy + dy;
    sum_dm += wy * s_hdm[ry][threadIdx.x];
    sum_de2 += wy * s_hde2[ry][threadIdx.x];
    sum_dey += wy * s_hdey[ry][threadIdx.x];
  }

  int idx = y * W + x;
  float px_val = pred_rgb[c * hw + idx];
  float gy_val = gt_rgb[c * hw + idx];
  v_pred_rgb[c * hw + idx] += sum_dm + 2.0f * px_val * sum_de2 + gy_val * sum_dey;
}

__global__ void color_variance_loss_kernel(
    int W, int H,
    float weight,
    const float* __restrict__ pred_rgb,
    const float* __restrict__ gt_rgb,
    const float* __restrict__ roi_weights,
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
  const float inv_norm = 1.0f / float(3 * hw);

  for (int i = tid; i < kTileIn * kTileIn; i += 256) {
    int iy = i / kTileIn;
    int ix = i % kTileIn;
    int gx = bx + ix - 2;
    int gy = by + iy - 2;
    if (gx >= 0 && gx < W && gy >= 0 && gy < H) {
      int idx = gy * W + gx;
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
    int py_l = i / kTileMid;
    int px_l = i % kTileMid;
    int px = bx + px_l - 1;
    int py = by + py_l - 1;

    float scale_v = 0.0f;
    float mp_v = 0.0f;
    float loss_v = 0.0f;
    if (px > 0 && px < W - 1 && py > 0 && py < H - 1) {
      int cy = py_l + 1;
      int cx = px_l + 1;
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
            float dp = s_pred[cy + oy][cx + ox] - mp;
            float dg = s_gt[cy + oy][cx + ox] - mg;
            vp += dp * dp;
            vg += dg * dg;
          }
        }
        vp /= 9.0f;
        vg /= 9.0f;
        float deficit = fmaxf(0.0f, vg - vp);
        if (deficit > 0.0f) {
          float w_eff = weight * s_roi[cy][cx] * inv_norm;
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

  int x = bx + threadIdx.x;
  int y = by + threadIdx.y;
  float local_loss = 0.0f;
  if (x < W && y < H) {
    int cy_l = threadIdx.y + 1;
    int cx_l = threadIdx.x + 1;
    local_loss = s_loss[cy_l][cx_l];
    float p_xy = s_pred[threadIdx.y + 2][threadIdx.x + 2];

    float acc_g = 0.0f;
#pragma unroll
    for (int py_l = cy_l - 1; py_l <= cy_l + 1; ++py_l) {
#pragma unroll
      for (int px_l = cx_l - 1; px_l <= cx_l + 1; ++px_l) {
        float sc = s_scale[py_l][px_l];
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
  const bool record_scalars = cfg.download_scalars || (cfg.async_scalar_dst != nullptr);
  if (record_scalars) {
    scalar_accum_.resize(5, stream);
    scalar_accum_.zero(stream);
  }
  float* scalar_ptr = record_scalars ? scalar_accum_.data() : nullptr;

  GSPLAT_CUDA_CHECK(cudaMemsetAsync(out.v_corrected_rgb, 0, 3 * hw * sizeof(float), stream));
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
      roi_weights_.data(), solid_hole_map_.data(), out.v_alpha, scalar_ptr);

  const float l1_weight = std::max(0.0f, 1.0f - cfg.lambda_dssim);
  l1_and_error_map_kernel<<<grid, block, 0, stream>>>(
      in.width, in.height,
      l1_weight, cfg.thin_structure_weight, cfg.solid_hole_boost,
      in.corrected_rgb, in.spatially_lit_rgb, in.gt_rgb,
      roi_weights_.data(), solid_hole_map_.data(),
      out.v_corrected_rgb, out.pixel_error_map, scalar_ptr);

  if (cfg.gradient_loss_weight > 0.0f) {
    sobel_grad_loss_kernel<<<grid, block, 0, stream>>>(
        in.width, in.height,
        cfg.gradient_loss_weight, cfg.thin_structure_weight,
        in.corrected_rgb, in.gt_rgb, roi_weights_.data(),
        out.v_corrected_rgb, scalar_ptr);
  }

  if (cfg.lambda_dssim > 0.0f) {
    ssim_scratch_.resize(9 * hw, stream);
    float* d_mux = ssim_scratch_.data();
    float* d_ex2 = d_mux + 3 * hw;
    float* d_exy = d_ex2 + 3 * hw;

    dim3 ssim_grid((in.width + kSsimBlock - 1) / kSsimBlock,
                   (in.height + kSsimBlock - 1) / kSsimBlock, 3);
    dim3 ssim_block(kSsimBlock, kSsimBlock);

    ssim_forward_pass_kernel<<<ssim_grid, ssim_block, 0, stream>>>(
        in.width, in.height,
        cfg.lambda_dssim, in.blur_weight,
        in.corrected_rgb, in.gt_rgb, roi_weights_.data(),
        d_mux, d_ex2, d_exy, scalar_ptr);

    ssim_backward_gather_kernel<<<ssim_grid, ssim_block, 0, stream>>>(
        in.width, in.height,
        in.corrected_rgb, in.gt_rgb, roi_weights_.data(),
        d_mux, d_ex2, d_exy, out.v_corrected_rgb);
  }

  if (cfg.color_variance_weight > 0.0f && in.iter >= cfg.color_variance_warmup) {
    dim3 cvar_grid((in.width + 15) / 16, (in.height + 15) / 16, 3);
    color_variance_loss_kernel<<<cvar_grid, block, 0, stream>>>(
        in.width, in.height,
        cfg.color_variance_weight,
        in.corrected_rgb, in.gt_rgb, roi_weights_.data(),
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
