/* Copyright (c) 2026 Geosun. All rights reserved. */

#include "engine/eval/eval_vgg_perceptual.hpp"

#include "base/cuda_check.hpp"
#include "base/gpu_buffer.hpp"
#include "base/sha256.hpp"
#include "model/types.hpp"

#include <cuda_fp16.h>
#include <mma.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <format>
#include <fstream>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace geosun::splat {
// Declared in base/platform.hpp (which pulls base/result.hpp requiring C++23);
// declare the subset of C++20-compatible helpers we need directly here.
std::string path_to_utf8(const std::filesystem::path& p);
std::filesystem::path utf8_to_path(std::string_view utf8);
std::filesystem::path executable_dir();
std::optional<std::string> env_value(const char* name);

namespace {

using namespace nvcuda;

constexpr char kMagic[8] = {'G', 'S', 'P', 'R', 'C', 'P', '0', '1'};
constexpr uint32_t kFormatVersion = 1u;

struct alignas(8) PerceptualBinHeader {
  char magic[8];
  uint32_t version;
  uint32_t flags;
  uint64_t payload_bytes;
  uint8_t sha256[32];
  uint8_t reserved[8];
};
static_assert(sizeof(PerceptualBinHeader) == 64);

struct ConvLayerSpec {
  int cin;
  int cout;
};

constexpr ConvLayerSpec kVggLayers[13] = {
    {3, 64},    {64, 64},                  // Stage 1 (idx 0, 1)
    {64, 128},  {128, 128},                // Stage 2 (idx 2, 3)
    {128, 256}, {256, 256}, {256, 256},    // Stage 3 (idx 4, 5, 6)
    {256, 512}, {512, 512}, {512, 512},    // Stage 4 (idx 7, 8, 9)
    {512, 512}, {512, 512}, {512, 512},    // Stage 5 (idx 10, 11, 12)
};

constexpr int kLpipsHeadSize = 64 + 128 + 256 + 512 + 512;  // 1472
constexpr int kDistsHeadSize = 3 + 64 + 128 + 256 + 512 + 512;  // 1475
constexpr int kLpipsStageOffset[5] = {0, 64, 192, 448, 960};
constexpr int kDistsStageOffset[6] = {0, 3, 67, 195, 451, 963};

__device__ __forceinline__ float clamp01(float x) {
  return fminf(fmaxf(x, 0.0f), 1.0f);
}

__device__ __forceinline__ bool is_perceptual_valid(
    const uint8_t* mask_band, bool use_mask, int idx) {
  if (!use_mask || !mask_band) return true;
  const uint8_t b = mask_band[idx];
  return (b == static_cast<uint8_t>(MaskBand::Transition) ||
          b == static_cast<uint8_t>(MaskBand::Solid));
}

// Prepares clamped [0, 1] RGB (with optional area/bilinear downsample if dst != src) and valid mask.
// For masked-out pixels (m <= 0.5), sets pred := gt to prevent invalid corners from polluting conv features.
__global__ void prepare_rgb_mask_kernel(
    int src_w, int src_h,
    int dst_w, int dst_h,
    const float* __restrict__ pred_src,
    const float* __restrict__ gt_src,
    const uint8_t* __restrict__ mask_band,
    bool use_mask,
    float* __restrict__ pred_dst,
    float* __restrict__ gt_dst,
    float* __restrict__ mask_dst,
    double* __restrict__ valid_sum_out) {
  __shared__ double s_sum[256];
  const int tid = threadIdx.y * blockDim.x + threadIdx.x;
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;

  double local_m = 0.0;
  if (x < dst_w && y < dst_h) {
    const int dst_hw = dst_w * dst_h;
    const int src_hw = src_w * src_h;
    const int dst_idx = y * dst_w + x;

    float pr[3] = {0.0f, 0.0f, 0.0f};
    float gt[3] = {0.0f, 0.0f, 0.0f};
    float mval = 1.0f;

    if (src_w == dst_w && src_h == dst_h) {
      const bool ok = is_perceptual_valid(mask_band, use_mask, dst_idx);
      mval = ok ? 1.0f : 0.0f;
      for (int c = 0; c < 3; ++c) {
        const float g = clamp01(gt_src[c * src_hw + dst_idx]);
        const float p = ok ? clamp01(pred_src[c * src_hw + dst_idx]) : g;
        gt[c] = g;
        pr[c] = p;
      }
    } else {
      // Bilinear sampling with continuous source coordinates
      const float fx = (float(x) + 0.5f) * (float(src_w) / float(dst_w)) - 0.5f;
      const float fy = (float(y) + 0.5f) * (float(src_h) / float(dst_h)) - 0.5f;
      const int x0 = max(0, min(src_w - 1, int(floorf(fx))));
      const int y0 = max(0, min(src_h - 1, int(floorf(fy))));
      const int x1 = min(src_w - 1, x0 + 1);
      const int y1 = min(src_h - 1, y0 + 1);
      const float wx = fminf(fmaxf(fx - float(x0), 0.0f), 1.0f);
      const float wy = fminf(fmaxf(fy - float(y0), 0.0f), 1.0f);
      const float w00 = (1.0f - wx) * (1.0f - wy);
      const float w10 = wx * (1.0f - wy);
      const float w01 = (1.0f - wx) * wy;
      const float w11 = wx * wy;
      const int i00 = y0 * src_w + x0;
      const int i10 = y0 * src_w + x1;
      const int i01 = y1 * src_w + x0;
      const int i11 = y1 * src_w + x1;

      const float m00 = is_perceptual_valid(mask_band, use_mask, i00) ? 1.0f : 0.0f;
      const float m10 = is_perceptual_valid(mask_band, use_mask, i10) ? 1.0f : 0.0f;
      const float m01 = is_perceptual_valid(mask_band, use_mask, i01) ? 1.0f : 0.0f;
      const float m11 = is_perceptual_valid(mask_band, use_mask, i11) ? 1.0f : 0.0f;
      mval = w00 * m00 + w10 * m10 + w01 * m01 + w11 * m11;

      for (int c = 0; c < 3; ++c) {
        const float g00 = clamp01(gt_src[c * src_hw + i00]);
        const float g10 = clamp01(gt_src[c * src_hw + i10]);
        const float g01 = clamp01(gt_src[c * src_hw + i01]);
        const float g11 = clamp01(gt_src[c * src_hw + i11]);
        const float g = w00 * g00 + w10 * g10 + w01 * g01 + w11 * g11;

        const float p00 = (m00 > 0.5f) ? clamp01(pred_src[c * src_hw + i00]) : g00;
        const float p10 = (m10 > 0.5f) ? clamp01(pred_src[c * src_hw + i10]) : g10;
        const float p01 = (m01 > 0.5f) ? clamp01(pred_src[c * src_hw + i01]) : g01;
        const float p11 = (m11 > 0.5f) ? clamp01(pred_src[c * src_hw + i11]) : g11;
        const float p = (mval > 0.5f) ? (w00 * p00 + w10 * p10 + w01 * p01 + w11 * p11) : g;
        gt[c] = g;
        pr[c] = p;
      }
    }

    for (int c = 0; c < 3; ++c) {
      pred_dst[c * dst_hw + dst_idx] = pr[c];
      gt_dst[c * dst_hw + dst_idx] = gt[c];
    }
    mask_dst[dst_idx] = mval;
    local_m = double(mval);
  }

  s_sum[tid] = local_m;
  __syncthreads();
  for (int stride = 128; stride > 0; stride >>= 1) {
    if (tid < stride) s_sum[tid] += s_sum[tid + stride];
    __syncthreads();
  }
  if (tid == 0 && s_sum[0] != 0.0) {
    atomicAdd(valid_sum_out, s_sum[0]);
  }
}

// Layer 0 (conv1_1): Cin=3 (CHW float [0,1], normalized on the fly) -> Cout=64 (NHWC FP16 + ReLU).
// Weight layout: [Cout=64, KH=3, KW=3, Cin=3] FP16.
__global__ void conv3x3_rgb_to_c64_kernel(
    int W, int H,
    const float* __restrict__ in_rgb_chw,
    const __half* __restrict__ weight,
    const float* __restrict__ bias,
    float m0, float m1, float m2,
    float inv_s0, float inv_s1, float inv_s2,
    __half* __restrict__ out_nhwc) {
  const int co = threadIdx.x;  // 0..63
  const int p = blockIdx.x * blockDim.y + threadIdx.y;
  const int hw = W * H;
  if (p >= hw) return;

  const int py = p / W;
  const int px = p % W;
  const float mean[3] = {m0, m1, m2};
  const float inv_std[3] = {inv_s0, inv_s1, inv_s2};

  float acc = bias[co];
  const __half* w_co = weight + co * 27;

#pragma unroll
  for (int ky = 0; ky < 3; ++ky) {
    const int iy = py + ky - 1;
    if (iy < 0 || iy >= H) continue;
#pragma unroll
    for (int kx = 0; kx < 3; ++kx) {
      const int ix = px + kx - 1;
      if (ix < 0 || ix >= W) continue;
      const int src_idx = iy * W + ix;
      const int w_off = (ky * 3 + kx) * 3;
#pragma unroll
      for (int c = 0; c < 3; ++c) {
        const float x = (in_rgb_chw[c * hw + src_idx] - mean[c]) * inv_std[c];
        acc += x * __half2float(w_co[w_off + c]);
      }
    }
  }
  out_nhwc[size_t(p) * 64u + size_t(co)] = __float2half_rn(fmaxf(acc, 0.0f));
}

// Layers 1..12: SM80+ WMMA FP16xFP16->FP32 implicit-GEMM 3x3 Conv2D (pad=1, stride=1) + Bias + ReLU.
// in_nhwc:  [H, W, Cin] FP16 (Cin multiple of 64)
// weight:   [9 * Cin, Cout] FP16 row-major (Cout multiple of 64)
// out_nhwc: [H, W, Cout] FP16
// Block: 128 threads (4 warps in 2x2 grid), tile BM=32 pixels x BN=64 output channels, BK=16.
__global__ void conv3x3_wmma_nhwc_kernel(
    int W, int H, int Cin, int Cout,
    const __half* __restrict__ in_nhwc,
    const __half* __restrict__ weight,
    const float* __restrict__ bias,
    __half* __restrict__ out_nhwc) {
  constexpr int kBM = 32;
  constexpr int kBN = 64;
  constexpr int kBK = 16;
  constexpr int kStrideA = 24;  // 16 + 8 half padding
  constexpr int kStrideB = 72;  // 64 + 8 half padding

  union SharedStorage {
    struct {
      __half A[kBM][kStrideA];
      __half B[kBK][kStrideB];
    } ab;
    float C[kBM][kBN];
  };
  __shared__ SharedStorage smem;

  const int tid = threadIdx.x;        // 0..127
  const int warp_id = tid >> 5;       // 0..3
  const int warp_m = warp_id >> 1;    // 0..1
  const int warp_n = warp_id & 1;     // 0..1

  const int bm_base = blockIdx.x * kBM;
  const int bn_base = blockIdx.y * kBN;
  const int hw = W * H;

  wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc0, acc1;
  wmma::fill_fragment(acc0, 0.0f);
  wmma::fill_fragment(acc1, 0.0f);

  // Precompute (px, py) for the 4 rows this thread loads into smem.ab.A (32*16 = 512 halfs, 128 threads -> 4 halfs/thread)
  const int a_row = tid >> 2;         // 0..31 (4 threads per row, each loads 4 halfs)
  const int a_col4 = (tid & 3) << 2;  // 0, 4, 8, 12
  const int p_load = bm_base + a_row;
  const bool p_valid = (p_load < hw);
  const int py = p_valid ? (p_load / W) : 0;
  const int px = p_valid ? (p_load - py * W) : 0;

  // B load mapping: 16*64 = 1024 halfs, 128 threads -> 8 halfs/thread (1 row = 8 threads of 8 halfs)
  const int b_row = tid >> 3;         // 0..15
  const int b_col8 = (tid & 7) << 3;  // 0, 8, ..., 56

  for (int tap = 0; tap < 9; ++tap) {
    const int ky = tap / 3;
    const int kx = tap - ky * 3;
    const int iy = py + ky - 1;
    const int ix = px + kx - 1;
    const bool in_bounds = p_valid && (iy >= 0 && iy < H && ix >= 0 && ix < W);
    const size_t in_pix_off = in_bounds ? (size_t(iy * W + ix) * size_t(Cin)) : 0u;
    const size_t w_tap_row_base = size_t(tap) * size_t(Cin);

    for (int ci = 0; ci < Cin; ci += kBK) {
      // Load A tile [32, 16]
      if (in_bounds) {
        const __half* src_a = in_nhwc + in_pix_off + size_t(ci + a_col4);
        *reinterpret_cast<uint2*>(&smem.ab.A[a_row][a_col4]) =
            *reinterpret_cast<const uint2*>(src_a);
      } else {
        *reinterpret_cast<uint2*>(&smem.ab.A[a_row][a_col4]) = make_uint2(0u, 0u);
      }

      // Load B tile [16, 64]
      const size_t k_row = w_tap_row_base + size_t(ci + b_row);
      const __half* src_b = weight + k_row * size_t(Cout) + size_t(bn_base + b_col8);
      *reinterpret_cast<uint4*>(&smem.ab.B[b_row][b_col8]) =
          *reinterpret_cast<const uint4*>(src_b);

      __syncthreads();

      wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> frag_a;
      wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> frag_b0, frag_b1;
      wmma::load_matrix_sync(frag_a, &smem.ab.A[warp_m * 16][0], kStrideA);
      wmma::load_matrix_sync(frag_b0, &smem.ab.B[0][warp_n * 32 + 0], kStrideB);
      wmma::load_matrix_sync(frag_b1, &smem.ab.B[0][warp_n * 32 + 16], kStrideB);
      wmma::mma_sync(acc0, frag_a, frag_b0, acc0);
      wmma::mma_sync(acc1, frag_a, frag_b1, acc1);

      __syncthreads();
    }
  }

  // Store FP32 accumulators into smem.C [32][64], add bias, ReLU, write FP16 NHWC
  wmma::store_matrix_sync(&smem.C[warp_m * 16][warp_n * 32 + 0], acc0, kBN, wmma::mem_row_major);
  wmma::store_matrix_sync(&smem.C[warp_m * 16][warp_n * 32 + 16], acc1, kBN, wmma::mem_row_major);
  __syncthreads();

  for (int i = tid; i < kBM * kBN; i += 128) {
    const int r = i >> 6;
    const int c = i & 63;
    const int p = bm_base + r;
    if (p < hw) {
      const float val = fmaxf(smem.C[r][c] + bias[bn_base + c], 0.0f);
      out_nhwc[size_t(p) * size_t(Cout) + size_t(bn_base + c)] = __float2half_rn(val);
    }
  }
}

// LPIPS pooling: MaxPool2d(kernel=2, stride=2, ceil_mode=false) -> out [H/2, W/2, C]
__global__ void maxpool2x2_nhwc_kernel(
    int W, int H, int C,
    const __half* __restrict__ in_nhwc,
    __half* __restrict__ out_nhwc) {
  const int ow = W / 2;
  const int oh = H / 2;
  const size_t total = size_t(ow) * size_t(oh) * size_t(C);
  const size_t idx = size_t(blockIdx.x) * size_t(blockDim.x) + size_t(threadIdx.x);
  if (idx >= total) return;

  const int c = int(idx % size_t(C));
  const size_t op = idx / size_t(C);
  const int ox = int(op % size_t(ow));
  const int oy = int(op / size_t(ow));
  const int iy = oy * 2;
  const int ix = ox * 2;

  const float v00 = __half2float(in_nhwc[(size_t(iy * W + ix) * size_t(C)) + size_t(c)]);
  const float v10 = __half2float(in_nhwc[(size_t(iy * W + ix + 1) * size_t(C)) + size_t(c)]);
  const float v01 = __half2float(in_nhwc[(size_t((iy + 1) * W + ix) * size_t(C)) + size_t(c)]);
  const float v11 = __half2float(in_nhwc[(size_t((iy + 1) * W + ix + 1) * size_t(C)) + size_t(c)]);
  out_nhwc[idx] = __float2half_rn(fmaxf(fmaxf(v00, v10), fmaxf(v01, v11)));
}

// DISTS official L2pooling (DISTS_pt.py): 3x3 binomial [0.25, 0.5, 0.25] outer product on x^2,
// zero-padding=1, stride=2, sqrt(val + 1e-12), out [(H+1)/2, (W+1)/2, C].
__global__ void l2pool3x3_dists_nhwc_kernel(
    int W, int H, int C,
    const __half* __restrict__ in_nhwc,
    __half* __restrict__ out_nhwc) {
  const int ow = (W + 1) / 2;
  const int oh = (H + 1) / 2;
  const size_t total = size_t(ow) * size_t(oh) * size_t(C);
  const size_t idx = size_t(blockIdx.x) * size_t(blockDim.x) + size_t(threadIdx.x);
  if (idx >= total) return;

  const int c = int(idx % size_t(C));
  const size_t op = idx / size_t(C);
  const int ox = int(op % size_t(ow));
  const int oy = int(op / size_t(ow));
  const int cy = oy * 2;
  const int cx = ox * 2;

  constexpr float kW1D[3] = {0.25f, 0.5f, 0.25f};
  float acc = 0.0f;
#pragma unroll
  for (int dy = -1; dy <= 1; ++dy) {
    const int iy = cy + dy;
    if (iy < 0 || iy >= H) continue;
    const float wy = kW1D[dy + 1];
#pragma unroll
    for (int dx = -1; dx <= 1; ++dx) {
      const int ix = cx + dx;
      if (ix < 0 || ix >= W) continue;
      const float x = __half2float(in_nhwc[(size_t(iy * W + ix) * size_t(C)) + size_t(c)]);
      acc += (wy * kW1D[dx + 1]) * (x * x);
    }
  }
  out_nhwc[idx] = __float2half_rn(sqrtf(fmaxf(acc, 0.0f) + 1e-12f));
}

// Mask downsampling for LPIPS (2x2 floor avg)
__global__ void mask_pool_floor2x2_kernel(
    int W, int H,
    const float* __restrict__ in_m,
    float* __restrict__ out_m) {
  const int ow = W / 2;
  const int oh = H / 2;
  const int ox = blockIdx.x * blockDim.x + threadIdx.x;
  const int oy = blockIdx.y * blockDim.y + threadIdx.y;
  if (ox >= ow || oy >= oh) return;
  const int iy = oy * 2;
  const int ix = ox * 2;
  out_m[oy * ow + ox] = 0.25f * (in_m[iy * W + ix] + in_m[iy * W + ix + 1] +
                                 in_m[(iy + 1) * W + ix] + in_m[(iy + 1) * W + ix + 1]);
}

// Mask downsampling for DISTS (3x3 binomial stride-2 normalized by in-bounds weights -> preserves 1.0 everywhere)
__global__ void mask_pool_dists3x3_kernel(
    int W, int H,
    const float* __restrict__ in_m,
    float* __restrict__ out_m) {
  const int ow = (W + 1) / 2;
  const int oh = (H + 1) / 2;
  const int ox = blockIdx.x * blockDim.x + threadIdx.x;
  const int oy = blockIdx.y * blockDim.y + threadIdx.y;
  if (ox >= ow || oy >= oh) return;
  const int cy = oy * 2;
  const int cx = ox * 2;
  constexpr float kW1D[3] = {0.25f, 0.5f, 0.25f};
  float num = 0.0f, den = 0.0f;
#pragma unroll
  for (int dy = -1; dy <= 1; ++dy) {
    const int iy = cy + dy;
    if (iy < 0 || iy >= H) continue;
    const float wy = kW1D[dy + 1];
#pragma unroll
    for (int dx = -1; dx <= 1; ++dx) {
      const int ix = cx + dx;
      if (ix < 0 || ix >= W) continue;
      const float w = wy * kW1D[dx + 1];
      num += w * in_m[iy * W + ix];
      den += w;
    }
  }
  out_m[oy * ow + ox] = (den > 0.0f) ? (num / den) : 0.0f;
}

// LPIPS stage reduction: channel L2 unit-norm per pixel -> weighted diff^2 -> masked spatial average
__global__ void lpips_stage_reduce_kernel(
    int hw, int C,
    const __half* __restrict__ pred_nhwc,
    const __half* __restrict__ gt_nhwc,
    const float* __restrict__ mask_hw,
    const float* __restrict__ lin_w,
    double* __restrict__ out_accum) {  // [0]=weighted_diff_sum, [1]=mask_sum
  __shared__ double s_diff[256];
  __shared__ double s_mask[256];
  const int tid = threadIdx.x;
  const int p = blockIdx.x * blockDim.x + tid;

  double l_diff = 0.0;
  double l_mask = 0.0;
  if (p < hw) {
    const float m = mask_hw[p];
    if (m > 0.0f) {
      const __half* pf = pred_nhwc + size_t(p) * size_t(C);
      const __half* gf = gt_nhwc + size_t(p) * size_t(C);
      float sp = 0.0f, sg = 0.0f;
      for (int c = 0; c < C; ++c) {
        const float pv = __half2float(pf[c]);
        const float gv = __half2float(gf[c]);
        sp += pv * pv;
        sg += gv * gv;
      }
      const float inv_np = 1.0f / (sqrtf(sp) + 1e-10f);
      const float inv_ng = 1.0f / (sqrtf(sg) + 1e-10f);
      float dp = 0.0f;
      for (int c = 0; c < C; ++c) {
        const float d = __half2float(pf[c]) * inv_np - __half2float(gf[c]) * inv_ng;
        dp += lin_w[c] * (d * d);
      }
      l_diff = double(m) * double(dp);
      l_mask = double(m);
    }
  }

  s_diff[tid] = l_diff;
  s_mask[tid] = l_mask;
  __syncthreads();
  for (int stride = 128; stride > 0; stride >>= 1) {
    if (tid < stride) {
      s_diff[tid] += s_diff[tid + stride];
      s_mask[tid] += s_mask[tid + stride];
    }
    __syncthreads();
  }
  if (tid == 0) {
    if (s_diff[0] != 0.0) atomicAdd(&out_accum[0], s_diff[0]);
    if (s_mask[0] != 0.0) atomicAdd(&out_accum[1], s_mask[0]);
  }
}

// DISTS stage reduction (1 block per channel, 256 threads striding across pixels).
// Supports Stage 0 (CHW float RGB, is_chw_fp32=true) and Stages 1..5 (NHWC FP16, is_chw_fp32=false).
__global__ void dists_stage_reduce_kernel(
    int hw, int C, bool is_chw_fp32,
    const void* __restrict__ pred_ptr,
    const void* __restrict__ gt_ptr,
    const float* __restrict__ mask_hw,
    const float* __restrict__ alpha_c,
    const float* __restrict__ beta_c,
    double* __restrict__ out_sim_sum) {
  __shared__ double s_red[6][256];
  const int c = blockIdx.x;
  const int tid = threadIdx.x;
  if (c >= C) return;

  double sw = 0.0, sx = 0.0, sy = 0.0, sx2 = 0.0, sy2 = 0.0, sxy = 0.0;
  if (is_chw_fp32) {
    const float* pf = static_cast<const float*>(pred_ptr) + size_t(c) * size_t(hw);
    const float* gf = static_cast<const float*>(gt_ptr) + size_t(c) * size_t(hw);
    for (int p = tid; p < hw; p += 256) {
      const double m = double(mask_hw[p]);
      if (m > 0.0) {
        const double x = double(gf[p]);
        const double y = double(pf[p]);
        sw += m;
        sx += m * x;
        sy += m * y;
        sx2 += m * x * x;
        sy2 += m * y * y;
        sxy += m * x * y;
      }
    }
  } else {
    const __half* pf = static_cast<const __half*>(pred_ptr);
    const __half* gf = static_cast<const __half*>(gt_ptr);
    for (int p = tid; p < hw; p += 256) {
      const double m = double(mask_hw[p]);
      if (m > 0.0) {
        const size_t off = size_t(p) * size_t(C) + size_t(c);
        const double x = double(__half2float(gf[off]));
        const double y = double(__half2float(pf[off]));
        sw += m;
        sx += m * x;
        sy += m * y;
        sx2 += m * x * x;
        sy2 += m * y * y;
        sxy += m * x * y;
      }
    }
  }

  s_red[0][tid] = sw;
  s_red[1][tid] = sx;
  s_red[2][tid] = sy;
  s_red[3][tid] = sx2;
  s_red[4][tid] = sy2;
  s_red[5][tid] = sxy;
  __syncthreads();

  for (int stride = 128; stride > 0; stride >>= 1) {
    if (tid < stride) {
#pragma unroll
      for (int k = 0; k < 6; ++k) s_red[k][tid] += s_red[k][tid + stride];
    }
    __syncthreads();
  }

  if (tid == 0 && s_red[0][0] > 0.0) {
    const double inv_w = 1.0 / s_red[0][0];
    const double mu_x = s_red[1][0] * inv_w;
    const double mu_y = s_red[2][0] * inv_w;
    const double var_x = fmax(s_red[3][0] * inv_w - mu_x * mu_x, 0.0);
    const double var_y = fmax(s_red[4][0] * inv_w - mu_y * mu_y, 0.0);
    const double cov_xy = s_red[5][0] * inv_w - mu_x * mu_y;

    constexpr double kC1 = 1e-6;
    constexpr double kC2 = 1e-6;
    const double s1 = (2.0 * mu_x * mu_y + kC1) / (mu_x * mu_x + mu_y * mu_y + kC1);
    const double s2 = (2.0 * cov_xy + kC2) / (var_x + var_y + kC2);
    const double contrib = double(alpha_c[c]) * s1 + double(beta_c[c]) * s2;
    atomicAdd(out_sim_sum, contrib);
  }
}

}  // namespace

struct VggPerceptualEvaluator::Impl {
  std::filesystem::path path;
  bool preflighted = false;
  uint32_t flags = 0;

  // GPU-resident weights (allocated lazily in ensure_loaded_gpu, freed in release_gpu)
  bool gpu_loaded = false;
  std::array<GpuBuffer<__half>, 13> conv_w;
  std::array<GpuBuffer<float>, 13> conv_b;
  float lpips_mean[3] = {0.485f, 0.456f, 0.406f};
  float lpips_std[3] = {0.229f, 0.224f, 0.225f};
  float dists_mean[3] = {0.485f, 0.456f, 0.406f};
  float dists_std[3] = {0.229f, 0.224f, 0.225f};
  GpuBuffer<float> lpips_lin;
  GpuBuffer<float> dists_alpha;
  GpuBuffer<float> dists_beta;
};

VggPerceptualEvaluator::VggPerceptualEvaluator() : impl_(std::make_unique<Impl>()) {}
VggPerceptualEvaluator::~VggPerceptualEvaluator() { release_gpu(); }

uint64_t VggPerceptualEvaluator::expected_payload_bytes() noexcept {
  uint64_t bytes = 0;
  for (const auto& l : kVggLayers) {
    bytes += uint64_t(l.cin) * uint64_t(l.cout) * 9ull * sizeof(uint16_t);
    bytes += uint64_t(l.cout) * sizeof(float);
  }
  // LPIPS head: mean[3], std[3], lin[1472]
  bytes += uint64_t(3 + 3 + kLpipsHeadSize) * sizeof(float);
  // DISTS head: mean[3], std[3], alpha[1475], beta[1475]
  bytes += uint64_t(3 + 3 + kDistsHeadSize + kDistsHeadSize) * sizeof(float);
  return bytes;
}

PerceptualWeightResolution resolve_perceptual_weights_path(
    const std::filesystem::path& cli_override,
    bool delivery_mode) {
  PerceptualWeightResolution res{};
  std::error_code ec;

  if (!cli_override.empty()) {
    res.path = cli_override;
    res.explicit_source = true;
    res.found = std::filesystem::is_regular_file(res.path, ec) && !ec;
    return res;
  }

  if (!delivery_mode) {
    if (auto env_p = env_value("GSPLAT_EVAL_WEIGHTS"); env_p.has_value() && !env_p->empty()) {
      res.path = utf8_to_path(*env_p);
      res.explicit_source = true;
      res.found = std::filesystem::is_regular_file(res.path, ec) && !ec;
      return res;
    }
  }

  const std::filesystem::path exe_dir = executable_dir();
  if (!exe_dir.empty()) {
    const std::filesystem::path candidates[] = {
        exe_dir / "assets" / "weights" / "perceptual_vgg16_fp16.bin",
        exe_dir / ".." / "resources" / "weights" / "perceptual_vgg16_fp16.bin",
        exe_dir / ".." / ".." / "resources" / "weights" / "perceptual_vgg16_fp16.bin",
    };
    for (const auto& c : candidates) {
      ec.clear();
      if (std::filesystem::is_regular_file(c, ec) && !ec) {
        res.path = std::filesystem::weakly_canonical(c, ec);
        if (ec) res.path = c;
        res.explicit_source = false;
        res.found = true;
        return res;
      }
    }
  }

  res.explicit_source = false;
  res.found = false;
  return res;
}

bool VggPerceptualEvaluator::preflight_file(
    const std::filesystem::path& weights_path, std::string& out_error) {
  out_error.clear();
  release_gpu();
  impl_->preflighted = false;
  impl_->path.clear();

  std::error_code ec;
  if (!std::filesystem::is_regular_file(weights_path, ec) || ec) {
    out_error = "Perceptual weights file not found: " + path_to_utf8(weights_path);
    return false;
  }
  const uint64_t file_size = std::filesystem::file_size(weights_path, ec);
  if (ec || file_size < sizeof(PerceptualBinHeader)) {
    out_error = "Perceptual weights file is truncated or unreadable: " + path_to_utf8(weights_path);
    return false;
  }

  std::ifstream in(weights_path, std::ios::binary);
  if (!in) {
    out_error = "Failed to open perceptual weights file: " + path_to_utf8(weights_path);
    return false;
  }

  PerceptualBinHeader hdr{};
  in.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
  if (!in || in.gcount() != sizeof(hdr)) {
    out_error = "Failed to read perceptual weights header: " + path_to_utf8(weights_path);
    return false;
  }
  if (std::memcmp(hdr.magic, kMagic, sizeof(kMagic)) != 0) {
    out_error = "Invalid perceptual weights magic (expected GSPRCP01): " + path_to_utf8(weights_path);
    return false;
  }
  if (hdr.version != kFormatVersion) {
    out_error = std::format("Unsupported perceptual weights version {} (expected {})",
                            hdr.version, kFormatVersion);
    return false;
  }
  const uint64_t expected_payload = expected_payload_bytes();
  if (hdr.payload_bytes != expected_payload ||
      file_size != sizeof(PerceptualBinHeader) + expected_payload) {
    out_error = std::format(
        "Perceptual weights size mismatch: file={} bytes, header_payload={}, expected_payload={}",
        file_size, hdr.payload_bytes, expected_payload);
    return false;
  }

  // Stream SHA-256 verification over entire payload
  Sha256Hasher hasher;
  std::vector<uint8_t> chunk(1u << 18);  // 256 KiB
  uint64_t remaining = expected_payload;
  while (remaining > 0) {
    const size_t to_read = static_cast<size_t>(std::min<uint64_t>(remaining, chunk.size()));
    in.read(reinterpret_cast<char*>(chunk.data()), static_cast<std::streamsize>(to_read));
    if (!in || static_cast<size_t>(in.gcount()) != to_read) {
      out_error = "Unexpected EOF while verifying perceptual weights SHA-256";
      return false;
    }
    hasher.update(chunk.data(), to_read);
    remaining -= to_read;
  }
  const Sha256Digest got = hasher.finalize();
  if (std::memcmp(got.bytes.data(), hdr.sha256, 32) != 0) {
    Sha256Digest exp{};
    std::memcpy(exp.bytes.data(), hdr.sha256, 32);
    out_error = std::format(
        "Perceptual weights SHA-256 mismatch (got {}, expected {})",
        sha256_hex(got), sha256_hex(exp));
    return false;
  }

  impl_->path = weights_path;
  impl_->flags = hdr.flags;
  impl_->preflighted = true;
  return true;
}

bool VggPerceptualEvaluator::is_preflighted() const noexcept { return impl_->preflighted; }
const std::filesystem::path& VggPerceptualEvaluator::weights_path() const noexcept { return impl_->path; }

bool VggPerceptualEvaluator::ensure_loaded_gpu_checked(cudaStream_t stream, std::string& out_error) {
  out_error.clear();
  if (!impl_->preflighted) {
    out_error = "Perceptual weights not preflighted";
    return false;
  }
  if (impl_->gpu_loaded) return true;

  std::ifstream in(impl_->path, std::ios::binary);
  if (!in) {
    out_error = "Failed to open preflighted perceptual weights: " + path_to_utf8(impl_->path);
    return false;
  }
  in.seekg(static_cast<std::streamoff>(sizeof(PerceptualBinHeader)), std::ios::beg);

  for (size_t i = 0; i < 13; ++i) {
    const size_t w_elems = size_t(kVggLayers[i].cin) * size_t(kVggLayers[i].cout) * 9u;
    const size_t b_elems = size_t(kVggLayers[i].cout);
    std::vector<__half> h_w(w_elems);
    std::vector<float> h_b(b_elems);
    in.read(reinterpret_cast<char*>(h_w.data()), static_cast<std::streamsize>(w_elems * sizeof(__half)));
    in.read(reinterpret_cast<char*>(h_b.data()), static_cast<std::streamsize>(b_elems * sizeof(float)));
    if (!in) {
      release_gpu();
      out_error = std::format("Failed reading VGG-16 conv layer {} weights", i);
      return false;
    }
    impl_->conv_w[i].upload(h_w, stream);
    impl_->conv_b[i].upload(h_b, stream);
  }

  std::vector<float> h_lpips_lin(kLpipsHeadSize);
  std::vector<float> h_dists_alpha(kDistsHeadSize);
  std::vector<float> h_dists_beta(kDistsHeadSize);
  in.read(reinterpret_cast<char*>(impl_->lpips_mean), sizeof(impl_->lpips_mean));
  in.read(reinterpret_cast<char*>(impl_->lpips_std), sizeof(impl_->lpips_std));
  in.read(reinterpret_cast<char*>(h_lpips_lin.data()), static_cast<std::streamsize>(h_lpips_lin.size() * sizeof(float)));
  in.read(reinterpret_cast<char*>(impl_->dists_mean), sizeof(impl_->dists_mean));
  in.read(reinterpret_cast<char*>(impl_->dists_std), sizeof(impl_->dists_std));
  in.read(reinterpret_cast<char*>(h_dists_alpha.data()), static_cast<std::streamsize>(h_dists_alpha.size() * sizeof(float)));
  in.read(reinterpret_cast<char*>(h_dists_beta.data()), static_cast<std::streamsize>(h_dists_beta.size() * sizeof(float)));
  if (!in) {
    release_gpu();
    out_error = "Failed reading LPIPS/DISTS head weights";
    return false;
  }

  impl_->lpips_lin.upload(h_lpips_lin, stream);
  impl_->dists_alpha.upload(h_dists_alpha, stream);
  impl_->dists_beta.upload(h_dists_beta, stream);
  GSPLAT_CUDA_CHECK(cudaStreamSynchronize(stream));
  impl_->gpu_loaded = true;
  return true;
}

void VggPerceptualEvaluator::release_gpu() noexcept {
  if (!impl_) return;
  for (auto& w : impl_->conv_w) w.free();
  for (auto& b : impl_->conv_b) b.free();
  impl_->lpips_lin.free();
  impl_->dists_alpha.free();
  impl_->dists_beta.free();
  impl_->gpu_loaded = false;
}

size_t VggPerceptualEvaluator::gpu_weight_bytes() const noexcept {
  if (!impl_) return 0u;
  size_t bytes = 0u;
  for (const auto& w : impl_->conv_w) bytes += w.capacity() * sizeof(__half);
  for (const auto& b : impl_->conv_b) bytes += b.capacity() * sizeof(float);
  bytes += impl_->lpips_lin.capacity() * sizeof(float);
  bytes += impl_->dists_alpha.capacity() * sizeof(float);
  bytes += impl_->dists_beta.capacity() * sizeof(float);
  return bytes;
}

bool VggPerceptualEvaluator::evaluate_checked(
    int width,
    int height,
    const float* pred_rgb_chw,
    const float* gt_rgb_chw,
    const uint8_t* mask_band,
    bool use_mask,
    int max_side,
    PhaseArena& arena,
    PerceptualMetrics& out,
    std::string& out_error,
    cudaStream_t stream) {
  out = PerceptualMetrics{};
  out_error.clear();
  // VGG-16 LPIPS performs 4x floor-2x2 MaxPool stages, requiring >= 16 px on both axes.
  if (width < 16 || height < 16 || !pred_rgb_chw || !gt_rgb_chw) return true;
  if (!ensure_loaded_gpu_checked(stream, out_error)) {
    return false;
  }

  int ew = width;
  int eh = height;
  if (max_side > 0 && std::max(width, height) > max_side) {
    const double scale = double(max_side) / double(std::max(width, height));
    ew = std::max(32, (static_cast<int>(std::floor(double(width) * scale)) / 2) * 2);
    eh = std::max(32, (static_cast<int>(std::floor(double(height) * scale)) / 2) * 2);
  }
  if (ew < 16 || eh < 16) return true;
  const size_t ehw = size_t(ew) * size_t(eh);

  arena.reset();
  auto alloc_f = [&](size_t n) -> float* {
    return static_cast<float*>(arena.allocate(n * sizeof(float), 256));
  };
  auto alloc_h = [&](size_t n) -> __half* {
    return static_cast<__half*>(arena.allocate(n * sizeof(__half), 256));
  };
  auto alloc_d = [&](size_t n) -> double* {
    return static_cast<double*>(arena.allocate(n * sizeof(double), 256));
  };

  // Preprocessed [0,1] RGB & mask
  float* pred_01 = alloc_f(3u * ehw);
  float* gt_01 = alloc_f(3u * ehw);
  float* mask_0 = alloc_f(ehw);
  double* d_valid_sum = alloc_d(1);
  GSPLAT_CUDA_CHECK(cudaMemsetAsync(d_valid_sum, 0, sizeof(double), stream));

  {
    const dim3 block(16, 16);
    const dim3 grid((ew + 15) / 16, (eh + 15) / 16);
    prepare_rgb_mask_kernel<<<grid, block, 0, stream>>>(
        width, height, ew, eh, pred_rgb_chw, gt_rgb_chw, mask_band, use_mask,
        pred_01, gt_01, mask_0, d_valid_sum);
    GSPLAT_CUDA_CHECK(cudaGetLastError());
  }

  double h_valid_sum = 0.0;
  GSPLAT_CUDA_CHECK(cudaMemcpyAsync(&h_valid_sum, d_valid_sum, sizeof(double), cudaMemcpyDeviceToHost, stream));
  GSPLAT_CUDA_CHECK(cudaStreamSynchronize(stream));
  if (h_valid_sum <= 1e-6) {
    // All-masked frame -> no perceptual metrics
    return true;
  }

  // Compute worst-case feature buffer capacity across all 5 stages and pooled outputs (safe on odd/tiny dims)
  size_t scratch_elems = ehw * 64u;
  size_t pooled_elems = size_t(std::max(1, (ew + 1) / 2)) * size_t(std::max(1, (eh + 1) / 2)) * 64u;
  {
    int lw = ew, lh = eh, dw = ew, dh = eh;
    constexpr int kC[5] = {64, 128, 256, 512, 512};
    for (int s = 1; s < 5; ++s) {
      lw = std::max(1, lw / 2);
      lh = std::max(1, lh / 2);
      dw = std::max(1, (dw + 1) / 2);
      dh = std::max(1, (dh + 1) / 2);
      pooled_elems = std::max(pooled_elems, size_t(lw) * size_t(lh) * size_t(kC[s - 1]));
      pooled_elems = std::max(pooled_elems, size_t(dw) * size_t(dh) * size_t(kC[s - 1]));
      scratch_elems = std::max(scratch_elems, size_t(lw) * size_t(lh) * size_t(kC[s]));
      scratch_elems = std::max(scratch_elems, size_t(dw) * size_t(dh) * size_t(kC[s]));
    }
  }

  // 3 reusable full-capacity scratch buffers + saved Stage-1/pooled buffers
  __half* buf0 = alloc_h(scratch_elems);
  __half* buf1 = alloc_h(scratch_elems);
  __half* buf2 = alloc_h(scratch_elems);

  const int lp1_w = std::max(1, ew / 2), lp1_h = std::max(1, eh / 2);
  const int dp1_w = std::max(1, (ew + 1) / 2), dp1_h = std::max(1, (eh + 1) / 2);
  __half* lp1_pred = alloc_h(pooled_elems);
  __half* lp1_gt = alloc_h(pooled_elems);
  __half* dp1_pred = alloc_h(pooled_elems);
  __half* dp1_gt = alloc_h(pooled_elems);

  // Mask buffers for pooling (ping-pong)
  float* mask_a = alloc_f(size_t(dp1_w) * size_t(dp1_h));
  float* mask_b = alloc_f(size_t(dp1_w) * size_t(dp1_h));

  // Scalar accumulators: 5 LPIPS stages (2 doubles each = 10) + 1 DISTS similarity sum
  double* d_lpips_acc = alloc_d(10);
  double* d_dists_sim = alloc_d(1);
  GSPLAT_CUDA_CHECK(cudaMemsetAsync(d_lpips_acc, 0, 10 * sizeof(double), stream));
  GSPLAT_CUDA_CHECK(cudaMemsetAsync(d_dists_sim, 0, sizeof(double), stream));

  auto run_conv = [&](int layer_idx, int w, int h, const __half* in_h, __half* out_h) {
    const int cin = kVggLayers[layer_idx].cin;
    const int cout = kVggLayers[layer_idx].cout;
    const dim3 grid((w * h + 31) / 32, (cout + 63) / 64);
    conv3x3_wmma_nhwc_kernel<<<grid, 128, 0, stream>>>(
        w, h, cin, cout, in_h, impl_->conv_w[size_t(layer_idx)].data(),
        impl_->conv_b[size_t(layer_idx)].data(), out_h);
    GSPLAT_CUDA_CHECK(cudaGetLastError());
  };

  auto run_conv0 = [&](int w, int h, const float* rgb_chw, const float mean[3], const float stdv[3], __half* out_h) {
    const dim3 block(64, 4);
    const dim3 grid((w * h + 3) / 4);
    conv3x3_rgb_to_c64_kernel<<<grid, block, 0, stream>>>(
        w, h, rgb_chw, impl_->conv_w[0].data(), impl_->conv_b[0].data(),
        mean[0], mean[1], mean[2], 1.0f / stdv[0], 1.0f / stdv[1], 1.0f / stdv[2], out_h);
    GSPLAT_CUDA_CHECK(cudaGetLastError());
  };

  auto accum_lpips = [&](int stage_idx, int w, int h, int C, const __half* p_h, const __half* g_h, const float* m_hw) {
    const int hw = w * h;
    const int grid = (hw + 255) / 256;
    lpips_stage_reduce_kernel<<<grid, 256, 0, stream>>>(
        hw, C, p_h, g_h, m_hw, impl_->lpips_lin.data() + kLpipsStageOffset[stage_idx],
        d_lpips_acc + stage_idx * 2);
    GSPLAT_CUDA_CHECK(cudaGetLastError());
  };

  auto accum_dists = [&](int stage_idx, int w, int h, int C, bool is_chw_fp32,
                         const void* p_ptr, const void* g_ptr, const float* m_hw) {
    dists_stage_reduce_kernel<<<C, 256, 0, stream>>>(
        w * h, C, is_chw_fp32, p_ptr, g_ptr, m_hw,
        impl_->dists_alpha.data() + kDistsStageOffset[stage_idx],
        impl_->dists_beta.data() + kDistsStageOffset[stage_idx],
        d_dists_sim);
    GSPLAT_CUDA_CHECK(cudaGetLastError());
  };

  // --- DISTS Stage 0 (raw [0, 1] RGB) ---
  accum_dists(0, ew, eh, 3, true, pred_01, gt_01, mask_0);

  // --- Stage 1: conv1_1 -> conv1_2 (shared when flags & 1u, which is true for torchvision/LPIPS/DISTS) ---
  const bool share_stage1 = (impl_->flags & 1u) != 0u;
  // pred Stage 1: pred_01 -> buf0 -> buf1 (pred relu1_2)
  run_conv0(ew, eh, pred_01, impl_->lpips_mean, impl_->lpips_std, buf0);
  run_conv(1, ew, eh, buf0, buf1);
  // gt Stage 1: gt_01 -> buf0 -> buf2 (gt relu1_2)
  run_conv0(ew, eh, gt_01, impl_->lpips_mean, impl_->lpips_std, buf0);
  run_conv(1, ew, eh, buf0, buf2);

  accum_lpips(0, ew, eh, 64, buf1, buf2, mask_0);
  if (share_stage1) {
    accum_dists(1, ew, eh, 64, false, buf1, buf2, mask_0);
  }

  // Pool Stage 1 for LPIPS (MaxPool2x2)
  {
    const size_t tot = size_t(lp1_w) * size_t(lp1_h) * 64u;
    const int grid = static_cast<int>((tot + 255u) / 256u);
    maxpool2x2_nhwc_kernel<<<grid, 256, 0, stream>>>(ew, eh, 64, buf1, lp1_pred);
    maxpool2x2_nhwc_kernel<<<grid, 256, 0, stream>>>(ew, eh, 64, buf2, lp1_gt);
    GSPLAT_CUDA_CHECK(cudaGetLastError());
  }

  // Pool Stage 1 for DISTS (L2Pool3x3); re-run Stage 1 with DISTS norm only if flags bit 0 == 0
  if (!share_stage1) {
    run_conv0(ew, eh, pred_01, impl_->dists_mean, impl_->dists_std, buf0);
    run_conv(1, ew, eh, buf0, buf1);
    run_conv0(ew, eh, gt_01, impl_->dists_mean, impl_->dists_std, buf0);
    run_conv(1, ew, eh, buf0, buf2);
    accum_dists(1, ew, eh, 64, false, buf1, buf2, mask_0);
  }
  {
    const size_t tot = size_t(dp1_w) * size_t(dp1_h) * 64u;
    const int grid = static_cast<int>((tot + 255u) / 256u);
    l2pool3x3_dists_nhwc_kernel<<<grid, 256, 0, stream>>>(ew, eh, 64, buf1, dp1_pred);
    l2pool3x3_dists_nhwc_kernel<<<grid, 256, 0, stream>>>(ew, eh, 64, buf2, dp1_gt);
    GSPLAT_CUDA_CHECK(cudaGetLastError());
  }

  // --- Branch A: LPIPS Stages 2..5 (MaxPool2x2) ---
  {
    constexpr int kStageFirstLayer[4] = {2, 4, 7, 10};
    constexpr int kStageNumLayers[4] = {2, 3, 3, 3};
    constexpr int kStageC[4] = {128, 256, 512, 512};

    // Pool mask_0 -> mask_a for Stage 2
    {
      const dim3 blk(16, 16);
      const dim3 grd((lp1_w + 15) / 16, (lp1_h + 15) / 16);
      mask_pool_floor2x2_kernel<<<grd, blk, 0, stream>>>(ew, eh, mask_0, mask_a);
    }

    int cw = lp1_w, ch = lp1_h;
    __half* cur_pred = lp1_pred;
    __half* cur_gt = lp1_gt;
    float* cur_mask = mask_a;
    float* nxt_mask = mask_b;

    for (int s = 0; s < 4; ++s) {
      const int l0 = kStageFirstLayer[s];
      const int nl = kStageNumLayers[s];
      const int C = kStageC[s];

      // Run pred and gt through stage layers using only full-capacity buf0/buf1/buf2
      __half* stage_pred_out = buf1;
      __half* stage_gt_out = buf2;
      if (nl == 2) {
        run_conv(l0, cw, ch, cur_pred, buf0);
        run_conv(l0 + 1, cw, ch, buf0, buf1);
        run_conv(l0, cw, ch, cur_gt, buf0);
        run_conv(l0 + 1, cw, ch, buf0, buf2);
      } else {
        // pred: cur_pred -> buf0 -> buf2 -> buf1
        run_conv(l0, cw, ch, cur_pred, buf0);
        run_conv(l0 + 1, cw, ch, buf0, buf2);
        run_conv(l0 + 2, cw, ch, buf2, buf1);
        // gt: cur_gt -> buf0 -> buf2 -> buf0 (buf1 keeps pred intact)
        run_conv(l0, cw, ch, cur_gt, buf0);
        run_conv(l0 + 1, cw, ch, buf0, buf2);
        run_conv(l0 + 2, cw, ch, buf2, buf0);
        stage_gt_out = buf0;
      }

      accum_lpips(s + 1, cw, ch, C, stage_pred_out, stage_gt_out, cur_mask);

      if (s < 3 && cw >= 2 && ch >= 2) {
        const int nw = cw / 2, nh = ch / 2;
        const size_t tot = size_t(nw) * size_t(nh) * size_t(C);
        const int grid = static_cast<int>((tot + 255u) / 256u);
        maxpool2x2_nhwc_kernel<<<grid, 256, 0, stream>>>(cw, ch, C, stage_pred_out, lp1_pred);
        maxpool2x2_nhwc_kernel<<<grid, 256, 0, stream>>>(cw, ch, C, stage_gt_out, lp1_gt);
        const dim3 blk(16, 16);
        const dim3 grd((nw + 15) / 16, (nh + 15) / 16);
        mask_pool_floor2x2_kernel<<<grd, blk, 0, stream>>>(cw, ch, cur_mask, nxt_mask);
        GSPLAT_CUDA_CHECK(cudaGetLastError());

        cw = nw;
        ch = nh;
        cur_pred = lp1_pred;
        cur_gt = lp1_gt;
        std::swap(cur_mask, nxt_mask);
      }
    }
  }

  // --- Branch B: DISTS Stages 2..5 (L2Pool3x3) ---
  {
    constexpr int kStageFirstLayer[4] = {2, 4, 7, 10};
    constexpr int kStageNumLayers[4] = {2, 3, 3, 3};
    constexpr int kStageC[4] = {128, 256, 512, 512};

    {
      const dim3 blk(16, 16);
      const dim3 grd((dp1_w + 15) / 16, (dp1_h + 15) / 16);
      mask_pool_dists3x3_kernel<<<grd, blk, 0, stream>>>(ew, eh, mask_0, mask_a);
    }

    int cw = dp1_w, ch = dp1_h;
    __half* cur_pred = dp1_pred;
    __half* cur_gt = dp1_gt;
    float* cur_mask = mask_a;
    float* nxt_mask = mask_b;

    for (int s = 0; s < 4; ++s) {
      const int l0 = kStageFirstLayer[s];
      const int nl = kStageNumLayers[s];
      const int C = kStageC[s];

      __half* stage_pred_out = buf1;
      __half* stage_gt_out = buf2;
      if (nl == 2) {
        run_conv(l0, cw, ch, cur_pred, buf0);
        run_conv(l0 + 1, cw, ch, buf0, buf1);
        run_conv(l0, cw, ch, cur_gt, buf0);
        run_conv(l0 + 1, cw, ch, buf0, buf2);
      } else {
        run_conv(l0, cw, ch, cur_pred, buf0);
        run_conv(l0 + 1, cw, ch, buf0, buf2);
        run_conv(l0 + 2, cw, ch, buf2, buf1);
        run_conv(l0, cw, ch, cur_gt, buf0);
        run_conv(l0 + 1, cw, ch, buf0, buf2);
        run_conv(l0 + 2, cw, ch, buf2, buf0);
        stage_gt_out = buf0;
      }

      accum_dists(s + 2, cw, ch, C, false, stage_pred_out, stage_gt_out, cur_mask);

      if (s < 3) {
        const int nw = std::max(1, (cw + 1) / 2);
        const int nh = std::max(1, (ch + 1) / 2);
        const size_t tot = size_t(nw) * size_t(nh) * size_t(C);
        const int grid = static_cast<int>((tot + 255u) / 256u);
        l2pool3x3_dists_nhwc_kernel<<<grid, 256, 0, stream>>>(cw, ch, C, stage_pred_out, dp1_pred);
        l2pool3x3_dists_nhwc_kernel<<<grid, 256, 0, stream>>>(cw, ch, C, stage_gt_out, dp1_gt);
        const dim3 blk(16, 16);
        const dim3 grd((nw + 15) / 16, (nh + 15) / 16);
        mask_pool_dists3x3_kernel<<<grd, blk, 0, stream>>>(cw, ch, cur_mask, nxt_mask);
        GSPLAT_CUDA_CHECK(cudaGetLastError());

        cw = nw;
        ch = nh;
        cur_pred = dp1_pred;
        cur_gt = dp1_gt;
        std::swap(cur_mask, nxt_mask);
      }
    }
  }

  double h_lpips_acc[10] = {};
  double h_dists_sim = 0.0;
  GSPLAT_CUDA_CHECK(cudaMemcpyAsync(h_lpips_acc, d_lpips_acc, sizeof(h_lpips_acc), cudaMemcpyDeviceToHost, stream));
  GSPLAT_CUDA_CHECK(cudaMemcpyAsync(&h_dists_sim, d_dists_sim, sizeof(double), cudaMemcpyDeviceToHost, stream));
  GSPLAT_CUDA_CHECK(cudaStreamSynchronize(stream));

  double lpips_total = 0.0;
  for (int s = 0; s < 5; ++s) {
    if (h_lpips_acc[s * 2 + 1] > 1e-6) {
      lpips_total += h_lpips_acc[s * 2 + 0] / h_lpips_acc[s * 2 + 1];
    }
  }

  out.has_perceptual = true;
  out.lpips = static_cast<float>(lpips_total);
  out.dists = static_cast<float>(1.0 - h_dists_sim);
  return true;
}

}  // namespace geosun::splat
