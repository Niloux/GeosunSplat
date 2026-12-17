/* Copyright (c) 2026 Geosun. All rights reserved. */

#include "engine/eval/eval_flip.hpp"

#include "base/cuda_check.hpp"
#include "model/types.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace geosun::splat {
namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr int kHistBins = 1024;
constexpr int kMaxRadius = 48;

// D65 reference illuminant (NVlabs/flip FLIP.h)
constexpr float kRefX = 0.950428545f;
constexpr float kRefY = 1.000000000f;
constexpr float kRefZ = 1.088900371f;
constexpr float kInvRefX = 1.0f / kRefX;
constexpr float kInvRefY = 1.0f / kRefY;
constexpr float kInvRefZ = 1.0f / kRefZ;

// FLIP psychophysical constants (Andersson et al. HPG 2020)
constexpr float kQc = 0.7f;
constexpr float kPc = 0.4f;
constexpr float kPt = 0.95f;
constexpr float kQf = 0.5f;
constexpr float kFeatureW = 0.082f;

// 17-stop Magma colormap anchor table (exact matplotlib / NVlabs FLIP Magma curve)
__device__ constexpr float kMagmaAnchors[17][3] = {
    {0.001462f, 0.000466f, 0.013866f},
    {0.049999f, 0.032272f, 0.163625f},
    {0.145735f, 0.066086f, 0.349017f},
    {0.264729f, 0.062699f, 0.464821f},
    {0.380929f, 0.092065f, 0.501571f},
    {0.494877f, 0.135675f, 0.507904f},
    {0.610667f, 0.180151f, 0.498115f},
    {0.727939f, 0.221644f, 0.470829f},
    {0.838443f, 0.273809f, 0.422096f},
    {0.927521f, 0.351513f, 0.371238f},
    {0.976511f, 0.453953f, 0.353277f},
    {0.994222f, 0.567517f, 0.388735f},
    {0.996341f, 0.680523f, 0.458611f},
    {0.995131f, 0.790505f, 0.553541f},
    {0.992202f, 0.896524f, 0.659472f},
    {0.987053f, 0.991438f, 0.749504f},
    {0.987053f, 0.991438f, 0.749504f},
};

__host__ __device__ __forceinline__ float clamp01(float x) {
  return (x < 0.0f) ? 0.0f : ((x > 1.0f) ? 1.0f : x);
}

__host__ __device__ __forceinline__ float srgb_to_linear(float c) {
  c = clamp01(c);
  return (c <= 0.04045f) ? (c / 12.92f) : powf((c + 0.055f) / 1.055f, 2.4f);
}

__host__ __device__ __forceinline__ void linear_rgb_to_xyz(
    float r, float g, float b, float& x, float& y, float& z) {
  x = 0.412424f * r + 0.357579f * g + 0.180464f * b;
  y = 0.212656f * r + 0.715158f * g + 0.072186f * b;
  z = 0.019332f * r + 0.119193f * g + 0.950444f * b;
}

__host__ __device__ __forceinline__ void xyz_to_linear_rgb(
    float x, float y, float z, float& r, float& g, float& b) {
  r = 3.24071f * x - 1.53726f * y - 0.498571f * z;
  g = -0.969258f * x + 1.87599f * y + 0.0415557f * z;
  b = 0.0556352f * x - 0.203996f * y + 1.05707f * z;
}

__host__ __device__ __forceinline__ void xyz_to_ycxcz(
    float x, float y, float z, float& Y, float& Cx, float& Cz) {
  const float xn = x * kInvRefX;
  const float yn = y * kInvRefY;
  const float zn = z * kInvRefZ;
  Y = 116.0f * yn - 16.0f;
  Cx = 500.0f * (xn - yn);
  Cz = 200.0f * (yn - zn);
}

__host__ __device__ __forceinline__ void ycxcz_to_xyz(
    float Y, float Cx, float Cz, float& x, float& y, float& z) {
  const float yn = (Y + 16.0f) / 116.0f;
  const float xn = yn + Cx / 500.0f;
  const float zn = yn - Cz / 200.0f;
  x = xn * kRefX;
  y = yn * kRefY;
  z = zn * kRefZ;
}

__host__ __device__ __forceinline__ float lab_f(float t) {
  return (t > 0.008856f) ? cbrtf(t) : (7.787f * t + 16.0f / 116.0f);
}

__host__ __device__ __forceinline__ void linear_rgb_to_hunt_lab(
    float r, float g, float b, float& L, float& a, float& bb) {
  float x, y, z;
  linear_rgb_to_xyz(clamp01(r), clamp01(g), clamp01(b), x, y, z);
  const float fx = lab_f(x * kInvRefX);
  const float fy = lab_f(y * kInvRefY);
  const float fz = lab_f(z * kInvRefZ);
  L = 116.0f * fy - 16.0f;
  const float a0 = 500.0f * (fx - fy);
  const float b0 = 200.0f * (fy - fz);
  a = 0.01f * L * a0;
  bb = 0.01f * L * b0;
}

__host__ __device__ __forceinline__ float hyab_distance(
    float L1, float a1, float b1, float L2, float a2, float b2) {
  const float dl = fabsf(L1 - L2);
  const float da = a1 - a2;
  const float db = b1 - b2;
  return dl + sqrtf(da * da + db * db);
}

__device__ __forceinline__ bool is_flip_valid(const uint8_t* mask_band, bool use_mask, int idx) {
  if (!use_mask || !mask_band) return true;
  const uint8_t b = mask_band[idx];
  return (b == static_cast<uint8_t>(MaskBand::Transition) ||
          b == static_cast<uint8_t>(MaskBand::Solid));
}

__device__ __forceinline__ uchar4 sample_magma(float v) {
  const float t = clamp01(v) * 15.0f;
  const int i0 = min(15, max(0, int(floorf(t))));
  const float frac = t - float(i0);
  const float r = kMagmaAnchors[i0][0] + frac * (kMagmaAnchors[i0 + 1][0] - kMagmaAnchors[i0][0]);
  const float g = kMagmaAnchors[i0][1] + frac * (kMagmaAnchors[i0 + 1][1] - kMagmaAnchors[i0][1]);
  const float b = kMagmaAnchors[i0][2] + frac * (kMagmaAnchors[i0 + 1][2] - kMagmaAnchors[i0][2]);
  return make_uchar4(
      static_cast<uint8_t>(clamp01(r) * 255.0f + 0.5f),
      static_cast<uint8_t>(clamp01(g) * 255.0f + 0.5f),
      static_cast<uint8_t>(clamp01(b) * 255.0f + 0.5f),
      255u);
}

// Step 1: Convert ref (gt) and test (pred) from sRGB [3, H, W] -> YCxCz planes [H, W] each.
// For masked-out pixels, test := ref to eliminate boundary ringing & invalid region differences.
__global__ void flip_srgb_to_ycxcz_kernel(
    int W, int H,
    const float* __restrict__ pred_rgb,
    const float* __restrict__ gt_rgb,
    const uint8_t* __restrict__ mask_band,
    bool use_mask,
    float* __restrict__ ref_Y, float* __restrict__ ref_Cx, float* __restrict__ ref_Cz,
    float* __restrict__ test_Y, float* __restrict__ test_Cx, float* __restrict__ test_Cz) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= W || y >= H) return;
  const int idx = y * W + x;
  const int hw = W * H;

  const float rr = srgb_to_linear(gt_rgb[0 * hw + idx]);
  const float rg = srgb_to_linear(gt_rgb[1 * hw + idx]);
  const float rb = srgb_to_linear(gt_rgb[2 * hw + idx]);

  float rx, ry, rz, rY, rCx, rCz;
  linear_rgb_to_xyz(rr, rg, rb, rx, ry, rz);
  xyz_to_ycxcz(rx, ry, rz, rY, rCx, rCz);
  ref_Y[idx] = rY;
  ref_Cx[idx] = rCx;
  ref_Cz[idx] = rCz;

  if (!is_flip_valid(mask_band, use_mask, idx)) {
    test_Y[idx] = rY;
    test_Cx[idx] = rCx;
    test_Cz[idx] = rCz;
  } else {
    const float tr = srgb_to_linear(pred_rgb[0 * hw + idx]);
    const float tg = srgb_to_linear(pred_rgb[1 * hw + idx]);
    const float tb = srgb_to_linear(pred_rgb[2 * hw + idx]);
    float tx, ty, tz, tY, tCx, tCz;
    linear_rgb_to_xyz(tr, tg, tb, tx, ty, tz);
    xyz_to_ycxcz(tx, ty, tz, tY, tCx, tCz);
    test_Y[idx] = tY;
    test_Cx[idx] = tCx;
    test_Cz[idx] = tCz;
  }
}

// Separable 1D horizontal convolution (clamp-to-edge)
__global__ void conv1d_horiz_kernel(
    int W, int H,
    const float* __restrict__ src,
    float* __restrict__ dst,
    const float* __restrict__ kernel,
    int radius) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= W || y >= H) return;
  const float* row = src + y * W;
  float sum = 0.0f;
  for (int d = -radius; d <= radius; ++d) {
    const int sx = min(W - 1, max(0, x + d));
    sum += row[sx] * kernel[d + radius];
  }
  dst[y * W + x] = sum;
}

// Separable 1D vertical convolution (clamp-to-edge) with optional scale & accumulate
__global__ void conv1d_vert_kernel(
    int W, int H,
    const float* __restrict__ src,
    float* __restrict__ dst,
    const float* __restrict__ kernel,
    int radius,
    float scale,
    bool accumulate) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= W || y >= H) return;
  float sum = 0.0f;
  for (int d = -radius; d <= radius; ++d) {
    const int sy = min(H - 1, max(0, y + d));
    sum += src[sy * W + x] * kernel[d + radius];
  }
  const int idx = y * W + x;
  if (accumulate) {
    dst[idx] += scale * sum;
  } else {
    dst[idx] = scale * sum;
  }
}

// Final combine: filtered YCxCz -> Hunt-Lab HyAB color diff + feature diff -> FLIP,
// masked mean accumulation, 1024-bin histogram for p95, and optional Magma RGBA8 heatmap.
__global__ void flip_combine_reduce_kernel(
    int W, int H,
    const float* __restrict__ ref_Y_f, const float* __restrict__ ref_Cx_f, const float* __restrict__ ref_Cz_f,
    const float* __restrict__ test_Y_f, const float* __restrict__ test_Cx_f, const float* __restrict__ test_Cz_f,
    const float* __restrict__ ref_ex, const float* __restrict__ ref_ey,
    const float* __restrict__ test_ex, const float* __restrict__ test_ey,
    const float* __restrict__ ref_px, const float* __restrict__ ref_py,
    const float* __restrict__ test_px, const float* __restrict__ test_py,
    const uint8_t* __restrict__ mask_band,
    bool use_mask,
    float cmax,
    double* __restrict__ out_accum,  // [0]=sum, [1]=valid_count
    uint32_t* __restrict__ out_hist, // [kHistBins]
    uchar4* __restrict__ out_magma_rgba8,
    int mask_show_mode) {
  __shared__ double s_sum[256];
  __shared__ double s_cnt[256];
  const int tid = threadIdx.y * blockDim.x + threadIdx.x;
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;

  double l_sum = 0.0;
  double l_cnt = 0.0;

  if (x < W && y < H) {
    const int idx = y * W + x;
    const bool valid = is_flip_valid(mask_band, use_mask, idx);

    float flip_val = 0.0f;
    if (valid || out_magma_rgba8 != nullptr) {
      const float rYf = ref_Y_f[idx], rCxf = ref_Cx_f[idx], rCzf = ref_Cz_f[idx];
      const float tYf = test_Y_f[idx], tCxf = test_Cx_f[idx], tCzf = test_Cz_f[idx];
      if (rYf != tYf || rCxf != tCxf || rCzf != tCzf) {
        // Filtered YCxCz -> XYZ -> clamped Linear RGB -> Hunt-adjusted CIELAB
        float rx, ry, rz, rr, rg, rb, rL, ra, rbb;
        ycxcz_to_xyz(rYf, rCxf, rCzf, rx, ry, rz);
        xyz_to_linear_rgb(rx, ry, rz, rr, rg, rb);
        linear_rgb_to_hunt_lab(rr, rg, rb, rL, ra, rbb);

        float tx, ty, tz, tr, tg, tb, tL, ta, tbb;
        ycxcz_to_xyz(tYf, tCxf, tCzf, tx, ty, tz);
        xyz_to_linear_rgb(tx, ty, tz, tr, tg, tb);
        linear_rgb_to_hunt_lab(tr, tg, tb, tL, ta, tbb);

        const float d_hyab = hyab_distance(rL, ra, rbb, tL, ta, tbb);
        const float d_pow = (d_hyab <= 0.0f) ? 0.0f : powf(d_hyab, kQc);
        const float pccmax = kPc * cmax;
        float de_c = 0.0f;
        if (d_pow < pccmax) {
          de_c = kPt * (d_pow / pccmax);
        } else {
          de_c = kPt + ((d_pow - pccmax) / (cmax - pccmax)) * (1.0f - kPt);
        }
        de_c = clamp01(de_c);

        // Feature difference: edge and point filters act on normalized luminance Y_norm = (Y_opp + 16)/116.
        // Because convolution is linear and 1st/2nd derivatives have zero sum, dividing responses by 116
        // converts Y_opp derivative directly to Y_norm derivative!
        constexpr float kInv116 = 1.0f / 116.0f;
        const float rex = ref_ex[idx] * kInv116;
        const float rey = ref_ey[idx] * kInv116;
        const float tex = test_ex[idx] * kInv116;
        const float tey = test_ey[idx] * kInv116;
        const float edge_diff = fabsf(hypotf(rex, rey) - hypotf(tex, tey));

        const float rpx = ref_px[idx] * kInv116;
        const float rpy = ref_py[idx] * kInv116;
        const float tpx = test_px[idx] * kInv116;
        const float tpy = test_py[idx] * kInv116;
        const float point_diff = fabsf(hypotf(rpx, rpy) - hypotf(tpx, tpy));

        constexpr float kInvSqrt2 = 0.7071067811865475244f;
        const float feat_scaled = clamp01(fmaxf(edge_diff, point_diff) * kInvSqrt2);
        const float de_f = (feat_scaled <= 0.0f) ? 0.0f : powf(feat_scaled, kQf);

        flip_val = (de_c <= 0.0f) ? 0.0f : clamp01(powf(de_c, 1.0f - de_f));
      }
    }

    if (valid) {
      l_sum = double(flip_val);
      l_cnt = 1.0;
      const int bin = min(kHistBins - 1, max(0, int(flip_val * float(kHistBins - 1) + 0.5f)));
      atomicAdd(&out_hist[bin], 1u);
    }

    if (out_magma_rgba8 != nullptr) {
      if (!valid && mask_show_mode == 2) {
        out_magma_rgba8[idx] = make_uchar4(24u, 24u, 28u, 255u);
      } else {
        uchar4 col = sample_magma(valid ? flip_val : 0.0f);
        if (!valid && mask_show_mode == 0) {
          col.x = static_cast<uint8_t>(col.x / 4u + 12u);
          col.y = static_cast<uint8_t>(col.y / 4u + 12u);
          col.z = static_cast<uint8_t>(col.z / 4u + 16u);
        }
        out_magma_rgba8[idx] = col;
      }
    }
  }

  s_sum[tid] = l_sum;
  s_cnt[tid] = l_cnt;
  __syncthreads();

  for (int stride = 128; stride > 0; stride >>= 1) {
    if (tid < stride) {
      s_sum[tid] += s_sum[tid + stride];
      s_cnt[tid] += s_cnt[tid + stride];
    }
    __syncthreads();
  }
  if (tid == 0) {
    if (s_sum[0] != 0.0) atomicAdd(&out_accum[0], s_sum[0]);
    if (s_cnt[0] != 0.0) atomicAdd(&out_accum[1], s_cnt[0]);
  }
}

void build_gaussian_1d(float b, float ppd, std::vector<float>& out, int& radius) {
  const float sigma_px = std::sqrt(b / (2.0f * kPi * kPi)) * ppd;
  radius = std::clamp(static_cast<int>(std::ceil(3.0f * sigma_px)), 1, kMaxRadius);
  out.resize(static_cast<size_t>(2 * radius + 1));
  double sum = 0.0;
  const double inv_denom = (double(kPi) * double(kPi)) / (double(b) * double(ppd) * double(ppd));
  for (int d = -radius; d <= radius; ++d) {
    const double v = std::exp(-double(d) * double(d) * inv_denom);
    out[static_cast<size_t>(d + radius)] = static_cast<float>(v);
    sum += v;
  }
  const float inv_s = static_cast<float>(1.0 / std::max(sum, 1e-12));
  for (float& v : out) v *= inv_s;
}

void build_feature_filters_1d(
    float ppd,
    std::vector<float>& g0,
    std::vector<float>& g1,
    std::vector<float>& g2,
    int& radius) {
  const float sigma = 0.5f * kFeatureW * ppd;
  radius = std::clamp(static_cast<int>(std::ceil(3.0f * sigma)), 1, kMaxRadius);
  const int len = 2 * radius + 1;
  g0.resize(static_cast<size_t>(len));
  g1.resize(static_cast<size_t>(len));
  g2.resize(static_cast<size_t>(len));

  const double inv_2s2 = 1.0 / (2.0 * double(sigma) * double(sigma));
  const double inv_s2 = 1.0 / (double(sigma) * double(sigma));

  double sum0 = 0.0;
  double pos1 = 0.0;
  double sum2 = 0.0;
  for (int d = -radius; d <= radius; ++d) {
    const double x = double(d);
    const double e = std::exp(-x * x * inv_2s2);
    const double v0 = e;
    const double v1 = -x * e;
    const double v2 = (x * x * inv_s2 - 1.0) * e;
    g0[static_cast<size_t>(d + radius)] = static_cast<float>(v0);
    g1[static_cast<size_t>(d + radius)] = static_cast<float>(v1);
    g2[static_cast<size_t>(d + radius)] = static_cast<float>(v2);
    sum0 += v0;
    if (v1 > 0.0) pos1 += v1;
    sum2 += v2;
  }
  const double mean2 = sum2 / double(len);
  double pos2 = 0.0;
  for (int i = 0; i < len; ++i) {
    g0[static_cast<size_t>(i)] = static_cast<float>(double(g0[static_cast<size_t>(i)]) / std::max(sum0, 1e-12));
    g1[static_cast<size_t>(i)] = static_cast<float>(double(g1[static_cast<size_t>(i)]) / std::max(pos1, 1e-12));
    const double centered = double(g2[static_cast<size_t>(i)]) - mean2;
    g2[static_cast<size_t>(i)] = static_cast<float>(centered);
    if (centered > 0.0) pos2 += centered;
  }
  const double inv_pos2 = 1.0 / std::max(pos2, 1e-12);
  for (float& v : g2) v = static_cast<float>(double(v) * inv_pos2);
}

float compute_flip_cmax() {
  float gL, ga, gb, bL, ba, bb;
  linear_rgb_to_hunt_lab(0.0f, 1.0f, 0.0f, gL, ga, gb);
  linear_rgb_to_hunt_lab(0.0f, 0.0f, 1.0f, bL, ba, bb);
  return std::pow(hyab_distance(gL, ga, gb, bL, ba, bb), kQc);
}

}  // namespace

FlipMetrics compute_ldr_flip(
    int width,
    int height,
    const float* pred_rgb_chw,
    const float* gt_rgb_chw,
    const uint8_t* mask_band,
    bool use_mask,
    float ppd,
    PhaseArena& arena,
    cudaStream_t stream,
    uchar4* out_magma_rgba8,
    int mask_show_mode) {
  FlipMetrics out{};
  if (width <= 0 || height <= 0 || !pred_rgb_chw || !gt_rgb_chw) return out;
  if (ppd <= 0.0f) ppd = kDefaultFlipPpd;

  // Build 1D kernels on host (tiny: <= 97 floats each)
  std::vector<float> kY, kCx, kCz1, kCz2, fg0, fg1, fg2;
  int rY = 1, rCx = 1, rCz1 = 1, rCz2 = 1, rF = 1;
  build_gaussian_1d(0.0047f, ppd, kY, rY);
  build_gaussian_1d(0.0053f, ppd, kCx, rCx);
  build_gaussian_1d(0.04f, ppd, kCz1, rCz1);
  build_gaussian_1d(0.025f, ppd, kCz2, rCz2);
  build_feature_filters_1d(ppd, fg0, fg1, fg2, rF);

  std::vector<float> all_kernels;
  const auto push_k = [&](const std::vector<float>& k) -> size_t {
    const size_t off = all_kernels.size();
    all_kernels.insert(all_kernels.end(), k.begin(), k.end());
    return off;
  };
  const size_t off_kY = push_k(kY);
  const size_t off_kCx = push_k(kCx);
  const size_t off_kCz1 = push_k(kCz1);
  const size_t off_kCz2 = push_k(kCz2);
  const size_t off_fg0 = push_k(fg0);
  const size_t off_fg1 = push_k(fg1);
  const size_t off_fg2 = push_k(fg2);

  const size_t hw = static_cast<size_t>(width) * static_cast<size_t>(height);
  arena.reset();
  auto alloc_f = [&](size_t n) -> float* {
    return static_cast<float*>(arena.allocate(n * sizeof(float), 256));
  };

  float* d_kernels = alloc_f(all_kernels.size());
  GSPLAT_CUDA_CHECK(cudaMemcpyAsync(
      d_kernels, all_kernels.data(), all_kernels.size() * sizeof(float),
      cudaMemcpyHostToDevice, stream));

  // Unfiltered YCxCz (6 planes)
  float* ref_Y = alloc_f(hw);
  float* ref_Cx = alloc_f(hw);
  float* ref_Cz = alloc_f(hw);
  float* test_Y = alloc_f(hw);
  float* test_Cx = alloc_f(hw);
  float* test_Cz = alloc_f(hw);

  // Filtered YCxCz (6 planes) + 1 temp plane for separable 1D pass
  float* ref_Y_f = alloc_f(hw);
  float* ref_Cx_f = alloc_f(hw);
  float* ref_Cz_f = alloc_f(hw);
  float* test_Y_f = alloc_f(hw);
  float* test_Cx_f = alloc_f(hw);
  float* test_Cz_f = alloc_f(hw);
  float* tmp = alloc_f(hw);

  // Feature responses (8 planes: edge x/y & point x/y for ref & test)
  float* ref_ex = alloc_f(hw);
  float* ref_ey = alloc_f(hw);
  float* test_ex = alloc_f(hw);
  float* test_ey = alloc_f(hw);
  float* ref_px = alloc_f(hw);
  float* ref_py = alloc_f(hw);
  float* test_px = alloc_f(hw);
  float* test_py = alloc_f(hw);

  double* d_accum = static_cast<double*>(arena.allocate(2 * sizeof(double), 256));
  uint32_t* d_hist = static_cast<uint32_t*>(arena.allocate(kHistBins * sizeof(uint32_t), 256));
  GSPLAT_CUDA_CHECK(cudaMemsetAsync(d_accum, 0, 2 * sizeof(double), stream));
  GSPLAT_CUDA_CHECK(cudaMemsetAsync(d_hist, 0, kHistBins * sizeof(uint32_t), stream));

  const dim3 block(16, 16);
  const dim3 grid((width + 15) / 16, (height + 15) / 16);

  flip_srgb_to_ycxcz_kernel<<<grid, block, 0, stream>>>(
      width, height, pred_rgb_chw, gt_rgb_chw, mask_band, use_mask,
      ref_Y, ref_Cx, ref_Cz, test_Y, test_Cx, test_Cz);
  GSPLAT_CUDA_CHECK(cudaGetLastError());

  auto run_sep_gauss = [&](const float* src, float* dst, size_t k_off, int rad, float scale, bool accum) {
    conv1d_horiz_kernel<<<grid, block, 0, stream>>>(width, height, src, tmp, d_kernels + k_off, rad);
    conv1d_vert_kernel<<<grid, block, 0, stream>>>(width, height, tmp, dst, d_kernels + k_off, rad, scale, accum);
  };

  // Spatial CSF filtering
  run_sep_gauss(ref_Y, ref_Y_f, off_kY, rY, 1.0f, false);
  run_sep_gauss(test_Y, test_Y_f, off_kY, rY, 1.0f, false);
  run_sep_gauss(ref_Cx, ref_Cx_f, off_kCx, rCx, 1.0f, false);
  run_sep_gauss(test_Cx, test_Cx_f, off_kCx, rCx, 1.0f, false);

  constexpr float kCzW1 = 34.1f / (34.1f + 13.5f);
  constexpr float kCzW2 = 13.5f / (34.1f + 13.5f);
  run_sep_gauss(ref_Cz, ref_Cz_f, off_kCz1, rCz1, kCzW1, false);
  run_sep_gauss(ref_Cz, ref_Cz_f, off_kCz2, rCz2, kCzW2, true);
  run_sep_gauss(test_Cz, test_Cz_f, off_kCz1, rCz1, kCzW1, false);
  run_sep_gauss(test_Cz, test_Cz_f, off_kCz2, rCz2, kCzW2, true);

  // Feature detection on unfiltered Y: edge (1st deriv) & point (2nd deriv)
  auto run_sep_pair = [&](const float* src, float* dst, size_t kx_off, size_t ky_off, int rad) {
    conv1d_horiz_kernel<<<grid, block, 0, stream>>>(width, height, src, tmp, d_kernels + kx_off, rad);
    conv1d_vert_kernel<<<grid, block, 0, stream>>>(width, height, tmp, dst, d_kernels + ky_off, rad, 1.0f, false);
  };
  run_sep_pair(ref_Y, ref_ex, off_fg1, off_fg0, rF);
  run_sep_pair(ref_Y, ref_ey, off_fg0, off_fg1, rF);
  run_sep_pair(test_Y, test_ex, off_fg1, off_fg0, rF);
  run_sep_pair(test_Y, test_ey, off_fg0, off_fg1, rF);

  run_sep_pair(ref_Y, ref_px, off_fg2, off_fg0, rF);
  run_sep_pair(ref_Y, ref_py, off_fg0, off_fg2, rF);
  run_sep_pair(test_Y, test_px, off_fg2, off_fg0, rF);
  run_sep_pair(test_Y, test_py, off_fg0, off_fg2, rF);

  const float cmax = compute_flip_cmax();
  flip_combine_reduce_kernel<<<grid, block, 0, stream>>>(
      width, height,
      ref_Y_f, ref_Cx_f, ref_Cz_f,
      test_Y_f, test_Cx_f, test_Cz_f,
      ref_ex, ref_ey, test_ex, test_ey,
      ref_px, ref_py, test_px, test_py,
      mask_band, use_mask, cmax,
      d_accum, d_hist, out_magma_rgba8, mask_show_mode);
  GSPLAT_CUDA_CHECK(cudaGetLastError());

  double h_accum[2] = {0.0, 0.0};
  uint32_t h_hist[kHistBins] = {};
  GSPLAT_CUDA_CHECK(cudaMemcpyAsync(h_accum, d_accum, sizeof(h_accum), cudaMemcpyDeviceToHost, stream));
  GSPLAT_CUDA_CHECK(cudaMemcpyAsync(h_hist, d_hist, sizeof(h_hist), cudaMemcpyDeviceToHost, stream));
  GSPLAT_CUDA_CHECK(cudaStreamSynchronize(stream));

  if (h_accum[1] > 0.5) {
    const uint64_t total = static_cast<uint64_t>(std::llround(h_accum[1]));
    out.has_flip = true;
    out.valid_pixels = total;
    out.flip_mean = static_cast<float>(h_accum[0] / h_accum[1]);

    const uint64_t target = static_cast<uint64_t>(std::ceil(0.95 * double(total)));
    uint64_t running = 0;
    for (int b = 0; b < kHistBins; ++b) {
      running += h_hist[b];
      if (running >= target) {
        out.flip_p95 = float(b) / float(kHistBins - 1);
        break;
      }
    }
  }
  return out;
}

}  // namespace geosun::splat
