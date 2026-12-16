/* Copyright (c) 2026 Geosun. All rights reserved. */

#include "engine/eval/evaluator.hpp"

#include "base/cuda_check.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>

namespace geosun::splat {
namespace {

__device__ __forceinline__ float clampf(float x, float lo, float hi) {
  return fminf(fmaxf(x, lo), hi);
}

__device__ __forceinline__ float ssim_gauss(int d) {
  constexpr float kInv2Sigma2 = 1.0f / (2.0f * 1.5f * 1.5f);
  return expf(-float(d * d) * kInv2Sigma2);
}

__global__ void eval_metrics_kernel(
    int W, int H,
    bool use_mask,
    const float* __restrict__ pred_rgb,
    const float* __restrict__ gt_rgb,
    const uint8_t* __restrict__ mask_band,
    double* __restrict__ accum) {  // [0]=mse, [1]=l1, [2]=ssim, [3]=count
  constexpr int kR = 5;
  constexpr int kB = 16;
  constexpr int kT = kB + 2 * kR;  // 26

  __shared__ uint32_t s_valid[kT];
  __shared__ float s_pred[kT][kT];
  __shared__ float s_gt[kT][kT];
  __shared__ double s_red[4][256];

  int c = blockIdx.z;
  int bx = blockIdx.x * kB;
  int by = blockIdx.y * kB;
  int tid = threadIdx.y * kB + threadIdx.x;
  int hw = W * H;

  if (tid < kT) s_valid[tid] = 0u;
  __syncthreads();

  for (int i = tid; i < kT * kT; i += 256) {
    int ly = i / kT;
    int lx = i % kT;
    int gx = bx + lx - kR;
    int gy = by + ly - kR;
    bool ok = (gx >= 0 && gx < W && gy >= 0 && gy < H);
    if (ok && use_mask && mask_band) {
      const uint8_t b = mask_band[gy * W + gx];
      ok = (b == static_cast<uint8_t>(MaskBand::Transition) ||
            b == static_cast<uint8_t>(MaskBand::Solid));
    }
    if (ok) {
      atomicOr(&s_valid[ly], 1u << lx);
      int idx = gy * W + gx;
      s_pred[ly][lx] = clampf(pred_rgb[c * hw + idx], 0.0f, 1.0f);
      s_gt[ly][lx] = clampf(gt_rgb[c * hw + idx], 0.0f, 1.0f);
    } else {
      s_pred[ly][lx] = 0.0f;
      s_gt[ly][lx] = 0.0f;
    }
  }
  __syncthreads();

  int x = bx + threadIdx.x;
  int y = by + threadIdx.y;
  float l_mse = 0.0f, l_l1 = 0.0f, l_ssim = 0.0f, l_cnt = 0.0f;

  if (x < W && y < H) {
    int cx = threadIdx.x + kR;
    int cy = threadIdx.y + kR;
    if ((s_valid[cy] >> cx) & 1u) {
      float p = s_pred[cy][cx];
      float g = s_gt[cy][cx];
      float d = p - g;
      l_mse = d * d;
      l_l1 = fabsf(d);
      l_cnt = 1.0f;

      float w_sum = 0.0f, ex = 0.0f, ey = 0.0f, ex2 = 0.0f, ey2 = 0.0f, exy = 0.0f;
      for (int dy = -kR; dy <= kR; ++dy) {
        float wy = ssim_gauss(dy);
        uint32_t row = s_valid[cy + dy];
        for (int dx = -kR; dx <= kR; ++dx) {
          if ((row >> (cx + dx)) & 1u) {
            float w = wy * ssim_gauss(dx);
            float pv = s_pred[cy + dy][cx + dx];
            float gv = s_gt[cy + dy][cx + dx];
            w_sum += w;
            ex += w * pv;
            ey += w * gv;
            ex2 += w * pv * pv;
            ey2 += w * gv * gv;
            exy += w * pv * gv;
          }
        }
      }
      if (w_sum > 1e-6f) {
        float inv_w = 1.0f / w_sum;
        float mux = ex * inv_w;
        float muy = ey * inv_w;
        float sx2 = ex2 * inv_w - mux * mux;
        float sy2 = ey2 * inv_w - muy * muy;
        float sxy = exy * inv_w - mux * muy;
        constexpr float kC1 = 0.01f * 0.01f;
        constexpr float kC2 = 0.03f * 0.03f;
        l_ssim = ((2.0f * mux * muy + kC1) * (2.0f * sxy + kC2)) /
                 ((mux * mux + muy * muy + kC1) * (sx2 + sy2 + kC2));
      }
    }
  }

  s_red[0][tid] = double(l_mse);
  s_red[1][tid] = double(l_l1);
  s_red[2][tid] = double(l_ssim);
  s_red[3][tid] = double(l_cnt);
  __syncthreads();

  for (int stride = 128; stride > 0; stride >>= 1) {
    if (tid < stride) {
      for (int k = 0; k < 4; ++k) s_red[k][tid] += s_red[k][tid + stride];
    }
    __syncthreads();
  }
  if (tid == 0) {
    for (int k = 0; k < 4; ++k) {
      if (s_red[k][0] != 0.0) atomicAdd(&accum[k], s_red[k][0]);
    }
  }
}

}  // namespace

void DiffuseEvaluator::compute_image_metrics(
    int width, int height,
    const float* pred_rgb_chw,
    const float* gt_rgb_chw,
    const uint8_t* mask_band,
    bool use_mask,
    float& out_psnr,
    float& out_ssim,
    float& out_l1,
    cudaStream_t stream) {
  out_psnr = 0.0f;
  out_ssim = 0.0f;
  out_l1 = 0.0f;
  if (width <= 0 || height <= 0 || !pred_rgb_chw || !gt_rgb_chw) return;

  metric_accum_.resize(4, stream);
  metric_accum_.zero(stream);

  dim3 block(16, 16);
  dim3 grid((width + 15) / 16, (height + 15) / 16, 3);
  eval_metrics_kernel<<<grid, block, 0, stream>>>(
      width, height, use_mask, pred_rgb_chw, gt_rgb_chw, mask_band, metric_accum_.data());
  GSPLAT_CUDA_CHECK(cudaGetLastError());

  std::vector<double> h;
  metric_accum_.download(h, stream);
  double cnt = std::max(h[3], 1.0);
  double mse = h[0] / cnt;
  out_l1 = float(h[1] / cnt);
  out_ssim = float(h[2] / cnt);
  out_psnr = float(-10.0 * std::log10(std::max(mse, 1e-10)));
}

EvalViewMetrics DiffuseEvaluator::evaluate_view(
    const CameraFrameMeta& meta,
    const FrameBatchGpu& batch,
    const GaussianModel& model,
    const SkyboxSH* skybox,
    bool use_mask,
    PhaseArena& arena,
    cudaStream_t stream) {
  EvalViewMetrics res{};
  res.uid = meta.uid;
  res.width = batch.width;
  res.height = batch.height;
  if (batch.width <= 0 || batch.height <= 0 || model.empty()) return res;

  const size_t hw = size_t(batch.width) * size_t(batch.height);
  render_rgb_.resize(3 * hw, stream);
  render_alpha_.resize(hw, stream);

  raster::CameraViewPod cam{};
  cam.model_id = meta.model_id;
  cam.width = batch.width;
  cam.height = batch.height;
  const float sx = (meta.width > 0) ? (float(batch.width) / float(meta.width)) : 1.0f;
  const float sy = (meta.height > 0) ? (float(batch.height) / float(meta.height)) : 1.0f;
  cam.fx = meta.fx * sx;
  cam.fy = meta.fy * sy;
  cam.cx = meta.cx * sx;
  cam.cy = meta.cy * sy;
  std::memcpy(cam.dist, meta.dist, sizeof(cam.dist));
  std::memcpy(cam.R_w2c, meta.R_w2c, sizeof(cam.R_w2c));
  std::memcpy(cam.t_w2c, meta.t_w2c, sizeof(cam.t_w2c));
  cam.has_rolling_shutter = meta.has_rolling_shutter;
  cam.rs_readout_rows = meta.rs_readout_rows;
  std::memcpy(cam.rs_rot, meta.rs_rot, sizeof(cam.rs_rot));
  std::memcpy(cam.rs_trans, meta.rs_trans, sizeof(cam.rs_trans));

  // Strictly strip SB specular lobes for deterministic diffuse evaluation!
  raster::GaussianViewPod gpod{};
  gpod.count = int(model.count());
  gpod.means = model.means.data();
  gpod.quats = model.quats.data();
  gpod.log_scales = model.log_scales.data();
  gpod.logit_opacities = model.logit_opacities.data();
  gpod.sh0 = model.sh0.data();
  gpod.sb_lobes = nullptr;
  gpod.num_sb_lobes = 0;
  gpod.sb_min_beta = 0.25f;
  gpod.free_mask = model.free_mask.data();
  gpod.mip_filter = true;

  raster::RasterForwardOut fout{};
  fout.rgb = render_rgb_.data();
  fout.alpha = render_alpha_.data();

  if (skybox && !skybox->locked_closed_black) {
    bg_rgb_.resize(3 * hw, stream);
    CameraFrameMeta scaled_meta = meta;
    scaled_meta.width = batch.width;
    scaled_meta.height = batch.height;
    scaled_meta.fx = cam.fx;
    scaled_meta.fy = cam.fy;
    scaled_meta.cx = cam.cx;
    scaled_meta.cy = cam.cy;
    skybox->render_camera_bg(scaled_meta, batch.width, batch.height, bg_rgb_.data(), stream);
    fout.bg_is_image = true;
    fout.bg_rgb = bg_rgb_.data();
  } else {
    fout.bg_is_image = false;
    fout.bg_solid[0] = 0.0f;
    fout.bg_solid[1] = 0.0f;
    fout.bg_solid[2] = 0.0f;
  }

  arena.reset();
  raster::RasterSavedState saved{};
  raster::rasterize_forward(cam, gpod, arena.as_scratch_allocator(), fout, &saved, stream);

  // Bypass PhysicalAppearanceChain completely for diffuse evaluation!
  compute_image_metrics(
      batch.width, batch.height,
      render_rgb_.data(), batch.rgb_chw, batch.mask_band, use_mask,
      res.psnr, res.ssim, res.l1, stream);

  return res;
}

}  // namespace geosun::splat
