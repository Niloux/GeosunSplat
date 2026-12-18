/* Copyright (c) 2026 Geosun. All rights reserved. */

#include "engine/eval/evaluator.hpp"

#include "base/cuda_check.hpp"
#include "base/log.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>

namespace geosun::splat {
// Declared in base/platform.hpp (which pulls base/result.hpp requiring C++23).
std::string path_to_utf8(const std::filesystem::path& p);

namespace {

__device__ __forceinline__ float clampf(float x, float lo, float hi) {
  return fminf(fmaxf(x, lo), hi);
}

__device__ constexpr float kEvalGauss1D[11] = {
    0.0038659201f, 0.0285655008f, 0.1353352832f, 0.4111122905f, 0.8007374029f,
    1.0000000000f,
    0.8007374029f, 0.4111122905f, 0.1353352832f, 0.0285655008f, 0.0038659201f};

__global__ void eval_metrics_kernel(
    int W, int H,
    bool use_mask,
    const float* __restrict__ pred_rgb,
    const float* __restrict__ gt_rgb,
    const uint8_t* __restrict__ mask_band,
    double* __restrict__ accum) {  // [0]=mse, [1]=l1, [2]=ssim, [3]=count, [4]=bias, [5]=pg, [6]=pp
  constexpr int kR = 5;
  constexpr int kB = 16;
  constexpr int kT = kB + 2 * kR;  // 26

  __shared__ uint32_t s_valid[kT];
  __shared__ float s_pred[kT][kT];
  __shared__ float s_gt[kT][kT];
  __shared__ float s_hw[kT][kB];
  __shared__ float s_hx[kT][kB];
  __shared__ float s_hy[kT][kB];
  __shared__ float s_hx2[kT][kB];
  __shared__ float s_hy2[kT][kB];
  __shared__ float s_hxy[kT][kB];
  __shared__ double s_red[7][256];

  const int c = blockIdx.z;
  const int bx = blockIdx.x * kB;
  const int by = blockIdx.y * kB;
  const int tid = threadIdx.y * kB + threadIdx.x;
  const int hw = W * H;

  if (tid < kT) s_valid[tid] = 0u;
  __syncthreads();

  for (int i = tid; i < kT * kT; i += 256) {
    const int ly = i / kT;
    const int lx = i % kT;
    const int gx = bx + lx - kR;
    const int gy = by + ly - kR;
    bool ok = (gx >= 0 && gx < W && gy >= 0 && gy < H);
    if (ok && use_mask && mask_band) {
      const uint8_t b = mask_band[gy * W + gx];
      ok = (b == static_cast<uint8_t>(MaskBand::Transition) ||
            b == static_cast<uint8_t>(MaskBand::Solid));
    }
    if (ok) {
      atomicOr(&s_valid[ly], 1u << lx);
      const int idx = gy * W + gx;
      s_pred[ly][lx] = clampf(pred_rgb[c * hw + idx], 0.0f, 1.0f);
      s_gt[ly][lx] = clampf(gt_rgb[c * hw + idx], 0.0f, 1.0f);
    } else {
      s_pred[ly][lx] = 0.0f;
      s_gt[ly][lx] = 0.0f;
    }
  }
  __syncthreads();

  for (int i = tid; i < kT * kB; i += 256) {
    const int ly = i / kB;
    const int tx = i % kB;
    const int cx = tx + kR;
    const uint32_t row = s_valid[ly];
    float hw_s = 0.0f, hx_s = 0.0f, hy_s = 0.0f, hx2_s = 0.0f, hy2_s = 0.0f, hxy_s = 0.0f;
#pragma unroll
    for (int dx = -kR; dx <= kR; ++dx) {
      if ((row >> (cx + dx)) & 1u) {
        const float w = kEvalGauss1D[dx + kR];
        const float pv = s_pred[ly][cx + dx];
        const float gv = s_gt[ly][cx + dx];
        hw_s += w;
        hx_s += w * pv;
        hy_s += w * gv;
        hx2_s += w * pv * pv;
        hy2_s += w * gv * gv;
        hxy_s += w * pv * gv;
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
  float l_mse = 0.0f, l_l1 = 0.0f, l_ssim = 0.0f, l_cnt = 0.0f, l_bias = 0.0f;
  float l_pg = 0.0f, l_pp = 0.0f;

  if (x < W && y < H) {
    const int cx = threadIdx.x + kR;
    const int cy = threadIdx.y + kR;
    if ((s_valid[cy] >> cx) & 1u) {
      const float p = s_pred[cy][cx];
      const float g = s_gt[cy][cx];
      const float d = p - g;
      l_mse = d * d;
      l_l1 = fabsf(d);
      l_bias = d;
      l_pg = p * g;
      l_pp = p * p;
      l_cnt = 1.0f;

      float w_sum = 0.0f, ex = 0.0f, ey = 0.0f, ex2 = 0.0f, ey2 = 0.0f, exy = 0.0f;
#pragma unroll
      for (int dy = -kR; dy <= kR; ++dy) {
        const float wy = kEvalGauss1D[dy + kR];
        const int ry = cy + dy;
        w_sum += wy * s_hw[ry][threadIdx.x];
        ex += wy * s_hx[ry][threadIdx.x];
        ey += wy * s_hy[ry][threadIdx.x];
        ex2 += wy * s_hx2[ry][threadIdx.x];
        ey2 += wy * s_hy2[ry][threadIdx.x];
        exy += wy * s_hxy[ry][threadIdx.x];
      }
      if (w_sum > 1e-6f) {
        const float inv_w = 1.0f / w_sum;
        const float mux = ex * inv_w;
        const float muy = ey * inv_w;
        const float sx2 = ex2 * inv_w - mux * mux;
        const float sy2 = ey2 * inv_w - muy * muy;
        const float sxy = exy * inv_w - mux * muy;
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
  s_red[4][tid] = double(l_bias);
  s_red[5][tid] = double(l_pg);
  s_red[6][tid] = double(l_pp);
  __syncthreads();

  for (int stride = 128; stride > 0; stride >>= 1) {
    if (tid < stride) {
      for (int k = 0; k < 7; ++k) s_red[k][tid] += s_red[k][tid + stride];
    }
    __syncthreads();
  }
  if (tid == 0) {
    for (int k = 0; k < 7; ++k) {
      if (s_red[k][0] != 0.0) atomicAdd(&accum[k], s_red[k][0]);
    }
  }
}

__global__ void eval_scaled_mse_kernel(
    int W, int H,
    bool use_mask,
    float gain,
    const float* __restrict__ pred_rgb,
    const float* __restrict__ gt_rgb,
    const uint8_t* __restrict__ mask_band,
    double* __restrict__ out_mse_sum) {
  __shared__ double s_sum[256];
  const int tid = threadIdx.y * blockDim.x + threadIdx.x;
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  const int c = blockIdx.z;
  const int hw = W * H;

  double local = 0.0;
  if (x < W && y < H) {
    const int idx = y * W + x;
    bool ok = true;
    if (use_mask && mask_band) {
      const uint8_t b = mask_band[idx];
      ok = (b == static_cast<uint8_t>(MaskBand::Transition) ||
            b == static_cast<uint8_t>(MaskBand::Solid));
    }
    if (ok) {
      const float p = clampf(clampf(pred_rgb[c * hw + idx], 0.0f, 1.0f) * gain, 0.0f, 1.0f);
      const float g = clampf(gt_rgb[c * hw + idx], 0.0f, 1.0f);
      const double d = double(p) - double(g);
      local = d * d;
    }
  }
  s_sum[tid] = local;
  __syncthreads();
  for (int stride = 128; stride > 0; stride >>= 1) {
    if (tid < stride) s_sum[tid] += s_sum[tid + stride];
    __syncthreads();
  }
  if (tid == 0 && s_sum[0] != 0.0) {
    atomicAdd(out_mse_sum, s_sum[0]);
  }
}

__global__ void apply_eval_ppisp_kernel(
    int W, int H,
    float exposure_ev, float col0, float col1, float col2,
    const float* __restrict__ in_rgb,
    float* __restrict__ out_rgb) {
  const int x = blockIdx.x * blockDim.x + threadIdx.x;
  const int y = blockIdx.y * blockDim.y + threadIdx.y;
  if (x >= W || y >= H) return;
  const int idx = y * W + x;
  const int hw = W * H;
  const float cols[3] = {col0, col1, col2};
  for (int c = 0; c < 3; ++c) {
    const float exp_scale = exp2f(clampf(exposure_ev + cols[c], -8.0f, 8.0f));
    out_rgb[c * hw + idx] = clampf(in_rgb[c * hw + idx] * exp_scale, 0.0f, 1.0f);
  }
}

EvalAppearanceOverride interpolate_eval_appearance_with_sorted(
    uint32_t frame_idx,
    const std::vector<CameraFrameMeta>& frames,
    const std::vector<uint8_t>& is_train_frame,
    const std::vector<uint32_t>& sorted_all,
    const std::vector<float>& exp_ev,
    const std::vector<float>& col_off) {
  EvalAppearanceOverride ov{};
  if (frame_idx >= frames.size() || exp_ev.empty()) return ov;
  // When evaluating a training frame directly (e.g., --eval-all / test_every<=1),
  // use its own learned exposure and color offset instead of interpolating neighbors.
  if (frame_idx < is_train_frame.size() && is_train_frame[frame_idx] != 0 &&
      size_t(frame_idx) < exp_ev.size()) {
    ov.active = true;
    ov.exposure_ev = exp_ev[size_t(frame_idx)];
    if (col_off.size() >= size_t(frame_idx + 1u) * 3u) {
      for (int c = 0; c < 3; ++c) {
        ov.color_offset[c] = col_off[size_t(frame_idx) * 3u + size_t(c)];
      }
    }
    return ov;
  }
  const int target_cam = frames[frame_idx].camera_id;
  auto interp_in_group = [&](bool match_camera) -> bool {
    int pos = -1;
    std::vector<uint32_t> group;
    group.reserve(sorted_all.size());
    for (uint32_t i : sorted_all) {
      if (match_camera && frames[i].camera_id != target_cam) continue;
      if (i == frame_idx) pos = int(group.size());
      group.push_back(i);
    }
    if (pos < 0 || group.empty()) return false;
    int left = -1;
    for (int p = pos - 1; p >= 0; --p) {
      if (is_train_frame[group[size_t(p)]] != 0) {
        left = p;
        break;
      }
    }
    int right = -1;
    for (int p = pos + 1; p < int(group.size()); ++p) {
      if (is_train_frame[group[size_t(p)]] != 0) {
        right = p;
        break;
      }
    }
    if (left < 0 && right < 0) return false;
    const int a = (left < 0) ? right : left;
    const int b = (right < 0) ? left : right;
    const uint32_t fa = group[size_t(a)];
    const uint32_t fb = group[size_t(b)];
    if (size_t(std::max(fa, fb)) >= exp_ev.size()) return false;
    const float frac = (a == b) ? 0.0f : (float(pos - a) / float(b - a));
    ov.active = true;
    ov.exposure_ev = (1.0f - frac) * exp_ev[size_t(fa)] + frac * exp_ev[size_t(fb)];
    if (col_off.size() >= size_t(std::max(fa, fb) + 1u) * 3u) {
      for (int c = 0; c < 3; ++c) {
        ov.color_offset[c] = (1.0f - frac) * col_off[size_t(fa) * 3u + size_t(c)] +
                             frac * col_off[size_t(fb) * 3u + size_t(c)];
      }
    }
    return true;
  };
  if (!interp_in_group(true)) {
    (void)interp_in_group(false);
  }
  return ov;
}

}  // namespace

EvalAppearanceOverride interpolate_eval_appearance_override(
    uint32_t frame_idx,
    const std::vector<CameraFrameMeta>& frames,
    const std::vector<uint32_t>& train_indices,
    const std::vector<float>& exp_ev,
    const std::vector<float>& col_off) {
  if (train_indices.empty() || exp_ev.empty() || frame_idx >= frames.size()) {
    return EvalAppearanceOverride{};
  }
  std::vector<uint8_t> is_train_frame(frames.size(), 0);
  for (uint32_t tidx : train_indices) {
    if (tidx < is_train_frame.size()) is_train_frame[tidx] = 1;
  }
  std::vector<uint32_t> sorted_all(frames.size());
  std::iota(sorted_all.begin(), sorted_all.end(), 0u);
  std::sort(sorted_all.begin(), sorted_all.end(), [&](uint32_t a, uint32_t b) {
    if (frames[a].image_path != frames[b].image_path) {
      return frames[a].image_path < frames[b].image_path;
    }
    return frames[a].uid < frames[b].uid;
  });
  return interpolate_eval_appearance_with_sorted(
      frame_idx, frames, is_train_frame, sorted_all, exp_ev, col_off);
}

bool DiffuseEvaluator::preflight_perceptual_weights_checked(
    const std::filesystem::path& cli_override,
    bool delivery_mode,
    std::string& out_warning,
    std::string& out_error) {
  out_warning.clear();
  out_error.clear();

  const PerceptualWeightResolution res =
      resolve_perceptual_weights_path(cli_override, delivery_mode);
  if (!res.found) {
    if (res.explicit_source) {
      out_error = "Explicit perceptual eval weights not found: " + path_to_utf8(res.path);
      return false;
    }
    if (!delivery_mode) {
      out_warning = "Perceptual weights (perceptual_vgg16_fp16.bin) not found; skipping LPIPS/DISTS";
    }
    return true;
  }

  if (!perceptual_.preflight_file(res.path, out_error)) {
    return false;
  }
  return true;
}

void DiffuseEvaluator::compute_image_metrics(
    int width, int height,
    const float* pred_rgb_chw,
    const float* gt_rgb_chw,
    const uint8_t* mask_band,
    bool use_mask,
    float& out_psnr,
    float& out_ssim,
    float& out_l1,
    cudaStream_t stream,
    float* out_bias,
    float* out_psnr_photo_aligned) {
  out_psnr = 0.0f;
  out_ssim = 0.0f;
  out_l1 = 0.0f;
  if (out_bias) *out_bias = 0.0f;
  if (out_psnr_photo_aligned) *out_psnr_photo_aligned = 0.0f;
  if (width <= 0 || height <= 0 || !pred_rgb_chw || !gt_rgb_chw) return;

  metric_accum_.resize(7, stream);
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
  if (out_bias) *out_bias = float(h[4] / cnt);

  if (out_psnr_photo_aligned) {
    const float gain = float(std::clamp(h[5] / std::max(h[6], 1e-8), 0.25, 4.0));
    metric_accum_.zero(stream);
    eval_scaled_mse_kernel<<<grid, block, 0, stream>>>(
        width, height, use_mask, gain, pred_rgb_chw, gt_rgb_chw, mask_band, metric_accum_.data());
    GSPLAT_CUDA_CHECK(cudaGetLastError());
    std::vector<double> h_pa;
    metric_accum_.download(h_pa, stream);
    const double mse_pa = h_pa[0] / cnt;
    *out_psnr_photo_aligned = float(-10.0 * std::log10(std::max(mse_pa, 1e-10)));
  }
}

bool DiffuseEvaluator::evaluate_view_checked(
    const CameraFrameMeta& meta,
    const FrameBatchGpu& batch,
    const GaussianModel& model,
    const SkyboxSH* skybox,
    bool use_mask,
    PhaseArena& arena,
    EvalViewMetrics& res,
    std::string& out_error,
    cudaStream_t stream,
    const EvalAppearanceOverride* ppisp_override,
    bool strip_sb,
    float sb_min_beta,
    const EvalOptions& opts) {
  res = EvalViewMetrics{};
  out_error.clear();
  res.uid = meta.uid;
  res.width = batch.width;
  res.height = batch.height;
  if (batch.width <= 0 || batch.height <= 0 || model.empty()) return true;

  const size_t hw = size_t(batch.width) * size_t(batch.height);
  render_rgb_.resize(3 * hw, stream);
  render_alpha_.resize(hw, stream);
  if (opts.compute_geom_alpha) {
    render_expected_depth_.resize(hw, stream);
    render_median_depth_.resize(hw, stream);
  }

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
  cam.max_theta = (cam.model_id == 5)
                      ? raster::compute_fisheye_max_theta(cam.dist)
                      : 3.14159265358979323846f;
  std::memcpy(cam.R_w2c, meta.R_w2c, sizeof(cam.R_w2c));
  std::memcpy(cam.t_w2c, meta.t_w2c, sizeof(cam.t_w2c));
  cam.has_rolling_shutter = meta.has_rolling_shutter;
  cam.rs_readout_rows = meta.rs_readout_rows;
  std::memcpy(cam.rs_rot, meta.rs_rot, sizeof(cam.rs_rot));
  std::memcpy(cam.rs_trans, meta.rs_trans, sizeof(cam.rs_trans));

  raster::GaussianViewPod gpod{};
  gpod.count = int(model.count());
  gpod.means = model.means.data();
  gpod.quats = model.quats.data();
  gpod.log_scales = model.log_scales.data();
  gpod.logit_opacities = model.logit_opacities.data();
  gpod.sh0 = model.sh0.data();
  gpod.sb_lobes = strip_sb ? nullptr : model.sb_lobes.data();
  gpod.num_sb_lobes = strip_sb ? 0 : model.num_sb_lobes;
  gpod.sb_min_beta = sb_min_beta;
  gpod.free_mask = model.free_mask.data();
  gpod.mip_filter = opts.mip_filter;
  gpod.tile_ray_sort = opts.tile_ray_sort;
  gpod.conservative_bounds = opts.conservative_bounds;

  raster::RasterForwardOut fout{};
  fout.rgb = render_rgb_.data();
  fout.alpha = render_alpha_.data();
  if (opts.compute_geom_alpha) {
    fout.expected_depth = render_expected_depth_.data();
    fout.median_depth = render_median_depth_.data();
  }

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
  if (!raster::rasterize_forward(cam, gpod, arena.as_scratch_allocator(), fout, nullptr, stream)) {
    const cudaError_t err = cudaPeekAtLastError();
    out_error = "evaluate_view rasterize_forward failed (uid=" + std::to_string(meta.uid) +
                ", model_id=" + std::to_string(cam.model_id) +
                ", W=" + std::to_string(cam.width) + ", H=" + std::to_string(cam.height) +
                ", N=" + std::to_string(gpod.count) +
                ", cuda=" + cudaGetErrorName(err) + ")";
    return false;
  }

  // Foreground alpha/holes & metric depth errors (from raster outputs before arena reuse)
  if (opts.compute_geom_alpha) {
    const GeomAlphaMetrics gm = compute_geom_alpha_metrics(
        batch.width, batch.height,
        render_alpha_.data(), render_expected_depth_.data(), render_median_depth_.data(),
        batch.mask_band, use_mask,
        batch.sup_w, batch.sup_h, batch.depth_u16, batch.depth_min_m, batch.depth_max_m,
        geom_accum_, stream);
    res.alpha_mean = gm.alpha_mean;
    res.hole_ratio_95 = gm.hole_ratio_95;
    res.hole_ratio_50 = gm.hole_ratio_50;
    res.has_alpha = gm.has_alpha;
    res.depth_mae_m = gm.depth_mae_m;
    res.depth_absrel = gm.depth_absrel;
    res.depth_rmse_m = gm.depth_rmse_m;
    res.depth_floater_gap_m = gm.depth_floater_gap_m;
    res.depth_valid_pixels = gm.depth_valid_pixels;
    res.has_depth = gm.has_depth;
  }

  // Raw diffuse metrics (0 EV) + photo-aligned PSNR
  compute_image_metrics(
      batch.width, batch.height,
      render_rgb_.data(), batch.rgb_chw, batch.mask_band, use_mask,
      res.raw_psnr, res.raw_ssim, res.raw_l1, stream, &res.raw_bias, &res.psnr_photo_aligned);

  const float* perceptual_rgb = render_rgb_.data();
  if (ppisp_override != nullptr && ppisp_override->active) {
    corrected_rgb_.resize(3 * hw, stream);
    dim3 block(16, 16);
    dim3 grid((batch.width + 15) / 16, (batch.height + 15) / 16);
    apply_eval_ppisp_kernel<<<grid, block, 0, stream>>>(
        batch.width, batch.height,
        ppisp_override->exposure_ev,
        ppisp_override->color_offset[0],
        ppisp_override->color_offset[1],
        ppisp_override->color_offset[2],
        render_rgb_.data(), corrected_rgb_.data());
    GSPLAT_CUDA_CHECK(cudaGetLastError());
    compute_image_metrics(
        batch.width, batch.height,
        corrected_rgb_.data(), batch.rgb_chw, batch.mask_band, use_mask,
        res.psnr, res.ssim, res.l1, stream, &res.bias, nullptr);
    perceptual_rgb = corrected_rgb_.data();
  } else {
    res.psnr = res.raw_psnr;
    res.ssim = res.raw_ssim;
    res.l1 = res.raw_l1;
    res.bias = res.raw_bias;
  }

  // Perceptual metrics on PPISP-aligned render (when active) or raw render
  if (opts.compute_flip) {
    const FlipMetrics fm = compute_ldr_flip(
        batch.width, batch.height, perceptual_rgb, batch.rgb_chw,
        batch.mask_band, use_mask, opts.flip_ppd, arena, stream);
    res.flip_mean = fm.flip_mean;
    res.flip_p95 = fm.flip_p95;
    res.has_flip = fm.has_flip;
  }

  if (opts.compute_perceptual && perceptual_.is_preflighted()) {
    PerceptualMetrics pm{};
    std::string perr;
    if (perceptual_.evaluate_checked(
            batch.width, batch.height, perceptual_rgb, batch.rgb_chw,
            batch.mask_band, use_mask, opts.perceptual_max_side, arena, pm, perr, stream)) {
      res.lpips = pm.lpips;
      res.dists = pm.dists;
      res.has_perceptual = pm.has_perceptual;
    } else {
      log::warn("Perceptual evaluation failed on view {}: {}", meta.uid, perr);
    }
  }

  return true;
}

EvalViewMetrics DiffuseEvaluator::evaluate_view(
    const CameraFrameMeta& meta,
    const FrameBatchGpu& batch,
    const GaussianModel& model,
    const SkyboxSH* skybox,
    bool use_mask,
    PhaseArena& arena,
    cudaStream_t stream,
    const EvalAppearanceOverride* ppisp_override,
    bool strip_sb,
    float sb_min_beta,
    const EvalOptions& opts) {
  EvalViewMetrics res{};
  std::string err;
  if (!evaluate_view_checked(meta, batch, model, skybox, use_mask, arena, res, err,
                             stream, ppisp_override, strip_sb, sb_min_beta, opts)) {
    log::error("{}", err);
  }
  return res;
}

bool evaluate_dataset_views_checked(
    DiffuseEvaluator& evaluator,
    FramePrefetcher& prefetcher,
    const std::vector<CameraFrameMeta>& frames,
    const std::vector<uint32_t>& eval_indices,
    const std::vector<uint32_t>& train_indices,
    const GaussianModel& model,
    const SkyboxSH* skybox,
    bool use_mask,
    bool use_exposure_correction,
    const std::vector<float>& exp_ev,
    const std::vector<float>& col_off,
    float sb_min_beta,
    const EvalOptions& opts,
    PhaseArena& arena,
    EvalSummary& summary,
    std::string& out_error,
    cudaStream_t stream,
    const std::function<void(int, int)>& on_progress,
    const std::function<bool()>& should_stop,
    bool* out_cancelled) {
  summary = EvalSummary{};
  out_error.clear();
  if (out_cancelled != nullptr) {
    *out_cancelled = false;
  }
  summary.used_ppisp_eval = use_exposure_correction && !exp_ev.empty() && !train_indices.empty();
  summary.flip_ppd = opts.flip_ppd;
  summary.perceptual_max_side = opts.perceptual_max_side;
  summary.perceptual_available = opts.compute_perceptual && evaluator.has_perceptual_weights();

  std::vector<uint8_t> is_train_frame(frames.size(), 0);
  for (uint32_t tidx : train_indices) {
    if (tidx < is_train_frame.size()) is_train_frame[tidx] = 1;
  }
  std::vector<uint32_t> sorted_all(frames.size());
  std::iota(sorted_all.begin(), sorted_all.end(), 0u);
  std::sort(sorted_all.begin(), sorted_all.end(), [&](uint32_t a, uint32_t b) {
    if (frames[a].image_path != frames[b].image_path) {
      return frames[a].image_path < frames[b].image_path;
    }
    return frames[a].uid < frames[b].uid;
  });

  double sum_psnr = 0.0, sum_ssim = 0.0, sum_l1 = 0.0, sum_bias = 0.0;
  double sum_raw_psnr = 0.0, sum_raw_ssim = 0.0, sum_raw_l1 = 0.0, sum_raw_bias = 0.0;
  double sum_pa_psnr = 0.0;
  double sum_full_psnr = 0.0, sum_full_ssim = 0.0, sum_full_bias = 0.0;
  double sum_full_flip = 0.0, sum_full_lpips = 0.0, sum_full_dists = 0.0;
  int full_flip_views = 0, full_percep_views = 0;

  double sum_flip = 0.0, sum_flip_p95 = 0.0;
  double sum_lpips = 0.0, sum_dists = 0.0;
  double sum_alpha = 0.0, sum_h95 = 0.0, sum_h50 = 0.0;
  double sum_dmae = 0.0, sum_dabs = 0.0, sum_drmse = 0.0, sum_dgap = 0.0;

  EvalOptions full_opts = opts;
  full_opts.compute_geom_alpha = false;  // Geometry & alpha do not change with SB specular lobes

  summary.per_view.reserve(eval_indices.size());
  const int total_eval_views = static_cast<int>(eval_indices.size());
  for (size_t vi = 0; vi < eval_indices.size(); ++vi) {
    if (should_stop && should_stop()) {
      if (out_cancelled != nullptr) {
        *out_cancelled = true;
      }
      summary = EvalSummary{};
      out_error.clear();
      return false;
    }
    const uint32_t idx = eval_indices[vi];
    if (idx >= frames.size()) continue;
    FrameBatchGpu batch{};
    std::string ferr;
    if (!prefetcher.fetch_frame(idx, batch, ferr, stream)) {
      out_error = "evaluate fetch_frame failed: " + ferr;
      return false;
    }

    EvalAppearanceOverride ov{};
    if (summary.used_ppisp_eval) {
      ov = interpolate_eval_appearance_with_sorted(
          idx, frames, is_train_frame, sorted_all, exp_ev, col_off);
    }

    EvalViewMetrics m{};
    if (!evaluator.evaluate_view_checked(
            frames[idx], batch, model, skybox, use_mask, arena, m, out_error, stream,
            ov.active ? &ov : nullptr, /*strip_sb=*/true, sb_min_beta, opts)) {
      return false;
    }

    sum_psnr += m.psnr;
    sum_ssim += m.ssim;
    sum_l1 += m.l1;
    sum_bias += m.bias;
    sum_raw_psnr += m.raw_psnr;
    sum_raw_ssim += m.raw_ssim;
    sum_raw_l1 += m.raw_l1;
    sum_raw_bias += m.raw_bias;
    sum_pa_psnr += m.psnr_photo_aligned;

    if (m.has_flip) {
      sum_flip += m.flip_mean;
      sum_flip_p95 += m.flip_p95;
      ++summary.num_flip_views;
    }
    if (m.has_perceptual) {
      sum_lpips += m.lpips;
      sum_dists += m.dists;
      ++summary.num_perceptual_views;
    }
    if (m.has_alpha) {
      sum_alpha += m.alpha_mean;
      sum_h95 += m.hole_ratio_95;
      sum_h50 += m.hole_ratio_50;
      ++summary.num_alpha_views;
    }
    if (m.has_depth) {
      sum_dmae += m.depth_mae_m;
      sum_dabs += m.depth_absrel;
      sum_drmse += m.depth_rmse_m;
      sum_dgap += m.depth_floater_gap_m;
      ++summary.num_depth_views;
    }

    if (model.num_sb_lobes > 0) {
      if (should_stop && should_stop()) {
        if (out_cancelled != nullptr) {
          *out_cancelled = true;
        }
        summary = EvalSummary{};
        out_error.clear();
        return false;
      }
      EvalViewMetrics mf{};
      if (!evaluator.evaluate_view_checked(
              frames[idx], batch, model, skybox, use_mask, arena, mf, out_error, stream,
              ov.active ? &ov : nullptr, /*strip_sb=*/false, sb_min_beta, full_opts)) {
        return false;
      }
      sum_full_psnr += mf.psnr;
      sum_full_ssim += mf.ssim;
      sum_full_bias += mf.bias;
      if (mf.has_flip) {
        sum_full_flip += mf.flip_mean;
        ++full_flip_views;
      }
      if (mf.has_perceptual) {
        sum_full_lpips += mf.lpips;
        sum_full_dists += mf.dists;
        ++full_percep_views;
      }
    }

    summary.per_view.push_back(m);
    if (on_progress) {
      on_progress(static_cast<int>(vi + 1), total_eval_views);
    }
  }

  summary.num_views = int(summary.per_view.size());
  if (summary.num_views > 0) {
    const double n = double(summary.num_views);
    summary.mean_psnr = float(sum_psnr / n);
    summary.mean_ssim = float(sum_ssim / n);
    summary.mean_l1 = float(sum_l1 / n);
    summary.mean_bias = float(sum_bias / n);
    summary.mean_raw_psnr = float(sum_raw_psnr / n);
    summary.mean_raw_ssim = float(sum_raw_ssim / n);
    summary.mean_raw_l1 = float(sum_raw_l1 / n);
    summary.mean_raw_bias = float(sum_raw_bias / n);
    summary.mean_psnr_photo_aligned = float(sum_pa_psnr / n);
    if (model.num_sb_lobes > 0) {
      summary.mean_full_psnr = float(sum_full_psnr / n);
      summary.mean_full_ssim = float(sum_full_ssim / n);
      summary.mean_full_bias = float(sum_full_bias / n);
      if (full_flip_views > 0) summary.mean_full_flip = float(sum_full_flip / full_flip_views);
      if (full_percep_views > 0) {
        summary.mean_full_lpips = float(sum_full_lpips / full_percep_views);
        summary.mean_full_dists = float(sum_full_dists / full_percep_views);
      }
    }
  }
  if (summary.num_flip_views > 0) {
    summary.mean_flip = float(sum_flip / summary.num_flip_views);
    summary.mean_flip_p95 = float(sum_flip_p95 / summary.num_flip_views);
  }
  if (summary.num_perceptual_views > 0) {
    summary.mean_lpips = float(sum_lpips / summary.num_perceptual_views);
    summary.mean_dists = float(sum_dists / summary.num_perceptual_views);
  }
  if (summary.num_alpha_views > 0) {
    summary.mean_alpha = float(sum_alpha / summary.num_alpha_views);
    summary.mean_hole_ratio_95 = float(sum_h95 / summary.num_alpha_views);
    summary.mean_hole_ratio_50 = float(sum_h50 / summary.num_alpha_views);
  }
  if (summary.num_depth_views > 0) {
    summary.mean_depth_mae_m = float(sum_dmae / summary.num_depth_views);
    summary.mean_depth_absrel = float(sum_dabs / summary.num_depth_views);
    summary.mean_depth_rmse_m = float(sum_drmse / summary.num_depth_views);
    summary.mean_depth_floater_gap_m = float(sum_dgap / summary.num_depth_views);
  }

  return true;
}

}  // namespace geosun::splat
