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

__device__ __forceinline__ bool decode_depth_u16(
    uint16_t q, float d_min, float d_max, float& out_d) {
  if (q < 1311u || d_max <= d_min || d_max <= 0.0f) return false;
  float u = float(q) / 65535.0f;
  float t = clampf((u - 0.02f) / 0.98f, 0.0f, 1.0f);
  out_d = d_min + t * (d_max - d_min);
  return true;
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

__global__ void geometry_loss_kernel(
    int iter,
    int W, int H,
    int sup_W, int sup_H,
    float d_min, float d_max,
    GeometryLossConfig cfg,
    const float* __restrict__ alpha,
    const float* __restrict__ expected_depth,
    const float* __restrict__ depth_m2,
    const float* __restrict__ normal_cam,
    const uint8_t* __restrict__ mask_band,
    const uint16_t* __restrict__ depth_u16,
    const uint16_t* __restrict__ normal_oct16,
    float* __restrict__ v_alpha,
    float* __restrict__ v_depth_coupled,
    float* __restrict__ v_depth_value_only,
    float* __restrict__ v_depth_m2,
    float* __restrict__ v_normal_cam_value_only,
    float* __restrict__ behind_surface_limit,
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
    const float inv_hw = 1.0f / float(hw);

    float v_dc = 0.0f;
    float v_dv = 0.0f;
    float v_dm2 = 0.0f;
    float v_n0 = 0.0f, v_n1 = 0.0f, v_n2 = 0.0f;
    float bk_lim = 0.0f;
    bool boundary_deadzone = false;

    uint8_t band = (cfg.use_mask && mask_band) ? mask_band[idx] : static_cast<uint8_t>(MaskBand::Solid);
    bool is_ignore = (band == static_cast<uint8_t>(MaskBand::Ignore));
    bool is_sky = (band == static_cast<uint8_t>(MaskBand::Sky));
    bool is_solid = (band == static_cast<uint8_t>(MaskBand::Solid));

    float a = alpha ? alpha[idx] : 1.0f;
    float ed = expected_depth ? expected_depth[idx] : 0.0f;

    int sx = (sup_W > 0) ? min(sup_W - 1, (x * sup_W) / W) : 0;
    int sy = (sup_H > 0) ? min(sup_H - 1, (y * sup_H) / H) : 0;

    // (a) Metric ray depth + boundary deadzone + free_space + behind_surface firewall
    if (!is_ignore && !is_sky && cfg.use_depth_loss && cfg.depth_loss_weight > 0.0f &&
        depth_u16 && sup_W > 0 && sup_H > 0) {
      float d_gt = 0.0f;
      if (decode_depth_u16(depth_u16[sy * sup_W + sx], d_min, d_max, d_gt)) {
        // Inspect 3x3 supervision neighborhood for boundary deadzone & d_max anchor.
        float d_max_nbr = d_gt;
        float edge_tol = fmaxf(0.05f, 0.05f * d_gt);
        for (int oy = -1; oy <= 1; ++oy) {
          int ny = sy + oy;
          if (ny < 0 || ny >= sup_H) {
            boundary_deadzone = true;
            continue;
          }
          for (int ox = -1; ox <= 1; ++ox) {
            int nx = sx + ox;
            if (nx < 0 || nx >= sup_W) {
              boundary_deadzone = true;
              continue;
            }
            float d_n = 0.0f;
            if (!decode_depth_u16(depth_u16[ny * sup_W + nx], d_min, d_max, d_n)) {
              boundary_deadzone = true;
            } else {
              d_max_nbr = fmaxf(d_max_nbr, d_n);
              if (fabsf(d_n - d_gt) > edge_tol) {
                boundary_deadzone = true;
              }
            }
          }
        }

        // Tightened behind_surface tolerance anchored to d_prior & neighborhood d_max.
        float bk_prior = d_gt + fmaxf(0.08f, 0.05f * d_gt);
        float bk_nbr = d_max_nbr + fmaxf(0.06f, 0.035f * d_max_nbr);
        bk_lim = fmaxf(bk_prior, bk_nbr);

        if (a > 0.05f) {
          float a_safe = fmaxf(a, 1e-4f);
          float d_pred = ed / a_safe;

          // Boundary-deadzone Huber metric ray depth
          if (!boundary_deadzone) {
            float err = d_pred - d_gt;
            float delta = fmaxf(0.05f, 0.02f * d_gt);
            float abs_err = fabsf(err);
            float w_d = cfg.depth_loss_weight * inv_hw;
            float huber_val = (abs_err <= delta) ? (0.5f * err * err) : (delta * (abs_err - 0.5f * delta));
            float huber_grad = (abs_err <= delta) ? err : (delta * (err >= 0.0f ? 1.0f : -1.0f));
            l_depth += w_d * huber_val;

            float g_dpred = w_d * huber_grad;
            if (cfg.value_only_geometry_grad) {
              v_dv += g_dpred / a_safe;
            } else {
              v_dc += g_dpred / a_safe;
              if (v_alpha) v_alpha[idx] += -g_dpred * (d_pred / a_safe);
            }
          }

          // Free-space penalty: foreground floater strictly in front of d_gt - front_tol
          float front_tol = fmaxf(0.05f, 0.03f * d_gt);
          float front_viol = (d_gt - front_tol) - d_pred;
          if (front_viol > 0.0f && cfg.free_space_weight > 0.0f) {
            float w_fs = cfg.free_space_weight * cfg.depth_loss_weight * inv_hw;
            l_fs += w_fs * front_viol;
            if (cfg.value_only_geometry_grad) {
              v_dv += -w_fs / a_safe;
            } else {
              v_dc += -w_fs / a_safe;
              if (v_alpha) v_alpha[idx] += w_fs * (d_pred / a_safe);
            }
          }

          // Tightened behind_surface firewall: front_seal_min_scale = 0.50 opacity seal boost
          if (is_solid && d_pred > bk_lim && a < 0.98f && cfg.behind_surface_weight > 0.0f) {
            float seal_scale = fmaxf(cfg.front_seal_min_scale, 0.50f);
            float deficit = 1.0f - a;
            float w_seal = seal_scale * cfg.behind_surface_weight * inv_hw;
            l_fs += 0.5f * w_seal * deficit * deficit;
            if (v_alpha) {
              v_alpha[idx] += -w_seal * deficit;
            }
          }
        }
      }
    }

    // (c) OpenCV camera-space normal loss (value-only gradient into v_normal_cam_value_only)
    if (!is_ignore && !is_sky && cfg.use_normal_loss && cfg.normal_loss_weight > 0.0f &&
        normal_cam && normal_oct16 && sup_W > 0 && sup_H > 0 && a > 0.05f) {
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
          float w_n = cfg.normal_loss_weight * inv_hw;
          l_norm = w_n * (1.0f - dot_ng);

          // d(1 - dot(n_hat, g)) / d(p) = -(g - dot(n_hat, g) * n_hat) / ||p||
          v_n0 = -w_n * (gx - dot_ng * nx) * inv_len;
          v_n1 = -w_n * (gy - dot_ng * ny) * inv_len;
          v_n2 = -w_n * (gz - dot_ng * nz) * inv_len;
        }
      }
    }

    // (d) Lightweight dimensionless depth distortion:
    //   D_dimless = (depth_m2 * alpha - expected_depth^2) / (expected_depth^2 + 1e-4 * alpha^2)
    // Coupled gradients go into v_expected_depth_coupled, v_depth_m2, and v_alpha.
    if (!is_ignore && !is_sky && cfg.depth_distortion_weight > 0.0f &&
        depth_m2 && expected_depth && a > 0.05f && ed > 1e-3f) {
      float m2 = depth_m2[idx];
      float num = fmaxf(0.0f, m2 * a - ed * ed);
      float den = ed * ed + 1e-4f * a * a;
      float ratio = num / den;
      float w_dist = cfg.depth_distortion_weight * inv_hw;
      l_dist = w_dist * ratio;

      if (num > 0.0f) {
        v_dm2 += w_dist * (a / den);
        // d(num/den)/d(ed) = (-2*ed*den - num*(2*ed)) / den^2 = -2*ed*(den + num)/den^2
        float inv_den2 = 1.0f / (den * den);
        v_dc += w_dist * (-2.0f * ed * (den + num) * inv_den2);
        // d(num/den)/d(a) = (m2*den - num*(2e-4*a)) / den^2
        if (v_alpha) {
          v_alpha[idx] += w_dist * ((m2 * den - num * (2e-4f * a)) * inv_den2);
        }
      }
    }

    const bool emit_behind =
        is_solid && !boundary_deadzone && (a >= 0.85f) && (iter >= cfg.behind_start_iter);
    if (behind_surface_limit) behind_surface_limit[idx] = emit_behind ? bk_lim : 0.0f;
    if (v_depth_coupled) v_depth_coupled[idx] = v_dc;
    if (v_depth_value_only) v_depth_value_only[idx] = v_dv;
    if (v_depth_m2) v_depth_m2[idx] = v_dm2;
    if (v_normal_cam_value_only) {
      v_normal_cam_value_only[0 * hw + idx] = v_n0;
      v_normal_cam_value_only[1 * hw + idx] = v_n1;
      v_normal_cam_value_only[2 * hw + idx] = v_n2;
    }
  }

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
  if (tid == 0 && scalar_accum) {
    for (int k = 0; k < 4; ++k) {
      if (s_l[k][0] != 0.0f) atomicAdd(&scalar_accum[k], s_l[k][0]);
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
      cfg,
      in.alpha, in.expected_depth, in.depth_m2, in.normal_cam,
      in.mask_band, in.depth_u16, in.normal_oct16,
      out.v_alpha, out.v_expected_depth_coupled, out.v_expected_depth_value_only,
      out.v_depth_m2, out.v_normal_cam_value_only, out.behind_surface_limit,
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
