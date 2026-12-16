/* Copyright (c) 2026 Geosun. All rights reserved. */

#include "engine/losses/grazing_surfel_prior.hpp"

#include "base/cuda_check.hpp"

#include <cub/cub.cuh>
#include <algorithm>
#include <cmath>
#include <vector>

namespace geosun::splat {
namespace {

constexpr float kSbBeta = 6.931471805599453f;  // 10 * ln(2)

__device__ __forceinline__ float sb_softplus(float x, float& d_out_dx) {
  float z = x * kSbBeta;
  if (z > 20.0f) {
    d_out_dx = 1.0f;
    return x;
  }
  float ez = expf(z);
  d_out_dx = ez / (1.0f + ez);
  return log1pf(ez) / kSbBeta;
}

__device__ __forceinline__ uint64_t hash_cell_3d(int32_t ix, int32_t iy, int32_t iz) {
  // SplitMix64-mixed 21-bit signed cell coords into deterministic 64-bit key.
  uint64_t x = static_cast<uint64_t>(ix + (1 << 20)) & 0x1FFFFFULL;
  uint64_t y = static_cast<uint64_t>(iy + (1 << 20)) & 0x1FFFFFULL;
  uint64_t z = static_cast<uint64_t>(iz + (1 << 20)) & 0x1FFFFFULL;
  return (x << 42) | (y << 21) | z;
}

__global__ void compute_cell_keys_kernel(
    int n, float inv_cell, const float* __restrict__ means,
    uint64_t* __restrict__ keys, int* __restrict__ indices) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float px = means[i * 3 + 0];
  float py = means[i * 3 + 1];
  float pz = means[i * 3 + 2];
  int32_t ix = int32_t(floorf(px * inv_cell));
  int32_t iy = int32_t(floorf(py * inv_cell));
  int32_t iz = int32_t(floorf(pz * inv_cell));
  keys[i] = hash_cell_3d(ix, iy, iz);
  indices[i] = i;
}

__device__ __forceinline__ int lower_bound_u64(const uint64_t* arr, int n, uint64_t key) {
  int lo = 0, hi = n;
  while (lo < hi) {
    int mid = lo + ((hi - lo) >> 1);
    if (arr[mid] < key) lo = mid + 1;
    else hi = mid;
  }
  return lo;
}

__device__ __forceinline__ void jacobi_smallest_eigen_3x3(
    float m00, float m01, float m02, float m11, float m12, float m22,
    float& l0, float& l1, float& l2, float n_out[3]) {
  float A[3][3] = {{m00, m01, m02}, {m01, m11, m12}, {m02, m12, m22}};
  float V[3][3] = {{1, 0, 0}, {0, 1, 0}, {0, 0, 1}};

  for (int sweep = 0; sweep < 6; ++sweep) {
    for (int p = 0; p < 2; ++p) {
      for (int q = p + 1; q < 3; ++q) {
        float apq = A[p][q];
        if (fabsf(apq) < 1e-10f) continue;
        float tau = (A[q][q] - A[p][p]) / (2.0f * apq);
        float t = (tau >= 0.0f) ? (1.0f / (tau + sqrtf(1.0f + tau * tau)))
                                : (-1.0f / (-tau + sqrtf(1.0f + tau * tau)));
        float c = rsqrtf(1.0f + t * t);
        float s = t * c;
        float app = A[p][p] - t * apq;
        float aqq = A[q][q] + t * apq;
        A[p][p] = app;
        A[q][q] = aqq;
        A[p][q] = 0.0f;
        A[q][p] = 0.0f;
        for (int r = 0; r < 3; ++r) {
          if (r != p && r != q) {
            float arp = A[r][p];
            float arq = A[r][q];
            A[r][p] = A[p][r] = c * arp - s * arq;
            A[r][q] = A[q][r] = s * arp + c * arq;
          }
          float vrp = V[r][p];
          float vrq = V[r][q];
          V[r][p] = c * vrp - s * vrq;
          V[r][q] = s * vrp + c * vrq;
        }
      }
    }
  }

  float e[3] = {A[0][0], A[1][1], A[2][2]};
  int ord[3] = {0, 1, 2};
  if (e[ord[1]] < e[ord[0]]) { int tmp = ord[0]; ord[0] = ord[1]; ord[1] = tmp; }
  if (e[ord[2]] < e[ord[1]]) { int tmp = ord[1]; ord[1] = ord[2]; ord[2] = tmp; }
  if (e[ord[1]] < e[ord[0]]) { int tmp = ord[0]; ord[0] = ord[1]; ord[1] = tmp; }

  l0 = e[ord[0]];
  l1 = e[ord[1]];
  l2 = e[ord[2]];
  int k0 = ord[0];
  n_out[0] = V[0][k0];
  n_out[1] = V[1][k0];
  n_out[2] = V[2][k0];
}

__global__ void build_planar_surfels_kernel(
    int n, float radius_m, float inv_cell,
    const float* __restrict__ means,
    const uint64_t* __restrict__ sorted_keys,
    const int* __restrict__ sorted_indices,
    uint8_t* __restrict__ has_surfel,
    float* __restrict__ surfel_anchors,
    float* __restrict__ surfel_normals) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;

  float px = means[i * 3 + 0];
  float py = means[i * 3 + 1];
  float pz = means[i * 3 + 2];
  int32_t cx = int32_t(floorf(px * inv_cell));
  int32_t cy = int32_t(floorf(py * inv_cell));
  int32_t cz = int32_t(floorf(pz * inv_cell));

  const float r2 = radius_m * radius_m;
  float sx = 0.0f, sy = 0.0f, sz = 0.0f;
  float sxx = 0.0f, sxy = 0.0f, sxz = 0.0f, syy = 0.0f, syz = 0.0f, szz = 0.0f;
  int cnt = 0;

  constexpr int kMaxNbr = 128;
  auto visit_cell = [&](int32_t cell_x, int32_t cell_y, int32_t cell_z) {
    if (cnt >= kMaxNbr) return;
    uint64_t key = hash_cell_3d(cell_x, cell_y, cell_z);
    int pos = lower_bound_u64(sorted_keys, n, key);
    while (pos < n && sorted_keys[pos] == key && cnt < kMaxNbr) {
      int j = sorted_indices[pos++];
      float ddx = means[j * 3 + 0] - px;
      float ddy = means[j * 3 + 1] - py;
      float ddz = means[j * 3 + 2] - pz;
      if (ddx * ddx + ddy * ddy + ddz * ddz <= r2) {
        sx += ddx; sy += ddy; sz += ddz;
        sxx += ddx * ddx; sxy += ddx * ddy; sxz += ddx * ddz;
        syy += ddy * ddy; syz += ddy * ddz; szz += ddz * ddz;
        ++cnt;
      }
    }
  };

  visit_cell(cx, cy, cz);
  for (int dz = -1; dz <= 1 && cnt < kMaxNbr; ++dz) {
    for (int dy = -1; dy <= 1 && cnt < kMaxNbr; ++dy) {
      for (int dx = -1; dx <= 1 && cnt < kMaxNbr; ++dx) {
        if (dx == 0 && dy == 0 && dz == 0) continue;
        visit_cell(cx + dx, cy + dy, cz + dz);
      }
    }
  }

  if (cnt >= 6) {
    float inv_c = 1.0f / float(cnt);
    float mx = sx * inv_c, my = sy * inv_c, mz = sz * inv_c;
    float c00 = sxx * inv_c - mx * mx;
    float c01 = sxy * inv_c - mx * my;
    float c02 = sxz * inv_c - mx * mz;
    float c11 = syy * inv_c - my * my;
    float c12 = syz * inv_c - my * mz;
    float c22 = szz * inv_c - mz * mz;

    float l0, l1, l2, norm[3];
    jacobi_smallest_eigen_3x3(c00, c01, c02, c11, c12, c22, l0, l1, l2, norm);

    if (l1 > 1e-8f && l0 / l1 < 0.15f) {
      has_surfel[i] = 1;
      surfel_anchors[i * 3 + 0] = px + mx;
      surfel_anchors[i * 3 + 1] = py + my;
      surfel_anchors[i * 3 + 2] = pz + mz;
      surfel_normals[i * 3 + 0] = norm[0];
      surfel_normals[i * 3 + 1] = norm[1];
      surfel_normals[i * 3 + 2] = norm[2];
      return;
    }
  }

  has_surfel[i] = 0;
  surfel_anchors[i * 3 + 0] = px;
  surfel_anchors[i * 3 + 1] = py;
  surfel_anchors[i * 3 + 2] = pz;
  surfel_normals[i * 3 + 0] = 0.0f;
  surfel_normals[i * 3 + 1] = 0.0f;
  surfel_normals[i * 3 + 2] = 1.0f;
}

__global__ void gather_surfels_kernel(
    int new_count,
    const int* __restrict__ new_to_old,
    const uint8_t* __restrict__ old_has,
    const float* __restrict__ old_anchors,
    const float* __restrict__ old_normals,
    uint8_t* __restrict__ new_has,
    float* __restrict__ new_anchors,
    float* __restrict__ new_normals) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= new_count) return;
  int src = new_to_old[i];
  if (src >= 0) {
    new_has[i] = old_has[src];
    for (int k = 0; k < 3; ++k) {
      new_anchors[i * 3 + k] = old_anchors[src * 3 + k];
      new_normals[i * 3 + k] = old_normals[src * 3 + k];
    }
  } else {
    new_has[i] = 0;
    for (int k = 0; k < 3; ++k) {
      new_anchors[i * 3 + k] = 0.0f;
      new_normals[i * 3 + k] = 0.0f;
    }
  }
}

__device__ __forceinline__ void quat_basis_column(
    float w, float x, float y, float z, int col, float out[3]) {
  if (col == 0) {
    out[0] = 1.0f - 2.0f * (y * y + z * z);
    out[1] = 2.0f * (x * y + w * z);
    out[2] = 2.0f * (x * z - w * y);
  } else if (col == 1) {
    out[0] = 2.0f * (x * y - w * z);
    out[1] = 1.0f - 2.0f * (x * x + z * z);
    out[2] = 2.0f * (y * z + w * x);
  } else {
    out[0] = 2.0f * (x * z + w * y);
    out[1] = 2.0f * (y * z - w * x);
    out[2] = 1.0f - 2.0f * (x * x + y * y);
  }
}

__device__ __forceinline__ void vjp_quat_basis_column(
    float w, float x, float y, float z, int col, const float v_out[3], float v_q[4]) {
  if (col == 0) {
    // out = [1 - 2(yy+zz), 2(xy+wz), 2(xz-wy)]
    v_q[0] += 2.0f * (v_out[1] * z - v_out[2] * y);
    v_q[1] += 2.0f * (v_out[1] * y + v_out[2] * z);
    v_q[2] += 2.0f * (-2.0f * v_out[0] * y + v_out[1] * x - v_out[2] * w);
    v_q[3] += 2.0f * (-2.0f * v_out[0] * z + v_out[1] * w + v_out[2] * x);
  } else if (col == 1) {
    // out = [2(xy-wz), 1 - 2(xx+zz), 2(yz+wx)]
    v_q[0] += 2.0f * (-v_out[0] * z + v_out[2] * x);
    v_q[1] += 2.0f * (v_out[0] * y - 2.0f * v_out[1] * x + v_out[2] * w);
    v_q[2] += 2.0f * (v_out[0] * x + v_out[2] * z);
    v_q[3] += 2.0f * (-v_out[0] * w - 2.0f * v_out[1] * z + v_out[2] * y);
  } else {
    // out = [2(xz+wy), 2(yz-wx), 1 - 2(xx+yy)]
    v_q[0] += 2.0f * (v_out[0] * y - v_out[1] * x);
    v_q[1] += 2.0f * (v_out[0] * z - v_out[1] * w - 2.0f * v_out[2] * x);
    v_q[2] += 2.0f * (v_out[0] * w + v_out[1] * z - 2.0f * v_out[2] * y);
    v_q[3] += 2.0f * (v_out[0] * x + v_out[1] * y);
  }
}

__global__ void splat_regularizers_kernel(
    int N,
    int iter,
    SplatRegularizerConfig cfg,
    float cam_x, float cam_y, float cam_z,
    OrientedCropBox box,
    const float* __restrict__ means,
    const float* __restrict__ quats,
    const float* __restrict__ log_scales,
    const float* __restrict__ logit_opacities,
    const float* __restrict__ sh0,
    const float* __restrict__ sb_lobes,
    const uint8_t* __restrict__ free_mask,
    const float* __restrict__ max_screen_share_accum,
    const float* __restrict__ frame_screen_share,
    const float* __restrict__ behind_distrust_accum,
    const float* __restrict__ splat_weight_accum,
    const uint8_t* __restrict__ splat_touched,
    const uint8_t* __restrict__ has_surfel,
    const float* __restrict__ surfel_anchors,
    const float* __restrict__ surfel_normals,
    float* __restrict__ v_means,
    float* __restrict__ v_quats,
    float* __restrict__ v_log_scales,
    float* __restrict__ v_logit_opacities,
    float* __restrict__ v_sh0,
    float* __restrict__ v_sb_lobes,
    float* __restrict__ scalar_accum) {
  __shared__ float s_reg[3][256];
  int tid = threadIdx.x;
  int i = blockIdx.x * blockDim.x + threadIdx.x;

  float l_surfel = 0.0f;
  float l_geom = 0.0f;
  float l_sb = 0.0f;

  if (i < N && (!free_mask || free_mask[i] == 0)) {
    const bool is_touched = (splat_touched == nullptr) || (splat_touched[i] != 0);
    const float share = frame_screen_share
        ? frame_screen_share[i]
        : (max_screen_share_accum ? max_screen_share_accum[i] : 0.0f);

    if (is_touched || share > cfg.max_screen_share) {
      const float inv_n = 1.0f / float(max(N, 1));

      float mx = means[i * 3 + 0];
      float my = means[i * 3 + 1];
      float mz = means[i * 3 + 2];

      float ls[3] = {log_scales[i * 3 + 0], log_scales[i * 3 + 1], log_scales[i * 3 + 2]};
      float s[3] = {expf(fminf(ls[0], 10.0f)), expf(fminf(ls[1], 10.0f)), expf(fminf(ls[2], 10.0f))};

      float lop = logit_opacities[i];
      float op = 1.0f / (1.0f + expf(-lop));
      float dop_dlop = op * (1.0f - op);

      // 1. Scale, opacity, effective rank (erank < 2 needle penalty), DC, screen-share hinge
      if (is_touched) {
        if (cfg.opacity_reg > 0.0f) {
          float w_op = cfg.opacity_reg * inv_n;
          l_geom += w_op * op;
          if (v_logit_opacities) v_logit_opacities[i] += w_op * dop_dlop;
        }

        if (cfg.scale_reg > 0.0f) {
          float w_sc = (cfg.scale_reg / 3.0f) * inv_n;
          for (int k = 0; k < 3; ++k) {
            l_geom += w_sc * s[k];
            if (v_log_scales) v_log_scales[i * 3 + k] += w_sc * s[k];
          }
        }

        if (cfg.erank_reg > 0.0f) {
          float s2[3] = {s[0] * s[0], s[1] * s[1], s[2] * s[2]};
          float sum_s2 = s2[0] + s2[1] + s2[2] + 1e-12f;
          float p[3] = {s2[0] / sum_s2, s2[1] / sum_s2, s2[2] / sum_s2};
          float H = 0.0f;
          float lp[3];
          for (int k = 0; k < 3; ++k) {
            lp[k] = logf(fmaxf(p[k], 1e-12f));
            H -= p[k] * lp[k];
          }
          float erank = expf(H);
          float deficit = fmaxf(0.0f, 2.0f - erank);
          if (deficit > 0.0f) {
            float w_er = cfg.erank_reg * inv_n;
            l_geom += w_er * deficit * deficit;
            float dL_derank = -2.0f * w_er * deficit;
            if (v_log_scales) {
              for (int k = 0; k < 3; ++k) {
                float derank_dlsk = 2.0f * erank * p[k] * (-lp[k] - H);
                v_log_scales[i * 3 + k] += dL_derank * derank_dlsk;
              }
            }
          }
        }

        if (cfg.dc_reg > 0.0f && sh0 && v_sh0) {
          float w_dc = cfg.dc_reg * inv_n;
          for (int c = 0; c < 3; ++c) {
            float v = sh0[i * 3 + c];
            l_geom += 0.5f * w_dc * v * v;
            v_sh0[i * 3 + c] += w_dc * v;
          }
        }
      }

      if ((frame_screen_share || max_screen_share_accum) && cfg.max_screen_share_weight > 0.0f) {
        float excess = fmaxf(0.0f, share - cfg.max_screen_share);
        if (excess > 0.0f) {
          float w_sh = cfg.max_screen_share_weight * inv_n;
          l_geom += 0.5f * w_sh * excess * excess;
          if (v_log_scales) {
            for (int k = 0; k < 3; ++k) {
              v_log_scales[i * 3 + k] += w_sh * excess;
            }
          }
        }
      }

      // Outside-cropbox soft containment penalty
      if (cfg.crop_to_cropbox && box.enabled && cfg.cropbox_loss_weight > 0.0f && v_means) {
        float rel[3] = {mx - box.center[0], my - box.center[1], mz - box.center[2]};
        for (int ax = 0; ax < 3; ++ax) {
          float proj = box.R_world_to_box[ax * 3 + 0] * rel[0] +
                       box.R_world_to_box[ax * 3 + 1] * rel[1] +
                       box.R_world_to_box[ax * 3 + 2] * rel[2];
          float exc = fabsf(proj) - box.half_extent[ax];
          if (exc > 0.0f) {
            float w_cb = cfg.cropbox_loss_weight * inv_n;
            l_geom += 0.5f * w_cb * exc * exc;
            float g_proj = w_cb * exc * (proj >= 0.0f ? 1.0f : -1.0f);
            v_means[i * 3 + 0] += g_proj * box.R_world_to_box[ax * 3 + 0];
            v_means[i * 3 + 1] += g_proj * box.R_world_to_box[ax * 3 + 1];
            v_means[i * 3 + 2] += g_proj * box.R_world_to_box[ax * 3 + 2];
          }
        }
      }

      // 2. GrazingSurfelPrior (0.25 m planar LAS surfels):
      //    grazing 4-term + front_thick_scale=0.35 full-angle thickness/normal alignment
      //    with 4 mm floor & free-space trust guard.
      if (is_touched && cfg.use_surfel_prior && cfg.grazing_weight > 0.0f && quats) {
      // Free-space trust guard: skip surfel enforcement if behind-surface distrust is high.
      float distrust_ratio = 0.0f;
      if (behind_distrust_accum && splat_weight_accum && splat_weight_accum[i] > 1e-4f) {
        distrust_ratio = behind_distrust_accum[i] / splat_weight_accum[i];
      }

      if (distrust_ratio <= cfg.free_space_trust_thresh) {
        int k_min = (s[0] <= s[1] && s[0] <= s[2]) ? 0 : ((s[1] <= s[2]) ? 1 : 2);
        int k_max = (s[0] >= s[1] && s[0] >= s[2]) ? 0 : ((s[1] >= s[2]) ? 1 : 2);

        float qw = quats[i * 4 + 0], qx = quats[i * 4 + 1], qy = quats[i * 4 + 2], qz = quats[i * 4 + 3];
        float inv_qn = rsqrtf(qw * qw + qx * qx + qy * qy + qz * qz + 1e-12f);
        qw *= inv_qn; qx *= inv_qn; qy *= inv_qn; qz *= inv_qn;

        float n_i[3];
        quat_basis_column(qw, qx, qy, qz, k_min, n_i);

        float vx = cam_x - mx, vy = cam_y - my, vz = cam_z - mz;
        float inv_v = rsqrtf(vx * vx + vy * vy + vz * vz + 1e-12f);
        float cos_view = fabsf((vx * n_i[0] + vy * n_i[1] + vz * n_i[2]) * inv_v);
        bool is_grazing = (cos_view < cfg.grazing_cos_thresh);
        float angle_scale = is_grazing ? 1.0f : cfg.front_thick_scale;

        float w_base = cfg.grazing_weight * inv_n;

        // Term 1: Normal-axis thickness with 4 mm safety floor (Cauchy scale normalization)
        float s_min = s[k_min];
        float thick_excess = fmaxf(0.0f, s_min - cfg.thickness_floor_m);
        if (thick_excess > 0.0f && s[k_max] > cfg.thickness_floor_m) {
          constexpr float kTauN = 0.10f;
          float w_t = w_base * angle_scale;
          float u_t = thick_excess / kTauN;
          l_surfel += 0.5f * w_t * log1pf(u_t * u_t);
          if (v_log_scales) {
            v_log_scales[i * 3 + k_min] +=
                w_t * (thick_excess / (kTauN * kTauN + thick_excess * thick_excess)) * s_min;
          }
        }

        // Terms 2 & 3: Local 0.25 m planar LAS surfel normal alignment & planar offset
        if (has_surfel && has_surfel[i] != 0 && surfel_normals && surfel_anchors) {
          float ns[3] = {surfel_normals[i * 3 + 0], surfel_normals[i * 3 + 1], surfel_normals[i * 3 + 2]};
          float dot_ns = n_i[0] * ns[0] + n_i[1] * ns[1] + n_i[2] * ns[2];
          float sign_ns = (dot_ns >= 0.0f) ? 1.0f : -1.0f;
          float align_err = 1.0f - fabsf(dot_ns);
          float w_n = w_base * angle_scale;
          l_surfel += w_n * align_err;
          if (v_quats) {
            float v_ni[3] = {-w_n * sign_ns * ns[0], -w_n * sign_ns * ns[1], -w_n * sign_ns * ns[2]};
            float v_q_norm[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            vjp_quat_basis_column(qw, qx, qy, qz, k_min, v_ni, v_q_norm);
            float dot_qv = v_q_norm[0] * qw + v_q_norm[1] * qx + v_q_norm[2] * qy + v_q_norm[3] * qz;
            v_quats[i * 4 + 0] += (v_q_norm[0] - dot_qv * qw) * inv_qn;
            v_quats[i * 4 + 1] += (v_q_norm[1] - dot_qv * qx) * inv_qn;
            v_quats[i * 4 + 2] += (v_q_norm[2] - dot_qv * qy) * inv_qn;
            v_quats[i * 4 + 3] += (v_q_norm[3] - dot_qv * qz) * inv_qn;
          }

          if (is_grazing && v_means) {
            constexpr float kTauP = 0.10f;
            float ax = surfel_anchors[i * 3 + 0];
            float ay = surfel_anchors[i * 3 + 1];
            float az = surfel_anchors[i * 3 + 2];
            float plane_d = (mx - ax) * ns[0] + (my - ay) * ns[1] + (mz - az) * ns[2];
            float u_p = plane_d / kTauP;
            l_surfel += 0.5f * w_base * log1pf(u_p * u_p);
            float g_p = w_base * (plane_d / (kTauP * kTauP + plane_d * plane_d));
            v_means[i * 3 + 0] += g_p * ns[0];
            v_means[i * 3 + 1] += g_p * ns[1];
            v_means[i * 3 + 2] += g_p * ns[2];
          }
        }

        // Term 4: Grazing tangent extent / opacity anti-blinds guard
        if (is_grazing) {
          float tang_excess = fmaxf(0.0f, s[k_max] - cfg.surfel_radius_m);
          if (tang_excess > 0.0f) {
            constexpr float kTauT = 0.20f;
            float u_g = tang_excess / kTauT;
            l_surfel += 0.5f * w_base * log1pf(u_g * u_g);
            if (v_log_scales) {
              v_log_scales[i * 3 + k_max] +=
                  w_base * (tang_excess / (kTauT * kTauT + tang_excess * tang_excess)) * s[k_max];
            }
          }
          if (!(has_surfel && has_surfel[i] != 0) && v_logit_opacities) {
            l_surfel += 0.25f * w_base * op;
            v_logit_opacities[i] += 0.25f * w_base * dop_dlop;
          }
        }
      }
    }

    // 3. Spherical Beta L1 color + full-beta chroma decay (all beta values!)
    if (is_touched && cfg.sb_lobes > 0 && iter >= cfg.sb_start_iter && sb_lobes && v_sb_lobes) {
      int stride = cfg.sb_lobes * 6;
      const float* sb = sb_lobes + size_t(i) * stride;
      float* v_sb = v_sb_lobes + size_t(i) * stride;

      for (int l = 0; l < cfg.sb_lobes; ++l) {
        const float* lobe = sb + l * 6;
        float* v_lobe = v_sb + l * 6;
        float d_amp[3];
        float amp[3] = {
            sb_softplus(lobe[0], d_amp[0]),
            sb_softplus(lobe[1], d_amp[1]),
            sb_softplus(lobe[2], d_amp[2])};

        float mean_amp = (amp[0] + amp[1] + amp[2]) / 3.0f;
        float w_col = cfg.sb_color_reg * inv_n;
        float w_chr = cfg.sb_chroma_reg * inv_n;

        for (int c = 0; c < 3; ++c) {
          float chroma = amp[c] - mean_amp;
          l_sb += w_col * amp[c] + 0.5f * w_chr * chroma * chroma;
          float dL_damp = w_col + w_chr * chroma;
          v_lobe[c] += dL_damp * d_amp[c];
        }
      }
    }
    }  // is_touched || share > cfg.max_screen_share
  }

  s_reg[0][tid] = l_surfel;
  s_reg[1][tid] = l_geom;
  s_reg[2][tid] = l_sb;
  __syncthreads();

  for (int stride = 128; stride > 0; stride >>= 1) {
    if (tid < stride) {
      s_reg[0][tid] += s_reg[0][tid + stride];
      s_reg[1][tid] += s_reg[1][tid + stride];
      s_reg[2][tid] += s_reg[2][tid + stride];
    }
    __syncthreads();
  }
  if (tid == 0 && scalar_accum) {
    if (s_reg[0][0] != 0.0f) atomicAdd(&scalar_accum[0], s_reg[0][0]);
    if (s_reg[1][0] != 0.0f) atomicAdd(&scalar_accum[1], s_reg[1][0]);
    if (s_reg[2][0] != 0.0f) atomicAdd(&scalar_accum[2], s_reg[2][0]);
  }
}

}  // namespace

void GrazingSurfelPrior::ensure_capacity(int capacity, cudaStream_t stream) {
  if (capacity <= capacity_) return;
  has_surfel_.resize(capacity, stream);
  surfel_anchors_.resize(size_t(capacity) * 3, stream);
  surfel_normals_.resize(size_t(capacity) * 3, stream);
  capacity_ = capacity;
}

void GrazingSurfelPrior::init_from_points(
    const float* means, int count, int capacity, float radius_m, cudaStream_t stream) {
  ensure_capacity(std::max(count, capacity), stream);
  has_surfel_.zero(stream);
  surfel_anchors_.zero(stream);
  surfel_normals_.zero(stream);
  if (count <= 0 || !means) return;

  GpuBuffer<uint64_t> keys_in, keys_out;
  GpuBuffer<int> idx_in, idx_out;
  keys_in.resize(count, stream);
  keys_out.resize(count, stream);
  idx_in.resize(count, stream);
  idx_out.resize(count, stream);

  float inv_cell = 1.0f / std::max(radius_m, 1e-3f);
  compute_cell_keys_kernel<<<(count + 255) / 256, 256, 0, stream>>>(
      count, inv_cell, means, keys_in.data(), idx_in.data());

  size_t temp_bytes = 0;
  cub::DeviceRadixSort::SortPairs(
      nullptr, temp_bytes, keys_in.data(), keys_out.data(), idx_in.data(), idx_out.data(), count, 0, 64, stream);
  GpuBuffer<uint8_t> cub_tmp;
  cub_tmp.resize(std::max(temp_bytes, size_t(1)), stream);
  cub::DeviceRadixSort::SortPairs(
      cub_tmp.data(), temp_bytes, keys_in.data(), keys_out.data(), idx_in.data(), idx_out.data(), count, 0, 64, stream);

  build_planar_surfels_kernel<<<(count + 255) / 256, 256, 0, stream>>>(
      count, radius_m, inv_cell, means,
      keys_out.data(), idx_out.data(),
      has_surfel_.data(), surfel_anchors_.data(), surfel_normals_.data());
  GSPLAT_CUDA_CHECK(cudaGetLastError());
  GSPLAT_CUDA_CHECK(cudaStreamSynchronize(stream));
}

void GrazingSurfelPrior::gather_from_indices(
    const int* new_to_old, int new_count, cudaStream_t stream) {
  if (new_count < 0) return;
  if (new_count == 0) {
    if (capacity_ > 0) {
      GSPLAT_CUDA_CHECK(cudaMemsetAsync(has_surfel_.data(), 0, size_t(capacity_), stream));
    }
    return;
  }
  if (!new_to_old) return;
  ensure_capacity(new_count, stream);

  tmp_has_.resize(new_count, stream);
  tmp_anchors_.resize(size_t(new_count) * 3, stream);
  tmp_normals_.resize(size_t(new_count) * 3, stream);

  gather_surfels_kernel<<<(new_count + 255) / 256, 256, 0, stream>>>(
      new_count, new_to_old,
      has_surfel_.data(), surfel_anchors_.data(), surfel_normals_.data(),
      tmp_has_.data(), tmp_anchors_.data(), tmp_normals_.data());

  GSPLAT_CUDA_CHECK(cudaMemcpyAsync(
      has_surfel_.data(), tmp_has_.data(), new_count * sizeof(uint8_t), cudaMemcpyDeviceToDevice, stream));
  GSPLAT_CUDA_CHECK(cudaMemcpyAsync(
      surfel_anchors_.data(), tmp_anchors_.data(), size_t(new_count) * 3 * sizeof(float), cudaMemcpyDeviceToDevice, stream));
  GSPLAT_CUDA_CHECK(cudaMemcpyAsync(
      surfel_normals_.data(), tmp_normals_.data(), size_t(new_count) * 3 * sizeof(float), cudaMemcpyDeviceToDevice, stream));
  if (capacity_ > new_count) {
    GSPLAT_CUDA_CHECK(cudaMemsetAsync(
        has_surfel_.data() + new_count, 0, size_t(capacity_ - new_count), stream));
  }
  GSPLAT_CUDA_CHECK(cudaGetLastError());
}

void GrazingSurfelPrior::accumulate(
    const SplatRegularizerConfig& cfg,
    const SplatRegularizerInput& in,
    SplatRegularizerGradOut& grad_out,
    cudaStream_t stream) {
  if (in.count <= 0) return;

  const bool record_scalars = cfg.download_scalars || (cfg.async_scalar_dst != nullptr);
  if (record_scalars) {
    scalar_accum_.resize(3, stream);
    scalar_accum_.zero(stream);
  }

  const uint8_t* hs_ptr = (in.count <= capacity_) ? has_surfel_.data() : nullptr;
  const float* sa_ptr = (in.count <= capacity_) ? surfel_anchors_.data() : nullptr;
  const float* sn_ptr = (in.count <= capacity_) ? surfel_normals_.data() : nullptr;

  splat_regularizers_kernel<<<(in.count + 255) / 256, 256, 0, stream>>>(
      in.count, in.iter, cfg,
      in.cam_pos[0], in.cam_pos[1], in.cam_pos[2],
      in.cropbox,
      in.means, in.quats, in.log_scales, in.logit_opacities, in.sh0, in.sb_lobes,
      in.free_mask, in.max_screen_share_accum, in.frame_screen_share,
      in.behind_distrust_accum, in.splat_weight_accum, in.splat_touched,
      hs_ptr, sa_ptr, sn_ptr,
      grad_out.v_means, grad_out.v_quats, grad_out.v_log_scales,
      grad_out.v_logit_opacities, grad_out.v_sh0, grad_out.v_sb_lobes,
      record_scalars ? scalar_accum_.data() : nullptr);
  GSPLAT_CUDA_CHECK(cudaGetLastError());

  if (cfg.async_scalar_dst != nullptr) {
    GSPLAT_CUDA_CHECK(cudaMemcpyAsync(
        cfg.async_scalar_dst, scalar_accum_.data(), 3 * sizeof(float),
        cudaMemcpyDeviceToHost, stream));
  } else if (cfg.download_scalars) {
    h_scalars_.resize(3);
    GSPLAT_CUDA_CHECK(cudaMemcpyAsync(
        h_scalars_.data(), scalar_accum_.data(), 3 * sizeof(float),
        cudaMemcpyDeviceToHost, stream));
    GSPLAT_CUDA_CHECK(cudaStreamSynchronize(stream));
    grad_out.surfel_loss = h_scalars_.data()[0];
    grad_out.geom_reg_loss = h_scalars_.data()[1];
    grad_out.sb_reg_loss = h_scalars_.data()[2];
  }
}

}  // namespace geosun::splat
