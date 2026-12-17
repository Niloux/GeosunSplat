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
constexpr float kSh0C0 = 0.28209479177387814f;
constexpr float kSbMinRawRgb = -12.0f;
constexpr float kSbMaxRawRgb = 12.0f;
constexpr float kSbMinBeta = -4.0f;
constexpr float kSbMaxBeta = 6.0f;

__device__ __forceinline__ float clampf(float x, float lo, float hi) {
  return fminf(fmaxf(x, lo), hi);
}

__device__ __forceinline__ float sb_softplus(float x, float& d_out_dx) {
  float z = x * kSbBeta;
  if (z > 20.0f) {
    d_out_dx = 1.0f;
    return x;
  }
  if (z < -20.0f) {
    float ez = expf(z);
    d_out_dx = ez;
    return ez / kSbBeta;
  }
  float ez = expf(z);
  d_out_dx = ez / (1.0f + ez);
  return log1pf(ez) / kSbBeta;
}

__device__ __forceinline__ void eval_skybox_sh_dir(
    const float* coeffs, int degree, float dx, float dy, float dz, float rgb[3]) {
  // SkyboxSH::coeffs is channel-major [3][16]: channel c at coeffs[c * 16 + k].
  // Matches eval_sh_deg3 in gaussian_model.cu bit-for-bit.
  constexpr float C1 = 0.4886025119029199f;
  constexpr float C2_0 = 1.0925484305920792f;
  constexpr float C2_1 = -1.0925484305920792f;
  constexpr float C2_2 = 0.31539156525252005f;
  constexpr float C2_3 = -1.0925484305920792f;
  constexpr float C2_4 = 0.5462742152960396f;
  constexpr float C3_0 = -0.5900435899266435f;
  constexpr float C3_1 = 2.890611442640554f;
  constexpr float C3_2 = -0.4570457994644658f;
  constexpr float C3_3 = 0.3731763325901154f;
  constexpr float C3_4 = -0.4570457994644658f;
  constexpr float C3_5 = 1.445305721320277f;
  constexpr float C3_6 = -0.5900435899266435f;

  const float xx = dx * dx, yy = dy * dy, zz = dz * dz;
  const float xy = dx * dy, yz = dy * dz, xz = dx * dz;

  for (int c = 0; c < 3; ++c) {
    const float* cc = coeffs + c * 16;
    float val = 0.5f + kSh0C0 * cc[0];
    if (degree >= 1) {
      val += C1 * (-dy * cc[1] + dz * cc[2] - dx * cc[3]);
    }
    if (degree >= 2) {
      val += (C2_0 * xy) * cc[4]
           + (C2_1 * yz) * cc[5]
           + (C2_2 * (2.0f * zz - xx - yy)) * cc[6]
           + (C2_3 * xz) * cc[7]
           + (C2_4 * (xx - yy)) * cc[8];
    }
    if (degree >= 3) {
      val += (C3_0 * dy * (3.0f * xx - yy)) * cc[9]
           + (C3_1 * xy * dz) * cc[10]
           + (C3_2 * dy * (4.0f * zz - xx - yy)) * cc[11]
           + (C3_3 * dz * (2.0f * zz - 3.0f * xx - 3.0f * yy)) * cc[12]
           + (C3_4 * dx * (4.0f * zz - xx - yy)) * cc[13]
           + (C3_5 * dz * (xx - yy)) * cc[14]
           + (C3_6 * dx * (xx - 3.0f * yy)) * cc[15];
    }
    rgb[c] = fmaxf(0.0f, val);
  }
}

__device__ __forceinline__ uint64_t hash_cell_3d(int32_t ix, int32_t iy, int32_t iz) {
  uint64_t x = static_cast<uint64_t>(ix + (1 << 20)) & 0x1FFFFFULL;
  uint64_t y = static_cast<uint64_t>(iy + (1 << 20)) & 0x1FFFFFULL;
  uint64_t z = static_cast<uint64_t>(iz + (1 << 20)) & 0x1FFFFFULL;
  return (x << 42) | (y << 21) | z;
}

constexpr uint64_t kInvalidCellKey = 0xFFFFFFFFFFFFFFFFULL;

__global__ void compute_cell_keys_kernel(
    int n, float inv_cell, const float* __restrict__ means,
    const uint8_t* __restrict__ free_mask,
    uint64_t* __restrict__ keys, int* __restrict__ indices) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  indices[i] = i;
  if (free_mask != nullptr && free_mask[i] != 0u) {
    keys[i] = kInvalidCellKey;
    return;
  }
  float px = means[i * 3 + 0];
  float py = means[i * 3 + 1];
  float pz = means[i * 3 + 2];
  if (!isfinite(px) || !isfinite(py) || !isfinite(pz)) {
    keys[i] = kInvalidCellKey;
    return;
  }
  int32_t ix = int32_t(floorf(px * inv_cell));
  int32_t iy = int32_t(floorf(py * inv_cell));
  int32_t iz = int32_t(floorf(pz * inv_cell));
  keys[i] = hash_cell_3d(ix, iy, iz);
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

__device__ __forceinline__ int upper_bound_u64(const uint64_t* arr, int n, uint64_t key) {
  int lo = 0, hi = n;
  while (lo < hi) {
    int mid = lo + ((hi - lo) >> 1);
    if (arr[mid] <= key) lo = mid + 1;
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
    int query_n, int ref_n, float radius_m, float inv_cell,
    const float* __restrict__ query_means,
    const uint8_t* __restrict__ query_free_mask,
    const int* __restrict__ query_order,
    const float* __restrict__ ref_means,
    const uint64_t* __restrict__ ref_sorted_keys,
    const int* __restrict__ ref_sorted_indices,
    uint8_t* __restrict__ has_surfel,
    float* __restrict__ surfel_anchors,
    float* __restrict__ surfel_normals) {
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid >= query_n) return;
  int i = (query_order != nullptr) ? query_order[tid] : tid;

  float px = query_means[i * 3 + 0];
  float py = query_means[i * 3 + 1];
  float pz = query_means[i * 3 + 2];

  if ((query_free_mask != nullptr && query_free_mask[i] != 0u) ||
      !isfinite(px) || !isfinite(py) || !isfinite(pz)) {
    has_surfel[i] = 0;
    surfel_anchors[i * 3 + 0] = isfinite(px) ? px : 0.0f;
    surfel_anchors[i * 3 + 1] = isfinite(py) ? py : 0.0f;
    surfel_anchors[i * 3 + 2] = isfinite(pz) ? pz : 0.0f;
    surfel_normals[i * 3 + 0] = 0.0f;
    surfel_normals[i * 3 + 1] = 0.0f;
    surfel_normals[i * 3 + 2] = 1.0f;
    return;
  }

  int32_t cx = int32_t(floorf(px * inv_cell));
  int32_t cy = int32_t(floorf(py * inv_cell));
  int32_t cz = int32_t(floorf(pz * inv_cell));

  // Un-truncated 27-cell shifted double-precision PCA (eliminates the single-voxel 128 cap
  // that truncated 90-93% of dense real-scene LAS points and skewed corner/wall normals).
  // Per-cell uniform stride only activates above 256 pts/cell (never on normal 2.5 cm LAS).
  const double r2 = double(radius_m) * double(radius_m);
  double sx = 0.0, sy = 0.0, sz = 0.0;
  double sxx = 0.0, sxy = 0.0, sxz = 0.0, syy = 0.0, syz = 0.0, szz = 0.0;
  int cnt = 0;

  constexpr int kMaxSamplesPerCell = 256;
  for (int dz = -1; dz <= 1; ++dz) {
    for (int dy = -1; dy <= 1; ++dy) {
      for (int dx = -1; dx <= 1; ++dx) {
        const uint64_t key = hash_cell_3d(cx + dx, cy + dy, cz + dz);
        const int pos0 = lower_bound_u64(ref_sorted_keys, ref_n, key);
        if (pos0 >= ref_n || ref_sorted_keys[pos0] != key) continue;
        const int pos1 = upper_bound_u64(ref_sorted_keys, ref_n, key);
        const int cell_len = pos1 - pos0;
        const int step = (cell_len > kMaxSamplesPerCell)
                             ? ((cell_len + kMaxSamplesPerCell - 1) / kMaxSamplesPerCell)
                             : 1;
        for (int pos = pos0; pos < pos1; pos += step) {
          const int j = ref_sorted_indices[pos];
          const double ddx = double(ref_means[j * 3 + 0]) - double(px);
          const double ddy = double(ref_means[j * 3 + 1]) - double(py);
          const double ddz = double(ref_means[j * 3 + 2]) - double(pz);
          if (ddx * ddx + ddy * ddy + ddz * ddz <= r2) {
            sx += ddx; sy += ddy; sz += ddz;
            sxx += ddx * ddx; sxy += ddx * ddy; sxz += ddx * ddz;
            syy += ddy * ddy; syz += ddy * ddz; szz += ddz * ddz;
            ++cnt;
          }
        }
      }
    }
  }

  if (cnt >= 6) {
    const double inv_c = 1.0 / double(cnt);
    const double mx = sx * inv_c, my = sy * inv_c, mz = sz * inv_c;
    const float c00 = float(sxx * inv_c - mx * mx);
    const float c01 = float(sxy * inv_c - mx * my);
    const float c02 = float(sxz * inv_c - mx * mz);
    const float c11 = float(syy * inv_c - my * my);
    const float c12 = float(syz * inv_c - my * mz);
    const float c22 = float(szz * inv_c - mz * mz);

    float l0, l1, l2, norm[3];
    jacobi_smallest_eigen_3x3(c00, c01, c02, c11, c12, c22, l0, l1, l2, norm);

    if (l1 > 1e-8f && l0 / l1 < 0.15f) {
      has_surfel[i] = 1;
      surfel_anchors[i * 3 + 0] = float(double(px) + mx);
      surfel_anchors[i * 3 + 1] = float(double(py) + my);
      surfel_anchors[i * 3 + 2] = float(double(pz) + mz);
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
    const float* __restrict__ old_cos,
    uint8_t* __restrict__ new_has,
    float* __restrict__ new_anchors,
    float* __restrict__ new_normals,
    float* __restrict__ new_cos) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= new_count) return;
  int src = new_to_old[i];
  if (src >= 0) {
    new_has[i] = old_has[src];
    new_cos[i] = old_cos[src];
    for (int k = 0; k < 3; ++k) {
      new_anchors[i * 3 + k] = old_anchors[src * 3 + k];
      new_normals[i * 3 + k] = old_normals[src * 3 + k];
    }
  } else {
    new_has[i] = 0;
    new_cos[i] = 0.0f;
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
    v_q[0] += 2.0f * (v_out[1] * z - v_out[2] * y);
    v_q[1] += 2.0f * (v_out[1] * y + v_out[2] * z);
    v_q[2] += 2.0f * (-2.0f * v_out[0] * y + v_out[1] * x - v_out[2] * w);
    v_q[3] += 2.0f * (-2.0f * v_out[0] * z + v_out[1] * w + v_out[2] * x);
  } else if (col == 1) {
    v_q[0] += 2.0f * (-v_out[0] * z + v_out[2] * x);
    v_q[1] += 2.0f * (v_out[0] * y - 2.0f * v_out[1] * x + v_out[2] * w);
    v_q[2] += 2.0f * (v_out[0] * x + v_out[2] * z);
    v_q[3] += 2.0f * (-v_out[0] * w - 2.0f * v_out[1] * z + v_out[2] * y);
  } else {
    v_q[0] += 2.0f * (v_out[0] * y - v_out[1] * x);
    v_q[1] += 2.0f * (v_out[0] * z - v_out[1] * w - 2.0f * v_out[2] * x);
    v_q[2] += 2.0f * (v_out[0] * w + v_out[1] * z - 2.0f * v_out[2] * y);
    v_q[3] += 2.0f * (v_out[0] * x + v_out[1] * y);
  }
}

__global__ void splat_regularizers_kernel(
    int N,
    int work_n,
    int image_pixels,
    int iter,
    float scale_decay,
    bool update_view_memory,
    SplatRegularizerConfig cfg,
    float cam_x, float cam_y, float cam_z,
    float sky_up_x, float sky_up_y, float sky_up_z,
    OrientedCropBox box,
    const int32_t* __restrict__ vis_gids,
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
    const float* __restrict__ behind_distrust,
    const float* __restrict__ splat_weight_accum,
    const float* __restrict__ frame_blend_weight,
    const uint8_t* __restrict__ splat_touched,
    const uint8_t* __restrict__ has_surfel,
    const float* __restrict__ surfel_anchors,
    const float* __restrict__ surfel_normals,
    float* __restrict__ max_cos_inc,
    const float* __restrict__ sky_sh_coeffs_dev,
    float* __restrict__ v_means,
    float* __restrict__ v_quats,
    float* __restrict__ v_log_scales,
    float* __restrict__ v_logit_opacities,
    float* __restrict__ v_sh0,
    float* __restrict__ v_sb_lobes,
    float* __restrict__ scalar_accum) {
  __shared__ float s_reg[3][256];
  __shared__ float s_sky[16 * 3];
  const int tid = threadIdx.x;
  const int sky_n = min((cfg.sky_sh_degree + 1) * (cfg.sky_sh_degree + 1) * 3, 16 * 3);
  if (sky_sh_coeffs_dev && cfg.sky_nullspace_reg > 0.0f && tid < sky_n) {
    s_sky[tid] = sky_sh_coeffs_dev[tid];
  }
  if (sky_sh_coeffs_dev && cfg.sky_nullspace_reg > 0.0f) {
    __syncthreads();
  }

  const int g_work = blockIdx.x * blockDim.x + threadIdx.x;
  const int i = (g_work < work_n) ? (vis_gids ? vis_gids[g_work] : g_work) : -1;

  float l_surfel = 0.0f;
  float l_geom = 0.0f;
  float l_sb = 0.0f;

  if (i >= 0 && i < N && (!free_mask || free_mask[i] == 0)) {
    const bool is_touched = (splat_touched == nullptr) || (splat_touched[i] != 0);
    const float share = frame_screen_share
        ? frame_screen_share[i]
        : (max_screen_share_accum ? max_screen_share_accum[i] : 0.0f);

    if (is_touched || share > cfg.max_screen_share) {
      const float inv_n = 1.0f / float(max(N, 1));
      const float w_pix = (image_pixels > 0) ? (1.0f / float(image_pixels)) : inv_n;

      const float mx = means[i * 3 + 0];
      const float my = means[i * 3 + 1];
      const float mz = means[i * 3 + 2];

      const float ls[3] = {log_scales[i * 3 + 0], log_scales[i * 3 + 1], log_scales[i * 3 + 2]};
      const float s[3] = {expf(fminf(ls[0], 10.0f)), expf(fminf(ls[1], 10.0f)), expf(fminf(ls[2], 10.0f))};

      const float lop = logit_opacities[i];
      const float op = 1.0f / (1.0f + expf(-lop));
      const float dop_dlop = op * (1.0f - op);

      const float* w_frame_src = frame_blend_weight ? frame_blend_weight : splat_weight_accum;

      bool outside_cropbox = false;
      float cb_proj[3] = {0.0f, 0.0f, 0.0f};
      if (box.enabled) {
        const float rel[3] = {mx - box.center[0], my - box.center[1], mz - box.center[2]};
        for (int ax = 0; ax < 3; ++ax) {
          const float proj = box.R_world_to_box[ax * 3 + 0] * rel[0] +
                             box.R_world_to_box[ax * 3 + 1] * rel[1] +
                             box.R_world_to_box[ax * 3 + 2] * rel[2];
          cb_proj[ax] = proj;
          if (fabsf(proj) > box.half_extent[ax]) {
            outside_cropbox = true;
          }
        }
      }

      if (is_touched) {
        if (cfg.opacity_reg > 0.0f && v_logit_opacities) {
          const float w_op = cfg.opacity_reg * inv_n;
          const float op_deriv = (lop > 0.0f) ? 0.25f : dop_dlop;
          l_geom += w_op * fmaxf(op, 0.5f + 0.25f * lop);
          v_logit_opacities[i] += w_op * op_deriv;
        }

        // Visible opacity entropy regularization (uses single-frame blend weight when provided)
        if (cfg.visible_opacity_entropy_reg > 0.0f && v_logit_opacities &&
            w_frame_src && image_pixels > 0) {
          const float blend_w = w_frame_src[i] * w_pix;
          if (blend_w > 0.0f) {
            const float vis_area = fminf(blend_w / fmaxf(op, 1.0f / 255.0f), 1.0f);
            const float transp = fmaxf(1.0f - op, 0.0f);
            const float area_boost = 1.0f + 6000.0f * vis_area * transp;
            v_logit_opacities[i] +=
                cfg.visible_opacity_entropy_reg * vis_area * area_boost * blend_w * (transp * transp) * (1.0f - op);
          }
        }

        // Sky nullspace regularization: push translucent sky-colored above-horizon outside-cropbox non-surfel splats transparent
        if (cfg.sky_nullspace_reg > 0.0f && sky_sh_coeffs_dev && sh0 && v_logit_opacities &&
            w_frame_src && image_pixels > 0 && (!box.enabled || outside_cropbox) &&
            !(has_surfel && has_surfel[i] != 0)) {
          const float vis_w = w_frame_src[i] * w_pix;
          if (vis_w > 0.0f) {
            const float dx_r = mx - cam_x, dy_r = my - cam_y, dz_r = mz - cam_z;
            const float len2 = dx_r * dx_r + dy_r * dy_r + dz_r * dz_r;
            if (len2 > 1e-12f) {
              const float inv_l = rsqrtf(len2);
              const float dx = dx_r * inv_l, dy = dy_r * inv_l, dz = dz_r * inv_l;
              const float el_sin = dx * sky_up_x + dy * sky_up_y + dz * sky_up_z;
              if (el_sin > 0.02f) {
                float bg[3];
                eval_skybox_sh_dir(s_sky, cfg.sky_sh_degree, dx, dy, dz, bg);
                const float bg_norm2 = bg[0] * bg[0] + bg[1] * bg[1] + bg[2] * bg[2];
                if (bg_norm2 > 0.02f) {
                  const float r0 = clampf(0.5f + kSh0C0 * sh0[i * 3 + 0], 0.0f, 1.0f) - fminf(bg[0], 1.0f);
                  const float g0 = clampf(0.5f + kSh0C0 * sh0[i * 3 + 1], 0.0f, 1.0f) - fminf(bg[1], 1.0f);
                  const float b0 = clampf(0.5f + kSh0C0 * sh0[i * 3 + 2], 0.0f, 1.0f) - fminf(bg[2], 1.0f);
                  constexpr float kInvTwoSig2 = 1.0f / (2.0f * 0.12f * 0.12f);
                  const float match = expf(-(r0 * r0 + g0 * g0 + b0 * b0) * kInvTwoSig2);
                  v_logit_opacities[i] += cfg.sky_nullspace_reg * vis_w * match * dop_dlop;
                }
              }
            }
          }
        }

        if (cfg.scale_reg > 0.0f) {
          constexpr float kLogScaleRegFloor = -27.631021f;  // log(1e-12f), master:gut_regularization.cu
          const float w_sc = (cfg.scale_reg * scale_decay / 3.0f) * inv_n;
          for (int k = 0; k < 3; ++k) {
            l_geom += w_sc * fmaxf(ls[k], kLogScaleRegFloor);
            if (v_log_scales && ls[k] > kLogScaleRegFloor) v_log_scales[i * 3 + k] += w_sc;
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

        // Per-splat out-of-gamut hinge (master:gut_regularization.cu with dynamic dc_max_rgb).
        // Note: gradient uses per-splat strength (unscaled by inv_n) so gamut clamp stays
        // effective at 1M+ splats, while l_geom accumulates the 1/N mean for scalar logging.
        if (cfg.dc_reg > 0.0f && sh0 && v_sh0) {
          constexpr float kLoLimit = -0.5f / kSh0C0;
          const float kHiLimit = (fmaxf(cfg.dc_max_rgb, 1.0f) - 0.5f) / kSh0C0;
          const float w_gamut = (2.0f * cfg.dc_reg / 3.0f);
          for (int c = 0; c < 3; ++c) {
            const float v = sh0[i * 3 + c];
            float delta = 0.0f;
            if (v > kHiLimit) delta = v - kHiLimit;
            else if (v < kLoLimit) delta = v - kLoLimit;
            l_geom += (cfg.dc_reg * inv_n / 3.0f) * delta * delta;
            v_sh0[i * 3 + c] += w_gamut * delta;
          }
        }
      }

      if ((frame_screen_share || max_screen_share_accum) && cfg.max_screen_share_weight > 0.0f) {
        const float excess = fmaxf(0.0f, share - cfg.max_screen_share);
        if (excess > 0.0f) {
          const float w_sh = cfg.max_screen_share_weight * w_pix;
          l_geom += 0.5f * w_sh * excess * excess;
          if (v_log_scales) {
            for (int k = 0; k < 3; ++k) {
              v_log_scales[i * 3 + k] += w_sh * excess;
            }
          }
        }
      }

      // Outside-cropbox soft containment penalty
      if (cfg.crop_to_cropbox && outside_cropbox && cfg.cropbox_loss_weight > 0.0f && v_means) {
        for (int ax = 0; ax < 3; ++ax) {
          const float proj = cb_proj[ax];
          const float exc = fabsf(proj) - box.half_extent[ax];
          if (exc > 0.0f) {
            const float w_cb = cfg.cropbox_loss_weight * inv_n;
            l_geom += 0.5f * w_cb * exc * exc;
            const float g_proj = w_cb * exc * (proj >= 0.0f ? 1.0f : -1.0f);
            v_means[i * 3 + 0] += g_proj * box.R_world_to_box[ax * 3 + 0];
            v_means[i * 3 + 1] += g_proj * box.R_world_to_box[ax * 3 + 1];
            v_means[i * 3 + 2] += g_proj * box.R_world_to_box[ax * 3 + 2];
          }
        }
      }

      // 2. GrazingSurfelPrior (0.25 m planar LAS surfels) with inv_pixels & multi-view max_cos_inc
      const float surfel_ramp =
          (cfg.surfel_ramp_iters > 0)
              ? clampf(float(iter - cfg.surfel_start_iter) / float(cfg.surfel_ramp_iters), 0.0f, 1.0f)
              : 1.0f;
      if (is_touched && cfg.use_surfel_prior && cfg.grazing_weight > 0.0f && quats &&
          iter >= cfg.surfel_start_iter && surfel_ramp > 0.0f) {
        float trust_weight = 1.0f;
        if (behind_distrust != nullptr) {
          trust_weight = 1.0f - clampf(behind_distrust[i], 0.0f, 1.0f);
        } else {
          const float w_acc = splat_weight_accum ? splat_weight_accum[i] : 0.0f;
          const float distrust_ratio =
              (behind_distrust_accum && w_acc > 0.25f) ? (behind_distrust_accum[i] / w_acc) : 0.0f;
          trust_weight = 1.0f - clampf((distrust_ratio - 0.50f) / 0.50f, 0.0f, 1.0f);
        }

        const bool has_s = (has_surfel && has_surfel[i] != 0 && surfel_normals && surfel_anchors);
        if (trust_weight > 0.0f && (!cfg.surfel_require_planar || has_s)) {
          const int k_min = (s[0] <= s[1] && s[0] <= s[2]) ? 0 : ((s[1] <= s[2]) ? 1 : 2);
          const int k_max = (s[0] >= s[1] && s[0] >= s[2]) ? 0 : ((s[1] >= s[2]) ? 1 : 2);

          float qw = quats[i * 4 + 0], qx = quats[i * 4 + 1], qy = quats[i * 4 + 2], qz = quats[i * 4 + 3];
          const float inv_qn = rsqrtf(qw * qw + qx * qx + qy * qy + qz * qz + 1e-12f);
          qw *= inv_qn; qx *= inv_qn; qy *= inv_qn; qz *= inv_qn;

          float n_i[3];
          quat_basis_column(qw, qx, qy, qz, k_min, n_i);

          const float vx = cam_x - mx, vy = cam_y - my, vz = cam_z - mz;
          const float inv_v = rsqrtf(vx * vx + vy * vy + vz * vz + 1e-12f);
          const float cos_view = fabsf((vx * n_i[0] + vy * n_i[1] + vz * n_i[2]) * inv_v);
          float cos_eff = cos_view;
          if (max_cos_inc) {
            cos_eff = fmaxf(cos_view, max_cos_inc[i]);
            if (update_view_memory) {
              max_cos_inc[i] = fmaxf(max_cos_inc[i] * 0.995f, cos_view);
            }
          }
          const bool is_grazing = (cos_eff < cfg.grazing_cos_thresh);
          const float angle_scale = is_grazing ? 1.0f : cfg.front_thick_scale;

          float ns[3] = {0.0f, 0.0f, 0.0f};
          float plane_d = 0.0f;
          float plane_gate = 1.0f;
          if (has_s) {
            ns[0] = surfel_normals[i * 3 + 0];
            ns[1] = surfel_normals[i * 3 + 1];
            ns[2] = surfel_normals[i * 3 + 2];
            const float ax = surfel_anchors[i * 3 + 0];
            const float ay = surfel_anchors[i * 3 + 1];
            const float az = surfel_anchors[i * 3 + 2];
            plane_d = (mx - ax) * ns[0] + (my - ay) * ns[1] + (mz - az) * ns[2];
            if (cfg.surfel_require_planar) {
              const float pd_norm = plane_d / 0.04f;
              plane_gate = expf(-0.5f * pd_norm * pd_norm);
            }
          }

          const float w_base = cfg.grazing_weight * surfel_ramp * trust_weight * plane_gate * w_pix;

          // Term 1: Normal-axis thickness with 4 mm safety floor
          const float s_min = s[k_min];
          const float thick_excess = fmaxf(0.0f, s_min - cfg.thickness_floor_m);
          if (thick_excess > 0.0f && s[k_max] > cfg.thickness_floor_m) {
            constexpr float kTauN = 0.10f;
            const float w_t = w_base * angle_scale;
            const float u_t = thick_excess / kTauN;
            l_surfel += 0.5f * w_t * log1pf(u_t * u_t);
            if (v_log_scales) {
              v_log_scales[i * 3 + k_min] +=
                  w_t * (thick_excess / (kTauN * kTauN + thick_excess * thick_excess)) * s_min;
            }
          }

          // Terms 2 & 3: Local 0.25 m planar LAS surfel normal alignment & planar offset
          if (has_s) {
            const float dot_ns = n_i[0] * ns[0] + n_i[1] * ns[1] + n_i[2] * ns[2];
            const float sign_ns = (dot_ns >= 0.0f) ? 1.0f : -1.0f;
            const float align_err = 1.0f - fabsf(dot_ns);
            const float w_n = w_base * angle_scale;
            l_surfel += w_n * align_err;
            if (v_quats) {
              const float v_ni[3] = {-w_n * sign_ns * ns[0], -w_n * sign_ns * ns[1], -w_n * sign_ns * ns[2]};
              float v_q_norm[4] = {0.0f, 0.0f, 0.0f, 0.0f};
              vjp_quat_basis_column(qw, qx, qy, qz, k_min, v_ni, v_q_norm);
              const float dot_qv =
                  v_q_norm[0] * qw + v_q_norm[1] * qx + v_q_norm[2] * qy + v_q_norm[3] * qz;
              v_quats[i * 4 + 0] += (v_q_norm[0] - dot_qv * qw) * inv_qn;
              v_quats[i * 4 + 1] += (v_q_norm[1] - dot_qv * qx) * inv_qn;
              v_quats[i * 4 + 2] += (v_q_norm[2] - dot_qv * qy) * inv_qn;
              v_quats[i * 4 + 3] += (v_q_norm[3] - dot_qv * qz) * inv_qn;
            }

            if (is_grazing && v_means) {
              constexpr float kTauP = 0.10f;
              const float u_p = plane_d / kTauP;
              l_surfel += 0.5f * w_base * log1pf(u_p * u_p);
              const float g_p = w_base * (plane_d / (kTauP * kTauP + plane_d * plane_d));
              v_means[i * 3 + 0] += g_p * ns[0];
              v_means[i * 3 + 1] += g_p * ns[1];
              v_means[i * 3 + 2] += g_p * ns[2];
            }
          }

          // Term 4: Grazing tangent cap & opacity floor (pull op UP toward 0.78, never kill surfels)
          if (is_grazing) {
            const float tang_excess = fmaxf(0.0f, s[k_max] - cfg.surfel_radius_m);
            if (tang_excess > 0.0f) {
              constexpr float kTauT = 0.20f;
              const float u_g = tang_excess / kTauT;
              l_surfel += 0.5f * w_base * log1pf(u_g * u_g);
              if (v_log_scales) {
                v_log_scales[i * 3 + k_max] +=
                    w_base * (tang_excess / (kTauT * kTauT + tang_excess * tang_excess)) * s[k_max];
              }
            }
            if (has_s && v_logit_opacities && op > 0.08f && op < cfg.grazing_op_floor) {
              const float def = cfg.grazing_op_floor - op;
              const float w_op = cfg.grazing_op_weight * w_base;
              l_surfel += 0.5f * w_op * def * def;
              v_logit_opacities[i] += -w_op * def * dop_dlop;
            }
          }
        }
      }

      // 3. Spherical Beta L1 color + full-beta chroma gradient (optional when Trainer uses post-step decay)
      if (is_touched && cfg.sb_lobes > 0 && iter >= cfg.sb_start_iter && sb_lobes && v_sb_lobes &&
          (cfg.sb_color_reg > 0.0f || cfg.sb_chroma_reg > 0.0f)) {
        const int stride = cfg.sb_lobes * 6;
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

  if (scalar_accum) {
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
    if (tid == 0) {
      if (s_reg[0][0] != 0.0f) atomicAdd(&scalar_accum[0], s_reg[0][0]);
      if (s_reg[1][0] != 0.0f) atomicAdd(&scalar_accum[1], s_reg[1][0]);
      if (s_reg[2][0] != 0.0f) atomicAdd(&scalar_accum[2], s_reg[2][0]);
    }
  }
}

__global__ void sb_post_step_decay_kernel(
    int count,
    int work_n,
    int sb_lobes,
    float color_decay,
    float chroma_decay,
    const int32_t* __restrict__ vis_gids,
    const uint8_t* __restrict__ free_mask,
    const float* __restrict__ splat_weight_accum,
    float* __restrict__ sb_params) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= work_n) return;
  const int i = vis_gids ? vis_gids[t] : t;
  if (i < 0 || i >= count || (free_mask && free_mask[i] != 0)) return;

  const bool visible = (splat_weight_accum == nullptr) || (splat_weight_accum[i] > 0.0f);
  const size_t stride = size_t(sb_lobes) * 6u;
  float* const p = sb_params + size_t(i) * stride;
  for (int l = 0; l < sb_lobes; ++l) {
    const int off = l * 6;
    float rgb[3] = {p[off + 0], p[off + 1], p[off + 2]};
    const float beta = clampf(p[off + 5], kSbMinBeta, kSbMaxBeta);
    if (visible && (color_decay > 0.0f || chroma_decay > 0.0f)) {
      float da[3], amp[3];
      for (int c = 0; c < 3; ++c) {
        amp[c] = sb_softplus(rgb[c], da[c]);
      }
      float dev[3] = {0.0f, 0.0f, 0.0f};
      if (chroma_decay > 0.0f) {
        dev[0] = (2.0f * amp[0] - amp[1] - amp[2]) * (1.0f / 3.0f);
        dev[1] = (2.0f * amp[1] - amp[0] - amp[2]) * (1.0f / 3.0f);
        dev[2] = (2.0f * amp[2] - amp[0] - amp[1]) * (1.0f / 3.0f);
      }
      // Cap beta exemption floor at 0.25 (instead of exp(-beta) -> 0.018 at beta=4) so
      // sharp specular lobes still pay meaningful L1 color decay and cannot steal diffuse albedo.
      const float eff_color_decay = color_decay * fmaxf(expf(-0.5f * fmaxf(beta, 0.0f)), 0.25f);
      for (int c = 0; c < 3; ++c) {
        rgb[c] -= (eff_color_decay + chroma_decay * dev[c]) * da[c];
      }
    }
    for (int c = 0; c < 3; ++c) {
      p[off + c] = clampf(rgb[c], kSbMinRawRgb, kSbMaxRawRgb);
    }
    p[off + 5] = beta;
  }
}

__device__ __forceinline__ uint32_t pcg_hash_u32(uint32_t v) {
  uint32_t state = v * 747796405u + 2891336453u;
  uint32_t word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
  return (word >> 22u) ^ word;
}

__device__ __forceinline__ float next_uniform01(uint32_t& h) {
  h = pcg_hash_u32(h);
  return fminf(fmaxf(float(h) * (1.0f / 4294967296.0f), 1e-7f), 1.0f - 1e-7f);
}

__device__ __forceinline__ bool point_in_cropbox_reg(
    float px, float py, float pz, const OrientedCropBox& box) {
  if (!box.enabled) return true;
  const float rx = px - box.center[0];
  const float ry = py - box.center[1];
  const float rz = pz - box.center[2];
  for (int a = 0; a < 3; ++a) {
    const float p = box.R_world_to_box[a * 3 + 0] * rx +
                    box.R_world_to_box[a * 3 + 1] * ry +
                    box.R_world_to_box[a * 3 + 2] * rz;
    if (fabsf(p) > box.half_extent[a]) return false;
  }
  return true;
}

__global__ void prepare_behind_firewall_kernel(
    int count,
    int work_n,
    const int32_t* __restrict__ vis_gids,
    const float* __restrict__ means,
    const float* __restrict__ behind_distrust_accum,
    const float* __restrict__ front_confirm_accum,
    const float* __restrict__ splat_weight_accum,
    const float* __restrict__ behind_ema,
    const float* __restrict__ front_ema,
    const float* __restrict__ obs_ema,
    OrientedCropBox box,
    float* __restrict__ out_behind_distrust,
    uint8_t* __restrict__ out_in_roi_mask) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= work_n) return;
  const int g = vis_gids ? vis_gids[t] : t;
  if (g < 0 || g >= count) return;

  if (out_behind_distrust != nullptr) {
    const float bd_acc = behind_distrust_accum ? fmaxf(behind_distrust_accum[g], 0.0f) : 0.0f;
    const float fc_acc = front_confirm_accum ? fmaxf(front_confirm_accum[g], 0.0f) : 0.0f;
    const float w_acc = splat_weight_accum ? fmaxf(splat_weight_accum[g], 0.0f) : 0.0f;

    const float b_tot = (behind_ema ? fmaxf(behind_ema[g], 0.0f) : 0.0f) + log1pf(bd_acc);
    const float f_tot = (front_ema ? fmaxf(front_ema[g], 0.0f) : 0.0f) + log1pf(fc_acc);
    const float w_tot = (obs_ema ? fmaxf(obs_ema[g], 0.0f) : 0.0f) + log1pf(w_acc);

    float distrust = 0.0f;
    if (b_tot >= 0.5f && w_tot >= 0.5f && f_tot < 0.5f * b_tot) {
      const float r_obs = b_tot / fmaxf(w_tot, 1e-4f);
      const float r_fr = b_tot / fmaxf(b_tot + f_tot, 1e-4f);
      const float r_eff = fminf(r_obs, r_fr);
      distrust = clampf((r_eff - 0.50f) / 0.35f, 0.0f, 1.0f);
    }
    out_behind_distrust[g] = distrust;
  }
  if (out_in_roi_mask != nullptr) {
    const bool in_roi =
        (!box.enabled || means == nullptr)
            ? true
            : point_in_cropbox_reg(means[g * 3 + 0], means[g * 3 + 1], means[g * 3 + 2], box);
    out_in_roi_mask[g] = in_roi ? 1u : 0u;
  }
}

__global__ void post_step_density_update_kernel(
    int work_n,
    float noise_eff_gain,
    int iter,
    uint32_t seed,
    OrientedCropBox box,
    PostStepDensityBuffers buf) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= work_n) return;
  const int g = buf.vis_gids ? buf.vis_gids[t] : t;
  if (g < 0 || g >= buf.count) return;

  const bool active = (buf.free_mask == nullptr || buf.free_mask[g] == 0u);
  const bool touched = (buf.splat_touched == nullptr || buf.splat_touched[g] != 0u);

  if (active && touched) {
    if (buf.frame_blend_weight != nullptr && buf.splat_weight_accum != nullptr) {
      const float fbw = buf.frame_blend_weight[g];
      if (fbw > 0.0f && isfinite(fbw)) {
        buf.splat_weight_accum[g] += fbw;
      }
    }
    if (buf.frame_splat_error != nullptr && buf.splat_error_accum != nullptr) {
      const float fe = buf.frame_splat_error[g];
      if (fe > 0.0f && isfinite(fe)) {
        buf.splat_error_accum[g] += powf(fe, 0.2f);
        if (buf.error_view_count_accum != nullptr) {
          buf.error_view_count_accum[g] += 1u;
        }
      }
    }
    if (buf.frame_marginal_sens != nullptr && buf.marginal_sens_accum != nullptr) {
      const float fs = buf.frame_marginal_sens[g];
      if (fs >= 0.0f && isfinite(fs)) {
        buf.marginal_sens_accum[g] += fs;
      }
    }
    if (buf.sens_view_count_accum != nullptr) {
      buf.sens_view_count_accum[g] += 1u;
    }
    if (buf.frame_transition_weight != nullptr && buf.transition_weight_accum != nullptr) {
      const float ft = buf.frame_transition_weight[g];
      if (ft > 0.0f && isfinite(ft)) {
        buf.transition_weight_accum[g] += ft;
      }
    }
    if (buf.frame_fg_weight != nullptr && buf.transition_total_weight_accum != nullptr) {
      const float ffg = buf.frame_fg_weight[g];
      if (ffg > 0.0f && isfinite(ffg)) {
        buf.transition_total_weight_accum[g] += ffg;
      }
    }

    // Visibility- & opacity-gated linear-sigma exploration noise (fast-path skips >=95% opaque LAS splats)
    if (noise_eff_gain > 0.0f && buf.means != nullptr && buf.log_scales != nullptr &&
        buf.quats != nullptr && buf.logit_opacities != nullptr) {
      const float lop = buf.logit_opacities[g];
      const float op = 1.0f / (1.0f + expf(-lop));
      const float gate = powf(fmaxf(1.0f - op, 0.0f), 150.0f);
      const float scale_mult = noise_eff_gain * gate;
      if (scale_mult >= 1e-7f) {
        const float s0 = expf(clampf(buf.log_scales[g * 3 + 0], -12.0f, 6.0f));
        const float s1 = expf(clampf(buf.log_scales[g * 3 + 1], -12.0f, 6.0f));
        const float s2 = expf(clampf(buf.log_scales[g * 3 + 2], -12.0f, 6.0f));
        const float s_max = fmaxf(s0, fmaxf(s1, s2));
        const float max_step = 0.5f * s_max;

        uint32_t h = uint32_t(g) * 747796405u ^ (uint32_t(iter) * 2891336453u) ^ (seed * 2246822519u + 17u);
        const float u1 = next_uniform01(h);
        const float u2 = next_uniform01(h);
        const float u3 = next_uniform01(h);
        const float u4 = next_uniform01(h);
        constexpr float kTwoPi = 6.28318530717958647692f;
        const float r0 = sqrtf(-2.0f * logf(u1));
        const float r1 = sqrtf(-2.0f * logf(u3));
        const float dl0 = clampf(r0 * cosf(kTwoPi * u2) * s0 * scale_mult, -max_step, max_step);
        const float dl1 = clampf(r0 * sinf(kTwoPi * u2) * s1 * scale_mult, -max_step, max_step);
        const float dl2 = clampf(r1 * cosf(kTwoPi * u4) * s2 * scale_mult, -max_step, max_step);

        float qw = buf.quats[g * 4 + 0];
        float qx = buf.quats[g * 4 + 1];
        float qy = buf.quats[g * 4 + 2];
        float qz = buf.quats[g * 4 + 3];
        const float inv_qn = rsqrtf(qw * qw + qx * qx + qy * qy + qz * qz + 1e-12f);
        qw *= inv_qn; qx *= inv_qn; qy *= inv_qn; qz *= inv_qn;

        float c0[3], c1[3], c2[3];
        quat_basis_column(qw, qx, qy, qz, 0, c0);
        quat_basis_column(qw, qx, qy, qz, 1, c1);
        quat_basis_column(qw, qx, qy, qz, 2, c2);

        const float ox = buf.means[g * 3 + 0];
        const float oy = buf.means[g * 3 + 1];
        const float oz = buf.means[g * 3 + 2];
        const float nx = ox + c0[0] * dl0 + c1[0] * dl1 + c2[0] * dl2;
        const float ny = oy + c0[1] * dl0 + c1[1] * dl1 + c2[1] * dl2;
        const float nz = oz + c0[2] * dl0 + c1[2] * dl1 + c2[2] * dl2;

        if (!box.enabled || !point_in_cropbox_reg(ox, oy, oz, box) ||
            point_in_cropbox_reg(nx, ny, nz, box)) {
          buf.means[g * 3 + 0] = nx;
          buf.means[g * 3 + 1] = ny;
          buf.means[g * 3 + 2] = nz;
        }
      }
    }
  }

  // Clear per-frame sparse scratch for this visible splat
  if (buf.frame_screen_share != nullptr) buf.frame_screen_share[g] = 0.0f;
  if (buf.splat_touched != nullptr) buf.splat_touched[g] = 0u;
  if (buf.frame_blend_weight != nullptr) buf.frame_blend_weight[g] = 0.0f;
  if (buf.frame_fg_weight != nullptr) buf.frame_fg_weight[g] = 0.0f;
  if (buf.frame_splat_error != nullptr) buf.frame_splat_error[g] = 0.0f;
  if (buf.frame_marginal_sens != nullptr) buf.frame_marginal_sens[g] = 0.0f;
  if (buf.frame_transition_weight != nullptr) buf.frame_transition_weight[g] = 0.0f;
}

__global__ void clear_vis_frame_state_kernel(
    int count,
    int work_n,
    const int32_t* __restrict__ vis_gids,
    float* __restrict__ frame_screen_share,
    uint8_t* __restrict__ splat_touched,
    float* __restrict__ frame_blend_weight) {
  const int t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= work_n) return;
  const int g = vis_gids ? vis_gids[t] : t;
  if (g < 0 || g >= count) return;
  if (frame_screen_share != nullptr) frame_screen_share[g] = 0.0f;
  if (splat_touched != nullptr) splat_touched[g] = 0u;
  if (frame_blend_weight != nullptr) frame_blend_weight[g] = 0.0f;
}

}  // namespace

void GrazingSurfelPrior::ensure_capacity(int capacity, cudaStream_t stream) {
  if (capacity <= capacity_) return;
  const int old_cap = capacity_;
  has_surfel_.resize(capacity, stream);
  surfel_anchors_.resize(size_t(capacity) * 3, stream);
  surfel_normals_.resize(size_t(capacity) * 3, stream);
  max_cos_inc_.resize(capacity, stream);
  if (capacity > old_cap) {
    const size_t diff = size_t(capacity - old_cap);
    GSPLAT_CUDA_CHECK(cudaMemsetAsync(has_surfel_.data() + old_cap, 0, diff, stream));
    GSPLAT_CUDA_CHECK(cudaMemsetAsync(surfel_anchors_.data() + size_t(old_cap) * 3, 0, diff * 3 * sizeof(float), stream));
    GSPLAT_CUDA_CHECK(cudaMemsetAsync(surfel_normals_.data() + size_t(old_cap) * 3, 0, diff * 3 * sizeof(float), stream));
    GSPLAT_CUDA_CHECK(cudaMemsetAsync(max_cos_inc_.data() + old_cap, 0, diff * sizeof(float), stream));
  }
  capacity_ = capacity;
}

void GrazingSurfelPrior::reset_view_memory(cudaStream_t stream) {
  if (capacity_ > 0) {
    max_cos_inc_.zero(stream);
  }
}

void GrazingSurfelPrior::init_from_points(
    const float* means, int count, int capacity, float radius_m, cudaStream_t stream,
    const uint8_t* free_mask) {
  ensure_capacity(std::max(count, capacity), stream);
  has_surfel_.zero(stream);
  surfel_anchors_.zero(stream);
  surfel_normals_.zero(stream);
  max_cos_inc_.zero(stream);
  if (count <= 0 || !means) return;

  GpuBuffer<uint64_t> keys_in, keys_out;
  GpuBuffer<int> idx_in, idx_out;
  keys_in.resize(count, stream);
  keys_out.resize(count, stream);
  idx_in.resize(count, stream);
  idx_out.resize(count, stream);

  float inv_cell = 1.0f / std::max(radius_m, 1e-3f);
  compute_cell_keys_kernel<<<(count + 255) / 256, 256, 0, stream>>>(
      count, inv_cell, means, free_mask, keys_in.data(), idx_in.data());

  size_t temp_bytes = 0;
  cub::DeviceRadixSort::SortPairs(
      nullptr, temp_bytes, keys_in.data(), keys_out.data(), idx_in.data(), idx_out.data(), count, 0, 64, stream);
  GpuBuffer<uint8_t> cub_tmp;
  cub_tmp.resize(std::max(temp_bytes, size_t(1)), stream);
  cub::DeviceRadixSort::SortPairs(
      cub_tmp.data(), temp_bytes, keys_in.data(), keys_out.data(), idx_in.data(), idx_out.data(), count, 0, 64, stream);

  build_planar_surfels_kernel<<<(count + 255) / 256, 256, 0, stream>>>(
      count, count, radius_m, inv_cell,
      means, free_mask, idx_out.data(),
      means, keys_out.data(), idx_out.data(),
      has_surfel_.data(), surfel_anchors_.data(), surfel_normals_.data());
  GSPLAT_CUDA_CHECK(cudaGetLastError());
  GSPLAT_CUDA_CHECK(cudaStreamSynchronize(stream));
}

void GrazingSurfelPrior::init_from_reference_points(
    const float* query_means, int query_count, int capacity, const uint8_t* query_free_mask,
    const float* ref_means, int ref_count, float radius_m, cudaStream_t stream) {
  ensure_capacity(std::max(query_count, capacity), stream);
  has_surfel_.zero(stream);
  surfel_anchors_.zero(stream);
  surfel_normals_.zero(stream);
  max_cos_inc_.zero(stream);
  if (query_count <= 0 || !query_means || ref_count <= 0 || !ref_means) return;

  GpuBuffer<uint64_t> keys_in, keys_out;
  GpuBuffer<int> idx_in, idx_out;
  keys_in.resize(ref_count, stream);
  keys_out.resize(ref_count, stream);
  idx_in.resize(ref_count, stream);
  idx_out.resize(ref_count, stream);

  float inv_cell = 1.0f / std::max(radius_m, 1e-3f);
  compute_cell_keys_kernel<<<(ref_count + 255) / 256, 256, 0, stream>>>(
      ref_count, inv_cell, ref_means, nullptr, keys_in.data(), idx_in.data());

  size_t temp_bytes = 0;
  cub::DeviceRadixSort::SortPairs(
      nullptr, temp_bytes, keys_in.data(), keys_out.data(), idx_in.data(), idx_out.data(), ref_count, 0, 64, stream);
  GpuBuffer<uint8_t> cub_tmp;
  cub_tmp.resize(std::max(temp_bytes, size_t(1)), stream);
  cub::DeviceRadixSort::SortPairs(
      cub_tmp.data(), temp_bytes, keys_in.data(), keys_out.data(), idx_in.data(), idx_out.data(), ref_count, 0, 64, stream);

  build_planar_surfels_kernel<<<(query_count + 255) / 256, 256, 0, stream>>>(
      query_count, ref_count, radius_m, inv_cell,
      query_means, query_free_mask, nullptr,
      ref_means, keys_out.data(), idx_out.data(),
      has_surfel_.data(), surfel_anchors_.data(), surfel_normals_.data());
  GSPLAT_CUDA_CHECK(cudaGetLastError());
  GSPLAT_CUDA_CHECK(cudaStreamSynchronize(stream));
}

void GrazingSurfelPrior::gather_from_indices(
    const int* new_to_old, int new_count, cudaStream_t stream,
    raster::ScratchAllocator scratch) {
  if (new_count < 0) return;
  if (new_count == 0) {
    if (capacity_ > 0) {
      GSPLAT_CUDA_CHECK(cudaMemsetAsync(has_surfel_.data(), 0, size_t(capacity_), stream));
      max_cos_inc_.zero(stream);
    }
    return;
  }
  if (!new_to_old) return;
  ensure_capacity(new_count, stream);

  const size_t n = size_t(new_count);
  uint8_t* tmp_has_ptr = nullptr;
  float* tmp_anchors_ptr = nullptr;
  float* tmp_normals_ptr = nullptr;
  float* tmp_cos_ptr = nullptr;

  GpuBuffer<uint8_t> tmp_has_local;
  GpuBuffer<float> tmp_anchors_local;
  GpuBuffer<float> tmp_normals_local;
  GpuBuffer<float> tmp_cos_local;
  bool used_local = false;

  if (scratch.allocate != nullptr) {
    tmp_has_ptr = static_cast<uint8_t*>(scratch.allocate(scratch.ctx, n * sizeof(uint8_t), 256));
    if (tmp_has_ptr != nullptr) {
      tmp_anchors_ptr = static_cast<float*>(scratch.allocate(scratch.ctx, n * 3u * sizeof(float), 256));
    }
    if (tmp_anchors_ptr != nullptr) {
      tmp_normals_ptr = static_cast<float*>(scratch.allocate(scratch.ctx, n * 3u * sizeof(float), 256));
    }
    if (tmp_normals_ptr != nullptr) {
      tmp_cos_ptr = static_cast<float*>(scratch.allocate(scratch.ctx, n * sizeof(float), 256));
    }
  }
  if (!tmp_has_ptr) {
    tmp_has_local.resize(n, stream);
    tmp_has_ptr = tmp_has_local.data();
    used_local = true;
  }
  if (!tmp_anchors_ptr) {
    tmp_anchors_local.resize(n * 3u, stream);
    tmp_anchors_ptr = tmp_anchors_local.data();
    used_local = true;
  }
  if (!tmp_normals_ptr) {
    tmp_normals_local.resize(n * 3u, stream);
    tmp_normals_ptr = tmp_normals_local.data();
    used_local = true;
  }
  if (!tmp_cos_ptr) {
    tmp_cos_local.resize(n, stream);
    tmp_cos_ptr = tmp_cos_local.data();
    used_local = true;
  }

  gather_surfels_kernel<<<(new_count + 255) / 256, 256, 0, stream>>>(
      new_count, new_to_old,
      has_surfel_.data(), surfel_anchors_.data(), surfel_normals_.data(), max_cos_inc_.data(),
      tmp_has_ptr, tmp_anchors_ptr, tmp_normals_ptr, tmp_cos_ptr);

  GSPLAT_CUDA_CHECK(cudaMemcpyAsync(
      has_surfel_.data(), tmp_has_ptr, n * sizeof(uint8_t), cudaMemcpyDeviceToDevice, stream));
  GSPLAT_CUDA_CHECK(cudaMemcpyAsync(
      surfel_anchors_.data(), tmp_anchors_ptr, n * 3u * sizeof(float), cudaMemcpyDeviceToDevice, stream));
  GSPLAT_CUDA_CHECK(cudaMemcpyAsync(
      surfel_normals_.data(), tmp_normals_ptr, n * 3u * sizeof(float), cudaMemcpyDeviceToDevice, stream));
  GSPLAT_CUDA_CHECK(cudaMemcpyAsync(
      max_cos_inc_.data(), tmp_cos_ptr, n * sizeof(float), cudaMemcpyDeviceToDevice, stream));
  if (capacity_ > new_count) {
    const size_t diff = size_t(capacity_ - new_count);
    GSPLAT_CUDA_CHECK(cudaMemsetAsync(has_surfel_.data() + new_count, 0, diff, stream));
    GSPLAT_CUDA_CHECK(cudaMemsetAsync(max_cos_inc_.data() + new_count, 0, diff * sizeof(float), stream));
  }
  GSPLAT_CUDA_CHECK(cudaGetLastError());
  if (used_local) {
    GSPLAT_CUDA_CHECK(cudaStreamSynchronize(stream));
  }
}

void GrazingSurfelPrior::accumulate(
    const SplatRegularizerConfig& cfg,
    const SplatRegularizerInput& in,
    SplatRegularizerGradOut& grad_out,
    cudaStream_t stream) {
  if (in.count <= 0) return;

  const int work_n = (in.vis_gids != nullptr) ? in.vis_count : in.count;
  if (work_n <= 0) {
    if (cfg.download_scalars) {
      grad_out.surfel_loss = 0.0f;
      grad_out.geom_reg_loss = 0.0f;
      grad_out.sb_reg_loss = 0.0f;
    }
    return;
  }

  const bool record_scalars = cfg.download_scalars || (cfg.async_scalar_dst != nullptr);
  if (record_scalars) {
    scalar_accum_.resize(3, stream);
    scalar_accum_.zero(stream);
  }

  const float t_prog = (cfg.total_iterations > 0)
                           ? std::min(1.0f, std::max(0.0f, float(in.iter) / float(cfg.total_iterations)))
                           : 0.0f;
  const float scale_decay =
      (cfg.total_iterations > 0) ? (1.4f * std::pow(std::max(1.0f - t_prog, 0.0f), 0.4f)) : 1.0f;

  const bool has_cap = (in.count <= capacity_);
  const uint8_t* hs_ptr = has_cap ? has_surfel_.data() : nullptr;
  const float* sa_ptr = has_cap ? surfel_anchors_.data() : nullptr;
  const float* sn_ptr = has_cap ? surfel_normals_.data() : nullptr;
  float* cos_ptr = has_cap ? max_cos_inc_.data() : nullptr;

  splat_regularizers_kernel<<<(work_n + 255) / 256, 256, 0, stream>>>(
      in.count, work_n, in.image_pixels, in.iter, scale_decay, in.update_view_memory, cfg,
      in.cam_pos[0], in.cam_pos[1], in.cam_pos[2],
      in.sky_up[0], in.sky_up[1], in.sky_up[2],
      in.cropbox,
      in.vis_gids,
      in.means, in.quats, in.log_scales, in.logit_opacities, in.sh0, in.sb_lobes,
      in.free_mask, in.max_screen_share_accum, in.frame_screen_share,
      in.behind_distrust_accum, in.behind_distrust, in.splat_weight_accum, in.frame_blend_weight, in.splat_touched,
      hs_ptr, sa_ptr, sn_ptr, cos_ptr, in.sky_sh_coeffs_dev,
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

void launch_sb_post_step_decay(
    int count,
    int num_sb_lobes,
    int iter,
    int sb_start_iter,
    float color_decay,
    float chroma_decay,
    const int32_t* vis_gids,
    int vis_count,
    const uint8_t* free_mask,
    const float* splat_weight_accum,
    float* sb_lobes,
    cudaStream_t stream) {
  if (count <= 0 || num_sb_lobes <= 0 || !sb_lobes || iter < sb_start_iter) return;
  const int work_n = vis_gids ? vis_count : count;
  if (work_n <= 0) return;
  sb_post_step_decay_kernel<<<(work_n + 255) / 256, 256, 0, stream>>>(
      count, work_n, num_sb_lobes, color_decay, chroma_decay,
      vis_gids, free_mask, splat_weight_accum, sb_lobes);
  GSPLAT_CUDA_CHECK(cudaGetLastError());
}

void launch_prepare_behind_firewall(
    int count,
    const int32_t* vis_gids,
    int vis_count,
    const float* means,
    const float* behind_distrust_accum,
    const float* front_confirm_accum,
    const float* splat_weight_accum,
    const OrientedCropBox& cropbox,
    float* out_behind_distrust,
    uint8_t* out_in_roi_mask,
    const float* behind_ema,
    const float* front_ema,
    const float* obs_ema,
    cudaStream_t stream) {
  if (count <= 0) return;
  const int work_n = vis_gids ? vis_count : count;
  if (work_n <= 0) return;
  prepare_behind_firewall_kernel<<<(work_n + 255) / 256, 256, 0, stream>>>(
      count, work_n, vis_gids, means, behind_distrust_accum, front_confirm_accum,
      splat_weight_accum, behind_ema, front_ema, obs_ema, cropbox,
      out_behind_distrust, out_in_roi_mask);
  GSPLAT_CUDA_CHECK(cudaGetLastError());
}

void launch_post_step_density_update(
    const PostStepDensityConfig& cfg,
    const PostStepDensityBuffers& buf,
    cudaStream_t stream) {
  if (buf.count <= 0) return;
  const int work_n = buf.vis_gids ? buf.vis_count : buf.count;
  if (work_n <= 0) return;
  const int noise_stop = std::max(1, int(std::floor(0.85f * float(std::max(cfg.stop_refine, 0)))));
  float eff_gain = 0.0f;
  if (cfg.noise_gain > 0.0f && cfg.stop_refine > 0 && cfg.iter < noise_stop) {
    const float taper = std::clamp(1.0f - float(cfg.iter) / float(noise_stop), 0.0f, 1.0f);
    eff_gain = cfg.noise_gain * taper;
  }
  post_step_density_update_kernel<<<(work_n + 255) / 256, 256, 0, stream>>>(
      work_n, eff_gain, cfg.iter, cfg.seed, cfg.cropbox, buf);
  GSPLAT_CUDA_CHECK(cudaGetLastError());
}

void launch_clear_vis_frame_state(
    int count,
    const int32_t* vis_gids,
    int vis_count,
    float* frame_screen_share,
    uint8_t* splat_touched,
    float* frame_blend_weight,
    cudaStream_t stream) {
  if (count <= 0) return;
  const int work_n = vis_gids ? vis_count : count;
  if (work_n <= 0) return;
  clear_vis_frame_state_kernel<<<(work_n + 255) / 256, 256, 0, stream>>>(
      count, work_n, vis_gids, frame_screen_share, splat_touched, frame_blend_weight);
  GSPLAT_CUDA_CHECK(cudaGetLastError());
}

}  // namespace geosun::splat
