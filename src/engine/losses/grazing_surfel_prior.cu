/* Copyright (c) 2026 Geosun. All rights reserved. */

#include "engine/losses/grazing_surfel_prior.hpp"

#include "base/cuda_check.hpp"
#include "engine/raster/raster_math.cuh"

#include <algorithm>
#include <array>
#include <cmath>
#include <unordered_map>
#include <vector>

namespace geosun::splat {
namespace {

constexpr float kSbBeta = 6.931471805599453f;  // 10 * ln(2)
constexpr float kSh0C0 = 0.28209479177387814f;
constexpr float kSbMinRawRgb = -12.0f;
constexpr float kSbMaxRawRgb = 12.0f;
constexpr float kSbMinBeta = -4.0f;
constexpr float kSbMaxBeta = 6.0f;

constexpr uint64_t kEmptySurfelKey = ~uint64_t{0};
constexpr int64_t kSurfelCoordBias = 1048576;  // 1 << 20: covers +-1,048,575 voxels (~+-262 km at 0.25m)

__host__ __device__ __forceinline__ float clampf(float x, float lo, float hi) {
  return fminf(fmaxf(x, lo), hi);
}

__host__ __device__ __forceinline__ uint64_t pack_surfel_voxel_key(
    int64_t ix, int64_t iy, int64_t iz) noexcept {
  if (ix < -kSurfelCoordBias || ix >= kSurfelCoordBias ||
      iy < -kSurfelCoordBias || iy >= kSurfelCoordBias ||
      iz < -kSurfelCoordBias || iz >= kSurfelCoordBias) {
    return kEmptySurfelKey;
  }
  const uint64_t ux = static_cast<uint64_t>(ix + kSurfelCoordBias) & 0x1FFFFFULL;
  const uint64_t uy = static_cast<uint64_t>(iy + kSurfelCoordBias) & 0x1FFFFFULL;
  const uint64_t uz = static_cast<uint64_t>(iz + kSurfelCoordBias) & 0x1FFFFFULL;
  return ux | (uy << 21) | (uz << 42);
}

__host__ __device__ __forceinline__ uint32_t hash_surfel_key(uint64_t key) noexcept {
  key ^= key >> 30;
  key *= 0xbf58476d1ce4e5b9ULL;
  key ^= key >> 27;
  key *= 0x94d049bb133111ebULL;
  key ^= key >> 31;
  return static_cast<uint32_t>(key ^ (key >> 32));
}

__host__ __device__ __forceinline__ float compute_surfel_trust_weight(
    int32_t fov_hits, int32_t free_rejects) noexcept {
  const float h = static_cast<float>(fov_hits);
  const float r = static_cast<float>(free_rejects);
  const float p_trust = h / (h + 1.5f * r + 1.0f);
  const float t = (p_trust - 0.35f) / 0.35f;
  const float tc = t < 0.0f ? 0.0f : (t > 1.0f ? 1.0f : t);
  return tc * tc * (3.0f - 2.0f * tc);
}

__device__ __forceinline__ int32_t lookup_surfel_slot(
    const uint64_t* __restrict__ table_keys,
    const int32_t* __restrict__ table_vals,
    uint32_t table_mask,
    int64_t ix,
    int64_t iy,
    int64_t iz) noexcept {
  const uint64_t key = pack_surfel_voxel_key(ix, iy, iz);
  if (key == kEmptySurfelKey || table_keys == nullptr || table_vals == nullptr) {
    return -1;
  }
  uint32_t slot = hash_surfel_key(key) & table_mask;
  for (uint32_t probe = 0; probe <= table_mask; ++probe) {
    const uint64_t k = table_keys[slot];
    if (k == key) return table_vals[slot];
    if (k == kEmptySurfelKey) return -1;
    slot = (slot + 1u) & table_mask;
  }
  return -1;
}

__device__ __forceinline__ bool coord_to_voxel(
    float c, float inv_v, float offset, int64_t& out_idx) noexcept {
  if (!isfinite(c)) return false;
  const float v = floorf(c * inv_v + offset);
  if (!isfinite(v) || fabsf(v) >= float(kSurfelCoordBias - 2)) return false;
  out_idx = static_cast<int64_t>(v);
  return true;
}

__device__ __forceinline__ bool depth_patch_is_smooth(
    const float* __restrict__ depth_map,
    int width,
    int height,
    int px,
    int py,
    float center_depth,
    float rel_tol,
    float abs_tol) noexcept {
  if (depth_map == nullptr || px <= 0 || px + 1 >= width || py <= 0 || py + 1 >= height) {
    return false;
  }
  const float tol = rel_tol * center_depth + abs_tol;
  for (int dy = -1; dy <= 1; ++dy) {
    const int ny = py + dy;
    for (int dx = -1; dx <= 1; ++dx) {
      if (dx == 0 && dy == 0) continue;
      const float dn = fabsf(depth_map[size_t(ny) * size_t(width) + size_t(px + dx)]);
      if (!(dn > 0.0f) || !isfinite(dn) || fabsf(dn - center_depth) > tol) {
        return false;
      }
    }
  }
  return true;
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

struct VoxelAccum {
  double p0x = 0.0, p0y = 0.0, p0z = 0.0;
  double sx = 0.0, sy = 0.0, sz = 0.0;
  double sxx = 0.0, sxy = 0.0, sxz = 0.0;
  double syy = 0.0, syz = 0.0, szz = 0.0;
  int32_t count = 0;
};

// 3x3 symmetric FP64 Jacobi eigensolver; outputs sorted eigenvalues (l0 <= l1 <= l2) and columns in V.
void jacobi_eigen_3x3_host(
    double A[3][3],
    std::array<double, 3>& evals,
    double V[3][3]) noexcept {
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) {
      V[r][c] = (r == c) ? 1.0 : 0.0;
    }
  }

  constexpr int kMaxIter = 48;
  for (int iter = 0; iter < kMaxIter; ++iter) {
    int p = 0, q = 1;
    double max_off = std::abs(A[0][1]);
    if (std::abs(A[0][2]) > max_off) {
      max_off = std::abs(A[0][2]);
      p = 0; q = 2;
    }
    if (std::abs(A[1][2]) > max_off) {
      max_off = std::abs(A[1][2]);
      p = 1; q = 2;
    }
    if (max_off < 1.0e-15) break;

    const double app = A[p][p];
    const double aqq = A[q][q];
    const double apq = A[p][q];
    const double tau = (aqq - app) / (2.0 * apq);
    const double t = (tau >= 0.0)
                         ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                         : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
    const double c = 1.0 / std::sqrt(1.0 + t * t);
    const double s = t * c;

    A[p][p] = app - t * apq;
    A[q][q] = aqq + t * apq;
    A[p][q] = 0.0;
    A[q][p] = 0.0;

    const int r = 3 - p - q;
    const double arp = A[r][p];
    const double arq = A[r][q];
    A[r][p] = c * arp - s * arq;
    A[p][r] = A[r][p];
    A[r][q] = s * arp + c * arq;
    A[q][r] = A[r][q];

    for (int i = 0; i < 3; ++i) {
      const double vip = V[i][p];
      const double viq = V[i][q];
      V[i][p] = c * vip - s * viq;
      V[i][q] = s * vip + c * viq;
    }
  }

  std::array<int, 3> order = {0, 1, 2};
  const std::array<double, 3> raw_evals = {
      std::max(0.0, A[0][0]),
      std::max(0.0, A[1][1]),
      std::max(0.0, A[2][2]),
  };
  std::sort(order.begin(), order.end(), [&](int a, int b) {
    return raw_evals[size_t(a)] < raw_evals[size_t(b)];
  });

  double V_sorted[3][3]{};
  for (int col = 0; col < 3; ++col) {
    const int src = order[size_t(col)];
    evals[size_t(col)] = raw_evals[size_t(src)];
    for (int row = 0; row < 3; ++row) {
      V_sorted[row][col] = V[row][src];
    }
  }
  for (int row = 0; row < 3; ++row) {
    for (int col = 0; col < 3; ++col) {
      V[row][col] = V_sorted[row][col];
    }
  }
}

__host__ __device__ __forceinline__ bool point_in_cropbox_reg(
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

struct SurfelTablePod {
  const uint64_t* table_keys = nullptr;
  const int32_t* table_vals = nullptr;
  uint32_t table_mask = 0;
  float voxel_size = 0.25f;
  const float* centroids = nullptr;
  const float* normals = nullptr;
  const int32_t* live_counts = nullptr;
  const int32_t* fov_hits = nullptr;
  const int32_t* free_rejects = nullptr;
  const float* max_cos_inc = nullptr;
  bool has_observability = false;
};

__global__ void update_surfel_observability_kernel(
    int num_surfels,
    const float* __restrict__ centroids,
    const float* __restrict__ normals,
    SurfelObservabilityInput obs,
    float max_theta,
    int32_t* __restrict__ fov_hits,
    int32_t* __restrict__ free_rejects,
    float* __restrict__ max_cos_inc) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= num_surfels || obs.cam.width <= 0 || obs.cam.height <= 0) return;

  using namespace raster::detail;
  const f3 w = {centroids[idx * 3 + 0], centroids[idx * 3 + 1], centroids[idx * 3 + 2]};
  const f3 n_w = {normals[idx * 3 + 0], normals[idx * 3 + 1], normals[idx * 3 + 2]};

  const f3 t0 = make_f3(obs.cam.t_w2c[0], obs.cam.t_w2c[1], obs.cam.t_w2c[2]);
  const f3 p_c0 = mul_mat3(obs.cam.R_w2c, w) + t0;

  float u = 0.0f, v = 0.0f;
  f3 p_s{};
  float s_shutter = 0.0f;
  if (!project_cam0_point_rs(obs.cam, p_c0, max_theta, u, v, 0.0f, &p_s, &s_shutter, false)) {
    return;
  }

  const float r_len = sqrtf(p_s.x * p_s.x + p_s.y * p_s.y + p_s.z * p_s.z);
  if (!(r_len > 0.1f) || !isfinite(r_len)) return;
  if (obs.cam.model_id == 1 && !(p_s.z > 0.1f)) return;

  if (!isfinite(u) || !isfinite(v) ||
      u < 0.0f || u >= float(obs.cam.width) ||
      v < 0.0f || v >= float(obs.cam.height)) {
    return;
  }

  const int px = min(max(int(floorf(u)), 0), obs.cam.width - 1);
  const int py = min(max(int(floorf(v)), 0), obs.cam.height - 1);
  const size_t pix_idx = size_t(py) * size_t(obs.cam.width) + size_t(px);

  if (obs.mask_band != nullptr) {
    const uint8_t band = obs.mask_band[pix_idx];
    if (band < static_cast<uint8_t>(MaskBand::Transition)) return;
  }

  // Metric ray distance matches 3DGUT rasterizer expected_depth / median_depth / GeosunPre depth_u16.
  const float d_surfel = r_len;

  // Rotate TRUE LAS surfel normal into readout-line camera frame; view vector toward camera = -p_s / r_len.
  f3 n_c = mul_mat3(obs.cam.R_w2c, n_w);
  if (obs.cam.has_rolling_shutter && s_shutter != 0.0f) {
    const f3 sw = make_f3(s_shutter * obs.cam.rs_rot[0],
                          s_shutter * obs.cam.rs_rot[1],
                          s_shutter * obs.cam.rs_rot[2]);
    n_c = so3_exp_vec(sw, n_c);
  }
  const float cos_inc = fminf(fabsf(-(p_s.x * n_c.x + p_s.y * n_c.y + p_s.z * n_c.z) / r_len), 1.0f);

  bool hit_by_prior = false;
  bool rejected_by_prior = false;
  if (obs.prior_surface_depth != nullptr) {
    const float d_prior_raw = obs.prior_surface_depth[pix_idx];
    const float d_prior = fabsf(d_prior_raw);
    if (d_prior > 0.0f && isfinite(d_prior)) {
      const float tol_hit = fmaxf(0.08f, 0.05f * d_prior);
      const float tol_free = fmaxf(0.12f, 0.06f * d_surfel);
      if (fabsf(d_surfel - d_prior) <= tol_hit) {
        fov_hits[idx] += 1;
        if (isfinite(cos_inc) && cos_inc > max_cos_inc[idx]) {
          max_cos_inc[idx] = cos_inc;
        }
        hit_by_prior = true;
      } else if (d_prior_raw > 0.0f && d_prior > d_surfel + tol_free) {
        // Only Solid (+d_prior_raw) may reject foreground surfels via prior free-space;
        // Transition (-d_prior_raw, e.g. glass/foliage/wire) must not reject LAS surfels.
        if (cos_inc >= 0.10f &&
            depth_patch_is_smooth(obs.prior_surface_depth, obs.cam.width, obs.cam.height,
                                  px, py, d_prior, 0.10f, 0.08f)) {
          free_rejects[idx] += 1;
          rejected_by_prior = true;
        }
      }
    }
  }

  bool rejected_by_median = false;
  if (!hit_by_prior && !rejected_by_prior && obs.use_median_reject &&
      obs.rendered_median_depth != nullptr && cos_inc >= 0.15f &&
      (obs.rendered_alpha == nullptr || obs.rendered_alpha[pix_idx] >= 0.85f)) {
    const float d_med = obs.rendered_median_depth[pix_idx];
    if (d_med > d_surfel + fmaxf(0.18f, 0.10f * d_surfel) && isfinite(d_med) &&
        depth_patch_is_smooth(obs.rendered_median_depth, obs.cam.width, obs.cam.height,
                              px, py, d_med, 0.10f, 0.08f)) {
      free_rejects[idx] += 1;
      rejected_by_median = true;
    }
  }

  // Depthless mode: only count an observation hit when median-depth free-space did not reject it.
  if (obs.prior_surface_depth == nullptr && !rejected_by_median) {
    fov_hits[idx] += 1;
    if (isfinite(cos_inc) && cos_inc > max_cos_inc[idx]) {
      max_cos_inc[idx] = cos_inc;
    }
  }
}

__global__ void count_surfel_splats_kernel(
    const uint64_t* __restrict__ table_keys,
    const int32_t* __restrict__ table_vals,
    uint32_t table_mask,
    float voxel_size,
    const float* __restrict__ centroids,
    const float* __restrict__ normals,
    int num_splats,
    const float* __restrict__ means,
    const float* __restrict__ logit_opacities,
    const uint8_t* __restrict__ free_mask,
    int32_t* __restrict__ live_counts) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= num_splats) return;
  if (free_mask != nullptr && free_mask[i] != 0u) return;

  const float op = 1.0f / (1.0f + expf(-logit_opacities[i]));
  if (!(op >= 0.05f)) return;

  const float inv_v = 1.0f / voxel_size;
  const float mx = means[i * 3 + 0];
  const float my = means[i * 3 + 1];
  const float mz = means[i * 3 + 2];
  int64_t ix = 0, iy = 0, iz = 0;
  if (!coord_to_voxel(mx, inv_v, 0.0f, ix) ||
      !coord_to_voxel(my, inv_v, 0.0f, iy) ||
      !coord_to_voxel(mz, inv_v, 0.0f, iz)) {
    return;
  }
  const int32_t slot = lookup_surfel_slot(table_keys, table_vals, table_mask, ix, iy, iz);
  if (slot < 0) return;

  const float dx = mx - centroids[slot * 3 + 0];
  const float dy = my - centroids[slot * 3 + 1];
  const float dz = mz - centroids[slot * 3 + 2];
  const float d_perp = dx * normals[slot * 3 + 0] +
                       dy * normals[slot * 3 + 1] +
                       dz * normals[slot * 3 + 2];
  if (fabsf(d_perp) < 0.10f) {
    atomicAdd(live_counts + slot, 1);
  }
}

__global__ void splat_regularizers_kernel(
    int N,
    int work_n,
    int image_pixels,
    int iter,
    float scale_decay,
    SplatRegularizerConfig cfg,
    SurfelTablePod surfel_tbl,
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
    const float* __restrict__ trans_frac_ema,
    const float* __restrict__ frame_transition_weight,
    const float* __restrict__ frame_fg_weight,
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

      const float surfel_ramp =
          (cfg.surfel_ramp_iters > 0)
              ? clampf(float(iter - cfg.surfel_start_iter) / float(cfg.surfel_ramp_iters), 0.0f, 1.0f)
              : 1.0f;
      const bool need_surfel_prior =
          is_touched && cfg.use_surfel_prior && cfg.grazing_scale > 0.0f &&
          quats != nullptr && iter >= cfg.surfel_start_iter && surfel_ramp > 0.0f &&
          op > cfg.surfel_op_min_active;
      const bool need_sky_nullspace =
          is_touched && cfg.sky_nullspace_reg > 0.0f && sky_sh_coeffs_dev != nullptr &&
          sh0 != nullptr && v_logit_opacities != nullptr && w_frame_src != nullptr &&
          image_pixels > 0 && (!box.enabled || outside_cropbox);
      const bool need_sky_shield = need_sky_nullspace && (!box.enabled || !cfg.crop_to_cropbox);

      int32_t best_s = -1;
      float best_abs_dp = 0.10f;
      float best_dp = 0.0f;
      float best_cx = 0.0f, best_cy = 0.0f, best_cz = 0.0f;
      float best_nx = 0.0f, best_ny = 0.0f, best_nz = 0.0f;
      if ((need_surfel_prior || need_sky_shield) &&
          surfel_tbl.table_keys != nullptr && surfel_tbl.table_vals != nullptr) {
        const float V = surfel_tbl.voxel_size;
        const float inv_V = 1.0f / V;
        int64_t bx = 0, by = 0, bz = 0;
        if (coord_to_voxel(mx, inv_V, -0.5f, bx) &&
            coord_to_voxel(my, inv_V, -0.5f, by) &&
            coord_to_voxel(mz, inv_V, -0.5f, bz)) {
          const float max_tang_sq = V * V;
          for (int dz = 0; dz <= 1; ++dz) {
            for (int dy = 0; dy <= 1; ++dy) {
              for (int dx = 0; dx <= 1; ++dx) {
                const int32_t sv = lookup_surfel_slot(
                    surfel_tbl.table_keys, surfel_tbl.table_vals, surfel_tbl.table_mask,
                    bx + dx, by + dy, bz + dz);
                if (sv < 0) continue;
                const float scx = surfel_tbl.centroids[sv * 3 + 0];
                const float scy = surfel_tbl.centroids[sv * 3 + 1];
                const float scz = surfel_tbl.centroids[sv * 3 + 2];
                const float snx = surfel_tbl.normals[sv * 3 + 0];
                const float sny = surfel_tbl.normals[sv * 3 + 1];
                const float snz = surfel_tbl.normals[sv * 3 + 2];
                const float vx = mx - scx;
                const float vy = my - scy;
                const float vz = mz - scz;
                const float dp = vx * snx + vy * sny + vz * snz;
                const float abs_dp = fabsf(dp);
                if (!(abs_dp < best_abs_dp)) continue;
                const float tx = vx - dp * snx;
                const float ty = vy - dp * sny;
                const float tz = vz - dp * snz;
                if (tx * tx + ty * ty + tz * tz < max_tang_sq) {
                  best_s = sv;
                  best_abs_dp = abs_dp;
                  best_dp = dp;
                  best_cx = scx; best_cy = scy; best_cz = scz;
                  best_nx = snx; best_ny = sny; best_nz = snz;
                }
              }
            }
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

        // Sky nullspace regularization: push translucent sky-colored above-horizon outside-cropbox
        // splats transparent, while shielding real planar LAS walls when cropbox is disabled.
        const bool shielded_by_las_plane =
            need_sky_shield && best_s >= 0 &&
            !(surfel_tbl.has_observability && surfel_tbl.free_rejects != nullptr &&
              surfel_tbl.free_rejects[best_s] > 0 &&
              compute_surfel_trust_weight(surfel_tbl.fov_hits[best_s], surfel_tbl.free_rejects[best_s]) <= 0.0f);
        if (need_sky_nullspace && !shielded_by_las_plane) {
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
          constexpr float kLogScaleRegFloor = -27.631021f;  // log(1e-12f)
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

        // Per-splat out-of-gamut hinge (dynamic dc_max_rgb)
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

      // 2. Voxel-based GrazingSurfelPrior (0.25 m planar LAS surfels, 2x2x2 dual-grid lookup)
      bool surfel_thick_applied = false;
      if (need_surfel_prior && best_s >= 0) {
        const float V = surfel_tbl.voxel_size;
        {
          bool obs_ok = true;
          float cos_inc = 0.0f;
          float surfel_trust = 1.0f;
          if (surfel_tbl.has_observability) {
            const int32_t hits = surfel_tbl.fov_hits[best_s];
            if (hits <= 0) {
              obs_ok = false;
            } else {
              cos_inc = surfel_tbl.max_cos_inc[best_s];
              if (surfel_tbl.free_rejects != nullptr) {
                surfel_trust = compute_surfel_trust_weight(hits, surfel_tbl.free_rejects[best_s]);
              }
            }
          } else {
            // Single-frame isolated fallback (e.g. unit tests without update_observability):
            // ALWAYS uses the TRUE LAS surfel normal (best_n), NEVER the splat's own tilted normal.
            const float rx = cam_x - best_cx;
            const float ry = cam_y - best_cy;
            const float rz = cam_z - best_cz;
            const float inv_r = rsqrtf(rx * rx + ry * ry + rz * rz + 1e-12f);
            cos_inc = fminf(fabsf((rx * best_nx + ry * best_ny + rz * best_nz) * inv_r), 1.0f);
          }

          float splat_trust = 1.0f;
          if (behind_distrust != nullptr) {
            splat_trust = 1.0f - clampf(behind_distrust[i], 0.0f, 1.0f);
          } else {
            const float w_acc = splat_weight_accum ? splat_weight_accum[i] : 0.0f;
            const float distrust_ratio =
                (behind_distrust_accum && w_acc > 0.25f) ? (behind_distrust_accum[i] / w_acc) : 0.0f;
            splat_trust = 1.0f - clampf((distrust_ratio - 0.50f) / 0.50f, 0.0f, 1.0f);
          }
          const float w_trust = surfel_trust * splat_trust;

          if (obs_ok && w_trust > 0.0f) {
            const float denom_cos = fmaxf(cfg.grazing_cos_hi - cfg.grazing_cos_lo, 1e-4f);
            const float t_g = clampf((cfg.grazing_cos_hi - cos_inc) / denom_cos, 0.0f, 1.0f);
            const float w_graze = t_g * t_g * (3.0f - 2.0f * t_g);
            const float w_thick_eff = fmaxf(w_graze, cfg.front_thick_scale);

            const float dp_scaled = best_dp / 0.04f;
            const float w_plane_gate = expf(-0.5f * dp_scaled * dp_scaled);
            const float w_base = cfg.grazing_scale * surfel_ramp * w_trust * w_plane_gate * w_pix;
            const float w_graze_gate = w_base * w_graze;
            const float w_thick_gate = w_base * w_thick_eff;

            if (w_graze_gate > 0.0f || w_thick_gate > 0.0f) {
              float qw = quats[i * 4 + 0];
              float qx = quats[i * 4 + 1];
              float qy = quats[i * 4 + 2];
              float qz = quats[i * 4 + 3];
              const float inv_qn = rsqrtf(qw * qw + qx * qx + qy * qy + qz * qz + 1e-12f);
              qw *= inv_qn; qx *= inv_qn; qy *= inv_qn; qz *= inv_qn;

              float s_arr[3];
              float s2[3];
              float u[3];
              float R_cols[3][3];
#pragma unroll
              for (int k = 0; k < 3; ++k) {
                const float lsc = clampf(ls[k], -12.0f, 2.0f);
                s_arr[k] = expf(lsc);
                s2[k] = s_arr[k] * s_arr[k];
                quat_basis_column(qw, qx, qy, qz, k, R_cols[k]);
                u[k] = R_cols[k][0] * best_nx + R_cols[k][1] * best_ny + R_cols[k][2] * best_nz;
              }

              float d_log_s[3] = {0.0f, 0.0f, 0.0f};
              float v_q_norm[4] = {0.0f, 0.0f, 0.0f, 0.0f};
              const float s_max = fmaxf(fmaxf(s_arr[0], s_arr[1]), s_arr[2]);
              const bool allow_cov_op = (s_max <= cfg.surfel_giant_s_max);

              // Term 1: Projected normal-axis thickness sigma_n = sqrt(sum_k s_k^2 (r_k . n_v)^2)
              // with C1 4 mm floor (flattens tilted long axes onto LAS plane without crushing s_min).
              if (cfg.surfel_w_thick > 0.0f && w_thick_gate > 0.0f) {
                surfel_thick_applied = true;
                const float sigma_n2 = s2[0] * u[0] * u[0] + s2[1] * u[1] * u[1] + s2[2] * u[2] * u[2];
                const float sigma_n = sqrtf(fmaxf(sigma_n2, 0.0f));
                if (sigma_n > cfg.thickness_floor_m) {
                  const float excess = sigma_n - cfg.thickness_floor_m;
                  const float tau_sq = cfg.surfel_tau_n * cfg.surfel_tau_n;
                  const float denom_n = tau_sq + excess * excess;
                  l_surfel += 0.5f * w_thick_gate * cfg.surfel_w_thick * log1pf((excess * excess) / tau_sq);
                  const float g_sn2 = (w_thick_gate * cfg.surfel_w_thick * excess) / (2.0f * sigma_n * denom_n);
#pragma unroll
                  for (int k = 0; k < 3; ++k) {
                    const bool scale_in_bounds = (ls[k] > -12.0f && ls[k] < 2.0f);
                    if (scale_in_bounds) {
                      d_log_s[k] += 2.0f * g_sn2 * s2[k] * u[k] * u[k];
                    }
                    if (v_quats != nullptr) {
                      const float coeff_r = 2.0f * g_sn2 * s2[k] * u[k];
                      const float v_rk[3] = {coeff_r * best_nx, coeff_r * best_ny, coeff_r * best_nz};
                      vjp_quat_basis_column(qw, qx, qy, qz, k, v_rk, v_q_norm);
                    }
                  }
                }
              }

              // Term 2: Grazing in-plane minor tangential radius floor b_perp >= r_cov
              // (prevents 1D needle/thin-strip shrinkage holes in grazing corridors).
              if (cfg.surfel_w_cov > 0.0f && w_graze_gate > 0.0f && allow_cov_op) {
                const float max_n = fmaxf(fmaxf(fabsf(best_nx), fabsf(best_ny)), fabsf(best_nz));
                const float area_v = (V * V) / fmaxf(max_n, 0.5f);
                const int cnt = max(surfel_tbl.live_counts != nullptr ? surfel_tbl.live_counts[best_s] : 1, 1);
                const float h_eff = sqrtf(area_v / float(cnt));
                const float r_cov = clampf(0.50f * h_eff, cfg.surfel_r_cov_min, cfg.surfel_r_cov_max);

                const float T_p = s2[0] * (1.0f - u[0] * u[0]) +
                                  s2[1] * (1.0f - u[1] * u[1]) +
                                  s2[2] * (1.0f - u[2] * u[2]);
                const float D_p = s2[1] * s2[2] * u[0] * u[0] +
                                  s2[0] * s2[2] * u[1] * u[1] +
                                  s2[0] * s2[1] * u[2] * u[2];
                const float eps = 1e-4f * fmaxf(T_p, 1e-8f);
                const float disc = fmaxf(0.0f, T_p * T_p - 4.0f * D_p);
                const float delta = sqrtf(disc + eps * eps);
                const float b_perp2 = (2.0f * D_p) / fmaxf(T_p + delta, 1e-12f);

                if (b_perp2 > 1e-12f && b_perp2 < r_cov * r_cov) {
                  const float gap = fminf(logf(r_cov) - 0.5f * logf(b_perp2), 2.5f);
                  l_surfel += 0.5f * w_graze_gate * cfg.surfel_w_cov * gap * gap;
                  const float dT[3] = {1.0f - u[0] * u[0], 1.0f - u[1] * u[1], 1.0f - u[2] * u[2]};
                  const float dD[3] = {
                      s2[1] * u[2] * u[2] + s2[2] * u[1] * u[1],
                      s2[0] * u[2] * u[2] + s2[2] * u[0] * u[0],
                      s2[0] * u[1] * u[1] + s2[1] * u[0] * u[0],
                  };
#pragma unroll
                  for (int k = 0; k < 3; ++k) {
                    const float db2_ds2 = (dD[k] - b_perp2 * dT[k]) / delta;
                    const float dlogb_dlogs = clampf((s2[k] / b_perp2) * db2_ds2, 0.0f, 1.0f);
                    d_log_s[k] += -(w_graze_gate * cfg.surfel_w_cov) * gap * dlogb_dlogs;
                  }
                }
              }

              if (v_log_scales != nullptr) {
#pragma unroll
                for (int k = 0; k < 3; ++k) {
                  if (d_log_s[k] != 0.0f) {
                    v_log_scales[i * 3 + k] += d_log_s[k];
                  }
                }
              }

              if (v_quats != nullptr && cfg.surfel_w_thick > 0.0f && w_thick_gate > 0.0f) {
                const float dot_qv =
                    v_q_norm[0] * qw + v_q_norm[1] * qx + v_q_norm[2] * qy + v_q_norm[3] * qz;
                v_quats[i * 4 + 0] += (v_q_norm[0] - dot_qv * qw) * inv_qn;
                v_quats[i * 4 + 1] += (v_q_norm[1] - dot_qv * qx) * inv_qn;
                v_quats[i * 4 + 2] += (v_q_norm[2] - dot_qv * qy) * inv_qn;
                v_quats[i * 4 + 3] += (v_q_norm[3] - dot_qv * qz) * inv_qn;
              }

              // Term 3: One-sided grazing opacity floor
              if (v_logit_opacities != nullptr && cfg.surfel_w_op > 0.0f && w_graze_gate > 0.0f &&
                  allow_cov_op && op < cfg.grazing_op_floor) {
                const float def = cfg.grazing_op_floor - op;
                l_surfel += 0.5f * w_graze_gate * cfg.surfel_w_op * def * def;
                v_logit_opacities[i] += -(w_graze_gate * cfg.surfel_w_op) * def * dop_dlop;
              }

              // Term 4: Deadband plane tether (keeps grazing surfels anchored within 20 mm of LAS plane)
              if (v_means != nullptr && cfg.surfel_w_plane > 0.0f && w_graze_gate > 0.0f &&
                  best_abs_dp > cfg.surfel_plane_deadband) {
                const float err = copysignf(best_abs_dp - cfg.surfel_plane_deadband, best_dp);
                l_surfel += 0.5f * w_graze_gate * cfg.surfel_w_plane * err * err;
                const float coef = (w_graze_gate * cfg.surfel_w_plane) * err;
                v_means[i * 3 + 0] += coef * best_nx;
                v_means[i * 3 + 1] += coef * best_ny;
                v_means[i * 3 + 2] += coef * best_nz;
              }
            }
          }
        }
      }

      // 2b. Uncovered solid spherical-blob flattening: active only when GrazingSurfelPrior did not
      // already constrain thickness (e.g. LAS voids) and after normal_loss has oriented k_min.
      // Shrinks ONLY s_min toward max(solid_blob_floor_m, solid_blob_max_ratio * s_mid) on opaque
      // Solid splats, leaving tangent scales, fine objects (<8 mm), Sky, and Transition untouched.
      const float blob_ramp =
          (cfg.solid_blob_ramp_iters > 0)
              ? clampf(float(iter - cfg.solid_blob_start_iter) / float(cfg.solid_blob_ramp_iters), 0.0f, 1.0f)
              : 1.0f;
      if (!surfel_thick_applied && is_touched && cfg.solid_blob_flat_weight > 0.0f &&
          v_log_scales != nullptr && iter >= cfg.solid_blob_start_iter && blob_ramp > 0.0f) {
        const float op_denom = fmaxf(cfg.solid_blob_op_hi - cfg.solid_blob_op_lo, 1e-4f);
        const float op_gate = clampf((op - cfg.solid_blob_op_lo) / op_denom, 0.0f, 1.0f);
        bool fg_present = true;
        float trans_frac = (trans_frac_ema != nullptr) ? clampf(trans_frac_ema[i], 0.0f, 1.0f) : 0.0f;
        if (frame_fg_weight != nullptr) {
          const float fg_w = fmaxf(frame_fg_weight[i], 0.0f);
          if (fg_w <= 1e-4f) {
            fg_present = false;
          } else if (frame_transition_weight != nullptr) {
            trans_frac = fmaxf(trans_frac, clampf(frame_transition_weight[i] / fg_w, 0.0f, 1.0f));
          }
        }
        const float solid_gate = fg_present ? clampf(1.0f - 2.0f * trans_frac, 0.0f, 1.0f) : 0.0f;
        const float w_blob = cfg.solid_blob_flat_weight * blob_ramp * op_gate * solid_gate * w_pix;
        if (w_blob > 0.0f) {
          const float sc[3] = {
              expf(clampf(ls[0], -12.0f, 2.0f)),
              expf(clampf(ls[1], -12.0f, 2.0f)),
              expf(clampf(ls[2], -12.0f, 2.0f))};
          int k_min = 0;
          if (sc[1] < sc[k_min]) k_min = 1;
          if (sc[2] < sc[k_min]) k_min = 2;
          const int ka = (k_min == 0) ? 1 : 0;
          const int kb = (k_min == 2) ? 1 : 2;
          const float s_min = sc[k_min];
          const float s_mid = fminf(sc[ka], sc[kb]);
          const float target_floor = fmaxf(cfg.solid_blob_floor_m, cfg.solid_blob_max_ratio * s_mid);
          if (s_min > target_floor && ls[k_min] > -12.0f && ls[k_min] < 2.0f) {
            const float excess = s_min - target_floor;
            const float tau_sq = cfg.surfel_tau_n * cfg.surfel_tau_n;
            const float denom_b = tau_sq + excess * excess;
            l_geom += 0.5f * w_blob * log1pf((excess * excess) / tau_sq);
            v_log_scales[i * 3 + k_min] += (w_blob * excess * s_min) / denom_b;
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

void GrazingSurfelPrior::reset() {
  num_surfels_ = 0;
  table_mask_ = 0;
  voxel_size_ = 0.25f;
  obs_updates_ = 0;
  table_keys_.free();
  table_vals_.free();
  centroids_.free();
  normals_.free();
  live_counts_.free();
  fov_hits_.free();
  free_rejects_.free();
  max_cos_inc_.free();
}

bool GrazingSurfelPrior::build_from_points(
    const float* ref_means_dev,
    int ref_count,
    float voxel_size,
    cudaStream_t stream,
    const uint8_t* ref_free_mask_dev,
    const OrientedCropBox* cropbox) {
  reset();
  if (!(voxel_size > 0.0f) || !std::isfinite(voxel_size) ||
      ref_count <= 0 || ref_means_dev == nullptr) {
    return false;
  }

  std::vector<float> h_pts(size_t(ref_count) * 3u);
  GSPLAT_CUDA_CHECK(cudaMemcpyAsync(
      h_pts.data(), ref_means_dev, h_pts.size() * sizeof(float),
      cudaMemcpyDeviceToHost, stream));
  std::vector<uint8_t> h_free;
  if (ref_free_mask_dev != nullptr) {
    h_free.resize(size_t(ref_count));
    GSPLAT_CUDA_CHECK(cudaMemcpyAsync(
        h_free.data(), ref_free_mask_dev, h_free.size() * sizeof(uint8_t),
        cudaMemcpyDeviceToHost, stream));
  }
  GSPLAT_CUDA_CHECK(cudaStreamSynchronize(stream));

  const double inv_v = 1.0 / double(voxel_size);
  std::unordered_map<uint64_t, VoxelAccum> voxels;
  voxels.reserve(std::min<size_t>(size_t(ref_count) / 8u + 1u, 262144u));

  const bool use_box = (cropbox != nullptr && cropbox->enabled);
  for (int i = 0; i < ref_count; ++i) {
    if (!h_free.empty() && h_free[size_t(i)] != 0u) continue;
    const float fx = h_pts[size_t(i) * 3u + 0u];
    const float fy = h_pts[size_t(i) * 3u + 1u];
    const float fz = h_pts[size_t(i) * 3u + 2u];
    if (!std::isfinite(fx) || !std::isfinite(fy) || !std::isfinite(fz)) continue;
    if (use_box && !point_in_cropbox_reg(fx, fy, fz, *cropbox)) continue;

    const double px = double(fx);
    const double py = double(fy);
    const double pz = double(fz);
    const double vx = std::floor(px * inv_v);
    const double vy = std::floor(py * inv_v);
    const double vz = std::floor(pz * inv_v);
    if (!std::isfinite(vx) || !std::isfinite(vy) || !std::isfinite(vz) ||
        std::abs(vx) >= double(kSurfelCoordBias - 2) ||
        std::abs(vy) >= double(kSurfelCoordBias - 2) ||
        std::abs(vz) >= double(kSurfelCoordBias - 2)) {
      continue;
    }
    const int64_t ix = static_cast<int64_t>(vx);
    const int64_t iy = static_cast<int64_t>(vy);
    const int64_t iz = static_cast<int64_t>(vz);
    const uint64_t key = pack_surfel_voxel_key(ix, iy, iz);
    if (key == kEmptySurfelKey) continue;

    auto [it, inserted] = voxels.try_emplace(key);
    VoxelAccum& acc = it->second;
    if (inserted) {
      acc.p0x = px; acc.p0y = py; acc.p0z = pz;
    }
    const double dx = px - acc.p0x;
    const double dy = py - acc.p0y;
    const double dz = pz - acc.p0z;
    acc.sx += dx; acc.sy += dy; acc.sz += dz;
    acc.sxx += dx * dx; acc.sxy += dx * dy; acc.sxz += dx * dz;
    acc.syy += dy * dy; acc.syz += dy * dz; acc.szz += dz * dz;
    ++acc.count;
  }

  std::vector<uint64_t> accepted_keys;
  std::vector<float> centroids_h;
  std::vector<float> normals_h;
  std::vector<int32_t> counts_h;

  for (const auto& [key, acc] : voxels) {
    if (acc.count < 5) continue;
    const double inv_n = 1.0 / double(acc.count);
    const double mx = acc.sx * inv_n;
    const double my = acc.sy * inv_n;
    const double mz = acc.sz * inv_n;

    double cov[3][3] = {
        {acc.sxx * inv_n - mx * mx, acc.sxy * inv_n - mx * my, acc.sxz * inv_n - mx * mz},
        {acc.sxy * inv_n - mx * my, acc.syy * inv_n - my * my, acc.syz * inv_n - my * mz},
        {acc.sxz * inv_n - mx * mz, acc.syz * inv_n - my * mz, acc.szz * inv_n - mz * mz},
    };

    std::array<double, 3> evals{};
    double V[3][3]{};
    jacobi_eigen_3x3_host(cov, evals, V);

    const double l0 = evals[0];
    const double l1 = evals[1];
    const double l2 = evals[2];
    if (!(l1 > 1.0e-8) || !(l2 > 1.0e-8)) continue;
    if ((l0 / l1) >= 0.04 || (l1 / l2) <= 0.25 || std::sqrt(l1) < 0.015) continue;

    double nx = V[0][0];
    double ny = V[1][0];
    double nz = V[2][0];
    const double n_len = std::sqrt(nx * nx + ny * ny + nz * nz);
    if (!(n_len > 1.0e-12) || !std::isfinite(n_len)) continue;
    nx /= n_len; ny /= n_len; nz /= n_len;

    double dom = nx;
    if (std::abs(ny) > std::abs(dom)) dom = ny;
    if (std::abs(nz) > std::abs(dom)) dom = nz;
    if (dom < 0.0) {
      nx = -nx; ny = -ny; nz = -nz;
    }

    accepted_keys.push_back(key);
    centroids_h.push_back(float(acc.p0x + mx));
    centroids_h.push_back(float(acc.p0y + my));
    centroids_h.push_back(float(acc.p0z + mz));
    normals_h.push_back(float(nx));
    normals_h.push_back(float(ny));
    normals_h.push_back(float(nz));
    counts_h.push_back(acc.count);
  }

  if (accepted_keys.empty()) {
    return false;
  }

  const size_t M = accepted_keys.size();
  size_t table_size = 16;
  while (table_size < M * 2u) {
    table_size <<= 1u;
  }
  const uint32_t mask = static_cast<uint32_t>(table_size - 1u);

  std::vector<uint64_t> keys_table(table_size, kEmptySurfelKey);
  std::vector<int32_t> vals_table(table_size, -1);
  for (size_t s = 0; s < M; ++s) {
    const uint64_t key = accepted_keys[s];
    uint32_t slot = hash_surfel_key(key) & mask;
    while (vals_table[slot] >= 0) {
      slot = (slot + 1u) & mask;
    }
    keys_table[slot] = key;
    vals_table[slot] = static_cast<int32_t>(s);
  }

  num_surfels_ = M;
  table_mask_ = mask;
  voxel_size_ = voxel_size;
  obs_updates_ = 0;

  table_keys_.upload(keys_table, stream);
  table_vals_.upload(vals_table, stream);
  centroids_.upload(centroids_h, stream);
  normals_.upload(normals_h, stream);
  live_counts_.upload(counts_h, stream);
  fov_hits_.resize(M, stream);
  fov_hits_.zero(stream);
  free_rejects_.resize(M, stream);
  free_rejects_.zero(stream);
  max_cos_inc_.resize(M, stream);
  max_cos_inc_.zero(stream);
  GSPLAT_CUDA_CHECK(cudaStreamSynchronize(stream));
  return true;
}

void GrazingSurfelPrior::update_observability(
    const SurfelObservabilityInput& obs,
    cudaStream_t stream) {
  if (!is_ready() || obs.cam.width <= 0 || obs.cam.height <= 0) return;

  const float max_theta =
      (obs.cam.model_id == 5)
          ? ((obs.cam.max_theta > 0.0f) ? obs.cam.max_theta : raster::detail::fisheye_max_theta(obs.cam.dist))
          : raster::detail::kPi;

  const int M = static_cast<int>(num_surfels_);
  update_surfel_observability_kernel<<<(M + 255) / 256, 256, 0, stream>>>(
      M, centroids_.data(), normals_.data(), obs, max_theta,
      fov_hits_.data(), free_rejects_.data(), max_cos_inc_.data());
  GSPLAT_CUDA_CHECK(cudaGetLastError());
  ++obs_updates_;
}

void GrazingSurfelPrior::refresh_live_counts(
    const float* means_dev,
    const float* logit_opacities_dev,
    const uint8_t* free_mask_dev,
    int count,
    cudaStream_t stream) {
  if (!is_ready()) return;
  live_counts_.zero(stream);
  if (count <= 0 || means_dev == nullptr || logit_opacities_dev == nullptr) return;

  count_surfel_splats_kernel<<<(count + 255) / 256, 256, 0, stream>>>(
      table_keys_.data(), table_vals_.data(), table_mask_, voxel_size_,
      centroids_.data(), normals_.data(),
      count, means_dev, logit_opacities_dev, free_mask_dev, live_counts_.data());
  GSPLAT_CUDA_CHECK(cudaGetLastError());
}

void GrazingSurfelPrior::reset_observability(cudaStream_t stream) {
  obs_updates_ = 0;
  if (num_surfels_ > 0) {
    fov_hits_.zero(stream);
    free_rejects_.zero(stream);
    max_cos_inc_.zero(stream);
  }
}

GrazingSurfelStats GrazingSurfelPrior::query_stats(cudaStream_t stream) const {
  GrazingSurfelStats st{};
  st.total_surfels = num_surfels_;
  if (num_surfels_ == 0) return st;

  std::vector<int32_t> h_hits, h_rej;
  std::vector<float> h_cos;
  fov_hits_.download(h_hits, stream);
  free_rejects_.download(h_rej, stream);
  max_cos_inc_.download(h_cos, stream);
  GSPLAT_CUDA_CHECK(cudaStreamSynchronize(stream));

  for (size_t i = 0; i < num_surfels_; ++i) {
    if (h_hits[i] > 0) {
      ++st.observed_surfels;
      if (h_cos[i] < 0.35f) ++st.grazing_surfels;
      if (h_cos[i] < 0.15f) ++st.strong_grazing_surfels;
    }
    if (compute_surfel_trust_weight(h_hits[i], h_rej[i]) < 0.5f && h_rej[i] > 0) {
      ++st.rejected_surfels;
    }
  }
  return st;
}

bool GrazingSurfelPrior::download_surfels(
    std::vector<float>& out_centroids,
    std::vector<float>& out_normals,
    cudaStream_t stream) const {
  out_centroids.clear();
  out_normals.clear();
  if (num_surfels_ == 0) return false;
  centroids_.download(out_centroids, stream);
  normals_.download(out_normals, stream);
  GSPLAT_CUDA_CHECK(cudaStreamSynchronize(stream));
  return true;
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

  SurfelTablePod tbl{};
  if (is_ready()) {
    tbl.table_keys = table_keys_.data();
    tbl.table_vals = table_vals_.data();
    tbl.table_mask = table_mask_;
    tbl.voxel_size = voxel_size_;
    tbl.centroids = centroids_.data();
    tbl.normals = normals_.data();
    tbl.live_counts = live_counts_.data();
    tbl.fov_hits = fov_hits_.data();
    tbl.free_rejects = free_rejects_.data();
    tbl.max_cos_inc = max_cos_inc_.data();
    tbl.has_observability = (obs_updates_ > 0);
  }

  splat_regularizers_kernel<<<(work_n + 255) / 256, 256, 0, stream>>>(
      in.count, work_n, in.image_pixels, in.iter, scale_decay, cfg, tbl,
      in.cam_pos[0], in.cam_pos[1], in.cam_pos[2],
      in.sky_up[0], in.sky_up[1], in.sky_up[2],
      in.cropbox,
      in.vis_gids,
      in.means, in.quats, in.log_scales, in.logit_opacities, in.sh0, in.sb_lobes,
      in.free_mask, in.max_screen_share_accum, in.frame_screen_share,
      in.behind_distrust_accum, in.behind_distrust, in.splat_weight_accum, in.frame_blend_weight,
      in.splat_touched, in.trans_frac_ema, in.frame_transition_weight, in.frame_fg_weight,
      in.sky_sh_coeffs_dev,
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
