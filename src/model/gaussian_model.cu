/* Copyright (c) 2026 Geosun. All rights reserved. */

#include "model/gaussian_model.hpp"
#include "base/cuda_check.hpp"

#include <cub/cub.cuh>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <thread>

namespace geosun::splat {

namespace {

// --- Host KD-Tree for exact 3-NN initial scale computation ---

struct KdNode {
  float split_val = 0.0f;
  uint8_t axis = 0;
  uint32_t left = 0;
  uint32_t right = 0;
  uint32_t start = 0;
  uint32_t end = 0;
  bool is_leaf = false;
};

class FlatKdTree3D {
 public:
  explicit FlatKdTree3D(const float* pts, size_t n) : pts_(pts), n_(n) {
    indices_.resize(n);
    std::iota(indices_.begin(), indices_.end(), uint32_t{0});
    if (n == 0) return;
    nodes_.reserve(std::max<size_t>(1, n / 8));
    build(0, static_cast<uint32_t>(n), 0);
  }

  void knn3(uint32_t query_idx, float out_d2[3]) const noexcept {
    out_d2[0] = out_d2[1] = out_d2[2] = std::numeric_limits<float>::infinity();
    if (nodes_.empty()) return;
    const float qx = pts_[query_idx * 3 + 0];
    const float qy = pts_[query_idx * 3 + 1];
    const float qz = pts_[query_idx * 3 + 2];

    struct StackEntry {
      uint32_t node;
      float dist2;
    };
    // Fixed stack avoids dynamic heap allocation per query.
    StackEntry stack[64];
    int sp = 0;
    stack[sp++] = {0u, 0.0f};

    while (sp > 0) {
      const StackEntry entry = stack[--sp];
      if (entry.dist2 >= out_d2[2]) {
        continue;
      }
      const KdNode& node = nodes_[entry.node];
      if (node.is_leaf) {
        for (uint32_t k = node.start; k < node.end; ++k) {
          const uint32_t idx = indices_[k];
          if (idx == query_idx) continue;
          const float dx = pts_[idx * 3 + 0] - qx;
          const float dy = pts_[idx * 3 + 1] - qy;
          const float dz = pts_[idx * 3 + 2] - qz;
          const float d2 = dx * dx + dy * dy + dz * dz;
          if (d2 < out_d2[2]) {
            if (d2 < out_d2[0]) {
              out_d2[2] = out_d2[1];
              out_d2[1] = out_d2[0];
              out_d2[0] = d2;
            } else if (d2 < out_d2[1]) {
              out_d2[2] = out_d2[1];
              out_d2[1] = d2;
            } else {
              out_d2[2] = d2;
            }
          }
        }
        continue;
      }

      const float q_coord = (node.axis == 0) ? qx : (node.axis == 1 ? qy : qz);
      const float diff = q_coord - node.split_val;
      const uint32_t near_child = (diff <= 0.0f) ? node.left : node.right;
      const uint32_t far_child = (diff <= 0.0f) ? node.right : node.left;
      const float d2_plane = diff * diff;

      if (d2_plane < out_d2[2] && sp < 63) {
        stack[sp++] = {far_child, d2_plane};
      }
      if (sp < 63) {
        stack[sp++] = {near_child, 0.0f};
      }
    }
  }

 private:
  uint32_t build(uint32_t start, uint32_t end, int depth) {
    const uint32_t node_idx = static_cast<uint32_t>(nodes_.size());
    nodes_.emplace_back();

    if (end - start <= 16 || depth >= 48) {
      nodes_[node_idx].is_leaf = true;
      nodes_[node_idx].start = start;
      nodes_[node_idx].end = end;
      return node_idx;
    }

    float min_c[3] = {std::numeric_limits<float>::infinity(),
                      std::numeric_limits<float>::infinity(),
                      std::numeric_limits<float>::infinity()};
    float max_c[3] = {-std::numeric_limits<float>::infinity(),
                      -std::numeric_limits<float>::infinity(),
                      -std::numeric_limits<float>::infinity()};
    for (uint32_t i = start; i < end; ++i) {
      const float* p = pts_ + indices_[i] * 3;
      for (int a = 0; a < 3; ++a) {
        min_c[a] = std::min(min_c[a], p[a]);
        max_c[a] = std::max(max_c[a], p[a]);
      }
    }

    uint8_t axis = 0;
    float best_span = max_c[0] - min_c[0];
    if (max_c[1] - min_c[1] > best_span) {
      best_span = max_c[1] - min_c[1];
      axis = 1;
    }
    if (max_c[2] - min_c[2] > best_span) {
      axis = 2;
    }

    const uint32_t mid = start + (end - start) / 2;
    std::nth_element(
        indices_.begin() + start, indices_.begin() + mid, indices_.begin() + end,
        [this, axis](uint32_t a, uint32_t b) {
          return pts_[a * 3 + axis] < pts_[b * 3 + axis];
        });

    const float split_val = pts_[indices_[mid] * 3 + axis];
    nodes_[node_idx].axis = axis;
    nodes_[node_idx].split_val = split_val;
    nodes_[node_idx].is_leaf = false;

    const uint32_t left = build(start, mid, depth + 1);
    const uint32_t right = build(mid, end, depth + 1);
    nodes_[node_idx].left = left;
    nodes_[node_idx].right = right;
    return node_idx;
  }

  const float* pts_ = nullptr;
  size_t n_ = 0;
  std::vector<uint32_t> indices_;
  std::vector<KdNode> nodes_;
};

// --- CUDA kernels for compaction & SkyboxSH ---

__global__ void build_active_flags_kernel(const uint8_t* free_mask,
                                          uint32_t* active_flags,
                                          size_t n) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    active_flags[i] = (free_mask[i] == 0) ? 1u : 0u;
  }
}

__global__ void compact_splats_kernel(size_t n,
                                      int num_sb_lobes,
                                      const uint8_t* free_mask,
                                      const uint32_t* prefix_offsets,
                                      const float* src_means,
                                      const float* src_quats,
                                      const float* src_log_scales,
                                      const float* src_logit_opacities,
                                      const float* src_sh0,
                                      const float* src_sb_lobes,
                                      float* dst_means,
                                      float* dst_quats,
                                      float* dst_log_scales,
                                      float* dst_logit_opacities,
                                      float* dst_sh0,
                                      float* dst_sb_lobes,
                                      uint8_t* dst_free_mask) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n || free_mask[i] != 0) return;
  const size_t dst = static_cast<size_t>(prefix_offsets[i]);

  for (int k = 0; k < 3; ++k) {
    dst_means[dst * 3 + k] = src_means[i * 3 + k];
    dst_log_scales[dst * 3 + k] = src_log_scales[i * 3 + k];
    dst_sh0[dst * 3 + k] = src_sh0[i * 3 + k];
  }
  for (int k = 0; k < 4; ++k) {
    dst_quats[dst * 4 + k] = src_quats[i * 4 + k];
  }
  dst_logit_opacities[dst] = src_logit_opacities[i];
  dst_free_mask[dst] = 0;

  const int sb_stride = num_sb_lobes * 6;
  for (int k = 0; k < sb_stride; ++k) {
    dst_sb_lobes[dst * sb_stride + k] = src_sb_lobes[i * sb_stride + k];
  }
}

struct SkyboxCamParams {
  int width;
  int height;
  float fx;
  float fy;
  float cx;
  float cy;
  float dist[4];
  float max_theta;
  uint8_t model_id;
  float R_w2c[9];
  bool has_rolling_shutter;
  bool rs_readout_rows;
  float rs_rot[3];
};

__device__ __host__ inline void eval_sh_deg3(float x, float y, float z, float out_b[16]) {
  // Real spherical harmonics degree 0..3 (Condon-Shortley sign omitted as standard in 3DGS).
  constexpr float C0 = 0.28209479177387814f;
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

  const float xx = x * x, yy = y * y, zz = z * z;
  const float xy = x * y, yz = y * z, xz = x * z;

  out_b[0] = C0;
  out_b[1] = -C1 * y;
  out_b[2] = C1 * z;
  out_b[3] = -C1 * x;

  out_b[4] = C2_0 * xy;
  out_b[5] = C2_1 * yz;
  out_b[6] = C2_2 * (2.0f * zz - xx - yy);
  out_b[7] = C2_3 * xz;
  out_b[8] = C2_4 * (xx - yy);

  out_b[9] = C3_0 * y * (3.0f * xx - yy);
  out_b[10] = C3_1 * xy * z;
  out_b[11] = C3_2 * y * (4.0f * zz - xx - yy);
  out_b[12] = C3_3 * z * (2.0f * zz - 3.0f * xx - 3.0f * yy);
  out_b[13] = C3_4 * x * (4.0f * zz - xx - yy);
  out_b[14] = C3_5 * z * (xx - yy);
  out_b[15] = C3_6 * x * (xx - 3.0f * yy);
}

__device__ inline void so3_exp_transpose_apply(const float w[3],
                                               float vx,
                                               float vy,
                                               float vz,
                                               float& ox,
                                               float& oy,
                                               float& oz) {
  // Applies Exp(-[w]_x) = Exp([w]_x)^T to vector v.
  const float wx = -w[0], wy = -w[1], wz = -w[2];
  const float theta2 = wx * wx + wy * wy + wz * wz;
  if (theta2 < 1e-12f) {
    ox = vx + (wy * vz - wz * vy);
    oy = vy + (wz * vx - wx * vz);
    oz = vz + (wx * vy - wy * vx);
    return;
  }
  const float theta = sqrtf(theta2);
  const float inv_t = 1.0f / theta;
  const float kx = wx * inv_t, ky = wy * inv_t, kz = wz * inv_t;
  const float c = cosf(theta);
  const float s = sinf(theta);
  const float kdotv = kx * vx + ky * vy + kz * vz;
  const float cx = ky * vz - kz * vy;
  const float cy = kz * vx - kx * vz;
  const float cz = kx * vy - ky * vx;
  ox = vx * c + cx * s + kx * kdotv * (1.0f - c);
  oy = vy * c + cy * s + ky * kdotv * (1.0f - c);
  oz = vz * c + cz * s + kz * kdotv * (1.0f - c);
}

__host__ __device__ inline float skybox_fisheye_max_theta(const float dist[4]) {
  constexpr float kMax = 3.1315927f;
  auto theta_d = [&](float t) {
    const float t2 = t * t;
    const float t4 = t2 * t2;
    const float t6 = t4 * t2;
    const float t8 = t4 * t4;
    return t * (1.0f + dist[0] * t2 + dist[1] * t4 + dist[2] * t6 + dist[3] * t8);
  };
  auto dtheta_d = [&](float t) {
    const float t2 = t * t;
    const float t4 = t2 * t2;
    const float t6 = t4 * t2;
    const float t8 = t4 * t4;
    return 1.0f + 3.0f * dist[0] * t2 + 5.0f * dist[1] * t4 +
           7.0f * dist[2] * t6 + 9.0f * dist[3] * t8;
  };
  float prev_t = 0.0f;
  for (int i = 1; i <= 64; ++i) {
    const float t = (kMax * float(i)) / 64.0f;
    if (dtheta_d(t) <= 0.05f || theta_d(t) <= 0.0f) {
      float lo = prev_t, hi = t;
      for (int it = 0; it < 16; ++it) {
        const float mid = 0.5f * (lo + hi);
        if (dtheta_d(mid) > 0.05f && theta_d(mid) > 0.0f) lo = mid;
        else hi = mid;
      }
      return lo;
    }
    prev_t = t;
  }
  return kMax;
}

__device__ inline void pixel_world_ray(int px,
                                       int py,
                                       const SkyboxCamParams& cam,
                                       float& dx_w,
                                       float& dy_w,
                                       float& dz_w) {
  const float u = (static_cast<float>(px) + 0.5f - cam.cx) / cam.fx;
  const float v = (static_cast<float>(py) + 0.5f - cam.cy) / cam.fy;

  float rx = 0.0f, ry = 0.0f, rz = 1.0f;
  if (cam.model_id == 5) {
    // OpenCV fisheye unprojection clamped to monotonic domain fisheye_max_theta(dist).
    const float theta_d = hypotf(u, v);
    if (theta_d < 1e-7f) {
      rx = u;
      ry = v;
      rz = 1.0f;
    } else {
      const float max_theta = (cam.max_theta > 0.0f) ? cam.max_theta : skybox_fisheye_max_theta(cam.dist);
      float theta = fminf(theta_d, max_theta);
      for (int iter = 0; iter < 8; ++iter) {
        const float t2 = theta * theta;
        const float t4 = t2 * t2;
        const float t6 = t4 * t2;
        const float t8 = t4 * t4;
        const float poly =
            1.0f + cam.dist[0] * t2 + cam.dist[1] * t4 + cam.dist[2] * t6 + cam.dist[3] * t8;
        const float dpoly = 1.0f + 3.0f * cam.dist[0] * t2 + 5.0f * cam.dist[1] * t4 +
                            7.0f * cam.dist[2] * t6 + 9.0f * cam.dist[3] * t8;
        const float f = theta * poly - theta_d;
        if (fabsf(dpoly) < 1e-6f) break;
        theta -= f / dpoly;
        theta = fmaxf(0.0f, fminf(theta, max_theta));
      }
      const float s = sinf(theta) / theta_d;
      rx = u * s;
      ry = v * s;
      rz = cosf(theta);
    }
  } else {
    const float inv_n = rsqrtf(u * u + v * v + 1.0f);
    rx = u * inv_n;
    ry = v * inv_n;
    rz = inv_n;
  }

  if (cam.has_rolling_shutter) {
    const float s = cam.rs_readout_rows
                        ? ((static_cast<float>(py) + 0.5f - 0.5f * cam.height) / cam.height)
                        : ((static_cast<float>(px) + 0.5f - 0.5f * cam.width) / cam.width);
    const float sw[3] = {s * cam.rs_rot[0], s * cam.rs_rot[1], s * cam.rs_rot[2]};
    float ox = 0.0f, oy = 0.0f, oz = 0.0f;
    so3_exp_transpose_apply(sw, rx, ry, rz, ox, oy, oz);
    rx = ox;
    ry = oy;
    rz = oz;
  }

  // d_world = R_w2c^T * d_cam
  const float* R = cam.R_w2c;
  const float wx = R[0] * rx + R[3] * ry + R[6] * rz;
  const float wy = R[1] * rx + R[4] * ry + R[7] * rz;
  const float wz = R[2] * rx + R[5] * ry + R[8] * rz;
  const float inv_l = rsqrtf(wx * wx + wy * wy + wz * wz + 1e-12f);
  dx_w = wx * inv_l;
  dy_w = wy * inv_l;
  dz_w = wz * inv_l;
}

__global__ void render_skybox_bg_kernel(SkyboxCamParams cam,
                                        const float* coeffs,
                                        float* out_bg_rgb_chw) {
  const int px = blockIdx.x * blockDim.x + threadIdx.x;
  const int py = blockIdx.y * blockDim.y + threadIdx.y;
  if (px >= cam.width || py >= cam.height) return;

  float wx = 0.0f, wy = 0.0f, wz = 0.0f;
  pixel_world_ray(px, py, cam, wx, wy, wz);

  float basis[16];
  eval_sh_deg3(wx, wy, wz, basis);

  const size_t plane = static_cast<size_t>(cam.width) * cam.height;
  const size_t idx = static_cast<size_t>(py) * cam.width + px;

  for (int c = 0; c < 3; ++c) {
    float val = 0.5f;
    const float* cc = coeffs + c * 16;
    for (int k = 0; k < 16; ++k) {
      val += cc[k] * basis[k];
    }
    out_bg_rgb_chw[c * plane + idx] = fmaxf(0.0f, val);
  }
}

__global__ void accumulate_skybox_grad_kernel(SkyboxCamParams cam,
                                              const float* coeffs,
                                              const float* v_bg_rgb_chw,
                                              float* grad_coeffs) {
  __shared__ float smem[48];
  const int tid = threadIdx.y * blockDim.x + threadIdx.x;
  if (tid < 48) {
    smem[tid] = 0.0f;
  }
  __syncthreads();

  const int px = blockIdx.x * blockDim.x + threadIdx.x;
  const int py = blockIdx.y * blockDim.y + threadIdx.y;

  float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f;
  bool has_grad = false;
  if (px < cam.width && py < cam.height) {
    const size_t plane = static_cast<size_t>(cam.width) * cam.height;
    const size_t idx = static_cast<size_t>(py) * cam.width + px;
    g0 = v_bg_rgb_chw[0 * plane + idx];
    g1 = v_bg_rgb_chw[1 * plane + idx];
    g2 = v_bg_rgb_chw[2 * plane + idx];
    has_grad = (g0 != 0.0f) || (g1 != 0.0f) || (g2 != 0.0f);
  }

  // Warp-level early-exit: ~80% of foreground/Ignore pixels have zero skybox grad;
  // skip Newton fisheye unproject, degree-3 SH evaluation, and all 240 warp shuffles.
  const unsigned int grad_mask = __ballot_sync(0xFFFFFFFFu, has_grad);
  if (grad_mask != 0u) {
    float local_basis[16]{};
    float local_v[3]{0.0f, 0.0f, 0.0f};
    if (has_grad) {
      float wx = 0.0f, wy = 0.0f, wz = 0.0f;
      pixel_world_ray(px, py, cam, wx, wy, wz);
      eval_sh_deg3(wx, wy, wz, local_basis);

      const float raw_g[3] = {g0, g1, g2};
#pragma unroll
      for (int c = 0; c < 3; ++c) {
        if (raw_g[c] == 0.0f) continue;
        float val = 0.5f;
        const float* cc = coeffs + c * 16;
#pragma unroll
        for (int k = 0; k < 16; ++k) {
          val += cc[k] * local_basis[k];
        }
        if (val > 0.0f || raw_g[c] < 0.0f) {
          local_v[c] = raw_g[c];
        }
      }
    }

    const int lane = tid & 31;
#pragma unroll
    for (int k = 0; k < 16; ++k) {
#pragma unroll
      for (int c = 0; c < 3; ++c) {
        float sum = local_v[c] * local_basis[k];
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
          sum += __shfl_down_sync(0xFFFFFFFFu, sum, offset);
        }
        if (lane == 0 && sum != 0.0f) {
          atomicAdd(&smem[c * 16 + k], sum);
        }
      }
    }
  }
  __syncthreads();

  if (tid < 48 && smem[tid] != 0.0f) {
    atomicAdd(&grad_coeffs[tid], smem[tid]);
  }
}

__global__ void skybox_adam_step_kernel(float* coeffs,
                                        const float* grads,
                                        float* exp_avg,
                                        float* exp_avg_sq,
                                        float lr,
                                        float beta1,
                                        float beta2,
                                        float eps,
                                        float bias_corr1,
                                        float bias_corr2) {
  const int idx = threadIdx.x;
  if (idx >= 48) return;
  const float g = grads[idx];
  if (!isfinite(g)) return;
  const float m = beta1 * exp_avg[idx] + (1.0f - beta1) * g;
  const float v = beta2 * exp_avg_sq[idx] + (1.0f - beta2) * g * g;
  exp_avg[idx] = m;
  exp_avg_sq[idx] = v;
  const float m_hat = m / bias_corr1;
  const float v_hat = v / bias_corr2;
  coeffs[idx] -= lr * m_hat / (sqrtf(v_hat) + eps);
}

SkyboxCamParams make_skybox_cam(const CameraFrameMeta& cam, int width, int height) {
  SkyboxCamParams p{};
  p.width = width;
  p.height = height;
  const float sx = (cam.width > 0) ? static_cast<float>(width) / static_cast<float>(cam.width) : 1.0f;
  const float sy = (cam.height > 0) ? static_cast<float>(height) / static_cast<float>(cam.height) : 1.0f;
  p.fx = cam.fx * sx;
  p.fy = cam.fy * sy;
  p.cx = cam.cx * sx;
  p.cy = cam.cy * sy;
  for (int i = 0; i < 4; ++i) p.dist[i] = cam.dist[i];
  p.max_theta = (cam.model_id == 5) ? skybox_fisheye_max_theta(p.dist) : 3.1315927f;
  p.model_id = cam.model_id;
  for (int i = 0; i < 9; ++i) p.R_w2c[i] = cam.R_w2c[i];
  p.has_rolling_shutter = cam.has_rolling_shutter;
  p.rs_readout_rows = cam.rs_readout_rows;
  for (int i = 0; i < 3; ++i) p.rs_rot[i] = cam.rs_rot[i];
  return p;
}

}  // namespace

// --- GaussianModel methods ---

void GaussianModel::reserve(size_t cap, cudaStream_t stream) {
  means.reserve(cap * 3, stream);
  quats.reserve(cap * 4, stream);
  log_scales.reserve(cap * 3, stream);
  logit_opacities.reserve(cap, stream);
  sh0.reserve(cap * 3, stream);
  sb_lobes.reserve(cap * static_cast<size_t>(num_sb_lobes) * 6, stream);
  free_mask.reserve(cap, stream);
}

void GaussianModel::resize(size_t n, cudaStream_t stream) {
  means.resize(n * 3, stream);
  quats.resize(n * 4, stream);
  log_scales.resize(n * 3, stream);
  logit_opacities.resize(n, stream);
  sh0.resize(n * 3, stream);
  sb_lobes.resize(n * static_cast<size_t>(num_sb_lobes) * 6, stream);
  free_mask.resize(n, stream);
}

void GaussianModel::clear() noexcept {
  means.clear();
  quats.clear();
  log_scales.clear();
  logit_opacities.clear();
  sh0.clear();
  sb_lobes.clear();
  free_mask.clear();
}

size_t GaussianModel::active_count(cudaStream_t stream) const {
  const size_t n = count();
  if (n == 0) return 0;

  GpuBuffer<uint32_t> flags;
  flags.resize(n, stream);
  constexpr int kBlock = 256;
  const int grid = static_cast<int>((n + kBlock - 1) / kBlock);
  build_active_flags_kernel<<<grid, kBlock, 0, stream>>>(free_mask.data(), flags.data(), n);
  GSPLAT_CUDA_CHECK(cudaGetLastError());

  GpuBuffer<uint32_t> total_out;
  total_out.resize(1, stream);
  size_t temp_bytes = 0;
  GSPLAT_CUDA_CHECK(cub::DeviceReduce::Sum(
      nullptr, temp_bytes, flags.data(), total_out.data(), static_cast<int>(n), stream));
  GpuBuffer<uint8_t> temp;
  temp.resize(temp_bytes, stream);
  GSPLAT_CUDA_CHECK(cub::DeviceReduce::Sum(
      temp.data(), temp_bytes, flags.data(), total_out.data(), static_cast<int>(n), stream));

  uint32_t host_total = 0;
  GSPLAT_CUDA_CHECK(cudaMemcpyAsync(
      &host_total, total_out.data(), sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
  GSPLAT_CUDA_CHECK(cudaStreamSynchronize(stream));
  return static_cast<size_t>(host_total);
}

void GaussianModel::compact_deleted(cudaStream_t stream) {
  const size_t n = count();
  if (n == 0) return;

  GpuBuffer<uint32_t> flags;
  GpuBuffer<uint32_t> offsets;
  flags.resize(n, stream);
  offsets.resize(n, stream);

  constexpr int kBlock = 256;
  const int grid = static_cast<int>((n + kBlock - 1) / kBlock);
  build_active_flags_kernel<<<grid, kBlock, 0, stream>>>(free_mask.data(), flags.data(), n);
  GSPLAT_CUDA_CHECK(cudaGetLastError());

  size_t temp_bytes = 0;
  GSPLAT_CUDA_CHECK(cub::DeviceScan::ExclusiveSum(
      nullptr, temp_bytes, flags.data(), offsets.data(), static_cast<int>(n), stream));
  GpuBuffer<uint8_t> temp;
  temp.resize(temp_bytes, stream);
  GSPLAT_CUDA_CHECK(cub::DeviceScan::ExclusiveSum(
      temp.data(), temp_bytes, flags.data(), offsets.data(), static_cast<int>(n), stream));

  uint32_t last_flag = 0;
  uint32_t last_off = 0;
  GSPLAT_CUDA_CHECK(cudaMemcpyAsync(
      &last_flag, flags.data() + (n - 1), sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
  GSPLAT_CUDA_CHECK(cudaMemcpyAsync(
      &last_off, offsets.data() + (n - 1), sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
  GSPLAT_CUDA_CHECK(cudaStreamSynchronize(stream));

  const size_t new_n = static_cast<size_t>(last_off + last_flag);
  if (new_n == n) return;
  if (new_n == 0) {
    clear();
    return;
  }

  GpuBuffer<float> new_means, new_quats, new_scales, new_opac, new_sh0, new_sb;
  GpuBuffer<uint8_t> new_mask;
  new_means.resize(new_n * 3, stream);
  new_quats.resize(new_n * 4, stream);
  new_scales.resize(new_n * 3, stream);
  new_opac.resize(new_n, stream);
  new_sh0.resize(new_n * 3, stream);
  new_sb.resize(new_n * static_cast<size_t>(num_sb_lobes) * 6, stream);
  new_mask.resize(new_n, stream);

  compact_splats_kernel<<<grid, kBlock, 0, stream>>>(
      n, num_sb_lobes, free_mask.data(), offsets.data(),
      means.data(), quats.data(), log_scales.data(), logit_opacities.data(),
      sh0.data(), sb_lobes.data(),
      new_means.data(), new_quats.data(), new_scales.data(), new_opac.data(),
      new_sh0.data(), new_sb.data(), new_mask.data());
  GSPLAT_CUDA_CHECK(cudaGetLastError());
  GSPLAT_CUDA_CHECK(cudaStreamSynchronize(stream));

  means = std::move(new_means);
  quats = std::move(new_quats);
  log_scales = std::move(new_scales);
  logit_opacities = std::move(new_opac);
  sh0 = std::move(new_sh0);
  sb_lobes = std::move(new_sb);
  free_mask = std::move(new_mask);
}

std::vector<float> GaussianModel::compute_initial_log_scales(std::span<const float> xyz,
                                                             float min_scale,
                                                             float max_scale) {
  const size_t n = xyz.size() / 3;
  std::vector<float> out(n * 3, std::log(std::clamp(0.05f, min_scale, max_scale)));
  if (n <= 1) return out;

  FlatKdTree3D tree(xyz.data(), n);
  const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
  const size_t num_workers = std::min<size_t>(std::min<size_t>(hw, 16u), std::max<size_t>(1u, n / 2048));
  auto worker = [&](size_t begin, size_t end) {
    for (size_t i = begin; i < end; ++i) {
      float d2[3];
      tree.knn3(static_cast<uint32_t>(i), d2);
      float d_list[3];
      int cnt = 0;
      for (int k = 0; k < 3; ++k) {
        if (std::isfinite(d2[k])) {
          d_list[cnt++] = std::sqrt(std::max(d2[k], 0.0f));
        }
      }
      float s0 = 0.05f;
      if (cnt >= 2) {
        std::sort(d_list, d_list + cnt);
        s0 = std::max(0.25f * (d_list[0] + d_list[1]), 1e-3f);
      } else if (cnt == 1) {
        s0 = std::max(0.5f * d_list[0], 1e-3f);
      }
      const float log_s = std::log(std::clamp(s0, min_scale, max_scale));
      out[i * 3 + 0] = log_s;
      out[i * 3 + 1] = log_s;
      out[i * 3 + 2] = log_s;
    }
  };
  if (num_workers <= 1) {
    worker(0, n);
  } else {
    std::vector<std::thread> threads;
    threads.reserve(num_workers);
    const size_t chunk = (n + num_workers - 1) / num_workers;
    for (size_t w = 0; w < num_workers; ++w) {
      const size_t b = w * chunk;
      const size_t e = std::min(n, b + chunk);
      if (b < e) {
        threads.emplace_back(worker, b, e);
      }
    }
    for (auto& t : threads) {
      t.join();
    }
  }
  return out;
}

float GaussianModel::compute_point_cloud_scale(std::span<const float> xyz) {
  const size_t n = xyz.size() / 3;
  if (n == 0) return 1.0f;

  double cx = 0.0, cy = 0.0, cz = 0.0;
  for (size_t i = 0; i < n; ++i) {
    cx += xyz[i * 3 + 0];
    cy += xyz[i * 3 + 1];
    cz += xyz[i * 3 + 2];
  }
  cx /= static_cast<double>(n);
  cy /= static_cast<double>(n);
  cz /= static_cast<double>(n);

  std::vector<float> radii(n);
  for (size_t i = 0; i < n; ++i) {
    const double dx = xyz[i * 3 + 0] - cx;
    const double dy = xyz[i * 3 + 1] - cy;
    const double dz = xyz[i * 3 + 2] - cz;
    radii[i] = static_cast<float>(std::sqrt(dx * dx + dy * dy + dz * dz));
  }
  const size_t idx95 = std::min(n - 1, static_cast<size_t>(0.95 * static_cast<double>(n)));
  std::nth_element(radii.begin(), radii.begin() + idx95, radii.end());
  return std::max(0.1f, radii[idx95] * 1.1f);
}

float GaussianModel::compute_median_scene_size(std::span<const float> xyz) {
  const size_t n = xyz.size() / 3;
  if (n < 2) return 1.0f;
  float spans[3] = {0.1f, 0.1f, 0.1f};
  std::vector<float> coords(n);
  const size_t i10 = static_cast<size_t>(0.10 * static_cast<double>(n - 1));
  const size_t i90 = static_cast<size_t>(0.90 * static_cast<double>(n - 1));
  for (int axis = 0; axis < 3; ++axis) {
    for (size_t i = 0; i < n; ++i) {
      coords[i] = xyz[i * 3 + static_cast<size_t>(axis)];
    }
    std::nth_element(coords.begin(), coords.begin() + static_cast<ptrdiff_t>(i10), coords.end());
    const float p10 = coords[i10];
    std::nth_element(coords.begin() + static_cast<ptrdiff_t>(i10),
                     coords.begin() + static_cast<ptrdiff_t>(i90),
                     coords.end());
    const float p90 = coords[i90];
    spans[axis] = std::max(0.0f, p90 - p10);
  }
  std::sort(spans, spans + 3);
  return std::max(0.1f, spans[1]);
}

float GaussianModel::compute_camera_extent(std::span<const CameraFrameMeta> frames) {
  if (frames.size() < 2) return 1.0f;
  std::vector<double> cx(frames.size()), cy(frames.size()), cz(frames.size());
  double mx = 0.0, my = 0.0, mz = 0.0;
  for (size_t i = 0; i < frames.size(); ++i) {
    const auto& f = frames[i];
    const double x = -(double(f.R_w2c[0]) * f.t_w2c[0] +
                       double(f.R_w2c[3]) * f.t_w2c[1] +
                       double(f.R_w2c[6]) * f.t_w2c[2]);
    const double y = -(double(f.R_w2c[1]) * f.t_w2c[0] +
                       double(f.R_w2c[4]) * f.t_w2c[1] +
                       double(f.R_w2c[7]) * f.t_w2c[2]);
    const double z = -(double(f.R_w2c[2]) * f.t_w2c[0] +
                       double(f.R_w2c[5]) * f.t_w2c[1] +
                       double(f.R_w2c[8]) * f.t_w2c[2]);
    cx[i] = x;
    cy[i] = y;
    cz[i] = z;
    mx += x;
    my += y;
    mz += z;
  }
  const double inv_n = 1.0 / static_cast<double>(frames.size());
  mx *= inv_n;
  my *= inv_n;
  mz *= inv_n;
  double max_d = 0.0;
  for (size_t i = 0; i < frames.size(); ++i) {
    const double dx = cx[i] - mx;
    const double dy = cy[i] - my;
    const double dz = cz[i] - mz;
    max_d = std::max(max_d, std::sqrt(dx * dx + dy * dy + dz * dz));
  }
  return std::max(1.0f, static_cast<float>(max_d * 1.1));
}

void GaussianModel::init_from_points(std::span<const float> xyz,
                                     std::span<const uint8_t> rgb,
                                     int sb_lobes_per_splat,
                                     float init_opacity,
                                     cudaStream_t stream) {
  if (xyz.size() % 3 != 0) {
    throw std::invalid_argument("GaussianModel::init_from_points: xyz size must be 3*N");
  }
  const size_t n = xyz.size() / 3;
  if (!rgb.empty() && rgb.size() != n * 3) {
    throw std::invalid_argument("GaussianModel::init_from_points: rgb size mismatch");
  }
  num_sb_lobes = sb_lobes_per_splat;
  scene_scale = compute_point_cloud_scale(xyz);

  if (n == 0) {
    clear();
    return;
  }

  std::vector<float> h_quats(n * 4, 0.0f);
  for (size_t i = 0; i < n; ++i) {
    h_quats[i * 4 + 0] = 1.0f;  // Identity quaternion (w, x, y, z)
  }
  const float p = std::clamp(init_opacity, 1e-4f, 1.0f - 1e-4f);
  const float logit_p = std::log(p / (1.0f - p));
  std::vector<float> h_opac(n, logit_p);

  std::vector<float> h_sh0(n * 3, 0.0f);
  if (!rgb.empty()) {
    for (size_t i = 0; i < n * 3; ++i) {
      const float c = static_cast<float>(rgb[i]) / 255.0f;
      h_sh0[i] = (c - 0.5f) / kShC0;
    }
  }

  const float median_size = compute_median_scene_size(xyz);
  const float max_init_scale = std::max(0.1f * median_size, 1e-2f);
  const std::vector<float> h_log_scales = compute_initial_log_scales(xyz, 1e-3f, max_init_scale);

  reserve(n, stream);
  means.upload(xyz, stream);
  quats.upload(h_quats, stream);
  log_scales.upload(h_log_scales, stream);
  logit_opacities.upload(h_opac, stream);
  sh0.upload(h_sh0, stream);
  if (num_sb_lobes > 0) {
    std::vector<float> h_sb(n * static_cast<size_t>(num_sb_lobes) * 6);
    for (int l = 0; l < num_sb_lobes; ++l) {
      const float theta = 0.95f + 0.55f * static_cast<float>(l % 3);
      const float phi = std::fmod(0.7f + 2.39996323f * static_cast<float>(l), 6.2831853f);
      for (size_t i = 0; i < n; ++i) {
        float* dst =
            h_sb.data() + (i * static_cast<size_t>(num_sb_lobes) + static_cast<size_t>(l)) * 6;
        dst[0] = -0.25f;
        dst[1] = -0.25f;
        dst[2] = -0.25f;
        dst[3] = theta;
        dst[4] = phi;
        dst[5] = 0.5f;
      }
    }
    sb_lobes.upload(h_sb, stream);
  } else {
    sb_lobes.resize(0, stream);
  }
  free_mask.resize(n, stream);
  free_mask.zero(stream);
  GSPLAT_CUDA_CHECK(cudaStreamSynchronize(stream));
}

// --- SkyboxSH methods ---

void SkyboxSH::init(bool closed_black, cudaStream_t stream) {
  locked_closed_black = closed_black;
  adam_step = 0;
  coeffs.resize(3 * kBasisCount, stream);
  grads.resize(3 * kBasisCount, stream);
  exp_avg.resize(3 * kBasisCount, stream);
  exp_avg_sq.resize(3 * kBasisCount, stream);

  std::vector<float> h_coeffs(48, 0.0f);
  if (closed_black) {
    // fmax(0.5 + (-0.5/C0) * C0, 0) = 0
    for (int c = 0; c < 3; ++c) {
      h_coeffs[c * 16 + 0] = -0.5f / kShC0;
    }
  }
  coeffs.upload(h_coeffs, stream);
  grads.zero(stream);
  exp_avg.zero(stream);
  exp_avg_sq.zero(stream);
  GSPLAT_CUDA_CHECK(cudaStreamSynchronize(stream));
}

void SkyboxSH::zero_grad(cudaStream_t stream) {
  if (!grads.empty()) {
    grads.zero(stream);
  }
}

void SkyboxSH::render_camera_bg(const CameraFrameMeta& cam,
                                int width,
                                int height,
                                float* out_bg_rgb_chw,
                                cudaStream_t stream) const {
  if (width <= 0 || height <= 0 || out_bg_rgb_chw == nullptr) return;
  if (locked_closed_black) {
    GSPLAT_CUDA_CHECK(cudaMemsetAsync(
        out_bg_rgb_chw, 0, size_t{3} * width * height * sizeof(float), stream));
    return;
  }
  const SkyboxCamParams p = make_skybox_cam(cam, width, height);
  const dim3 block(16, 16);
  const dim3 grid((width + 15) / 16, (height + 15) / 16);
  render_skybox_bg_kernel<<<grid, block, 0, stream>>>(p, coeffs.data(), out_bg_rgb_chw);
  GSPLAT_CUDA_CHECK(cudaGetLastError());
}

void SkyboxSH::accumulate_grad(const CameraFrameMeta& cam,
                               int width,
                               int height,
                               const float* v_bg_rgb_chw,
                               cudaStream_t stream) {
  if (locked_closed_black || width <= 0 || height <= 0 || v_bg_rgb_chw == nullptr) return;
  const SkyboxCamParams p = make_skybox_cam(cam, width, height);
  const dim3 block(16, 16);
  const dim3 grid((width + 15) / 16, (height + 15) / 16);
  accumulate_skybox_grad_kernel<<<grid, block, 0, stream>>>(
      p, coeffs.data(), v_bg_rgb_chw, grads.data());
  GSPLAT_CUDA_CHECK(cudaGetLastError());
}

void SkyboxSH::step_adam(float lr,
                         float beta1,
                         float beta2,
                         float eps,
                         cudaStream_t stream) {
  if (locked_closed_black || coeffs.empty()) return;
  ++adam_step;
  const float bc1 = 1.0f - std::pow(beta1, static_cast<float>(adam_step));
  const float bc2 = 1.0f - std::pow(beta2, static_cast<float>(adam_step));
  skybox_adam_step_kernel<<<1, 48, 0, stream>>>(
      coeffs.data(), grads.data(), exp_avg.data(), exp_avg_sq.data(),
      lr, beta1, beta2, eps, bc1, bc2);
  GSPLAT_CUDA_CHECK(cudaGetLastError());
}

void SkyboxSH::compute_shell_bounds(const std::vector<float>& active_means,
                                    float scene_scale,
                                    float out_center[3],
                                    float& out_radius) {
  const size_t n = active_means.size() / 3;
  if (n == 0) {
    out_center[0] = out_center[1] = out_center[2] = 0.0f;
    out_radius = std::max({10.0f, 4.0f * scene_scale});
    return;
  }
  std::vector<float> coord(n);
  for (int k = 0; k < 3; ++k) {
    for (size_t i = 0; i < n; ++i) coord[i] = active_means[i * 3 + k];
    const size_t i_lo = std::min(n - 1, static_cast<size_t>(std::floor(0.001 * double(n - 1))));
    const size_t i_hi = std::min(n - 1, static_cast<size_t>(std::floor(0.999 * double(n - 1))));
    std::nth_element(coord.begin(), coord.begin() + i_lo, coord.end());
    const float p01 = coord[i_lo];
    std::nth_element(coord.begin(), coord.begin() + i_hi, coord.end());
    const float p999 = coord[i_hi];
    out_center[k] = 0.5f * (p01 + p999);
  }
  std::vector<float> rad(n);
  for (size_t i = 0; i < n; ++i) {
    const float dx = active_means[i * 3 + 0] - out_center[0];
    const float dy = active_means[i * 3 + 1] - out_center[1];
    const float dz = active_means[i * 3 + 2] - out_center[2];
    rad[i] = std::sqrt(dx * dx + dy * dy + dz * dz);
  }
  const size_t i_995 = std::min(n - 1, static_cast<size_t>(std::floor(0.995 * double(n - 1))));
  const size_t i_999 = std::min(n - 1, static_cast<size_t>(std::floor(0.999 * double(n - 1))));
  std::nth_element(rad.begin(), rad.begin() + i_995, rad.end());
  const float p995 = rad[i_995];
  std::nth_element(rad.begin(), rad.begin() + i_999, rad.end());
  const float p999 = rad[i_999];
  out_radius = std::max({2.0f * p995, 1.3f * p999, 4.0f * std::max(scene_scale, 1.0f), 10.0f});
}

void SkyboxSH::build_skybox_shell_splats(float radius,
                                         int num_theta,
                                         int num_phi,
                                         std::vector<float>& out_means,
                                         std::vector<float>& out_quats,
                                         std::vector<float>& out_log_scales,
                                         std::vector<float>& out_logit_opacities,
                                         std::vector<float>& out_sh0,
                                         const float center[3]) const {
  out_means.clear();
  out_quats.clear();
  out_log_scales.clear();
  out_logit_opacities.clear();
  out_sh0.clear();
  if (locked_closed_black || num_theta <= 0 || num_phi <= 0) return;

  std::vector<float> h_coeffs;
  coeffs.download(h_coeffs);
  if (h_coeffs.size() < 48) return;

  const float cx = center ? center[0] : 0.0f;
  const float cy = center ? center[1] : 0.0f;
  const float cz = center ? center[2] : 0.0f;

  constexpr float kPi = 3.14159265358979323846f;
  const float d_theta = kPi / static_cast<float>(num_theta);
  const float d_phi = (2.0f * kPi) / static_cast<float>(num_phi);
  const float tangent_scale = std::max(1e-3f, 0.85f * radius * std::max(d_theta, d_phi));
  const float normal_scale = std::max(1e-3f, 0.05f * tangent_scale);
  const float log_t = std::log(tangent_scale);
  const float log_n = std::log(normal_scale);
  const float logit_op = std::log(0.995f / 0.005f);

  const size_t total = static_cast<size_t>(num_theta) * num_phi;
  out_means.reserve(total * 3);
  out_quats.reserve(total * 4);
  out_log_scales.reserve(total * 3);
  out_logit_opacities.reserve(total);
  out_sh0.reserve(total * 3);

  for (int it = 0; it < num_theta; ++it) {
    const float theta = (static_cast<float>(it) + 0.5f) * d_theta;
    const float sin_t = std::sin(theta);
    const float cos_t = std::cos(theta);
    for (int ip = 0; ip < num_phi; ++ip) {
      const float phi = (static_cast<float>(ip) + 0.5f) * d_phi;
      const float dx = sin_t * std::cos(phi);
      const float dy = sin_t * std::sin(phi);
      const float dz = cos_t;

      out_means.push_back(cx + radius * dx);
      out_means.push_back(cy + radius * dy);
      out_means.push_back(cz + radius * dz);

      // Rotate +Z axis onto (dx, dy, dz) so local Z is normal to shell.
      float qw = 1.0f + dz;
      float qx = -dy;
      float qy = dx;
      float qz = 0.0f;
      if (qw < 1e-6f) {
        qw = 0.0f;
        qx = 1.0f;
        qy = 0.0f;
        qz = 0.0f;
      } else {
        const float inv = 1.0f / std::sqrt(qw * qw + qx * qx + qy * qy + qz * qz);
        qw *= inv;
        qx *= inv;
        qy *= inv;
        qz *= inv;
      }
      out_quats.push_back(qw);
      out_quats.push_back(qx);
      out_quats.push_back(qy);
      out_quats.push_back(qz);

      out_log_scales.push_back(log_t);
      out_log_scales.push_back(log_t);
      out_log_scales.push_back(log_n);
      out_logit_opacities.push_back(logit_op);

      float basis[16];
      eval_sh_deg3(dx, dy, dz, basis);
      for (int c = 0; c < 3; ++c) {
        float val = 0.5f;
        for (int k = 0; k < 16; ++k) {
          val += h_coeffs[c * 16 + k] * basis[k];
        }
        val = std::max(0.0f, val);
        out_sh0.push_back((val - 0.5f) / kShC0);
      }
    }
  }
}

}  // namespace geosun::splat
