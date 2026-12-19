/* Copyright (c) 2026 Geosun. All rights reserved. */

#include "engine/density/mrnf_controller.hpp"

#include "base/cuda_check.hpp"

#include <cub/cub.cuh>
#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstring>

namespace geosun::splat {
namespace {

constexpr int kCapsuleChunk = 128;
constexpr int kCapsuleStride = 7;  // ax, ay, az, bx, by, bz, r_k

// Counter layout for Phase 1+2 kernel
enum PruneCounter : int {
  kCntFree = 0,
  kCntActiveBefore = 1,
  kCntPrunedDead = 2,
  kCntPrunedCapsule = 3,
  kCntPrunedGhost = 4,
  kCntPrunedStale = 5,
  kCntErrPos = 6,
  kNumPruneCounters = 7,
};

__device__ __forceinline__ float clampf(float x, float lo, float hi) {
  return fminf(fmaxf(x, lo), hi);
}

__device__ __forceinline__ uint32_t hash_u32(uint32_t v) {
  v ^= v >> 16u;
  v *= 2246822519u;
  v ^= v >> 13u;
  v *= 3266489917u;
  v ^= v >> 16u;
  return v;
}

__device__ __forceinline__ float gumbel_noise(int iter, int idx, uint32_t salt) {
  const uint32_t h = hash_u32(uint32_t(idx) * 747796405u ^ (uint32_t(iter) * 2891336453u) ^ salt);
  const float u = clampf((float(h) + 0.5f) / 4294967296.0f, 1e-6f, 1.0f - 1e-6f);
  return -logf(-logf(u));
}

__device__ __forceinline__ bool point_in_cropbox(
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

__device__ __forceinline__ float dist_sq_point_segment(
    float px, float py, float pz,
    float ax, float ay, float az,
    float bx, float by, float bz) {
  const float abx = bx - ax, aby = by - ay, abz = bz - az;
  const float apx = px - ax, apy = py - ay, apz = pz - az;
  const float ab2 = abx * abx + aby * aby + abz * abz;
  const float t = (ab2 > 1e-12f) ? clampf((apx * abx + apy * aby + apz * abz) / ab2, 0.0f, 1.0f) : 0.0f;
  const float dx = apx - t * abx;
  const float dy = apy - t * aby;
  const float dz = apz - t * abz;
  return dx * dx + dy * dy + dz * dz;
}

__device__ __forceinline__ void quat_col(float w, float x, float y, float z, int col, float out[3]) {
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

// One block (256 threads) per camera center computes exact 5th- and 10th-nearest active point
// distances (out_d5[c], out_d10[c]). When fewer than 10 active points exist, falls back to the
// farthest finite active point so sparse clouds remain well-defined.
__global__ void compute_station_d10_kernel(
    int num_cams,
    int num_points,
    const float* __restrict__ cam_xyz,
    const float* __restrict__ init_means,
    const uint8_t* __restrict__ init_free_mask,
    float* __restrict__ out_d5,
    float* __restrict__ out_d10) {
  constexpr int kK = 10;
  __shared__ float s_top[256][kK];

  const int c = blockIdx.x;
  if (c >= num_cams) return;
  const int tid = threadIdx.x;

  const float cx = cam_xyz[c * 3 + 0];
  const float cy = cam_xyz[c * 3 + 1];
  const float cz = cam_xyz[c * 3 + 2];

  float top[kK];
#pragma unroll
  for (int k = 0; k < kK; ++k) top[k] = FLT_MAX;

  for (int p = tid; p < num_points; p += 256) {
    if (init_free_mask != nullptr && init_free_mask[p] != 0u) continue;
    const float px = init_means[p * 3 + 0];
    const float py = init_means[p * 3 + 1];
    const float pz = init_means[p * 3 + 2];
    if (!isfinite(px) || !isfinite(py) || !isfinite(pz)) continue;
    const float dx = px - cx;
    const float dy = py - cy;
    const float dz = pz - cz;
    const float d2 = dx * dx + dy * dy + dz * dz;
    if (d2 < top[kK - 1]) {
      int pos = kK - 1;
      while (pos > 0 && d2 < top[pos - 1]) {
        top[pos] = top[pos - 1];
        --pos;
      }
      top[pos] = d2;
    }
  }

#pragma unroll
  for (int k = 0; k < kK; ++k) s_top[tid][k] = top[k];
  __syncthreads();

  for (int stride = 128; stride > 0; stride >>= 1) {
    if (tid < stride) {
      float merged[kK];
      int ia = 0, ib = 0;
#pragma unroll
      for (int k = 0; k < kK; ++k) {
        const float va = s_top[tid][ia];
        const float vb = s_top[tid + stride][ib];
        if (va <= vb) {
          merged[k] = va;
          ++ia;
        } else {
          merged[k] = vb;
          ++ib;
        }
      }
#pragma unroll
      for (int k = 0; k < kK; ++k) s_top[tid][k] = merged[k];
    }
    __syncthreads();
  }

  if (tid == 0) {
    int valid_n = 0;
    for (int k = 0; k < kK; ++k) {
      if (s_top[0][k] < 1e30f) ++valid_n;
    }
    if (valid_n == 0) {
      out_d5[c] = 0.0f;
      out_d10[c] = 0.0f;
    } else {
      const int idx5 = min(4, valid_n - 1);
      const int idx10 = valid_n - 1;
      out_d5[c] = sqrtf(fmaxf(s_top[0][idx5], 0.0f));
      out_d10[c] = sqrtf(fmaxf(s_top[0][idx10], 0.0f));
    }
  }
}

// One block (256 threads) per candidate capsule counts initial points inside the capsule (dist < r).
__global__ void count_points_in_capsules_kernel(
    int num_capsules,
    int num_points,
    const float* __restrict__ capsule_segs,
    const float* __restrict__ init_means,
    const uint8_t* __restrict__ init_free_mask,
    int* __restrict__ out_counts) {
  __shared__ int s_cnt[256];
  const int c = blockIdx.x;
  if (c >= num_capsules) return;
  const int tid = threadIdx.x;

  const float ax = capsule_segs[c * kCapsuleStride + 0];
  const float ay = capsule_segs[c * kCapsuleStride + 1];
  const float az = capsule_segs[c * kCapsuleStride + 2];
  const float bx = capsule_segs[c * kCapsuleStride + 3];
  const float by = capsule_segs[c * kCapsuleStride + 4];
  const float bz = capsule_segs[c * kCapsuleStride + 5];
  const float r = capsule_segs[c * kCapsuleStride + 6];
  const float r2 = r * r;

  const float min_x = fminf(ax, bx) - r;
  const float max_x = fmaxf(ax, bx) + r;
  const float min_y = fminf(ay, by) - r;
  const float max_y = fmaxf(ay, by) + r;
  const float min_z = fminf(az, bz) - r;
  const float max_z = fmaxf(az, bz) + r;

  int local_cnt = 0;
  if (r > 0.0f) {
    for (int p = tid; p < num_points; p += 256) {
      if (init_free_mask != nullptr && init_free_mask[p] != 0u) continue;
      const float px = init_means[p * 3 + 0];
      const float py = init_means[p * 3 + 1];
      const float pz = init_means[p * 3 + 2];
      if (px < min_x || px > max_x || py < min_y || py > max_y || pz < min_z || pz > max_z) continue;
      if (dist_sq_point_segment(px, py, pz, ax, ay, az, bx, by, bz) < r2) {
        ++local_cnt;
      }
    }
  }
  s_cnt[tid] = local_cnt;
  __syncthreads();

  for (int stride = 128; stride > 0; stride >>= 1) {
    if (tid < stride) s_cnt[tid] += s_cnt[tid + stride];
    __syncthreads();
  }
  if (tid == 0) {
    out_counts[c] = s_cnt[0];
  }
}

__global__ void fill_f32_kernel(int n, float val, float* __restrict__ out) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = val;
}

__global__ void fill_i32_kernel(int n, int32_t val, int32_t* __restrict__ out) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = val;
}

// Phase 1 + Phase 2: cross-window V-scaled EMA updates & universal hard pruning
__global__ void update_state_and_hard_prune_kernel(
    int count,
    int iter,
    int dt_steps,
    int grace_iters,
    int ghost_start,
    int stale_steps,
    float decay_peak,
    float decay_ema,
    MrnfConfig cfg,
    MrnfRefineMode mode,
    float scene_scale,
    OrientedCropBox box,
    int num_capsules,
    int num_chunks,
    const float* __restrict__ capsule_segs,
    const float* __restrict__ capsule_chunk_aabbs,
    const float* __restrict__ means,
    float* __restrict__ quats,
    const float* __restrict__ log_scales,
    const float* __restrict__ logit_opacities,
    const float* __restrict__ sh0,
    uint8_t* __restrict__ free_mask,
    const float* __restrict__ splat_error_accum,
    const uint32_t* __restrict__ error_view_count_accum,
    const float* __restrict__ marginal_sens_accum,
    const uint32_t* __restrict__ sens_view_count_accum,
    const float* __restrict__ transition_weight_accum,
    const float* __restrict__ transition_total_weight_accum,
    const float* __restrict__ splat_weight_accum,
    const float* __restrict__ blend_peak_accum,
    const uint32_t* __restrict__ rendered_count_accum,
    float* __restrict__ peak_blend,
    float* __restrict__ sens_ema,
    float* __restrict__ sens_views_ema,
    float* __restrict__ area_ema,
    float* __restrict__ trans_frac_ema,
    const int32_t* __restrict__ birth_iter,
    uint32_t* __restrict__ visit_state,
    float* __restrict__ view_err_out,
    uint8_t* __restrict__ inside_flags_out,
    int* __restrict__ free_slots,
    int* __restrict__ counters,
    float* __restrict__ err_sum_out) {
  __shared__ float s_segs[kCapsuleChunk * kCapsuleStride];
  __shared__ float s_aabb[6];

  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const bool valid = (i < count);
  const bool is_free = !valid || (free_mask[i] != 0u);

  float px = 0.0f, py = 0.0f, pz = 0.0f;
  if (valid && !is_free) {
    px = means[i * 3 + 0];
    py = means[i * 3 + 1];
    pz = means[i * 3 + 2];
  }

  // Adaptive v1.2.4 camera free-space capsule check (enabled in Full, CleanupOnly, and FinalCleanup)
  bool in_capsule = false;
  if (num_capsules > 0 && capsule_segs != nullptr && capsule_chunk_aabbs != nullptr) {
    const float r_cfg = cfg.camera_capsule_radius_m;  // <= 0 => uncapped per-capsule adaptive radius
    for (int ch = 0; ch < num_chunks; ++ch) {
      const int base = ch * kCapsuleChunk;
      const int chunk = min(kCapsuleChunk, num_capsules - base);
      if (threadIdx.x < 6) {
        s_aabb[threadIdx.x] = capsule_chunk_aabbs[ch * 6 + threadIdx.x];
      }
      for (int t = threadIdx.x; t < chunk * kCapsuleStride; t += blockDim.x) {
        s_segs[t] = capsule_segs[base * kCapsuleStride + t];
      }
      __syncthreads();

      if (!is_free && !in_capsule &&
          px >= s_aabb[0] && px <= s_aabb[3] &&
          py >= s_aabb[1] && py <= s_aabb[4] &&
          pz >= s_aabb[2] && pz <= s_aabb[5]) {
        for (int k = 0; k < chunk; ++k) {
          const int off = k * kCapsuleStride;
          const float rk = (r_cfg > 0.0f) ? fminf(s_segs[off + 6], r_cfg) : s_segs[off + 6];
          if (rk <= 0.0f) continue;
          const float d2 = dist_sq_point_segment(
              px, py, pz,
              s_segs[off + 0], s_segs[off + 1], s_segs[off + 2],
              s_segs[off + 3], s_segs[off + 4], s_segs[off + 5]);
          if (d2 < rk * rk) {
            in_capsule = true;
            break;
          }
        }
      }
      __syncthreads();
    }
  }

  if (!valid) return;

  if (is_free) {
    view_err_out[i] = 0.0f;
    inside_flags_out[i] = 0u;
    const int pos = atomicAdd(&counters[kCntFree], 1);
    free_slots[pos] = i;
    return;
  }

  atomicAdd(&counters[kCntActiveBefore], 1);

  // Phase 1: Update persistent cross-window states
  const uint32_t r_cnt = rendered_count_accum ? rendered_count_accum[i] : 0u;
  const uint32_t vs = visit_state[i];
  uint32_t total_renders = vs & 0xFFFFu;
  uint32_t unrendered_streak = (vs >> 16u) & 0xFFFFu;
  if (r_cnt > 0u) {
    total_renders = min(65535u, total_renders + r_cnt);
    unrendered_streak = 0u;
  } else {
    unrendered_streak = min(65535u, unrendered_streak + uint32_t(max(dt_steps, 1)));
  }
  visit_state[i] = (unrendered_streak << 16u) | total_renders;

  const float w_acc = splat_weight_accum ? fmaxf(splat_weight_accum[i], 0.0f) : 0.0f;
  const float cur_peak = blend_peak_accum
                             ? fmaxf(blend_peak_accum[i], 0.0f)
                             : ((w_acc > 0.0f && r_cnt > 0u) ? fminf(w_acc / float(r_cnt), 1.0f) : 0.0f);
  const float p_blend = fmaxf(peak_blend[i] * decay_peak, cur_peak);
  peak_blend[i] = p_blend;

  const float s_acc = marginal_sens_accum ? fmaxf(marginal_sens_accum[i], 0.0f) : 0.0f;
  const uint32_t s_vc = sens_view_count_accum ? sens_view_count_accum[i] : r_cnt;
  const float area_w_acc = transition_total_weight_accum
      ? fmaxf(transition_total_weight_accum[i], 0.0f)
      : w_acc;
  const float s_ema = sens_ema[i] * decay_ema + s_acc;
  const float sv_ema = sens_views_ema[i] * decay_ema + float(s_vc);
  const float a_ema = area_ema[i] * decay_ema + area_w_acc;
  sens_ema[i] = s_ema;
  sens_views_ema[i] = sv_ema;
  area_ema[i] = a_ema;

  if (transition_weight_accum != nullptr && transition_total_weight_accum != nullptr) {
    const float tw = fmaxf(transition_weight_accum[i], 0.0f);
    const float tfg = fmaxf(transition_total_weight_accum[i], 0.0f);
    if (tfg > 1e-4f) {
      const float f_cur = clampf(tw / tfg, 0.0f, 1.0f);
      trans_frac_ema[i] = 0.7f * trans_frac_ema[i] + 0.3f * f_cur;
    }
  }

  // Phase 2: Universal hard pruning checks (never culls by min scale!)
  const float ls0 = log_scales[i * 3 + 0];
  const float ls1 = log_scales[i * 3 + 1];
  const float ls2 = log_scales[i * 3 + 2];
  const float lop = logit_opacities[i];
  const float qw = quats[i * 4 + 0];
  const float qx = quats[i * 4 + 1];
  const float qy = quats[i * 4 + 2];
  const float qz = quats[i * 4 + 3];
  const float sh_r = sh0 ? sh0[i * 3 + 0] : 0.0f;
  const float sh_g = sh0 ? sh0[i * 3 + 1] : 0.0f;
  const float sh_b = sh0 ? sh0[i * 3 + 2] : 0.0f;

  const bool finite_ok = isfinite(px) && isfinite(py) && isfinite(pz) &&
                         isfinite(ls0) && isfinite(ls1) && isfinite(ls2) &&
                         isfinite(lop) && isfinite(qw) && isfinite(qx) && isfinite(qy) && isfinite(qz) &&
                         isfinite(sh_r) && isfinite(sh_g) && isfinite(sh_b);
  const float q_norm2 = finite_ok ? (qw * qw + qx * qx + qy * qy + qz * qz) : 0.0f;
  const float op = finite_ok ? (1.0f / (1.0f + expf(-lop))) : 0.0f;
  const float s_max = finite_ok
                          ? fmaxf(expf(fminf(ls0, 10.0f)),
                                  fmaxf(expf(fminf(ls1, 10.0f)), expf(fminf(ls2, 10.0f))))
                          : 0.0f;

  const float max_ls = finite_ok ? fmaxf(ls0, fmaxf(ls1, ls2)) : 0.0f;
  const bool world_oversize =
      (s_max > cfg.max_world_scale_frac * fmaxf(scene_scale, 1e-3f));
  const bool scale_collapse = finite_ok && (max_ls < -23.02585f);  // exp(-23.02585) = 1e-10
  const bool dead_basic =
      !finite_ok || (q_norm2 < 1e-12f) || (op < cfg.min_opacity) || world_oversize || scale_collapse;

  const int age = iter - birth_iter[i];
  const bool mature_ghost =
      (mode == MrnfRefineMode::FinalCleanup)
          ? (op < 0.04f)
          : ((iter >= ghost_start) && (op < 0.04f) && (p_blend < 0.04f) &&
             (total_renders >= 30u) && (age >= grace_iters));

  const bool stale_unrendered =
      (iter >= stale_steps) && (unrendered_streak >= uint32_t(min(stale_steps, 65535)));

  int prune_bucket = -1;
  if (in_capsule) {
    prune_bucket = kCntPrunedCapsule;
  } else if (dead_basic) {
    prune_bucket = kCntPrunedDead;
  } else if (mature_ghost) {
    prune_bucket = kCntPrunedGhost;
  } else if (stale_unrendered) {
    prune_bucket = kCntPrunedStale;
  }

  if (prune_bucket >= 0) {
    free_mask[i] = 1u;
    quats[i * 4 + 0] = 0.0f;
    quats[i * 4 + 1] = 0.0f;
    quats[i * 4 + 2] = 0.0f;
    quats[i * 4 + 3] = 0.0f;
    view_err_out[i] = 0.0f;
    inside_flags_out[i] = 0u;
    atomicAdd(&counters[prune_bucket], 1);
    const int pos = atomicAdd(&counters[kCntFree], 1);
    free_slots[pos] = i;
    return;
  }

  inside_flags_out[i] = point_in_cropbox(px, py, pz, box) ? 1u : 0u;

  const float err_acc = splat_error_accum ? fmaxf(splat_error_accum[i], 0.0f) : 0.0f;
  const uint32_t evc = error_view_count_accum
                           ? error_view_count_accum[i]
                           : (rendered_count_accum ? rendered_count_accum[i] : 1u);
  const float ve = (err_acc > 0.0f && evc > 0u) ? (err_acc / float(evc)) : 0.0f;
  view_err_out[i] = ve;
  if (ve > 0.0f && s_max >= cfg.min_split_scale && op >= cfg.min_split_opacity) {
    atomicAdd(err_sum_out, ve);
    atomicAdd(&counters[kCntErrPos], 1);
  }
}

// Compute NEED^3 scores and Channel A (Oversize screen-share) Gumbel keys
__global__ void compute_need_and_oversize_keys_kernel(
    int count,
    int iter,
    float mean_err,
    float min_split_opacity,
    float max_screen_share,
    const uint8_t* __restrict__ free_mask,
    const float* __restrict__ logit_opacities,
    const float* __restrict__ view_err,
    const float* __restrict__ max_screen_share_accum,
    float* __restrict__ need_scores,
    float* __restrict__ ov_keys,
    int* __restrict__ ov_indices) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  ov_indices[i] = i;

  if (free_mask[i] != 0u) {
    need_scores[i] = 0.0f;
    ov_keys[i] = -FLT_MAX;
    return;
  }

  const float ve = view_err[i];
  float need = 0.0f;
  if (ve > 0.0f && mean_err > 1e-12f) {
    const float ratio = fminf(ve / mean_err, 20.0f);
    need = ratio * ratio * ratio;
  }
  need_scores[i] = need;

  if (max_screen_share_accum != nullptr && max_screen_share > 0.0f) {
    const float op = 1.0f / (1.0f + expf(-logit_opacities[i]));
    const float share = max_screen_share_accum[i];
    if (op >= min_split_opacity && share > max_screen_share) {
      const float w_a = log2f(share / max_screen_share) * (need + 0.1f);
      ov_keys[i] = logf(fmaxf(w_a, 1e-8f)) + gumbel_noise(iter, i, 0xA1E3779Bu);
      return;
    }
  }
  ov_keys[i] = -FLT_MAX;
}

__global__ void mark_sorted_valid_flag_kernel(
    int count,
    float min_exclusive_key,
    const float* __restrict__ sorted_keys,
    uint8_t* __restrict__ out_flag) {
  const int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k < count) {
    out_flag[k] = (sorted_keys[k] > min_exclusive_key) ? 1u : 0u;
  }
}

__global__ void append_parents_kernel(
    int take_cnt,
    int dst_offset,
    const int* __restrict__ src_parents,
    int* __restrict__ out_parents,
    uint8_t* __restrict__ is_parent_flag) {
  const int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= take_cnt) return;
  const int p = src_parents[k];
  out_parents[dst_offset + k] = p;
  is_parent_flag[p] = 1u;
}

// Channel B (NEED^3) Gumbel keys (excludes Channel A parents)
__global__ void compute_need_keys_kernel(
    int count,
    int iter,
    float min_split_opacity,
    float min_split_scale,
    const uint8_t* __restrict__ free_mask,
    const uint8_t* __restrict__ is_parent_flag,
    const float* __restrict__ log_scales,
    const float* __restrict__ logit_opacities,
    const float* __restrict__ need_scores,
    float* __restrict__ need_keys,
    int* __restrict__ need_indices) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  need_indices[i] = i;

  if (free_mask[i] != 0u || is_parent_flag[i] != 0u) {
    need_keys[i] = -FLT_MAX;
    return;
  }
  const float need = need_scores[i];
  if (need <= 0.0f) {
    need_keys[i] = -FLT_MAX;
    return;
  }
  const float op = 1.0f / (1.0f + expf(-logit_opacities[i]));
  const float s_max = fmaxf(expf(fminf(log_scales[i * 3 + 0], 10.0f)),
                            fmaxf(expf(fminf(log_scales[i * 3 + 1], 10.0f)),
                                  expf(fminf(log_scales[i * 3 + 2], 10.0f))));
  if (op < min_split_opacity || s_max < min_split_scale) {
    need_keys[i] = -FLT_MAX;
    return;
  }
  need_keys[i] = logf(fmaxf(need, 1e-8f)) + gumbel_noise(iter, i, 0xB2F19D53u);
}

__global__ void split_cropbox_flags_kernel(
    int count,
    bool use_cropbox,
    const float* __restrict__ sorted_keys,
    const int* __restrict__ sorted_indices,
    const uint8_t* __restrict__ inside_flags,
    uint8_t* __restrict__ flag_in,
    uint8_t* __restrict__ flag_out) {
  const int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= count) return;
  const bool ok = (sorted_keys[k] > -1e30f);
  if (!use_cropbox) {
    flag_in[k] = ok ? 1u : 0u;
    flag_out[k] = 0u;
  } else {
    const bool in_b = (inside_flags[sorted_indices[k]] != 0u);
    flag_in[k] = (ok && in_b) ? 1u : 0u;
    flag_out[k] = (ok && !in_b) ? 1u : 0u;
  }
}

__global__ void extract_max_log_scale_kernel(
    int count,
    const uint8_t* __restrict__ free_mask,
    const float* __restrict__ log_scales,
    float* __restrict__ out_keys) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  if (free_mask[i] != 0u) {
    out_keys[i] = FLT_MAX;
    return;
  }
  const float ls0 = log_scales[i * 3 + 0];
  const float ls1 = log_scales[i * 3 + 1];
  const float ls2 = log_scales[i * 3 + 2];
  const float m = fmaxf(ls0, fmaxf(ls1, ls2));
  out_keys[i] = isfinite(m) ? m : FLT_MAX;
}

// Phase 4a: v1.2.4 retire_lowest_reach keys.
// Dead rows (peak < 0.01) map to [-1, -0.99) and retire first; live low-reach / translucent
// haze rows map to clamp(peak / max(op, 0.35), 0, 1). Huge occluded backing splats
// (max_ls >= covered_log_size_floor && op >= 0.35 && peak >= 0.01 && peak/op < 0.5) are spared.
__global__ void compute_retire_reach_keys_kernel(
    int count,
    int iter,
    int grace_iters,
    float covered_log_size_floor,
    const uint8_t* __restrict__ free_mask,
    const uint8_t* __restrict__ is_parent_flag,
    const float* __restrict__ log_scales,
    const float* __restrict__ logit_opacities,
    const float* __restrict__ peak_blend,
    const int32_t* __restrict__ birth_iter,
    const uint32_t* __restrict__ visit_state,
    float* __restrict__ out_keys,
    int* __restrict__ out_indices) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  out_indices[i] = i;

  if (free_mask[i] != 0u || is_parent_flag[i] != 0u) {
    out_keys[i] = FLT_MAX;
    return;
  }
  const uint32_t renders = visit_state[i] & 0xFFFFu;
  const bool past_grace = ((iter - birth_iter[i]) >= grace_iters) || (renders >= 30u);
  if (!past_grace) {
    out_keys[i] = FLT_MAX;
    return;
  }
  const float pb = peak_blend[i];
  const float op = 1.0f / (1.0f + expf(-logit_opacities[i]));
  if (pb < 0.01f) {
    out_keys[i] = pb - 1.0f;
    return;
  }
  const float max_ls = fmaxf(log_scales[i * 3 + 0],
                             fmaxf(log_scales[i * 3 + 1], log_scales[i * 3 + 2]));
  const float reach = (op > 1e-4f) ? clampf(pb / op, 0.0f, 1.0f) : 1.0f;
  if (max_ls >= covered_log_size_floor && op >= 0.35f && reach < 0.50f) {
    out_keys[i] = FLT_MAX;
    return;
  }
  const float denom = fmaxf(op, 0.35f);
  out_keys[i] = clampf(pb / denom, 0.0f, 1.0f);
}

// Phase 4b: Unified area-capped visibility + marginal-sensitivity victim keys for 1:1 exchange.
// Protects primary single-layer surfaces (high peak_blend & effective area, even on uniform low-texture
// grazing tiles where dc ~ 0 and T_fin ~ 0) while harvesting buried/occluded or over-split sub-pixel splats.
__global__ void compute_exchange_victim_keys_kernel(
    int count,
    int iter,
    int grace_iters,
    float k_views,
    const uint8_t* __restrict__ free_mask,
    const uint8_t* __restrict__ is_parent_flag,
    const float* __restrict__ need_scores,
    const float* __restrict__ peak_blend,
    const float* __restrict__ sens_ema,
    const float* __restrict__ sens_views_ema,
    const float* __restrict__ area_ema,
    const int32_t* __restrict__ birth_iter,
    const uint32_t* __restrict__ visit_state,
    float* __restrict__ out_keys,
    int* __restrict__ out_indices) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  out_indices[i] = i;

  if (free_mask[i] != 0u || is_parent_flag[i] != 0u) {
    out_keys[i] = FLT_MAX;
    return;
  }
  const uint32_t renders = visit_state[i] & 0xFFFFu;
  const bool past_grace = ((iter - birth_iter[i]) >= grace_iters) || (renders >= 30u);
  if (!past_grace || need_scores[i] >= 1.0f) {
    out_keys[i] = FLT_MAX;
    return;
  }
  const float denom = fmaxf(sens_views_ema[i], k_views);
  const float mean_sens = fmaxf(sens_ema[i] / denom, 0.0f);
  const float mean_area = fmaxf(area_ema[i] / denom, 0.0f);
  const float cov_score = peak_blend[i] * sqrtf(fminf(mean_area, 2.0f));
  out_keys[i] = cov_score + sqrtf(mean_sens);
}

__global__ void mark_lt_flag_kernel(
    int count,
    float max_exclusive_key,
    const float* __restrict__ sorted_keys,
    uint8_t* __restrict__ out_flag) {
  const int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k < count) {
    out_flag[k] = (sorted_keys[k] < max_exclusive_key) ? 1u : 0u;
  }
}

__global__ void retire_victims_kernel(
    int retire_cnt,
    int free_offset,
    const int* __restrict__ victim_indices,
    uint8_t* __restrict__ free_mask,
    float* __restrict__ quats,
    int* __restrict__ free_slots) {
  const int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= retire_cnt) return;
  const int v = victim_indices[k];
  free_mask[v] = 1u;
  quats[v * 4 + 0] = 0.0f;
  quats[v * 4 + 1] = 0.0f;
  quats[v * 4 + 2] = 0.0f;
  quats[v * 4 + 3] = 0.0f;
  free_slots[free_offset + k] = v;
}

// Phase 4c: Brush smooth covariance-aware anti-correlated split (unified for needles, flat disks & oversize splats)
__global__ void smooth_cov_split_kernel(
    int split_cnt,
    int iter,
    int sb_dim,
    int n_avail_free,
    int old_count,
    float max_screen_share,
    const int* __restrict__ parents,
    const int* __restrict__ free_slots,
    const float* __restrict__ max_screen_share_accum,
    float* __restrict__ means,
    float* __restrict__ quats,
    float* __restrict__ log_scales,
    float* __restrict__ logit_opacities,
    float* __restrict__ sh0,
    float* __restrict__ sb_lobes,
    uint8_t* __restrict__ free_mask,
    float* __restrict__ peak_blend,
    float* __restrict__ sens_ema,
    float* __restrict__ sens_views_ema,
    float* __restrict__ area_ema,
    float* __restrict__ trans_frac_ema,
    int32_t* __restrict__ birth_iter,
    uint32_t* __restrict__ visit_state,
    int* __restrict__ out_targets,
    int* __restrict__ out_reset_slots) {
  const int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= split_cnt) return;

  const int p = parents[k];
  const int t = (k < n_avail_free) ? free_slots[k] : (old_count + (k - n_avail_free));
  out_targets[k] = t;

  const float ls[3] = {log_scales[p * 3 + 0], log_scales[p * 3 + 1], log_scales[p * 3 + 2]};
  const float s[3] = {
      expf(clampf(ls[0], -12.0f, 6.0f)),
      expf(clampf(ls[1], -12.0f, 6.0f)),
      expf(clampf(ls[2], -12.0f, 6.0f))};
  const float s_max = fmaxf(s[0], fmaxf(s[1], s[2]));

  constexpr float kInvSqrt2 = 0.7071067811865475f;
  float k_max = kInvSqrt2;
  if (max_screen_share_accum != nullptr && max_screen_share > 0.0f) {
    const float share = max_screen_share_accum[p];
    if (share > max_screen_share) {
      // Floor at 0.50 so single-axis oversize split stays <= 2:1 aspect and never creates islands.
      k_max = clampf(max_screen_share / share, 0.50f, kInvSqrt2);
    }
  }

  const uint32_t h = hash_u32(uint32_t(p) * 747796405u ^ (uint32_t(iter) * 2891336453u) ^ 0x517CC1B7u);
  // Strictly single-axis Rank-1 split along the longest principal axis (with deterministic
  // hash tie-breaking for isotropic / coplanar disk ties within 2% of s_max).
  int tied[3];
  int n_tied = 0;
  const float tie_thresh = 0.98f * s_max;
  for (int d = 0; d < 3; ++d) {
    if (s[d] >= tie_thresh) {
      tied[n_tied++] = d;
    }
  }
  const int d_split = (n_tied > 1) ? tied[h % uint32_t(n_tied)] : tied[0];

  float new_ls[3] = {ls[0], ls[1], ls[2]};
  float dl[3] = {0.0f, 0.0f, 0.0f};
  const float s_child = k_max * s[d_split];
  new_ls[d_split] = clampf(ls[d_split] + logf(k_max), -12.0f, 6.0f);
  // Exact 2nd-moment match dl = sqrt(1 - k^2) * s_parent for k = 1/sqrt(2), clamped to
  // <= s_child so two children remain strictly unimodal at the parent center (density >= exp(-0.5)).
  const float dl_exact = sqrtf(fmaxf(1.0f - k_max * k_max, 0.0f)) * s[d_split];
  const float dl_mag = fminf(dl_exact, s_child);
  dl[d_split] = (((h >> 2u) & 1u) ? 1.0f : -1.0f) * dl_mag;

  float qw = quats[p * 4 + 0];
  float qx = quats[p * 4 + 1];
  float qy = quats[p * 4 + 2];
  float qz = quats[p * 4 + 3];
  const float inv_qn = rsqrtf(qw * qw + qx * qx + qy * qy + qz * qz + 1e-12f);
  qw *= inv_qn; qx *= inv_qn; qy *= inv_qn; qz *= inv_qn;

  float c0[3], c1[3], c2[3];
  quat_col(qw, qx, qy, qz, 0, c0);
  quat_col(qw, qx, qy, qz, 1, c1);
  quat_col(qw, qx, qy, qz, 2, c2);

  const float dw0 = c0[0] * dl[0] + c1[0] * dl[1] + c2[0] * dl[2];
  const float dw1 = c0[1] * dl[0] + c1[1] * dl[1] + c2[1] * dl[2];
  const float dw2 = c0[2] * dl[0] + c1[2] * dl[1] + c2[2] * dl[2];

  const float px = means[p * 3 + 0];
  const float py = means[p * 3 + 1];
  const float pz = means[p * 3 + 2];
  means[p * 3 + 0] = px - dw0;
  means[p * 3 + 1] = py - dw1;
  means[p * 3 + 2] = pz - dw2;
  means[t * 3 + 0] = px + dw0;
  means[t * 3 + 1] = py + dw1;
  means[t * 3 + 2] = pz + dw2;

  // Numerically stable separation-compensated opacity: o_new = 1 - (1 - o)^{1/sqrt(2)}
  const float lop_p = logit_opacities[p];
  const float op_old = 1.0f / (1.0f + expf(-lop_p));
  const float log1m_op = (lop_p < 20.0f) ? (-log1pf(expf(lop_p))) : (-lop_p - log1pf(expf(-lop_p)));
  const float op_new = clampf(-expm1f(log1m_op * kInvSqrt2), 1e-4f, 1.0f - 1e-4f);
  const float logit_new = logf(op_new / (1.0f - op_new));

  logit_opacities[p] = logit_new;
  logit_opacities[t] = logit_new;

  for (int d = 0; d < 3; ++d) {
    log_scales[p * 3 + d] = new_ls[d];
    log_scales[t * 3 + d] = new_ls[d];
    sh0[t * 3 + d] = sh0[p * 3 + d];
  }
  quats[p * 4 + 0] = qw; quats[p * 4 + 1] = qx; quats[p * 4 + 2] = qy; quats[p * 4 + 3] = qz;
  quats[t * 4 + 0] = qw; quats[t * 4 + 1] = qx; quats[t * 4 + 2] = qy; quats[t * 4 + 3] = qz;

  if (sb_dim > 0 && sb_lobes != nullptr) {
    for (int d = 0; d < sb_dim; ++d) {
      sb_lobes[size_t(t) * sb_dim + d] = sb_lobes[size_t(p) * sb_dim + d];
    }
  }

  free_mask[t] = 0u;

  // Update 7 persistent MRNF state entries
  peak_blend[p] *= (op_new / fmaxf(op_old, 1e-4f));
  peak_blend[t] = op_new;
  sens_ema[p] *= 0.5f;
  sens_ema[t] = 0.0f;
  sens_views_ema[t] = 0.0f;
  area_ema[p] *= 0.5f;
  area_ema[t] = 0.0f;
  trans_frac_ema[t] = trans_frac_ema[p];
  birth_iter[p] = iter;
  birth_iter[t] = iter;
  visit_state[p] = 0u;
  visit_state[t] = 0u;

  out_reset_slots[k * 2 + 0] = p;
  out_reset_slots[k * 2 + 1] = t;
}

// Phase 5: v1.2.4 uniform opacity decay (sparing only huge covered backing splats)
//          + all-splat scale decay + screen-share backstop + needle taming
__global__ void post_refine_decay_and_clamp_kernel(
    int count,
    int iter,
    int grace_iters,
    float t_rem,
    float covered_log_size_floor,
    MrnfConfig cfg,
    const uint8_t* __restrict__ free_mask,
    const int32_t* __restrict__ birth_iter,
    const uint32_t* __restrict__ visit_state,
    const float* __restrict__ peak_blend,
    const uint32_t* __restrict__ rendered_count_accum,
    const float* __restrict__ max_screen_share_accum,
    const float* __restrict__ trans_frac_ema,
    float* __restrict__ log_scales,
    float* __restrict__ logit_opacities,
    int* __restrict__ clamped_needles_out) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count || free_mask[i] != 0u) return;
  if (birth_iter[i] == iter) return;  // Never decay/clamp splats born or split on this iter

  const bool was_rendered = (rendered_count_accum == nullptr) || (rendered_count_accum[i] > 0u);
  float ls[3] = {log_scales[i * 3 + 0], log_scales[i * 3 + 1], log_scales[i * 3 + 2]};
  bool scale_dirty = false;

  // 1) Rendered-only uniform opacity decay (v1.2.4: no Solid relief shield; only huge covered backing slowed)
  if (was_rendered && cfg.opacity_decay > 0.0f && t_rem > 0.0f) {
    const float lop = logit_opacities[i];
    const float op = 1.0f / (1.0f + expf(-lop));
    const float pb = peak_blend ? peak_blend[i] : 1.0f;
    const uint32_t renders = visit_state ? (visit_state[i] & 0xFFFFu) : 0u;
    const bool past_grace = ((iter - birth_iter[i]) >= grace_iters) || (renders >= 30u);
    const float max_ls = fmaxf(ls[0], fmaxf(ls[1], ls[2]));
    const float reach = (op > 1e-4f) ? clampf(pb / op, 0.0f, 1.0f) : 1.0f;
    const bool is_covered_huge =
        past_grace && (max_ls >= covered_log_size_floor) && (op >= 0.35f) && (pb >= 0.01f) && (reach < 0.50f);
    const float r_mult = is_covered_huge ? reach : 1.0f;
    const float op_new = clampf(op - cfg.opacity_decay * t_rem * r_mult, 1e-5f, 1.0f - 1e-5f);
    logit_opacities[i] = logf(op_new / (1.0f - op_new));
  }

  // 2) All-splat log-scale decay (v1.2.4: hidden oversized splats still shrink)
  if (cfg.scale_decay > 0.0f && t_rem > 0.0f) {
    const float ds = cfg.scale_decay * t_rem;
    for (int d = 0; d < 3; ++d) {
      if (ls[d] > -12.0f) {
        ls[d] = clampf(ls[d] - ds, -12.0f, 6.0f);
        scale_dirty = true;
      }
    }
  }

  // 3) Longest-axis-weighted 1.5x screen-share hard clip backstop
  if (was_rendered && max_screen_share_accum != nullptr && cfg.max_screen_share > 0.0f) {
    const float share = max_screen_share_accum[i];
    if (share > cfg.max_screen_share) {
      const float clip_step = logf(fminf(share / cfg.max_screen_share, 1.5f));
      const float ls_max_v = fmaxf(ls[0], fmaxf(ls[1], ls[2]));
      for (int d = 0; d < 3; ++d) {
        const float w_ax = expf(2.0f * (ls[d] - ls_max_v));
        ls[d] = clampf(ls[d] - clip_step * w_ax, -12.0f, 6.0f);
      }
      scale_dirty = true;
    }
  }

  // 4) Continuous semantic needle taming (R_max interpolated between Solid and Transition by trans_frac_ema)
  if (was_rendered && cfg.solid_elongation_ratio > 1.0f) {
    int ord[3] = {0, 1, 2};
    if (ls[ord[1]] < ls[ord[0]]) { int tmp = ord[0]; ord[0] = ord[1]; ord[1] = tmp; }
    if (ls[ord[2]] < ls[ord[1]]) { int tmp = ord[1]; ord[1] = ord[2]; ord[2] = tmp; }
    if (ls[ord[1]] < ls[ord[0]]) { int tmp = ord[0]; ord[0] = ord[1]; ord[1] = tmp; }
    const int k_mid = ord[1];
    const int k_max = ord[2];

    const float f_trans = clampf(trans_frac_ema[i], 0.0f, 1.0f);
    const float r_trans = fmaxf(cfg.transition_elongation_ratio, cfg.solid_elongation_ratio);
    const float r_max = cfg.solid_elongation_ratio + (r_trans - cfg.solid_elongation_ratio) * f_trans;
    const float r_soft = 1.0f + 0.5f * (r_max - 1.0f);
    const float lim_soft = ls[k_mid] + logf(r_soft);
    const float lim_hard = ls[k_mid] + logf(r_max);

    if (ls[k_max] > lim_soft) {
      ls[k_max] -= 0.12f * (ls[k_max] - lim_soft);
      scale_dirty = true;
    }
    if (ls[k_max] > lim_hard) {
      ls[k_max] = lim_hard;
      scale_dirty = true;
      atomicAdd(clamped_needles_out, 1);
    }
  }

  if (scale_dirty) {
    log_scales[i * 3 + 0] = ls[0];
    log_scales[i * 3 + 1] = ls[1];
    log_scales[i * 3 + 2] = ls[2];
  }
}

__global__ void polish_screen_share_clip_kernel(
    int count,
    float max_screen_share,
    const uint8_t* __restrict__ free_mask,
    const float* __restrict__ max_screen_share_accum,
    float* __restrict__ log_scales) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count || free_mask[i] != 0u || max_screen_share_accum == nullptr) return;
  const float share = max_screen_share_accum[i];
  if (!(share > max_screen_share) || !(max_screen_share > 0.0f)) return;
  float ls[3] = {log_scales[i * 3 + 0], log_scales[i * 3 + 1], log_scales[i * 3 + 2]};
  const float clip_step = logf(fminf(share / max_screen_share, 1.5f));
  const float ls_max_v = fmaxf(ls[0], fmaxf(ls[1], ls[2]));
  for (int d = 0; d < 3; ++d) {
    const float w_ax = expf(2.0f * (ls[d] - ls_max_v));
    log_scales[i * 3 + d] = clampf(ls[d] - clip_step * w_ax, -12.0f, 6.0f);
  }
}

__global__ void mark_outside_cropbox_free_kernel(
    int count,
    OrientedCropBox box,
    const float* __restrict__ means,
    uint8_t* __restrict__ free_mask,
    float* __restrict__ quats) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count || free_mask[i] != 0u) return;
  if (!point_in_cropbox(means[i * 3 + 0], means[i * 3 + 1], means[i * 3 + 2], box)) {
    free_mask[i] = 1u;
    quats[i * 4 + 0] = 0.0f;
    quats[i * 4 + 1] = 0.0f;
    quats[i * 4 + 2] = 0.0f;
    quats[i * 4 + 3] = 0.0f;
  }
}

// --- Morton Z-order helpers ---

__device__ __forceinline__ int float_to_ordered_int(float f) {
  const int i = __float_as_int(f);
  return (i >= 0) ? i : (i ^ 0x7FFFFFFF);
}

__global__ void compute_active_aabb_kernel(
    int count, const float* __restrict__ means, const uint8_t* __restrict__ free_mask,
    int* __restrict__ min_i3, int* __restrict__ max_i3) {
  __shared__ int s_min[3][256];
  __shared__ int s_max[3][256];
  const int tid = threadIdx.x;
  const int i = blockIdx.x * blockDim.x + threadIdx.x;

  int lmin[3] = {0x7FFFFFFF, 0x7FFFFFFF, 0x7FFFFFFF};
  int lmax[3] = {int(0x80000000), int(0x80000000), int(0x80000000)};

  if (i < count && (!free_mask || free_mask[i] == 0u)) {
    const float mx = means[i * 3 + 0];
    const float my = means[i * 3 + 1];
    const float mz = means[i * 3 + 2];
    if (isfinite(mx) && isfinite(my) && isfinite(mz)) {
      lmin[0] = lmax[0] = float_to_ordered_int(mx);
      lmin[1] = lmax[1] = float_to_ordered_int(my);
      lmin[2] = lmax[2] = float_to_ordered_int(mz);
    }
  }
  for (int d = 0; d < 3; ++d) {
    s_min[d][tid] = lmin[d];
    s_max[d][tid] = lmax[d];
  }
  __syncthreads();

  for (int stride = 128; stride > 0; stride >>= 1) {
    if (tid < stride) {
      for (int d = 0; d < 3; ++d) {
        s_min[d][tid] = min(s_min[d][tid], s_min[d][tid + stride]);
        s_max[d][tid] = max(s_max[d][tid], s_max[d][tid + stride]);
      }
    }
    __syncthreads();
  }

  if (tid == 0) {
    for (int d = 0; d < 3; ++d) {
      atomicMin(&min_i3[d], s_min[d][0]);
      atomicMax(&max_i3[d], s_max[d][0]);
    }
  }
}

__device__ __forceinline__ uint64_t expand_bits_21(uint64_t x) {
  x &= 0x1FFFFFULL;
  x = (x | (x << 32)) & 0x1F00000000FFFFULL;
  x = (x | (x << 16)) & 0x1F0000FF0000FFULL;
  x = (x | (x << 8)) & 0x100F00F00F00F00FULL;
  x = (x | (x << 4)) & 0x10C30C30C30C30C3ULL;
  x = (x | (x << 2)) & 0x1249249249249249ULL;
  return x;
}

__global__ void compute_morton63_keys_kernel(
    int count,
    float min_x, float min_y, float min_z,
    float inv_span_x, float inv_span_y, float inv_span_z,
    const float* __restrict__ means,
    const uint8_t* __restrict__ free_mask,
    uint64_t* __restrict__ keys,
    int* __restrict__ indices,
    int* __restrict__ active_count_out) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  indices[i] = i;
  if (free_mask && free_mask[i] != 0u) {
    keys[i] = UINT64_MAX;
    return;
  }
  atomicAdd(active_count_out, 1);

  const float nx = clampf((means[i * 3 + 0] - min_x) * inv_span_x, 0.0f, 1.0f);
  const float ny = clampf((means[i * 3 + 1] - min_y) * inv_span_y, 0.0f, 1.0f);
  const float nz = clampf((means[i * 3 + 2] - min_z) * inv_span_z, 0.0f, 1.0f);

  constexpr float kScale = float((1u << 21) - 1u);
  const uint64_t ix = static_cast<uint64_t>(nx * kScale);
  const uint64_t iy = static_cast<uint64_t>(ny * kScale);
  const uint64_t iz = static_cast<uint64_t>(nz * kScale);

  keys[i] = (expand_bits_21(ix) << 2) | (expand_bits_21(iy) << 1) | expand_bits_21(iz);
}

template <typename T>
__global__ void gather_scalar_buffer_kernel(
    int active_count,
    const int* __restrict__ new_to_old,
    const T* __restrict__ src,
    T* __restrict__ dst) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < active_count) {
    dst[i] = src[new_to_old[i]];
  }
}

__global__ void gather_f32_strided_kernel(
    int n, int total_stride, int chunk_off, int chunk_w,
    const int* __restrict__ new_to_old,
    const float* __restrict__ src,
    float* __restrict__ dst) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const int old = new_to_old[i];
  const float* s = src + size_t(old) * total_stride + chunk_off;
  float* d = dst + size_t(i) * chunk_w;
  for (int k = 0; k < chunk_w; ++k) d[k] = s[k];
}

__global__ void scatter_f32_strided_kernel(
    int n, int total_stride, int chunk_off, int chunk_w,
    const float* __restrict__ src,
    float* __restrict__ dst) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float* s = src + size_t(i) * chunk_w;
  float* d = dst + size_t(i) * total_stride + chunk_off;
  for (int k = 0; k < chunk_w; ++k) d[k] = s[k];
}

}  // namespace

float MrnfController::view_scaled_half_life() const noexcept {
  return std::max(800.0f, 1.5f * float(num_views_));
}

int MrnfController::delayed_retirement_iters() const noexcept {
  return std::max(500, num_views_);
}

void MrnfController::init(
    int max_cap,
    int initial_count,
    int num_views,
    const std::vector<float>& camera_centers_xyz,
    const float* init_means_dev,
    float max_capsule_radius_m,
    cudaStream_t stream,
    const uint8_t* init_free_mask_dev,
    int init_means_count) {
  target_cap_ = std::max(max_cap, 1);
  capacity_ = std::max(target_cap_, std::max(initial_count, 1));
  num_views_ = std::max(num_views, 1);
  retire_first_iter_ = -1;

  const float r_max = std::max(max_capsule_radius_m, 0.0f);  // 0 => uncapped v1.2.4 adaptive radius
  const int raw_cams = int(camera_centers_xyz.size() / 3);
  const int d10_count = (init_means_count >= 0) ? init_means_count : initial_count;
  std::vector<float> h_segs;

  if (init_means_dev != nullptr && d10_count > 0 && raw_cams > 0) {
    // v1.2.4 adaptive camera free-space envelope:
    //   1) Exact (d5, d10) per camera station -> r_k = min(0.55 * d10[k], 0.85 * d5[k], 1.50 * median_d10)
    //      (disables station if d5 < 0.06m so walls hugging the lens are never carved; <= 4 points inside!)
    //   2) Dedup stations within 0.25 * min(r_k, prev.r)
    //   3) Link nearest + opposite-direction neighbor within 4 * max(r_i, r_j)
    //   4) Verify each edge against initial cloud (<= 4 points; else retry at 0.60 * r)
    //   5) Add uncovered station spheres
    std::vector<float> valid_cam_xyz;
    valid_cam_xyz.reserve(size_t(raw_cams) * 3);
    for (int i = 0; i < raw_cams; ++i) {
      const float x = camera_centers_xyz[size_t(i) * 3 + 0];
      const float y = camera_centers_xyz[size_t(i) * 3 + 1];
      const float z = camera_centers_xyz[size_t(i) * 3 + 2];
      if (std::isfinite(x) && std::isfinite(y) && std::isfinite(z)) {
        valid_cam_xyz.push_back(x);
        valid_cam_xyz.push_back(y);
        valid_cam_xyz.push_back(z);
      }
    }
    const int num_valid_cams = int(valid_cam_xyz.size() / 3);
    if (num_valid_cams > 0) {
      GpuBuffer<float> cam_dev;
      GpuBuffer<float> d5_dev;
      GpuBuffer<float> d10_dev;
      cam_dev.upload(valid_cam_xyz, stream);
      d5_dev.resize(num_valid_cams, stream);
      d10_dev.resize(num_valid_cams, stream);
      compute_station_d10_kernel<<<num_valid_cams, 256, 0, stream>>>(
          num_valid_cams, d10_count, cam_dev.data(), init_means_dev, init_free_mask_dev,
          d5_dev.data(), d10_dev.data());
      GSPLAT_CUDA_CHECK(cudaGetLastError());
      std::vector<float> d5_host(size_t(num_valid_cams), 0.0f);
      std::vector<float> d10_host(size_t(num_valid_cams), 0.0f);
      GSPLAT_CUDA_CHECK(cudaMemcpyAsync(
          d5_host.data(), d5_dev.data(), size_t(num_valid_cams) * sizeof(float),
          cudaMemcpyDeviceToHost, stream));
      GSPLAT_CUDA_CHECK(cudaMemcpyAsync(
          d10_host.data(), d10_dev.data(), size_t(num_valid_cams) * sizeof(float),
          cudaMemcpyDeviceToHost, stream));
      GSPLAT_CUDA_CHECK(cudaStreamSynchronize(stream));

      std::vector<float> pos_d10;
      pos_d10.reserve(size_t(num_valid_cams));
      for (float v : d10_host) {
        if (std::isfinite(v) && v > 0.0f) pos_d10.push_back(v);
      }
      if (!pos_d10.empty()) {
        std::nth_element(pos_d10.begin(), pos_d10.begin() + ptrdiff_t(pos_d10.size() / 2), pos_d10.end());
        const float median_d10 = pos_d10[pos_d10.size() / 2];

        struct KeptCam { float x, y, z, r; };
        std::vector<KeptCam> kept;
        kept.reserve(size_t(num_valid_cams));
        for (int k = 0; k < num_valid_cams; ++k) {
          const float d5k = d5_host[size_t(k)];
          const float d10k = d10_host[size_t(k)];
          if (!std::isfinite(d10k) || !(d10k > 0.0f) || !(d5k >= 0.06f)) continue;
          float rk = std::min({0.55f * d10k, 0.85f * d5k, 1.50f * median_d10});
          if (r_max > 0.0f) rk = std::min(rk, r_max);
          if (!(rk > 1e-4f)) continue;
          const float cx = valid_cam_xyz[size_t(k) * 3 + 0];
          const float cy = valid_cam_xyz[size_t(k) * 3 + 1];
          const float cz = valid_cam_xyz[size_t(k) * 3 + 2];
          bool too_close = false;
          for (const auto& prev : kept) {
            const float dx = cx - prev.x, dy = cy - prev.y, dz = cz - prev.z;
            const float min_sep = 0.25f * std::min(rk, prev.r);
            if (dx * dx + dy * dy + dz * dz < min_sep * min_sep) {
              too_close = true;
              break;
            }
          }
          if (!too_close) kept.push_back({cx, cy, cz, rk});
        }

        const int num_kept = int(kept.size());
        std::vector<std::pair<int, int>> candidate_edges;
        for (int i = 0; i < num_kept; ++i) {
          int j1 = -1;
          float best_d2_1 = FLT_MAX;
          float dir1[3] = {0.0f, 0.0f, 0.0f};
          for (int j = 0; j < num_kept; ++j) {
            if (j == i) continue;
            const float dx = kept[size_t(j)].x - kept[size_t(i)].x;
            const float dy = kept[size_t(j)].y - kept[size_t(i)].y;
            const float dz = kept[size_t(j)].z - kept[size_t(i)].z;
            const float d2 = dx * dx + dy * dy + dz * dz;
            const float max_link = 4.0f * std::max(kept[size_t(i)].r, kept[size_t(j)].r);
            if (d2 > 0.0f && d2 <= max_link * max_link && d2 < best_d2_1) {
              best_d2_1 = d2;
              j1 = j;
              const float inv_d = 1.0f / std::sqrt(d2);
              dir1[0] = dx * inv_d;
              dir1[1] = dy * inv_d;
              dir1[2] = dz * inv_d;
            }
          }
          if (j1 >= 0) {
            candidate_edges.emplace_back(std::min(i, j1), std::max(i, j1));
            int j2 = -1;
            float best_d2_2 = FLT_MAX;
            for (int j = 0; j < num_kept; ++j) {
              if (j == i || j == j1) continue;
              const float dx = kept[size_t(j)].x - kept[size_t(i)].x;
              const float dy = kept[size_t(j)].y - kept[size_t(i)].y;
              const float dz = kept[size_t(j)].z - kept[size_t(i)].z;
              const float d2 = dx * dx + dy * dy + dz * dz;
              const float max_link = 4.0f * std::max(kept[size_t(i)].r, kept[size_t(j)].r);
              if (d2 > 0.0f && d2 <= max_link * max_link && d2 < best_d2_2) {
                const float inv_d = 1.0f / std::sqrt(d2);
                const float dot = (dx * inv_d) * dir1[0] + (dy * inv_d) * dir1[1] + (dz * inv_d) * dir1[2];
                if (dot < 0.0f) {
                  best_d2_2 = d2;
                  j2 = j;
                }
              }
            }
            if (j2 >= 0) {
              candidate_edges.emplace_back(std::min(i, j2), std::max(i, j2));
            }
          }
        }
        std::sort(candidate_edges.begin(), candidate_edges.end());
        candidate_edges.erase(std::unique(candidate_edges.begin(), candidate_edges.end()),
                              candidate_edges.end());

        std::vector<float> max_incident_r(size_t(num_kept), 0.0f);
        std::vector<float> max_sphere_r(size_t(num_kept), 0.0f);
        for (int i = 0; i < num_kept; ++i) max_sphere_r[size_t(i)] = kept[size_t(i)].r;
        auto verify_edges = [&](const std::vector<float>& cand_segs, std::vector<int>& counts_out) {
          const int nc = int(cand_segs.size() / kCapsuleStride);
          counts_out.assign(size_t(nc), 0);
          if (nc <= 0) return;
          GpuBuffer<float> cand_dev;
          GpuBuffer<int> cnt_dev;
          cand_dev.upload(cand_segs, stream);
          cnt_dev.resize(nc, stream);
          count_points_in_capsules_kernel<<<nc, 256, 0, stream>>>(
              nc, d10_count, cand_dev.data(), init_means_dev, init_free_mask_dev, cnt_dev.data());
          GSPLAT_CUDA_CHECK(cudaGetLastError());
          GSPLAT_CUDA_CHECK(cudaMemcpyAsync(
              counts_out.data(), cnt_dev.data(), size_t(nc) * sizeof(int),
              cudaMemcpyDeviceToHost, stream));
          GSPLAT_CUDA_CHECK(cudaStreamSynchronize(stream));
        };

        if (!candidate_edges.empty()) {
          std::vector<float> cand_segs;
          cand_segs.reserve(candidate_edges.size() * kCapsuleStride);
          for (const auto& [u, v] : candidate_edges) {
            const float r_cap = std::min(kept[size_t(u)].r, kept[size_t(v)].r);
            cand_segs.insert(cand_segs.end(),
                             {kept[size_t(u)].x, kept[size_t(u)].y, kept[size_t(u)].z,
                              kept[size_t(v)].x, kept[size_t(v)].y, kept[size_t(v)].z, r_cap});
          }
          std::vector<int> counts;
          verify_edges(cand_segs, counts);

          std::vector<int> fb_edge_idx;
          std::vector<float> fb_segs;
          for (size_t c = 0; c < candidate_edges.size(); ++c) {
            const int u = candidate_edges[c].first;
            const int v = candidate_edges[c].second;
            const float r_cap = std::min(kept[size_t(u)].r, kept[size_t(v)].r);
            if (counts[c] <= 4) {
              max_incident_r[size_t(u)] = std::max(max_incident_r[size_t(u)], r_cap);
              max_incident_r[size_t(v)] = std::max(max_incident_r[size_t(v)], r_cap);
              h_segs.insert(h_segs.end(),
                            cand_segs.begin() + ptrdiff_t(c * kCapsuleStride),
                            cand_segs.begin() + ptrdiff_t((c + 1) * kCapsuleStride));
            } else {
              const float r_fb = 0.60f * r_cap;
              // Never allow endpoint station spheres to bulge past a wall-shrunk corridor!
              max_sphere_r[size_t(u)] = std::min(max_sphere_r[size_t(u)], r_fb);
              max_sphere_r[size_t(v)] = std::min(max_sphere_r[size_t(v)], r_fb);
              if (r_fb > 1e-4f) {
                fb_edge_idx.push_back(int(c));
                fb_segs.insert(fb_segs.end(),
                               {kept[size_t(u)].x, kept[size_t(u)].y, kept[size_t(u)].z,
                                kept[size_t(v)].x, kept[size_t(v)].y, kept[size_t(v)].z, r_fb});
              }
            }
          }
          if (!fb_edge_idx.empty()) {
            std::vector<int> fb_counts;
            verify_edges(fb_segs, fb_counts);
            for (size_t fi = 0; fi < fb_edge_idx.size(); ++fi) {
              const int c = fb_edge_idx[fi];
              const int u = candidate_edges[size_t(c)].first;
              const int v = candidate_edges[size_t(c)].second;
              if (fb_counts[fi] <= 4) {
                const float r_fb = 0.60f * std::min(kept[size_t(u)].r, kept[size_t(v)].r);
                max_incident_r[size_t(u)] = std::max(max_incident_r[size_t(u)], r_fb);
                max_incident_r[size_t(v)] = std::max(max_incident_r[size_t(v)], r_fb);
                h_segs.insert(h_segs.end(),
                              fb_segs.begin() + ptrdiff_t(fi * kCapsuleStride),
                              fb_segs.begin() + ptrdiff_t((fi + 1) * kCapsuleStride));
              } else {
                max_sphere_r[size_t(u)] = 0.0f;
                max_sphere_r[size_t(v)] = 0.0f;
              }
            }
          }
        }
        for (int i = 0; i < num_kept; ++i) {
          const float r_sph = max_sphere_r[size_t(i)];
          if (r_sph > max_incident_r[size_t(i)] + 1e-4f) {
            h_segs.insert(h_segs.end(),
                          {kept[size_t(i)].x, kept[size_t(i)].y, kept[size_t(i)].z,
                           kept[size_t(i)].x, kept[size_t(i)].y, kept[size_t(i)].z,
                           r_sph});
          }
        }
      }
    }
  } else if (raw_cams > 0) {
    // Fallback when no initial point cloud is supplied (e.g. isolated unit tests)
    const float r_fb = (r_max > 0.0f) ? r_max : 0.15f;
    struct Pt3 { float x, y, z; };
    constexpr float kDedupMinDist2 = 0.05f * 0.05f;
    constexpr float kMaxLinkDist2 = 2.0f * 2.0f;
    std::vector<Pt3> track;
    auto flush_track = [&]() {
      if (track.empty()) return;
      std::vector<uint8_t> linked(track.size(), 0u);
      for (size_t k = 0; k + 1 < track.size(); ++k) {
        const Pt3& a = track[k];
        const Pt3& b = track[k + 1];
        const float dx = b.x - a.x, dy = b.y - a.y, dz = b.z - a.z;
        if (dx * dx + dy * dy + dz * dz <= kMaxLinkDist2) {
          h_segs.insert(h_segs.end(), {a.x, a.y, a.z, b.x, b.y, b.z, r_fb});
          linked[k] = 1u;
          linked[k + 1] = 1u;
        }
      }
      for (size_t k = 0; k < track.size(); ++k) {
        if (linked[k] == 0u) {
          const Pt3& a = track[k];
          h_segs.insert(h_segs.end(), {a.x, a.y, a.z, a.x, a.y, a.z, r_fb});
        }
      }
      track.clear();
    };
    for (int i = 0; i < raw_cams; ++i) {
      const Pt3 p{
          camera_centers_xyz[size_t(i) * 3 + 0],
          camera_centers_xyz[size_t(i) * 3 + 1],
          camera_centers_xyz[size_t(i) * 3 + 2]};
      if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) {
        flush_track();
        continue;
      }
      if (!track.empty()) {
        const float dx = p.x - track.back().x;
        const float dy = p.y - track.back().y;
        const float dz = p.z - track.back().z;
        if (dx * dx + dy * dy + dz * dz < kDedupMinDist2) continue;
      }
      track.push_back(p);
    }
    flush_track();
  }

  num_capsules_ = int(h_segs.size() / kCapsuleStride);
  num_capsule_chunks_ = (num_capsules_ + kCapsuleChunk - 1) / kCapsuleChunk;
  if (num_capsules_ > 0) {
    capsule_segs_.upload(h_segs, stream);
    std::vector<float> h_aabbs(size_t(num_capsule_chunks_) * 6);
    for (int ch = 0; ch < num_capsule_chunks_; ++ch) {
      const int c0 = ch * kCapsuleChunk;
      const int c1 = std::min(c0 + kCapsuleChunk, num_capsules_);
      float min_x = FLT_MAX, min_y = FLT_MAX, min_z = FLT_MAX;
      float max_x = -FLT_MAX, max_y = -FLT_MAX, max_z = -FLT_MAX;
      float ch_r_max = 0.0f;
      for (int c = c0; c < c1; ++c) {
        const float rc = h_segs[size_t(c) * kCapsuleStride + 6];
        ch_r_max = std::max(ch_r_max, rc);
        for (int ep = 0; ep < 2; ++ep) {
          const int off = c * kCapsuleStride + ep * 3;
          min_x = std::min(min_x, h_segs[size_t(off) + 0]);
          min_y = std::min(min_y, h_segs[size_t(off) + 1]);
          min_z = std::min(min_z, h_segs[size_t(off) + 2]);
          max_x = std::max(max_x, h_segs[size_t(off) + 0]);
          max_y = std::max(max_y, h_segs[size_t(off) + 1]);
          max_z = std::max(max_z, h_segs[size_t(off) + 2]);
        }
      }
      h_aabbs[size_t(ch) * 6 + 0] = min_x - ch_r_max;
      h_aabbs[size_t(ch) * 6 + 1] = min_y - ch_r_max;
      h_aabbs[size_t(ch) * 6 + 2] = min_z - ch_r_max;
      h_aabbs[size_t(ch) * 6 + 3] = max_x + ch_r_max;
      h_aabbs[size_t(ch) * 6 + 4] = max_y + ch_r_max;
      h_aabbs[size_t(ch) * 6 + 5] = max_z + ch_r_max;
    }
    capsule_chunk_aabbs_.upload(h_aabbs, stream);
  } else {
    capsule_segs_.free();
    capsule_chunk_aabbs_.free();
  }

  // Allocate & initialize 7 persistent per-splat state buffers (28 B/splat)
  peak_blend_.resize(capacity_, stream);
  sens_ema_.resize(capacity_, stream);
  sens_views_ema_.resize(capacity_, stream);
  area_ema_.resize(capacity_, stream);
  trans_frac_ema_.resize(capacity_, stream);
  birth_iter_.resize(capacity_, stream);
  visit_state_.resize(capacity_, stream);

  peak_blend_.zero(stream);
  if (initial_count > 0) {
    const int init_n = std::min(initial_count, capacity_);
    fill_f32_kernel<<<(init_n + 255) / 256, 256, 0, stream>>>(init_n, 0.25f, peak_blend_.data());
  }
  sens_ema_.zero(stream);
  sens_views_ema_.zero(stream);
  area_ema_.zero(stream);
  trans_frac_ema_.zero(stream);
  birth_iter_.zero(stream);
  visit_state_.zero(stream);

  h_int_scratch_.resize(16);
  h_f32_scratch_.resize(4);
  GSPLAT_CUDA_CHECK(cudaGetLastError());
}

void MrnfController::on_checkpoint_restore(int restored_iter, int count, cudaStream_t stream) {
  const int n = std::min(std::max(count, 0), capacity_);
  retire_first_iter_ = -1;
  peak_blend_.zero(stream);
  sens_ema_.zero(stream);
  sens_views_ema_.zero(stream);
  area_ema_.zero(stream);
  trans_frac_ema_.zero(stream);
  birth_iter_.zero(stream);
  visit_state_.zero(stream);
  if (n > 0) {
    const int blocks = (n + 255) / 256;
    fill_f32_kernel<<<blocks, 256, 0, stream>>>(n, 0.5f, peak_blend_.data());
    fill_i32_kernel<<<blocks, 256, 0, stream>>>(n, restored_iter, birth_iter_.data());
  }
  GSPLAT_CUDA_CHECK(cudaGetLastError());
}

MrnfRefineStats MrnfController::refine(
    int iter,
    const MrnfConfig& cfg,
    const OrientedCropBox& cropbox,
    MrnfModelBuffers& model,
    GpuBuffer<int>& out_reset_slots,
    cudaStream_t stream,
    MrnfRefineMode mode) {
  MrnfRefineStats stats{};
  out_reset_slots.clear();

  if (model.count <= 0) return stats;
  if (mode == MrnfRefineMode::PolishClip) {
    if (model.max_screen_share_accum != nullptr && cfg.max_screen_share > 0.0f) {
      const int pb = (model.count + 255) / 256;
      polish_screen_share_clip_kernel<<<pb, 256, 0, stream>>>(
          model.count, cfg.max_screen_share, model.free_mask, model.max_screen_share_accum, model.log_scales);
      GSPLAT_CUDA_CHECK(cudaMemsetAsync(
          model.max_screen_share_accum, 0, size_t(capacity_) * sizeof(float), stream));
    }
    stats.active_count = model.count;
    stats.new_count = model.count;
    return stats;
  }
  if (mode == MrnfRefineMode::Full && iter >= cfg.stop_refine) return stats;

  const int n = model.count;
  const int blocks = (n + 255) / 256;
  const int dt_steps = std::max(cfg.refine_every, 1);

  // Dimensionless view-scaled clocks (zero scene-type branching!)
  const float hl_peak = view_scaled_half_life();
  const float hl_ema = std::max(600.0f, 1.0f * float(num_views_));
  const float decay_peak = std::exp2(-float(dt_steps) / hl_peak);
  const float decay_ema = std::exp2(-float(dt_steps) / hl_ema);
  const int grace_iters = delayed_retirement_iters();
  int ghost_start = std::max(3000, num_views_);
  if (cfg.total_iterations > 0 && cfg.total_iterations < ghost_start) {
    ghost_start = cfg.total_iterations / 2;
  }
  const int stale_steps = std::max(2000, 2 * num_views_);
  const int exchange_warmup = std::max(3 * dt_steps, num_views_);
  const float k_views = float(std::clamp(int(std::lround(0.01 * double(num_views_))), 1, 4));

  h_int_scratch_.resize(16);
  h_f32_scratch_.resize(4);
  view_err_.resize(n, stream);
  need_scores_.resize(n, stream);
  keys_in_.resize(n, stream);
  keys_out_.resize(n, stream);
  idx_in_.resize(n, stream);
  idx_out_.resize(n, stream);
  inside_flags_.resize(n, stream);
  flag_a_.resize(n, stream);
  flag_b_.resize(n, stream);
  sel_a_.resize(n, stream);
  sel_b_.resize(n, stream);
  free_slots_.resize(n, stream);
  is_parent_flag_.resize(n, stream);
  is_parent_flag_.zero(stream);
  counters_.resize(kNumPruneCounters + 4, stream);
  counters_.zero(stream);
  float_accum_.resize(1, stream);
  float_accum_.zero(stream);

  // =========================================================================
  // Phase 1 + Phase 2: Cross-window state EMA update & universal hard pruning
  // =========================================================================
  update_state_and_hard_prune_kernel<<<blocks, 256, 0, stream>>>(
      n, iter, dt_steps, grace_iters, ghost_start, stale_steps,
      decay_peak, decay_ema, cfg, mode, model.scene_scale, cropbox,
      num_capsules_, num_capsule_chunks_, capsule_segs_.data(), capsule_chunk_aabbs_.data(),
      model.means, model.quats, model.log_scales, model.logit_opacities, model.sh0, model.free_mask,
      model.splat_error_accum, model.error_view_count_accum,
      model.marginal_sens_accum, model.sens_view_count_accum,
      model.transition_weight_accum, model.transition_total_weight_accum,
      model.splat_weight_accum,
      model.blend_peak_accum, model.rendered_count_accum,
      peak_blend_.data(), sens_ema_.data(), sens_views_ema_.data(), area_ema_.data(),
      trans_frac_ema_.data(),
      birth_iter_.data(), visit_state_.data(),
      view_err_.data(), inside_flags_.data(),
      free_slots_.data(), counters_.data(), float_accum_.data());

  GSPLAT_CUDA_CHECK(cudaMemcpyAsync(
      h_int_scratch_.data(), counters_.data(), kNumPruneCounters * sizeof(int),
      cudaMemcpyDeviceToHost, stream));
  GSPLAT_CUDA_CHECK(cudaMemcpyAsync(
      h_f32_scratch_.data(), float_accum_.data(), sizeof(float),
      cudaMemcpyDeviceToHost, stream));
  GSPLAT_CUDA_CHECK(cudaStreamSynchronize(stream));

  int n_free = h_int_scratch_.data()[kCntFree];
  const int active_before = h_int_scratch_.data()[kCntActiveBefore];
  stats.pruned_dead = h_int_scratch_.data()[kCntPrunedDead];
  stats.pruned_capsule = h_int_scratch_.data()[kCntPrunedCapsule];
  stats.pruned_ghost = h_int_scratch_.data()[kCntPrunedGhost];
  stats.pruned_stale = h_int_scratch_.data()[kCntPrunedStale];
  const int err_pos_cnt = h_int_scratch_.data()[kCntErrPos];
  const float mean_err = (err_pos_cnt > 0) ? (h_f32_scratch_.data()[0] / float(err_pos_cnt)) : 0.0f;

  const int n_pruned = stats.pruned_dead + stats.pruned_capsule + stats.pruned_ghost +
                       stats.pruned_stale;
  int active_count = active_before - n_pruned;
  const int tail_room = std::max(0, target_cap_ - n);
  const bool at_cap = (active_before >= int(std::floor(0.98f * float(target_cap_))));
  stats.at_cap = at_cap;

  int new_total_count = n;

  if (mode == MrnfRefineMode::Full) {
    // =========================================================================
    // Phase 3: Compute NEED^3 & plan 2-channel split parents BEFORE exchange
    // =========================================================================
    compute_need_and_oversize_keys_kernel<<<blocks, 256, 0, stream>>>(
        n, iter, mean_err, cfg.min_split_opacity, cfg.max_screen_share,
        model.free_mask, model.logit_opacities, view_err_.data(),
        model.max_screen_share_accum, need_scores_.data(), keys_in_.data(), idx_in_.data());

    const bool can_grow = (iter < cfg.grow_until_iter);
    const int base_step_grow = (cfg.max_grow_per_step > 0)
                                   ? cfg.max_grow_per_step
                                   : std::max(1, int(std::ceil(0.05f * float(target_cap_))));
    const int max_grow = (cfg.max_grow_per_step > 0) ? cfg.max_grow_per_step : (base_step_grow + n_pruned);
    const int free_cap = std::min(n_free + tail_room, std::max(0, target_cap_ - active_count));
    const double total_churn_frac = std::max(0.04, 2.0 * double(cfg.reclaim_step_cap));

    int q_exchange_max = 0;
    int n_desired_grow = 0;
    if (can_grow) {
      if (at_cap && iter >= exchange_warmup) {
        const float prog = std::clamp(float(iter) / float(std::max(cfg.grow_until_iter, 1)), 0.0f, 1.0f);
        const float cos_taper = 0.5f * (1.0f + std::cos(3.14159265f * prog));
        const int q_churn = int(std::lround(double(active_count) * double(cfg.reclaim_max_fraction) * double(cos_taper)));
        const int step_cap = std::max(1, int(std::ceil(double(cfg.reclaim_step_cap) * double(active_count))));
        const int total_cap = std::max(1, int(std::ceil(total_churn_frac * double(active_count))));
        const int hard_lim = std::min(step_cap, std::max(0, total_cap - n_pruned));
        q_exchange_max = std::clamp(q_churn - n_pruned / 2, 0, hard_lim);
        n_desired_grow = std::min(max_grow, free_cap + q_exchange_max);
      } else {
        const int below_cap_step = (cfg.max_grow_per_step > 0)
                                       ? cfg.max_grow_per_step
                                       : (std::max(1, int(std::ceil(0.05f * float(std::max(active_count, 1))))) + n_pruned);
        n_desired_grow = std::min({max_grow, below_cap_step, free_cap});
      }
    }

    int n_oversize = 0;
    int n_need = 0;
    int n_actual_parents = 0;

    if (n_desired_grow > 0) {
      parents_.resize(n_desired_grow, stream);

      // Channel A: Oversize screen-share splits (up to 15% of desired growth)
      const int max_oversize =
          (model.max_screen_share_accum != nullptr && cfg.max_screen_share > 0.0f && cfg.oversize_split_fraction > 0.0f)
              ? std::max(1, int(std::ceil(cfg.oversize_split_fraction * float(n_desired_grow))))
              : 0;
      if (max_oversize > 0) {
        size_t tmp_bytes = 0;
        cub::DeviceRadixSort::SortPairsDescending(
            nullptr, tmp_bytes, keys_in_.data(), keys_out_.data(), idx_in_.data(), idx_out_.data(),
            n, 0, 32, stream);
        cub_tmp_.resize(std::max(tmp_bytes, size_t(1)), stream);
        cub::DeviceRadixSort::SortPairsDescending(
            cub_tmp_.data(), tmp_bytes, keys_in_.data(), keys_out_.data(), idx_in_.data(), idx_out_.data(),
            n, 0, 32, stream);

        mark_sorted_valid_flag_kernel<<<blocks, 256, 0, stream>>>(n, -1e30f, keys_out_.data(), flag_a_.data());
        size_t sel_bytes = 0;
        cub::DeviceSelect::Flagged(
            nullptr, sel_bytes, idx_out_.data(), flag_a_.data(), sel_a_.data(),
            counters_.data() + kNumPruneCounters, n, stream);
        cub_tmp_.resize(std::max(sel_bytes, size_t(1)), stream);
        cub::DeviceSelect::Flagged(
            cub_tmp_.data(), sel_bytes, idx_out_.data(), flag_a_.data(), sel_a_.data(),
            counters_.data() + kNumPruneCounters, n, stream);

        GSPLAT_CUDA_CHECK(cudaMemcpyAsync(
            h_int_scratch_.data(), counters_.data() + kNumPruneCounters, sizeof(int),
            cudaMemcpyDeviceToHost, stream));
        GSPLAT_CUDA_CHECK(cudaStreamSynchronize(stream));
        n_oversize = std::min(h_int_scratch_.data()[0], std::min(max_oversize, n_desired_grow));
        if (n_oversize > 0) {
          append_parents_kernel<<<(n_oversize + 255) / 256, 256, 0, stream>>>(
              n_oversize, 0, sel_a_.data(), parents_.data(), is_parent_flag_.data());
        }
      }

      // Channel B: NEED^3 error-driven splits (remaining quota, respecting cropbox_growth_inside with spillover)
      const int rem_grow = n_desired_grow - n_oversize;
      if (rem_grow > 0) {
        compute_need_keys_kernel<<<blocks, 256, 0, stream>>>(
            n, iter, cfg.min_split_opacity, cfg.min_split_scale,
            model.free_mask, is_parent_flag_.data(),
            model.log_scales, model.logit_opacities, need_scores_.data(),
            keys_in_.data(), idx_in_.data());

        size_t tmp_bytes = 0;
        cub::DeviceRadixSort::SortPairsDescending(
            nullptr, tmp_bytes, keys_in_.data(), keys_out_.data(), idx_in_.data(), idx_out_.data(),
            n, 0, 32, stream);
        cub_tmp_.resize(std::max(tmp_bytes, size_t(1)), stream);
        cub::DeviceRadixSort::SortPairsDescending(
            cub_tmp_.data(), tmp_bytes, keys_in_.data(), keys_out_.data(), idx_in_.data(), idx_out_.data(),
            n, 0, 32, stream);

        split_cropbox_flags_kernel<<<blocks, 256, 0, stream>>>(
            n, cropbox.enabled, keys_out_.data(), idx_out_.data(), inside_flags_.data(),
            flag_a_.data(), flag_b_.data());

        size_t sel_in_bytes = 0;
        cub::DeviceSelect::Flagged(
            nullptr, sel_in_bytes, idx_out_.data(), flag_a_.data(), sel_a_.data(),
            counters_.data() + kNumPruneCounters + 0, n, stream);
        cub_tmp_.resize(std::max(sel_in_bytes, size_t(1)), stream);
        cub::DeviceSelect::Flagged(
            cub_tmp_.data(), sel_in_bytes, idx_out_.data(), flag_a_.data(), sel_a_.data(),
            counters_.data() + kNumPruneCounters + 0, n, stream);

        if (cropbox.enabled) {
          size_t sel_out_bytes = 0;
          cub::DeviceSelect::Flagged(
              nullptr, sel_out_bytes, idx_out_.data(), flag_b_.data(), sel_b_.data(),
              counters_.data() + kNumPruneCounters + 1, n, stream);
          cub_tmp_.resize(std::max(sel_out_bytes, size_t(1)), stream);
          cub::DeviceSelect::Flagged(
              cub_tmp_.data(), sel_out_bytes, idx_out_.data(), flag_b_.data(), sel_b_.data(),
              counters_.data() + kNumPruneCounters + 1, n, stream);
        }

        GSPLAT_CUDA_CHECK(cudaMemcpyAsync(
            h_int_scratch_.data(), counters_.data() + kNumPruneCounters, 2 * sizeof(int),
            cudaMemcpyDeviceToHost, stream));
        GSPLAT_CUDA_CHECK(cudaStreamSynchronize(stream));

        const int n_in = h_int_scratch_.data()[0];
        const int n_out = cropbox.enabled ? h_int_scratch_.data()[1] : 0;
        int take_in = 0;
        int take_out = 0;
        if (!cropbox.enabled) {
          take_in = std::min(n_in, rem_grow);
        } else {
          const int want_in = int(std::ceil(float(rem_grow) * cfg.cropbox_growth_inside));
          take_in = std::min(n_in, want_in);
          take_out = std::min(n_out, rem_grow - take_in);
          if (take_in + take_out < rem_grow && n_in > take_in) {
            take_in = std::min(n_in, rem_grow - take_out);
          }
        }
        n_need = take_in + take_out;
        if (take_in > 0) {
          append_parents_kernel<<<(take_in + 255) / 256, 256, 0, stream>>>(
              take_in, n_oversize, sel_a_.data(), parents_.data(), is_parent_flag_.data());
        }
        if (take_out > 0) {
          append_parents_kernel<<<(take_out + 255) / 256, 256, 0, stream>>>(
              take_out, n_oversize + take_in, sel_b_.data(), parents_.data(), is_parent_flag_.data());
        }
      }
      n_actual_parents = n_oversize + n_need;
    }

    // Compute covered-backing size floor = median_max_log_scale + log(6.0) (v1.2.4 MRNF_KEEP_COVERED_SIZE_FACTOR)
    float covered_log_size_floor = FLT_MAX;
    if (active_count > 0) {
      extract_max_log_scale_kernel<<<blocks, 256, 0, stream>>>(
          n, model.free_mask, model.log_scales, keys_in_.data());
      size_t tmp_bytes = 0;
      cub::DeviceRadixSort::SortKeys(
          nullptr, tmp_bytes, keys_in_.data(), keys_out_.data(), n, 0, 32, stream);
      cub_tmp_.resize(std::max(tmp_bytes, size_t(1)), stream);
      cub::DeviceRadixSort::SortKeys(
          cub_tmp_.data(), tmp_bytes, keys_in_.data(), keys_out_.data(), n, 0, 32, stream);
      const int med_idx = std::min(active_count / 2, n - 1);
      GSPLAT_CUDA_CHECK(cudaMemcpyAsync(
          h_f32_scratch_.data(), keys_out_.data() + med_idx, sizeof(float),
          cudaMemcpyDeviceToHost, stream));
      GSPLAT_CUDA_CHECK(cudaStreamSynchronize(stream));
      const float med_ls = h_f32_scratch_.data()[0];
      if (std::isfinite(med_ls) && med_ls < 1e20f) {
        covered_log_size_floor = med_ls + std::log(6.0f);
      }
    }

    // =========================================================================
    // Phase 4a: v1.2.4 retire_lowest_reach (dead rows first, then lowest peak/max(op, 0.35),
    //           1.5% linear taper from first refine at cap -> 0 at grow_until_iter)
    // =========================================================================
    int n_dead_retired = 0;
    if (at_cap && iter < cfg.grow_until_iter) {
      if (retire_first_iter_ < 0) {
        retire_first_iter_ = iter;
      }
      const float span = float(std::max(cfg.grow_until_iter - retire_first_iter_, 1));
      const float taper = std::clamp(float(cfg.grow_until_iter - iter) / span, 0.0f, 1.0f);
      const int total_cap = std::max(1, int(std::ceil(total_churn_frac * double(active_count))));
      const int reach_quota = int(std::lround(0.015 * double(active_count) * double(taper)));
      const int dead_cap = std::min(reach_quota, std::max(0, total_cap - n_pruned));
      if (dead_cap > 0) {
        compute_retire_reach_keys_kernel<<<blocks, 256, 0, stream>>>(
            n, iter, grace_iters, covered_log_size_floor,
            model.free_mask, is_parent_flag_.data(),
            model.log_scales, model.logit_opacities,
            peak_blend_.data(), birth_iter_.data(), visit_state_.data(),
            keys_in_.data(), idx_in_.data());

        size_t tmp_bytes = 0;
        cub::DeviceRadixSort::SortPairs(
            nullptr, tmp_bytes, keys_in_.data(), keys_out_.data(), idx_in_.data(), idx_out_.data(),
            n, 0, 32, stream);
        cub_tmp_.resize(std::max(tmp_bytes, size_t(1)), stream);
        cub::DeviceRadixSort::SortPairs(
            cub_tmp_.data(), tmp_bytes, keys_in_.data(), keys_out_.data(), idx_in_.data(), idx_out_.data(),
            n, 0, 32, stream);

        mark_lt_flag_kernel<<<blocks, 256, 0, stream>>>(n, 1e30f, keys_out_.data(), flag_a_.data());
        size_t sel_bytes = 0;
        cub::DeviceSelect::Flagged(
            nullptr, sel_bytes, idx_out_.data(), flag_a_.data(), sel_a_.data(),
            counters_.data() + kNumPruneCounters + 2, n, stream);
        cub_tmp_.resize(std::max(sel_bytes, size_t(1)), stream);
        cub::DeviceSelect::Flagged(
            cub_tmp_.data(), sel_bytes, idx_out_.data(), flag_a_.data(), sel_a_.data(),
            counters_.data() + kNumPruneCounters + 2, n, stream);

        GSPLAT_CUDA_CHECK(cudaMemcpyAsync(
            h_int_scratch_.data(), counters_.data() + kNumPruneCounters + 2, sizeof(int),
            cudaMemcpyDeviceToHost, stream));
        GSPLAT_CUDA_CHECK(cudaStreamSynchronize(stream));

        n_dead_retired = std::min(h_int_scratch_.data()[0], dead_cap);
        if (n_dead_retired > 0) {
          retire_victims_kernel<<<(n_dead_retired + 255) / 256, 256, 0, stream>>>(
              n_dead_retired, n_free, sel_a_.data(), model.free_mask, model.quats, free_slots_.data());
          n_free += n_dead_retired;
          active_count -= n_dead_retired;
          stats.retired_dead_zone = n_dead_retired;
        }
      }
    }

    // =========================================================================
    // Phase 4b: Exact 1-to-1 matched living-victim marginal-sensitivity exchange
    // =========================================================================
    int n_exchanged = 0;
    if (can_grow && at_cap && iter >= exchange_warmup && n_actual_parents > 0) {
      const int n_exchange_needed = std::max(0, n_actual_parents - (n_free + tail_room));
      const int n_exchange_cap = std::min(n_exchange_needed, std::max(0, q_exchange_max - n_dead_retired));
      if (n_exchange_cap > 0) {
        compute_exchange_victim_keys_kernel<<<blocks, 256, 0, stream>>>(
            n, iter, grace_iters, k_views, model.free_mask, is_parent_flag_.data(),
            need_scores_.data(), peak_blend_.data(), sens_ema_.data(), sens_views_ema_.data(),
            area_ema_.data(), birth_iter_.data(), visit_state_.data(),
            keys_in_.data(), idx_in_.data());

        size_t tmp_bytes = 0;
        cub::DeviceRadixSort::SortPairs(
            nullptr, tmp_bytes, keys_in_.data(), keys_out_.data(), idx_in_.data(), idx_out_.data(),
            n, 0, 32, stream);
        cub_tmp_.resize(std::max(tmp_bytes, size_t(1)), stream);
        cub::DeviceRadixSort::SortPairs(
            cub_tmp_.data(), tmp_bytes, keys_in_.data(), keys_out_.data(), idx_in_.data(), idx_out_.data(),
            n, 0, 32, stream);

        mark_lt_flag_kernel<<<blocks, 256, 0, stream>>>(n, 1e30f, keys_out_.data(), flag_a_.data());
        size_t sel_bytes = 0;
        cub::DeviceSelect::Flagged(
            nullptr, sel_bytes, idx_out_.data(), flag_a_.data(), sel_a_.data(),
            counters_.data() + kNumPruneCounters + 2, n, stream);
        cub_tmp_.resize(std::max(sel_bytes, size_t(1)), stream);
        cub::DeviceSelect::Flagged(
            cub_tmp_.data(), sel_bytes, idx_out_.data(), flag_a_.data(), sel_a_.data(),
            counters_.data() + kNumPruneCounters + 2, n, stream);

        GSPLAT_CUDA_CHECK(cudaMemcpyAsync(
            h_int_scratch_.data(), counters_.data() + kNumPruneCounters + 2, sizeof(int),
            cudaMemcpyDeviceToHost, stream));
        GSPLAT_CUDA_CHECK(cudaStreamSynchronize(stream));

        n_exchanged = std::min(h_int_scratch_.data()[0], n_exchange_cap);
        if (n_exchanged > 0) {
          retire_victims_kernel<<<(n_exchanged + 255) / 256, 256, 0, stream>>>(
              n_exchanged, n_free, sel_a_.data(), model.free_mask, model.quats, free_slots_.data());
          n_free += n_exchanged;
          active_count -= n_exchanged;
          stats.exchanged_slots = n_exchanged;
        }
      }
    }

    // =========================================================================
    // Phase 4c: Execute Brush smooth covariance-aware anti-correlated split
    // =========================================================================
    const int n_exec = std::min(n_actual_parents, n_free + tail_room);
    if (n_exec > 0) {
      targets_.resize(n_exec, stream);
      out_reset_slots.resize(size_t(n_exec) * 2u, stream);
      smooth_cov_split_kernel<<<(n_exec + 255) / 256, 256, 0, stream>>>(
          n_exec, iter, model.num_sb_lobes * 6, n_free, n, cfg.max_screen_share,
          parents_.data(), free_slots_.data(), model.max_screen_share_accum,
          model.means, model.quats, model.log_scales, model.logit_opacities,
          model.sh0, model.sb_lobes, model.free_mask,
          peak_blend_.data(), sens_ema_.data(), sens_views_ema_.data(), area_ema_.data(),
          trans_frac_ema_.data(),
          birth_iter_.data(), visit_state_.data(),
          targets_.data(), out_reset_slots.data());

      const int added_tail = std::max(0, n_exec - n_free);
      new_total_count = std::min(capacity_, n + added_tail);
      active_count += n_exec;
      stats.split_created = n_exec;
      stats.split_oversize = std::min(n_oversize, n_exec);
      stats.split_need = n_exec - stats.split_oversize;
    }

    // =========================================================================
    // Phase 5: Uniform opacity decay + all-splat scale decay + screen-share backstop + needle taming
    // =========================================================================
    if (new_total_count > 0) {
      const float t_rem = std::clamp(
          1.0f - float(iter) / float(std::max(cfg.total_iterations, 1)), 0.0f, 1.0f);
      int* needle_cnt_dev = counters_.data() + kNumPruneCounters + 3;
      GSPLAT_CUDA_CHECK(cudaMemsetAsync(needle_cnt_dev, 0, sizeof(int), stream));
      post_refine_decay_and_clamp_kernel<<<(new_total_count + 255) / 256, 256, 0, stream>>>(
          new_total_count, iter, grace_iters, t_rem, covered_log_size_floor, cfg,
          model.free_mask, birth_iter_.data(), visit_state_.data(), peak_blend_.data(),
          model.rendered_count_accum, model.max_screen_share_accum, trans_frac_ema_.data(),
          model.log_scales, model.logit_opacities, needle_cnt_dev);
      GSPLAT_CUDA_CHECK(cudaMemcpyAsync(
          h_int_scratch_.data(), needle_cnt_dev, sizeof(int), cudaMemcpyDeviceToHost, stream));
      GSPLAT_CUDA_CHECK(cudaStreamSynchronize(stream));
      stats.clamped_needles = h_int_scratch_.data()[0];
    }
  } else if (mode == MrnfRefineMode::FinalCleanup && new_total_count > 0 &&
             model.max_screen_share_accum != nullptr && cfg.max_screen_share > 0.0f) {
    polish_screen_share_clip_kernel<<<(new_total_count + 255) / 256, 256, 0, stream>>>(
        new_total_count, cfg.max_screen_share, model.free_mask,
        model.max_screen_share_accum, model.log_scales);
  }

  model.count = new_total_count;
  stats.active_count = active_count;
  stats.new_count = new_total_count;

  // ===========================================================================
  // Phase 6: Reset all per-window accumulators
  // ===========================================================================
  auto zero_f32 = [&](float* ptr) {
    if (ptr != nullptr) {
      GSPLAT_CUDA_CHECK(cudaMemsetAsync(ptr, 0, size_t(capacity_) * sizeof(float), stream));
    }
  };
  auto zero_u32 = [&](uint32_t* ptr) {
    if (ptr != nullptr) {
      GSPLAT_CUDA_CHECK(cudaMemsetAsync(ptr, 0, size_t(capacity_) * sizeof(uint32_t), stream));
    }
  };
  zero_f32(model.splat_error_accum);
  zero_u32(model.error_view_count_accum);
  zero_f32(model.marginal_sens_accum);
  zero_u32(model.sens_view_count_accum);
  zero_f32(model.transition_weight_accum);
  zero_f32(model.transition_total_weight_accum);
  zero_f32(model.splat_weight_accum);
  zero_u32(model.rendered_count_accum);
  zero_f32(model.max_screen_share_accum);
  zero_f32(model.blend_peak_accum);

  GSPLAT_CUDA_CHECK(cudaGetLastError());
  release_transient_scratch(stream);
  return stats;
}

int MrnfController::morton_reorder(
    MrnfModelBuffers& model,
    GpuBuffer<int>& out_new_to_old,
    cudaStream_t stream) {
  out_new_to_old.clear();
  if (model.count <= 0) return 0;

  const int n = model.count;
  const int blocks = (n + 255) / 256;

  // 1. Active AABB
  h_int_scratch_.resize(16);
  h_int_scratch_.data()[0] = 0x7FFFFFFF;
  h_int_scratch_.data()[1] = 0x7FFFFFFF;
  h_int_scratch_.data()[2] = 0x7FFFFFFF;
  h_int_scratch_.data()[3] = int(0x80000000);
  h_int_scratch_.data()[4] = int(0x80000000);
  h_int_scratch_.data()[5] = int(0x80000000);
  aabb_i_.resize(6, stream);
  GSPLAT_CUDA_CHECK(cudaMemcpyAsync(
      aabb_i_.data(), h_int_scratch_.data(), 6 * sizeof(int), cudaMemcpyHostToDevice, stream));
  compute_active_aabb_kernel<<<blocks, 256, 0, stream>>>(
      n, model.means, model.free_mask, aabb_i_.data(), aabb_i_.data() + 3);

  GSPLAT_CUDA_CHECK(cudaMemcpyAsync(
      h_int_scratch_.data(), aabb_i_.data(), 6 * sizeof(int), cudaMemcpyDeviceToHost, stream));
  GSPLAT_CUDA_CHECK(cudaStreamSynchronize(stream));
  auto ordered_int_to_float = [](int v) -> float {
    const int raw = (v >= 0) ? v : (v ^ 0x7FFFFFFF);
    float f = 0.0f;
    std::memcpy(&f, &raw, sizeof(float));
    return f;
  };
  float min_p[3], max_p[3];
  for (int d = 0; d < 3; ++d) {
    min_p[d] = ordered_int_to_float(h_int_scratch_.data()[d]);
    max_p[d] = ordered_int_to_float(h_int_scratch_.data()[d + 3]);
    if (!(max_p[d] > min_p[d])) {
      min_p[d] = -1.0f;
      max_p[d] = 1.0f;
    }
  }
  const float inv_span[3] = {
      1.0f / std::max(max_p[0] - min_p[0], 1e-4f),
      1.0f / std::max(max_p[1] - min_p[1], 1e-4f),
      1.0f / std::max(max_p[2] - min_p[2], 1e-4f)};

  // 2. Compute 63-bit Morton keys (UINT64_MAX for free slots)
  morton_keys_in_.resize(n, stream);
  morton_keys_out_.resize(n, stream);
  idx_in_.resize(n, stream);
  out_new_to_old.resize(n, stream);
  active_cnt_buf_.resize(1, stream);
  active_cnt_buf_.zero(stream);

  compute_morton63_keys_kernel<<<blocks, 256, 0, stream>>>(
      n, min_p[0], min_p[1], min_p[2], inv_span[0], inv_span[1], inv_span[2],
      model.means, model.free_mask, morton_keys_in_.data(), idx_in_.data(), active_cnt_buf_.data());

  GSPLAT_CUDA_CHECK(cudaMemcpyAsync(
      h_int_scratch_.data(), active_cnt_buf_.data(), sizeof(int), cudaMemcpyDeviceToHost, stream));
  GSPLAT_CUDA_CHECK(cudaStreamSynchronize(stream));
  const int active_count = h_int_scratch_.data()[0];

  // 3. CUB SortPairs
  size_t temp_bytes = 0;
  cub::DeviceRadixSort::SortPairs(
      nullptr, temp_bytes, morton_keys_in_.data(), morton_keys_out_.data(),
      idx_in_.data(), out_new_to_old.data(), n, 0, 64, stream);
  cub_tmp_.resize(std::max(temp_bytes, size_t(1)), stream);
  cub::DeviceRadixSort::SortPairs(
      cub_tmp_.data(), temp_bytes, morton_keys_in_.data(), morton_keys_out_.data(),
      idx_in_.data(), out_new_to_old.data(), n, 0, 64, stream);

  // 4. Gather all SOA buffers + 7 persistent MRNF states + all accumulators
  const int sb_dim = model.num_sb_lobes * 6;
  const int zero_end = std::max(capacity_, n);
  gather_f32_.resize(size_t(n) * 4u, stream);
  gather_u8_.resize(n, stream);
  gather_i32_.resize(n, stream);
  gather_u32_.resize(n, stream);

  auto permute_f32_buf = [&](float* buf, int stride) {
    if (!buf || n <= 0 || stride <= 0) return;
    if (stride <= 4) {
      gather_f32_strided_kernel<<<blocks, 256, 0, stream>>>(
          n, stride, 0, stride, out_new_to_old.data(), buf, gather_f32_.data());
      GSPLAT_CUDA_CHECK(cudaMemcpyAsync(
          buf, gather_f32_.data(), size_t(n) * stride * sizeof(float),
          cudaMemcpyDeviceToDevice, stream));
      return;
    }
    for (int off = 0; off < stride; off += 4) {
      const int cw = std::min(4, stride - off);
      gather_f32_strided_kernel<<<blocks, 256, 0, stream>>>(
          n, stride, off, cw, out_new_to_old.data(), buf, gather_f32_.data());
      scatter_f32_strided_kernel<<<blocks, 256, 0, stream>>>(
          n, stride, off, cw, gather_f32_.data(), buf);
    }
  };

  auto permute_and_zero_f32 = [&](float* buf) {
    if (!buf) return;
    if (active_count > 0) {
      gather_scalar_buffer_kernel<<<(active_count + 255) / 256, 256, 0, stream>>>(
          active_count, out_new_to_old.data(), buf, gather_f32_.data());
      GSPLAT_CUDA_CHECK(cudaMemcpyAsync(
          buf, gather_f32_.data(), size_t(active_count) * sizeof(float),
          cudaMemcpyDeviceToDevice, stream));
    }
    if (zero_end > active_count) {
      GSPLAT_CUDA_CHECK(cudaMemsetAsync(
          buf + active_count, 0, size_t(zero_end - active_count) * sizeof(float), stream));
    }
  };

  auto permute_and_zero_i32 = [&](int32_t* buf) {
    if (!buf) return;
    if (active_count > 0) {
      gather_scalar_buffer_kernel<<<(active_count + 255) / 256, 256, 0, stream>>>(
          active_count, out_new_to_old.data(), buf, gather_i32_.data());
      GSPLAT_CUDA_CHECK(cudaMemcpyAsync(
          buf, gather_i32_.data(), size_t(active_count) * sizeof(int32_t),
          cudaMemcpyDeviceToDevice, stream));
    }
    if (zero_end > active_count) {
      GSPLAT_CUDA_CHECK(cudaMemsetAsync(
          buf + active_count, 0, size_t(zero_end - active_count) * sizeof(int32_t), stream));
    }
  };

  auto permute_and_zero_u32 = [&](uint32_t* buf) {
    if (!buf) return;
    if (active_count > 0) {
      gather_scalar_buffer_kernel<<<(active_count + 255) / 256, 256, 0, stream>>>(
          active_count, out_new_to_old.data(), buf, gather_u32_.data());
      GSPLAT_CUDA_CHECK(cudaMemcpyAsync(
          buf, gather_u32_.data(), size_t(active_count) * sizeof(uint32_t),
          cudaMemcpyDeviceToDevice, stream));
    }
    if (zero_end > active_count) {
      GSPLAT_CUDA_CHECK(cudaMemsetAsync(
          buf + active_count, 0, size_t(zero_end - active_count) * sizeof(uint32_t), stream));
    }
  };

  permute_f32_buf(model.means, 3);
  permute_f32_buf(model.quats, 4);
  permute_f32_buf(model.log_scales, 3);
  permute_f32_buf(model.logit_opacities, 1);
  permute_f32_buf(model.sh0, 3);
  if (sb_dim > 0 && model.sb_lobes) {
    permute_f32_buf(model.sb_lobes, sb_dim);
  }
  if (model.free_mask) {
    gather_scalar_buffer_kernel<<<blocks, 256, 0, stream>>>(
        n, out_new_to_old.data(), model.free_mask, gather_u8_.data());
    GSPLAT_CUDA_CHECK(cudaMemcpyAsync(
        model.free_mask, gather_u8_.data(), size_t(n) * sizeof(uint8_t),
        cudaMemcpyDeviceToDevice, stream));
  }

  // Permute & zero-tail all 7 persistent MRNF state buffers
  permute_and_zero_f32(peak_blend_.data());
  permute_and_zero_f32(sens_ema_.data());
  permute_and_zero_f32(sens_views_ema_.data());
  permute_and_zero_f32(area_ema_.data());
  permute_and_zero_f32(trans_frac_ema_.data());
  permute_and_zero_i32(birth_iter_.data());
  permute_and_zero_u32(visit_state_.data());

  // Permute & zero-tail all 10 window accumulators
  permute_and_zero_f32(model.splat_error_accum);
  permute_and_zero_u32(model.error_view_count_accum);
  permute_and_zero_f32(model.marginal_sens_accum);
  permute_and_zero_u32(model.sens_view_count_accum);
  permute_and_zero_f32(model.transition_weight_accum);
  permute_and_zero_f32(model.transition_total_weight_accum);
  permute_and_zero_f32(model.splat_weight_accum);
  permute_and_zero_u32(model.rendered_count_accum);
  permute_and_zero_f32(model.max_screen_share_accum);
  permute_and_zero_f32(model.blend_peak_accum);

  model.count = active_count;
  out_new_to_old.resize(active_count, stream);
  GSPLAT_CUDA_CHECK(cudaGetLastError());
  release_transient_scratch(stream);
  return active_count;
}

int MrnfController::crop_to_roi(
    const OrientedCropBox& cropbox,
    MrnfModelBuffers& model,
    GpuBuffer<int>& out_new_to_old,
    cudaStream_t stream) {
  if (model.count <= 0) {
    out_new_to_old.clear();
    return 0;
  }
  if (cropbox.enabled && model.means != nullptr && model.free_mask != nullptr && model.quats != nullptr) {
    const int blocks = (model.count + 255) / 256;
    mark_outside_cropbox_free_kernel<<<blocks, 256, 0, stream>>>(
        model.count, cropbox, model.means, model.free_mask, model.quats);
    GSPLAT_CUDA_CHECK(cudaGetLastError());
  }
  return morton_reorder(model, out_new_to_old, stream);
}

void MrnfController::download_peak_importance(std::vector<float>& out, int count, cudaStream_t stream) const {
  const int n = std::min(count, int(peak_blend_.size()));
  out.resize(size_t(std::max(n, 0)));
  if (n > 0) {
    GSPLAT_CUDA_CHECK(cudaMemcpyAsync(
        out.data(), peak_blend_.data(), size_t(n) * sizeof(float), cudaMemcpyDeviceToHost, stream));
    GSPLAT_CUDA_CHECK(cudaStreamSynchronize(stream));
  }
}

void MrnfController::download_birth_iters(std::vector<int32_t>& out, int count, cudaStream_t stream) const {
  const int n = std::min(count, int(birth_iter_.size()));
  out.resize(size_t(std::max(n, 0)));
  if (n > 0) {
    GSPLAT_CUDA_CHECK(cudaMemcpyAsync(
        out.data(), birth_iter_.data(), size_t(n) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    GSPLAT_CUDA_CHECK(cudaStreamSynchronize(stream));
  }
}

void MrnfController::download_trans_frac(std::vector<float>& out, int count, cudaStream_t stream) const {
  const int n = std::min(count, int(trans_frac_ema_.size()));
  out.resize(size_t(std::max(n, 0)));
  if (n > 0) {
    GSPLAT_CUDA_CHECK(cudaMemcpyAsync(
        out.data(), trans_frac_ema_.data(), size_t(n) * sizeof(float), cudaMemcpyDeviceToHost, stream));
    GSPLAT_CUDA_CHECK(cudaStreamSynchronize(stream));
  }
}

void MrnfController::release_transient_scratch(cudaStream_t stream) {
  GSPLAT_CUDA_CHECK(cudaStreamSynchronize(stream));
  view_err_.free();
  need_scores_.free();
  keys_in_.free();
  keys_out_.free();
  idx_in_.free();
  idx_out_.free();
  inside_flags_.free();
  flag_a_.free();
  flag_b_.free();
  sel_a_.free();
  sel_b_.free();
  free_slots_.free();
  parents_.free();
  targets_.free();
  is_parent_flag_.free();
  cub_tmp_.free();
  morton_keys_in_.free();
  morton_keys_out_.free();
  gather_f32_.free();
  gather_u8_.free();
  gather_i32_.free();
  gather_u32_.free();
}

}  // namespace geosun::splat
