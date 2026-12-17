/* Copyright (c) 2026 Geosun. All rights reserved. */

#include "engine/density/mrnf_controller.hpp"

#include "base/cuda_check.hpp"

#include <cub/cub.cuh>
#include <algorithm>
#include <cfloat>
#include <cmath>

namespace geosun::splat {
namespace {

constexpr int kCapsuleChunk = 128;

__device__ __forceinline__ float clampf(float x, float lo, float hi) {
  return fminf(fmaxf(x, lo), hi);
}

__device__ __forceinline__ bool point_in_cropbox(
    float px, float py, float pz, const OrientedCropBox& box) {
  if (!box.enabled) return true;
  float rx = px - box.center[0];
  float ry = py - box.center[1];
  float rz = pz - box.center[2];
  for (int a = 0; a < 3; ++a) {
    float p = box.R_world_to_box[a * 3 + 0] * rx +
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
  float abx = bx - ax, aby = by - ay, abz = bz - az;
  float apx = px - ax, apy = py - ay, apz = pz - az;
  float ab2 = abx * abx + aby * aby + abz * abz;
  float t = (ab2 > 1e-12f) ? clampf((apx * abx + apy * aby + apz * abz) / ab2, 0.0f, 1.0f) : 0.0f;
  float dx = apx - t * abx;
  float dy = apy - t * aby;
  float dz = apz - t * abz;
  return dx * dx + dy * dy + dz * dz;
}

__global__ void update_prune_and_score_kernel(
    int count, int iter, int delay_iters, float decay,
    MrnfConfig cfg, float scene_scale, OrientedCropBox box,
    bool is_real_scene,
    int num_capsules, int num_chunks,
    const float* __restrict__ capsule_segs,
    const float* __restrict__ capsule_chunk_aabbs,
    const float* __restrict__ means,
    const float* __restrict__ log_scales,
    const float* __restrict__ logit_opacities,
    uint8_t* __restrict__ free_mask,
    const float* __restrict__ splat_error_accum,
    const float* __restrict__ splat_weight_accum,
    const float* __restrict__ behind_distrust_accum,
    const float* __restrict__ front_confirm_accum,
    const float* __restrict__ blend_peak_accum,
    const uint32_t* __restrict__ rendered_count_accum,
    float* __restrict__ peak_importance,
    const int32_t* __restrict__ birth_iter,
    float* __restrict__ split_scores,
    int* __restrict__ split_indices,
    uint8_t* __restrict__ inside_cropbox_flags,
    float* __restrict__ retiree_keys,
    int* __restrict__ retiree_indices,
    int* __restrict__ free_slots,
    int* __restrict__ counters) {  // [0]=free, [1]=pruned_ghost, [2]=pruned_cap, [3]=active
  __shared__ float s_segs[kCapsuleChunk * 6];
  __shared__ float s_aabb[6];

  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  const bool valid = (i < count);

  float px = 0.0f, py = 0.0f, pz = 0.0f;
  const bool is_free = !valid || (free_mask[i] != 0);
  if (valid) {
    px = means[i * 3 + 0];
    py = means[i * 3 + 1];
    pz = means[i * 3 + 2];
  }

  // Deduplicated, chunk-AABB culled camera free-space capsule envelope check.
  bool in_capsule = false;
  if (num_capsules > 0 && cfg.camera_capsule_radius_m > 0.0f && capsule_segs && capsule_chunk_aabbs) {
    const float r = cfg.camera_capsule_radius_m;
    const float r2 = r * r;
    for (int ch = 0; ch < num_chunks; ++ch) {
      const int base = ch * kCapsuleChunk;
      const int chunk = min(kCapsuleChunk, num_capsules - base);
      if (threadIdx.x < 6) {
        s_aabb[threadIdx.x] = capsule_chunk_aabbs[ch * 6 + threadIdx.x];
      }
      for (int t = threadIdx.x; t < chunk * 6; t += blockDim.x) {
        s_segs[t] = capsule_segs[base * 6 + t];
      }
      __syncthreads();

      if (!is_free && !in_capsule &&
          px >= s_aabb[0] - r && px <= s_aabb[3] + r &&
          py >= s_aabb[1] - r && py <= s_aabb[4] + r &&
          pz >= s_aabb[2] - r && pz <= s_aabb[5] + r) {
        for (int k = 0; k < chunk; ++k) {
          const int off = k * 6;
          const float d2 = dist_sq_point_segment(
              px, py, pz,
              s_segs[off + 0], s_segs[off + 1], s_segs[off + 2],
              s_segs[off + 3], s_segs[off + 4], s_segs[off + 5]);
          if (d2 < r2) {
            in_capsule = true;
            break;
          }
        }
      }
      __syncthreads();
    }
  }

  if (!valid) return;

  split_indices[i] = i;
  retiree_indices[i] = i;

  if (is_free) {
    split_scores[i] = -1.0f;
    retiree_keys[i] = FLT_MAX;
    inside_cropbox_flags[i] = 0;
    int pos = atomicAdd(&counters[0], 1);
    free_slots[pos] = i;
    return;
  }

  float ls0 = log_scales[i * 3 + 0];
  float ls1 = log_scales[i * 3 + 1];
  float ls2 = log_scales[i * 3 + 2];
  float lop = logit_opacities[i];

  bool finite_ok = isfinite(px) && isfinite(py) && isfinite(pz) &&
                   isfinite(ls0) && isfinite(ls1) && isfinite(ls2) && isfinite(lop);
  float op = finite_ok ? (1.0f / (1.0f + expf(-lop))) : 0.0f;
  float s_max = finite_ok ? fmaxf(expf(fminf(ls0, 10.0f)),
                                  fmaxf(expf(fminf(ls1, 10.0f)), expf(fminf(ls2, 10.0f))))
                          : 0.0f;

  float w_acc = splat_weight_accum ? splat_weight_accum[i] : 0.0f;
  float err_acc = splat_error_accum ? splat_error_accum[i] : 0.0f;
  float bd_acc = behind_distrust_accum ? behind_distrust_accum[i] : 0.0f;
  float fc_acc = front_confirm_accum ? front_confirm_accum[i] : 0.0f;
  uint32_t r_cnt = rendered_count_accum ? rendered_count_accum[i] : 1u;

  const bool behind_enabled = (iter >= cfg.behind_start_iter);
  const bool past_birth_grace = (cfg.behind_start_iter == 0) || ((iter - birth_iter[i]) >= cfg.refine_every * 2);
  const bool not_front_confirmed = (front_confirm_accum == nullptr) || (fc_acc < 0.5f * bd_acc);
  const float min_distrust_weight = is_real_scene ? 0.5f : 0.05f;
  const float distrust_thresh = is_real_scene ? cfg.distrust_ratio_thresh : 0.35f;
  bool distrust_ghost = behind_enabled && past_birth_grace && not_front_confirmed &&
                        (w_acc > min_distrust_weight) && (bd_acc > distrust_thresh * w_acc);
  bool dead_ghost = !finite_ok || (op < cfg.min_opacity) || distrust_ghost ||
                    (s_max > cfg.max_world_scale_frac * fmaxf(scene_scale, 1e-3f));

  if (in_capsule) {
    free_mask[i] = 1;
    split_scores[i] = -1.0f;
    retiree_keys[i] = FLT_MAX;
    inside_cropbox_flags[i] = 0;
    atomicAdd(&counters[2], 1);
    int pos = atomicAdd(&counters[0], 1);
    free_slots[pos] = i;
    return;
  }

  if (dead_ghost) {
    free_mask[i] = 1;
    split_scores[i] = -1.0f;
    retiree_keys[i] = FLT_MAX;
    inside_cropbox_flags[i] = 0;
    atomicAdd(&counters[1], 1);
    int pos = atomicAdd(&counters[0], 1);
    free_slots[pos] = i;
    return;
  }

  atomicAdd(&counters[3], 1);

  float cur_imp = blend_peak_accum
                      ? blend_peak_accum[i]
                      : ((w_acc > 0.0f) ? (w_acc / float(max(r_cnt, 1u))) : 0.0f);
  float p_imp = fmaxf(peak_importance[i] * decay, cur_imp);
  peak_importance[i] = p_imp;

  // Delayed retirement eligibility will be evaluated after split_scores
  uint8_t in_box = point_in_cropbox(px, py, pz, box) ? 1 : 0;
  inside_cropbox_flags[i] = in_box;

  if (r_cnt >= cfg.min_rendered_views &&
      s_max >= cfg.min_split_scale &&
      op >= cfg.min_split_opacity &&
      w_acc >= cfg.min_split_weight) {
    float norm_err = err_acc / fmaxf(w_acc, 1e-6f);
    float footprint_weight = fminf(w_acc / fmaxf(cfg.min_split_weight, 1e-6f), 4.0f);
    split_scores[i] = norm_err * sqrtf(footprint_weight);
  } else {
    split_scores[i] = -1.0f;
  }

  // Delayed retirement eligibility (keep actively covered surfaces!)
  const bool keep_covered =
      (r_cnt >= cfg.min_rendered_views) && (w_acc >= cfg.min_split_weight) &&
      (front_confirm_accum == nullptr || fc_acc >= 0.5f * bd_acc);
  int age = iter - birth_iter[i];
  if (age >= delay_iters && !keep_covered && split_scores[i] < cfg.split_error_thresh) {
    retiree_keys[i] = p_imp;
  } else {
    retiree_keys[i] = FLT_MAX;
  }
}

__global__ void post_refine_decay_and_noise_kernel(
    int count,
    int iter,
    bool apply_noise,
    float t_scale,
    float opacity_decay,
    float scale_decay,
    float noise_amp,
    const uint8_t* __restrict__ free_mask,
    const int32_t* __restrict__ birth_iter,
    const float* __restrict__ splat_weight_accum,
    const uint32_t* __restrict__ rendered_count_accum,
    float* __restrict__ means,
    float* __restrict__ log_scales,
    float* __restrict__ logit_opacities) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count || (free_mask && free_mask[i] != 0)) return;
  if (birth_iter && birth_iter[i] == iter) return;  // Do not decay/jitter newly split children at birth

  const float w_acc = splat_weight_accum ? splat_weight_accum[i] : 0.0f;
  const uint32_t r_cnt = rendered_count_accum ? rendered_count_accum[i] : 0u;
  const bool keep_covered = (r_cnt >= 1u && w_acc >= 0.02f);

  float lop = logit_opacities[i];
  float op = 1.0f / (1.0f + expf(-lop));
  // Rendered-only opacity decay attenuated by (1 - train_t) + covered surface reach (master:mrnf_decay_kernel<true>)
  if (opacity_decay > 0.0f && t_scale > 0.0f && r_cnt > 0u) {
    const float reach = keep_covered ? 0.15f : 1.0f;
    const float op_new = clampf(op - opacity_decay * t_scale * reach, 1e-4f, 1.0f - 1e-4f);
    logit_opacities[i] = logf(op_new / (1.0f - op_new));
    op = op_new;
  }
  if (scale_decay > 0.0f && t_scale > 0.0f) {
    const float ls_delta = logf(fmaxf(1.0f - scale_decay * t_scale, 0.5f));
    for (int d = 0; d < 3; ++d) {
      log_scales[i * 3 + d] = clampf(log_scales[i * 3 + d] + ls_delta, -12.0f, 6.0f);
    }
  }
  if (apply_noise && noise_amp > 0.0f && means) {
    const float s_min = fminf(
        expf(fminf(log_scales[i * 3 + 0], 6.0f)),
        fminf(expf(fminf(log_scales[i * 3 + 1], 6.0f)),
              expf(fminf(log_scales[i * 3 + 2], 6.0f))));
    const float one_m_op = 1.0f - op;
    const float mag = noise_amp * (one_m_op * one_m_op) * s_min;
    if (mag > 1e-7f) {
      // Deterministic hash-based Gaussian-like noise [-1, 1] per axis
      uint32_t h = uint32_t(i) * 747796405u + uint32_t(iter) * 2891336453u + 12345u;
      for (int d = 0; d < 3; ++d) {
        h ^= h >> 16;
        h *= 2246822519u;
        h ^= h >> 13;
        float u1 = float(h & 0xFFFFu) / 65535.0f - 0.5f;
        float u2 = float((h >> 16) & 0xFFFFu) / 65535.0f - 0.5f;
        means[i * 3 + d] += mag * (u1 + u2);
      }
    }
  }
}

__global__ void retire_low_peak_kernel(
    int count, float min_peak_importance,
    const float* __restrict__ sorted_retiree_keys,
    const int* __restrict__ sorted_retiree_indices,
    uint8_t* __restrict__ free_mask,
    int* __restrict__ free_slots,
    int* __restrict__ counters) {  // [0]=free, [3]=active, [4]=retired_low_peak
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= count) return;
  float key = sorted_retiree_keys[k];
  if (key >= min_peak_importance) return;
  int idx = sorted_retiree_indices[k];
  if (free_mask[idx] == 0) {
    free_mask[idx] = 1;
    atomicAdd(&counters[4], 1);
    atomicSub(&counters[3], 1);
    int pos = atomicAdd(&counters[0], 1);
    free_slots[pos] = idx;
  }
}

__global__ void compute_gumbel_scores_kernel(
    int count, int iter, bool use_gumbel, float split_error_thresh,
    const float* __restrict__ split_scores,
    const uint8_t* __restrict__ free_mask,
    float* __restrict__ out_keys) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  const float sc = split_scores[i];
  if (!use_gumbel) {
    out_keys[i] = sc;
    return;
  }
  if (free_mask[i] != 0 || sc < split_error_thresh) {
    out_keys[i] = -FLT_MAX;
    return;
  }
  uint32_t h = uint32_t(i) * 747796405u + uint32_t(iter) * 2891336453u + 12345u;
  h ^= h >> 16;
  h *= 2246822519u;
  h ^= h >> 13;
  h *= 3266489917u;
  h ^= h >> 16;
  const float u = clampf((float(h) + 0.5f) / 4294967296.0f, 1e-6f, 1.0f - 1e-6f);
  const float gumbel = -logf(-logf(u));
  out_keys[i] = 3.0f * logf(fmaxf(sc, 1e-8f)) + gumbel;
}

__global__ void compute_split_flags_kernel(
    int count,
    bool use_cropbox_quota,
    float split_error_thresh,
    const float* __restrict__ raw_split_scores,
    const int* __restrict__ sorted_split_indices,
    const uint8_t* __restrict__ inside_cropbox_flags,
    const uint8_t* __restrict__ free_mask,
    uint8_t* __restrict__ flag_in,
    uint8_t* __restrict__ flag_out) {
  const int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= count) return;
  const int p = sorted_split_indices[k];
  const float sc = raw_split_scores[p];
  const bool ok = (sc >= split_error_thresh) && (free_mask[p] == 0);
  if (!use_cropbox_quota) {
    flag_in[k] = ok ? 1u : 0u;
    if (flag_out) flag_out[k] = 0u;
  } else {
    const bool is_in = (inside_cropbox_flags[p] != 0);
    flag_in[k] = (ok && is_in) ? 1u : 0u;
    if (flag_out) flag_out[k] = (ok && !is_in) ? 1u : 0u;
  }
}

__global__ void assemble_selected_parents_kernel(
    int take_in,
    int k_total,
    const int* __restrict__ cand_in,
    const int* __restrict__ cand_out,
    int* __restrict__ out_parents,
    uint8_t* __restrict__ is_parent_flag) {
  const int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= k_total) return;
  const int p = (k < take_in) ? cand_in[k] : cand_out[k - take_in];
  out_parents[k] = p;
  is_parent_flag[p] = 1u;
}

__global__ void compute_retiree_flags_kernel(
    int count,
    float max_exchange_importance,
    const float* __restrict__ sorted_retiree_keys,
    const int* __restrict__ sorted_retiree_indices,
    const uint8_t* __restrict__ free_mask,
    const uint8_t* __restrict__ is_parent_flag,
    uint8_t* __restrict__ retiree_flag) {
  const int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= count) return;
  const int cand = sorted_retiree_indices[k];
  const bool ok = (sorted_retiree_keys[k] <= max_exchange_importance) &&
                  (free_mask[cand] == 0) &&
                  (is_parent_flag[cand] == 0);
  retiree_flag[k] = ok ? 1u : 0u;
}

__global__ void assign_split_targets_kernel(
    int split_cnt,
    int n_use_free,
    const int* __restrict__ free_slots,
    const int* __restrict__ eligible_retirees,
    int* __restrict__ out_targets,
    int* __restrict__ max_target_out) {
  const int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= split_cnt) return;
  const int tgt = (k < n_use_free) ? free_slots[k] : eligible_retirees[k - n_use_free];
  out_targets[k] = tgt;
  atomicMax(max_target_out, tgt);
}

__global__ void fill_iota_offset_kernel(int* __restrict__ out, int base_val, int count) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) {
    out[i] = base_val + i;
  }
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

__global__ void apply_splits_kernel(
    int split_cnt, int iter, int sb_dim, bool at_cap,
    const int* __restrict__ parents,
    const int* __restrict__ targets,
    float* __restrict__ means,
    float* __restrict__ quats,
    float* __restrict__ log_scales,
    float* __restrict__ logit_opacities,
    float* __restrict__ sh0,
    float* __restrict__ sb_lobes,
    uint8_t* __restrict__ free_mask,
    float* __restrict__ peak_importance,
    int32_t* __restrict__ birth_iter,
    int* __restrict__ reset_slots) {
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= split_cnt) return;

  int p = parents[k];
  int t = targets[k];

  float ls[3] = {log_scales[p * 3 + 0], log_scales[p * 3 + 1], log_scales[p * 3 + 2]};
  int ord[3] = {0, 1, 2};
  if (ls[ord[1]] < ls[ord[0]]) { int tmp = ord[0]; ord[0] = ord[1]; ord[1] = tmp; }
  if (ls[ord[2]] < ls[ord[1]]) { int tmp = ord[1]; ord[1] = ord[2]; ord[2] = tmp; }
  if (ls[ord[1]] < ls[ord[0]]) { int tmp = ord[0]; ord[0] = ord[1]; ord[1] = tmp; }
  const int k_min = ord[0];
  const int k_mid = ord[1];
  const int k_max = ord[2];
  float s_max = expf(fminf(ls[k_max], 10.0f));

  float qw = quats[p * 4 + 0], qx = quats[p * 4 + 1], qy = quats[p * 4 + 2], qz = quats[p * 4 + 3];
  float inv_qn = rsqrtf(qw * qw + qx * qx + qy * qy + qz * qz + 1e-12f);
  float axis[3];
  quat_col(qw * inv_qn, qx * inv_qn, qy * inv_qn, qz * inv_qn, k_max, axis);

  float offset = 0.5f * s_max;
  float px = means[p * 3 + 0];
  float py = means[p * 3 + 1];
  float pz = means[p * 3 + 2];

  // Shift parent and place newborn along principal axis
  means[p * 3 + 0] = px - offset * axis[0];
  means[p * 3 + 1] = py - offset * axis[1];
  means[p * 3 + 2] = pz - offset * axis[2];

  means[t * 3 + 0] = px + offset * axis[0];
  means[t * 3 + 1] = py + offset * axis[1];
  means[t * 3 + 2] = pz + offset * axis[2];

  float new_ls[3];
  const float op_p = 1.0f / (1.0f + expf(-logit_opacities[p]));
  float op_c = op_p;
  if (at_cap) {
    // At cap: keep middle axis unchanged, shrink longest and smallest axes by 0.7x, opacity-conserving
    constexpr float kLog07 = -0.3566749439f;  // logf(0.7f)
    new_ls[k_min] = clampf(ls[k_min] + kLog07, -12.0f, 6.0f);
    new_ls[k_mid] = clampf(ls[k_mid], -12.0f, 6.0f);
    new_ls[k_max] = clampf(ls[k_max] + kLog07, -12.0f, 6.0f);
    op_c = clampf(1.0f - sqrtf(fmaxf(1.0f - op_p, 1e-6f)), 1e-4f, 1.0f - 1e-4f);
  } else {
    // Below cap: bisect principal axis 0.5x, gently tighten minor axes 0.85x, opacity 0.6x
    constexpr float kLog05 = -0.6931471806f;   // logf(0.5f)
    constexpr float kLog085 = -0.1625189295f;  // logf(0.85f)
    new_ls[k_min] = clampf(ls[k_min] + kLog085, -12.0f, 6.0f);
    new_ls[k_mid] = clampf(ls[k_mid] + kLog085, -12.0f, 6.0f);
    new_ls[k_max] = clampf(ls[k_max] + kLog05, -12.0f, 6.0f);
    op_c = clampf(0.6f * op_p, 1e-4f, 1.0f - 1e-4f);
  }
  for (int d = 0; d < 3; ++d) {
    log_scales[p * 3 + d] = new_ls[d];
    log_scales[t * 3 + d] = new_ls[d];
    sh0[t * 3 + d] = sh0[p * 3 + d];
  }
  for (int d = 0; d < 4; ++d) {
    quats[t * 4 + d] = quats[p * 4 + d];
  }
  const float logit_c = logf(op_c / (1.0f - op_c));
  logit_opacities[p] = logit_c;
  logit_opacities[t] = logit_c;

  if (sb_dim > 0 && sb_lobes) {
    for (int d = 0; d < sb_dim; ++d) {
      sb_lobes[size_t(t) * sb_dim + d] = sb_lobes[size_t(p) * sb_dim + d];
    }
  }

  free_mask[t] = 0;
  birth_iter[p] = iter;
  birth_iter[t] = iter;
  peak_importance[t] = peak_importance[p] * 0.5f;

  reset_slots[k * 2 + 0] = p;
  reset_slots[k * 2 + 1] = t;
}

__device__ __forceinline__ int float_to_ordered_int(float f) {
  int i = __float_as_int(f);
  return (i >= 0) ? i : (i ^ 0x7FFFFFFF);
}

__global__ void compute_active_aabb_kernel(
    int count, const float* __restrict__ means, const uint8_t* __restrict__ free_mask,
    int* __restrict__ min_i3, int* __restrict__ max_i3) {
  __shared__ int s_min[3][256];
  __shared__ int s_max[3][256];
  int tid = threadIdx.x;
  int i = blockIdx.x * blockDim.x + threadIdx.x;

  int lmin[3] = {0x7FFFFFFF, 0x7FFFFFFF, 0x7FFFFFFF};
  int lmax[3] = {int(0x80000000), int(0x80000000), int(0x80000000)};

  if (i < count && (!free_mask || free_mask[i] == 0)) {
    for (int d = 0; d < 3; ++d) {
      int enc = float_to_ordered_int(means[i * 3 + d]);
      lmin[d] = enc;
      lmax[d] = enc;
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
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  indices[i] = i;
  if (free_mask && free_mask[i] != 0) {
    keys[i] = UINT64_MAX;
    return;
  }
  atomicAdd(active_count_out, 1);

  float nx = clampf((means[i * 3 + 0] - min_x) * inv_span_x, 0.0f, 1.0f);
  float ny = clampf((means[i * 3 + 1] - min_y) * inv_span_y, 0.0f, 1.0f);
  float nz = clampf((means[i * 3 + 2] - min_z) * inv_span_z, 0.0f, 1.0f);

  constexpr float kScale = float((1u << 21) - 1u);
  uint64_t ix = static_cast<uint64_t>(nx * kScale);
  uint64_t iy = static_cast<uint64_t>(ny * kScale);
  uint64_t iz = static_cast<uint64_t>(nz * kScale);

  keys[i] = (expand_bits_21(ix) << 2) | (expand_bits_21(iy) << 1) | expand_bits_21(iz);
}

template <typename T>
__global__ void gather_scalar_buffer_kernel(
    int active_count,
    const int* __restrict__ new_to_old,
    const T* __restrict__ src,
    T* __restrict__ dst) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < active_count) {
    dst[i] = src[new_to_old[i]];
  }
}

__global__ void gather_f32_strided_kernel(
    int n,
    int total_stride,
    int chunk_off,
    int chunk_w,
    const int* __restrict__ new_to_old,
    const float* __restrict__ src,
    float* __restrict__ dst) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const int old = new_to_old[i];
  const float* s = src + size_t(old) * total_stride + chunk_off;
  float* d = dst + size_t(i) * chunk_w;
  for (int k = 0; k < chunk_w; ++k) {
    d[k] = s[k];
  }
}

__global__ void scatter_f32_strided_kernel(
    int n,
    int total_stride,
    int chunk_off,
    int chunk_w,
    const float* __restrict__ src,
    float* __restrict__ dst) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float* s = src + size_t(i) * chunk_w;
  float* d = dst + size_t(i) * total_stride + chunk_off;
  for (int k = 0; k < chunk_w; ++k) {
    d[k] = s[k];
  }
}

__global__ void build_surfel_gather_map_kernel(
    int split_cnt,
    const int* __restrict__ parents,
    const int* __restrict__ targets,
    int* __restrict__ surfel_gather_map) {
  int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= split_cnt) return;
  surfel_gather_map[targets[k]] = parents[k];
}

__global__ void iota_kernel(int n, int* out) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = i;
}

}  // namespace

float MrnfController::view_scaled_half_life() const noexcept {
  return std::max(800.0f, 0.75f * float(num_views_));
}

int MrnfController::delayed_retirement_iters() const noexcept {
  return std::max(800, int(std::lround(0.75f * float(num_views_))));
}

void MrnfController::init(
    int max_cap,
    int initial_count,
    int num_views,
    const std::vector<float>& camera_centers_xyz,
    cudaStream_t stream) {
  target_cap_ = std::max(max_cap, 1);
  capacity_ = std::max(target_cap_, std::max(initial_count, 1));
  num_views_ = std::max(num_views, 1);
  exchange_windows_ = 0;

  const int raw_cams = int(camera_centers_xyz.size() / 3);
  struct Pt3 { float x, y, z; };
  std::vector<Pt3> dedup;
  dedup.reserve(raw_cams);
  constexpr float kDedupMinDist2 = 0.05f * 0.05f;
  constexpr float kMaxLinkDist2 = 2.0f * 2.0f;

  for (int i = 0; i < raw_cams; ++i) {
    const Pt3 p{
        camera_centers_xyz[size_t(i) * 3 + 0],
        camera_centers_xyz[size_t(i) * 3 + 1],
        camera_centers_xyz[size_t(i) * 3 + 2]};
    if (!dedup.empty()) {
      const float dx = p.x - dedup.back().x;
      const float dy = p.y - dedup.back().y;
      const float dz = p.z - dedup.back().z;
      if (dx * dx + dy * dy + dz * dz < kDedupMinDist2) {
        continue;
      }
    }
    dedup.push_back(p);
  }

  std::vector<float> h_segs;
  if (!dedup.empty()) {
    std::vector<uint8_t> linked(dedup.size(), 0);
    for (size_t k = 0; k + 1 < dedup.size(); ++k) {
      const Pt3& a = dedup[k];
      const Pt3& b = dedup[k + 1];
      const float dx = b.x - a.x, dy = b.y - a.y, dz = b.z - a.z;
      if (dx * dx + dy * dy + dz * dz <= kMaxLinkDist2) {
        h_segs.insert(h_segs.end(), {a.x, a.y, a.z, b.x, b.y, b.z});
        linked[k] = 1;
        linked[k + 1] = 1;
      }
    }
    for (size_t k = 0; k < dedup.size(); ++k) {
      if (linked[k] == 0) {
        const Pt3& a = dedup[k];
        h_segs.insert(h_segs.end(), {a.x, a.y, a.z, a.x, a.y, a.z});
      }
    }
  }

  num_capsules_ = int(h_segs.size() / 6);
  num_capsule_chunks_ = (num_capsules_ + kCapsuleChunk - 1) / kCapsuleChunk;
  if (num_capsules_ > 0) {
    std::vector<float> h_aabbs(size_t(num_capsule_chunks_) * 6);
    for (int ch = 0; ch < num_capsule_chunks_; ++ch) {
      const int c0 = ch * kCapsuleChunk;
      const int c1 = std::min(c0 + kCapsuleChunk, num_capsules_);
      float min_x = FLT_MAX, min_y = FLT_MAX, min_z = FLT_MAX;
      float max_x = -FLT_MAX, max_y = -FLT_MAX, max_z = -FLT_MAX;
      for (int c = c0; c < c1; ++c) {
        for (int ep = 0; ep < 2; ++ep) {
          const int off = c * 6 + ep * 3;
          min_x = std::min(min_x, h_segs[off + 0]);
          min_y = std::min(min_y, h_segs[off + 1]);
          min_z = std::min(min_z, h_segs[off + 2]);
          max_x = std::max(max_x, h_segs[off + 0]);
          max_y = std::max(max_y, h_segs[off + 1]);
          max_z = std::max(max_z, h_segs[off + 2]);
        }
      }
      h_aabbs[size_t(ch) * 6 + 0] = min_x;
      h_aabbs[size_t(ch) * 6 + 1] = min_y;
      h_aabbs[size_t(ch) * 6 + 2] = min_z;
      h_aabbs[size_t(ch) * 6 + 3] = max_x;
      h_aabbs[size_t(ch) * 6 + 4] = max_y;
      h_aabbs[size_t(ch) * 6 + 5] = max_z;
    }
    capsule_segs_.upload(h_segs, stream);
    capsule_chunk_aabbs_.upload(h_aabbs, stream);
  } else {
    capsule_segs_.free();
    capsule_chunk_aabbs_.free();
  }

  peak_importance_.resize(capacity_, stream);
  peak_importance_.zero(stream);
  birth_iter_.resize(capacity_, stream);
  birth_iter_.zero(stream);
  h_int_scratch_.resize(6);
}

MrnfRefineStats MrnfController::refine(
    int iter,
    const MrnfConfig& cfg,
    const OrientedCropBox& cropbox,
    MrnfModelBuffers& model,
    GpuBuffer<int>& out_reset_slots,
    GpuBuffer<int>& out_surfel_gather_map,
    cudaStream_t stream) {
  MrnfRefineStats stats{};
  out_reset_slots.clear();
  out_surfel_gather_map.clear();

  if (model.count <= 0 || iter >= cfg.stop_refine) return stats;

  const int n = model.count;
  const float half_life = view_scaled_half_life();
  const int delay_iters = delayed_retirement_iters();
  const float decay = std::exp2(-float(std::max(cfg.refine_every, 1)) / half_life);

  const bool is_real_scene = (target_cap_ > 64);

  h_int_scratch_.resize(6);
  split_scores_.resize(n, stream);
  gumbel_scores_.resize(n, stream);
  sorted_split_scores_.resize(n, stream);
  split_indices_.resize(n, stream);
  sorted_split_indices_.resize(n, stream);
  inside_flags_.resize(n, stream);
  retiree_keys_.resize(n, stream);
  sorted_retiree_keys_.resize(n, stream);
  retiree_indices_.resize(n, stream);
  sorted_retiree_indices_.resize(n, stream);
  free_slots_.resize(n, stream);
  counters_.resize(5, stream);
  counters_.zero(stream);

  const int blocks = (n + 255) / 256;
  update_prune_and_score_kernel<<<blocks, 256, 0, stream>>>(
      n, iter, delay_iters, decay, cfg, model.scene_scale, cropbox, is_real_scene,
      num_capsules_, num_capsule_chunks_, capsule_segs_.data(), capsule_chunk_aabbs_.data(),
      model.means, model.log_scales, model.logit_opacities, model.free_mask,
      model.splat_error_accum, model.splat_weight_accum,
      model.behind_distrust_accum, model.front_confirm_accum,
      model.blend_peak_accum, model.rendered_count_accum,
      peak_importance_.data(), birth_iter_.data(),
      split_scores_.data(), split_indices_.data(), inside_flags_.data(),
      retiree_keys_.data(), retiree_indices_.data(),
      free_slots_.data(), counters_.data());

  GSPLAT_CUDA_CHECK(cudaMemcpyAsync(
      h_int_scratch_.data(), counters_.data(), 5 * sizeof(int), cudaMemcpyDeviceToHost, stream));
  GSPLAT_CUDA_CHECK(cudaStreamSynchronize(stream));
  int num_free = h_int_scratch_.data()[0];
  stats.pruned_dead_ghosts = h_int_scratch_.data()[1];
  stats.pruned_capsule = h_int_scratch_.data()[2];
  int active_count = h_int_scratch_.data()[3];
  stats.retired_low_peak = 0;

  const bool at_cap = (!is_real_scene) || (active_count >= target_cap_);
  bool retirees_sorted = false;
  auto ensure_retirees_sorted = [&]() {
    if (retirees_sorted) return;
    size_t temp_bytes = 0;
    cub::DeviceRadixSort::SortPairs(
        nullptr, temp_bytes,
        retiree_keys_.data(), sorted_retiree_keys_.data(),
        retiree_indices_.data(), sorted_retiree_indices_.data(), n, 0, 32, stream);
    cub_tmp_.resize(std::max(temp_bytes, size_t(1)), stream);
    cub::DeviceRadixSort::SortPairs(
        cub_tmp_.data(), temp_bytes,
        retiree_keys_.data(), sorted_retiree_keys_.data(),
        retiree_indices_.data(), sorted_retiree_indices_.data(), n, 0, 32, stream);
    retirees_sorted = true;
  };

  // Cap-gated low-peak retirement (matches master: only retire when active >= target_cap)
  if (at_cap) {
    ensure_retirees_sorted();
    retire_low_peak_kernel<<<blocks, 256, 0, stream>>>(
        n, cfg.min_peak_importance,
        sorted_retiree_keys_.data(), sorted_retiree_indices_.data(),
        model.free_mask, free_slots_.data(), counters_.data());
    GSPLAT_CUDA_CHECK(cudaMemcpyAsync(
        h_int_scratch_.data(), counters_.data(), 5 * sizeof(int), cudaMemcpyDeviceToHost, stream));
    GSPLAT_CUDA_CHECK(cudaStreamSynchronize(stream));
    num_free = h_int_scratch_.data()[0];
    active_count = h_int_scratch_.data()[3];
    stats.retired_low_peak = h_int_scratch_.data()[4];
  }

  int new_total_count = n;
  if (iter <= cfg.grow_until_iter) {
    // Sample split candidates proportional to NEED^3 via Gumbel-top-K on real scenes
    compute_gumbel_scores_kernel<<<blocks, 256, 0, stream>>>(
        n, iter, is_real_scene, cfg.split_error_thresh,
        split_scores_.data(), model.free_mask, gumbel_scores_.data());
    size_t temp_split = 0;
    cub::DeviceRadixSort::SortPairsDescending(
        nullptr, temp_split,
        gumbel_scores_.data(), sorted_split_scores_.data(),
        split_indices_.data(), sorted_split_indices_.data(), n, 0, 32, stream);
    cub_tmp_.resize(std::max(temp_split, size_t(1)), stream);
    cub::DeviceRadixSort::SortPairsDescending(
        cub_tmp_.data(), temp_split,
        gumbel_scores_.data(), sorted_split_scores_.data(),
        split_indices_.data(), sorted_split_indices_.data(), n, 0, 32, stream);

    // Below-cap growth throttle & at-cap exchange warmup + cosine taper with 0.5 * freed credit
    int growth_room = std::max(0, target_cap_ - active_count);
    const int freed_this_step =
        stats.pruned_dead_ghosts + stats.pruned_capsule + stats.retired_low_peak;
    int max_exch = std::max(1, target_cap_ / 200);
    if (is_real_scene) {
      const int growth_step_cap = std::max(1, int(std::lround(0.012f * float(target_cap_))));
      growth_room = std::min(growth_room, growth_step_cap);
      if (active_count >= target_cap_) {
        ++exchange_windows_;
        const float progress = std::clamp(
            float(iter) / float(std::max(cfg.grow_until_iter, 1)), 0.0f, 1.0f);
        const float cos_taper = 0.5f * (1.0f + std::cos(3.14159265f * progress));
        const float warm = (exchange_windows_ <= 3) ? (float(exchange_windows_) / 3.0f) : 1.0f;
        const int raw_exch = int(std::lround(
            0.025f * warm * cos_taper * float(active_count) - 0.5f * float(freed_this_step)));
        max_exch = std::max(0, raw_exch);
      } else {
        max_exch = 0;
      }
    }
    int max_newborns = std::min(cfg.max_grow_per_step, growth_room + max_exch);
    max_newborns = std::min(max_newborns, std::max(0, capacity_ - 1));
    int tail_avail = std::max(0, target_cap_ - n);
    if (tail_avail > 0 && num_free < max_newborns) {
      int add_tail = std::min(tail_avail, max_newborns - num_free);
      free_slots_.resize(num_free + add_tail, stream);
      fill_iota_offset_kernel<<<(add_tail + 255) / 256, 256, 0, stream>>>(
          free_slots_.data() + num_free, n, add_tail);
      num_free += add_tail;
      new_total_count = n + add_tail;
    }

    int max_in = cropbox.enabled ? int(std::ceil(float(max_newborns) * cfg.cropbox_growth_inside)) : max_newborns;
    int max_out = std::max(0, max_newborns - max_in);

    parents_.resize(std::max(max_newborns, 1), stream);
    targets_.resize(std::max(max_newborns, 1), stream);
    split_cnt_buf_.resize(3, stream);
    split_cnt_buf_.zero(stream);
    split_flag_in_.resize(n, stream);
    split_flag_out_.resize(n, stream);
    cand_in_.resize(n, stream);
    cand_out_.resize(n, stream);
    is_parent_flag_.resize(n, stream);
    is_parent_flag_.zero(stream);

    compute_split_flags_kernel<<<blocks, 256, 0, stream>>>(
        n, cropbox.enabled, cfg.split_error_thresh,
        split_scores_.data(), sorted_split_indices_.data(),
        inside_flags_.data(), model.free_mask,
        split_flag_in_.data(), split_flag_out_.data());

    size_t sel_temp = 0;
    cub::DeviceSelect::Flagged(
        nullptr, sel_temp, sorted_split_indices_.data(), split_flag_in_.data(),
        cand_in_.data(), split_cnt_buf_.data() + 0, n, stream);
    cub_tmp_.resize(std::max(sel_temp, size_t(1)), stream);
    cub::DeviceSelect::Flagged(
        cub_tmp_.data(), sel_temp, sorted_split_indices_.data(), split_flag_in_.data(),
        cand_in_.data(), split_cnt_buf_.data() + 0, n, stream);

    if (cropbox.enabled) {
      size_t sel_out_temp = 0;
      cub::DeviceSelect::Flagged(
          nullptr, sel_out_temp, sorted_split_indices_.data(), split_flag_out_.data(),
          cand_out_.data(), split_cnt_buf_.data() + 1, n, stream);
      cub_tmp_.resize(std::max(sel_out_temp, size_t(1)), stream);
      cub::DeviceSelect::Flagged(
          cub_tmp_.data(), sel_out_temp, sorted_split_indices_.data(), split_flag_out_.data(),
          cand_out_.data(), split_cnt_buf_.data() + 1, n, stream);
    }

    GSPLAT_CUDA_CHECK(cudaMemcpyAsync(
        h_int_scratch_.data(), split_cnt_buf_.data(), 2 * sizeof(int), cudaMemcpyDeviceToHost, stream));
    GSPLAT_CUDA_CHECK(cudaStreamSynchronize(stream));

    const int n_in = h_int_scratch_.data()[0];
    const int n_out = cropbox.enabled ? h_int_scratch_.data()[1] : 0;
    const int take_in = std::min(n_in, cropbox.enabled ? max_in : max_newborns);
    const int take_out = cropbox.enabled ? std::min(n_out, std::min(max_out, max_newborns - take_in)) : 0;
    const int k_total = std::min(max_newborns, take_in + take_out);

    int n_use_free = 0;
    int n_use_exch = 0;
    int max_target = -1;

    if (k_total > 0) {
      assemble_selected_parents_kernel<<<(k_total + 255) / 256, 256, 0, stream>>>(
          take_in, k_total, cand_in_.data(), cand_out_.data(),
          parents_.data(), is_parent_flag_.data());

      const int free_headroom = growth_room;
      n_use_free = std::min(k_total, std::min(num_free, free_headroom));

      if (k_total > n_use_free && max_exch > 0) {
        ensure_retirees_sorted();
        retiree_flag_.resize(n, stream);
        eligible_retirees_.resize(n, stream);
        compute_retiree_flags_kernel<<<blocks, 256, 0, stream>>>(
            n, cfg.max_exchange_importance,
            sorted_retiree_keys_.data(), sorted_retiree_indices_.data(),
            model.free_mask, is_parent_flag_.data(), retiree_flag_.data());

        size_t ret_temp = 0;
        cub::DeviceSelect::Flagged(
            nullptr, ret_temp, sorted_retiree_indices_.data(), retiree_flag_.data(),
            eligible_retirees_.data(), split_cnt_buf_.data() + 2, n, stream);
        cub_tmp_.resize(std::max(ret_temp, size_t(1)), stream);
        cub::DeviceSelect::Flagged(
            cub_tmp_.data(), ret_temp, sorted_retiree_indices_.data(), retiree_flag_.data(),
            eligible_retirees_.data(), split_cnt_buf_.data() + 2, n, stream);

        GSPLAT_CUDA_CHECK(cudaMemcpyAsync(
            h_int_scratch_.data() + 2, split_cnt_buf_.data() + 2, sizeof(int), cudaMemcpyDeviceToHost, stream));
        GSPLAT_CUDA_CHECK(cudaStreamSynchronize(stream));
        const int n_ret = h_int_scratch_.data()[2];
        n_use_exch = std::min(k_total - n_use_free, std::min(max_exch, n_ret));
      }

      stats.split_created = n_use_free + n_use_exch;
      stats.exchanged_slots = n_use_exch;

      if (stats.split_created > 0) {
        max_target_buf_.resize(1, stream);
        h_int_scratch_.data()[0] = -1;
        GSPLAT_CUDA_CHECK(cudaMemcpyAsync(
            max_target_buf_.data(), h_int_scratch_.data(), sizeof(int), cudaMemcpyHostToDevice, stream));
        assign_split_targets_kernel<<<(stats.split_created + 255) / 256, 256, 0, stream>>>(
            stats.split_created, n_use_free, free_slots_.data(), eligible_retirees_.data(),
            targets_.data(), max_target_buf_.data());
        GSPLAT_CUDA_CHECK(cudaMemcpyAsync(
            h_int_scratch_.data(), max_target_buf_.data(), sizeof(int), cudaMemcpyDeviceToHost, stream));
        GSPLAT_CUDA_CHECK(cudaStreamSynchronize(stream));
        max_target = h_int_scratch_.data()[0];
      }
    }

    if (stats.split_created > 0) {
      out_reset_slots.resize(size_t(stats.split_created) * 2, stream);
      apply_splits_kernel<<<(stats.split_created + 255) / 256, 256, 0, stream>>>(
          stats.split_created, iter, model.num_sb_lobes * 6, at_cap,
          parents_.data(), targets_.data(),
          model.means, model.quats, model.log_scales, model.logit_opacities,
          model.sh0, model.sb_lobes, model.free_mask,
          peak_importance_.data(), birth_iter_.data(),
          out_reset_slots.data());

      const int map_count = std::min(capacity_, std::max(n, max_target + 1));
      new_total_count = map_count;

      // Surfel inheritance map for newborn slots (sized exactly to model.count = new_total_count)
      out_surfel_gather_map.resize(map_count, stream);
      iota_kernel<<<(map_count + 255) / 256, 256, 0, stream>>>(
          map_count, out_surfel_gather_map.data());
      build_surfel_gather_map_kernel<<<(stats.split_created + 255) / 256, 256, 0, stream>>>(
          stats.split_created, parents_.data(), targets_.data(), out_surfel_gather_map.data());

      active_count += (stats.split_created - stats.exchanged_slots);
    } else {
      new_total_count = n;
    }
  }

  model.count = new_total_count;
  stats.active_count = active_count;
  stats.new_count = model.count;

  if (model.count > 0 &&
      (cfg.opacity_decay > 0.0f || cfg.scale_decay > 0.0f ||
       (cfg.means_noise_weight > 0.0f && cfg.current_means_lr > 0.0f))) {
    const bool apply_noise = (iter <= cfg.grow_until_iter) && (cfg.current_means_lr > 0.0f);
    const float t_scale = std::clamp(
        1.0f - float(iter) / float(std::max(cfg.total_iterations, 1)), 0.0f, 1.0f);
    post_refine_decay_and_noise_kernel<<<(model.count + 255) / 256, 256, 0, stream>>>(
        model.count, iter, apply_noise, t_scale,
        cfg.opacity_decay, cfg.scale_decay, cfg.means_noise_weight * cfg.current_means_lr,
        model.free_mask, birth_iter_.data(), model.splat_weight_accum, model.rendered_count_accum,
        model.means, model.log_scales, model.logit_opacities);
  }

  // Reset per-window accumulators
  if (model.splat_error_accum) {
    GSPLAT_CUDA_CHECK(cudaMemsetAsync(model.splat_error_accum, 0, size_t(capacity_) * sizeof(float), stream));
  }
  if (model.splat_weight_accum) {
    GSPLAT_CUDA_CHECK(cudaMemsetAsync(model.splat_weight_accum, 0, size_t(capacity_) * sizeof(float), stream));
  }
  if (model.behind_distrust_accum) {
    GSPLAT_CUDA_CHECK(cudaMemsetAsync(model.behind_distrust_accum, 0, size_t(capacity_) * sizeof(float), stream));
  }
  if (model.front_confirm_accum) {
    GSPLAT_CUDA_CHECK(cudaMemsetAsync(model.front_confirm_accum, 0, size_t(capacity_) * sizeof(float), stream));
  }
  if (model.rendered_count_accum) {
    GSPLAT_CUDA_CHECK(cudaMemsetAsync(model.rendered_count_accum, 0, size_t(capacity_) * sizeof(uint32_t), stream));
  }
  if (model.max_screen_share_accum) {
    GSPLAT_CUDA_CHECK(cudaMemsetAsync(model.max_screen_share_accum, 0, size_t(capacity_) * sizeof(float), stream));
  }
  if (model.blend_peak_accum) {
    GSPLAT_CUDA_CHECK(cudaMemsetAsync(model.blend_peak_accum, 0, size_t(capacity_) * sizeof(float), stream));
  }

  GSPLAT_CUDA_CHECK(cudaGetLastError());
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
  h_int_scratch_.resize(6);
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
    int raw = (v >= 0) ? v : (v ^ 0x7FFFFFFF);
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
  float inv_span[3] = {
      1.0f / std::max(max_p[0] - min_p[0], 1e-4f),
      1.0f / std::max(max_p[1] - min_p[1], 1e-4f),
      1.0f / std::max(max_p[2] - min_p[2], 1e-4f)};

  // 2. Compute 63-bit Morton keys (UINT64_MAX for free slots)
  morton_keys_in_.resize(n, stream);
  morton_keys_out_.resize(n, stream);
  split_indices_.resize(n, stream);
  out_new_to_old.resize(n, stream);
  active_cnt_buf_.resize(1, stream);
  active_cnt_buf_.zero(stream);

  compute_morton63_keys_kernel<<<blocks, 256, 0, stream>>>(
      n, min_p[0], min_p[1], min_p[2], inv_span[0], inv_span[1], inv_span[2],
      model.means, model.free_mask, morton_keys_in_.data(), split_indices_.data(), active_cnt_buf_.data());

  GSPLAT_CUDA_CHECK(cudaMemcpyAsync(
      h_int_scratch_.data(), active_cnt_buf_.data(), sizeof(int), cudaMemcpyDeviceToHost, stream));
  GSPLAT_CUDA_CHECK(cudaStreamSynchronize(stream));
  int active_count = h_int_scratch_.data()[0];

  // 3. CUB SortPairs
  size_t temp_bytes = 0;
  cub::DeviceRadixSort::SortPairs(
      nullptr, temp_bytes, morton_keys_in_.data(), morton_keys_out_.data(),
      split_indices_.data(), out_new_to_old.data(), n, 0, 64, stream);
  cub_tmp_.resize(std::max(temp_bytes, size_t(1)), stream);
  cub::DeviceRadixSort::SortPairs(
      cub_tmp_.data(), temp_bytes, morton_keys_in_.data(), morton_keys_out_.data(),
      split_indices_.data(), out_new_to_old.data(), n, 0, 64, stream);

  // 4. Gather all SOA buffers into sorted order using persistent scratch buffers
  const int sb_dim = model.num_sb_lobes * 6;
  gather_f32_.resize(size_t(n) * 4, stream);
  gather_u8_.resize(n, stream);
  gather_i32_.resize(n, stream);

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

  permute_f32_buf(model.means, 3);
  permute_f32_buf(model.quats, 4);
  permute_f32_buf(model.log_scales, 3);
  permute_f32_buf(model.logit_opacities, 1);
  permute_f32_buf(model.sh0, 3);
  if (sb_dim > 0 && model.sb_lobes) {
    permute_f32_buf(model.sb_lobes, sb_dim);
  }
  permute_f32_buf(peak_importance_.data(), 1);

  if (model.free_mask) {
    gather_scalar_buffer_kernel<<<blocks, 256, 0, stream>>>(
        n, out_new_to_old.data(), model.free_mask, gather_u8_.data());
    GSPLAT_CUDA_CHECK(cudaMemcpyAsync(
        model.free_mask, gather_u8_.data(), size_t(n) * sizeof(uint8_t),
        cudaMemcpyDeviceToDevice, stream));
  }
  gather_scalar_buffer_kernel<<<blocks, 256, 0, stream>>>(
      n, out_new_to_old.data(), birth_iter_.data(), gather_i32_.data());
  GSPLAT_CUDA_CHECK(cudaMemcpyAsync(
      birth_iter_.data(), gather_i32_.data(), size_t(n) * sizeof(int32_t),
      cudaMemcpyDeviceToDevice, stream));

  // Zero tail [active_count .. zero_end) for birth_iter_ & peak_importance_ as well.
  const int zero_end = std::max(capacity_, n);
  if (zero_end > active_count) {
    GSPLAT_CUDA_CHECK(cudaMemsetAsync(
        peak_importance_.data() + active_count, 0, size_t(zero_end - active_count) * sizeof(float), stream));
    GSPLAT_CUDA_CHECK(cudaMemsetAsync(
        birth_iter_.data() + active_count, 0, size_t(zero_end - active_count) * sizeof(int32_t), stream));
  }

  // Permute all non-null accumulators into [0 .. active_count) and zero [active_count .. capacity_).
  auto permute_and_zero_f32_accum = [&](float* buf) {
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
  auto permute_and_zero_u32_accum = [&](uint32_t* buf) {
    if (!buf) return;
    if (active_count > 0) {
      gather_u32_.resize(active_count, stream);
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
  permute_and_zero_f32_accum(model.splat_error_accum);
  permute_and_zero_f32_accum(model.splat_weight_accum);
  permute_and_zero_f32_accum(model.behind_distrust_accum);
  permute_and_zero_f32_accum(model.front_confirm_accum);
  permute_and_zero_u32_accum(model.rendered_count_accum);
  permute_and_zero_f32_accum(model.max_screen_share_accum);
  permute_and_zero_f32_accum(model.blend_peak_accum);

  model.count = active_count;
  out_new_to_old.resize(active_count, stream);
  GSPLAT_CUDA_CHECK(cudaGetLastError());
  return active_count;
}

void MrnfController::download_peak_importance(std::vector<float>& out, int count, cudaStream_t stream) const {
  int n = std::min(count, int(peak_importance_.size()));
  out.resize(n);
  if (n > 0) {
    GSPLAT_CUDA_CHECK(cudaMemcpyAsync(out.data(), peak_importance_.data(), size_t(n) * sizeof(float), cudaMemcpyDeviceToHost, stream));
    GSPLAT_CUDA_CHECK(cudaStreamSynchronize(stream));
  }
}

void MrnfController::download_birth_iters(std::vector<int32_t>& out, int count, cudaStream_t stream) const {
  int n = std::min(count, int(birth_iter_.size()));
  out.resize(n);
  if (n > 0) {
    GSPLAT_CUDA_CHECK(cudaMemcpyAsync(out.data(), birth_iter_.data(), size_t(n) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    GSPLAT_CUDA_CHECK(cudaStreamSynchronize(stream));
  }
}

}  // namespace geosun::splat
