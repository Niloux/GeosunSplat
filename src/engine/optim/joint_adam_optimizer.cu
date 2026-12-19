/* Copyright (c) 2026 Geosun. All rights reserved. */

#include "engine/optim/joint_adam_optimizer.hpp"

#include "base/cuda_check.hpp"

#include <algorithm>
#include <cmath>

namespace geosun::splat {
namespace {

constexpr float kSbSoftplusBeta = 6.9314718f;  // 10 * ln(2)

__device__ __forceinline__ float clampf(float x, float lo, float hi) {
  return fminf(fmaxf(x, lo), hi);
}

__device__ __forceinline__ float sb_softplus_opt(float x, float& out_deriv) {
  const float bx = kSbSoftplusBeta * x;
  if (bx > 20.0f) {
    out_deriv = 1.0f;
    return x;
  }
  if (bx < -20.0f) {
    const float e = expf(bx);
    out_deriv = e;
    return e / kSbSoftplusBeta;
  }
  const float e = expf(bx);
  out_deriv = e / (1.0f + e);
  return log1pf(e) / kSbSoftplusBeta;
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

__device__ __forceinline__ void fp32_adam_update(
    float& param,
    float grad,
    float& m_val,
    float& v_val,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float inv_bc1,
    float inv_bc2) {
  if (!isfinite(grad)) return;
  const float m_new = beta1 * m_val + (1.0f - beta1) * grad;
  const float v_new = beta2 * v_val + (1.0f - beta2) * grad * grad;
  m_val = m_new;
  v_val = v_new;
  const float m_hat = m_new * inv_bc1;
  const float v_hat = fmaxf(v_new * inv_bc2, 0.0f);
  const float step = lr * m_hat / (sqrtf(v_hat) + eps);
  if (isfinite(step)) {
    param -= step;
  }
}

__global__ void fused_sparse_adam_step_kernel(
    int N,
    int work_n,
    int sb_dim,
    bool update_sb,
    float means_lr_sched,
    float scales_lr_sched,
    float late_lr_factor,
    OptimizerConfig cfg,
    float scene_scale,
    float cam_x, float cam_y, float cam_z,
    OrientedCropBox box,
    const int32_t* __restrict__ vis_gids,
    const uint8_t* __restrict__ free_mask,
    const uint8_t* __restrict__ splat_touched,
    const float* __restrict__ max_screen_share_accum,
    const float* __restrict__ frame_screen_share,
    const float* __restrict__ frame_blend_weight,
    uint32_t* __restrict__ splat_steps,
    uint32_t* __restrict__ rendered_count_accum,
    float* __restrict__ means,  const float* __restrict__ v_means,  float* __restrict__ mm, float* __restrict__ vm,
    float* __restrict__ quats,  const float* __restrict__ v_quats,  float* __restrict__ mq, float* __restrict__ vq,
    float* __restrict__ scales, const float* __restrict__ v_scales, float* __restrict__ ms, float* __restrict__ vs,
    float* __restrict__ opac,   const float* __restrict__ v_opac,   float* __restrict__ mo, float* __restrict__ vo,
    float* __restrict__ sh0,    const float* __restrict__ v_sh0,    float* __restrict__ mc, float* __restrict__ vc,
    float* __restrict__ sb,     const float* __restrict__ v_sb,     float* __restrict__ msb, float* __restrict__ vsb) {
  const int t_idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (t_idx >= work_n) return;
  const int i = vis_gids ? vis_gids[t_idx] : t_idx;
  if (i < 0 || i >= N) return;
  if (free_mask && free_mask[i] != 0) return;

  const float* share_src = frame_screen_share ? frame_screen_share : max_screen_share_accum;
  const float share = share_src ? share_src[i] : 0.0f;
  const float excess_share = fmaxf(0.0f, share - cfg.max_screen_share);
  const bool do_hinge = (cfg.max_screen_share > 0.0f && excess_share > 0.0f);

  bool do_adam = false;
  if (splat_touched != nullptr) {
    const bool touched = (splat_touched[i] != 0);
    if (touched && rendered_count_accum != nullptr) {
      rendered_count_accum[i] += 1u;
    }
    do_adam = touched;
  } else {
    if (v_means) {
      do_adam |= (v_means[i * 3 + 0] != 0.0f || v_means[i * 3 + 1] != 0.0f || v_means[i * 3 + 2] != 0.0f);
    }
    if (!do_adam && v_quats) {
      do_adam |= (v_quats[i * 4 + 0] != 0.0f || v_quats[i * 4 + 1] != 0.0f ||
                  v_quats[i * 4 + 2] != 0.0f || v_quats[i * 4 + 3] != 0.0f);
    }
    if (!do_adam && v_scales) {
      do_adam |= (v_scales[i * 3 + 0] != 0.0f || v_scales[i * 3 + 1] != 0.0f || v_scales[i * 3 + 2] != 0.0f);
    }
    if (!do_adam && v_opac) {
      do_adam |= (v_opac[i] != 0.0f);
    }
    if (!do_adam && v_sh0) {
      do_adam |= (v_sh0[i * 3 + 0] != 0.0f || v_sh0[i * 3 + 1] != 0.0f || v_sh0[i * 3 + 2] != 0.0f);
    }
    if (!do_adam && update_sb && v_sb && sb_dim > 0) {
      const float* g_sb = v_sb + size_t(i) * size_t(sb_dim);
      for (int d = 0; d < sb_dim; ++d) {
        if (g_sb[d] != 0.0f) {
          do_adam = true;
          break;
        }
      }
    }
  }

  if (!do_adam) {
    // Untouched/occluded splats exceeding max_screen_share receive ONLY the axis-weighted
    // scale hinge without incrementing splat_steps or coasting stale Adam momentum.
    if (do_hinge && scales) {
      const float hinge_shrink = cfg.screen_share_hinge_lr * excess_share;
      const float ls_max = fmaxf(scales[i * 3 + 0], fmaxf(scales[i * 3 + 1], scales[i * 3 + 2]));
      for (int d = 0; d < 3; ++d) {
        const float ls = scales[i * 3 + d];
        const float axis_w = expf(2.0f * (ls - ls_max));
        scales[i * 3 + d] = clampf(ls - hinge_shrink * axis_w, -12.0f, 6.0f);
      }
    }
    return;
  }

  const uint32_t t = splat_steps[i] + 1u;
  splat_steps[i] = t;

  const float inv_bc1 = 1.0f / fmaxf(1.0f - powf(cfg.beta1, float(t)), 1e-7f);
  const float inv_bc2 = 1.0f / fmaxf(1.0f - powf(cfg.beta2, float(t)), 1e-7f);

  const bool have_means = (means != nullptr);
  const float px = have_means ? means[i * 3 + 0] : 0.0f;
  const float py = have_means ? means[i * 3 + 1] : 0.0f;
  const float pz = have_means ? means[i * 3 + 2] : 0.0f;
  const float lr_mult = (box.enabled && have_means && !point_in_cropbox(px, py, pz, box))
                            ? cfg.cropbox_lr_scale
                            : 1.0f;

  // 1. Means (bounded ray_depth displacement)
  if (have_means && mm && vm) {
    const float lr_m = means_lr_sched * lr_mult;
    float p_new[3] = {px, py, pz};
    for (int d = 0; d < 3; ++d) {
      const float g = v_means ? v_means[i * 3 + d] : 0.0f;
      fp32_adam_update(p_new[d], g, mm[i * 3 + d], vm[i * 3 + d],
                       lr_m, cfg.beta1, cfg.beta2, cfg.eps, inv_bc1, inv_bc2);
    }
    float dx = p_new[0] - px;
    float dy = p_new[1] - py;
    float dz = p_new[2] - pz;
    const float rx = px - cam_x, ry = py - cam_y, rz = pz - cam_z;
    const float ray_d = sqrtf(rx * rx + ry * ry + rz * rz);
    const float max_disp = cfg.max_ray_step_frac * fmaxf(ray_d, 0.25f * fmaxf(scene_scale, 1e-3f));
    const float disp_norm = sqrtf(dx * dx + dy * dy + dz * dz);
    if (disp_norm > max_disp && disp_norm > 1e-12f) {
      const float s = max_disp / disp_norm;
      dx *= s;
      dy *= s;
      dz *= s;
    }
    means[i * 3 + 0] = px + dx;
    means[i * 3 + 1] = py + dy;
    means[i * 3 + 2] = pz + dz;
  }

  // 2. Quaternions (+ unit renormalization)
  if (quats && mq && vq) {
    const float lr_q = cfg.quats_lr * lr_mult;
    float qv[4] = {quats[i * 4 + 0], quats[i * 4 + 1], quats[i * 4 + 2], quats[i * 4 + 3]};
    for (int d = 0; d < 4; ++d) {
      const float g = v_quats ? v_quats[i * 4 + d] : 0.0f;
      fp32_adam_update(qv[d], g, mq[i * 4 + d], vq[i * 4 + d],
                       lr_q, cfg.beta1, cfg.beta2, cfg.eps, inv_bc1, inv_bc2);
    }
    const float inv_n = rsqrtf(qv[0] * qv[0] + qv[1] * qv[1] + qv[2] * qv[2] + qv[3] * qv[3] + 1e-12f);
    quats[i * 4 + 0] = qv[0] * inv_n;
    quats[i * 4 + 1] = qv[1] * inv_n;
    quats[i * 4 + 2] = qv[2] * inv_n;
    quats[i * 4 + 3] = qv[3] * inv_n;
  }

  // 3. Log scales (+ axis-weighted screen share hinge shrink so thickness axis isn't crushed)
  if (scales && ms && vs) {
    const float lr_s = scales_lr_sched * lr_mult;
    const float hinge_shrink = cfg.screen_share_hinge_lr * excess_share;
    const float ls_max = fmaxf(scales[i * 3 + 0], fmaxf(scales[i * 3 + 1], scales[i * 3 + 2]));
    for (int d = 0; d < 3; ++d) {
      float ls = scales[i * 3 + d];
      const float g = v_scales ? v_scales[i * 3 + d] : 0.0f;
      fp32_adam_update(ls, g, ms[i * 3 + d], vs[i * 3 + d],
                       lr_s, cfg.beta1, cfg.beta2, cfg.eps, inv_bc1, inv_bc2);
      const float axis_w = (hinge_shrink > 0.0f) ? expf(2.0f * (scales[i * 3 + d] - ls_max)) : 0.0f;
      scales[i * 3 + d] = clampf(ls - hinge_shrink * axis_w, -12.0f, 6.0f);
    }
  }

  // 4. Logit opacities
  if (opac && mo && vo) {
    float op = opac[i];
    const float g = v_opac ? v_opac[i] : 0.0f;
    fp32_adam_update(op, g, mo[i], vo[i],
                     cfg.opacity_lr * late_lr_factor * lr_mult, cfg.beta1, cfg.beta2, cfg.eps, inv_bc1, inv_bc2);
    opac[i] = clampf(op, -10.0f, 10.0f);
  }

  // 5. SH0 diffuse color (lower bound >= -1.75 prevents negative RGB color-shift collapse;
  //    upper bound matches max dc_max_rgb = 8.0 in SH0 coordinates so dark-frame HDR albedo isn't clipped)
  if (sh0 && mc && vc) {
    constexpr float kSh0C0 = 0.28209479177387814f;
    constexpr float kMaxSh0 = (8.0f - 0.5f) / kSh0C0;
    const float lr_sh = cfg.sh0_lr * late_lr_factor * lr_mult;
    for (int d = 0; d < 3; ++d) {
      float val = sh0[i * 3 + d];
      const float g = v_sh0 ? v_sh0[i * 3 + d] : 0.0f;
      fp32_adam_update(val, g, mc[i * 3 + d], vc[i * 3 + d],
                       lr_sh, cfg.beta1, cfg.beta2, cfg.eps, inv_bc1, inv_bc2);
      sh0[i * 3 + d] = clampf(val, -1.75f, kMaxSh0);
    }
  }

  // 6. Spherical Beta lobes with layered LR (rgb: 1x, theta/phi: 5x, beta: 2x)
  //    + fused post-step color/chroma decay directly in registers (avoids separate vis_gids pass).
  if (update_sb && sb_dim > 0 && sb && msb && vsb) {
    const float min_b = fmaxf(-4.0f, cfg.sb_min_beta);
    const bool apply_sb_decay =
        (cfg.sb_color_decay > 0.0f || cfg.sb_chroma_decay > 0.0f) &&
        (frame_blend_weight == nullptr || frame_blend_weight[i] > 0.0f);
    const size_t base = size_t(i) * size_t(sb_dim);
    const int n_lobes = sb_dim / 6;
    const float lr_rgb = cfg.sb_lr * late_lr_factor * lr_mult;
    const float lr_dir = lr_rgb * cfg.sb_dir_lr_mult;
    const float lr_beta = lr_rgb * cfg.sb_beta_lr_mult;
    for (int l = 0; l < n_lobes; ++l) {
      const size_t off = base + size_t(l) * 6u;
      float rgb[3];
#pragma unroll
      for (int c = 0; c < 3; ++c) {
        float val = sb[off + c];
        const float g = v_sb ? v_sb[off + c] : 0.0f;
        fp32_adam_update(val, g, msb[off + c], vsb[off + c],
                         lr_rgb, cfg.beta1, cfg.beta2, cfg.eps, inv_bc1, inv_bc2);
        rgb[c] = clampf(val, -0.75f, 1.25f);
      }
#pragma unroll
      for (int d = 3; d < 5; ++d) {
        float val = sb[off + d];
        const float g = v_sb ? v_sb[off + d] : 0.0f;
        fp32_adam_update(val, g, msb[off + d], vsb[off + d],
                         lr_dir, cfg.beta1, cfg.beta2, cfg.eps, inv_bc1, inv_bc2);
        sb[off + d] = val;
      }
      float beta = sb[off + 5];
      {
        const float g = v_sb ? v_sb[off + 5] : 0.0f;
        fp32_adam_update(beta, g, msb[off + 5], vsb[off + 5],
                         lr_beta, cfg.beta1, cfg.beta2, cfg.eps, inv_bc1, inv_bc2);
        beta = clampf(beta, min_b, 4.0f);
      }
      if (apply_sb_decay) {
        float da[3], amp[3];
#pragma unroll
        for (int c = 0; c < 3; ++c) {
          amp[c] = sb_softplus_opt(rgb[c], da[c]);
        }
        float dev[3] = {0.0f, 0.0f, 0.0f};
        if (cfg.sb_chroma_decay > 0.0f) {
          dev[0] = (2.0f * amp[0] - amp[1] - amp[2]) * (1.0f / 3.0f);
          dev[1] = (2.0f * amp[1] - amp[0] - amp[2]) * (1.0f / 3.0f);
          dev[2] = (2.0f * amp[2] - amp[0] - amp[1]) * (1.0f / 3.0f);
        }
        const float eff_color_decay =
            cfg.sb_color_decay * fmaxf(expf(-0.5f * fmaxf(beta, 0.0f)), 0.25f);
#pragma unroll
        for (int c = 0; c < 3; ++c) {
          rgb[c] = clampf(rgb[c] - (eff_color_decay + cfg.sb_chroma_decay * dev[c]) * da[c],
                          -0.75f, 1.25f);
        }
      }
      sb[off + 0] = rgb[0];
      sb[off + 1] = rgb[1];
      sb[off + 2] = rgb[2];
      sb[off + 5] = beta;
    }
  }
}

__global__ void reset_slots_kernel(
    int num_slots, int sb_dim,
    const int* __restrict__ slot_indices,
    uint32_t* __restrict__ splat_steps,
    float* __restrict__ mm, float* __restrict__ vm,
    float* __restrict__ mq, float* __restrict__ vq,
    float* __restrict__ ms, float* __restrict__ vs,
    float* __restrict__ mo, float* __restrict__ vo,
    float* __restrict__ mc, float* __restrict__ vc,
    float* __restrict__ msb, float* __restrict__ vsb) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= num_slots) return;
  const int s = slot_indices[idx];
  if (s < 0) return;

  splat_steps[s] = 0u;
  for (int d = 0; d < 3; ++d) {
    mm[s * 3 + d] = 0.0f; vm[s * 3 + d] = 0.0f;
    ms[s * 3 + d] = 0.0f; vs[s * 3 + d] = 0.0f;
    mc[s * 3 + d] = 0.0f; vc[s * 3 + d] = 0.0f;
  }
  for (int d = 0; d < 4; ++d) {
    mq[s * 4 + d] = 0.0f; vq[s * 4 + d] = 0.0f;
  }
  mo[s] = 0.0f;
  vo[s] = 0.0f;
  if (sb_dim > 0 && msb && vsb) {
    const size_t base = size_t(s) * size_t(sb_dim);
    for (int d = 0; d < sb_dim; ++d) {
      msb[base + d] = 0.0f;
      vsb[base + d] = 0.0f;
    }
  }
}

__global__ void permute_steps_kernel(
    int new_count,
    const int* __restrict__ new_to_old,
    const uint32_t* __restrict__ old_steps,
    uint32_t* __restrict__ new_steps) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= new_count) return;
  const int old_i = new_to_old[i];
  new_steps[i] = (old_i >= 0) ? old_steps[old_i] : 0u;
}

__global__ void permute_fp32_pair_kernel(
    int new_count, int dim,
    const int* __restrict__ new_to_old,
    const float* __restrict__ old_m,
    const float* __restrict__ old_v,
    float* __restrict__ new_m,
    float* __restrict__ new_v) {
  const size_t elem = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const size_t total = size_t(new_count) * size_t(dim);
  if (elem >= total) return;
  const int ni = int(elem / size_t(dim));
  const int d = int(elem % size_t(dim));
  const int oi = new_to_old[ni];
  if (oi >= 0) {
    const size_t src = size_t(oi) * size_t(dim) + size_t(d);
    new_m[elem] = old_m[src];
    new_v[elem] = old_v[src];
  } else {
    new_m[elem] = 0.0f;
    new_v[elem] = 0.0f;
  }
}

}  // namespace

void JointAdamOptimizer::MomentPair::resize_and_zero_tail(
    int old_cap, int new_cap, int d, cudaStream_t stream) {
  dim = d;
  if (new_cap <= 0 || d <= 0) return;
  m.resize(size_t(new_cap) * size_t(d), stream);
  v.resize(size_t(new_cap) * size_t(d), stream);
  if (new_cap > old_cap) {
    const size_t off = size_t(old_cap) * size_t(d);
    const size_t bytes = size_t(new_cap - old_cap) * size_t(d) * sizeof(float);
    GSPLAT_CUDA_CHECK(cudaMemsetAsync(m.data() + off, 0, bytes, stream));
    GSPLAT_CUDA_CHECK(cudaMemsetAsync(v.data() + off, 0, bytes, stream));
  }
}

void JointAdamOptimizer::MomentPair::zero(cudaStream_t stream) {
  m.zero(stream);
  v.zero(stream);
}

void JointAdamOptimizer::MomentPair::zero_tail(int start_slot, int cap, cudaStream_t stream) {
  if (dim <= 0 || start_slot >= cap) return;
  const size_t off = size_t(start_slot) * size_t(dim);
  const size_t bytes = size_t(cap - start_slot) * size_t(dim) * sizeof(float);
  GSPLAT_CUDA_CHECK(cudaMemsetAsync(m.data() + off, 0, bytes, stream));
  GSPLAT_CUDA_CHECK(cudaMemsetAsync(v.data() + off, 0, bytes, stream));
}

void JointAdamOptimizer::init(int capacity, int num_sb_lobes, cudaStream_t stream) {
  capacity_ = 0;
  num_sb_lobes_ = std::max(num_sb_lobes, 0);
  ensure_capacity(std::max(capacity, 1), stream);
  splat_steps_.zero(stream);
  m_means_.zero(stream);
  m_quats_.zero(stream);
  m_scales_.zero(stream);
  m_opac_.zero(stream);
  m_sh0_.zero(stream);
  if (num_sb_lobes_ > 0) m_sb_.zero(stream);
}

void JointAdamOptimizer::ensure_capacity(int capacity, cudaStream_t stream) {
  if (capacity <= capacity_) return;
  const int old_cap = capacity_;

  splat_steps_.resize(capacity, stream);
  if (capacity > old_cap) {
    GSPLAT_CUDA_CHECK(cudaMemsetAsync(
        splat_steps_.data() + old_cap, 0, size_t(capacity - old_cap) * sizeof(uint32_t), stream));
  }

  m_means_.resize_and_zero_tail(old_cap, capacity, 3, stream);
  m_quats_.resize_and_zero_tail(old_cap, capacity, 4, stream);
  m_scales_.resize_and_zero_tail(old_cap, capacity, 3, stream);
  m_opac_.resize_and_zero_tail(old_cap, capacity, 1, stream);
  m_sh0_.resize_and_zero_tail(old_cap, capacity, 3, stream);
  if (num_sb_lobes_ > 0) {
    m_sb_.resize_and_zero_tail(old_cap, capacity, num_sb_lobes_ * 6, stream);
  }
  capacity_ = capacity;
}

void JointAdamOptimizer::step(
    const OptimizerConfig& cfg, const OptimizerStepInput& in, cudaStream_t stream) {
  if (in.count <= 0) return;
  const int work_n = in.vis_gids ? in.vis_count : in.count;
  if (work_n <= 0) return;
  ensure_capacity(in.count, stream);

  const int sb_dim = in.num_sb_lobes * 6;
  const bool update_sb = (in.iter >= cfg.sb_start_iter) && (sb_dim > 0) && (in.sb_lobes != nullptr);
  const int blocks = (work_n + kBlockSize - 1) / kBlockSize;

  const float progress = std::clamp(float(in.iter) / float(std::max(in.max_iters, 1)), 0.0f, 1.0f);
  const float lr_scale = (in.means_lr_scale > 0.0f) ? in.means_lr_scale : in.scene_scale;
  const float means_lr_sched = cfg.means_lr * std::pow(std::max(cfg.Means_lr_final_mult, 1e-4f), progress) *
                               std::max(lr_scale, 1e-3f);
  const float scales_lr_sched = cfg.scales_lr * std::pow(0.60385f, progress);
  float late_lr_factor = 1.0f;
  if (in.iter >= cfg.grow_until_iter && in.max_iters > cfg.grow_until_iter &&
      cfg.late_lr_anneal > 0.0f && cfg.late_lr_anneal < 1.0f) {
    const float lp = std::clamp(
        float(in.iter - cfg.grow_until_iter) / float(in.max_iters - cfg.grow_until_iter), 0.0f, 1.0f);
    late_lr_factor = std::pow(cfg.late_lr_anneal, lp);
  }

  fused_sparse_adam_step_kernel<<<blocks, kBlockSize, 0, stream>>>(
      in.count, work_n, sb_dim, update_sb, means_lr_sched, scales_lr_sched, late_lr_factor,
      cfg, in.scene_scale,
      in.cam_pos[0], in.cam_pos[1], in.cam_pos[2], in.cropbox,
      in.vis_gids, in.free_mask, in.splat_touched, in.max_screen_share_accum, in.frame_screen_share,
      in.frame_blend_weight,
      splat_steps_.data(), in.rendered_count_accum,
      in.means, in.v_means, m_means_.m.data(), m_means_.v.data(),
      in.quats, in.v_quats, m_quats_.m.data(), m_quats_.v.data(),
      in.log_scales, in.v_log_scales, m_scales_.m.data(), m_scales_.v.data(),
      in.logit_opacities, in.v_logit_opacities, m_opac_.m.data(), m_opac_.v.data(),
      in.sh0, in.v_sh0, m_sh0_.m.data(), m_sh0_.v.data(),
      in.sb_lobes, in.v_sb_lobes, m_sb_.m.data(), m_sb_.v.data());
  GSPLAT_CUDA_CHECK(cudaGetLastError());
}

void JointAdamOptimizer::reset_slots(const int* slot_indices, int num_slots, cudaStream_t stream) {
  if (num_slots <= 0 || !slot_indices) return;
  reset_slots_kernel<<<(num_slots + 255) / 256, 256, 0, stream>>>(
      num_slots, num_sb_lobes_ * 6, slot_indices, splat_steps_.data(),
      m_means_.m.data(), m_means_.v.data(),
      m_quats_.m.data(), m_quats_.v.data(),
      m_scales_.m.data(), m_scales_.v.data(),
      m_opac_.m.data(), m_opac_.v.data(),
      m_sh0_.m.data(), m_sh0_.v.data(),
      m_sb_.m.data(), m_sb_.v.data());
  GSPLAT_CUDA_CHECK(cudaGetLastError());
}

void JointAdamOptimizer::permute_state(
    const int* new_to_old, int new_count, cudaStream_t stream, raster::ScratchAllocator scratch) {
  if (new_count < 0) return;
  if (new_count == 0) {
    splat_steps_.zero(stream);
    m_means_.zero(stream);
    m_quats_.zero(stream);
    m_scales_.zero(stream);
    m_opac_.zero(stream);
    m_sh0_.zero(stream);
    m_sb_.zero(stream);
    return;
  }
  if (!new_to_old) return;
  ensure_capacity(new_count, stream);

  const int max_dim = std::max({3, 4, (num_sb_lobes_ > 0) ? (num_sb_lobes_ * 6) : 0});
  const size_t max_elems = size_t(new_count) * size_t(max_dim);

  // Use caller's PhaseArena scratch when available (zero permanent VRAM & zero sync);
  // otherwise allocate transient buffers and sync before releasing them.
  uint32_t* tmp_steps_ptr = nullptr;
  float* tmp_m_ptr = nullptr;
  float* tmp_v_ptr = nullptr;
  GpuBuffer<uint32_t> owned_steps;
  GpuBuffer<float> owned_m;
  GpuBuffer<float> owned_v;
  bool needs_sync_release = false;

  if (scratch.allocate != nullptr) {
    tmp_steps_ptr = static_cast<uint32_t*>(
        scratch.allocate(scratch.ctx, size_t(new_count) * sizeof(uint32_t), 256));
    if (tmp_steps_ptr != nullptr) {
      tmp_m_ptr = static_cast<float*>(
          scratch.allocate(scratch.ctx, max_elems * sizeof(float), 256));
    }
    if (tmp_m_ptr != nullptr) {
      tmp_v_ptr = static_cast<float*>(
          scratch.allocate(scratch.ctx, max_elems * sizeof(float), 256));
    }
  }
  if (!tmp_steps_ptr) {
    owned_steps.resize(size_t(new_count), stream);
    tmp_steps_ptr = owned_steps.data();
    needs_sync_release = true;
  }
  if (!tmp_m_ptr) {
    owned_m.resize(max_elems, stream);
    tmp_m_ptr = owned_m.data();
    needs_sync_release = true;
  }
  if (!tmp_v_ptr) {
    owned_v.resize(max_elems, stream);
    tmp_v_ptr = owned_v.data();
    needs_sync_release = true;
  }

  permute_steps_kernel<<<(new_count + 255) / 256, 256, 0, stream>>>(
      new_count, new_to_old, splat_steps_.data(), tmp_steps_ptr);
  GSPLAT_CUDA_CHECK(cudaMemcpyAsync(
      splat_steps_.data(), tmp_steps_ptr, size_t(new_count) * sizeof(uint32_t),
      cudaMemcpyDeviceToDevice, stream));
  if (capacity_ > new_count) {
    GSPLAT_CUDA_CHECK(cudaMemsetAsync(
        splat_steps_.data() + new_count, 0, size_t(capacity_ - new_count) * sizeof(uint32_t), stream));
  }

  auto permute_pair = [&](MomentPair& mp) {
    if (mp.dim <= 0) return;
    const size_t active_elems = size_t(new_count) * size_t(mp.dim);
    const int grid = int((active_elems + 255) / 256);
    permute_fp32_pair_kernel<<<grid, 256, 0, stream>>>(
        new_count, mp.dim, new_to_old,
        mp.m.data(), mp.v.data(), tmp_m_ptr, tmp_v_ptr);
    GSPLAT_CUDA_CHECK(cudaMemcpyAsync(
        mp.m.data(), tmp_m_ptr, active_elems * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    GSPLAT_CUDA_CHECK(cudaMemcpyAsync(
        mp.v.data(), tmp_v_ptr, active_elems * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    mp.zero_tail(new_count, capacity_, stream);
  };

  permute_pair(m_means_);
  permute_pair(m_quats_);
  permute_pair(m_scales_);
  permute_pair(m_opac_);
  permute_pair(m_sh0_);
  permute_pair(m_sb_);
  GSPLAT_CUDA_CHECK(cudaGetLastError());
  if (needs_sync_release) {
    GSPLAT_CUDA_CHECK(cudaStreamSynchronize(stream));
  }
}

void JointAdamOptimizer::download_steps(std::vector<uint32_t>& out, int count, cudaStream_t stream) const {
  const int n = std::min(count, int(splat_steps_.size()));
  out.resize(n);
  if (n > 0) {
    GSPLAT_CUDA_CHECK(cudaMemcpyAsync(
        out.data(), splat_steps_.data(), size_t(n) * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream));
    GSPLAT_CUDA_CHECK(cudaStreamSynchronize(stream));
  }
}

void JointAdamOptimizer::export_state(
    int count, OptimizerStateSnapshot& out, cudaStream_t stream) const {
  const int n = std::clamp(count, 0, capacity_);
  out.num_sb_lobes = num_sb_lobes_;
  out.splat_steps.resize(size_t(n));
  if (n > 0) {
    GSPLAT_CUDA_CHECK(cudaMemcpyAsync(
        out.splat_steps.data(), splat_steps_.data(), size_t(n) * sizeof(uint32_t),
        cudaMemcpyDeviceToHost, stream));
  }
  auto copy_pair = [&](const MomentPair& mp, int dim, std::vector<float>& hm, std::vector<float>& hv) {
    const size_t elems = size_t(n) * size_t(dim);
    hm.resize(elems);
    hv.resize(elems);
    if (elems > 0) {
      GSPLAT_CUDA_CHECK(cudaMemcpyAsync(
          hm.data(), mp.m.data(), elems * sizeof(float), cudaMemcpyDeviceToHost, stream));
      GSPLAT_CUDA_CHECK(cudaMemcpyAsync(
          hv.data(), mp.v.data(), elems * sizeof(float), cudaMemcpyDeviceToHost, stream));
    }
  };
  copy_pair(m_means_, 3, out.m_means, out.v_means);
  copy_pair(m_quats_, 4, out.m_quats, out.v_quats);
  copy_pair(m_scales_, 3, out.m_scales, out.v_scales);
  copy_pair(m_opac_, 1, out.m_opac, out.v_opac);
  copy_pair(m_sh0_, 3, out.m_sh0, out.v_sh0);
  copy_pair(m_sb_, num_sb_lobes_ * 6, out.m_sb, out.v_sb);
  GSPLAT_CUDA_CHECK(cudaStreamSynchronize(stream));
}

bool JointAdamOptimizer::import_state(const OptimizerStateSnapshot& in, cudaStream_t stream) {
  if (in.num_sb_lobes != num_sb_lobes_) return false;
  const size_t n = in.splat_steps.size();
  const size_t sb_dim = size_t(std::max(0, num_sb_lobes_)) * 6u;
  if (in.m_means.size() != n * 3u || in.v_means.size() != n * 3u ||
      in.m_quats.size() != n * 4u || in.v_quats.size() != n * 4u ||
      in.m_scales.size() != n * 3u || in.v_scales.size() != n * 3u ||
      in.m_opac.size() != n || in.v_opac.size() != n ||
      in.m_sh0.size() != n * 3u || in.v_sh0.size() != n * 3u ||
      in.m_sb.size() != n * sb_dim || in.v_sb.size() != n * sb_dim) {
    return false;
  }
  ensure_capacity(std::max(int(n), 1), stream);
  splat_steps_.zero(stream);
  m_means_.zero(stream);
  m_quats_.zero(stream);
  m_scales_.zero(stream);
  m_opac_.zero(stream);
  m_sh0_.zero(stream);
  if (num_sb_lobes_ > 0) m_sb_.zero(stream);

  if (n > 0) {
    GSPLAT_CUDA_CHECK(cudaMemcpyAsync(
        splat_steps_.data(), in.splat_steps.data(), n * sizeof(uint32_t),
        cudaMemcpyHostToDevice, stream));
    auto upload_pair = [&](MomentPair& mp, const std::vector<float>& hm, const std::vector<float>& hv) {
      if (!hm.empty()) {
        GSPLAT_CUDA_CHECK(cudaMemcpyAsync(
            mp.m.data(), hm.data(), hm.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
        GSPLAT_CUDA_CHECK(cudaMemcpyAsync(
            mp.v.data(), hv.data(), hv.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
      }
    };
    upload_pair(m_means_, in.m_means, in.v_means);
    upload_pair(m_quats_, in.m_quats, in.v_quats);
    upload_pair(m_scales_, in.m_scales, in.v_scales);
    upload_pair(m_opac_, in.m_opac, in.v_opac);
    upload_pair(m_sh0_, in.m_sh0, in.v_sh0);
    if (num_sb_lobes_ > 0) {
      upload_pair(m_sb_, in.m_sb, in.v_sb);
    }
  }
  GSPLAT_CUDA_CHECK(cudaStreamSynchronize(stream));
  return true;
}

}  // namespace geosun::splat
