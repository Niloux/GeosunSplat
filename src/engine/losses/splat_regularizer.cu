/* Copyright (c) 2026 Geosun. All rights reserved. */

#include "engine/losses/splat_regularizer.hpp"

#include "base/cuda_check.hpp"

#include <algorithm>
#include <cmath>

namespace geosun::splat {
namespace {

constexpr float kSbBeta = 6.931471805599453f;  // 10 * ln(2)
constexpr float kSh0C0 = 0.28209479177387814f;
constexpr float kSbMinRawRgb = -12.0f;
constexpr float kSbMaxRawRgb = 12.0f;
constexpr float kSbMinBeta = -4.0f;
constexpr float kSbMaxBeta = 6.0f;

__host__ __device__ __forceinline__ float clampf(float x, float lo, float hi) {
  return fminf(fmaxf(x, lo), hi);
}

// Smoothstep(0.65, 0.35, op): 0.0 for op >= 0.65 (converged Solid), 1.0 for op <= 0.35 (wispy floater).
__device__ __forceinline__ float solid_low_opacity_weight(float op) {
  const float t = clampf((0.65f - op) / (0.65f - 0.35f), 0.0f, 1.0f);
  return t * t * (3.0f - 2.0f * t);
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

__global__ void splat_regularizers_kernel(
    int N,
    int work_n,
    int image_pixels,
    int iter,
    float scale_decay,
    SplatRegularizerConfig cfg,
    float cam_x, float cam_y, float cam_z,
    float sky_up_x, float sky_up_y, float sky_up_z,
    OrientedCropBox box,
    const int32_t* __restrict__ vis_gids,
    const float* __restrict__ means,
    const float* __restrict__ log_scales,
    const float* __restrict__ logit_opacities,
    const float* __restrict__ sh0,
    const float* __restrict__ sb_lobes,
    const uint8_t* __restrict__ free_mask,
    const float* __restrict__ max_screen_share_accum,
    const float* __restrict__ frame_screen_share,
    const float* __restrict__ splat_weight_accum,
    const float* __restrict__ frame_blend_weight,
    const uint8_t* __restrict__ splat_touched,
    const float* __restrict__ trans_frac_ema,
    const float* __restrict__ frame_transition_weight,
    const float* __restrict__ frame_fg_weight,
    const float* __restrict__ sky_sh_coeffs_dev,
    float* __restrict__ v_means,
    float* __restrict__ v_log_scales,
    float* __restrict__ v_logit_opacities,
    float* __restrict__ v_sh0,
    float* __restrict__ v_sb_lobes,
    float* __restrict__ scalar_accum) {
  __shared__ float s_reg[2][256];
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

      // Foreground-presence gate prevents pure-Sky floaters (trans_frac_ema == 0, frame_fg_weight == 0)
      // from ever receiving g_solid > 0 exemption or bipolar polarization toward o = 1.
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
      const float g_solid = fg_present ? clampf(1.0f - 2.0f * trans_frac, 0.0f, 1.0f) : 0.0f;

      if (is_touched) {
        // 1. Solid-relieved opacity sparsity regularization (0.08 floor prevents buried zombies freezing)
        if (cfg.opacity_reg > 0.0f && v_logit_opacities) {
          const float solid_floor = 0.08f + 0.92f * solid_low_opacity_weight(op);
          const float solid_op_mult = (1.0f - g_solid) + g_solid * solid_floor;
          const float w_op = cfg.opacity_reg * solid_op_mult * inv_n;
          if (w_op > 0.0f) {
            const float op_deriv = (lop > 0.0f) ? 0.25f : dop_dlop;
            l_geom += w_op * fmaxf(op, 0.5f + 0.25f * lop);
            v_logit_opacities[i] += w_op * op_deriv;
          }
        }

        // 2. One-sided area-boosted fog suppression (LFS vis_opacity_entropy_grad):
        //    Active ONLY on Solid foreground splats with op < 0.30; strictly 0 for op >= 0.30
        //    so displaced clumps are never welded upward, and 0 on Transition / pure-Sky splats.
        if (cfg.vis_opacity_entropy_weight > 0.0f && v_logit_opacities &&
            fg_present && g_solid > 0.0f && frame_fg_weight != nullptr &&
            iter >= cfg.vis_opacity_entropy_start_iter) {
          constexpr float kOpaquePivot = 0.30f;
          if (op < kOpaquePivot) {
            const float ent_ramp =
                (cfg.vis_opacity_entropy_ramp_iters > 0)
                    ? clampf(float(iter - cfg.vis_opacity_entropy_start_iter) /
                                 float(cfg.vis_opacity_entropy_ramp_iters),
                             0.0f, 1.0f)
                    : 1.0f;
            const float vis_w = fmaxf(frame_fg_weight[i], 0.0f) * w_pix;
            if (ent_ramp > 0.0f && vis_w > 0.0f) {
              const float vis_area = fminf(vis_w / fmaxf(op, 1.0f / 255.0f), 1.0f);
              const float u = (kOpaquePivot - op) / kOpaquePivot;
              const float area_boost = 1.0f + 1500.0f * vis_area * u;
              const float w_ent = cfg.vis_opacity_entropy_weight * ent_ramp * g_solid;
              l_geom += (1.0f / 3.0f) * w_ent * vis_area * vis_w * kOpaquePivot * (u * u * u);
              v_logit_opacities[i] += w_ent * vis_area * area_boost * vis_w * (u * u) * (1.0f - op);
            }
          }
        }

        // 3. Sky nullspace regularization: push translucent sky-colored above-horizon outside-cropbox
        //    (or uncropped pure-sky) splats transparent while shielding Solid/Transition foreground.
        const bool need_sky_nullspace =
            cfg.sky_nullspace_reg > 0.0f && sky_sh_coeffs_dev != nullptr &&
            sh0 != nullptr && v_logit_opacities != nullptr && w_frame_src != nullptr &&
            image_pixels > 0 && (!box.enabled || outside_cropbox);
        if (need_sky_nullspace) {
          const float sky_w_raw =
              (!box.enabled && frame_fg_weight != nullptr)
                  ? fmaxf(0.0f, w_frame_src[i] - fmaxf(frame_fg_weight[i], 0.0f))
                  : w_frame_src[i];
          const float vis_w = sky_w_raw * w_pix;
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

        // 4. Scale regularization
        if (cfg.scale_reg > 0.0f) {
          constexpr float kLogScaleRegFloor = -27.631021f;  // log(1e-12f)
          const float w_sc = (cfg.scale_reg * scale_decay / 3.0f) * inv_n;
          for (int k = 0; k < 3; ++k) {
            l_geom += w_sc * fmaxf(ls[k], kLogScaleRegFloor);
            if (v_log_scales && ls[k] > kLogScaleRegFloor) v_log_scales[i * 3 + k] += w_sc;
          }
        }

        // 5. Effective-rank needle penalty (guards against 1D needle collapse)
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

        // 6. Universal opaque-Solid shortest-axis flattening (replaces GrazingSurfelPrior):
        //    Shrinks ONLY s_min toward max(solid_flat_floor_m, solid_flat_max_ratio * s_mid),
        //    leaving tangent scales, fine details (<5 mm), Sky, and Transition untouched.
        if (cfg.solid_flat_weight > 0.0f && v_log_scales != nullptr &&
            fg_present && g_solid > 0.0f && iter >= cfg.solid_flat_start_iter) {
          const float flat_ramp =
              (cfg.solid_flat_ramp_iters > 0)
                  ? clampf(float(iter - cfg.solid_flat_start_iter) / float(cfg.solid_flat_ramp_iters),
                           0.0f, 1.0f)
                  : 1.0f;
          const float op_denom = fmaxf(cfg.solid_flat_op_hi - cfg.solid_flat_op_lo, 1e-4f);
          const float op_gate = clampf((op - cfg.solid_flat_op_lo) / op_denom, 0.0f, 1.0f);
          const float w_flat = cfg.solid_flat_weight * flat_ramp * op_gate * g_solid * w_pix;
          if (w_flat > 0.0f) {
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
            const float target_floor = fmaxf(cfg.solid_flat_floor_m, cfg.solid_flat_max_ratio * s_mid);
            if (s_min > target_floor && ls[k_min] > -12.0f && ls[k_min] < 2.0f) {
              const float excess = s_min - target_floor;
              const float tau = fmaxf(cfg.solid_flat_tau_m, 1e-4f);
              const float tau_sq = tau * tau;
              const float denom_b = tau_sq + excess * excess;
              l_geom += 0.5f * w_flat * log1pf((excess * excess) / tau_sq);
              v_log_scales[i * 3 + k_min] += (w_flat * excess * s_min) / denom_b;
            }
          }
        }

        // 7. Per-splat out-of-gamut hinge (dynamic dc_max_rgb)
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

      // 8. Outside-cropbox soft containment penalty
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

      // 9. Spherical Beta L1 color + full-beta chroma gradient (optional when Trainer uses post-step decay)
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
    s_reg[0][tid] = l_geom;
    s_reg[1][tid] = l_sb;
    __syncthreads();

    for (int stride = 128; stride > 0; stride >>= 1) {
      if (tid < stride) {
        s_reg[0][tid] += s_reg[0][tid + stride];
        s_reg[1][tid] += s_reg[1][tid + stride];
      }
      __syncthreads();
    }
    if (tid == 0) {
      if (s_reg[0][0] != 0.0f) atomicAdd(&scalar_accum[0], s_reg[0][0]);
      if (s_reg[1][0] != 0.0f) atomicAdd(&scalar_accum[1], s_reg[1][0]);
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

void SplatRegularizer::accumulate(
    const SplatRegularizerConfig& cfg,
    const SplatRegularizerInput& in,
    SplatRegularizerGradOut& grad_out,
    cudaStream_t stream) {
  if (in.count <= 0) return;

  const int work_n = (in.vis_gids != nullptr) ? in.vis_count : in.count;
  if (work_n <= 0) {
    if (cfg.async_scalar_dst != nullptr) {
      scalar_accum_.resize(2, stream);
      scalar_accum_.zero(stream);
      GSPLAT_CUDA_CHECK(cudaMemcpyAsync(
          cfg.async_scalar_dst, scalar_accum_.data(), 2 * sizeof(float),
          cudaMemcpyDeviceToHost, stream));
    } else if (cfg.download_scalars) {
      grad_out.geom_reg_loss = 0.0f;
      grad_out.sb_reg_loss = 0.0f;
    }
    return;
  }

  const bool record_scalars = cfg.download_scalars || (cfg.async_scalar_dst != nullptr);
  if (record_scalars) {
    scalar_accum_.resize(2, stream);
    scalar_accum_.zero(stream);
  }

  const float t_prog = (cfg.total_iterations > 0)
                           ? std::min(1.0f, std::max(0.0f, float(in.iter) / float(cfg.total_iterations)))
                           : 0.0f;
  const float scale_decay =
      (cfg.total_iterations > 0) ? (1.4f * std::pow(std::max(1.0f - t_prog, 0.0f), 0.4f)) : 1.0f;

  splat_regularizers_kernel<<<(work_n + 255) / 256, 256, 0, stream>>>(
      in.count, work_n, in.image_pixels, in.iter, scale_decay, cfg,
      in.cam_pos[0], in.cam_pos[1], in.cam_pos[2],
      in.sky_up[0], in.sky_up[1], in.sky_up[2],
      in.cropbox,
      in.vis_gids,
      in.means, in.log_scales, in.logit_opacities, in.sh0, in.sb_lobes,
      in.free_mask, in.max_screen_share_accum, in.frame_screen_share,
      in.splat_weight_accum, in.frame_blend_weight,
      in.splat_touched, in.trans_frac_ema, in.frame_transition_weight, in.frame_fg_weight,
      in.sky_sh_coeffs_dev,
      grad_out.v_means, grad_out.v_log_scales,
      grad_out.v_logit_opacities, grad_out.v_sh0, grad_out.v_sb_lobes,
      record_scalars ? scalar_accum_.data() : nullptr);
  GSPLAT_CUDA_CHECK(cudaGetLastError());

  if (cfg.async_scalar_dst != nullptr) {
    GSPLAT_CUDA_CHECK(cudaMemcpyAsync(
        cfg.async_scalar_dst, scalar_accum_.data(), 2 * sizeof(float),
        cudaMemcpyDeviceToHost, stream));
  } else if (cfg.download_scalars) {
    h_scalars_.resize(2);
    GSPLAT_CUDA_CHECK(cudaMemcpyAsync(
        h_scalars_.data(), scalar_accum_.data(), 2 * sizeof(float),
        cudaMemcpyDeviceToHost, stream));
    GSPLAT_CUDA_CHECK(cudaStreamSynchronize(stream));
    grad_out.geom_reg_loss = h_scalars_.data()[0];
    grad_out.sb_reg_loss = h_scalars_.data()[1];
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
