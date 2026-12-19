/* Copyright (c) 2026 Geosun. All rights reserved. */
#pragma once

#include "base/gpu_buffer.hpp"
#include "engine/raster/raster_api.hpp"
#include "model/types.hpp"

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

namespace geosun::splat {

// Per-camera inverse-depth affine alignment of anchored monocular depth against visual SfM points:
//   d_target = clamp(a / (z_prior + floor) + b, 0, 1 / floor)
// When valid == false (e.g. blank wall with < 64 SfM anchors), safely falls back to Identity (a=1, b=0).
struct DepthAnchor {
  float a = 1.0f;
  float b = 0.0f;
  float floor = 0.0f;  // Positive floor_f used during fit; <= 0 uses frame 0.05 * mean_z_prior (min 0.05)
  float corr = 0.0f;
  int samples = 0;
  bool valid = false;
};

// Pure host robust affine fit in inverse-depth space over (z_prior, z_anchor) meter pairs.
// Uses LMedS consensus + 2-round trimmed LS refit; requires >= min_samples, corr >= 0.80, a in [0.75, 1.35].
DepthAnchor fit_depth_anchor_from_samples(const std::vector<std::pair<float, float>>& pairs,
                                          size_t min_samples = 64);

// Projects visual SfM points into a native OPENCV_FISHEYE or PINHOLE camera with a coarse 4x4 front z-buffer,
// skips Ignore/Sky pixels and >5% prior depth jumps, and fits a robust per-camera DepthAnchor.
DepthAnchor fit_camera_depth_anchor_fisheye(const CameraFrameMeta& cam,
                                            std::span<const float> sfm_xyz,
                                            int sup_w,
                                            int sup_h,
                                            const uint16_t* depth_u16,
                                            const uint8_t* mask_band_sup,
                                            float d_min,
                                            float d_max,
                                            size_t min_samples = 64,
                                            const uint8_t* mask_packed_2bit = nullptr,
                                            int mask_w = 0,
                                            int mask_h = 0);

struct GeometryLossConfig {
  bool use_depth_loss = true;
  float depth_loss_weight = 1.0f;
  float depth_grad_weight = 0.80f;      // 4-neighbor log-depth gradient alignment multiplier (0.20*0.80=0.16)
  float depth_median_weight = 0.80f;    // Direct median_depth supervision multiplier (0.20*0.80=0.16, starts at normal_start_iter)
  float depth_grad_jump_rel = 0.035f;   // v1.2.4 kMetricEdgeRelJump: skip interior/gradient pairs across >3.5% depth jumps
  float depth_deadband_abs_m = 0.015f;  // v1.2.4 kMetricDeadbandAbsM: 1.5 cm absolute deadband
  float depth_deadband_rel = 0.008f;    // v1.2.4 kMetricDeadbandRel: 0.8% relative deadband
  float depth_huber_delta = 0.05f;      // v1.2.4 kMetricHuberDelta: 5% Huber transition (constant L1 slope above)
  float depth_grad_huber_delta = 0.03f; // v1.2.4 kMetricGradHuberDelta: 3% gradient Huber transition
  float depth_late_floor = 0.05f;       // Exponential decay 1.0 -> 0.05x across [0, total_iterations]

  // v1.2.4 per-ray free-space & behind-surface opacity supervision (ramps 8%->20%, shallow +-1.2/1.5cm slab at >=14%)
  float free_space_weight = 0.08f;
  float behind_surface_weight = 0.80f;

  // Schedules (0 = no delay/decay for isolated unit tests).
  int total_iterations = 0;
  int geom_ramp_start_iter = 0;
  int geom_ramp_iters = 0;
  int normal_start_iter = 0;

  bool use_normal_loss = true;
  float normal_loss_weight = 0.015f;
  float normal_consistency_weight = 0.0f;  // Off by default (sg(n_d) bakes depth waves into splat normals)
  float normal_fade_start_fraction = 0.60f;
  float normal_late_floor = 0.25f;
  float transition_normal_scale = 0.15f;
  float normal_error_map_weight = 0.0f;    // Off by default (prevents noisy normals from splitting flat walls)
  float normal_error_map_deadband = 0.0603f;  // 1 - cos(20 deg)

  float depth_distortion_weight = 0.010f;
  float distortion_late_multiplier = 1.0f;
  float transition_distortion_scale = 0.33f;
  float distortion_alpha_floor = 0.50f;
  float distortion_saturation = 0.12f;

  float edge_beta = 4.0f;
  bool value_only_geometry_grad = true;
  bool use_mask = true;
  bool download_scalars = true;
  float* async_scalar_dst = nullptr;  // Optional pinned [4] host dst; skips sync when set
};

struct GeometryLossInput {
  int iter = 0;
  int width = 0;
  int height = 0;
  int sup_width = 0;
  int sup_height = 0;
  float depth_min_m = 0.0f;
  float depth_max_m = 0.0f;
  DepthAnchor depth_anchor{};  // Per-camera SfM inverse-depth anchor (default: Identity)
  raster::CameraViewPod cam{};  // Required for Pass 2 ray-space depth normals (cam.width == width)

  const float* gt_rgb = nullptr;            // [3, H, W] optional RGB for Sobel edge gating
  const float* alpha = nullptr;             // [H, W]
  const float* expected_depth = nullptr;    // [H, W]
  const float* median_depth = nullptr;      // [H, W] optional
  const float* depth_m2 = nullptr;          // [H, W]
  const float* normal_cam = nullptr;        // [3, H, W]
  const float* roi_weight = nullptr;        // [H, W] optional
  const float* valid_count_dev = nullptr;   // [1] optional foreground pixel count (fallback: W * H)
  const uint8_t* mask_band = nullptr;       // [H, W]
  const uint16_t* depth_u16 = nullptr;      // [sup_H, sup_W] dense anchored monocular ray depth
  const uint16_t* normal_oct16 = nullptr;   // [sup_H, sup_W] dense decoupled camera-space normal
};

struct GeometryLossOutput {
  float* v_alpha = nullptr;                      // [H, W] (accumulated +=)
  float* v_expected_depth_coupled = nullptr;     // [H, W] (overwritten)
  float* v_expected_depth_value_only = nullptr;  // [H, W] (overwritten by Pass 1)
  float* v_median_depth = nullptr;               // [H, W] (overwritten)
  float* v_depth_m2 = nullptr;                   // [H, W] (overwritten)
  float* v_normal_cam_value_only = nullptr;      // [3, H, W] (overwritten by Pass 1, += by Pass 2)
  float* pixel_error_map = nullptr;              // [H, W] optional MRNF error map (accumulated +=)

  // Optional v1.2.4 per-ray prior maps populated when non-null (passed directly to rasterize_backward)
  float* free_space_limit = nullptr;             // [H, W] > 0 conservative empty-air ceiling (m)
  float* free_space_weight = nullptr;            // [H, W] per-pixel free-space penalty weight
  float* behind_surface_limit = nullptr;         // [H, W] > 0 behind-kill, -2 glass, -1 opaque edge/transition
  float* behind_surface_weight = nullptr;        // [H, W] per-pixel behind-surface penalty weight
  float* prior_surface_depth = nullptr;          // [H, W] > 0 solid prior depth, < 0 -dc on transition

  float depth_loss = 0.0f;
  float normal_loss = 0.0f;
  float distortion_loss = 0.0f;
};

struct BehindEvidenceBuffers {
  float* step_front = nullptr;     // [N] per-step front-surface blend mass sum (zeroed after fold)
  float* step_back = nullptr;      // [N] per-step behind-surface blend mass sum (zeroed after fold)
  float* step_confirm = nullptr;   // [N] per-step depth-consistent front confirmation mass (zeroed after fold)
  float* front_ema = nullptr;      // [N] persistent front evidence EMA
  float* back_ema = nullptr;       // [N] persistent behind evidence EMA
  float* obs_ema = nullptr;        // [N] persistent observation maturity EMA
  float* front_confirm = nullptr;  // [N] persistent multi-view front-surface confirmation count
  float* distrust = nullptr;       // [N] output ghost confidence in [0, 1]
};

// v1.2.4 sparse per-step behind-surface evidence fold (exact mrnf_retire_kernels.cu parity).
void launch_update_behind_evidence_sparse(
    const BehindEvidenceBuffers& buf,
    int splat_count,
    const int32_t* vis_gids,
    int vis_count,
    cudaStream_t stream = nullptr);

// Sparse per-visible-splat cropbox membership mask (1 = inside cropbox or cropbox disabled).
void launch_fill_splat_in_roi_sparse(
    const float* means,
    const OrientedCropBox& cropbox,
    int splat_count,
    const int32_t* vis_gids,
    int vis_count,
    uint8_t* out_in_roi_mask,
    cudaStream_t stream = nullptr);

// Zero persistent behind-evidence EMAs at newly split / recycled MRNF slots.
void launch_reset_behind_evidence_slots(
    const BehindEvidenceBuffers& buf,
    const int* reset_slots,
    int num_reset,
    int splat_count,
    cudaStream_t stream = nullptr);

// Permute persistent behind-evidence EMAs after Morton Z-order / cropbox compaction.
void launch_permute_behind_evidence(
    const BehindEvidenceBuffers& buf,
    const int* new_to_old,
    int new_count,
    raster::ScratchAllocator scratch,
    cudaStream_t stream = nullptr);

class GeometryLossRunner {
 public:
  GeometryLossRunner() = default;
  ~GeometryLossRunner() = default;

  // Multi-pass geometry supervision pipeline:
  //   Pass 1: v1.2.4 metric deadband_huber depth (expected + direct median + 4-neighbor log-depth gradient)
  //           + decoupled camera-space splat normal (n_r, 60%->100% cosine to 0.25x)
  //           + v1.2.4 L1/sqrt depth distortion & log-Charbonnier mean-median consistency + MRNF error map
  //           + v1.2.4 per-ray free_space / behind_surface / shallow +-1.2-1.5cm slab / prior_surface_depth maps.
  //   Pass 2: Native fisheye/SO(3)-RS ray-space intrinsic normal consistency n_r <-> sg(n_d^exp(s=2))
  //           with tight continuity & single-surface coherence gate.
  void compute(const GeometryLossConfig& cfg,
               const GeometryLossInput& in,
               GeometryLossOutput& out,
               cudaStream_t stream = nullptr);

  size_t gpu_memory_bytes() const noexcept {
    return scalar_accum_.capacity_bytes() + depth_stats_accum_.capacity_bytes() +
           depth_finals_.capacity_bytes();
  }

 private:
  GpuBuffer<float> scalar_accum_;        // [4]: depth_data, depth_grad, normal, distortion
  GpuBuffer<double> depth_stats_accum_;  // [3]: sum_aw, sum_w, sum_wz
  GpuBuffer<float> depth_finals_;        // [3]: valid, floor_f, inv_norm_depth
  PinnedBuffer<float> h_scalars_;        // [4]
};

}  // namespace geosun::splat
