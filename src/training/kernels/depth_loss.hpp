/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include <cmath>
#include <cstddef>
#include <cuda_runtime.h>
#include <vector>

namespace geosun::splat::training::kernels {

    enum class DepthPriorType : int {
        Auto = 0,
        Disparity = 1,
        Depth = 2,
    };

    // Final/diagnostic slots at the front of the partials buffer.
    namespace depth_loss_slots {
        constexpr int kValid = 0;
        constexpr int kModel = 1; // 0 = disparity-space anchor, 1 = depth-space anchor
        constexpr int kScale = 2;
        constexpr int kShift = 3;
        constexpr int kFloor = 4;
        constexpr int kInvNorm = 5;
        constexpr int kSumAlpha = 6;
        constexpr int kCount = 7;
        constexpr int kMeanExpectedDepth = 8;
        constexpr int kSigmaP = 9;
        constexpr int kSlotCount = 10;
    } // namespace depth_loss_slots

    // Softening floor for depth inversion, as a fraction of the weighted mean
    // expected depth. Bounds the leverage of near-camera floaters in both the
    // alignment fit and the gradients.
    constexpr float kDepthLossFloorFraction = 0.05f;
    constexpr float kDepthLossMinAlpha = 1.0e-3f;
    // Geman-McClure influence peaks at |r| ~ 1.15*sigma and decays beyond; bounded influence replaces validity gates.
    constexpr float kDepthLossResidualScale = 2.0f;
    // Ridge term on the prior variance in the affine fits. Near the 8-bit
    // quantization noise floor the slope shrinks toward zero.
    constexpr float kDepthLossTargetVarRidge = 1.5e-5f;
    // Below this prior variance the prior is considered flat and is rejected for
    // anchored supervision. A constant target has no geometry signal.
    constexpr float kDepthLossFlatPriorVar = 4.0f * kDepthLossTargetVarRidge;
    struct DepthAnchorCandidate {
        bool valid = false;
        float scale = 0.0f;
        float shift = 0.0f;
        float corr = 0.0f;
        int samples = 0;
    };

    // Per-camera alignment of the depth prior against sparse anchor points
    // (COLMAP / init point cloud), fitted once at startup. Keeps the target
    // depth absolute and multi-view consistent instead of chasing the render.
    struct DepthAnchor {
        bool valid = false;
        bool metric_exact = false; // True when scale/shift came from exact metric range metadata
        int model = 0; // 0 = disparity-space fit, 1 = depth-space fit
        float scale = 0.0f;
        float shift = 0.0f;
        float floor = 0.0f;
        float corr = 0.0f;
        int samples = 0;
        DepthAnchorCandidate disparity;
        DepthAnchorCandidate depth;
    };

    // Projects sparse points into the camera, samples the prior, and fits both
    // affine models (prior -> inverse depth, prior -> depth) with one trimmed
    // refit. Synchronizes the stream; startup use only.
    // aabb_lo/aabb_hi: world-space bounds gating the anchor points (robust
    // scene bbox); pass -inf/+inf to disable.
    [[nodiscard]] DepthAnchor fit_depth_anchor(
        const float* points_xyz, // [N,3] CUDA
        size_t num_points,
        const float* w2c, // [16] CUDA row-major world-to-camera
        float fx,
        float fy,
        float cx,
        float cy,
        const float* prior, // [H,W] CUDA
        int width,
        int height,
        float near_plane,
        const float aabb_lo[3],
        const float aabb_hi[3],
        cudaStream_t stream = nullptr);

    // GPU half of fit_depth_anchor: projects the anchor cloud into the prior and
    // returns the raw (prior value, camera-space depth) sample pairs. Empty when
    // too few samples land in view. Synchronizes the stream; startup use only.
    struct DepthCameraProjection {
        int model = 0; // CameraModelType: pinhole=0, fisheye=2, equi=3, thin-prism=4
        float radial[6] = {};
        float tangential[2] = {};
        float thin_prism[4] = {};
        bool pinhole_ray_distance = false;
    };

    [[nodiscard]] std::vector<float2> collect_depth_anchor_samples(
        const float* points_xyz, // [N,3] CUDA
        size_t num_points,
        const float* w2c, // [16] CUDA row-major world-to-camera
        float fx,
        float fy,
        float cx,
        float cy,
        const float* prior, // [H,W] CUDA
        int width,
        int height,
        float near_plane,
        const float aabb_lo[3],
        const float aabb_hi[3],
        cudaStream_t stream = nullptr,
        const DepthCameraProjection& projection = {});

    // CPU half of fit_depth_anchor: robust affine fits over collected samples.
    // Pure host work — safe to run across a worker thread pool.
    [[nodiscard]] DepthAnchor fit_depth_anchor_from_samples(const std::vector<float2>& pairs);

    [[nodiscard]] size_t depth_loss_partial_count(size_t num_pixels);

    struct DepthRayGrid {
        float fx, fy, cx, cy;

        __host__ __device__ float ray_length(const int x, const int y) const {
            const float nx = (static_cast<float>(x) + 0.5f - cx) / fx;
            const float ny = (static_cast<float>(y) + 0.5f - cy) / fy;
            return sqrtf(nx * nx + ny * ny + 1.0f);
        }
    };

    // Scale-and-shift-invariant depth supervision on alpha-normalized expected
    // depth in inverse-depth space using a fixed per-camera anchor alignment.
    // The loss is alpha-weighted Geman-McClure plus a gradient-alignment term.
    // Emits gradients w.r.t. both the accumulated depth map and the alpha map.
    // anchor: fixed per-camera alignment; invalid or null anchors disable the
    // loss for the image.
    // prior_quantization_step: quantization step of the prior in target units
    // (1/255 for 8-bit priors, 1/65535 for 16-bit, 0 for float). Residuals and
    // gradient-alignment differences inside the quantizer's half-step corridor
    // carry no loss and no gradient; without this, sign gradients drag smooth
    // surfaces onto the prior's staircase (terracing on coarse 8-bit priors).
    void launch_depth_loss(
        const float* rendered_depth_accum,
        const float* rendered_alpha_accum,
        const float* target_depth,
        float* grad_depth,
        float* grad_alpha,
        float* loss_out,
        float* partial_sums,
        int width,
        int height,
        float weight,
        float gradient_term_weight,
        float prior_quantization_step = 0.0f,
        const DepthAnchor* anchor = nullptr,
        cudaStream_t stream = nullptr,
        const float* pixel_weight = nullptr,
        const DepthRayGrid* ray_grid = nullptr);

    // Deadband Geman-McClure redescending metric depth supervision (expected depth,
    // 4-neighbor log-depth gradient, and optional median depth) with automatic
    // 4-neighbor target-depth discontinuity masking.
    void launch_metric_depth_loss(
        const float* rendered_depth_accum,
        const float* rendered_alpha_accum,
        const float* median_depth,
        const float* target_depth,
        float* grad_depth,
        float* grad_alpha,
        float* grad_median_depth,
        float* loss_out,
        float* partial_sums,
        int width,
        int height,
        float weight_expected,
        float weight_median,
        float weight_grad,
        float prior_quantization_step = 0.0f,
        const DepthAnchor* anchor = nullptr,
        cudaStream_t stream = nullptr,
        const float* pixel_weight = nullptr,
        const DepthRayGrid* ray_grid = nullptr);

    // Builds conservative per-pixel empty-air depth limit from verified LAS depth:
    //   d_free_las = d_min - max(0.20m, 0.10 * d_min)
    // Support requires all 9 valid 3x3 neighbors, or >= 5 smooth valid neighbors when a
    // dense target_normal map confirms the entire 3x3 patch lies on a smooth continuous surface
    // (cos >= 0.80, preventing sparse-LAS hole dropout while preserving foreground silhouettes).
    // Encoding of free_space_limit_out (converted by 1/ray_len when ray_grid != nullptr):
    //   0   : inactive
    //   > 0 : unobstructed verified LAS limit (d_med absent or >= d_free_las), full wide-air boost
    //   < 0 : opaque rendered front layer violates verified LAS (d_med < d_free_las), encoded as
    //         -d_free_las so rasterizer backward applies bounded 1x base weight without wide-air boost.
    void launch_build_free_space_map(
        const float* target_depth,
        int width,
        int height,
        float anchor_scale,
        float anchor_shift,
        float weight,
        float* free_space_limit_out,
        float* free_space_weight_out,
        cudaStream_t stream = nullptr,
        const float* pixel_weight = nullptr,
        const DepthRayGrid* ray_grid = nullptr,
        const float* median_depth = nullptr,
        const float* target_normal = nullptr);

    // Builds external-depth-independent self-sealing behind-surface limits strictly from
    // rendered median_depth and rendered_alpha on 3x3 all-Solid smooth opaque patches
    // (alpha >= 0.85, d_med_max - d_med_min <= max(0.04m, 0.05 * d_med)).
    // Encoding of behind_limit_out (converted by 1/ray_len when ray_grid != nullptr):
    //   0   : inactive (border, non-Solid neighbor, semi-transparent, or silhouette edge)
    //   > 0 : coarse unconditional limit d_med_max + max(0.04m, 0.03 * d_med_c)
    //   < 0 : non-grazing planar shallow limit -(d_med_c + max(0.012m, 0.0015 * d_med_c) + 0.5 * max_step)
    //         when 3x3 is all-opaque (>= 0.85), center alpha >= 0.90, and 4-neighbor planarity/step
    //         checks pass; decoded by eval_behind_surface() for color-discordant occluded ghosts.
    void launch_build_self_sealing_map(
        const float* median_depth,
        const float* rendered_alpha,
        const float* pixel_weight,
        const uint8_t* solid_mask_u8,
        const float* solid_mask_f32,
        bool solid_mask_is_band,
        const uint8_t* solid_override_u8,
        int width,
        int height,
        float behind_base_weight,
        float* behind_limit_out,
        float* behind_weight_out,
        cudaStream_t stream = nullptr,
        const DepthRayGrid* ray_grid = nullptr,
        const float* prior_depth = nullptr,
        float prior_scale = 0.0f,
        float prior_shift = 0.0f,
        bool prior_is_ray_distance = true,
        const float* rendered_normal = nullptr,
        const float* target_normal = nullptr);

    // Lightweight metric prior depth decode (ray-parameter / z units) for read-only
    // consumers such as GrazingSurfelPrior observability, decoupled from raster backward.
    void launch_decode_prior_depth(
        const float* target_depth,
        int width,
        int height,
        float anchor_scale,
        float anchor_shift,
        float* prior_depth_out,
        cudaStream_t stream = nullptr,
        const DepthRayGrid* ray_grid = nullptr);

} // namespace geosun::splat::training::kernels
