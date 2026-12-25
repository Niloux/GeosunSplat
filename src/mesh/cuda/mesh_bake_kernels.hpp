/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "mesh/cuda/adaptive_sampler.hpp"
#include "mesh/cuda/view_project.cuh"

#include <cmath>
#include <cstdint>
#include <cuda_runtime.h>

namespace geosun::splat::mesh::cuda {

    struct BilateralLowPassParams {
        int radius = 24;
        float sigma_spatial = 12.0f;
        float depth_rel_sigma = 0.05f;
        float min_depth_sigma = 0.05f;
        float depth_hard_cutoff_sigmas = 3.0f;
    };

    struct BakeAccumulateParams {
        float depth_base_tol = 0.05f;
        float depth_rel_tol = 0.03f;
        float back_tol_multiplier = 4.0f;
        float min_cosine = 0.05f;
        float chosen_weight_multiplier = 8.0f;
        float low_freq_epsilon = 0.02f;
        float detail_ratio_min = 0.25f;
        float detail_ratio_max = 4.0f;
        float edge_vignette_px = 16.0f;
    };

    struct FaceScoreParams {
        // Fixed interior barycentric sample count in [1, 7] (no grid==3 over-sampling).
        int sample_budget = 7;
        float depth_base_tol = 0.05f;
        float depth_rel_tol = 0.03f;
        float back_tol_multiplier = 2.0f;
        float edge_vignette_px = 16.0f;
        // Strict inequality `cosine > min_cosine` enforced so back-facing faces always score 0.
        float min_cosine = 0.0f;
    };

    struct BakeTexelSample {
        float px = 0.0f;
        float py = 0.0f;
        float pz = 0.0f;
        float nx = 0.0f;
        float ny = 0.0f;
        float nz = 0.0f;
        std::int32_t chosen_view = -1;
    };

    struct BakeFaceData {
        float v0x = 0.0f;
        float v0y = 0.0f;
        float v0z = 0.0f;
        float v1x = 0.0f;
        float v1y = 0.0f;
        float v1z = 0.0f;
        float v2x = 0.0f;
        float v2y = 0.0f;
        float v2z = 0.0f;
    };

    // Exact IEC 61966-2-1 sRGB <-> physical linear light conversion.
    __host__ __device__ __forceinline__ float srgb_to_linear_channel(float c) noexcept {
        c = (c < 0.0f) ? 0.0f : ((c > 1.0f) ? 1.0f : c);
        if (c <= 0.04045f) {
            return c * (1.0f / 12.92f);
        }
#ifdef __CUDA_ARCH__
        return ::powf((c + 0.055f) * (1.0f / 1.055f), 2.4f);
#else
        return std::pow((c + 0.055f) * (1.0f / 1.055f), 2.4f);
#endif
    }

    __host__ __device__ __forceinline__ float linear_to_srgb_channel(float c) noexcept {
        c = (c < 0.0f) ? 0.0f : ((c > 1.0f) ? 1.0f : c);
        if (c <= 0.0031308f) {
            return c * 12.92f;
        }
#ifdef __CUDA_ARCH__
        return 1.055f * ::powf(c, 1.0f / 2.4f) - 0.055f;
#else
        return 1.055f * std::pow(c, 1.0f / 2.4f) - 0.055f;
#endif
    }

    // Converts interleaved HWC uint8 sRGB (1, 3, or 4 channels) to planar CHW [3, H, W] linear float32.
    void rgb_u8_hwc_srgb_to_linear_chw_gpu(
        const std::uint8_t* src_hwc_u8,
        int width,
        int height,
        int src_channels,
        float* dst_chw_lin,
        cudaStream_t stream = nullptr);

    // Converts planar CHW [3, H, W] float32 sRGB in [0, 1] to planar CHW [3, H, W] linear float32.
    void rgb_f32_chw_srgb_to_linear_chw_gpu(
        const float* src_chw_srgb,
        std::uint64_t num_pixels,
        float* dst_chw_lin,
        cudaStream_t stream = nullptr);

    // Applies two-pass separable depth-aware bilateral low-pass filter on planar CHW [3, H, W] linear RGB.
    // Strictly excludes non-Keep pixels (Sky & Ignore) and stops across |d_q - d_p| > cutoff * sigma_d.
    // `tmp_chw` must hold at least 3 * width * height floats.
    void bilateral_low_pass_masked_gpu(
        const float* src_chw_lin,
        const float* median_depth_hw,
        const std::uint8_t* mask_hw,
        int width,
        int height,
        const BilateralLowPassParams& params,
        float* tmp_chw,
        float* dst_chw_low,
        cudaStream_t stream = nullptr);

    // Computes depth-aware bilateral low-pass simultaneously for BOTH photo and splat linear RGB
    // at integer downscale factor `low_scale` (>= 1). Output/scratch grids have shape
    // `low_w = (width + low_scale - 1) / low_scale`, `low_h = (height + low_scale - 1) / low_scale`.
    // When `low_scale > 1`, each block selects a median-consistent Keep depth and averages only
    // depth-consistent Keep pixels so foreground/background lighting never mixes across depth edges.
    void bilateral_low_pass_dual_downsampled_gpu(
        const float* photo_lin_chw,
        const float* splat_lin_chw,
        const float* median_depth_hw,
        const std::uint8_t* mask_hw,
        int width,
        int height,
        int low_scale,
        const BilateralLowPassParams& params,
        float* ds_photo_chw,
        float* ds_splat_chw,
        float* ds_depth_hw,
        std::uint8_t* ds_mask_hw,
        float* tmp_photo_chw,
        float* tmp_splat_chw,
        float* out_photo_low_chw,
        float* out_splat_low_chw,
        cudaStream_t stream = nullptr);

    // Evaluates one view's visibility & quality score per face using a fixed <= 7-point interior
    // barycentric budget, strict cosine > min_cosine, exact fisheye Jacobian, Keep-only mask,
    // and depth tolerance shared with mesh_bake_accumulate_gpu.
    // When `out_any_visible` is non-null, sets `*out_any_visible = 1` if any face has at least one
    // front-facing, in-bounds, Keep-masked sample not strictly occluded by foreground geometry.
    void score_mesh_faces_view_gpu(
        const BakeFaceData* faces,
        std::uint64_t num_faces,
        const MeshCameraView& view,
        std::int32_t view_index,
        const float* median_depth_hw,
        const std::uint8_t* mask_hw,
        const FaceScoreParams& params,
        float* best_score,
        std::int32_t* best_view,
        std::uint32_t* visible_view_count,
        cudaStream_t stream = nullptr,
        std::uint8_t* out_any_visible = nullptr);

    // Accumulates one view's linear-light SH0 ratio-anchored photo color AND unoccluded diffuse SH0
    // fallback color onto `samples[0..num_samples-1]`.
    // Foreground occluders (measured_depth > 0 && measured_depth < pixel.range - depth_tol) are ALWAYS
    // rejected even when `sample.chosen_view == view_index`.
    // Non-Keep pixels (Sky & Ignore) are strictly excluded everywhere.
    // Optional `low_width`/`low_height`/`low_scale`/`low_depth_hw`/`low_mask_hw` allow `photo_low_chw`
    // and `splat_low_chw` to live on a downsampled grid with joint depth-aware upsampling.
    void mesh_bake_accumulate_gpu(
        const BakeTexelSample* samples,
        std::uint64_t num_samples,
        const MeshCameraView& view,
        std::int32_t view_index,
        const float* photo_lin_chw,
        const float* photo_low_chw,
        const float* splat_lin_chw,
        const float* splat_low_chw,
        const float* median_depth_hw,
        const std::uint8_t* mask_hw,
        const BakeAccumulateParams& params,
        float* photo_accum_rgb,
        float* photo_weight,
        float* fallback_accum_rgb,
        float* fallback_weight,
        cudaStream_t stream = nullptr,
        int low_width = 0,
        int low_height = 0,
        int low_scale = 1,
        const float* low_depth_hw = nullptr,
        const std::uint8_t* low_mask_hw = nullptr);

    // Resolves FP32 linear photo/fallback accumulators directly into packed RGBA8 on GPU
    // (channels 0..2 = sRGB u8, channel 3 = status: 0=invalid, 1=photo, 2=fallback), cutting
    // host readback traffic by 8x (4 B/texel instead of 32 B/texel) and moving sRGB powf to GPU.
    void resolve_bake_texels_u8_gpu(
        const float* photo_accum_rgb,
        const float* photo_weight,
        const float* fallback_accum_rgb,
        const float* fallback_weight,
        std::uint64_t num_samples,
        std::uint8_t* out_rgba_status,
        cudaStream_t stream = nullptr);

} // namespace geosun::splat::mesh::cuda
