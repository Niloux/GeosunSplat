/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>

namespace geosun::splat::training::kernels {

    inline constexpr uint64_t kEmptySurfelKey = ~uint64_t{0};
    inline constexpr int64_t kSurfelCoordBias = 1048576; // 1 << 20: covers +-1,048,575 voxels (~+-262 km at 0.25m)

    [[nodiscard]] inline __host__ __device__ uint64_t pack_surfel_voxel_key(
        const int64_t ix, const int64_t iy, const int64_t iz) noexcept {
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

    inline __host__ __device__ void unpack_surfel_voxel_key(
        const uint64_t key, int64_t& ix, int64_t& iy, int64_t& iz) noexcept {
        ix = static_cast<int64_t>(key & 0x1FFFFFULL) - kSurfelCoordBias;
        iy = static_cast<int64_t>((key >> 21) & 0x1FFFFFULL) - kSurfelCoordBias;
        iz = static_cast<int64_t>((key >> 42) & 0x1FFFFFULL) - kSurfelCoordBias;
    }

    [[nodiscard]] inline __host__ __device__ uint32_t hash_surfel_key(uint64_t key) noexcept {
        key ^= key >> 30;
        key *= 0xbf58476d1ce4e5b9ULL;
        key ^= key >> 27;
        key *= 0x94d049bb133111ebULL;
        key ^= key >> 31;
        return static_cast<uint32_t>(key ^ (key >> 32));
    }

    struct SurfelCameraObsParams {
        const float* viewmat = nullptr; // [16] row-major world-to-camera
        int camera_model = 0;           // CameraModelType (0=PINHOLE, 2=FISHEYE, 3=EQUIRECTANGULAR, 4=THIN_PRISM_FISHEYE)
        float fx = 0.0f;
        float fy = 0.0f;
        float cx = 0.0f; // full-image principal point
        float cy = 0.0f;
        int full_width = 0;
        int full_height = 0;
        int tile_x_offset = 0;
        int tile_y_offset = 0;
        int width = 0;  // prior_surface_depth / mask tile width
        int height = 0; // prior_surface_depth / mask tile height
        const float* radial_ptr = nullptr;     // [4 or 6] GPU
        const float* tangential_ptr = nullptr; // [2] GPU
        const float* thin_prism_ptr = nullptr; // [4] GPU
        const float* prior_surface_depth = nullptr;   // [height, width] GPU, nullable
        const float* rendered_median_depth = nullptr; // [height, width] GPU, nullable
        const float* rendered_alpha = nullptr;        // [height, width] GPU, nullable
        const uint8_t* mask_u8 = nullptr;           // [height, width] GPU, nullable
        const float* mask_f32 = nullptr;            // [height, width] GPU, nullable
        bool mask_is_band = false;
    };

    [[nodiscard]] inline __host__ __device__ float compute_surfel_trust_weight(
        const int32_t fov_hits, const int32_t free_rejects) noexcept {
        const float h = static_cast<float>(fov_hits);
        const float r = static_cast<float>(free_rejects);
        const float p_trust = h / (h + 4.0f * r + 1.0f);
        const float t = (p_trust - 0.35f) / 0.35f;
        const float tc = t < 0.0f ? 0.0f : (t > 1.0f ? 1.0f : t);
        return tc * tc * (3.0f - 2.0f * tc);
    }

    struct GrazingSurfelRegParams {
        // Spatial hash table
        const uint64_t* table_keys = nullptr; // [T]
        const int32_t* table_vals = nullptr;  // [T] (-1 if empty)
        uint32_t table_mask = 0;              // T - 1 (power of 2)
        float voxel_size = 0.25f;

        // Per-surfel arrays [M]
        const float* centroids = nullptr;   // [M, 3]
        const float* normals = nullptr;     // [M, 3]
        const int32_t* las_counts = nullptr;
        const int32_t* live_counts = nullptr;
        const int32_t* fov_hits = nullptr;
        const int32_t* free_rejects = nullptr; // [M], nullable
        const float* max_cos_inc = nullptr;

        // Splat tensors [N]
        const float* means = nullptr;       // [N, 3]
        const float* quats = nullptr;       // [N, 4]
        const float* log_scales = nullptr;  // [N, 3]
        const float* opacity_raw = nullptr; // [N]
        const float* blend_peak = nullptr;  // [N], nullable
        const bool* deleted_mask = nullptr; // [N], nullable
        const int32_t* vis_gids = nullptr;  // [work_n], nullable
        size_t num_splats = 0;
        size_t work_n = 0;

        // Gradient accumulators [N, ...]
        float* means_grad = nullptr;   // [N, 3], nullable
        float* quats_grad = nullptr;   // [N, 4], nullable
        float* scales_grad = nullptr;  // [N, 3], nullable
        float* opacity_grad = nullptr; // [N], nullable

        // Weights and thresholds
        float inv_pixels = 0.0f;
        float ramp = 0.0f;
        float w_thick = 4.0f;
        float w_cov = 4.0f;
        float w_op = 5.0f;
        float w_plane = 6.0f;
        float tau_n = 0.010f;
        float sigma_n_floor = 0.004f;
        float op_floor = 0.78f;
        float op_min_active = 0.08f;
        float plane_deadband = 0.020f;
        float cos_hi = 0.35f;
        float cos_lo = 0.15f;
        float front_thick_scale = 0.35f;
        float r_cov_min = 0.008f;
        float r_cov_max = 0.030f;
        float giant_s_max = 0.30f;
    };

    void launch_update_surfel_observability(
        size_t num_surfels,
        const float* centroids,
        const float* normals,
        const SurfelCameraObsParams& cam,
        int32_t* fov_hits,
        int32_t* free_rejects,
        float* max_cos_inc,
        cudaStream_t stream = nullptr);

    void launch_count_surfel_splats(
        size_t num_surfels,
        const uint64_t* table_keys,
        const int32_t* table_vals,
        uint32_t table_mask,
        float voxel_size,
        const float* centroids,
        const float* normals,
        size_t num_splats,
        const float* means,
        const float* opacity_raw,
        const bool* deleted_mask,
        int32_t* live_counts,
        cudaStream_t stream = nullptr);

    void launch_apply_grazing_surfel_regularization(
        const GrazingSurfelRegParams& params,
        cudaStream_t stream = nullptr);

} // namespace geosun::splat::training::kernels
