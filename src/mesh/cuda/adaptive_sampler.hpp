/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/tensor.hpp"
#include "mesh/cuda/view_project.cuh"

#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
#include <string>
#include <vector>

#include <glm/glm.hpp>

#ifndef __CUDACC__
#include "core/parameters.hpp"
#include <expected>
#endif

namespace geosun::splat::core {
    class Camera;
} // namespace geosun::splat::core

namespace geosun::splat::mesh::cuda {

    enum class MaskPixelClass : std::uint8_t {
        Ignore = 0,
        Sky = 1,
        Keep = 2,
    };

    struct AdaptiveSampleParams {
        float band_pixels = 4.0f;
        float iso_level = 0.5f;
        float deep_weight = 0.01f;
        float clean_threshold = 0.2f;
    };

    // Classifies a contiguous CUDA float32 [H, W] mask in [0, 1] into MaskPixelClass uint8 [H, W].
    void launch_classify_mask_gpu(
        const float* src_f32,
        std::uint8_t* dst_u8,
        std::uint64_t count,
        bool segment_and_ignore,
        bool invert,
        float threshold,
        cudaStream_t stream = nullptr);

    // Accumulates one view's BAND profile [3, H, W] = (m0, c0, c1) onto sample_points [N, 3]
    // using FP32 accumulators, 64-bit indexing, saturating uint16 view_count, and 5-band mask semantics
    // (192/255 in-box Keep, 128 Sky carve, 0/176 Ignore).
    // `mask_hw` is optional [H, W] uint8 MaskPixelClass (nullptr treats all pixels as Keep).
    void adaptive_sample_view(
        const float* sample_points,
        std::uint64_t num_samples,
        const MeshCameraView& view,
        const float* band_chw,
        const std::uint8_t* mask_hw,
        const AdaptiveSampleParams& params,
        float* carve,
        float* weight,
        float* vote,
        float* solid,
        float* closest,
        std::uint16_t* view_count,
        cudaStream_t stream = nullptr);

    // Persistent GPU centroid-subtracted Karras LBVH over filtered Gaussians stored in
    // Morton-sorted leaf order. Build once per extraction and reuse across initial sampling
    // and all edge bisection passes.
    class StaticSplatLbvh {
    public:
        StaticSplatLbvh() noexcept = default;
        ~StaticSplatLbvh();
        StaticSplatLbvh(StaticSplatLbvh&& other) noexcept;
        StaticSplatLbvh& operator=(StaticSplatLbvh&& other) noexcept;
        StaticSplatLbvh(const StaticSplatLbvh&) = delete;
        StaticSplatLbvh& operator=(const StaticSplatLbvh&) = delete;

        // Builds the LBVH on GPU. `splat_cutoff_q` is optional [num_splats] Mahalanobis q^2
        // cutoffs (nullptr uses fixed 16.0f / 4-sigma cutoff).
        [[nodiscard]] bool build(
            const float* splat_means,
            const float* splat_scales,
            const float* splat_quats,
            const float* splat_opacities,
            const float* splat_cutoff_q,
            std::size_t num_splats,
            std::string* error_out,
            cudaStream_t stream = nullptr);

        // Evaluates f_static(p) = 1 - prod_g (1 - alpha_g * exp(-0.5 * q_g)) at query_points [N, 3].
        [[nodiscard]] bool eval(
            const float* query_points,
            std::size_t num_queries,
            float* out_static_occupancy,
            std::string* error_out,
            cudaStream_t stream = nullptr) const;

        [[nodiscard]] std::size_t size() const noexcept;
        void reset() noexcept;

    private:
        struct Impl;
        Impl* impl_ = nullptr;
    };

    // Computes a GPU uint8 keep mask [N] filtering non-finite values, opacity <= 1/255,
    // optional soft-deleted rows, optional rotated ROI cropbox (world_to_box + half_extents),
    // and optional max_range from the nearest active camera center.
    void filter_splats_mask_gpu(
        const float* means,
        const float* log_scales,
        const float* quats,
        const float* opacity_logits,
        const bool* deleted_mask,
        std::size_t num_splats,
        bool has_cropbox,
        const glm::mat4& world_to_box,
        const glm::vec3& box_half_extents,
        float max_range,
        const float* cam_centers_xyz,
        std::size_t num_cameras,
        std::uint8_t* out_keep,
        cudaStream_t stream = nullptr);

    // Host wrappers over view_project.cuh for deterministic verification tests.
    [[nodiscard]] std::vector<ProjectedPixel> project_world_points_for_test(
        const MeshCameraView& view,
        const std::vector<glm::fvec3>& world_points);

    [[nodiscard]] std::vector<UnprojectedRay> unproject_world_rays_for_test(
        const MeshCameraView& view,
        const std::vector<glm::fvec2>& pixel_coords);

#ifndef __CUDACC__
    // Loads a camera's mask (in-memory or sidecar file, including .gs/c0), resamples arbitrary
    // dimensions with nearest_resize=true (never Lanczos), and classifies into MaskPixelClass [H, W].
    [[nodiscard]] core::Tensor load_classified_mask_gpu(
        const core::Camera& camera,
        int width,
        int height,
        core::param::MaskMode mask_mode,
        bool invert,
        float threshold,
        cudaStream_t stream = nullptr);
#endif // !__CUDACC__

} // namespace geosun::splat::mesh::cuda
