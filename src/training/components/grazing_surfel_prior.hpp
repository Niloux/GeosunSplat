/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/splat_data.hpp"
#include "core/tensor.hpp"
#include "kernels/grazing_surfel_kernels.hpp"
#include "training_cropbox_mask.hpp"

#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
#include <optional>

namespace geosun::splat::training {

    struct GrazingSurfelStats {
        size_t total_surfels = 0;
        size_t observed_surfels = 0;
        size_t grazing_surfels = 0;
        size_t strong_grazing_surfels = 0;
        size_t rejected_surfels = 0;
    };

    class GrazingSurfelPrior {
    public:
        bool build_from_initial_points(
            const core::Tensor& means_gpu,
            const std::optional<TrainingCropBoxGeometry>& cropbox,
            const core::Tensor& free_space_capsules_gpu,
            float voxel_size = 0.25f);

        void update_observability(
            const kernels::SurfelCameraObsParams& cam,
            cudaStream_t stream = nullptr);

        void refresh_live_counts(
            const core::SplatData& model,
            cudaStream_t stream = nullptr);

        void apply_regularization(
            const core::SplatData& model,
            const core::Tensor* blend_peak,
            const core::Tensor* vis_gids,
            const core::Tensor* frozen_mask,
            core::Tensor* means_grad,
            core::Tensor* quats_grad,
            core::Tensor* scales_grad,
            core::Tensor* opacity_grad,
            float inv_pixels,
            float ramp,
            cudaStream_t stream = nullptr) const;

        // Copies fov_hits and max_cos_inc to host; call sparingly (e.g., once at activation log or in tests).
        [[nodiscard]] GrazingSurfelStats observability_stats(cudaStream_t stream = nullptr) const;

        void reset();

        [[nodiscard]] bool is_ready() const noexcept { return num_surfels_ > 0; }
        [[nodiscard]] size_t num_surfels() const noexcept { return num_surfels_; }
        [[nodiscard]] float voxel_size() const noexcept { return voxel_size_; }

        [[nodiscard]] const core::Tensor& centroids() const noexcept { return centroids_; }
        [[nodiscard]] const core::Tensor& normals() const noexcept { return normals_; }
        [[nodiscard]] const core::Tensor& las_counts() const noexcept { return las_counts_; }
        [[nodiscard]] const core::Tensor& live_counts() const noexcept { return live_counts_; }
        [[nodiscard]] const core::Tensor& fov_hits() const noexcept { return fov_hits_; }
        [[nodiscard]] const core::Tensor& free_rejects() const noexcept { return free_rejects_; }
        [[nodiscard]] const core::Tensor& max_cos_inc() const noexcept { return max_cos_inc_; }
        [[nodiscard]] const core::Tensor& table_keys() const noexcept { return table_keys_; }
        [[nodiscard]] const core::Tensor& table_vals() const noexcept { return table_vals_; }
        [[nodiscard]] uint32_t table_mask() const noexcept { return table_mask_; }

    private:
        size_t num_surfels_ = 0;
        uint32_t table_mask_ = 0;
        float voxel_size_ = 0.25f;

        core::Tensor table_keys_;   // Int64 [T] storing bit-exact uint64_t voxel keys
        core::Tensor table_vals_;   // Int32 [T] (-1 if empty)
        core::Tensor centroids_;    // Float32 [M, 3]
        core::Tensor normals_;      // Float32 [M, 3]
        core::Tensor las_counts_;   // Int32 [M]
        core::Tensor live_counts_;  // Int32 [M]
        core::Tensor fov_hits_;     // Int32 [M]
        core::Tensor free_rejects_; // Int32 [M]
        core::Tensor max_cos_inc_;  // Float32 [M]
    };

} // namespace geosun::splat::training
