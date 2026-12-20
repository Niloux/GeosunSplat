/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/parameters.hpp"
#include "core/splat_data.hpp"
#include "optimizer/render_output.hpp"
#include <exception>
#include <functional>
#include <istream>
#include <memory>
#include <ostream>
#include <utility>

namespace geosun::splat::io {
    class PipelinedImageLoader;
}

namespace gsplat_lfs {
    struct FusedScatterPostBwd;
}

namespace geosun::splat::training {

    class CameraDataset;

    /**
     * @brief Strategy interface for Gaussian splatting optimization.
     *
     * Strategies operate on a SplatData reference owned by the Scene.
     * This allows the same model to be used for both training and visualization.
     */
    class IStrategy {
    public:
        virtual ~IStrategy() = default;

        virtual void initialize(const geosun::splat::core::param::OptimizationParameters& optimParams) = 0;

        virtual void pre_step(int /*iter*/, RenderOutput& /*render_output*/) {}

        virtual void post_render(int /*iter*/, RenderOutput& /*render_output*/) {}

        virtual void post_backward(int iter, RenderOutput& render_output) = 0;

        virtual void step(int iter) = 0;

        /// Visits row-indexed strategy aux tensors (vis counts, error maxima, free
        /// masks) so a Morton reorder permutes them with the model.
        virtual void for_each_gaussian_row(const std::function<void(geosun::splat::core::Tensor&)>&) {}

        virtual bool is_refining(int iter) const = 0;
        [[nodiscard]] virtual geosun::splat::core::Tensor rendered_support_counts() const { return {}; }

        // Get the underlying Gaussian model (reference to Scene-owned data)
        virtual geosun::splat::core::SplatData& get_model() = 0;
        virtual const geosun::splat::core::SplatData& get_model() const = 0;

        // Get the optimizer (for gradient access during backward pass)
        virtual class AdamOptimizer& get_optimizer() = 0;
        virtual const class AdamOptimizer& get_optimizer() const = 0;

        // Remove Gaussians based on mask
        virtual void remove_gaussians(const geosun::splat::core::Tensor& mask) = 0;

        // Serialization for checkpoints
        virtual void serialize(std::ostream& os) const = 0;
        virtual void deserialize(std::istream& is) = 0;
        // State added after a strategy's section layout shipped. Checkpoints keep it in a block after the
        // parameter JSON, which older builds never read, so they still load the section. It is read after
        // deserialize(); a reader that throws must leave the state as deserialize() set it.
        [[nodiscard]] virtual bool has_trailing_state() const { return false; }
        virtual void serialize_trailing_state(std::ostream& /*os*/) const {}
        virtual void deserialize_trailing_state(std::istream& /*is*/) {}

        // Strategy type identifier for checkpoint compatibility
        virtual const char* strategy_type() const = 0;

        // Reserve optimizer capacity for future growth (e.g., after checkpoint load)
        virtual void reserve_optimizer_capacity(size_t capacity) = 0;

        // Update the strategy's cached optimization parameters after checkpoint params are resolved.
        virtual void set_optimization_params(const geosun::splat::core::param::OptimizationParameters&) {}

        // Restarts the decay of the means learning rate from its initial value, over the remaining steps.
        virtual void restart_mean_lr() {}

        // Optional hook for strategies that need the training dataset (e.g., for view-based scoring)
        virtual void set_training_dataset(std::shared_ptr<CameraDataset>) {}
        virtual std::shared_ptr<CameraDataset> get_training_dataset() const { return {}; }

        virtual void set_image_loader(geosun::splat::io::PipelinedImageLoader*) {}

        virtual geosun::splat::core::Tensor edge_score_scratch(int /*iter*/) { return {}; }
        virtual void on_edge_score_accumulated(int /*iter*/) {}

        // Optional [N] row the backward raises to each splat's largest blend weight (alpha x T)
        // over the pixels of the view. Empty when not in use.
        virtual geosun::splat::core::Tensor blend_peak_scratch(int /*iter*/) { return {}; }
        // Optional [N] Float32 per-splat behind-surface ghost confidence in [0, 1]
        // plus per-step Float32 front/behind blend mass scratch rows.
        struct BehindDistrustBuffers {
            geosun::splat::core::Tensor distrust;
            geosun::splat::core::Tensor step_front;
            geosun::splat::core::Tensor step_back;
            geosun::splat::core::Tensor step_confirm;
        };
        [[nodiscard]] virtual BehindDistrustBuffers behind_distrust_buffers(int /*iter*/) {
            return {};
        }
        // The scale, rank and flatten regularizers skip splats that did not contribute to the view.
        virtual bool regularize_rendered_only() const { return false; }

        // Optional [K, 8] (ax, ay, az, r_sq, bx, by, bz, 0) CUDA camera free-space capsules.
        [[nodiscard]] virtual const geosun::splat::core::Tensor& camera_free_space_capsules() const {
            static const geosun::splat::core::Tensor empty;
            return empty;
        }
        // Optional fused post-backward fold executed directly inside gsplat's visible_splat_aos_vjp_scatter_kernel.
        virtual bool prepare_fused_post_backward(int /*iter*/, bool /*refining_this_iter*/, size_t /*n*/,
                                                 size_t /*nnz*/, const int32_t* /*vis_gids*/,
                                                 void* /*stream*/, gsplat_lfs::FusedScatterPostBwd& /*out*/) {
            return false;
        }
        virtual void mark_fused_post_backward_applied(int /*iter*/, void* /*stream*/) {}
    };

    class ICheckpointStateAdopter {
    public:
        virtual ~ICheckpointStateAdopter() = default;
        virtual bool has_checkpoint_runtime_state() const noexcept = 0;
        virtual bool can_adopt_checkpoint_state(const IStrategy& source) const noexcept = 0;
        virtual void adopt_checkpoint_state(IStrategy& source) noexcept = 0;

    protected:
        template <typename Strategy>
        static Strategy& checked_checkpoint_source(IStrategy& source) noexcept {
            if (auto* typed_source = dynamic_cast<Strategy*>(&source))
                return *typed_source;
            std::terminate();
        }
    };
} // namespace geosun::splat::training
