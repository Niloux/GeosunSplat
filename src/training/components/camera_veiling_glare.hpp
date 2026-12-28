/* SPDX-FileCopyrightText: 2026 Geosun
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/tensor.hpp"
#include <iosfwd>
#include <memory>
#include <vector>

namespace geosun::splat::training {

    struct CameraVeilingGlareConfig {
        int height = 32;
        int width = 32;
        double lr = 0.05;
        double beta1 = 0.92;
        double beta2 = 0.99;
        double eps = 1e-6;
        int warmup_steps = 0;
        double final_lr_factor = 0.05;
        float l1_weight = 0.38f;
        float sparsity_tau = 0.06f;
        float tv_weight = 0.04f;
        float tv_eps = 1e-3f;
        float max_val = 1.5f;
    };

    /// Per-physical-camera sparse non-negative additive veiling-glare field.
    /// Absorbs camera-locked optical flare / sensor veiling glare before tone-mapping
    /// while remaining pinned at strictly 0 on clean camera regions via L1 sparsity + projection.
    class CameraVeilingGlare {
    public:
        using Config = CameraVeilingGlareConfig;

        CameraVeilingGlare() = default;
        CameraVeilingGlare(int num_cameras, int total_steps, Config config = {});

        /// Constructs a read-only frozen CameraVeilingGlare from a [N_cam, 3, H, W] CPU Float32 tensor,
        /// allocating zero gradient / optimizer / regularization buffers.
        [[nodiscard]] static std::unique_ptr<CameraVeilingGlare> create_frozen(
            geosun::splat::core::Tensor grid_cpu_f32);

        [[nodiscard]] bool is_frozen() const noexcept { return frozen_; }

        void apply_to(const geosun::splat::core::Tensor& rgb_chw, geosun::splat::core::Tensor& out_chw, int cam_slot) const;
        void apply_in_place(geosun::splat::core::Tensor& rgb_chw, int cam_slot) const;
        void subtract_in_place(geosun::splat::core::Tensor& rgb_chw, int cam_slot) const;
        void backward(const geosun::splat::core::Tensor& grad_rgb_chw, int cam_slot);
        geosun::splat::core::Tensor step_camera(int cam_slot);
        void zero_grad();
        void log_eval_diagnostics() const;

        void serialize(std::ostream& os) const;
        void deserialize(std::istream& is);
        void adopt_checkpoint_state(CameraVeilingGlare& loaded);
        void reset();

        [[nodiscard]] int num_cameras() const noexcept { return num_cameras_; }
        [[nodiscard]] int height() const noexcept { return config_.height; }
        [[nodiscard]] int width() const noexcept { return config_.width; }
        [[nodiscard]] const Config& config() const noexcept { return config_; }
        [[nodiscard]] const std::vector<int>& cam_steps() const noexcept { return cam_steps_; }
        [[nodiscard]] geosun::splat::core::Tensor& grid() noexcept { return grid_; }
        [[nodiscard]] const geosun::splat::core::Tensor& grid() const noexcept { return grid_; }
        [[nodiscard]] geosun::splat::core::Tensor& grad();
        [[nodiscard]] const geosun::splat::core::Tensor& grad() const noexcept { return grad_; }

    private:
        int num_cameras_ = 0;
        int total_steps_ = 0;
        int slice_elems_ = 0;
        Config config_;
        geosun::splat::core::Tensor grid_;
        geosun::splat::core::Tensor grad_;
        geosun::splat::core::Tensor exp_avg_;
        geosun::splat::core::Tensor exp_avg_sq_;
        geosun::splat::core::Tensor reg_loss_buf_;
        std::vector<int> cam_steps_;
        bool frozen_ = false;
    };

} // namespace geosun::splat::training
