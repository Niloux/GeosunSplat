/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/skybox_sh_snapshot.hpp"
#include "core/tensor.hpp"

#include <array>
#include <cstdint>
#include <iosfwd>
#include <memory>
#include <vector>

namespace geosun::splat::core {
    class Camera;
}

namespace geosun::splat::training {

    struct BackgroundSHConfig {
        float lr_dc = 0.005f;
        float lr_rest = 0.0015f;
        float beta1 = 0.9f;
        float beta2 = 0.999f;
        float eps = 1e-8f;
        // Convex regularizers folded into the Adam step: anchor to c_init, spherical Laplacian,
        // 64-sample 4pi positivity floor, and soft lower-cap neutral anchor.
        float lambda_anc = 1.0e-4f;
        float lambda_lap = 2.0e-5f;
        float lambda_floor = 5.0e-3f;
        float floor_min = 0.05f;
        float lambda_lower_soft = 5.0e-5f;
        float lower_target = 0.20f;
        // Optional residual cubemap on top of SH3 (0 disables cubemap).
        int cubemap_res = 64;
        float lr_cubemap = 0.003f;
        float lambda_cube_l2 = 0.01f;
        float lambda_cube_lap = 0.08f;
    };

    struct BackgroundSHMask {
        geosun::splat::core::Tensor mask; // [H, W] or [1, H, W]: Float32 in [0, 1] or UInt8
        bool segment_and_ignore = false;
    };

    enum class SkyPriorMaskMode : std::uint8_t {
        None = 0,
        SegmentAndIgnore = 1,
        Segment = 2,
    };

    struct ParallaxViewInput {
        std::array<double, 9> rotation_w2c{};
        std::array<double, 3> cam_center{};
        double fx = 0.0;
        double fy = 0.0;
        double cx = 0.0;
        double cy = 0.0;
        int model = 0; // geosun::splat::core::CameraModelType
        int width = 0;
        int height = 0;
        std::array<double, 6> radial{};
        std::array<double, 4> tangential{};
        bool has_distortion = false;
        std::array<double, 3> rolling_shutter_rot{};
        bool has_rolling_shutter = false;
        bool rolling_shutter_rows = true;
        std::vector<float> rgb_hwc;   // [height * width * 3] float32 in [0, 1]
        std::vector<uint8_t> mask_u8; // optional [height * width] SegmentAndIgnore mask
    };

    struct ParallaxFitSummary {
        int views_used = 0;
        int stage1_bins = 0;
        int stage2_bins = 0;
        float stage1_sky_fraction = 0.0f;
        float stage2_sky_fraction = 0.0f;
        bool closed_scene = true;
        bool has_transition_mask_band = false;
    };

    // Real spherical-harmonics skybox up to degree 3 (16 RGB coefficients) fitted with Adam.
    class BackgroundSH {
    public:
        static constexpr int kMaxDegree = 3;

        struct DecodedRecord {
            int degree = kMaxDegree;
            std::int64_t step = 0;
            geosun::splat::core::Tensor values_cpu; // [3, K, 3] CPU Float32 contiguous
            geosun::splat::core::Tensor c_init_cpu; // [K, 3] CPU Float32 contiguous
            std::array<float, 3> up_axis{0.0f, -1.0f, 0.0f};
            int cubemap_res = 0;
            geosun::splat::core::Tensor cubemap_values_cpu; // [3, 6, R, R, 3] CPU Float32 contiguous when cubemap_res > 0
            geosun::splat::core::Tensor sky_support_cpu;    // [32, 64] CPU UInt8 contiguous when available
        };

        struct State {
            int degree = kMaxDegree;
            std::int64_t step = 0;
            geosun::splat::core::Tensor values;   // [3, K, 3] CUDA: coeffs, exp_avg, exp_avg_sq
            geosun::splat::core::Tensor grad;     // [K, 3] CUDA
            geosun::splat::core::Tensor c_init;   // [K, 3] CUDA warm-start anchor
            geosun::splat::core::Tensor y_sphere; // [64, K] CUDA uniform 4pi Fibonacci SH basis
            std::array<float, 3> up_axis{0.0f, -1.0f, 0.0f};
            bool closed_black = false;
            int cubemap_res = 0;
            geosun::splat::core::Tensor cubemap_values; // [3, 6, R, R, 3] CUDA when cubemap_res > 0
            geosun::splat::core::Tensor sky_support;    // [32, 64] CUDA UInt8 directional sky-support mask
        };

        explicit BackgroundSH(int degree = kMaxDegree, BackgroundSHConfig config = {});

        struct SkyboxSnapshotGpuCache {
            std::uint64_t revision = 0;
            int degree = 0;
            int cubemap_res = 0;
            geosun::splat::core::Tensor coeffs_gpu;
            geosun::splat::core::Tensor cubemap_gpu;
        };

        static void render_snapshot(const geosun::splat::core::SkyboxSHSnapshot& snapshot,
                                    const geosun::splat::core::Camera& camera,
                                    SkyboxSnapshotGpuCache& cache,
                                    geosun::splat::core::Tensor& out);

        ParallaxFitSummary fit_parallax_prior(const std::vector<std::shared_ptr<geosun::splat::core::Camera>>& cameras,
                                              SkyPriorMaskMode mask_mode = SkyPriorMaskMode::None,
                                              bool use_alpha_as_mask = false,
                                              bool invert_masks = false,
                                              float mask_threshold = 0.5f,
                                              bool allow_closed_without_sky_mask = true);
        ParallaxFitSummary fit_parallax_prior_from_views(const std::vector<ParallaxViewInput>& views,
                                                         bool allow_closed_without_sky_mask = true);

        void render(const geosun::splat::core::Camera& camera, geosun::splat::core::Tensor& out,
                    const BackgroundSHMask* mask = nullptr,
                    const geosun::splat::core::Tensor& kept_background = {}) const;

        void build_lower_hemisphere_solid_mask(const geosun::splat::core::Camera& camera,
                                               const BackgroundSHMask& mask,
                                               geosun::splat::core::Tensor& out,
                                               float max_el_sin = -0.05f) const;

        void backward(const geosun::splat::core::Camera& camera, const geosun::splat::core::Tensor& grad_image,
                      const geosun::splat::core::Tensor& alpha, const BackgroundSHMask* mask = nullptr);

        void backward_segment_and_ignore(const geosun::splat::core::Camera& camera, const geosun::splat::core::Tensor& gt_image,
                                         const geosun::splat::core::Tensor& mask, float sky_photo_weight = 1.0f,
                                         int erode_radius = 0, bool segment_and_ignore = true);

        void step();
        void zero_grad();
        void reset();

        [[nodiscard]] int degree() const noexcept { return degree_; }
        [[nodiscard]] int num_coeffs() const noexcept { return (degree_ + 1) * (degree_ + 1); }
        [[nodiscard]] std::int64_t step_count() const noexcept { return step_; }
        [[nodiscard]] const BackgroundSHConfig& config() const noexcept { return config_; }
        [[nodiscard]] const geosun::splat::core::Tensor& values() const noexcept { return values_; }
        [[nodiscard]] const geosun::splat::core::Tensor& grad() const noexcept { return grad_; }
        [[nodiscard]] const geosun::splat::core::Tensor& c_init() const noexcept { return c_init_; }
        [[nodiscard]] const geosun::splat::core::Tensor& y_sphere() const noexcept { return y_sphere_; }
        [[nodiscard]] const std::array<float, 3>& up_axis() const noexcept { return up_axis_; }
        [[nodiscard]] bool is_closed_black() const noexcept { return closed_black_; }
        [[nodiscard]] int cubemap_res() const noexcept { return cubemap_res_; }
        [[nodiscard]] const geosun::splat::core::Tensor& cubemap_values() const noexcept { return cubemap_values_; }
        [[nodiscard]] const geosun::splat::core::Tensor& cubemap_grad() const noexcept { return cubemap_grad_; }
        [[nodiscard]] const geosun::splat::core::Tensor& sky_support() const noexcept { return sky_support_; }
        [[nodiscard]] std::array<float, 3> sky_frame_e1() const noexcept;
        [[nodiscard]] std::array<float, 3> sky_frame_e2() const noexcept;
        void set_sky_support_mask(const std::vector<uint8_t>& grid);

        [[nodiscard]] std::vector<float> coefficient_values() const;
        void set_coefficient_values(const std::vector<float>& coefficients);
        void set_prior_anchor(const std::vector<float>& c_init, const std::array<float, 3>& up_axis);
        [[nodiscard]] std::vector<float> cubemap_residual_values() const;
        void set_cubemap_residual_values(const std::vector<float>& residuals);

        void serialize(std::ostream& os) const;
        [[nodiscard]] static DecodedRecord deserialize_record(std::istream& is);
        [[nodiscard]] static State state_from_record(DecodedRecord&& record);
        [[nodiscard]] static State deserialize(std::istream& is);
        void adopt(State&& state) noexcept;

    private:
        int degree_ = kMaxDegree;
        std::int64_t step_ = 0;
        BackgroundSHConfig config_{};
        geosun::splat::core::Tensor values_;
        geosun::splat::core::Tensor grad_;
        geosun::splat::core::Tensor c_init_;
        geosun::splat::core::Tensor y_sphere_;
        std::array<float, 3> up_axis_{0.0f, -1.0f, 0.0f};
        bool closed_black_ = false;
        int cubemap_res_ = 0;
        geosun::splat::core::Tensor cubemap_values_;
        geosun::splat::core::Tensor cubemap_grad_;
        geosun::splat::core::Tensor sky_support_;
        geosun::splat::core::Tensor sky_obs_count_;
        std::uint64_t sky_obs_total_pixels_ = 0;
        bool has_sky_obs_gate_ = false;
    };

} // namespace geosun::splat::training
