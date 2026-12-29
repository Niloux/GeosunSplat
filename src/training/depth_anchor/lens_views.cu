/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "lens_priors.hpp"

#include "core/cuda_error.hpp"
#include "training/rasterization/gsplat/Cameras.cuh"

#include <cmath>

namespace geosun::splat::preprocessing {
    namespace {

        constexpr int kThreads = 256;

        [[nodiscard]] unsigned int blocks_for(const size_t count) {
            return static_cast<unsigned int>((count + kThreads - 1) / kThreads);
        }

        template <typename Parameters>
        [[nodiscard]] Parameters lens_parameters(const LensCamera& camera) {
            Parameters p{};
            p.resolution = {static_cast<uint32_t>(camera.width), static_cast<uint32_t>(camera.height)};
            p.shutter_type = ShutterType::GLOBAL;
            return p;
        }

        // Builds the rasterizer's model for the lens once on the host; the fisheye models solve their
        // maximum angle in the constructor.
        template <typename Fn>
        void with_lens_model(const LensCamera& camera, Fn&& fn) {
            const auto& projection = camera.projection;
            switch (projection.model) {
            case CameraModelType::EQUIRECTANGULAR:
                fn(EquirectangularCameraModel(lens_parameters<EquirectangularCameraModel::Parameters>(camera)));
                return;
            case CameraModelType::FISHEYE: {
                auto p = lens_parameters<OpenCVFisheyeCameraModel<>::Parameters>(camera);
                p.focal_length = {camera.fx, camera.fy};
                p.principal_point = {camera.cx, camera.cy};
                for (int i = 0; i < 4; ++i)
                    p.radial_coeffs[i] = projection.radial[i];
                fn(OpenCVFisheyeCameraModel<>(p));
                return;
            }
            case CameraModelType::THIN_PRISM_FISHEYE: {
                auto p = lens_parameters<ThinPrismFisheyeCameraModel<>::Parameters>(camera);
                p.focal_length = {camera.fx, camera.fy};
                p.principal_point = {camera.cx, camera.cy};
                for (int i = 0; i < 4; ++i) {
                    p.radial_coeffs[i] = projection.radial[i];
                    p.thin_prism_coeffs[i] = projection.thin_prism[i];
                }
                fn(ThinPrismFisheyeCameraModel<>(p));
                return;
            }
            default: {
                auto p = lens_parameters<OpenCVPinholeCameraModel<>::Parameters>(camera);
                p.focal_length = {camera.fx, camera.fy};
                p.principal_point = {camera.cx, camera.cy};
                for (int i = 0; i < 6; ++i)
                    p.radial_coeffs[i] = projection.radial[i];
                for (int i = 0; i < 2; ++i)
                    p.tangential_coeffs[i] = projection.tangential[i];
                fn(OpenCVPinholeCameraModel<>(p));
                return;
            }
            }
        }

        template <class Model>
        __device__ bool pixel_ray(const Model& model, const float x, const float y, glm::fvec3& ray) {
            const auto camera_ray = model.image_point_to_camera_ray(glm::fvec2{x, y});
            const float len = glm::length(camera_ray.ray_dir);
            if (!camera_ray.valid_flag || !(len > 0.0f) || !isfinite(len))
                return false;
            ray = camera_ray.ray_dir / len;
            return true;
        }

        template <class Model>
        __global__ void lens_rays_kernel(const Model model, const int width, const size_t count, const float* image_xy, float* rays) {
            const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= count)
                return;
            const float x = image_xy ? image_xy[2 * i] : static_cast<float>(i % width) + 0.5f;
            const float y = image_xy ? image_xy[2 * i + 1] : static_cast<float>(i / width) + 0.5f;
            glm::fvec3 ray;
            const bool valid = pixel_ray(model, x, y, ray);
            for (int c = 0; c < 3; ++c)
                rays[3 * i + c] = valid ? ray[c] : nanf("");
        }

    } // namespace

    void lens_rays_at(const LensCamera& camera, const float* image_xy, const size_t pixels, float* rays, cudaStream_t stream) {
        if (!pixels)
            return;
        with_lens_model(camera, [&](const auto& model) {
            lens_rays_kernel<<<blocks_for(pixels), kThreads, 0, stream>>>(model, camera.width, pixels, image_xy, rays);
        });
        LFS_CUDA_LAUNCH_CHECK(stream, "lens.rays");
    }

} // namespace geosun::splat::preprocessing
