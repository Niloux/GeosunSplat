/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/camera.hpp"
#include "core/point_cloud.hpp"
#include "core/splat_data.hpp"
#include "core/tensor.hpp"

#include <cuda_runtime.h>
#include <d3d11.h>

#include <array>
#include <cstdint>
#include <string>

namespace lfs::training {
    class Trainer;
}

namespace lfs::slim {

    class CudaD3D11Texture;
    class NavCamera;
    struct CameraEntry;

    enum class DisplayMode : int {
        RGB = 0,
        Depth = 1,
        Normal = 2,
        Alpha = 3,
        PointCloud = 4,
    };

    struct RenderSettings {
        DisplayMode display_mode = DisplayMode::RGB;
        std::array<float, 3> bg_rgb{0.067f, 0.071f, 0.078f};
        bool show_skybox = true;
        bool apply_ppisp = true;
        bool use_gut = false;
        bool enable_sb = true;
        bool mip_filter = false;
        float scaling_modifier = 1.0f;
        float depth_near = 0.2f;
        float depth_far = 35.0f;
        int point_radius = 1;
        bool show_frustums = true;
        bool show_cropbox = true;
    };

    class CudaViewportRenderer {
    public:
        CudaViewportRenderer() = default;
        ~CudaViewportRenderer();

        CudaViewportRenderer(const CudaViewportRenderer&) = delete;
        CudaViewportRenderer& operator=(const CudaViewportRenderer&) = delete;

        bool initialize();
        void shutdown();

        // Render live training model using Trainer's stream/mutex handshake.
        bool renderTrainer(
            ID3D11Device* d3d_device,
            CudaD3D11Texture& target,
            lfs::training::Trainer& trainer,
            const NavCamera& nav,
            const CameraEntry* locked_cam,
            int width,
            int height,
            const RenderSettings& settings,
            std::string& error_out);

        // Render standalone SplatData (e.g., PLY/SOG/Checkpoint viewer).
        bool renderStandaloneSplat(
            ID3D11Device* d3d_device,
            CudaD3D11Texture& target,
            lfs::core::SplatData& splat,
            const NavCamera& nav,
            const CameraEntry* locked_cam,
            int width,
            int height,
            const RenderSettings& settings,
            std::string& error_out);

        // Render initial or standalone PointCloud via CUDA z-buffer projection.
        bool renderPointCloud(
            ID3D11Device* d3d_device,
            CudaD3D11Texture& target,
            const lfs::core::PointCloud& pc,
            const NavCamera& nav,
            int width,
            int height,
            const RenderSettings& settings,
            std::string& error_out);

        cudaStream_t stream() const noexcept { return viewer_stream_; }

    private:
        bool renderSplatInternal(
            ID3D11Device* d3d_device,
            CudaD3D11Texture& target,
            lfs::core::SplatData& model,
            const lfs::training::Trainer* trainer,
            const NavCamera& nav,
            const CameraEntry* locked_cam,
            int width,
            int height,
            const RenderSettings& settings,
            std::string& error_out);

        lfs::core::Camera buildCamera(
            const NavCamera& nav,
            const CameraEntry* locked_cam,
            int width,
            int height) const;

        bool ensurePointCloudCache(const lfs::core::PointCloud& pc, size_t hw);

        cudaStream_t viewer_stream_ = nullptr;
        lfs::core::Tensor bg_color_;
        lfs::core::Tensor bg_image_;
        std::array<float, 3> cached_bg_rgb_{-1.0f, -1.0f, -1.0f};

        unsigned long long* d_pc_zbuffer_ = nullptr;
        size_t pc_zbuffer_pixels_ = 0;

        // Cached GPU copy of point cloud for fast viewport orbit without repeated H2D copies.
        const lfs::core::PointCloud* cached_pc_ptr_ = nullptr;
        int64_t cached_pc_size_ = 0;
        lfs::core::Tensor cached_pc_means_cuda_;
        lfs::core::Tensor cached_pc_colors_cuda_;
    };

} // namespace lfs::slim
