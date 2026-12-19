/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "d3d11_host.hpp"

#include "core/camera.hpp"
#include "core/parameters.hpp"
#include "core/point_cloud.hpp"
#include "core/splat_data.hpp"
#include "core/tensor.hpp"
#include "training/components/background_sh.hpp"

#include <cuda_runtime.h>
#include <d3d11.h>

#include <array>
#include <cstdint>
#include <string>

namespace geosun::splat::training {
    class Trainer;
    struct LasPriorSidecar;
}

namespace geosun::splat::gui {

    class NavCamera;
    struct CameraEntry;

    enum class ViewportLensMode : int {
        Pinhole = 0,
        MatchCamera = 1,
        Fisheye = 2,
        Equirectangular = 3,
    };

    enum class DisplayMode : int {
        RGB = 0,
        Depth = 1,
        Normal = 2,
        Alpha = 3,
        Rings = 4,
        PointCloud = 5,
    };

    enum class PointCloudSource : int {
        Gaussians = 0,
        Initial = 1,
    };

    struct RenderSettings {
        DisplayMode display_mode = DisplayMode::RGB;
        ViewportLensMode lens_mode = ViewportLensMode::Pinhole;
        std::array<float, 3> bg_rgb{0.043f, 0.047f, 0.059f};
        bool show_skybox = true;
        bool apply_ppisp = true;
        bool use_gut = true;
        bool enable_sb = true;
        bool mip_filter = false;
        float scaling_modifier = 1.0f;
        float ring_width = 0.05f;
        float vfov_deg = 90.0f;
        float fisheye_fov_deg = 160.0f;
        float depth_near = 0.2f;
        float depth_far = 35.0f;
        PointCloudSource point_cloud_source = PointCloudSource::Gaussians;
        int point_radius = 1;
        bool show_frustums = true;
        bool show_cropbox = true;
    };

    struct CompareCapture {
        CudaD3D11Texture tex_gt;
        CudaD3D11Texture tex_gt_depth;
        CudaD3D11Texture tex_gt_normal;
        CudaD3D11Texture tex_render;
        CudaD3D11Texture tex_depth;
        CudaD3D11Texture tex_normal;
        CudaD3D11Texture tex_error;

        bool valid = false;
        bool has_render = false;
        bool has_gt_depth = false;
        bool has_gt_depth_metric = false;
        bool has_gt_normal = false;
        bool gt_depth_loaded = false;
        bool gt_normal_loaded = false;
        bool has_mask = false;
        bool mask_three_band = false;
        bool calib_warp_applied = false;
        int width = 0;
        int height = 0;
        float psnr = 0.0f;
        float mae_l1 = 0.0f;
        float gt_depth_min_m = 0.0f;
        float gt_depth_max_m = 0.0f;
        float depth_vis_near = 0.2f;
        float depth_vis_far = 35.0f;
        int captured_uid = -1;
        int captured_iter = -1;
        int captured_resize_factor = 0;
        int captured_max_width = 0;
        int captured_mask_mode = -1;
        bool captured_invert_masks = false;
        float captured_mask_threshold = 0.5f;

        geosun::splat::core::Tensor gt_chw_cuda;
        geosun::splat::core::Tensor gt_depth_hw_cuda;
        geosun::splat::core::Tensor gt_normal_chw_cuda;
        geosun::splat::core::Tensor gt_warped_chw_cuda;
        geosun::splat::core::Tensor mask_warped_hw_cuda;
        geosun::splat::core::Tensor gt_depth_warped_hw_cuda;
        geosun::splat::core::Tensor gt_normal_warped_chw_cuda;
        geosun::splat::core::Tensor render_chw_cuda;
        geosun::splat::core::Tensor mask_hw_cuda;
        geosun::splat::core::Tensor depth_hw_cuda;
        geosun::splat::core::Tensor normal_chw_cuda;
        geosun::splat::core::Tensor alpha_hw_cuda;

        void reset() {
            tex_gt.reset();
            tex_gt_depth.reset();
            tex_gt_normal.reset();
            tex_render.reset();
            tex_depth.reset();
            tex_normal.reset();
            tex_error.reset();
            gt_chw_cuda = geosun::splat::core::Tensor();
            gt_depth_hw_cuda = geosun::splat::core::Tensor();
            gt_normal_chw_cuda = geosun::splat::core::Tensor();
            gt_warped_chw_cuda = geosun::splat::core::Tensor();
            mask_warped_hw_cuda = geosun::splat::core::Tensor();
            gt_depth_warped_hw_cuda = geosun::splat::core::Tensor();
            gt_normal_warped_chw_cuda = geosun::splat::core::Tensor();
            render_chw_cuda = geosun::splat::core::Tensor();
            mask_hw_cuda = geosun::splat::core::Tensor();
            depth_hw_cuda = geosun::splat::core::Tensor();
            normal_chw_cuda = geosun::splat::core::Tensor();
            alpha_hw_cuda = geosun::splat::core::Tensor();
            valid = false;
            has_render = false;
            has_gt_depth = false;
            has_gt_depth_metric = false;
            has_gt_normal = false;
            gt_depth_loaded = false;
            gt_normal_loaded = false;
            has_mask = false;
            mask_three_band = false;
            calib_warp_applied = false;
            width = 0;
            height = 0;
            psnr = 0.0f;
            mae_l1 = 0.0f;
            gt_depth_min_m = 0.0f;
            gt_depth_max_m = 0.0f;
            depth_vis_near = 0.2f;
            depth_vis_far = 35.0f;
            captured_uid = -1;
            captured_iter = -1;
            captured_resize_factor = 0;
            captured_max_width = 0;
            captured_mask_mode = -1;
            captured_invert_masks = false;
            captured_mask_threshold = 0.5f;
        }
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
            geosun::splat::training::Trainer& trainer,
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
            geosun::splat::core::SplatData& splat,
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
            const geosun::splat::core::PointCloud& pc,
            const NavCamera& nav,
            int width,
            int height,
            const RenderSettings& settings,
            std::string& error_out,
            const CameraEntry* locked_cam = nullptr);

        // Render GT / Render / Depth / Normal / Error / Mask textures for ImageCompare.
        // mask_show_mode: 0 = Dim excluded pixels, 1 = Unmarked raw RGB, 2 = Hide excluded pixels.
        bool renderCameraCompare(
            ID3D11Device* d3d_device,
            CompareCapture& out,
            geosun::splat::core::Camera& gt_cam,
            geosun::splat::training::Trainer* trainer,
            geosun::splat::core::SplatData* standalone_splat,
            const geosun::splat::core::param::DatasetConfig& ds,
            const geosun::splat::core::param::OptimizationParameters& opt,
            const geosun::splat::training::LasPriorSidecar* prior_sidecar,
            const RenderSettings& settings,
            float error_gain,
            int mask_show_mode,
            bool apply_calib_warp,
            bool reload_gt,
            bool want_gt_depth,
            bool want_gt_normal,
            std::string& error_out);

        // Re-tint GT, Render, Error, Depth, and Normal textures when mask display mode changes without re-rasterizing.
        bool reapplyMaskOverlay(
            ID3D11Device* d3d_device,
            CompareCapture& cap,
            int mask_show_mode,
            float error_gain,
            float depth_near,
            float depth_far,
            std::string& error_out);

        // Recompute Error Heatmap texture only when gain changes without re-rasterizing.
        bool recomputeErrorHeatmap(
            ID3D11Device* d3d_device,
            CompareCapture& cap,
            float error_gain,
            int mask_show_mode,
            std::string& error_out);

        cudaStream_t stream() const noexcept { return viewer_stream_; }

    private:
        bool renderSplatInternal(
            ID3D11Device* d3d_device,
            CudaD3D11Texture& target,
            geosun::splat::core::SplatData& model,
            const geosun::splat::training::Trainer* trainer,
            const NavCamera& nav,
            const CameraEntry* locked_cam,
            int width,
            int height,
            const RenderSettings& settings,
            std::string& error_out);

        geosun::splat::core::Camera buildCamera(
            const NavCamera& nav,
            const CameraEntry* locked_cam,
            int width,
            int height,
            const RenderSettings& settings) const;

        bool ensurePointCloudZBuffer(size_t hw);
        bool ensurePointCloudCache(const geosun::splat::core::PointCloud& pc, size_t hw);
        bool renderSplatPointCloudInternal(
            CudaD3D11Texture& target,
            const geosun::splat::core::SplatData& model,
            const NavCamera& nav,
            const CameraEntry* locked_cam,
            int width,
            int height,
            const RenderSettings& settings,
            std::string& error_out);

        cudaStream_t viewer_stream_ = nullptr;
        geosun::splat::core::Tensor bg_color_;
        geosun::splat::core::Tensor bg_image_;
        geosun::splat::training::BackgroundSH::SkyboxSnapshotGpuCache skybox_cache_;
        std::array<float, 3> cached_bg_rgb_{-1.0f, -1.0f, -1.0f};

        unsigned long long* d_pc_zbuffer_ = nullptr;
        size_t pc_zbuffer_pixels_ = 0;

        // Cached GPU copy of point cloud for fast viewport orbit without repeated H2D copies.
        const geosun::splat::core::PointCloud* cached_pc_ptr_ = nullptr;
        int64_t cached_pc_size_ = 0;
        geosun::splat::core::Tensor cached_pc_means_cuda_;
        geosun::splat::core::Tensor cached_pc_colors_cuda_;
    };

} // namespace geosun::splat::gui
