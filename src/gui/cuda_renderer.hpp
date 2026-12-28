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
#include "io/loaders/rad_loader.hpp"
#include "training/components/background_sh.hpp"

#include <cuda_runtime.h>
#include <d3d11.h>

#include <array>
#include <chrono>
#include <cstdint>
#include <filesystem>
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
        PointCloud = 4,
        Rings = 5,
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
        float scaling_modifier = 1.0f;
        float ring_width = 0.05f;
        float vfov_deg = 60.0f;
        float fisheye_fov_deg = 160.0f;
        float depth_near = 0.2f;
        float depth_far = 35.0f;
        PointCloudSource point_cloud_source = PointCloudSource::Gaussians;
        int point_radius = 1;
        bool show_frustums = true;
        bool show_cropbox = true;
        bool show_partition_blocks = true;
        bool show_partition_halo = false;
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
        float flip_mean = 0.0f;
        float flip_p95 = 0.0f;
        bool has_flip = false;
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
        geosun::splat::core::Tensor flip_error_hw_cuda;
        geosun::splat::core::Tensor flip_rgb_u8_chw_cuda;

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
            flip_error_hw_cuda = geosun::splat::core::Tensor();
            flip_rgb_u8_chw_cuda = geosun::splat::core::Tensor();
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
            flip_mean = 0.0f;
            flip_p95 = 0.0f;
            has_flip = false;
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

        size_t gpuMemoryBytes() const noexcept {
            const auto tex_bytes = [](const CudaD3D11Texture& t) noexcept {
                return t.cudaStagingBytes() + t.d3dTextureBytes();
            };
            const auto tensor_bytes = [](const geosun::splat::core::Tensor& t) noexcept -> size_t {
                return (t.is_valid() && t.device() == geosun::splat::core::Device::CUDA) ? t.bytes() : 0u;
            };
            return tensor_bytes(gt_chw_cuda) + tensor_bytes(gt_depth_hw_cuda) +
                   tensor_bytes(gt_normal_chw_cuda) + tensor_bytes(gt_warped_chw_cuda) +
                   tensor_bytes(mask_warped_hw_cuda) + tensor_bytes(gt_depth_warped_hw_cuda) +
                   tensor_bytes(gt_normal_warped_chw_cuda) + tensor_bytes(render_chw_cuda) +
                   tensor_bytes(mask_hw_cuda) + tensor_bytes(depth_hw_cuda) +
                   tensor_bytes(normal_chw_cuda) + tensor_bytes(alpha_hw_cuda) +
                   tensor_bytes(flip_error_hw_cuda) + tensor_bytes(flip_rgb_u8_chw_cuda) +
                   tex_bytes(tex_gt) + tex_bytes(tex_gt_depth) + tex_bytes(tex_gt_normal) +
                   tex_bytes(tex_render) + tex_bytes(tex_depth) + tex_bytes(tex_normal) +
                   tex_bytes(tex_error);
        }
    };

    struct ViewerGpuMemory {
        size_t point_cloud_bytes = 0;
        size_t rad_pool_bytes = 0;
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

        // Render standalone SplatData (e.g., PLY/SOG/RAD/Checkpoint viewer).
        // When `skip_if_rad_unchanged` is true and the active .rad LoD cut did not change on a valid
        // target texture, sets `*out_skipped = true` and returns without redundant GPU rasterization.
        bool renderStandaloneSplat(
            ID3D11Device* d3d_device,
            CudaD3D11Texture& target,
            geosun::splat::core::SplatData& splat,
            const NavCamera& nav,
            const CameraEntry* locked_cam,
            int width,
            int height,
            const RenderSettings& settings,
            std::string& error_out,
            bool skip_if_rad_unchanged = false,
            bool* out_skipped = nullptr);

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
            std::string& error_out,
            bool use_flip_error = false);

        // Re-tint GT, Render, Error, Depth, and Normal textures when mask display mode changes without re-rasterizing.
        bool reapplyMaskOverlay(
            ID3D11Device* d3d_device,
            CompareCapture& cap,
            int mask_show_mode,
            float error_gain,
            float depth_near,
            float depth_far,
            std::string& error_out,
            bool use_flip_error = false);

        // Recompute Error Heatmap texture only when gain/mode changes without re-rasterizing.
        bool recomputeErrorHeatmap(
            ID3D11Device* d3d_device,
            CompareCapture& cap,
            float error_gain,
            int mask_show_mode,
            std::string& error_out,
            bool use_flip_error = false);

        cudaStream_t stream() const noexcept { return viewer_stream_; }
        double lastGpuRenderMs() const noexcept { return last_gpu_render_ms_; }
        bool hasPendingRadStreaming() const noexcept { return rad_streamer_.has_pending_uploads(); }
        void invalidatePointCloudCache() noexcept;
        void releaseRadPool(geosun::splat::core::SplatData* detach_splat = nullptr) noexcept;
        ViewerGpuMemory gpuMemoryBreakdown() const noexcept;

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
        cudaEvent_t ev_gpu_start_ = nullptr;
        cudaEvent_t ev_gpu_end_ = nullptr;
        bool gpu_timing_active_ = false;
        double last_gpu_render_ms_ = 0.0;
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
        geosun::splat::io::RadLodStreamer rad_streamer_;
        std::chrono::steady_clock::time_point rad_last_stat_check_{};
        std::filesystem::path rad_failed_bind_path_;
        std::chrono::steady_clock::time_point rad_failed_bind_until_{};
    };

} // namespace geosun::splat::gui
