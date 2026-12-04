/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "cuda_renderer.hpp"

#include "d3d11_host.hpp"
#include "nav_camera.hpp"

#include "core/logger.hpp"
#include "core/tensor/internal/cuda_stream_context.hpp"
#include "training/components/background_sh.hpp"
#include "training/rasterization/gsplat_rasterizer.hpp"
#include "training/strategies/istrategy.hpp"
#include "training/trainer.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <shared_mutex>

namespace lfs::slim::cuda_kernels {
    void launch_rgb_chw_to_rgba8(
        const float* rgb_chw, uchar4* out_rgba, int width, int height, cudaStream_t stream);
    void launch_rgb_hwc_to_rgba8(
        const float* rgb_hwc, uchar4* out_rgba, int width, int height, cudaStream_t stream);
    void launch_depth_to_turbo_rgba8(
        const float* depth_hw, const float* alpha_hw, uchar4* out_rgba,
        int width, int height, float near_d, float far_d, cudaStream_t stream);
    void launch_normal_chw_to_rgba8(
        const float* normal_chw, const float* alpha_hw, uchar4* out_rgba,
        int width, int height, cudaStream_t stream);
    void launch_alpha_to_rgba8(
        const float* alpha_hw, uchar4* out_rgba, int width, int height, cudaStream_t stream);
    void launch_point_cloud_splat(
        const float* means_xyz,
        const void* colors,
        bool colors_u8,
        int n_points,
        const float* r_w2c,
        const float* t_w2c,
        float fx,
        float fy,
        float cx,
        float cy,
        int width,
        int height,
        int point_radius,
        uint32_t bg_rgba_packed,
        unsigned long long* zbuffer_scratch,
        uchar4* out_rgba,
        cudaStream_t stream);
} // namespace lfs::slim::cuda_kernels

namespace lfs::slim {

    namespace {
        uint8_t floatToU8(const float v) {
            const float c = std::clamp(v, 0.0f, 1.0f);
            return static_cast<uint8_t>(std::lround(c * 255.0f));
        }

        uint32_t packBgRgba(const std::array<float, 3>& rgb) {
            return static_cast<uint32_t>(floatToU8(rgb[0])) |
                   (static_cast<uint32_t>(floatToU8(rgb[1])) << 8) |
                   (static_cast<uint32_t>(floatToU8(rgb[2])) << 16) |
                   (255u << 24);
        }
    } // namespace

    CudaViewportRenderer::~CudaViewportRenderer() {
        shutdown();
    }

    bool CudaViewportRenderer::initialize() {
        if (viewer_stream_ != nullptr)
            return true;
        if (const cudaError_t err = cudaStreamCreateWithFlags(&viewer_stream_, cudaStreamNonBlocking);
            err != cudaSuccess) {
            LOG_ERROR("cudaStreamCreateWithFlags failed: {}", cudaGetErrorString(err));
            viewer_stream_ = nullptr;
            return false;
        }
        return true;
    }

    void CudaViewportRenderer::shutdown() {
        if (viewer_stream_ != nullptr) {
            {
                lfs::core::CUDAStreamGuard guard(viewer_stream_);
                lfs::training::release_gsplat_rasterizer_thread_local_caches();
            }
            cudaStreamSynchronize(viewer_stream_);
        }

        if (d_pc_zbuffer_ != nullptr) {
            cudaFree(d_pc_zbuffer_);
            d_pc_zbuffer_ = nullptr;
            pc_zbuffer_pixels_ = 0;
        }

        cached_pc_ptr_ = nullptr;
        cached_pc_size_ = 0;
        cached_pc_means_cuda_ = lfs::core::Tensor();
        cached_pc_colors_cuda_ = lfs::core::Tensor();
        bg_color_ = lfs::core::Tensor();
        bg_image_ = lfs::core::Tensor();

        if (viewer_stream_ != nullptr) {
            cudaStreamDestroy(viewer_stream_);
            viewer_stream_ = nullptr;
        }
    }

    lfs::core::Camera CudaViewportRenderer::buildCamera(
        const NavCamera& nav,
        const CameraEntry* locked_cam,
        const int width,
        const int height) const {
        auto r_cpu = lfs::core::Tensor::empty({3, 3}, lfs::core::Device::CPU, lfs::core::DataType::Float32);
        auto t_cpu = lfs::core::Tensor::empty({3}, lfs::core::Device::CPU, lfs::core::DataType::Float32);

        const auto w2c = nav.worldToCameraMatrix3x3();
        const auto t_vec = nav.worldToCameraTranslation();
        std::memcpy(r_cpu.ptr<float>(), w2c.data(), 9 * sizeof(float));
        std::memcpy(t_cpu.ptr<float>(), t_vec.data(), 3 * sizeof(float));

        const auto proj = nav.intrinsicsForSize(width, height);

        lfs::core::CameraModelType model_type = lfs::core::CameraModelType::PINHOLE;
        lfs::core::Tensor radial = lfs::core::Tensor::empty({0}, lfs::core::Device::CPU, lfs::core::DataType::Float32);
        lfs::core::Tensor tangential = lfs::core::Tensor::empty({0}, lfs::core::Device::CPU, lfs::core::DataType::Float32);
        int uid = -1;
        std::string name = "viewport";

        float fx = proj.fx;
        float fy = proj.fy;
        float cx = proj.cx;
        float cy = proj.cy;

        // When snapped directly onto a training camera (without manual deviation), preserve distortion/type if non-pinhole.
        if (locked_cam != nullptr && locked_cam->width > 0 && locked_cam->height > 0) {
            uid = locked_cam->uid;
            name = locked_cam->name;
            if (locked_cam->model_type != lfs::core::CameraModelType::PINHOLE &&
                !nav.isGliding()) {
                model_type = locked_cam->model_type;
                const float sx = static_cast<float>(width) / static_cast<float>(locked_cam->width);
                const float sy = static_cast<float>(height) / static_cast<float>(locked_cam->height);
                fx = locked_cam->fx * sx;
                fy = locked_cam->fy * sy;
                cx = locked_cam->cx * sx;
                cy = locked_cam->cy * sy;
                if (!locked_cam->radial.empty()) {
                    radial = lfs::core::Tensor::from_vector(
                        locked_cam->radial, {locked_cam->radial.size()}, lfs::core::Device::CPU);
                }
                if (!locked_cam->tangential.empty()) {
                    tangential = lfs::core::Tensor::from_vector(
                        locked_cam->tangential, {locked_cam->tangential.size()}, lfs::core::Device::CPU);
                }
            }
        }

        lfs::core::Camera cam(
            r_cpu,
            t_cpu,
            fx,
            fy,
            cx,
            cy,
            std::move(radial),
            std::move(tangential),
            model_type,
            name,
            {},
            {},
            width,
            height,
            uid);
        return cam;
    }

    bool CudaViewportRenderer::renderTrainer(
        ID3D11Device* d3d_device,
        CudaD3D11Texture& target,
        lfs::training::Trainer& trainer,
        const NavCamera& nav,
        const CameraEntry* locked_cam,
        const int width,
        const int height,
        const RenderSettings& settings,
        std::string& error_out) {
        if (!viewer_stream_ && !initialize()) {
            error_out = "CUDA viewer stream init failed";
            return false;
        }
        if (width <= 0 || height <= 0)
            return false;
        if (!target.ensureSize(d3d_device, width, height)) {
            error_out = "D3D11/CUDA interop texture resize failed";
            return false;
        }

        bool ok = false;
        {
            std::shared_lock<std::shared_mutex> render_lock(trainer.getRenderMutex());
            std::shared_lock<std::shared_mutex> access_lock(trainer.getModelAccessMutex());
            if (trainer.get_strategy().get_model().size() <= 0) {
                return false;
            }
            trainer.beginModelRead(viewer_stream_);
            ok = renderSplatInternal(
                d3d_device,
                target,
                trainer.get_strategy_mutable().get_model(),
                &trainer,
                nav,
                locked_cam,
                width,
                height,
                settings,
                error_out);
            trainer.endModelRead(viewer_stream_);
        }

        // Synchronize outside both Trainer locks so D3D11 draws completed texture safely.
        if (ok) {
            if (const cudaError_t err = cudaStreamSynchronize(viewer_stream_); err != cudaSuccess) {
                error_out = cudaGetErrorString(err);
                return false;
            }
        }
        return ok;
    }

    bool CudaViewportRenderer::renderStandaloneSplat(
        ID3D11Device* d3d_device,
        CudaD3D11Texture& target,
        lfs::core::SplatData& splat,
        const NavCamera& nav,
        const CameraEntry* locked_cam,
        const int width,
        int height,
        const RenderSettings& settings,
        std::string& error_out) {
        if (!viewer_stream_ && !initialize()) {
            error_out = "CUDA viewer stream init failed";
            return false;
        }
        if (width <= 0 || height <= 0 || splat.size() <= 0)
            return false;
        if (!target.ensureSize(d3d_device, width, height)) {
            error_out = "D3D11/CUDA interop texture resize failed";
            return false;
        }

        const bool ok = renderSplatInternal(
            d3d_device, target, splat, nullptr, nav, locked_cam, width, height, settings, error_out);
        if (ok) {
            if (const cudaError_t err = cudaStreamSynchronize(viewer_stream_); err != cudaSuccess) {
                error_out = cudaGetErrorString(err);
                return false;
            }
        }
        return ok;
    }

    bool CudaViewportRenderer::renderSplatInternal(
        ID3D11Device* /*d3d_device*/,
        CudaD3D11Texture& target,
        lfs::core::SplatData& model,
        const lfs::training::Trainer* trainer,
        const NavCamera& nav,
        const CameraEntry* locked_cam,
        const int width,
        const int height,
        const RenderSettings& settings,
        std::string& error_out) {
        try {
            lfs::core::CUDAStreamGuard guard(viewer_stream_);

            if (!bg_color_.is_valid() || bg_color_.stream() != viewer_stream_ ||
                cached_bg_rgb_ != settings.bg_rgb) {
                bg_color_ = lfs::core::Tensor::from_vector(
                    std::vector<float>{settings.bg_rgb[0], settings.bg_rgb[1], settings.bg_rgb[2]},
                    {3},
                    lfs::core::Device::CUDA);
                if (bg_color_.stream() != viewer_stream_)
                    bg_color_.set_stream(viewer_stream_);
                cached_bg_rgb_ = settings.bg_rgb;
            }

            lfs::core::Camera cam = buildCamera(nav, locked_cam, width, height);

            lfs::core::Tensor sky_bg;
            if (settings.display_mode == DisplayMode::RGB &&
                settings.show_skybox &&
                trainer != nullptr &&
                trainer->getSkybox() != nullptr) {
                const auto* sky = trainer->getSkybox();
                const lfs::core::TensorShape bg_shape{3UL, static_cast<size_t>(height), static_cast<size_t>(width)};
                if (!bg_image_.is_valid() || bg_image_.shape() != bg_shape || bg_image_.stream() != viewer_stream_) {
                    bg_image_ = lfs::core::Tensor::empty(bg_shape, lfs::core::Device::CUDA, lfs::core::DataType::Float32);
                    if (bg_image_.stream() != viewer_stream_)
                        bg_image_.set_stream(viewer_stream_);
                }
                sky->render(cam, bg_image_);
                sky_bg = bg_image_;
            }

            lfs::training::GsplatRenderMode mode = lfs::training::GsplatRenderMode::RGB;
            if (settings.display_mode == DisplayMode::Depth) {
                mode = lfs::training::GsplatRenderMode::RGB_ED;
            } else if (settings.display_mode == DisplayMode::Normal) {
                mode = lfs::training::GsplatRenderMode::RGB_D_N;
            }

            const bool use_sb = settings.enable_sb && model.has_spherical_beta();
            const bool use_gut = settings.use_gut || (cam.camera_model_type() != lfs::core::CameraModelType::PINHOLE);

            lfs::training::RenderOutput out = lfs::training::gsplat_rasterize(
                cam,
                model,
                bg_color_,
                settings.scaling_modifier,
                settings.mip_filter,
                mode,
                use_gut,
                use_sb,
                sky_bg);

            uchar4* dst = target.deviceStagingPtr();
            if (!dst) {
                error_out = "Null CUDA staging pointer";
                return false;
            }

            switch (settings.display_mode) {
            case DisplayMode::RGB: {
                lfs::core::Tensor rgb = out.image;
                if (settings.apply_ppisp && trainer != nullptr && trainer->hasPPISP()) {
                    const int uid = (locked_cam != nullptr && !nav.isGliding()) ? locked_cam->uid : -1;
                    rgb = trainer->applyPPISPForViewport(rgb, uid, {}, trainer->hasPPISPController());
                }
                rgb = rgb.contiguous();
                if (rgb.ndim() == 3 && rgb.shape()[0] == 3) {
                    cuda_kernels::launch_rgb_chw_to_rgba8(
                        rgb.ptr<float>(), dst, width, height, viewer_stream_);
                } else if (rgb.ndim() == 3 && rgb.shape()[2] == 3) {
                    cuda_kernels::launch_rgb_hwc_to_rgba8(
                        rgb.ptr<float>(), dst, width, height, viewer_stream_);
                } else {
                    error_out = "Unexpected RGB tensor shape";
                    return false;
                }
                break;
            }
            case DisplayMode::Depth: {
                if (!out.depth.is_valid()) {
                    error_out = "Depth tensor missing";
                    return false;
                }
                auto depth_c = out.depth.contiguous();
                const float* alpha_ptr = out.alpha.is_valid() ? out.alpha.contiguous().ptr<float>() : nullptr;
                cuda_kernels::launch_depth_to_turbo_rgba8(
                    depth_c.ptr<float>(),
                    alpha_ptr,
                    dst,
                    width,
                    height,
                    settings.depth_near,
                    settings.depth_far,
                    viewer_stream_);
                break;
            }
            case DisplayMode::Normal: {
                if (!out.normal.is_valid()) {
                    error_out = "Normal tensor missing";
                    return false;
                }
                auto norm_c = out.normal.contiguous();
                const float* alpha_ptr = out.alpha.is_valid() ? out.alpha.contiguous().ptr<float>() : nullptr;
                cuda_kernels::launch_normal_chw_to_rgba8(
                    norm_c.ptr<float>(), alpha_ptr, dst, width, height, viewer_stream_);
                break;
            }
            case DisplayMode::Alpha: {
                if (!out.alpha.is_valid()) {
                    error_out = "Alpha tensor missing";
                    return false;
                }
                auto alpha_c = out.alpha.contiguous();
                cuda_kernels::launch_alpha_to_rgba8(
                    alpha_c.ptr<float>(), dst, width, height, viewer_stream_);
                break;
            }
            case DisplayMode::PointCloud:
                return false;
            }

            if (!target.uploadFromStaging(viewer_stream_)) {
                error_out = "D3D11 interop staging upload failed";
                return false;
            }
            return true;
        } catch (const std::exception& ex) {
            error_out = ex.what();
            return false;
        }
    }

    bool CudaViewportRenderer::ensurePointCloudCache(const lfs::core::PointCloud& pc, const size_t hw) {
        if (hw > pc_zbuffer_pixels_) {
            if (d_pc_zbuffer_ != nullptr) {
                cudaFree(d_pc_zbuffer_);
                d_pc_zbuffer_ = nullptr;
            }
            if (const cudaError_t err = cudaMalloc(&d_pc_zbuffer_, hw * sizeof(unsigned long long));
                err != cudaSuccess) {
                LOG_ERROR("cudaMalloc point cloud zbuffer failed: {}", cudaGetErrorString(err));
                pc_zbuffer_pixels_ = 0;
                return false;
            }
            pc_zbuffer_pixels_ = hw;
        }

        if (cached_pc_ptr_ != &pc || cached_pc_size_ != pc.size()) {
            cached_pc_ptr_ = &pc;
            cached_pc_size_ = pc.size();
            cached_pc_means_cuda_ = pc.means.is_valid()
                                        ? pc.means.to(lfs::core::Device::CUDA).contiguous()
                                        : lfs::core::Tensor();
            cached_pc_colors_cuda_ = (pc.colors.is_valid() && pc.colors.numel() > 0)
                                         ? pc.colors.to(lfs::core::Device::CUDA).contiguous()
                                         : lfs::core::Tensor();
        }
        return cached_pc_means_cuda_.is_valid();
    }

    bool CudaViewportRenderer::renderPointCloud(
        ID3D11Device* d3d_device,
        CudaD3D11Texture& target,
        const lfs::core::PointCloud& pc,
        const NavCamera& nav,
        const int width,
        const int height,
        const RenderSettings& settings,
        std::string& error_out) {
        if (!viewer_stream_ && !initialize()) {
            error_out = "CUDA viewer stream init failed";
            return false;
        }
        if (width <= 0 || height <= 0 || pc.size() <= 0)
            return false;
        if (!target.ensureSize(d3d_device, width, height)) {
            error_out = "D3D11/CUDA interop texture resize failed";
            return false;
        }

        try {
            lfs::core::CUDAStreamGuard guard(viewer_stream_);
            const size_t hw = static_cast<size_t>(width) * static_cast<size_t>(height);
            if (!ensurePointCloudCache(pc, hw)) {
                error_out = "Point cloud GPU upload failed";
                return false;
            }

            const auto w2c = nav.worldToCameraMatrix3x3();
            const auto t_vec = nav.worldToCameraTranslation();
            const auto proj = nav.intrinsicsForSize(width, height);

            const void* colors_ptr = nullptr;
            bool colors_u8 = false;
            if (cached_pc_colors_cuda_.is_valid() && cached_pc_colors_cuda_.numel() >= static_cast<size_t>(pc.size()) * 3) {
                colors_u8 = (cached_pc_colors_cuda_.dtype() == lfs::core::DataType::UInt8);
                colors_ptr = colors_u8 ? static_cast<const void*>(cached_pc_colors_cuda_.ptr<uint8_t>())
                                       : static_cast<const void*>(cached_pc_colors_cuda_.ptr<float>());
            }

            cuda_kernels::launch_point_cloud_splat(
                cached_pc_means_cuda_.ptr<float>(),
                colors_ptr,
                colors_u8,
                static_cast<int>(pc.size()),
                w2c.data(),
                t_vec.data(),
                proj.fx,
                proj.fy,
                proj.cx,
                proj.cy,
                width,
                height,
                settings.point_radius,
                packBgRgba(settings.bg_rgb),
                d_pc_zbuffer_,
                target.deviceStagingPtr(),
                viewer_stream_);

            if (!target.uploadFromStaging(viewer_stream_)) {
                error_out = "Point cloud D3D11 upload failed";
                return false;
            }
            if (const cudaError_t err = cudaStreamSynchronize(viewer_stream_); err != cudaSuccess) {
                error_out = cudaGetErrorString(err);
                return false;
            }
            return true;
        } catch (const std::exception& ex) {
            error_out = ex.what();
            return false;
        }
    }

} // namespace lfs::slim
