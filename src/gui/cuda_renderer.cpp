/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "cuda_renderer.hpp"

#include "d3d11_host.hpp"
#include "nav_camera.hpp"

#include "core/cuda_error_typed.hpp"
#include "core/image_io.hpp"
#include "core/image_loader.hpp"
#include "core/logger.hpp"
#include "core/native_fs.hpp"
#include "core/normal_prior_rotation.hpp"
#include "core/path_utils.hpp"
#include "core/cuda/lanczos_resize/lanczos_resize.hpp"
#include "core/cuda/mask_normalization.hpp"
#include "core/tensor/internal/cuda_stream_context.hpp"
#include "core/tensor/internal/memory_pool.hpp"
#include "training/components/background_sh.hpp"
#include "training/components/calibration_correction.hpp"
#include "training/kernels/mask_preprocess.hpp"
#include "training/las_prior_sidecar.hpp"
#include "training/metrics/flip.cuh"
#include "training/metrics/metrics.hpp"
#include "training/rasterization/gsplat_rasterizer.hpp"
#include "training/strategies/istrategy.hpp"
#include "training/trainer.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <shared_mutex>

namespace geosun::splat::gui::cuda_kernels {
    void launch_rgb_chw_to_rgba8(
        const float* rgb_chw, uchar4* out_rgba, int width, int height, cudaStream_t stream);
    void launch_rgb_hwc_to_rgba8(
        const float* rgb_hwc, uchar4* out_rgba, int width, int height, cudaStream_t stream);
    void launch_depth_to_turbo_rgba8(
        const float* depth_hw, const float* alpha_hw, const float* mask_hw, uchar4* out_rgba,
        int width, int height, float near_d, float far_d, int mask_show_mode, bool three_band, cudaStream_t stream);
    void launch_normal_chw_to_rgba8(
        const float* normal_chw, const float* alpha_hw, const float* mask_hw, uchar4* out_rgba,
        int width, int height, int mask_show_mode, bool three_band, cudaStream_t stream);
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
        int proj_mode,
        uint32_t bg_rgba_packed,
        unsigned long long* zbuffer_scratch,
        uchar4* out_rgba,
        cudaStream_t stream);
    void launch_gaussian_point_cloud_splat(
        const float* means_xyz,
        const float* sh0_rgb,
        const float* opacity_raw,
        const uint8_t* deleted_mask,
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
        int proj_mode,
        uint32_t bg_rgba_packed,
        unsigned long long* zbuffer_scratch,
        uchar4* out_rgba,
        cudaStream_t stream);
    void launch_error_heatmap_rgba8(
        const float* render_chw, const float* gt_chw, const float* mask_hw, uchar4* out_rgba,
        int width, int height, float gain, int mask_show_mode, bool three_band, cudaStream_t stream);
    void launch_mask_to_rgba8(
        const float* mask_hw, const float* gt_chw, uchar4* out_rgba,
        int width, int height, bool three_band, cudaStream_t stream);
    void launch_rgb_masked_to_rgba8(
        const float* rgb_chw, const float* mask_hw, uchar4* out_rgba,
        int width, int height, int mask_show_mode, bool three_band, cudaStream_t stream);
    void launch_u8_chw_masked_to_rgba8(
        const uint8_t* rgb_chw, const float* mask_hw, uchar4* out_rgba,
        int width, int height, int mask_show_mode, bool three_band, cudaStream_t stream);
} // namespace geosun::splat::gui::cuda_kernels

namespace geosun::splat::gui {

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

        geosun::splat::core::Tensor ensureCudaFloat32Contiguous(const geosun::splat::core::Tensor& src) {
            if (!src.is_valid() || src.dtype() != geosun::splat::core::DataType::Float32)
                return {};
            geosun::splat::core::Tensor t = src;
            if (t.device() != geosun::splat::core::Device::CUDA)
                t = t.to(geosun::splat::core::Device::CUDA);
            if (!t.is_contiguous())
                t = t.contiguous();
            return t;
        }

        bool updateFlipCache(
            CompareCapture& cap,
            const geosun::splat::core::Tensor& gt_chw,
            const geosun::splat::core::Tensor& mask_hw,
            cudaStream_t stream) {
            if (!cap.has_render || !cap.render_chw_cuda.is_valid() || !gt_chw.is_valid())
                return false;
            if (!cap.flip_error_hw_cuda.is_valid() || !cap.flip_rgb_u8_chw_cuda.is_valid()) {
                const auto ref = gt_chw.clamp(0.0f, 1.0f).contiguous();
                const auto test = cap.render_chw_cuda.clamp(0.0f, 1.0f).contiguous();
                cap.flip_error_hw_cuda = geosun::splat::training::flip_error_map(
                    ref, test, geosun::splat::training::FLIP_DEFAULT_PIXELS_PER_DEGREE, stream);
                cap.flip_rgb_u8_chw_cuda = geosun::splat::training::flip_error_image(
                    cap.flip_error_hw_cuda, stream);

                const auto err_cpu = cap.flip_error_hw_cuda.to(geosun::splat::core::Device::CPU).contiguous();
                const float* e_ptr = err_cpu.ptr<float>();
                const size_t n = err_cpu.numel();
                std::vector<float> mask_vals;
                const float* m_ptr = nullptr;
                if (mask_hw.is_valid() && mask_hw.numel() == n) {
                    const auto m_cpu = mask_hw.to(geosun::splat::core::Device::CPU).contiguous();
                    mask_vals.assign(m_cpu.ptr<float>(), m_cpu.ptr<float>() + n);
                    m_ptr = mask_vals.data();
                }
                const float thresh =
                    cap.mask_three_band ? geosun::splat::training::kernels::kMaskInBoxKeepMin : 0.5f;
                std::vector<float> samples;
                samples.reserve(std::min<size_t>(n, 65536));
                const size_t stride = std::max<size_t>(1, n / 65536);
                double sum = 0.0;
                size_t count = 0;
                for (size_t i = 0; i < n; ++i) {
                    if (m_ptr && (cap.mask_three_band ? (m_ptr[i] <= thresh) : (m_ptr[i] < thresh)))
                        continue;
                    const float v = e_ptr[i];
                    if (!std::isfinite(v))
                        continue;
                    sum += static_cast<double>(v);
                    ++count;
                    if (i % stride == 0)
                        samples.push_back(v);
                }
                if (count > 0) {
                    cap.flip_mean = static_cast<float>(sum / static_cast<double>(count));
                    if (!samples.empty()) {
                        const size_t k = std::min(samples.size() - 1, (samples.size() * 95) / 100);
                        std::nth_element(samples.begin(), samples.begin() + k, samples.end());
                        cap.flip_p95 = samples[k];
                    } else {
                        cap.flip_p95 = cap.flip_mean;
                    }
                    cap.has_flip = true;
                } else {
                    cap.flip_mean = 0.0f;
                    cap.flip_p95 = 0.0f;
                    cap.has_flip = false;
                }
            }
            return cap.flip_rgb_u8_chw_cuda.is_valid();
        }

        void encodeErrorHeatmapToStaging(
            CompareCapture& cap,
            const geosun::splat::core::Tensor& gt_chw,
            const geosun::splat::core::Tensor& mask_hw,
            float error_gain,
            int mask_show_mode,
            bool use_flip_error,
            cudaStream_t stream) {
            const float* m_ptr = mask_hw.is_valid() ? mask_hw.ptr<float>() : nullptr;
            if (use_flip_error && updateFlipCache(cap, gt_chw, mask_hw, stream)) {
                cuda_kernels::launch_u8_chw_masked_to_rgba8(
                    cap.flip_rgb_u8_chw_cuda.ptr<uint8_t>(),
                    m_ptr,
                    cap.tex_error.deviceStagingPtr(),
                    cap.width,
                    cap.height,
                    mask_show_mode,
                    cap.mask_three_band,
                    stream);
                return;
            }
            cuda_kernels::launch_error_heatmap_rgba8(
                cap.render_chw_cuda.ptr<float>(),
                gt_chw.ptr<float>(),
                m_ptr,
                cap.tex_error.deviceStagingPtr(),
                cap.width,
                cap.height,
                error_gain,
                mask_show_mode,
                cap.mask_three_band,
                stream);
        }

        void computeUniformCameraIntrinsics(
            const CameraEntry& cam,
            const int width,
            const int height,
            float& fx,
            float& fy,
            float& cx,
            float& cy) {
            const float sx = static_cast<float>(width) / static_cast<float>(cam.width);
            const float sy = static_cast<float>(height) / static_cast<float>(cam.height);
            const float s = std::min(sx, sy);
            fx = cam.fx * s;
            fy = cam.fy * s;
            cx = 0.5f * static_cast<float>(width) + (cam.cx - 0.5f * static_cast<float>(cam.width)) * s;
            cy = 0.5f * static_cast<float>(height) + (cam.cy - 0.5f * static_cast<float>(cam.height)) * s;
        }

        struct ViewportProjection {
            geosun::splat::core::CameraModelType model_type = geosun::splat::core::CameraModelType::PINHOLE;
            float fx = 0.0f;
            float fy = 0.0f;
            float cx = 0.0f;
            float cy = 0.0f;
            int point_proj_mode = 0; // 0: pinhole, 1: equidistant fisheye, 2: equirectangular
            bool matched_camera = false;
        };

        ViewportProjection computeViewportProjection(
            const NavCamera& nav,
            const CameraEntry* locked_cam,
            const int width,
            const int height,
            const RenderSettings& settings) {
            ViewportProjection out{};
            if (settings.lens_mode == ViewportLensMode::MatchCamera &&
                locked_cam != nullptr && locked_cam->width > 0 && locked_cam->height > 0 &&
                !nav.isGliding()) {
                out.model_type = locked_cam->model_type;
                out.matched_camera = true;
                computeUniformCameraIntrinsics(*locked_cam, width, height, out.fx, out.fy, out.cx, out.cy);
                if (out.model_type == geosun::splat::core::CameraModelType::EQUIRECTANGULAR) {
                    out.fx = static_cast<float>(width);
                    out.fy = static_cast<float>(height);
                    out.point_proj_mode = 2;
                } else if (out.model_type == geosun::splat::core::CameraModelType::FISHEYE ||
                           out.model_type == geosun::splat::core::CameraModelType::THIN_PRISM_FISHEYE) {
                    out.point_proj_mode = 1;
                } else {
                    out.point_proj_mode = 0;
                }
                return out;
            }
            if (settings.lens_mode == ViewportLensMode::Fisheye) {
                constexpr float kPi = 3.14159265358979323846f;
                const float fov_rad = std::clamp(settings.fisheye_fov_deg, 60.0f, 300.0f) * (kPi / 180.0f);
                const float f = (0.5f * static_cast<float>(width)) / std::max(0.5f * fov_rad, 1e-4f);
                out.model_type = geosun::splat::core::CameraModelType::FISHEYE;
                out.fx = f;
                out.fy = f;
                out.cx = 0.5f * static_cast<float>(width);
                out.cy = 0.5f * static_cast<float>(height);
                out.point_proj_mode = 1;
                return out;
            }
            if (settings.lens_mode == ViewportLensMode::Equirectangular) {
                out.model_type = geosun::splat::core::CameraModelType::EQUIRECTANGULAR;
                out.fx = static_cast<float>(width);
                out.fy = static_cast<float>(height);
                out.cx = 0.5f * static_cast<float>(width);
                out.cy = 0.5f * static_cast<float>(height);
                out.point_proj_mode = 2;
                return out;
            }

            const auto proj = nav.intrinsicsForSize(width, height);
            out.model_type = geosun::splat::core::CameraModelType::PINHOLE;
            out.fx = proj.fx;
            out.fy = proj.fy;
            out.cx = proj.cx;
            out.cy = proj.cy;
            out.point_proj_mode = 0;
            return out;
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
        if (cudaEventCreate(&ev_gpu_start_) != cudaSuccess) {
            ev_gpu_start_ = nullptr;
            (void)cudaGetLastError();
        }
        if (cudaEventCreate(&ev_gpu_end_) != cudaSuccess) {
            ev_gpu_end_ = nullptr;
            (void)cudaGetLastError();
        }
        gpu_timing_active_ = false;
        last_gpu_render_ms_ = 0.0;
        return true;
    }

    void CudaViewportRenderer::invalidatePointCloudCache() noexcept {
        cached_pc_ptr_ = nullptr;
        cached_pc_size_ = 0;
        cached_pc_means_cuda_ = geosun::splat::core::Tensor();
        cached_pc_colors_cuda_ = geosun::splat::core::Tensor();
        rad_streamer_.reset();
    }

    void CudaViewportRenderer::releaseRadPool(geosun::splat::core::SplatData* const detach_splat) noexcept {
        if (viewer_stream_ != nullptr) {
            (void)cudaStreamSynchronize(viewer_stream_);
            (void)cudaGetLastError();
        }
        if (detach_splat != nullptr) {
            rad_streamer_.detach_from_splat(*detach_splat);
        }
        rad_streamer_.reset();
        rad_last_stat_check_ = {};
        rad_failed_bind_path_.clear();
        rad_failed_bind_until_ = {};
        try {
            geosun::splat::core::Tensor::trim_memory_pool();
        } catch (...) {
        }
    }

    ViewerGpuMemory CudaViewportRenderer::gpuMemoryBreakdown() const noexcept {
        ViewerGpuMemory out{};
        size_t bytes = (d_pc_zbuffer_ != nullptr) ? (pc_zbuffer_pixels_ * sizeof(unsigned long long)) : 0u;
        if (cached_pc_means_cuda_.is_valid() && cached_pc_means_cuda_.device() == geosun::splat::core::Device::CUDA)
            bytes += cached_pc_means_cuda_.bytes();
        if (cached_pc_colors_cuda_.is_valid() && cached_pc_colors_cuda_.device() == geosun::splat::core::Device::CUDA)
            bytes += cached_pc_colors_cuda_.bytes();
        out.point_cloud_bytes = bytes;
        out.rad_pool_bytes = rad_streamer_.stats().vram_pool_bytes;
        return out;
    }

    void CudaViewportRenderer::shutdown() {
        if (viewer_stream_ != nullptr) {
            {
                geosun::splat::core::CUDAStreamGuard guard(viewer_stream_);
                geosun::splat::training::release_gsplat_rasterizer_thread_local_caches();
            }
            cudaStreamSynchronize(viewer_stream_);
        }

        if (ev_gpu_start_ != nullptr) {
            cudaEventDestroy(ev_gpu_start_);
            ev_gpu_start_ = nullptr;
        }
        if (ev_gpu_end_ != nullptr) {
            cudaEventDestroy(ev_gpu_end_);
            ev_gpu_end_ = nullptr;
        }
        gpu_timing_active_ = false;
        last_gpu_render_ms_ = 0.0;

        if (d_pc_zbuffer_ != nullptr) {
            cudaFree(d_pc_zbuffer_);
            d_pc_zbuffer_ = nullptr;
            pc_zbuffer_pixels_ = 0;
        }

        invalidatePointCloudCache();
        bg_color_ = geosun::splat::core::Tensor();
        bg_image_ = geosun::splat::core::Tensor();
        skybox_cache_ = {};

        if (viewer_stream_ != nullptr) {
            if (auto* pool = geosun::splat::core::try_live_cuda_memory_pool()) {
                pool->release_stream(viewer_stream_);
            } else {
                LFS_CUDA_LOG_TEARDOWN(
                    cudaStreamSynchronize(viewer_stream_), viewer_stream_,
                    "viewer renderer: synchronize viewer stream");
            }
            LFS_CUDA_LOG_STREAM_DESTROY(viewer_stream_, "viewer renderer: destroy viewer stream");
            viewer_stream_ = nullptr;
        }
    }

    geosun::splat::core::Camera CudaViewportRenderer::buildCamera(
        const NavCamera& nav,
        const CameraEntry* locked_cam,
        const int width,
        const int height,
        const RenderSettings& settings) const {
        auto r_cpu = geosun::splat::core::Tensor::empty({3, 3}, geosun::splat::core::Device::CPU, geosun::splat::core::DataType::Float32);
        auto t_cpu = geosun::splat::core::Tensor::empty({3}, geosun::splat::core::Device::CPU, geosun::splat::core::DataType::Float32);

        const auto w2c = nav.worldToCameraMatrix3x3();
        const auto t_vec = nav.worldToCameraTranslation();
        std::memcpy(r_cpu.ptr<float>(), w2c.data(), 9 * sizeof(float));
        std::memcpy(t_cpu.ptr<float>(), t_vec.data(), 3 * sizeof(float));

        const ViewportProjection vp = computeViewportProjection(nav, locked_cam, width, height, settings);
        geosun::splat::core::Tensor radial = geosun::splat::core::Tensor::empty({0}, geosun::splat::core::Device::CPU, geosun::splat::core::DataType::Float32);
        geosun::splat::core::Tensor tangential = geosun::splat::core::Tensor::empty({0}, geosun::splat::core::Device::CPU, geosun::splat::core::DataType::Float32);
        int uid = -1;
        std::string name = "viewport";

        if (locked_cam != nullptr) {
            uid = locked_cam->uid;
            name = locked_cam->name;
            if (vp.matched_camera) {
                if (!locked_cam->radial.empty()) {
                    radial = geosun::splat::core::Tensor::from_vector(
                        locked_cam->radial, {locked_cam->radial.size()}, geosun::splat::core::Device::CPU);
                }
                if (!locked_cam->tangential.empty()) {
                    tangential = geosun::splat::core::Tensor::from_vector(
                        locked_cam->tangential, {locked_cam->tangential.size()}, geosun::splat::core::Device::CPU);
                }
            }
        }

        geosun::splat::core::Camera cam(
            r_cpu,
            t_cpu,
            vp.fx,
            vp.fy,
            vp.cx,
            vp.cy,
            std::move(radial),
            std::move(tangential),
            vp.model_type,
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
        geosun::splat::training::Trainer& trainer,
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
        const bool record_timing = (ev_gpu_start_ != nullptr && ev_gpu_end_ != nullptr);
        {
            std::shared_lock<std::shared_mutex> render_lock(trainer.getRenderMutex());
            std::shared_lock<std::shared_mutex> access_lock(trainer.getModelAccessMutex());
            if (trainer.get_strategy().get_model().size() <= 0) {
                return false;
            }
            trainer.beginModelRead(viewer_stream_);
            if (record_timing) {
                cudaEventRecord(ev_gpu_start_, viewer_stream_);
            }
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
            if (ok && record_timing) {
                cudaEventRecord(ev_gpu_end_, viewer_stream_);
                gpu_timing_active_ = true;
            }
            trainer.endModelRead(viewer_stream_);
        }

        // Upload pinned D2H staging -> D3D11 and synchronize outside both Trainer locks.
        if (ok) {
            if (!target.uploadFromStaging(viewer_stream_)) {
                error_out = "D3D11 interop staging upload failed";
                return false;
            }
            if (gpu_timing_active_) {
                float ms = 0.0f;
                if (cudaEventElapsedTime(&ms, ev_gpu_start_, ev_gpu_end_) == cudaSuccess && std::isfinite(ms)) {
                    last_gpu_render_ms_ = static_cast<double>(ms);
                }
                gpu_timing_active_ = false;
            }
        }
        return ok;
    }

    bool CudaViewportRenderer::renderStandaloneSplat(
        ID3D11Device* d3d_device,
        CudaD3D11Texture& target,
        geosun::splat::core::SplatData& splat,
        const NavCamera& nav,
        const CameraEntry* locked_cam,
        const int width,
        int height,
        const RenderSettings& settings,
        std::string& error_out,
        const bool skip_if_rad_unchanged,
        bool* const out_skipped) {
        if (out_skipped != nullptr) {
            *out_skipped = false;
        }
        if (!viewer_stream_ && !initialize()) {
            error_out = "CUDA viewer stream init failed";
            return false;
        }
        if (width <= 0 || height <= 0 || splat.size() <= 0)
            return false;
        const bool target_was_ready = target.valid() && target.width() == width && target.height() == height;
        if (!target.ensureSize(d3d_device, width, height)) {
            error_out = "D3D11/CUDA interop texture resize failed";
            return false;
        }

        // View-dependent streaming LoD update for out-of-core `.rad` models (VRAM-adaptive page pool + LRU eviction).
        bool rad_cut_changed = false;
        if (splat.lod_tree && splat.lod_tree->rad_source.valid()) {
            geosun::splat::core::CUDAStreamGuard guard(viewer_stream_);
            const auto& rad_path = splat.lod_tree->rad_source.path;
            const auto now = std::chrono::steady_clock::now();
            bool need_bind = !rad_streamer_.is_bound_to_path(rad_path);
            if (!need_bind && (now - rad_last_stat_check_) >= std::chrono::seconds(1)) {
                rad_last_stat_check_ = now;
                need_bind = !rad_streamer_.is_bound_to(rad_path);
            }
            if (need_bind) {
                const bool in_backoff = (rad_path == rad_failed_bind_path_) && (now < rad_failed_bind_until_);
                if (!in_backoff) {
                    geosun::splat::io::RadStreamerConfig rcfg{};
                    size_t free_b = 0;
                    size_t total_b = 0;
                    if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && total_b > 0) {
                        const double total_gib = static_cast<double>(total_b) / (1024.0 * 1024.0 * 1024.0);
                        if (total_gib > 20.0) {
                            rcfg.max_resident_pages = 192u; // ~1.35 GiB pool+active on 24 GB+ GPUs
                            rcfg.max_uploads_per_frame = 8u;
                            rcfg.target_pixel_error = 1.0f;
                        } else if (total_gib > 14.0) {
                            rcfg.max_resident_pages = 128u; // ~0.90 GiB pool+active on 16 GB GPUs
                            rcfg.max_uploads_per_frame = 8u;
                            rcfg.target_pixel_error = 1.15f;
                        } else if (total_gib > 9.5) {
                            rcfg.max_resident_pages = 96u;  // ~0.68 GiB pool+active on 12 GB GPUs
                            rcfg.max_uploads_per_frame = 6u;
                            rcfg.target_pixel_error = 1.3f;
                        } else {
                            rcfg.max_resident_pages = 64u;  // ~0.45 GiB pool+active on 8 GB GPUs
                            rcfg.max_uploads_per_frame = 6u;
                            rcfg.target_pixel_error = 1.5f;
                        }
                    }
                    rcfg.async_decode = true;
                    rad_streamer_.set_config(rcfg);
                    if (const auto b = rad_streamer_.bind(rad_path); !b) {
                        rad_failed_bind_path_ = rad_path;
                        rad_failed_bind_until_ = now + std::chrono::seconds(2);
                        LOG_WARN("RAD LoD streamer bind failed ({}); rendering Chunk 0 fallback", b.error());
                    } else {
                        rad_last_stat_check_ = now;
                        rad_failed_bind_path_.clear();
                        rad_failed_bind_until_ = {};
                    }
                }
            }
            if (rad_streamer_.is_bound_to_path(rad_path)) {
                const ViewportProjection vp = computeViewportProjection(nav, locked_cam, width, height, settings);
                const auto w2c = nav.worldToCameraMatrix3x3();
                const glm::dvec3 cam_pos(nav.position());
                const glm::dvec3 cam_right(w2c[0], w2c[1], w2c[2]);
                const glm::dvec3 cam_up(-w2c[3], -w2c[4], -w2c[5]);
                const glm::dvec3 cam_fwd(w2c[6], w2c[7], w2c[8]);
                const float focal_px = std::max(1.0f, std::max(vp.fx, vp.fy));
                float cos_half_fov = -1.0f;
                geosun::splat::io::RadViewFrustum frustum{};
                const geosun::splat::io::RadViewFrustum* frustum_ptr = nullptr;
                if (vp.model_type == geosun::splat::core::CameraModelType::PINHOLE && vp.fx > 1.0f && vp.fy > 1.0f) {
                    const double half_diag = 0.5 * std::hypot(static_cast<double>(width), static_cast<double>(height));
                    cos_half_fov = static_cast<float>(std::cos(std::atan2(half_diag, static_cast<double>(vp.fy))));
                    frustum.cam_right = cam_right;
                    frustum.cam_up = cam_up;
                    frustum.tan_half_fov_x = 0.5f * static_cast<float>(width) / vp.fx;
                    frustum.tan_half_fov_y = 0.5f * static_cast<float>(height) / vp.fy;
                    frustum_ptr = &frustum;
                }
                if (const auto upd = rad_streamer_.update_for_view(
                        splat, cam_pos, cam_fwd, focal_px, cos_half_fov, viewer_stream_, frustum_ptr);
                    !upd) {
                    LOG_WARN("RAD LoD streamer update failed: {}", upd.error());
                } else {
                    rad_cut_changed = *upd;
                }
            }
        } else {
            rad_streamer_.reset();
            rad_last_stat_check_ = {};
            rad_failed_bind_path_.clear();
            rad_failed_bind_until_ = {};
        }

        if (skip_if_rad_unchanged && !rad_cut_changed && target_was_ready) {
            if (out_skipped != nullptr) {
                *out_skipped = true;
            }
            return true;
        }

        const bool record_timing = (ev_gpu_start_ != nullptr && ev_gpu_end_ != nullptr);
        if (record_timing) {
            cudaEventRecord(ev_gpu_start_, viewer_stream_);
        }
        const bool ok = renderSplatInternal(
            d3d_device, target, splat, nullptr, nav, locked_cam, width, height, settings, error_out);
        if (ok && record_timing) {
            cudaEventRecord(ev_gpu_end_, viewer_stream_);
            gpu_timing_active_ = true;
        }
        if (ok) {
            if (!target.uploadFromStaging(viewer_stream_)) {
                error_out = "D3D11 interop staging upload failed";
                return false;
            }
            if (gpu_timing_active_) {
                float ms = 0.0f;
                if (cudaEventElapsedTime(&ms, ev_gpu_start_, ev_gpu_end_) == cudaSuccess && std::isfinite(ms)) {
                    last_gpu_render_ms_ = static_cast<double>(ms);
                }
                gpu_timing_active_ = false;
            }
        }
        return ok;
    }

    bool CudaViewportRenderer::renderSplatInternal(
        ID3D11Device* /*d3d_device*/,
        CudaD3D11Texture& target,
        geosun::splat::core::SplatData& model,
        const geosun::splat::training::Trainer* trainer,
        const NavCamera& nav,
        const CameraEntry* locked_cam,
        const int width,
        const int height,
        const RenderSettings& settings,
        std::string& error_out) {
        try {
            geosun::splat::core::CUDAStreamGuard guard(viewer_stream_);

            if (settings.display_mode == DisplayMode::PointCloud) {
                return renderSplatPointCloudInternal(
                    target, model, nav, locked_cam, width, height, settings, error_out);
            }

            if (!bg_color_.is_valid() || bg_color_.stream() != viewer_stream_ ||
                cached_bg_rgb_ != settings.bg_rgb) {
                bg_color_ = geosun::splat::core::Tensor::from_vector(
                    std::vector<float>{settings.bg_rgb[0], settings.bg_rgb[1], settings.bg_rgb[2]},
                    {3},
                    geosun::splat::core::Device::CUDA);
                if (bg_color_.stream() != viewer_stream_)
                    bg_color_.set_stream(viewer_stream_);
                cached_bg_rgb_ = settings.bg_rgb;
            }

            geosun::splat::core::Camera cam = buildCamera(nav, locked_cam, width, height, settings);

            geosun::splat::core::Tensor sky_bg;
            if ((settings.display_mode == DisplayMode::RGB ||
                 settings.display_mode == DisplayMode::Rings) &&
                settings.show_skybox &&
                trainer != nullptr) {
                if (const auto sky_snap = trainer->skybox_snapshot()) {
                    geosun::splat::training::BackgroundSH::render_snapshot(*sky_snap, cam, skybox_cache_, bg_image_);
                    sky_bg = bg_image_;
                }
            }

            geosun::splat::training::GsplatRenderMode mode = geosun::splat::training::GsplatRenderMode::RGB;
            if (settings.display_mode == DisplayMode::Depth) {
                mode = geosun::splat::training::GsplatRenderMode::RGB_ED;
            } else if (settings.display_mode == DisplayMode::Normal) {
                mode = geosun::splat::training::GsplatRenderMode::RGB_D_N;
            }

            const bool use_sb = settings.enable_sb && model.has_spherical_beta();
            const float ring_width =
                (settings.display_mode == DisplayMode::Rings) ? std::max(settings.ring_width, 1e-4f) : 0.0f;

            // Reuse training's valid chunk AABB snapshot read-only under shared model lock;
            // standalone viewer exclusively owns the model and builds chunk AABB once.
            const auto chunk_cull_mode =
                (trainer == nullptr)
                    ? geosun::splat::training::ChunkCullMode::BuildIfMissing
                    : geosun::splat::training::ChunkCullMode::ReadOnly;

            geosun::splat::training::RenderOutput out = geosun::splat::training::gsplat_rasterize(
                cam,
                model,
                bg_color_,
                settings.scaling_modifier,
                mode,
                true,
                use_sb,
                sky_bg,
                ring_width,
                chunk_cull_mode);

            uchar4* dst = target.deviceStagingPtr();
            if (!dst) {
                error_out = "Null CUDA staging pointer";
                return false;
            }

            switch (settings.display_mode) {
            case DisplayMode::RGB:
            case DisplayMode::Rings: {
                geosun::splat::core::Tensor rgb = out.image;
                if (settings.apply_ppisp && trainer != nullptr && trainer->hasPPISP()) {
                    const int uid = (locked_cam != nullptr && !nav.isGliding()) ? locked_cam->uid : -1;
                    rgb = trainer->applyPPISPForViewport(rgb, uid);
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
                    nullptr,
                    dst,
                    width,
                    height,
                    settings.depth_near,
                    settings.depth_far,
                    1,
                    false,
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
                    norm_c.ptr<float>(), alpha_ptr, nullptr, dst, width, height, 1, false, viewer_stream_);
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

            return true;
        } catch (const std::exception& ex) {
            error_out = ex.what();
            return false;
        }
    }

    bool CudaViewportRenderer::ensurePointCloudZBuffer(const size_t hw) {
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
        return d_pc_zbuffer_ != nullptr;
    }

    bool CudaViewportRenderer::ensurePointCloudCache(const geosun::splat::core::PointCloud& pc, const size_t hw) {
        if (!ensurePointCloudZBuffer(hw))
            return false;

        if (cached_pc_ptr_ != &pc || cached_pc_size_ != pc.size()) {
            cached_pc_ptr_ = &pc;
            cached_pc_size_ = pc.size();
            cached_pc_means_cuda_ = pc.means.is_valid()
                                        ? pc.means.to(geosun::splat::core::Device::CUDA).contiguous()
                                        : geosun::splat::core::Tensor();
            cached_pc_colors_cuda_ = (pc.colors.is_valid() && pc.colors.numel() > 0)
                                         ? pc.colors.to(geosun::splat::core::Device::CUDA).contiguous()
                                         : geosun::splat::core::Tensor();
        }
        return cached_pc_means_cuda_.is_valid();
    }

    bool CudaViewportRenderer::renderSplatPointCloudInternal(
        CudaD3D11Texture& target,
        const geosun::splat::core::SplatData& model,
        const NavCamera& nav,
        const CameraEntry* locked_cam,
        const int width,
        const int height,
        const RenderSettings& settings,
        std::string& error_out) {
        const int64_t n = static_cast<int64_t>(model.size());
        if (n <= 0 || !model.means().is_valid()) {
            error_out = "Gaussian means missing";
            return false;
        }

        const geosun::splat::core::Tensor means = ensureCudaFloat32Contiguous(model.means());
        if (!means.is_valid() || means.numel() < static_cast<size_t>(n) * 3) {
            error_out = "Gaussian means CUDA layout invalid";
            return false;
        }

        const size_t hw = static_cast<size_t>(width) * static_cast<size_t>(height);
        if (!ensurePointCloudZBuffer(hw)) {
            error_out = "Point cloud zbuffer allocation failed";
            return false;
        }
        uchar4* dst = target.deviceStagingPtr();
        if (!dst) {
            error_out = "Null CUDA staging pointer";
            return false;
        }

        geosun::splat::core::Tensor sh0 = ensureCudaFloat32Contiguous(model.sh0());
        const float* sh0_ptr =
            (sh0.is_valid() && sh0.numel() >= static_cast<size_t>(n) * 3) ? sh0.ptr<float>() : nullptr;

        geosun::splat::core::Tensor opacity = ensureCudaFloat32Contiguous(model.opacity_raw());
        const float* opacity_ptr =
            (opacity.is_valid() && opacity.numel() >= static_cast<size_t>(n)) ? opacity.ptr<float>() : nullptr;

        const uint8_t* deleted_ptr = model.deleted_mask_matches_size()
                                         ? reinterpret_cast<const uint8_t*>(model.deleted().ptr<bool>())
                                         : nullptr;

        const auto w2c = nav.worldToCameraMatrix3x3();
        const auto t_vec = nav.worldToCameraTranslation();
        const ViewportProjection vp = computeViewportProjection(nav, locked_cam, width, height, settings);

        cuda_kernels::launch_gaussian_point_cloud_splat(
            means.ptr<float>(),
            sh0_ptr,
            opacity_ptr,
            deleted_ptr,
            static_cast<int>(n),
            w2c.data(),
            t_vec.data(),
            vp.fx,
            vp.fy,
            vp.cx,
            vp.cy,
            width,
            height,
            settings.point_radius,
            vp.point_proj_mode,
            packBgRgba(settings.bg_rgb),
            d_pc_zbuffer_,
            dst,
            viewer_stream_);

        return true;
    }

    bool CudaViewportRenderer::renderPointCloud(
        ID3D11Device* d3d_device,
        CudaD3D11Texture& target,
        const geosun::splat::core::PointCloud& pc,
        const NavCamera& nav,
        const int width,
        const int height,
        const RenderSettings& settings,
        std::string& error_out,
        const CameraEntry* locked_cam) {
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
            geosun::splat::core::CUDAStreamGuard guard(viewer_stream_);
            const size_t hw = static_cast<size_t>(width) * static_cast<size_t>(height);
            if (!ensurePointCloudCache(pc, hw)) {
                error_out = "Point cloud GPU upload failed";
                return false;
            }
            uchar4* dst = target.deviceStagingPtr();
            if (!dst) {
                error_out = "Null CUDA staging pointer";
                return false;
            }

            const auto w2c = nav.worldToCameraMatrix3x3();
            const auto t_vec = nav.worldToCameraTranslation();
            const ViewportProjection vp = computeViewportProjection(nav, locked_cam, width, height, settings);

            const void* colors_ptr = nullptr;
            bool colors_u8 = false;
            if (cached_pc_colors_cuda_.is_valid() && cached_pc_colors_cuda_.numel() >= static_cast<size_t>(pc.size()) * 3) {
                colors_u8 = (cached_pc_colors_cuda_.dtype() == geosun::splat::core::DataType::UInt8);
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
                vp.fx,
                vp.fy,
                vp.cx,
                vp.cy,
                width,
                height,
                settings.point_radius,
                vp.point_proj_mode,
                packBgRgba(settings.bg_rgb),
                d_pc_zbuffer_,
                dst,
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

    bool CudaViewportRenderer::renderCameraCompare(
        ID3D11Device* d3d_device,
        CompareCapture& out,
        geosun::splat::core::Camera& gt_cam,
        geosun::splat::training::Trainer* trainer,
        geosun::splat::core::SplatData* standalone_splat,
        const geosun::splat::core::param::DatasetConfig& ds,
        const geosun::splat::core::param::OptimizationParameters& opt,
        const geosun::splat::training::LasPriorSidecar* prior_sidecar,
        const RenderSettings& settings,
        const float error_gain,
        const int mask_show_mode,
        const bool apply_calib_warp,
        const bool reload_gt,
        const bool want_gt_depth,
        const bool want_gt_normal,
        std::string& error_out,
        const bool use_flip_error) {
        if (!d3d_device || (!viewer_stream_ && !initialize())) {
            error_out = "CUDA viewer stream init failed";
            return false;
        }

        try {
            const int max_w = std::min(ds.max_width > 0 ? ds.max_width : 1600, 1600);
            const int opt_mask_mode = static_cast<int>(opt.mask_mode);
            const bool need_gt =
                reload_gt ||
                !out.gt_chw_cuda.is_valid() ||
                out.captured_uid != gt_cam.uid() ||
                out.captured_resize_factor != ds.resize_factor ||
                out.captured_max_width != max_w ||
                out.captured_mask_mode != opt_mask_mode ||
                out.captured_invert_masks != opt.invert_masks ||
                out.captured_mask_threshold != opt.mask_threshold;

            if (need_gt) {
                // Invalidate previous frame state first so a failed load never leaves stale GT visible.
                out.valid = false;
                out.has_render = false;
                out.calib_warp_applied = false;
                out.captured_uid = -1;
                out.has_mask = false;
                out.mask_three_band = false;
                out.has_gt_depth = false;
                out.has_gt_depth_metric = false;
                out.has_gt_normal = false;
                out.gt_depth_loaded = false;
                out.gt_normal_loaded = false;
                out.gt_depth_min_m = 0.0f;
                out.gt_depth_max_m = 0.0f;
                out.gt_chw_cuda = geosun::splat::core::Tensor();
                out.mask_hw_cuda = geosun::splat::core::Tensor();
                out.gt_depth_hw_cuda = geosun::splat::core::Tensor();
                out.gt_normal_chw_cuda = geosun::splat::core::Tensor();
                out.gt_warped_chw_cuda = geosun::splat::core::Tensor();
                out.mask_warped_hw_cuda = geosun::splat::core::Tensor();
                out.gt_depth_warped_hw_cuda = geosun::splat::core::Tensor();
                out.gt_normal_warped_chw_cuda = geosun::splat::core::Tensor();
                out.render_chw_cuda = geosun::splat::core::Tensor();
                out.depth_hw_cuda = geosun::splat::core::Tensor();
                out.normal_chw_cuda = geosun::splat::core::Tensor();
                out.alpha_hw_cuda = geosun::splat::core::Tensor();
                out.flip_error_hw_cuda = geosun::splat::core::Tensor();
                out.flip_rgb_u8_chw_cuda = geosun::splat::core::Tensor();
                out.has_flip = false;
                out.flip_mean = 0.0f;
                out.flip_p95 = 0.0f;

                if (!gt_cam.has_image() || gt_cam.image_path().empty()) {
                    error_out = "GT image path is missing";
                    return false;
                }

                geosun::splat::core::CUDAStreamGuard guard(viewer_stream_);
                geosun::splat::core::Tensor gt_img = geosun::splat::core::load_image_cached(geosun::splat::core::ImageLoadParams{
                    .path = gt_cam.image_path(),
                    .resize_factor = ds.resize_factor,
                    .max_width = max_w,
                    .stream = viewer_stream_,
                    .output_uint8 = false,
                    .skip_blob_cache = true});
                if (gt_img.device() != geosun::splat::core::Device::CUDA) {
                    gt_img = gt_img.to(geosun::splat::core::Device::CUDA, viewer_stream_);
                } else if (gt_img.stream() != viewer_stream_) {
                    gt_img = gt_img.clone();
                }
                if (gt_img.dtype() == geosun::splat::core::DataType::UInt8) {
                    gt_img = gt_img.to(geosun::splat::core::DataType::Float32) / 255.0f;
                } else if (gt_img.dtype() != geosun::splat::core::DataType::Float32) {
                    gt_img = gt_img.to(geosun::splat::core::DataType::Float32);
                }
                gt_img = gt_img.contiguous();
                if (gt_img.ndim() != 3 || gt_img.shape()[0] != 3) {
                    error_out = "GT image tensor must be [3, H, W]";
                    return false;
                }
                const int h = static_cast<int>(gt_img.shape()[1]);
                const int w = static_cast<int>(gt_img.shape()[2]);
                if (w <= 0 || h <= 0) {
                    error_out = "Invalid GT image dimensions";
                    return false;
                }

                out.gt_chw_cuda = gt_img;
                out.width = w;
                out.height = h;
                out.captured_uid = gt_cam.uid();
                out.captured_resize_factor = ds.resize_factor;
                out.captured_max_width = max_w;
                out.captured_mask_mode = opt_mask_mode;
                out.captured_invert_masks = opt.invert_masks;
                out.captured_mask_threshold = opt.mask_threshold;

                // Load mask on viewer_stream_ directly without mutating gt_cam caches or stream.
                const bool has_mem_mask = gt_cam.has_in_memory_mask();
                const auto mask_path = gt_cam.mask_path();
                std::error_code mask_ec;
                const bool has_file_mask =
                    !has_mem_mask && !mask_path.empty() && geosun::splat::core::native_fs::exists(mask_path, mask_ec);
                if (has_mem_mask || has_file_mask) {
                    const bool is_seg_ignore = (opt.mask_mode == geosun::splat::core::param::MaskMode::SegmentAndIgnore);
                    geosun::splat::core::Tensor mask;
                    if (has_mem_mask) {
                        mask = gt_cam.raw_mask_tensor();
                    } else {
                        mask = geosun::splat::core::load_image_cached(geosun::splat::core::ImageLoadParams{
                            .path = mask_path,
                            .resize_factor = ds.resize_factor,
                            .max_width = max_w,
                            .stream = viewer_stream_,
                            .output_uint8 = false,
                            .skip_blob_cache = true,
                            .mask_grayscale = true,
                            .mask_nearest = is_seg_ignore});
                    }
                    if (mask.is_valid()) {
                        if (mask.device() != geosun::splat::core::Device::CUDA) {
                            mask = mask.to(geosun::splat::core::Device::CUDA, viewer_stream_);
                        } else if (mask.stream() != viewer_stream_) {
                            mask = mask.clone();
                        }
                        if (mask.dtype() == geosun::splat::core::DataType::UInt8) {
                            mask = geosun::splat::core::cuda::normalize_mask_bytes(mask);
                        } else if (mask.dtype() != geosun::splat::core::DataType::Float32) {
                            mask = mask.to(geosun::splat::core::DataType::Float32);
                        }
                        if (mask.ndim() == 3 && mask.shape()[0] == 1) {
                            mask = mask.squeeze(0);
                        } else if (mask.ndim() == 3 && mask.shape()[2] == 1) {
                            mask = mask.squeeze(2);
                        } else if (mask.ndim() == 3 && mask.shape()[0] >= 3) {
                            mask = (mask.slice(0, 0, 1).squeeze(0) +
                                    mask.slice(0, 1, 2).squeeze(0) +
                                    mask.slice(0, 2, 3).squeeze(0)) /
                                   3.0f;
                        }
                        if (mask.ndim() == 2) {
                            if (static_cast<int>(mask.shape()[0]) != h ||
                                static_cast<int>(mask.shape()[1]) != w) {
                                mask = is_seg_ignore
                                           ? geosun::splat::core::resize_mask_nearest(mask, h, w, viewer_stream_, true)
                                           : geosun::splat::core::lanczos_resize_grayscale(mask, h, w, 2, viewer_stream_, true);
                            }
                            if (opt.invert_masks) {
                                mask = geosun::splat::core::Tensor::full(mask.shape(), 1.0f, geosun::splat::core::Device::CUDA) - mask;
                            }
                            const bool binarize = !is_seg_ignore;
                            if (binarize) {
                                const float thresh =
                                    (opt.mask_threshold > 0.0f && opt.mask_threshold <= 1.0f)
                                        ? opt.mask_threshold
                                        : 0.5f;
                                mask = geosun::splat::core::cuda::threshold_mask(mask, thresh);
                            }
                            out.mask_hw_cuda = mask.contiguous();
                            out.mask_three_band = !binarize;
                            out.has_mask = true;
                        }
                    }
                }

                out.has_gt_depth = gt_cam.has_depth();
                out.has_gt_normal = gt_cam.has_normal();
            }

            const int w = out.width;
            const int h = out.height;
            if (w <= 0 || h <= 0 || !out.gt_chw_cuda.is_valid())
                return false;

            // Lazy-load optional GT depth / normal priors only when requested by the UI.
            if (want_gt_depth && out.has_gt_depth && !out.gt_depth_loaded) {
                auto [decoded, nat_w, nat_h, nat_ch] = geosun::splat::core::load_image_float(gt_cam.depth_path());
                if (decoded && nat_w > 0 && nat_h > 0 && nat_ch >= 1) {
                    const size_t nat_hw = static_cast<size_t>(nat_w) * static_cast<size_t>(nat_h);
                    std::vector<float> cpu_depth(nat_hw, 0.0f);
                    for (size_t i = 0; i < nat_hw; ++i) {
                        if (nat_ch >= 3) {
                            cpu_depth[i] = (decoded[i * nat_ch + 0] +
                                            decoded[i * nat_ch + 1] +
                                            decoded[i * nat_ch + 2]) *
                                           (1.0f / 3.0f);
                        } else {
                            cpu_depth[i] = decoded[i * nat_ch];
                        }
                    }
                    geosun::splat::core::free_image_float(decoded);

                    if (prior_sidecar && prior_sidecar->metric_aligned &&
                        !prior_sidecar->metric_depth_ranges.empty()) {
                        std::string key = gt_cam.image_name();
                        std::replace(key.begin(), key.end(), '\\', '/');
                        if (const auto it = prior_sidecar->metric_depth_ranges.find(key);
                            it != prior_sidecar->metric_depth_ranges.end()) {
                            const float min_d = it->second.min_distance_m;
                            const float max_d = it->second.max_distance_m;
                            if (min_d > 0.0f && max_d > min_d + 1.0e-4f) {
                                const float scale = (max_d - min_d) / 0.98f;
                                const float shift = min_d - (0.02f / 0.98f) * (max_d - min_d);
                                for (float& v : cpu_depth) {
                                    v = (v > 1.0e-6f) ? (v * scale + shift) : 0.0f;
                                }
                                out.has_gt_depth_metric = true;
                                out.gt_depth_min_m = min_d;
                                out.gt_depth_max_m = max_d;
                            }
                        }
                    }

                    geosun::splat::core::CUDAStreamGuard guard(viewer_stream_);
                    auto d_cuda = geosun::splat::core::Tensor::from_vector(
                        cpu_depth,
                        {static_cast<size_t>(nat_h), static_cast<size_t>(nat_w)},
                        geosun::splat::core::Device::CUDA);
                    if (d_cuda.stream() != viewer_stream_)
                        d_cuda.set_stream(viewer_stream_);
                    if (nat_w != w || nat_h != h) {
                        d_cuda = geosun::splat::core::resize_depth_prior(d_cuda, h, w, viewer_stream_);
                    }
                    out.gt_depth_hw_cuda = d_cuda.contiguous();
                    out.gt_depth_loaded = true;
                } else {
                    if (decoded)
                        geosun::splat::core::free_image_float(decoded);
                    out.has_gt_depth = false;
                }
            }

            if (want_gt_normal && out.has_gt_normal && !out.gt_normal_loaded) {
                auto [decoded, nat_w, nat_h, nat_ch] = geosun::splat::core::load_image_float(gt_cam.normal_path());
                if (decoded && nat_w > 0 && nat_h > 0 && nat_ch >= 3) {
                    const size_t nat_hw = static_cast<size_t>(nat_w) * static_cast<size_t>(nat_h);
                    std::vector<float> cpu_norm(nat_hw * 3, 0.0f);
                    std::vector<uint8_t> valid_px(nat_hw, 0);
                    for (size_t i = 0; i < nat_hw; ++i) {
                        const float r = decoded[i * nat_ch + 0];
                        const float g = decoded[i * nat_ch + 1];
                        const float b = decoded[i * nat_ch + 2];
                        if (r > 0.0f || g > 0.0f || b > 0.0f) {
                            valid_px[i] = 1;
                            cpu_norm[i] = r * 2.0f - 1.0f;
                            cpu_norm[nat_hw + i] = g * 2.0f - 1.0f;
                            cpu_norm[2 * nat_hw + i] = b * 2.0f - 1.0f;
                        }
                    }
                    geosun::splat::core::free_image_float(decoded);

                    geosun::splat::core::Camera::NormalPriorDecode decode{};
                    if (trainer != nullptr) {
                        decode = trainer->normalPriorDecode();
                    } else {
                        decode.flip_yz =
                            (opt.normal_loss_space == geosun::splat::core::param::NormalLossSpace::CameraOpenGL &&
                             !(prior_sidecar && prior_sidecar->normals_camera_opencv));
                    }
                    auto normal_ext = geosun::splat::core::path_to_utf8(gt_cam.normal_path().extension());
                    std::transform(normal_ext.begin(), normal_ext.end(), normal_ext.begin(),
                                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
                    if (decode.srgb && normal_ext != ".gsn") {
                        geosun::splat::core::srgb_normal_prior_to_linear_chw(cpu_norm.data(), nat_hw * 3);
                    }
                    if (decode.flip_yz) {
                        geosun::splat::core::flip_normal_prior_yz_chw(cpu_norm.data(), nat_hw);
                    }
                    if (const auto rot = geosun::splat::core::normal_prior_rotation(
                            gt_cam, decode.world_space, decode.world_rotation);
                        rot.has_value()) {
                        geosun::splat::core::transform_normal_prior_world_to_camera_chw(cpu_norm.data(), nat_hw, *rot);
                    }
                    for (size_t i = 0; i < nat_hw; ++i) {
                        if (!valid_px[i]) {
                            cpu_norm[i] = 0.0f;
                            cpu_norm[nat_hw + i] = 0.0f;
                            cpu_norm[2 * nat_hw + i] = 0.0f;
                        }
                    }

                    geosun::splat::core::CUDAStreamGuard guard(viewer_stream_);
                    auto n_cuda = geosun::splat::core::Tensor::from_vector(
                        cpu_norm,
                        {size_t{3}, static_cast<size_t>(nat_h), static_cast<size_t>(nat_w)},
                        geosun::splat::core::Device::CUDA);
                    if (n_cuda.stream() != viewer_stream_)
                        n_cuda.set_stream(viewer_stream_);
                    if (nat_w != w || nat_h != h) {
                        n_cuda = geosun::splat::core::resize_normal_prior(n_cuda, h, w, viewer_stream_);
                    }
                    out.gt_normal_chw_cuda = n_cuda.contiguous();
                    out.gt_normal_loaded = true;
                } else {
                    if (decoded)
                        geosun::splat::core::free_image_float(decoded);
                    out.has_gt_normal = false;
                }
            }

            out.depth_vis_near = out.has_gt_depth_metric ? out.gt_depth_min_m : settings.depth_near;
            out.depth_vis_far = out.has_gt_depth_metric ? out.gt_depth_max_m : settings.depth_far;

            out.valid = true;
            out.has_render = false;

            // Find model source
            geosun::splat::core::SplatData* model_ptr = standalone_splat;
            if (trainer != nullptr) {
                std::shared_lock<std::shared_mutex> render_lock(trainer->getRenderMutex());
                std::shared_lock<std::shared_mutex> access_lock(trainer->getModelAccessMutex());
                if (trainer->get_strategy().get_model().size() > 0) {
                    model_ptr = &trainer->get_strategy_mutable().get_model();
                }
            }
            if (!model_ptr || model_ptr->size() <= 0) {
                geosun::splat::core::CUDAStreamGuard guard(viewer_stream_);
                if (!out.tex_gt.ensureSize(d3d_device, w, h)) {
                    error_out = "Failed to allocate GT comparison texture";
                    return false;
                }
                const float* m_ptr = out.mask_hw_cuda.is_valid() ? out.mask_hw_cuda.ptr<float>() : nullptr;
                cuda_kernels::launch_rgb_masked_to_rgba8(
                    out.gt_chw_cuda.ptr<float>(), m_ptr, out.tex_gt.deviceStagingPtr(),
                    w, h, mask_show_mode, out.mask_three_band, viewer_stream_);
                if (!out.tex_gt.uploadFromStaging(viewer_stream_)) {
                    error_out = "GT comparison texture upload failed";
                    return false;
                }
                if (out.has_gt_depth && out.gt_depth_loaded && out.gt_depth_hw_cuda.is_valid() &&
                    out.tex_gt_depth.ensureSize(d3d_device, w, h)) {
                    const float gt_near = out.has_gt_depth_metric ? out.gt_depth_min_m : 0.0f;
                    const float gt_far = out.has_gt_depth_metric ? out.gt_depth_max_m : 1.0f;
                    cuda_kernels::launch_depth_to_turbo_rgba8(
                        out.gt_depth_hw_cuda.ptr<float>(), nullptr, m_ptr,
                        out.tex_gt_depth.deviceStagingPtr(), w, h, gt_near, gt_far,
                        mask_show_mode, out.mask_three_band, viewer_stream_);
                    if (!out.tex_gt_depth.uploadFromStaging(viewer_stream_)) {
                        error_out = "GT depth comparison texture upload failed";
                        return false;
                    }
                }
                if (out.has_gt_normal && out.gt_normal_loaded && out.gt_normal_chw_cuda.is_valid() &&
                    out.tex_gt_normal.ensureSize(d3d_device, w, h)) {
                    cuda_kernels::launch_normal_chw_to_rgba8(
                        out.gt_normal_chw_cuda.ptr<float>(), nullptr, m_ptr,
                        out.tex_gt_normal.deviceStagingPtr(), w, h,
                        mask_show_mode, out.mask_three_band, viewer_stream_);
                    if (!out.tex_gt_normal.uploadFromStaging(viewer_stream_)) {
                        error_out = "GT normal comparison texture upload failed";
                        return false;
                    }
                }
                if (const cudaError_t err = cudaStreamSynchronize(viewer_stream_); err != cudaSuccess) {
                    error_out = cudaGetErrorString(err);
                    return false;
                }
                return true;
            }

            if (!out.tex_gt.ensureSize(d3d_device, w, h) ||
                !out.tex_render.ensureSize(d3d_device, w, h) ||
                !out.tex_depth.ensureSize(d3d_device, w, h) ||
                !out.tex_normal.ensureSize(d3d_device, w, h) ||
                !out.tex_error.ensureSize(d3d_device, w, h)) {
                error_out = "Failed to allocate comparison textures";
                return false;
            }

            // Camera intrinsics (fx, fy, cx, cy) are anchored to original calibration dims camera_width/height!
            const int cal_w = std::max(gt_cam.camera_width() > 0 ? gt_cam.camera_width() : gt_cam.image_width(), 1);
            const int cal_h = std::max(gt_cam.camera_height() > 0 ? gt_cam.camera_height() : gt_cam.image_height(), 1);
            const float sx = static_cast<float>(w) / static_cast<float>(cal_w);
            const float sy = static_cast<float>(h) / static_cast<float>(cal_h);

            geosun::splat::core::Camera render_cam(
                gt_cam.R().to(geosun::splat::core::Device::CPU).contiguous(),
                gt_cam.T().to(geosun::splat::core::Device::CPU).contiguous(),
                gt_cam.focal_x() * sx,
                gt_cam.focal_y() * sy,
                gt_cam.center_x() * sx,
                gt_cam.center_y() * sy,
                gt_cam.radial_distortion(),
                gt_cam.tangential_distortion(),
                gt_cam.camera_model_type(),
                gt_cam.image_name(),
                {},
                {},
                w,
                h,
                gt_cam.uid());
            if (gt_cam.rolling_shutter().has_value()) {
                render_cam.set_rolling_shutter(gt_cam.rolling_shutter());
            }

            auto render_with_model = [&](geosun::splat::core::SplatData& mdl, const geosun::splat::training::Trainer* tr) -> bool {
                geosun::splat::core::CUDAStreamGuard guard(viewer_stream_);

                if (!bg_color_.is_valid() || bg_color_.stream() != viewer_stream_ ||
                    cached_bg_rgb_ != settings.bg_rgb) {
                    bg_color_ = geosun::splat::core::Tensor::from_vector(
                        std::vector<float>{settings.bg_rgb[0], settings.bg_rgb[1], settings.bg_rgb[2]},
                        {3},
                        geosun::splat::core::Device::CUDA);
                    if (bg_color_.stream() != viewer_stream_)
                        bg_color_.set_stream(viewer_stream_);
                    cached_bg_rgb_ = settings.bg_rgb;
                }

                geosun::splat::core::Tensor sky_bg;
                if (settings.show_skybox && tr != nullptr) {
                    if (const auto sky_snap = tr->skybox_snapshot()) {
                        geosun::splat::training::BackgroundSH::render_snapshot(*sky_snap, render_cam, skybox_cache_, bg_image_);
                        sky_bg = bg_image_;
                    }
                }

                const bool use_sb = settings.enable_sb && mdl.has_spherical_beta();

                geosun::splat::training::RenderOutput rout = geosun::splat::training::gsplat_rasterize(
                    render_cam,
                    mdl,
                    bg_color_,
                    settings.scaling_modifier,
                    geosun::splat::training::GsplatRenderMode::RGB_D_N,
                    true,
                    use_sb,
                    sky_bg);

                geosun::splat::core::Tensor rgb = rout.image;
                if (settings.apply_ppisp && tr != nullptr && tr->hasPPISP()) {
                    rgb = tr->applyPPISPForViewport(rgb, gt_cam.uid());
                }
                rgb = rgb.contiguous();
                if (rgb.ndim() == 3 && rgb.shape()[2] == 3) {
                    rgb = rgb.permute({2, 0, 1}).contiguous();
                }
                out.render_chw_cuda = rgb.clone();

                // Ensure stream compatibility and optionally apply read-only calibration correction warp
                out.calib_warp_applied = false;
                out.gt_warped_chw_cuda = geosun::splat::core::Tensor();
                out.mask_warped_hw_cuda = geosun::splat::core::Tensor();
                out.gt_depth_warped_hw_cuda = geosun::splat::core::Tensor();
                out.gt_normal_warped_chw_cuda = geosun::splat::core::Tensor();

                geosun::splat::core::Tensor gt_on_stream = out.gt_chw_cuda;
                if (gt_on_stream.stream() != viewer_stream_)
                    gt_on_stream = gt_on_stream.clone();

                geosun::splat::core::Tensor mask_on_stream;
                if (out.mask_hw_cuda.is_valid()) {
                    mask_on_stream = out.mask_hw_cuda;
                    if (mask_on_stream.stream() != viewer_stream_)
                        mask_on_stream = mask_on_stream.clone();
                }

                geosun::splat::core::Tensor gt_depth_on_stream;
                if (out.has_gt_depth && out.gt_depth_hw_cuda.is_valid()) {
                    gt_depth_on_stream = out.gt_depth_hw_cuda;
                    if (gt_depth_on_stream.stream() != viewer_stream_)
                        gt_depth_on_stream = gt_depth_on_stream.clone();
                }

                geosun::splat::core::Tensor gt_normal_on_stream;
                if (out.has_gt_normal && out.gt_normal_chw_cuda.is_valid()) {
                    gt_normal_on_stream = out.gt_normal_chw_cuda;
                    if (gt_normal_on_stream.stream() != viewer_stream_)
                        gt_normal_on_stream = gt_normal_on_stream.clone();
                }

                if (apply_calib_warp && tr != nullptr && opt.calibration_correction) {
                    const auto* calib = tr->getCalibrationCorrection();
                    if (calib != nullptr && calib->field().is_valid() && gt_cam.uid() >= 0 &&
                        static_cast<size_t>(gt_cam.uid()) < calib->field().shape()[0]) {
                        const auto lens = geosun::splat::training::CalibrationCorrection::lens(
                            render_cam.camera_model_type(), render_cam.focal_x(), render_cam.focal_y(), w, h);
                        auto warped = calib->preview_warp(
                            gt_cam.uid(),
                            lens.fx,
                            lens.fy,
                            gt_on_stream,
                            mask_on_stream,
                            gt_depth_on_stream,
                            gt_normal_on_stream,
                            lens.wrap,
                            out.mask_three_band,
                            viewer_stream_);
                        if (warped.image.is_valid()) {
                            out.gt_warped_chw_cuda = std::move(warped.image);
                            out.mask_warped_hw_cuda = std::move(warped.mask);
                            out.gt_depth_warped_hw_cuda = std::move(warped.depth);
                            out.gt_normal_warped_chw_cuda = std::move(warped.normal);
                            out.calib_warp_applied = true;
                        }
                    }
                }

                out.depth_hw_cuda = geosun::splat::core::Tensor();
                out.normal_chw_cuda = geosun::splat::core::Tensor();
                out.alpha_hw_cuda = geosun::splat::core::Tensor();
                out.flip_error_hw_cuda = geosun::splat::core::Tensor();
                out.flip_rgb_u8_chw_cuda = geosun::splat::core::Tensor();
                out.has_flip = false;
                out.flip_mean = 0.0f;
                out.flip_p95 = 0.0f;

                if (rout.depth.is_valid() && rout.alpha.is_valid()) {
                    out.depth_hw_cuda = rout.depth.div(rout.alpha.clamp_min(1e-10f)).contiguous();
                    out.alpha_hw_cuda = rout.alpha.contiguous();
                    if (rout.normal.is_valid()) {
                        out.normal_chw_cuda = rout.normal.contiguous();
                    }
                }

                return true;
            };

            bool ok = false;
            if (trainer != nullptr) {
                std::shared_lock<std::shared_mutex> render_lock(trainer->getRenderMutex());
                std::shared_lock<std::shared_mutex> access_lock(trainer->getModelAccessMutex());
                if (trainer->get_strategy().get_model().size() > 0) {
                    trainer->beginModelRead(viewer_stream_);
                    ok = render_with_model(trainer->get_strategy_mutable().get_model(), trainer);
                    trainer->endModelRead(viewer_stream_);
                    out.captured_iter = trainer->get_current_iteration();
                }
            } else if (standalone_splat != nullptr) {
                ok = render_with_model(*standalone_splat, nullptr);
                out.captured_iter = 0;
            }

            // All metric D2H readbacks (.item<float> / PSNR), D3D11/CUDA allocations (ensureSize),
            // staging kernels, FLIP computation, and D3D11 uploads run strictly outside Trainer locks.
            if (ok) {
                out.has_render = true;
                geosun::splat::core::CUDAStreamGuard guard(viewer_stream_);

                auto align_to_stream = [&](const geosun::splat::core::Tensor& t) -> geosun::splat::core::Tensor {
                    if (!t.is_valid())
                        return {};
                    return (t.stream() == viewer_stream_) ? t : t.clone();
                };
                const auto active_gt = align_to_stream(
                    (out.calib_warp_applied && out.gt_warped_chw_cuda.is_valid())
                        ? out.gt_warped_chw_cuda
                        : out.gt_chw_cuda);
                const auto active_mask = align_to_stream(
                    (out.calib_warp_applied && out.mask_warped_hw_cuda.is_valid())
                        ? out.mask_warped_hw_cuda
                        : out.mask_hw_cuda);
                const auto active_gt_depth = align_to_stream(
                    (out.calib_warp_applied && out.gt_depth_warped_hw_cuda.is_valid())
                        ? out.gt_depth_warped_hw_cuda
                        : out.gt_depth_hw_cuda);
                const auto active_gt_normal = align_to_stream(
                    (out.calib_warp_applied && out.gt_normal_warped_chw_cuda.is_valid())
                        ? out.gt_normal_warped_chw_cuda
                        : out.gt_normal_chw_cuda);

                geosun::splat::core::Tensor valid_mask;
                if (active_mask.is_valid()) {
                    auto cand = out.mask_three_band
                                    ? (active_mask > geosun::splat::training::kernels::kMaskInBoxKeepMin)
                                          .to(geosun::splat::core::DataType::Float32)
                                    : (active_mask >= 0.5f).to(geosun::splat::core::DataType::Float32);
                    const float valid_px = cand.sum().item<float>();
                    if (valid_px > 1.0f) {
                        valid_mask = cand;
                        const auto diff = (out.render_chw_cuda - active_gt).abs() * valid_mask.unsqueeze(0);
                        out.mae_l1 = diff.sum().item<float>() / (valid_px * 3.0f);
                    }
                }
                if (!valid_mask.is_valid()) {
                    out.mae_l1 = (out.render_chw_cuda - active_gt).abs().mean().item<float>();
                }
                out.psnr = geosun::splat::training::PSNR(1.0f).compute(out.render_chw_cuda, active_gt, valid_mask);

                const float* m_ptr = active_mask.is_valid() ? active_mask.ptr<float>() : nullptr;
                cuda_kernels::launch_rgb_masked_to_rgba8(
                    active_gt.ptr<float>(), m_ptr, out.tex_gt.deviceStagingPtr(),
                    w, h, mask_show_mode, out.mask_three_band, viewer_stream_);
                cuda_kernels::launch_rgb_masked_to_rgba8(
                    out.render_chw_cuda.ptr<float>(), m_ptr, out.tex_render.deviceStagingPtr(),
                    w, h, mask_show_mode, out.mask_three_band, viewer_stream_);

                if (out.depth_hw_cuda.is_valid() && out.alpha_hw_cuda.is_valid()) {
                    cuda_kernels::launch_depth_to_turbo_rgba8(
                        out.depth_hw_cuda.ptr<float>(), out.alpha_hw_cuda.ptr<float>(), m_ptr,
                        out.tex_depth.deviceStagingPtr(), w, h,
                        out.depth_vis_near, out.depth_vis_far, mask_show_mode, out.mask_three_band, viewer_stream_);
                    if (out.normal_chw_cuda.is_valid()) {
                        cuda_kernels::launch_normal_chw_to_rgba8(
                            out.normal_chw_cuda.ptr<float>(), out.alpha_hw_cuda.ptr<float>(), m_ptr,
                            out.tex_normal.deviceStagingPtr(), w, h, mask_show_mode, out.mask_three_band, viewer_stream_);
                    }
                }

                encodeErrorHeatmapToStaging(
                    out, active_gt, active_mask, error_gain, mask_show_mode, use_flip_error, viewer_stream_);

                if (!out.tex_gt.uploadFromStaging(viewer_stream_) ||
                    !out.tex_render.uploadFromStaging(viewer_stream_) ||
                    !out.tex_error.uploadFromStaging(viewer_stream_)) {
                    error_out = "Comparison texture upload failed";
                    return false;
                }
                if (out.has_gt_depth && out.gt_depth_loaded && active_gt_depth.is_valid()) {
                    if (!out.tex_gt_depth.ensureSize(d3d_device, w, h)) {
                        error_out = "GT depth comparison texture allocation failed";
                        return false;
                    }
                    const float gt_near = out.has_gt_depth_metric ? out.gt_depth_min_m : 0.0f;
                    const float gt_far = out.has_gt_depth_metric ? out.gt_depth_max_m : 1.0f;
                    cuda_kernels::launch_depth_to_turbo_rgba8(
                        active_gt_depth.ptr<float>(), nullptr, m_ptr,
                        out.tex_gt_depth.deviceStagingPtr(), w, h,
                        gt_near, gt_far, mask_show_mode, out.mask_three_band, viewer_stream_);
                    if (!out.tex_gt_depth.uploadFromStaging(viewer_stream_)) {
                        error_out = "GT depth comparison texture upload failed";
                        return false;
                    }
                }
                if (out.has_gt_normal && out.gt_normal_loaded && active_gt_normal.is_valid()) {
                    if (!out.tex_gt_normal.ensureSize(d3d_device, w, h)) {
                        error_out = "GT normal comparison texture allocation failed";
                        return false;
                    }
                    cuda_kernels::launch_normal_chw_to_rgba8(
                        active_gt_normal.ptr<float>(), nullptr, m_ptr,
                        out.tex_gt_normal.deviceStagingPtr(), w, h,
                        mask_show_mode, out.mask_three_band, viewer_stream_);
                    if (!out.tex_gt_normal.uploadFromStaging(viewer_stream_)) {
                        error_out = "GT normal comparison texture upload failed";
                        return false;
                    }
                }
                if (out.depth_hw_cuda.is_valid() && out.alpha_hw_cuda.is_valid() &&
                    !out.tex_depth.uploadFromStaging(viewer_stream_)) {
                    error_out = "Depth comparison texture upload failed";
                    return false;
                }
                if (out.normal_chw_cuda.is_valid() && out.alpha_hw_cuda.is_valid() &&
                    !out.tex_normal.uploadFromStaging(viewer_stream_)) {
                    error_out = "Normal comparison texture upload failed";
                    return false;
                }
            }
            return ok;
        } catch (const std::exception& ex) {
            error_out = ex.what();
            return false;
        }
    }

    bool CudaViewportRenderer::reapplyMaskOverlay(
        ID3D11Device* d3d_device,
        CompareCapture& cap,
        const int mask_show_mode,
        const float error_gain,
        const float depth_near,
        const float depth_far,
        std::string& error_out,
        const bool use_flip_error) {
        if (!d3d_device || !cap.valid || !cap.gt_chw_cuda.is_valid())
            return false;
        if (!viewer_stream_ && !initialize())
            return false;
        try {
            geosun::splat::core::CUDAStreamGuard guard(viewer_stream_);
            const auto& gt_t = (cap.calib_warp_applied && cap.gt_warped_chw_cuda.is_valid())
                                   ? cap.gt_warped_chw_cuda
                                   : cap.gt_chw_cuda;
            const auto& mask_t = (cap.calib_warp_applied && cap.mask_warped_hw_cuda.is_valid())
                                     ? cap.mask_warped_hw_cuda
                                     : cap.mask_hw_cuda;
            const auto& gt_depth_t = (cap.calib_warp_applied && cap.gt_depth_warped_hw_cuda.is_valid())
                                         ? cap.gt_depth_warped_hw_cuda
                                         : cap.gt_depth_hw_cuda;
            const auto& gt_normal_t = (cap.calib_warp_applied && cap.gt_normal_warped_chw_cuda.is_valid())
                                          ? cap.gt_normal_warped_chw_cuda
                                          : cap.gt_normal_chw_cuda;
            const float* m_ptr = mask_t.is_valid() ? mask_t.ptr<float>() : nullptr;
            if (cap.tex_gt.ensureSize(d3d_device, cap.width, cap.height)) {
                cuda_kernels::launch_rgb_masked_to_rgba8(
                    gt_t.ptr<float>(), m_ptr, cap.tex_gt.deviceStagingPtr(),
                    cap.width, cap.height, mask_show_mode, cap.mask_three_band, viewer_stream_);
                if (!cap.tex_gt.uploadFromStaging(viewer_stream_)) {
                    error_out = "Failed to update GT mask overlay";
                    return false;
                }
            }
            if (cap.has_render && cap.render_chw_cuda.is_valid() &&
                cap.tex_render.ensureSize(d3d_device, cap.width, cap.height)) {
                cuda_kernels::launch_rgb_masked_to_rgba8(
                    cap.render_chw_cuda.ptr<float>(), m_ptr, cap.tex_render.deviceStagingPtr(),
                    cap.width, cap.height, mask_show_mode, cap.mask_three_band, viewer_stream_);
                if (!cap.tex_render.uploadFromStaging(viewer_stream_)) {
                    error_out = "Failed to update render mask overlay";
                    return false;
                }
            }
            if (cap.has_render && cap.render_chw_cuda.is_valid() && gt_t.is_valid() &&
                cap.tex_error.ensureSize(d3d_device, cap.width, cap.height)) {
                encodeErrorHeatmapToStaging(
                    cap, gt_t, mask_t, error_gain, mask_show_mode, use_flip_error, viewer_stream_);
                if (!cap.tex_error.uploadFromStaging(viewer_stream_)) {
                    error_out = "Failed to update error heatmap mask overlay";
                    return false;
                }
            }
            if (cap.has_gt_depth && cap.gt_depth_loaded && gt_depth_t.is_valid() &&
                cap.tex_gt_depth.ensureSize(d3d_device, cap.width, cap.height)) {
                const float gt_near = cap.has_gt_depth_metric ? cap.gt_depth_min_m : 0.0f;
                const float gt_far = cap.has_gt_depth_metric ? cap.gt_depth_max_m : 1.0f;
                cuda_kernels::launch_depth_to_turbo_rgba8(
                    gt_depth_t.ptr<float>(),
                    nullptr,
                    m_ptr,
                    cap.tex_gt_depth.deviceStagingPtr(),
                    cap.width,
                    cap.height,
                    gt_near,
                    gt_far,
                    mask_show_mode,
                    cap.mask_three_band,
                    viewer_stream_);
                if (!cap.tex_gt_depth.uploadFromStaging(viewer_stream_)) {
                    error_out = "Failed to update GT depth mask overlay";
                    return false;
                }
            }
            if (cap.has_gt_normal && cap.gt_normal_loaded && gt_normal_t.is_valid() &&
                cap.tex_gt_normal.ensureSize(d3d_device, cap.width, cap.height)) {
                cuda_kernels::launch_normal_chw_to_rgba8(
                    gt_normal_t.ptr<float>(),
                    nullptr,
                    m_ptr,
                    cap.tex_gt_normal.deviceStagingPtr(),
                    cap.width,
                    cap.height,
                    mask_show_mode,
                    cap.mask_three_band,
                    viewer_stream_);
                if (!cap.tex_gt_normal.uploadFromStaging(viewer_stream_)) {
                    error_out = "Failed to update GT normal mask overlay";
                    return false;
                }
            }
            if (cap.has_render && cap.depth_hw_cuda.is_valid() && cap.alpha_hw_cuda.is_valid() &&
                cap.tex_depth.ensureSize(d3d_device, cap.width, cap.height)) {
                const float vis_near = cap.has_gt_depth_metric ? cap.depth_vis_near : depth_near;
                const float vis_far = cap.has_gt_depth_metric ? cap.depth_vis_far : depth_far;
                cuda_kernels::launch_depth_to_turbo_rgba8(
                    cap.depth_hw_cuda.ptr<float>(),
                    cap.alpha_hw_cuda.ptr<float>(),
                    m_ptr,
                    cap.tex_depth.deviceStagingPtr(),
                    cap.width,
                    cap.height,
                    vis_near,
                    vis_far,
                    mask_show_mode,
                    cap.mask_three_band,
                    viewer_stream_);
                if (!cap.tex_depth.uploadFromStaging(viewer_stream_)) {
                    error_out = "Failed to update depth mask overlay";
                    return false;
                }
            }
            if (cap.has_render && cap.normal_chw_cuda.is_valid() && cap.alpha_hw_cuda.is_valid() &&
                cap.tex_normal.ensureSize(d3d_device, cap.width, cap.height)) {
                cuda_kernels::launch_normal_chw_to_rgba8(
                    cap.normal_chw_cuda.ptr<float>(),
                    cap.alpha_hw_cuda.ptr<float>(),
                    m_ptr,
                    cap.tex_normal.deviceStagingPtr(),
                    cap.width,
                    cap.height,
                    mask_show_mode,
                    cap.mask_three_band,
                    viewer_stream_);
                if (!cap.tex_normal.uploadFromStaging(viewer_stream_)) {
                    error_out = "Failed to update normal mask overlay";
                    return false;
                }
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

    bool CudaViewportRenderer::recomputeErrorHeatmap(
        ID3D11Device* d3d_device,
        CompareCapture& cap,
        const float error_gain,
        const int mask_show_mode,
        std::string& error_out,
        const bool use_flip_error) {
        if (!d3d_device || !cap.has_render || !cap.render_chw_cuda.is_valid() || !cap.gt_chw_cuda.is_valid())
            return false;
        if (!viewer_stream_ && !initialize())
            return false;
        if (!cap.tex_error.ensureSize(d3d_device, cap.width, cap.height)) {
            error_out = "Failed to resize error heatmap texture";
            return false;
        }
        try {
            geosun::splat::core::CUDAStreamGuard guard(viewer_stream_);
            const auto& gt_t = (cap.calib_warp_applied && cap.gt_warped_chw_cuda.is_valid())
                                   ? cap.gt_warped_chw_cuda
                                   : cap.gt_chw_cuda;
            const auto& mask_t = (cap.calib_warp_applied && cap.mask_warped_hw_cuda.is_valid())
                                     ? cap.mask_warped_hw_cuda
                                     : cap.mask_hw_cuda;
            encodeErrorHeatmapToStaging(
                cap, gt_t, mask_t, error_gain, mask_show_mode, use_flip_error, viewer_stream_);
            if (!cap.tex_error.uploadFromStaging(viewer_stream_)) {
                error_out = "Failed to upload error heatmap texture";
                return false;
            }
            return true;
        } catch (const std::exception& ex) {
            error_out = ex.what();
            return false;
        }
    }

} // namespace geosun::splat::gui
