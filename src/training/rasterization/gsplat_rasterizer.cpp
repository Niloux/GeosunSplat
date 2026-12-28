/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "gsplat_rasterizer.hpp"
#include "core/crash_handler.hpp"
#include "core/cuda/memory_arena.hpp"
#include "core/cuda_error.hpp"
#include "core/error.hpp"
#include "core/fisheye_model.hpp"
#include "core/logger.hpp"
#include "core/tensor/internal/cuda_stream_context.hpp"
#include "gsplat/GeometryFeatures.h"
#include "gsplat/GutProfile.h"
#include "gsplat/Intersect.h"
#include "gsplat/Ops.h"
#include "training/splat_dilation.hpp"
#include "phase_arena.hpp"
#include "training/components/rolling_shutter.hpp"
#include "training/kernels/densification_kernels.hpp"
#include "training/kernels/grad_alpha.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cstring>
#include <cuda_runtime.h>
#include <format>
#include <limits>
#include <spdlog/spdlog.h>
#include <stdexcept>
#include <thread>
#ifdef _MSC_VER
#include <intrin.h>
#endif

namespace geosun::splat::training {

    namespace {
        inline void cpu_pause_hint() noexcept {
#ifdef _MSC_VER
            _mm_pause();
#elif defined(__x86_64__) || defined(__i386__)
            __builtin_ia32_pause();
#endif
        }

        // Low-latency wait for a small pinned D2H scalar written before `ev` on the same stream.
        // Avoids Windows WDDM ~200-500us interrupt wakeup lag of cudaEventSynchronize while
        // still flushing WDDM and surfacing any CUDA device error via cudaEventQuery.
        template <typename T>
        T wait_pinned_scalar_with_event(T* pinned, const T sentinel, const cudaEvent_t ev, const char* msg) {
            cudaError_t q = cudaEventQuery(ev);
            if (q == cudaSuccess) {
                return std::atomic_ref<T>(*pinned).load(std::memory_order_acquire);
            }
            if (q != cudaErrorNotReady) {
                LFS_CUDA_CHECK_MSG(q, "{}", msg);
            }
            uint32_t spin = 0;
            while (true) {
                const T val = std::atomic_ref<T>(*pinned).load(std::memory_order_acquire);
                if (val != sentinel) {
                    return val;
                }
                cpu_pause_hint();
                if ((++spin & 262143u) == 0u) {
                    q = cudaEventQuery(ev);
                    if (q == cudaSuccess) {
                        return std::atomic_ref<T>(*pinned).load(std::memory_order_acquire);
                    }
                    if (q != cudaErrorNotReady) {
                        LFS_CUDA_CHECK_MSG(q, "{}", msg);
                    }
                    std::this_thread::yield();
                }
            }
        }

        struct PinnedDeviceFloats {
            float* pinned = nullptr;
            size_t pinned_cap = 0;
            size_t bump = 0;

            void release() noexcept {
                if (pinned) {
                    (void)cudaFreeHost(pinned);
                    pinned = nullptr;
                    pinned_cap = 0;
                    bump = 0;
                }
            }

            ~PinnedDeviceFloats() { release(); }

            void begin_frame() {
                bump = 0;
                // K(9) + radial(6) + tangential(2) + thin-prism(4) + rolling-shutter poses(32)
                ensure_pinned(64);
            }

            void ensure_pinned(size_t n) {
                if (n <= pinned_cap && pinned) {
                    return;
                }
                float* next = nullptr;
                LFS_CUDA_CHECK(cudaMallocHost(&next, n * sizeof(float)));
                if (pinned) {
                    if (bump > 0) {
                        std::memcpy(next, pinned, bump * sizeof(float));
                    }
                    (void)cudaFreeHost(pinned);
                }
                pinned = next;
                pinned_cap = n;
            }

            void copy_to(core::Tensor& dest, const float* src, size_t n, cudaStream_t stream) {
                if (n == 0) {
                    dest = {};
                    return;
                }
                ensure_pinned(bump + n);
                float* const slot = pinned + bump;
                bump += n;
                std::memcpy(slot, src, n * sizeof(float));
                if (!dest.is_valid() || dest.numel() < n) {
                    dest = core::Tensor::empty(
                        {n}, core::Device::CUDA, core::DataType::Float32);
                }
                if (dest.stream() != stream) {
                    dest.set_stream(stream);
                }
                LFS_CUDA_CHECK(cudaMemcpyAsync(
                    dest.ptr<float>(), slot, n * sizeof(float),
                    cudaMemcpyHostToDevice, stream));
            }
        };

        struct CachedShutterWindowPose {
            std::uint64_t pose_version = 0;
            int full_extent = 0;
            int offset = 0;
            int extent = 0;
            core::RollingShutterMotion motion{};
            std::array<float, 32> packed{};
        };

        struct UnitRayCacheKey {
            int camera_model = 0;
            uint32_t width = 0;
            uint32_t height = 0;
            float fx = 0.0f;
            float fy = 0.0f;
            float cx = 0.0f;
            float cy = 0.0f;
            std::array<float, 6> radial{};
            std::array<float, 4> aux{};

            bool operator==(const UnitRayCacheKey&) const = default;
        };

        struct UnitRayCacheEntry {
            UnitRayCacheKey key{};
            core::Tensor rays;
            uint64_t last_used = 0;
        };

        struct RollingPeak {
            static constexpr size_t kBucketCalls = 256;
            static constexpr size_t kBucketCount = 2;

            std::array<size_t, kBucketCount> maxima{};
            std::array<size_t, kBucketCount> counts{};
            size_t active_bucket = 0;
            size_t samples = 0;

            void observe(const size_t value) {
                if (counts[active_bucket] == kBucketCalls) {
                    active_bucket = (active_bucket + 1) % kBucketCount;
                    counts[active_bucket] = 0;
                    maxima[active_bucket] = 0;
                }
                maxima[active_bucket] = std::max(maxima[active_bucket], value);
                ++counts[active_bucket];
                ++samples;
            }

            [[nodiscard]] size_t peak() const noexcept {
                return std::max(maxima[0], maxima[1]);
            }

            [[nodiscard]] bool has_samples() const noexcept {
                return samples != 0;
            }
        };

        bool use_deterministic_projection() {
            static const bool enabled = []() {
                const char* v = std::getenv("GSPLAT_DETERMINISTIC");
                return v != nullptr && v[0] != '\0' && v[0] != '0';
            }();
            return enabled;
        }

        struct GsplatThreadLocalCaches {
            PinnedDeviceFloats staging;
            core::Tensor K;
            core::Tensor radial;
            core::Tensor tangential;
            core::Tensor thin_prism;
            core::Tensor shutter_viewmats;
            core::Tensor image_chw;
            core::Tensor alpha_chw;
            core::Tensor depth_chw;
            core::Tensor median_depth_chw;
            core::Tensor median_ids_hw;
            core::Tensor median_deltas_hw;
            core::Tensor camera_rays;
            core::Tensor geometry_bg;
            core::Tensor tile_sub_masks;
            core::Tensor active_max_r_px_bits;
            core::Tensor vis_gids;
            uint64_t vis_gids_generation = 0;
            core::Tensor gid_to_vis_buf;
            bool gid_to_vis_dirty = true;
            core::Tensor persistent_aos_buf;
            uint32_t persistent_aos_cap = 0;
            bool persistent_aos_dirty = true;
            std::unordered_map<int, CachedShutterWindowPose> shutter_poses;
            std::vector<UnitRayCacheEntry> unit_rays_cache;
            uint64_t unit_rays_clock = 0;
            uint32_t* h_nnz_pinned = nullptr;
            cudaEvent_t nnz_event = nullptr;
            RollingPeak vis_nnz_peak;

            ~GsplatThreadLocalCaches() {
                if (nnz_event) {
                    (void)cudaEventDestroy(nnz_event);
                    nnz_event = nullptr;
                }
                if (h_nnz_pinned) {
                    (void)cudaFreeHost(h_nnz_pinned);
                    h_nnz_pinned = nullptr;
                }
            }
        };

        thread_local GsplatThreadLocalCaches gsplat_thread_caches;
    } // namespace

    std::expected<std::pair<RenderOutput, GsplatRasterizeContext>, std::string> gsplat_rasterize_forward(
        core::Camera& viewpoint_camera,
        core::SplatData& gaussian_model,
        core::Tensor& bg_color,
        int tile_x_offset,
        int tile_y_offset,
        int tile_width,
        int tile_height,
        float scaling_modifier,
        GsplatRenderMode render_mode,
        bool use_gut,
        const core::Tensor& bg_image,
        const core::Tensor& pixel_weights,
        float* median_depth_in,
        uint32_t cull_margin,
        bool enable_sb,
        float ring_width,
        const bool allow_speculative,
        const int64_t spec_cap_override,
        const ChunkCullMode chunk_cull_mode) {

        // Begin arena frame for memory allocation
        auto& arena = core::GlobalArenaManager::instance().get_arena();
        uint64_t frame_id = arena.begin_frame(core::getCurrentCUDAStream());
        try {
            const bool is_band = (render_mode == GsplatRenderMode::BAND);
#ifndef GSPLAT_ENABLE_MESH
            if (is_band) {
                throw std::runtime_error(
                    "gsplat_rasterize_forward: GsplatRenderMode::BAND requires GSPLAT_ENABLE_MESH=ON");
            }
#endif

            // Full image dimensions
            const uint32_t full_image_height = static_cast<uint32_t>(viewpoint_camera.image_height());
            const uint32_t full_image_width = static_cast<uint32_t>(viewpoint_camera.image_width());

            // Render dimensions (0 = full image)
            const uint32_t image_width = (tile_width > 0) ? static_cast<uint32_t>(tile_width) : full_image_width;
            const uint32_t image_height = (tile_height > 0) ? static_cast<uint32_t>(tile_height) : full_image_height;

            const float* viewmat_ptr = viewpoint_camera.world_view_transform_ptr();

            const ::CameraModelType camera_model = static_cast<::CameraModelType>(static_cast<int>(viewpoint_camera.camera_model_type()));

            // Build K directly from intrinsics to avoid extra CUDA->CPU->CUDA roundtrips.
            const auto [fx, fy, cx, cy] = viewpoint_camera.get_intrinsics();
            float k00 = fx;
            float k11 = fy;
            float k02 = cx - static_cast<float>(tile_x_offset);
            float k12 = cy - static_cast<float>(tile_y_offset);

            // For equirectangular cameras in tile mode, encode tile info in K matrix.
            // The CUDA kernels read these values as:
            //   K[0][0] (focal_length.x) = full_image_width
            //   K[1][1] (focal_length.y) = full_image_height
            //   K[0][2] (principal_point.x) = tile_x_offset
            //   K[1][2] (principal_point.y) = tile_y_offset
            if (camera_model == CameraModelType::EQUIRECTANGULAR) {
                k00 = static_cast<float>(full_image_width);
                k11 = static_cast<float>(full_image_height);
                k02 = static_cast<float>(tile_x_offset);
                k12 = static_cast<float>(tile_y_offset);
            }

            core::Tensor K_tensor;

            // Raw parameters: kernels apply sigmoid/exp/normalize internally.
            auto ensure_contiguous = [](core::Tensor t) -> core::Tensor {
                return t.is_contiguous() ? t : t.contiguous();
            };
            auto means = ensure_contiguous(gaussian_model.get_means());
            auto opacities = ensure_contiguous(gaussian_model.opacity_raw());
            if (!(scaling_modifier > 0.0f) || !std::isfinite(scaling_modifier)) {
                throw std::invalid_argument(std::format(
                    "gsplat_rasterize_forward: scaling_modifier must be finite and positive (got {})",
                    scaling_modifier));
            }
            auto raw_scales = ensure_contiguous(gaussian_model.scaling_raw());
            const float chunk_log_scale_offset =
                (scaling_modifier != 1.0f) ? std::log(scaling_modifier) : 0.0f;
            auto scales = (scaling_modifier != 1.0f) ? raw_scales.add(chunk_log_scale_offset) : raw_scales;
            auto quats = ensure_contiguous(gaussian_model.rotation_raw());
            auto sh0 = is_band ? core::Tensor{} : ensure_contiguous(gaussian_model.sh0());
            auto shN = (!is_band && gaussian_model.shN().is_valid())
                           ? ensure_contiguous(gaussian_model.shN())
                           : core::Tensor{};
            const uint32_t sh_degree = is_band ? 0u : static_cast<uint32_t>(gaussian_model.get_active_sh_degree());
            const bool sb_active = !is_band && enable_sb && gaussian_model.has_spherical_beta();
            const uint32_t sb_lobes =
                sb_active ? static_cast<uint32_t>(gaussian_model.get_sb_lobes()) : 0u;
            core::Tensor sb_params =
                sb_active ? ensure_contiguous(gaussian_model.sb_params_raw()) : core::Tensor{};

            // Squeeze opacities if needed
            if (opacities.ndim() == 2 && opacities.shape()[1] == 1) {
                opacities = opacities.squeeze(-1);
                if (!opacities.is_contiguous()) {
                    opacities = opacities.contiguous();
                }
            }

            core::pin_operands({&means, &opacities, &raw_scales, &scales, &quats, &sh0, &shN, &sb_params});

            // Current-stream-first (the caller's guard), tensor stream as
            // fallback — matches the lib-wide rule and the begin_frame stream,
            // so a metrics-thread render lands its kernels and consumers on the
            // same stream as the arena frame.
            const cudaStream_t fwd_stream = core::getCurrentCUDAStream()
                                                ? core::getCurrentCUDAStream()
                                                : means.stream();

            const std::array<float, 9> K_host = {
                k00, 0.0f, k02,
                0.0f, k11, k12,
                0.0f, 0.0f, 1.0f};
            gsplat_thread_caches.staging.begin_frame();
            gsplat_thread_caches.staging.copy_to(
                gsplat_thread_caches.K, K_host.data(), 9, fwd_stream);
            K_tensor = gsplat_thread_caches.K;

            // Get raw pointers
            const float* means_ptr = means.ptr<float>();
            const float* opacities_ptr = opacities.ptr<float>();
            const float* scales_ptr = scales.ptr<float>();
            const float* quats_ptr = quats.ptr<float>();
            const float* sh0_ptr = sh0.is_valid() ? sh0.ptr<float>() : nullptr;
            // Read canonical contiguous Float32 [N, K_rest, 3] SH-rest storage directly for SH1-3 forward viewing/eval.
            gsplat_lfs::ShRestSource shN_source;
            if (sh_degree > 0 && shN.is_valid() && shN.numel() > 0) {
                if (shN.dtype() != core::DataType::Float32 || shN.ndim() != 3 || shN.size(2) != 3) {
                    LOG_ERROR(
                        "gsplat SH-rest requires canonical Float32 [N, K_rest, 3]; "
                        "got dtype={} shape={}",
                        core::dtype_name(shN.dtype()), shN.shape().str());
                    throw std::runtime_error(
                        "gsplat_rasterize_forward: unsupported SH-rest storage; "
                        "expected canonical Float32 [N, K_rest, 3]");
                }
                shN_source.f32_canonical = shN.ptr<float>();
                shN_source.layout_rest = static_cast<uint32_t>(shN.size(1));
            }

            // Background color and image pointers
            // bg_color and bg_image are mutually exclusive - use one or the other
            const bool use_bg_image = !is_band && bg_image.is_valid() && !bg_image.is_empty();
            // The kernels read the background with the strides of the rendered region.
            if (use_bg_image &&
                (bg_image.ndim() != 3 || bg_image.shape()[0] != 3 || bg_image.shape()[1] != image_height ||
                 bg_image.shape()[2] != image_width)) {
                throw std::runtime_error(std::format(
                    "gsplat_rasterize_forward: background image {} does not match the {}x{} render",
                    bg_image.shape().str(), image_width, image_height));
            }
            const float* bg_color_ptr = nullptr;
            const float* bg_image_ptr = nullptr;

            if (use_bg_image) {
                // Use per-pixel background image - passed directly to gsplat kernel
                core::pin_operands({&bg_image});
                bg_image_ptr = bg_image.ptr<float>();
            } else if (!is_band && bg_color.is_valid() && bg_color.numel() > 0) {
                bg_color.sync_to_stream(fwd_stream);
                core::pin_operands({&bg_color});
                bg_color_ptr = bg_color.ptr<float>();
            }

            // Settings
            const float eps2d = kSplatDilation;
            constexpr float near_plane = 0.01f;
            constexpr float far_plane = 10000.0f;
            constexpr float radius_clip = 0.0f;
            constexpr uint32_t tile_size = 16;
            const bool calc_compensations = false;
            const float* K_ptr = K_tensor.ptr<float>();

            // Distortion coefficients. CPU tensors are uploaded through the
            // persistent pinned staging (distinct slots from K). Device tensors
            // are reused as-is.
            const core::Tensor radial_dist = viewpoint_camera.radial_distortion();
            const core::Tensor tangential_dist = viewpoint_camera.tangential_distortion();
            core::Tensor radial_cuda, tangential_cuda, thin_prism_cuda;
            const float* radial_ptr = nullptr;
            const float* tangential_ptr = nullptr;
            const float* thin_prism_ptr = nullptr;
            std::array<float, 6> radial_host{};
            std::array<float, 4> aux_host{};
            bool dist_on_host = (!radial_dist.is_valid() || radial_dist.numel() == 0 ||
                                 radial_dist.device() == core::Device::CPU) &&
                                (!tangential_dist.is_valid() || tangential_dist.numel() == 0 ||
                                 tangential_dist.device() == core::Device::CPU);

            auto upload_fixed_dist = [&](const core::Tensor& src, const size_t fixed_size,
                                         core::Tensor& dest, float* host_out) {
                if (!src.is_valid() || src.numel() == 0) {
                    dest = {};
                    return;
                }
                if (src.ndim() != 1 || src.dtype() != core::DataType::Float32 ||
                    src.numel() > fixed_size) {
                    throw std::runtime_error("Invalid camera distortion coefficient tensor");
                }
                const size_t copy_n = src.numel();
                if (src.device() == core::Device::CUDA && src.is_contiguous() &&
                    copy_n == fixed_size) {
                    dest = src;
                    if (dest.stream() != fwd_stream) {
                        dest.set_stream(fwd_stream);
                    }
                    return;
                }
                core::Tensor host = src;
                if (!host.is_contiguous()) {
                    host = host.contiguous();
                }
                if (host.device() != core::Device::CPU) {
                    host = host.cpu();
                }
                std::array<float, 6> padded{};
                std::memcpy(padded.data(), host.ptr<float>(), copy_n * sizeof(float));
                if (host_out != nullptr) {
                    std::memcpy(host_out, padded.data(), fixed_size * sizeof(float));
                }
                gsplat_thread_caches.staging.copy_to(
                    dest, padded.data(), fixed_size, fwd_stream);
            };

            {
                switch (camera_model) {
                case CameraModelType::THIN_PRISM_FISHEYE:
                    if (radial_dist.is_valid() && radial_dist.numel() > 0) {
                        if (radial_dist.numel() != 4) {
                            throw std::runtime_error(
                                "Thin-prism fisheye requires four radial coefficients");
                        }
                        upload_fixed_dist(radial_dist, 4, gsplat_thread_caches.radial, radial_host.data());
                        radial_cuda = gsplat_thread_caches.radial;
                    }
                    if (tangential_dist.is_valid() && tangential_dist.numel() > 0) {
                        if (tangential_dist.numel() != 4) {
                            throw std::runtime_error(
                                "Thin-prism fisheye requires four tangential and prism coefficients");
                        }
                        upload_fixed_dist(tangential_dist, 4, gsplat_thread_caches.thin_prism, aux_host.data());
                        thin_prism_cuda = gsplat_thread_caches.thin_prism;
                    }
                    break;
                case CameraModelType::FISHEYE:
                    if (radial_dist.is_valid() && radial_dist.numel() > 0) {
                        upload_fixed_dist(radial_dist, 4, gsplat_thread_caches.radial, radial_host.data());
                        radial_cuda = gsplat_thread_caches.radial;
                    }
                    break;
                case CameraModelType::PINHOLE: {
                    if (radial_dist.is_valid() && radial_dist.numel() > 0) {
                        const size_t radial_count = radial_dist.numel();
                        if (radial_count > 3 && radial_count != 6) {
                            throw std::runtime_error(
                                "Pinhole cameras require at most three polynomial radial coefficients or six rational radial coefficients");
                        }
                        upload_fixed_dist(radial_dist, 6, gsplat_thread_caches.radial, radial_host.data());
                        radial_cuda = gsplat_thread_caches.radial;
                    }
                    if (tangential_dist.is_valid() && tangential_dist.numel() > 0) {
                        if (tangential_dist.numel() != 2) {
                            throw std::runtime_error(
                                "Pinhole cameras require two tangential coefficients");
                        }
                        upload_fixed_dist(tangential_dist, 2, gsplat_thread_caches.tangential, aux_host.data());
                        tangential_cuda = gsplat_thread_caches.tangential;
                    }
                    break;
                }
                default:
                    break;
                }
            }
            if (radial_cuda.is_valid() && radial_cuda.numel() > 0) {
                radial_ptr = radial_cuda.ptr<float>();
            }
            if (tangential_cuda.is_valid() && tangential_cuda.numel() > 0) {
                tangential_ptr = tangential_cuda.ptr<float>();
            }
            if (thin_prism_cuda.is_valid() && thin_prism_cuda.numel() > 0) {
                thin_prism_ptr = thin_prism_cuda.ptr<float>();
            }

            // Rolling shutter: gsplat interpolates between the first and last readout line
            // of the render window, and the reference pose keeps view directions and per-splat
            // features. The equirectangular projection has no shutter type.
            const auto& shutter_motion = viewpoint_camera.rolling_shutter();
            core::Tensor shutter_viewmats;
            const float* shutter_viewmats_ptr = nullptr;
            ShutterType shutter_type = ShutterType::GLOBAL;
            if (shutter_motion && camera_model != CameraModelType::EQUIRECTANGULAR) {
                const bool rows = shutter_motion->readout_rows;
                const int full_extent = static_cast<int>(rows ? full_image_height : full_image_width);
                const int offset = rows ? tile_y_offset : tile_x_offset;
                const int extent = static_cast<int>(rows ? image_height : image_width);
                // gsplat's relative readout time divides by extent - 1.
                if (extent > 1) {
                    const auto pose_ver = viewpoint_camera.pose_version();
                    auto& cached = gsplat_thread_caches.shutter_poses[viewpoint_camera.uid()];
                    const bool hit =
                        cached.pose_version == pose_ver &&
                        cached.full_extent == full_extent &&
                        cached.offset == offset &&
                        cached.extent == extent &&
                        cached.motion.readout_rows == shutter_motion->readout_rows &&
                        cached.motion.rotation == shutter_motion->rotation &&
                        cached.motion.displacement == shutter_motion->displacement;
                    if (!hit) {
                        auto R_host = viewpoint_camera.R().cpu().contiguous();
                        auto T_host = viewpoint_camera.T().cpu().contiguous();
                        std::array<float, 9> rotation{};
                        std::array<float, 3> translation{};
                        std::memcpy(rotation.data(), R_host.ptr<float>(), sizeof(rotation));
                        std::memcpy(translation.data(), T_host.ptr<float>(), sizeof(translation));
                        const auto poses = rolling_shutter_window_poses(
                            *shutter_motion, rotation, translation, full_extent, offset, extent);
                        std::copy(poses.first.begin(), poses.first.end(), cached.packed.begin());
                        std::copy(poses.last.begin(), poses.last.end(), cached.packed.begin() + 16);
                        cached.pose_version = pose_ver;
                        cached.full_extent = full_extent;
                        cached.offset = offset;
                        cached.extent = extent;
                        cached.motion = *shutter_motion;
                    }
                    gsplat_thread_caches.staging.copy_to(
                        gsplat_thread_caches.shutter_viewmats, cached.packed.data(), cached.packed.size(), fwd_stream);
                    shutter_viewmats = gsplat_thread_caches.shutter_viewmats;
                    shutter_viewmats_ptr = shutter_viewmats.ptr<float>();
                    shutter_type = rows ? ShutterType::ROLLING_TOP_TO_BOTTOM : ShutterType::ROLLING_LEFT_TO_RIGHT;
                }
            }

            UnscentedTransformParameters ut_params;

            // Calculate buffer dimensions
            const uint32_t N = static_cast<uint32_t>(means.shape()[0]);
            const uint32_t C = 1;                                   // Single camera
            const uint32_t K = (sh_degree + 1u) * (sh_degree + 1u); // active SH coefficients including sh0
            const uint32_t H = image_height;
            const uint32_t W = image_width;
            const uint32_t num_tiles_y = (H + tile_size - 1) / tile_size;
            const uint32_t num_tiles_x = (W + tile_size - 1) / tile_size;

            // Determine channels based on render mode
            uint32_t channels = 3;
            if (render_mode == GsplatRenderMode::D || render_mode == GsplatRenderMode::ED) {
                channels = 1;
            } else if (render_mode == GsplatRenderMode::RGB_D || render_mode == GsplatRenderMode::RGB_ED) {
                channels = 4;
            } else if (render_mode == GsplatRenderMode::RGB_D_N) {
                channels = 8;
            }

            // Median depth needs the splat depth channel and the whole image.
            core::Tensor median_depth_tensor;
            core::Tensor median_ids_tensor;
            core::Tensor median_deltas_tensor;
            float* median_depth =
                (median_depth_in != nullptr && channels != 3 && tile_width == 0 && tile_height == 0)
                    ? median_depth_in
                    : nullptr;
            if (median_depth == nullptr && render_mode == GsplatRenderMode::RGB_D_N &&
                tile_width == 0 && tile_height == 0) {
                auto& cached_median = gsplat_thread_caches.median_depth_chw;
                const core::TensorShape median_shape = {1UL, static_cast<size_t>(H), static_cast<size_t>(W)};
                if (!cached_median.is_valid() || cached_median.shape() != median_shape) {
                    cached_median = core::Tensor::empty(median_shape, core::Device::CUDA, core::DataType::Float32);
                }
                if (cached_median.stream() != fwd_stream) {
                    cached_median.set_stream(fwd_stream);
                }
                median_depth_tensor = cached_median;
                median_depth = cached_median.ptr<float>();
            }
            int32_t* median_ids_ptr = nullptr;
            float* median_deltas_ptr = nullptr;
            if (median_depth != nullptr) {
                auto& cached_ids = gsplat_thread_caches.median_ids_hw;
                const core::TensorShape ids_shape = {static_cast<size_t>(H), static_cast<size_t>(W)};
                if (!cached_ids.is_valid() || cached_ids.shape() != ids_shape) {
                    cached_ids = core::Tensor::empty(ids_shape, core::Device::CUDA, core::DataType::Int32);
                }
                if (cached_ids.stream() != fwd_stream) {
                    cached_ids.set_stream(fwd_stream);
                }
                median_ids_tensor = cached_ids;
                median_ids_ptr = cached_ids.ptr<int32_t>();

                auto& cached_deltas = gsplat_thread_caches.median_deltas_hw;
                if (!cached_deltas.is_valid() || cached_deltas.shape() != ids_shape) {
                    cached_deltas = core::Tensor::empty(ids_shape, core::Device::CUDA, core::DataType::Float32);
                }
                if (cached_deltas.stream() != fwd_stream) {
                    cached_deltas.set_stream(fwd_stream);
                }
                median_deltas_tensor = cached_deltas;
                median_deltas_ptr = cached_deltas.ptr<float>();
            }

            // Weighted pixels decide which sub-tiles get pairs; only whole-frame renders.
            // Build tile_sub_masks BEFORE projection_ut_3dgs_compact so ignored/black-corner
            // splats are rejected before VisibleSplat compaction, SH/SB eval, and depth sort.
            // Keep feature_bg deferred until after nnz D2H copy to overlap CPU wakeup latency.
            core::Tensor tile_sub_masks;
            uint32_t* d_active_max_r_px_ptr = nullptr;
            const bool need_tile_sub_masks =
                pixel_weights.is_valid() && tile_width == 0 && tile_height == 0 &&
                pixel_weights.dtype() == core::DataType::Float32 && pixel_weights.is_contiguous() &&
                pixel_weights.device() == core::Device::CUDA && pixel_weights.numel() == size_t{H} * W;
            if (need_tile_sub_masks) {
                pixel_weights.sync_to_stream(fwd_stream);
                core::pin_operands({&pixel_weights});
                auto& cached = gsplat_thread_caches.tile_sub_masks;
                const core::TensorShape shape{num_tiles_y, num_tiles_x};
                if (!cached.is_valid() || cached.shape() != shape) {
                    cached = core::Tensor::empty(shape, core::Device::CUDA, core::DataType::Int32);
                } else {
                    cached.sync_to_stream(fwd_stream);
                }
                tile_sub_masks = cached;
                tile_sub_masks.set_stream(fwd_stream);
                if (camera_model == CameraModelType::FISHEYE && !calc_compensations &&
                    k00 > 0.0f && k11 > 0.0f) {
                    auto& r_cached = gsplat_thread_caches.active_max_r_px_bits;
                    if (!r_cached.is_valid() || r_cached.numel() != 1u) {
                        r_cached = core::Tensor::empty({1u}, core::Device::CUDA, core::DataType::Int32);
                    } else {
                        r_cached.sync_to_stream(fwd_stream);
                    }
                    r_cached.set_stream(fwd_stream);
                    d_active_max_r_px_ptr = reinterpret_cast<uint32_t*>(r_cached.ptr<int32_t>());
                }
                gsplat_lfs::launch_tile_sub_masks_from_pixels(
                    pixel_weights.ptr<float>(), W, H, tile_size, num_tiles_x, num_tiles_y,
                    reinterpret_cast<uint32_t*>(tile_sub_masks.ptr<int32_t>()), fwd_stream, cull_margin,
                    k02, k12, d_active_max_r_px_ptr);
            }
            const auto* const tile_sub_masks_ptr =
                tile_sub_masks.is_valid() ? reinterpret_cast<const uint32_t*>(tile_sub_masks.ptr<int32_t>()) : nullptr;
            core::Tensor feature_bg;
            bool deferred_aux_launched = false;
            auto launch_deferred_aux = [&]() {
                if (deferred_aux_launched)
                    return;
                deferred_aux_launched = true;
                if (channels != 3) {
                    auto& cached_bg = gsplat_thread_caches.geometry_bg;
                    if (!cached_bg.is_valid() || cached_bg.numel() != channels)
                        cached_bg = core::Tensor::empty({channels}, core::Device::CUDA);
                    feature_bg = cached_bg;
                    feature_bg.set_stream(fwd_stream);
                    feature_bg.zero_();
                    if (channels > 1 && bg_color_ptr) {
                        LFS_CUDA_CHECK(cudaMemcpyAsync(feature_bg.ptr<float>(), bg_color_ptr, 3 * sizeof(float), cudaMemcpyDeviceToDevice, fwd_stream));
                    }
                    bg_color_ptr = feature_bg.ptr<float>();
                }
            };

            // Cache static camera-space unit rays per intrinsic configuration for non-pinhole/non-ortho cameras.
            core::Tensor cached_unit_rays_tensor;
            const float* cached_unit_rays_ptr = nullptr;
            if (dist_on_host && tile_width == 0 && tile_height == 0 &&
                camera_model != CameraModelType::PINHOLE && camera_model != CameraModelType::ORTHO) {
                const UnitRayCacheKey ray_key{
                    .camera_model = static_cast<int>(camera_model),
                    .width = W,
                    .height = H,
                    .fx = k00,
                    .fy = k11,
                    .cx = k02,
                    .cy = k12,
                    .radial = radial_host,
                    .aux = aux_host,
                };
                auto& cache = gsplat_thread_caches.unit_rays_cache;
                const uint64_t tick = ++gsplat_thread_caches.unit_rays_clock;
                UnitRayCacheEntry* hit = nullptr;
                for (auto& entry : cache) {
                    if (entry.key == ray_key && entry.rays.is_valid()) {
                        hit = &entry;
                        break;
                    }
                }
                if (hit != nullptr) {
                    hit->last_used = tick;
                    cached_unit_rays_tensor = hit->rays;
                    cached_unit_rays_tensor.sync_to_stream(fwd_stream);
                } else {
                    const core::TensorShape ray_shape{H, W, 3UL};
                    auto rays_buf = core::Tensor::empty(ray_shape, core::Device::CUDA);
                    rays_buf.set_stream(fwd_stream);
                    gsplat_lfs::geometry_camera_rays(
                        rays_buf.ptr<float>(), W, H, K_ptr, camera_model,
                        radial_ptr, tangential_ptr, thin_prism_ptr, fwd_stream);
                    constexpr size_t kMaxUnitRayCacheEntries = 16;
                    if (cache.size() < kMaxUnitRayCacheEntries) {
                        cache.push_back(UnitRayCacheEntry{ray_key, rays_buf, tick});
                    } else {
                        auto lru = std::min_element(cache.begin(), cache.end(),
                                                    [](const UnitRayCacheEntry& a, const UnitRayCacheEntry& b) {
                                                        return a.last_used < b.last_used;
                                                    });
                        *lru = UnitRayCacheEntry{ray_key, rays_buf, tick};
                    }
                    cached_unit_rays_tensor = std::move(rays_buf);
                }
                cached_unit_rays_ptr = cached_unit_rays_tensor.ptr<float>();
            }

            // Calculate total memory needed (with alignment)
            auto align = [](size_t size, size_t alignment = 128) {
                return (size + alignment - 1) & ~(alignment - 1);
            };
            auto align256 = [](size_t size) {
                return (size + 255u) & ~size_t{255};
            };

            auto phase_arena = std::make_shared<RasterizerPhaseArena>(
                arena.get_allocator(frame_id, "gsplat.phase_arena"), fwd_stream,
                std::getenv("GSPLAT_PHASE_POISON") != nullptr);
            phase_arena->begin_phase(RasterizerPhaseArena::Phase::Forward, 0);
            auto make_fwd_oom_error = [](const size_t bytes) {
                return geosun::splat::Exception(geosun::splat::make_error(geosun::splat::ErrorInit{
                    .code = geosun::splat::ErrorCode::ResourceExhausted,
                    .domain = geosun::splat::ErrorDomain::CUDA,
                    .user_message = "Ran out of GPU memory while rendering during training.",
                    .detail = std::format("gsplat forward arena allocation failed ({} bytes)", bytes),
                    .detection = LFS_SOURCE_SITE_CURRENT(),
                }));
            };
            auto phase_alloc_fwd = [&phase_arena, &make_fwd_oom_error](const size_t bytes) -> char* {
                if (bytes == 0)
                    return nullptr;
                char* ptr = nullptr;
                try {
                    ptr = phase_arena->allocator(RasterizerPhaseArena::Phase::Forward)(bytes);
                } catch (const std::runtime_error&) {
                    throw make_fwd_oom_error(bytes);
                }
                if (!ptr)
                    throw make_fwd_oom_error(bytes);
                return ptr;
            };

            uint32_t nnz = 0;
            uint32_t buf_n = N;
            int32_t* vis_gids_ptr_out = nullptr;
            int32_t* radii_ptr_out = nullptr;
            float* means2d_ptr_out = nullptr;
            float* depths_ptr_out = nullptr;
            float* conics_ptr_out = nullptr;
            float* compensations_ptr_out = nullptr;
            float* dilations_ptr_out = nullptr;
            gsplat_lfs::VisibleSplat* visible_splats_ptr_out = nullptr;
            bool skip_projection = false;
            bool vis_gids_direct_in_cache = false;
            bool profile_fwd_started = false;
            const bool use_compact_proj = (C == 1 && N > 0 && !use_deterministic_projection());

            float precomp_fisheye_max_angle = -1.0f;
            if (dist_on_host &&
                (camera_model == CameraModelType::FISHEYE ||
                 camera_model == CameraModelType::THIN_PRISM_FISHEYE) &&
                k00 > 0.0f && k11 > 0.0f) {
                const float max_diag_x = std::max(static_cast<float>(image_width) - k02, k02);
                const float max_diag_y = std::max(static_cast<float>(image_height) - k12, k12);
                const float max_radius_pixels =
                    std::sqrt(max_diag_x * max_diag_x + max_diag_y * max_diag_y);
                const float max_distorted_radius =
                    std::max(max_radius_pixels / k00, max_radius_pixels / k11);
                precomp_fisheye_max_angle =
                    geosun::splat::core::fisheye::compute_fisheye_max_angle<float>(
                        radial_host[0], radial_host[1], radial_host[2], radial_host[3],
                        max_distorted_radius);
            }

            const ChunkCullMode effective_chunk_cull_mode =
                is_band ? ChunkCullMode::ReadOnly : chunk_cull_mode;
            if (use_compact_proj) {
                gsplat_lfs::GutSubstageProfiler::instance().begin_fwd(N, fwd_stream);
                profile_fwd_started = true;

                core::Tensor chunk_aabb_hold;
                const float* chunk_aabb_ptr = nullptr;
                core::Tensor chunk_max_ls_hold;
                const float* chunk_max_ls_ptr = nullptr;
                if (effective_chunk_cull_mode != ChunkCullMode::Off && N >= 4096u) {
                    chunk_aabb_hold = gaussian_model.snapshot_valid_chunk_aabb(N);
                    if (chunk_aabb_hold.is_valid()) {
                        chunk_aabb_hold.sync_to_stream(fwd_stream);
                        chunk_aabb_ptr = chunk_aabb_hold.ptr<float>();
                    } else if (effective_chunk_cull_mode == ChunkCullMode::BuildIfMissing) {
                        means.sync_to_stream(fwd_stream);
                        float* const built_aabb = gaussian_model.ensure_chunk_aabb(N, fwd_stream);
                        gsplat_lfs::launch_build_chunk_aabb(means_ptr, N, built_aabb, fwd_stream);
                        gaussian_model.mark_chunk_aabb_valid(N, fwd_stream);
                        chunk_aabb_hold = gaussian_model.snapshot_valid_chunk_aabb(N);
                        chunk_aabb_ptr = chunk_aabb_hold.is_valid() ? chunk_aabb_hold.ptr<float>() : built_aabb;
                    }
                    if (chunk_aabb_ptr != nullptr && d_active_max_r_px_ptr != nullptr) {
                        chunk_max_ls_hold = gaussian_model.snapshot_valid_chunk_max_log_scale(N);
                        if (chunk_max_ls_hold.is_valid()) {
                            chunk_max_ls_hold.sync_to_stream(fwd_stream);
                            chunk_max_ls_ptr = chunk_max_ls_hold.ptr<float>();
                        } else if (effective_chunk_cull_mode == ChunkCullMode::BuildIfMissing) {
                            raw_scales.sync_to_stream(fwd_stream);
                            float* const built_max_s = gaussian_model.ensure_chunk_max_log_scale(N, fwd_stream);
                            kernels::launch_build_chunk_max_log_scale(raw_scales.ptr<float>(), N, built_max_s, fwd_stream);
                            gaussian_model.mark_chunk_max_log_scale_valid(N, fwd_stream);
                            chunk_max_ls_hold = gaussian_model.snapshot_valid_chunk_max_log_scale(N);
                            chunk_max_ls_ptr = chunk_max_ls_hold.is_valid() ? chunk_max_ls_hold.ptr<float>() : built_max_s;
                        }
                    }
                }

                const auto& peak_tracker = gsplat_thread_caches.vis_nnz_peak;
                uint32_t spec_vis_cap = std::min<uint32_t>(
                    N, std::max<uint32_t>(65536u, static_cast<uint32_t>(align256(N / 4u))));
                if (peak_tracker.has_samples()) {
                    const size_t grown = (peak_tracker.peak() * 9u + 7u) / 8u;
                    spec_vis_cap = static_cast<uint32_t>(
                        std::min<size_t>(N, std::max<size_t>(65536u, align256(grown))));
                }
                if (!gsplat_thread_caches.h_nnz_pinned) {
                    LFS_CUDA_CHECK(cudaMallocHost(&gsplat_thread_caches.h_nnz_pinned, 2u * sizeof(uint32_t)));
                }
                if (!gsplat_thread_caches.nnz_event) {
                    LFS_CUDA_CHECK(cudaEventCreateWithFlags(&gsplat_thread_caches.nnz_event, cudaEventDisableTiming));
                }

                const bool want_cached_vis = (tile_width == 0 && tile_height == 0);
                const bool track_cull = gsplat_lfs::gut_profile_enabled() && (chunk_aabb_ptr != nullptr);
                uint32_t culled_blocks_last = 0u;
                const size_t proj_mark = phase_arena->mark();
                size_t after_compact_mark = proj_mark;
                auto run_compact_pass = [&](const uint32_t cap, const bool direct_to_cache) {
                    const size_t c_vis_size =
                        direct_to_cache ? 0u : align(static_cast<size_t>(cap) * sizeof(int32_t));
                    const size_t c_radii_size = align(static_cast<size_t>(cap) * 2u * sizeof(int32_t));
                    const size_t c_means2d_size = align(static_cast<size_t>(cap) * 2u * sizeof(float));
                    const size_t c_depths_size = align(static_cast<size_t>(cap) * sizeof(float));
                    const size_t c_conics_size = align(static_cast<size_t>(cap) * 3u * sizeof(float));
                    const size_t c_comp_size =
                        calc_compensations ? align(2u * static_cast<size_t>(cap) * sizeof(float)) : 0u;
                    const size_t c_vs_size =
                        align(static_cast<size_t>(cap) * sizeof(gsplat_lfs::VisibleSplat));
                    const size_t c_total_size = c_vis_size + c_radii_size + c_means2d_size +
                                                c_depths_size + c_conics_size + c_comp_size + c_vs_size;

                    char* c_blob = phase_alloc_fwd(c_total_size);
                    char* cp = c_blob;
                    if (direct_to_cache) {
                        auto& cached_vis = gsplat_thread_caches.vis_gids;
                        if (!cached_vis.is_valid() || cached_vis.numel() < cap) {
                            const size_t new_cap = std::max<size_t>(
                                cap, cached_vis.is_valid() ? (cached_vis.numel() * 5u) / 4u : 0u);
                            cached_vis = core::Tensor::empty(
                                {new_cap}, core::Device::CUDA, core::DataType::Int32);
                        }
                        cached_vis.sync_to_stream(fwd_stream);
                        cached_vis.set_stream(fwd_stream);
                        ++gsplat_thread_caches.vis_gids_generation;
                        vis_gids_ptr_out = cached_vis.ptr<int32_t>();
                        vis_gids_direct_in_cache = true;
                    } else {
                        vis_gids_ptr_out = reinterpret_cast<int32_t*>(cp);
                        cp += c_vis_size;
                        vis_gids_direct_in_cache = false;
                    }
                    radii_ptr_out = reinterpret_cast<int32_t*>(cp);
                    cp += c_radii_size;
                    means2d_ptr_out = reinterpret_cast<float*>(cp);
                    cp += c_means2d_size;
                    depths_ptr_out = reinterpret_cast<float*>(cp);
                    cp += c_depths_size;
                    conics_ptr_out = reinterpret_cast<float*>(cp);
                    cp += c_conics_size;
                    if (calc_compensations) {
                        compensations_ptr_out = reinterpret_cast<float*>(cp);
                        dilations_ptr_out = compensations_ptr_out + cap;
                        cp += c_comp_size;
                    } else {
                        compensations_ptr_out = nullptr;
                        dilations_ptr_out = nullptr;
                    }
                    visible_splats_ptr_out = reinterpret_cast<gsplat_lfs::VisibleSplat*>(cp);

                    after_compact_mark = phase_arena->mark();
                    auto* d_nnz_ptr = reinterpret_cast<uint32_t*>(
                        phase_alloc_fwd((track_cull ? 2u : 1u) * sizeof(uint32_t)));
                    uint32_t* const d_culled_ptr = track_cull ? (d_nnz_ptr + 1) : nullptr;

                    {
                        gsplat_lfs::GutProfScope prof_proj(gsplat_lfs::GutProfStage::ProjUT, fwd_stream);
                        gsplat_lfs::projection_ut_3dgs_compact(
                            means_ptr, quats_ptr, scales_ptr, opacities_ptr,
                            shutter_viewmats_ptr ? shutter_viewmats_ptr : viewmat_ptr,
                            shutter_viewmats_ptr ? shutter_viewmats_ptr + 16 : nullptr,
                            K_ptr, N, image_width, image_height,
                            eps2d, near_plane, far_plane, radius_clip, calc_compensations,
                            camera_model, ut_params, shutter_type,
                            radial_ptr, tangential_ptr, thin_prism_ptr,
                            cap, vis_gids_ptr_out, radii_ptr_out, means2d_ptr_out, depths_ptr_out,
                            conics_ptr_out, compensations_ptr_out, dilations_ptr_out,
                            visible_splats_ptr_out, d_nnz_ptr, fwd_stream,
                            chunk_aabb_ptr, d_culled_ptr, precomp_fisheye_max_angle,
                            tile_sub_masks_ptr, tile_size, num_tiles_x, num_tiles_y,
                            chunk_max_ls_ptr, d_active_max_r_px_ptr, chunk_log_scale_offset);
                    }

                    gsplat_thread_caches.h_nnz_pinned[0] = std::numeric_limits<uint32_t>::max();
                    if (track_cull) {
                        gsplat_thread_caches.h_nnz_pinned[1] = std::numeric_limits<uint32_t>::max();
                    }
                    LFS_CUDA_CHECK_MSG(
                        cudaMemcpyAsync(gsplat_thread_caches.h_nnz_pinned, d_nnz_ptr,
                                        (track_cull ? 2u : 1u) * sizeof(uint32_t),
                                        cudaMemcpyDeviceToHost, fwd_stream),
                        "gsplat forward compact vis count D2H");
                    LFS_CUDA_CHECK_MSG(
                        cudaEventRecord(gsplat_thread_caches.nnz_event, fwd_stream),
                        "gsplat forward compact vis count event");
                    // Enqueue independent feature_bg work on fwd_stream BEFORE
                    // waiting on nnz_event so the GPU stays busy while the CPU wakes up and carves buffers.
                    launch_deferred_aux();
                    nnz = wait_pinned_scalar_with_event<uint32_t>(
                        &gsplat_thread_caches.h_nnz_pinned[0],
                        std::numeric_limits<uint32_t>::max(),
                        gsplat_thread_caches.nnz_event,
                        "gsplat forward compact vis count sync");
                    if (track_cull) {
                        culled_blocks_last = wait_pinned_scalar_with_event<uint32_t>(
                            &gsplat_thread_caches.h_nnz_pinned[1],
                            std::numeric_limits<uint32_t>::max(),
                            gsplat_thread_caches.nnz_event,
                            "gsplat forward compact culled blocks sync");
                    }
                };

                run_compact_pass(spec_vis_cap, want_cached_vis);
                LFS_ASSERT(nnz <= N);
                if (nnz > spec_vis_cap) {
                    phase_arena->rewind(proj_mark);
                    const uint32_t retry_cap = static_cast<uint32_t>(std::min<size_t>(
                        static_cast<size_t>(N),
                        std::max<size_t>(size_t{65536}, align256(static_cast<size_t>(nnz)))));
                    run_compact_pass(retry_cap, want_cached_vis);
                    LFS_ASSERT(nnz <= retry_cap);
                }
                if (track_cull) {
                    gsplat_lfs::GutSubstageProfiler::instance().record_chunk_cull(
                        culled_blocks_last, (N + 255u) / 256u);
                }
                gsplat_lfs::GutSubstageProfiler::instance().record_vis_nnz(nnz);
                phase_arena->rewind(after_compact_mark);
                gsplat_thread_caches.vis_nnz_peak.observe(nnz);
                buf_n = std::max<uint32_t>(nnz, 1u);
                skip_projection = true;
            } else if (C == 1 && N > 0) {
                gsplat_lfs::GutSubstageProfiler::instance().begin_fwd(N, fwd_stream);
                profile_fwd_started = true;
                vis_gids_ptr_out = reinterpret_cast<int32_t*>(
                    phase_alloc_fwd(static_cast<size_t>(N) * sizeof(int32_t)));
                auto* vis_mask_ptr = reinterpret_cast<uint8_t*>(
                    phase_alloc_fwd(static_cast<size_t>(N) * sizeof(uint8_t)));
                auto* d_nnz_ptr = reinterpret_cast<uint32_t*>(
                    phase_alloc_fwd(sizeof(uint32_t)));
                const size_t cub_ws_bytes = gsplat_lfs::query_vis_select_workspace_bytes(N, fwd_stream);
                void* cub_ws_ptr = phase_alloc_fwd(std::max<size_t>(cub_ws_bytes, size_t{1}));

                {
                    gsplat_lfs::GutProfScope prof_proj(gsplat_lfs::GutProfStage::ProjUT, fwd_stream);
                    gsplat_lfs::projection_ut_3dgs_cull_and_select(
                        means_ptr, quats_ptr, scales_ptr, opacities_ptr,
                        shutter_viewmats_ptr ? shutter_viewmats_ptr : viewmat_ptr,
                        shutter_viewmats_ptr ? shutter_viewmats_ptr + 16 : nullptr,
                        K_ptr, N, image_width, image_height,
                        eps2d, near_plane, far_plane, radius_clip, calc_compensations,
                        camera_model, ut_params, shutter_type,
                        radial_ptr, tangential_ptr, thin_prism_ptr,
                        vis_mask_ptr, vis_gids_ptr_out, d_nnz_ptr,
                        cub_ws_ptr, cub_ws_bytes, fwd_stream);
                }

                if (!gsplat_thread_caches.h_nnz_pinned) {
                    LFS_CUDA_CHECK(cudaMallocHost(&gsplat_thread_caches.h_nnz_pinned, 2u * sizeof(uint32_t)));
                }
                if (!gsplat_thread_caches.nnz_event) {
                    LFS_CUDA_CHECK(cudaEventCreateWithFlags(&gsplat_thread_caches.nnz_event, cudaEventDisableTiming));
                }
                *gsplat_thread_caches.h_nnz_pinned = std::numeric_limits<uint32_t>::max();
                LFS_CUDA_CHECK_MSG(
                    cudaMemcpyAsync(gsplat_thread_caches.h_nnz_pinned, d_nnz_ptr, sizeof(uint32_t),
                                    cudaMemcpyDeviceToHost, fwd_stream),
                    "gsplat forward vis count D2H");
                LFS_CUDA_CHECK_MSG(
                    cudaEventRecord(gsplat_thread_caches.nnz_event, fwd_stream),
                    "gsplat forward vis count event");
                launch_deferred_aux();
                nnz = wait_pinned_scalar_with_event<uint32_t>(
                    gsplat_thread_caches.h_nnz_pinned,
                    std::numeric_limits<uint32_t>::max(),
                    gsplat_thread_caches.nnz_event,
                    "gsplat forward vis count sync");
                LFS_ASSERT(nnz <= N);

                buf_n = std::max<uint32_t>(nnz, 1u);
                phase_arena->rewind(align256(static_cast<size_t>(buf_n) * sizeof(int32_t)));
            }
            launch_deferred_aux();

            // Buffer sizes in bytes (compacted to surviving per-view splats when C == 1)
            const size_t radii_size = skip_projection ? 0 : align(static_cast<size_t>(C) * buf_n * 2 * sizeof(int32_t));
            const size_t means2d_size = skip_projection ? 0 : align(static_cast<size_t>(C) * buf_n * 2 * sizeof(float));
            const size_t depths_size = skip_projection ? 0 : align(static_cast<size_t>(C) * buf_n * sizeof(float));
            const bool need_dirs = !is_band && (sh_degree > 0 || sb_active);
            const size_t dirs_size = need_dirs ? align(static_cast<size_t>(C) * buf_n * 3 * sizeof(float)) : 0;
            const size_t conics_size = skip_projection ? 0 : align(static_cast<size_t>(C) * buf_n * 3 * sizeof(float));
            // The mip filter writes the compensations and, after them, the dilations.
            const size_t compensations_size =
                (!skip_projection && calc_compensations) ? align(2 * static_cast<size_t>(C) * buf_n * sizeof(float)) : 0;
            const size_t tiles_per_gauss_size = align(static_cast<size_t>(C) * buf_n * sizeof(int32_t));
            const size_t tile_offsets_size =
                align((C * num_tiles_y * num_tiles_x + 1u) * sizeof(int32_t));
            const uint32_t color_stride =
                is_band ? 0u : gsplat_lfs::splat_color_stride_for_channels(channels);
            const size_t colors_size =
                is_band ? 0u : align(static_cast<size_t>(C) * buf_n * color_stride * sizeof(float));
            const size_t last_ids_size = align(C * H * W * sizeof(int32_t));

            const size_t total_size = radii_size + means2d_size + depths_size + dirs_size +
                                      conics_size + compensations_size + tiles_per_gauss_size +
                                      tile_offsets_size + colors_size + last_ids_size;

            // Allocate compacted per-view buffers from phase_arena and retain prefix alongside vis_gids.
            char* blob = phase_alloc_fwd(total_size);

            // Carve out buffers (aligned)
            char* ptr = blob;
            if (!skip_projection) {
                radii_ptr_out = reinterpret_cast<int32_t*>(ptr);
                ptr += radii_size;
                means2d_ptr_out = reinterpret_cast<float*>(ptr);
                ptr += means2d_size;
                depths_ptr_out = reinterpret_cast<float*>(ptr);
                ptr += depths_size;
            }
            auto* dirs_ptr_out = reinterpret_cast<float*>(ptr);
            ptr += dirs_size;
            if (!skip_projection) {
                conics_ptr_out = reinterpret_cast<float*>(ptr);
                ptr += conics_size;
                if (calc_compensations) {
                    compensations_ptr_out = reinterpret_cast<float*>(ptr);
                    dilations_ptr_out = compensations_ptr_out + static_cast<size_t>(C) * buf_n;
                    ptr += compensations_size;
                }
            }
            auto* tiles_per_gauss_ptr = reinterpret_cast<int32_t*>(ptr);
            ptr += tiles_per_gauss_size;
            auto* tile_offsets_ptr_out = reinterpret_cast<int32_t*>(ptr);
            ptr += tile_offsets_size;
            auto* colors_ptr_out = is_band ? nullptr : reinterpret_cast<float*>(ptr);
            ptr += colors_size;
            auto* last_ids_ptr_out = reinterpret_cast<int32_t*>(ptr);

            phase_arena->retain_current();

            auto& cached_image_chw = gsplat_thread_caches.image_chw;
            auto& cached_alpha_chw = gsplat_thread_caches.alpha_chw;
            auto& cached_depth_chw = gsplat_thread_caches.depth_chw;
            const core::TensorShape image_shape = {
                static_cast<size_t>(channels), static_cast<size_t>(H), static_cast<size_t>(W)};
            // BAND returns a dedicated [3, H, W] allocation so consecutive views never alias TLS memory.
            core::Tensor band_image_chw;
            float* render_colors_ptr_out = nullptr;
            if (is_band) {
                band_image_chw = core::Tensor::empty(image_shape, core::Device::CUDA, core::DataType::Float32);
                band_image_chw.set_stream(fwd_stream);
                render_colors_ptr_out = band_image_chw.ptr<float>();
            } else {
                if (!cached_image_chw.is_valid() || cached_image_chw.shape() != image_shape) {
                    cached_image_chw = core::Tensor::empty(image_shape, core::Device::CUDA, core::DataType::Float32);
                }
                if (cached_image_chw.stream() != fwd_stream) {
                    cached_image_chw.set_stream(fwd_stream);
                }
                render_colors_ptr_out = cached_image_chw.ptr<float>();
            }
            const core::TensorShape alpha_shape = {1UL, static_cast<size_t>(H), static_cast<size_t>(W)};
            if (!cached_alpha_chw.is_valid() || cached_alpha_chw.shape() != alpha_shape) {
                cached_alpha_chw = core::Tensor::empty(alpha_shape, core::Device::CUDA, core::DataType::Float32);
            }
            if (cached_alpha_chw.stream() != fwd_stream) {
                cached_alpha_chw.set_stream(fwd_stream);
            }
            float* const render_alphas_ptr_out = cached_alpha_chw.ptr<float>();

            // Setup result struct
            gsplat_lfs::RasterizeWithSHResult result{
                .render_colors = render_colors_ptr_out,
                .render_alphas = render_alphas_ptr_out,
                .radii = radii_ptr_out,
                .means2d = means2d_ptr_out,
                .depths = depths_ptr_out,
                .colors = colors_ptr_out,
                .dirs = need_dirs ? dirs_ptr_out : nullptr,
                .conics = conics_ptr_out,
                .tiles_per_gauss = tiles_per_gauss_ptr,
                .tile_offsets = tile_offsets_ptr_out,
                .last_ids = last_ids_ptr_out,
                .compensations = compensations_ptr_out,
                .dilations = dilations_ptr_out,
                .visible_splats = visible_splats_ptr_out,
                .skip_projection = skip_projection,
                .profile_fwd_started = profile_fwd_started,
                .isect_ids = nullptr,
                .flatten_ids = nullptr,
                .n_isects = 0};

            gsplat_lfs::IntersectArenaHooks arena_hooks{
                .allocate = [phase_arena, make_fwd_oom_error](const size_t bytes) -> char* {
                    if (bytes == 0)
                        return nullptr;
                    char* ptr = nullptr;
                    try {
                        ptr = phase_arena->allocator(RasterizerPhaseArena::Phase::Forward)(bytes);
                    } catch (const std::runtime_error&) {
                        throw make_fwd_oom_error(bytes);
                    }
                    if (!ptr)
                        throw make_fwd_oom_error(bytes);
                    return ptr;
                },
                .mark = [phase_arena]() { return phase_arena->mark(); },
                .rewind = [phase_arena](const size_t m) { phase_arena->rewind(m); },
                .retain_current = [phase_arena]() { phase_arena->retain_current(); },
                .reserve = [phase_arena, make_fwd_oom_error](const size_t bytes) {
                    bool ok = false;
                    try {
                        ok = phase_arena->ensure_capacity(bytes);
                    } catch (const std::runtime_error&) {
                        throw make_fwd_oom_error(bytes);
                    }
                    if (!ok)
                        throw make_fwd_oom_error(bytes);
                },
                .available_bytes = [phase_arena]() -> size_t {
                    size_t reusable = phase_arena ? phase_arena->available_phase_bytes() : 0;
                    if (auto* arena_ptr = geosun::splat::core::GlobalArenaManager::instance().try_get_arena()) {
                        const auto info = arena_ptr->get_memory_info();
                        if (info.arena_capacity > info.current_usage) {
                            reusable += info.arena_capacity - info.current_usage;
                        }
                    }
                    return reusable;
                },
                .retain_outputs = true,
            };

            // Call raw pointer forward API
            const uint32_t active_trainable_n = static_cast<uint32_t>(gaussian_model.active_trainable_count());
            const uint32_t sb_active_count = sb_active ? active_trainable_n : 0u;
            gsplat_lfs::rasterize_from_world_with_sh_fwd(
                means_ptr,
                quats_ptr,
                scales_ptr,
                opacities_ptr,
                sh0_ptr,
                shN_source,
                sh_degree,
                bg_color_ptr,
                bg_image_ptr, // per-pixel background image
                nullptr,      // masks
                N,
                C,
                K,
                image_width,
                image_height,
                tile_size,
                shutter_viewmats_ptr ? shutter_viewmats_ptr : viewmat_ptr,
                shutter_viewmats_ptr ? shutter_viewmats_ptr + 16 : nullptr,
                K_ptr,
                camera_model,
                eps2d,
                near_plane,
                far_plane,
                radius_clip,
                scaling_modifier,
                calc_compensations,
                static_cast<int>(render_mode),
                ut_params,
                shutter_type,
                radial_ptr,
                tangential_ptr,
                thin_prism_ptr,
                result,
                fwd_stream,
                viewmat_ptr,
                median_depth,
                tile_sub_masks_ptr,
                cached_unit_rays_ptr,
                median_ids_ptr,
                sb_active ? sb_params.ptr<__half>() : nullptr,
                sb_lobes,
                median_deltas_ptr,
                &arena_hooks,
                vis_gids_ptr_out,
                nnz,
                ring_width,
                allow_speculative,
                spec_cap_override,
                sb_active_count);
            if (result.speculative.active) {
                const auto spec = result.speculative;
                result.speculative = {};
                const int64_t actual_n_isects = wait_pinned_scalar_with_event<int64_t>(
                    const_cast<int64_t*>(spec.h_n_isects),
                    int64_t{-1},
                    spec.count_event,
                    "gsplat speculative intersection-count sync");
                gsplat_lfs::finalize_speculative_intersect_count(actual_n_isects);
                if (actual_n_isects <= spec.spec_cap) {
                    result.n_isects = actual_n_isects;
                    result.n_sort = static_cast<int32_t>(actual_n_isects);
                    if (actual_n_isects == 0) {
                        phase_arena->rewind(spec.rewind_mark);
                        result.isect_ids = nullptr;
                        result.isect_keys32 = nullptr;
                        result.flatten_ids = nullptr;
                        result.tile_order = nullptr;
                    } else {
                        if (phase_arena->mark() > spec.retain_mark) {
                            phase_arena->rewind(spec.retain_mark);
                        }
                        phase_arena->retain_current();
                        if (result.tile_offsets != nullptr) {
                            const uint32_t isect_tw = (image_width + tile_size - 1) / tile_size;
                            const uint32_t isect_th = (image_height + tile_size - 1) / tile_size;
                            gsplat_lfs::GutSubstageProfiler::instance().sample_tiles(
                                result.tile_offsets, isect_tw * isect_th, actual_n_isects, fwd_stream);
                        }
                    }
                } else {
                    phase_arena->rewind(spec.rewind_mark);
                    result.skip_projection = true;
                    result.isect_ids = nullptr;
                    result.isect_keys32 = nullptr;
                    result.flatten_ids = nullptr;
                    result.n_isects = 0;
                    result.n_sort = 0;
                    result.sub_tile_masks = false;
                    result.tile_order = nullptr;
                    result.batches.clear();
                    result.profile_fwd_started = false;
                    gsplat_lfs::GutSubstageProfiler::instance().prepare_speculative_retry();
                    gsplat_lfs::rasterize_from_world_with_sh_fwd(
                        means_ptr,
                        quats_ptr,
                        scales_ptr,
                        opacities_ptr,
                        sh0_ptr,
                        shN_source,
                        sh_degree,
                        bg_color_ptr,
                        bg_image_ptr,
                        nullptr,
                        N,
                        C,
                        K,
                        image_width,
                        image_height,
                        tile_size,
                        shutter_viewmats_ptr ? shutter_viewmats_ptr : viewmat_ptr,
                        shutter_viewmats_ptr ? shutter_viewmats_ptr + 16 : nullptr,
                        K_ptr,
                        camera_model,
                        eps2d,
                        near_plane,
                        far_plane,
                        radius_clip,
                        scaling_modifier,
                        calc_compensations,
                        static_cast<int>(render_mode),
                        ut_params,
                        shutter_type,
                        radial_ptr,
                        tangential_ptr,
                        thin_prism_ptr,
                        result,
                        fwd_stream,
                        viewmat_ptr,
                        median_depth,
                        tile_sub_masks_ptr,
                        cached_unit_rays_ptr,
                        median_ids_ptr,
                        sb_active ? sb_params.ptr<__half>() : nullptr,
                        sb_lobes,
                        median_deltas_ptr,
                        &arena_hooks,
                        vis_gids_ptr_out,
                        nnz,
                        ring_width,
                        /*allow_speculative=*/false,
                        /*spec_cap_override=*/0,
                        sb_active_count);
                }
            }
            // isect_ids / flatten_ids live in the frame's phase_arena prefix and
            // are released when arena.end_frame(...) finishes the frame.

            const bool track_vis_gids = (C == 1 && N > 0 && tile_width == 0 && tile_height == 0 && vis_gids_ptr_out != nullptr);
            core::Tensor step_vis_gids;
            if (track_vis_gids && nnz > 0) {
                auto& cached_vis = gsplat_thread_caches.vis_gids;
                if (!vis_gids_direct_in_cache) {
                    if (!cached_vis.is_valid() || cached_vis.numel() < nnz) {
                        const size_t new_cap = std::max<size_t>(
                            nnz, cached_vis.is_valid() ? (cached_vis.numel() * 5) / 4 : 0);
                        cached_vis = core::Tensor::empty({new_cap}, core::Device::CUDA, core::DataType::Int32);
                    }
                    cached_vis.sync_to_stream(fwd_stream);
                    if (cached_vis.stream() != fwd_stream) {
                        cached_vis.set_stream(fwd_stream);
                    }
                    LFS_CUDA_CHECK_MSG(
                        cudaMemcpyAsync(cached_vis.ptr<int32_t>(), vis_gids_ptr_out,
                                        static_cast<size_t>(nnz) * sizeof(int32_t),
                                        cudaMemcpyDeviceToDevice, fwd_stream),
                        "gsplat forward copy vis_gids");
                    ++gsplat_thread_caches.vis_gids_generation;
                }
                step_vis_gids = cached_vis.slice(0, 0, nnz);
                step_vis_gids.set_stream(fwd_stream);
            }

            RenderOutput render_output;
            render_output.alpha = cached_alpha_chw;
            if (median_depth_tensor.is_valid()) {
                render_output.median_depth = median_depth_tensor;
            }
            render_output.vis_gids = std::move(step_vis_gids);
            render_output.vis_gids_model_size = track_vis_gids ? static_cast<size_t>(N) : 0;
            render_output.has_vis_gids = track_vis_gids;

            switch (render_mode) {
            case GsplatRenderMode::RGB:
                render_output.image = cached_image_chw;
                break;
            case GsplatRenderMode::BAND:
                render_output.image = std::move(band_image_chw);
                break;
            case GsplatRenderMode::D:
                render_output.depth = cached_image_chw;
                break;
            case GsplatRenderMode::ED: {
                const core::TensorShape depth_shape = {1UL, static_cast<size_t>(H), static_cast<size_t>(W)};
                if (!cached_depth_chw.is_valid() || cached_depth_chw.shape() != depth_shape ||
                    cached_depth_chw.stream() != fwd_stream) {
                    cached_depth_chw = core::Tensor::empty(depth_shape, core::Device::CUDA, core::DataType::Float32);
                    if (cached_depth_chw.stream() != fwd_stream)
                        cached_depth_chw.set_stream(fwd_stream);
                }
                render_output.depth = cached_image_chw.div(cached_alpha_chw.clamp_min(1e-10f));
                break;
            }
            case GsplatRenderMode::RGB_D_N:
                render_output.normal = cached_image_chw.slice(0, 4, 7);
                render_output.depth_sq = cached_image_chw.slice(0, 7, 8);
                [[fallthrough]];
            case GsplatRenderMode::RGB_D:
                render_output.image = cached_image_chw.slice(0, 0, 3);
                render_output.depth = cached_image_chw.slice(0, 3, 4);
                break;
            case GsplatRenderMode::RGB_ED: {
                render_output.image = cached_image_chw.slice(0, 0, 3);
                auto accum_depth = cached_image_chw.slice(0, 3, 4);
                render_output.depth = accum_depth.div(cached_alpha_chw.clamp_min(1e-10f));
                break;
            }
            }

            // NOTE: Background image blending is now handled inside gsplat kernel directly
            // No post-blending needed - bg_image participates in compositing

            render_output.width = static_cast<int>(image_width);
            render_output.height = static_cast<int>(image_height);

            // Build context for backward - store raw pointers
            GsplatRasterizeContext ctx;
            if (cached_unit_rays_tensor.is_valid()) {
                ctx.camera_rays = cached_unit_rays_tensor;
                ctx.unit_rays_ptr = cached_unit_rays_ptr;
            } else if (channels == 8) {
                auto& rays = gsplat_thread_caches.camera_rays;
                const core::TensorShape shape{H, W, 3UL};
                if (!rays.is_valid() || rays.shape() != shape)
                    rays = core::Tensor::empty(shape, core::Device::CUDA);
                ctx.camera_rays = rays;
                ctx.camera_rays.set_stream(fwd_stream);
                gsplat_lfs::geometry_camera_rays(ctx.camera_rays.ptr<float>(), W, H, K_ptr,
                                                 camera_model, radial_ptr, tangential_ptr, thin_prism_ptr, fwd_stream);
                if (camera_model != CameraModelType::PINHOLE && camera_model != CameraModelType::ORTHO) {
                    ctx.unit_rays_ptr = ctx.camera_rays.ptr<float>();
                }
            }

            // Store raw pointers directly (arena memory stays valid until end_frame)
            ctx.render_colors_ptr = render_colors_ptr_out;
            ctx.render_alphas_ptr = render_alphas_ptr_out;
            ctx.radii_ptr = radii_ptr_out;
            ctx.means2d_ptr = means2d_ptr_out;
            ctx.depths_ptr = depths_ptr_out;
            ctx.colors_ptr = colors_ptr_out;
            ctx.dirs_ptr = need_dirs ? dirs_ptr_out : nullptr;
            ctx.tile_offsets_ptr = tile_offsets_ptr_out;
            ctx.last_ids_ptr = last_ids_ptr_out;
            ctx.compensations_ptr = compensations_ptr_out;
            ctx.dilations_ptr = dilations_ptr_out;
            ctx.visible_splats_ptr = visible_splats_ptr_out;

            // Phase-arena retained prefix pointers (valid through backward; released on end_frame)
            ctx.isect_ids_ptr = result.isect_ids;
            ctx.isect_keys32_ptr = result.isect_keys32;
            ctx.sub_tile_masks = result.sub_tile_masks;
            ctx.tile_keys32_exact_4x8 = result.tile_keys32_exact_4x8;
            ctx.flatten_ids_ptr = result.flatten_ids;
            ctx.n_isects = result.n_isects;
            ctx.batches = std::move(result.batches);
            ctx.tiles_per_gauss_ptr = tiles_per_gauss_ptr;
            ctx.conics_ptr = conics_ptr_out;
            ctx.n_sort = result.n_sort;
            ctx.tile_order_ptr = result.tile_order;

            // Save input tensors for backward (these are references, not copies)
            ctx.means = means;
            ctx.quats = quats;
            ctx.scales = scales;
            ctx.opacities = opacities;
            ctx.sh0 = sh0;
            ctx.shN = shN;
            ctx.sb_params = sb_params;

            // Store camera pointers
            ctx.viewmat_ptr = viewmat_ptr;
            ctx.cam_position_ptr = viewpoint_camera.cam_position_ptr();
            ctx.K_ptr = K_ptr;
            ctx.K_tensor = K_tensor;
            ctx.shutter_viewmats_ptr = shutter_viewmats_ptr;
            ctx.shutter_type = shutter_type;
            ctx.shutter_viewmats = shutter_viewmats;
            ctx.bg_color = channels == 3 ? bg_color : feature_bg;
            ctx.bg_image = bg_image; // Save bg_image for backward pass

            // Distortion coefficients
            ctx.radial_ptr = radial_ptr;
            ctx.tangential_ptr = tangential_ptr;
            ctx.thin_prism_ptr = thin_prism_ptr;
            ctx.radial_cuda = radial_cuda;
            ctx.tangential_cuda = tangential_cuda;
            ctx.thin_prism_cuda = thin_prism_cuda;
            if (vis_gids_direct_in_cache && gsplat_thread_caches.vis_gids.is_valid()) {
                ctx.vis_gids = gsplat_thread_caches.vis_gids;
            }
            ctx.chunk_culling_enabled = (effective_chunk_cull_mode != ChunkCullMode::Off);

            // Save settings
            ctx.N = N;
            ctx.active_trainable_n = active_trainable_n;
            ctx.nnz = nnz;
            ctx.vis_gids_ptr = vis_gids_ptr_out;
            ctx.K_sh = K;
            ctx.channels = channels;
            ctx.sh_degree = sh_degree;
            ctx.sb_lobes = sb_lobes;
            ctx.sb_active = sb_active;
            ctx.image_width = image_width;
            ctx.image_height = image_height;
            ctx.tile_size = tile_size;
            ctx.tile_width = num_tiles_x;
            ctx.tile_height = num_tiles_y;
            ctx.eps2d = eps2d;
            ctx.near_plane = near_plane;
            ctx.far_plane = far_plane;
            ctx.radius_clip = radius_clip;
            ctx.scaling_modifier = scaling_modifier;
            ctx.calc_compensations = calc_compensations;
            ctx.render_mode = render_mode;
            ctx.camera_model = camera_model;
            ctx.tan_half_fov_x = 0.5f * static_cast<float>(full_image_width) / std::max(fx, 1.0e-3f);
            ctx.tan_half_fov_y = 0.5f * static_cast<float>(full_image_height) / std::max(fy, 1.0e-3f);
            ctx.frame_id = frame_id;
            ctx.phase_arena = std::move(phase_arena);
            ctx.stream = fwd_stream;
            ctx.render_tile_x_offset = tile_x_offset;
            ctx.render_tile_y_offset = tile_y_offset;
            ctx.render_tile_width = tile_width;
            ctx.render_tile_height = tile_height;
            ctx.tile_sub_masks = tile_sub_masks;
            ctx.median_ids_ptr = median_ids_ptr;
            ctx.median_ids = std::move(median_ids_tensor);
            ctx.median_deltas_ptr = median_deltas_ptr;
            ctx.median_deltas = std::move(median_deltas_tensor);

            return std::pair{render_output, ctx};
        } catch (const geosun::splat::Exception& exception) {
            arena.end_frame(frame_id, core::getCurrentCUDAStream());
            auto error = exception.error();
            geosun::splat::SmallFields fields;
            fields.add("camera", viewpoint_camera.image_name());
            throw geosun::splat::Exception(std::move(error).with_context(
                "gsplat_rasterize_forward", LFS_SOURCE_SITE_CURRENT(), std::move(fields)));
        } catch (...) {
            // Only unwind the arena (which also owns retained isect buffers).
            // End on the same stream begin_frame used (same guard → same value),
            // not the streamless device-sync path, so the arena frame chain stays
            // intact for the next frame instead of falling back to a full sync.
            arena.end_frame(frame_id, core::getCurrentCUDAStream());
            throw;
        }
    }

    std::function<char*(size_t)> begin_gsplat_loss_phase(GsplatRasterizeContext& ctx) {
        if (!ctx.phase_arena) {
            auto& arena = core::GlobalArenaManager::instance().get_arena();
            ctx.phase_arena = std::make_shared<RasterizerPhaseArena>(
                arena.get_allocator(ctx.frame_id, "gsplat.loss_backward"), ctx.stream);
        }
        ctx.phase_arena->begin_phase(RasterizerPhaseArena::Phase::Loss, 0);
        return ctx.phase_arena->allocator(RasterizerPhaseArena::Phase::Loss);
    }

    size_t gsplat_loss_phase_available_bytes(const GsplatRasterizeContext& ctx) {
        return ctx.phase_arena ? ctx.phase_arena->available_phase_bytes() : 0;
    }

    bool gsplat_backward_will_use_fused_aos(
        const GsplatRasterizeContext& ctx,
        const bool has_extra_depth,
        const bool value_only_geometry_grad,
        const bool stage_means) noexcept {
        if (stage_means || !ctx.batches.empty() ||
            ctx.vis_gids_ptr == nullptr || ctx.visible_splats_ptr == nullptr ||
            ctx.nnz == 0u || ctx.n_isects <= 0) {
            return false;
        }
        const bool global_shutter =
            (ctx.shutter_type == ShutterType::GLOBAL && ctx.shutter_viewmats_ptr == nullptr);
        const bool perfect_pinhole =
            (ctx.camera_model == CameraModelType::PINHOLE &&
             ctx.radial_ptr == nullptr && ctx.tangential_ptr == nullptr &&
             ctx.thin_prism_ptr == nullptr);
        const bool gs_dispatched = gsplat_lfs::bwd_splat_dispatches_global_shutter(
            global_shutter, perfect_pinhole, ctx.camera_model, ctx.unit_rays_ptr);
        if (gs_dispatched != global_shutter) {
            return false;
        }
        if (ctx.channels > 8u || (ctx.tile_size % 8u) != 0u ||
            ctx.camera_model == CameraModelType::ORTHO ||
            ctx.means2d_ptr == nullptr || ctx.conics_ptr == nullptr || ctx.radii_ptr == nullptr) {
            return false;
        }
        if (ctx.channels == 8u && has_extra_depth && !value_only_geometry_grad) {
            return false;
        }
        return gsplat_lfs::use_splat_backward_env();
    }

    void gsplat_rasterize_backward(
        const GsplatRasterizeContext& ctx,
        const core::Tensor& grad_image,
        const core::Tensor& grad_alpha,
        core::SplatData& gaussian_model,
        AdamOptimizer& optimizer,
        const core::Tensor& pixel_error_map,
        const core::Tensor& edge_weight_map,
        core::Tensor edge_score_out,
        const core::Tensor& grad_depth,
        const core::Tensor& grad_normal,
        float flatten_weight,
        const GsplatColorVarianceLoss& color_variance,
        core::Tensor blend_peak_out,
        const core::Tensor& grad_depth_sq,
        int fuse_shN_iteration,
        const core::Tensor& grad_median_depth,
        const core::Tensor& free_space_limit,
        const core::Tensor& free_space_weight,
        const core::Tensor& grad_depth_value_only,
        const bool value_only_geometry_grad,
        const gsplat_lfs::FusedScatterPostBwd* mrnf_fused_post_bwd,
        bool* out_mrnf_fused_applied,
        const geosun::splat::core::Tensor& normal_prior,
        const bool couple_normal_alpha) {
        if (out_mrnf_fused_applied != nullptr) {
            *out_mrnf_fused_applied = false;
        }
        if (ctx.render_mode == GsplatRenderMode::BAND) {
            throw std::invalid_argument("gsplat_rasterize_backward: BAND render mode is forward-only");
        }

        // Get arena for temporary allocations
        auto& arena = core::GlobalArenaManager::instance().get_arena();
        // Run the backward work + arena frame release on the exact stream the
        // forward began the frame on (ctx.stream), so begin_frame and end_frame
        // chain on the same stream rather than relying on the caller's guard
        // matching. Falls back to the current/tensor stream only if unset.
        const cudaStream_t stream = ctx.stream
                                        ? ctx.stream
                                        : (core::getCurrentCUDAStream()
                                               ? core::getCurrentCUDAStream()
                                               : ctx.means.stream());
        try {
            auto arena_allocator = arena.get_allocator(ctx.frame_id, "gsplat.backward");
            if (ctx.phase_arena) {
                ctx.phase_arena->begin_phase(RasterizerPhaseArena::Phase::Backward, 0);
                arena_allocator = ctx.phase_arena->allocator(RasterizerPhaseArena::Phase::Backward);
            }
            // A caller may produce loss gradients on a different stream from
            // the saved forward context. Order every raw-pointer read explicitly.
            for (const core::Tensor* gradient :
                 {static_cast<const core::Tensor*>(&grad_image), &grad_alpha, &grad_depth, &grad_normal, &grad_depth_sq,
                  &grad_median_depth, &free_space_limit, &free_space_weight, &grad_depth_value_only,
                  &normal_prior}) {
                if (gradient->is_valid() && gradient->numel() > 0) {
                    gradient->sync_to_stream(stream);
                }
            }

            const uint32_t N = ctx.N;
            const uint32_t N_active =
                (ctx.active_trainable_n > 0u && ctx.active_trainable_n < N) ? ctx.active_trainable_n : N;
            const uint32_t H = ctx.image_height;
            const uint32_t W = ctx.image_width;
            const uint32_t channels = ctx.channels;

            // Pixel-error densification input ([H, W] or [1, H, W])
            const auto densification_rows = gaussian_model.densification_rows(N_active);
            const bool update_densification_info = densification_rows.error != nullptr;
            core::Tensor error_map_2d;
            if (update_densification_info && pixel_error_map.is_valid() && pixel_error_map.numel() > 0) {
                error_map_2d = pixel_error_map;
                if (error_map_2d.ndim() == 3 && error_map_2d.shape()[0] == 1) {
                    error_map_2d = error_map_2d.squeeze(0);
                }
                assert(error_map_2d.ndim() == 2 &&
                       static_cast<uint32_t>(error_map_2d.shape()[0]) == H &&
                       static_cast<uint32_t>(error_map_2d.shape()[1]) == W &&
                       "pixel_error_map must have shape [H, W] or [1, H, W]");
                if (error_map_2d.device() != core::Device::CUDA) {
                    error_map_2d = error_map_2d.cuda();
                }
                if (!error_map_2d.is_contiguous()) {
                    error_map_2d = error_map_2d.contiguous();
                }
            }
            const float* const pixel_error_map_ptr = (update_densification_info && error_map_2d.is_valid())
                                                         ? error_map_2d.ptr<float>()
                                                         : nullptr;
            // Calculate sizes for arena allocation
            auto align = [](size_t size, size_t alignment = 128) {
                return (size + alignment - 1) & ~(alignment - 1);
            };

            const bool have_color_grad = channels == 3 && grad_image.is_valid() && grad_image.numel() > 0;
            const bool expected_depth = ctx.render_mode == GsplatRenderMode::ED || ctx.render_mode == GsplatRenderMode::RGB_ED;
            const bool use_grad_planes = (channels != 3 && !expected_depth);
            const bool have_alpha_grad = !expected_depth && grad_alpha.is_valid() && grad_alpha.numel() > 0;
            size_t v_render_colors_size = (have_color_grad || use_grad_planes) ? 0 : align(H * W * channels * sizeof(float));
            size_t v_render_alphas_size = have_alpha_grad ? 0 : align(H * W * sizeof(float));
            // Gaussian gradients add straight into the optimizer's gradients.
            // Means are staged only when the densification norm needs this
            // frame's gradient alone.
            const bool stage_means = densification_rows.weight != nullptr && pixel_error_map_ptr == nullptr;
            size_t v_means_size = stage_means ? align(N_active * 3 * sizeof(float)) : 0;

            size_t total_bwd_size = v_render_colors_size + v_render_alphas_size + v_means_size;

            char* bwd_blob = total_bwd_size > 0 ? arena_allocator(total_bwd_size) : nullptr;
            if (total_bwd_size > 0 && bwd_blob == nullptr) {
                throw geosun::splat::Exception(geosun::splat::make_error(geosun::splat::ErrorInit{
                    .code = geosun::splat::ErrorCode::ResourceExhausted,
                    .domain = geosun::splat::ErrorDomain::CUDA,
                    .user_message = "Ran out of GPU memory during training backward.",
                    .detail = std::format("gsplat backward arena allocation failed ({} bytes)", total_bwd_size),
                    .detection = LFS_SOURCE_SITE_CURRENT(),
                }));
            }

            // Carve out backward buffers
            char* bwd_ptr = bwd_blob;
            float* v_render_colors_ptr = nullptr;
            float* v_render_alphas_ptr = nullptr;
            if (have_color_grad) {
                v_render_colors_ptr = const_cast<float*>(grad_image.ptr<float>());
            } else if (!use_grad_planes) {
                v_render_colors_ptr = reinterpret_cast<float*>(bwd_ptr);
                bwd_ptr += v_render_colors_size;
            }
            if (!have_alpha_grad) {
                v_render_alphas_ptr = reinterpret_cast<float*>(bwd_ptr);
                bwd_ptr += v_render_alphas_size;
            } else {
                v_render_alphas_ptr = const_cast<float*>(grad_alpha.ptr<float>());
            }
            // Save staged-means arena pointer now; dense geometry grad buffers are only
            // materialized below when the zero-persistent compact AoS path is ineligible.
            float* const staged_means_ptr = stage_means ? reinterpret_cast<float*>(bwd_ptr) : nullptr;
            core::Tensor* means_grad_ref = nullptr;
            float* v_means_ptr = staged_means_ptr;
            float* v_quats_ptr = nullptr;
            float* v_scales_ptr = nullptr;
            float* v_opacities_ptr = nullptr;

            if (total_bwd_size > 0) {
                LFS_CUDA_CHECK_MSG(
                    cudaMemsetAsync(bwd_blob, 0, total_bwd_size, stream),
                    "gsplat backward gradient arena clear");
            }

            gsplat_lfs::RenderGradPlanes grad_planes{};
            if (channels != 3) {
                if (use_grad_planes) {
                    auto bind_grad = [&](const core::Tensor& grad, int count) -> const float* {
                        if (!grad.is_valid() || grad.numel() == 0)
                            return nullptr;
                        LFS_ASSERT_MSG(grad.numel() == static_cast<size_t>(count) * H * W && grad.is_contiguous(),
                                       "GUT geometry gradient shape mismatch");
                        core::pin_operands({&grad});
                        return grad.ptr<float>();
                    };
                    if (channels > 1)
                        grad_planes.v_rgb = bind_grad(grad_image, 3);
                    grad_planes.v_depth = bind_grad(grad_depth, 1);
                    if (channels == 8) {
                        grad_planes.v_normal = bind_grad(grad_normal, 3);
                        grad_planes.v_depth_sq = bind_grad(grad_depth_sq, 1);
                        grad_planes.normal_prior = bind_grad(normal_prior, 3);
                    }
                } else {
                    const size_t plane_bytes = static_cast<size_t>(H) * W * sizeof(float);
                    auto copy_grad = [&](const core::Tensor& grad, int offset, int count) {
                        if (!grad.is_valid() || grad.numel() == 0)
                            return;
                        LFS_ASSERT_MSG(grad.numel() == static_cast<size_t>(count) * H * W && grad.is_contiguous(), "GUT geometry gradient shape mismatch");
                        core::pin_operands({&grad});
                        LFS_CUDA_CHECK(cudaMemcpyAsync(v_render_colors_ptr + static_cast<size_t>(offset) * H * W,
                                                       grad.ptr<float>(), count * plane_bytes, cudaMemcpyDeviceToDevice, stream));
                    };
                    if (channels > 1)
                        copy_grad(grad_image, 0, 3);
                    copy_grad(grad_depth, channels == 1 ? 0 : 3, 1);
                    if (channels == 8) {
                        copy_grad(grad_normal, 4, 3);
                        copy_grad(grad_depth_sq, 7, 1);
                    }
                    if (expected_depth) {
                        if (grad_alpha.is_valid() && grad_alpha.numel()) {
                            core::pin_operands({&grad_alpha});
                            LFS_CUDA_CHECK(cudaMemcpyAsync(v_render_alphas_ptr, grad_alpha.ptr<float>(), plane_bytes, cudaMemcpyDeviceToDevice, stream));
                        }
                        const size_t depth_offset = channels == 1 ? 0 : 3ULL * H * W;
                        gsplat_lfs::expected_depth_bwd(ctx.render_colors_ptr + depth_offset, ctx.render_alphas_ptr,
                                                       v_render_colors_ptr + depth_offset, v_render_alphas_ptr, H * W,
                                                       stream, value_only_geometry_grad);
                    }
                }
            }
            UnscentedTransformParameters ut_params;

            // Get background color and image pointers (same as forward)
            const bool use_bg_image = ctx.bg_image.is_valid() && !ctx.bg_image.is_empty();
            const float* bg_color_ptr = nullptr;
            const float* bg_image_ptr = nullptr;

            if (use_bg_image) {
                // Use per-pixel background image
                bg_image_ptr = ctx.bg_image.ptr<float>();
            } else if (ctx.bg_color.is_valid() && ctx.bg_color.numel() > 0) {
                bg_color_ptr = ctx.bg_color.ptr<float>();
            }

            const bool has_extra_depth_bwd =
                (channels == 1u || channels == 4u || channels == 8u) &&
                ((grad_depth_value_only.is_valid() && grad_depth_value_only.numel() > 0) ||
                 (ctx.median_ids_ptr != nullptr && grad_median_depth.is_valid() && grad_median_depth.numel() > 0) ||
                 (free_space_limit.is_valid() && free_space_limit.numel() > 0 &&
                  free_space_weight.is_valid() && free_space_weight.numel() > 0));
            const bool fused_edge_scoring =
                mrnf_fused_post_bwd != nullptr &&
                mrnf_fused_post_bwd->mrnf_fold &&
                mrnf_fused_post_bwd->edge_score_compact != nullptr &&
                gsplat_backward_will_use_fused_aos(
                    ctx, has_extra_depth_bwd, value_only_geometry_grad, stage_means);
            const bool edge_weight_valid =
                edge_weight_map.is_valid() &&
                edge_weight_map.device() == core::Device::CUDA &&
                (edge_weight_map.dtype() == core::DataType::Float32 ||
                 edge_weight_map.dtype() == core::DataType::Float16) &&
                edge_weight_map.ndim() == 2 &&
                edge_weight_map.shape()[0] == static_cast<size_t>(H) &&
                edge_weight_map.shape()[1] == static_cast<size_t>(W);
            const bool edge_out_valid =
                edge_score_out.is_valid() &&
                edge_score_out.device() == core::Device::CUDA &&
                edge_score_out.dtype() == core::DataType::Float32 &&
                edge_score_out.ndim() == 1 &&
                edge_score_out.numel() == static_cast<size_t>(N_active);
            const bool edge_scoring = edge_weight_valid && (edge_out_valid || fused_edge_scoring);
            const void* const edge_weight_map_ptr =
                edge_scoring ? edge_weight_map.data_ptr() : nullptr;
            const bool edge_weight_fp16 =
                edge_scoring && edge_weight_map.dtype() == core::DataType::Float16;
            float* const edge_score_out_ptr =
                (edge_scoring && edge_out_valid) ? edge_score_out.ptr<float>() : nullptr;

            gsplat_lfs::ColorVarianceRender gsplat_color_variance;
            core::Tensor color_variance_pixel_weight_sum;
            if (!std::isfinite(color_variance.weight) || color_variance.weight < 0.0f) {
                throw std::runtime_error("Color variance weight must be finite and nonnegative");
            }
            if (color_variance.weight > 0.0f && channels >= 3 && ctx.render_colors_ptr != nullptr) {
                auto loss = color_variance.loss;
                if (loss.is_valid() && (loss.numel() != 1 || loss.device() != core::Device::CUDA ||
                                        loss.dtype() != core::DataType::Float32 || !loss.is_contiguous())) {
                    throw std::runtime_error("Color variance loss must be a CUDA Float32 scalar");
                }
                const auto& pixel_weight = color_variance.pixel_weight;
                const bool has_pixel_weight = pixel_weight.is_valid() && pixel_weight.numel() > 0;
                if (has_pixel_weight) {
                    if (pixel_weight.shape() != core::TensorShape{static_cast<size_t>(H), static_cast<size_t>(W)} ||
                        pixel_weight.device() != core::Device::CUDA || !pixel_weight.is_contiguous() ||
                        pixel_weight.dtype() != core::DataType::Float32) {
                        throw std::runtime_error("Color variance pixel weights must be contiguous CUDA Float32 [H, W]");
                    }
                    core::CUDAStreamGuard sum_guard(stream);
                    pixel_weight.sync_to_stream(stream);
                    color_variance_pixel_weight_sum = pixel_weight.sum();
                    color_variance_pixel_weight_sum.sync_to_stream(stream);
                }
                core::pin_operands({&loss, &pixel_weight, &color_variance_pixel_weight_sum});
                if (loss.is_valid()) {
                    loss.sync_to_stream(stream);
                }
                gsplat_color_variance.render_colors = ctx.render_colors_ptr;
                if (has_pixel_weight) {
                    gsplat_color_variance.pixel_weight = pixel_weight.ptr<float>();
                    gsplat_color_variance.pixel_weight_sum = color_variance_pixel_weight_sum.ptr<float>();
                }
                gsplat_color_variance.loss_out = loss.is_valid() ? loss.ptr<float>() : nullptr;
                gsplat_color_variance.weight = color_variance.weight;
            }

            // The SH/SB backward adds straight into the optimizer's gradients unless fused.
            const bool fuse_sh0 = fuse_shN_iteration >= 0 &&
                                  optimizer.can_fuse_gut_sh0(fuse_shN_iteration);
            float* dst_sh0 = nullptr;
            if (!fuse_sh0) {
                auto& sh0_grad = optimizer.get_grad(ParamType::Sh0);
                if (sh0_grad.is_valid() && sh0_grad.numel() > 0) {
                    sh0_grad.set_stream(stream);
                    dst_sh0 = sh0_grad.ptr<float>();
                }
            }
            const bool sb_eval_active = ctx.sb_active && ctx.sb_lobes > 0 &&
                                        ctx.sb_params.is_valid() && ctx.sb_params.numel() > 0;
            const bool fuse_sb = sb_eval_active && fuse_shN_iteration >= 0 &&
                                 optimizer.can_fuse_gut_sb(fuse_shN_iteration);
            const __half* sb_params_ptr = nullptr;
            float* dst_sb_params = nullptr;
            if (sb_eval_active && !fuse_sb) {
                auto& sb_grad = optimizer.get_grad(ParamType::SbParams);
                if (sb_grad.is_valid() && sb_grad.numel() > 0) {
                    sb_grad.set_stream(stream);
                    sb_params_ptr = ctx.sb_params.ptr<__half>();
                    dst_sb_params = sb_grad.ptr<float>();
                }
            }

            if (blend_peak_out.is_valid()) {
                blend_peak_out.sync_to_stream(stream);
                blend_peak_out.set_stream(stream);
            }
            const float* const blend_peak_ptr =
                blend_peak_out.is_valid() ? blend_peak_out.ptr<float>() : nullptr;
            const bool clamp_sh0_nonneg = sb_eval_active && (ctx.sh_degree == 0u);
            const float* const sh0_clamp_ref_ptr =
                (clamp_sh0_nonneg && ctx.sh0.is_valid() && ctx.sh0.numel() > 0) ? ctx.sh0.ptr<float>() : nullptr;
            auto& shares = gaussian_model._max_screen_share;
            const bool want_screen_share =
                optimizer.collect_projected_screen_share() &&
                shares.is_valid() && shares.numel() == N_active && N_active > 0 &&
                ctx.cam_position_ptr != nullptr && ctx.means.is_valid() &&
                ctx.scales.is_valid() && ctx.quats.is_valid() && ctx.opacities.is_valid();
            const float ss_limit = want_screen_share ? optimizer.screen_share_limit() : 0.0f;
            bool coalesced_screen_share_ran = false;
            const bool has_rgb_render_mode =
                (ctx.render_mode == GsplatRenderMode::RGB ||
                 ctx.render_mode == GsplatRenderMode::RGB_D ||
                 ctx.render_mode == GsplatRenderMode::RGB_ED ||
                 ctx.render_mode == GsplatRenderMode::RGB_D_N);
            const bool coalesce_share_in_clear =
                want_screen_share && ss_limit > 0.0f && ss_limit < 1.0f &&
                ctx.viewmat_ptr != nullptr && ctx.quats.is_valid() &&
                ctx.vis_gids_ptr != nullptr && ctx.nnz > 0 && (fuse_sh0 || fuse_sb) &&
                has_rgb_render_mode;

            const bool can_chunk_cull_ss =
                (N_active == N) &&
                ctx.chunk_culling_enabled &&
                N > 0 && ctx.means.is_valid() && ctx.scales.is_valid() &&
                gaussian_model.means().is_valid() && gaussian_model.scaling_raw().is_valid() &&
                ctx.means.ptr<float>() == gaussian_model.means().ptr<float>() &&
                ctx.scales.ptr<float>() == gaussian_model.scaling_raw().ptr<float>() &&
                gaussian_model.has_valid_chunk_aabb(N);

            optimizer.clear_compact_geom_grads(stream);
            bool scatter_fused_ran = false;
            int32_t* persistent_gid_to_vis_ptr = nullptr;
            bool use_compact_geom_grad = false;
            gsplat_lfs::PersistentGidToVis persistent_gid_to_vis{};
            gsplat_lfs::PersistentCompactAos persistent_aos{};
            const bool have_fused_color_cb = (fuse_sh0 || fuse_sb);
            if (have_fused_color_cb && ctx.vis_gids_ptr != nullptr && N > 0) {
                auto& gid_buf = gsplat_thread_caches.gid_to_vis_buf;
                if (!gid_buf.is_valid() || gid_buf.numel() != static_cast<size_t>(N) ||
                    gid_buf.dtype() != core::DataType::Int32 || gid_buf.device() != core::Device::CUDA ||
                    !gid_buf.is_contiguous()) {
                    gid_buf = core::Tensor::empty({static_cast<size_t>(N)}, core::Device::CUDA, core::DataType::Int32);
                    gsplat_thread_caches.gid_to_vis_dirty = true;
                }
                gid_buf.sync_to_stream(stream);
                if (gsplat_thread_caches.gid_to_vis_dirty) {
                    LFS_CUDA_CHECK_MSG(
                        cudaMemsetAsync(gid_buf.ptr<int32_t>(), 0xff,
                                        static_cast<size_t>(N) * sizeof(int32_t), stream),
                        "gsplat persistent gid_to_vis fill -1");
                    gsplat_thread_caches.gid_to_vis_dirty = false;
                }
                gid_buf.set_stream(stream);
                persistent_gid_to_vis_ptr = gid_buf.ptr<int32_t>();
                persistent_gid_to_vis = gsplat_lfs::PersistentGidToVis{
                    .buffer = persistent_gid_to_vis_ptr,
                    .size = N,
                    .dirty = &gsplat_thread_caches.gid_to_vis_dirty,
                    .clear_fn = (coalesce_share_in_clear && !can_chunk_cull_ss && N_active == N)
                                    ? +[](const int32_t*, uint32_t, int32_t*, cudaStream_t) {}
                                    : +[](const int32_t* vis_gids, uint32_t nnz, int32_t* gid_to_vis, cudaStream_t s) {
                                          kernels::launch_zero_rows_at_indices(
                                              vis_gids, nnz, nullptr, nullptr, nullptr, nullptr, gid_to_vis, -1, s);
                                      },
                };
            }

            if (ctx.batches.empty() && ctx.vis_gids_ptr != nullptr &&
                ctx.visible_splats_ptr != nullptr && ctx.nnz > 0) {
                auto& aos_buf = gsplat_thread_caches.persistent_aos_buf;
                const bool need_alloc =
                    !aos_buf.is_valid() || gsplat_thread_caches.persistent_aos_cap < ctx.nnz;
                bool ok = !need_alloc;
                if (need_alloc) {
                    const uint32_t grown = std::max<uint32_t>(
                        ctx.nnz, gsplat_thread_caches.persistent_aos_cap + gsplat_thread_caches.persistent_aos_cap / 4u);
                    const uint32_t new_cap = (N >= ctx.nnz) ? std::min<uint32_t>(grown, N) : ctx.nnz;
                    const size_t aos_bytes = static_cast<size_t>(new_cap) * sizeof(gsplat_lfs::CompactVjpLine) + 128u;
                    size_t free_bytes = 0, total_bytes = 0;
                    if (cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess &&
                        free_bytes > aos_bytes + (512ULL << 20)) {
                        aos_buf = core::Tensor::empty({aos_bytes}, core::Device::CUDA, core::DataType::UInt8);
                        gsplat_thread_caches.persistent_aos_cap = new_cap;
                        gsplat_thread_caches.persistent_aos_dirty = true;
                        ok = true;
                    }
                }
                if (ok) {
                    aos_buf.sync_to_stream(stream);
                    aos_buf.set_stream(stream);
                    const uintptr_t raw_addr = reinterpret_cast<uintptr_t>(aos_buf.data_ptr());
                    const uintptr_t aligned_addr = (raw_addr + 127u) & ~static_cast<uintptr_t>(127u);
                    persistent_aos = gsplat_lfs::PersistentCompactAos{
                        .aos = reinterpret_cast<gsplat_lfs::CompactVjpLine*>(aligned_addr),
                        .capacity = gsplat_thread_caches.persistent_aos_cap,
                        .dirty = &gsplat_thread_caches.persistent_aos_dirty,
                    };
                }
            }

            use_compact_geom_grad =
                fuse_shN_iteration >= 0 &&
                have_fused_color_cb &&
                has_rgb_render_mode &&
                flatten_weight == 0.0f &&
                ctx.vis_gids.is_valid() &&
                ctx.vis_gids.numel() >= ctx.nnz &&
                persistent_aos.aos != nullptr &&
                persistent_gid_to_vis.buffer != nullptr &&
                gsplat_backward_will_use_fused_aos(
                    ctx, has_extra_depth_bwd, value_only_geometry_grad, stage_means);
            if (use_compact_geom_grad) {
                persistent_aos.compact_geom_out = true;
                persistent_gid_to_vis.keep_alive_after_callback = true;
            } else {
                auto& means_grad = optimizer.get_grad(ParamType::Means);
                auto& rotation_grad = optimizer.get_grad(ParamType::Rotation);
                auto& scaling_grad = optimizer.get_grad(ParamType::Scaling);
                auto& opacity_grad = optimizer.get_grad(ParamType::Opacity);
                for (auto* grad : {&means_grad, &rotation_grad, &scaling_grad, &opacity_grad}) {
                    grad->set_stream(stream);
                }
                means_grad_ref = &means_grad;
                v_means_ptr = stage_means ? staged_means_ptr : means_grad.ptr<float>();
                v_quats_ptr = rotation_grad.ptr<float>();
                v_scales_ptr = scaling_grad.ptr<float>();
                v_opacities_ptr = opacity_grad.ptr<float>(); // [N, 1] is [N] in memory
            }

            bool on_sh_colors_ran = false;
            std::function<void(const float*, const float*, uint32_t, const int32_t*, cudaStream_t)> on_sh_colors_ready;
            if (have_fused_color_cb) {
                float* const sb_v_means_ptr =
                    use_compact_geom_grad ? reinterpret_cast<float*>(persistent_aos.aos) : v_means_ptr;
                const int sb_v_means_stride =
                    use_compact_geom_grad ? CompactGeomGradBinding::kStrideFloats : 3;
                on_sh_colors_ready = [&, fuse_sh0, fuse_sb, blend_peak_ptr, clamp_sh0_nonneg,
                                      coalesce_share_in_clear, can_chunk_cull_ss, ss_limit,
                                      use_compact_geom_grad, sb_v_means_ptr, sb_v_means_stride](
                                         const float* v_colors_ptr, const float* dirs_ptr,
                                         const uint32_t color_stride, const int32_t* gid_to_vis,
                                         const cudaStream_t exec_stream) {
                    on_sh_colors_ran = true;
                    if (!scatter_fused_ran) {
                        optimizer.clear_active_block_bp();
                    }
                    if (fuse_sh0) {
                        gsplat_lfs::GutProfScope prof_sh0(gsplat_lfs::GutProfStage::BwdFusedSh0, exec_stream);
                        if (!optimizer.step_gut_fused_sh0(
                                fuse_shN_iteration, v_colors_ptr,
                                static_cast<int>(color_stride), blend_peak_ptr, exec_stream, gid_to_vis,
                                clamp_sh0_nonneg)) {
                            throw std::runtime_error("gsplat_rasterize_backward: fused sh0 step failed after can_fuse_gut_sh0 succeeded");
                        }
                    }
                    if (fuse_sb) {
                        gsplat_lfs::GutProfScope prof_sb(gsplat_lfs::GutProfStage::BwdFusedSb, exec_stream);
                        if (!optimizer.step_gut_fused_sb(
                                fuse_shN_iteration, v_colors_ptr, dirs_ptr, sb_v_means_ptr,
                                static_cast<int>(color_stride), blend_peak_ptr, exec_stream, gid_to_vis,
                                /*trust_blend_peak=*/blend_peak_ptr != nullptr,
                                sb_v_means_stride)) {
                            throw std::runtime_error("gsplat_rasterize_backward: fused sb step failed after can_fuse_gut_sb succeeded");
                        }
                    }
                    if (coalesce_share_in_clear && persistent_gid_to_vis_ptr != nullptr &&
                        gid_to_vis == persistent_gid_to_vis_ptr) {
                        gsplat_lfs::GutProfScope prof_ss(gsplat_lfs::GutProfStage::BwdScreenShare, exec_stream);
                        shares.sync_to_stream(exec_stream);
                        const bool is_wide =
                            ctx.camera_model != ::CameraModelType::PINHOLE &&
                            ctx.camera_model != ::CameraModelType::ORTHO;
                        uint8_t* ss_active_block =
                            optimizer.prepare_ss_active_block(N_active, shares.ptr<float>(), ss_limit, exec_stream);
                        core::Tensor ss_chunk_aabb_hold;
                        core::Tensor ss_chunk_max_ls_hold;
                        const float* ss_chunk_aabb = nullptr;
                        const float* ss_chunk_max_log_scale = nullptr;
                        if (can_chunk_cull_ss) {
                            ss_chunk_aabb_hold = gaussian_model.snapshot_valid_chunk_aabb(N);
                            if (ss_chunk_aabb_hold.is_valid()) {
                                ss_chunk_aabb_hold.sync_to_stream(exec_stream);
                                ss_chunk_aabb = ss_chunk_aabb_hold.ptr<float>();
                            }
                            ss_chunk_max_ls_hold = gaussian_model.snapshot_valid_chunk_max_log_scale(N);
                            if (!ss_chunk_max_ls_hold.is_valid()) {
                                ctx.scales.sync_to_stream(exec_stream);
                                float* const built_max_s = gaussian_model.ensure_chunk_max_log_scale(N, exec_stream);
                                kernels::launch_build_chunk_max_log_scale(
                                    ctx.scales.ptr<float>(), N, built_max_s, exec_stream);
                                gaussian_model.mark_chunk_max_log_scale_valid(N, exec_stream);
                                ss_chunk_max_ls_hold = gaussian_model.snapshot_valid_chunk_max_log_scale(N);
                                ss_chunk_max_log_scale = ss_chunk_max_ls_hold.is_valid() ? ss_chunk_max_ls_hold.ptr<float>() : built_max_s;
                            } else {
                                ss_chunk_max_ls_hold.sync_to_stream(exec_stream);
                                ss_chunk_max_log_scale = ss_chunk_max_ls_hold.ptr<float>();
                            }
                        }
                        const bool clear_in_scan =
                            (N_active == N) &&
                            !use_compact_geom_grad &&
                            !(ss_chunk_aabb != nullptr && ss_chunk_max_log_scale != nullptr);
                        kernels::launch_accumulate_culled_front_screen_share(
                            ctx.means.ptr<float>(), ctx.scales.ptr<float>(),
                            ctx.opacities.ptr<float>(), ctx.quats.ptr<float>(),
                            ctx.viewmat_ptr, ctx.cam_position_ptr,
                            is_wide, ctx.tan_half_fov_x, ctx.tan_half_fov_y,
                            ss_limit, shares.ptr<float>(), N_active, exec_stream,
                            persistent_gid_to_vis_ptr, ss_active_block,
                            ss_chunk_aabb, ss_chunk_max_log_scale, clear_in_scan);
                        shares.set_stream(exec_stream);
                        coalesced_screen_share_ran = true;
                    }
                };
            }
            gsplat_lfs::ExtraDepthBwd extra_depth{};
            if (channels == 1 || channels == 4 || channels == 8) {
                if (expected_depth && value_only_geometry_grad) {
                    extra_depth.value_only_depth_channel = true;
                }
                if (value_only_geometry_grad) {
                    extra_depth.value_only_normal_grad = (channels == 8) && !couple_normal_alpha;
                    extra_depth.value_only_median_alpha = true;
                }
                if (grad_depth_value_only.is_valid() && grad_depth_value_only.numel() > 0) {
                    LFS_ASSERT_MSG(grad_depth_value_only.numel() == static_cast<size_t>(H) * W &&
                                       grad_depth_value_only.is_contiguous() &&
                                       grad_depth_value_only.device() == core::Device::CUDA &&
                                       grad_depth_value_only.dtype() == core::DataType::Float32,
                                   "GUT value-only depth gradient shape/type mismatch");
                    core::pin_operands({&grad_depth_value_only});
                    extra_depth.v_depth_value_only = grad_depth_value_only.ptr<float>();
                }
                if (ctx.median_ids_ptr != nullptr && grad_median_depth.is_valid() && grad_median_depth.numel() > 0) {
                    LFS_ASSERT_MSG(grad_median_depth.numel() == static_cast<size_t>(H) * W &&
                                       grad_median_depth.is_contiguous() &&
                                       grad_median_depth.device() == core::Device::CUDA &&
                                       grad_median_depth.dtype() == core::DataType::Float32,
                                   "GUT median depth gradient shape/type mismatch");
                    core::pin_operands({&grad_median_depth});
                    extra_depth.v_median_depth = grad_median_depth.ptr<float>();
                    extra_depth.median_ids = ctx.median_ids_ptr;
                    extra_depth.median_deltas = ctx.median_deltas_ptr;
                }
                if (free_space_limit.is_valid() && free_space_limit.numel() > 0 &&
                    free_space_weight.is_valid() && free_space_weight.numel() > 0) {
                    LFS_ASSERT_MSG(free_space_limit.numel() == static_cast<size_t>(H) * W &&
                                       free_space_weight.numel() == static_cast<size_t>(H) * W &&
                                       free_space_limit.is_contiguous() && free_space_weight.is_contiguous() &&
                                       free_space_limit.device() == core::Device::CUDA &&
                                       free_space_weight.device() == core::Device::CUDA,
                                   "GUT free-space buffer shape/device mismatch");
                    core::pin_operands({&free_space_limit, &free_space_weight});
                    extra_depth.free_space_limit = free_space_limit.ptr<float>();
                    extra_depth.free_space_weight = free_space_weight.ptr<float>();
                }
            }

            // Allocate temporary per-splat color gradients from the backward phase arena
            // using the exact compact stride (3 floats when AoS fuses geometry_features_bwd
            // and SH0/SB backward are fused; otherwise splat_color_stride_for_channels(channels)).
            const uint32_t color_stride = gsplat_lfs::splat_color_stride_for_channels(channels);
            const bool will_use_v_colors_rgb_only =
                (channels == 8u) && have_fused_color_cb &&
                dst_sh0 == nullptr && dst_sb_params == nullptr && ctx.n_sort > 0 &&
                gsplat_backward_will_use_fused_aos(
                    ctx, has_extra_depth_bwd, value_only_geometry_grad, stage_means);
            const uint32_t bwd_color_stride = will_use_v_colors_rgb_only ? 3u : color_stride;
            const uint32_t bwd_color_n = ctx.vis_gids_ptr ? std::max<uint32_t>(ctx.nnz, 1u) : N;
            const size_t color_grad_bytes =
                ctx.phase_arena ? static_cast<size_t>(bwd_color_n) * bwd_color_stride * sizeof(float) : 0;
            float* const color_grad_workspace_ptr =
                color_grad_bytes > 0 ? reinterpret_cast<float*>(arena_allocator(color_grad_bytes)) : nullptr;
            if (color_grad_bytes > 0 && color_grad_workspace_ptr == nullptr) {
                throw geosun::splat::Exception(geosun::splat::make_error(geosun::splat::ErrorInit{
                    .code = geosun::splat::ErrorCode::ResourceExhausted,
                    .domain = geosun::splat::ErrorDomain::CUDA,
                    .user_message = "Ran out of GPU memory during training backward.",
                    .detail = std::format("gsplat backward color grad arena allocation failed ({} bytes)", color_grad_bytes),
                    .detection = LFS_SOURCE_SITE_CURRENT(),
                }));
            }

            std::optional<gsplat_lfs::IntersectArenaHooks> bwd_arena_hooks;
            if (ctx.phase_arena &&
                (!ctx.batches.empty() ||
                 (ctx.vis_gids_ptr != nullptr && ctx.nnz > 0 && ctx.visible_splats_ptr != nullptr) ||
                 (ctx.vis_gids_ptr != nullptr && static_cast<bool>(on_sh_colors_ready)))) {
                auto make_bwd_oom_error = [](const size_t bytes) {
                    return geosun::splat::Exception(geosun::splat::make_error(geosun::splat::ErrorInit{
                        .code = geosun::splat::ErrorCode::ResourceExhausted,
                        .domain = geosun::splat::ErrorDomain::CUDA,
                        .user_message = "Ran out of GPU memory during training backward.",
                        .detail = std::format("gsplat backward arena allocation failed ({} bytes)", bytes),
                        .detection = LFS_SOURCE_SITE_CURRENT(),
                    }));
                };
                bwd_arena_hooks = gsplat_lfs::IntersectArenaHooks{
                    .allocate = [phase_arena = ctx.phase_arena, make_bwd_oom_error](const size_t bytes) -> char* {
                        if (bytes == 0)
                            return nullptr;
                        char* ptr = nullptr;
                        try {
                            ptr = phase_arena->allocator(RasterizerPhaseArena::Phase::Backward)(bytes);
                        } catch (const std::runtime_error&) {
                            throw make_bwd_oom_error(bytes);
                        }
                        if (!ptr)
                            throw make_bwd_oom_error(bytes);
                        return ptr;
                    },
                    .mark = [phase_arena = ctx.phase_arena]() { return phase_arena->mark(); },
                    .rewind = [phase_arena = ctx.phase_arena](const size_t m) { phase_arena->rewind(m); },
                    .retain_current = {},
                    .reserve = [phase_arena = ctx.phase_arena, make_bwd_oom_error](const size_t bytes) {
                        bool ok = false;
                        try {
                            ok = phase_arena->ensure_capacity(bytes);
                        } catch (const std::runtime_error&) {
                            throw make_bwd_oom_error(bytes);
                        }
                        if (!ok)
                            throw make_bwd_oom_error(bytes);
                    },
                    .available_bytes = [phase_arena = ctx.phase_arena]() -> size_t {
                        size_t reusable = phase_arena ? phase_arena->available_phase_bytes() : 0;
                        if (auto* arena_ptr = geosun::splat::core::GlobalArenaManager::instance().try_get_arena()) {
                            const auto info = arena_ptr->get_memory_info();
                            if (info.arena_capacity > info.current_usage) {
                                reusable += info.arena_capacity - info.current_usage;
                            }
                        }
                        return reusable;
                    },
                    .retain_outputs = false,
                };
            }

            const bool fused_colors_trust_blend_peak =
                blend_peak_ptr != nullptr && dst_sh0 == nullptr && dst_sb_params == nullptr &&
                (fuse_sh0 || fuse_sb) &&
                (!fuse_sh0 || optimizer.get_step_count(ParamType::Sh0) > 100);

            const bool will_coalesce_share_in_clear =
                coalesce_share_in_clear && persistent_gid_to_vis.buffer != nullptr;

            optimizer.clear_active_block_bp();
            gsplat_lfs::FusedScatterPostBwd local_fused{};
            bool have_local_fused = false;
            if (ctx.batches.empty() && ctx.vis_gids_ptr != nullptr &&
                ctx.visible_splats_ptr != nullptr && ctx.nnz > 0) {
                if (mrnf_fused_post_bwd != nullptr && mrnf_fused_post_bwd->mrnf_fold && !stage_means) {
                    local_fused = *mrnf_fused_post_bwd;
                    have_local_fused = true;
                }
                if (want_screen_share && !will_coalesce_share_in_clear) {
                    shares.sync_to_stream(stream);
                    local_fused.shares_out = shares.ptr<float>();
                    local_fused.cam_pos = ctx.cam_position_ptr;
                    have_local_fused = true;
                }
                if (blend_peak_ptr != nullptr && N_active > 0) {
                    local_fused.active_block_bp = optimizer.prepare_active_block_bp(N_active, blend_peak_ptr, stream);
                    have_local_fused = true;
                }
            }

            // Call backward with raw pointers
            gsplat_lfs::rasterize_from_world_with_sh_bwd(
                ctx.means.ptr<float>(),
                ctx.quats.ptr<float>(),
                ctx.scales.ptr<float>(),
                ctx.opacities.ptr<float>(),
                ctx.sh_degree,
                bg_color_ptr,
                bg_image_ptr, // per-pixel background image
                nullptr,      // masks
                N,
                1, // C
                ctx.image_width,
                ctx.image_height,
                ctx.tile_size,
                ctx.shutter_viewmats_ptr ? ctx.shutter_viewmats_ptr : ctx.viewmat_ptr,
                ctx.shutter_viewmats_ptr ? ctx.shutter_viewmats_ptr + 16 : nullptr,
                ctx.K_ptr,
                ctx.camera_model,
                ctx.eps2d,
                ctx.near_plane,
                ctx.far_plane,
                ctx.radius_clip,
                ctx.scaling_modifier,
                ctx.calc_compensations,
                static_cast<int>(ctx.render_mode),
                ut_params,
                ctx.shutter_type,
                ctx.radial_ptr,
                ctx.tangential_ptr,
                ctx.thin_prism_ptr,
                ctx.render_alphas_ptr,
                ctx.last_ids_ptr,
                ctx.tile_offsets_ptr,
                ctx.flatten_ids_ptr,
                // Batched contexts have no retained list; backward replays each leaf.
                static_cast<uint32_t>(ctx.n_sort),
                ctx.colors_ptr,
                ctx.dirs_ptr,
                ctx.radii_ptr,
                ctx.means2d_ptr,
                ctx.depths_ptr,
                ctx.compensations_ptr,
                ctx.dilations_ptr,
                v_render_colors_ptr,
                v_render_alphas_ptr,
                v_means_ptr,
                v_quats_ptr,
                v_scales_ptr,
                v_opacities_ptr,
                dst_sh0,
                nullptr,
                densification_rows.weight,
                densification_rows.error,
                pixel_error_map_ptr,
                edge_weight_map_ptr,
                edge_score_out_ptr,
                stream, ctx.batches, ctx.tiles_per_gauss_ptr, ctx.viewmat_ptr,
                ctx.conics_ptr, ctx.sub_tile_masks ? ctx.isect_ids_ptr : nullptr,
                ctx.tile_sub_masks.is_valid()
                    ? reinterpret_cast<const uint32_t*>(ctx.tile_sub_masks.ptr<int32_t>())
                    : nullptr,
                gsplat_color_variance,
                blend_peak_out.is_valid() ? blend_peak_out.ptr<float>() : nullptr,
                color_grad_workspace_ptr,
                ctx.unit_rays_ptr,
                grad_planes,
                on_sh_colors_ready,
                ctx.sub_tile_masks ? ctx.isect_keys32_ptr : nullptr,
                edge_weight_fp16,
                ctx.tile_order_ptr,
                extra_depth,
                sb_params_ptr,
                ctx.sb_active ? ctx.sb_lobes : 0u,
                dst_sb_params,
                bwd_arena_hooks ? &*bwd_arena_hooks : nullptr,
                ctx.vis_gids_ptr,
                ctx.nnz,
                sh0_clamp_ref_ptr,
                ctx.visible_splats_ptr,
                persistent_gid_to_vis.buffer ? &persistent_gid_to_vis : nullptr,
                fused_colors_trust_blend_peak,
                ctx.sub_tile_masks && ctx.tile_keys32_exact_4x8,
                have_local_fused ? &local_fused : nullptr,
                &scatter_fused_ran,
                persistent_aos.aos != nullptr ? &persistent_aos : nullptr,
                (N_active < N) ? N_active : 0u);
            if (!scatter_fused_ran) {
                optimizer.clear_active_block_bp();
            }
            LFS_ASSERT_MSG(
                !(edge_weight_map_ptr != nullptr && edge_score_out_ptr == nullptr &&
                  ctx.n_isects > 0 && (!scatter_fused_ran || local_fused.edge_score_compact == nullptr)),
                "gsplat_rasterize_backward: edge_weight_map supplied without an active dense or fused edge score target");
            if (out_mrnf_fused_applied != nullptr) {
                *out_mrnf_fused_applied = (scatter_fused_ran && local_fused.mrnf_fold);
            }

            if (use_compact_geom_grad) {
                LFS_ASSERT_MSG(
                    scatter_fused_ran && on_sh_colors_ran,
                    "gsplat_rasterize_backward: compact_geom_grad active but fused AoS scatter or gid_to_vis setup did not run");
                auto aos_hold = gsplat_thread_caches.persistent_aos_buf;
                auto gid_hold = gsplat_thread_caches.gid_to_vis_buf;
                auto vis_hold = ctx.vis_gids;
                gsplat_lfs::CompactVjpLine* const aos_ptr = persistent_aos.aos;
                int32_t* const gid_ptr = persistent_gid_to_vis_ptr;
                const int32_t* const vis_ptr = vis_hold.ptr<int32_t>();
                const uint32_t bound_nnz = ctx.nnz;
                const uint32_t bound_n = N_active;
                const uint32_t bound_gid_n = N;
                const std::thread::id owner_tid = std::this_thread::get_id();
                const uint64_t bound_vis_gen = gsplat_thread_caches.vis_gids_generation;
                optimizer.bind_compact_geom_grads(CompactGeomGradBinding{
                    .aos_base = reinterpret_cast<float*>(aos_ptr),
                    .gid_to_vis = gid_ptr,
                    .vis_gids = vis_ptr,
                    .nnz = bound_nnz,
                    .model_n = bound_n,
                    .stream = stream,
                    .clear_and_release = [aos_hold, gid_hold, vis_hold, aos_ptr, gid_ptr, vis_ptr,
                                          bound_nnz, bound_gid_n, owner_tid, bound_vis_gen](const cudaStream_t clear_stream) mutable {
                        const cudaStream_t eff_stream =
                            clear_stream ? clear_stream : core::getCurrentCUDAStream();
                        aos_hold.sync_to_stream(eff_stream);
                        gid_hold.sync_to_stream(eff_stream);
                        const bool same_owner = (std::this_thread::get_id() == owner_tid);
                        const bool vis_still_valid =
                            same_owner &&
                            (gsplat_thread_caches.vis_gids_generation == bound_vis_gen) &&
                            gsplat_thread_caches.vis_gids.is_valid() &&
                            (gsplat_thread_caches.vis_gids.data_ptr() == vis_hold.data_ptr());
                        if (vis_still_valid) {
                            vis_hold.sync_to_stream(eff_stream);
                            gsplat_lfs::launch_clear_compact_geom_and_gid_to_vis(
                                aos_ptr, vis_ptr, bound_nnz, gid_ptr, bound_gid_n, eff_stream);
                            vis_hold.set_stream(eff_stream);
                        } else {
                            // A newer forward on this thread overwrote TLS vis_gids (or teardown ran
                            // on another thread): clear aos by bound_nnz and full-memset gid_to_vis
                            // so no stale non-(-1) mappings can survive.
                            gsplat_lfs::launch_clear_compact_geom_and_gid_to_vis(
                                aos_ptr, nullptr, bound_nnz, nullptr, 0u, eff_stream);
                            LFS_CUDA_CHECK_MSG(
                                cudaMemsetAsync(gid_ptr, 0xff,
                                                static_cast<size_t>(bound_gid_n) * sizeof(int32_t),
                                                eff_stream),
                                "gsplat compact fallback gid_to_vis fill -1");
                        }
                        aos_hold.set_stream(eff_stream);
                        gid_hold.set_stream(eff_stream);
                        if (same_owner) {
                            if (gsplat_thread_caches.persistent_aos_buf.is_valid() &&
                                gsplat_thread_caches.persistent_aos_buf.data_ptr() == aos_hold.data_ptr()) {
                                gsplat_thread_caches.persistent_aos_dirty = false;
                            }
                            if (gsplat_thread_caches.gid_to_vis_buf.is_valid() &&
                                gsplat_thread_caches.gid_to_vis_buf.data_ptr() == gid_hold.data_ptr()) {
                                gsplat_thread_caches.gid_to_vis_dirty = false;
                            }
                        }
                    },
                });
            }

            if (!use_compact_geom_grad) {
                gsplat_lfs::flatten_scale_grad(ctx.scales.ptr<float>(), v_scales_ptr, N_active, flatten_weight, stream);
            }

            optimizer.set_ray_depth_view(ctx.cam_position_ptr, ctx.far_plane);

            if (densification_rows.weight != nullptr && (pixel_error_map_ptr != nullptr || stage_means)) {
                gaussian_model._densification_info.set_stream(stream);
            }
            if (stage_means) {
                LFS_ASSERT(means_grad_ref != nullptr);
                kernels::launch_grad_accumulate(means_grad_ref->ptr<float>(), v_means_ptr, N_active * 3, stream);
                kernels::launch_grad_norm_accumulate(
                    densification_rows.weight,
                    v_means_ptr,
                    N_active,
                    stream);
            }

            // Projection is shared by all tile batches. Publish only after the
            // complete backward succeeds, while its full-frame radii are alive.
            // Inference and strategies that do not request this metric do no work.
            if (want_screen_share && !coalesced_screen_share_ran) {
                optimizer.mark_ss_active_block_dirty();
                if (!(scatter_fused_ran && local_fused.shares_out != nullptr)) {
                    shares.sync_to_stream(stream);
                    const uint32_t share_n = ctx.vis_gids_ptr ? ctx.nnz : N_active;
                    if (share_n > 0) {
                        kernels::launch_accumulate_angular_screen_share(
                            ctx.radii_ptr, ctx.means.ptr<float>(), ctx.scales.ptr<float>(),
                            ctx.quats.ptr<float>(), ctx.opacities.ptr<float>(), ctx.cam_position_ptr,
                            shares.ptr<float>(), share_n, stream, ctx.vis_gids_ptr, N_active);
                    }
                }
                if (ss_limit > 0.0f && ss_limit < 1.0f &&
                    ctx.viewmat_ptr != nullptr && ctx.quats.is_valid()) {
                    const bool is_wide =
                        ctx.camera_model != ::CameraModelType::PINHOLE &&
                        ctx.camera_model != ::CameraModelType::ORTHO;
                    core::Tensor ss_chunk_aabb_hold;
                    core::Tensor ss_chunk_max_ls_hold;
                    const float* ss_chunk_aabb = nullptr;
                    const float* ss_chunk_max_log_scale = nullptr;
                    if (can_chunk_cull_ss) {
                        ss_chunk_aabb_hold = gaussian_model.snapshot_valid_chunk_aabb(N);
                        if (ss_chunk_aabb_hold.is_valid()) {
                            ss_chunk_aabb_hold.sync_to_stream(stream);
                            ss_chunk_aabb = ss_chunk_aabb_hold.ptr<float>();
                        }
                        ss_chunk_max_ls_hold = gaussian_model.snapshot_valid_chunk_max_log_scale(N);
                        if (!ss_chunk_max_ls_hold.is_valid()) {
                            ctx.scales.sync_to_stream(stream);
                            float* const built_max_s = gaussian_model.ensure_chunk_max_log_scale(N, stream);
                            kernels::launch_build_chunk_max_log_scale(
                                ctx.scales.ptr<float>(), N, built_max_s, stream);
                            gaussian_model.mark_chunk_max_log_scale_valid(N, stream);
                            ss_chunk_max_ls_hold = gaussian_model.snapshot_valid_chunk_max_log_scale(N);
                            ss_chunk_max_log_scale = ss_chunk_max_ls_hold.is_valid() ? ss_chunk_max_ls_hold.ptr<float>() : built_max_s;
                        } else {
                            ss_chunk_max_ls_hold.sync_to_stream(stream);
                            ss_chunk_max_log_scale = ss_chunk_max_ls_hold.ptr<float>();
                        }
                    }
                    kernels::launch_accumulate_culled_front_screen_share(
                        ctx.means.ptr<float>(), ctx.scales.ptr<float>(),
                        ctx.opacities.ptr<float>(), ctx.quats.ptr<float>(),
                        ctx.viewmat_ptr, ctx.cam_position_ptr,
                        is_wide, ctx.tan_half_fov_x, ctx.tan_half_fov_y,
                        ss_limit, shares.ptr<float>(), N_active, stream,
                        nullptr, nullptr, ss_chunk_aabb, ss_chunk_max_log_scale, false);
                }
                shares.set_stream(stream);
            }

            // Isect/flatten ids stay in the TLS VMM cache for the next forward.
            // Arena still ends with the frame.
            arena.end_frame(ctx.frame_id, stream);
        } catch (...) {
            arena.end_frame(ctx.frame_id, stream);
            throw;
        }
    }

    bool release_gsplat_rasterizer_thread_local_caches() noexcept {
        gsplat_thread_caches.staging.release();
        if (gsplat_thread_caches.nnz_event) {
            (void)cudaEventDestroy(gsplat_thread_caches.nnz_event);
            gsplat_thread_caches.nnz_event = nullptr;
        }
        if (gsplat_thread_caches.h_nnz_pinned) {
            (void)cudaFreeHost(gsplat_thread_caches.h_nnz_pinned);
            gsplat_thread_caches.h_nnz_pinned = nullptr;
        }
        gsplat_thread_caches.K = {};
        gsplat_thread_caches.radial = {};
        gsplat_thread_caches.tangential = {};
        gsplat_thread_caches.thin_prism = {};
        gsplat_thread_caches.shutter_viewmats = {};
        gsplat_thread_caches.image_chw = {};
        gsplat_thread_caches.alpha_chw = {};
        gsplat_thread_caches.depth_chw = {};
        gsplat_thread_caches.median_depth_chw = {};
        gsplat_thread_caches.median_ids_hw = {};
        gsplat_thread_caches.median_deltas_hw = {};
        gsplat_thread_caches.camera_rays = {};
        gsplat_thread_caches.geometry_bg = {};
        gsplat_thread_caches.tile_sub_masks = {};
        gsplat_thread_caches.vis_gids = {};
        gsplat_thread_caches.gid_to_vis_buf = {};
        gsplat_thread_caches.gid_to_vis_dirty = true;
        gsplat_thread_caches.persistent_aos_buf = {};
        gsplat_thread_caches.persistent_aos_cap = 0;
        gsplat_thread_caches.persistent_aos_dirty = true;
        gsplat_thread_caches.unit_rays_cache.clear();
        gsplat_thread_caches.shutter_poses.clear();
        return !gsplat_thread_caches.K.is_valid() &&
               !gsplat_thread_caches.image_chw.is_valid() &&
               !gsplat_thread_caches.alpha_chw.is_valid() &&
               !gsplat_thread_caches.depth_chw.is_valid() &&
               !gsplat_thread_caches.tile_sub_masks.is_valid() &&
               !gsplat_thread_caches.gid_to_vis_buf.is_valid() &&
               !gsplat_thread_caches.vis_gids.is_valid();
    }

    namespace {
        // main-thread TLS gsplat caches released before pool shutdown.
        const bool g_gsplat_tls_release_hook_registered = [] {
            geosun::splat::core::register_gpu_pre_shutdown_hook([]() noexcept {
                gsplat_lfs::GutSubstageProfiler::instance().shutdown();
                (void)release_gsplat_rasterizer_thread_local_caches();
                (void)gsplat_lfs::release_intersect_thread_local_cache();
            });
            return true;
        }();
    } // namespace

} // namespace geosun::splat::training
