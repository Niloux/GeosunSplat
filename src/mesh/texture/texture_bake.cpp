/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "mesh/texture/texture_bake.hpp"

#include "core/cuda/lanczos_resize/lanczos_resize.hpp"
#include "core/cuda/mask_normalization.hpp"
#include "core/cuda/memory_arena.hpp"
#include "core/image_io.hpp"
#include "core/logger.hpp"
#include "core/path_utils.hpp"
#include "core/tensor.hpp"
#include "core/tensor/internal/cuda_stream_context.hpp"
#include "core/tensor/internal/memory_pool.hpp"
#include "io/nvjpeg_decoder.hpp"
#include "io/scene_policy.hpp"
#include "mesh/cuda/adaptive_sampler.hpp"
#include "mesh/cuda/mesh_bake_kernels.hpp"
#include "mesh/cuda/view_project.cuh"
#include "mesh/geometry/mesh_cleanup.hpp"
#include "training/rasterization/gsplat_rasterizer.hpp"

#include <cuda_runtime.h>
#include <tbb/blocked_range.h>
#include <tbb/parallel_for.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <exception>
#include <format>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace geosun::splat::mesh {

    namespace {

        constexpr float kDefaultSharpenAmount = 0.35f;
        constexpr int kDefaultScoringMaxWidth = 1024;
        constexpr int kMaxInteriorInpaintRings = 64;
        constexpr std::size_t kRasterizerHeadroomBytes = 256u * 1024u * 1024u;
        constexpr std::size_t kBytesPerPixelBaseGpu = 112u;
        constexpr std::size_t kBytesPerPixelUnitRaysGpu = 16u;
        constexpr std::size_t kBytesPerTexelGpu =
            sizeof(cuda::BakeTexelSample) + 8u * sizeof(float);
        // Compact host packed_xy (4 B) + WDDM backing commit for GPU sample/accumulator buffers (60 B) + slack.
        constexpr std::size_t kBytesPerTexelHostCommit = 68u;
        // Cap per-batch GPU allocation (~7.68 GB for samples + FP32 accumulators, still dynamically
        // bounded by 55% of free VRAM AND 40% of Windows available RAM/commit) so typical indoor/mid
        // scenes (~100M texels) finish in a single camera pass while 1km+ scenes stream safely.
        constexpr std::size_t kMaxTexelsPerBatchCap = 128'000'000u;
        constexpr std::size_t kComposeGroupMaxPages = 32u;

        struct CameraDimGuard {
            core::Camera* cam = nullptr;
            int width = 0;
            int height = 0;
            bool loaded = false;
            CameraDimGuard(core::Camera& c, const int new_w, const int new_h)
                : cam(&c),
                  width(c.image_width()),
                  height(c.image_height()),
                  loaded(c.image_size_loaded()) {
                cam->set_image_dimensions(new_w, new_h);
            }
            ~CameraDimGuard() {
                if (cam != nullptr) {
                    cam->restore_image_dimensions(width, height, loaded);
                }
            }
            CameraDimGuard(const CameraDimGuard&) = delete;
            CameraDimGuard& operator=(const CameraDimGuard&) = delete;
        };

        // Ensures pure diffuse SH0 renders even when the loaded model carries SH1-SH3 coefficients.
        struct ShDegreeGuard {
            core::SplatData* model = nullptr;
            int prev_degree = 0;
            explicit ShDegreeGuard(core::SplatData& m)
                : model(&m), prev_degree(m.get_active_sh_degree()) {
                if (prev_degree != 0) {
                    m.set_active_sh_degree(0);
                }
            }
            ~ShDegreeGuard() {
                if (model != nullptr && model->get_active_sh_degree() != prev_degree) {
                    model->set_active_sh_degree(prev_degree);
                }
            }
            ShDegreeGuard(const ShDegreeGuard&) = delete;
            ShDegreeGuard& operator=(const ShDegreeGuard&) = delete;
        };

        struct LoadedImageGuard {
            unsigned char* data = nullptr;
            ~LoadedImageGuard() {
                if (data != nullptr) {
                    core::free_image(data);
                    data = nullptr;
                }
            }
            LoadedImageGuard() = default;
            explicit LoadedImageGuard(unsigned char* ptr) : data(ptr) {}
            LoadedImageGuard(const LoadedImageGuard&) = delete;
            LoadedImageGuard& operator=(const LoadedImageGuard&) = delete;
            LoadedImageGuard(LoadedImageGuard&& other) noexcept : data(other.data) {
                other.data = nullptr;
            }
            LoadedImageGuard& operator=(LoadedImageGuard&& other) noexcept {
                if (this != &other) {
                    if (data != nullptr) {
                        core::free_image(data);
                    }
                    data = other.data;
                    other.data = nullptr;
                }
                return *this;
            }
        };

        struct PrefetchedBakeView {
            std::size_t view_index = 0u;
            // Photo payload (one of jpeg_bytes OR img is populated when load_photo is enabled).
            std::vector<std::uint8_t> jpeg_bytes;
            LoadedImageGuard img;
            int width = 0;
            int height = 0;
            int channels = 0;
            // Optional off-thread decoded 8-bit grayscale mask [mask_h, mask_w].
            std::vector<std::uint8_t> mask_u8;
            int mask_w = 0;
            int mask_h = 0;
            bool has_mask_u8 = false;
            std::string error;
        };

        [[nodiscard]] bool read_jpeg_file_bytes_if_jpeg(
            const std::filesystem::path& path,
            std::vector<std::uint8_t>& out_bytes) {
            std::ifstream in;
            if (!core::open_file_for_read(path, std::ios::binary | std::ios::ate, in) || !in) {
                return false;
            }
            const std::streampos end_pos = in.tellg();
            if (end_pos < 4) {
                return false;
            }
            const auto file_size = static_cast<std::size_t>(end_pos);
            in.seekg(0, std::ios::beg);
            unsigned char magic[2] = {0, 0};
            if (!in.read(reinterpret_cast<char*>(magic), 2) ||
                magic[0] != 0xFFu || magic[1] != 0xD8u) {
                return false;
            }
            out_bytes.resize(file_size);
            out_bytes[0] = magic[0];
            out_bytes[1] = magic[1];
            if (!in.read(reinterpret_cast<char*>(out_bytes.data() + 2u),
                         static_cast<std::streamsize>(file_size - 2u))) {
                out_bytes.clear();
                return false;
            }
            return true;
        }

        // Multi-worker bounded background prefetcher delivering views in exact index order:
        // - Reads raw JPEG bytes for GPU nvJPEG decode/resize (falling back to CPU decode for non-JPEG).
        // - Decodes 8-bit disk masks off the GPU thread so PNG decoding never stalls CUDA submission.
        class AsyncViewPrefetcher {
        public:
            static constexpr std::size_t kMaxInFlight = 8u;
            static constexpr std::size_t kMaxWorkers = 6u;

            AsyncViewPrefetcher(
                const std::vector<std::shared_ptr<core::Camera>>& cameras,
                std::vector<std::size_t> view_indices,
                const int texture_max_width,
                const core::param::MaskMode mask_mode,
                const bool load_photo,
                const bool prefer_nvjpeg,
                std::stop_token external_stop)
                : views_(std::move(view_indices)),
                  slots_(kMaxInFlight),
                  slot_ready_(kMaxInFlight, false),
                  stop_bridge_(external_stop, [this]() { request_stop(); }) {
                if (views_.empty()) {
                    return;
                }
                const unsigned int hw = std::max(1u, std::thread::hardware_concurrency());
                const std::size_t num_workers = std::min<std::size_t>(
                    {kMaxWorkers, views_.size(), static_cast<std::size_t>(std::max(1u, hw / 2u))});
                const std::stop_token worker_tok = stop_source_.get_token();
                workers_.reserve(num_workers);
                for (std::size_t wi = 0; wi < num_workers; ++wi) {
                    workers_.emplace_back([this, &cameras, texture_max_width, mask_mode, load_photo, prefer_nvjpeg, worker_tok]() {
                        while (!worker_tok.stop_requested()) {
                            std::size_t seq = 0u;
                            {
                                std::unique_lock<std::mutex> lk(mutex_);
                                cv_.wait(lk, [&]() {
                                    return worker_tok.stop_requested() ||
                                           next_assign_ >= views_.size() ||
                                           (next_assign_ - next_consume_) < kMaxInFlight;
                                });
                                if (worker_tok.stop_requested() || next_assign_ >= views_.size()) {
                                    break;
                                }
                                seq = next_assign_++;
                            }

                            PrefetchedBakeView item;
                            const std::size_t vi = views_[seq];
                            item.view_index = vi;
                            const core::Camera& cam = *cameras[vi];

                            if (load_photo) {
                                if (cam.image_path().empty()) {
                                    item.error = std::format(
                                        "Camera '{}' has an empty image path", cam.image_name());
                                } else {
                                    try {
                                        bool loaded_raw_jpeg = false;
                                        if (prefer_nvjpeg) {
                                            loaded_raw_jpeg = read_jpeg_file_bytes_if_jpeg(
                                                cam.image_path(), item.jpeg_bytes);
                                        }
                                        if (!loaded_raw_jpeg) {
                                            auto [raw_ptr, w, h, c] =
                                                core::load_image(cam.image_path(), 1, texture_max_width);
                                            item.img = LoadedImageGuard(raw_ptr);
                                            item.width = w;
                                            item.height = h;
                                            item.channels = c;
                                            if (raw_ptr == nullptr || w <= 0 || h <= 0 ||
                                                (c != 1 && c != 3 && c != 4)) {
                                                item.error = std::format(
                                                    "Failed to load camera image '{}' for baking",
                                                    cam.image_name());
                                            }
                                        }
                                    } catch (const std::exception& e) {
                                        item.error = std::format(
                                            "Failed to load camera image '{}' for baking: {}",
                                            cam.image_name(), e.what());
                                    }
                                }
                            }

                            if (item.error.empty() &&
                                mask_mode != core::param::MaskMode::None &&
                                cam.has_mask() && !cam.has_in_memory_mask()) {
                                const auto mask_path = cam.mask_path();
                                if (!mask_path.empty()) {
                                    const float qstep = core::image_quantization_step(mask_path);
                                    // Prefetch 8-bit disk masks natively (no Lanczos); fall back to GPU loader for >8-bit.
                                    if (qstep > 0.0f && qstep >= (1.0f / 300.0f)) {
                                        try {
                                            auto [mptr, mw, mh, mc] = core::load_image(mask_path, 1, 0);
                                            LoadedImageGuard mguard(mptr);
                                            if (mptr != nullptr && mw > 0 && mh > 0 &&
                                                (mc == 1 || mc == 3 || mc == 4)) {
                                                const std::size_t npix =
                                                    static_cast<std::size_t>(mw) * static_cast<std::size_t>(mh);
                                                item.mask_u8.resize(npix);
                                                if (mc == 1) {
                                                    std::memcpy(item.mask_u8.data(), mptr, npix);
                                                } else {
                                                    for (std::size_t p = 0; p < npix; ++p) {
                                                        const std::size_t off = p * static_cast<std::size_t>(mc);
                                                        const unsigned int sum =
                                                            static_cast<unsigned int>(mptr[off + 0u]) +
                                                            static_cast<unsigned int>(mptr[off + 1u]) +
                                                            static_cast<unsigned int>(mptr[off + 2u]);
                                                        item.mask_u8[p] = static_cast<std::uint8_t>((sum + 1u) / 3u);
                                                    }
                                                }
                                                item.mask_w = mw;
                                                item.mask_h = mh;
                                                item.has_mask_u8 = true;
                                            }
                                        } catch (const std::exception&) {
                                            // Defer error handling to canonical GPU mask loader on main thread.
                                            item.mask_u8.clear();
                                            item.has_mask_u8 = false;
                                        }
                                    }
                                }
                            }

                            {
                                std::lock_guard<std::mutex> lk(mutex_);
                                const std::size_t slot = seq % kMaxInFlight;
                                slots_[slot] = std::move(item);
                                slot_ready_[slot] = true;
                            }
                            cv_.notify_all();
                        }
                    });
                }
            }

            ~AsyncViewPrefetcher() {
                request_stop();
                for (auto& w : workers_) {
                    if (w.joinable()) {
                        w.join();
                    }
                }
            }

            AsyncViewPrefetcher(const AsyncViewPrefetcher&) = delete;
            AsyncViewPrefetcher& operator=(const AsyncViewPrefetcher&) = delete;

            void request_stop() noexcept {
                stop_source_.request_stop();
                cv_.notify_all();
            }

            [[nodiscard]] bool pop(PrefetchedBakeView& out) {
                std::unique_lock<std::mutex> lk(mutex_);
                if (next_consume_ >= views_.size()) {
                    return false;
                }
                const std::size_t slot = next_consume_ % kMaxInFlight;
                cv_.wait(lk, [&]() {
                    return slot_ready_[slot] || stop_source_.stop_requested();
                });
                if (!slot_ready_[slot]) {
                    return false;
                }
                out = std::move(slots_[slot]);
                slot_ready_[slot] = false;
                ++next_consume_;
                lk.unlock();
                cv_.notify_all();
                return true;
            }

        private:
            std::vector<std::size_t> views_;
            std::mutex mutex_;
            std::condition_variable cv_;
            std::vector<PrefetchedBakeView> slots_;
            std::vector<bool> slot_ready_;
            std::size_t next_assign_ = 0u;
            std::size_t next_consume_ = 0u;
            std::stop_source stop_source_;
            std::stop_callback<std::function<void()>> stop_bridge_;
            std::vector<std::jthread> workers_;
        };

        struct ScopedCudaEvent {
            cudaEvent_t event = nullptr;
            bool recorded = false;

            ScopedCudaEvent() {
                if (cudaEventCreateWithFlags(&event, cudaEventDisableTiming) != cudaSuccess) {
                    (void)cudaGetLastError();
                    event = nullptr;
                }
            }
            ~ScopedCudaEvent() {
                if (event != nullptr) {
                    (void)cudaEventDestroy(event);
                    event = nullptr;
                }
            }
            ScopedCudaEvent(const ScopedCudaEvent&) = delete;
            ScopedCudaEvent& operator=(const ScopedCudaEvent&) = delete;

            void wait() {
                if (recorded && event != nullptr) {
                    const cudaError_t err = cudaEventSynchronize(event);
                    recorded = false;
                    if (err != cudaSuccess) {
                        throw std::runtime_error(std::format(
                            "CUDA event sync failed: {}", cudaGetErrorString(err)));
                    }
                }
            }

            void record(const cudaStream_t stream) {
                if (event != nullptr) {
                    const cudaError_t err = cudaEventRecord(event, stream);
                    if (err != cudaSuccess) {
                        throw std::runtime_error(std::format(
                            "CUDA event record failed: {}", cudaGetErrorString(err)));
                    }
                    recorded = true;
                } else {
                    const cudaError_t err = cudaStreamSynchronize(stream);
                    if (err != cudaSuccess) {
                        throw std::runtime_error(std::format(
                            "CUDA stream sync fallback failed: {}", cudaGetErrorString(err)));
                    }
                }
            }
        };

        struct StreamSyncGuard {
            cudaStream_t stream = nullptr;
            ~StreamSyncGuard() {
                if (stream != nullptr) {
                    (void)cudaStreamSynchronize(stream);
                }
            }
        };

        // Dedicated non-blocking CUDA stream so RasterizerMemoryArena chains frames GPU-side
        // via cudaStreamWaitEvent instead of falling back to device-wide cudaDeviceSynchronize.
        // Pass an existing `borrowed` stream to reuse a caller-managed stream without retiring it.
        struct ScopedBakeCudaStream {
            cudaStream_t stream = nullptr;
            bool owned = false;

            explicit ScopedBakeCudaStream(const cudaStream_t borrowed = nullptr) {
                if (borrowed != nullptr) {
                    stream = borrowed;
                    owned = false;
                } else if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess) {
                    owned = true;
                } else {
                    (void)cudaGetLastError();
                    stream = core::getCurrentCUDAStream();
                }
            }

            ~ScopedBakeCudaStream() {
                if (owned && stream != nullptr) {
                    (void)training::release_gsplat_rasterizer_thread_local_caches();
                    core::CudaMemoryPool::instance().release_stream(stream);
                    (void)cudaStreamDestroy(stream);
                    stream = nullptr;
                }
            }

            ScopedBakeCudaStream(const ScopedBakeCudaStream&) = delete;
            ScopedBakeCudaStream& operator=(const ScopedBakeCudaStream&) = delete;
        };

        struct CudaRawBuffer {
            void* ptr = nullptr;
            cudaStream_t stream_ = nullptr;
            CudaRawBuffer() = default;
            explicit CudaRawBuffer(const std::size_t bytes, const cudaStream_t stream = nullptr)
                : stream_(stream) {
                if (bytes > 0u) {
                    const cudaError_t err = cudaMalloc(&ptr, bytes);
                    if (err != cudaSuccess) {
                        throw std::runtime_error(std::format(
                            "CUDA allocation failed ({} bytes): {}",
                            bytes, cudaGetErrorString(err)));
                    }
                }
            }
            ~CudaRawBuffer() {
                if (ptr != nullptr) {
                    if (std::uncaught_exceptions() > 0) {
                        (void)cudaStreamSynchronize(stream_);
                    }
                    (void)cudaFree(ptr);
                    ptr = nullptr;
                }
            }
            void set_stream(const cudaStream_t s) noexcept { stream_ = s; }
            CudaRawBuffer(const CudaRawBuffer&) = delete;
            CudaRawBuffer& operator=(const CudaRawBuffer&) = delete;
            CudaRawBuffer(CudaRawBuffer&& other) noexcept : ptr(other.ptr), stream_(other.stream_) {
                other.ptr = nullptr;
                other.stream_ = nullptr;
            }
            CudaRawBuffer& operator=(CudaRawBuffer&& other) noexcept {
                if (this != &other) {
                    if (ptr != nullptr) {
                        if (std::uncaught_exceptions() > 0) {
                            (void)cudaStreamSynchronize(stream_);
                        }
                        (void)cudaFree(ptr);
                    }
                    ptr = other.ptr;
                    stream_ = other.stream_;
                    other.ptr = nullptr;
                    other.stream_ = nullptr;
                }
                return *this;
            }
            template <typename T>
            [[nodiscard]] T* as() const noexcept {
                return static_cast<T*>(ptr);
            }
        };

        [[nodiscard]] std::uint8_t linear_to_srgb_u8(const float c) noexcept {
            const float s = cuda::linear_to_srgb_channel(c);
            const long v = std::lround(std::clamp(s, 0.0f, 1.0f) * 255.0f);
            return static_cast<std::uint8_t>(std::clamp(v, 0L, 255L));
        }

        [[nodiscard]] std::pair<int, int> resolve_camera_native_dims(const core::Camera& cam) {
            if (!cam.image_path().empty()) {
                const auto [pw, ph, pc] = core::probe_image_info(cam.image_path());
                (void)pc;
                if (pw > 0 && ph > 0) {
                    return {pw, ph};
                }
            }
            const int w = cam.camera_width() > 0 ? cam.camera_width() : cam.image_width();
            const int h = cam.camera_height() > 0 ? cam.camera_height() : cam.image_height();
            return {w, h};
        }

        [[nodiscard]] int resolve_scoring_max_width(
            const SplatMeshSettings& settings,
            const int scoring_max_width) noexcept {
            const int base = (scoring_max_width > 0) ? scoring_max_width : kDefaultScoringMaxWidth;
            if (settings.texture_max_width > 0) {
                return std::min(base, settings.texture_max_width);
            }
            return base;
        }

        [[nodiscard]] std::expected<void, std::string> render_rgbd_and_median_depth(
            core::Camera& cam,
            core::SplatData& model,
            const int width,
            const int height,
            core::Tensor& bg_color,
            const cudaStream_t stream,
            core::Tensor& out_image_chw,
            core::Tensor& out_median_depth_hw) {
            CameraDimGuard dim_guard(cam, width, height);
            ShDegreeGuard sh_guard(model);

            if (!out_median_depth_hw.is_valid() ||
                out_median_depth_hw.ndim() != 2u ||
                static_cast<int>(out_median_depth_hw.shape()[0]) != height ||
                static_cast<int>(out_median_depth_hw.shape()[1]) != width ||
                out_median_depth_hw.stream() != stream) {
                out_median_depth_hw = core::Tensor::empty(
                    {static_cast<std::size_t>(height), static_cast<std::size_t>(width)},
                    core::Device::CUDA,
                    core::DataType::Float32);
                out_median_depth_hw.set_stream(stream);
            }

            core::CUDAStreamGuard stream_guard(stream);
            auto res = training::gsplat_rasterize_forward(
                cam,
                model,
                bg_color,
                0, 0, 0, 0,
                1.0f,
                training::GsplatRenderMode::RGB_D,
                /*use_gut=*/true,
                {},
                {},
                out_median_depth_hw.ptr<float>(),
                8u,
                /*enable_sb=*/false,
                0.0f,
                /*allow_speculative=*/true,
                0,
                training::ChunkCullMode::ReadOnly);
            if (!res) {
                return std::unexpected(res.error());
            }
            const cudaStream_t fwd_stream = res->second.stream;
            core::GlobalArenaManager::instance().get_arena().end_frame(res->second.frame_id, fwd_stream);

            out_image_chw = res->first.image;
            if (!out_image_chw.is_valid() || out_image_chw.ndim() != 3u || out_image_chw.shape()[0] != 3u) {
                return std::unexpected("RGB_D rasterizer returned unexpected image tensor shape");
            }
            if (!out_image_chw.is_contiguous()) {
                out_image_chw = out_image_chw.contiguous();
            }
            out_image_chw.set_stream(fwd_stream);
            return {};
        }

        [[nodiscard]] std::expected<void, std::string> render_depth_and_median_depth(
            core::Camera& cam,
            core::SplatData& model,
            const int width,
            const int height,
            core::Tensor& bg_color,
            const cudaStream_t stream,
            core::Tensor& out_median_depth_hw) {
            CameraDimGuard dim_guard(cam, width, height);
            ShDegreeGuard sh_guard(model);

            if (!out_median_depth_hw.is_valid() ||
                out_median_depth_hw.ndim() != 2u ||
                static_cast<int>(out_median_depth_hw.shape()[0]) != height ||
                static_cast<int>(out_median_depth_hw.shape()[1]) != width ||
                out_median_depth_hw.stream() != stream) {
                out_median_depth_hw = core::Tensor::empty(
                    {static_cast<std::size_t>(height), static_cast<std::size_t>(width)},
                    core::Device::CUDA,
                    core::DataType::Float32);
                out_median_depth_hw.set_stream(stream);
            }

            core::CUDAStreamGuard stream_guard(stream);
            auto res = training::gsplat_rasterize_forward(
                cam,
                model,
                bg_color,
                0, 0, 0, 0,
                1.0f,
                training::GsplatRenderMode::D,
                /*use_gut=*/true,
                {},
                {},
                out_median_depth_hw.ptr<float>(),
                8u,
                /*enable_sb=*/false,
                0.0f,
                /*allow_speculative=*/true,
                0,
                training::ChunkCullMode::ReadOnly);
            if (!res) {
                return std::unexpected(res.error());
            }
            const cudaStream_t fwd_stream = res->second.stream;
            core::GlobalArenaManager::instance().get_arena().end_frame(res->second.frame_id, fwd_stream);
            return {};
        }

        [[nodiscard]] std::expected<std::vector<cuda::BakeFaceData>, std::string> build_face_data(
            const TriangleMesh& mesh) {
            std::vector<cuda::BakeFaceData> out;
            out.reserve(mesh.faces.size());
            const std::size_t vcount = mesh.vertices.size();
            for (std::size_t f = 0; f < mesh.faces.size(); ++f) {
                const glm::uvec3 tri = mesh.faces[f];
                if (tri.x >= vcount || tri.y >= vcount || tri.z >= vcount) {
                    return std::unexpected(std::format(
                        "Face {} references out-of-range vertex index", f));
                }
                const glm::vec3& v0 = mesh.vertices[tri.x];
                const glm::vec3& v1 = mesh.vertices[tri.y];
                const glm::vec3& v2 = mesh.vertices[tri.z];
                out.push_back({v0.x, v0.y, v0.z, v1.x, v1.y, v1.z, v2.x, v2.y, v2.z});
            }
            return out;
        }

        [[nodiscard]] std::expected<void, std::string> upload_or_load_camera_mask_gpu(
            const core::Camera& cam,
            const PrefetchedBakeView* prefetched,
            const int width,
            const int height,
            const core::param::MaskMode mask_mode,
            const cudaStream_t stream,
            core::Tensor& scratch_mask_u8,
            core::Tensor& out_mask_gpu) {
            if (mask_mode == core::param::MaskMode::None || !cam.has_mask()) {
                out_mask_gpu = {};
                return {};
            }
            if (prefetched != nullptr && prefetched->has_mask_u8 &&
                !prefetched->mask_u8.empty() && prefetched->mask_w > 0 && prefetched->mask_h > 0) {
                const auto mh = static_cast<std::size_t>(prefetched->mask_h);
                const auto mw = static_cast<std::size_t>(prefetched->mask_w);
                if (!scratch_mask_u8.is_valid() ||
                    scratch_mask_u8.ndim() != 2u ||
                    scratch_mask_u8.shape()[0] != mh ||
                    scratch_mask_u8.shape()[1] != mw ||
                    scratch_mask_u8.stream() != stream) {
                    scratch_mask_u8 = core::Tensor::empty({mh, mw}, core::Device::CUDA, core::DataType::UInt8);
                    scratch_mask_u8.set_stream(stream);
                }
                if (const cudaError_t err = cudaMemcpyAsync(
                        scratch_mask_u8.ptr<std::uint8_t>(),
                        prefetched->mask_u8.data(),
                        mh * mw,
                        cudaMemcpyHostToDevice,
                        stream);
                    err != cudaSuccess) {
                    return std::unexpected(std::format(
                        "Mask H2D copy failed on view '{}': {}",
                        cam.image_name(), cudaGetErrorString(err)));
                }
                const bool sai = (mask_mode == core::param::MaskMode::SegmentAndIgnore);
                core::CUDAStreamGuard stream_guard(stream);
                core::Tensor norm_f32;
                if (prefetched->mask_w != width || prefetched->mask_h != height) {
                    norm_f32 = core::resize_mask_nearest(
                        scratch_mask_u8, height, width, stream, /*suppress_mixed_sky_keep=*/sai);
                } else {
                    norm_f32 = core::cuda::normalize_mask_bytes(scratch_mask_u8);
                }
                norm_f32.set_stream(stream);

                const auto hw_h = static_cast<std::size_t>(height);
                const auto hw_w = static_cast<std::size_t>(width);
                if (!out_mask_gpu.is_valid() ||
                    out_mask_gpu.ndim() != 2u ||
                    out_mask_gpu.shape()[0] != hw_h ||
                    out_mask_gpu.shape()[1] != hw_w ||
                    out_mask_gpu.stream() != stream) {
                    out_mask_gpu = core::Tensor::empty({hw_h, hw_w}, core::Device::CUDA, core::DataType::UInt8);
                    out_mask_gpu.set_stream(stream);
                }
                cuda::launch_classify_mask_gpu(
                    norm_f32.ptr<float>(),
                    out_mask_gpu.ptr<std::uint8_t>(),
                    static_cast<std::uint64_t>(hw_h) * static_cast<std::uint64_t>(hw_w),
                    sai,
                    /*invert=*/false,
                    /*threshold=*/0.5f,
                    stream);
                return {};
            }

            out_mask_gpu = cuda::load_classified_mask_gpu(
                cam, width, height, mask_mode, /*invert=*/false, /*threshold=*/0.5f, stream);
            return {};
        }

        [[nodiscard]] std::expected<void, std::string> validate_cameras_non_null(
            const std::vector<std::shared_ptr<core::Camera>>& cameras,
            const char* caller) {
            if (cameras.empty()) {
                return std::unexpected(std::format("{} requires at least one camera", caller));
            }
            for (std::size_t i = 0; i < cameras.size(); ++i) {
                if (!cameras[i]) {
                    return std::unexpected(std::format("{} received null camera at index {}", caller, i));
                }
            }
            return {};
        }

        [[nodiscard]] constexpr std::uint32_t pack_texel_xy(
            const std::uint32_t px,
            const std::uint32_t py) noexcept {
            return (py << 16u) | (px & 0xFFFFu);
        }

        struct PagePlan {
            std::size_t global_page_id = 0u;
            std::size_t unwrap_index = 0u;
            int local_page_index = 0;
            int side = 0;
        };

        struct RasterizedPageData {
            std::vector<std::uint32_t> packed_xy;
            std::vector<cuda::BakeTexelSample> samples;
        };

        // Compact page state held on host while GPU baking runs. Once `samples` are uploaded to
        // `d_samples`, `samples` is released immediately so host RAM stays at 4 bytes/texel.
        struct PendingPage {
            PagePlan plan;
            std::vector<std::uint32_t> packed_xy;
            std::vector<cuda::BakeTexelSample> pending_samples; // non-empty only for carryover/split pages
            std::size_t next_offset = 0u;
            // Allocated lazily ONLY if a single gigantic page exceeds max_texels_per_batch.
            std::vector<float> split_photo_acc;
            std::vector<float> split_photo_w;
            std::vector<float> split_fb_acc;
            std::vector<float> split_fb_w;
        };

        struct ActiveBatchSlice {
            PendingPage* page = nullptr;
            std::unique_ptr<PendingPage> owned_page; // set when this slice finishes the page
            std::size_t begin = 0u;
            std::size_t count = 0u;
            bool is_split = false;
        };

        struct ComposePageJob {
            std::size_t global_page_id = 0u;
            int side = 0;
            std::vector<std::uint32_t> packed_xy;
            // Fast GPU-resolved sRGB RGBA8+status path (4 B/texel: r,g,b,status; 0=empty,1=photo,2=fallback).
            std::vector<std::uint8_t> resolved_rgba_status;
            // FP32 path used only for rare gigantic pages split across multiple batches.
            std::vector<float> photo_accum_rgb;
            std::vector<float> photo_weight;
            std::vector<float> fallback_accum_rgb;
            std::vector<float> fallback_weight;
        };

        struct ComposePageCounts {
            std::size_t photo_baked_texels = 0u;
            std::size_t fallback_sh0_texels = 0u;
            std::size_t inpainted_texels = 0u;
        };

        // Single-pass conservative CPU rasterization of one UV page into separated compact
        // (px, py) coordinates (4 B/texel) and GPU-uploadable BakeTexelSample structs.
        [[nodiscard]] RasterizedPageData rasterize_page_texels_cpu(
            const TriangleMesh& mesh,
            const int page_index,
            const int side,
            const std::vector<std::int32_t>& face_best_view) {
            RasterizedPageData out;
            if (side <= 0 || mesh.faces.empty()) {
                return out;
            }
            const bool has_normals = (mesh.normals.size() == mesh.vertices.size());
            const std::size_t pixel_count = static_cast<std::size_t>(side) * static_cast<std::size_t>(side);
            std::vector<std::uint8_t> occupied(pixel_count, 0u);
            const std::size_t reserve_n = std::min<std::size_t>(pixel_count, mesh.faces.size() * 8u);
            out.packed_xy.reserve(reserve_n);
            out.samples.reserve(reserve_n);

            const double s_dim = static_cast<double>(side);
            constexpr double kBaryEps = 1e-4;

            for (std::size_t fi = 0; fi < mesh.faces.size(); ++fi) {
                if (mesh.face_page[fi] != page_index) {
                    continue;
                }
                const glm::uvec3 tri = mesh.faces[fi];
                const glm::vec3 p0 = mesh.vertices[tri.x];
                const glm::vec3 p1 = mesh.vertices[tri.y];
                const glm::vec3 p2 = mesh.vertices[tri.z];
                const glm::vec2 uv0 = mesh.uvs[tri.x];
                const glm::vec2 uv1 = mesh.uvs[tri.y];
                const glm::vec2 uv2 = mesh.uvs[tri.z];

                const glm::vec3 face_n_raw = glm::cross(p1 - p0, p2 - p0);
                const float face_n_len = glm::length(face_n_raw);
                if (!(face_n_len > 1e-12f) || !std::isfinite(face_n_len)) {
                    continue;
                }
                const glm::vec3 face_n = face_n_raw / face_n_len;

                const glm::vec3 n0 = has_normals ? mesh.normals[tri.x] : face_n;
                const glm::vec3 n1 = has_normals ? mesh.normals[tri.y] : face_n;
                const glm::vec3 n2 = has_normals ? mesh.normals[tri.z] : face_n;

                const double x0 = static_cast<double>(uv0.x) * s_dim;
                const double y0 = static_cast<double>(uv0.y) * s_dim;
                const double x1 = static_cast<double>(uv1.x) * s_dim;
                const double y1 = static_cast<double>(uv1.y) * s_dim;
                const double x2 = static_cast<double>(uv2.x) * s_dim;
                const double y2 = static_cast<double>(uv2.y) * s_dim;

                const double area2 = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0);
                const std::int32_t chosen_view =
                    (fi < face_best_view.size()) ? face_best_view[fi] : -1;

                auto emit_texel = [&](const int px, const int py,
                                      const double w0, const double w1, const double w2) {
                    const std::size_t pidx =
                        static_cast<std::size_t>(py) * static_cast<std::size_t>(side) +
                        static_cast<std::size_t>(px);
                    if (occupied[pidx] != 0u) {
                        return;
                    }
                    occupied[pidx] = 1u;
                    const float fw0 = static_cast<float>(w0);
                    const float fw1 = static_cast<float>(w1);
                    const float fw2 = static_cast<float>(w2);
                    const glm::vec3 pos = fw0 * p0 + fw1 * p1 + fw2 * p2;
                    glm::vec3 nrm = fw0 * n0 + fw1 * n1 + fw2 * n2;
                    const float nlen = glm::length(nrm);
                    nrm = (nlen > 1e-6f && std::isfinite(nlen)) ? (nrm / nlen) : face_n;

                    out.packed_xy.push_back(pack_texel_xy(
                        static_cast<std::uint32_t>(px), static_cast<std::uint32_t>(py)));
                    out.samples.push_back({pos.x, pos.y, pos.z, nrm.x, nrm.y, nrm.z, chosen_view});
                };

                const int min_x = std::clamp(static_cast<int>(std::floor(std::min({x0, x1, x2}))), 0, side - 1);
                const int max_x = std::clamp(static_cast<int>(std::ceil(std::max({x0, x1, x2}))), 0, side - 1);
                const int min_y = std::clamp(static_cast<int>(std::floor(std::min({y0, y1, y2}))), 0, side - 1);
                const int max_y = std::clamp(static_cast<int>(std::ceil(std::max({y0, y1, y2}))), 0, side - 1);

                bool emitted_any = false;
                if (std::abs(area2) > 1e-12 && std::isfinite(area2)) {
                    const double inv_area2 = 1.0 / area2;
                    for (int py = min_y; py <= max_y; ++py) {
                        const double cy = static_cast<double>(py) + 0.5;
                        for (int px = min_x; px <= max_x; ++px) {
                            const double cx = static_cast<double>(px) + 0.5;
                            const double w0 = ((x1 - cx) * (y2 - cy) - (x2 - cx) * (y1 - cy)) * inv_area2;
                            const double w1 = ((x2 - cx) * (y0 - cy) - (x0 - cx) * (y2 - cy)) * inv_area2;
                            const double w2 = 1.0 - w0 - w1;
                            if (w0 >= -kBaryEps && w1 >= -kBaryEps && w2 >= -kBaryEps) {
                                const double cw0 = std::max(0.0, w0);
                                const double cw1 = std::max(0.0, w1);
                                const double cw2 = std::max(0.0, w2);
                                const double csum = cw0 + cw1 + cw2;
                                if (csum > 0.0) {
                                    emit_texel(px, py, cw0 / csum, cw1 / csum, cw2 / csum);
                                    emitted_any = true;
                                }
                            }
                        }
                    }
                }
                if (!emitted_any) {
                    const int cpx = std::clamp(static_cast<int>(std::floor((x0 + x1 + x2) / 3.0)), 0, side - 1);
                    const int cpy = std::clamp(static_cast<int>(std::floor((y0 + y1 + y2) / 3.0)), 0, side - 1);
                    emit_texel(cpx, cpy, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0);
                }
            }
            out.packed_xy.shrink_to_fit();
            out.samples.shrink_to_fit();
            return out;
        }

        [[nodiscard]] std::expected<std::size_t, std::string> compute_max_texels_per_batch(
            const std::vector<std::shared_ptr<core::Camera>>& cameras,
            const int texture_max_width) {
            core::CudaMemoryPool::instance().trim_cached_memory();

            std::size_t free_bytes = 0u;
            std::size_t total_bytes = 0u;
            if (const cudaError_t err = cudaMemGetInfo(&free_bytes, &total_bytes); err != cudaSuccess) {
                return std::unexpected(std::format(
                    "cudaMemGetInfo failed during bake budget planning: {}", cudaGetErrorString(err)));
            }
            if (const auto budget_gib = io::query_training_gpu_vram_gib(); budget_gib.has_value()) {
                constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
                const double total_gib = static_cast<double>(total_bytes) / kGiB;
                if (std::isfinite(*budget_gib) && total_gib > 0.0) {
                    const double clamped_gib = std::clamp(*budget_gib, 0.5, std::max(0.5, total_gib));
                    const std::size_t cap_total =
                        std::min(total_bytes, static_cast<std::size_t>(clamped_gib * kGiB));
                    if (cap_total < total_bytes) {
                        const std::size_t used = (total_bytes > free_bytes) ? (total_bytes - free_bytes) : 0u;
                        const std::size_t sim_free = (cap_total > used) ? (cap_total - used) : 0u;
                        free_bytes = std::min(free_bytes, sim_free);
                    }
                }
            }

            std::size_t max_view_bytes = 0u;
            for (const auto& cam : cameras) {
                if (!cam) {
                    continue;
                }
                const auto [nw, nh] = resolve_camera_native_dims(*cam);
                const auto [w, h] = core::resized_image_dimensions(nw, nh, 1, texture_max_width);
                const std::size_t pix = static_cast<std::size_t>(std::max(1, w)) *
                                        static_cast<std::size_t>(std::max(1, h));
                // Includes photo/splat/low-pass/tmp/depth/mask buffers, transient mask resize,
                // rasterizer caches (image_chw, alpha_chw, median_ids, median_deltas, last_ids,
                // depth_chw), plus unit_rays_cache for non-pinhole lenses and phase_arena headroom.
                std::size_t bpp = kBytesPerPixelBaseGpu;
                if (cam->camera_model_type() != core::CameraModelType::PINHOLE) {
                    bpp += kBytesPerPixelUnitRaysGpu;
                }
                const std::size_t bytes = pix * bpp + kRasterizerHeadroomBytes;
                max_view_bytes = std::max(max_view_bytes, bytes);
            }

            const std::size_t budget_bytes = static_cast<std::size_t>(
                static_cast<double>(free_bytes) * 0.55);
            if (budget_bytes <= max_view_bytes) {
                return std::unexpected(std::format(
                    "Insufficient free GPU memory for texture baking ({:.1f} MiB usable, {:.1f} MiB required per view)",
                    static_cast<double>(budget_bytes) / (1024.0 * 1024.0),
                    static_cast<double>(max_view_bytes) / (1024.0 * 1024.0)));
            }
            const std::size_t texel_budget = budget_bytes - max_view_bytes;
            std::size_t max_texels = std::clamp<std::size_t>(
                texel_budget / kBytesPerTexelGpu, 1u, kMaxTexelsPerBatchCap);

#ifdef _WIN32
            // On Windows WDDM, every cudaMalloc also consumes OS virtual-memory commit charge.
            // Bound batch texels by available physical RAM & commit limit so GPU allocations
            // never fail with cudaErrorMemoryAllocation while VRAM still has plenty of headroom.
            MEMORYSTATUSEX mem{};
            mem.dwLength = sizeof(mem);
            if (GlobalMemoryStatusEx(&mem) != FALSE) {
                const std::uint64_t avail_host =
                    std::min<std::uint64_t>(mem.ullAvailPhys, mem.ullAvailPageFile);
                constexpr std::uint64_t kHostReserveBytes = 1024ULL * 1024ULL * 1024ULL;
                const std::uint64_t usable_host =
                    (avail_host > kHostReserveBytes) ? (avail_host - kHostReserveBytes) : (avail_host / 2u);
                const std::size_t host_cap = std::max<std::size_t>(
                    262'144u,
                    static_cast<std::size_t>(
                        (static_cast<double>(usable_host) * 0.50) /
                        static_cast<double>(kBytesPerTexelHostCommit)));
                max_texels = std::min(max_texels, host_cap);
            }
#endif
            return std::max<std::size_t>(max_texels, 1u);
        }

        [[nodiscard]] std::expected<ComposePageCounts, std::string> compose_and_store_page_job(
            ComposePageJob& job,
            PageStore& page_store,
            const SplatMeshSettings& settings) {
            const int side = job.side;
            const std::size_t pixel_count =
                static_cast<std::size_t>(side) * static_cast<std::size_t>(side);
            std::vector<std::uint8_t> rgb(pixel_count * 3u, 0u);
            std::vector<std::uint8_t> valid(pixel_count, 0u);
            std::vector<std::uint8_t> covered(pixel_count, 0u);

            ComposePageCounts counts;
            const bool has_resolved = (job.resolved_rgba_status.size() == job.packed_xy.size() * 4u);
            const bool has_accums = !has_resolved && !job.photo_weight.empty();
            for (std::size_t i = 0; i < job.packed_xy.size(); ++i) {
                const std::uint32_t packed = job.packed_xy[i];
                const std::size_t px = static_cast<std::size_t>(packed & 0xFFFFu);
                const std::size_t py = static_cast<std::size_t>(packed >> 16u);
                const std::size_t pidx = py * static_cast<std::size_t>(side) + px;
                covered[pidx] = 1u;
                if (has_resolved) {
                    const std::size_t rbase = i * 4u;
                    const std::uint8_t status = job.resolved_rgba_status[rbase + 3u];
                    if (status != 0u) {
                        rgb[pidx * 3u + 0u] = job.resolved_rgba_status[rbase + 0u];
                        rgb[pidx * 3u + 1u] = job.resolved_rgba_status[rbase + 1u];
                        rgb[pidx * 3u + 2u] = job.resolved_rgba_status[rbase + 2u];
                        valid[pidx] = 1u;
                        if (status == 1u) {
                            ++counts.photo_baked_texels;
                        } else {
                            ++counts.fallback_sh0_texels;
                        }
                    }
                    continue;
                }
                if (!has_accums) {
                    continue;
                }
                const float pw = job.photo_weight[i];
                const float fw = job.fallback_weight[i];
                if (pw > 0.0f) {
                    const float inv_w = 1.0f / pw;
                    rgb[pidx * 3u + 0u] = linear_to_srgb_u8(job.photo_accum_rgb[i * 3u + 0u] * inv_w);
                    rgb[pidx * 3u + 1u] = linear_to_srgb_u8(job.photo_accum_rgb[i * 3u + 1u] * inv_w);
                    rgb[pidx * 3u + 2u] = linear_to_srgb_u8(job.photo_accum_rgb[i * 3u + 2u] * inv_w);
                    valid[pidx] = 1u;
                    ++counts.photo_baked_texels;
                } else if (fw > 0.0f) {
                    const float inv_w = 1.0f / fw;
                    rgb[pidx * 3u + 0u] = linear_to_srgb_u8(job.fallback_accum_rgb[i * 3u + 0u] * inv_w);
                    rgb[pidx * 3u + 1u] = linear_to_srgb_u8(job.fallback_accum_rgb[i * 3u + 1u] * inv_w);
                    rgb[pidx * 3u + 2u] = linear_to_srgb_u8(job.fallback_accum_rgb[i * 3u + 2u] * inv_w);
                    valid[pidx] = 1u;
                    ++counts.fallback_sh0_texels;
                }
            }

            // Release accumulator arrays immediately before inpainting/JPEG encoding.
            std::vector<std::uint8_t>().swap(job.resolved_rgba_status);
            std::vector<float>().swap(job.photo_accum_rgb);
            std::vector<float>().swap(job.photo_weight);
            std::vector<float>().swap(job.fallback_accum_rgb);
            std::vector<float>().swap(job.fallback_weight);
            std::vector<std::uint32_t>().swap(job.packed_xy);

            counts.inpainted_texels = inpaint_covered_chart_pixels(
                rgb, valid, covered, side, kMaxInteriorInpaintRings);

            // Dilate chart gutters BEFORE 2D unsharp masking so borders never sharpen against black.
            const int dilate_rings = std::max(8, settings.uv_padding);
            dilate_page_charts(rgb, valid, side, dilate_rings);

            if (settings.sharpen_textures) {
                sharpen_page_2d(rgb, side, kDefaultSharpenAmount);
            }

            if (const auto wr = page_store.write_rgb_encode_jpeg(
                    job.global_page_id, rgb.data(), side, side, settings.jpeg_quality);
                !wr) {
                return std::unexpected(wr.error());
            }
            return counts;
        }

        struct BakeAccumulateBuffers {
            core::Tensor photo_u8_hwc;
            core::Tensor photo_lin_chw;
            core::Tensor splat_lin_chw;
            core::Tensor photo_low_chw;
            core::Tensor splat_low_chw;
            core::Tensor tmp_photo_chw;
            core::Tensor tmp_splat_chw;
            core::Tensor low_depth_hw;
            core::Tensor low_mask_hw;
            core::Tensor median_depth_hw;
            core::Tensor mask_u8_raw;
            core::Tensor mask_hw;
            int alloc_w = 0;
            int alloc_h = 0;
            int low_scale = 1;
            int low_w = 0;
            int low_h = 0;

            void ensure_size(const int w, const int h, const cudaStream_t stream) {
                if (w == alloc_w && h == alloc_h && photo_lin_chw.is_valid()) {
                    return;
                }
                const int min_dim = std::min(w, h);
                low_scale = (min_dim >= 3000) ? 4 : ((min_dim >= 512) ? 2 : 1);
                low_w = (w + low_scale - 1) / low_scale;
                low_h = (h + low_scale - 1) / low_scale;

                const auto hw_w = static_cast<std::size_t>(w);
                const auto hw_h = static_cast<std::size_t>(h);
                const auto lw = static_cast<std::size_t>(low_w);
                const auto lh = static_cast<std::size_t>(low_h);

                auto make_f32_chw = [&](const std::size_t bh, const std::size_t bw) {
                    auto t = core::Tensor::empty({3u, bh, bw}, core::Device::CUDA, core::DataType::Float32);
                    t.set_stream(stream);
                    return t;
                };
                photo_lin_chw = make_f32_chw(hw_h, hw_w);
                splat_lin_chw = make_f32_chw(hw_h, hw_w);
                photo_low_chw = make_f32_chw(lh, lw);
                splat_low_chw = make_f32_chw(lh, lw);
                tmp_photo_chw = make_f32_chw(lh, lw);
                tmp_splat_chw = make_f32_chw(lh, lw);
                if (low_scale > 1) {
                    low_depth_hw = core::Tensor::empty({lh, lw}, core::Device::CUDA, core::DataType::Float32);
                    low_depth_hw.set_stream(stream);
                    low_mask_hw = core::Tensor::empty({lh, lw}, core::Device::CUDA, core::DataType::UInt8);
                    low_mask_hw.set_stream(stream);
                } else {
                    low_depth_hw = {};
                    low_mask_hw = {};
                }
                median_depth_hw = core::Tensor::empty({hw_h, hw_w}, core::Device::CUDA, core::DataType::Float32);
                median_depth_hw.set_stream(stream);
                alloc_w = w;
                alloc_h = h;
            }
        };

        [[nodiscard]] std::expected<void, std::string> run_bake_prefetched_view_onto_samples(
            core::Camera& cam,
            PrefetchedBakeView& prefetched,
            io::NvJpegDecoder* nvjpeg_decoder,
            const int texture_max_width,
            core::SplatData& model,
            const std::int32_t view_index,
            const core::param::MaskMode mask_mode,
            const cuda::BakeAccumulateParams& bake_params,
            core::Tensor& bg_color,
            const cudaStream_t stream,
            BakeAccumulateBuffers& bufs,
            const cuda::BakeTexelSample* d_samples,
            const std::uint64_t num_samples,
            float* d_photo_acc,
            float* d_photo_w,
            float* d_fb_acc,
            float* d_fb_w) {
            int w = 0;
            int h = 0;
            bool photo_ready_on_gpu = false;

            if (nvjpeg_decoder != nullptr && !prefetched.jpeg_bytes.empty()) {
                try {
                    core::Tensor photo_srgb_chw = nvjpeg_decoder->load_image_from_memory_gpu(
                        prefetched.jpeg_bytes,
                        /*resize_factor=*/1,
                        texture_max_width,
                        stream,
                        io::DecodeFormat::RGB,
                        /*output_uint8=*/false);
                    if (photo_srgb_chw.is_valid() && photo_srgb_chw.ndim() == 3u &&
                        photo_srgb_chw.shape()[0] == 3u) {
                        h = static_cast<int>(photo_srgb_chw.shape()[1]);
                        w = static_cast<int>(photo_srgb_chw.shape()[2]);
                        if (w > 0 && h > 0) {
                            bufs.ensure_size(w, h, stream);
                            const std::uint64_t num_pixels =
                                static_cast<std::uint64_t>(w) * static_cast<std::uint64_t>(h);
                            cuda::rgb_f32_chw_srgb_to_linear_chw_gpu(
                                photo_srgb_chw.ptr<float>(), num_pixels,
                                bufs.photo_lin_chw.ptr<float>(), stream);
                            photo_ready_on_gpu = true;
                        }
                    }
                } catch (const std::exception& e) {
                    LOG_DEBUG("Mesh: nvJPEG decode fallback on '{}': {}", cam.image_name(), e.what());
                }
            }

            if (!photo_ready_on_gpu) {
                if (prefetched.img.data == nullptr) {
                    try {
                        auto [raw_ptr, fw, fh, fc] =
                            core::load_image(cam.image_path(), 1, texture_max_width);
                        prefetched.img = LoadedImageGuard(raw_ptr);
                        prefetched.width = fw;
                        prefetched.height = fh;
                        prefetched.channels = fc;
                    } catch (const std::exception& e) {
                        return std::unexpected(std::format(
                            "Failed to load camera image '{}' for baking: {}",
                            cam.image_name(), e.what()));
                    }
                }
                const unsigned char* raw_ptr = prefetched.img.data;
                w = prefetched.width;
                h = prefetched.height;
                const int c = prefetched.channels;
                if (raw_ptr == nullptr || w <= 0 || h <= 0 || (c != 1 && c != 3 && c != 4)) {
                    return std::unexpected(std::format(
                        "Failed to load camera image '{}' for baking", cam.image_name()));
                }
                bufs.ensure_size(w, h, stream);

                const std::size_t img_bytes =
                    static_cast<std::size_t>(w) * static_cast<std::size_t>(h) * static_cast<std::size_t>(c);
                if (!bufs.photo_u8_hwc.is_valid() || bufs.photo_u8_hwc.numel() < img_bytes) {
                    bufs.photo_u8_hwc = core::Tensor::empty({img_bytes}, core::Device::CUDA, core::DataType::UInt8);
                    bufs.photo_u8_hwc.set_stream(stream);
                }
                if (const cudaError_t err = cudaMemcpyAsync(
                        bufs.photo_u8_hwc.ptr<std::uint8_t>(),
                        raw_ptr,
                        img_bytes,
                        cudaMemcpyHostToDevice,
                        stream);
                    err != cudaSuccess) {
                    return std::unexpected(std::format(
                        "Photo H2D copy failed on view '{}': {}", cam.image_name(), cudaGetErrorString(err)));
                }
                cuda::rgb_u8_hwc_srgb_to_linear_chw_gpu(
                    bufs.photo_u8_hwc.ptr<std::uint8_t>(), w, h, c,
                    bufs.photo_lin_chw.ptr<float>(), stream);
            }

            // Single-pass 3DGUT RGB_D + shutter-time median_depth render (pure diffuse SH0, enable_sb=false).
            core::Tensor splat_srgb_chw;
            if (const auto rd = render_rgbd_and_median_depth(
                    cam, model, w, h, bg_color, stream, splat_srgb_chw, bufs.median_depth_hw);
                !rd) {
                return std::unexpected(rd.error());
            }
            const std::uint64_t num_pixels =
                static_cast<std::uint64_t>(w) * static_cast<std::uint64_t>(h);
            cuda::rgb_f32_chw_srgb_to_linear_chw_gpu(
                splat_srgb_chw.ptr<float>(), num_pixels,
                bufs.splat_lin_chw.ptr<float>(), stream);

            // Upload prefetched 8-bit mask asynchronously or fall back to canonical GPU mask loader.
            if (const auto mr = upload_or_load_camera_mask_gpu(
                    cam, &prefetched, w, h, mask_mode, stream, bufs.mask_u8_raw, bufs.mask_hw);
                !mr) {
                return std::unexpected(mr.error());
            }
            const std::uint8_t* mask_ptr = bufs.mask_hw.is_valid() ? bufs.mask_hw.ptr<std::uint8_t>() : nullptr;

            // Fused depth-aware bilateral low-pass on both photo and diffuse SH0 render.
            cuda::BilateralLowPassParams lp_params;
            const bool use_low_ds = (bufs.low_scale > 1);
            cuda::bilateral_low_pass_dual_downsampled_gpu(
                bufs.photo_lin_chw.ptr<float>(),
                bufs.splat_lin_chw.ptr<float>(),
                bufs.median_depth_hw.ptr<float>(),
                mask_ptr,
                w, h, bufs.low_scale, lp_params,
                use_low_ds ? bufs.photo_low_chw.ptr<float>() : nullptr,
                use_low_ds ? bufs.splat_low_chw.ptr<float>() : nullptr,
                use_low_ds ? bufs.low_depth_hw.ptr<float>() : nullptr,
                use_low_ds ? bufs.low_mask_hw.ptr<std::uint8_t>() : nullptr,
                bufs.tmp_photo_chw.ptr<float>(),
                bufs.tmp_splat_chw.ptr<float>(),
                bufs.photo_low_chw.ptr<float>(),
                bufs.splat_low_chw.ptr<float>(),
                stream);

            const MeshCameraView view = make_mesh_camera_view(cam, w, h);
            cuda::mesh_bake_accumulate_gpu(
                d_samples, num_samples, view, view_index,
                bufs.photo_lin_chw.ptr<float>(),
                bufs.photo_low_chw.ptr<float>(),
                bufs.splat_lin_chw.ptr<float>(),
                bufs.splat_low_chw.ptr<float>(),
                bufs.median_depth_hw.ptr<float>(),
                mask_ptr,
                bake_params,
                d_photo_acc, d_photo_w, d_fb_acc, d_fb_w,
                stream,
                bufs.low_w,
                bufs.low_h,
                bufs.low_scale,
                use_low_ds ? bufs.low_depth_hw.ptr<float>() : bufs.median_depth_hw.ptr<float>(),
                use_low_ds ? bufs.low_mask_hw.ptr<std::uint8_t>() : mask_ptr);
            return {};
        }

        [[nodiscard]] std::expected<std::vector<FaceViewSelection>, std::string> score_mesh_set_views(
            const std::vector<const TriangleMesh*>& meshes,
            const MeshInputScene& scene,
            const SplatMeshSettings& settings,
            const MeshProgressCallback& progress,
            const float progress_start,
            const float progress_end,
            const std::stop_token stop,
            const int scoring_max_width,
            std::vector<std::uint8_t>* out_view_mesh_vis = nullptr,
            const cudaStream_t shared_stream = nullptr) {
            if (const auto valid = settings.validate(); !valid) {
                return std::unexpected(valid.error());
            }
            if (stop.stop_requested()) {
                return std::unexpected("Cancelled before face view scoring");
            }

            std::vector<FaceViewSelection> results(meshes.size());
            bool any_faces = false;
            for (std::size_t m = 0; m < meshes.size(); ++m) {
                if (meshes[m] == nullptr) {
                    return std::unexpected(std::format("score_mesh_set_views received null mesh at index {}", m));
                }
                const std::size_t nf = meshes[m]->faces.size();
                results[m].best_view.assign(nf, -1);
                results[m].best_score.assign(nf, 0.0f);
                results[m].visible_view_count.assign(nf, 0u);
                results[m].unseen_face_mask.assign(nf, 1u);
                results[m].unseen_face_count = nf;
                if (nf > 0u) {
                    any_faces = true;
                }
            }
            if (out_view_mesh_vis != nullptr) {
                out_view_mesh_vis->assign(scene.cameras.size() * meshes.size(), 0u);
            }
            if (!any_faces) {
                return results;
            }
            if (!scene.model || scene.model->size() == 0) {
                return std::unexpected("score_mesh_face_views requires a non-empty splat model");
            }
            if (const auto cam_ok = validate_cameras_non_null(scene.cameras, "score_mesh_face_views"); !cam_ok) {
                return std::unexpected(cam_ok.error());
            }

            struct MeshScoreGpuState {
                std::size_t num_faces = 0u;
                CudaRawBuffer d_faces;
                core::Tensor d_best_score;
                core::Tensor d_best_view;
                core::Tensor d_vis_count;
            };

            try {
                ScopedBakeCudaStream scoped_stream(shared_stream);
                const cudaStream_t stream = scoped_stream.stream;
                core::CUDAStreamGuard stream_guard(stream);
                std::vector<MeshScoreGpuState> states;
                states.reserve(meshes.size());
                for (std::size_t m = 0; m < meshes.size(); ++m) {
                    const std::size_t nf = meshes[m]->faces.size();
                    if (nf == 0u) {
                        states.emplace_back();
                        continue;
                    }
                    auto face_data = build_face_data(*meshes[m]);
                    if (!face_data) {
                        return std::unexpected(face_data.error());
                    }
                    MeshScoreGpuState st;
                    st.num_faces = nf;
                    st.d_faces = CudaRawBuffer(face_data->size() * sizeof(cuda::BakeFaceData), stream);
                    if (const cudaError_t err = cudaMemcpyAsync(
                            st.d_faces.ptr, face_data->data(),
                            face_data->size() * sizeof(cuda::BakeFaceData),
                            cudaMemcpyHostToDevice, stream);
                        err != cudaSuccess) {
                        return std::unexpected(std::format(
                            "Face buffer upload failed: {}", cudaGetErrorString(err)));
                    }
                    st.d_best_score = core::Tensor::zeros({nf}, core::Device::CUDA, core::DataType::Float32);
                    st.d_best_view = core::Tensor::empty({nf}, core::Device::CUDA, core::DataType::Int32);
                    st.d_vis_count = core::Tensor::zeros({nf}, core::Device::CUDA, core::DataType::Int32);
                    st.d_best_score.set_stream(stream);
                    st.d_best_view.set_stream(stream);
                    st.d_vis_count.set_stream(stream);
                    if (const cudaError_t err = cudaMemsetAsync(
                            st.d_best_view.ptr<std::int32_t>(), 0xFF, nf * sizeof(std::int32_t), stream);
                        err != cudaSuccess) {
                        return std::unexpected(std::format(
                            "best_view buffer init failed: {}", cudaGetErrorString(err)));
                    }
                    states.push_back(std::move(st));
                }

                core::Tensor bg_color = core::Tensor::zeros({3u}, core::Device::CUDA, core::DataType::Float32);
                core::Tensor d_median_depth;
                core::Tensor d_mask_u8_raw;
                core::Tensor d_mask;
                core::Tensor d_vis_matrix;
                if (out_view_mesh_vis != nullptr && !states.empty()) {
                    d_vis_matrix = core::Tensor::zeros(
                        {scene.cameras.size() * states.size()},
                        core::Device::CUDA,
                        core::DataType::UInt8);
                    d_vis_matrix.set_stream(stream);
                }
                core::SplatData& model = const_cast<core::SplatData&>(*scene.model);
                const int cap_width = resolve_scoring_max_width(settings, scoring_max_width);
                const cuda::FaceScoreParams score_params;

                // Prefetch disk masks off-thread and keep at most 2 views in flight on the GPU.
                std::vector<std::size_t> all_views(scene.cameras.size());
                for (std::size_t vi = 0; vi < scene.cameras.size(); ++vi) {
                    all_views[vi] = vi;
                }
                std::array<PrefetchedBakeView, 2> slot_views;
                std::array<ScopedCudaEvent, 2> slot_events;
                {
                    StreamSyncGuard sync_guard{stream};
                    AsyncViewPrefetcher prefetcher(
                        scene.cameras, std::move(all_views), cap_width,
                        scene.mask_mode, /*load_photo=*/false, /*prefer_nvjpeg=*/false, stop);

                    std::size_t step = 0u;
                    while (true) {
                        const std::size_t slot = step & 1u;
                        slot_events[slot].wait();
                        if (!prefetcher.pop(slot_views[slot])) {
                            break;
                        }
                        if (stop.stop_requested()) {
                            return std::unexpected("Cancelled during face view scoring");
                        }
                        const std::size_t vi = slot_views[slot].view_index;
                        core::Camera& cam = *scene.cameras[vi];
                        const auto [nw, nh] = resolve_camera_native_dims(cam);
                        const auto [w, h] = core::resized_image_dimensions(nw, nh, 1, cap_width);
                        if (w > 0 && h > 0) {
                            if (const auto rd = render_depth_and_median_depth(
                                    cam, model, w, h, bg_color, stream, d_median_depth);
                                !rd) {
                                return std::unexpected(rd.error());
                            }
                            if (const auto mr = upload_or_load_camera_mask_gpu(
                                    cam, &slot_views[slot], w, h, scene.mask_mode,
                                    stream, d_mask_u8_raw, d_mask);
                                !mr) {
                                return std::unexpected(mr.error());
                            }
                            const std::uint8_t* mask_ptr =
                                d_mask.is_valid() ? d_mask.ptr<std::uint8_t>() : nullptr;
                            const MeshCameraView view = make_mesh_camera_view(cam, w, h);

                            std::uint8_t* vis_row =
                                d_vis_matrix.is_valid()
                                    ? (d_vis_matrix.ptr<std::uint8_t>() + vi * states.size())
                                    : nullptr;
                            for (std::size_t m = 0; m < states.size(); ++m) {
                                auto& st = states[m];
                                if (st.num_faces == 0u) {
                                    continue;
                                }
                                cuda::score_mesh_faces_view_gpu(
                                    st.d_faces.as<cuda::BakeFaceData>(),
                                    static_cast<std::uint64_t>(st.num_faces),
                                    view,
                                    static_cast<std::int32_t>(vi),
                                    d_median_depth.ptr<float>(),
                                    mask_ptr,
                                    score_params,
                                    st.d_best_score.ptr<float>(),
                                    st.d_best_view.ptr<std::int32_t>(),
                                    reinterpret_cast<std::uint32_t*>(st.d_vis_count.ptr<std::int32_t>()),
                                    stream,
                                    vis_row != nullptr ? (vis_row + m) : nullptr);
                            }
                            slot_events[slot].record(stream);
                        }
                        ++step;
                        if (progress) {
                            const float frac = static_cast<float>(step) /
                                               static_cast<float>(scene.cameras.size());
                            progress({MeshStage::Baking,
                                      progress_start + (progress_end - progress_start) * frac,
                                      std::format("Scoring view {}/{}", step, scene.cameras.size())});
                        }
                    }
                    if (stop.stop_requested()) {
                        return std::unexpected("Cancelled during face view scoring");
                    }
                }
                if (const cudaError_t err = cudaStreamSynchronize(stream); err != cudaSuccess) {
                    return std::unexpected(std::format(
                        "Face scoring final sync failed: {}", cudaGetErrorString(err)));
                }

                if (out_view_mesh_vis != nullptr && d_vis_matrix.is_valid()) {
                    const core::Tensor vis_cpu = d_vis_matrix.cpu().contiguous();
                    const auto* ptr = vis_cpu.ptr<std::uint8_t>();
                    out_view_mesh_vis->assign(ptr, ptr + vis_cpu.numel());
                }

                for (std::size_t m = 0; m < states.size(); ++m) {
                    auto& st = states[m];
                    if (st.num_faces == 0u) {
                        continue;
                    }
                    auto& res = results[m];
                    res.best_score = st.d_best_score.cpu().contiguous().to_vector();
                    const core::Tensor bv_cpu = st.d_best_view.cpu().contiguous();
                    const core::Tensor vc_cpu = st.d_vis_count.cpu().contiguous();
                    const auto* bv_ptr = bv_cpu.ptr<std::int32_t>();
                    const auto* vc_ptr = reinterpret_cast<const std::uint32_t*>(vc_cpu.ptr<std::int32_t>());
                    res.unseen_face_count = 0u;
                    for (std::size_t f = 0; f < st.num_faces; ++f) {
                        res.best_view[f] = bv_ptr[f];
                        res.visible_view_count[f] = vc_ptr[f];
                        const bool unseen = (vc_ptr[f] == 0u || bv_ptr[f] < 0);
                        res.unseen_face_mask[f] = unseen ? 1u : 0u;
                        if (unseen) {
                            ++res.unseen_face_count;
                        }
                    }
                }
                return results;
            } catch (const std::exception& e) {
                return std::unexpected(std::format("Face view scoring failed: {}", e.what()));
            }
        }

        [[nodiscard]] cuda::BakeAccumulateParams make_bake_params(const SplatMeshSettings& settings) noexcept {
            cuda::BakeAccumulateParams bp;
            bp.low_freq_epsilon = settings.low_freq_epsilon;
            bp.detail_ratio_min = settings.detail_ratio_min;
            bp.detail_ratio_max = settings.detail_ratio_max;
            return bp;
        }

        [[nodiscard]] std::uint32_t expand_bits_10(std::uint32_t v) noexcept {
            v &= 0x3FFu;
            v = (v | (v << 16u)) & 0x030000FFu;
            v = (v | (v << 8u)) & 0x0300F00Fu;
            v = (v | (v << 4u)) & 0x030C30C3u;
            v = (v | (v << 2u)) & 0x09249249u;
            return v;
        }

        [[nodiscard]] std::uint32_t morton_3d_10bit(
            const std::uint32_t x,
            const std::uint32_t y,
            const std::uint32_t z) noexcept {
            return (expand_bits_10(x) << 2u) | (expand_bits_10(y) << 1u) | expand_bits_10(z);
        }

        // Orders UV page plans along a 3D Morton curve of each mesh's AABB center so spatially
        // adjacent HLOD tiles stay in the same streaming batch (minimizing cross-batch view overlap).
        void sort_page_plans_morton(
            std::vector<PagePlan>& plans,
            const std::vector<UnwrapResult*>& unwrapped) {
            const std::size_t num_meshes = unwrapped.size();
            if (plans.size() <= 1u || num_meshes <= 1u) {
                return;
            }
            std::vector<glm::dvec3> centers(num_meshes, glm::dvec3(0.0));
            glm::dvec3 bmin(std::numeric_limits<double>::infinity());
            glm::dvec3 bmax(-std::numeric_limits<double>::infinity());
            bool any_valid = false;
            for (std::size_t u = 0; u < num_meshes; ++u) {
                const auto& verts = unwrapped[u]->mesh.vertices;
                if (verts.empty()) {
                    continue;
                }
                glm::dvec3 lo(std::numeric_limits<double>::infinity());
                glm::dvec3 hi(-std::numeric_limits<double>::infinity());
                for (const auto& v : verts) {
                    const glm::dvec3 p(v);
                    lo = glm::min(lo, p);
                    hi = glm::max(hi, p);
                }
                centers[u] = 0.5 * (lo + hi);
                bmin = glm::min(bmin, centers[u]);
                bmax = glm::max(bmax, centers[u]);
                any_valid = true;
            }
            if (!any_valid) {
                return;
            }
            const glm::dvec3 span = glm::max(bmax - bmin, glm::dvec3(1e-6));
            std::vector<std::uint32_t> codes(num_meshes, 0u);
            for (std::size_t u = 0; u < num_meshes; ++u) {
                const glm::dvec3 norm = glm::clamp((centers[u] - bmin) / span, glm::dvec3(0.0), glm::dvec3(1.0));
                const auto ix = static_cast<std::uint32_t>(std::lround(norm.x * 1023.0));
                const auto iy = static_cast<std::uint32_t>(std::lround(norm.y * 1023.0));
                const auto iz = static_cast<std::uint32_t>(std::lround(norm.z * 1023.0));
                codes[u] = morton_3d_10bit(ix, iy, iz);
            }
            std::stable_sort(plans.begin(), plans.end(), [&](const PagePlan& a, const PagePlan& b) {
                const std::uint32_t ca = codes[a.unwrap_index];
                const std::uint32_t cb = codes[b.unwrap_index];
                if (ca != cb) {
                    return ca < cb;
                }
                if (a.unwrap_index != b.unwrap_index) {
                    return a.unwrap_index < b.unwrap_index;
                }
                return a.local_page_index < b.local_page_index;
            });
        }

        struct BakeKeyframeSelection {
            std::vector<std::uint8_t> selected;
            std::size_t visible_cameras = 0u;
            std::size_t kept_cameras = 0u;
        };

        [[nodiscard]] glm::vec3 extract_cam_center_host(const std::array<float, 16>& m) noexcept {
            const float tx = m[3];
            const float ty = m[7];
            const float tz = m[11];
            return glm::vec3(
                -(m[0] * tx + m[4] * ty + m[8] * tz),
                -(m[1] * tx + m[5] * ty + m[9] * tz),
                -(m[2] * tx + m[6] * ty + m[10] * tz));
        }

        [[nodiscard]] glm::vec3 extract_cam_forward_host(const std::array<float, 16>& m) noexcept {
            const glm::vec3 f(m[8], m[9], m[10]);
            const float len = glm::length(f);
            return (len > 1e-6f && std::isfinite(len)) ? (f / len) : glm::vec3(0.0f, 0.0f, 1.0f);
        }

        // Scale-invariant coverage-aware keyframe selector: removes highly redundant consecutive
        // capture frames while preserving viewing directions (including dual-fisheye L/R pairs),
        // close-up near-field density, unique mesh owners, and remapping pruned faces' chosen_view
        // onto the suppressing kept neighbor.
        [[nodiscard]] BakeKeyframeSelection select_bake_keyframes(
            const std::vector<std::shared_ptr<core::Camera>>& cameras,
            const std::vector<UnwrapResult*>& unwrapped,
            std::vector<std::vector<std::int32_t>>& mesh_best_views,
            std::vector<std::uint8_t>& view_mesh_vis,
            const SplatMeshSettings& settings) {
            const std::size_t num_cameras = cameras.size();
            const std::size_t num_meshes = unwrapped.size();
            BakeKeyframeSelection out;
            out.selected.assign(num_cameras, 0u);

            std::vector<std::size_t> visible_list;
            visible_list.reserve(num_cameras);
            for (std::size_t vi = 0; vi < num_cameras; ++vi) {
                const std::size_t row = vi * num_meshes;
                bool any_vis = false;
                for (std::size_t u = 0; u < num_meshes; ++u) {
                    if (view_mesh_vis[row + u] != 0u) {
                        any_vis = true;
                        break;
                    }
                }
                if (any_vis) {
                    visible_list.push_back(vi);
                }
            }
            out.visible_cameras = visible_list.size();

            const float parallax_ratio =
                (settings.preset == MeshQualityPreset::Fast)
                    ? 0.35f
                    : ((settings.preset == MeshQualityPreset::Balanced) ? 0.25f : 0.0f);
            const float cos_angle_thresh =
                (settings.preset == MeshQualityPreset::Fast) ? 0.86603f : 0.90631f; // 30 deg / 25 deg

            if (!(parallax_ratio > 0.0f) || visible_list.size() < 16u) {
                for (const std::size_t vi : visible_list) {
                    out.selected[vi] = 1u;
                }
                out.kept_cameras = visible_list.size();
                return out;
            }

            std::vector<glm::vec3> cam_pos(num_cameras, glm::vec3(0.0f));
            std::vector<glm::vec3> cam_fwd(num_cameras, glm::vec3(0.0f, 0.0f, 1.0f));
            for (const std::size_t vi : visible_list) {
                const MeshCameraView mv = make_mesh_camera_view(*cameras[vi], 64, 64);
                glm::vec3 c = extract_cam_center_host(mv.viewmat0);
                glm::vec3 f = extract_cam_forward_host(mv.viewmat0);
                if (mv.has_rolling_shutter) {
                    c = 0.5f * (c + extract_cam_center_host(mv.viewmat1));
                    const glm::vec3 fsum = f + extract_cam_forward_host(mv.viewmat1);
                    const float fl = glm::length(fsum);
                    if (fl > 1e-6f && std::isfinite(fl)) {
                        f = fsum / fl;
                    }
                }
                cam_pos[vi] = c;
                cam_fwd[vi] = f;
            }

            std::vector<std::size_t> best_face_count(num_cameras, 0u);
            std::vector<std::vector<float>> owned_dists(num_cameras);
            std::vector<std::vector<std::pair<std::size_t, std::size_t>>> owned_mesh_counts(num_cameras);
            for (std::size_t u = 0; u < num_meshes; ++u) {
                const TriangleMesh& m = unwrapped[u]->mesh;
                const auto& bvs = mesh_best_views[u];
                std::vector<std::size_t> local_counts(num_cameras, 0u);
                const std::size_t nf = std::min(m.faces.size(), bvs.size());
                for (std::size_t fi = 0; fi < nf; ++fi) {
                    const std::int32_t bv = bvs[fi];
                    if (bv < 0 || static_cast<std::size_t>(bv) >= num_cameras) {
                        continue;
                    }
                    const auto bvu = static_cast<std::size_t>(bv);
                    ++best_face_count[bvu];
                    ++local_counts[bvu];
                    // Cap distance samples per camera to bound memory while preserving median accuracy.
                    if (owned_dists[bvu].size() < 4096u) {
                        const glm::uvec3 tri = m.faces[fi];
                        const glm::vec3 cen =
                            (m.vertices[tri.x] + m.vertices[tri.y] + m.vertices[tri.z]) * (1.0f / 3.0f);
                        const float d = glm::length(cen - cam_pos[bvu]);
                        if (d > 1e-3f && std::isfinite(d)) {
                            owned_dists[bvu].push_back(d);
                        }
                    }
                }
                for (std::size_t vi = 0; vi < num_cameras; ++vi) {
                    if (local_counts[vi] > 0u) {
                        owned_mesh_counts[vi].emplace_back(u, local_counts[vi]);
                    }
                }
            }

            std::vector<float> ref_dist(num_cameras, 0.0f);
            std::vector<float> valid_dists;
            valid_dists.reserve(visible_list.size());
            for (const std::size_t vi : visible_list) {
                auto& ds = owned_dists[vi];
                if (!ds.empty()) {
                    const std::size_t mid = ds.size() / 2u;
                    std::nth_element(ds.begin(), ds.begin() + static_cast<std::ptrdiff_t>(mid), ds.end());
                    const float d = std::clamp(ds[mid], 0.5f, 100.0f);
                    ref_dist[vi] = d;
                    valid_dists.push_back(d);
                }
            }
            float fallback_dist = 5.0f;
            if (!valid_dists.empty()) {
                const std::size_t mid = valid_dists.size() / 2u;
                std::nth_element(
                    valid_dists.begin(),
                    valid_dists.begin() + static_cast<std::ptrdiff_t>(mid),
                    valid_dists.end());
                fallback_dist = valid_dists[mid];
            }
            for (const std::size_t vi : visible_list) {
                if (!(ref_dist[vi] > 0.0f)) {
                    ref_dist[vi] = fallback_dist;
                }
            }

            std::sort(visible_list.begin(), visible_list.end(), [&](const std::size_t a, const std::size_t b) {
                if (best_face_count[a] != best_face_count[b]) {
                    return best_face_count[a] > best_face_count[b];
                }
                return a < b;
            });

            std::vector<std::size_t> kept;
            kept.reserve(visible_list.size());
            std::vector<std::int32_t> remap(num_cameras, -1);
            std::vector<std::uint8_t> mesh_covered(num_meshes, 0u);

            for (const std::size_t vi : visible_list) {
                bool needed_for_uncovered_mesh = false;
                const std::size_t row_v = vi * num_meshes;
                for (std::size_t u = 0; u < num_meshes; ++u) {
                    if (view_mesh_vis[row_v + u] != 0u && mesh_covered[u] == 0u) {
                        needed_for_uncovered_mesh = true;
                        break;
                    }
                }

                std::int32_t suppressor = -1;
                if (!needed_for_uncovered_mesh) {
                    float best_sup_dist2 = std::numeric_limits<float>::infinity();
                    for (const std::size_t ku : kept) {
                        if (glm::dot(cam_fwd[vi], cam_fwd[ku]) < cos_angle_thresh) {
                            continue;
                        }
                        const float d_lo = std::min(ref_dist[vi], ref_dist[ku]);
                        const float d_hi = std::max(ref_dist[vi], ref_dist[ku]);
                        if (d_hi > 1.75f * d_lo) {
                            continue;
                        }
                        const float max_sep = parallax_ratio * d_lo;
                        const glm::vec3 diff = cam_pos[vi] - cam_pos[ku];
                        const float dist2 = glm::dot(diff, diff);
                        if (dist2 > max_sep * max_sep) {
                            continue;
                        }
                        // Suppressor must visibly cover >= 90% of `vi`'s owned best faces AND every
                        // major HLOD node where `vi` owns >= 200 best faces (ignores 1-face fringe).
                        bool covers_owned = true;
                        std::size_t covered_faces = 0u;
                        const std::size_t row_k = ku * num_meshes;
                        for (const auto& [om, cnt] : owned_mesh_counts[vi]) {
                            if (view_mesh_vis[row_k + om] != 0u) {
                                covered_faces += cnt;
                            } else if (cnt >= 200u) {
                                covers_owned = false;
                                break;
                            }
                        }
                        if (covers_owned && best_face_count[vi] > 0u &&
                            covered_faces * 10u < best_face_count[vi] * 9u) {
                            covers_owned = false;
                        }
                        if (covers_owned && dist2 < best_sup_dist2) {
                            best_sup_dist2 = dist2;
                            suppressor = static_cast<std::int32_t>(ku);
                        }
                    }
                }

                if (suppressor >= 0) {
                    remap[vi] = suppressor;
                } else {
                    kept.push_back(vi);
                    out.selected[vi] = 1u;
                    remap[vi] = static_cast<std::int32_t>(vi);
                    for (std::size_t u = 0; u < num_meshes; ++u) {
                        if (view_mesh_vis[row_v + u] != 0u) {
                            mesh_covered[u] = 1u;
                        }
                    }
                }
            }

            // Remap pruned faces' chosen_view to their suppressing kept keyframe.
            for (std::size_t u = 0; u < num_meshes; ++u) {
                for (std::int32_t& bv : mesh_best_views[u]) {
                    if (bv >= 0 && static_cast<std::size_t>(bv) < num_cameras) {
                        const std::int32_t mapped = remap[static_cast<std::size_t>(bv)];
                        if (mapped >= 0) {
                            bv = mapped;
                            view_mesh_vis[static_cast<std::size_t>(mapped) * num_meshes + u] = 1u;
                        }
                    }
                }
            }

            out.kept_cameras = kept.size();
            return out;
        }

    } // namespace

    void sharpen_page_2d(
        const std::span<std::uint8_t> rgb,
        const int side,
        const float amount) {
        if (side <= 0 || amount <= 0.0f || !std::isfinite(amount)) {
            return;
        }
        const std::size_t expected =
            static_cast<std::size_t>(side) * static_cast<std::size_t>(side) * 3u;
        if (rgb.size() != expected) {
            throw std::invalid_argument("sharpen_page_2d: rgb span size does not match side * side * 3");
        }

        // Strictly symmetric 5-tap separable Gaussian kernel: [1, 4, 6, 4, 1] / 16.
        // Uses a 5-row rolling horizontal-blur ring buffer (~120 KB in L2 cache instead of
        // allocating a 50 MB full-page float buffer per TBB worker) with bit-identical math.
        constexpr std::array<float, 5> kWeights = {0.0625f, 0.25f, 0.375f, 0.25f, 0.0625f};
        const std::size_t row_floats = static_cast<std::size_t>(side) * 3u;
        std::vector<float> hring(5u * row_floats, 0.0f);

        auto blur_row_into_slot = [&](const int src_y) {
            const std::size_t slot = static_cast<std::size_t>(src_y % 5);
            float* dst = hring.data() + slot * row_floats;
            const std::size_t row_off = static_cast<std::size_t>(src_y) * static_cast<std::size_t>(side);
            for (int x = 0; x < side; ++x) {
                float sr = 0.0f;
                float sg = 0.0f;
                float sb = 0.0f;
                for (int k = -2; k <= 2; ++k) {
                    const int sx = std::clamp(x + k, 0, side - 1);
                    const std::size_t sidx = (row_off + static_cast<std::size_t>(sx)) * 3u;
                    const float w = kWeights[static_cast<std::size_t>(k + 2)];
                    sr += w * static_cast<float>(rgb[sidx + 0u]);
                    sg += w * static_cast<float>(rgb[sidx + 1u]);
                    sb += w * static_cast<float>(rgb[sidx + 2u]);
                }
                const std::size_t x3 = static_cast<std::size_t>(x) * 3u;
                dst[x3 + 0u] = sr;
                dst[x3 + 1u] = sg;
                dst[x3 + 2u] = sb;
            }
        };

        const int init_rows = std::min(side, 3);
        for (int sy = 0; sy < init_rows; ++sy) {
            blur_row_into_slot(sy);
        }

        for (int y = 0; y < side; ++y) {
            if (y >= 1 && (y + 2) < side) {
                blur_row_into_slot(y + 2);
            }
            const float* r0 = hring.data() + static_cast<std::size_t>(std::clamp(y - 2, 0, side - 1) % 5) * row_floats;
            const float* r1 = hring.data() + static_cast<std::size_t>(std::clamp(y - 1, 0, side - 1) % 5) * row_floats;
            const float* r2 = hring.data() + static_cast<std::size_t>(y % 5) * row_floats;
            const float* r3 = hring.data() + static_cast<std::size_t>(std::clamp(y + 1, 0, side - 1) % 5) * row_floats;
            const float* r4 = hring.data() + static_cast<std::size_t>(std::clamp(y + 2, 0, side - 1) % 5) * row_floats;
            const std::size_t row_off = static_cast<std::size_t>(y) * static_cast<std::size_t>(side);
            for (int x = 0; x < side; ++x) {
                const std::size_t x3 = static_cast<std::size_t>(x) * 3u;
                const float br = kWeights[0] * r0[x3 + 0u] + kWeights[1] * r1[x3 + 0u] +
                                 kWeights[2] * r2[x3 + 0u] + kWeights[3] * r3[x3 + 0u] +
                                 kWeights[4] * r4[x3 + 0u];
                const float bg = kWeights[0] * r0[x3 + 1u] + kWeights[1] * r1[x3 + 1u] +
                                 kWeights[2] * r2[x3 + 1u] + kWeights[3] * r3[x3 + 1u] +
                                 kWeights[4] * r4[x3 + 1u];
                const float bb = kWeights[0] * r0[x3 + 2u] + kWeights[1] * r1[x3 + 2u] +
                                 kWeights[2] * r2[x3 + 2u] + kWeights[3] * r3[x3 + 2u] +
                                 kWeights[4] * r4[x3 + 2u];
                const std::size_t didx = (row_off + static_cast<std::size_t>(x)) * 3u;
                const float orig_r = static_cast<float>(rgb[didx + 0u]);
                const float orig_g = static_cast<float>(rgb[didx + 1u]);
                const float orig_b = static_cast<float>(rgb[didx + 2u]);
                rgb[didx + 0u] = static_cast<std::uint8_t>(std::clamp(orig_r + amount * (orig_r - br), 0.0f, 255.0f) + 0.5f);
                rgb[didx + 1u] = static_cast<std::uint8_t>(std::clamp(orig_g + amount * (orig_g - bg), 0.0f, 255.0f) + 0.5f);
                rgb[didx + 2u] = static_cast<std::uint8_t>(std::clamp(orig_b + amount * (orig_b - bb), 0.0f, 255.0f) + 0.5f);
            }
        }
    }

    std::size_t inpaint_covered_chart_pixels(
        const std::span<std::uint8_t> rgb,
        const std::span<std::uint8_t> valid_mask,
        const std::span<const std::uint8_t> covered_mask,
        const int side,
        const int max_rings) {
        if (side <= 0) {
            return 0u;
        }
        const std::size_t pixel_count =
            static_cast<std::size_t>(side) * static_cast<std::size_t>(side);
        if (rgb.size() != pixel_count * 3u ||
            valid_mask.size() != pixel_count ||
            covered_mask.size() != pixel_count) {
            throw std::invalid_argument("inpaint_covered_chart_pixels: buffer sizes do not match side");
        }

        constexpr int kOffsets[8][2] = {
            {-1, 0}, {1, 0}, {0, -1}, {0, 1},
            {-1, -1}, {1, -1}, {-1, 1}, {1, 1},
        };
        const std::size_t side_u = static_cast<std::size_t>(side);

        // Frontier BFS: touches each fillable pixel once (O(N) instead of O(max_rings * N))
        // with bit-identical ring expansion order.
        std::vector<std::uint8_t> queued(pixel_count, 0u);
        std::vector<std::uint32_t> frontier;
        std::vector<std::uint32_t> uncolored_covered;
        for (int y = 0; y < side; ++y) {
            const std::size_t row = static_cast<std::size_t>(y) * side_u;
            for (int x = 0; x < side; ++x) {
                const std::size_t pidx = row + static_cast<std::size_t>(x);
                if (covered_mask[pidx] == 0u || valid_mask[pidx] != 0u) {
                    continue;
                }
                uncolored_covered.push_back(static_cast<std::uint32_t>(pidx));
                for (const auto& off : kOffsets) {
                    const int nx = x + off[0];
                    const int ny = y + off[1];
                    if (nx < 0 || nx >= side || ny < 0 || ny >= side) {
                        continue;
                    }
                    const std::size_t nidx =
                        static_cast<std::size_t>(ny) * side_u + static_cast<std::size_t>(nx);
                    if (valid_mask[nidx] != 0u) {
                        queued[pidx] = 1u;
                        frontier.push_back(static_cast<std::uint32_t>(pidx));
                        break;
                    }
                }
            }
        }
        if (uncolored_covered.empty()) {
            return 0u;
        }

        struct RingFill {
            std::uint32_t pidx;
            std::uint8_t r;
            std::uint8_t g;
            std::uint8_t b;
        };

        std::size_t filled_total = 0u;
        std::vector<RingFill> ring_fills;
        std::vector<std::uint32_t> next_frontier;
        ring_fills.reserve(frontier.size());
        next_frontier.reserve(frontier.size());

        for (int ring = 0; ring < max_rings && !frontier.empty(); ++ring) {
            ring_fills.clear();
            for (const std::uint32_t pidx_u32 : frontier) {
                const std::size_t pidx = static_cast<std::size_t>(pidx_u32);
                const int x = static_cast<int>(pidx % side_u);
                const int y = static_cast<int>(pidx / side_u);
                int sr = 0;
                int sg = 0;
                int sb = 0;
                int count = 0;
                for (const auto& off : kOffsets) {
                    const int nx = x + off[0];
                    const int ny = y + off[1];
                    if (nx < 0 || nx >= side || ny < 0 || ny >= side) {
                        continue;
                    }
                    const std::size_t nidx =
                        static_cast<std::size_t>(ny) * side_u + static_cast<std::size_t>(nx);
                    if (valid_mask[nidx] != 0u) {
                        sr += rgb[nidx * 3u + 0u];
                        sg += rgb[nidx * 3u + 1u];
                        sb += rgb[nidx * 3u + 2u];
                        ++count;
                    }
                }
                if (count > 0) {
                    ring_fills.push_back({
                        pidx_u32,
                        static_cast<std::uint8_t>((sr + count / 2) / count),
                        static_cast<std::uint8_t>((sg + count / 2) / count),
                        static_cast<std::uint8_t>((sb + count / 2) / count),
                    });
                }
            }
            if (ring_fills.empty()) {
                break;
            }
            // Commit newly filled ring entries atomically without double-buffer oscillation.
            for (const RingFill& f : ring_fills) {
                const std::size_t pidx = static_cast<std::size_t>(f.pidx);
                rgb[pidx * 3u + 0u] = f.r;
                rgb[pidx * 3u + 1u] = f.g;
                rgb[pidx * 3u + 2u] = f.b;
                valid_mask[pidx] = 1u;
            }
            filled_total += ring_fills.size();

            if (ring + 1 >= max_rings) {
                break;
            }
            next_frontier.clear();
            for (const RingFill& f : ring_fills) {
                const std::size_t pidx = static_cast<std::size_t>(f.pidx);
                const int x = static_cast<int>(pidx % side_u);
                const int y = static_cast<int>(pidx / side_u);
                for (const auto& off : kOffsets) {
                    const int nx = x + off[0];
                    const int ny = y + off[1];
                    if (nx < 0 || nx >= side || ny < 0 || ny >= side) {
                        continue;
                    }
                    const std::size_t nidx =
                        static_cast<std::size_t>(ny) * side_u + static_cast<std::size_t>(nx);
                    if (covered_mask[nidx] != 0u && valid_mask[nidx] == 0u && queued[nidx] == 0u) {
                        queued[nidx] = 1u;
                        next_frontier.push_back(static_cast<std::uint32_t>(nidx));
                    }
                }
            }
            frontier.swap(next_frontier);
        }

        // Neutral gray fallback only for disconnected chart islands with zero valid views.
        for (const std::uint32_t pidx_u32 : uncolored_covered) {
            const std::size_t pidx = static_cast<std::size_t>(pidx_u32);
            if (valid_mask[pidx] != 0u) {
                continue;
            }
            rgb[pidx * 3u + 0u] = 128u;
            rgb[pidx * 3u + 1u] = 128u;
            rgb[pidx * 3u + 2u] = 128u;
            valid_mask[pidx] = 1u;
            ++filled_total;
        }
        return filled_total;
    }

    std::size_t fill_uncolored_vertex_colors(
        const TriangleMesh& mesh,
        const std::span<glm::u8vec3> colors,
        const std::span<std::uint8_t> has_color,
        const int max_iters) {
        const std::size_t vcount = mesh.vertices.size();
        if (colors.size() != vcount || has_color.size() != vcount) {
            throw std::invalid_argument("fill_uncolored_vertex_colors: span sizes do not match mesh vertex count");
        }
        if (vcount == 0u || max_iters <= 0) {
            return 0u;
        }

        struct VertexFill {
            std::size_t v;
            glm::u8vec3 color;
        };
        std::size_t filled_total = 0u;
        std::vector<VertexFill> fills;
        std::vector<std::array<int, 3>> sums(vcount, {0, 0, 0});
        std::vector<int> counts(vcount, 0);

        for (int iter = 0; iter < max_iters; ++iter) {
            std::fill(sums.begin(), sums.end(), std::array<int, 3>{0, 0, 0});
            std::fill(counts.begin(), counts.end(), 0);
            fills.clear();

            for (const glm::uvec3 tri : mesh.faces) {
                if (tri.x >= vcount || tri.y >= vcount || tri.z >= vcount) {
                    continue;
                }
                for (int a = 0; a < 3; ++a) {
                    const std::uint32_t va = tri[a];
                    if (has_color[va] != 0u) {
                        continue;
                    }
                    for (int b = 0; b < 3; ++b) {
                        if (a == b) {
                            continue;
                        }
                        const std::uint32_t vb = tri[b];
                        if (has_color[vb] != 0u) {
                            sums[va][0] += colors[vb].r;
                            sums[va][1] += colors[vb].g;
                            sums[va][2] += colors[vb].b;
                            ++counts[va];
                        }
                    }
                }
            }
            for (std::size_t v = 0; v < vcount; ++v) {
                if (has_color[v] == 0u && counts[v] > 0) {
                    const int c = counts[v];
                    fills.push_back({
                        v,
                        {
                            static_cast<std::uint8_t>((sums[v][0] + c / 2) / c),
                            static_cast<std::uint8_t>((sums[v][1] + c / 2) / c),
                            static_cast<std::uint8_t>((sums[v][2] + c / 2) / c),
                        },
                    });
                }
            }
            if (fills.empty()) {
                break;
            }
            // Commit newly filled vertices atomically without double-buffer oscillation.
            for (const VertexFill& f : fills) {
                colors[f.v] = f.color;
                has_color[f.v] = 1u;
            }
            filled_total += fills.size();
        }
        return filled_total;
    }

    void dilate_page_charts(
        const std::span<std::uint8_t> rgb,
        const std::span<std::uint8_t> valid_mask,
        const int side,
        const int rings) {
        if (side <= 0 || rings <= 0) {
            return;
        }
        const std::size_t pixel_count =
            static_cast<std::size_t>(side) * static_cast<std::size_t>(side);
        if (rgb.size() != pixel_count * 3u || valid_mask.size() != pixel_count) {
            throw std::invalid_argument("dilate_page_charts: buffer sizes do not match side");
        }

        constexpr int kOffsets[8][2] = {
            {-1, 0}, {1, 0}, {0, -1}, {0, 1},
            {-1, -1}, {1, -1}, {-1, 1}, {1, 1},
        };

        // Frontier BFS dilation: produces bit-for-bit identical 8-neighbor isotropic ring
        // expansion without full-image buffer copies or interior rescans.
        std::vector<std::uint8_t> queued(pixel_count, 0u);
        std::vector<std::uint32_t> frontier;
        const std::size_t side_u = static_cast<std::size_t>(side);

        for (int y = 0; y < side; ++y) {
            const std::size_t row = static_cast<std::size_t>(y) * side_u;
            for (int x = 0; x < side; ++x) {
                const std::size_t pidx = row + static_cast<std::size_t>(x);
                if (valid_mask[pidx] != 0u) {
                    continue;
                }
                for (const auto& off : kOffsets) {
                    const int nx = x + off[0];
                    const int ny = y + off[1];
                    if (nx < 0 || nx >= side || ny < 0 || ny >= side) {
                        continue;
                    }
                    const std::size_t nidx =
                        static_cast<std::size_t>(ny) * side_u + static_cast<std::size_t>(nx);
                    if (valid_mask[nidx] != 0u) {
                        queued[pidx] = 1u;
                        frontier.push_back(static_cast<std::uint32_t>(pidx));
                        break;
                    }
                }
            }
        }

        struct RingFill {
            std::uint32_t pidx;
            std::uint8_t r;
            std::uint8_t g;
            std::uint8_t b;
        };
        std::vector<RingFill> fills;
        std::vector<std::uint32_t> next_frontier;
        fills.reserve(frontier.size());
        next_frontier.reserve(frontier.size());

        for (int ring = 0; ring < rings && !frontier.empty(); ++ring) {
            fills.clear();
            for (const std::uint32_t pidx_u32 : frontier) {
                const std::size_t pidx = static_cast<std::size_t>(pidx_u32);
                const int x = static_cast<int>(pidx % side_u);
                const int y = static_cast<int>(pidx / side_u);
                int sr = 0;
                int sg = 0;
                int sb = 0;
                int count = 0;
                for (const auto& off : kOffsets) {
                    const int nx = x + off[0];
                    const int ny = y + off[1];
                    if (nx < 0 || nx >= side || ny < 0 || ny >= side) {
                        continue;
                    }
                    const std::size_t nidx =
                        static_cast<std::size_t>(ny) * side_u + static_cast<std::size_t>(nx);
                    if (valid_mask[nidx] != 0u) {
                        sr += rgb[nidx * 3u + 0u];
                        sg += rgb[nidx * 3u + 1u];
                        sb += rgb[nidx * 3u + 2u];
                        ++count;
                    }
                }
                if (count > 0) {
                    fills.push_back({
                        pidx_u32,
                        static_cast<std::uint8_t>((sr + count / 2) / count),
                        static_cast<std::uint8_t>((sg + count / 2) / count),
                        static_cast<std::uint8_t>((sb + count / 2) / count),
                    });
                }
            }

            if (fills.empty()) {
                break;
            }
            for (const RingFill& f : fills) {
                const std::size_t pidx = static_cast<std::size_t>(f.pidx);
                rgb[pidx * 3u + 0u] = f.r;
                rgb[pidx * 3u + 1u] = f.g;
                rgb[pidx * 3u + 2u] = f.b;
                valid_mask[pidx] = 1u;
            }

            if (ring + 1 >= rings) {
                break;
            }
            next_frontier.clear();
            for (const RingFill& f : fills) {
                const std::size_t pidx = static_cast<std::size_t>(f.pidx);
                const int x = static_cast<int>(pidx % side_u);
                const int y = static_cast<int>(pidx / side_u);
                for (const auto& off : kOffsets) {
                    const int nx = x + off[0];
                    const int ny = y + off[1];
                    if (nx < 0 || nx >= side || ny < 0 || ny >= side) {
                        continue;
                    }
                    const std::size_t nidx =
                        static_cast<std::size_t>(ny) * side_u + static_cast<std::size_t>(nx);
                    if (valid_mask[nidx] == 0u && queued[nidx] == 0u) {
                        queued[nidx] = 1u;
                        next_frontier.push_back(static_cast<std::uint32_t>(nidx));
                    }
                }
            }
            frontier.swap(next_frontier);
        }
    }

    std::expected<FaceViewSelection, std::string> score_mesh_face_views(
        const TriangleMesh& mesh,
        const MeshInputScene& scene,
        const SplatMeshSettings& settings,
        const MeshProgressCallback& progress,
        const std::stop_token stop,
        const int scoring_max_width) {
        const std::vector<const TriangleMesh*> single = {&mesh};
        auto res = score_mesh_set_views(
            single, scene, settings, progress, 0.0f, 100.0f, stop, scoring_max_width);
        if (!res) {
            return std::unexpected(res.error());
        }
        return std::move((*res)[0]);
    }

    std::expected<void, std::string> bake_vertex_colors(
        TriangleMesh& mesh,
        const MeshInputScene& scene,
        const SplatMeshSettings& settings,
        const MeshProgressCallback& progress,
        const std::stop_token stop,
        const FaceViewSelection* precomputed_selection) {
        if (const auto valid = settings.validate(); !valid) {
            return std::unexpected(valid.error());
        }
        if (stop.stop_requested()) {
            return std::unexpected("Cancelled before vertex color baking");
        }
        const std::size_t vcount = mesh.vertices.size();
        if (vcount == 0u || mesh.faces.empty()) {
            mesh.colors.assign(vcount, glm::u8vec3(128u));
            return {};
        }
        if (!scene.model || scene.model->size() == 0) {
            return std::unexpected("bake_vertex_colors requires a non-empty splat model");
        }
        if (const auto cam_ok = validate_cameras_non_null(scene.cameras, "bake_vertex_colors"); !cam_ok) {
            return std::unexpected(cam_ok.error());
        }
        if (mesh.normals.size() != vcount) {
            compute_vertex_normals(mesh);
        }

        ScopedBakeCudaStream scoped_stream;
        const cudaStream_t stream = scoped_stream.stream;
        core::CUDAStreamGuard stream_guard(stream);

        FaceViewSelection owned_sel;
        const FaceViewSelection* sel_ptr = nullptr;
        if (precomputed_selection != nullptr &&
            precomputed_selection->best_score.size() == mesh.faces.size() &&
            precomputed_selection->best_view.size() == mesh.faces.size()) {
            sel_ptr = precomputed_selection;
        } else {
            const std::vector<const TriangleMesh*> single = {&mesh};
            auto sel = score_mesh_set_views(
                single, scene, settings, progress, 0.0f, 100.0f, stop,
                kDefaultScoringMaxWidth, nullptr, stream);
            if (!sel) {
                return std::unexpected(sel.error());
            }
            owned_sel = std::move((*sel)[0]);
            sel_ptr = &owned_sel;
        }

        std::vector<float> best_vscore(vcount, 0.0f);
        std::vector<std::int32_t> best_vview(vcount, -1);
        for (std::size_t f = 0; f < mesh.faces.size(); ++f) {
            const float sc = sel_ptr->best_score[f];
            const std::int32_t bv = sel_ptr->best_view[f];
            if (bv < 0 || !(sc > 0.0f)) {
                continue;
            }
            const glm::uvec3 tri = mesh.faces[f];
            for (int k = 0; k < 3; ++k) {
                const std::uint32_t vi = tri[k];
                if (vi < vcount && sc > best_vscore[vi]) {
                    best_vscore[vi] = sc;
                    best_vview[vi] = bv;
                }
            }
        }

        std::vector<cuda::BakeTexelSample> host_samples(vcount);
        for (std::size_t i = 0; i < vcount; ++i) {
            const glm::vec3 p = mesh.vertices[i];
            const glm::vec3 n = mesh.normals[i];
            host_samples[i] = {p.x, p.y, p.z, n.x, n.y, n.z, best_vview[i]};
        }

        // Vertex colors only sample at mesh vertex spacing, so cap vertex-color render width
        // to extract_max_width (if narrower than texture_max_width) for much faster PLY export.
        SplatMeshSettings vtx_settings = settings;
        if (settings.extract_max_width > 0) {
            vtx_settings.texture_max_width =
                (settings.texture_max_width > 0)
                    ? std::min(settings.texture_max_width, settings.extract_max_width)
                    : settings.extract_max_width;
        }
        try {
            auto max_texels_res = compute_max_texels_per_batch(scene.cameras, vtx_settings.texture_max_width);
            if (!max_texels_res) {
                return std::unexpected(max_texels_res.error());
            }
            const std::size_t chunk_cap = *max_texels_res;
            const cuda::BakeAccumulateParams bake_params = make_bake_params(vtx_settings);
            core::Tensor bg_color = core::Tensor::zeros({3u}, core::Device::CUDA, core::DataType::Float32);
            core::SplatData& model = const_cast<core::SplatData&>(*scene.model);
            BakeAccumulateBuffers bufs;
            const bool use_nvjpeg = io::NvJpegDecoder::is_available();
            std::unique_ptr<io::NvJpegDecoder> nvjpeg_decoder;
            if (use_nvjpeg) {
                io::NvJpegDecoder::Options dec_opts;
                dec_opts.decoder_pool_size = 1;
                dec_opts.enable_fallback = true;
                nvjpeg_decoder = std::make_unique<io::NvJpegDecoder>(dec_opts);
            }

            std::vector<glm::u8vec3> out_colors(vcount, glm::u8vec3(128u));
            std::vector<std::uint8_t> has_color(vcount, 0u);

            const std::size_t num_chunks = (vcount + chunk_cap - 1u) / chunk_cap;
            for (std::size_t ci = 0; ci < num_chunks; ++ci) {
                const std::size_t begin = ci * chunk_cap;
                const std::size_t count = std::min(chunk_cap, vcount - begin);

                CudaRawBuffer d_samples(count * sizeof(cuda::BakeTexelSample), stream);
                if (const cudaError_t err = cudaMemcpyAsync(
                        d_samples.ptr, host_samples.data() + begin,
                        count * sizeof(cuda::BakeTexelSample),
                        cudaMemcpyHostToDevice, stream);
                    err != cudaSuccess) {
                    return std::unexpected(std::format(
                        "Vertex bake sample upload failed: {}", cudaGetErrorString(err)));
                }
                core::Tensor d_photo_acc = core::Tensor::zeros({count, 3u}, core::Device::CUDA, core::DataType::Float32);
                core::Tensor d_photo_w = core::Tensor::zeros({count}, core::Device::CUDA, core::DataType::Float32);
                core::Tensor d_fb_acc = core::Tensor::zeros({count, 3u}, core::Device::CUDA, core::DataType::Float32);
                core::Tensor d_fb_w = core::Tensor::zeros({count}, core::Device::CUDA, core::DataType::Float32);
                d_photo_acc.set_stream(stream);
                d_photo_w.set_stream(stream);
                d_fb_acc.set_stream(stream);
                d_fb_w.set_stream(stream);

                std::vector<std::size_t> all_views(scene.cameras.size());
                for (std::size_t vi = 0; vi < scene.cameras.size(); ++vi) {
                    all_views[vi] = vi;
                }
                std::array<PrefetchedBakeView, 2> slot_views;
                std::array<ScopedCudaEvent, 2> slot_events;
                {
                    StreamSyncGuard sync_guard{stream};
                    AsyncViewPrefetcher prefetcher(
                        scene.cameras, std::move(all_views), vtx_settings.texture_max_width,
                        scene.mask_mode, /*load_photo=*/true, /*prefer_nvjpeg=*/use_nvjpeg, stop);
                    std::size_t done_views = 0u;
                    while (true) {
                        const std::size_t slot = done_views & 1u;
                        slot_events[slot].wait();
                        if (!prefetcher.pop(slot_views[slot])) {
                            break;
                        }
                        if (stop.stop_requested()) {
                            return std::unexpected("Cancelled during vertex color baking");
                        }
                        if (!slot_views[slot].error.empty()) {
                            return std::unexpected(slot_views[slot].error);
                        }
                        const std::size_t vi = slot_views[slot].view_index;
                        if (const auto res = run_bake_prefetched_view_onto_samples(
                                *scene.cameras[vi],
                                slot_views[slot],
                                nvjpeg_decoder.get(),
                                vtx_settings.texture_max_width,
                                model, static_cast<std::int32_t>(vi),
                                scene.mask_mode, bake_params, bg_color, stream, bufs,
                                d_samples.as<cuda::BakeTexelSample>(),
                                static_cast<std::uint64_t>(count),
                                d_photo_acc.ptr<float>(), d_photo_w.ptr<float>(),
                                d_fb_acc.ptr<float>(), d_fb_w.ptr<float>());
                            !res) {
                            return std::unexpected(res.error());
                        }
                        slot_events[slot].record(stream);
                        ++done_views;
                        if (progress) {
                            const float frac =
                                (static_cast<float>(ci) +
                                 static_cast<float>(done_views) / static_cast<float>(scene.cameras.size())) /
                                static_cast<float>(num_chunks);
                            progress({MeshStage::Baking, frac * 100.0f,
                                      std::format("Baking vertex colors view {}/{}",
                                                  done_views, scene.cameras.size())});
                        }
                    }
                    if (stop.stop_requested()) {
                        return std::unexpected("Cancelled during vertex color baking");
                    }
                }
                if (const cudaError_t err = cudaStreamSynchronize(stream); err != cudaSuccess) {
                    return std::unexpected(std::format(
                        "Vertex color baking final sync failed: {}", cudaGetErrorString(err)));
                }

                const auto h_pa = d_photo_acc.cpu().contiguous().to_vector();
                const auto h_pw = d_photo_w.cpu().contiguous().to_vector();
                const auto h_fa = d_fb_acc.cpu().contiguous().to_vector();
                const auto h_fw = d_fb_w.cpu().contiguous().to_vector();
                for (std::size_t i = 0; i < count; ++i) {
                    const std::size_t gv = begin + i;
                    if (h_pw[i] > 0.0f) {
                        const float inv_w = 1.0f / h_pw[i];
                        out_colors[gv] = {
                            linear_to_srgb_u8(h_pa[i * 3u + 0u] * inv_w),
                            linear_to_srgb_u8(h_pa[i * 3u + 1u] * inv_w),
                            linear_to_srgb_u8(h_pa[i * 3u + 2u] * inv_w),
                        };
                        has_color[gv] = 1u;
                    } else if (h_fw[i] > 0.0f) {
                        const float inv_w = 1.0f / h_fw[i];
                        out_colors[gv] = {
                            linear_to_srgb_u8(h_fa[i * 3u + 0u] * inv_w),
                            linear_to_srgb_u8(h_fa[i * 3u + 1u] * inv_w),
                            linear_to_srgb_u8(h_fa[i * 3u + 2u] * inv_w),
                        };
                        has_color[gv] = 1u;
                    }
                }
            }

            // Fill remaining uncolored vertices from adjacent valid vertices along mesh faces.
            (void)fill_uncolored_vertex_colors(mesh, out_colors, has_color, 8);

            mesh.colors = std::move(out_colors);
            return {};
        } catch (const std::exception& e) {
            return std::unexpected(std::format("Vertex color baking failed: {}", e.what()));
        }
    }

    std::expected<BakeStats, std::string> bake_atlas_textures(
        const std::vector<UnwrapResult*>& unwrapped,
        const MeshInputScene& scene,
        PageStore& page_store,
        const SplatMeshSettings& settings,
        const MeshProgressCallback& progress,
        const std::stop_token stop) {
        if (const auto valid = settings.validate(); !valid) {
            return std::unexpected(valid.error());
        }
        if (stop.stop_requested()) {
            return std::unexpected("Cancelled before atlas texture baking");
        }
        if (!page_store.is_open()) {
            return std::unexpected("bake_atlas_textures requires an open PageStore");
        }
        if (!scene.model || scene.model->size() == 0) {
            return std::unexpected("bake_atlas_textures requires a non-empty splat model");
        }
        if (const auto cam_ok = validate_cameras_non_null(scene.cameras, "bake_atlas_textures"); !cam_ok) {
            return std::unexpected(cam_ok.error());
        }

        std::size_t total_pages = 0u;
        for (std::size_t u = 0; u < unwrapped.size(); ++u) {
            const UnwrapResult* item = unwrapped[u];
            if (item == nullptr) {
                return std::unexpected(std::format("unwrapped[{}] is null", u));
            }
            const TriangleMesh& m = item->mesh;
            if (!m.faces.empty()) {
                if (m.uvs.size() != m.vertices.size()) {
                    return std::unexpected(std::format("unwrapped[{}] has mismatched UV count", u));
                }
                if (m.face_page.size() != m.faces.size()) {
                    return std::unexpected(std::format("unwrapped[{}] has mismatched face_page count", u));
                }
            }
            for (const int sz : item->page_sizes) {
                if (sz <= 0) {
                    return std::unexpected(std::format("unwrapped[{}] has non-positive page size {}", u, sz));
                }
            }
            total_pages += item->page_sizes.size();
        }
        if (page_store.page_count() < total_pages) {
            return std::unexpected(std::format(
                "PageStore capacity ({}) is smaller than required page count ({})",
                page_store.page_count(), total_pages));
        }

        BakeStats stats;
        if (total_pages == 0u) {
            return stats;
        }

        // Share a single non-blocking CUDA stream across Step 1 (scoring) and Step 4 (baking)
        // so rasterizer caches never bridge across a retired stream handle.
        ScopedBakeCudaStream scoped_stream;
        const cudaStream_t stream = scoped_stream.stream;
        core::CUDAStreamGuard stream_guard(stream);

        // Step 1: Score ALL unwrapped meshes in a single V-view depth pass and capture
        // conservative per-(view, mesh) visibility so streaming batches skip invisible cameras.
        const auto t_score_start = std::chrono::steady_clock::now();
        std::vector<const TriangleMesh*> score_meshes;
        score_meshes.reserve(unwrapped.size());
        for (const UnwrapResult* item : unwrapped) {
            score_meshes.push_back(&item->mesh);
        }
        std::vector<std::uint8_t> view_mesh_vis;
        auto selections = score_mesh_set_views(
            score_meshes, scene, settings, progress, 0.0f, 20.0f, stop,
            kDefaultScoringMaxWidth, &view_mesh_vis, stream);
        if (!selections) {
            return std::unexpected(selections.error());
        }
        const double score_s = std::chrono::duration<double>(
            std::chrono::steady_clock::now() - t_score_start).count();
        const std::size_t num_meshes = unwrapped.size();
        const std::size_t num_cameras = scene.cameras.size();
        std::vector<std::vector<std::int32_t>> mesh_best_views(num_meshes);
        for (std::size_t u = 0; u < num_meshes; ++u) {
            mesh_best_views[u] = std::move((*selections)[u].best_view);
            // Belt-and-suspenders: ensure every chosen best_view is marked visible for mesh u.
            for (const std::int32_t bv : mesh_best_views[u]) {
                if (bv >= 0 && static_cast<std::size_t>(bv) < num_cameras) {
                    view_mesh_vis[static_cast<std::size_t>(bv) * num_meshes + u] = 1u;
                }
            }
        }

        // Step 1.5: Coverage-aware keyframe selection (eliminates redundant overlapping capture frames
        // while keeping unique mesh owners, close-up density, and dual-fisheye opposing directions).
        const BakeKeyframeSelection keyframes = select_bake_keyframes(
            scene.cameras, unwrapped, mesh_best_views, view_mesh_vis, settings);
        if (keyframes.kept_cameras < keyframes.visible_cameras) {
            LOG_INFO("Mesh: keyframe selection kept {}/{} visible cameras for texture baking",
                     keyframes.kept_cameras, keyframes.visible_cameras);
        }

        // Build spatially Morton-ordered page plan so adjacent HLOD tiles share batches.
        std::vector<PagePlan> plans;
        plans.reserve(total_pages);
        std::size_t global_page_id = 0u;
        for (std::size_t u = 0; u < num_meshes; ++u) {
            const UnwrapResult& item = *unwrapped[u];
            for (std::size_t lp = 0; lp < item.page_sizes.size(); ++lp) {
                plans.push_back({
                    global_page_id++,
                    u,
                    static_cast<int>(lp),
                    item.page_sizes[lp],
                });
            }
        }
        sort_page_plans_morton(plans, unwrapped);

        try {
            auto max_texels_res = compute_max_texels_per_batch(scene.cameras, settings.texture_max_width);
            if (!max_texels_res) {
                return std::unexpected(max_texels_res.error());
            }
            const std::size_t max_texels_per_batch = *max_texels_res;

            const cuda::BakeAccumulateParams bake_params = make_bake_params(settings);
            core::Tensor bg_color = core::Tensor::zeros({3u}, core::Device::CUDA, core::DataType::Float32);
            core::SplatData& model = const_cast<core::SplatData&>(*scene.model);
            BakeAccumulateBuffers bufs;
            const bool use_nvjpeg = io::NvJpegDecoder::is_available();
            std::unique_ptr<io::NvJpegDecoder> nvjpeg_decoder;
            if (use_nvjpeg) {
                io::NvJpegDecoder::Options dec_opts;
                dec_opts.decoder_pool_size = 1;
                dec_opts.enable_fallback = true;
                nvjpeg_decoder = std::make_unique<io::NvJpegDecoder>(dec_opts);
            }
            // Ensure GPU finishes using nvjpeg_decoder buffers before nvjpeg_decoder destroys.
            StreamSyncGuard nvjpeg_sync_guard{stream};

            auto compose_jobs_parallel = [&](std::vector<ComposePageJob>& jobs) -> std::expected<void, std::string> {
                if (jobs.empty()) {
                    return {};
                }
                std::vector<std::expected<ComposePageCounts, std::string>> outcomes(jobs.size());
                tbb::parallel_for(
                    tbb::blocked_range<std::size_t>(0, jobs.size()),
                    [&](const tbb::blocked_range<std::size_t>& range) {
                        for (std::size_t i = range.begin(); i < range.end(); ++i) {
                            if (stop.stop_requested()) {
                                outcomes[i] = std::unexpected("Cancelled during page composition");
                                continue;
                            }
                            outcomes[i] = compose_and_store_page_job(jobs[i], page_store, settings);
                        }
                    });
                for (const auto& oc : outcomes) {
                    if (!oc) {
                        return std::unexpected(oc.error());
                    }
                    stats.photo_baked_texels += oc->photo_baked_texels;
                    stats.fallback_sh0_texels += oc->fallback_sh0_texels;
                    stats.inpainted_texels += oc->inpainted_texels;
                    ++stats.pages_baked;
                }
                jobs.clear();
                return {};
            };

            // Carryover pages already rasterized from a previous wave overflow or split-page tail.
            std::deque<std::unique_ptr<PendingPage>> carryover_pages;
            std::size_t next_plan_idx = 0u;
            double raster_upload_s = 0.0;
            double gpu_views_s = 0.0;
            double d2h_compose_s = 0.0;

            while (!carryover_pages.empty() || next_plan_idx < plans.size()) {
                if (stop.stop_requested()) {
                    return std::unexpected("Cancelled before texture bake batch");
                }
                const auto t_raster_start = std::chrono::steady_clock::now();

                // Upper bound on texels remaining so small scenes/tests never over-allocate d_samples.
                std::size_t max_remaining_possible = 0u;
                for (const auto& cp : carryover_pages) {
                    const std::size_t rem = cp->packed_xy.size() - cp->next_offset;
                    max_remaining_possible =
                        (max_remaining_possible > max_texels_per_batch - rem)
                            ? max_texels_per_batch
                            : (max_remaining_possible + rem);
                }
                for (std::size_t pi = next_plan_idx;
                     pi < plans.size() && max_remaining_possible < max_texels_per_batch;
                     ++pi) {
                    const std::size_t ps =
                        static_cast<std::size_t>(plans[pi].side) * static_cast<std::size_t>(plans[pi].side);
                    max_remaining_possible =
                        (max_remaining_possible > max_texels_per_batch - ps)
                            ? max_texels_per_batch
                            : (max_remaining_possible + ps);
                }
                const std::size_t batch_cap = std::max<std::size_t>(
                    1u, std::min(max_texels_per_batch, max_remaining_possible));

                core::CudaMemoryPool::instance().trim_cached_memory();
                CudaRawBuffer d_samples(batch_cap * sizeof(cuda::BakeTexelSample), stream);

                std::vector<ActiveBatchSlice> active_slices;
                std::size_t batch_texels = 0u;
                std::size_t batch_completing_pages = 0u;
                std::vector<std::uint8_t> batch_mesh_used(num_meshes, 0u);

                auto upload_samples_async = [&](const cuda::BakeTexelSample* src,
                                                const std::size_t count,
                                                const std::size_t dst_off) -> std::expected<void, std::string> {
                    if (count == 0u) {
                        return {};
                    }
                    if (const cudaError_t err = cudaMemcpyAsync(
                            d_samples.as<cuda::BakeTexelSample>() + dst_off,
                            src,
                            count * sizeof(cuda::BakeTexelSample),
                            cudaMemcpyHostToDevice,
                            stream);
                        err != cudaSuccess) {
                        return std::unexpected(std::format(
                            "Batch sample upload failed: {}", cudaGetErrorString(err)));
                    }
                    return {};
                };

                // First drain carryover pages into d_samples and immediately release their host samples.
                while (!carryover_pages.empty() && batch_texels < batch_cap) {
                    PendingPage& front = *carryover_pages.front();
                    const std::size_t total_tc = front.packed_xy.size();
                    const std::size_t remaining_tc = total_tc - front.next_offset;
                    const std::size_t room = batch_cap - batch_texels;
                    if (remaining_tc > room && batch_texels > 0u) {
                        break;
                    }
                    const std::size_t take = std::min(room, remaining_tc);
                    const bool completes_page = (front.next_offset + take == total_tc);
                    const bool is_split = !(front.next_offset == 0u && completes_page);

                    if (is_split && front.split_photo_w.empty()) {
                        front.split_photo_acc.assign(total_tc * 3u, 0.0f);
                        front.split_photo_w.assign(total_tc, 0.0f);
                        front.split_fb_acc.assign(total_tc * 3u, 0.0f);
                        front.split_fb_w.assign(total_tc, 0.0f);
                    }

                    if (const auto ur = upload_samples_async(
                            front.pending_samples.data() + front.next_offset, take, batch_texels);
                        !ur) {
                        return std::unexpected(ur.error());
                    }
                    if (const cudaError_t err = cudaStreamSynchronize(stream); err != cudaSuccess) {
                        return std::unexpected(std::format(
                            "Carryover sample upload sync failed: {}", cudaGetErrorString(err)));
                    }

                    ActiveBatchSlice sl;
                    sl.page = &front;
                    sl.begin = front.next_offset;
                    sl.count = take;
                    sl.is_split = is_split;
                    front.next_offset += take;
                    batch_texels += take;
                    batch_mesh_used[front.plan.unwrap_index] = 1u;

                    if (completes_page) {
                        std::vector<cuda::BakeTexelSample>().swap(front.pending_samples);
                        sl.owned_page = std::move(carryover_pages.front());
                        carryover_pages.pop_front();
                        ++batch_completing_pages;
                    }
                    active_slices.push_back(std::move(sl));
                }

                // Stream-rasterize new page waves directly into d_samples, retaining only 4 B/texel
                // `packed_xy` on host once each wave finishes uploading.
                bool batch_full = !carryover_pages.empty() || (batch_texels >= batch_cap);
                while (!batch_full && next_plan_idx < plans.size()) {
                    if (stop.stop_requested()) {
                        return std::unexpected("Cancelled during UV page rasterization");
                    }
                    const int first_side = plans[next_plan_idx].side;
                    const std::size_t max_wave = (first_side >= 4096) ? 4u : 16u;
                    const std::size_t wave_count = std::min(max_wave, plans.size() - next_plan_idx);

                    std::vector<RasterizedPageData> wave_data(wave_count);
                    tbb::parallel_for(
                        tbb::blocked_range<std::size_t>(0, wave_count),
                        [&](const tbb::blocked_range<std::size_t>& range) {
                            for (std::size_t k = range.begin(); k < range.end(); ++k) {
                                if (stop.stop_requested()) {
                                    continue;
                                }
                                const PagePlan& pl = plans[next_plan_idx + k];
                                wave_data[k] = rasterize_page_texels_cpu(
                                    unwrapped[pl.unwrap_index]->mesh,
                                    pl.local_page_index,
                                    pl.side,
                                    mesh_best_views[pl.unwrap_index]);
                            }
                        });
                    if (stop.stop_requested()) {
                        return std::unexpected("Cancelled during UV page rasterization");
                    }

                    std::vector<ComposePageJob> empty_jobs;
                    bool uploaded_any_in_wave = false;
                    for (std::size_t k = 0; k < wave_count; ++k) {
                        const PagePlan& pl = plans[next_plan_idx + k];
                        RasterizedPageData& wd = wave_data[k];
                        const std::size_t tc = wd.packed_xy.size();
                        if (tc == 0u) {
                            ComposePageJob job;
                            job.global_page_id = pl.global_page_id;
                            job.side = pl.side;
                            empty_jobs.push_back(std::move(job));
                            continue;
                        }
                        stats.total_covered_texels += tc;

                        if (!batch_full && (batch_texels + tc <= batch_cap)) {
                            if (const auto ur = upload_samples_async(wd.samples.data(), tc, batch_texels);
                                !ur) {
                                return std::unexpected(ur.error());
                            }
                            uploaded_any_in_wave = true;

                            auto pp = std::make_unique<PendingPage>();
                            pp->plan = pl;
                            pp->packed_xy = std::move(wd.packed_xy);
                            pp->next_offset = tc;

                            ActiveBatchSlice sl;
                            sl.page = pp.get();
                            sl.owned_page = std::move(pp);
                            sl.begin = 0u;
                            sl.count = tc;
                            sl.is_split = false;
                            active_slices.push_back(std::move(sl));
                            batch_texels += tc;
                            batch_mesh_used[pl.unwrap_index] = 1u;
                            ++batch_completing_pages;
                        } else if (!batch_full && batch_texels == 0u) {
                            // Single gigantic page exceeds batch_cap: split across batches cleanly.
                            const std::size_t take = std::min(batch_cap, tc);
                            if (const auto ur = upload_samples_async(wd.samples.data(), take, 0u);
                                !ur) {
                                return std::unexpected(ur.error());
                            }
                            uploaded_any_in_wave = true;

                            auto pp = std::make_unique<PendingPage>();
                            pp->plan = pl;
                            pp->packed_xy = std::move(wd.packed_xy);
                            pp->pending_samples = std::move(wd.samples);
                            pp->next_offset = take;
                            pp->split_photo_acc.assign(tc * 3u, 0.0f);
                            pp->split_photo_w.assign(tc, 0.0f);
                            pp->split_fb_acc.assign(tc * 3u, 0.0f);
                            pp->split_fb_w.assign(tc, 0.0f);

                            ActiveBatchSlice sl;
                            sl.page = pp.get();
                            sl.begin = 0u;
                            sl.count = take;
                            sl.is_split = true;
                            active_slices.push_back(std::move(sl));
                            carryover_pages.push_back(std::move(pp));
                            batch_texels = take;
                            batch_mesh_used[pl.unwrap_index] = 1u;
                            batch_full = true;
                        } else {
                            // Defer remaining pages in this wave to the next batch.
                            auto pp = std::make_unique<PendingPage>();
                            pp->plan = pl;
                            pp->packed_xy = std::move(wd.packed_xy);
                            pp->pending_samples = std::move(wd.samples);
                            carryover_pages.push_back(std::move(pp));
                            batch_full = true;
                        }
                    }

                    // Sync once per wave so wave_data[k].samples can be destroyed safely.
                    if (uploaded_any_in_wave) {
                        if (const cudaError_t err = cudaStreamSynchronize(stream); err != cudaSuccess) {
                            return std::unexpected(std::format(
                                "Wave sample upload sync failed: {}", cudaGetErrorString(err)));
                        }
                    }
                    next_plan_idx += wave_count;

                    if (!empty_jobs.empty()) {
                        if (const auto cr = compose_jobs_parallel(empty_jobs); !cr) {
                            return std::unexpected(cr.error());
                        }
                    }
                }

                raster_upload_s += std::chrono::duration<double>(
                    std::chrono::steady_clock::now() - t_raster_start).count();

                if (batch_texels == 0u) {
                    continue;
                }

                ++stats.batches;
                const std::size_t batch_num = stats.batches;

                // Union selected visible keyframes across all HLOD nodes participating in this batch.
                std::vector<std::size_t> batch_views;
                batch_views.reserve(keyframes.kept_cameras);
                for (std::size_t vi = 0; vi < num_cameras; ++vi) {
                    if (keyframes.selected[vi] == 0u) {
                        continue;
                    }
                    const std::size_t row_off = vi * num_meshes;
                    for (std::size_t u = 0; u < num_meshes; ++u) {
                        if (batch_mesh_used[u] != 0u && view_mesh_vis[row_off + u] != 0u) {
                            batch_views.push_back(vi);
                            break;
                        }
                    }
                }

                if (batch_views.empty()) {
                    d_samples = CudaRawBuffer{};
                    std::vector<ComposePageJob> jobs;
                    for (ActiveBatchSlice& sl : active_slices) {
                        if (sl.owned_page) {
                            ComposePageJob job;
                            job.global_page_id = sl.owned_page->plan.global_page_id;
                            job.side = sl.owned_page->plan.side;
                            job.packed_xy = std::move(sl.owned_page->packed_xy);
                            if (sl.is_split) {
                                job.photo_accum_rgb = std::move(sl.owned_page->split_photo_acc);
                                job.photo_weight = std::move(sl.owned_page->split_photo_w);
                                job.fallback_accum_rgb = std::move(sl.owned_page->split_fb_acc);
                                job.fallback_weight = std::move(sl.owned_page->split_fb_w);
                            }
                            jobs.push_back(std::move(job));
                            if (jobs.size() >= kComposeGroupMaxPages) {
                                if (const auto cr = compose_jobs_parallel(jobs); !cr) {
                                    return std::unexpected(cr.error());
                                }
                            }
                        }
                    }
                    if (const auto cr = compose_jobs_parallel(jobs); !cr) {
                        return std::unexpected(cr.error());
                    }
                    continue;
                }

                const std::size_t pages_before_batch = stats.pages_baked;
                const std::size_t batch_view_count = batch_views.size();

                {
                    const auto t_gpu_start = std::chrono::steady_clock::now();
                    core::Tensor d_photo_acc = core::Tensor::zeros({batch_texels, 3u}, core::Device::CUDA, core::DataType::Float32);
                    core::Tensor d_photo_w = core::Tensor::zeros({batch_texels}, core::Device::CUDA, core::DataType::Float32);
                    core::Tensor d_fb_acc = core::Tensor::zeros({batch_texels, 3u}, core::Device::CUDA, core::DataType::Float32);
                    core::Tensor d_fb_w = core::Tensor::zeros({batch_texels}, core::Device::CUDA, core::DataType::Float32);
                    d_photo_acc.set_stream(stream);
                    d_photo_w.set_stream(stream);
                    d_fb_acc.set_stream(stream);
                    d_fb_w.set_stream(stream);

                    std::array<PrefetchedBakeView, 2> slot_views;
                    std::array<ScopedCudaEvent, 2> slot_events;
                    {
                        StreamSyncGuard batch_sync_guard{stream};
                        AsyncViewPrefetcher prefetcher(
                            scene.cameras, std::move(batch_views), settings.texture_max_width,
                            scene.mask_mode, /*load_photo=*/true, /*prefer_nvjpeg=*/use_nvjpeg, stop);
                        std::size_t done_views = 0u;
                        while (true) {
                            const std::size_t slot = done_views & 1u;
                            slot_events[slot].wait();
                            if (!prefetcher.pop(slot_views[slot])) {
                                break;
                            }
                            if (stop.stop_requested()) {
                                return std::unexpected("Cancelled during atlas texture baking");
                            }
                            if (!slot_views[slot].error.empty()) {
                                return std::unexpected(slot_views[slot].error);
                            }
                            const std::size_t vi = slot_views[slot].view_index;
                            if (const auto res = run_bake_prefetched_view_onto_samples(
                                    *scene.cameras[vi],
                                    slot_views[slot],
                                    nvjpeg_decoder.get(),
                                    settings.texture_max_width,
                                    model, static_cast<std::int32_t>(vi),
                                    scene.mask_mode, bake_params, bg_color, stream, bufs,
                                    d_samples.as<cuda::BakeTexelSample>(),
                                    static_cast<std::uint64_t>(batch_texels),
                                    d_photo_acc.ptr<float>(), d_photo_w.ptr<float>(),
                                    d_fb_acc.ptr<float>(), d_fb_w.ptr<float>());
                                !res) {
                                return std::unexpected(res.error());
                            }
                            slot_events[slot].record(stream);
                            ++stats.views_rendered;
                            ++done_views;

                            if (progress) {
                                const float view_frac = static_cast<float>(done_views) /
                                                        static_cast<float>(std::max<std::size_t>(1u, batch_view_count));
                                const float page_progress =
                                    (static_cast<float>(pages_before_batch) +
                                     static_cast<float>(std::max<std::size_t>(1u, batch_completing_pages)) * view_frac) /
                                    static_cast<float>(std::max<std::size_t>(1u, total_pages));
                                progress({MeshStage::Baking,
                                          20.0f + std::clamp(page_progress, 0.0f, 1.0f) * 78.0f,
                                          std::format("Baking batch {} view {}/{} (pages {}/{})",
                                                      batch_num, done_views, batch_view_count,
                                                      pages_before_batch, total_pages)});
                            }
                        }
                        if (stop.stop_requested()) {
                            return std::unexpected("Cancelled during atlas texture baking");
                        }
                    }
                    if (const cudaError_t err = cudaStreamSynchronize(stream); err != cudaSuccess) {
                        return std::unexpected(std::format(
                            "Batch texture bake sync failed: {}", cudaGetErrorString(err)));
                    }
                    gpu_views_s += std::chrono::duration<double>(
                        std::chrono::steady_clock::now() - t_gpu_start).count();

                    // Release d_samples immediately before GPU resolve & D2H readback to reclaim VRAM.
                    d_samples = CudaRawBuffer{};

                    // Resolve non-split pages directly to packed RGBA8+status on GPU (8x smaller D2H).
                    const auto t_compose_start = std::chrono::steady_clock::now();
                    bool any_non_split = false;
                    bool any_split = false;
                    for (const ActiveBatchSlice& sl : active_slices) {
                        if (sl.is_split) {
                            any_split = true;
                        } else {
                            any_non_split = true;
                        }
                    }

                    core::Tensor d_resolved;
                    if (any_non_split) {
                        d_resolved = core::Tensor::empty(
                            {batch_texels * 4u}, core::Device::CUDA, core::DataType::UInt8);
                        d_resolved.set_stream(stream);
                        cuda::resolve_bake_texels_u8_gpu(
                            d_photo_acc.ptr<float>(), d_photo_w.ptr<float>(),
                            d_fb_acc.ptr<float>(), d_fb_w.ptr<float>(),
                            static_cast<std::uint64_t>(batch_texels),
                            d_resolved.ptr<std::uint8_t>(),
                            stream);
                        if (!any_split) {
                            // Release 32 B/texel FP32 accumulators immediately once GPU resolve is queued.
                            d_photo_acc = {};
                            d_photo_w = {};
                            d_fb_acc = {};
                            d_fb_w = {};
                        }
                    }

                    // Download resolved slices and compose completed pages in bounded TBB groups.
                    std::size_t cursor = 0u;
                    std::vector<ComposePageJob> compose_group;
                    compose_group.reserve(kComposeGroupMaxPages);

                    auto queue_slice_d2h_fp32 = [&](const std::size_t offset,
                                                    const std::size_t count,
                                                    float* dst_pa,
                                                    float* dst_pw,
                                                    float* dst_fa,
                                                    float* dst_fw) -> std::expected<void, std::string> {
                        const cudaError_t e1 = cudaMemcpyAsync(
                            dst_pa, d_photo_acc.ptr<float>() + offset * 3u,
                            count * 3u * sizeof(float), cudaMemcpyDeviceToHost, stream);
                        const cudaError_t e2 = cudaMemcpyAsync(
                            dst_pw, d_photo_w.ptr<float>() + offset,
                            count * sizeof(float), cudaMemcpyDeviceToHost, stream);
                        const cudaError_t e3 = cudaMemcpyAsync(
                            dst_fa, d_fb_acc.ptr<float>() + offset * 3u,
                            count * 3u * sizeof(float), cudaMemcpyDeviceToHost, stream);
                        const cudaError_t e4 = cudaMemcpyAsync(
                            dst_fw, d_fb_w.ptr<float>() + offset,
                            count * sizeof(float), cudaMemcpyDeviceToHost, stream);
                        if (e1 != cudaSuccess || e2 != cudaSuccess || e3 != cudaSuccess ||
                            e4 != cudaSuccess) {
                            const cudaError_t err = (e1 != cudaSuccess) ? e1
                                                  : ((e2 != cudaSuccess) ? e2
                                                  : ((e3 != cudaSuccess) ? e3 : e4));
                            return std::unexpected(std::format(
                                "Bake accumulator D2H copy failed: {}", cudaGetErrorString(err)));
                        }
                        return {};
                    };

                    bool pending_d2h_sync = false;
                    auto flush_compose_group = [&]() -> std::expected<void, std::string> {
                        if (pending_d2h_sync) {
                            if (const cudaError_t es = cudaStreamSynchronize(stream); es != cudaSuccess) {
                                return std::unexpected(std::format(
                                    "Bake accumulator D2H sync failed: {}", cudaGetErrorString(es)));
                            }
                            pending_d2h_sync = false;
                        }
                        return compose_jobs_parallel(compose_group);
                    };

                    for (ActiveBatchSlice& sl : active_slices) {
                        if (stop.stop_requested()) {
                            return std::unexpected("Cancelled during page composition");
                        }
                        if (!sl.is_split) {
                            ComposePageJob job;
                            job.global_page_id = sl.owned_page->plan.global_page_id;
                            job.side = sl.owned_page->plan.side;
                            job.packed_xy = std::move(sl.owned_page->packed_xy);
                            job.resolved_rgba_status.resize(sl.count * 4u);
                            if (const cudaError_t err = cudaMemcpyAsync(
                                    job.resolved_rgba_status.data(),
                                    d_resolved.ptr<std::uint8_t>() + cursor * 4u,
                                    sl.count * 4u,
                                    cudaMemcpyDeviceToHost,
                                    stream);
                                err != cudaSuccess) {
                                return std::unexpected(std::format(
                                    "Resolved texel D2H copy failed: {}", cudaGetErrorString(err)));
                            }
                            pending_d2h_sync = true;
                            compose_group.push_back(std::move(job));
                        } else {
                            PendingPage& pp = *sl.page;
                            if (const auto cp = queue_slice_d2h_fp32(
                                    cursor, sl.count,
                                    pp.split_photo_acc.data() + sl.begin * 3u,
                                    pp.split_photo_w.data() + sl.begin,
                                    pp.split_fb_acc.data() + sl.begin * 3u,
                                    pp.split_fb_w.data() + sl.begin);
                                !cp) {
                                return std::unexpected(cp.error());
                            }
                            pending_d2h_sync = true;
                            if (sl.owned_page) {
                                ComposePageJob job;
                                job.global_page_id = sl.owned_page->plan.global_page_id;
                                job.side = sl.owned_page->plan.side;
                                job.packed_xy = std::move(sl.owned_page->packed_xy);
                                job.photo_accum_rgb = std::move(sl.owned_page->split_photo_acc);
                                job.photo_weight = std::move(sl.owned_page->split_photo_w);
                                job.fallback_accum_rgb = std::move(sl.owned_page->split_fb_acc);
                                job.fallback_weight = std::move(sl.owned_page->split_fb_w);
                                compose_group.push_back(std::move(job));
                            }
                        }
                        cursor += sl.count;

                        if (compose_group.size() >= kComposeGroupMaxPages) {
                            if (const auto cr = flush_compose_group(); !cr) {
                                return std::unexpected(cr.error());
                            }
                        }
                    }

                    if (const auto cr = flush_compose_group(); !cr) {
                        return std::unexpected(cr.error());
                    }
                    d2h_compose_s += std::chrono::duration<double>(
                        std::chrono::steady_clock::now() - t_compose_start).count();
                }
            }

            LOG_INFO("Mesh: streaming bake finished ({} batches, cap {:.1f}M texels/batch, {}/{} views rendered, {:.1f}M texels, nvJPEG={}; score {:.2f}s, raster+h2d {:.2f}s, gpu_views {:.2f}s, d2h+compose {:.2f}s)",
                     stats.batches,
                     static_cast<double>(max_texels_per_batch) / 1e6,
                     stats.views_rendered,
                     stats.batches * std::max<std::size_t>(1u, keyframes.kept_cameras),
                     static_cast<double>(stats.total_covered_texels) / 1e6,
                     nvjpeg_decoder ? nvjpeg_decoder->nvjpeg_decode_count() : 0u,
                     score_s, raster_upload_s, gpu_views_s, d2h_compose_s);

            if (progress) {
                progress({MeshStage::Baking, 100.0f, "Texture baking complete"});
            }
            return stats;
        } catch (const std::exception& e) {
            return std::unexpected(std::format("Atlas texture baking failed: {}", e.what()));
        }
    }

} // namespace geosun::splat::mesh
