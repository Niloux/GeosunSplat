/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "io/nvjpeg_decoder.hpp"
#include "core/cuda_device.hpp"

#include <cuda_runtime.h>
#include <nvjpeg.h>
#include <turbojpeg.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <string>

namespace geosun::splat::io {

    namespace {

        // 16x16 baseline JPEG used to verify nvJPEG actually decodes on this GPU/driver.
        constexpr std::array<uint8_t, 317> kProbeJpeg{
            0xff, 0xd8, 0xff, 0xe0, 0x00, 0x10, 0x4a, 0x46, 0x49, 0x46, 0x00, 0x01, 0x01, 0x00, 0x00, 0x01,
            0x00, 0x01, 0x00, 0x00, 0xff, 0xdb, 0x00, 0x43, 0x00, 0x08, 0x06, 0x06, 0x07, 0x06, 0x05, 0x08,
            0x07, 0x07, 0x07, 0x09, 0x09, 0x08, 0x0a, 0x0c, 0x14, 0x0d, 0x0c, 0x0b, 0x0b, 0x0c, 0x19, 0x12,
            0x13, 0x0f, 0x14, 0x1d, 0x1a, 0x1f, 0x1e, 0x1d, 0x1a, 0x1c, 0x1c, 0x20, 0x24, 0x2e, 0x27, 0x20,
            0x22, 0x2c, 0x23, 0x1c, 0x1c, 0x28, 0x37, 0x29, 0x2c, 0x30, 0x31, 0x34, 0x34, 0x34, 0x1f, 0x27,
            0x39, 0x3d, 0x38, 0x32, 0x3c, 0x2e, 0x33, 0x34, 0x32, 0xff, 0xdb, 0x00, 0x43, 0x01, 0x09, 0x09,
            0x09, 0x0c, 0x0b, 0x0c, 0x18, 0x0d, 0x0d, 0x18, 0x32, 0x21, 0x1c, 0x21, 0x32, 0x32, 0x32, 0x32,
            0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32,
            0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32,
            0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0x32, 0xff, 0xc0,
            0x00, 0x11, 0x08, 0x00, 0x10, 0x00, 0x10, 0x03, 0x01, 0x22, 0x00, 0x02, 0x11, 0x01, 0x03, 0x11,
            0x01, 0xff, 0xc4, 0x00, 0x15, 0x00, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x06, 0x07, 0xff, 0xc4, 0x00, 0x18, 0x10, 0x00, 0x02, 0x03,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x04, 0x05,
            0x22, 0x31, 0xff, 0xc4, 0x00, 0x15, 0x01, 0x01, 0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
            0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01, 0x03, 0xff, 0xc4, 0x00, 0x1a, 0x11, 0x00, 0x02,
            0x02, 0x03, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x05,
            0x04, 0x06, 0x21, 0x31, 0x61, 0xff, 0xda, 0x00, 0x0c, 0x03, 0x01, 0x00, 0x02, 0x11, 0x03, 0x11,
            0x00, 0x3f, 0x00, 0x9f, 0xa3, 0x05, 0x94, 0x13, 0x21, 0x05, 0x94, 0x12, 0xa1, 0x05, 0x94, 0x13,
            0xa3, 0x05, 0x94, 0x29, 0x2d, 0xaf, 0x42, 0xbe, 0xef, 0x59, 0x3f, 0xff, 0xd9};

        class ScopedCudaDevice {
        public:
            explicit ScopedCudaDevice(const int target_device) {
                const cudaError_t get_err = cudaGetDevice(&prev_device_);
                if (get_err != cudaSuccess) {
                    error_ = std::string("cudaGetDevice failed: ") + cudaGetErrorString(get_err);
                    return;
                }
                if (prev_device_ != target_device) {
                    const cudaError_t set_err = cudaSetDevice(target_device);
                    if (set_err != cudaSuccess) {
                        error_ = std::string("cudaSetDevice(") + std::to_string(target_device) +
                                 ") failed: " + cudaGetErrorString(set_err);
                        return;
                    }
                    switched_ = true;
                }
                ok_ = true;
            }

            ~ScopedCudaDevice() {
                if (switched_) {
                    (void)cudaSetDevice(prev_device_);
                }
            }

            ScopedCudaDevice(const ScopedCudaDevice&) = delete;
            ScopedCudaDevice& operator=(const ScopedCudaDevice&) = delete;

            [[nodiscard]] bool ok() const noexcept { return ok_; }
            [[nodiscard]] const std::string& error() const noexcept { return error_; }

        private:
            int prev_device_ = -1;
            bool switched_ = false;
            bool ok_ = false;
            std::string error_;
        };

        std::atomic<size_t>& live_decoder_count() {
            static std::atomic<size_t> count{0};
            return count;
        }

        bool is_fatal_cuda_error(const cudaError_t err) noexcept {
            switch (err) {
            case cudaErrorIllegalAddress:
            case cudaErrorLaunchFailure:
            case cudaErrorAssert:
            case cudaErrorIllegalInstruction:
            case cudaErrorMisalignedAddress:
            case cudaErrorInvalidAddressSpace:
            case cudaErrorInvalidPc:
            case cudaErrorLaunchTimeout:
            case cudaErrorECCUncorrectable:
                return true;
            default:
                return false;
            }
        }

        bool probe_nvjpeg_gpu_decode() {
            int device_count = 0;
            if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count <= 0) {
                return false;
            }
            const ScopedCudaDevice dev_guard(geosun::splat::core::active_cuda_device());
            if (!dev_guard.ok()) {
                return false;
            }

            nvjpegHandle_t handle = nullptr;
            if (nvjpegCreateSimple(&handle) != NVJPEG_STATUS_SUCCESS || !handle) {
                return false;
            }

            nvjpegJpegState_t state = nullptr;
            uint8_t* dev_buf = nullptr;
            bool ok = false;

            if (nvjpegJpegStateCreate(handle, &state) == NVJPEG_STATUS_SUCCESS && state) {
                int n_components = 0;
                nvjpegChromaSubsampling_t subsampling = NVJPEG_CSS_UNKNOWN;
                int widths[NVJPEG_MAX_COMPONENT]{};
                int heights[NVJPEG_MAX_COMPONENT]{};
                if (nvjpegGetImageInfo(
                        handle, kProbeJpeg.data(), kProbeJpeg.size(),
                        &n_components, &subsampling, widths, heights) == NVJPEG_STATUS_SUCCESS &&
                    widths[0] > 0 && heights[0] > 0) {
                    const size_t bytes = static_cast<size_t>(widths[0]) * heights[0] * 3;
                    if (cudaMalloc(&dev_buf, bytes) == cudaSuccess && dev_buf) {
                        nvjpegImage_t img{};
                        img.channel[0] = dev_buf;
                        img.pitch[0] = static_cast<size_t>(widths[0]) * 3;
                        if (nvjpegDecode(
                                handle, state, kProbeJpeg.data(), kProbeJpeg.size(),
                                NVJPEG_OUTPUT_RGBI, &img, nullptr) == NVJPEG_STATUS_SUCCESS &&
                            cudaStreamSynchronize(nullptr) == cudaSuccess) {
                            ok = true;
                        }
                    }
                }
            }

            if (dev_buf) {
                cudaFree(dev_buf);
            }
            if (state) {
                nvjpegJpegStateDestroy(state);
            }
            nvjpegDestroy(handle);
            return ok;
        }

    } // namespace

    struct NvJpegDecoder::Impl {
        static constexpr size_t kMaxPooledContexts = 8;

        int device_id = -1;
        bool enable_fallback = true;
        nvjpegHandle_t handle = nullptr;
        bool nvjpeg_ready = false;
        std::mutex nvjpeg_mutex;
        std::mutex pool_mutex;
        std::vector<std::unique_ptr<DecodeContext>> all_contexts;
        std::vector<DecodeContext*> free_contexts;
        std::atomic<uint64_t> nvjpeg_count{0};
        std::atomic<uint64_t> fallback_count{0};

        explicit Impl(const Options& options)
            : device_id(options.device_id),
              enable_fallback(options.enable_fallback) {
            if (device_id < 0) {
                int current_device = 0;
                if (cudaGetDevice(&current_device) == cudaSuccess) {
                    device_id = current_device;
                } else {
                    device_id = 0;
                }
            }
            const ScopedCudaDevice dev_guard(device_id);
            if (dev_guard.ok()) {
                if (nvjpegCreateSimple(&handle) == NVJPEG_STATUS_SUCCESS && handle) {
                    nvjpeg_ready = true;
                    if (options.create_eagerly) {
                        DecodeContext* ctx = acquire_context();
                        {
                            std::lock_guard<std::mutex> lock(nvjpeg_mutex);
                            (void)ensure_nvjpeg_state(*ctx);
                        }
                        release_context(ctx);
                    }
                }
            }
            live_decoder_count().fetch_add(1, std::memory_order_relaxed);
        }

        ~Impl() {
            const ScopedCudaDevice dev_guard(device_id);
            const cudaError_t err = cudaPeekAtLastError();
            const bool poisoned = !dev_guard.ok() || is_fatal_cuda_error(err);
            for (auto& ctx : all_contexts) {
                if (!poisoned && ctx->ready_event) {
                    auto ev = static_cast<cudaEvent_t>(ctx->ready_event);
                    if (ctx->event_pending) {
                        (void)cudaEventSynchronize(ev);
                        ctx->event_pending = false;
                    }
                    (void)cudaEventDestroy(ev);
                    ctx->ready_event = nullptr;
                }
                if (!poisoned && ctx->nvjpeg_state) {
                    nvjpegJpegStateDestroy(static_cast<nvjpegJpegState_t>(ctx->nvjpeg_state));
                    ctx->nvjpeg_state = nullptr;
                }
                if (ctx->tj_handle) {
                    tjDestroy(static_cast<tjhandle>(ctx->tj_handle));
                    ctx->tj_handle = nullptr;
                }
            }
            all_contexts.clear();
            free_contexts.clear();
            if (!poisoned && handle) {
                nvjpegDestroy(handle);
                handle = nullptr;
            }
            live_decoder_count().fetch_sub(1, std::memory_order_relaxed);
        }

        // Caller must hold ScopedCudaDevice(device_id).
        // Prefers an idle context (no pending GPU event) to avoid cross-stream nvjpegJpegState_t races;
        // allocates up to kMaxPooledContexts before waiting host-side on the oldest busy context.
        DecodeContext* acquire_context() {
            DecodeContext* busy_ctx = nullptr;
            {
                std::lock_guard<std::mutex> lock(pool_mutex);
                for (auto it = free_contexts.begin(); it != free_contexts.end(); ++it) {
                    DecodeContext* candidate = *it;
                    if (!candidate->event_pending || !candidate->ready_event) {
                        free_contexts.erase(it);
                        return candidate;
                    }
                    const cudaError_t q = cudaEventQuery(static_cast<cudaEvent_t>(candidate->ready_event));
                    if (q == cudaSuccess) {
                        candidate->event_pending = false;
                        free_contexts.erase(it);
                        return candidate;
                    }
                }
                if (all_contexts.size() < kMaxPooledContexts || free_contexts.empty()) {
                    auto created = std::make_unique<DecodeContext>();
                    DecodeContext* raw = created.get();
                    all_contexts.push_back(std::move(created));
                    return raw;
                }
                // FIFO: wait on the oldest returned context outside pool_mutex.
                busy_ctx = free_contexts.front();
                free_contexts.erase(free_contexts.begin());
            }
            if (busy_ctx->event_pending && busy_ctx->ready_event) {
                (void)cudaEventSynchronize(static_cast<cudaEvent_t>(busy_ctx->ready_event));
                busy_ctx->event_pending = false;
            }
            return busy_ctx;
        }

        void release_context(DecodeContext* ctx) noexcept {
            if (!ctx) {
                return;
            }
            std::lock_guard<std::mutex> lock(pool_mutex);
            free_contexts.push_back(ctx);
        }

        void mark_context_in_flight(DecodeContext& ctx, const cudaStream_t stream) noexcept {
            if (!ctx.ready_event) {
                cudaEvent_t ev = nullptr;
                if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) == cudaSuccess && ev) {
                    ctx.ready_event = static_cast<void*>(ev);
                }
            }
            if (ctx.ready_event &&
                cudaEventRecord(static_cast<cudaEvent_t>(ctx.ready_event), stream) == cudaSuccess) {
                ctx.event_pending = true;
                return;
            }
            // Fallback: guarantee nvjpegJpegState_t is idle before returning it to the pool.
            (void)cudaStreamSynchronize(stream);
            ctx.event_pending = false;
        }

        bool ensure_nvjpeg_state(DecodeContext& ctx) const {
            if (ctx.nvjpeg_state) {
                return true;
            }
            if (!nvjpeg_ready || !handle) {
                return false;
            }
            nvjpegJpegState_t st = nullptr;
            if (nvjpegJpegStateCreate(handle, &st) == NVJPEG_STATUS_SUCCESS && st) {
                ctx.nvjpeg_state = static_cast<void*>(st);
                return true;
            }
            return false;
        }
    };

    NvJpegDecoder::NvJpegDecoder(const Options& options)
        : impl_(std::make_unique<Impl>(options)) {}

    NvJpegDecoder::~NvJpegDecoder() = default;

    size_t NvJpegDecoder::live_count() {
        return live_decoder_count().load(std::memory_order_relaxed);
    }

    bool NvJpegDecoder::is_available() {
        static std::once_flag flag;
        static bool available = false;
        std::call_once(flag, [] { available = probe_nvjpeg_gpu_decode(); });
        return available;
    }

    std::string_view NvJpegDecoder::jpeg_decoder() {
        return is_available() ? "nvJPEG (GPU)" : "libjpeg-turbo (CPU)";
    }

    uint64_t NvJpegDecoder::nvjpeg_decode_count() const noexcept {
        return impl_ ? impl_->nvjpeg_count.load(std::memory_order_relaxed) : 0;
    }

    uint64_t NvJpegDecoder::fallback_decode_count() const noexcept {
        return impl_ ? impl_->fallback_count.load(std::memory_order_relaxed) : 0;
    }

    bool NvJpegDecoder::decode_jpeg_raw(const std::span<const uint8_t> jpeg_bytes,
                                        const bool grayscale,
                                        const bool prefer_planar_rgb,
                                        const DeviceU8AllocFn alloc,
                                        void* const alloc_user,
                                        RawJpegDecodeResult& out_info,
                                        std::string& out_error,
                                        const cudaStream_t stream) {
        out_info = {};
        if (!impl_) {
            out_error = "NvJpegDecoder is not initialized";
            return false;
        }
        if (jpeg_bytes.empty()) {
            out_error = "Empty JPEG buffer";
            return false;
        }
        if (!alloc) {
            out_error = "Missing device allocator callback";
            return false;
        }

        const ScopedCudaDevice dev_guard(impl_->device_id);
        if (!dev_guard.ok()) {
            out_error = dev_guard.error();
            return false;
        }

        struct ContextGuard {
            Impl* impl;
            DecodeContext* ctx;
            ~ContextGuard() { impl->release_context(ctx); }
        };
        DecodeContext* const ctx = impl_->acquire_context();
        const ContextGuard guard{impl_.get(), ctx};

        if (impl_->nvjpeg_ready) {
            std::lock_guard<std::mutex> lock(impl_->nvjpeg_mutex);
            if (impl_->ensure_nvjpeg_state(*ctx)) {
                int n_components = 0;
                nvjpegChromaSubsampling_t subsampling = NVJPEG_CSS_UNKNOWN;
                int widths[NVJPEG_MAX_COMPONENT]{};
                int heights[NVJPEG_MAX_COMPONENT]{};
                const nvjpegStatus_t info_st = nvjpegGetImageInfo(
                    impl_->handle, jpeg_bytes.data(), jpeg_bytes.size(),
                    &n_components, &subsampling, widths, heights);
                if (info_st == NVJPEG_STATUS_SUCCESS &&
                    widths[0] > 0 && heights[0] > 0 &&
                    (n_components == 1 || n_components == 3)) {
                    const int w = widths[0];
                    const int h = heights[0];
                    const int out_channels = grayscale ? 1 : 3;
                    const size_t plane_bytes = static_cast<size_t>(w) * static_cast<size_t>(h);
                    const size_t total_bytes = plane_bytes * static_cast<size_t>(out_channels);
                    uint8_t* const dev_ptr = alloc(alloc_user, total_bytes, stream);
                    if (!dev_ptr) {
                        out_error = "Device allocation failed for nvJPEG decode";
                        return false;
                    }

                    nvjpegImage_t nv_img{};
                    nvjpegOutputFormat_t output_fmt = NVJPEG_OUTPUT_RGBI;
                    bool planar = false;
                    if (grayscale) {
                        output_fmt = NVJPEG_OUTPUT_Y;
                        nv_img.channel[0] = dev_ptr;
                        nv_img.pitch[0] = static_cast<size_t>(w);
                    } else if (prefer_planar_rgb) {
                        output_fmt = NVJPEG_OUTPUT_RGB;
                        planar = true;
                        for (int c = 0; c < 3; ++c) {
                            nv_img.channel[c] = dev_ptr + static_cast<size_t>(c) * plane_bytes;
                            nv_img.pitch[c] = static_cast<size_t>(w);
                        }
                    } else {
                        output_fmt = NVJPEG_OUTPUT_RGBI;
                        nv_img.channel[0] = dev_ptr;
                        nv_img.pitch[0] = static_cast<size_t>(w) * 3;
                    }

                    const nvjpegStatus_t dec_st = nvjpegDecode(
                        impl_->handle, static_cast<nvjpegJpegState_t>(ctx->nvjpeg_state),
                        jpeg_bytes.data(), jpeg_bytes.size(),
                        output_fmt, &nv_img, stream);
                    // Track stream completion even on failure in case partial async work was enqueued.
                    impl_->mark_context_in_flight(*ctx, stream);
                    if (dec_st == NVJPEG_STATUS_SUCCESS) {
                        out_info.width = w;
                        out_info.height = h;
                        out_info.is_planar = planar;
                        out_info.used_nvjpeg = true;
                        impl_->nvjpeg_count.fetch_add(1, std::memory_order_relaxed);
                        return true;
                    }
                    out_error = "nvjpegDecode failed with status " + std::to_string(static_cast<int>(dec_st));
                } else {
                    out_error = "nvjpegGetImageInfo unsupported/failed with status " +
                                std::to_string(static_cast<int>(info_st));
                }
            }
        }

        if (!impl_->enable_fallback) {
            if (out_error.empty()) {
                out_error = "nvJPEG unavailable and CPU fallback disabled";
            }
            return false;
        }

        if (!ctx->tj_handle) {
            ctx->tj_handle = tjInitDecompress();
            if (!ctx->tj_handle) {
                out_error = "tjInitDecompress failed";
                return false;
            }
        }
        auto tj = static_cast<tjhandle>(ctx->tj_handle);

        int src_w = 0;
        int src_h = 0;
        int subsamp = 0;
        int colorspace = 0;
        if (tjDecompressHeader3(
                tj, jpeg_bytes.data(), static_cast<unsigned long>(jpeg_bytes.size()),
                &src_w, &src_h, &subsamp, &colorspace) != 0 ||
            src_w <= 0 || src_h <= 0) {
            out_error = std::string("libjpeg-turbo header error: ") + tjGetErrorStr2(tj);
            return false;
        }

        const int channels = grayscale ? 1 : 3;
        const size_t total_bytes =
            static_cast<size_t>(src_w) * static_cast<size_t>(src_h) * static_cast<size_t>(channels);
        ctx->host_buf.resize(total_bytes);
        if (tjDecompress2(
                tj, jpeg_bytes.data(), static_cast<unsigned long>(jpeg_bytes.size()),
                ctx->host_buf.data(), src_w, src_w * channels, src_h,
                grayscale ? TJPF_GRAY : TJPF_RGB, TJFLAG_ACCURATEDCT) != 0) {
            out_error = std::string("libjpeg-turbo decode error: ") + tjGetErrorStr2(tj);
            return false;
        }

        uint8_t* const dev_ptr = alloc(alloc_user, total_bytes, stream);
        if (!dev_ptr) {
            out_error = "Device allocation failed for libjpeg-turbo fallback";
            return false;
        }

        const cudaError_t copy_err = cudaMemcpyAsync(
            dev_ptr, ctx->host_buf.data(), total_bytes, cudaMemcpyHostToDevice, stream);
        if (copy_err != cudaSuccess) {
            out_error = std::string("cudaMemcpyAsync failed: ") + cudaGetErrorString(copy_err);
            return false;
        }
        // Pageable host staging buffer may be overwritten on the next call.
        const cudaError_t sync_err = cudaStreamSynchronize(stream);
        if (sync_err != cudaSuccess) {
            out_error = std::string("cudaStreamSynchronize failed: ") + cudaGetErrorString(sync_err);
            return false;
        }

        out_info.width = src_w;
        out_info.height = src_h;
        out_info.is_planar = false;
        out_info.used_nvjpeg = false;
        impl_->fallback_count.fetch_add(1, std::memory_order_relaxed);
        return true;
    }

} // namespace geosun::splat::io
