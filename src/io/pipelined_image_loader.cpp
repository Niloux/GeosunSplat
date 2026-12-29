/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "io/pipelined_image_loader.hpp"
#include "core/assert.hpp"
#include "core/checked_arithmetic.hpp"
#include "core/cuda_device.hpp"
#include "core/environment.hpp"
#include "core/cuda/lanczos_resize/lanczos_resize.hpp"
#include "core/cuda/mask_normalization.hpp"
#include "core/error_reporter.hpp"
#include "core/image_io.hpp"
#include "core/logger.hpp"
#include "core/memory_pressure.hpp"
#include "core/native_fs.hpp"
#include "core/path_utils.hpp"
#include "core/stb_file.hpp"
#include "core/supervision_map.hpp"
#include "core/tensor/internal/cuda_stream_context.hpp"
#include "core/tensor/internal/memory_pool.hpp"
#include "cuda/image_format_kernels.cuh"
#include "cuda/masked_image_fill.hpp"
#include "io/nvjpeg_decoder.hpp"

#include <cuda_runtime.h>
#include <stb_image.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <format>
#include <fstream>
#include <iomanip>
#include <limits>
#include <mutex>
#include <new>
#include <semaphore>
#include <sstream>
#include <tuple>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <malloc.h>
#include <windows.h>
#else
#include <csignal>
#include <unistd.h>
#endif
#ifdef __GLIBC__
#include <malloc.h>
#endif

namespace geosun::splat::io {

    namespace {
        using core::stb_file::stb_is_16_bit;
        using core::stb_file::stb_load;
        using core::stb_file::stb_load_16;

        // Run-local cache payload: processed float32 depth, with no normalization.
        constexpr std::array<uint8_t, 8> FLOAT_DEPTH_MAGIC{'L', 'F', 'D', 'E', 'P', 'T', 'H', 1};
        constexpr size_t FLOAT_DEPTH_HEADER_BYTES = 16;

        bool is_float_depth_cache(const std::vector<uint8_t>& bytes) {
            return bytes.size() >= FLOAT_DEPTH_HEADER_BYTES &&
                   std::memcmp(bytes.data(), FLOAT_DEPTH_MAGIC.data(), FLOAT_DEPTH_MAGIC.size()) == 0;
        }

        template <typename UploadFn>
        geosun::splat::core::Tensor decode_float_depth_cache(const std::vector<uint8_t>& bytes, cudaStream_t stream,
                                                             const UploadFn& upload_fn) {
            std::array<uint32_t, 2> dimensions{};
            std::memcpy(dimensions.data(), bytes.data() + FLOAT_DEPTH_MAGIC.size(), sizeof(dimensions));
            const auto [height, width] = dimensions;
            const uint64_t pixels = uint64_t(height) * width;
            const size_t payload_bytes = bytes.size() - FLOAT_DEPTH_HEADER_BYTES;
            if (height == 0 || width == 0 || payload_bytes % sizeof(float) != 0 || pixels != payload_bytes / sizeof(float)) {
                throw std::runtime_error("Invalid float depth cache dimensions");
            }
            return upload_fn(
                bytes.data() + FLOAT_DEPTH_HEADER_BYTES,
                payload_bytes,
                geosun::splat::core::TensorShape({size_t(height), size_t(width)}),
                geosun::splat::core::DataType::Float32,
                stream);
        }

        // Run-local cache payload: raw 16-bit depth samples [H,W] before float normalization.
        constexpr std::array<uint8_t, 8> U16_DEPTH_MAGIC{'L', 'F', 'D', 'E', 'P', '1', '6', 1};
        constexpr size_t RAW_U16_DEPTH_HEADER_BYTES = 16;

        bool is_u16_depth_cache(const std::vector<uint8_t>& bytes) {
            return bytes.size() >= RAW_U16_DEPTH_HEADER_BYTES &&
                   std::memcmp(bytes.data(), U16_DEPTH_MAGIC.data(), U16_DEPTH_MAGIC.size()) == 0;
        }

        std::vector<uint8_t> encode_u16_depth_cache_from_cpu(
            const uint16_t* const data,
            const uint32_t height,
            const uint32_t width) {
            const size_t payload_bytes = static_cast<size_t>(height) * static_cast<size_t>(width) * sizeof(uint16_t);
            std::vector<uint8_t> bytes(RAW_U16_DEPTH_HEADER_BYTES + payload_bytes);
            const std::array<uint32_t, 2> dimensions{height, width};
            std::memcpy(bytes.data(), U16_DEPTH_MAGIC.data(), U16_DEPTH_MAGIC.size());
            std::memcpy(bytes.data() + U16_DEPTH_MAGIC.size(), dimensions.data(), sizeof(dimensions));
            std::memcpy(bytes.data() + RAW_U16_DEPTH_HEADER_BYTES, data, payload_bytes);
            return bytes;
        }

        template <typename UploadFn>
        geosun::splat::core::Tensor decode_u16_depth_cache(const std::vector<uint8_t>& bytes, cudaStream_t stream,
                                                           const UploadFn& upload_fn) {
            std::array<uint32_t, 2> dimensions{};
            std::memcpy(dimensions.data(), bytes.data() + U16_DEPTH_MAGIC.size(), sizeof(dimensions));
            const auto [height, width] = dimensions;
            const uint64_t pixels = uint64_t(height) * width;
            const size_t payload_bytes = bytes.size() - RAW_U16_DEPTH_HEADER_BYTES;
            if (height == 0 || width == 0 || payload_bytes % sizeof(uint16_t) != 0 ||
                pixels != payload_bytes / sizeof(uint16_t)) {
                throw std::runtime_error("Invalid u16 depth cache dimensions");
            }
            const geosun::splat::core::TensorShape shape({size_t(height), size_t(width)});
            const geosun::splat::core::CUDAStreamGuard guard(stream);
            auto raw_u16 = upload_fn(
                bytes.data() + RAW_U16_DEPTH_HEADER_BYTES,
                payload_bytes,
                shape,
                geosun::splat::core::DataType::Float16,
                stream);
            auto depth = geosun::splat::core::Tensor::empty(
                shape, geosun::splat::core::Device::CUDA, geosun::splat::core::DataType::Float32);
            depth.set_stream(stream);
            cuda::launch_uint16_hwc_to_float32_hwc(
                reinterpret_cast<const uint16_t*>(raw_u16.data_ptr()),
                depth.ptr<float>(),
                size_t(height), size_t(width), 1, stream);
            return depth;
        }

        // Downloads a CUDA tensor on `stream` without touching Stream 0, waiting only on
        // an event recorded right after this transfer.
        geosun::splat::core::Tensor download_tensor_to_cpu_on_stream(
            const geosun::splat::core::Tensor& tensor,
            const cudaStream_t stream) {
            using namespace geosun::splat::core;
            const CUDAStreamGuard stream_guard(stream);
            const Tensor contig = tensor.contiguous();
            if (contig.device() == Device::CPU) {
                return contig;
            }
            if (!stream) {
                return contig.cpu();
            }
            auto cpu = contig.to(Device::CPU, stream);
            cudaEvent_t done = nullptr;
            if (cudaEventCreateWithFlags(&done, cudaEventDisableTiming) == cudaSuccess && done) {
                const cudaError_t rec_err = cudaEventRecord(done, stream);
                const cudaError_t sync_err = (rec_err == cudaSuccess) ? cudaEventSynchronize(done) : rec_err;
                (void)cudaEventDestroy(done);
                if (sync_err == cudaSuccess) {
                    return cpu;
                }
            }
            // Clear any non-fatal event API error before falling back to stream sync.
            (void)cudaGetLastError();
            if (const cudaError_t err = cudaStreamSynchronize(stream); err != cudaSuccess) {
                throw std::runtime_error(std::string("CUDA stream sync failed during cache readback: ") +
                                         cudaGetErrorString(err));
            }
            return cpu;
        }

        // Run-local cache payload: a decoded tensor kept as raw host bytes, so a cache hit is a
        // host-to-device copy instead of a decode. Header: magic, dtype, ndim, dims.
        constexpr std::array<uint8_t, 8> RAW_PIXEL_MAGIC{'L', 'F', 'R', 'A', 'W', 'P', 'X', 1};
        constexpr size_t RAW_PIXEL_HEADER_BYTES = 32;

        bool is_raw_pixel_cache(const std::vector<uint8_t>& bytes) {
            return bytes.size() >= RAW_PIXEL_HEADER_BYTES &&
                   std::memcmp(bytes.data(), RAW_PIXEL_MAGIC.data(), RAW_PIXEL_MAGIC.size()) == 0;
        }

        std::vector<uint8_t> encode_raw_pixel_cache(const geosun::splat::core::Tensor& tensor,
                                                    const cudaStream_t stream = nullptr) {
            if (tensor.ndim() < 1 || tensor.ndim() > 3)
                throw std::runtime_error("Raw pixel cache expects a 1-3D tensor");
            const auto cpu = download_tensor_to_cpu_on_stream(tensor, stream);
            std::vector<uint8_t> bytes(RAW_PIXEL_HEADER_BYTES + cpu.bytes(), 0);
            std::memcpy(bytes.data(), RAW_PIXEL_MAGIC.data(), RAW_PIXEL_MAGIC.size());
            bytes[8] = static_cast<uint8_t>(cpu.dtype());
            bytes[9] = static_cast<uint8_t>(cpu.ndim());
            for (size_t d = 0; d < cpu.ndim(); ++d) {
                const auto dim = static_cast<uint32_t>(cpu.shape()[d]);
                std::memcpy(bytes.data() + 12 + 4 * d, &dim, sizeof(dim));
            }
            std::memcpy(bytes.data() + RAW_PIXEL_HEADER_BYTES, cpu.data_ptr(), cpu.bytes());
            return bytes;
        }

        template <typename UploadFn>
        geosun::splat::core::Tensor decode_raw_pixel_cache(const std::vector<uint8_t>& bytes, cudaStream_t stream,
                                                           const UploadFn& upload_fn) {
            const auto dtype = static_cast<geosun::splat::core::DataType>(bytes[8]);
            const size_t ndim = bytes[9];
            if (ndim < 1 || ndim > 3)
                throw std::runtime_error("Invalid raw pixel cache rank");
            std::vector<size_t> dims(ndim);
            size_t elements = 1;
            for (size_t d = 0; d < ndim; ++d) {
                uint32_t dim = 0;
                std::memcpy(&dim, bytes.data() + 12 + 4 * d, sizeof(dim));
                dims[d] = dim;
                elements *= dim;
            }
            const size_t payload_bytes = bytes.size() - RAW_PIXEL_HEADER_BYTES;
            if (elements == 0 || payload_bytes != elements * geosun::splat::core::dtype_size(dtype))
                throw std::runtime_error("Invalid raw pixel cache size");
            return upload_fn(
                bytes.data() + RAW_PIXEL_HEADER_BYTES,
                payload_bytes,
                geosun::splat::core::TensorShape(dims),
                dtype,
                stream);
        }

        // Run-local cache payloads: a normal file's RGB samples [H,W,3] as read, before the prior
        // transform, raw. Float files keep float32; 8-bit files keep their bytes; 16-bit files use lossless zlib sidecar.
        constexpr std::array<uint8_t, 8> FLOAT_NORMAL_MAGIC{'L', 'F', 'N', 'O', 'R', 'M', 'F', 1};
        constexpr std::array<uint8_t, 8> U8_NORMAL_MAGIC{'L', 'F', 'N', 'O', 'R', 'M', '8', 1};
        constexpr std::array<uint8_t, 8> OCT16_NORMAL_MAGIC{'L', 'F', 'N', 'O', 'C', 'T', '1', '6'};
        constexpr size_t RAW_NORMAL_HEADER_BYTES = 16;

        std::vector<uint8_t> encode_oct16_normal_cache_from_cpu(
            const uint8_t* const planar_2hw,
            const uint32_t height,
            const uint32_t width) {
            const size_t payload_bytes = static_cast<size_t>(height) * static_cast<size_t>(width) * 2u;
            std::vector<uint8_t> bytes(RAW_NORMAL_HEADER_BYTES + payload_bytes);
            const std::array<uint32_t, 2> dimensions{height, width};
            std::memcpy(bytes.data(), OCT16_NORMAL_MAGIC.data(), OCT16_NORMAL_MAGIC.size());
            std::memcpy(bytes.data() + OCT16_NORMAL_MAGIC.size(), dimensions.data(), sizeof(dimensions));
            std::memcpy(bytes.data() + RAW_NORMAL_HEADER_BYTES, planar_2hw, payload_bytes);
            return bytes;
        }

        template <typename UploadFn>
        geosun::splat::core::Tensor decode_oct16_normal_cache(const std::vector<uint8_t>& bytes,
                                                              cudaStream_t stream,
                                                              const UploadFn& upload_fn) {
            std::array<uint32_t, 2> dimensions{};
            std::memcpy(dimensions.data(), bytes.data() + OCT16_NORMAL_MAGIC.size(), sizeof(dimensions));
            const auto [height, width] = dimensions;
            const size_t payload_bytes = bytes.size() - RAW_NORMAL_HEADER_BYTES;
            if (height == 0 || width == 0 || payload_bytes % 2u != 0 ||
                uint64_t(height) * width != payload_bytes / 2u) {
                throw std::runtime_error("Invalid Oct16 normal cache dimensions");
            }
            return upload_fn(
                bytes.data() + RAW_NORMAL_HEADER_BYTES,
                payload_bytes,
                geosun::splat::core::TensorShape({size_t{2}, size_t(height), size_t(width)}),
                geosun::splat::core::DataType::UInt8,
                stream);
        }

        template <typename UploadFn>
        geosun::splat::core::Tensor decode_supervision_depth_blob(const std::vector<uint8_t>& bytes,
                                                                  cudaStream_t stream,
                                                                  const UploadFn& upload_fn) {
            geosun::splat::core::SupervisionMapHeader hdr{};
            std::vector<uint16_t> depth_u16;
            std::string err;
            if (!geosun::splat::core::decode_supervision_depth_u16(
                    bytes.data(), bytes.size(), depth_u16, hdr, err)) {
                throw std::runtime_error("Failed to decode cached GSD depth: " + err);
            }
            const geosun::splat::core::TensorShape shape({size_t(hdr.height), size_t(hdr.width)});
            const geosun::splat::core::CUDAStreamGuard guard(stream);
            auto raw_u16 = upload_fn(
                depth_u16.data(),
                depth_u16.size() * sizeof(uint16_t),
                shape,
                geosun::splat::core::DataType::Float16,
                stream);
            auto depth = geosun::splat::core::Tensor::empty(
                shape, geosun::splat::core::Device::CUDA, geosun::splat::core::DataType::Float32);
            depth.set_stream(stream);
            cuda::launch_uint16_hwc_to_float32_hwc(
                reinterpret_cast<const uint16_t*>(raw_u16.data_ptr()),
                depth.ptr<float>(),
                size_t(hdr.height), size_t(hdr.width), 1, stream);
            return depth;
        }

        template <typename UploadFn>
        geosun::splat::core::Tensor decode_supervision_normal_blob(const std::vector<uint8_t>& bytes,
                                                                   cudaStream_t stream,
                                                                   const UploadFn& upload_fn) {
            geosun::splat::core::SupervisionMapHeader hdr{};
            std::vector<uint8_t> uv_planar;
            std::string err;
            if (!geosun::splat::core::decode_supervision_normal_oct16_planar(
                    bytes.data(), bytes.size(), uv_planar, hdr, err)) {
                throw std::runtime_error("Failed to decode cached GSN normal: " + err);
            }
            return upload_fn(
                uv_planar.data(),
                uv_planar.size(),
                geosun::splat::core::TensorShape({size_t{2}, size_t(hdr.height), size_t(hdr.width)}),
                geosun::splat::core::DataType::UInt8,
                stream);
        }

        std::vector<uint8_t> encode_u8_normal_cache_from_cpu(
            const uint8_t* const data,
            const uint32_t height,
            const uint32_t width) {
            const size_t payload_bytes = static_cast<size_t>(height) * static_cast<size_t>(width) * 3u;
            std::vector<uint8_t> bytes(RAW_NORMAL_HEADER_BYTES + payload_bytes);
            const std::array<uint32_t, 2> dimensions{height, width};
            std::memcpy(bytes.data(), U8_NORMAL_MAGIC.data(), U8_NORMAL_MAGIC.size());
            std::memcpy(bytes.data() + U8_NORMAL_MAGIC.size(), dimensions.data(), sizeof(dimensions));
            std::memcpy(bytes.data() + RAW_NORMAL_HEADER_BYTES, data, payload_bytes);
            return bytes;
        }

        bool is_raw_normal_cache(const std::vector<uint8_t>& bytes, const std::array<uint8_t, 8>& magic) {
            return bytes.size() >= RAW_NORMAL_HEADER_BYTES &&
                   std::memcmp(bytes.data(), magic.data(), magic.size()) == 0;
        }

        template <typename UploadFn>
        geosun::splat::core::Tensor decode_raw_normal_cache(const std::vector<uint8_t>& bytes,
                                                            const geosun::splat::core::DataType dtype,
                                                            cudaStream_t stream,
                                                            const UploadFn& upload_fn) {
            const size_t sample_bytes = dtype == geosun::splat::core::DataType::UInt8 ? 1 : sizeof(float);
            std::array<uint32_t, 2> dimensions{};
            std::memcpy(dimensions.data(), bytes.data() + U8_NORMAL_MAGIC.size(), sizeof(dimensions));
            const auto [height, width] = dimensions;
            const uint64_t samples = uint64_t(height) * width * 3;
            const size_t payload_bytes = bytes.size() - RAW_NORMAL_HEADER_BYTES;
            if (height == 0 || width == 0 || payload_bytes % sample_bytes != 0 || samples != payload_bytes / sample_bytes) {
                throw std::runtime_error("Invalid raw normal cache dimensions");
            }
            return upload_fn(
                bytes.data() + RAW_NORMAL_HEADER_BYTES,
                payload_bytes,
                geosun::splat::core::TensorShape({size_t(height), size_t(width), size_t{3}}),
                dtype,
                stream);
        }

        template <typename Item>
        cuda::NormalPriorTransform normal_prior_transform(const Item& item) {
            cuda::NormalPriorTransform transform;
            transform.srgb = item.normal_srgb;
            transform.flip_yz = item.normal_flip_yz;
            transform.world_to_camera = item.normal_transform_world_to_camera;
            std::copy(item.normal_world_to_camera.begin(), item.normal_world_to_camera.end(), transform.w2c);
            return transform;
        }

        constexpr double HOST_FREE_RAM_EVICTION_RATIO = 0.10;
        constexpr double HOST_FREE_RAM_RELIEF_HYSTERESIS_RATIO = 0.05;
        constexpr double HOST_FREE_RAM_REPROMOTE_HEADROOM_RATIO = 0.10;
        constexpr std::chrono::milliseconds HOST_MEMORY_CHECK_INTERVAL{500};

        void return_freed_heap_to_os() {
#ifdef __GLIBC__
            malloc_trim(0);
#elif defined(_WIN32)
            (void)_heapmin();
            (void)HeapCompact(GetProcessHeap(), 0);
#endif
        }
    } // namespace

    struct PipelinedImageLoader::DecodedFrameRing
        : std::enable_shared_from_this<PipelinedImageLoader::DecodedFrameRing> {
        struct Slot {
            geosun::splat::core::Tensor storage;
            cudaEvent_t ready_for_reuse = nullptr;
            bool has_pending_reuse_event = false;
            std::uint64_t released_seq = 0;
            bool in_use = false;
        };

        struct Lease final : DecodedFrameLease {
            geosun::splat::core::Tensor storage;
            geosun::splat::core::Tensor delivered_tensor;
            std::weak_ptr<DecodedFrameRing> owner;
            size_t index = 0;
            cudaStream_t decode_stream = nullptr;
            std::atomic<bool> has_consumer_stream{false};
            std::atomic<cudaStream_t> consumer_stream{nullptr};

            void bind_consumer_stream(const cudaStream_t stream) noexcept override {
                consumer_stream.store(stream, std::memory_order_release);
                has_consumer_stream.store(true, std::memory_order_release);
            }

            ~Lease() override {
                if (auto ring = owner.lock()) {
                    bool need_sync = has_consumer_stream.load(std::memory_order_acquire);
                    cudaStream_t sync_stream = consumer_stream.load(std::memory_order_acquire);
                    if (!need_sync && delivered_tensor.is_valid() &&
                        delivered_tensor.device() == geosun::splat::core::Device::CUDA) {
                        const cudaStream_t tensor_stream = delivered_tensor.stream();
                        if (tensor_stream != decode_stream) {
                            need_sync = true;
                            sync_stream = tensor_stream;
                        }
                    }
                    if (need_sync && sync_stream == decode_stream) {
                        need_sync = false;
                    }
                    ring->release(index, storage, need_sync, sync_stream);
                }
            }
        };

        explicit DecodedFrameRing(const size_t capacity, const std::atomic<bool>* running)
            : slots_(std::max<size_t>(1, capacity)),
              capacity_limit_(slots_.size()),
              running_(running) {}

        ~DecodedFrameRing() {
            destroy_events();
        }

        void destroy_events() noexcept {
            std::lock_guard<std::mutex> lock(mutex_);
            const bool cuda_ok = !geosun::splat::core::cuda_is_unavailable();
            for (auto& slot : slots_) {
                if (slot.ready_for_reuse != nullptr) {
                    if (cuda_ok) {
                        if (cudaEventDestroy(slot.ready_for_reuse) != cudaSuccess) {
                            (void)cudaGetLastError();
                        }
                    }
                    slot.ready_for_reuse = nullptr;
                }
                slot.has_pending_reuse_event = false;
            }
        }

        void release(const size_t index,
                     const geosun::splat::core::Tensor& storage,
                     const bool sync_consumer_stream,
                     const cudaStream_t consumer_stream) {
            std::lock_guard<std::mutex> lock(mutex_);
            if (index < slots_.size() && slots_[index].in_use) {
                auto& slot = slots_[index];
                const bool valid_consumer =
                    sync_consumer_stream &&
                    !geosun::splat::core::cuda_is_unavailable() &&
                    !geosun::splat::core::is_stream_retired(consumer_stream);
                // Record consumer_stream on the underlying pool block unconditionally so any
                // subsequent free path (capacity shrink, reclaim_idle, resize, teardown) bridges
                // consumer_stream even if the caller only bound the lease without set_stream().
                if (valid_consumer && storage.is_valid() &&
                    storage.device() == geosun::splat::core::Device::CUDA) {
                    storage.record_stream(consumer_stream);
                }
                if (index < capacity_limit_) {
                    slot.storage = storage;
                    slot.has_pending_reuse_event = false;
                    if (valid_consumer && !cancelled()) {
                        (void)geosun::splat::core::bind_active_cuda_device();
                        if (slot.ready_for_reuse == nullptr) {
                            if (cudaEventCreateWithFlags(&slot.ready_for_reuse, cudaEventDisableTiming) != cudaSuccess) {
                                (void)cudaGetLastError();
                                slot.ready_for_reuse = nullptr;
                            }
                        }
                        if (slot.ready_for_reuse != nullptr &&
                            cudaEventRecord(slot.ready_for_reuse, consumer_stream) == cudaSuccess) {
                            slot.has_pending_reuse_event = true;
                        } else {
                            (void)cudaGetLastError();
                            if (slot.ready_for_reuse != nullptr) {
                                if (cudaEventDestroy(slot.ready_for_reuse) != cudaSuccess) {
                                    (void)cudaGetLastError();
                                }
                                slot.ready_for_reuse = nullptr;
                            }
                            if (cudaStreamSynchronize(consumer_stream) != cudaSuccess) {
                                (void)cudaGetLastError();
                            }
                        }
                    }
                } else {
                    slot.storage = geosun::splat::core::Tensor();
                    slot.has_pending_reuse_event = false;
                }
                slot.released_seq = ++release_clock_;
                slot.in_use = false;
                if (live_count_ > 0)
                    --live_count_;
                cv_.notify_one();
            }
        }

        std::vector<std::shared_ptr<Lease>> acquire_batch(
            const size_t requested,
            const cudaStream_t decode_stream = nullptr) {
            std::unique_lock<std::mutex> lock(mutex_);
            while (running_ && running_->load(std::memory_order_acquire)) {
                const size_t count = std::min(requested, capacity_limit_);
                std::vector<size_t> free_indices;
                free_indices.reserve(capacity_limit_);
                for (size_t i = 0; i < capacity_limit_; ++i) {
                    if (!slots_[i].in_use) {
                        free_indices.push_back(i);
                    }
                }
                if (count > 0 && free_indices.size() >= count && live_count_ + count <= capacity_limit_) {
                    // Pick oldest-released slots first (FIFO) so their prior consumer-stream work
                    // is usually already complete before decode_stream waits on ready_for_reuse.
                    std::sort(free_indices.begin(), free_indices.end(), [this](const size_t a, const size_t b) {
                        return slots_[a].released_seq < slots_[b].released_seq;
                    });
                    std::vector<std::shared_ptr<Lease>> leases;
                    leases.reserve(count);
                    for (size_t i = 0; i < count; ++i) {
                        const size_t idx = free_indices[i];
                        auto& slot = slots_[idx];
                        if (slot.has_pending_reuse_event && slot.ready_for_reuse != nullptr) {
                            const cudaError_t wait_err =
                                cudaStreamWaitEvent(decode_stream, slot.ready_for_reuse, 0);
                            if (wait_err != cudaSuccess) {
                                (void)cudaGetLastError();
                                if (cudaEventSynchronize(slot.ready_for_reuse) != cudaSuccess) {
                                    (void)cudaGetLastError();
                                }
                            }
                            slot.has_pending_reuse_event = false;
                        }
                        slot.in_use = true;
                        ++live_count_;
                        auto lease = std::make_shared<Lease>();
                        lease->storage = slot.storage;
                        lease->owner = shared_from_this();
                        lease->index = idx;
                        lease->decode_stream = decode_stream;
                        leases.push_back(std::move(lease));
                    }
                    return leases;
                }
                cv_.wait(lock);
            }
            return {};
        }

        void set_capacity(const size_t capacity) {
            std::lock_guard<std::mutex> lock(mutex_);
            capacity_limit_ = std::clamp<size_t>(capacity, 1, slots_.size());
            for (size_t i = capacity_limit_; i < slots_.size(); ++i) {
                if (!slots_[i].in_use) {
                    slots_[i].storage = geosun::splat::core::Tensor();
                    slots_[i].has_pending_reuse_event = false;
                }
            }
            cv_.notify_all();
        }

        void cancel() { cv_.notify_all(); }

        [[nodiscard]] bool cancelled() const noexcept {
            return !running_ || !running_->load(std::memory_order_acquire);
        }

        void reclaim_idle() {
            std::lock_guard<std::mutex> lock(mutex_);
            for (auto& slot : slots_) {
                if (!slot.in_use) {
                    slot.storage = geosun::splat::core::Tensor();
                    slot.has_pending_reuse_event = false;
                }
            }
        }

        size_t storage_bytes() const {
            std::lock_guard<std::mutex> lock(mutex_);
            size_t total = 0;
            for (const auto& slot : slots_)
                total += slot.storage.bytes();
            return total;
        }

    private:
        std::vector<Slot> slots_;
        mutable std::mutex mutex_;
        std::condition_variable cv_;
        size_t live_count_ = 0;
        size_t capacity_limit_ = 1;
        std::uint64_t release_clock_ = 0;
        const std::atomic<bool>* running_ = nullptr;
    };

    namespace {

        constexpr int DEFAULT_DECODER_POOL_SIZE = 8;

    } // namespace

    namespace {

        // Cold workers scale with sidecar decode demand, and each nvJPEG context owns
        // its own lock-free GPU_HYBRID decoder (~82 MB scratch VRAM per active slot).
        // 4 concurrent slots deliver ~180+ img/s on 4:4:4 JPEGs while bounding VRAM.
        std::counting_semaphore<>& gpu_jpeg_decode_slots() {
            static std::counting_semaphore<> slots{4};
            return slots;
        }

        class GpuJpegSlotGuard {
        public:
            GpuJpegSlotGuard() { gpu_jpeg_decode_slots().acquire(); }
            ~GpuJpegSlotGuard() { gpu_jpeg_decode_slots().release(); }
            GpuJpegSlotGuard(const GpuJpegSlotGuard&) = delete;
            GpuJpegSlotGuard& operator=(const GpuJpegSlotGuard&) = delete;
        };

        [[nodiscard]] size_t tensor_reserved_bytes(const geosun::splat::core::Tensor& tensor) {
            if (!tensor.is_valid()) {
                return 0;
            }

            if (tensor.capacity() == 0 || tensor.ndim() == 0) {
                return tensor.bytes();
            }

            size_t row_elems = 1;
            if (tensor.ndim() > 1) {
                for (size_t dim = 1; dim < tensor.ndim(); ++dim) {
                    row_elems *= tensor.shape()[dim];
                }
            }

            return tensor.capacity() * row_elems * geosun::splat::core::dtype_size(tensor.dtype());
        }

        void subtract_clamped(std::atomic<size_t>& value, const size_t amount) {
            if (amount == 0) {
                return;
            }

            auto current = value.load(std::memory_order_relaxed);
            while (current > 0) {
                const size_t next = current > amount ? current - amount : 0;
                if (value.compare_exchange_weak(
                        current, next, std::memory_order_acq_rel, std::memory_order_relaxed)) {
                    return;
                }
            }
        }

        [[nodiscard]] std::string legacy_message_from(const geosun::splat::Error& error) {
            return error.user_message().empty() ? std::string(error.detail())
                                                : std::string(error.user_message());
        }

        struct JpegDecoderCacheEntry {
            std::shared_ptr<NvJpegDecoder> instance;
            size_t owner_count = 0;
        };

        [[nodiscard]] size_t normalize_decoder_pool_size(size_t decoder_pool_size) {
            return decoder_pool_size > 0 ? decoder_pool_size : DEFAULT_DECODER_POOL_SIZE;
        }

        std::filesystem::path get_temp_folder() {
#ifdef _WIN32
            if (const auto temp = core::environment::value("TEMP"); temp && !temp->empty()) {
                return core::utf8_to_path(*temp);
            }
            if (const auto temp = core::environment::value("TMP"); temp && !temp->empty()) {
                return core::utf8_to_path(*temp);
            }
            return std::filesystem::path("C:/Temp");
#else
            if (const auto temp = core::environment::value("TMPDIR"); temp && !temp->empty()) {
                return std::filesystem::path(*temp);
            }
            return std::filesystem::path("/tmp");
#endif
        }

        [[nodiscard]] std::uint64_t current_process_id() {
#ifdef _WIN32
            return static_cast<std::uint64_t>(GetCurrentProcessId());
#else
            return static_cast<std::uint64_t>(getpid());
#endif
        }

        [[nodiscard]] bool process_is_alive(const std::uint64_t pid) {
#ifdef _WIN32
            HANDLE handle = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, FALSE, static_cast<DWORD>(pid));
            if (!handle)
                return false;
            DWORD exit_code = 0;
            const bool alive = GetExitCodeProcess(handle, &exit_code) && exit_code == STILL_ACTIVE;
            CloseHandle(handle);
            return alive;
#else
            return kill(static_cast<pid_t>(pid), 0) == 0 || errno == EPERM;
#endif
        }

        [[nodiscard]] std::filesystem::path run_spill_base() {
            return get_temp_folder() / "GeosunSplat" / "pipeline_runs";
        }

        void remove_stale_run_spill_directories(const std::filesystem::path& base) {
            std::error_code ec;
            if (base.empty() || !geosun::splat::core::native_fs::is_directory(base, ec) || ec)
                return;

            constexpr std::string_view prefix = "ppl_run_";
            for (const auto& entry : std::filesystem::directory_iterator(geosun::splat::core::native_fs::traversal_path(base), ec)) {
                if (ec)
                    break;
                if (!entry.is_directory(ec) || ec) {
                    ec.clear();
                    continue;
                }
                const auto name = geosun::splat::core::path_to_utf8(entry.path().filename());
                if (!name.starts_with(prefix))
                    continue;

                const auto pid_start = prefix.size();
                const auto pid_end = name.find('_', pid_start);
                std::uint64_t pid = 0;
                const auto parse_end = pid_end == std::string::npos ? name.size() : pid_end;
                const auto [ptr, parse_ec] = std::from_chars(
                    name.data() + pid_start, name.data() + parse_end, pid);
                const bool parsed = parse_ec == std::errc{} && ptr == name.data() + parse_end;
                if (parsed && process_is_alive(pid))
                    continue;

                std::error_code remove_ec;
                geosun::splat::core::native_fs::remove_all(entry.path(), remove_ec);
                if (remove_ec) {
                    LOG_WARN("[PipelinedImageLoader] Failed to remove stale run spill {}: {}",
                             geosun::splat::core::path_to_utf8(geosun::splat::core::native_fs::entry_path(base, entry.path())),
                             remove_ec.message());
                }
            }
        }

        std::mutex& get_jpeg_decoder_mutex() {
            static std::mutex mtx;
            return mtx;
        }

        std::unordered_map<size_t, JpegDecoderCacheEntry>& get_jpeg_decoder_cache() {
            static std::unordered_map<size_t, JpegDecoderCacheEntry> instances;
            return instances;
        }

        std::shared_ptr<NvJpegDecoder> acquire_jpeg_decoder(size_t decoder_pool_size,
                                                            const bool create_eagerly = false) {
            std::lock_guard<std::mutex> lock(get_jpeg_decoder_mutex());
            auto& instances = get_jpeg_decoder_cache();
            const size_t requested_pool_size = normalize_decoder_pool_size(decoder_pool_size);

            if (auto it = instances.find(requested_pool_size);
                it != instances.end() && it->second.instance) {
                return it->second.instance;
            }

            auto instance = [&requested_pool_size, create_eagerly] {
                NvJpegDecoder::Options opts;
                opts.device_id = geosun::splat::core::active_cuda_device();
                opts.decoder_pool_size = requested_pool_size;
                opts.enable_fallback = true;
                opts.create_eagerly = create_eagerly;
                return std::make_shared<NvJpegDecoder>(opts);
            }();

            instances[requested_pool_size].instance = instance;
            return instance;
        }

        void retain_jpeg_decoder_cache(size_t decoder_pool_size) {
            std::lock_guard<std::mutex> lock(get_jpeg_decoder_mutex());
            ++get_jpeg_decoder_cache()[normalize_decoder_pool_size(decoder_pool_size)].owner_count;
        }

        void release_jpeg_decoder_cache(size_t decoder_pool_size) {
            std::shared_ptr<NvJpegDecoder> released_instance;

            {
                std::lock_guard<std::mutex> lock(get_jpeg_decoder_mutex());
                auto& instances = get_jpeg_decoder_cache();
                const size_t requested_pool_size = normalize_decoder_pool_size(decoder_pool_size);
                const auto it = instances.find(requested_pool_size);
                if (it == instances.end() || it->second.owner_count == 0)
                    return;

                auto& entry = it->second;
                --entry.owner_count;
                if (entry.owner_count == 0) {
                    released_instance = std::move(entry.instance);
                    instances.erase(it);
                }
            }

            // Drop the cache's last reference outside the mutex so teardown does not block other callers.
            released_instance.reset();
        }

        bool is_gpu_jpeg_decoder_available() {
            static std::once_flag flag;
            static bool available = false;
            std::call_once(flag, [] { available = NvJpegDecoder::is_available(); });
            return available;
        }

        [[nodiscard]] bool load_params_need_processing(const LoadParams& params) {
            return params.resize_factor > 1 || params.max_width > 0;
        }

        [[nodiscard]] bool decodes_float(const std::filesystem::path& path, const LoadParams& params) {
            return params.decode_float && geosun::splat::core::image_quantization_step(path) == 0.0f;
        }

        void convert_float_hwc_to_rgb(
            float*& data, const int width, const int height, int& channels) {
            if (channels == 3)
                return;
            if (channels < 1 || channels > 4)
                throw std::runtime_error("Unsupported image channel count");

            const size_t pixels = static_cast<size_t>(width) * height;
            auto* rgb = static_cast<float*>(std::malloc(pixels * 3 * sizeof(float)));
            if (!rgb) {
                geosun::splat::core::free_image_float(data);
                data = nullptr;
                throw std::bad_alloc();
            }
            for (size_t pixel = 0; pixel < pixels; ++pixel) {
                const size_t source = pixel * channels;
                const float red = data[source];
                const float green = channels >= 3 ? data[source + 1] : red;
                const float blue = channels >= 3 ? data[source + 2] : red;
                rgb[pixel * 3] = red;
                rgb[pixel * 3 + 1] = green;
                rgb[pixel * 3 + 2] = blue;
            }
            geosun::splat::core::free_image_float(data);
            data = rgb;
            channels = 3;
        }

        geosun::splat::core::Tensor process_mask(geosun::splat::core::Tensor mask, const float threshold) {
            if (!mask.is_valid())
                return {};
            if (mask.dtype() == geosun::splat::core::DataType::UInt8)
                mask = geosun::splat::core::cuda::normalize_mask_bytes(mask);
            else if (mask.dtype() == geosun::splat::core::DataType::Bool)
                mask = mask.to(geosun::splat::core::DataType::Float32);
            mask = mask.clamp(0.0f, 1.0f);
            if (threshold > 0.0f)
                mask = geosun::splat::core::cuda::threshold_mask(mask, threshold).to(geosun::splat::core::DataType::Float32);
            return mask.contiguous();
        }

        [[nodiscard]] bool is_jpeg_file_signature(const std::filesystem::path& path) {
            std::ifstream file;
            if (!geosun::splat::core::open_file_for_read(path, std::ios::binary, file))
                return false;

            std::array<uint8_t, 3> signature{};
            if (!file.read(reinterpret_cast<char*>(signature.data()),
                           static_cast<std::streamsize>(signature.size()))) {
                return false;
            }

            return signature[0] == 0xFF && signature[1] == 0xD8 && signature[2] == 0xFF;
        }

        [[nodiscard]] bool is_regular_file_no_throw(const std::filesystem::path& path) {
            if (path.empty()) {
                return false;
            }
            std::error_code ec;
            const bool exists = geosun::splat::core::native_fs::exists(path, ec);
            if (ec || !exists) {
                return false;
            }
            const bool regular = geosun::splat::core::native_fs::is_regular_file(path, ec);
            return !ec && regular;
        }

        [[nodiscard]] std::string describe_current_exception(const char* fallback) {
            try {
                throw;
            } catch (const std::exception& e) {
                return e.what();
            } catch (...) {
                return fallback;
            }
        }

        [[nodiscard]] bool is_host_oom_exception(std::exception_ptr ex) noexcept {
            if (!ex) {
                return false;
            }
            try {
                std::rethrow_exception(ex);
            } catch (const std::bad_alloc&) {
                return true;
            } catch (const geosun::splat::core::MemoryAllocationError& e) {
                const auto domain = e.failure().domain;
                return domain == geosun::splat::core::MemoryDomain::PageableHost ||
                       domain == geosun::splat::core::MemoryDomain::PinnedHost;
            } catch (const std::exception& e) {
                const std::string_view msg = e.what();
                return msg.find("of CPU memory") != std::string_view::npos ||
                       msg.find("of pinned memory") != std::string_view::npos ||
                       msg.find("bad allocation") != std::string_view::npos;
            } catch (...) {
                return false;
            }
        }

        [[nodiscard]] bool is_any_oom_exception(std::exception_ptr ex) noexcept {
            if (is_host_oom_exception(ex)) {
                return true;
            }
            if (!ex) {
                return false;
            }
            try {
                std::rethrow_exception(ex);
            } catch (const geosun::splat::core::MemoryAllocationError&) {
                return true;
            } catch (const std::exception& e) {
                const std::string_view msg = e.what();
                return msg.find("out of memory") != std::string_view::npos ||
                       msg.find("Out of memory") != std::string_view::npos;
            } catch (...) {
                return false;
            }
        }

        [[nodiscard]] geosun::splat::core::Tensor decode_cached_rgb_tensor(
            const std::shared_ptr<NvJpegDecoder>& decoder,
            const std::shared_ptr<std::vector<uint8_t>>& jpeg_data,
            const LoadParams& params,
            const bool apply_processing) {
            auto tensor = decoder->load_image_from_memory_gpu(
                *jpeg_data,
                apply_processing ? params.resize_factor : 1,
                apply_processing ? params.max_width : 0,
                params.cuda_stream,
                DecodeFormat::RGB,
                params.output_uint8);
            if (!tensor.is_valid() || tensor.numel() == 0)
                return {};

            return tensor;
        }

        std::tuple<uint8_t*, int, int> load_grayscale_stb(const std::filesystem::path& path) {
            int w, h, c;
            uint8_t* const data = stb_load(path, &w, &h, &c, 1);
            return {data, w, h};
        }

        void synchronize_async_upload_before_free(cudaStream_t stream, const char* context) {
            // A null stream means the legacy default stream. Synchronizing it
            // here would impose a device-wide barrier on unrelated callers.
            if (!stream) {
                return;
            }
            if (const cudaError_t err = cudaStreamSynchronize(stream); err != cudaSuccess) {
                throw std::runtime_error(
                    std::string(context) + " upload sync failed: " + cudaGetErrorString(err));
            }
        }

        // Process-wide pinned upload staging budget shared across concurrent train/val loaders
        // so WDDM pinned memory stays bounded by kMaxTotalPinnedUploadBytes.
        std::atomic<size_t> g_total_pinned_upload_bytes{0};

        void release_global_pinned_upload_bytes(const size_t bytes) noexcept {
            if (bytes == 0) {
                return;
            }
            size_t cur = g_total_pinned_upload_bytes.load(std::memory_order_relaxed);
            while (true) {
                const size_t next = (cur >= bytes) ? (cur - bytes) : 0u;
                if (g_total_pinned_upload_bytes.compare_exchange_weak(
                        cur, next, std::memory_order_acq_rel, std::memory_order_relaxed)) {
                    return;
                }
            }
        }

        [[nodiscard]] bool try_reserve_global_pinned_upload_bytes(
            const size_t bytes,
            const size_t budget) noexcept {
            if (bytes == 0) {
                return true;
            }
            if (bytes > budget) {
                return false;
            }
            size_t cur = g_total_pinned_upload_bytes.load(std::memory_order_relaxed);
            while (cur <= budget - bytes) {
                if (g_total_pinned_upload_bytes.compare_exchange_weak(
                        cur, cur + bytes, std::memory_order_acq_rel, std::memory_order_relaxed)) {
                    return true;
                }
            }
            return false;
        }

    } // namespace

    bool PipelinedImageLoader::use_gpu_jpeg_decoder() const {
        return config_.use_gpu_jpeg_decode && is_gpu_jpeg_decoder_available();
    }

    PipelinedImageLoader::PipelinedImageLoader(PipelinedLoaderConfig config)
        : config_(std::move(config)),
          output_queue_(std::max<size_t>(1, config_.output_queue_size)) {

        cleanup_stale_run_spill_directories();
        config_.jpeg_batch_size = std::clamp<size_t>(config_.jpeg_batch_size, 1, 12);
        if (config_.decode_frame_ring_capacity == 0) {
            config_.decode_frame_ring_capacity = DECODE_FRAME_RING_CAPACITY;
        }
        config_.decode_frame_ring_capacity = std::clamp<size_t>(
            config_.decode_frame_ring_capacity, 4, DECODE_FRAME_RING_CAPACITY);
        if (config_.max_cache_bytes == 0) {
            const size_t total_ram = get_total_physical_memory();
            constexpr size_t kLowRamThresholdBytes = 40ull * 1024ull * 1024ull * 1024ull;
            constexpr size_t kLowRamImageCacheCapBytes = 6ull * 1024ull * 1024ull * 1024ull;
            if (total_ram > 0 && total_ram <= kLowRamThresholdBytes) {
                // Keep 32 GB Windows systems safely under pagefile pressure while preserving
                // hot-image caching and disk spill for large multi-thousand-view scenes.
                config_.max_cache_bytes = std::min(
                    kLowRamImageCacheCapBytes,
                    static_cast<size_t>(static_cast<double>(total_ram) * 0.25));
            } else {
                config_.max_cache_bytes = static_cast<size_t>(
                    static_cast<double>(total_ram) * 0.55);
            }
        }
        raw_cache_budget_bytes_ = std::min(
            config_.max_cache_bytes,
            static_cast<size_t>(static_cast<double>(get_total_physical_memory()) *
                                std::clamp(config_.raw_cache_memory_ratio, 0.0f, 0.9f)));
        {
            std::lock_guard<std::mutex> lock(adaptive_mutex_);
            adaptive_max_target_ = config_.decode_frame_ring_capacity - 2;
            adaptive_target_ = std::clamp<size_t>(
                config_.prefetch_count, 2, adaptive_max_target_);
        }

        ledger_.reserve(std::max(config_.prefetch_count, config_.output_queue_size) * 2);

        const bool gpu_jpeg_available = use_gpu_jpeg_decoder();

        {
            const auto base = config_.spill_base_dir.empty() ? run_spill_base() : config_.spill_base_dir;
            if (!config_.spill_base_dir.empty()) {
                remove_stale_run_spill_directories(base);
                spill_base_folder_ = config_.spill_base_dir;
            }
            std::error_code ec;
            geosun::splat::core::native_fs::create_directories(base, ec);
            if (!ec) {
                run_spill_folder_ = base /
                                    ("ppl_run_" + std::to_string(current_process_id()) + "_" +
                                     std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
                geosun::splat::core::native_fs::create_directories(run_spill_folder_, ec);
            }
            if (ec) {
                LOG_WARN("[PipelinedImageLoader] Run spill folder creation failed: {}", ec.message());
                run_spill_folder_.clear();
            }
        }

        running_ = true;
        decoded_frame_ring_ = std::make_shared<DecodedFrameRing>(
            config_.decode_frame_ring_capacity, &running_);
        decoded_frame_ring_->set_capacity(adaptive_target_ + 2);
        if (gpu_jpeg_available) {
            decode_hwc_workspace_.resize(config_.jpeg_batch_size);
        }

        for (size_t i = 0; i < config_.io_threads; ++i) {
            io_threads_.emplace_back([this] { prefetch_thread_func(); });
        }

        int least_prio = 0, greatest_prio = 0;
        const bool have_prio = (cudaDeviceGetStreamPriorityRange(&least_prio, &greatest_prio) == cudaSuccess);

        if (gpu_jpeg_available) {
            // High-priority non-blocking stream so brief decode/sidecar conversion kernels preempt
            // heavy training kernels and immediately unblock subsequent async HtoD transfers.
            const cudaError_t err =
                have_prio ? cudaStreamCreateWithPriority(&decode_stream_, cudaStreamNonBlocking, greatest_prio)
                          : cudaStreamCreateWithFlags(&decode_stream_, cudaStreamNonBlocking);
            if (err != cudaSuccess) {
                LOG_WARN("[PipelinedImageLoader] decode stream creation failed ({}), GPU decode falls back to default stream", cudaGetErrorString(err));
                decode_stream_ = nullptr;
            }
            gpu_decode_thread_ = std::thread([this] { gpu_batch_decode_thread_func(); });
        }

        if (config_.cold_process_threads > 0) {
            // Share one high-priority non-blocking upload stream across cold workers so CPU
            // decoding stays fully parallel while cudaMemPool keeps a single
            // stream-ordered free-list instead of fragmenting chunks per worker.
            const cudaError_t err =
                have_prio ? cudaStreamCreateWithPriority(&sidecar_stream_, cudaStreamNonBlocking, greatest_prio)
                          : cudaStreamCreateWithFlags(&sidecar_stream_, cudaStreamNonBlocking);
            if (err != cudaSuccess) {
                LOG_WARN("[PipelinedImageLoader] sidecar stream creation failed ({}), sidecars fall back to default stream",
                         cudaGetErrorString(err));
                sidecar_stream_ = nullptr;
            }
            for (size_t i = 0; i < config_.cold_process_threads; ++i) {
                cold_process_threads_.emplace_back([this] { cold_process_thread_func(); });
            }
        }

        if (gpu_jpeg_available) {
            retain_jpeg_decoder_cache(config_.decoder_pool_size);
            jpeg_decoder_retained_ = true;
        }
    }

    PipelinedImageLoader::~PipelinedImageLoader() {
        shutdown();
    }

    void PipelinedImageLoader::shutdown() {
        if (!running_.exchange(false))
            return;

        if (decoded_frame_ring_)
            decoded_frame_ring_->cancel();

        prefetch_queue_.signal_shutdown();
        hot_queue_.signal_shutdown();
        cold_queue_.signal_shutdown();
        output_queue_.signal_shutdown();

        for (auto& t : io_threads_) {
            if (t.joinable())
                t.join();
        }
        if (gpu_decode_thread_.joinable()) {
            gpu_decode_thread_.join();
        }
        for (auto& t : cold_process_threads_) {
            if (t.joinable())
                t.join();
        }

        // Queue and pairing entries may own tensors homed on decode_stream_.
        // Retire them while that stream is still valid; member destruction is
        // too late because shutdown destroys the stream first.
        clear();

        cudaDeviceSynchronize();
        if (decoded_frame_ring_) {
            decoded_frame_ring_->destroy_events();
        }
        release_pinned_upload_slots();
        if (decode_stream_) {
            geosun::splat::core::CudaMemoryPool::instance().release_stream(decode_stream_);
            cudaStreamDestroy(decode_stream_);
            decode_stream_ = nullptr;
        }
        if (sidecar_stream_) {
            geosun::splat::core::CudaMemoryPool::instance().release_stream(sidecar_stream_);
            cudaStreamDestroy(sidecar_stream_);
            sidecar_stream_ = nullptr;
        }
        if (jpeg_decoder_retained_) {
            release_jpeg_decoder_cache(config_.decoder_pool_size);
            jpeg_decoder_retained_ = false;
        }
        cleanup_run_spill_directory();
    }

    void PipelinedImageLoader::prefetch(const std::vector<ImageRequest>& requests) {
        for (const auto& req : requests) {
            if (!running_.load(std::memory_order_acquire)) {
                return;
            }
            std::uint64_t accepted_generation = 0;
            {
                std::lock_guard<std::mutex> lock(pending_pairs_mutex_);
                if (!running_.load(std::memory_order_acquire)) {
                    return;
                }
                auto [it, inserted] = pending_pairs_.try_emplace(req.sequence_id);
                if (!inserted) {
                    continue;
                }
                it->second.primary_path = req.path;
                accepted_generation = loader_generation_.load(std::memory_order_relaxed);
                it->second.loader_generation = accepted_generation;
                it->second.mask_expected = req.mask_path.has_value() || req.extract_alpha_as_mask;
                it->second.depth_expected = req.depth_path.has_value();
                it->second.normal_expected = req.normal_path.has_value();
                it->second.prior_target_width = req.aux_target_width;
                it->second.prior_target_height = req.aux_target_height;
                it->second.depth_own_size = req.depth_own_size;
                it->second.normal_own_size = req.normal_own_size;
                accepted_sequences_.fetch_add(1, std::memory_order_relaxed);
                in_flight_.fetch_add(1, std::memory_order_acq_rel);
            }
            ImageRequest accepted_request = req;
            accepted_request.loader_generation = accepted_generation;
            (void)prefetch_queue_.push(std::move(accepted_request));
        }
    }

    void PipelinedImageLoader::prefetch(size_t sequence_id, const std::filesystem::path& path, const LoadParams& params) {
        if (!running_.load(std::memory_order_acquire)) {
            return;
        }
        ImageRequest request;
        request.sequence_id = sequence_id;
        request.loader_generation = loader_generation_.load(std::memory_order_relaxed);
        request.path = path;
        request.params = params;
        {
            std::lock_guard<std::mutex> lock(pending_pairs_mutex_);
            if (!running_.load(std::memory_order_acquire)) {
                return;
            }
            const auto [it, inserted] = pending_pairs_.try_emplace(sequence_id);
            if (!inserted) {
                return;
            }
            it->second.primary_path = path;
            it->second.loader_generation = request.loader_generation;
            accepted_sequences_.fetch_add(1, std::memory_order_relaxed);
            in_flight_.fetch_add(1, std::memory_order_acq_rel);
        }
        (void)prefetch_queue_.push(std::move(request));
    }

    void PipelinedImageLoader::canonicalize(const std::vector<ImageRequest>& requests) {
        constexpr size_t CHUNK_SIZE = 32;
        for (size_t offset = 0; offset < requests.size(); offset += CHUNK_SIZE) {
            const size_t count = std::min(CHUNK_SIZE, requests.size() - offset);
            std::vector<ImageRequest> chunk;
            chunk.reserve(count);
            chunk.insert(chunk.end(), requests.begin() + static_cast<std::ptrdiff_t>(offset),
                         requests.begin() + static_cast<std::ptrdiff_t>(offset + count));
            prefetch(chunk);

            for (size_t i = 0; i < count; ++i) {
                auto completion = get_completion();
                if (!completion) {
                    throw std::runtime_error(legacy_message_from(completion.error()));
                }
                if (!completion->outcome) {
                    throw std::runtime_error(legacy_message_from(completion->outcome.error()));
                }
                // Destroying the completion here releases decoded GPU payloads;
                // only the final encoded run-cache/spill representation remains.
            }
        }
    }

    ReadyImage PipelinedImageLoader::get() {
        auto completion = get_completion();
        if (!completion) {
            throw std::runtime_error(legacy_message_from(completion.error()));
        }
        if (!completion->outcome) {
            throw std::runtime_error(legacy_message_from(completion->outcome.error()));
        }
        return std::move(*completion->outcome);
    }

    std::optional<ReadyImage> PipelinedImageLoader::try_get() {
        auto completion = try_get_completion();
        if (!completion) {
            return std::nullopt;
        }
        if (!completion->outcome) {
            throw std::runtime_error(legacy_message_from(completion->outcome.error()));
        }
        return std::move(*completion->outcome);
    }

    std::optional<ReadyImage> PipelinedImageLoader::try_get_for(std::chrono::milliseconds timeout) {
        auto completion = try_get_completion_for(timeout);
        if (!completion) {
            return std::nullopt;
        }
        if (!completion->outcome) {
            throw std::runtime_error(legacy_message_from(completion->outcome.error()));
        }
        return std::move(*completion->outcome);
    }

    std::optional<LoaderCompletion> PipelinedImageLoader::take_completion(
        const std::uint64_t sequence_id) {
        std::lock_guard<std::mutex> lock(ledger_mutex_);
        const auto it = ledger_.find(sequence_id);
        if (it == ledger_.end()) {
            return std::nullopt;
        }
        LoaderCompletion completion = std::move(it->second);
        ledger_.erase(it);
        if (completion.outcome) {
            release_output_ready_bytes(*completion.outcome);
        }
        subtract_clamped(in_flight_, 1);
        return completion;
    }

    geosun::splat::Result<LoaderCompletion> PipelinedImageLoader::get_completion() {
        try {
            for (;;) {
                const auto sequence_id = output_queue_.pop();
                if (auto completion = take_completion(sequence_id)) {
                    return std::move(*completion);
                }
                // clear() wakes workers blocked on a full output queue; their
                // old-generation tokens land after the ledger was emptied. Skip them.
                if (loader_generation_.load(std::memory_order_acquire) > 0) {
                    continue;
                }
                break;
            }
            return geosun::splat::make_error(geosun::splat::ErrorInit{
                .code = geosun::splat::ErrorCode::Internal,
                .domain = geosun::splat::ErrorDomain::IO,
                .detail = "PipelinedImageLoader completion token had no ledger entry",
                .detection = LFS_SOURCE_SITE_CURRENT(),
            });
        } catch (const std::runtime_error&) {
            return geosun::splat::make_error(geosun::splat::ErrorInit{
                .code = geosun::splat::ErrorCode::Cancelled,
                .domain = geosun::splat::ErrorDomain::IO,
                .severity = geosun::splat::Severity::Warning,
                .detail = "PipelinedImageLoader shut down while waiting for a completion",
                .detection = LFS_SOURCE_SITE_CURRENT(),
            });
        }
    }

    std::optional<LoaderCompletion> PipelinedImageLoader::try_get_completion() {
        while (const auto sequence_id = output_queue_.try_pop()) {
            if (auto completion = take_completion(*sequence_id)) {
                return completion;
            }
        }
        return std::nullopt;
    }

    std::optional<LoaderCompletion> PipelinedImageLoader::try_get_completion_for(
        const std::chrono::milliseconds timeout) {
        const auto deadline = std::chrono::steady_clock::now() + timeout;
        while (const auto sequence_id = output_queue_.try_pop_for(
                   std::max(std::chrono::milliseconds(0),
                            std::chrono::duration_cast<std::chrono::milliseconds>(
                                deadline - std::chrono::steady_clock::now())))) {
            if (auto completion = take_completion(*sequence_id)) {
                return completion;
            }
        }
        return std::nullopt;
    }

    size_t PipelinedImageLoader::ready_count() const {
        return output_queue_.size();
    }

    size_t PipelinedImageLoader::in_flight_count() const {
        return in_flight_.load();
    }

    size_t PipelinedImageLoader::adaptive_prefetch_target() const {
        std::lock_guard<std::mutex> lock(adaptive_mutex_);
        return adaptive_target_;
    }

    void PipelinedImageLoader::record_decode_latency(const double decode_ms) {
        if (decode_ms <= 0.0)
            return;
        constexpr double alpha = 0.2;
        std::lock_guard<std::mutex> lock(adaptive_mutex_);
        decode_latency_ema_ms_ = decode_latency_ema_ms_ <= 0.0
                                     ? decode_ms
                                     : (1.0 - alpha) * decode_latency_ema_ms_ + alpha * decode_ms;
    }

    void PipelinedImageLoader::observe_training_iteration(const double train_ms,
                                                          const double dl_wait_ms,
                                                          const std::size_t iter) {
        if (train_ms <= 0.0)
            return;
        constexpr double alpha = 0.2;
        std::lock_guard<std::mutex> lock(adaptive_mutex_);
        train_latency_ema_ms_ = train_latency_ema_ms_ <= 0.0
                                    ? train_ms
                                    : (1.0 - alpha) * train_latency_ema_ms_ + alpha * train_ms;
        adaptive_wait_sum_ms_ += std::max(0.0, dl_wait_ms);
        ++adaptive_wait_samples_;
        adaptive_occupancy_ = in_flight_.load(std::memory_order_relaxed);
        if (iter % 64 != 0)
            return;

        const double window_dl_wait_ms = adaptive_wait_samples_ > 0
                                             ? adaptive_wait_sum_ms_ /
                                                   static_cast<double>(adaptive_wait_samples_)
                                             : 0.0;
        adaptive_wait_sum_ms_ = 0.0;
        adaptive_wait_samples_ = 0;

        const auto recommended = std::clamp<size_t>(
            static_cast<size_t>(std::ceil(decode_latency_ema_ms_ /
                                          std::max(0.01, train_latency_ema_ms_))) +
                2,
            2,
            adaptive_max_target_);
        size_t next = adaptive_target_;
        if (window_dl_wait_ms > 0.05) {
            next = std::min(adaptive_max_target_, std::max(next + 1, recommended));
            adaptive_low_recommendation_windows_ = 0;
            adaptive_growth_cooldown_windows_ = 4;
        } else {
            if (adaptive_growth_cooldown_windows_ > 0) {
                --adaptive_growth_cooldown_windows_;
                adaptive_low_recommendation_windows_ = 0;
            } else if (recommended < adaptive_target_) {
                ++adaptive_low_recommendation_windows_;
                if (adaptive_low_recommendation_windows_ >= 4) {
                    next = std::min(adaptive_max_target_, std::max<size_t>(2, recommended + 1));
                    adaptive_low_recommendation_windows_ = 0;
                }
            } else {
                adaptive_low_recommendation_windows_ = 0;
            }
        }
        if (next != adaptive_target_) {
            adaptive_target_ = next;
            if (decoded_frame_ring_)
                decoded_frame_ring_->set_capacity(next + 2);
            LOG_DEBUG("[PipelinedImageLoader] adaptive prefetch target={} occupancy={} decode_ema={:.3f}ms train_ema={:.3f}ms",
                      adaptive_target_,
                      adaptive_occupancy_,
                      decode_latency_ema_ms_,
                      train_latency_ema_ms_);
        }
    }

    void PipelinedImageLoader::clear() {
        loader_generation_.fetch_add(1, std::memory_order_acq_rel);
        prefetch_queue_.clear();
        hot_queue_.clear();
        cold_queue_.clear();
        reconcile_ledger_on_shutdown();
        reset_pipeline_gpu_bytes();
        in_flight_ = 0;
    }

    void PipelinedImageLoader::reclaim_idle_decoded_frames() {
        if (decoded_frame_ring_)
            decoded_frame_ring_->reclaim_idle();
    }

    void PipelinedImageLoader::publish_loader_vram_gauges() const {}

    PipelinedImageLoader::CacheStats PipelinedImageLoader::get_stats() const {
        CacheStats s;
        {
            // Snapshot each independently protected domain without nesting locks.
            std::lock_guard<std::mutex> stats_lock(stats_mutex_);
            s = stats_;
        }
        {
            std::lock_guard<std::mutex> cache_lock(jpeg_cache_mutex_);
            s.jpeg_cache_entries = jpeg_cache_.size();
            s.jpeg_cache_bytes = jpeg_cache_bytes_.load();
            s.spill_cache_entries = spill_cache_.size();
            s.spill_cache_bytes = spill_cache_bytes_;
        }
        {
            std::lock_guard<std::mutex> pairs_lock(pending_pairs_mutex_);
            s.pending_pairs_count = pending_pairs_.size();
        }
        {
            std::lock_guard<std::mutex> tally_lock(sidecar_tally_mutex_);
            s.aggregate_sidecar_tally = sidecar_tally_;
        }
        s.accepted_sequences = accepted_sequences_.load(std::memory_order_relaxed);
        s.succeeded_sequences = succeeded_sequences_.load(std::memory_order_relaxed);
        s.failed_sequences = failed_sequences_.load(std::memory_order_relaxed);
        s.cancelled_sequences = cancelled_sequences_.load(std::memory_order_relaxed);
        s.prefetch_queue_size = prefetch_queue_.size();
        s.hot_queue_size = hot_queue_.size();
        s.cold_queue_size = cold_queue_.size();
        s.output_queue_size = output_queue_.size();
        const auto gpu_stats = get_gpu_memory_stats();
        s.output_image_bytes = gpu_stats.output_image_bytes;
        s.output_mask_bytes = gpu_stats.output_mask_bytes;
        s.output_depth_bytes = gpu_stats.output_depth_bytes;
        s.output_normal_bytes = gpu_stats.output_normal_bytes;
        s.pending_image_bytes = gpu_stats.pending_image_bytes;
        s.pending_mask_bytes = gpu_stats.pending_mask_bytes;
        s.pending_depth_bytes = gpu_stats.pending_depth_bytes;
        s.pending_normal_bytes = gpu_stats.pending_normal_bytes;
        publish_loader_vram_gauges();
        return s;
    }

    std::filesystem::path PipelinedImageLoader::run_spill_directory() const {
        std::lock_guard<std::mutex> lock(jpeg_cache_mutex_);
        return run_spill_folder_;
    }

    PipelinedImageLoader::GpuMemoryStats PipelinedImageLoader::get_gpu_memory_stats() const {
        return {
            .output_image_bytes = output_image_bytes_.load(std::memory_order_acquire),
            .output_mask_bytes = output_mask_bytes_.load(std::memory_order_acquire),
            .output_depth_bytes = output_depth_bytes_.load(std::memory_order_acquire),
            .output_normal_bytes = output_normal_bytes_.load(std::memory_order_acquire),
            .pending_image_bytes = pending_image_bytes_.load(std::memory_order_acquire),
            .pending_mask_bytes = pending_mask_bytes_.load(std::memory_order_acquire),
            .pending_depth_bytes = pending_depth_bytes_.load(std::memory_order_acquire),
            .pending_normal_bytes = pending_normal_bytes_.load(std::memory_order_acquire),
        };
    }

    geosun::splat::core::Tensor PipelinedImageLoader::load_image_immediate(
        const std::filesystem::path& path, const LoadParams& params) {
        const auto cache_key = make_cache_key(path, params);
        const bool is_original_jpeg = is_jpeg_file_signature(path);
        const bool needs_requested_processing = load_params_need_processing(params);
        auto decode_cached_hit = [&](const std::shared_ptr<std::vector<uint8_t>>& jpeg_data) -> geosun::splat::core::Tensor {
            if (!use_gpu_jpeg_decoder())
                return {};

            try {
                auto decoder = acquire_jpeg_decoder(config_.decoder_pool_size);
                auto tensor = decode_cached_rgb_tensor(decoder, jpeg_data, params, false);
                if (tensor.is_valid() && tensor.numel() > 0)
                    return tensor;
            } catch (...) {}
            return {};
        };

        if (auto jpeg_data = params.skip_blob_cache ? nullptr : load_cached_jpeg_blob(cache_key)) {
            if (auto tensor = decode_cached_hit(jpeg_data);
                tensor.is_valid() && tensor.numel() > 0) {
                return tensor;
            }
        }

        geosun::splat::core::Tensor decoded;

        if (is_original_jpeg) {
            if (use_gpu_jpeg_decoder()) {
                auto data = std::make_shared<std::vector<uint8_t>>(read_file(path));
                if (!needs_requested_processing && !params.skip_blob_cache) {
                    put_in_jpeg_cache(cache_key, data);
                }
                try {
                    auto decoder = acquire_jpeg_decoder(config_.decoder_pool_size);
                    auto tensor = decode_cached_rgb_tensor(decoder, data, params, needs_requested_processing);
                    if (tensor.is_valid() && tensor.numel() > 0)
                        return tensor;
                } catch (...) {
                    LOG_DEBUG("[PipelinedImageLoader] Immediate JPEG decode fallback for {}: {}",
                              geosun::splat::core::path_to_utf8(path),
                              describe_current_exception("GPU JPEG decoder exception"));
                }
            }
        } else if (!decodes_float(path, params) && !needs_requested_processing) {
            int w = 0, h = 0, ch = 0;
            unsigned char* img_data = stb_load(path, &w, &h, &ch, 3);
            const bool used_stbi = (img_data != nullptr);
            if (img_data) {
                ch = 3;
            } else {
                auto [decoded_data, ow, oh, oc] = geosun::splat::core::load_image(path, 1, 0);
                if (!decoded_data)
                    throw std::runtime_error("Failed to decode image: " + geosun::splat::core::path_to_utf8(path));
                img_data = decoded_data;
                w = ow;
                h = oh;
                ch = oc;
            }

            const size_t H = static_cast<size_t>(h);
            const size_t W = static_cast<size_t>(w);
            const size_t C = static_cast<size_t>(ch);

            auto cpu_tensor = geosun::splat::core::Tensor::from_blob(
                img_data, geosun::splat::core::TensorShape({H, W, C}),
                geosun::splat::core::Device::CPU, geosun::splat::core::DataType::UInt8);
            auto gpu_uint8 = cpu_tensor.to(geosun::splat::core::Device::CUDA);
            gpu_uint8.set_name("io.image.gpu_staging");
            const cudaStream_t stream = gpu_uint8.stream();
            if (used_stbi)
                stbi_image_free(img_data);
            else
                geosun::splat::core::free_image(img_data);

            if (params.output_uint8) {
                decoded = geosun::splat::core::Tensor::empty(
                    geosun::splat::core::TensorShape({C, H, W}),
                    geosun::splat::core::Device::CUDA, geosun::splat::core::DataType::UInt8);
                decoded.set_name("io.image.gpu_uint8");
                cuda::launch_uint8_hwc_to_uint8_chw(
                    reinterpret_cast<const uint8_t*>(gpu_uint8.data_ptr()),
                    reinterpret_cast<uint8_t*>(decoded.data_ptr()),
                    H, W, C, stream);
            } else {
                decoded = geosun::splat::core::Tensor::empty(
                    geosun::splat::core::TensorShape({C, H, W}),
                    geosun::splat::core::Device::CUDA, geosun::splat::core::DataType::Float32);
                decoded.set_name("io.image.gpu_float");
                cuda::launch_uint8_hwc_to_float32_chw(
                    reinterpret_cast<const uint8_t*>(gpu_uint8.data_ptr()),
                    reinterpret_cast<float*>(decoded.data_ptr()),
                    H, W, C, stream);
            }
            assert(decoded.stream() == stream);

            if (use_gpu_jpeg_decoder() && !params.skip_blob_cache) {
                try {
                    auto decoder = acquire_jpeg_decoder(config_.decoder_pool_size);
                    auto jpeg_bytes = encode_rgb_to_jpeg(decoded, config_.cache_jpeg_quality, stream);
                    auto jpeg_shared = std::make_shared<std::vector<uint8_t>>(std::move(jpeg_bytes));
                    put_in_jpeg_cache(cache_key, jpeg_shared);

                    if (needs_requested_processing) {
                        auto tensor = decode_cached_rgb_tensor(decoder, jpeg_shared, params, false);
                        if (tensor.is_valid() && tensor.numel() > 0)
                            return tensor;
                    }
                } catch (...) {
                    LOG_DEBUG("[PipelinedImageLoader] Immediate cache write skipped for {}: {}",
                              geosun::splat::core::path_to_utf8(path),
                              describe_current_exception("JPEG cache encode exception"));
                }
            }
        }

        if (!decoded.is_valid() || decoded.numel() == 0 || needs_requested_processing) {
            decoded = decode_file_on_cpu(path, params);
        }

        return decoded;
    }

    void PipelinedImageLoader::decode_ahead(const std::filesystem::path& path, const LoadParams& params) {
        const auto kind = host_decode_kind(path, params);
        std::lock_guard lock(decode_ahead_mutex_);
        decode_ahead_.reset();
        if (!kind)
            return;
        decode_ahead_.emplace(DecodeAhead{
            .path = path,
            .kind = *kind,
            .pixels = std::async(std::launch::async, [path, kind = *kind] { return decode_on_host(path, kind); })});
    }

    std::optional<PipelinedImageLoader::HostDecodeKind> PipelinedImageLoader::host_decode_kind(
        const std::filesystem::path& path, const LoadParams& params) {
        if (!load_params_need_processing(params))
            return std::nullopt;
        if (is_jpeg_file_signature(path) || load_cached_jpeg_blob(make_cache_key(path, params)))
            return std::nullopt;
        if (decodes_float(path, params))
            return HostDecodeKind::Float32;
        return HostDecodeKind::UInt8;
    }

    PipelinedImageLoader::HostPixels PipelinedImageLoader::decode_on_host(
        const std::filesystem::path& path, const HostDecodeKind kind) {
        switch (kind) {
        case HostDecodeKind::Float32: {
            auto [data, width, height, channels] = geosun::splat::core::load_image_float(path);
            return {{data, [](void* pixels) { geosun::splat::core::free_image_float(static_cast<float*>(pixels)); }},
                    width,
                    height,
                    channels};
        }
        case HostDecodeKind::UInt8:
            break;
        }
        auto [data, width, height, channels] = geosun::splat::core::load_image(path, 1, 0);
        return {{data, &geosun::splat::core::free_image}, width, height, channels};
    }

    std::optional<PipelinedImageLoader::HostPixels> PipelinedImageLoader::take_decoded_ahead(
        const std::filesystem::path& path, const HostDecodeKind kind) const {
        std::optional<DecodeAhead> ahead;
        {
            std::lock_guard lock(decode_ahead_mutex_);
            if (!decode_ahead_ || decode_ahead_->path != path || decode_ahead_->kind != kind)
                return std::nullopt;
            ahead = std::move(decode_ahead_);
            decode_ahead_.reset();
        }
        return ahead->pixels.get();
    }

    std::string PipelinedImageLoader::make_cache_key(const std::filesystem::path& path, const LoadParams& params) const {
        auto key = geosun::splat::core::path_to_utf8(path) + ":rf" + std::to_string(params.resize_factor) + "_mw" + std::to_string(params.max_width);
        if (params.decode_float)
            key += "_f32";
        return key;
    }

    std::string PipelinedImageLoader::make_mask_cache_key(
        const std::filesystem::path& path,
        const LoadParams& params) const {
        auto key = geosun::splat::core::path_to_utf8(path) +
                   ":mask_rf" + std::to_string(params.resize_factor) +
                   "_mw" + std::to_string(params.max_width);
        if (params.mask_nearest)
            key += "_nearest";
        return key;
    }

    bool PipelinedImageLoader::is_jpeg_data(const std::vector<uint8_t>& data) const {
        if (data.size() < 3)
            return false;
        return data[0] == 0xFF && data[1] == 0xD8 && data[2] == 0xFF;
    }

    std::vector<uint8_t> PipelinedImageLoader::read_file(const std::filesystem::path& path) const {
        std::ifstream file;
        if (!geosun::splat::core::open_file_for_read(path, std::ios::binary | std::ios::ate, file))
            throw std::runtime_error("Failed to open: " + geosun::splat::core::path_to_utf8(path));

        const auto size = file.tellg();
        file.seekg(0, std::ios::beg);

        std::vector<uint8_t> buffer(size);
        if (!file.read(reinterpret_cast<char*>(buffer.data()), size)) {
            throw std::runtime_error("Failed to read: " + geosun::splat::core::path_to_utf8(path));
        }
        return buffer;
    }

    std::shared_ptr<std::vector<uint8_t>> PipelinedImageLoader::load_cached_jpeg_blob(
        const std::string& cache_key) {
        return get_from_jpeg_cache(cache_key);
    }

    geosun::splat::core::Tensor PipelinedImageLoader::decode_file_on_cpu(
        const std::filesystem::path& path,
        const LoadParams& params) const {
        using geosun::splat::core::DataType;
        using geosun::splat::core::Device;
        using geosun::splat::core::Tensor;
        using geosun::splat::core::TensorShape;

        {
            std::lock_guard<std::mutex> stats_lock(stats_mutex_);
            ++stats_.cpu_decode_calls;
        }

        Tensor decoded;
        Tensor gpu_staging;
        cudaStream_t stream = params.cuda_stream
                                  ? static_cast<cudaStream_t>(params.cuda_stream)
                                  : nullptr;
        if (!stream) {
            std::lock_guard stream_lock(decode_stream_mutex_);
            if (!decode_stream_) {
                int least_prio = 0, greatest_prio = 0;
                const cudaError_t err =
                    (cudaDeviceGetStreamPriorityRange(&least_prio, &greatest_prio) == cudaSuccess)
                        ? cudaStreamCreateWithPriority(&decode_stream_, cudaStreamNonBlocking, greatest_prio)
                        : cudaStreamCreateWithFlags(&decode_stream_, cudaStreamNonBlocking);
                if (err != cudaSuccess) {
                    throw std::runtime_error(
                        std::string("Failed to create image decode stream: ") +
                        cudaGetErrorString(err));
                }
            }
            stream = decode_stream_;
        }
        if (decodes_float(path, params)) {
            auto ahead = take_decoded_ahead(path, HostDecodeKind::Float32);
            auto [img_data, width, height, channels] =
                ahead ? std::tuple{static_cast<float*>(ahead->data.release()), ahead->width, ahead->height,
                                   ahead->channels}
                      : geosun::splat::core::load_image_float(path);
            if (!img_data)
                throw std::runtime_error("Failed to decode image: " + geosun::splat::core::path_to_utf8(path));
            convert_float_hwc_to_rgb(img_data, width, height, channels);
            const size_t H = static_cast<size_t>(height);
            const size_t W = static_cast<size_t>(width);
            const size_t C = static_cast<size_t>(channels);
            auto cpu_tensor = Tensor::from_blob(
                img_data, TensorShape({H, W, C}), Device::CPU, DataType::Float32);
            gpu_staging = cpu_tensor.to(Device::CUDA, stream);
            synchronize_async_upload_before_free(stream, "image");
            geosun::splat::core::free_image_float(img_data);
            if (params.masked_fill)
                fill_masked_image(gpu_staging, *params.masked_fill, stream);
            const auto [target_width, target_height] =
                geosun::splat::core::resized_image_dimensions(width, height, params.resize_factor, params.max_width);
            decoded = (target_width == width && target_height == height)
                          ? gpu_staging.permute({2, 0, 1}).contiguous()
                          : geosun::splat::core::lanczos_resize(gpu_staging, target_height, target_width, 2, stream);
        } else {
            auto decode_params = params;
            decode_params.cuda_stream = stream;
            if (auto ahead = take_decoded_ahead(path, HostDecodeKind::UInt8)) {
                if (!ahead->data || ahead->channels != 3)
                    throw std::runtime_error("Failed to decode image: " + geosun::splat::core::path_to_utf8(path));
                decoded = upload_rgb_image(static_cast<const unsigned char*>(ahead->data.get()), ahead->width,
                                           ahead->height, ahead->channels, decode_params);
            } else {
                decoded = load_rgb_image_cpu_decoded(path, decode_params);
            }
        }

        return decoded;
    }

    bool PipelinedImageLoader::reserve_raw_cache(const size_t bytes) {
        size_t used = raw_cache_bytes_.load(std::memory_order_relaxed);
        do {
            if (bytes > raw_cache_budget_bytes_ || used > raw_cache_budget_bytes_ - bytes)
                return false;
        } while (!raw_cache_bytes_.compare_exchange_weak(used, used + bytes, std::memory_order_relaxed));
        return true;
    }

    void PipelinedImageLoader::write_derived_cache(const geosun::splat::core::Tensor& tensor,
                                                   const std::string& cache_key,
                                                   void* cuda_stream,
                                                   const LoadParams& /*params*/) {
        const auto stream = static_cast<cudaStream_t>(cuda_stream);
        const size_t raw_bytes = tensor.numel();
        if (reserve_raw_cache(raw_bytes)) {
            try {
                const geosun::splat::core::CUDAStreamGuard guard(stream);
                geosun::splat::core::Tensor pixels = tensor;
                if (pixels.dtype() == geosun::splat::core::DataType::Float32) {
                    pixels = geosun::splat::core::Tensor::empty(tensor.shape(), geosun::splat::core::Device::CUDA, geosun::splat::core::DataType::UInt8);
                    pixels.set_stream(stream);
                    cuda::launch_float32_chw_to_uint8_chw(
                        tensor.ptr<float>(), pixels.ptr<uint8_t>(), tensor.shape()[1], tensor.shape()[2],
                        tensor.shape()[0], stream);
                }
                put_in_jpeg_cache(
                    cache_key,
                    std::make_shared<std::vector<uint8_t>>(encode_raw_pixel_cache(pixels, stream)),
                    raw_bytes);
            } catch (...) {
                subtract_clamped(raw_cache_bytes_, raw_bytes);
                LOG_DEBUG("[PipelinedImageLoader] Raw cache write skipped for key {}: {}", cache_key,
                          describe_current_exception("raw cache"));
            }
            return;
        }

        try {
            auto bytes = encode_rgb_to_jpeg(tensor, config_.cache_jpeg_quality, cuda_stream);
            put_in_jpeg_cache(cache_key, std::make_shared<std::vector<uint8_t>>(std::move(bytes)));
        } catch (...) {
            LOG_DEBUG("[PipelinedImageLoader] Derived cache write skipped for key {}: {}",
                      cache_key, describe_current_exception("derived cache encode exception"));
        }
    }

    std::string PipelinedImageLoader::make_sidecar_key(
        const PrefetchedImage& item,
        const SidecarCacheFormat kind) const {
        std::ostringstream key;
        key << geosun::splat::core::path_to_utf8(item.path)
            << (kind == SidecarCacheFormat::Depth ? ":depth" : ":normal")
            << ":rf" << item.params.resize_factor
            << ":mw" << item.params.max_width;
        // A prior resized to its target depends on that size; one at its own size does not.
        if (!item.prior_own_size)
            key << ":tw" << item.aux_target_width << ":th" << item.aux_target_height;
        if (kind == SidecarCacheFormat::Normal) {
            key << ":srgb" << item.normal_srgb
                << ":flip" << item.normal_flip_yz
                << ":w2c" << item.normal_transform_world_to_camera
                << std::setprecision(9);
            if (item.normal_transform_world_to_camera) {
                for (const float v : item.normal_world_to_camera) {
                    key << ":" << v;
                }
            }
        }
        return key.str();
    }

    void PipelinedImageLoader::write_sidecar_cache(const geosun::splat::core::Tensor& tensor,
                                                   const PrefetchedImage& item,
                                                   const SidecarCacheFormat kind,
                                                   void* cuda_stream) {
        // Cache hits go to the hot queue, which only the GPU decode thread drains.
        if (!use_gpu_jpeg_decoder())
            return;
        const bool raw = kind == SidecarCacheFormat::DepthFloat || kind == SidecarCacheFormat::NormalSamplesFloat ||
                         kind == SidecarCacheFormat::NormalSamples8;

        // Depth stays float32. Normals [3,H,W] in [-1,1] take the byte encoding of the
        // normal maps themselves, round(127.5 * (n + 1)).
        const auto stream = static_cast<cudaStream_t>(cuda_stream);
        const bool normal = kind == SidecarCacheFormat::Normal;
        const size_t resized_raw_bytes = normal ? tensor.numel() : tensor.bytes();
        if (!item.prior_own_size && reserve_raw_cache(resized_raw_bytes)) {
            try {
                const geosun::splat::core::CUDAStreamGuard guard(stream);
                const auto stored = normal
                                        ? ((tensor + 1.0f) * 127.5f + 0.5f).clamp(0.0f, 255.0f).to(geosun::splat::core::DataType::UInt8)
                                        : tensor;
                put_in_jpeg_cache(item.cache_key,
                                  std::make_shared<std::vector<uint8_t>>(encode_raw_pixel_cache(stored, stream)),
                                  resized_raw_bytes);
            } catch (...) {
                subtract_clamped(raw_cache_bytes_, resized_raw_bytes);
                LOG_DEBUG("[PipelinedImageLoader] Raw sidecar cache write skipped for {}: {}",
                          geosun::splat::core::path_to_utf8(item.path), describe_current_exception("raw cache"));
            }
            return;
        }

        size_t reserved_sample_bytes = 0;
        try {
            std::vector<uint8_t> bytes;
            // Priors at their own size keep the file's samples (8-bit stays 8-bit), as
            // lossless zlib sidecar or raw, and cached visits repeat the first visit's
            // decode-side transform exactly. Resized priors are stored after their
            // resize/prior transforms: depth [H,W] quantized as round(v*65535),
            // normals [3,H,W] in [-1,1] mapped to HWC [0,1] as (n+1)/2 before the same
            // u16 quantization, which hot decode reverses with <= 1/65535 loss.
            if (raw) {
                if (kind != SidecarCacheFormat::DepthFloat && (tensor.ndim() != 3 || tensor.shape()[2] != 3)) {
                    throw std::runtime_error("Normal sample cache expects [H,W,3] tensor");
                }
                if (kind == SidecarCacheFormat::NormalSamples8 && !reserve_raw_cache(tensor.bytes())) {
                    bytes = encode_rgb_to_lossless_sidecar(tensor, RgbLayout::HWC, cuda_stream);
                } else {
                    if (kind == SidecarCacheFormat::NormalSamples8) {
                        reserved_sample_bytes = tensor.bytes();
                    } else {
                        raw_cache_bytes_.fetch_add(tensor.bytes(), std::memory_order_relaxed);
                        reserved_sample_bytes = tensor.bytes();
                    }
                    const auto cpu = download_tensor_to_cpu_on_stream(tensor, stream);
                    const bool is_normal_sample = kind != SidecarCacheFormat::DepthFloat;
                    const size_t header = is_normal_sample ? RAW_NORMAL_HEADER_BYTES : FLOAT_DEPTH_HEADER_BYTES;
                    const auto& magic = kind == SidecarCacheFormat::NormalSamples8 ? U8_NORMAL_MAGIC
                                        : is_normal_sample                         ? FLOAT_NORMAL_MAGIC
                                                                                   : FLOAT_DEPTH_MAGIC;
                    bytes.resize(header + cpu.bytes());
                    const std::array<uint32_t, 2> dimensions{
                        static_cast<uint32_t>(tensor.shape()[0]), static_cast<uint32_t>(tensor.shape()[1])};
                    std::memcpy(bytes.data(), magic.data(), magic.size());
                    std::memcpy(bytes.data() + magic.size(), dimensions.data(), sizeof(dimensions));
                    std::memcpy(bytes.data() + header, cpu.data_ptr(), cpu.bytes());
                }
            } else if (kind == SidecarCacheFormat::Depth) {
                bytes = encode_grayscale_to_lossless_sidecar(tensor, cuda_stream, false);
            } else if (kind == SidecarCacheFormat::Depth8) {
                bytes = encode_grayscale_to_lossless_sidecar(tensor, cuda_stream, true);
            } else if (kind == SidecarCacheFormat::NormalSamples16) {
                if (tensor.ndim() != 3 || tensor.shape()[2] != 3) {
                    throw std::runtime_error("Normal sample cache expects [H,W,3] tensor");
                }
                bytes = encode_rgb_to_lossless_sidecar(tensor, RgbLayout::HWC, cuda_stream);
            } else {
                if (tensor.ndim() != 3 || tensor.shape()[0] != 3) {
                    throw std::runtime_error("Normal sidecar cache expects [3,H,W] tensor");
                }
                const size_t height = tensor.shape()[1];
                const size_t width = tensor.shape()[2];
                auto hwc = geosun::splat::core::Tensor::empty(
                    geosun::splat::core::TensorShape({height, width, size_t{3}}),
                    geosun::splat::core::Device::CUDA,
                    geosun::splat::core::DataType::Float32);
                cuda::launch_normal_chw_to_jpeg2k_hwc(
                    tensor.ptr<float>(), hwc.ptr<float>(), height, width,
                    static_cast<cudaStream_t>(cuda_stream));
                bytes = encode_rgb_to_lossless_sidecar(hwc, RgbLayout::HWC, cuda_stream);
            }
            put_in_jpeg_cache(item.cache_key,
                              std::make_shared<std::vector<uint8_t>>(std::move(bytes)),
                              reserved_sample_bytes);
        } catch (...) {
            if (reserved_sample_bytes > 0) {
                subtract_clamped(raw_cache_bytes_, reserved_sample_bytes);
            }
            LOG_DEBUG("[PipelinedImageLoader] Sidecar cache write skipped for {}: {}",
                      geosun::splat::core::path_to_utf8(item.path),
                      describe_current_exception("sidecar cache encode exception"));
        }
    }

    geosun::splat::core::Tensor PipelinedImageLoader::pinned_upload_callback(
        void* const user,
        const void* const src,
        const size_t nbytes,
        const geosun::splat::core::TensorShape& shape,
        const geosun::splat::core::DataType dtype,
        const cudaStream_t stream) {
        return static_cast<const PipelinedImageLoader*>(user)->upload_bytes_pinned_async(
            src, nbytes, shape, dtype, stream);
    }

    geosun::splat::core::Tensor PipelinedImageLoader::upload_bytes_pinned_async(
        const void* const src, const size_t nbytes,
        const geosun::splat::core::TensorShape& shape,
        const geosun::splat::core::DataType dtype,
        const cudaStream_t stream) const {
        PinnedUploadSlot slot{};
        bool have_slot = false;
        bool slot_needs_sync = false;
        {
            std::lock_guard<std::mutex> lock(pinned_upload_mutex_);
            auto ready_best = pinned_upload_slots_.end();
            auto ready_any = pinned_upload_slots_.end();
            auto faulty_slot = pinned_upload_slots_.end();
            for (auto it = pinned_upload_slots_.begin(); it != pinned_upload_slots_.end(); ++it) {
                if (it->done == nullptr) {
                    if (ready_any == pinned_upload_slots_.end()) {
                        ready_any = it;
                    }
                    if (it->capacity >= nbytes) {
                        ready_best = it;
                        break;
                    }
                    continue;
                }
                const cudaError_t q = cudaEventQuery(it->done);
                if (q == cudaSuccess) {
                    if (ready_any == pinned_upload_slots_.end()) {
                        ready_any = it;
                    }
                    if (it->capacity >= nbytes) {
                        ready_best = it;
                        break;
                    }
                } else if (q != cudaErrorNotReady) {
                    // Event/device fault: avoid expanding the pool on poisoned events.
                    faulty_slot = it;
                    break;
                }
            }
            if (faulty_slot != pinned_upload_slots_.end()) {
                slot = *faulty_slot;
                pinned_upload_slots_.erase(faulty_slot);
                have_slot = true;
                slot_needs_sync = true;
            } else {
                const auto chosen = (ready_best != pinned_upload_slots_.end()) ? ready_best : ready_any;
                if (chosen != pinned_upload_slots_.end()) {
                    slot = *chosen;
                    pinned_upload_slots_.erase(chosen);
                    have_slot = true;
                } else if (pinned_upload_allocated_ < kPinnedUploadSlots) {
                    ++pinned_upload_allocated_;
                    have_slot = true;
                } else if (!pinned_upload_slots_.empty()) {
                    slot = pinned_upload_slots_.front();
                    pinned_upload_slots_.pop_front();
                    have_slot = true;
                    slot_needs_sync = (slot.done != nullptr);
                }
            }
        }
        auto return_slot = [&]() {
            if (!have_slot) {
                return;
            }
            have_slot = false;
            if (slot.ptr == nullptr) {
                if (slot.done != nullptr) {
                    (void)cudaEventDestroy(slot.done);
                    slot.done = nullptr;
                }
                std::lock_guard<std::mutex> lock(pinned_upload_mutex_);
                if (pinned_upload_allocated_ > 0) {
                    --pinned_upload_allocated_;
                }
                return;
            }
            std::lock_guard<std::mutex> lock(pinned_upload_mutex_);
            pinned_upload_slots_.push_back(slot);
        };
        if (have_slot) {
            try {
                if (slot_needs_sync && slot.done != nullptr) {
                    const cudaError_t sync_err = cudaEventSynchronize(slot.done);
                    if (sync_err != cudaSuccess) {
                        (void)cudaGetLastError();
                    }
                }
                if (slot.capacity < nbytes) {
                    const size_t old_capacity = slot.capacity;
                    if (slot.ptr != nullptr) {
                        (void)cudaFreeHost(slot.ptr);
                        slot.ptr = nullptr;
                        slot.capacity = 0;
                    }
                    if (old_capacity > 0) {
                        {
                            std::lock_guard<std::mutex> lock(pinned_upload_mutex_);
                            if (pinned_upload_bytes_ >= old_capacity) {
                                pinned_upload_bytes_ -= old_capacity;
                            } else {
                                pinned_upload_bytes_ = 0;
                            }
                        }
                        release_global_pinned_upload_bytes(old_capacity);
                    }
                    const size_t alloc_bytes =
                        (nbytes <= std::numeric_limits<size_t>::max() - size_t{65535})
                            ? ((nbytes + size_t{65535}) & ~size_t{65535})
                            : nbytes;
                    bool allow_pinned = false;
                    if (alloc_bytes <= kMaxTotalPinnedUploadBytes) {
                        allow_pinned = try_reserve_global_pinned_upload_bytes(
                            alloc_bytes, kMaxTotalPinnedUploadBytes);
                        while (!allow_pinned) {
                            PinnedUploadSlot victim{};
                            bool found_victim = false;
                            bool victim_needs_sync = false;
                            {
                                std::lock_guard<std::mutex> lock(pinned_upload_mutex_);
                                auto ready_victim = pinned_upload_slots_.end();
                                auto fallback_victim = pinned_upload_slots_.end();
                                for (auto it = pinned_upload_slots_.begin(); it != pinned_upload_slots_.end(); ++it) {
                                    if (it->ptr == nullptr || it->capacity == 0) {
                                        continue;
                                    }
                                    if (fallback_victim == pinned_upload_slots_.end()) {
                                        fallback_victim = it;
                                    }
                                    if (it->done == nullptr) {
                                        ready_victim = it;
                                        break;
                                    }
                                    const cudaError_t q = cudaEventQuery(it->done);
                                    if (q == cudaSuccess) {
                                        ready_victim = it;
                                        break;
                                    }
                                    if (q != cudaErrorNotReady) {
                                        (void)cudaGetLastError();
                                    }
                                }
                                const auto chosen_victim =
                                    (ready_victim != pinned_upload_slots_.end()) ? ready_victim : fallback_victim;
                                if (chosen_victim != pinned_upload_slots_.end()) {
                                    victim = *chosen_victim;
                                    pinned_upload_slots_.erase(chosen_victim);
                                    if (pinned_upload_allocated_ > 0) {
                                        --pinned_upload_allocated_;
                                    }
                                    if (pinned_upload_bytes_ >= victim.capacity) {
                                        pinned_upload_bytes_ -= victim.capacity;
                                    } else {
                                        pinned_upload_bytes_ = 0;
                                    }
                                    found_victim = true;
                                    victim_needs_sync = (victim.done != nullptr);
                                }
                            }
                            if (!found_victim) {
                                break;
                            }
                            if (victim_needs_sync) {
                                const cudaError_t sync_err = cudaEventSynchronize(victim.done);
                                if (sync_err != cudaSuccess) {
                                    (void)cudaGetLastError();
                                }
                                (void)cudaEventDestroy(victim.done);
                                victim.done = nullptr;
                            }
                            if (victim.ptr != nullptr) {
                                (void)cudaFreeHost(victim.ptr);
                                victim.ptr = nullptr;
                            }
                            release_global_pinned_upload_bytes(victim.capacity);
                            victim.capacity = 0;
                            allow_pinned = try_reserve_global_pinned_upload_bytes(
                                alloc_bytes, kMaxTotalPinnedUploadBytes);
                        }
                    }
                    if (allow_pinned) {
                        if (cudaHostAlloc(&slot.ptr, alloc_bytes, cudaHostAllocDefault) == cudaSuccess) {
                            slot.capacity = alloc_bytes;
                            std::lock_guard<std::mutex> lock(pinned_upload_mutex_);
                            pinned_upload_bytes_ += alloc_bytes;
                        } else {
                            (void)cudaGetLastError();
                            slot.ptr = nullptr;
                            slot.capacity = 0;
                            release_global_pinned_upload_bytes(alloc_bytes);
                        }
                    }
                }
                if (slot.ptr != nullptr) {
                    if (slot.done == nullptr) {
                        if (cudaEventCreateWithFlags(&slot.done, cudaEventDisableTiming) != cudaSuccess) {
                            (void)cudaGetLastError();
                            slot.done = nullptr;
                        }
                    }
                    if (slot.done != nullptr) {
                        std::memcpy(slot.ptr, src, nbytes);
                        const geosun::splat::core::CUDAStreamGuard stream_guard(stream);
                        auto gpu = geosun::splat::core::Tensor::empty(shape, geosun::splat::core::Device::CUDA, dtype);
                        const cudaError_t cp_err =
                            cudaMemcpyAsync(gpu.data_ptr(), slot.ptr, nbytes, cudaMemcpyHostToDevice, stream);
                        if (cp_err != cudaSuccess) {
                            throw std::runtime_error(
                                std::string("Pinned HtoD copy failed: ") + cudaGetErrorString(cp_err));
                        }
                        const cudaError_t rec_err = cudaEventRecord(slot.done, stream);
                        if (rec_err != cudaSuccess) {
                            (void)cudaGetLastError();
                            (void)cudaStreamSynchronize(stream);
                        }
                        gpu.set_stream(stream);
                        return_slot();
                        return gpu;
                    }
                }
                return_slot();
            } catch (...) {
                return_slot();
                throw;
            }
        }
        auto cpu = geosun::splat::core::Tensor::empty(shape, geosun::splat::core::Device::CPU, dtype);
        std::memcpy(cpu.data_ptr(), src, nbytes);
        auto gpu = cpu.to(geosun::splat::core::Device::CUDA, stream);
        gpu.set_stream(stream);
        return gpu;
    }

    void PipelinedImageLoader::release_pinned_upload_slots() noexcept {
        size_t released_bytes = 0;
        {
            std::lock_guard<std::mutex> lock(pinned_upload_mutex_);
            for (auto& slot : pinned_upload_slots_) {
                if (slot.done != nullptr) {
                    (void)cudaEventSynchronize(slot.done);
                    (void)cudaEventDestroy(slot.done);
                    slot.done = nullptr;
                }
                if (slot.ptr != nullptr) {
                    (void)cudaFreeHost(slot.ptr);
                    slot.ptr = nullptr;
                }
                released_bytes += slot.capacity;
                slot.capacity = 0;
            }
            pinned_upload_slots_.clear();
            pinned_upload_allocated_ = 0;
            if (pinned_upload_bytes_ > released_bytes) {
                released_bytes = pinned_upload_bytes_;
            }
            pinned_upload_bytes_ = 0;
        }
        release_global_pinned_upload_bytes(released_bytes);
    }

    geosun::splat::core::Tensor PipelinedImageLoader::decode_cached_sidecar(const PrefetchedImage& item,
                                                                  void* cuda_stream) {
        if (!item.jpeg_data) {
            return {};
        }
        const auto stream = static_cast<cudaStream_t>(cuda_stream);
        const auto& bytes = *item.jpeg_data;
        const auto upload_fn = [this](const void* src, size_t nbytes, const geosun::splat::core::TensorShape& shape,
                                      geosun::splat::core::DataType dtype, cudaStream_t s) {
            return upload_bytes_pinned_async(src, nbytes, shape, dtype, s);
        };
        if (is_raw_pixel_cache(bytes)) {
            const geosun::splat::core::CUDAStreamGuard stream_guard(stream);
            auto decoded = decode_raw_pixel_cache(bytes, stream, upload_fn);
            if (item.is_normal && decoded.dtype() == geosun::splat::core::DataType::UInt8) {
                decoded = decoded.to(geosun::splat::core::DataType::Float32).div(127.5f).sub(1.0f);
                (void)decoded.ptr<float>();
            }
            return decoded;
        }
        if (item.is_depth && is_u16_depth_cache(bytes))
            return finish_cached_sidecar(item, decode_u16_depth_cache(bytes, stream, upload_fn), stream);
        if (item.is_depth && geosun::splat::core::is_supervision_map(bytes))
            return finish_cached_sidecar(item, decode_supervision_depth_blob(bytes, stream, upload_fn), stream);
        if (item.is_depth && is_float_depth_cache(bytes))
            return finish_cached_sidecar(item, decode_float_depth_cache(bytes, stream, upload_fn), stream);
        if (item.is_normal && is_raw_normal_cache(bytes, FLOAT_NORMAL_MAGIC))
            return finish_cached_sidecar(item, decode_raw_normal_cache(bytes, geosun::splat::core::DataType::Float32, stream, upload_fn), stream);
        if (item.is_normal && is_raw_normal_cache(bytes, U8_NORMAL_MAGIC))
            return finish_cached_sidecar(item, decode_raw_normal_cache(bytes, geosun::splat::core::DataType::UInt8, stream, upload_fn), stream);
        if (item.is_normal && (is_raw_normal_cache(bytes, OCT16_NORMAL_MAGIC) ||
                               geosun::splat::core::is_supervision_map(bytes))) {
            const geosun::splat::core::CUDAStreamGuard stream_guard(stream);
            auto planar = is_raw_normal_cache(bytes, OCT16_NORMAL_MAGIC)
                              ? decode_oct16_normal_cache(bytes, stream, upload_fn)
                              : decode_supervision_normal_blob(bytes, stream, upload_fn);
            const size_t height = planar.shape()[1];
            const size_t width = planar.shape()[2];
            auto normal = geosun::splat::core::Tensor::empty(
                geosun::splat::core::TensorShape({size_t{3}, height, width}),
                geosun::splat::core::Device::CUDA,
                geosun::splat::core::DataType::Float32);
            cuda::launch_normal_prior_oct16_planar_to_float32_chw(
                planar.ptr<uint8_t>(), normal.ptr<float>(), height, width,
                normal_prior_transform(item), stream);
            normal.set_stream(stream);
            return normal;
        }
        // Lossless sidecar: 8-bit depth decodes to UInt8, 16-bit samples to Float32 [0,1].
        auto sidecar = finish_cached_sidecar(
            item,
            decode_lossless_sidecar_to_gpu(
                bytes, cuda_stream, false, true, false,
                &PipelinedImageLoader::pinned_upload_callback, this),
            stream);
        if (item.is_normal && !item.prior_own_size) {
            // Decoded on its own, a resized normal map passes a same-size prior resize, which
            // renormalizes it; the paired decode leaves it as decoded.
            sidecar = geosun::splat::core::resize_normal_prior(sidecar, static_cast<int>(sidecar.shape()[1]),
                                                     static_cast<int>(sidecar.shape()[2]), stream);
        }
        return sidecar;
    }

    geosun::splat::core::Tensor PipelinedImageLoader::finish_cached_sidecar(const PrefetchedImage& item,
                                                                  geosun::splat::core::Tensor decoded,
                                                                  const cudaStream_t stream) const {
        using geosun::splat::core::DataType;
        if (item.is_depth) {
            if (!decoded.is_valid() || decoded.ndim() != 2) {
                throw std::runtime_error("Decoded depth sidecar cache is not [H,W]");
            }
            decoded.set_stream(stream);
            if (decoded.dtype() == DataType::UInt8) {
                // The depth file's 8-bit samples, scaled as on the first visit. Materialized here,
                // so the ready event recorded after this covers it.
                const geosun::splat::core::CUDAStreamGuard stream_guard(stream);
                decoded = decoded.to(DataType::Float32).div(255.0f);
                (void)decoded.ptr<float>();
            }
            return decoded;
        }

        if (!decoded.is_valid() || decoded.ndim() != 3 || decoded.shape()[2] != 3) {
            throw std::runtime_error("Decoded normal sidecar cache is not [H,W,3]");
        }
        const size_t height = decoded.shape()[0];
        const size_t width = decoded.shape()[1];
        auto normal = geosun::splat::core::Tensor::empty(
            geosun::splat::core::TensorShape({size_t{3}, height, width}),
            geosun::splat::core::Device::CUDA,
            DataType::Float32);
        if (!item.prior_own_size) {
            // Resized normals are cached after their transform, as (n+1)/2.
            cuda::launch_jpeg2k_hwc_to_normal_chw(
                decoded.ptr<float>(), normal.ptr<float>(), height, width, stream);
        } else if (decoded.dtype() == DataType::UInt8) {
            cuda::launch_normal_prior_u8_hwc_to_float32_chw(
                decoded.ptr<uint8_t>(), normal.ptr<float>(), height, width,
                normal_prior_transform(item), stream);
        } else {
            // 16-bit samples decode to the first visit's u16 * (1/65535); float samples are raw.
            cuda::launch_normal_prior_f32_hwc_to_float32_chw(
                decoded.ptr<float>(), normal.ptr<float>(), height, width,
                normal_prior_transform(item), stream);
        }
        normal.set_stream(stream);
        return normal;
    }

    cudaEvent_t PipelinedImageLoader::record_sidecar_ready_event(cudaStream_t stream) {
        cudaEvent_t event = nullptr;
        if (const cudaError_t create_err = cudaEventCreateWithFlags(&event, cudaEventDisableTiming);
            create_err != cudaSuccess) {
            LOG_WARN("[PipelinedImageLoader] sidecar event creation failed: {}",
                     cudaGetErrorString(create_err));
            cudaStreamSynchronize(stream);
            return nullptr;
        }
        if (const cudaError_t record_err = cudaEventRecord(event, stream);
            record_err != cudaSuccess) {
            LOG_WARN("[PipelinedImageLoader] sidecar event record failed: {}",
                     cudaGetErrorString(record_err));
            cudaEventDestroy(event);
            cudaStreamSynchronize(stream);
            return nullptr;
        }
        return event;
    }

    std::pair<int, int> PipelinedImageLoader::sidecar_target_size(
        const PrefetchedImage& item,
        const int src_w,
        const int src_h) const {
        if (!item.is_mask && item.aux_target_width > 0 && item.aux_target_height > 0)
            return {item.aux_target_width, item.aux_target_height};
        int target_w = src_w;
        int target_h = src_h;
        if (item.params.resize_factor > 1) {
            target_w = std::max(1, target_w / item.params.resize_factor);
            target_h = std::max(1, target_h / item.params.resize_factor);
        }
        const int max_w = item.params.max_width;
        if (max_w > 0 && (target_w > max_w || target_h > max_w)) {
            if (target_w > target_h) {
                target_h = std::max(1, max_w * target_h / target_w);
                target_w = max_w;
            } else {
                target_w = std::max(1, max_w * target_w / target_h);
                target_h = max_w;
            }
        }
        return {target_w, target_h};
    }

    std::shared_ptr<std::vector<uint8_t>> PipelinedImageLoader::get_from_jpeg_cache(const std::string& cache_key) {
        relieve_host_memory_pressure();
        std::filesystem::path spill_path;
        std::uint64_t read_spill_id = 0;
        {
            std::lock_guard<std::mutex> lock(jpeg_cache_mutex_);
            if (const auto it = jpeg_cache_.find(cache_key); it != jpeg_cache_.end()) {
                jpeg_lru_list_.splice(jpeg_lru_list_.begin(), jpeg_lru_list_, it->second.lru_it);
                return it->second.data;
            }
            if (const auto it = in_flight_spills_.find(cache_key); it != in_flight_spills_.end()) {
                return it->second.data;
            }
            if (const auto it = spill_cache_.find(cache_key); it != spill_cache_.end()) {
                it->second.last_access = std::chrono::steady_clock::now();
                spill_path = it->second.path;
                read_spill_id = it->second.spill_id;
                ++spill_file_refs_[read_spill_id].readers;
            }
        }

        if (spill_path.empty())
            return nullptr;

        std::shared_ptr<std::vector<uint8_t>> data;
        bool read_failed = false;
        try {
            data = std::make_shared<std::vector<uint8_t>>(read_file(spill_path));
        } catch (const std::exception& e) {
            read_failed = true;
            LOG_WARN("[PipelinedImageLoader] Run spill read failed for {}: {}",
                     geosun::splat::core::path_to_utf8(spill_path), e.what());
        }

        std::vector<std::filesystem::path> files_to_remove;
        auto release_spill_reader_locked = [&] {
            if (const auto ref_it = spill_file_refs_.find(read_spill_id);
                ref_it != spill_file_refs_.end()) {
                if (--ref_it->second.readers == 0) {
                    const bool do_remove = ref_it->second.remove_pending;
                    spill_file_refs_.erase(ref_it);
                    if (do_remove)
                        files_to_remove.push_back(spill_path);
                    if (spill_file_refs_.empty())
                        spill_io_cv_.notify_all();
                }
            }
        };

        if (!read_failed && data) {
            const size_t total = get_total_physical_memory();
            const size_t min_free = static_cast<size_t>(
                static_cast<double>(total) * HOST_FREE_RAM_EVICTION_RATIO);
            const size_t repromote_headroom = static_cast<size_t>(
                static_cast<double>(total) * HOST_FREE_RAM_REPROMOTE_HEADROOM_RATIO);
            const size_t available = cached_available_physical_memory();
            const bool can_repromote =
                available > min_free + repromote_headroom &&
                data->size() <= config_.max_cache_bytes;

            {
                std::unique_lock<std::mutex> lock(jpeg_cache_mutex_);
                if (can_repromote) {
                    const auto spill_it = spill_cache_.find(cache_key);
                    const size_t cached = jpeg_cache_bytes_.load(std::memory_order_relaxed);
                    const size_t live_ram_bytes =
                        cached <= std::numeric_limits<size_t>::max() - in_flight_spill_bytes_
                            ? cached + in_flight_spill_bytes_
                            : std::numeric_limits<size_t>::max();
                    if (spill_it != spill_cache_.end() &&
                        spill_it->second.spill_id == read_spill_id &&
                        jpeg_cache_.find(cache_key) == jpeg_cache_.end() &&
                        in_flight_spills_.find(cache_key) == in_flight_spills_.end() &&
                        live_ram_bytes <= config_.max_cache_bytes &&
                        data->size() <= config_.max_cache_bytes - live_ram_bytes) {
                        jpeg_lru_list_.push_front(cache_key);
                        try {
                            jpeg_cache_.emplace(
                                cache_key,
                                JpegCacheEntry{
                                    data,
                                    jpeg_lru_list_.begin(),
                                    data->size(),
                                    spill_it->second.raw_reserved_bytes});
                        } catch (...) {
                            jpeg_lru_list_.pop_front();
                            release_spill_reader_locked();
                            lock.unlock();
                            remove_files_unlocked(files_to_remove);
                            throw;
                        }
                        jpeg_cache_bytes_ += data->size();
                        spill_cache_bytes_ -= spill_it->second.size_bytes;
                        schedule_spill_file_remove_locked(
                            read_spill_id, spill_it->second.path, files_to_remove);
                        spill_cache_.erase(spill_it);
                    }
                }
                release_spill_reader_locked();
            }
            remove_files_unlocked(files_to_remove);
            return data;
        }

        {
            std::lock_guard<std::mutex> lock(jpeg_cache_mutex_);
            if (const auto spill_it = spill_cache_.find(cache_key);
                spill_it != spill_cache_.end() && spill_it->second.spill_id == read_spill_id) {
                spill_cache_bytes_ -= spill_it->second.size_bytes;
                if (spill_it->second.raw_reserved_bytes > 0) {
                    subtract_clamped(raw_cache_bytes_, spill_it->second.raw_reserved_bytes);
                }
                schedule_spill_file_remove_locked(
                    read_spill_id, spill_it->second.path, files_to_remove);
                spill_cache_.erase(spill_it);
            }
            release_spill_reader_locked();
        }
        remove_files_unlocked(files_to_remove);
        return nullptr;
    }

    void PipelinedImageLoader::put_in_jpeg_cache(
        const std::string& cache_key,
        std::shared_ptr<std::vector<uint8_t>> data,
        const size_t raw_reserved_bytes) {
        if (!data) {
            if (raw_reserved_bytes > 0) {
                subtract_clamped(raw_cache_bytes_, raw_reserved_bytes);
            }
            return;
        }
        const size_t size = data->size();

        if (size > config_.max_cache_bytes) {
            std::vector<PendingSpillItem> pending_spills;
            std::vector<std::filesystem::path> files_to_remove;
            std::filesystem::path spill_folder;
            {
                std::lock_guard<std::mutex> lock(jpeg_cache_mutex_);
                if (const auto it = jpeg_cache_.find(cache_key); it != jpeg_cache_.end()) {
                    jpeg_cache_bytes_ -= it->second.size_bytes;
                    if (it->second.raw_reserved_bytes > 0) {
                        subtract_clamped(raw_cache_bytes_, it->second.raw_reserved_bytes);
                    }
                    jpeg_lru_list_.erase(it->second.lru_it);
                    jpeg_cache_.erase(it);
                }
                if (const auto it = in_flight_spills_.find(cache_key); it != in_flight_spills_.end()) {
                    in_flight_spill_bytes_ -= it->second.size_bytes;
                    if (it->second.raw_reserved_bytes > 0) {
                        subtract_clamped(raw_cache_bytes_, it->second.raw_reserved_bytes);
                    }
                    in_flight_spills_.erase(it);
                }
                if (const auto it = spill_cache_.find(cache_key); it != spill_cache_.end()) {
                    spill_cache_bytes_ -= it->second.size_bytes;
                    if (it->second.raw_reserved_bytes > 0) {
                        subtract_clamped(raw_cache_bytes_, it->second.raw_reserved_bytes);
                    }
                    schedule_spill_file_remove_locked(
                        it->second.spill_id, it->second.path, files_to_remove);
                    spill_cache_.erase(it);
                }
                enqueue_spill_locked(cache_key, std::move(data), pending_spills, raw_reserved_bytes);
                begin_spill_batch_locked(pending_spills, spill_folder);
            }
            remove_files_unlocked(files_to_remove);
            write_spilled_items_unlocked(std::move(pending_spills), spill_folder);
            return;
        }

        // Phase 1: extract evicted LRU entries (keeping existing cache_key intact if it is
        // not itself evicted) so live RAM (jpeg_cache_bytes_ + in_flight_spill_bytes_) can
        // drain below the cap BEFORE `data` is inserted.
        std::vector<PendingSpillItem> pending_spills;
        std::filesystem::path spill_folder;
        {
            std::lock_guard<std::mutex> lock(jpeg_cache_mutex_);
            size_t existing_ram_bytes = 0;
            if (const auto it = jpeg_cache_.find(cache_key); it != jpeg_cache_.end()) {
                existing_ram_bytes = it->second.size_bytes;
            }
            const size_t evict_need = size > existing_ram_bytes ? size : 0;
            evict_jpeg_cache_if_needed_locked(evict_need, pending_spills);
            begin_spill_batch_locked(pending_spills, spill_folder);
        }
        if (!pending_spills.empty()) {
            write_spilled_items_unlocked(std::move(pending_spills), spill_folder);
        }

        // Phase 2: re-check live RAM strictly after drains finish. If concurrent spills still
        // hold the budget, invalidate any stale entry for cache_key and skip RAM insertion
        // rather than overshooting config_.max_cache_bytes or blocking.
        std::vector<std::filesystem::path> files_to_remove;
        {
            std::lock_guard<std::mutex> lock(jpeg_cache_mutex_);
            const size_t cached = jpeg_cache_bytes_.load(std::memory_order_relaxed);
            const size_t live_ram_bytes =
                cached <= std::numeric_limits<size_t>::max() - in_flight_spill_bytes_
                    ? cached + in_flight_spill_bytes_
                    : std::numeric_limits<size_t>::max();
            size_t existing_ram_bytes = 0;
            const auto existing_jpeg = jpeg_cache_.find(cache_key);
            if (existing_jpeg != jpeg_cache_.end()) {
                existing_ram_bytes = existing_jpeg->second.size_bytes;
            }
            const size_t live_after_replace = live_ram_bytes - existing_ram_bytes;

            if (existing_jpeg != jpeg_cache_.end()) {
                jpeg_cache_bytes_ -= existing_jpeg->second.size_bytes;
                if (existing_jpeg->second.raw_reserved_bytes > 0) {
                    subtract_clamped(raw_cache_bytes_, existing_jpeg->second.raw_reserved_bytes);
                }
                jpeg_lru_list_.erase(existing_jpeg->second.lru_it);
                jpeg_cache_.erase(existing_jpeg);
            }
            if (const auto it = in_flight_spills_.find(cache_key); it != in_flight_spills_.end()) {
                in_flight_spill_bytes_ -= it->second.size_bytes;
                if (it->second.raw_reserved_bytes > 0) {
                    subtract_clamped(raw_cache_bytes_, it->second.raw_reserved_bytes);
                }
                in_flight_spills_.erase(it);
            }
            if (const auto it = spill_cache_.find(cache_key); it != spill_cache_.end()) {
                spill_cache_bytes_ -= it->second.size_bytes;
                if (it->second.raw_reserved_bytes > 0) {
                    subtract_clamped(raw_cache_bytes_, it->second.raw_reserved_bytes);
                }
                schedule_spill_file_remove_locked(
                    it->second.spill_id, it->second.path, files_to_remove);
                spill_cache_.erase(it);
            }

            if (live_after_replace <= config_.max_cache_bytes &&
                size <= config_.max_cache_bytes - live_after_replace) {
                jpeg_lru_list_.push_front(cache_key);
                try {
                    jpeg_cache_.emplace(
                        cache_key,
                        JpegCacheEntry{std::move(data), jpeg_lru_list_.begin(), size, raw_reserved_bytes});
                } catch (...) {
                    jpeg_lru_list_.pop_front();
                    throw;
                }
                jpeg_cache_bytes_ += size;
            } else if (raw_reserved_bytes > 0) {
                subtract_clamped(raw_cache_bytes_, raw_reserved_bytes);
            }
        }
        remove_files_unlocked(files_to_remove);
    }

    void PipelinedImageLoader::put_in_jpeg_cache(
        const std::string& cache_key,
        std::vector<uint8_t>&& data,
        const size_t raw_reserved_bytes) {
        put_in_jpeg_cache(cache_key, std::make_shared<std::vector<uint8_t>>(std::move(data)), raw_reserved_bytes);
    }

    void PipelinedImageLoader::invalidate_cache_entry(const std::string& cache_key) {
        std::vector<std::filesystem::path> files_to_remove;
        {
            std::lock_guard<std::mutex> lock(jpeg_cache_mutex_);
            if (const auto it = jpeg_cache_.find(cache_key); it != jpeg_cache_.end()) {
                jpeg_cache_bytes_ -= it->second.size_bytes;
                if (it->second.raw_reserved_bytes > 0) {
                    subtract_clamped(raw_cache_bytes_, it->second.raw_reserved_bytes);
                }
                jpeg_lru_list_.erase(it->second.lru_it);
                jpeg_cache_.erase(it);
            }
            if (const auto it = in_flight_spills_.find(cache_key); it != in_flight_spills_.end()) {
                in_flight_spill_bytes_ -= it->second.size_bytes;
                if (it->second.raw_reserved_bytes > 0) {
                    subtract_clamped(raw_cache_bytes_, it->second.raw_reserved_bytes);
                }
                in_flight_spills_.erase(it);
            }
            if (const auto it = spill_cache_.find(cache_key); it != spill_cache_.end()) {
                spill_cache_bytes_ -= it->second.size_bytes;
                if (it->second.raw_reserved_bytes > 0) {
                    subtract_clamped(raw_cache_bytes_, it->second.raw_reserved_bytes);
                }
                schedule_spill_file_remove_locked(
                    it->second.spill_id, it->second.path, files_to_remove);
                spill_cache_.erase(it);
            }
        }
        remove_files_unlocked(files_to_remove);
    }

    size_t PipelinedImageLoader::cached_available_physical_memory() const noexcept {
        constexpr std::int64_t kTtlNs = 250'000'000LL; // 250 ms
        const std::int64_t now = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                     std::chrono::steady_clock::now().time_since_epoch())
                                     .count();
        const std::int64_t last = avail_phys_cache_ns_.load(std::memory_order_acquire);
        if (last > 0 && now - last < kTtlNs) {
            const size_t cached = avail_phys_cache_bytes_.load(std::memory_order_relaxed);
            if (cached > 0) {
                return cached;
            }
        }
        std::lock_guard<std::mutex> lock(avail_phys_mutex_);
        const std::int64_t recheck = avail_phys_cache_ns_.load(std::memory_order_relaxed);
        if (recheck > 0 && now - recheck < kTtlNs) {
            const size_t cached = avail_phys_cache_bytes_.load(std::memory_order_relaxed);
            if (cached > 0) {
                return cached;
            }
        }
        const size_t fresh = get_available_physical_memory();
        avail_phys_cache_bytes_.store(fresh, std::memory_order_relaxed);
        avail_phys_cache_ns_.store(now, std::memory_order_release);
        return fresh;
    }

    bool PipelinedImageLoader::check_spill_disk_headroom(
        const std::filesystem::path& spill_folder,
        const size_t item_bytes) {
        constexpr std::int64_t kTtlNs = 500'000'000LL; // 500 ms
        constexpr std::uintmax_t kSafeMarginBytes = std::uintmax_t{64} << 20;
        std::lock_guard<std::mutex> lock(spill_space_mutex_);
        const std::int64_t now = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                     std::chrono::steady_clock::now().time_since_epoch())
                                     .count();
        const std::uintmax_t needed_with_margin =
            geosun::splat::core::saturating_add(
                geosun::splat::core::saturating_add(config_.min_spill_free_bytes, spill_space_written_since_check_),
                geosun::splat::core::saturating_add(static_cast<std::uintmax_t>(item_bytes), kSafeMarginBytes));
        if (spill_space_check_ns_ > 0 &&
            now - spill_space_check_ns_ < kTtlNs &&
            spill_space_cached_avail_ >= needed_with_margin) {
            spill_space_written_since_check_ =
                geosun::splat::core::saturating_add(spill_space_written_since_check_, static_cast<std::uintmax_t>(item_bytes));
            return true;
        }

        std::error_code space_error;
        const auto space = geosun::splat::core::native_fs::space(spill_folder, space_error);
        if (space_error) {
            spill_space_check_ns_ = 0;
            if (!spill_floor_reported_.exchange(true, std::memory_order_relaxed)) {
                LOG_WARN("[PipelinedImageLoader] Run spill stopped in {} ({}); evicted images are decoded again",
                         geosun::splat::core::path_to_utf8(spill_folder),
                         space_error.message());
            }
            return false;
        }
        spill_space_cached_avail_ = space.available;
        spill_space_written_since_check_ = 0;
        spill_space_check_ns_ = now;
        if (space.available < config_.min_spill_free_bytes ||
            space.available - config_.min_spill_free_bytes < item_bytes) {
            if (!spill_floor_reported_.exchange(true, std::memory_order_relaxed)) {
                LOG_WARN("[PipelinedImageLoader] Run spill stopped in {} ({:.1f} GiB free); evicted images are decoded again",
                         geosun::splat::core::path_to_utf8(spill_folder),
                         static_cast<double>(space.available) / double(1ull << 30));
            }
            return false;
        }
        spill_space_written_since_check_ = static_cast<std::uintmax_t>(item_bytes);
        return true;
    }

    void PipelinedImageLoader::evict_jpeg_cache_if_needed_locked(
        const size_t required_bytes,
        std::vector<PendingSpillItem>& pending_spills) {
        const size_t cached = jpeg_cache_bytes_.load(std::memory_order_relaxed);
        const size_t live_ram_bytes =
            cached <= std::numeric_limits<size_t>::max() - in_flight_spill_bytes_
                ? cached + in_flight_spill_bytes_
                : std::numeric_limits<size_t>::max();
        size_t target = config_.max_cache_bytes;
        const size_t available = cached_available_physical_memory();
        const size_t min_free = static_cast<size_t>(
            static_cast<double>(get_total_physical_memory()) * HOST_FREE_RAM_EVICTION_RATIO);

        if (available < min_free + required_bytes) {
            target = std::min(target, live_ram_bytes / 2);
        }

        const size_t reserved =
            in_flight_spill_bytes_ <= std::numeric_limits<size_t>::max() - required_bytes
                ? in_flight_spill_bytes_ + required_bytes
                : std::numeric_limits<size_t>::max();
        (void)extract_least_recent_until_locked(
            target > reserved ? target - reserved : 0, pending_spills);
    }

    size_t PipelinedImageLoader::extract_least_recent_until_locked(
        const size_t cached_bytes_target,
        std::vector<PendingSpillItem>& pending_spills) {
        size_t released = 0;
        while (jpeg_cache_bytes_.load(std::memory_order_relaxed) > cached_bytes_target &&
               !jpeg_lru_list_.empty()) {
            const std::string key = jpeg_lru_list_.back();
            const auto it = jpeg_cache_.find(key);
            if (it == jpeg_cache_.end()) {
                jpeg_lru_list_.pop_back();
                continue;
            }
            auto data = std::move(it->second.data);
            const size_t entry_bytes = it->second.size_bytes;
            const size_t entry_raw_bytes = it->second.raw_reserved_bytes;
            jpeg_cache_bytes_ -= entry_bytes;
            released += entry_bytes;
            jpeg_cache_.erase(it);
            jpeg_lru_list_.pop_back();
            enqueue_spill_locked(key, std::move(data), pending_spills, entry_raw_bytes);
        }
        return released;
    }

    void PipelinedImageLoader::enqueue_spill_locked(
        const std::string& cache_key,
        std::shared_ptr<std::vector<uint8_t>> data,
        std::vector<PendingSpillItem>& pending_spills,
        const size_t raw_reserved_bytes) {
        if (!data || run_spill_folder_.empty()) {
            if (raw_reserved_bytes > 0) {
                subtract_clamped(raw_cache_bytes_, raw_reserved_bytes);
            }
            return;
        }
        const size_t data_size = data->size();
        pending_spills.reserve(pending_spills.size() + 1);
        const std::uint64_t spill_id = ++spill_sequence_;
        const std::uint64_t token = ++spill_token_sequence_;
        const auto path = run_spill_folder_ / ("blob_" + std::to_string(spill_id) + ".bin");
        if (const auto existing = in_flight_spills_.find(cache_key);
            existing != in_flight_spills_.end()) {
            in_flight_spill_bytes_ -= existing->second.size_bytes;
            if (existing->second.raw_reserved_bytes > 0) {
                subtract_clamped(raw_cache_bytes_, existing->second.raw_reserved_bytes);
            }
            existing->second = InFlightSpill{data, token, data_size, raw_reserved_bytes};
        } else {
            in_flight_spills_.emplace(cache_key, InFlightSpill{data, token, data_size, raw_reserved_bytes});
        }
        in_flight_spill_bytes_ += data_size;
        pending_spills.push_back(
            PendingSpillItem{cache_key, std::move(data), path, spill_id, token, raw_reserved_bytes});
    }

    void PipelinedImageLoader::begin_spill_batch_locked(
        const std::vector<PendingSpillItem>& pending_spills,
        std::filesystem::path& spill_folder) {
        if (!pending_spills.empty()) {
            spill_folder = run_spill_folder_;
            ++active_spill_writers_;
        }
    }

    void PipelinedImageLoader::schedule_spill_file_remove_locked(
        const std::uint64_t spill_id,
        std::filesystem::path path,
        std::vector<std::filesystem::path>& files_to_remove) {
        if (const auto ref_it = spill_file_refs_.find(spill_id);
            ref_it != spill_file_refs_.end()) {
            ref_it->second.remove_pending = true;
            return;
        }
        files_to_remove.push_back(std::move(path));
    }

    void PipelinedImageLoader::remove_files_unlocked(const std::vector<std::filesystem::path>& files) {
        for (const auto& path : files) {
            std::error_code ec;
            geosun::splat::core::native_fs::remove(path, ec);
        }
    }

    size_t PipelinedImageLoader::drop_least_recent_batch_locked(
        const size_t cached_bytes_target,
        std::shared_ptr<std::vector<uint8_t>>* dropped_out,
        const size_t max_dropped,
        size_t& dropped_count) noexcept {
        size_t released = 0;
        dropped_count = 0;
        while (dropped_count < max_dropped &&
               jpeg_cache_bytes_.load(std::memory_order_relaxed) > cached_bytes_target &&
               !jpeg_lru_list_.empty()) {
            const std::string& key = jpeg_lru_list_.back();
            const auto it = jpeg_cache_.find(key);
            if (it == jpeg_cache_.end()) {
                jpeg_lru_list_.pop_back();
                continue;
            }
            auto data = std::move(it->second.data);
            const size_t entry_bytes = it->second.size_bytes;
            const size_t entry_raw_bytes = it->second.raw_reserved_bytes;
            jpeg_cache_bytes_ -= entry_bytes;
            if (entry_raw_bytes > 0) {
                subtract_clamped(raw_cache_bytes_, entry_raw_bytes);
            }
            released += entry_bytes;
            jpeg_cache_.erase(it);
            jpeg_lru_list_.pop_back();
            if (data) {
                dropped_out[dropped_count++] = std::move(data);
            }
        }
        return released;
    }

    size_t PipelinedImageLoader::release_host_cache(const size_t bytes, const bool allow_spill) {
        size_t released = 0;
        if (!allow_spill) {
            size_t target_bytes = 0;
            {
                std::lock_guard<std::mutex> lock(jpeg_cache_mutex_);
                const size_t cached = jpeg_cache_bytes_.load(std::memory_order_relaxed);
                target_bytes = cached > bytes ? cached - bytes : 0;
            }
            // Release in fixed-size stack batches so emergency OOM drops perform
            // zero heap allocations and free payloads incrementally without lock hold.
            std::array<std::shared_ptr<std::vector<uint8_t>>, 64> batch{};
            while (true) {
                size_t batch_count = 0;
                size_t batch_released = 0;
                {
                    std::lock_guard<std::mutex> lock(jpeg_cache_mutex_);
                    batch_released = drop_least_recent_batch_locked(
                        target_bytes, batch.data(), batch.size(), batch_count);
                }
                for (size_t i = 0; i < batch_count; ++i) {
                    batch[i].reset();
                }
                released += batch_released;
                if (batch_released == 0 && batch_count == 0) {
                    break;
                }
            }
            if (released > 0) {
                host_cache_drop_epoch_.fetch_add(1, std::memory_order_release);
                return_freed_heap_to_os();
                try {
                    LOG_INFO("[PipelinedImageLoader] Dropped {:.1f} MiB of cached images from RAM "
                             "to relieve host memory pressure",
                             static_cast<double>(released) / (1024.0 * 1024.0));
                } catch (...) {
                }
            }
            return released;
        }
        std::vector<PendingSpillItem> pending_spills;
        std::filesystem::path spill_folder;
        {
            std::lock_guard<std::mutex> lock(jpeg_cache_mutex_);
            const size_t cached = jpeg_cache_bytes_.load(std::memory_order_relaxed);
            released = extract_least_recent_until_locked(
                cached > bytes ? cached - bytes : 0, pending_spills);
            begin_spill_batch_locked(pending_spills, spill_folder);
        }
        write_spilled_items_unlocked(std::move(pending_spills), spill_folder);
        if (released > 0) {
            return_freed_heap_to_os();
            LOG_INFO("[PipelinedImageLoader] Moved {:.1f} MiB of cached images from RAM to the run spill "
                     "to free host memory",
                     static_cast<double>(released) / (1024.0 * 1024.0));
        }
        return released;
    }

    void PipelinedImageLoader::relieve_host_memory_pressure() {
        const std::int64_t now = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                     std::chrono::steady_clock::now().time_since_epoch())
                                     .count();
        std::int64_t due = next_host_memory_check_ns_.load(std::memory_order_relaxed);
        if (now < due ||
            !next_host_memory_check_ns_.compare_exchange_strong(
                due, now + std::chrono::nanoseconds(HOST_MEMORY_CHECK_INTERVAL).count(),
                std::memory_order_relaxed)) {
            return;
        }
        if (jpeg_cache_bytes_.load(std::memory_order_relaxed) == 0)
            return;

        const std::int64_t last_relief = last_host_relief_ns_.load(std::memory_order_relaxed);
        if (last_relief > 0 && now - last_relief < kHostReliefCooldownNs) {
            return;
        }

        relieve_host_memory_pressure_with_snapshot(
            now, get_total_physical_memory(), get_available_physical_memory());
    }

    void PipelinedImageLoader::relieve_host_memory_pressure_with_snapshot(
        const std::int64_t now_ns,
        const size_t total_phys,
        const size_t available_phys) {
        if (jpeg_cache_bytes_.load(std::memory_order_relaxed) == 0)
            return;
        const auto min_free = static_cast<size_t>(
            static_cast<double>(total_phys) * HOST_FREE_RAM_EVICTION_RATIO);
        if (available_phys >= min_free)
            return;
        std::int64_t last_relief = last_host_relief_ns_.load(std::memory_order_relaxed);
        if (last_relief > 0 && now_ns - last_relief < kHostReliefCooldownNs) {
            return;
        }
        if (!last_host_relief_ns_.compare_exchange_strong(
                last_relief, now_ns, std::memory_order_acq_rel)) {
            return;
        }
        release_host_cache(min_free - available_phys +
                           static_cast<size_t>(
                               static_cast<double>(total_phys) * HOST_FREE_RAM_RELIEF_HYSTERESIS_RATIO));
    }

    void PipelinedImageLoader::write_spilled_items_unlocked(
        std::vector<PendingSpillItem> items,
        const std::filesystem::path& spill_folder) {
        if (items.empty())
            return;
        struct WriterGuard {
            PipelinedImageLoader* self;
            ~WriterGuard() {
                std::lock_guard<std::mutex> lock(self->jpeg_cache_mutex_);
                if (self->active_spill_writers_ > 0)
                    --self->active_spill_writers_;
                if (self->active_spill_writers_ == 0)
                    self->spill_io_cv_.notify_all();
            }
        } guard{this};

        std::vector<std::filesystem::path> files_to_remove;
        for (auto& item : items) {
            if (!item.data)
                continue;
            {
                std::lock_guard<std::mutex> lock(jpeg_cache_mutex_);
                const auto it = in_flight_spills_.find(item.key);
                if (run_spill_folder_.empty() ||
                    it == in_flight_spills_.end() ||
                    it->second.token != item.token) {
                    continue;
                }
            }

            bool write_ok = false;
            bool attempted_file = false;
            if (!spill_folder.empty() && check_spill_disk_headroom(spill_folder, item.data->size())) {
                attempted_file = true;
                std::ofstream file;
                if (!geosun::splat::core::open_file_for_write(item.path, std::ios::binary, file)) {
                    LOG_WARN("[PipelinedImageLoader] Failed to open run spill: {}",
                             geosun::splat::core::path_to_utf8(item.path));
                } else {
                    if (!item.data->empty()) {
                        file.write(reinterpret_cast<const char*>(item.data->data()),
                                   static_cast<std::streamsize>(item.data->size()));
                    }
                    const bool body_ok = file.good();
                    file.close();
                    write_ok = body_ok && !file.fail();
                    if (!write_ok) {
                        LOG_WARN("[PipelinedImageLoader] Failed to write run spill: {}",
                                 geosun::splat::core::path_to_utf8(item.path));
                    }
                }
            }

            const size_t data_size = item.data->size();
            {
                std::lock_guard<std::mutex> lock(jpeg_cache_mutex_);
                const auto it = in_flight_spills_.find(item.key);
                const bool still_current =
                    !run_spill_folder_.empty() &&
                    it != in_flight_spills_.end() &&
                    it->second.token == item.token;
                if (still_current) {
                    const size_t entry_raw_bytes = it->second.raw_reserved_bytes;
                    in_flight_spill_bytes_ -= it->second.size_bytes;
                    in_flight_spills_.erase(it);
                    if (write_ok) {
                        if (const auto old_spill = spill_cache_.find(item.key);
                            old_spill != spill_cache_.end()) {
                            spill_cache_bytes_ -= old_spill->second.size_bytes;
                            if (old_spill->second.raw_reserved_bytes > 0) {
                                subtract_clamped(raw_cache_bytes_, old_spill->second.raw_reserved_bytes);
                            }
                            schedule_spill_file_remove_locked(
                                old_spill->second.spill_id, old_spill->second.path, files_to_remove);
                            spill_cache_.erase(old_spill);
                        }
                        spill_cache_.emplace(
                            item.key,
                            SpillCacheEntry{
                                item.path,
                                std::chrono::steady_clock::now(),
                                data_size,
                                item.spill_id,
                                entry_raw_bytes});
                        spill_cache_bytes_ += data_size;
                    } else {
                        if (entry_raw_bytes > 0) {
                            subtract_clamped(raw_cache_bytes_, entry_raw_bytes);
                        }
                        if (attempted_file) {
                            files_to_remove.push_back(item.path);
                        }
                    }
                } else if (attempted_file) {
                    files_to_remove.push_back(item.path);
                }
            }
            item.data.reset();
        }
        remove_files_unlocked(files_to_remove);
    }

    void PipelinedImageLoader::cleanup_run_spill_directory() {
        std::filesystem::path folder_to_remove;
        std::filesystem::path custom_base_to_prune;
        {
            std::unique_lock<std::mutex> lock(jpeg_cache_mutex_);
            folder_to_remove = std::move(run_spill_folder_);
            custom_base_to_prune = std::move(spill_base_folder_);
            run_spill_folder_.clear();
            spill_base_folder_.clear();
            size_t cleared_raw_bytes = 0;
            for (const auto& [_, entry] : in_flight_spills_) {
                cleared_raw_bytes += entry.raw_reserved_bytes;
            }
            for (const auto& [_, entry] : spill_cache_) {
                cleared_raw_bytes += entry.raw_reserved_bytes;
            }
            if (cleared_raw_bytes > 0) {
                subtract_clamped(raw_cache_bytes_, cleared_raw_bytes);
            }
            in_flight_spills_.clear();
            in_flight_spill_bytes_ = 0;
            spill_cache_.clear();
            spill_cache_bytes_ = 0;
            spill_io_cv_.wait(lock, [this] {
                return active_spill_writers_ == 0 && spill_file_refs_.empty();
            });
        }
        if (!folder_to_remove.empty()) {
            std::error_code ec;
            geosun::splat::core::native_fs::remove_all(folder_to_remove, ec);
            if (ec) {
                LOG_WARN("[PipelinedImageLoader] Failed to remove run spill {}: {}",
                         geosun::splat::core::path_to_utf8(folder_to_remove), ec.message());
            }
        }
        if (!custom_base_to_prune.empty()) {
            std::error_code prune_ec;
            // Non-recursive remove succeeds only if empty, keeping sibling runs intact.
            (void)geosun::splat::core::native_fs::remove(custom_base_to_prune, prune_ec);
        }
    }

    void PipelinedImageLoader::cleanup_stale_run_spill_directories() {
        remove_stale_run_spill_directories(run_spill_base());
    }

    void PipelinedImageLoader::add_output_ready_bytes(const ReadyImage& ready) {
        output_image_bytes_.fetch_add(tensor_reserved_bytes(ready.tensor), std::memory_order_acq_rel);
        if (ready.mask) {
            output_mask_bytes_.fetch_add(tensor_reserved_bytes(*ready.mask), std::memory_order_acq_rel);
        }
        if (ready.depth) {
            output_depth_bytes_.fetch_add(tensor_reserved_bytes(*ready.depth), std::memory_order_acq_rel);
        }
        if (ready.normal) {
            output_normal_bytes_.fetch_add(tensor_reserved_bytes(*ready.normal), std::memory_order_acq_rel);
        }
    }

    void PipelinedImageLoader::release_output_ready_bytes(const ReadyImage& ready) {
        subtract_clamped(output_image_bytes_, tensor_reserved_bytes(ready.tensor));
        if (ready.mask) {
            subtract_clamped(output_mask_bytes_, tensor_reserved_bytes(*ready.mask));
        }
        if (ready.depth) {
            subtract_clamped(output_depth_bytes_, tensor_reserved_bytes(*ready.depth));
        }
        if (ready.normal) {
            subtract_clamped(output_normal_bytes_, tensor_reserved_bytes(*ready.normal));
        }
    }

    void PipelinedImageLoader::publish_image_failure(
        const size_t sequence_id,
        const std::uint64_t loader_generation,
        const std::filesystem::path& path,
        std::string message,
        SidecarTally tally,
        const geosun::splat::ErrorCode error_code) {
        bool accepted = false;
        {
            std::lock_guard<std::mutex> lock(pending_pairs_mutex_);
            if (auto it = pending_pairs_.find(sequence_id);
                it != pending_pairs_.end() &&
                it->second.loader_generation == loader_generation) {
                erase_pending_pair_locked(it);
                accepted = true;
            }
        }
        if (!accepted) {
            return;
        }

        std::string full_message = "Failed to load training image '" +
                                   geosun::splat::core::path_to_utf8(path) + "': " + std::move(message);
        geosun::splat::Error error = geosun::splat::make_error(geosun::splat::ErrorInit{
            .code = error_code,
            .domain = geosun::splat::ErrorDomain::IO,
            .user_message = full_message,
            .detail = full_message,
            .detection = LFS_SOURCE_SITE_CURRENT(),
            .fields = geosun::splat::SmallFields{}.add("path", geosun::splat::core::path_to_utf8(path)),
        });

        geosun::splat::core::ErrorReporter::get().report(error, geosun::splat::core::ReportChannel::OwnerLog);
        settle_completion(sequence_id, loader_generation,
                          geosun::splat::Result<ReadyImage>(std::move(error)), tally);
    }

    void PipelinedImageLoader::fail_sidecar_locked(
        const size_t sequence_id,
        const std::uint64_t loader_generation,
        const SidecarKind kind,
        const std::filesystem::path& path,
        std::string message,
        std::unique_lock<std::mutex>& lock,
        const geosun::splat::ErrorCode error_code) {
        auto it = pending_pairs_.find(sequence_id);
        if (it == pending_pairs_.end() || it->second.loader_generation != loader_generation) {
            return;
        }

        const SidecarPolicy policy = kind == SidecarKind::Mask    ? config_.mask_policy
                                     : kind == SidecarKind::Depth ? config_.depth_policy
                                                                  : config_.normal_policy;
        auto& pair = it->second;
        if (policy == SidecarPolicy::Required) {
            const auto count = [](const bool requested, const bool delivered) {
                return SidecarCount{
                    .requested = requested ? 1u : 0u,
                    .delivered = requested && delivered ? 1u : 0u,
                    .failed = requested && !delivered ? 1u : 0u,
                };
            };
            const SidecarTally tally{
                .mask = count(pair.mask_expected || pair.mask_failed, pair.mask.has_value()),
                .depth = count(pair.depth_expected || pair.depth_failed, pair.depth.has_value()),
                .normal = count(pair.normal_expected || pair.normal_failed, pair.normal.has_value()),
            };
            const auto primary_path = pair.primary_path;
            lock.unlock();
            publish_image_failure(
                sequence_id, loader_generation, primary_path,
                "required sidecar '" + geosun::splat::core::path_to_utf8(path) + "' failed: " +
                    std::move(message),
                tally,
                error_code);
            return;
        }

        switch (kind) {
        case SidecarKind::Mask:
            pair.mask_failed = true;
            pair.mask_expected = false;
            break;
        case SidecarKind::Depth:
            pair.depth_failed = true;
            pair.depth_expected = false;
            break;
        case SidecarKind::Normal:
            pair.normal_failed = true;
            pair.normal_expected = false;
            break;
        }
        try_push_ready_locked(sequence_id, it, lock);
    }

    void PipelinedImageLoader::settle_completion(
        const std::uint64_t sequence_id,
        const std::uint64_t loader_generation,
        geosun::splat::Result<ReadyImage> outcome,
        const SidecarTally tally) {
        bool inserted = false;
        {
            std::lock_guard<std::mutex> lock(ledger_mutex_);
            if (loader_generation != loader_generation_.load(std::memory_order_acquire)) {
                if (outcome) {
                    destroy_sidecar_ready_event(outcome->depth_ready_event);
                    destroy_sidecar_ready_event(outcome->normal_ready_event);
                }
                return;
            }
            if (outcome) {
                add_output_ready_bytes(*outcome);
            }
            const auto [it, did_insert] = ledger_.emplace(
                sequence_id, LoaderCompletion{sequence_id, std::move(outcome), tally});
            inserted = did_insert;
            LFS_DEBUG_ASSERT_MSG(did_insert,
                                 "PipelinedImageLoader settled one sequence more than once");
            if (!did_insert) {
                return;
            }
            if (it->second.outcome) {
                succeeded_sequences_.fetch_add(1, std::memory_order_relaxed);
            } else if (it->second.outcome.error().code() == geosun::splat::ErrorCode::Cancelled) {
                cancelled_sequences_.fetch_add(1, std::memory_order_relaxed);
            } else {
                failed_sequences_.fetch_add(1, std::memory_order_relaxed);
            }
            accumulate_sidecar_tally(tally);
        }
        if (inserted &&
            loader_generation == loader_generation_.load(std::memory_order_acquire)) {
            (void)output_queue_.push(sequence_id);
        }
        ledger_cv_.notify_all();
    }

    void PipelinedImageLoader::accumulate_sidecar_tally(const SidecarTally& tally) {
        const auto add = [](SidecarCount& total, const SidecarCount& delta) {
            total.requested += delta.requested;
            total.delivered += delta.delivered;
            total.failed += delta.failed;
        };
        std::lock_guard<std::mutex> lock(sidecar_tally_mutex_);
        add(sidecar_tally_.mask, tally.mask);
        add(sidecar_tally_.depth, tally.depth);
        add(sidecar_tally_.normal, tally.normal);
    }

    void PipelinedImageLoader::erase_pending_pair_locked(
        PendingPairIterator it) {
        if (it == pending_pairs_.end()) {
            return;
        }

        subtract_clamped(pending_image_bytes_, it->second.image_bytes);
        subtract_clamped(pending_mask_bytes_, it->second.mask_bytes);
        subtract_clamped(pending_depth_bytes_, it->second.depth_bytes);
        subtract_clamped(pending_normal_bytes_, it->second.normal_bytes);
        destroy_sidecar_ready_event(it->second.depth_ready_event);
        destroy_sidecar_ready_event(it->second.normal_ready_event);
        pending_pairs_.erase(it);
    }

    void PipelinedImageLoader::destroy_sidecar_ready_event(cudaEvent_t& event) {
        if (event) {
            cudaEventDestroy(event);
            event = nullptr;
        }
    }

    void PipelinedImageLoader::reconcile_ledger_on_shutdown() {
        {
            std::lock_guard<std::mutex> pairs_lock(pending_pairs_mutex_);
            std::lock_guard<std::mutex> ledger_lock(ledger_mutex_);
            while (!pending_pairs_.empty()) {
                auto it = pending_pairs_.begin();
                const auto sequence_id = it->first;
                if (!ledger_.contains(sequence_id)) {
                    geosun::splat::Error cancelled = geosun::splat::make_error(geosun::splat::ErrorInit{
                        .code = geosun::splat::ErrorCode::Cancelled,
                        .domain = geosun::splat::ErrorDomain::IO,
                        .severity = geosun::splat::Severity::Warning,
                        .detail = "PipelinedImageLoader shut down before this request completed",
                        .detection = LFS_SOURCE_SITE_CURRENT(),
                    });
                    ledger_.emplace(
                        sequence_id,
                        LoaderCompletion{sequence_id,
                                         geosun::splat::Result<ReadyImage>(std::move(cancelled)),
                                         {}});
                }
                erase_pending_pair_locked(it);
            }
        }

        {
            std::lock_guard<std::mutex> lock(ledger_mutex_);
            for (auto& [sequence_id, completion] : ledger_) {
                (void)sequence_id;
                if (completion.outcome) {
                    release_output_ready_bytes(*completion.outcome);
                    destroy_sidecar_ready_event(completion.outcome->depth_ready_event);
                    destroy_sidecar_ready_event(completion.outcome->normal_ready_event);
                }
            }
            ledger_.clear();
        }
        output_queue_.clear();

        const std::uint64_t accepted = accepted_sequences_.load(std::memory_order_relaxed);
        const std::uint64_t succeeded = succeeded_sequences_.load(std::memory_order_relaxed);
        const std::uint64_t failed = failed_sequences_.load(std::memory_order_relaxed);
        const std::uint64_t previously_cancelled =
            cancelled_sequences_.load(std::memory_order_relaxed);
        const std::uint64_t unresolved =
            accepted > succeeded + failed + previously_cancelled
                ? accepted - succeeded - failed - previously_cancelled
                : 0;
        if (unresolved > 0) {
            cancelled_sequences_.fetch_add(unresolved, std::memory_order_relaxed);
        }
        [[maybe_unused]] const std::uint64_t cancelled =
            cancelled_sequences_.load(std::memory_order_relaxed);
        LFS_DEBUG_ASSERT_MSG(accepted == succeeded + failed + cancelled,
                             "PipelinedImageLoader shutdown: accepted != succeeded+failed+cancelled");
    }

    void PipelinedImageLoader::reset_pipeline_gpu_bytes() {
        output_image_bytes_.store(0, std::memory_order_release);
        output_mask_bytes_.store(0, std::memory_order_release);
        output_depth_bytes_.store(0, std::memory_order_release);
        output_normal_bytes_.store(0, std::memory_order_release);
        pending_image_bytes_.store(0, std::memory_order_release);
        pending_mask_bytes_.store(0, std::memory_order_release);
        pending_depth_bytes_.store(0, std::memory_order_release);
        pending_normal_bytes_.store(0, std::memory_order_release);
    }

    void PipelinedImageLoader::try_push_ready_locked(
        const size_t sequence_id,
        PendingPairIterator it,
        std::unique_lock<std::mutex>& pending_lock) {
        auto& pair = it->second;
        const bool image_ready = pair.image.has_value();
        const bool mask_has_value = pair.mask.has_value();
        const bool depth_has_value = pair.depth.has_value();
        const bool normal_has_value = pair.normal.has_value();
        const bool mask_ready = !pair.mask_expected || mask_has_value;
        const bool depth_ready = !pair.depth_expected || depth_has_value;
        const bool normal_ready = !pair.normal_expected || normal_has_value;

        if (!image_ready || !mask_ready || !depth_ready || !normal_ready) {
            return;
        }

        ReadyImage ready{
            .sequence_id = sequence_id,
            .tensor = std::move(*pair.image),
            .mask = mask_has_value ? std::optional(std::move(*pair.mask)) : std::nullopt,
            .stream = pair.stream,
            .depth = depth_has_value ? std::optional(std::move(*pair.depth)) : std::nullopt,
            .normal = normal_has_value ? std::optional(std::move(*pair.normal)) : std::nullopt,
            .depth_ready_event = pair.depth_ready_event,
            .normal_ready_event = pair.normal_ready_event,
            .decoded_frame_leases = std::move(pair.decoded_frame_leases),
            .error = {},
            .prior_target_width = pair.prior_target_width,
            .prior_target_height = pair.prior_target_height,
            .depth_own_size = pair.depth_own_size,
            .normal_own_size = pair.normal_own_size,
        };
        pair.depth_ready_event = nullptr;
        pair.normal_ready_event = nullptr;
        const auto loader_generation = pair.loader_generation;
        const SidecarTally tally{
            .mask = {.requested = (pair.mask_expected || pair.mask_failed) ? 1u : 0u,
                     .delivered = mask_has_value ? 1u : 0u,
                     .failed = pair.mask_failed ? 1u : 0u},
            .depth = {.requested = (pair.depth_expected || pair.depth_failed) ? 1u : 0u,
                      .delivered = depth_has_value ? 1u : 0u,
                      .failed = pair.depth_failed ? 1u : 0u},
            .normal = {.requested = (pair.normal_expected || pair.normal_failed) ? 1u : 0u,
                       .delivered = normal_has_value ? 1u : 0u,
                       .failed = pair.normal_failed ? 1u : 0u},
        };
        erase_pending_pair_locked(it);
        pending_lock.unlock();

        const auto failed_sidecars = tally.mask.failed + tally.depth.failed + tally.normal.failed;
        if (failed_sidecars > 0) {
            const std::string detail =
                "PipelinedImageLoader optional sidecar degradation: mask_failed=" +
                std::to_string(tally.mask.failed) + " depth_failed=" +
                std::to_string(tally.depth.failed) + " normal_failed=" +
                std::to_string(tally.normal.failed);
            const geosun::splat::Error degradation = geosun::splat::make_error(geosun::splat::ErrorInit{
                .code = geosun::splat::ErrorCode::DataLoss,
                .domain = geosun::splat::ErrorDomain::IO,
                .severity = geosun::splat::Severity::Warning,
                .user_message = "Training image loaded without one or more optional sidecars",
                .detail = detail,
                .detection = LFS_SOURCE_SITE_CURRENT(),
                .fields = geosun::splat::SmallFields{}.add(
                    "sequence", static_cast<std::uint64_t>(sequence_id)),
            });
            geosun::splat::core::ErrorReporter::get().report(
                degradation, geosun::splat::core::ReportChannel::OwnerLog);
        }

        // Counted before the image is handed out, so a consumer that has it reads it in the stats.
        {
            std::lock_guard<std::mutex> stats_lock(stats_mutex_);
            ++stats_.total_images_loaded;
            if (mask_has_value) {
                ++stats_.masks_loaded;
            }
            if (depth_has_value) {
                ++stats_.depths_loaded;
            }
            if (normal_has_value) {
                ++stats_.normals_loaded;
            }
        }

        settle_completion(sequence_id, loader_generation,
                          geosun::splat::Result<ReadyImage>(std::move(ready)), tally);
    }

    void PipelinedImageLoader::try_complete_pair(
        size_t sequence_id,
        const std::uint64_t loader_generation,
        std::optional<geosun::splat::core::Tensor> image,
        std::optional<geosun::splat::core::Tensor> mask,
        cudaStream_t stream,
        std::optional<geosun::splat::core::Tensor> depth,
        std::optional<geosun::splat::core::Tensor> normal,
        cudaEvent_t sidecar_ready_event,
        std::shared_ptr<DecodedFrameLease> decoded_frame_lease) {

        std::unique_lock<std::mutex> lock(pending_pairs_mutex_);
        auto it = pending_pairs_.find(sequence_id);
        if (it == pending_pairs_.end() || it->second.loader_generation != loader_generation) {
            destroy_sidecar_ready_event(sidecar_ready_event);
            return;
        }
        auto& pair = it->second;

        if (decoded_frame_lease) {
            pair.decoded_frame_leases.push_back(std::move(decoded_frame_lease));
        }

        if (image) {
            subtract_clamped(pending_image_bytes_, pair.image_bytes);
            pair.image = std::move(*image);
            pair.image_bytes = tensor_reserved_bytes(*pair.image);
            pending_image_bytes_.fetch_add(pair.image_bytes, std::memory_order_acq_rel);
        }
        if (mask) {
            subtract_clamped(pending_mask_bytes_, pair.mask_bytes);
            pair.mask = std::move(*mask);
            pair.mask_bytes = tensor_reserved_bytes(*pair.mask);
            pending_mask_bytes_.fetch_add(pair.mask_bytes, std::memory_order_acq_rel);
        }
        if (depth) {
            subtract_clamped(pending_depth_bytes_, pair.depth_bytes);
            pair.depth = std::move(*depth);
            pair.depth_bytes = tensor_reserved_bytes(*pair.depth);
            pending_depth_bytes_.fetch_add(pair.depth_bytes, std::memory_order_acq_rel);
        }
        if (normal) {
            subtract_clamped(pending_normal_bytes_, pair.normal_bytes);
            pair.normal = std::move(*normal);
            pair.normal_bytes = tensor_reserved_bytes(*pair.normal);
            pending_normal_bytes_.fetch_add(pair.normal_bytes, std::memory_order_acq_rel);
        }
        if (stream)
            pair.stream = stream;
        if (sidecar_ready_event) {
            CUevent_st*& slot = depth ? pair.depth_ready_event : pair.normal_ready_event;
            if (slot) {
                cudaEventDestroy(slot);
            }
            slot = sidecar_ready_event;
        }

        try_push_ready_locked(sequence_id, it, lock);
    }

    void PipelinedImageLoader::prefetch_thread_func() {
        while (running_) {
            ImageRequest request;
            try {
                request = prefetch_queue_.pop();
            } catch (const std::runtime_error&) {
                break;
            }

            auto fail_image_request = [&](std::string message,
                                          const geosun::splat::ErrorCode code = geosun::splat::ErrorCode::DataLoss) {
                publish_image_failure(request.sequence_id, request.loader_generation,
                                      request.path, std::move(message), {}, code);
            };

            const bool parallel_sidecar_workers = config_.cold_process_threads > 0;

            auto enqueue_depth_request = [&] {
                if (!request.depth_path) {
                    return;
                }
                PrefetchedImage depth_result;
                depth_result.sequence_id = request.sequence_id;
                depth_result.loader_generation = request.loader_generation;
                depth_result.path = *request.depth_path;
                depth_result.params = request.params;
                depth_result.is_depth = true;
                depth_result.needs_processing = true;
                depth_result.aux_target_width = request.aux_target_width;
                depth_result.aux_target_height = request.aux_target_height;
                depth_result.prior_own_size = request.depth_own_size;
                depth_result.cache_key = make_sidecar_key(depth_result, SidecarCacheFormat::Depth);
                const bool gpu_decode = use_gpu_jpeg_decoder();
                if (auto cached = gpu_decode ? load_cached_jpeg_blob(depth_result.cache_key) : nullptr) {
                    depth_result.jpeg_data = std::move(cached);
                    depth_result.is_cache_hit = true;
                    depth_result.needs_processing = false;
                    // Fan cached zlib/raw sidecar decompression across parallel cold workers
                    // so the single GPU JPEG batch decode thread stays dedicated to nvJPEG RGB.
                    if (parallel_sidecar_workers) {
                        cold_queue_.push(std::move(depth_result));
                    } else {
                        hot_queue_.push(std::move(depth_result));
                    }
                    std::lock_guard<std::mutex> lock(stats_mutex_);
                    ++stats_.hot_path_hits;
                    return;
                }
                if (!is_regular_file_no_throw(*request.depth_path)) {
                    LOG_DEBUG("[PipelinedImageLoader] Skipping missing depth {}", geosun::splat::core::path_to_utf8(*request.depth_path));
                    std::unique_lock<std::mutex> lock(pending_pairs_mutex_);
                    fail_sidecar_locked(request.sequence_id, request.loader_generation,
                                        SidecarKind::Depth,
                                        *request.depth_path, "file does not exist or is not a regular file", lock);
                    return;
                }
                cold_queue_.push(std::move(depth_result));
            };

            auto enqueue_normal_request = [&] {
                if (!request.normal_path) {
                    return;
                }
                PrefetchedImage normal_result;
                normal_result.sequence_id = request.sequence_id;
                normal_result.loader_generation = request.loader_generation;
                normal_result.path = *request.normal_path;
                normal_result.params = request.params;
                normal_result.is_normal = true;
                normal_result.normal_flip_yz = request.normal_flip_yz;
                normal_result.normal_srgb = request.normal_srgb;
                normal_result.normal_transform_world_to_camera = request.normal_transform_world_to_camera;
                normal_result.normal_world_to_camera = request.normal_world_to_camera;
                normal_result.needs_processing = true;
                normal_result.aux_target_width = request.aux_target_width;
                normal_result.aux_target_height = request.aux_target_height;
                normal_result.prior_own_size = request.normal_own_size;
                normal_result.cache_key = make_sidecar_key(normal_result, SidecarCacheFormat::Normal);
                const bool gpu_decode = use_gpu_jpeg_decoder();
                if (auto cached = gpu_decode ? load_cached_jpeg_blob(normal_result.cache_key) : nullptr) {
                    normal_result.jpeg_data = std::move(cached);
                    normal_result.is_cache_hit = true;
                    normal_result.needs_processing = false;
                    if (parallel_sidecar_workers) {
                        cold_queue_.push(std::move(normal_result));
                    } else {
                        hot_queue_.push(std::move(normal_result));
                    }
                    std::lock_guard<std::mutex> lock(stats_mutex_);
                    ++stats_.hot_path_hits;
                    return;
                }
                if (!is_regular_file_no_throw(*request.normal_path)) {
                    LOG_DEBUG("[PipelinedImageLoader] Skipping missing normal {}", geosun::splat::core::path_to_utf8(*request.normal_path));
                    std::unique_lock<std::mutex> lock(pending_pairs_mutex_);
                    fail_sidecar_locked(request.sequence_id, request.loader_generation,
                                        SidecarKind::Normal,
                                        *request.normal_path, "file does not exist or is not a regular file", lock);
                    return;
                }
                cold_queue_.push(std::move(normal_result));
            };

            auto rgb_key = make_cache_key(request.path, request.params);
            if (request.fill_masked_rgb && (request.mask_path || request.rgb_mask || request.extract_alpha_as_mask)) {
                const auto& policy = request.extract_alpha_as_mask ? request.alpha_mask_params : request.mask_params;
                rgb_key += "_maskfill_" + std::to_string(std::bit_cast<uint32_t>(policy.threshold)) +
                           (policy.invert ? "_inv" : "_normal") +
                           (request.mask_keep_high_band ? (request.mask_keep_segment_band ? "_seg_high" : "_high") : "_weighted");
                if (request.extract_alpha_as_mask)
                    rgb_key += "_alpha";
                else if (request.rgb_mask)
                    rgb_key += "_memory_" + std::to_string(request.rgb_mask_revision) +
                               "_" + std::to_string(reinterpret_cast<std::uintptr_t>(request.rgb_mask->data_ptr()));
                else
                    rgb_key += "_sidecar_" + geosun::splat::core::path_to_utf8(*request.mask_path);
            }
            if (request.extract_alpha_as_mask) {
                auto alpha_params = request.params;
                alpha_params.mask_nearest = request.alpha_mask_params.nearest || request.mask_keep_high_band;
                const auto alpha_key = make_mask_cache_key(request.path, alpha_params) + (request.alpha_is_transparency ? "_transparency" : "");
                const bool gpu_decode = use_gpu_jpeg_decoder();
                auto cached_rgb = gpu_decode ? get_from_jpeg_cache(rgb_key) : nullptr;
                auto cached_alpha = gpu_decode ? get_from_jpeg_cache(alpha_key) : nullptr;

                if (cached_rgb && cached_alpha) {
                    PrefetchedImage img_item;
                    img_item.sequence_id = request.sequence_id;
                    img_item.loader_generation = request.loader_generation;
                    img_item.path = request.path;
                    img_item.params = request.params;
                    img_item.cache_key = rgb_key;
                    img_item.jpeg_data = cached_rgb;
                    img_item.is_cache_hit = true;
                    hot_queue_.push(std::move(img_item));

                    PrefetchedImage mask_item;
                    mask_item.sequence_id = request.sequence_id;
                    mask_item.loader_generation = request.loader_generation;
                    mask_item.path = request.path;
                    mask_item.params = alpha_params;
                    mask_item.cache_key = alpha_key;
                    mask_item.jpeg_data = cached_alpha;
                    mask_item.is_mask = true;
                    mask_item.is_alpha_mask = true;
                    mask_item.mask_params = request.alpha_mask_params;
                    mask_item.mask_params.nearest = alpha_params.mask_nearest;
                    mask_item.alpha_is_transparency = request.alpha_is_transparency;
                    mask_item.is_cache_hit = true;
                    mask_item.needs_processing = false;
                    if (parallel_sidecar_workers && !is_jpeg_data(*cached_alpha)) {
                        cold_queue_.push(std::move(mask_item));
                    } else {
                        hot_queue_.push(std::move(mask_item));
                    }

                    std::lock_guard<std::mutex> lock(stats_mutex_);
                    ++stats_.hot_path_hits;
                } else {
                    if (!is_regular_file_no_throw(request.path)) {
                        LOG_DEBUG("[PipelinedImageLoader] Skipping missing image {}", geosun::splat::core::path_to_utf8(request.path));
                        fail_image_request("file does not exist or is not a regular file");
                        continue;
                    }
                    PrefetchedImage result;
                    result.sequence_id = request.sequence_id;
                    result.loader_generation = request.loader_generation;
                    result.path = request.path;
                    result.params = request.params;
                    result.cache_key = rgb_key;
                    result.alpha_as_mask = true;
                    result.alpha_is_transparency = request.alpha_is_transparency;
                    result.alpha_mask_params = request.alpha_mask_params;
                    result.alpha_mask_params.nearest = alpha_params.mask_nearest;
                    result.fill_masked_rgb = request.fill_masked_rgb;
                    result.mask_keep_high_band = request.mask_keep_high_band;
                    result.mask_keep_segment_band = request.mask_keep_segment_band;
                    result.needs_processing = true;

                    cold_queue_.push(std::move(result));
                    std::lock_guard<std::mutex> lock(stats_mutex_);
                    ++stats_.cold_path_misses;
                }
                enqueue_depth_request();
                enqueue_normal_request();
                continue;
            }

            std::optional<PrefetchedImage> cold_rgb;
            const bool gpu_decode = use_gpu_jpeg_decoder();
            const std::uint64_t drop_epoch_before =
                host_cache_drop_epoch_.load(std::memory_order_acquire);
            bool prefetch_succeeded = false;
            bool primary_missing = false;
            for (int attempt = 0; attempt < 2 && !prefetch_succeeded; ++attempt) {
                cold_rgb.reset();
                try {
                    PrefetchedImage result;
                    result.sequence_id = request.sequence_id;
                    result.loader_generation = request.loader_generation;
                    result.path = request.path;
                    result.params = request.params;
                    result.cache_key = rgb_key;
                    result.fill_masked_rgb = request.fill_masked_rgb;
                    result.mask_keep_high_band = request.mask_keep_high_band;
                    result.mask_keep_segment_band = request.mask_keep_segment_band;
                    result.rgb_mask = request.rgb_mask;
                    result.mask_params = request.mask_params;
                    result.is_mask = false;

                    const bool needs_requested_processing = load_params_need_processing(request.params);
                    // Check the cache before touching the filesystem so cache hits pay zero stat syscalls.
                    if (auto cached = gpu_decode ? load_cached_jpeg_blob(result.cache_key) : nullptr) {
                        result.jpeg_data = std::move(cached);
                        result.is_cache_hit = true;
                        result.needs_processing = false;
                        hot_queue_.push(std::move(result));
                        std::lock_guard<std::mutex> lock(stats_mutex_);
                        ++stats_.hot_path_hits;
                    } else if (!is_regular_file_no_throw(request.path)) {
                        LOG_DEBUG("[PipelinedImageLoader] Skipping missing image {}", geosun::splat::core::path_to_utf8(request.path));
                        fail_image_request("file does not exist or is not a regular file");
                        primary_missing = true;
                        break;
                    } else if (!gpu_decode) {
                        result.rgb_mask_path =
                            request.mask_path && is_regular_file_no_throw(*request.mask_path)
                                ? request.mask_path
                                : std::nullopt;
                        result.is_cache_hit = false;
                        result.needs_processing = true;
                        if (result.fill_masked_rgb && result.rgb_mask_path && !result.rgb_mask)
                            cold_rgb = std::move(result);
                        else
                            cold_queue_.push(std::move(result));
                        std::lock_guard<std::mutex> lock(stats_mutex_);
                        ++stats_.cold_path_misses;
                    } else {
                        result.raw_bytes = read_file(request.path);
                        result.is_original_jpeg = is_jpeg_data(result.raw_bytes);
                        result.is_cache_hit = false;
                        const size_t bytes_read = result.raw_bytes.size();

                        if (result.is_original_jpeg && !needs_requested_processing) {
                            // An unchanged JPEG is already a usable encoded cache
                            // entry. Avoid a decode/re-encode and its quality loss.
                            auto data = std::make_shared<std::vector<uint8_t>>(std::move(result.raw_bytes));
                            put_in_jpeg_cache(result.cache_key, data);
                            result.jpeg_data = std::move(data);
                            result.needs_processing = false;
                            result.is_cache_hit = true;
                            hot_queue_.push(std::move(result));
                            std::lock_guard<std::mutex> lock(stats_mutex_);
                            stats_.total_bytes_read += bytes_read;
                            ++stats_.hot_path_hits;
                        } else {
                            result.rgb_mask_path =
                                request.mask_path && is_regular_file_no_throw(*request.mask_path)
                                    ? request.mask_path
                                    : std::nullopt;
                            result.needs_processing = true;
                            if (result.fill_masked_rgb && result.rgb_mask_path && !result.rgb_mask)
                                cold_rgb = std::move(result);
                            else
                                cold_queue_.push(std::move(result));
                            std::lock_guard<std::mutex> lock(stats_mutex_);
                            stats_.total_bytes_read += bytes_read;
                            ++stats_.cold_path_misses;
                        }
                    }
                    prefetch_succeeded = true;
                } catch (const std::exception& e) {
                    const auto ex = std::current_exception();
                    cold_rgb.reset();
                    if (attempt == 0 && is_host_oom_exception(ex)) {
                        const size_t dropped = release_host_cache(
                            std::numeric_limits<size_t>::max(), /*allow_spill=*/false);
                        const bool peer_dropped =
                            host_cache_drop_epoch_.load(std::memory_order_acquire) != drop_epoch_before;
                        if (dropped > 0 || peer_dropped) {
                            if (dropped == 0) {
                                std::this_thread::yield();
                            }
                            try {
                                LOG_WARN("[PipelinedImageLoader] Host OOM prefetching {}; dropped {:.1f} MiB "
                                         "host cache and retrying once",
                                         geosun::splat::core::path_to_utf8(request.path),
                                         static_cast<double>(dropped) / (1024.0 * 1024.0));
                            } catch (...) {
                            }
                            continue;
                        }
                    }
                    const auto error_code = is_any_oom_exception(ex)
                                                ? geosun::splat::ErrorCode::ResourceExhausted
                                                : geosun::splat::ErrorCode::DataLoss;
                    try {
                        LOG_ERROR("[PipelinedImageLoader] Prefetch error {}: {}",
                                  geosun::splat::core::path_to_utf8(request.path), e.what());
                    } catch (...) {
                    }
                    try {
                        fail_image_request(e.what(), error_code);
                    } catch (...) {
                    }
                    break;
                }
            }
            if (primary_missing || !prefetch_succeeded) {
                continue; // Skip auxiliary image processing if image failed
            }

            if (request.mask_path) {
                PrefetchedImage mask_result;
                mask_result.sequence_id = request.sequence_id;
                mask_result.loader_generation = request.loader_generation;
                mask_result.path = *request.mask_path;
                mask_result.params = request.params;
                mask_result.params.mask_nearest = request.mask_params.nearest || request.mask_keep_high_band;
                mask_result.cache_key = make_mask_cache_key(*request.mask_path, mask_result.params);
                mask_result.is_mask = true;
                mask_result.mask_params = request.mask_params;
                mask_result.mask_params.nearest = mask_result.params.mask_nearest;

                try {
                    if (auto cached = gpu_decode ? get_from_jpeg_cache(mask_result.cache_key) : nullptr) {
                        mask_result.jpeg_data = std::move(cached);
                        mask_result.is_cache_hit = true;
                        mask_result.needs_processing = false;
                        if (parallel_sidecar_workers && !is_jpeg_data(*mask_result.jpeg_data)) {
                            cold_queue_.push(std::move(mask_result));
                        } else {
                            hot_queue_.push(std::move(mask_result));
                        }
                        std::lock_guard<std::mutex> lock(stats_mutex_);
                        ++stats_.mask_cache_hits;
                    } else if (!is_regular_file_no_throw(*request.mask_path)) {
                        LOG_DEBUG("[PipelinedImageLoader] Skipping missing mask {}", geosun::splat::core::path_to_utf8(*request.mask_path));
                        std::unique_lock<std::mutex> lock(pending_pairs_mutex_);
                        fail_sidecar_locked(request.sequence_id, request.loader_generation,
                                            SidecarKind::Mask, *request.mask_path,
                                            "file does not exist or is not a regular file", lock);
                    } else {
                        if (gpu_decode) {
                            mask_result.raw_bytes = read_file(*request.mask_path);
                            mask_result.is_original_jpeg = is_jpeg_data(mask_result.raw_bytes);
                            std::lock_guard<std::mutex> lock(stats_mutex_);
                            stats_.total_bytes_read += mask_result.raw_bytes.size();
                        }
                        mask_result.is_cache_hit = false;

                        mask_result.needs_processing = true;
                        if (cold_rgb && cold_rgb->fill_masked_rgb && cold_rgb->rgb_mask_path) {
                            auto source = std::make_shared<std::promise<geosun::splat::core::Tensor>>();
                            cold_rgb->rgb_mask_source = source->get_future().share();
                            mask_result.mask_source_promise = std::move(source);
                        }
                        cold_queue_.push(std::move(mask_result));
                        std::lock_guard<std::mutex> lock(stats_mutex_);
                        ++stats_.mask_cache_misses;
                    }
                } catch (const std::exception& e) {
                    LOG_WARN("[PipelinedImageLoader] Mask prefetch error {}: {} - continuing without mask",
                             geosun::splat::core::path_to_utf8(*request.mask_path), e.what());
                    std::unique_lock<std::mutex> lock(pending_pairs_mutex_);
                    fail_sidecar_locked(request.sequence_id, request.loader_generation,
                                        SidecarKind::Mask, *request.mask_path, e.what(), lock);
                }
            }

            if (cold_rgb)
                cold_queue_.push(std::move(*cold_rgb));

            enqueue_depth_request();
            enqueue_normal_request();
        }
    }

    void PipelinedImageLoader::gpu_batch_decode_thread_func() {
        // Tensor ops on this thread (decode targets, format conversion) home
        // onto the decode stream so they order with the explicit-stream kernels.
        const geosun::splat::core::CUDAStreamGuard stream_guard(decode_stream_);
        std::vector<PrefetchedImage> batch;
        batch.reserve(config_.jpeg_batch_size);

        while (running_) {
            batch.clear();
            const auto deadline = std::chrono::steady_clock::now() + config_.batch_collect_timeout;

            try {
                auto first = hot_queue_.try_pop_for(config_.output_wait_timeout);
                if (!first)
                    continue;
                batch.push_back(std::move(*first));
            } catch (const std::runtime_error&) {
                break;
            }

            const size_t batch_limit = std::clamp<size_t>(adaptive_prefetch_target(), 2, 12);
            while (batch.size() < std::min(config_.jpeg_batch_size, batch_limit)) {
                if (auto item = hot_queue_.try_pop()) {
                    batch.push_back(std::move(*item));
                    continue;
                }
                if (batch.size() >= 2)
                    break;
                const auto remaining = std::chrono::duration_cast<std::chrono::milliseconds>(
                    deadline - std::chrono::steady_clock::now());
                if (remaining.count() <= 0)
                    break;
                auto item = hot_queue_.try_pop_for(std::min(remaining, std::chrono::milliseconds{1}));
                if (!item)
                    break;
                batch.push_back(std::move(*item));
            }

            if (batch.empty())
                continue;

            const auto decode_begin = std::chrono::steady_clock::now();
            try {
                auto decoder = use_gpu_jpeg_decoder() ? acquire_jpeg_decoder(config_.decoder_pool_size) : nullptr;
                std::vector<bool> decoded_as_pair(batch.size(), false);

                const auto complete_sidecar = [&](const PrefetchedImage& item,
                                                  geosun::splat::core::Tensor sidecar) {
                    auto ready_event = record_sidecar_ready_event(decode_stream_);
                    if (item.is_depth) {
                        try_complete_pair(
                            item.sequence_id,
                            item.loader_generation,
                            std::nullopt,
                            std::nullopt,
                            nullptr,
                            std::move(sidecar),
                            std::nullopt,
                            ready_event);
                    } else {
                        try_complete_pair(
                            item.sequence_id,
                            item.loader_generation,
                            std::nullopt,
                            std::nullopt,
                            nullptr,
                            std::nullopt,
                            std::move(sidecar),
                            ready_event);
                    }
                };

                std::vector<size_t> rgb_batch_indices;
                rgb_batch_indices.reserve(batch.size());
                std::vector<size_t> rgb_sidecar_batch_indices;
                rgb_sidecar_batch_indices.reserve(batch.size());
                bool rgb_dtype_initialized = false;
                bool rgb_output_uint8 = false;
                for (size_t i = 0; i < batch.size(); ++i) {
                    if (!batch[i].is_mask && !batch[i].is_depth && !batch[i].is_normal &&
                        !batch[i].needs_processing &&
                        batch[i].jpeg_data) {
                        const auto& bytes = *batch[i].jpeg_data;
                        if (is_raw_pixel_cache(bytes)) {
                            const auto upload_fn = [this](const void* src, size_t nbytes,
                                                          const geosun::splat::core::TensorShape& shape,
                                                          geosun::splat::core::DataType dtype, cudaStream_t s) {
                                return upload_bytes_pinned_async(src, nbytes, shape, dtype, s);
                            };
                            auto pixels = decode_raw_pixel_cache(bytes, decode_stream_, upload_fn);
                            if (!batch[i].params.output_uint8)
                                pixels = pixels.to(geosun::splat::core::DataType::Float32).div(255.0f);
                            try_complete_pair(batch[i].sequence_id, batch[i].loader_generation,
                                              std::move(pixels), std::nullopt, nullptr, std::nullopt,
                                              std::nullopt, nullptr);
                            decoded_as_pair[i] = true;
                            continue;
                        }
                        if (is_lossless_sidecar_cache(bytes)) {
                            rgb_sidecar_batch_indices.push_back(i);
                            continue;
                        }
                        if (!is_jpeg_data(bytes))
                            continue;
                        if (!rgb_dtype_initialized) {
                            rgb_dtype_initialized = true;
                            rgb_output_uint8 = batch[i].params.output_uint8;
                        }
                        if (batch[i].params.output_uint8 != rgb_output_uint8)
                            continue;
                        rgb_batch_indices.push_back(i);
                    }
                }
                if (!rgb_batch_indices.empty()) {
                    auto leases = decoded_frame_ring_->acquire_batch(rgb_batch_indices.size(), decode_stream_);
                    if (leases.empty()) {
                        if (decoded_frame_ring_->cancelled()) {
                            LOG_DEBUG("[PipelinedImageLoader] GPU batch decode cancelled during shutdown");
                            return;
                        }
                        throw std::runtime_error("decoded frame ring cancelled");
                    }
                    rgb_batch_indices.resize(leases.size());
                    std::vector<std::pair<const uint8_t*, size_t>> spans;
                    spans.reserve(rgb_batch_indices.size());
                    std::vector<geosun::splat::core::Tensor*> reusable_outputs;
                    std::vector<geosun::splat::core::Tensor*> reusable_hwc;
                    reusable_outputs.reserve(rgb_batch_indices.size());
                    reusable_hwc.reserve(rgb_batch_indices.size());
                    assert(rgb_batch_indices.size() <= decode_hwc_workspace_.size());
                    for (size_t i = 0; i < rgb_batch_indices.size(); ++i) {
                        const size_t index = rgb_batch_indices[i];
                        spans.emplace_back(batch[index].jpeg_data->data(),
                                           batch[index].jpeg_data->size());
                        reusable_outputs.push_back(&leases[i]->storage);
                        reusable_hwc.push_back(&decode_hwc_workspace_[i]);
                    }
                    // Keep decode_stream_ asynchronous: nvJPEG save_stream=1 + per-context events +
                    // DecodedFrameRing leases + Tensor::sync_to_stream enforce full GPU/CPU ordering.
                    auto decoded = decoder->decode_jpeg_batch_from_spans(
                        spans, decode_stream_, rgb_output_uint8, /*synchronize=*/false,
                        &reusable_hwc, &reusable_outputs);
                    if (decoded.size() != rgb_batch_indices.size()) {
                        throw std::runtime_error("JPEG batch decode returned wrong size");
                    }
                    for (size_t j = 0; j < rgb_batch_indices.size(); ++j) {
                        const size_t index = rgb_batch_indices[j];
                        leases[j]->delivered_tensor = decoded[j];
                        std::shared_ptr<DecodedFrameLease> lease = std::move(leases[j]);
                        try_complete_pair(batch[index].sequence_id, batch[index].loader_generation,
                                          std::move(decoded[j]), std::nullopt, nullptr, std::nullopt,
                                          std::nullopt, nullptr, std::move(lease));
                        decoded_as_pair[index] = true;
                    }
                }

                for (const size_t index : rgb_sidecar_batch_indices) {
                    auto tensor = decode_lossless_sidecar_to_gpu(
                        *batch[index].jpeg_data, decode_stream_, false, false, false,
                        &PipelinedImageLoader::pinned_upload_callback, this);
                    if (!tensor.is_valid() || tensor.ndim() != 3 || tensor.shape()[2] != 3) {
                        throw std::runtime_error("Decoded RGB lossless sidecar cache is not [H,W,3]");
                    }
                    tensor = tensor.permute({2, 0, 1}).contiguous();
                    tensor.set_stream(decode_stream_);
                    if (batch[index].params.output_uint8) {
                        auto uint8_tensor = geosun::splat::core::Tensor::empty(
                            tensor.shape(), geosun::splat::core::Device::CUDA, geosun::splat::core::DataType::UInt8);
                        uint8_tensor.set_stream(decode_stream_);
                        cuda::launch_float32_chw_to_uint8_chw(
                            tensor.ptr<float>(), uint8_tensor.ptr<uint8_t>(),
                            tensor.shape()[1], tensor.shape()[2], tensor.shape()[0], decode_stream_);
                        tensor = std::move(uint8_tensor);
                    }
                    try_complete_pair(batch[index].sequence_id, batch[index].loader_generation,
                                      std::move(tensor), std::nullopt, nullptr, std::nullopt,
                                      std::nullopt, nullptr);
                    decoded_as_pair[index] = true;
                }

                for (size_t i = 0; i < batch.size(); ++i) {
                    if (decoded_as_pair[i]) {
                        continue;
                    }
                    try {
                        batch[i].params.cuda_stream = decode_stream_;
                        if (batch[i].is_depth || batch[i].is_normal) {
                            auto sidecar = decode_cached_sidecar(batch[i], decode_stream_);
                            if (!sidecar.is_valid() || sidecar.numel() == 0) {
                                LOG_WARN("[PipelinedImageLoader] GPU sidecar decode failed for {}",
                                         geosun::splat::core::path_to_utf8(batch[i].path));
                                throw std::runtime_error("Invalid sidecar tensor");
                            }
                            complete_sidecar(batch[i], std::move(sidecar));
                        } else if (batch[i].is_mask) {
                            geosun::splat::core::Tensor mask_tensor;
                            const auto& bytes = *batch[i].jpeg_data;
                            if (is_raw_pixel_cache(bytes)) {
                                const auto upload_fn = [this](const void* src, size_t nbytes,
                                                              const geosun::splat::core::TensorShape& shape,
                                                              geosun::splat::core::DataType dtype, cudaStream_t s) {
                                    return upload_bytes_pinned_async(src, nbytes, shape, dtype, s);
                                };
                                mask_tensor = geosun::splat::core::cuda::normalize_mask_bytes(
                                    decode_raw_pixel_cache(bytes, decode_stream_, upload_fn));
                            } else if (geosun::splat::core::is_gsmk_mask(bytes)) {
                                geosun::splat::core::GsmkHeader hdr{};
                                std::vector<uint8_t> mask_u8;
                                std::string decode_err;
                                if (!geosun::splat::core::decode_gsmk_mask_u8(
                                        bytes.data(), bytes.size(), mask_u8, hdr, decode_err)) {
                                    throw std::runtime_error("Failed to decode cached GSMK mask: " + decode_err);
                                }
                                auto uploaded = upload_bytes_pinned_async(
                                    mask_u8.data(), mask_u8.size(),
                                    geosun::splat::core::TensorShape(
                                        {static_cast<size_t>(hdr.height), static_cast<size_t>(hdr.width)}),
                                    geosun::splat::core::DataType::UInt8,
                                    decode_stream_);
                                mask_tensor = geosun::splat::core::cuda::normalize_mask_bytes(uploaded);
                            } else if (is_lossless_sidecar_cache(bytes)) {
                                // UINT8 sidecars decode to raw bytes; UINT16 sidecars (16-bit alpha)
                                // decode to normalized Float32.
                                auto raw = decode_lossless_sidecar_to_gpu(
                                    bytes, decode_stream_, false, true, !batch[i].alpha_is_transparency,
                                    &PipelinedImageLoader::pinned_upload_callback, this);
                                mask_tensor = raw.dtype() == geosun::splat::core::DataType::UInt8
                                                  ? geosun::splat::core::cuda::normalize_mask_bytes(raw)
                                                  : raw;
                            } else {
                                mask_tensor = decoder->load_image_from_memory_gpu(
                                    bytes, 1, 0, decode_stream_, DecodeFormat::Mask);
                            }

                            if (!mask_tensor.is_valid() || mask_tensor.numel() == 0) {
                                LOG_WARN("[PipelinedImageLoader] GPU mask decode failed for {}",
                                         geosun::splat::core::path_to_utf8(batch[i].path));
                                throw std::runtime_error("Invalid mask tensor");
                            }

                            if (batch[i].mask_params.invert)
                                mask_tensor = mask_tensor * -1.0f + 1.0f;
                            mask_tensor = process_mask(std::move(mask_tensor), batch[i].mask_params.threshold);
                            try_complete_pair(batch[i].sequence_id, batch[i].loader_generation,
                                              std::nullopt, std::move(mask_tensor), nullptr);

                        } else {
                            const bool decode_from_base_cache = batch[i].needs_processing;
                            auto tensor = decoder->load_image_from_memory_gpu(
                                *batch[i].jpeg_data,
                                decode_from_base_cache ? batch[i].params.resize_factor : 1,
                                decode_from_base_cache ? batch[i].params.max_width : 0,
                                batch[i].params.cuda_stream,
                                DecodeFormat::RGB,
                                batch[i].params.output_uint8);

                            if (!tensor.is_valid() || tensor.numel() == 0) {
                                LOG_WARN("[PipelinedImageLoader] GPU decode failed for {}",
                                         geosun::splat::core::path_to_utf8(batch[i].path));
                                throw std::runtime_error("Invalid tensor");
                            }

                            if (decode_from_base_cache) {
                                write_derived_cache(tensor, batch[i].cache_key,
                                                    batch[i].params.cuda_stream, batch[i].params);
                            }

                            try_complete_pair(batch[i].sequence_id, batch[i].loader_generation,
                                              std::move(tensor), std::nullopt, nullptr);
                        }
                    } catch (...) {
                        auto& item = batch[i];
                        const auto message =
                            describe_current_exception("GPU JPEG decoder exception");
                        if (item.is_cache_hit) {
                            const char* kind = item.is_depth    ? "depth sidecar"
                                               : item.is_normal ? "normal sidecar"
                                               : item.is_mask   ? "mask"
                                                                : "image";
                            LOG_WARN("[PipelinedImageLoader] Cached {} decode failed for {}; "
                                     "evicting cache entry and reprocessing: {}",
                                     kind,
                                     geosun::splat::core::path_to_utf8(item.path),
                                     message);
                            invalidate_cache_entry(item.cache_key);
                        }
                        item.is_cache_hit = false;
                        item.needs_processing = true;
                        if (item.raw_bytes.empty()) {
                            try {
                                item.raw_bytes = read_file(item.path);
                            } catch (...) {
                                const auto ex = std::current_exception();
                                const auto failure_message = describe_current_exception(
                                    "failed to read sidecar for decoder fallback");
                                const auto error_code = is_any_oom_exception(ex)
                                                            ? geosun::splat::ErrorCode::ResourceExhausted
                                                            : geosun::splat::ErrorCode::DataLoss;
                                std::unique_lock<std::mutex> lock(pending_pairs_mutex_);
                                if (item.is_mask || item.is_depth || item.is_normal) {
                                    const auto kind = item.is_mask    ? SidecarKind::Mask
                                                      : item.is_depth ? SidecarKind::Depth
                                                                      : SidecarKind::Normal;
                                    fail_sidecar_locked(item.sequence_id, item.loader_generation,
                                                        kind, item.path,
                                                        failure_message, lock, error_code);
                                } else {
                                    lock.unlock();
                                    publish_image_failure(
                                        item.sequence_id,
                                        item.loader_generation,
                                        item.path,
                                        failure_message,
                                        {},
                                        error_code);
                                }
                                continue;
                            }
                        }
                        cold_queue_.push(std::move(item));
                    }
                }

                std::lock_guard<std::mutex> lock(stats_mutex_);
                ++stats_.gpu_batch_decodes;
                stats_.total_decode_calls += batch.size();

                record_decode_latency(std::chrono::duration<double, std::milli>(
                                          std::chrono::steady_clock::now() - decode_begin)
                                          .count() /
                                      std::max<size_t>(1, batch.size()));

            } catch (...) {
                LOG_ERROR("[PipelinedImageLoader] Batch decode error: {}",
                          describe_current_exception("GPU JPEG decoder exception"));
                for (auto& item : batch) {
                    item.is_cache_hit = false;
                    item.needs_processing = true;
                    if (item.raw_bytes.empty()) {
                        try {
                            item.raw_bytes = read_file(item.path);
                        } catch (...) {
                            const auto ex = std::current_exception();
                            const auto failure_message = describe_current_exception(
                                "failed to read sidecar for decoder fallback");
                            const auto error_code = is_any_oom_exception(ex)
                                                        ? geosun::splat::ErrorCode::ResourceExhausted
                                                        : geosun::splat::ErrorCode::DataLoss;
                            std::unique_lock<std::mutex> lock(pending_pairs_mutex_);
                            if (item.is_mask || item.is_depth || item.is_normal) {
                                const auto kind = item.is_mask    ? SidecarKind::Mask
                                                  : item.is_depth ? SidecarKind::Depth
                                                                  : SidecarKind::Normal;
                                fail_sidecar_locked(item.sequence_id, item.loader_generation,
                                                    kind, item.path,
                                                    failure_message, lock, error_code);
                            } else {
                                lock.unlock();
                                publish_image_failure(
                                    item.sequence_id,
                                    item.loader_generation,
                                    item.path,
                                    failure_message,
                                    {},
                                    error_code);
                            }
                            continue;
                        }
                    }
                    cold_queue_.push(std::move(item));
                }
                record_decode_latency(std::chrono::duration<double, std::milli>(
                                          std::chrono::steady_clock::now() - decode_begin)
                                          .count() /
                                      std::max<size_t>(1, batch.size()));
            }
        }
    }

    void PipelinedImageLoader::cold_process_thread_func() {
        const cudaStream_t sidecar_stream = sidecar_stream_;
        while (running_) {
            PrefetchedImage item;
            try {
                item = cold_queue_.pop();
            } catch (const std::runtime_error&) {
                break;
            }
            const std::uint64_t drop_epoch_before =
                host_cache_drop_epoch_.load(std::memory_order_acquire);

            try {
                const geosun::splat::core::CUDAStreamGuard worker_stream_guard(sidecar_stream);

                // Fast parallel path for cached sidecars (mask / depth / normal):
                // zlib decompression and pinned H2D upload run concurrently across all cold
                // workers without touching the nvJPEG decoder pool.
                if (item.is_cache_hit && item.jpeg_data &&
                    (item.is_depth || item.is_normal || item.is_mask)) {
                    bool cached_ok = false;
                    try {
                        if (item.is_depth || item.is_normal) {
                            auto sidecar = decode_cached_sidecar(item, sidecar_stream);
                            if (!sidecar.is_valid() || sidecar.numel() == 0) {
                                throw std::runtime_error("Invalid sidecar tensor");
                            }
                            auto ready_event = record_sidecar_ready_event(sidecar_stream);
                            if (item.is_depth) {
                                try_complete_pair(
                                    item.sequence_id,
                                    item.loader_generation,
                                    std::nullopt,
                                    std::nullopt,
                                    nullptr,
                                    std::move(sidecar),
                                    std::nullopt,
                                    ready_event);
                            } else {
                                try_complete_pair(
                                    item.sequence_id,
                                    item.loader_generation,
                                    std::nullopt,
                                    std::nullopt,
                                    nullptr,
                                    std::nullopt,
                                    std::move(sidecar),
                                    ready_event);
                            }
                            cached_ok = true;
                        } else if (item.is_mask) {
                            geosun::splat::core::Tensor mask_tensor;
                            const auto& bytes = *item.jpeg_data;
                            if (is_raw_pixel_cache(bytes)) {
                                const auto upload_fn = [this](const void* src, size_t nbytes,
                                                              const geosun::splat::core::TensorShape& shape,
                                                              geosun::splat::core::DataType dtype, cudaStream_t s) {
                                    return upload_bytes_pinned_async(src, nbytes, shape, dtype, s);
                                };
                                mask_tensor = geosun::splat::core::cuda::normalize_mask_bytes(
                                    decode_raw_pixel_cache(bytes, sidecar_stream, upload_fn));
                            } else if (geosun::splat::core::is_gsmk_mask(bytes)) {
                                geosun::splat::core::GsmkHeader hdr{};
                                std::vector<uint8_t> mask_u8;
                                std::string decode_err;
                                if (!geosun::splat::core::decode_gsmk_mask_u8(
                                        bytes.data(), bytes.size(), mask_u8, hdr, decode_err)) {
                                    throw std::runtime_error("Failed to decode cached GSMK mask: " + decode_err);
                                }
                                auto uploaded = upload_bytes_pinned_async(
                                    mask_u8.data(), mask_u8.size(),
                                    geosun::splat::core::TensorShape(
                                        {static_cast<size_t>(hdr.height), static_cast<size_t>(hdr.width)}),
                                    geosun::splat::core::DataType::UInt8,
                                    sidecar_stream);
                                mask_tensor = geosun::splat::core::cuda::normalize_mask_bytes(uploaded);
                            } else if (is_lossless_sidecar_cache(bytes)) {
                                auto raw = decode_lossless_sidecar_to_gpu(
                                    bytes, sidecar_stream, false, true, !item.alpha_is_transparency,
                                    &PipelinedImageLoader::pinned_upload_callback, this);
                                mask_tensor = raw.dtype() == geosun::splat::core::DataType::UInt8
                                                  ? geosun::splat::core::cuda::normalize_mask_bytes(raw)
                                                  : raw;
                            } else {
                                auto dec = acquire_jpeg_decoder(config_.decoder_pool_size);
                                mask_tensor = dec->load_image_from_memory_gpu(
                                    bytes, 1, 0, sidecar_stream, DecodeFormat::Mask);
                            }
                            if (!mask_tensor.is_valid() || mask_tensor.numel() == 0) {
                                throw std::runtime_error("Invalid mask tensor");
                            }
                            if (item.mask_params.invert) {
                                mask_tensor = mask_tensor * -1.0f + 1.0f;
                            }
                            mask_tensor = process_mask(std::move(mask_tensor), item.mask_params.threshold);
                            try_complete_pair(item.sequence_id, item.loader_generation,
                                              std::nullopt, std::move(mask_tensor), nullptr);
                            cached_ok = true;
                        }
                    } catch (...) {
                        const char* kind = item.is_depth    ? "depth sidecar"
                                           : item.is_normal ? "normal sidecar"
                                                            : "mask";
                        LOG_WARN("[PipelinedImageLoader] Cached {} decode failed for {}; "
                                 "evicting cache entry and reprocessing: {}",
                                 kind,
                                 geosun::splat::core::path_to_utf8(item.path),
                                 describe_current_exception("cached sidecar decode exception"));
                        invalidate_cache_entry(item.cache_key);
                        item.is_cache_hit = false;
                        item.needs_processing = true;
                        item.jpeg_data.reset();
                        if (!is_regular_file_no_throw(item.path)) {
                            const auto skind = item.is_mask    ? SidecarKind::Mask
                                               : item.is_depth ? SidecarKind::Depth
                                                               : SidecarKind::Normal;
                            std::unique_lock<std::mutex> lock(pending_pairs_mutex_);
                            fail_sidecar_locked(item.sequence_id, item.loader_generation,
                                                skind, item.path,
                                                "file does not exist or is not a regular file", lock);
                            continue;
                        }
                        if (item.is_alpha_mask) {
                            // Re-extract only the RGBA alpha channel (RGB was already dispatched separately).
                            const auto rgba = load_rgba_image_cpu_decoded(
                                item.path,
                                item.params.resize_factor,
                                item.params.max_width,
                                sidecar_stream,
                                !item.alpha_is_transparency, nullptr,
                                item.mask_params.nearest || item.params.mask_nearest);
                            auto alpha = rgba.slice(0, 3, 4).squeeze(0).contiguous();
                            alpha.sync_to_stream(sidecar_stream);
                            const size_t alpha_h = alpha.shape()[0];
                            const size_t alpha_w = alpha.shape()[1];
                            auto alpha_u16 = geosun::splat::core::Tensor::empty(
                                alpha.shape(), geosun::splat::core::Device::CUDA, geosun::splat::core::DataType::Float16);
                            cuda::launch_float32_hwc_to_uint16_hwc(
                                alpha.ptr<float>(), reinterpret_cast<uint16_t*>(alpha_u16.data_ptr()),
                                alpha_h, alpha_w, 1, sidecar_stream);
                            if (item.alpha_is_transparency) {
                                cuda::launch_uint16_hwc_to_float32_hwc(
                                    reinterpret_cast<const uint16_t*>(alpha_u16.data_ptr()), alpha.ptr<float>(),
                                    alpha_h, alpha_w, 1, sidecar_stream);
                            } else {
                                geosun::splat::core::cuda::normalize_mask_u16(
                                    reinterpret_cast<const uint16_t*>(alpha_u16.data_ptr()), alpha.ptr<float>(),
                                    alpha_h * alpha_w, sidecar_stream);
                            }
                            if (use_gpu_jpeg_decoder()) {
                                try {
                                    auto alpha_bytes = encode_grayscale_to_lossless_sidecar(alpha, sidecar_stream, false);
                                    put_in_jpeg_cache(item.cache_key,
                                                      std::make_shared<std::vector<uint8_t>>(std::move(alpha_bytes)));
                                } catch (...) {
                                }
                            }
                            float* const alpha_ptr = alpha.ptr<float>();
                            if (item.mask_params.invert)
                                cuda::launch_mask_invert(alpha_ptr, alpha_h, alpha_w, sidecar_stream);
                            if (item.mask_params.threshold > 0)
                                cuda::launch_mask_threshold(alpha_ptr, alpha_h, alpha_w, item.mask_params.threshold, sidecar_stream);
                            alpha = process_mask(std::move(alpha), item.mask_params.threshold);
                            try_complete_pair(item.sequence_id, item.loader_generation,
                                              std::nullopt, std::move(alpha), nullptr);
                            continue;
                        }
                        if (item.is_mask && item.raw_bytes.empty() && use_gpu_jpeg_decoder()) {
                            item.raw_bytes = read_file(item.path);
                            item.is_original_jpeg = is_jpeg_data(item.raw_bytes);
                        }
                    }
                    if (cached_ok) {
                        std::lock_guard<std::mutex> lock(stats_mutex_);
                        ++stats_.total_decode_calls;
                        continue;
                    }
                }

                // Wait before acquiring a decoder: with one cold worker/decoder,
                // the sidecar queued ahead of this image must remain runnable.
                if (item.rgb_mask_source.valid()) {
                    try {
                        item.rgb_mask = item.rgb_mask_source.get();
                    } catch (...) {
                        LOG_DEBUG("Source mask sharing unavailable; retrying the regular fill decode");
                    }
                }
                auto decoder = use_gpu_jpeg_decoder() ? acquire_jpeg_decoder(config_.decoder_pool_size) : nullptr;

                if (item.alpha_as_mask) {
                    item.params.cuda_stream = sidecar_stream;
                    const MaskedImageFill fill{.alpha = true, .invert = item.alpha_mask_params.invert, .threshold = item.alpha_mask_params.threshold, .keep_high_band = item.mask_keep_high_band, .keep_segment_band = item.mask_keep_segment_band};
                    const auto rgba = load_rgba_image_cpu_decoded(
                        item.path,
                        item.params.resize_factor,
                        item.params.max_width,
                        sidecar_stream,
                        !item.alpha_is_transparency, item.fill_masked_rgb ? &fill : nullptr,
                        item.alpha_mask_params.nearest || item.mask_keep_high_band);
                    const size_t H = rgba.shape()[1];
                    const size_t W = rgba.shape()[2];
                    auto rgb = rgba.slice(0, 0, 3).contiguous();
                    auto alpha = rgba.slice(0, 3, 4).squeeze(0).contiguous();
                    rgb.sync_to_stream(sidecar_stream);
                    alpha.sync_to_stream(sidecar_stream);
                    if (item.params.output_uint8) {
                        auto rgb_uint8 = geosun::splat::core::Tensor::empty(
                            rgb.shape(), geosun::splat::core::Device::CUDA, geosun::splat::core::DataType::UInt8);
                        cuda::launch_float32_chw_to_uint8_chw(
                            rgb.ptr<float>(), rgb_uint8.ptr<uint8_t>(), H, W, 3, sidecar_stream);
                        rgb = std::move(rgb_uint8);
                    }

                    // Later epochs read alpha back from its 16-bit cache: put the first load on the same grid.
                    {
                        const size_t alpha_h = alpha.shape()[0];
                        const size_t alpha_w = alpha.shape()[1];
                        auto alpha_u16 = geosun::splat::core::Tensor::empty(
                            alpha.shape(), geosun::splat::core::Device::CUDA, geosun::splat::core::DataType::Float16);
                        cuda::launch_float32_hwc_to_uint16_hwc(
                            alpha.ptr<float>(), reinterpret_cast<uint16_t*>(alpha_u16.data_ptr()),
                            alpha_h, alpha_w, 1, sidecar_stream);
                        if (item.alpha_is_transparency) {
                            cuda::launch_uint16_hwc_to_float32_hwc(
                                reinterpret_cast<const uint16_t*>(alpha_u16.data_ptr()), alpha.ptr<float>(),
                                alpha_h, alpha_w, 1, sidecar_stream);
                        } else {
                            geosun::splat::core::cuda::normalize_mask_u16(
                                reinterpret_cast<const uint16_t*>(alpha_u16.data_ptr()), alpha.ptr<float>(),
                                alpha_h * alpha_w, sidecar_stream);
                        }
                    }

                    if (decoder) {
                        try {
                            write_derived_cache(rgb, item.cache_key, sidecar_stream, item.params);

                            auto alpha_params = item.params;
                            alpha_params.mask_nearest = item.alpha_mask_params.nearest || item.mask_keep_high_band;
                            const auto alpha_key = make_mask_cache_key(item.path, alpha_params) + (item.alpha_is_transparency ? "_transparency" : "");
                            auto alpha_bytes = encode_grayscale_to_lossless_sidecar(alpha, sidecar_stream, false);
                            put_in_jpeg_cache(alpha_key,
                                              std::make_shared<std::vector<uint8_t>>(std::move(alpha_bytes)));
                        } catch (...) {
                        }
                    }

                    float* const alpha_ptr = alpha.ptr<float>();
                    const size_t alpha_h = alpha.shape()[0];
                    const size_t alpha_w = alpha.shape()[1];
                    if (item.alpha_mask_params.invert)
                        cuda::launch_mask_invert(alpha_ptr, alpha_h, alpha_w, sidecar_stream);
                    if (item.alpha_mask_params.threshold > 0)
                        cuda::launch_mask_threshold(alpha_ptr, alpha_h, alpha_w, item.alpha_mask_params.threshold, sidecar_stream);
                    alpha = process_mask(std::move(alpha), item.alpha_mask_params.threshold);

                    try_complete_pair(item.sequence_id, item.loader_generation,
                                      std::move(rgb), std::move(alpha), nullptr);

                } else if (item.is_mask || item.is_depth) {
                    const cudaStream_t aux_stream = sidecar_stream;
                    const geosun::splat::core::CUDAStreamGuard stream_guard(aux_stream);
                    geosun::splat::core::Tensor aux_tensor;
                    geosun::splat::core::Tensor depth_samples_u8; // an 8-bit depth file's samples, for the cache
                    bool used_gpu = false;
                    bool float_depth = false;
                    bool depth_cache_written = false;
                    bool share_processed_mask_source = false;
                    auto extension = geosun::splat::core::path_to_utf8(item.path.extension());
                    std::transform(extension.begin(), extension.end(), extension.begin(), [](unsigned char ch) {
                        return static_cast<char>(std::tolower(ch));
                    });
                    const bool is_jpeg_sidecar = (extension == ".jpg" || extension == ".jpeg");
                    const bool is_gsd_depth = item.is_depth && extension == ".gsd";
                    // GPU JPEG decode is 8-bit; 16-bit depth priors must keep their precision.
                    const bool depth_16bit =
                        item.is_depth && !is_gsd_depth && stb_is_16_bit(item.path);

                    // Depth sidecars keep their first-touch 16-bit PNG precision by
                    // decoding with stb before the processed tensor is transcoded.
                    if (decoder && is_jpeg_sidecar && !item.is_depth) {
                        try {
                            const GpuJpegSlotGuard slot;
                            const auto mask_decode_format =
                                item.params.mask_nearest ? DecodeFormat::MaskNearest : DecodeFormat::Mask;
                            const int rf = item.mask_source_promise ? 1 : item.params.resize_factor;
                            const int mw = item.mask_source_promise ? 0 : item.params.max_width;
                            const auto fmt = item.is_mask ? mask_decode_format : DecodeFormat::Grayscale;
                            aux_tensor = !item.raw_bytes.empty()
                                             ? decoder->load_image_from_memory_gpu(item.raw_bytes, rf, mw, aux_stream, fmt)
                                             : decoder->load_image_gpu(item.path, rf, mw, aux_stream, fmt);
                            item.raw_bytes.clear();
                            item.raw_bytes.shrink_to_fit();
                            used_gpu = true;
                        } catch (...) {
                        }
                    }

                    std::vector<uint8_t> gsmk_passthrough;
                    if (!used_gpu && item.is_mask) {
                        const bool is_gsmk_sidecar =
                            (extension == ".gsmk") ||
                            (!item.raw_bytes.empty() && geosun::splat::core::is_gsmk_mask(item.raw_bytes));
                        if (is_gsmk_sidecar) {
                            std::vector<uint8_t> gsmk_bytes =
                                !item.raw_bytes.empty() ? std::move(item.raw_bytes) : read_file(item.path);
                            item.raw_bytes.clear();
                            item.raw_bytes.shrink_to_fit();
                            geosun::splat::core::GsmkHeader hdr{};
                            std::vector<uint8_t> mask_u8;
                            std::string decode_err;
                            if (!geosun::splat::core::decode_gsmk_mask_u8(
                                    gsmk_bytes.data(), gsmk_bytes.size(), mask_u8, hdr, decode_err)) {
                                throw std::runtime_error("Failed to decode GSMK mask: " + decode_err);
                            }
                            const int src_w = static_cast<int>(hdr.width);
                            const int src_h = static_cast<int>(hdr.height);
                            const geosun::splat::core::TensorShape shape(
                                {static_cast<size_t>(src_h), static_cast<size_t>(src_w)});
                            auto gpu_u8 = upload_bytes_pinned_async(
                                mask_u8.data(), mask_u8.size(), shape,
                                geosun::splat::core::DataType::UInt8, aux_stream);
                            const auto [target_w, target_h] = sidecar_target_size(item, src_w, src_h);
                            if (item.mask_source_promise) {
                                aux_tensor = geosun::splat::core::cuda::normalize_mask_bytes(gpu_u8);
                                if (target_w == src_w && target_h == src_h) {
                                    gsmk_passthrough = std::move(gsmk_bytes);
                                }
                            } else if (target_w != src_w || target_h != src_h) {
                                aux_tensor = item.params.mask_nearest
                                                 ? geosun::splat::core::resize_mask_nearest(gpu_u8, target_h, target_w, aux_stream)
                                                 : geosun::splat::core::lanczos_resize_grayscale(gpu_u8, target_h, target_w, 2, aux_stream, true);
                            } else {
                                aux_tensor = geosun::splat::core::cuda::normalize_mask_bytes(gpu_u8);
                                gsmk_passthrough = std::move(gsmk_bytes);
                            }
                            used_gpu = true;
                        } else {
                            auto mask_params = item.params;
                            mask_params.cuda_stream = aux_stream;
                            mask_params.resize_factor = item.mask_source_promise ? 1 : item.params.resize_factor;
                            mask_params.max_width = item.mask_source_promise ? 0 : item.params.max_width;
                            aux_tensor = load_mask_image_cpu_decoded(item.path, mask_params).squeeze(0);
                            used_gpu = true;
                        }
                    }
                    if (item.mask_source_promise && used_gpu) {
                        if (!aux_tensor.is_valid() || aux_tensor.ndim() != 2)
                            throw std::runtime_error("Mask preprocessing produced an invalid tensor");
                        const int src_h = static_cast<int>(aux_tensor.shape()[0]);
                        const int src_w = static_cast<int>(aux_tensor.shape()[1]);
                        const auto [target_w, target_h] = sidecar_target_size(item, src_w, src_h);
                        if (target_w != src_w || target_h != src_h) {
                            item.mask_source_promise->set_value(aux_tensor);
                            aux_tensor = item.params.mask_nearest
                                             ? geosun::splat::core::resize_mask_nearest(aux_tensor, target_h, target_w, aux_stream)
                                             : geosun::splat::core::lanczos_resize_grayscale(aux_tensor, target_h, target_w, 2, aux_stream, true);
                        } else {
                            // The source and processed grids coincide. Share the
                            // final grid after quantization instead of copying it.
                            share_processed_mask_source = true;
                        }
                    }
                    if (!used_gpu) {
                        int src_w = 0;
                        int src_h = 0;
                        geosun::splat::core::Tensor gpu_gray;
                        if (is_gsd_depth) {
                            auto file_bytes = read_file(item.path);
                            geosun::splat::core::SupervisionMapHeader hdr{};
                            std::vector<uint16_t> depth_u16;
                            std::string decode_err;
                            if (!geosun::splat::core::decode_supervision_depth_u16(
                                    file_bytes.data(), file_bytes.size(), depth_u16, hdr, decode_err)) {
                                throw std::runtime_error("Failed to decode GSD depth: " + decode_err);
                            }
                            src_w = static_cast<int>(hdr.width);
                            src_h = static_cast<int>(hdr.height);
                            const geosun::splat::core::TensorShape shape(
                                {static_cast<size_t>(src_h), static_cast<size_t>(src_w)});
                            const size_t u16_bytes = depth_u16.size() * sizeof(uint16_t);
                            auto gpu_staging = upload_bytes_pinned_async(
                                depth_u16.data(), u16_bytes, shape, geosun::splat::core::DataType::Float16, aux_stream);
                            gpu_gray = geosun::splat::core::Tensor::empty(
                                shape, geosun::splat::core::Device::CUDA, geosun::splat::core::DataType::Float32);
                            gpu_gray.set_stream(aux_stream);
                            cuda::launch_uint16_hwc_to_float32_hwc(
                                reinterpret_cast<const uint16_t*>(gpu_staging.data_ptr()),
                                gpu_gray.ptr<float>(),
                                static_cast<size_t>(src_h), static_cast<size_t>(src_w), 1,
                                aux_stream);
                            if (item.prior_own_size && decoder) {
                                size_t reserved_depth_raw = 0;
                                try {
                                    if (reserve_raw_cache(u16_bytes)) {
                                        reserved_depth_raw = u16_bytes;
                                        put_in_jpeg_cache(
                                            item.cache_key,
                                            std::make_shared<std::vector<uint8_t>>(
                                                encode_u16_depth_cache_from_cpu(
                                                    depth_u16.data(),
                                                    static_cast<uint32_t>(src_h),
                                                    static_cast<uint32_t>(src_w))),
                                            reserved_depth_raw);
                                    } else {
                                        // Already compact Zstd-compressed GSD on disk: cache bytes directly
                                        // without paying zlib re-compression CPU cost.
                                        put_in_jpeg_cache(
                                            item.cache_key,
                                            std::make_shared<std::vector<uint8_t>>(std::move(file_bytes)));
                                    }
                                    depth_cache_written = true;
                                } catch (...) {
                                    if (reserved_depth_raw > 0) {
                                        subtract_clamped(raw_cache_bytes_, reserved_depth_raw);
                                    }
                                    LOG_DEBUG("[PipelinedImageLoader] Direct GSD depth cache write skipped for {}: {}",
                                              geosun::splat::core::path_to_utf8(item.path),
                                              describe_current_exception("gsd depth cache"));
                                }
                            }
                        } else if (depth_16bit) {
                            int channels = 0;
                            const std::unique_ptr<stbi_us, decltype(&stbi_image_free)> gray16(
                                stb_load_16(item.path, &src_w, &src_h, &channels, 1), &stbi_image_free);
                            if (!gray16)
                                throw std::runtime_error("Failed to decode 16-bit depth");
                            const geosun::splat::core::TensorShape shape(
                                {static_cast<size_t>(src_h), static_cast<size_t>(src_w)});
                            const size_t u16_bytes =
                                static_cast<size_t>(src_h) * static_cast<size_t>(src_w) * sizeof(uint16_t);
                            // Float16 is only a 2-byte container for the uint16 samples (no UInt16 dtype).
                            auto gpu_staging = upload_bytes_pinned_async(
                                gray16.get(), u16_bytes, shape, geosun::splat::core::DataType::Float16, aux_stream);
                            gpu_gray = geosun::splat::core::Tensor::empty(
                                shape, geosun::splat::core::Device::CUDA, geosun::splat::core::DataType::Float32);
                            gpu_gray.set_stream(aux_stream);
                            cuda::launch_uint16_hwc_to_float32_hwc(
                                reinterpret_cast<const uint16_t*>(gpu_staging.data_ptr()),
                                gpu_gray.ptr<float>(),
                                static_cast<size_t>(src_h), static_cast<size_t>(src_w), 1,
                                aux_stream);
                            // Cache directly from CPU uint16 samples while they are resident — avoids
                            // GPU f32->u16 roundtrip, Stream-0 D2H, and Epoch 2 zlib uncompress.
                            if (item.prior_own_size && decoder) {
                                size_t reserved_depth_raw = 0;
                                try {
                                    if (reserve_raw_cache(u16_bytes)) {
                                        reserved_depth_raw = u16_bytes;
                                        put_in_jpeg_cache(
                                            item.cache_key,
                                            std::make_shared<std::vector<uint8_t>>(
                                                encode_u16_depth_cache_from_cpu(
                                                    gray16.get(),
                                                    static_cast<uint32_t>(src_h),
                                                    static_cast<uint32_t>(src_w))),
                                            reserved_depth_raw);
                                    } else {
                                        auto cpu_u16 = geosun::splat::core::Tensor::from_blob(
                                            gray16.get(), shape,
                                            geosun::splat::core::Device::CPU,
                                            geosun::splat::core::DataType::Float16);
                                        put_in_jpeg_cache(
                                            item.cache_key,
                                            std::make_shared<std::vector<uint8_t>>(
                                                encode_grayscale_to_lossless_sidecar(cpu_u16, nullptr, false)));
                                    }
                                    depth_cache_written = true;
                                } catch (...) {
                                    if (reserved_depth_raw > 0) {
                                        subtract_clamped(raw_cache_bytes_, reserved_depth_raw);
                                    }
                                    LOG_DEBUG("[PipelinedImageLoader] Direct u16 depth cache write skipped for {}: {}",
                                              geosun::splat::core::path_to_utf8(item.path),
                                              describe_current_exception("u16 depth cache"));
                                }
                            }
                        } else {
                            const auto [gray_data, w, h] = load_grayscale_stb(item.path);
                            if (gray_data) {
                                const std::unique_ptr<unsigned char, decltype(&stbi_image_free)> owned_gray(
                                    gray_data, &stbi_image_free);
                                src_w = w;
                                src_h = h;
                                const geosun::splat::core::TensorShape shape(
                                    {static_cast<size_t>(src_h), static_cast<size_t>(src_w)});
                                const size_t u8_bytes = static_cast<size_t>(src_h) * static_cast<size_t>(src_w);
                                gpu_gray = upload_bytes_pinned_async(
                                    owned_gray.get(), u8_bytes, shape, geosun::splat::core::DataType::UInt8, aux_stream);
                                if (item.is_depth && item.prior_own_size && decoder) {
                                    try {
                                        auto cpu_u8 = geosun::splat::core::Tensor::from_blob(
                                            owned_gray.get(), shape,
                                            geosun::splat::core::Device::CPU,
                                            geosun::splat::core::DataType::UInt8);
                                        put_in_jpeg_cache(
                                            item.cache_key,
                                            std::make_shared<std::vector<uint8_t>>(
                                                encode_grayscale_to_lossless_sidecar(cpu_u8, nullptr, true)));
                                        depth_cache_written = true;
                                    } catch (...) {
                                        LOG_DEBUG("[PipelinedImageLoader] Direct u8 depth cache write skipped for {}: {}",
                                                  geosun::splat::core::path_to_utf8(item.path),
                                                  describe_current_exception("u8 depth cache"));
                                    }
                                }
                            }
                            if (!gpu_gray.is_valid())
                                throw std::runtime_error(item.is_mask ? "Failed to decode mask" : "Failed to decode depth");
                        }

                        const auto [target_w, target_h] = sidecar_target_size(item, src_w, src_h);

                        if (item.is_depth) {
                            // At its own size, depth is cached as decoded, 8-bit samples as 8-bit, and
                            // the trainer fits it where the loss reads it.
                            if (item.prior_own_size && gpu_gray.dtype() == geosun::splat::core::DataType::UInt8)
                                depth_samples_u8 = gpu_gray;
                            if (gpu_gray.dtype() == geosun::splat::core::DataType::UInt8)
                                gpu_gray = gpu_gray.to(geosun::splat::core::DataType::Float32).div(255.0f);
                            if (item.prior_own_size) {
                                aux_tensor = std::move(gpu_gray);
                                (void)aux_tensor.ptr<float>(); // materialized before the ready event
                            } else {
                                aux_tensor = geosun::splat::core::resize_depth_prior(gpu_gray, target_h, target_w, aux_stream);
                            }
                        } else if (target_w != src_w || target_h != src_h) {
                            aux_tensor = item.params.mask_nearest
                                             ? geosun::splat::core::resize_mask_nearest(gpu_gray, target_h, target_w, aux_stream)
                                             : geosun::splat::core::lanczos_resize_grayscale(gpu_gray, target_h, target_w, 2, aux_stream, true);
                        } else if (gpu_gray.dtype() == geosun::splat::core::DataType::Float32) {
                            aux_tensor = std::move(gpu_gray);
                        } else {
                            aux_tensor = geosun::splat::core::cuda::normalize_mask_bytes(gpu_gray);
                        }
                    }

                    if (!aux_tensor.is_valid() || aux_tensor.ndim() != 2) {
                        throw std::runtime_error(
                            item.is_mask ? "Mask preprocessing produced an invalid tensor"
                                         : "Depth preprocessing produced an invalid tensor");
                    }
                    if (item.is_mask && aux_tensor.dtype() == geosun::splat::core::DataType::UInt8) {
                        aux_tensor = geosun::splat::core::cuda::normalize_mask_bytes(aux_tensor);
                    }
                    // The first visit must use the same bytes as every cache visit.
                    const size_t raw_mask_bytes = item.is_mask ? aux_tensor.numel() : size_t{0};
                    const bool cache_raw_mask = item.is_mask && reserve_raw_cache(raw_mask_bytes);
                    auto mask_bytes = item.is_mask ? geosun::splat::core::cuda::quantize_mask_to_byte_grid(
                                                         aux_tensor, cache_raw_mask || decoder || share_processed_mask_source)
                                                   : geosun::splat::core::Tensor{};
                    if (share_processed_mask_source)
                        item.mask_source_promise->set_value(mask_bytes);
                    if (cache_raw_mask) {
                        try {
                            put_in_jpeg_cache(
                                item.cache_key,
                                std::make_shared<std::vector<uint8_t>>(
                                    encode_raw_pixel_cache(mask_bytes, aux_stream)),
                                raw_mask_bytes);
                        } catch (...) {
                            subtract_clamped(raw_cache_bytes_, raw_mask_bytes);
                            LOG_DEBUG("[PipelinedImageLoader] Raw mask cache write skipped for {}: {}",
                                      geosun::splat::core::path_to_utf8(item.path), describe_current_exception("raw cache"));
                        }
                    } else if (item.is_mask && decoder) {
                        try {
                            if (!gsmk_passthrough.empty()) {
                                put_in_jpeg_cache(
                                    item.cache_key,
                                    std::make_shared<std::vector<uint8_t>>(std::move(gsmk_passthrough)));
                            } else {
                                auto sidecar_bytes = encode_grayscale_to_lossless_sidecar(mask_bytes, aux_stream, true);
                                put_in_jpeg_cache(item.cache_key,
                                                  std::make_shared<std::vector<uint8_t>>(std::move(sidecar_bytes)));
                            }
                        } catch (...) {
                            LOG_DEBUG("[PipelinedImageLoader] Mask cache encode skipped for {}: {}",
                                      geosun::splat::core::path_to_utf8(item.path),
                                      describe_current_exception("sidecar cache encode exception"));
                        }
                    }

                    if (item.is_mask) {
                        float* const mask_ptr = static_cast<float*>(aux_tensor.data_ptr());
                        const size_t mask_h = aux_tensor.shape()[0];
                        const size_t mask_w = aux_tensor.shape()[1];
                        if (item.mask_params.invert) {
                            cuda::launch_mask_invert(mask_ptr, mask_h, mask_w, aux_stream);
                        }
                        if (item.mask_params.threshold > 0) {
                            cuda::launch_mask_threshold(mask_ptr, mask_h, mask_w, item.mask_params.threshold, aux_stream);
                        }
                        aux_tensor = process_mask(std::move(aux_tensor), item.mask_params.threshold);
                    } else {
                        if (!item.prior_own_size && item.aux_target_width > 0 && item.aux_target_height > 0 &&
                            aux_tensor.ndim() == 2 &&
                            (static_cast<int>(aux_tensor.shape()[1]) != item.aux_target_width ||
                             static_cast<int>(aux_tensor.shape()[0]) != item.aux_target_height)) {
                            aux_tensor = geosun::splat::core::resize_depth_prior(
                                aux_tensor, item.aux_target_height, item.aux_target_width, aux_stream);
                        }
                        aux_tensor = aux_tensor.contiguous();
                    }
                    if (item.is_mask) {
                        try_complete_pair(item.sequence_id, item.loader_generation,
                                          std::nullopt, std::move(aux_tensor), nullptr);
                    } else {
                        if (decoder && !depth_cache_written) {
                            if (depth_samples_u8.is_valid())
                                write_sidecar_cache(depth_samples_u8, item, SidecarCacheFormat::Depth8, sidecar_stream);
                            else
                                write_sidecar_cache(aux_tensor, item,
                                                    float_depth ? SidecarCacheFormat::DepthFloat : SidecarCacheFormat::Depth,
                                                    sidecar_stream);
                        }
                        auto ready_event = record_sidecar_ready_event(sidecar_stream);
                        try_complete_pair(
                            item.sequence_id,
                            item.loader_generation,
                            std::nullopt,
                            std::nullopt,
                            nullptr,
                            std::move(aux_tensor),
                            std::nullopt,
                            ready_event);
                    }

                } else if (item.is_normal) {
                    const geosun::splat::core::CUDAStreamGuard stream_guard(sidecar_stream);
                    int src_w = 0;
                    int src_h = 0;
                    int channels = 0;
                    auto normal_ext = geosun::splat::core::path_to_utf8(item.path.extension());
                    std::transform(normal_ext.begin(), normal_ext.end(), normal_ext.begin(), [](unsigned char ch) {
                        return static_cast<char>(std::tolower(ch));
                    });
                    const bool is_gsn_normal = (normal_ext == ".gsn");
                    // GPU JPEG decode is 8-bit; 16-bit normal priors
                    // must keep their precision, so normal priors decode on CPU.
                    // The v = n*0.5 + 0.5 file encoding (with the sRGB display
                    // transform when the startup probe detected it), Y/Z flip,
                    // and world->camera rotation are all inverted in one GPU
                    // kernel; the loss re-normalizes per pixel, so resampling
                    // shrinkage is fine.
                    const bool normal_16bit = !is_gsn_normal && stb_is_16_bit(item.path);
                    bool normal_float = false;
                    bool normal_cache_written = false;
                    geosun::splat::core::Tensor gpu_staging;
                    if (is_gsn_normal) {
                        auto file_bytes = read_file(item.path);
                        geosun::splat::core::SupervisionMapHeader hdr{};
                        std::vector<uint8_t> uv_planar;
                        std::string decode_err;
                        if (!geosun::splat::core::decode_supervision_normal_oct16_planar(
                                file_bytes.data(), file_bytes.size(), uv_planar, hdr, decode_err)) {
                            throw std::runtime_error("Failed to decode GSN normal map: " + decode_err);
                        }
                        src_w = static_cast<int>(hdr.width);
                        src_h = static_cast<int>(hdr.height);
                        const geosun::splat::core::TensorShape shape(
                            {size_t{2}, static_cast<size_t>(src_h), static_cast<size_t>(src_w)});
                        const size_t oct16_bytes = uv_planar.size();
                        gpu_staging = upload_bytes_pinned_async(
                            uv_planar.data(), oct16_bytes, shape, geosun::splat::core::DataType::UInt8, sidecar_stream);
                        if (item.prior_own_size && decoder) {
                            size_t reserved_normal_raw = 0;
                            try {
                                if (reserve_raw_cache(oct16_bytes)) {
                                    reserved_normal_raw = oct16_bytes;
                                    put_in_jpeg_cache(
                                        item.cache_key,
                                        std::make_shared<std::vector<uint8_t>>(
                                            encode_oct16_normal_cache_from_cpu(
                                                uv_planar.data(),
                                                static_cast<uint32_t>(src_h),
                                                static_cast<uint32_t>(src_w))),
                                        reserved_normal_raw);
                                } else {
                                    // Already compact Zstd-compressed GSN on disk: cache bytes directly.
                                    put_in_jpeg_cache(
                                        item.cache_key,
                                        std::make_shared<std::vector<uint8_t>>(std::move(file_bytes)));
                                }
                                normal_cache_written = true;
                            } catch (...) {
                                if (reserved_normal_raw > 0) {
                                    subtract_clamped(raw_cache_bytes_, reserved_normal_raw);
                                }
                                LOG_DEBUG("[PipelinedImageLoader] Direct GSN normal cache write skipped for {}: {}",
                                          geosun::splat::core::path_to_utf8(item.path),
                                          describe_current_exception("gsn normal cache"));
                            }
                        }
                    } else if (normal_16bit) {
                        const std::unique_ptr<stbi_us, decltype(&stbi_image_free)> rgb16(
                            stb_load_16(item.path, &src_w, &src_h, &channels, 3), &stbi_image_free);
                        if (!rgb16)
                            throw std::runtime_error("Failed to decode 16-bit normal map");
                        const geosun::splat::core::TensorShape shape(
                            {static_cast<size_t>(src_h), static_cast<size_t>(src_w), 3});
                        const size_t rgb16_bytes =
                            static_cast<size_t>(src_h) * static_cast<size_t>(src_w) * 3u * sizeof(uint16_t);
                        // Float16 is only a 2-byte container for the uint16 samples (no UInt16 dtype).
                        gpu_staging = upload_bytes_pinned_async(
                            rgb16.get(), rgb16_bytes, shape, geosun::splat::core::DataType::Float16, sidecar_stream);
                        if (item.prior_own_size && decoder) {
                            try {
                                auto cpu_u16 = geosun::splat::core::Tensor::from_blob(
                                    rgb16.get(), shape,
                                    geosun::splat::core::Device::CPU, geosun::splat::core::DataType::Float16);
                                put_in_jpeg_cache(
                                    item.cache_key,
                                    std::make_shared<std::vector<uint8_t>>(
                                        encode_rgb_to_lossless_sidecar(cpu_u16, RgbLayout::HWC, nullptr)));
                                normal_cache_written = true;
                            } catch (...) {
                                LOG_DEBUG("[PipelinedImageLoader] Direct u16 normal cache write skipped for {}: {}",
                                          geosun::splat::core::path_to_utf8(item.path),
                                          describe_current_exception("u16 normal cache"));
                            }
                        }
                    } else {
                        const std::unique_ptr<stbi_uc, decltype(&stbi_image_free)> rgb8(
                            stb_load(item.path, &src_w, &src_h, &channels, 3), &stbi_image_free);
                        if (!rgb8)
                            throw std::runtime_error("Failed to decode normal map");
                        const geosun::splat::core::TensorShape shape(
                            {static_cast<size_t>(src_h), static_cast<size_t>(src_w), 3});
                        const size_t rgb8_bytes =
                            static_cast<size_t>(src_h) * static_cast<size_t>(src_w) * 3u;
                        gpu_staging = upload_bytes_pinned_async(
                            rgb8.get(), rgb8_bytes, shape, geosun::splat::core::DataType::UInt8, sidecar_stream);
                        if (item.prior_own_size && decoder) {
                            size_t reserved_normal_raw = 0;
                            try {
                                if (reserve_raw_cache(rgb8_bytes)) {
                                    reserved_normal_raw = rgb8_bytes;
                                    put_in_jpeg_cache(
                                        item.cache_key,
                                        std::make_shared<std::vector<uint8_t>>(
                                            encode_u8_normal_cache_from_cpu(
                                                rgb8.get(),
                                                static_cast<uint32_t>(src_h),
                                                static_cast<uint32_t>(src_w))),
                                        reserved_normal_raw);
                                } else {
                                    auto cpu_u8 = geosun::splat::core::Tensor::from_blob(
                                        rgb8.get(), shape,
                                        geosun::splat::core::Device::CPU, geosun::splat::core::DataType::UInt8);
                                    put_in_jpeg_cache(
                                        item.cache_key,
                                        std::make_shared<std::vector<uint8_t>>(
                                            encode_rgb_to_lossless_sidecar(cpu_u8, RgbLayout::HWC, nullptr)));
                                }
                                normal_cache_written = true;
                            } catch (...) {
                                if (reserved_normal_raw > 0) {
                                    subtract_clamped(raw_cache_bytes_, reserved_normal_raw);
                                }
                                LOG_DEBUG("[PipelinedImageLoader] Direct u8 normal cache write skipped for {}: {}",
                                          geosun::splat::core::path_to_utf8(item.path),
                                          describe_current_exception("u8 normal cache"));
                            }
                        }
                    }

                    // At their own size, normals are cached as the file's samples (8-bit stays
                    // 8-bit), every cached visit repeats the transform below, and the trainer fits
                    // them where the loss reads them.
                    if (item.prior_own_size && decoder && !normal_cache_written && !is_gsn_normal) {
                        write_sidecar_cache(gpu_staging, item,
                                            normal_float   ? SidecarCacheFormat::NormalSamplesFloat
                                            : normal_16bit ? SidecarCacheFormat::NormalSamples16
                                                           : SidecarCacheFormat::NormalSamples8,
                                            sidecar_stream);
                    }

                    const auto prior_transform = normal_prior_transform(item);

                    auto normal_tensor = geosun::splat::core::Tensor::empty(
                        geosun::splat::core::TensorShape(
                            {3, static_cast<size_t>(src_h), static_cast<size_t>(src_w)}),
                        geosun::splat::core::Device::CUDA, geosun::splat::core::DataType::Float32);
                    if (is_gsn_normal) {
                        cuda::launch_normal_prior_oct16_planar_to_float32_chw(
                            gpu_staging.ptr<uint8_t>(), normal_tensor.ptr<float>(),
                            static_cast<size_t>(src_h), static_cast<size_t>(src_w),
                            prior_transform, sidecar_stream);
                    } else if (normal_float) {
                        cuda::launch_normal_prior_f32_hwc_to_float32_chw(
                            gpu_staging.ptr<float>(), normal_tensor.ptr<float>(),
                            static_cast<size_t>(src_h), static_cast<size_t>(src_w),
                            prior_transform, sidecar_stream);
                    } else if (normal_16bit) {
                        cuda::launch_normal_prior_u16_hwc_to_float32_chw(
                            reinterpret_cast<const uint16_t*>(gpu_staging.data_ptr()),
                            normal_tensor.ptr<float>(),
                            static_cast<size_t>(src_h), static_cast<size_t>(src_w),
                            prior_transform, sidecar_stream);
                    } else {
                        cuda::launch_normal_prior_u8_hwc_to_float32_chw(
                            gpu_staging.ptr<uint8_t>(),
                            normal_tensor.ptr<float>(),
                            static_cast<size_t>(src_h), static_cast<size_t>(src_w),
                            prior_transform, sidecar_stream);
                    }

                    if (!item.prior_own_size) {
                        const auto [target_w, target_h] = sidecar_target_size(item, src_w, src_h);
                        normal_tensor = geosun::splat::core::resize_normal_prior(normal_tensor, target_h, target_w, sidecar_stream);
                    }

                    if (!normal_tensor.is_valid() || normal_tensor.ndim() != 3 || normal_tensor.shape()[0] != 3) {
                        throw std::runtime_error("Normal preprocessing produced an invalid tensor");
                    }

                    if (!item.prior_own_size && item.aux_target_width > 0 && item.aux_target_height > 0 &&
                        normal_tensor.ndim() == 3 &&
                        (static_cast<int>(normal_tensor.shape()[2]) != item.aux_target_width ||
                         static_cast<int>(normal_tensor.shape()[1]) != item.aux_target_height)) {
                        normal_tensor = geosun::splat::core::resize_normal_prior(
                            normal_tensor, item.aux_target_height, item.aux_target_width, sidecar_stream);
                    }
                    normal_tensor = normal_tensor.contiguous();
                    if (!normal_tensor.is_valid() || normal_tensor.ndim() != 3 || normal_tensor.shape()[0] != 3) {
                        throw std::runtime_error("Normal preprocessing produced an invalid tensor");
                    }
                    if (!item.prior_own_size && decoder)
                        write_sidecar_cache(normal_tensor, item, SidecarCacheFormat::Normal, sidecar_stream);
                    auto ready_event = record_sidecar_ready_event(sidecar_stream);

                    try_complete_pair(
                        item.sequence_id,
                        item.loader_generation,
                        std::nullopt,
                        std::nullopt,
                        nullptr,
                        std::nullopt,
                        std::move(normal_tensor),
                        ready_event);

                } else {
                    item.params.cuda_stream = sidecar_stream;
                    std::optional<MaskedImageFill> fill;
                    if (item.fill_masked_rgb && (item.rgb_mask_path || item.rgb_mask)) {
                        geosun::splat::core::Tensor mask;
                        auto mask_extension = item.rgb_mask_path ? geosun::splat::core::path_to_utf8(item.rgb_mask_path->extension()) : std::string{};
                        std::transform(mask_extension.begin(), mask_extension.end(), mask_extension.begin(), [](unsigned char ch) {
                            return static_cast<char>(std::tolower(ch));
                        });
                        if (item.rgb_mask)
                            mask = *item.rgb_mask;
                        else {
                            const bool jpeg_sidecar = mask_extension == ".jpg" || mask_extension == ".jpeg";
                            if (decoder && jpeg_sidecar) {
                                try {
                                    const GpuJpegSlotGuard slot;
                                    mask = decoder->load_image_gpu(*item.rgb_mask_path, 1, 0, sidecar_stream, DecodeFormat::Mask);
                                } catch (...) {
                                    LOG_DEBUG("Mask GPU decode unavailable for image fill; using CPU grayscale");
                                }
                            }
                            if (!mask.is_valid()) {
                                auto fill_mask_params = item.params;
                                fill_mask_params.resize_factor = 1;
                                fill_mask_params.max_width = 0;
                                fill_mask_params.mask_nearest = item.mask_params.nearest || item.mask_keep_high_band;
                                mask = load_mask_image_cpu_decoded(*item.rgb_mask_path, fill_mask_params).squeeze(0);
                            }
                        }
                        fill.emplace(MaskedImageFill{.mask = std::move(mask), .invert = item.mask_params.invert, .threshold = item.mask_params.threshold, .keep_high_band = item.mask_keep_high_band, .keep_segment_band = item.mask_keep_segment_band, .resize_factor = item.params.resize_factor, .max_width = item.params.max_width});
                        item.params.masked_fill = &*fill;
                    }
                    struct MaskedFillResetGuard {
                        const MaskedImageFill*& ptr;
                        ~MaskedFillResetGuard() noexcept { ptr = nullptr; }
                    } masked_fill_guard{item.params.masked_fill};
                    geosun::splat::core::Tensor decoded;
                    bool used_gpu = false;

                    if (decoder && item.is_original_jpeg) {
                        try {
                            const GpuJpegSlotGuard slot;
                            decoded = !item.raw_bytes.empty()
                                          ? decoder->load_image_from_memory_gpu(
                                                item.raw_bytes,
                                                item.params.resize_factor,
                                                item.params.max_width,
                                                sidecar_stream, DecodeFormat::RGB, item.params.output_uint8, item.params.masked_fill)
                                          : decoder->load_image_gpu(
                                                item.path,
                                                item.params.resize_factor,
                                                item.params.max_width,
                                                sidecar_stream, DecodeFormat::RGB, item.params.output_uint8, item.params.masked_fill);
                            item.raw_bytes.clear();
                            item.raw_bytes.shrink_to_fit();
                            used_gpu = true;
                        } catch (...) {
                        }
                    }

                    if (!used_gpu) {
                        if (!item.params.cuda_stream && sidecar_stream) {
                            item.params.cuda_stream = sidecar_stream;
                        }
                        decoded = decode_file_on_cpu(item.path, item.params);
                    }

                    if (decoder) {
                        write_derived_cache(decoded, item.cache_key, sidecar_stream, item.params);
                    }

                    try_complete_pair(item.sequence_id, item.loader_generation,
                                      std::move(decoded), std::nullopt, nullptr);
                }

            } catch (...) {
                item.params.masked_fill = nullptr;
                const auto ex = std::current_exception();
                const bool host_oom = is_host_oom_exception(ex);
                const auto error_code = is_any_oom_exception(ex)
                                            ? geosun::splat::ErrorCode::ResourceExhausted
                                            : geosun::splat::ErrorCode::DataLoss;
                if (item.mask_source_promise) {
                    try {
                        item.mask_source_promise->set_exception(ex);
                    } catch (const std::future_error&) {
                        // A later processing error cannot retract a source already shared with RGB.
                    }
                }
                std::string message;
                try {
                    message = describe_current_exception("non-standard image loader exception");
                } catch (...) {
                    message = "out of host memory";
                }
                if (host_oom && !item.host_oom_retried &&
                    !item.is_mask && !item.is_depth && !item.is_normal) {
                    const size_t dropped = release_host_cache(
                        std::numeric_limits<size_t>::max(), /*allow_spill=*/false);
                    const bool peer_dropped =
                        host_cache_drop_epoch_.load(std::memory_order_acquire) != drop_epoch_before;
                    if ((dropped > 0 || peer_dropped) && running_.load(std::memory_order_acquire)) {
                        if (dropped == 0) {
                            std::this_thread::yield();
                        }
                        try {
                            LOG_WARN("[PipelinedImageLoader] Host OOM decoding {}; dropped {:.1f} MiB "
                                     "host cache and retrying once",
                                     geosun::splat::core::path_to_utf8(item.path),
                                     static_cast<double>(dropped) / (1024.0 * 1024.0));
                        } catch (...) {
                        }
                        const size_t failed_seq = item.sequence_id;
                        const std::uint64_t failed_gen = item.loader_generation;
                        const std::filesystem::path failed_path = item.path;
                        item.host_oom_retried = true;
                        item.raw_bytes.clear();
                        item.raw_bytes.shrink_to_fit();
                        item.rgb_mask_source = {};
                        try {
                            (void)cold_queue_.push(std::move(item));
                            continue;
                        } catch (...) {
                            try {
                                publish_image_failure(failed_seq, failed_gen, failed_path, message, {}, error_code);
                            } catch (...) {
                            }
                            continue;
                        }
                    }
                }
                if (item.alpha_as_mask) {
                    try {
                        LOG_WARN("[PipelinedImageLoader] Alpha-as-mask failed {}: {} - loading as RGB",
                                 geosun::splat::core::path_to_utf8(item.path), message);
                    } catch (...) {
                    }
                    try {
                        auto decoded = decode_file_on_cpu(item.path, item.params);
                        {
                            std::lock_guard<std::mutex> lock(pending_pairs_mutex_);
                            if (auto it = pending_pairs_.find(item.sequence_id);
                                it != pending_pairs_.end() &&
                                it->second.loader_generation == item.loader_generation) {
                                it->second.mask_failed = true;
                                it->second.mask_expected = false;
                            }
                        }
                        try_complete_pair(item.sequence_id, item.loader_generation,
                                          std::move(decoded), std::nullopt, nullptr);
                    } catch (...) {
                        const auto fallback_ex = std::current_exception();
                        std::string fallback_message;
                        try {
                            fallback_message =
                                describe_current_exception("non-standard RGB fallback exception");
                        } catch (...) {
                            fallback_message = "out of host memory";
                        }
                        try {
                            LOG_ERROR("[PipelinedImageLoader] RGB fallback also failed {}: {}",
                                      geosun::splat::core::path_to_utf8(item.path),
                                      fallback_message);
                        } catch (...) {
                        }
                        try {
                            publish_image_failure(
                                item.sequence_id, item.loader_generation,
                                item.path, fallback_message, {},
                                is_any_oom_exception(fallback_ex)
                                    ? geosun::splat::ErrorCode::ResourceExhausted
                                    : geosun::splat::ErrorCode::DataLoss);
                        } catch (...) {
                        }
                    }
                } else if (item.is_mask || item.is_depth || item.is_normal) {
                    if (host_oom) {
                        const size_t cached = jpeg_cache_bytes_.load(std::memory_order_relaxed);
                        if (cached > 0) {
                            (void)release_host_cache(std::max<size_t>(cached / 2, size_t{1}),
                                                     /*allow_spill=*/false);
                        }
                    }
                    try {
                        LOG_WARN("[PipelinedImageLoader] Cold process {} error {}: {} - continuing without it",
                                 item.is_mask ? "mask" : (item.is_depth ? "depth" : "normal"),
                                 geosun::splat::core::path_to_utf8(item.path), message);
                    } catch (...) {
                    }
                    try {
                        std::unique_lock<std::mutex> lock(pending_pairs_mutex_);
                        const auto kind = item.is_mask    ? SidecarKind::Mask
                                          : item.is_depth ? SidecarKind::Depth
                                                          : SidecarKind::Normal;
                        fail_sidecar_locked(item.sequence_id, item.loader_generation,
                                            kind, item.path, message, lock, error_code);
                    } catch (...) {
                    }
                } else {
                    try {
                        LOG_ERROR("[PipelinedImageLoader] Cold process error {}: {}",
                                  geosun::splat::core::path_to_utf8(item.path), message);
                    } catch (...) {
                    }
                    try {
                        publish_image_failure(item.sequence_id, item.loader_generation,
                                              item.path, message, {}, error_code);
                    } catch (...) {
                    }
                }
            }
        }
    }

} // namespace geosun::splat::io
