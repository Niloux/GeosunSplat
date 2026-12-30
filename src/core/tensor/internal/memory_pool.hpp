/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/cuda_error.hpp"
#include "core/export.hpp"
#include "core/logger.hpp"
#include "core/pinned_memory_allocator.hpp"
#include "cuda_event_pool.hpp"
#include "gpu_slab_allocator.hpp"
#include "size_bucketed_pool.hpp"
#include "stream_lifetime.hpp"
#include <algorithm>
#include <chrono>
#include <cuda_runtime.h>
#include <iomanip>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <sstream>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace geosun::splat::core {

    static constexpr size_t SLAB_ALLOC_THRESHOLD = 256 * 1024;
    static constexpr size_t BUCKET_ALLOC_THRESHOLD = 16ULL * 1024 * 1024 * 1024;

    enum class AllocMethod : uint8_t { Slab,
                                       Bucketed,
                                       ExactCached,
                                       Async,
                                       Direct };

    enum class CudaStorageMode : uint8_t {
        Pooled,
        ExactAsync,
        Direct,
    };

    LFS_CORE_API void* allocate_cuda_storage(
        size_t bytes,
        cudaStream_t stream = nullptr,
        CudaStorageMode mode = CudaStorageMode::Pooled,
        const char* label = "tensor.storage",
        const char* operation = "tensor.allocate");

    // Multi-tier CUDA memory pool: slab (≤256KB), bucketed (≤16GB), cudaMallocAsync.
    class LFS_CORE_API CudaMemoryPool;

    // pool-liveness-aware free for Tensor storage deleters.
    // Returns the live pool pointer while CudaMemoryPool is constructed and
    // has not yet published shutdown to the process-wide atomic; nullptr after
    // Tensor::shutdown_memory_pool() clears that pointer. Prefer
    // safe_cuda_pool_deallocate in shared_ptr deleters so static/TLS Tensor
    // destruction after ordered teardown is a no-op instead of re-entering a
    // destroyed Meyers singleton (SIGSEGV / exit 139).
    [[nodiscard]] LFS_CORE_API CudaMemoryPool* try_live_cuda_memory_pool() noexcept;
    LFS_CORE_API void safe_cuda_pool_deallocate(void* ptr, cudaStream_t stream = nullptr) noexcept;

    class LFS_CORE_API CudaMemoryPool {
    public:
        static CudaMemoryPool& instance();

        class LFS_CORE_API LabelGuard {
        public:
            explicit LabelGuard(std::string_view label);
            ~LabelGuard();
            LabelGuard(const LabelGuard&) = delete;
            LabelGuard& operator=(const LabelGuard&) = delete;
            LabelGuard(LabelGuard&&) = delete;
            LabelGuard& operator=(LabelGuard&&) = delete;

        private:
            std::string previous_;
            bool active_ = false;
        };

        static std::string_view current_label() noexcept;

        void suspend_deallocations_for_process_exit() {
            suspend_deallocations_.store(true, std::memory_order_release);
        }

        void shutdown() {
            bool expected = false;
            if (!shutdown_.compare_exchange_strong(expected, true))
                return;
            if (suspend_deallocations_.load(std::memory_order_acquire)) {
                return;
            }
            // Cached async allocations remember the stream that ordered their
            // final use. Some short-lived decoder/upload lanes are already
            // retired by process shutdown, so those handles cannot be passed to
            // cudaFreeAsync. First establish device-wide completion, then make
            // every cache entry stream-independent before releasing storage.
            const cudaError_t sync_status = cudaDeviceSynchronize();
            if (sync_status == cudaSuccess) {
                GPUSlabAllocator::instance().merge_all_streams_into_virgin();
                SizeBucketedPool::instance().retag_all_streams(nullptr);
            } else {
                ensure_cuda_success(
                    sync_status, "cudaDeviceSynchronize(memory-pool shutdown)", {},
                    LFS_SOURCE_SITE_CURRENT(), CudaFailureDisposition::LogOnly);
            }
            {
                std::lock_guard<std::mutex> lock(map_mutex_);
                for (auto& [ptr, info] : allocation_map_) {
                    (void)ptr;
                    info.extra_fences.clear();
                    info.extra_streams.clear();
                }
                extra_stream_ptrs_.clear();
                non_null_extra_stream_entries_.store(0, std::memory_order_release);
            }
            SizeBucketedPool::instance().shutdown();
            GPUSlabAllocator::instance().shutdown();
            CudaEventPool::instance().shutdown();
        }

        void* allocate(size_t bytes, cudaStream_t stream = nullptr) {
            unretire_stream(stream);
            return allocate_cuda_storage(bytes, stream);
        }

        void* try_allocate(size_t bytes,
                           cudaStream_t stream = nullptr,
                           cudaError_t* failure_status = nullptr) {
            void* ptr = try_allocate_from_tiers(bytes, stream, failure_status);
            // A tier that ran out falls through to the next one. If that one
            // succeeds, its out-of-memory error must not stay pending: CUB
            // returns any pending error as its own, so the next scan, sort or
            // reduction would fail.
            if (ptr != nullptr && cudaPeekAtLastError() == cudaErrorMemoryAllocation) {
                (void)cudaGetLastError();
            }
            return ptr;
        }

        void* try_allocate_from_tiers(size_t bytes,
                                      cudaStream_t stream,
                                      cudaError_t* failure_status) {
            unretire_stream(stream);
            LFS_CUDA_BREADCRUMB_STREAM("tensor.pool.allocate", stream);
            if (failure_status) {
                *failure_status = cudaSuccess;
            }
            if (bytes == 0)
                return nullptr;

            if (shutdown_.load(std::memory_order_acquire)) {
                LOG_ERROR("Attempted to allocate CUDA memory after shutdown!");
                if (failure_status) {
                    *failure_status = cudaErrorUnknown;
                }
                return nullptr;
            }
            if (cuda_is_unavailable()) [[unlikely]] {
                if (failure_status) {
                    *failure_status = cudaErrorInitializationError;
                }
                return nullptr;
            }

            // release_stream() must see a reusable block either in its cache or
            // in allocation_map_. Cover cache removal, any cross-stream bridge,
            // and allocation tracking as one stream-routing operation; otherwise
            // a concurrent stream retirement can miss the block in transit and
            // destroy the stream that remains recorded as its home.
            std::shared_lock stream_routing_lock(stream_routing_mutex_);

            void* ptr = nullptr;

            // During training, route allocations >2 KiB past the slab allocator so
            // infrequent 8-256 KiB buffers (e.g. appearance grids, small aux arrays)
            // don't pin up to six 8 MiB slabs (~48 MiB) in VRAM.
            const size_t slab_threshold = SizeBucketedPool::instance().is_training_active()
                                              ? size_t{2048}
                                              : SLAB_ALLOC_THRESHOLD;
            if (bytes <= slab_threshold && slab_enabled_) {
                ptr = GPUSlabAllocator::instance().allocate(bytes, stream);
                if (ptr) {
                    stats_.slab_allocs.fetch_add(1, std::memory_order_relaxed);
                    stats_.slab_bytes.fetch_add(bytes, std::memory_order_relaxed);
                    track_allocation(ptr, bytes, AllocMethod::Slab, stream);
                    return ptr;
                }
            }

            if (bytes <= BUCKET_ALLOC_THRESHOLD && SizeBucketedPool::instance().may_cache(bytes)) {
                ptr = SizeBucketedPool::instance().try_allocate_cached(bytes, stream);
                if (ptr) {
                    stats_.bucket_cache_hits.fetch_add(1, std::memory_order_relaxed);
                    stats_.bucket_bytes.fetch_add(bytes, std::memory_order_relaxed);
                    track_allocation(ptr, bytes, AllocMethod::Bucketed, stream);
                    return ptr;
                }

                const size_t bucket_size = SizeBucketedPool::get_bucket_size(bytes);

#if CUDART_VERSION >= 12080
                const auto pre_call_state = sample_cuda_pre_call_state(stream);
                cudaError_t err = cudaMallocAsync(&ptr, bucket_size, stream);
                if (err == cudaSuccess) {
                    SizeBucketedPool::instance().account_live_allocation(bytes);
                    stats_.bucket_allocs.fetch_add(1, std::memory_order_relaxed);
                    stats_.bucket_bytes.fetch_add(bytes, std::memory_order_relaxed);
                    stats_.bucket_waste.fetch_add(bucket_size - bytes, std::memory_order_relaxed);
                    track_allocation(ptr, bytes, AllocMethod::Bucketed, stream);
                    log_stats_periodically();
                    return ptr;
                }
                ensure_cuda_success(err, pre_call_state, "cudaMallocAsync(bucket)",
                                    ::geosun::splat::core::detail::format_cuda_safe("bucket_bytes={}", bucket_size),
                                    LFS_SOURCE_SITE_CURRENT(),
                                    CudaFailureDisposition::LogOnly);
#endif
            }

#if CUDART_VERSION >= 12080
            const bool exact_cacheable = SizeBucketedPool::instance().may_exact_cache(bytes);
            if (exact_cacheable) {
                ptr = SizeBucketedPool::instance().try_allocate_exact_cached(bytes, stream);
                if (ptr) {
                    stats_.bucket_cache_hits.fetch_add(1, std::memory_order_relaxed);
                    stats_.async_bytes.fetch_add(bytes, std::memory_order_relaxed);
                    track_allocation(ptr, bytes, AllocMethod::ExactCached, stream);
                    return ptr;
                }
            }

            {
                const auto pre_call_state = sample_cuda_pre_call_state(stream);
                cudaError_t err = cudaMallocAsync(&ptr, bytes, stream);
                if (err != cudaSuccess && exact_cacheable) {
                    SizeBucketedPool::instance().trim_cache();
                    err = cudaMallocAsync(&ptr, bytes, stream);
                }
                if (err == cudaSuccess) {
                    stats_.async_allocs.fetch_add(1, std::memory_order_relaxed);
                    stats_.async_bytes.fetch_add(bytes, std::memory_order_relaxed);
                    track_allocation(
                        ptr, bytes, exact_cacheable ? AllocMethod::ExactCached : AllocMethod::Async, stream);
                    return ptr;
                }
                ensure_cuda_success(err, pre_call_state, "cudaMallocAsync(direct async tier)",
                                    ::geosun::splat::core::detail::format_cuda_safe("requested_bytes={}", bytes),
                                    LFS_SOURCE_SITE_CURRENT(),
                                    CudaFailureDisposition::LogOnly);
            }
#endif

            return try_allocate_direct(bytes, failure_status);
        }

        // Exact cudaMallocAsync tier: bypasses slab and size-bucket rounding,
        // but remains tracked by the pool so release is stream ordered and
        // teardown-safe. Intended for measured, privately retained workspaces.
        void* try_allocate_exact_async(size_t bytes,
                                       cudaStream_t stream = nullptr,
                                       cudaError_t* failure_status = nullptr) {
            unretire_stream(stream);
            LFS_CUDA_BREADCRUMB_STREAM("tensor.pool.allocate_exact_async", stream);
            if (failure_status) {
                *failure_status = cudaSuccess;
            }
            if (bytes == 0) {
                return nullptr;
            }
            if (shutdown_.load(std::memory_order_acquire)) {
                LOG_ERROR("Attempted to allocate exact CUDA storage after shutdown!");
                if (failure_status) {
                    *failure_status = cudaErrorUnknown;
                }
                return nullptr;
            }
            if (cuda_is_unavailable()) [[unlikely]] {
                if (failure_status) {
                    *failure_status = cudaErrorInitializationError;
                }
                return nullptr;
            }

            std::shared_lock stream_routing_lock(stream_routing_mutex_);
#if CUDART_VERSION >= 12080
            void* ptr = nullptr;
            const auto pre_call_state = sample_cuda_pre_call_state(stream);
            const cudaError_t err = cudaMallocAsync(&ptr, bytes, stream);
            if (err == cudaSuccess) {
                stats_.async_allocs.fetch_add(1, std::memory_order_relaxed);
                stats_.async_bytes.fetch_add(bytes, std::memory_order_relaxed);
                track_allocation(ptr, bytes, AllocMethod::Async, stream);
                return ptr;
            }
            if (failure_status) {
                *failure_status = err;
            }
            ensure_cuda_success(
                err, pre_call_state, "cudaMallocAsync(exact tier)",
                ::geosun::splat::core::detail::format_cuda_safe("requested_bytes={}", bytes),
                LFS_SOURCE_SITE_CURRENT(), CudaFailureDisposition::LogOnly);
            return nullptr;
#else
            // Compatibility builds without the async pool still bypass bucket
            // quantization and preserve exact byte sizing.
            return try_allocate_direct(bytes, failure_status);
#endif
        }

        // Marks `ptr` as used by `stream` beyond its home stream. The free will
        // bridge that use back into the home stream before the block is recycled.
        void record_stream(void* ptr, cudaStream_t stream) {
            unretire_stream(stream);
            if (!ptr)
                return;
            bool map_miss = false;
            {
                std::lock_guard<std::mutex> lock(map_mutex_);
                auto it = allocation_map_.find(ptr);
                if (it == allocation_map_.end()) {
                    map_miss = true;
                } else {
                    AllocationInfo& info = it->second;
                    if (stream == info.home_stream)
                        return;
                    add_extra_stream_locked(ptr, info, stream);
                    return;
                }
            }
            if (map_miss) {
                static std::atomic<bool> warned{false};
                if (!warned.exchange(true, std::memory_order_relaxed)) {
                    LOG_WARN("CUDA memory-pool record_stream missed allocation "
                             "(ptr={}, stream={})",
                             ptr, static_cast<const void*>(stream));
                }
            }
        }

        // Severs every allocator reference to `stream` so it can be destroyed.
        // Waits for the stream's pending work, then drops it from recorded uses,
        // re-homes live allocations to the legacy stream, and migrates cached
        // free-list entries. Must be called before cudaStreamDestroy on any
        // stream that touched pool memory; destroying a referenced stream makes
        // later frees/reuse dereference a dead handle.
        void release_stream(cudaStream_t stream) {
            if (!stream)
                return;

            // A deallocation removes its allocation-map entry before routing the
            // block into a suballocator. Keep that entire transition atomic with
            // respect to stream retirement; otherwise a late free can repopulate
            // a cache with the stream after the cache has already been retagged.
            std::unique_lock stream_routing_lock(stream_routing_mutex_);
            ensure_cuda_success(
                cudaStreamSynchronize(stream), "cudaStreamSynchronize(stream)",
                ::geosun::splat::core::detail::format_cuda_safe("releasing CUDA memory-pool stream={}",
                                                      static_cast<void*>(stream)),
                LFS_SOURCE_SITE_CURRENT(),
                CudaFailureDisposition::LogOnly);
            {
                std::lock_guard<std::mutex> lock(map_mutex_);
                for (auto& entry : allocation_map_) {
                    auto& info = entry.second;
                    remove_extra_stream_locked(entry.first, info, stream);
                    std::erase_if(info.extra_fences, [&](const StreamFenceRef& ref) {
                        return ref.stream == stream;
                    });
                    if (info.home_stream == stream) {
                        info.home_stream = nullptr;
                    }
                }
                extra_stream_ptrs_.erase(stream);
            }
            GPUSlabAllocator::instance().merge_stream_into_virgin(stream);
            SizeBucketedPool::instance().retag_stream(stream, nullptr);
            PinnedMemoryAllocator::instance().release_stream(stream);
            // The teardown calls above log-and-continue on CUDA errors; drop any
            // latched error so LFS_CUDA_LAUNCH_CHECK does not blame a later launch.
            (void)cudaGetLastError();
            retire_stream(stream);
        }

        // Converts any recorded cross-stream uses on `stream` into a shared pooled
        // cudaEvent_t fence while `stream` is still alive (e.g. on CUDAStreamGuard
        // exit), so later tensor destruction never touches a destroyed stream handle.
        void fence_recorded_stream(cudaStream_t stream) noexcept {
            if (!stream || shutdown_.load(std::memory_order_acquire) || !is_cuda_stream_handle_valid(stream)) {
                return;
            }
            if (non_null_extra_stream_entries_.load(std::memory_order_acquire) == 0) {
                return;
            }
            cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
            const cudaError_t cap_st = cudaStreamIsCapturing(stream, &capture);
            if (cap_st != cudaSuccess) {
                (void)cudaGetLastError();
                return;
            }
            if (capture != cudaStreamCaptureStatusNone) {
                return;
            }

            std::lock_guard<std::mutex> lock(map_mutex_);
            auto sit = extra_stream_ptrs_.find(stream);
            if (sit == extra_stream_ptrs_.end() || sit->second.empty()) {
                return;
            }
            std::shared_ptr<SharedStreamFence> fence;
            for (void* ptr : sit->second) {
                auto ait = allocation_map_.find(ptr);
                if (ait == allocation_map_.end()) {
                    continue;
                }
                AllocationInfo& info = ait->second;
                const size_t erased = std::erase(info.extra_streams, stream);
                if (erased == 0) {
                    continue;
                }
                non_null_extra_stream_entries_.fetch_sub(erased, std::memory_order_release);
                if (!fence) {
                    cudaEvent_t ev = CudaEventPool::instance().acquire();
                    if (!ev) {
                        // Restore index entry if we could not record a fence.
                        info.extra_streams.push_back(stream);
                        non_null_extra_stream_entries_.fetch_add(1, std::memory_order_release);
                        return;
                    }
                    if (cudaEventRecord(ev, stream) != cudaSuccess) {
                        (void)cudaGetLastError();
                        CudaEventPool::instance().release(ev);
                        info.extra_streams.push_back(stream);
                        non_null_extra_stream_entries_.fetch_add(1, std::memory_order_release);
                        return;
                    }
                    fence = std::make_shared<SharedStreamFence>(ev);
                }
                // Replace any previous fence for `stream` and prune already-completed fences
                // so long-lived tensors never accumulate unbounded driver cudaEvent_t handles.
                std::erase_if(info.extra_fences, [&](const StreamFenceRef& ref) {
                    if (ref.stream == stream || !ref.fence || !ref.fence->event) {
                        return true;
                    }
                    const cudaError_t q = cudaEventQuery(ref.fence->event);
                    if (q == cudaSuccess) {
                        return true;
                    }
                    if (q != cudaErrorNotReady) {
                        (void)cudaGetLastError();
                        return true;
                    }
                    return false;
                });
                info.extra_fences.push_back(StreamFenceRef{stream, fence});
            }
            extra_stream_ptrs_.erase(sit);
        }

        // Moves `ptr`'s home to `stream` (declarative re-homing for tensors whose
        // future writes happen there). The old home becomes a recorded use.
        void rehome_stream(void* ptr, cudaStream_t stream) {
            unretire_stream(stream);
            if (!ptr)
                return;
            bool map_miss = false;
            {
                std::lock_guard<std::mutex> lock(map_mutex_);
                auto it = allocation_map_.find(ptr);
                if (it == allocation_map_.end()) {
                    map_miss = true;
                } else {
                    AllocationInfo& info = it->second;
                    if (stream == info.home_stream)
                        return;
                    add_extra_stream_locked(ptr, info, info.home_stream);
                    remove_extra_stream_locked(ptr, info, stream);
                    info.home_stream = stream;
                    return;
                }
            }
            if (map_miss) {
                static std::atomic<bool> warned{false};
                if (!warned.exchange(true, std::memory_order_relaxed)) {
                    LOG_WARN("CUDA memory-pool rehome_stream missed allocation "
                             "(ptr={}, stream={})",
                             ptr, static_cast<const void*>(stream));
                }
            }
        }

        void deallocate(void* ptr, cudaStream_t stream = nullptr) {
            LFS_CUDA_BREADCRUMB_STREAM("tensor.pool.free", stream);
            if (!ptr)
                return;
            if (shutdown_.load(std::memory_order_acquire))
                return;

            // release_stream() must see this block either in allocation_map_ or
            // in its destination suballocator, never in transit between them.
            std::shared_lock stream_routing_lock(stream_routing_mutex_);
            if (suspend_deallocations_.load(std::memory_order_acquire)) {
                AllocationInfo info;
                take_allocation(ptr, info);
                return;
            }

            AllocationInfo info;
            if (take_allocation(ptr, info)) {
                free_routed(ptr, info);
                return;
            }

#if CUDART_VERSION >= 12080
            const cudaError_t free_status = cudaFreeAsync(ptr, stream);
#else
            const cudaError_t free_status = cudaFree(ptr);
#endif
            if (free_status != cudaSuccess) {
                ensure_cuda_success(
                    free_status, "CUDA memory-pool untracked free",
                    ::geosun::splat::core::detail::format_cuda_safe("ptr={}, stream={}", ptr, static_cast<void*>(stream)),
                    LFS_SOURCE_SITE_CURRENT(), CudaFailureDisposition::LogOnlyNoLatch);
            }
        }

        void deallocate(void* ptr, size_t /*bytes*/, cudaStream_t stream = nullptr) {
            deallocate(ptr, stream);
        }

        void configure() {
#if CUDART_VERSION >= 12080
            const auto pre_call_state = sample_cuda_pre_call_state();
            int device;
            cudaError_t err = cudaGetDevice(&device);
            if (err != cudaSuccess) {
                ensure_cuda_success(err, pre_call_state, "cudaGetDevice(memory pool configuration)", {},
                                    LFS_SOURCE_SITE_CURRENT(),
                                    CudaFailureDisposition::LogOnly);
                return;
            }

            cudaMemPool_t pool;
            err = cudaDeviceGetDefaultMemPool(&pool, device);
            if (err != cudaSuccess) {
                ensure_cuda_success(err, pre_call_state,
                                    "cudaDeviceGetDefaultMemPool(memory pool configuration)",
                                    ::geosun::splat::core::detail::format_cuda_safe("device={}", device),
                                    LFS_SOURCE_SITE_CURRENT(),
                                    CudaFailureDisposition::LogOnly);
                return;
            }

            // 8 MiB headroom: exact training cache absorbs per-step image reuse
            // while keeping the driver pool eager to release idle OS chunks.
            uint64_t threshold = std::uint64_t(8) << 20;
            const cudaError_t attribute_status =
                cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &threshold);
            if (attribute_status != cudaSuccess) {
                ensure_cuda_success(attribute_status, pre_call_state,
                                    "cudaMemPoolSetAttribute(release threshold)",
                                    ::geosun::splat::core::detail::format_cuda_safe("device={}, threshold_bytes={}", device, threshold),
                                    LFS_SOURCE_SITE_CURRENT(),
                                    CudaFailureDisposition::LogOnly);
                return;
            }

            LOG_DEBUG("CUDA memory pool configured for device " + std::to_string(device) + " (CUDA " + std::to_string(CUDART_VERSION) + ")");
#else
            LOG_WARN("CUDA memory pooling not available (requires CUDA >= 12.8)");
#endif

            slab_enabled_ = true;
            LOG_DEBUG("Slab allocator enabled (lazy, ≤256KB)");
            LOG_DEBUG("Size-bucketed pool enabled (256KB-16GB, reduces fragmentation)");
        }

        std::string get_stats() const {
            std::ostringstream oss;
            oss << "Memory Pool Stats:\n";
            oss << "  Slab: " << stats_.slab_allocs.load() << " allocs ("
                << (stats_.slab_bytes.load() / 1024.0 / 1024.0) << " MB)\n";
            oss << "  Bucketed: " << stats_.bucket_allocs.load() << " allocs, "
                << stats_.bucket_cache_hits.load() << " cache hits ("
                << (stats_.bucket_bytes.load() / 1024.0 / 1024.0) << " MB, "
                << (stats_.bucket_waste.load() / 1024.0 / 1024.0) << " MB wasted)\n";
            oss << "  Async: " << stats_.async_allocs.load() << " allocs ("
                << (stats_.async_bytes.load() / 1024.0 / 1024.0) << " MB)\n";
            oss << "  Direct: " << stats_.direct_allocs.load() << " allocs ("
                << (stats_.direct_bytes.load() / 1024.0 / 1024.0) << " MB)\n";

#if CUDART_VERSION >= 12080
            int device = -1;
            cudaMemPool_t pool = nullptr;
            if (try_get_default_pool(device, pool, "memory-pool statistics")) {
                uint64_t used = 0;
                uint64_t reserved = 0;
                const cudaError_t used_status =
                    cudaMemPoolGetAttribute(pool, cudaMemPoolAttrUsedMemCurrent, &used);
                if (used_status != cudaSuccess) {
                    ensure_cuda_success(
                        used_status, "cudaMemPoolGetAttribute(used memory)",
                        ::geosun::splat::core::detail::format_cuda_safe("device={}, context=memory-pool statistics", device),
                        LFS_SOURCE_SITE_CURRENT(), CudaFailureDisposition::LogOnly);
                    oss << "  CUDA Pool: unavailable\n";
                } else {
                    const cudaError_t reserved_status =
                        cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReservedMemCurrent, &reserved);
                    if (reserved_status != cudaSuccess) {
                        ensure_cuda_success(
                            reserved_status, "cudaMemPoolGetAttribute(reserved memory)",
                            ::geosun::splat::core::detail::format_cuda_safe("device={}, context=memory-pool statistics", device),
                            LFS_SOURCE_SITE_CURRENT(), CudaFailureDisposition::LogOnly);
                        oss << "  CUDA Pool: unavailable\n";
                    } else {
                        oss << "  CUDA Pool: " << (used / 1024.0 / 1024.0) << " / "
                            << (reserved / 1024.0 / 1024.0) << " MB used/reserved\n";
                    }
                }
            } else {
                oss << "  CUDA Pool: unavailable\n";
            }
#endif
            return oss.str();
        }

        void trim() {
            SizeBucketedPool::instance().trim_cache();
#if CUDART_VERSION >= 12080
            trim_default_pool("memory-pool trim");
#endif
        }

        void trim_cached_memory() {
            if (suspend_deallocations_.load(std::memory_order_acquire)) {
                return;
            }
            // The device sync only waits for work submitted before it. Another
            // thread can free a block during the sync whose last use it queued
            // after the sync began, so only blocks free before the sync may lose
            // their stream: take them out of the caches first.
            auto slab_blocks = GPUSlabAllocator::instance().take_stream_free_lists();
            const auto bucket_blocks = SizeBucketedPool::instance().take_cache();
            const cudaError_t sync_status = cudaDeviceSynchronize();
            const bool synchronized = sync_status == cudaSuccess;
            GPUSlabAllocator::instance().return_stream_free_lists(std::move(slab_blocks), synchronized);
            SizeBucketedPool::free_taken(bucket_blocks, synchronized);
            if (!synchronized) {
                ensure_cuda_success(
                    sync_status, "cudaDeviceSynchronize(memory-pool trim)", {},
                    LFS_SOURCE_SITE_CURRENT(), CudaFailureDisposition::LogOnly);
                return;
            }
            // Return fully-empty slabs to the driver (steady-state VRAM hygiene).
            GPUSlabAllocator::instance().reclaim_empty_slabs();

#if CUDART_VERSION >= 12080
            trim_default_pool("cached-memory trim");
#endif
        }

        // Used by the Morton reorder path: preserve the post-reorder trim when
        // the CUDA pool has meaningful reclaimable slack, but avoid a device
        // sync for small transient fluctuations.
        void trim_cached_memory_if_reserved_unused_exceeds(const size_t threshold_bytes) {
#if CUDART_VERSION >= 12080
            int device = -1;
            cudaMemPool_t pool = nullptr;
            if (!try_get_default_pool(device, pool, "conditional memory-pool trim")) {
                return;
            }
            uint64_t used = 0;
            uint64_t reserved = 0;
            const cudaError_t used_status = cudaMemPoolGetAttribute(
                pool, cudaMemPoolAttrUsedMemCurrent, &used);
            const cudaError_t reserved_status = cudaMemPoolGetAttribute(
                pool, cudaMemPoolAttrReservedMemCurrent, &reserved);
            if (used_status != cudaSuccess || reserved_status != cudaSuccess ||
                reserved <= used || reserved - used <= threshold_bytes) {
                return;
            }
#else
            (void)threshold_bytes;
#endif
            trim_cached_memory();
        }

        CudaMemoryPool(const CudaMemoryPool&) = delete;
        CudaMemoryPool& operator=(const CudaMemoryPool&) = delete;

    private:
        struct Stats {
            std::atomic<uint64_t> slab_allocs{0};
            std::atomic<uint64_t> slab_bytes{0};
            std::atomic<uint64_t> bucket_allocs{0};
            std::atomic<uint64_t> bucket_cache_hits{0};
            std::atomic<uint64_t> bucket_bytes{0};
            std::atomic<uint64_t> bucket_waste{0};
            std::atomic<uint64_t> async_allocs{0};
            std::atomic<uint64_t> async_bytes{0};
            std::atomic<uint64_t> direct_allocs{0};
            std::atomic<uint64_t> direct_bytes{0};
        };

        struct SharedStreamFence {
            cudaEvent_t event = nullptr;
            explicit SharedStreamFence(cudaEvent_t ev) noexcept : event(ev) {}
            ~SharedStreamFence() {
                if (event) {
                    CudaEventPool::instance().release(event);
                }
            }
            SharedStreamFence(const SharedStreamFence&) = delete;
            SharedStreamFence& operator=(const SharedStreamFence&) = delete;
        };

        struct StreamFenceRef {
            cudaStream_t stream = nullptr;
            std::shared_ptr<SharedStreamFence> fence;
        };

        struct AllocationInfo {
            size_t size = 0;
            AllocMethod method = AllocMethod::Direct;
            cudaStream_t home_stream = nullptr;
            std::vector<cudaStream_t> extra_streams;
            std::vector<StreamFenceRef> extra_fences;
        };

        void add_extra_stream_locked(void* ptr, AllocationInfo& info, cudaStream_t stream) {
            if (std::find(info.extra_streams.begin(), info.extra_streams.end(), stream) !=
                info.extra_streams.end()) {
                return;
            }
            info.extra_streams.push_back(stream);
            if (stream != nullptr) {
                extra_stream_ptrs_[stream].insert(ptr);
                non_null_extra_stream_entries_.fetch_add(1, std::memory_order_release);
            }
        }

        void remove_extra_stream_locked(void* ptr, AllocationInfo& info, cudaStream_t stream) {
            const size_t erased = std::erase(info.extra_streams, stream);
            if (erased > 0 && stream != nullptr) {
                if (auto sit = extra_stream_ptrs_.find(stream); sit != extra_stream_ptrs_.end()) {
                    sit->second.erase(ptr);
                    if (sit->second.empty()) {
                        extra_stream_ptrs_.erase(sit);
                    }
                }
                non_null_extra_stream_entries_.fetch_sub(erased, std::memory_order_release);
            }
        }

        void detach_all_extra_streams_locked(void* ptr, const AllocationInfo& info) {
            size_t non_null_count = 0;
            for (cudaStream_t s : info.extra_streams) {
                if (s != nullptr) {
                    ++non_null_count;
                    if (auto sit = extra_stream_ptrs_.find(s); sit != extra_stream_ptrs_.end()) {
                        sit->second.erase(ptr);
                        if (sit->second.empty()) {
                            extra_stream_ptrs_.erase(sit);
                        }
                    }
                }
            }
            if (non_null_count > 0) {
                non_null_extra_stream_entries_.fetch_sub(non_null_count, std::memory_order_release);
            }
        }

        CudaMemoryPool() {
            configure();
        }

        ~CudaMemoryPool() {
            shutdown();
        }

        void* try_allocate_direct(size_t bytes, cudaError_t* failure_status) {
            void* ptr = nullptr;

            const auto pre_call_state = sample_cuda_pre_call_state();
            const cudaError_t err = cudaMalloc(&ptr, bytes);
            if (err != cudaSuccess) {
                if (failure_status) {
                    *failure_status = err;
                }
                ensure_cuda_success(err, pre_call_state, "cudaMalloc(direct tier)",
                                    ::geosun::splat::core::detail::format_cuda_safe("requested_bytes={}", bytes),
                                    LFS_SOURCE_SITE_CURRENT(),
                                    CudaFailureDisposition::LogOnly);
                return nullptr;
            }

            stats_.direct_allocs.fetch_add(1, std::memory_order_relaxed);
            stats_.direct_bytes.fetch_add(bytes, std::memory_order_relaxed);
            direct_alloc_count_.fetch_add(1, std::memory_order_release);

            track_allocation(ptr, bytes, AllocMethod::Direct);

            return ptr;
        }

        void track_allocation(void* ptr, size_t size, AllocMethod method, cudaStream_t stream = nullptr) {
            std::lock_guard<std::mutex> lock(map_mutex_);
            if (auto old_it = allocation_map_.find(ptr); old_it != allocation_map_.end()) {
                detach_all_extra_streams_locked(ptr, old_it->second);
            }
            allocation_map_[ptr] = {size, method, stream, {}, {}};
        }

        bool take_allocation(void* ptr, AllocationInfo& info) {
            std::lock_guard<std::mutex> lock(map_mutex_);
            auto it = allocation_map_.find(ptr);
            if (it == allocation_map_.end())
                return false;
            detach_all_extra_streams_locked(ptr, it->second);
            info = std::move(it->second);
            allocation_map_.erase(it);
            return true;
        }

        // Bridges every recorded cross-stream use into the home stream, then frees
        // stream-ordered on home. The block is reusable the moment the GPU passes
        // the edges — no host sync, no deferred retention.
        void free_routed(void* ptr, const AllocationInfo& info) {
            cudaStream_t home_stream = info.home_stream;
            if (home_stream != nullptr && !is_cuda_stream_handle_valid(home_stream)) {
                // Home stream was retired or destroyed via raw cudaStreamDestroy without release_stream;
                // re-home the free to the legacy default stream so WaitEvent/Slab/cudaFreeAsync stay valid.
                home_stream = nullptr;
            }
            for (const auto& ref : info.extra_fences) {
                if (!ref.fence || !ref.fence->event)
                    continue;
                const cudaError_t q = cudaEventQuery(ref.fence->event);
                if (q == cudaErrorNotReady) {
                    if (cudaStreamWaitEvent(home_stream, ref.fence->event, 0) != cudaSuccess) {
                        (void)cudaGetLastError();
                    }
                } else if (q != cudaSuccess) {
                    (void)cudaGetLastError();
                }
            }
            for (cudaStream_t extra : info.extra_streams) {
                // The legacy stream is bridged too: a non-blocking home stream has
                // no implicit ordering against it. Bridging a destroyed capture
                // stream can SIGSEGV inside the driver; callers should rehome
                // first, but free must stay best-effort.
                if (extra == home_stream || is_stream_retired(extra))
                    continue;
                bridgeStreams(extra, home_stream);
            }

            switch (info.method) {
            case AllocMethod::Slab:
                GPUSlabAllocator::instance().deallocate(ptr, info.size, home_stream);
                return;
            case AllocMethod::Bucketed:
                SizeBucketedPool::instance().deallocate(ptr, info.size, home_stream);
                return;
            case AllocMethod::ExactCached:
                SizeBucketedPool::instance().deallocate_exact(ptr, info.size, home_stream);
                return;
            case AllocMethod::Direct:
                if (const cudaError_t status = cudaFree(ptr); status != cudaSuccess) {
                    ensure_cuda_success(
                        status, "cudaFree(memory-pool direct tier)",
                        ::geosun::splat::core::detail::format_cuda_safe("ptr={}, bytes={}", ptr, info.size),
                        LFS_SOURCE_SITE_CURRENT(), CudaFailureDisposition::LogOnlyNoLatch);
                }
                direct_alloc_count_.fetch_sub(1, std::memory_order_release);
                return;
            case AllocMethod::Async:
                break;
            }

#if CUDART_VERSION >= 12080
            const cudaError_t free_status = cudaFreeAsync(ptr, home_stream);
#else
            const cudaError_t free_status = cudaFree(ptr);
#endif
            if (free_status != cudaSuccess) {
                ensure_cuda_success(
                    free_status, "CUDA memory-pool async-tier free",
                    ::geosun::splat::core::detail::format_cuda_safe("ptr={}, bytes={}, stream={}", ptr, info.size,
                                                          static_cast<void*>(home_stream)),
                    LFS_SOURCE_SITE_CURRENT(), CudaFailureDisposition::LogOnlyNoLatch);
            }
        }

        void log_stats_periodically() {
            static std::atomic<int> log_counter{0};
            if (++log_counter % 2000 == 0) {
#if CUDART_VERSION >= 12080
                int device = -1;
                cudaMemPool_t pool = nullptr;
                if (!try_get_default_pool(device, pool, "periodic memory-pool statistics")) {
                    return;
                }

                uint64_t pool_used = 0;
                uint64_t pool_reserved = 0;
                const cudaError_t used_status =
                    cudaMemPoolGetAttribute(pool, cudaMemPoolAttrUsedMemCurrent, &pool_used);
                if (used_status != cudaSuccess) {
                    ensure_cuda_success(
                        used_status, "cudaMemPoolGetAttribute(used memory)",
                        ::geosun::splat::core::detail::format_cuda_safe("device={}, context=periodic memory-pool statistics", device),
                        LFS_SOURCE_SITE_CURRENT(), CudaFailureDisposition::LogOnly);
                    return;
                }
                const cudaError_t reserved_status =
                    cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReservedMemCurrent, &pool_reserved);
                if (reserved_status != cudaSuccess) {
                    ensure_cuda_success(
                        reserved_status, "cudaMemPoolGetAttribute(reserved memory)",
                        ::geosun::splat::core::detail::format_cuda_safe("device={}, context=periodic memory-pool statistics", device),
                        LFS_SOURCE_SITE_CURRENT(), CudaFailureDisposition::LogOnly);
                    return;
                }

                constexpr double GB = 1024.0 * 1024.0 * 1024.0;
                std::ostringstream oss;
                oss << "[MEM] Slab:" << stats_.slab_allocs.load()
                    << " Bucket:" << stats_.bucket_allocs.load()
                    << " (hits:" << stats_.bucket_cache_hits.load() << ")"
                    << " Async:" << stats_.async_allocs.load()
                    << " | Pool:" << std::fixed << std::setprecision(2)
                    << (pool_used / GB) << "/" << (pool_reserved / GB) << "GB";
                LOG_DEBUG(oss.str());
#endif
            }
        }

#if CUDART_VERSION >= 12080
        static bool try_get_default_pool(int& device,
                                         cudaMemPool_t& pool,
                                         const std::string_view context) {
            const cudaError_t device_status = cudaGetDevice(&device);
            if (device_status != cudaSuccess) {
                ensure_cuda_success(
                    device_status, "cudaGetDevice(default memory pool)",
                    ::geosun::splat::core::detail::format_cuda_safe("context={}", context), LFS_SOURCE_SITE_CURRENT(),
                    CudaFailureDisposition::LogOnly);
                return false;
            }

            const cudaError_t pool_status = cudaDeviceGetDefaultMemPool(&pool, device);
            if (pool_status != cudaSuccess) {
                ensure_cuda_success(
                    pool_status, "cudaDeviceGetDefaultMemPool",
                    ::geosun::splat::core::detail::format_cuda_safe("device={}, context={}", device, context),
                    LFS_SOURCE_SITE_CURRENT(), CudaFailureDisposition::LogOnly);
                return false;
            }
            return true;
        }

        static void trim_default_pool(const std::string_view context) {
            int device = -1;
            cudaMemPool_t pool = nullptr;
            if (!try_get_default_pool(device, pool, context)) {
                return;
            }
            const cudaError_t trim_status = cudaMemPoolTrimTo(pool, 0);
            if (trim_status != cudaSuccess) {
                ensure_cuda_success(
                    trim_status, "cudaMemPoolTrimTo",
                    ::geosun::splat::core::detail::format_cuda_safe("device={}, context={}", device, context),
                    LFS_SOURCE_SITE_CURRENT(), CudaFailureDisposition::LogOnly);
            }
        }
#endif

        std::unordered_map<void*, AllocationInfo> allocation_map_;
        std::unordered_map<cudaStream_t, std::unordered_set<void*>> extra_stream_ptrs_;
        mutable std::mutex map_mutex_;
        std::shared_mutex stream_routing_mutex_;
        std::atomic<size_t> non_null_extra_stream_entries_{0};
        std::atomic<size_t> direct_alloc_count_{0};
        bool slab_enabled_{false};
        std::atomic<bool> shutdown_{false};
        std::atomic<bool> suspend_deallocations_{false};
        Stats stats_;
    };

} // namespace geosun::splat::core
