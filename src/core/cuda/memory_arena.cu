/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/assert.hpp"
#include "core/cuda_error.hpp"
#include "core/logger.hpp"
#include "core/memory_pressure.hpp"
#include "core/tensor/internal/memory_pool.hpp"
#include "memory_arena.hpp"
#include <algorithm>
#include <cstring>
#include <cuda_runtime.h>
#include <limits>
#include <stdexcept>
#include <thread>

namespace geosun::splat::core {

    // Default constructor implementation
    RasterizerMemoryArena::RasterizerMemoryArena()
        : RasterizerMemoryArena(Config{}) {
    }

    RasterizerMemoryArena::RasterizerMemoryArena(const Config& cfg)
        : config_(cfg) {

        // Check if VMM is supported
        int device = -1;
        LFS_CUDA_CHECK_MSG(cudaGetDevice(&device),
                           "RasterizerMemoryArena construction");
        if (config_.enable_vmm && !is_vmm_supported(device)) {
            LOG_WARN("VMM not supported, falling back to exact cudaMalloc allocation");
            config_.max_physical = 4ULL << 30;
        } else if (!config_.enable_vmm) {
            LOG_DEBUG("VMM disabled; using traditional arena allocation");
        }

        LOG_DEBUG("Arena config: virtual=%zu GB, max=%zu GB, granularity=%zu MB",
                  config_.virtual_size >> 30,
                  config_.max_physical >> 30, config_.granularity >> 20);
    }

    RasterizerMemoryArena::~RasterizerMemoryArena() {
        {
            std::lock_guard<std::mutex> event_lock(last_frame_event_mutex_);
            if (last_frame_event_) {
                const cudaError_t destroy_status = cudaEventDestroy(last_frame_event_);
                if (destroy_status != cudaSuccess) {
                    ensure_cuda_success(
                        destroy_status, "cudaEventDestroy(arena frame completion)",
                        "context=arena destruction", LFS_SOURCE_SITE_CURRENT(),
                        CudaFailureDisposition::LogOnlyNoLatch);
                }
                last_frame_event_ = nullptr;
                last_frame_event_valid_ = false;
            }
        }

        std::lock_guard<std::mutex> lock(arena_mutex_);
        for (auto& entry : device_arenas_) {
            auto& arena_ptr = entry.second;
            if (arena_ptr) {
                release_arena_storage(*arena_ptr);
            }
        }

        device_arenas_.clear();
        frame_contexts_.clear();
    }

    RasterizerMemoryArena::RasterizerMemoryArena(RasterizerMemoryArena&& other) noexcept {
        std::scoped_lock lock(other.arena_mutex_, other.frame_mutex_, other.sync_mutex_,
                              other.last_frame_event_mutex_);
        device_arenas_ = std::move(other.device_arenas_);
        frame_contexts_ = std::move(other.frame_contexts_);
        config_ = other.config_;
        frame_counter_ = other.frame_counter_.load();
        generation_counter_ = other.generation_counter_.load();
        total_frames_processed_ = other.total_frames_processed_.load();
        active_frames_ = other.active_frames_;
        pending_render_frames_ = other.pending_render_frames_;
        last_handoff_frame_id_ = other.last_handoff_frame_id_;
        last_frame_event_ = other.last_frame_event_;
        last_frame_event_valid_ = other.last_frame_event_valid_;
        other.last_frame_event_ = nullptr;
        other.last_frame_event_valid_ = false;
    }

    RasterizerMemoryArena& RasterizerMemoryArena::operator=(RasterizerMemoryArena&& other) noexcept {
        if (this != &other) {
            std::scoped_lock lock(
                arena_mutex_,
                other.arena_mutex_,
                frame_mutex_,
                other.frame_mutex_,
                sync_mutex_,
                other.sync_mutex_,
                last_frame_event_mutex_,
                other.last_frame_event_mutex_);
            device_arenas_ = std::move(other.device_arenas_);
            frame_contexts_ = std::move(other.frame_contexts_);
            config_ = other.config_;
            frame_counter_ = other.frame_counter_.load();
            generation_counter_ = other.generation_counter_.load();
            total_frames_processed_ = other.total_frames_processed_.load();
            active_frames_ = other.active_frames_;
            pending_render_frames_ = other.pending_render_frames_;
            last_handoff_frame_id_ = other.last_handoff_frame_id_;
            if (last_frame_event_) {
                const cudaError_t destroy_status = cudaEventDestroy(last_frame_event_);
                if (destroy_status != cudaSuccess) {
                    ensure_cuda_success(
                        destroy_status, "cudaEventDestroy(arena frame completion)",
                        "context=arena move assignment", LFS_SOURCE_SITE_CURRENT(),
                        CudaFailureDisposition::LogOnlyNoLatch);
                }
            }
            last_frame_event_ = other.last_frame_event_;
            last_frame_event_valid_ = other.last_frame_event_valid_;
            other.last_frame_event_ = nullptr;
            other.last_frame_event_valid_ = false;
        }
        return *this;
    }

    bool RasterizerMemoryArena::is_vmm_supported(int device) const {
        // Check compute capability
        int major = 0, minor = 0;
        const cudaError_t major_status =
            cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device);
        if (major_status != cudaSuccess) {
            ensure_cuda_success(
                major_status, "cudaDeviceGetAttribute(compute capability major)",
                detail::format_cuda_safe("device={}, fallback=disable VMM", device),
                LFS_SOURCE_SITE_CURRENT(), CudaFailureDisposition::LogOnly);
            return false;
        }
        const cudaError_t minor_status =
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device);
        if (minor_status != cudaSuccess) {
            ensure_cuda_success(
                minor_status, "cudaDeviceGetAttribute(compute capability minor)",
                detail::format_cuda_safe("device={}, fallback=disable VMM", device),
                LFS_SOURCE_SITE_CURRENT(), CudaFailureDisposition::LogOnly);
            return false;
        }

        // VMM requires compute capability 6.0+
        if (major < 6) {
            return false;
        }

        // Check if we can get allocation granularity (VMM function)
        CUmemAllocationProp prop = {};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = device;

        size_t granularity = 0;
        CUresult result = cuMemGetAllocationGranularity(&granularity, &prop,
                                                        CU_MEM_ALLOC_GRANULARITY_MINIMUM);

        // If this VMM function succeeds, VMM is supported
        if (result == CUDA_SUCCESS && granularity > 0) {
            return true;
        }

        // VMM not supported or not available
        return false;
    }

    namespace {
        [[nodiscard]] size_t align_up(size_t value, size_t alignment) noexcept {
            if (alignment == 0 || value > std::numeric_limits<size_t>::max() - (alignment - 1)) {
                return 0;
            }
            return ((value + alignment - 1) / alignment) * alignment;
        }

        // Per-thread cap on wait-forever begin_frame(); 0 = block forever.
        thread_local uint32_t tl_begin_frame_timeout_ms = 0;
    } // namespace

    RasterizerMemoryArena::ScopedBeginFrameTimeout::ScopedBeginFrameTimeout(uint32_t timeout_ms)
        : previous_(tl_begin_frame_timeout_ms) {
        tl_begin_frame_timeout_ms = timeout_ms;
    }

    RasterizerMemoryArena::ScopedBeginFrameTimeout::~ScopedBeginFrameTimeout() {
        tl_begin_frame_timeout_ms = previous_;
    }

    uint64_t RasterizerMemoryArena::begin_frame(cudaStream_t stream, bool from_rendering) {
        // A thread that opted into bounded acquisition (GUI metric render) gets
        // a timed wait instead of waiting forever, so it can't deadlock holding
        // render_mutex_ against a refining trainer that holds the arena frame.
        const std::optional<uint32_t> wait =
            tl_begin_frame_timeout_ms > 0 ? std::optional<uint32_t>(tl_begin_frame_timeout_ms)
                                          : std::optional<uint32_t>(0u);
        auto frame_id = begin_frame_impl(stream, from_rendering, wait);
        if (!frame_id) {
            throw std::runtime_error("RasterizerMemoryArena::begin_frame failed to acquire arena frame");
        }
        return *frame_id;
    }

    std::optional<uint64_t> RasterizerMemoryArena::try_begin_frame(cudaStream_t stream, bool from_rendering) {
        return begin_frame_impl(stream, from_rendering, std::nullopt);
    }

    std::optional<uint64_t> RasterizerMemoryArena::try_begin_frame_for(uint32_t timeout_ms,
                                                                       cudaStream_t stream,
                                                                       bool from_rendering) {
        return begin_frame_impl(stream, from_rendering, timeout_ms);
    }

    // Orders the new frame's work after the previous frame before the arena
    // offset resets and memory gets overwritten. Stream-aware frames chain via
    // the completion event and streamless frames host-wait on it; only a broken
    // chain falls back to a device-wide sync.
    cudaError_t RasterizerMemoryArena::wait_for_previous_frame(cudaStream_t stream) {
        bool chain_ok = false;
        cudaEvent_t previous_frame_event = nullptr;
        {
            std::lock_guard<std::mutex> lock(last_frame_event_mutex_);
            if (!stream && last_frame_event_valid_) {
                previous_frame_event = last_frame_event_;
            } else if (stream && last_frame_event_valid_) {
                const cudaError_t chain_status =
                    cudaStreamWaitEvent(stream, last_frame_event_, 0);
                chain_ok = chain_status == cudaSuccess;
                if (!chain_ok) {
                    ensure_cuda_success(
                        chain_status, "cudaStreamWaitEvent(arena frame chain)",
                        "fallback=device sync", LFS_SOURCE_SITE_CURRENT(),
                        CudaFailureDisposition::LogOnly);
                }
            }
        }
        if (chain_ok) {
            return cudaSuccess;
        }
        if (previous_frame_event != nullptr) {
            return cudaEventSynchronize(previous_frame_event);
        }
        LOG_PERF("cudaDeviceSynchronize(arena frame fallback)");
        return cudaDeviceSynchronize();
    }

    std::optional<uint64_t> RasterizerMemoryArena::begin_frame_impl(
        cudaStream_t stream, const bool from_rendering,
        const std::optional<uint32_t> wait_timeout_ms) {
        LFS_CUDA_BREADCRUMB_STREAM("arena.begin_frame", stream);
        {
            std::unique_lock<std::mutex> sync_lock(sync_mutex_);
            const auto can_begin = [this, from_rendering]() {
                if (active_frames_ != 0) {
                    return false;
                }
                return from_rendering || pending_render_frames_ == 0;
            };
            if (!wait_timeout_ms.has_value()) {
                if (!can_begin()) {
                    return std::nullopt;
                }
            } else if (*wait_timeout_ms == 0u) {
                sync_cv_.wait(sync_lock, can_begin);
            } else if (!sync_cv_.wait_for(
                           sync_lock, std::chrono::milliseconds(*wait_timeout_ms), can_begin)) {
                return std::nullopt;
            }
            ++active_frames_;
        }

        uint64_t frame_id = frame_counter_.fetch_add(1, std::memory_order_relaxed);

        const cudaError_t wait_status = wait_for_previous_frame(stream);
        if (wait_status != cudaSuccess) {
            end_frame(frame_id, from_rendering);
            LFS_ENSURE_CUDA_SUCCESS_MSG(
                wait_status, "RasterizerMemoryArena::wait_for_previous_frame",
                detail::format_cuda_safe("frame_id={}, stream={}", frame_id, static_cast<void*>(stream)));
        }

        // wait_for_previous_frame consumes the existing CUDA completion event
        // before offset zero is reset below so the next frame's first CUDA
        // access is ordered after the prior frame completes.
        {
            std::lock_guard<std::mutex> sync_lock(sync_mutex_);
            last_handoff_frame_id_ = frame_id;
        }

        // CRITICAL FIX: Reset arena offset at the beginning of each frame!
        int device = -1;
        const cudaError_t device_status = cudaGetDevice(&device);
        if (device_status != cudaSuccess) {
            end_frame(frame_id, from_rendering);
            LFS_ENSURE_CUDA_SUCCESS_MSG(
                device_status, "cudaGetDevice(arena begin frame)",
                detail::format_cuda_safe("frame_id={}", frame_id));
        }
        {
            std::lock_guard<std::mutex> arena_lock(arena_mutex_);
            auto it = device_arenas_.find(device);
            if (it != device_arenas_.end() && it->second) {
                // Reset the offset to reuse the buffer from the beginning
                it->second->offset.store(0, std::memory_order_release);
            }
        }

        std::lock_guard<std::mutex> lock(frame_mutex_);

        // Create new frame context
        FrameContext& ctx = frame_contexts_[frame_id];
        ctx.frame_id = frame_id;
        ctx.generation = generation_counter_.load(std::memory_order_relaxed);
        ctx.is_active = true;
        ctx.timestamp = std::chrono::steady_clock::now();
        ctx.buffers.clear();
        ctx.total_allocated = 0;

        total_frames_processed_.fetch_add(1, std::memory_order_relaxed);

        return frame_id;
    }

    void RasterizerMemoryArena::assert_frame_handoff(const uint64_t frame_id) const {
        std::lock_guard<std::mutex> sync_lock(sync_mutex_);
        LFS_DEBUG_ASSERT_MSG(
            active_frames_ == 1,
            "shared scratch frame claim requires the sole active arena frame");
        LFS_DEBUG_ASSERT_MSG(
            last_handoff_frame_id_ == frame_id,
            "shared scratch frame claim bypassed the prior-owner handoff");
    }

    void RasterizerMemoryArena::end_frame(uint64_t frame_id, cudaStream_t stream, bool /*from_rendering*/) {
        // Record the frame's completion event before releasing frame ownership:
        // once active_frames_ drops, the next begin_frame may chain on it. A
        // frame ended without a stream breaks the chain (next begin device-syncs).
        {
            std::lock_guard<std::mutex> event_lock(last_frame_event_mutex_);
            if (stream) {
                if (!last_frame_event_) {
                    const cudaError_t create_status = cudaEventCreateWithFlags(
                        &last_frame_event_, cudaEventDisableTiming);
                    if (create_status != cudaSuccess) {
                        ensure_cuda_success(
                            create_status, "cudaEventCreateWithFlags(arena frame completion)",
                            detail::format_cuda_safe("frame_id={}", frame_id),
                            LFS_SOURCE_SITE_CURRENT(), CudaFailureDisposition::LogOnly);
                        last_frame_event_ = nullptr;
                    }
                }
                if (last_frame_event_) {
                    const cudaError_t record_status = cudaEventRecord(last_frame_event_, stream);
                    last_frame_event_valid_ = record_status == cudaSuccess;
                    if (!last_frame_event_valid_) {
                        ensure_cuda_success(
                            record_status, "cudaEventRecord(arena frame completion)",
                            detail::format_cuda_safe("frame_id={}, stream={}", frame_id,
                                                     static_cast<void*>(stream)),
                            LFS_SOURCE_SITE_CURRENT(), CudaFailureDisposition::LogOnly);
                    }
                } else {
                    last_frame_event_valid_ = false;
                }
            } else {
                last_frame_event_valid_ = false;
            }
        }

        // Track peak usage before resetting
        int device;
        cudaError_t err = cudaGetDevice(&device);
        if (err == cudaSuccess) {
            std::lock_guard<std::mutex> lock(arena_mutex_);
            auto it = device_arenas_.find(device);
            if (it != device_arenas_.end() && it->second) {
                size_t frame_usage = it->second->offset.load(std::memory_order_relaxed);

                // Update overall peak
                size_t current_peak = it->second->peak_usage.load(std::memory_order_relaxed);
                while (frame_usage > current_peak) {
                    if (it->second->peak_usage.compare_exchange_weak(current_peak, frame_usage)) {
                        break;
                    }
                }
                size_t lifetime_peak = it->second->lifetime_peak_usage.load(std::memory_order_relaxed);
                while (frame_usage > lifetime_peak) {
                    if (it->second->lifetime_peak_usage.compare_exchange_weak(lifetime_peak, frame_usage)) {
                        break;
                    }
                }
                if (it->second->committed_size >= it->second->pressure_need) {
                    it->second->pressure_need = 0;
                }

                // Update period peak (for logging)
                size_t period_peak = it->second->peak_usage_period.load(std::memory_order_relaxed);
                while (frame_usage > period_peak) {
                    if (it->second->peak_usage_period.compare_exchange_weak(period_peak, frame_usage)) {
                        break;
                    }
                }
            }
        } else {
            ensure_cuda_success(
                err, "cudaGetDevice(arena end frame)",
                detail::format_cuda_safe("frame_id={}", frame_id), LFS_SOURCE_SITE_CURRENT(),
                CudaFailureDisposition::LogOnly);
        }

        // Log after the frame's high-water mark has been captured.  Logging at
        // begin_frame() reset the offset before the first allocation, producing
        // the misleading committed=0/peak=0 line for a single frame that grew
        // the arena many times.
        if (frame_id == 1 || (frame_id % config_.log_interval == 0)) {
            log_memory_status(frame_id, true);
        }

        std::lock_guard<std::mutex> lock(frame_mutex_);

        auto it = frame_contexts_.find(frame_id);
        if (it != frame_contexts_.end()) {
            it->second.is_active = false;
        }

        // Cleanup old frames - keep only last 3
        cleanup_frames(3);

        {
            std::lock_guard<std::mutex> sync_lock(sync_mutex_);
            if (active_frames_ > 0) {
                --active_frames_;
            } else {
                LOG_WARN("RasterizerMemoryArena::end_frame called with no active arena frames");
            }
        }
        sync_cv_.notify_all();
    }

    void RasterizerMemoryArena::log_memory_status(uint64_t frame_id, bool force) {
        // Called with arena_mutex_ already held
        int device;
        cudaError_t err = cudaGetDevice(&device);
        if (err != cudaSuccess) {
            ensure_cuda_success(
                err, "cudaGetDevice(arena memory status)",
                detail::format_cuda_safe("frame_id={}", frame_id), LFS_SOURCE_SITE_CURRENT(),
                CudaFailureDisposition::LogOnly);
            return;
        }

        auto it = device_arenas_.find(device);
        if (it == device_arenas_.end() || !it->second)
            return;

        auto& arena = *it->second;

        // Get memory info
        size_t committed_mb = arena.committed_size >> 20;
        size_t current_usage_mb = arena.offset.load() >> 20;
        size_t peak_period_mb = arena.peak_usage_period.load() >> 20;
        size_t peak_overall_mb = arena.peak_usage.load() >> 20;

        // Calculate utilization and fragmentation metrics
        float utilization = arena.committed_size > 0 ? (100.0f * arena.peak_usage_period.load() / arena.committed_size) : 0.0f;

        // Fragmentation = (committed - peak_used) / committed
        // 0% = no fragmentation (using all committed memory)
        // 100% = complete fragmentation (using none of committed memory)
        float fragmentation = arena.committed_size > 0 ? (100.0f * (arena.committed_size - arena.peak_usage_period.load()) / arena.committed_size) : 0.0f;

        size_t wasted_mb = (arena.committed_size - arena.peak_usage_period.load()) >> 20;

        // Analyze actual allocations from frame contexts
        size_t total_frame_allocations = 0;
        size_t num_active_frames = 0;
        size_t max_frame_alloc = 0;
        {
            std::lock_guard<std::mutex> lock(frame_mutex_);
            for (const auto& entry : frame_contexts_) {
                const auto fid = entry.first;
                const auto& ctx = entry.second;
                if (ctx.is_active || (frame_id - fid) < config_.log_interval) {
                    total_frame_allocations += ctx.total_allocated;
                    num_active_frames++;
                    max_frame_alloc = std::max(max_frame_alloc, ctx.total_allocated);
                }
            }
        }

        LOG_DEBUG("Arena frame %lu: %zu MB committed, %zu MB peak (%.0f%% used), %zu reallocs",
                  frame_id, committed_mb, peak_period_mb, utilization, arena.realloc_count.load());

        // Reset period peak for next logging interval
        arena.peak_usage_period.store(0, std::memory_order_release);
        arena.last_log_time = std::chrono::steady_clock::now();
    }

    std::function<char*(size_t)> RasterizerMemoryArena::get_allocator(
        const uint64_t frame_id, const char* label) {
        return [this, frame_id, label](size_t size) -> char* {
            if (size == 0) {
                return nullptr;
            }

            // FastGS claims the shared block at the first allocation of its
            // frame. This checks that the prior viewer epoch was handed off
            // through the existing event/timeline path before that claim.
            assert_frame_handoff(frame_id);

            int device;
            LFS_CUDA_CHECK_MSG(cudaGetDevice(&device),
                               "RasterizerMemoryArena allocation");

            Arena& arena = get_or_create_arena(device);
            return allocate_internal(arena, size, frame_id, label);
        };
    }

    std::vector<RasterizerMemoryArena::BufferHandle>
    RasterizerMemoryArena::get_frame_buffers(uint64_t frame_id) const {
        std::lock_guard<std::mutex> lock(frame_mutex_);

        auto it = frame_contexts_.find(frame_id);
        if (it != frame_contexts_.end()) {
            return it->second.buffers;
        }

        return {};
    }

    void RasterizerMemoryArena::reset_frame(uint64_t frame_id) {
        std::lock_guard<std::mutex> lock(frame_mutex_);

        auto it = frame_contexts_.find(frame_id);
        if (it != frame_contexts_.end()) {
            // Keep buffers but mark as reusable
            it->second.total_allocated = 0;
        }
    }

    void RasterizerMemoryArena::cleanup_frames(int keep_recent) {
        // Called with frame_mutex_ already held

        if (frame_contexts_.size() <= static_cast<size_t>(keep_recent)) {
            return;
        }

        // Find oldest frames to remove
        std::vector<uint64_t> frame_ids;
        frame_ids.reserve(frame_contexts_.size());

        for (const auto& entry : frame_contexts_) {
            const auto id = entry.first;
            const auto& ctx = entry.second;
            if (!ctx.is_active) {
                frame_ids.push_back(id);
            }
        }

        if (frame_ids.size() <= static_cast<size_t>(keep_recent)) {
            return;
        }

        // Sort by frame ID (oldest first)
        std::sort(frame_ids.begin(), frame_ids.end());

        // Remove oldest frames
        size_t to_remove = frame_ids.size() - keep_recent;
        for (size_t i = 0; i < to_remove; ++i) {
            frame_contexts_.erase(frame_ids[i]);
        }
    }

    void RasterizerMemoryArena::empty_cuda_cache() {
        // Try to force CUDA to release cached memory
        // This is less aggressive than cudaDeviceReset()
        const cudaError_t sync_status = cudaDeviceSynchronize();
        if (sync_status != cudaSuccess) {
            ensure_cuda_success(
                sync_status, "cudaDeviceSynchronize(arena cache trim)", {},
                LFS_SOURCE_SITE_CURRENT(), CudaFailureDisposition::LogOnly);
            return;
        }

        // Cached tensor-pool blocks count as used to cudaMemGetInfo.
        if (CudaMemoryPool* pool = try_live_cuda_memory_pool()) {
            pool->trim_cached_memory();
        }

        // Allocate and immediately free a small buffer to trigger cleanup
        void* dummy = nullptr;
        const cudaError_t allocation_status = cudaMalloc(&dummy, 1);
        if (allocation_status != cudaSuccess) {
            ensure_cuda_success(
                allocation_status, "cudaMalloc(arena cache trim probe)", {},
                LFS_SOURCE_SITE_CURRENT(), CudaFailureDisposition::LogOnly);
            return;
        }
        const cudaError_t free_status = cudaFree(dummy);
        if (free_status != cudaSuccess) {
            ensure_cuda_success(
                free_status, "cudaFree(arena cache trim probe)", {},
                LFS_SOURCE_SITE_CURRENT(), CudaFailureDisposition::LogOnlyNoLatch);
        }
    }

    void RasterizerMemoryArena::release_arena_storage(Arena& arena) {
        {
            std::lock_guard<std::mutex> chunk_lock(arena.chunks_mutex);
            for (auto& chunk : arena.chunks) {
                if (chunk.is_mapped) {
                    cuMemUnmap(arena.d_ptr + chunk.offset, chunk.size);
                    cuMemRelease(chunk.handle);
                    chunk.is_mapped = false;
                }
            }
            arena.chunks.clear();
        }

        if (arena.d_ptr) {
            cuMemAddressFree(arena.d_ptr, arena.virtual_size);
            arena.d_ptr = 0;
            arena.virtual_size = 0;
        }

        if (arena.fallback_buffer) {
            const cudaError_t free_status = cudaFree(arena.fallback_buffer);
            if (free_status != cudaSuccess) {
                ensure_cuda_success(
                    free_status, "cudaFree(arena backing)",
                    detail::format_cuda_safe("capacity_bytes={}", arena.capacity),
                    LFS_SOURCE_SITE_CURRENT(), CudaFailureDisposition::LogOnlyNoLatch);
            }
        }
        arena.fallback_buffer = nullptr;
        arena.committed_size = 0;
        arena.capacity = 0;
        arena.offset.store(0, std::memory_order_release);
        arena.peak_usage.store(0, std::memory_order_release);
        arena.lifetime_peak_usage.store(0, std::memory_order_release);
        arena.peak_usage_period.store(0, std::memory_order_release);
    }

    void RasterizerMemoryArena::full_reset() {
        std::unique_lock<std::mutex> sync_lock(sync_mutex_);

        sync_cv_.wait(sync_lock, [this]() {
            return active_frames_ == 0 && pending_render_frames_ == 0;
        });

        {
            const std::scoped_lock lock(arena_mutex_, frame_mutex_);

            frame_contexts_.clear();

            for (auto& entry : device_arenas_) {
                const auto device = entry.first;
                auto& arena = entry.second;
                if (arena) {
                    // a poisoned CUDA context (e.g. async illegal address during
                    // training) must not escalate full_reset → std::terminate on the
                    // ~Trainer shutdown path. Log and continue decommitting host state.
                    bool device_drained = false;
                    const cudaError_t set_status = cudaSetDevice(device);
                    if (set_status != cudaSuccess) {
                        ensure_cuda_success(
                            set_status, "cudaSetDevice(arena full_reset)",
                            detail::format_cuda_safe("device={}", device),
                            LFS_SOURCE_SITE_CURRENT(),
                            CudaFailureDisposition::LogOnlyNoLatch);
                    } else {
                        const cudaError_t sync_status = cudaDeviceSynchronize();
                        device_drained = sync_status == cudaSuccess;
                        if (!device_drained) {
                            ensure_cuda_success(
                                sync_status, "cudaDeviceSynchronize(arena full_reset)",
                                detail::format_cuda_safe("device={}", device),
                                LFS_SOURCE_SITE_CURRENT(),
                                CudaFailureDisposition::LogOnlyNoLatch);
                        }
                    }

                    // No frame can own the arena now. Publish the empty high-water
                    // before deciding which VMM chunks are unused, otherwise the old
                    // frame offset pins every chunk it crossed.
                    if (device_drained) {
                        arena->offset.store(0, std::memory_order_release);
                        try {
                            decommit_unused_memory(*arena, true);
                        } catch (const std::exception& e) {
                            LOG_ERROR("RasterizerMemoryArena full_reset decommit failed "
                                      "(continuing teardown): %s",
                                      e.what());
                        } catch (...) {
                            LOG_ERROR("RasterizerMemoryArena full_reset decommit failed "
                                      "(unknown; continuing teardown)");
                        }
                    } else {
                        LOG_WARN("Skipping rasterizer arena decommit: device %d did not drain", device);
                    }
                }
            }

            active_frames_ = 0;
            pending_render_frames_ = 0;

            try {
                empty_cuda_cache();
            } catch (const std::exception& e) {
                LOG_ERROR("RasterizerMemoryArena full_reset empty_cuda_cache failed "
                          "(continuing teardown): %s",
                          e.what());
            } catch (...) {
                LOG_ERROR("RasterizerMemoryArena full_reset empty_cuda_cache failed "
                          "(unknown; continuing teardown)");
            }
        }

        {
            std::lock_guard<std::mutex> event_lock(last_frame_event_mutex_);
            if (last_frame_event_) {
                const cudaError_t destroy_status = cudaEventDestroy(last_frame_event_);
                if (destroy_status != cudaSuccess) {
                    ensure_cuda_success(
                        destroy_status, "cudaEventDestroy(arena frame completion)",
                        "context=arena reset", LFS_SOURCE_SITE_CURRENT(),
                        CudaFailureDisposition::LogOnlyNoLatch);
                }
                last_frame_event_ = nullptr;
            }
            last_frame_event_valid_ = false;
        }

        sync_lock.unlock();
        sync_cv_.notify_all();
        LOG_DEBUG("Arena reset");
    }

    RasterizerMemoryArena::Arena& RasterizerMemoryArena::get_or_create_arena(int device) {
        LFS_CUDA_BREADCRUMB("arena.get_or_create");
        std::lock_guard<std::mutex> lock(arena_mutex_);

        LFS_CUDA_CHECK_MSG(cudaSetDevice(device),
                           "RasterizerMemoryArena initialization device={}", device);

        auto& arena_ptr = device_arenas_[device];
        if (!arena_ptr) {
            arena_ptr = std::make_unique<Arena>();
            arena_ptr->device = device;
            arena_ptr->last_log_time = std::chrono::steady_clock::now();

            if (config_.enable_vmm && is_vmm_supported(device)) {
                // Use VMM path
                auto& arena = *arena_ptr;

                // Get allocation granularity
                CUmemAllocationProp prop = {};
                prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
                prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
                prop.location.id = device;

                size_t granularity = 0;
                CUresult result = cuMemGetAllocationGranularity(&granularity, &prop,
                                                                CU_MEM_ALLOC_GRANULARITY_MINIMUM);
                if (result != CUDA_SUCCESS) {
                    // Fall back to default granularity
                    granularity = 2 << 20; // 2MB
                }
                arena.granularity = std::max(granularity, config_.granularity);

                // Reserve virtual address space (this is FREE!)
                arena.virtual_size = config_.virtual_size;
                result = cuMemAddressReserve(&arena.d_ptr, arena.virtual_size, 0, 0, 0);
                if (result != CUDA_SUCCESS) {
                    LOG_WARN("VMM reservation failed, using traditional allocation");
                    arena.d_ptr = 0;
                    arena.virtual_size = 0;
                } else {
                    // Reserving VA is free. Physical memory is committed only
                    // after the first frame has measured its actual requirement.
                    arena.generation = generation_counter_.fetch_add(1, std::memory_order_relaxed);
                    arena.offset.store(0, std::memory_order_release);
                    return *arena_ptr;
                }
            }

            // Fallback to traditional allocation (either VMM not supported or failed)
            auto& arena = *arena_ptr;
            arena.granularity = config_.alignment;
            arena.generation = generation_counter_.fetch_add(1, std::memory_order_relaxed);
            arena.offset.store(0, std::memory_order_release);
            LOG_INFO("Traditional arena initialized without physical backing: device=%d", device);
        }

        return *arena_ptr;
    }

    bool RasterizerMemoryArena::commit_more_memory(Arena& arena, size_t required_size) {
        // Only for VMM-enabled arenas
        if (arena.d_ptr == 0) {
            return false;
        }

        // The caller supplies the measured growth delta. Hardware granularity is
        // the only permitted rounding.
        size_t commit_size = align_up(required_size, arena.granularity);
        if (required_size == 0) {
            return true;
        }
        if (commit_size == 0) {
            return false;
        }

        // Ensure we don't exceed limits
        if (commit_size > config_.max_physical ||
            arena.committed_size > config_.max_physical - commit_size) {
            return false;
        }

        // Check if we'd exceed virtual space
        if (commit_size > arena.virtual_size ||
            arena.committed_size > arena.virtual_size - commit_size) {
            return false;
        }

        // Check available GPU memory with larger buffer
        size_t free_memory = 0;
        size_t total_memory = 0;
        cudaError_t memory_status = cudaMemGetInfo(&free_memory, &total_memory);
        if (memory_status != cudaSuccess) {
            ensure_cuda_success(
                memory_status, "cudaMemGetInfo(arena VMM commit)",
                detail::format_cuda_safe("device={}, requested_bytes={}", arena.device, commit_size),
                LFS_SOURCE_SITE_CURRENT(), CudaFailureDisposition::LogOnly);
            return false;
        }

        // Need substantial buffer for VMM and other operations
        size_t buffer_needed = growth_headroom_bytes(total_memory);

        if (free_memory < commit_size + buffer_needed) {
            // Try cleanup
            empty_cuda_cache();
            memory_status = cudaMemGetInfo(&free_memory, &total_memory);
            if (memory_status != cudaSuccess) {
                ensure_cuda_success(
                    memory_status, "cudaMemGetInfo(arena VMM commit retry)",
                    detail::format_cuda_safe("device={}, requested_bytes={}", arena.device, commit_size),
                    LFS_SOURCE_SITE_CURRENT(), CudaFailureDisposition::LogOnly);
                return false;
            }

            if (free_memory < commit_size + buffer_needed) {
                // Not enough memory - try to allocate as much as we can up to requested size
                size_t available = free_memory > buffer_needed ? free_memory - buffer_needed : 0;
                commit_size = std::min(commit_size, available);
                commit_size = (commit_size / arena.granularity) * arena.granularity;
                if (commit_size < arena.granularity) {
                    return false;
                }
            }
        }

        CUmemAllocationProp prop = {};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = arena.device;

        CUmemAccessDesc access_desc = {};
        access_desc.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        access_desc.location.id = arena.device;
        access_desc.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;

        // Map in bounded pieces. Decommit releases whole chunks above the
        // retained peak, so one chunk per growth would stay committed until
        // the peak fell below its start.
        const size_t piece_limit = std::max(arena.granularity,
                                            (kCommitPieceBytes / arena.granularity) * arena.granularity);
        const size_t base = align_up(arena.committed_size, arena.granularity);
        size_t committed = 0;
        while (committed < commit_size) {
            const size_t piece = std::min(piece_limit, commit_size - committed);
            const CUdeviceptr ptr = arena.d_ptr + base + committed;
            CUmemGenericAllocationHandle handle;
            if (cuMemCreate(&handle, piece, &prop, 0) != CUDA_SUCCESS) {
                break;
            }
            if (cuMemMap(ptr, piece, 0, handle, 0) != CUDA_SUCCESS) {
                cuMemRelease(handle);
                break;
            }
            if (cuMemSetAccess(ptr, piece, &access_desc, 1) != CUDA_SUCCESS) {
                cuMemUnmap(ptr, piece);
                cuMemRelease(handle);
                break;
            }
            {
                std::lock_guard<std::mutex> lock(arena.chunks_mutex);
                arena.chunks.push_back({handle, base + committed, piece, true});
            }
            committed += piece;
        }
        if (committed == 0) {
            return false;
        }

        arena.committed_size = base + committed;
        arena.capacity = arena.committed_size;
        arena.realloc_count.fetch_add(1, std::memory_order_relaxed);

        LOG_DEBUG("Committed %zu MB (total: %zu MB)", committed >> 20, arena.committed_size >> 20);

        arena.boundaries_since_growth = 0;
        return true;
    }

    void RasterizerMemoryArena::decommit_unused_memory(Arena& arena,
                                                       const bool release_all,
                                                       const bool allow_reclaim) {
        // Called with arena_mutex_ held
        // The caller must additionally own the global frame gate and have
        // synchronized the device. cuMemUnmap/cudaFree are not stream ordered.
        const size_t current_offset = arena.offset.load(std::memory_order_acquire);
        const size_t recent_peak = arena.peak_usage.load(std::memory_order_acquire);
        const size_t granularity = std::max<size_t>(arena.granularity, 1);
        const auto reset_logical_peak = [&arena, current_offset]() {
            size_t lifetime_peak = arena.lifetime_peak_usage.load(std::memory_order_relaxed);
            while (current_offset > lifetime_peak) {
                if (arena.lifetime_peak_usage.compare_exchange_weak(lifetime_peak, current_offset)) {
                    break;
                }
            }
            arena.peak_usage.store(current_offset, std::memory_order_release);
            arena.peak_usage_period.store(0, std::memory_order_release);
        };

        if (arena.d_ptr == 0) {
            if (current_offset == 0 && arena.fallback_buffer) {
                void* const released = arena.fallback_buffer;
                const size_t released_bytes = arena.committed_size;
                const cudaError_t free_status = cudaFree(released);
                if (free_status != cudaSuccess) {
                    ensure_cuda_success(
                        free_status, "cudaFree(arena boundary release)",
                        detail::format_cuda_safe("ptr={}, bytes={}", released, released_bytes),
                        LFS_SOURCE_SITE_CURRENT(), CudaFailureDisposition::LogOnlyNoLatch);
                    return;
                }
                arena.fallback_buffer = nullptr;
                arena.committed_size = 0;
                arena.capacity = 0;
                LOG_DEBUG("Released %zu MB fallback arena backing at boundary",
                          released_bytes >> 20);
            }
            reset_logical_peak();
            return;
        }

        const size_t retained_floor = release_all
                                          ? 0
                                          : align_up(
                                                recent_peak > std::numeric_limits<size_t>::max() - granularity
                                                    ? std::numeric_limits<size_t>::max()
                                                    : recent_peak + granularity,
                                                granularity);

        if (!release_all &&
            (!allow_reclaim || retained_floor >= arena.committed_size ||
             arena.committed_size - retained_floor <= granularity)) {
            reset_logical_peak();
            return;
        }

        std::lock_guard<std::mutex> chunk_lock(arena.chunks_mutex);
        size_t total_freed = 0;
        size_t chunks_removed = 0;
        while (!arena.chunks.empty()) {
            auto& chunk = arena.chunks.back();
            if (chunk.offset < retained_floor) {
                break;
            }
            if (chunk.is_mapped) {
                const CUresult unmap_status =
                    cuMemUnmap(arena.d_ptr + chunk.offset, chunk.size);
                if (unmap_status != CUDA_SUCCESS) {
                    LOG_ERROR("Failed to unmap rasterizer arena chunk at offset=%zu bytes; "
                              "stopping boundary decommit",
                              chunk.offset);
                    break;
                }
                const CUresult release_status = cuMemRelease(chunk.handle);
                if (release_status != CUDA_SUCCESS) {
                    LOG_ERROR("Failed to release rasterizer arena physical handle at offset=%zu bytes",
                              chunk.offset);
                }
                chunk.is_mapped = false;
            }
            total_freed += chunk.size;
            ++chunks_removed;
            arena.chunks.pop_back();
        }

        const size_t retained_size = arena.chunks.empty()
                                         ? 0
                                         : arena.chunks.back().offset + arena.chunks.back().size;
        arena.committed_size = retained_size;
        arena.capacity = retained_size;

        if (chunks_removed > 0) {
            LOG_DEBUG("Decommitted %zu MB (%zu chunks), arena now at %zu MB",
                      total_freed >> 20, chunks_removed, arena.committed_size >> 20);
        } else {
            LOG_TRACE("No unused chunks to decommit");
        }

        reset_logical_peak();
    }

    bool RasterizerMemoryArena::shrink_at_boundary(bool release_all) {
        std::unique_lock<std::mutex> sync_lock(sync_mutex_);

        // active_frames_ is the single global ownership count used by both the
        // training and rendering paths. Holding sync_mutex_ after it reaches zero
        // prevents either thread from beginning a peer frame while mappings move.
        if (release_all) {
            sync_cv_.wait(sync_lock, [this]() { return active_frames_ == 0; });
        } else if (active_frames_ != 0) {
            return false;
        }

        bool success = true;
        {
            std::lock_guard<std::mutex> arena_lock(arena_mutex_);
            // A shrink boundary that decommits nothing on any device only advances
            // the hysteresis count and resets the logical peak, exactly as
            // decommit_unused_memory() would; the device sync it needs before
            // unmapping is skipped then.
            bool vram_plentiful = false;
            if (!release_all) {
                size_t free_bytes = 0;
                size_t total_bytes = 0;
                if (cudaMemGetInfo(&free_bytes, &total_bytes) == cudaSuccess && total_bytes > 0) {
                    const size_t min_comfortable_free = std::max<size_t>(2ULL << 30, total_bytes / 5);
                    vram_plentiful = (free_bytes >= min_comfortable_free);
                }
            }
            const auto would_decommit = [vram_plentiful](const Arena& arena) {
                if (vram_plentiful)
                    return false;
                const size_t current_offset = arena.offset.load(std::memory_order_acquire);
                if (arena.d_ptr == 0)
                    return current_offset == 0 && arena.fallback_buffer != nullptr;
                const std::uint32_t boundaries = std::min<std::uint32_t>(
                    arena.boundaries_since_growth + 1, std::numeric_limits<std::uint32_t>::max());
                if (boundaries < 2)
                    return false;
                const size_t recent_peak = arena.peak_usage.load(std::memory_order_acquire);
                const size_t granularity = std::max<size_t>(arena.granularity, 1);
                const size_t retained_floor =
                    align_up(recent_peak > std::numeric_limits<size_t>::max() - granularity
                                 ? std::numeric_limits<size_t>::max()
                                 : recent_peak + granularity,
                             granularity);
                return retained_floor < arena.committed_size &&
                       arena.committed_size - retained_floor > granularity;
            };
            const bool any_decommit =
                release_all || std::any_of(device_arenas_.begin(), device_arenas_.end(), [&](const auto& entry) {
                    return entry.second && would_decommit(*entry.second);
                });
            if (!any_decommit) {
                for (auto& [device, arena_ptr] : device_arenas_) {
                    if (!arena_ptr)
                        continue;
                    Arena& arena = *arena_ptr;
                    arena.boundaries_since_growth = std::min<std::uint32_t>(
                        arena.boundaries_since_growth + 1, std::numeric_limits<std::uint32_t>::max());
                    const size_t current_offset = arena.offset.load(std::memory_order_acquire);
                    size_t lifetime_peak = arena.lifetime_peak_usage.load(std::memory_order_relaxed);
                    while (current_offset > lifetime_peak) {
                        if (arena.lifetime_peak_usage.compare_exchange_weak(lifetime_peak, current_offset))
                            break;
                    }
                    arena.peak_usage.store(current_offset, std::memory_order_release);
                    arena.peak_usage_period.store(0, std::memory_order_release);
                }
            }
            for (auto& [device, arena_ptr] : device_arenas_) {
                if (!any_decommit)
                    break;
                if (!arena_ptr) {
                    continue;
                }

                const cudaError_t set_status = cudaSetDevice(device);
                if (set_status != cudaSuccess) {
                    ensure_cuda_success(
                        set_status, "cudaSetDevice(arena boundary shrink)",
                        detail::format_cuda_safe("device={}", device),
                        LFS_SOURCE_SITE_CURRENT(), CudaFailureDisposition::LogOnlyNoLatch);
                    success = false;
                    continue;
                }
                const cudaError_t sync_status = cudaDeviceSynchronize();
                if (sync_status != cudaSuccess) {
                    ensure_cuda_success(
                        sync_status, "cudaDeviceSynchronize(arena boundary shrink)",
                        detail::format_cuda_safe("device={}", device),
                        LFS_SOURCE_SITE_CURRENT(), CudaFailureDisposition::LogOnlyNoLatch);
                    success = false;
                    continue;
                }

                if (release_all) {
                    arena_ptr->offset.store(0, std::memory_order_release);
                } else {
                    arena_ptr->boundaries_since_growth = std::min<std::uint32_t>(
                        arena_ptr->boundaries_since_growth + 1,
                        std::numeric_limits<std::uint32_t>::max());
                }
                const bool allow_reclaim =
                    release_all || arena_ptr->boundaries_since_growth >= 2;
                decommit_unused_memory(*arena_ptr, release_all, allow_reclaim);
            }
        }

        if (release_all) {
            std::lock_guard<std::mutex> frame_lock(frame_mutex_);
            frame_contexts_.clear();
        }

        sync_lock.unlock();
        sync_cv_.notify_all();
        return success;
    }

    bool RasterizerMemoryArena::shrink_to_current_at_boundary() {
        return shrink_at_boundary(false);
    }

    bool RasterizerMemoryArena::release_at_boundary() {
        return shrink_at_boundary(true);
    }

    size_t RasterizerMemoryArena::release_idle_for_pressure() {
        // Runs inside an allocation's OOM path, possibly under a caller's
        // arena locks: never wait, never allocate.
        std::unique_lock<std::mutex> sync_lock(sync_mutex_, std::try_to_lock);
        if (!sync_lock.owns_lock() || active_frames_ != 0) {
            return 0;
        }
        std::unique_lock<std::mutex> arena_lock(arena_mutex_, std::try_to_lock);
        if (!arena_lock.owns_lock()) {
            return 0;
        }
        int previous_device = -1;
        if (cudaGetDevice(&previous_device) != cudaSuccess) {
            (void)cudaGetLastError();
            return 0;
        }
        size_t released = 0;
        for (auto& [device, arena_ptr] : device_arenas_) {
            if (!arena_ptr || arena_ptr->committed_size == 0 ||
                cudaSetDevice(device) != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) {
                (void)cudaGetLastError();
                continue;
            }
            const size_t before = arena_ptr->committed_size;
            const size_t need = std::max(before, arena_ptr->peak_usage.load(std::memory_order_relaxed));
            arena_ptr->offset.store(0, std::memory_order_release);
            decommit_unused_memory(*arena_ptr, true, true);
            if (arena_ptr->committed_size < before) {
                released += before - arena_ptr->committed_size;
                // Owed until a frame commits it again; the high-water of the
                // views seen so far still describes what frames need.
                arena_ptr->pressure_need = std::max(arena_ptr->pressure_need, need);
                arena_ptr->peak_usage.store(need, std::memory_order_release);
            }
        }
        if (cudaSetDevice(previous_device) != cudaSuccess) {
            (void)cudaGetLastError();
        }
        if (released > 0) {
            std::lock_guard<std::mutex> frame_lock(frame_mutex_);
            frame_contexts_.clear();
        }
        return released;
    }

    char* RasterizerMemoryArena::allocate_internal(
        Arena& arena, const size_t size, const uint64_t frame_id,
        const char* label) {
        LFS_CUDA_BREADCRUMB("arena.allocate");
        size_t aligned_size = align_size(size);

        // Sanity check
        if (aligned_size > config_.max_physical) {
            LOG_ERROR("Arena allocation '%s' request %zu MB exceeds max physical size %zu MB",
                      label ? label : "unnamed",
                      aligned_size >> 20,
                      config_.max_physical >> 20);
            log_arena_failure_vram_snapshot(
                label ? label : "unnamed", arena.committed_size,
                arena.peak_usage.load(std::memory_order_relaxed));
            return nullptr;
        }

        // Retry loop - keep trying until we succeed or hit max retries
        const int MAX_RETRIES = 5;
        for (int retry = 0; retry < MAX_RETRIES; ++retry) {
            // Try to allocate
            size_t offset = arena.offset.fetch_add(aligned_size, std::memory_order_acq_rel);

            if (offset + aligned_size <= arena.committed_size) {
                // Success!
                char* ptr = nullptr;
                if (arena.d_ptr != 0) {
                    ptr = reinterpret_cast<char*>(arena.d_ptr) + offset;
                } else {
                    ptr = static_cast<char*>(arena.fallback_buffer) + offset;
                }

                // Update peak usage
                size_t current_usage = offset + aligned_size;
                size_t peak = arena.peak_usage.load(std::memory_order_relaxed);
                while (current_usage > peak) {
                    if (arena.peak_usage.compare_exchange_weak(peak, current_usage)) {
                        break;
                    }
                }

                size_t lifetime_peak = arena.lifetime_peak_usage.load(std::memory_order_relaxed);
                while (current_usage > lifetime_peak) {
                    if (arena.lifetime_peak_usage.compare_exchange_weak(lifetime_peak, current_usage)) {
                        break;
                    }
                }

                size_t period_peak = arena.peak_usage_period.load(std::memory_order_relaxed);
                while (current_usage > period_peak) {
                    if (arena.peak_usage_period.compare_exchange_weak(period_peak, current_usage)) {
                        break;
                    }
                }

                BufferHandle handle;
                handle.ptr = ptr;
                handle.size = aligned_size;
                handle.generation = arena.generation;
                handle.device = arena.device;
                record_allocation(frame_id, handle);

                return ptr;
            }

            // Allocation failed - revert the offset
            arena.offset.fetch_sub(aligned_size, std::memory_order_acq_rel);

            // Try to grow the arena
            std::lock_guard<std::mutex> lock(arena_mutex_);

            // Re-check current state after getting lock
            size_t current_offset = arena.offset.load(std::memory_order_acquire);
            size_t total_needed = current_offset + aligned_size;

            // Check if someone else already grew it
            if (total_needed <= arena.committed_size) {
                continue; // Retry allocation
            }

            // We need to grow - calculate how much
            const size_t growth_needed = total_needed - arena.committed_size;
            if (total_needed > config_.max_physical) {
                LOG_ERROR("Arena allocation '%s' capacity limit reached: max=%zu MB, total_needed=%zu MB, request=%zu MB",
                          label ? label : "unnamed",
                          config_.max_physical >> 20, total_needed >> 20, aligned_size >> 20);
                log_arena_failure_vram_snapshot(
                    label ? label : "unnamed", arena.committed_size,
                    arena.peak_usage.load(std::memory_order_relaxed));
                return nullptr;
            }

            // Try to grow
            bool success = false;
            if (arena.d_ptr != 0) {
                // VMM path: commit_more_memory only maps virgin physical pages at
                // the tail of the virtual reservation without moving or unmapping
                // any existing addresses, so no device-wide drain is needed.
                success = commit_more_memory(arena, growth_needed);
            } else {
                // Traditional path: required_size is the measured total, with
                // only the arena's 256-byte sub-allocation alignment applied.
                success = grow_arena(arena, total_needed);
            }

            if (!success) {
                if (retry < MAX_RETRIES - 1) {
                    LOG_DEBUG("Growth failed, cleanup and retry %d/%d", retry + 1, MAX_RETRIES);
                    empty_cuda_cache();
                    const cudaError_t sync_status = cudaDeviceSynchronize();
                    if (sync_status != cudaSuccess) {
                        ensure_cuda_success(
                            sync_status, "cudaDeviceSynchronize(arena growth retry)",
                            detail::format_cuda_safe("retry={}, requested_bytes={}", retry + 1, aligned_size),
                            LFS_SOURCE_SITE_CURRENT(), CudaFailureDisposition::LogOnly);
                    }
                    std::this_thread::sleep_for(std::chrono::milliseconds(100));
                    continue;
                } else {
                    LOG_ERROR("Out of memory after %d attempts: allocation='%s' requested=%zu MB, usage=%zu MB, committed=%zu MB, max=%zu MB",
                              MAX_RETRIES, label ? label : "unnamed",
                              size >> 20, current_offset >> 20,
                              arena.committed_size >> 20, config_.max_physical >> 20);
                    log_arena_failure_vram_snapshot(
                        label ? label : "unnamed", arena.committed_size,
                        arena.peak_usage.load(std::memory_order_relaxed));
                    return nullptr;
                }
            }

            // Growth succeeded, retry allocation
        }

        LOG_ERROR("Allocation loop exhausted for '%s'", label ? label : "unnamed");
        log_arena_failure_vram_snapshot(
            label ? label : "unnamed", arena.committed_size,
            arena.peak_usage.load(std::memory_order_relaxed));
        return nullptr;
    }

    bool RasterizerMemoryArena::grow_arena(Arena& arena, size_t required_size) {
        LFS_CUDA_BREADCRUMB("arena.grow");
        // Called with arena_mutex_ held (fallback for non-VMM systems)
        const size_t old_capacity = arena.capacity;
        const size_t new_capacity = align_up(required_size, config_.alignment);

        if (new_capacity == 0 || new_capacity <= arena.capacity ||
            new_capacity > config_.max_physical) {
            LOG_ERROR("Cannot grow: capacity=%zu MB, required=%zu MB, max=%zu GB",
                      arena.capacity >> 20, required_size >> 20, config_.max_physical >> 30);
            return false;
        }

        size_t free_memory, total_memory;
        cudaError_t err = cudaMemGetInfo(&free_memory, &total_memory);
        if (err != cudaSuccess) {
            ensure_cuda_success(err, "cudaMemGetInfo(arena growth)",
                                detail::format_cuda_safe("required_bytes={}", required_size),
                                LFS_SOURCE_SITE_CURRENT(),
                                CudaFailureDisposition::LogOnly);
            return false;
        }

        const size_t additional_needed = new_capacity - arena.capacity;
        constexpr size_t MIN_FREE_BUFFER = 200 << 20;

        LOG_DEBUG("Growing arena: %zu MB -> %zu MB (need %zu MB, free %zu MB)",
                  old_capacity >> 20, new_capacity >> 20, additional_needed >> 20, free_memory >> 20);

        if (free_memory < additional_needed + MIN_FREE_BUFFER) {
            LOG_DEBUG("Low memory, attempting cleanup");
            empty_cuda_cache();
            err = cudaMemGetInfo(&free_memory, &total_memory);
            if (err != cudaSuccess) {
                ensure_cuda_success(
                    err, "cudaMemGetInfo(arena growth retry)",
                    detail::format_cuda_safe("required_bytes={}", required_size),
                    LFS_SOURCE_SITE_CURRENT(), CudaFailureDisposition::LogOnly);
                return false;
            }

            if (free_memory < additional_needed + MIN_FREE_BUFFER) {
                LOG_WARN("Insufficient memory for growth: need %zu MB, free %zu MB",
                         additional_needed >> 20, free_memory >> 20);
                return false;
            }
        }

        void* new_buffer = nullptr;
        err = cudaMalloc(&new_buffer, new_capacity);
        if (err != cudaSuccess) {
            ensure_cuda_success(err, "cudaMalloc(arena growth)",
                                detail::format_cuda_safe("old_capacity={}, new_capacity={}, required={}",
                                                         old_capacity, new_capacity, required_size),
                                LFS_SOURCE_SITE_CURRENT(),
                                CudaFailureDisposition::LogOnly);
            return false;
        }

        LOG_TRACE("Arena realloc: %zu MB", new_capacity >> 20);

        const size_t copy_size = arena.offset.load(std::memory_order_acquire);
        if (copy_size > 0 && arena.fallback_buffer) {
            err = cudaMemcpy(new_buffer, arena.fallback_buffer, copy_size, cudaMemcpyDeviceToDevice);
            if (err != cudaSuccess) {
                ensure_cuda_success(err, "cudaMemcpy(arena growth)",
                                    detail::format_cuda_safe("copy_bytes={}, old_capacity={}, new_capacity={}",
                                                             copy_size, old_capacity, new_capacity),
                                    LFS_SOURCE_SITE_CURRENT(),
                                    CudaFailureDisposition::LogOnly);
                const cudaError_t free_status = cudaFree(new_buffer);
                if (free_status != cudaSuccess) {
                    ensure_cuda_success(
                        free_status, "cudaFree(failed arena growth buffer)",
                        detail::format_cuda_safe("ptr={}, bytes={}", new_buffer, new_capacity),
                        LFS_SOURCE_SITE_CURRENT(), CudaFailureDisposition::LogOnlyNoLatch);
                }
                return false;
            }
        }

        if (arena.fallback_buffer) {
            const cudaError_t free_status = cudaFree(arena.fallback_buffer);
            if (free_status != cudaSuccess) {
                ensure_cuda_success(
                    free_status, "cudaFree(previous arena backing)",
                    detail::format_cuda_safe("ptr={}, bytes={}", arena.fallback_buffer, old_capacity),
                    LFS_SOURCE_SITE_CURRENT(), CudaFailureDisposition::LogOnlyNoLatch);
            }
        }
        arena.fallback_buffer = new_buffer;
        arena.capacity = new_capacity;
        arena.committed_size = new_capacity;
        arena.boundaries_since_growth = 0;
        arena.generation = generation_counter_.fetch_add(1, std::memory_order_relaxed);
        arena.realloc_count.fetch_add(1, std::memory_order_relaxed);

        const cudaError_t memory_status = cudaMemGetInfo(&free_memory, &total_memory);
        if (memory_status == cudaSuccess) {
            LOG_DEBUG("Growth successful: new capacity=%zu MB, GPU free=%zu MB",
                      new_capacity >> 20, free_memory >> 20);
        } else {
            ensure_cuda_success(
                memory_status, "cudaMemGetInfo(arena post-growth statistics)",
                detail::format_cuda_safe("new_capacity={}", new_capacity), LFS_SOURCE_SITE_CURRENT(),
                CudaFailureDisposition::LogOnly);
            LOG_DEBUG("Growth successful: new capacity=%zu MB", new_capacity >> 20);
        }

        return true;
    }

    size_t RasterizerMemoryArena::align_size(size_t size) const {
        return (size + config_.alignment - 1) & ~(config_.alignment - 1);
    }

    void RasterizerMemoryArena::record_allocation(uint64_t frame_id, const BufferHandle& handle) {
        std::lock_guard<std::mutex> lock(frame_mutex_);

        auto it = frame_contexts_.find(frame_id);
        if (it != frame_contexts_.end()) {
            it->second.buffers.push_back(handle);
            it->second.total_allocated += handle.size;
        }
    }

    RasterizerMemoryArena::Statistics RasterizerMemoryArena::get_statistics() const {
        Statistics stats;

        std::lock_guard<std::mutex> lock(arena_mutex_);

        for (const auto& entry : device_arenas_) {
            const auto& arena_ptr = entry.second;
            if (arena_ptr) {
                stats.current_usage += arena_ptr->offset.load(std::memory_order_relaxed);
                stats.peak_usage = std::max(stats.peak_usage,
                                            arena_ptr->peak_usage.load(std::memory_order_relaxed));
                stats.capacity += arena_ptr->committed_size;
                stats.reallocation_count += arena_ptr->realloc_count.load(std::memory_order_relaxed);
            }
        }

        stats.frame_count = total_frames_processed_.load(std::memory_order_relaxed);
        stats.utilization_ratio = stats.capacity > 0 ? static_cast<float>(stats.current_usage) / static_cast<float>(stats.capacity) : 0.0f;

        return stats;
    }

    RasterizerMemoryArena::MemoryInfo RasterizerMemoryArena::get_memory_info() const {
        MemoryInfo info;

        int device;
        cudaError_t err = cudaGetDevice(&device);
        if (err == cudaSuccess) {
            std::lock_guard<std::mutex> lock(arena_mutex_);
            auto it = device_arenas_.find(device);
            if (it != device_arenas_.end() && it->second) {
                const auto& arena = *it->second;
                info.arena_capacity = arena.committed_size;
                info.current_usage = arena.offset.load(std::memory_order_relaxed);
                info.peak_usage = arena.peak_usage.load(std::memory_order_relaxed);
                // Physical backing stays disclosed as allocated; required is the
                // logical high-water rounded only to this arena's granularity.
                info.required_bytes = align_up(
                    info.peak_usage, std::max<size_t>(arena.granularity, 1));
                info.num_reallocations = arena.realloc_count.load(std::memory_order_relaxed);
                info.recommit_bytes = arena.pressure_need > arena.committed_size
                                          ? arena.pressure_need - arena.committed_size
                                          : 0;
                info.utilization_percent = info.arena_capacity > 0 ? (100.0f * info.peak_usage / info.arena_capacity) : 0.0f;
            }
        } else {
            ensure_cuda_success(err, "cudaGetDevice(arena memory info)", {},
                                LFS_SOURCE_SITE_CURRENT(),
                                CudaFailureDisposition::LogOnly);
        }

        const cudaError_t memory_status = cudaMemGetInfo(&info.gpu_free, &info.gpu_total);
        if (memory_status != cudaSuccess) {
            ensure_cuda_success(memory_status, "cudaMemGetInfo(arena memory info)", {},
                                LFS_SOURCE_SITE_CURRENT(),
                                CudaFailureDisposition::LogOnly);
        }
        return info;
    }

    bool RasterizerMemoryArena::is_under_memory_pressure() const {
        return get_memory_pressure() > 0.8f;
    }

    float RasterizerMemoryArena::get_memory_pressure() const {
        size_t free_memory, total_memory;
        cudaError_t err = cudaMemGetInfo(&free_memory, &total_memory);
        if (err != cudaSuccess) {
            ensure_cuda_success(err, "cudaMemGetInfo(arena memory pressure)",
                                "fallback=maximum pressure", LFS_SOURCE_SITE_CURRENT(),
                                CudaFailureDisposition::LogOnly);
            return 1.0f;
        }
        return 1.0f - (static_cast<float>(free_memory) / static_cast<float>(total_memory));
    }

    RasterizerMemoryArena& GlobalArenaManager::get_arena() {
        std::lock_guard<std::mutex> lock(init_mutex_);

        if (shutdown_) {
            LOG_ERROR("Attempted to access the global rasterizer arena after shutdown");
            throw std::runtime_error("Global rasterizer arena is shut down");
        }

        if (!arena_) {
            // Auto-detect GPU VRAM size
            size_t free_mem = 0;
            size_t total_mem = 0;
            LFS_CUDA_CHECK_MSG(cudaMemGetInfo(&free_mem, &total_mem),
                               "initializing the global rasterizer arena");

            // Create with VMM-optimized settings
            RasterizerMemoryArena::Config config;
            config.virtual_size = 32ULL << 30; // 32GB virtual (costs nothing!)
            config.max_physical = total_mem;   // Auto-detected from GPU
            config.granularity = 2 << 20;      // 2MB chunks
            config.alignment = 256;
            config.log_interval = 1000;      // Log every 1000 frames

            arena_ = std::make_unique<RasterizerMemoryArena>(config);
            // Between frames the arena holds memory nothing uses; a refine or
            // reorder short of VRAM takes it instead of failing.
            MemoryPressureCoordinator::instance().register_client(PressureClient{
                .name = "idle-rasterizer-arena",
                .priority = 20,
                .domain = MemoryDomain::CudaDevice,
                .affinity = PressureAffinity::ImmediateThreadSafe,
                .estimate = nullptr,
                .shrink = [this](const PressureRequest&) {
                    std::unique_lock<std::mutex> lock(init_mutex_, std::try_to_lock);
                    if (!lock.owns_lock() || shutdown_ || !arena_) {
                        return ReclaimResult{};
                    }
                    return ReclaimResult{.logical_bytes_released = arena_->release_idle_for_pressure()};
                },
            });
        }
        return *arena_;
    }

    RasterizerMemoryArena* GlobalArenaManager::try_get_arena() {
        std::lock_guard<std::mutex> lock(init_mutex_);
        return shutdown_ ? nullptr : arena_.get();
    }

    void GlobalArenaManager::reset() {
        std::lock_guard<std::mutex> lock(init_mutex_);
        arena_.reset();
    }

    bool RasterizerMemoryArena::is_rendering_active() const {
        std::lock_guard<std::mutex> sync_lock(sync_mutex_);
        return pending_render_frames_ > 0;
    }

    void RasterizerMemoryArena::set_rendering_active(bool active) {
        bool should_notify = false;
        {
            std::lock_guard<std::mutex> sync_lock(sync_mutex_);
            if (active) {
                ++pending_render_frames_;
            } else if (pending_render_frames_ > 0) {
                --pending_render_frames_;
                should_notify = pending_render_frames_ == 0;
            } else {
                LOG_WARN("RasterizerMemoryArena::set_rendering_active(false) called with no pending render frames");
            }
        }
        if (should_notify) {
            sync_cv_.notify_all();
        }
    }

} // namespace geosun::splat::core
