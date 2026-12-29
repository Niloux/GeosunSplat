/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/export.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cuda.h>
#include <cuda_runtime.h>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace geosun::splat::core {

    class GlobalArenaManager;
    LFS_CORE_API GlobalArenaManager& global_arena_manager();
    LFS_CORE_API void shutdown_global_arena_manager();
    LFS_CORE_API void log_arena_failure_vram_snapshot(
        std::string_view label, size_t committed_bytes, size_t frame_peak_bytes);
    // VRAM a training frame allocates outside the arena, as training measured
    // it; 0 until measured. Bounds the arena's growth headroom from above.
    LFS_CORE_API void set_measured_frame_headroom_bytes(size_t bytes) noexcept;
    [[nodiscard]] LFS_CORE_API size_t measured_frame_headroom_bytes() noexcept;

    class RasterizerMemoryArena {
    public:
        // Largest physical allocation behind one arena chunk.
        static constexpr size_t kCommitPieceBytes = size_t{64} << 20;

        struct Config {
            size_t virtual_size = 32ULL << 30; // 32GB virtual address space (free!)
            size_t max_physical = 8ULL << 30;  // 8GB max physical memory
            size_t granularity = 2 << 20;      // 2MB allocation granularity
            size_t alignment = 256;
            bool enable_vmm = true; // Disable to use and validate the cudaMalloc fallback.
            size_t log_interval = 1000; // Log every N frames
        };

        struct BufferHandle {
            char* ptr = nullptr;
            size_t size = 0;
            uint64_t generation = 0;
            int device = -1;
        };

        struct FrameContext {
            std::vector<BufferHandle> buffers;
            uint64_t frame_id = 0;
            uint64_t generation = 0;
            size_t total_allocated = 0;
            bool is_active = false;
            std::chrono::steady_clock::time_point timestamp;
        };

        struct Statistics {
            size_t current_usage = 0;
            size_t peak_usage = 0;
            size_t capacity = 0;
            size_t reallocation_count = 0;
            size_t frame_count = 0;
            float utilization_ratio = 0.0f;
        };

        struct MemoryInfo {
            size_t arena_capacity = 0;
            size_t required_bytes = 0;
            size_t current_usage = 0;
            size_t peak_usage = 0;
            size_t gpu_free = 0;
            size_t gpu_total = 0;
            size_t num_reallocations = 0;
            float utilization_percent = 0.0f;
            // Released under VRAM pressure and owed back to later frames.
            size_t recommit_bytes = 0;
        };

    private:
        struct PhysicalChunk {
            CUmemGenericAllocationHandle handle = 0;
            size_t offset = 0;
            size_t size = 0;
            bool is_mapped = false;
        };

        struct Arena {
            // VMM specific
            CUdeviceptr d_ptr = 0;             // Virtual base address
            size_t virtual_size = 0;           // Total virtual space
            size_t committed_size = 0;         // Actually committed physical memory
            size_t granularity = 0;            // Allocation granularity
            std::vector<PhysicalChunk> chunks; // Physical memory chunks
            std::mutex chunks_mutex;

            // Traditional allocation fallback
            void* fallback_buffer = nullptr; // Raw CUDA memory for non-VMM
            std::atomic<size_t> offset{0};   // Current allocation offset
            size_t capacity = 0;           // Same as committed_size for compatibility
            uint64_t generation = 0;
            int device = -1;

            // Statistics
            // Logical high-water since the last explicit shrink/reset boundary.
            std::atomic<size_t> peak_usage{0};
            // Lifetime high-water retained across boundary decommits so teardown
            // diagnostics still report the work done before backing was released.
            std::atomic<size_t> lifetime_peak_usage{0};
            std::atomic<size_t> peak_usage_period{0};
            std::atomic<size_t> total_allocated{0};
            std::atomic<size_t> realloc_count{0};
            std::chrono::steady_clock::time_point last_log_time;
            // B1 hysteresis: avoid immediately undoing a recent recommit.
            std::uint32_t boundaries_since_growth = 0;
            // Committed size given back under VRAM pressure, owed until
            // frames commit the arena back to it.
            size_t pressure_need = 0;
        };

        std::unordered_map<int, std::unique_ptr<Arena>> device_arenas_;
        std::unordered_map<uint64_t, FrameContext> frame_contexts_;
        Config config_;

        mutable std::mutex arena_mutex_;
        mutable std::mutex frame_mutex_;
        std::atomic<uint64_t> frame_counter_{0};
        std::atomic<uint64_t> generation_counter_{0};

        // Performance tracking
        std::atomic<size_t> total_frames_processed_{0};

        // The arena uses a single offset per device, so only one live frame can own it safely.
        // Pending render requests cover the queued-before-active window; active_frames_ covers
        // the actual lifetime once begin_frame succeeds.
        mutable std::mutex sync_mutex_;
        mutable std::condition_variable sync_cv_;
        uint64_t active_frames_ = 0;
        uint64_t pending_render_frames_ = 0;
        uint64_t last_handoff_frame_id_ = 0;

        // Completion event of the most recent stream-aware frame. Invalid when
        // the last frame was legacy (no stream) — the next begin then falls back
        // to a device sync. Guarded by last_frame_event_mutex_.
        mutable std::mutex last_frame_event_mutex_;
        cudaEvent_t last_frame_event_ = nullptr;
        bool last_frame_event_valid_ = false;

    public:
        // Constructors
        LFS_CORE_API RasterizerMemoryArena();
        LFS_CORE_API explicit RasterizerMemoryArena(const Config& cfg);
        LFS_CORE_API ~RasterizerMemoryArena();

        // Delete copy operations
        RasterizerMemoryArena(const RasterizerMemoryArena&) = delete;
        RasterizerMemoryArena& operator=(const RasterizerMemoryArena&) = delete;

        // Allow move operations
        LFS_CORE_API RasterizerMemoryArena(RasterizerMemoryArena&&) noexcept;
        LFS_CORE_API RasterizerMemoryArena& operator=(RasterizerMemoryArena&&) noexcept;

        // Stream-aware frames chain begin→end with a GPU event edge: begin_frame
        // waits (on `stream`) for the previous frame's completion event instead of
        // a device-wide sync, and end_frame records the event on `stream` — which
        // must be the stream all of the frame's arena work was enqueued on. Frames
        // without a stream keep the legacy cudaDeviceSynchronize and invalidate
        // the chain.
        uint64_t begin_frame(bool from_rendering = false) { return begin_frame(nullptr, from_rendering); }
        LFS_CORE_API uint64_t begin_frame(cudaStream_t stream, bool from_rendering = false);
        std::optional<uint64_t> try_begin_frame(bool from_rendering = false) { return try_begin_frame(nullptr, from_rendering); }
        LFS_CORE_API std::optional<uint64_t> try_begin_frame(cudaStream_t stream, bool from_rendering = false);
        LFS_CORE_API void assert_frame_handoff(uint64_t frame_id) const;

        // Bounded wait: with a render pending (set_rendering_active), the trainer
        // cannot START a new frame, so waiting out its current one takes ~one
        // iteration. The timeout covers the refining-iteration case where the
        // trainer holds the frame while blocked on the exclusive render lock the
        // caller's shared lock prevents — give up there instead of deadlocking.
        std::optional<uint64_t> try_begin_frame_for(uint32_t timeout_ms, bool from_rendering = false) {
            return try_begin_frame_for(timeout_ms, nullptr, from_rendering);
        }
        LFS_CORE_API std::optional<uint64_t> try_begin_frame_for(uint32_t timeout_ms, cudaStream_t stream,
                                                                 bool from_rendering = false);
        void end_frame(uint64_t frame_id, bool from_rendering = false) { end_frame(frame_id, nullptr, from_rendering); }
        LFS_CORE_API void end_frame(uint64_t frame_id, cudaStream_t stream, bool from_rendering = false);

        // Caps wait-forever begin_frame() on the CURRENT thread to a bounded
        // wait for its scope — so a cross-thread reader (GUI metric render) that
        // holds render_mutex_ can't deadlock against a refining trainer that
        // holds the arena frame and wants the exclusive lock: the reader's
        // begin_frame bails (throws), the metric is skipped, the lock releases.
        // Training threads never set this, so their acquisition stays blocking.
        class ScopedBeginFrameTimeout {
        public:
            LFS_CORE_API explicit ScopedBeginFrameTimeout(uint32_t timeout_ms);
            LFS_CORE_API ~ScopedBeginFrameTimeout();
            ScopedBeginFrameTimeout(const ScopedBeginFrameTimeout&) = delete;
            ScopedBeginFrameTimeout& operator=(const ScopedBeginFrameTimeout&) = delete;

        private:
            uint32_t previous_ = 0;
        };

        LFS_CORE_API std::function<char*(size_t)> get_allocator(uint64_t frame_id,
                                                               const char* label = nullptr);
        LFS_CORE_API std::vector<BufferHandle> get_frame_buffers(uint64_t frame_id) const;
        LFS_CORE_API void reset_frame(uint64_t frame_id); // Keeps allocation, resets offset
        LFS_CORE_API void cleanup_frames(int keep_recent = 3);
        // Named EXACT-3 boundaries only. Both methods globally gate begin_frame,
        // require zero active training/render frames, and device-synchronize
        // before changing physical mappings. B1 is non-blocking because its caller
        // holds topology locks; B3 waits for an already-active frame to finish.
        LFS_CORE_API bool shrink_to_current_at_boundary();
        LFS_CORE_API bool release_at_boundary();
        // VRAM pressure reclaim: releases every committed piece when no frame
        // is active and no viewer shares the backing, without waiting for a
        // lock. Returns the bytes released; the next frame commits them again.
        LFS_CORE_API size_t release_idle_for_pressure();
        LFS_CORE_API void full_reset();

        LFS_CORE_API Statistics get_statistics() const;
        LFS_CORE_API MemoryInfo get_memory_info() const;
        // Free VRAM the arena leaves untouched when it grows, for the work that
        // allocates outside it during a frame: what training measured, else
        // 1 GiB (at most a tenth of the device).
        [[nodiscard]] static size_t growth_headroom_bytes(size_t total_memory) noexcept {
            const size_t ceiling = std::min(size_t(1) << 30, total_memory / 10);
            const size_t measured = measured_frame_headroom_bytes();
            return measured == 0 ? ceiling : std::min(ceiling, measured);
        }
        LFS_CORE_API void log_memory_status(uint64_t frame_id, bool force = false);

        LFS_CORE_API bool is_under_memory_pressure() const;
        LFS_CORE_API float get_memory_pressure() const;

        LFS_CORE_API bool is_rendering_active() const;
        LFS_CORE_API void set_rendering_active(bool active);

    private:
        Arena& get_or_create_arena(int device);
        // wait_timeout: nullopt = non-blocking try; 0 = wait forever; else bounded.
        std::optional<uint64_t> begin_frame_impl(cudaStream_t stream, bool from_rendering,
                                                 std::optional<uint32_t> wait_timeout_ms);
        cudaError_t wait_for_previous_frame(cudaStream_t stream);
        char* allocate_internal(Arena& arena, size_t size, uint64_t frame_id,
                                const char* label);
        void release_arena_storage(Arena& arena);
        bool grow_arena(Arena& arena, size_t required_size);
        size_t align_size(size_t size) const;
        void record_allocation(uint64_t frame_id, const BufferHandle& handle);
        bool commit_more_memory(Arena& arena, size_t required_size);
        void decommit_unused_memory(Arena& arena, bool release_all = false,
                                    bool allow_reclaim = true);
        bool shrink_at_boundary(bool release_all);
        bool is_vmm_supported(int device) const;
        void empty_cuda_cache();
    };

    class GlobalArenaManager {
    public:
        static GlobalArenaManager& instance() { return global_arena_manager(); }
        LFS_CORE_API RasterizerMemoryArena& get_arena();
        LFS_CORE_API RasterizerMemoryArena* try_get_arena();
        LFS_CORE_API void reset();
        void shutdown() { shutdown_global_arena_manager(); }

    private:
        friend LFS_CORE_API GlobalArenaManager& global_arena_manager();
        friend LFS_CORE_API void shutdown_global_arena_manager();

        GlobalArenaManager() = default;
        ~GlobalArenaManager() = default;
        std::unique_ptr<RasterizerMemoryArena> arena_;
        std::mutex init_mutex_;
        bool shutdown_ = false;
    };

} // namespace geosun::splat::core
