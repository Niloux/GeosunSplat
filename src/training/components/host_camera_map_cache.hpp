/* SPDX-FileCopyrightText: 2026 Geosun
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/tensor.hpp"
#include "training/kernels/mask_preprocess.hpp"

#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
#include <unordered_map>
#include <vector>

namespace geosun::splat::training {

    struct EdgeMapCacheKey {
        int camera_uid = -1;
        size_t height = 0;
        size_t width = 0;
        uint64_t preprocessing_generation = 0;
        bool has_mask = false;
        kernels::MaskPhotoMode mask_mode = kernels::MaskPhotoMode::BinaryGt0;
        float mask_threshold = 0.0f;
        bool invert_masks = false;

        bool operator==(const EdgeMapCacheKey& other) const noexcept = default;
    };

    struct ThinStructureCacheKey {
        int camera_uid = -1;
        size_t height = 0;
        size_t width = 0;
        uint64_t preprocessing_generation = 0;
        bool has_mask = false;
        bool composite_target_alpha = false;
        kernels::MaskPhotoMode mask_mode = kernels::MaskPhotoMode::BinaryGt0;
        float mask_threshold = 0.0f;
        bool invert_masks = false;

        bool operator==(const ThinStructureCacheKey& other) const noexcept = default;
    };

    struct EdgeMapCacheKeyHash {
        size_t operator()(const EdgeMapCacheKey& key) const noexcept;
    };

    struct ThinStructureCacheKeyHash {
        size_t operator()(const ThinStructureCacheKey& key) const noexcept;
    };

    [[nodiscard]] constexpr bool can_cache_thin_structure_across_steps(
        const bool composite_target_alpha,
        const bool random_bg,
        const bool use_skybox) noexcept {
        return !(composite_target_alpha && (random_bg || use_skybox));
    }

    // Pin-on-Fill cross-step host cache for per-camera FP16 edge_weight_map and
    // static-background UInt8 thin_structure_map.
    // Entries reside in pageable std::vector<uint8_t>; a single bounded pinned
    // staging buffer transfers data asynchronously via CUDA events so pageable
    // memory never stalls GPU streams and pinned RAM stays capped at <= 8 MiB.
    class HostCameraMapCache {
    public:
        static constexpr size_t kMaxBudgetBytes = size_t{4096} * 1024u * 1024u;
        static constexpr size_t kBudgetPercent = 12u;
        static constexpr size_t kLowRamPercent = 10u;
        static constexpr size_t kMaxStagingBytesPerKind = size_t{4} * 1024u * 1024u;

        HostCameraMapCache();
        explicit HostCameraMapCache(size_t budget_bytes);
        ~HostCameraMapCache();

        HostCameraMapCache(const HostCameraMapCache&) = delete;
        HostCameraMapCache& operator=(const HostCameraMapCache&) = delete;
        HostCameraMapCache(HostCameraMapCache&&) = delete;
        HostCameraMapCache& operator=(HostCameraMapCache&&) = delete;

        struct PendingUpload {
            cudaEvent_t event = nullptr;
            uint64_t generation = 0;

            explicit operator bool() const noexcept { return event != nullptr; }
        };

        [[nodiscard]] static size_t default_budget_bytes() noexcept;

        [[nodiscard]] bool has_edge(const EdgeMapCacheKey& key, size_t bytes) const noexcept;
        [[nodiscard]] bool try_copy_edge_to_device(
            const EdgeMapCacheKey& key,
            void* dst_device,
            size_t bytes,
            cudaStream_t stream);
        [[nodiscard]] bool try_copy_edge_to_device_async(
            const EdgeMapCacheKey& key,
            void* dst_device,
            size_t bytes,
            cudaEvent_t dst_free_event,
            PendingUpload* out_upload_done);
        [[nodiscard]] bool try_insert_edge_from_device(
            const EdgeMapCacheKey& key,
            const void* src_device,
            size_t bytes,
            cudaStream_t stream);

        [[nodiscard]] bool has_thin(const ThinStructureCacheKey& key, size_t bytes) const noexcept;
        [[nodiscard]] bool try_copy_thin_to_device(
            const ThinStructureCacheKey& key,
            void* dst_device,
            size_t bytes,
            cudaStream_t stream);
        [[nodiscard]] bool try_copy_thin_to_device_async(
            const ThinStructureCacheKey& key,
            void* dst_device,
            size_t bytes,
            cudaEvent_t dst_free_event,
            PendingUpload* out_upload_done);
        [[nodiscard]] bool try_insert_thin_from_device(
            const ThinStructureCacheKey& key,
            const void* src_device,
            size_t bytes,
            cudaStream_t stream);

        // Orders `stream` after `pending` and clears `pending`. Safe if `release_all()`
        // invalidated the event in the meantime (release_all already synced upload_stream_).
        [[nodiscard]] cudaError_t wait_pending_upload(PendingUpload& pending, cudaStream_t stream) const noexcept;
        // Host-synchronizes `pending` and clears it. Safe across `release_all()`.
        void sync_pending_upload(PendingUpload& pending) const noexcept;

        void clear_edge_maps() noexcept;
        void clear_thin_structure_maps() noexcept;
        void release_all() noexcept;

        [[nodiscard]] size_t used_bytes() const noexcept { return used_bytes_; }
        [[nodiscard]] size_t budget_bytes() const noexcept { return budget_bytes_; }
        [[nodiscard]] uint64_t release_generation() const noexcept { return release_generation_; }

    private:
        // Double-buffered per-kind staging slots so consecutive steps never stall
        // waiting for the prior step's H2D copy to drain.
        struct StagingSlot {
            void* ptr = nullptr;
            size_t capacity = 0;
            cudaEvent_t event = nullptr;
            bool in_flight = false;
        };
        struct StagingRing {
            StagingSlot slots[2]{};
            uint32_t next_idx = 0;
        };

        [[nodiscard]] static bool is_low_host_memory() noexcept;
        [[nodiscard]] bool is_low_host_memory_throttled() noexcept;
        [[nodiscard]] bool ensure_upload_stream() noexcept;
        [[nodiscard]] bool ensure_staging(StagingSlot& slot, size_t bytes) noexcept;
        [[nodiscard]] bool sync_staging(StagingSlot& slot) noexcept;
        void release_staging(StagingSlot& slot) noexcept;
        void release_ring(StagingRing& ring) noexcept;

        [[nodiscard]] bool copy_to_device(
            StagingRing& ring,
            const std::vector<uint8_t>& host,
            void* dst_device,
            size_t bytes,
            cudaStream_t stream,
            cudaEvent_t* out_done_event = nullptr) noexcept;
        [[nodiscard]] bool copy_from_device(
            StagingRing& ring,
            const void* src_device,
            size_t bytes,
            cudaStream_t stream,
            std::vector<uint8_t>& out) noexcept;

        size_t budget_bytes_ = 0;
        size_t used_bytes_ = 0;
        uint64_t release_generation_ = 0;
        size_t edge_bytes_ = 0;
        uint32_t low_mem_check_counter_ = 0;
        cudaStream_t upload_stream_ = nullptr;

        StagingRing edge_staging_{};
        StagingRing thin_staging_{};

        std::unordered_map<EdgeMapCacheKey, std::vector<uint8_t>, EdgeMapCacheKeyHash> edge_entries_;
        std::unordered_map<ThinStructureCacheKey, std::vector<uint8_t>, ThinStructureCacheKeyHash> thin_entries_;
    };

    // Ensures `backing` has at least `shape.elements()` elements of `dtype` and binds `view`
    // to a contiguous 2D `[H, W]` view over the backing prefix. When `backing` is allocated,
    // grown (via cudaMallocAsync on `stream`), or migrated to `stream`, records `ready_event`
    // on `stream` AFTER the transition so an async upload stream waiting on `ready_event`
    // cannot overwrite recycled memory still in flight on `stream`.
    void ensure_reusable_map_slot(
        core::Tensor& backing,
        core::Tensor& view,
        const core::TensorShape& shape,
        core::DataType dtype,
        cudaStream_t stream,
        cudaEvent_t ready_event = nullptr);

} // namespace geosun::splat::training
