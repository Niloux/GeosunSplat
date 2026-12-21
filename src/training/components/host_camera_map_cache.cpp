/* SPDX-FileCopyrightText: 2026 Geosun
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "host_camera_map_cache.hpp"

#include "core/cuda_error.hpp"
#include "core/cuda_error_typed.hpp"
#include "core/tensor/internal/cuda_stream_context.hpp"
#include "io/cache_image_loader.hpp"

#include <algorithm>
#include <bit>
#include <cstring>
#include <new>

namespace geosun::splat::training {
    namespace {

        void hash_combine(size_t& seed, const size_t value) noexcept {
            seed ^= value + 0x9e3779b97f4a7c15ULL + (seed << 6u) + (seed >> 2u);
        }

        uint32_t normalized_float_bits(const float value) noexcept {
            return std::bit_cast<uint32_t>(value == 0.0f ? 0.0f : value);
        }

        size_t percent_of(const size_t total, const size_t percent) noexcept {
            return (total / 100u) * percent + ((total % 100u) * percent) / 100u;
        }

        // Consume non-sticky CUDA failures (e.g. cudaErrorMemoryAllocation) left in
        // thread-local error state so fallback kernels do not trip LFS_CUDA_LAUNCH_CHECK.
        void clear_soft_cuda_error(const cudaError_t status) noexcept {
            if (status == cudaSuccess || status == cudaErrorDeviceUninitialized) {
                return;
            }
            const auto code = core::cuda_status_to_error_code(status);
            if (code == ErrorCode::DeviceLost || code == ErrorCode::Unavailable) {
                return;
            }
            if (cudaPeekAtLastError() == status) {
                static_cast<void>(cudaGetLastError());
            }
        }

    } // namespace

    size_t EdgeMapCacheKeyHash::operator()(const EdgeMapCacheKey& key) const noexcept {
        size_t seed = 0;
        hash_combine(seed, static_cast<size_t>(key.camera_uid));
        hash_combine(seed, key.height);
        hash_combine(seed, key.width);
        hash_combine(seed, static_cast<size_t>(key.preprocessing_generation));
        hash_combine(seed, key.has_mask ? 1u : 0u);
        hash_combine(seed, static_cast<size_t>(key.mask_mode));
        hash_combine(seed, static_cast<size_t>(normalized_float_bits(key.mask_threshold)));
        hash_combine(seed, key.invert_masks ? 1u : 0u);
        return seed;
    }

    size_t ThinStructureCacheKeyHash::operator()(const ThinStructureCacheKey& key) const noexcept {
        size_t seed = 0;
        hash_combine(seed, static_cast<size_t>(key.camera_uid));
        hash_combine(seed, key.height);
        hash_combine(seed, key.width);
        hash_combine(seed, static_cast<size_t>(key.preprocessing_generation));
        hash_combine(seed, key.has_mask ? 1u : 0u);
        hash_combine(seed, key.composite_target_alpha ? 1u : 0u);
        hash_combine(seed, static_cast<size_t>(key.mask_mode));
        hash_combine(seed, static_cast<size_t>(normalized_float_bits(key.mask_threshold)));
        hash_combine(seed, key.invert_masks ? 1u : 0u);
        return seed;
    }

    HostCameraMapCache::HostCameraMapCache()
        : HostCameraMapCache(default_budget_bytes()) {}

    HostCameraMapCache::HostCameraMapCache(const size_t budget_bytes)
        : budget_bytes_(budget_bytes) {}

    HostCameraMapCache::~HostCameraMapCache() {
        release_all();
    }

    size_t HostCameraMapCache::default_budget_bytes() noexcept {
        const size_t total_phys = io::get_total_physical_memory();
        if (total_phys == 0) {
            return 0;
        }
        return std::min(kMaxBudgetBytes, percent_of(total_phys, kBudgetPercent));
    }

    bool HostCameraMapCache::is_low_host_memory() noexcept {
        const size_t total_phys = io::get_total_physical_memory();
        if (total_phys == 0) {
            return false;
        }
        const size_t avail_phys = io::get_available_physical_memory();
        return avail_phys < percent_of(total_phys, kLowRamPercent);
    }

    bool HostCameraMapCache::is_low_host_memory_throttled() noexcept {
        if ((low_mem_check_counter_++ & 31u) != 0u) {
            return false;
        }
        return is_low_host_memory();
    }

    bool HostCameraMapCache::ensure_upload_stream() noexcept {
        if (upload_stream_ != nullptr) {
            return true;
        }
        int least_prio = 0, greatest_prio = 0;
        const cudaError_t err =
            (cudaDeviceGetStreamPriorityRange(&least_prio, &greatest_prio) == cudaSuccess)
                ? cudaStreamCreateWithPriority(&upload_stream_, cudaStreamNonBlocking, greatest_prio)
                : cudaStreamCreateWithFlags(&upload_stream_, cudaStreamNonBlocking);
        if (err != cudaSuccess) {
            clear_soft_cuda_error(err);
            upload_stream_ = nullptr;
            return false;
        }
        return true;
    }

    bool HostCameraMapCache::sync_staging(StagingSlot& slot) noexcept {
        if (!slot.in_flight) {
            return true;
        }
        if (slot.event == nullptr) {
            slot.in_flight = false;
            return false;
        }
        const cudaError_t q = cudaEventQuery(slot.event);
        if (q == cudaSuccess) {
            slot.in_flight = false;
            return true;
        }
        if (q != cudaErrorNotReady) {
            clear_soft_cuda_error(q);
            slot.in_flight = false;
            return false;
        }
        if (const cudaError_t err = cudaEventSynchronize(slot.event); err != cudaSuccess) {
            clear_soft_cuda_error(err);
            slot.in_flight = false;
            return false;
        }
        slot.in_flight = false;
        return true;
    }

    bool HostCameraMapCache::ensure_staging(StagingSlot& slot, const size_t bytes) noexcept {
        if (bytes == 0) {
            return false;
        }
        const size_t min_needed = std::min(bytes, kMaxStagingBytesPerKind);
        if (slot.ptr != nullptr && slot.event != nullptr && slot.capacity >= min_needed) {
            return true;
        }
        if (!sync_staging(slot)) {
            return false;
        }
        if (slot.event == nullptr) {
            if (const cudaError_t err = cudaEventCreateWithFlags(&slot.event, cudaEventDisableTiming);
                err != cudaSuccess) {
                clear_soft_cuda_error(err);
                slot.event = nullptr;
                return false;
            }
        }
        const size_t alloc_bytes =
            budget_bytes_ >= kMaxStagingBytesPerKind ? kMaxStagingBytesPerKind : min_needed;
        if (slot.ptr != nullptr) {
            static_cast<void>(cudaFreeHost(slot.ptr));
            slot.ptr = nullptr;
            slot.capacity = 0;
        }
        void* new_ptr = nullptr;
        if (const cudaError_t err = cudaHostAlloc(&new_ptr, alloc_bytes, cudaHostAllocDefault);
            err != cudaSuccess || new_ptr == nullptr) {
            clear_soft_cuda_error(err);
            return false;
        }
        slot.ptr = new_ptr;
        slot.capacity = alloc_bytes;
        return true;
    }

    void HostCameraMapCache::release_staging(StagingSlot& slot) noexcept {
        if (slot.in_flight && slot.event != nullptr) {
            static_cast<void>(cudaEventSynchronize(slot.event));
            slot.in_flight = false;
        }
        if (slot.event != nullptr) {
            static_cast<void>(cudaEventDestroy(slot.event));
            slot.event = nullptr;
        }
        if (slot.ptr != nullptr) {
            static_cast<void>(cudaFreeHost(slot.ptr));
            slot.ptr = nullptr;
        }
        slot.capacity = 0;
    }

    void HostCameraMapCache::release_ring(StagingRing& ring) noexcept {
        release_staging(ring.slots[0]);
        release_staging(ring.slots[1]);
        ring.next_idx = 0;
    }

    bool HostCameraMapCache::copy_to_device(
        StagingRing& ring,
        const std::vector<uint8_t>& host,
        void* const dst_device,
        const size_t bytes,
        const cudaStream_t stream,
        cudaEvent_t* const out_done_event) noexcept {
        if (dst_device == nullptr || bytes == 0 || host.size() != bytes) {
            return false;
        }
        auto* const dst = static_cast<uint8_t*>(dst_device);
        size_t offset = 0;
        cudaEvent_t last_event = nullptr;
        while (offset < bytes) {
            StagingSlot& slot = ring.slots[ring.next_idx];
            ring.next_idx ^= 1u;
            if (!ensure_staging(slot, bytes - offset)) {
                return false;
            }
            if (!sync_staging(slot)) {
                return false;
            }
            const size_t chunk = std::min(bytes - offset, slot.capacity);
            std::memcpy(slot.ptr, host.data() + offset, chunk);
            if (const cudaError_t err =
                    cudaMemcpyAsync(dst + offset, slot.ptr, chunk, cudaMemcpyHostToDevice, stream);
                err != cudaSuccess) {
                clear_soft_cuda_error(err);
                if (const cudaError_t sync_err = cudaStreamSynchronize(stream); sync_err != cudaSuccess) {
                    clear_soft_cuda_error(sync_err);
                }
                return false;
            }
            if (const cudaError_t err = cudaEventRecord(slot.event, stream); err != cudaSuccess) {
                clear_soft_cuda_error(err);
                if (const cudaError_t sync_err = cudaStreamSynchronize(stream); sync_err != cudaSuccess) {
                    clear_soft_cuda_error(sync_err);
                }
                return false;
            }
            slot.in_flight = true;
            last_event = slot.event;
            offset += chunk;
        }
        if (out_done_event != nullptr) {
            *out_done_event = last_event;
        }
        return true;
    }

    bool HostCameraMapCache::copy_from_device(
        StagingRing& ring,
        const void* const src_device,
        const size_t bytes,
        const cudaStream_t stream,
        std::vector<uint8_t>& out) noexcept {
        if (src_device == nullptr || bytes == 0) {
            return false;
        }
        StagingSlot& slot = ring.slots[ring.next_idx];
        ring.next_idx ^= 1u;
        if (!ensure_staging(slot, bytes)) {
            return false;
        }
        try {
            out.resize(bytes);
        } catch (const std::bad_alloc&) {
            release_all();
            return false;
        }
        const auto* const src = static_cast<const uint8_t*>(src_device);
        size_t offset = 0;
        while (offset < bytes) {
            if (!sync_staging(slot)) {
                return false;
            }
            const size_t chunk = std::min(bytes - offset, slot.capacity);
            if (const cudaError_t err =
                    cudaMemcpyAsync(slot.ptr, src + offset, chunk, cudaMemcpyDeviceToHost, stream);
                err != cudaSuccess) {
                clear_soft_cuda_error(err);
                return false;
            }
            if (const cudaError_t rec_err = cudaEventRecord(slot.event, stream); rec_err != cudaSuccess) {
                clear_soft_cuda_error(rec_err);
                if (const cudaError_t sync_err = cudaStreamSynchronize(stream); sync_err != cudaSuccess) {
                    clear_soft_cuda_error(sync_err);
                    return false;
                }
            } else if (const cudaError_t sync_err = cudaEventSynchronize(slot.event); sync_err != cudaSuccess) {
                clear_soft_cuda_error(sync_err);
                return false;
            }
            slot.in_flight = false;
            std::memcpy(out.data() + offset, slot.ptr, chunk);
            offset += chunk;
        }
        return true;
    }

    bool HostCameraMapCache::has_edge(
        const EdgeMapCacheKey& key,
        const size_t bytes) const noexcept {
        if (bytes == 0) {
            return false;
        }
        const auto it = edge_entries_.find(key);
        return it != edge_entries_.end() && it->second.size() == bytes;
    }

    bool HostCameraMapCache::try_copy_edge_to_device(
        const EdgeMapCacheKey& key,
        void* const dst_device,
        const size_t bytes,
        const cudaStream_t stream) {
        if (is_low_host_memory_throttled()) {
            release_all();
            return false;
        }
        const auto it = edge_entries_.find(key);
        if (it == edge_entries_.end() || it->second.size() != bytes) {
            return false;
        }
        return copy_to_device(edge_staging_, it->second, dst_device, bytes, stream);
    }

    bool HostCameraMapCache::try_copy_edge_to_device_async(
        const EdgeMapCacheKey& key,
        void* const dst_device,
        const size_t bytes,
        const cudaEvent_t dst_free_event,
        PendingUpload* const out_upload_done) {
        if (out_upload_done != nullptr) {
            *out_upload_done = {};
        }
        if (is_low_host_memory_throttled()) {
            release_all();
            return false;
        }
        const auto it = edge_entries_.find(key);
        if (it == edge_entries_.end() || it->second.size() != bytes) {
            return false;
        }
        if (!ensure_upload_stream()) {
            return false;
        }
        if (dst_free_event != nullptr) {
            if (const cudaError_t err = cudaStreamWaitEvent(upload_stream_, dst_free_event, 0);
                err != cudaSuccess) {
                clear_soft_cuda_error(err);
                return false;
            }
        }
        cudaEvent_t done_ev = nullptr;
        if (!copy_to_device(edge_staging_, it->second, dst_device, bytes, upload_stream_, &done_ev)) {
            return false;
        }
        if (out_upload_done != nullptr) {
            *out_upload_done = PendingUpload{done_ev, release_generation_};
        }
        return true;
    }

    bool HostCameraMapCache::try_insert_edge_from_device(
        const EdgeMapCacheKey& key,
        const void* const src_device,
        const size_t bytes,
        const cudaStream_t stream) {
        if (is_low_host_memory()) {
            release_all();
            return false;
        }
        if (bytes == 0 || src_device == nullptr) {
            return false;
        }
        if (const auto it = edge_entries_.find(key); it != edge_entries_.end()) {
            return it->second.size() == bytes;
        }
        // Strict Pin-on-Fill: edge entries never evict existing entries.
        if (bytes > budget_bytes_ || used_bytes_ > budget_bytes_ - bytes) {
            return false;
        }
        std::vector<uint8_t> data;
        if (!copy_from_device(edge_staging_, src_device, bytes, stream, data)) {
            return false;
        }
        try {
            edge_entries_.emplace(key, std::move(data));
        } catch (const std::bad_alloc&) {
            release_all();
            return false;
        }
        edge_bytes_ += bytes;
        used_bytes_ += bytes;
        return true;
    }

    bool HostCameraMapCache::has_thin(
        const ThinStructureCacheKey& key,
        const size_t bytes) const noexcept {
        if (bytes == 0) {
            return false;
        }
        const auto it = thin_entries_.find(key);
        return it != thin_entries_.end() && it->second.size() == bytes;
    }

    bool HostCameraMapCache::try_copy_thin_to_device(
        const ThinStructureCacheKey& key,
        void* const dst_device,
        const size_t bytes,
        const cudaStream_t stream) {
        if (is_low_host_memory_throttled()) {
            release_all();
            return false;
        }
        const auto it = thin_entries_.find(key);
        if (it == thin_entries_.end() || it->second.size() != bytes) {
            return false;
        }
        return copy_to_device(thin_staging_, it->second, dst_device, bytes, stream);
    }

    bool HostCameraMapCache::try_copy_thin_to_device_async(
        const ThinStructureCacheKey& key,
        void* const dst_device,
        const size_t bytes,
        const cudaEvent_t dst_free_event,
        PendingUpload* const out_upload_done) {
        if (out_upload_done != nullptr) {
            *out_upload_done = {};
        }
        if (is_low_host_memory_throttled()) {
            release_all();
            return false;
        }
        const auto it = thin_entries_.find(key);
        if (it == thin_entries_.end() || it->second.size() != bytes) {
            return false;
        }
        if (!ensure_upload_stream()) {
            return false;
        }
        if (dst_free_event != nullptr) {
            if (const cudaError_t err = cudaStreamWaitEvent(upload_stream_, dst_free_event, 0);
                err != cudaSuccess) {
                clear_soft_cuda_error(err);
                return false;
            }
        }
        cudaEvent_t done_ev = nullptr;
        if (!copy_to_device(thin_staging_, it->second, dst_device, bytes, upload_stream_, &done_ev)) {
            return false;
        }
        if (out_upload_done != nullptr) {
            *out_upload_done = PendingUpload{done_ev, release_generation_};
        }
        return true;
    }

    cudaError_t HostCameraMapCache::wait_pending_upload(
        PendingUpload& pending,
        const cudaStream_t stream) const noexcept {
        if (pending.event == nullptr) {
            return cudaSuccess;
        }
        const cudaEvent_t ev = pending.event;
        const uint64_t gen = pending.generation;
        pending = {};
        if (gen != release_generation_) {
            // release_all() already synchronized upload_stream_ and destroyed staging events.
            return cudaSuccess;
        }
        return cudaStreamWaitEvent(stream, ev, 0);
    }

    void HostCameraMapCache::sync_pending_upload(PendingUpload& pending) const noexcept {
        if (pending.event == nullptr) {
            return;
        }
        const cudaEvent_t ev = pending.event;
        const uint64_t gen = pending.generation;
        pending = {};
        if (gen != release_generation_) {
            return;
        }
        if (const cudaError_t err = cudaEventSynchronize(ev); err != cudaSuccess) {
            clear_soft_cuda_error(err);
        }
    }

    bool HostCameraMapCache::try_insert_thin_from_device(
        const ThinStructureCacheKey& key,
        const void* const src_device,
        const size_t bytes,
        const cudaStream_t stream) {
        if (is_low_host_memory()) {
            release_all();
            return false;
        }
        if (bytes == 0 || src_device == nullptr) {
            return false;
        }
        if (const auto it = thin_entries_.find(key); it != thin_entries_.end()) {
            return it->second.size() == bytes;
        }
        if (bytes > budget_bytes_) {
            return false;
        }
        // Priority for thin_structure_map: may evict edge entries, never thin entries.
        const size_t thin_bytes = used_bytes_ - edge_bytes_;
        if (thin_bytes > budget_bytes_ - bytes) {
            return false;
        }
        std::vector<uint8_t> data;
        if (!copy_from_device(thin_staging_, src_device, bytes, stream, data)) {
            return false;
        }
        while (used_bytes_ > budget_bytes_ - bytes && !edge_entries_.empty()) {
            const auto victim = edge_entries_.begin();
            const size_t victim_bytes = victim->second.size();
            edge_entries_.erase(victim);
            edge_bytes_ -= victim_bytes;
            used_bytes_ -= victim_bytes;
        }
        try {
            thin_entries_.emplace(key, std::move(data));
        } catch (const std::bad_alloc&) {
            release_all();
            return false;
        }
        used_bytes_ += bytes;
        return true;
    }

    void HostCameraMapCache::clear_edge_maps() noexcept {
        edge_entries_.clear();
        used_bytes_ -= edge_bytes_;
        edge_bytes_ = 0;
    }

    void HostCameraMapCache::clear_thin_structure_maps() noexcept {
        thin_entries_.clear();
        used_bytes_ = edge_bytes_;
    }

    void HostCameraMapCache::release_all() noexcept {
        ++release_generation_;
        edge_entries_.clear();
        thin_entries_.clear();
        used_bytes_ = 0;
        edge_bytes_ = 0;
        release_ring(edge_staging_);
        release_ring(thin_staging_);
        if (upload_stream_ != nullptr) {
            static_cast<void>(cudaStreamSynchronize(upload_stream_));
            static_cast<void>(cudaStreamDestroy(upload_stream_));
            upload_stream_ = nullptr;
        }
    }

    void ensure_reusable_map_slot(
        core::Tensor& backing,
        core::Tensor& view,
        const core::TensorShape& shape,
        const core::DataType dtype,
        const cudaStream_t stream,
        const cudaEvent_t ready_event) {
        using namespace geosun::splat::core;
        const size_t needed = shape.elements();
        bool allocated = false;
        if (!backing.is_valid() || backing.dtype() != dtype || backing.numel() < needed) {
            // Release old view and backing before allocating so growth does not peak at 2x VRAM
            // or leave `view` pointing to stale storage if empty_exact throws on OOM.
            view = {};
            backing = {};
            const CUDAStreamGuard stream_guard(stream);
            backing = Tensor::empty_exact({needed}, dtype);
            allocated = true;
        }
        const bool stream_changed = backing.stream() != stream;
        if (stream_changed) {
            backing.set_stream(stream);
        }
        if ((allocated || stream_changed) && ready_event != nullptr) {
            LFS_CUDA_CHECK(cudaEventRecord(ready_event, stream));
        }
        if (backing.numel() == needed) {
            view = backing.reshape(shape);
        } else {
            view = backing.slice(0, 0, needed).reshape(shape);
        }
    }

} // namespace geosun::splat::training
