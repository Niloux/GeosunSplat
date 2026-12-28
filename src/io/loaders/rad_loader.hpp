/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/splat_data.hpp"
#include "io/formats/rad_format.hpp"
#include "io/loader_interface.hpp"

#include <cuda_runtime.h>
#include <glm/glm.hpp>

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <expected>
#include <filesystem>
#include <fstream>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace geosun::splat::io {

    // Cold-start .rad loader: memory-maps .rad.meta (zero RAM copy) and decodes ONLY
    // Chunk 0 (Page 0, <= 64K splats) into CUDA SplatData with an attached SplatLodTree
    // so 100M+ splat scenes open in < 2 s on 8 GB GPUs.
    class RadLoader final : public IDataLoader {
    public:
        RadLoader() = default;
        ~RadLoader() override = default;

        Result<LoadResult> load(
            const std::filesystem::path& path,
            const LoadOptions& options = {}) override;

        bool canLoad(const std::filesystem::path& path) const override;
        std::string name() const override { return "RAD"; }
        std::vector<std::string> supportedExtensions() const override { return {".rad"}; }
        int priority() const override { return 10; }
    };

    struct RadStreamerConfig {
        std::uint32_t max_resident_pages = 64u;   // 64 * 64K = 4.19M splats (< 460 MB pool+active VRAM)
        std::uint32_t max_uploads_per_frame = 6u; // bounded NVMe -> pinned DMA uploads per frame
        float target_pixel_error = 1.5f;          // 1-sigma screen-space refinement threshold (px)
        bool async_decode = false;                // true = background worker disk/Zstd/SoA decode (zero UI stall)
    };

    struct RadViewFrustum {
        glm::dvec3 cam_right{1.0, 0.0, 0.0};
        glm::dvec3 cam_up{0.0, 1.0, 0.0};
        float tan_half_fov_x = 1.0f;
        float tan_half_fov_y = 1.0f;
    };

    struct RadStreamerStats {
        std::uint32_t total_pages = 0;
        std::uint32_t resident_pages = 0;
        std::uint32_t active_cut_pages = 0;
        std::size_t active_splats = 0;
        std::uint64_t cache_hits = 0;
        std::uint64_t cache_misses = 0;
        std::uint64_t evictions = 0;
        std::size_t vram_pool_bytes = 0;
        std::size_t pinned_dma_bytes = 0;
    };

    // Fixed VRAM page pool + bounded pinned DMA ring + LRU eviction streaming engine
    // for real-time 8 GB GPU viewing of 50M-200M splat .rad hierarchies.
    class RadLodStreamer {
    public:
        explicit RadLodStreamer(RadStreamerConfig config = {});
        ~RadLodStreamer();

        RadLodStreamer(const RadLodStreamer&) = delete;
        RadLodStreamer& operator=(const RadLodStreamer&) = delete;

        // Opens / binds a .rad file directory and allocates the fixed VRAM page pool + pinned DMA slot.
        [[nodiscard]] std::expected<void, std::string> bind(const std::filesystem::path& rad_path);
        void set_config(RadStreamerConfig config);
        // Replaces any zero-copy `active_*_` slice views held by `target_splat` with a compact standalone
        // Chunk 0 clone (<= 3.5 MiB) so `reset()` releases 100% of both `pool_*_` and `active_*_` VRAM.
        void detach_from_splat(core::SplatData& target_splat) noexcept;
        void reset();

        [[nodiscard]] bool is_bound_to_path(const std::filesystem::path& rad_path) const noexcept {
            return bound_ && dir_.rad_path == rad_path;
        }
        [[nodiscard]] bool is_bound_to(const std::filesystem::path& rad_path) const noexcept;
        [[nodiscard]] bool has_pending_uploads() const noexcept { return has_pending_uploads_; }
        [[nodiscard]] const RadStreamerStats& stats() const noexcept { return stats_; }

        // Performs view-dependent top-down LoD traversal + LRU page streaming + active-cut compaction
        // directly into `target_splat` (zero steady-state VRAM reallocations).
        [[nodiscard]] std::expected<bool, std::string> update_for_view(
            core::SplatData& target_splat,
            const glm::dvec3& cam_pos,
            const glm::dvec3& cam_fwd,
            float focal_px,
            float cos_half_fov,
            cudaStream_t stream = nullptr,
            const RadViewFrustum* frustum = nullptr);

    private:
        struct PoolSlot {
            std::uint32_t page_id = 0xFFFFFFFFu;
            std::uint32_t splat_count = 0;
            std::list<std::uint32_t>::iterator lru_it;
        };

        enum class StagingState : std::uint8_t {
            Free = 0,
            Decoding = 1,
            Ready = 2,
            InFlightDma = 3,
        };

        struct StagingSlot {
            float* host_base = nullptr;
            cudaEvent_t dma_done_event = nullptr;
            StagingState state = StagingState::Free;
            std::uint64_t generation = 0;
            std::uint32_t page_id = 0xFFFFFFFFu;
            std::uint32_t splat_count = 0;
            std::string error;
        };

        [[nodiscard]] RadSoaPageView staging_view(const StagingSlot& slot) const noexcept;
        [[nodiscard]] std::expected<void, std::string> ensure_pool_allocated(std::uint32_t page_splats);
        void start_workers();
        void stop_workers() noexcept;
        void worker_loop();
        void sync_pool_stream(cudaStream_t stream);
        [[nodiscard]] std::expected<bool, std::string> reap_completed_dmas();
        [[nodiscard]] std::expected<std::uint32_t, std::string> acquire_sync_staging_slot();
        [[nodiscard]] std::expected<void, std::string> launch_staging_dma_to_slot(
            std::uint32_t staging_idx,
            std::uint32_t vram_slot,
            std::uint32_t splat_count,
            cudaStream_t stream);
        [[nodiscard]] std::expected<std::uint32_t, std::string> upload_page_sync_to_slot(
            std::uint32_t page_id,
            std::uint32_t slot,
            cudaStream_t stream);
        [[nodiscard]] std::expected<void, std::string> compact_cut_to_splat(
            core::SplatData& target_splat,
            const std::vector<std::uint32_t>& cut_pages,
            cudaStream_t stream);

        RadStreamerConfig cfg_{};
        RadFileDirectory dir_{};
        std::ifstream rad_stream_;
        RadPageDecodeWorkspace sync_ws_{};
        std::uint64_t bound_file_size_ = 0;
        std::filesystem::file_time_type bound_write_time_{};
        bool has_bound_file_meta_ = false;
        bool has_pending_uploads_ = false;
        bool bound_ = false;
        std::uint32_t pool_page_splats_ = 0;
        std::uint32_t pool_slots_ = 0;
        std::uint32_t sync_dma_cursor_ = 0;

        // Fixed VRAM page pool tensors: [pool_slots_ * pool_page_splats_, D]
        core::Tensor pool_means_;
        core::Tensor pool_sh0_;
        core::Tensor pool_scales_;
        core::Tensor pool_rots_;
        core::Tensor pool_opacs_;

        // Compacted active render buffers swapped/copied into target_splat (fixed capacity <= pool).
        core::Tensor active_means_;
        core::Tensor active_sh0_;
        core::Tensor active_scales_;
        core::Tensor active_rots_;
        core::Tensor active_opacs_;

        // Fixed multi-slot pinned host SoA staging ring (<= 64 MiB total) with per-slot CUDA events.
        void* pinned_dma_buf_ = nullptr;
        std::size_t pinned_dma_bytes_ = 0;
        std::vector<StagingSlot> staging_slots_;

        // Background decode worker pool (active when cfg_.async_decode == true).
        mutable std::mutex async_mutex_;
        std::condition_variable worker_cv_;
        std::vector<std::thread> workers_;
        std::shared_ptr<const RadFileDirectory> worker_dir_;
        std::uint64_t generation_ = 0;
        bool worker_stop_ = false;
        std::uint32_t open_worker_streams_ = 0;
        std::deque<std::uint32_t> pending_requests_;
        std::unordered_set<std::uint32_t> in_flight_pages_;
        std::unordered_set<std::uint32_t> failed_pages_;

        std::vector<PoolSlot> slots_;
        std::unordered_map<std::uint32_t, std::uint32_t> page_to_slot_;
        std::list<std::uint32_t> lru_slots_; // front = MRU, back = LRU
        std::vector<std::uint32_t> last_cut_pages_;
        RadStreamerStats stats_{};
    };

} // namespace geosun::splat::io
