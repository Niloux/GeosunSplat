/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "gui/mesh_viewer/mesh_render_types.hpp"
#include "mesh/reader/osgb_reader.hpp"

#include <glm/glm.hpp>

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace geosun::splat::gui {

    using GpuTileHandle = std::uint64_t;

    class IGpuTileUploader {
    public:
        virtual ~IGpuTileUploader() = default;
        virtual std::expected<GpuTileHandle, std::string> upload_tile(
            mesh::OsgbParsedTile&& tile,
            std::size_t& out_gpu_bytes) = 0;
        virtual void release_tile(GpuTileHandle handle) = 0;
    };

    struct OsgbDrawItem {
        GpuTileHandle gpu_handle = 0;
        int lod_depth = 0;
    };

    struct OsgbStreamStats {
        std::size_t known_nodes = 0;
        std::size_t resident_nodes = 0;
        std::size_t drawn_nodes = 0;
        std::size_t queued_jobs = 0;
        std::size_t failed_nodes = 0;
        std::size_t gpu_bytes = 0;
        std::size_t vram_budget_bytes = 0;
        bool bounds_ready = false;
        glm::dvec3 world_aabb_min{0.0};
        glm::dvec3 world_aabb_max{0.0};
    };

    class OsgbLodStreamer {
    public:
        explicit OsgbLodStreamer(std::size_t worker_count = 0);
        ~OsgbLodStreamer();

        OsgbLodStreamer(const OsgbLodStreamer&) = delete;
        OsgbLodStreamer& operator=(const OsgbLodStreamer&) = delete;

        void open(mesh::OsgbRootManifest manifest, std::size_t vram_budget_bytes);
        void unload(IGpuTileUploader& uploader);
        void shutdown(IGpuTileUploader& uploader);
        void set_vram_budget(std::size_t bytes) noexcept;

        // Returns true if any tile uploaded/evicted/state-changed or streaming jobs remain active.
        bool update_and_collect(
            const MeshCameraParams& cam,
            const MeshRenderSettings& settings,
            IGpuTileUploader& uploader,
            std::vector<OsgbDrawItem>& out_draws,
            std::size_t max_uploads_per_frame = 4u,
            double max_upload_ms = 4.0);

        [[nodiscard]] OsgbStreamStats stats() const noexcept;
        [[nodiscard]] std::string last_error() const;

    private:
        using NodeId = std::size_t;

        enum class NodeState : std::uint8_t {
            Unloaded = 0,
            QueuedOrLoading = 1,
            PendingUpload = 2,
            ResidentEmpty = 3,
            ResidentGpu = 4,
            Failed = 5,
        };

        struct ChildEdge {
            NodeId node_id = 0;
            float range_min = 0.0f;
            float range_max = 0.0f;
        };

        struct PagedLodGroup {
            glm::dvec3 world_center{0.0};
            double world_radius = 0.0;
            bool has_sphere = false;
            mesh::OsgbRangeMode range_mode = mesh::OsgbRangeMode::PixelSizeOnScreen;
            bool has_inline_range = false;
            float inline_range_min = 0.0f;
            float inline_range_max = 0.0f;
            std::vector<ChildEdge> children;
        };

        struct Node {
            std::filesystem::path file_path;
            NodeState state = NodeState::Unloaded;
            GpuTileHandle gpu_handle = 0;
            std::size_t gpu_bytes = 0;
            std::uint64_t last_used_frame = 0;
            std::uint64_t last_wanted_frame = 0;
            int lod_depth = 0;

            bool is_root = false;
            bool has_root_range = false;
            bool has_root_sphere = false;
            glm::dvec3 root_range_center{0.0};
            double root_range_radius = 0.0;
            mesh::OsgbRangeMode root_range_mode = mesh::OsgbRangeMode::PixelSizeOnScreen;
            float root_range_min = 0.0f;
            float root_range_max = 0.0f;

            // Conservative culling sphere (exact enclosing union; never mutates root range sphere).
            bool has_sphere = false;
            glm::dvec3 world_center{0.0};
            double world_radius = 0.0;

            bool has_bounds = false;
            glm::dvec3 world_aabb_min{0.0};
            glm::dvec3 world_aabb_max{0.0};

            std::vector<PagedLodGroup> paged_lods;
        };

        struct WorkJob {
            NodeId node_id = 0;
            std::uint64_t generation = 0;
            std::filesystem::path path;
            int lod_depth = 0;
            double priority = 0.0;
        };

        struct CompletedJob {
            NodeId node_id = 0;
            std::uint64_t generation = 0;
            std::expected<mesh::OsgbParsedTile, std::string> result;
        };

        struct ReadyUpload {
            NodeId node_id = 0;
            int lod_depth = 0;
            std::uint64_t last_wanted_frame = 0;
            mesh::OsgbParsedTile tile;
        };

        struct OrphanHandle {
            GpuTileHandle handle = 0;
            std::size_t bytes = 0;
        };

        struct SavedDraw {
            NodeId node_id = 0;
            GpuTileHandle gpu_handle = 0;
            int lod_depth = 0;
        };

        struct EvictCandidate {
            std::uint64_t last_used_frame = 0;
            NodeId node_id = 0;

            bool operator>(const EvictCandidate& o) const noexcept {
                if (last_used_frame != o.last_used_frame) {
                    return last_used_frame > o.last_used_frame;
                }
                return node_id > o.node_id;
            }
        };

        void worker_loop();
        void stop_workers() noexcept;
        bool release_orphans(IGpuTileUploader& uploader);
        void reset_scene_locked_or_orphaned(IGpuTileUploader* uploader);
        NodeId get_or_create_node(const std::filesystem::path& path, int lod_depth);
        void enqueue_node(NodeId id, int lod_depth, double priority, std::vector<WorkJob>& batch);
        void flush_enqueue_batch(std::vector<WorkJob>& batch);
        void drain_completed_jobs(bool& failed_any, bool& state_changed);
        void apply_decoded_metadata(
            NodeId id,
            bool has_bounds,
            const glm::dvec3& aabb_min,
            const glm::dvec3& aabb_max,
            const std::vector<mesh::OsgbPagedLodInfo>& paged_lods);
        bool traverse_node(
            NodeId id,
            int lod_depth,
            bool allow_partial_children,
            const FrustumPlanes& frustum,
            const MeshCameraParams& cam,
            const MeshRenderSettings& settings,
            std::vector<WorkJob>& enqueue_batch,
            std::vector<SavedDraw>& out_draws,
            std::vector<NodeId>& out_traversed,
            std::vector<std::uint8_t>& active_stack);
        bool evict_lru_if_needed(IGpuTileUploader& uploader);
        void recompute_bounds_state();
        void publish_stats(std::size_t drawn_count, std::size_t queued_count);
        void set_error(std::string msg);

        // Worker pool state (guarded by worker_mutex_).
        mutable std::mutex worker_mutex_;
        std::condition_variable worker_cv_;
        std::condition_variable idle_cv_;
        std::vector<std::thread> workers_;
        bool stopping_ = false;
        std::uint64_t generation_ = 1;
        std::vector<WorkJob> work_queue_;
        std::size_t inflight_count_ = 0;
        std::vector<CompletedJob> completed_queue_;

        // Main-thread scene & LRU state.
        std::vector<Node> nodes_;
        std::vector<NodeId> root_ids_;
        std::unordered_map<std::string, NodeId> path_to_id_;
        std::vector<ReadyUpload> ready_uploads_;
        std::vector<OrphanHandle> orphan_gpu_handles_;
        std::vector<SavedDraw> last_draws_;
        std::vector<NodeId> last_traversed_nodes_;

        // Reusable scratch storage for single-pass O(N + M) bottom-up LRU eviction.
        std::vector<std::vector<NodeId>> evict_parents_;
        std::vector<std::size_t> evict_blocker_count_;
        std::vector<std::uint8_t> evict_is_blocker_;
        std::vector<std::uint32_t> evict_edge_stamp_;
        std::vector<NodeId> evict_queue_;
        std::vector<EvictCandidate> evict_heap_;

        std::uint64_t current_frame_ = 0;
        std::size_t resident_gpu_nodes_ = 0;
        std::size_t failed_nodes_ = 0;
        std::size_t resident_gpu_bytes_ = 0;
        std::size_t orphan_gpu_bytes_ = 0;
        std::atomic<std::size_t> vram_budget_bytes_{0};
        bool bounds_ready_ = false;
        glm::dvec3 world_aabb_min_{0.0};
        glm::dvec3 world_aabb_max_{0.0};

        // Thread-safe snapshots (leaf mutex only; never held across I/O or callbacks).
        mutable std::mutex stats_mutex_;
        OsgbStreamStats stats_snapshot_{};
        std::string last_error_;
    };

} // namespace geosun::splat::gui
