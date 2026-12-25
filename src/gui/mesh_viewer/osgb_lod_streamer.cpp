/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "gui/mesh_viewer/osgb_lod_streamer.hpp"

#include "core/path_utils.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <functional>
#include <limits>
#include <utility>

namespace geosun::splat::gui {

    namespace {

        [[nodiscard]] std::string make_path_key(const std::filesystem::path& path) {
            std::string key = core::path_to_utf8(path.lexically_normal());
#ifdef _WIN32
            for (char& ch : key) {
                if (ch >= 'A' && ch <= 'Z') {
                    ch = static_cast<char>(ch - 'A' + 'a');
                } else if (ch == '\\') {
                    ch = '/';
                }
            }
#endif
            return key;
        }

        [[nodiscard]] bool is_finite_dvec3(const glm::dvec3& v) noexcept {
            return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
        }

        [[nodiscard]] double compute_lod_metric(
            const mesh::OsgbRangeMode mode,
            const glm::dvec3& center,
            const double radius,
            const MeshCameraParams& cam,
            const float lod_bias) noexcept {
            const double bias = (std::isfinite(lod_bias) && lod_bias > 0.0f)
                                    ? static_cast<double>(lod_bias)
                                    : 1.0;
            const double dist = glm::length(center - cam.cam_world);
            if (mode == mesh::OsgbRangeMode::DistanceFromEye) {
                return dist / bias;
            }
            const double safe_dist = std::max(dist, 1e-3);
            const double focal = 0.5 * (static_cast<double>(cam.fx) + static_cast<double>(cam.fy));
            return ((2.0 * std::max(radius, 0.0) * focal) / safe_dist) * bias;
        }

        [[nodiscard]] bool is_range_active(
            const mesh::OsgbRangeMode mode,
            const glm::dvec3& center,
            const double radius,
            const float range_min,
            const float range_max,
            const MeshCameraParams& cam,
            const float lod_bias) noexcept {
            const double metric = compute_lod_metric(mode, center, radius, cam, lod_bias);
            if (!std::isfinite(metric)) {
                return false;
            }
            const bool max_unbounded =
                !std::isfinite(range_max) ||
                range_max >= std::numeric_limits<float>::max() * 0.5f;
            return metric >= static_cast<double>(range_min) &&
                   (max_unbounded || metric < static_cast<double>(range_max));
        }

        [[nodiscard]] double compute_screen_priority(
            const bool has_sphere,
            const glm::dvec3& center,
            const double radius,
            const MeshCameraParams& cam) noexcept {
            if (!has_sphere || radius <= 0.0) {
                return std::numeric_limits<double>::max() * 0.25;
            }
            const double dist = std::max(glm::length(center - cam.cam_world), 1e-3);
            const double focal = 0.5 * (static_cast<double>(cam.fx) + static_cast<double>(cam.fy));
            return (2.0 * radius * focal) / dist;
        }

        void expand_aabb(
            bool& has_any,
            glm::dvec3& min_pt,
            glm::dvec3& max_pt,
            const glm::dvec3& lo,
            const glm::dvec3& hi) noexcept {
            if (!is_finite_dvec3(lo) || !is_finite_dvec3(hi)) {
                return;
            }
            if (!has_any) {
                min_pt = lo;
                max_pt = hi;
                has_any = true;
            } else {
                min_pt = glm::min(min_pt, lo);
                max_pt = glm::max(max_pt, hi);
            }
        }

        struct BoundingSphere {
            glm::dvec3 center{0.0};
            double radius = 0.0;
            bool valid = false;
        };

        void merge_sphere(BoundingSphere& acc, const glm::dvec3& center, const double radius) noexcept {
            if (!is_finite_dvec3(center) || !std::isfinite(radius) || !(radius > 0.0)) {
                return;
            }
            if (!acc.valid) {
                acc = BoundingSphere{.center = center, .radius = radius, .valid = true};
                return;
            }
            const glm::dvec3 diff = center - acc.center;
            const double dist = glm::length(diff);
            if (!std::isfinite(dist)) {
                return;
            }
            if (dist + radius <= acc.radius) {
                return;
            }
            if (dist + acc.radius <= radius) {
                acc = BoundingSphere{.center = center, .radius = radius, .valid = true};
                return;
            }
            const double new_radius = 0.5 * (acc.radius + dist + radius);
            if (!std::isfinite(new_radius)) {
                return;
            }
            const glm::dvec3 dir = (dist > 1e-12) ? (diff / dist) : glm::dvec3(0.0);
            acc.center = acc.center + dir * (new_radius - acc.radius);
            acc.radius = new_radius;
        }

    } // namespace

    OsgbLodStreamer::OsgbLodStreamer(const std::size_t worker_count) {
        std::size_t resolved = worker_count;
        if (resolved == 0u) {
            const unsigned int hw = std::thread::hardware_concurrency();
            resolved = static_cast<std::size_t>(std::clamp(hw / 2u, 2u, 4u));
        }
        workers_.reserve(resolved);
        for (std::size_t i = 0u; i < resolved; ++i) {
            workers_.emplace_back([this]() { worker_loop(); });
        }
    }

    OsgbLodStreamer::~OsgbLodStreamer() {
        stop_workers();
    }

    void OsgbLodStreamer::worker_loop() {
        for (;;) {
            WorkJob job;
            {
                std::unique_lock<std::mutex> lock(worker_mutex_);
                worker_cv_.wait(lock, [this]() { return stopping_ || !work_queue_.empty(); });
                if (stopping_) {
                    return;
                }
                // Pop shallowest lod_depth first, breaking ties by largest screen-space priority.
                auto best = std::min_element(
                    work_queue_.begin(),
                    work_queue_.end(),
                    [](const WorkJob& a, const WorkJob& b) {
                        if (a.lod_depth != b.lod_depth) {
                            return a.lod_depth < b.lod_depth;
                        }
                        return a.priority > b.priority;
                    });
                job = std::move(*best);
                *best = std::move(work_queue_.back());
                work_queue_.pop_back();
                if (job.generation != generation_) {
                    continue;
                }
                ++inflight_count_;
            }

            auto decoded = mesh::read_osgb_tile(job.path);

            {
                std::lock_guard<std::mutex> lock(worker_mutex_);
                if (inflight_count_ > 0u) {
                    --inflight_count_;
                }
                if (!stopping_ && job.generation == generation_) {
                    completed_queue_.push_back(CompletedJob{
                        .node_id = job.node_id,
                        .generation = job.generation,
                        .result = std::move(decoded),
                    });
                }
                if (inflight_count_ == 0u) {
                    idle_cv_.notify_all();
                }
            }
        }
    }

    void OsgbLodStreamer::stop_workers() noexcept {
        {
            std::lock_guard<std::mutex> lock(worker_mutex_);
            stopping_ = true;
            ++generation_;
            work_queue_.clear();
            completed_queue_.clear();
        }
        worker_cv_.notify_all();
        for (std::thread& t : workers_) {
            if (t.joinable()) {
                t.join();
            }
        }
        workers_.clear();
    }

    bool OsgbLodStreamer::release_orphans(IGpuTileUploader& uploader) {
        if (orphan_gpu_handles_.empty()) {
            return false;
        }
        for (const OrphanHandle& orphan : orphan_gpu_handles_) {
            if (orphan.handle != 0u) {
                uploader.release_tile(orphan.handle);
            }
        }
        orphan_gpu_handles_.clear();
        orphan_gpu_bytes_ = 0u;
        return true;
    }

    void OsgbLodStreamer::reset_scene_locked_or_orphaned(IGpuTileUploader* uploader) {
        {
            std::lock_guard<std::mutex> lock(worker_mutex_);
            ++generation_;
            work_queue_.clear();
            completed_queue_.clear();
        }

        ready_uploads_.clear();
        if (uploader != nullptr) {
            release_orphans(*uploader);
            for (Node& n : nodes_) {
                if (n.gpu_handle != 0u) {
                    uploader->release_tile(n.gpu_handle);
                    n.gpu_handle = 0u;
                }
            }
        } else {
            for (Node& n : nodes_) {
                if (n.gpu_handle != 0u) {
                    orphan_gpu_handles_.push_back(OrphanHandle{
                        .handle = n.gpu_handle,
                        .bytes = n.gpu_bytes,
                    });
                    orphan_gpu_bytes_ += n.gpu_bytes;
                    n.gpu_handle = 0u;
                }
            }
        }

        nodes_.clear();
        root_ids_.clear();
        path_to_id_.clear();
        last_draws_.clear();
        last_traversed_nodes_.clear();
        evict_parents_.clear();
        evict_blocker_count_.clear();
        evict_is_blocker_.clear();
        evict_edge_stamp_.clear();
        evict_queue_.clear();
        evict_heap_.clear();
        resident_gpu_nodes_ = 0u;
        failed_nodes_ = 0u;
        resident_gpu_bytes_ = 0u;
        bounds_ready_ = false;
        world_aabb_min_ = glm::dvec3(0.0);
        world_aabb_max_ = glm::dvec3(0.0);
    }

    OsgbLodStreamer::NodeId OsgbLodStreamer::get_or_create_node(
        const std::filesystem::path& path,
        const int lod_depth) {
        const std::string key = make_path_key(path);
        if (const auto it = path_to_id_.find(key); it != path_to_id_.end()) {
            Node& existing = nodes_[it->second];
            existing.lod_depth = std::min(existing.lod_depth, lod_depth);
            return it->second;
        }
        const NodeId id = nodes_.size();
        Node node;
        node.file_path = path;
        node.lod_depth = lod_depth;
        nodes_.push_back(std::move(node));
        path_to_id_.emplace(key, id);
        return id;
    }

    void OsgbLodStreamer::open(mesh::OsgbRootManifest manifest, const std::size_t vram_budget_bytes) {
        reset_scene_locked_or_orphaned(nullptr);
        vram_budget_bytes_.store(vram_budget_bytes, std::memory_order_relaxed);
        set_error({});

        for (const mesh::OsgbRootEntry& entry : manifest.roots) {
            if (entry.file_path.empty()) {
                continue;
            }
            const NodeId id = get_or_create_node(entry.file_path, 0);
            Node& n = nodes_[id];
            if (!n.is_root) {
                n.is_root = true;
                root_ids_.push_back(id);
            }
            if (entry.has_sphere && std::isfinite(entry.world_radius) && entry.world_radius > 0.0 &&
                is_finite_dvec3(entry.world_center)) {
                n.has_root_sphere = true;
                n.root_range_center = entry.world_center;
                n.root_range_radius = entry.world_radius;
                n.has_root_range = true;
                n.root_range_mode = entry.range_mode;
                n.root_range_min = entry.range_min;
                n.root_range_max = entry.range_max;
                n.has_sphere = true;
                n.world_center = entry.world_center;
                n.world_radius = entry.world_radius;
            }
        }

        recompute_bounds_state();
        publish_stats(0u, 0u);
    }

    void OsgbLodStreamer::unload(IGpuTileUploader& uploader) {
        reset_scene_locked_or_orphaned(&uploader);
        {
            std::unique_lock<std::mutex> lock(worker_mutex_);
            idle_cv_.wait(lock, [this]() { return inflight_count_ == 0u; });
            completed_queue_.clear();
        }
        publish_stats(0u, 0u);
    }

    void OsgbLodStreamer::shutdown(IGpuTileUploader& uploader) {
        unload(uploader);
        stop_workers();
    }

    void OsgbLodStreamer::set_vram_budget(const std::size_t bytes) noexcept {
        vram_budget_bytes_.store(bytes, std::memory_order_relaxed);
    }

    void OsgbLodStreamer::enqueue_node(
        const NodeId id,
        const int lod_depth,
        const double priority,
        std::vector<WorkJob>& batch) {
        Node& n = nodes_[id];
        if (n.state != NodeState::Unloaded) {
            return;
        }
        n.state = NodeState::QueuedOrLoading;
        n.lod_depth = lod_depth;
        n.last_wanted_frame = current_frame_;
        batch.push_back(WorkJob{
            .node_id = id,
            .generation = 0u, // stamped under worker_mutex_
            .path = n.file_path,
            .lod_depth = lod_depth,
            .priority = priority,
        });
    }

    void OsgbLodStreamer::flush_enqueue_batch(std::vector<WorkJob>& batch) {
        if (batch.empty()) {
            return;
        }
        {
            std::lock_guard<std::mutex> lock(worker_mutex_);
            if (stopping_) {
                for (const WorkJob& j : batch) {
                    if (j.node_id < nodes_.size() && nodes_[j.node_id].state == NodeState::QueuedOrLoading) {
                        nodes_[j.node_id].state = NodeState::Unloaded;
                    }
                }
                batch.clear();
                return;
            }
            for (WorkJob& j : batch) {
                j.generation = generation_;
                work_queue_.push_back(std::move(j));
            }
        }
        batch.clear();
        worker_cv_.notify_all();
    }

    void OsgbLodStreamer::drain_completed_jobs(bool& failed_any, bool& state_changed) {
        std::vector<CompletedJob> completed;
        std::uint64_t current_gen = 0u;
        {
            std::lock_guard<std::mutex> lock(worker_mutex_);
            current_gen = generation_;
            completed.swap(completed_queue_);
        }

        for (CompletedJob& job : completed) {
            if (job.generation != current_gen || job.node_id >= nodes_.size()) {
                continue;
            }
            Node& n = nodes_[job.node_id];
            if (n.state != NodeState::QueuedOrLoading) {
                continue;
            }
            if (!job.result) {
                n.state = NodeState::Failed;
                ++failed_nodes_;
                failed_any = true;
                state_changed = true;
                set_error(job.result.error());
                if (n.is_root) {
                    recompute_bounds_state();
                }
                continue;
            }
            n.state = NodeState::PendingUpload;
            ready_uploads_.push_back(ReadyUpload{
                .node_id = job.node_id,
                .lod_depth = n.lod_depth,
                .last_wanted_frame = n.last_wanted_frame,
                .tile = std::move(*job.result),
            });
            state_changed = true;
        }
    }

    void OsgbLodStreamer::apply_decoded_metadata(
        const NodeId id,
        const bool has_bounds,
        const glm::dvec3& aabb_min,
        const glm::dvec3& aabb_max,
        const std::vector<mesh::OsgbPagedLodInfo>& paged_lods) {
        {
            Node& n = nodes_[id];
            if (has_bounds && is_finite_dvec3(aabb_min) && is_finite_dvec3(aabb_max)) {
                n.has_bounds = true;
                n.world_aabb_min = aabb_min;
                n.world_aabb_max = aabb_max;
            }
            n.paged_lods.clear();
            n.paged_lods.reserve(paged_lods.size());
        }
        const int child_depth = nodes_[id].lod_depth + 1;

        for (const mesh::OsgbPagedLodInfo& src : paged_lods) {
            PagedLodGroup grp;
            grp.world_center = src.world_center;
            grp.world_radius = src.world_radius;
            grp.has_sphere =
                std::isfinite(src.world_radius) && src.world_radius > 0.0 && is_finite_dvec3(src.world_center);
            grp.range_mode = src.range_mode;
            grp.has_inline_range = src.has_inline_range;
            grp.inline_range_min = src.inline_range_min;
            grp.inline_range_max = src.inline_range_max;
            grp.children.reserve(src.external_children.size());

            for (const mesh::OsgbExternalChild& ext : src.external_children) {
                if (ext.file_path.empty()) {
                    continue;
                }
                const NodeId cid = get_or_create_node(ext.file_path, child_depth);
                grp.children.push_back(ChildEdge{
                    .node_id = cid,
                    .range_min = ext.range_min,
                    .range_max = ext.range_max,
                });
            }
            // Re-fetch `nodes_[id]` after get_or_create_node may have reallocated `nodes_`.
            nodes_[id].paged_lods.push_back(std::move(grp));
        }

        // Compute a conservative culling sphere idempotently via exact two-sphere enclosing union
        // over the immutable root range sphere (if any), the tile's inline mesh AABB sphere, and
        // every child PagedLOD sphere. Reloading the same tile always yields identical center/radius.
        Node& refreshed = nodes_[id];
        BoundingSphere cull{};
        if (refreshed.has_root_sphere) {
            merge_sphere(cull, refreshed.root_range_center, refreshed.root_range_radius);
        }
        if (refreshed.has_bounds) {
            const glm::dvec3 mesh_center = 0.5 * (refreshed.world_aabb_min + refreshed.world_aabb_max);
            const double mesh_radius = 0.5 * glm::length(refreshed.world_aabb_max - refreshed.world_aabb_min);
            merge_sphere(cull, mesh_center, mesh_radius);
        }
        bool any_plod = false;
        glm::dvec3 plod_lo(0.0);
        glm::dvec3 plod_hi(0.0);
        for (const PagedLodGroup& grp : refreshed.paged_lods) {
            if (grp.has_sphere) {
                const glm::dvec3 r(grp.world_radius);
                expand_aabb(any_plod, plod_lo, plod_hi, grp.world_center - r, grp.world_center + r);
                merge_sphere(cull, grp.world_center, grp.world_radius);
            }
        }
        // If a pure wrapper tile has no geometry bounds, infer world AABB from its PagedLOD spheres.
        if (!refreshed.has_bounds && any_plod) {
            refreshed.has_bounds = true;
            refreshed.world_aabb_min = plod_lo;
            refreshed.world_aabb_max = plod_hi;
        }
        if (cull.valid) {
            refreshed.world_center = cull.center;
            refreshed.world_radius = cull.radius;
            refreshed.has_sphere = true;
        }

        if (refreshed.is_root) {
            recompute_bounds_state();
        }
    }

    bool OsgbLodStreamer::traverse_node(
        const NodeId id,
        const int lod_depth,
        const bool allow_partial_children,
        const FrustumPlanes& frustum,
        const MeshCameraParams& cam,
        const MeshRenderSettings& settings,
        std::vector<WorkJob>& enqueue_batch,
        std::vector<SavedDraw>& out_draws,
        std::vector<NodeId>& out_traversed,
        std::vector<std::uint8_t>& active_stack) {
        if (id >= nodes_.size() || active_stack[id] != 0u) {
            return false;
        }
        Node& n = nodes_[id];

        // Virtual roots and yet-unloaded children without known bounds must not be culled early.
        if (n.has_sphere && !sphere_in_frustum(frustum, cam, n.world_center, n.world_radius)) {
            return true;
        }
        if (n.is_root && n.has_root_range && n.has_root_sphere &&
            !is_range_active(
                n.root_range_mode,
                n.root_range_center,
                n.root_range_radius,
                n.root_range_min,
                n.root_range_max,
                cam,
                settings.lod_bias)) {
            return true;
        }

        n.last_used_frame = current_frame_;
        n.last_wanted_frame = current_frame_;
        out_traversed.push_back(id);

        if (n.state == NodeState::Unloaded) {
            const double prio = compute_screen_priority(n.has_sphere, n.world_center, n.world_radius, cam);
            enqueue_node(id, lod_depth, prio, enqueue_batch);
            return false;
        }
        if (n.state == NodeState::QueuedOrLoading || n.state == NodeState::PendingUpload) {
            return false;
        }
        if (n.state == NodeState::Failed) {
            return false;
        }

        active_stack[id] = 1u;

        bool any_triggered = false;
        bool all_children_ready = true;
        std::vector<SavedDraw> child_draws;

        for (std::size_t gi = 0u; gi < n.paged_lods.size(); ++gi) {
            const PagedLodGroup& grp = nodes_[id].paged_lods[gi];
            if (grp.children.empty()) {
                continue;
            }
            const bool use_grp_sphere = grp.has_sphere;
            const glm::dvec3 sphere_center = use_grp_sphere ? grp.world_center : nodes_[id].world_center;
            const double sphere_radius = use_grp_sphere ? grp.world_radius : nodes_[id].world_radius;
            const bool have_sphere = use_grp_sphere || nodes_[id].has_sphere;

            if (have_sphere && !sphere_in_frustum(frustum, cam, sphere_center, sphere_radius)) {
                continue;
            }

            // Copy child list locally in case recursive traversal grows `nodes_` (it won't during traverse,
            // since metadata is only modified on upload, but keeping a local copy is trivial & safe).
            const std::size_t child_count = grp.children.size();
            for (std::size_t ci = 0u; ci < child_count; ++ci) {
                const ChildEdge edge = nodes_[id].paged_lods[gi].children[ci];
                if (have_sphere &&
                    !is_range_active(
                        grp.range_mode,
                        sphere_center,
                        sphere_radius,
                        edge.range_min,
                        edge.range_max,
                        cam,
                        settings.lod_bias)) {
                    continue;
                }
                any_triggered = true;
                const bool child_partial_ok =
                    allow_partial_children && (nodes_[id].state == NodeState::ResidentEmpty);
                const bool ready = traverse_node(
                    edge.node_id,
                    lod_depth + 1,
                    child_partial_ok,
                    frustum,
                    cam,
                    settings,
                    enqueue_batch,
                    child_draws,
                    out_traversed,
                    active_stack);
                if (!ready) {
                    all_children_ready = false;
                }
            }
        }

        active_stack[id] = 0u;

        Node& cur = nodes_[id];
        if (cur.state == NodeState::ResidentEmpty) {
            if (!any_triggered) {
                return true;
            }
            if (all_children_ready || allow_partial_children) {
                out_draws.insert(out_draws.end(), child_draws.begin(), child_draws.end());
                return all_children_ready;
            }
            return false;
        }

        // ResidentGpu node: switch to children ONLY when all triggered active children are ready.
        if (any_triggered && all_children_ready) {
            out_draws.insert(out_draws.end(), child_draws.begin(), child_draws.end());
            return true;
        }

        out_draws.push_back(SavedDraw{
            .node_id = id,
            .gpu_handle = cur.gpu_handle,
            .lod_depth = lod_depth,
        });
        return true;
    }

    bool OsgbLodStreamer::evict_lru_if_needed(IGpuTileUploader& uploader) {
        const std::size_t budget = vram_budget_bytes_.load(std::memory_order_relaxed);
        if ((resident_gpu_bytes_ + orphan_gpu_bytes_) <= budget) {
            return false;
        }

        const std::size_t n_nodes = nodes_.size();
        if (evict_parents_.size() < n_nodes) {
            evict_parents_.resize(n_nodes);
        }
        for (std::size_t i = 0u; i < n_nodes; ++i) {
            evict_parents_[i].clear();
        }
        evict_blocker_count_.assign(n_nodes, 0u);
        evict_is_blocker_.assign(n_nodes, 0u);
        evict_edge_stamp_.assign(n_nodes, 0u);
        evict_queue_.clear();
        evict_heap_.clear();

        // Single O(N + M) pass to build deduplicated reverse edges and seed ResidentGpu nodes.
        std::uint32_t stamp = 0u;
        for (NodeId u = 0u; u < n_nodes; ++u) {
            if (nodes_[u].state == NodeState::ResidentGpu) {
                evict_is_blocker_[u] = 1u;
                evict_queue_.push_back(u);
            }
            ++stamp;
            if (stamp == 0u) {
                evict_edge_stamp_.assign(n_nodes, 0u);
                stamp = 1u;
            }
            for (const PagedLodGroup& grp : nodes_[u].paged_lods) {
                for (const ChildEdge& edge : grp.children) {
                    const NodeId cid = edge.node_id;
                    if (cid >= n_nodes || cid == u || evict_edge_stamp_[cid] == stamp) {
                        continue;
                    }
                    evict_edge_stamp_[cid] = stamp;
                    evict_parents_[cid].push_back(u);
                }
            }
        }

        // Propagate blocker status upward in O(N + M) (handles ResidentEmpty intermediates).
        std::size_t qhead = 0u;
        while (qhead < evict_queue_.size()) {
            const NodeId c = evict_queue_[qhead++];
            for (const NodeId p : evict_parents_[c]) {
                ++evict_blocker_count_[p];
                if (evict_is_blocker_[p] == 0u) {
                    evict_is_blocker_[p] = 1u;
                    evict_queue_.push_back(p);
                }
            }
        }

        for (NodeId id = 0u; id < n_nodes; ++id) {
            const Node& n = nodes_[id];
            if (n.state == NodeState::ResidentGpu &&
                n.last_used_frame < current_frame_ &&
                evict_blocker_count_[id] == 0u) {
                evict_heap_.push_back(EvictCandidate{
                    .last_used_frame = n.last_used_frame,
                    .node_id = id,
                });
            }
        }
        std::make_heap(evict_heap_.begin(), evict_heap_.end(), std::greater<>{});

        bool evicted_any = false;
        while ((resident_gpu_bytes_ + orphan_gpu_bytes_) > budget && !evict_heap_.empty()) {
            std::pop_heap(evict_heap_.begin(), evict_heap_.end(), std::greater<>{});
            const NodeId victim_id = evict_heap_.back().node_id;
            evict_heap_.pop_back();

            Node& v = nodes_[victim_id];
            if (v.state != NodeState::ResidentGpu || v.last_used_frame >= current_frame_) {
                continue;
            }
            if (v.gpu_handle != 0u) {
                uploader.release_tile(v.gpu_handle);
                v.gpu_handle = 0u;
            }
            resident_gpu_bytes_ -= std::min(resident_gpu_bytes_, v.gpu_bytes);
            if (resident_gpu_nodes_ > 0u) {
                --resident_gpu_nodes_;
            }
            v.gpu_bytes = 0u;
            v.state = NodeState::Unloaded;
            v.paged_lods.clear();
            evicted_any = true;

            // Update parent blocker counts in O(1) amortized, unlocking newly-leaf parents.
            evict_queue_.clear();
            evict_is_blocker_[victim_id] = 0u;
            evict_queue_.push_back(victim_id);
            std::size_t pq = 0u;
            while (pq < evict_queue_.size()) {
                const NodeId cleared = evict_queue_[pq++];
                for (const NodeId p : evict_parents_[cleared]) {
                    if (evict_blocker_count_[p] > 0u) {
                        --evict_blocker_count_[p];
                    }
                    if (evict_blocker_count_[p] == 0u) {
                        if (nodes_[p].state == NodeState::ResidentGpu) {
                            if (nodes_[p].last_used_frame < current_frame_) {
                                evict_heap_.push_back(EvictCandidate{
                                    .last_used_frame = nodes_[p].last_used_frame,
                                    .node_id = p,
                                });
                                std::push_heap(evict_heap_.begin(), evict_heap_.end(), std::greater<>{});
                            }
                        } else if (evict_is_blocker_[p] != 0u) {
                            evict_is_blocker_[p] = 0u;
                            evict_queue_.push_back(p);
                        }
                    }
                }
            }
        }
        return evicted_any;
    }

    void OsgbLodStreamer::recompute_bounds_state() {
        bool any_aabb = false;
        bool all_roots_known = !root_ids_.empty();
        glm::dvec3 lo(0.0);
        glm::dvec3 hi(0.0);

        for (const NodeId rid : root_ids_) {
            const Node& r = nodes_[rid];
            if (r.has_bounds) {
                expand_aabb(any_aabb, lo, hi, r.world_aabb_min, r.world_aabb_max);
            } else if (r.has_root_sphere) {
                const glm::dvec3 rad(r.root_range_radius);
                expand_aabb(any_aabb, lo, hi, r.root_range_center - rad, r.root_range_center + rad);
            } else if (r.state != NodeState::ResidentEmpty &&
                       r.state != NodeState::ResidentGpu &&
                       r.state != NodeState::Failed) {
                all_roots_known = false;
            }
        }

        bounds_ready_ = all_roots_known && any_aabb;
        if (any_aabb) {
            world_aabb_min_ = lo;
            world_aabb_max_ = hi;
        } else {
            world_aabb_min_ = glm::dvec3(0.0);
            world_aabb_max_ = glm::dvec3(0.0);
        }
    }

    void OsgbLodStreamer::publish_stats(const std::size_t drawn_count, const std::size_t queued_count) {
        std::lock_guard<std::mutex> lock(stats_mutex_);
        stats_snapshot_ = OsgbStreamStats{
            .known_nodes = nodes_.size(),
            .resident_nodes = resident_gpu_nodes_,
            .drawn_nodes = drawn_count,
            .queued_jobs = queued_count,
            .failed_nodes = failed_nodes_,
            .gpu_bytes = resident_gpu_bytes_ + orphan_gpu_bytes_,
            .vram_budget_bytes = vram_budget_bytes_.load(std::memory_order_relaxed),
            .bounds_ready = bounds_ready_,
            .world_aabb_min = world_aabb_min_,
            .world_aabb_max = world_aabb_max_,
        };
    }

    void OsgbLodStreamer::set_error(std::string msg) {
        std::lock_guard<std::mutex> lock(stats_mutex_);
        last_error_ = std::move(msg);
    }

    bool OsgbLodStreamer::update_and_collect(
        const MeshCameraParams& cam,
        const MeshRenderSettings& settings,
        IGpuTileUploader& uploader,
        std::vector<OsgbDrawItem>& out_draws,
        const std::size_t max_uploads_per_frame,
        const double max_upload_ms) {
        out_draws.clear();
        ++current_frame_;

        const bool released_orphans = release_orphans(uploader);
        bool uploaded_any = false;
        bool failed_any = false;
        bool state_changed = released_orphans;

        drain_completed_jobs(failed_any, state_changed);

        std::vector<SavedDraw> next_draws;

        if (settings.lod_freeze) {
            for (const NodeId id : last_traversed_nodes_) {
                if (id < nodes_.size()) {
                    nodes_[id].last_used_frame = current_frame_;
                }
            }
            for (const SavedDraw& saved : last_draws_) {
                if (saved.node_id < nodes_.size() &&
                    nodes_[saved.node_id].state == NodeState::ResidentGpu &&
                    nodes_[saved.node_id].gpu_handle != 0u) {
                    nodes_[saved.node_id].last_used_frame = current_frame_;
                    next_draws.push_back(saved);
                }
            }
        } else {
            // Prioritize shallowest lod_depth first, then most recently wanted.
            std::stable_sort(
                ready_uploads_.begin(),
                ready_uploads_.end(),
                [](const ReadyUpload& a, const ReadyUpload& b) {
                    if (a.lod_depth != b.lod_depth) {
                        return a.lod_depth < b.lod_depth;
                    }
                    return a.last_wanted_frame > b.last_wanted_frame;
                });

            const auto upload_start = std::chrono::steady_clock::now();
            std::size_t uploads_done = 0u;
            std::size_t idx = 0u;

            while (idx < ready_uploads_.size()) {
                ReadyUpload& item = ready_uploads_[idx];
                if (item.node_id >= nodes_.size() || nodes_[item.node_id].state != NodeState::PendingUpload) {
                    ready_uploads_.erase(ready_uploads_.begin() + static_cast<std::ptrdiff_t>(idx));
                    continue;
                }

                if (item.tile.batches.empty()) {
                    const NodeId nid = item.node_id;
                    const bool has_bounds = item.tile.has_bounds;
                    const glm::dvec3 aabb_min = item.tile.world_aabb_min;
                    const glm::dvec3 aabb_max = item.tile.world_aabb_max;
                    std::vector<mesh::OsgbPagedLodInfo> paged_lods = std::move(item.tile.paged_lods);
                    ready_uploads_.erase(ready_uploads_.begin() + static_cast<std::ptrdiff_t>(idx));

                    nodes_[nid].state = NodeState::ResidentEmpty;
                    apply_decoded_metadata(nid, has_bounds, aabb_min, aabb_max, paged_lods);
                    state_changed = true;
                    continue;
                }

                if (uploads_done >= max_uploads_per_frame) {
                    break;
                }
                if (uploads_done > 0u) {
                    const double elapsed_ms =
                        std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - upload_start)
                            .count();
                    if (elapsed_ms >= max_upload_ms) {
                        break;
                    }
                }

                const NodeId nid = item.node_id;
                const bool has_bounds = item.tile.has_bounds;
                const glm::dvec3 aabb_min = item.tile.world_aabb_min;
                const glm::dvec3 aabb_max = item.tile.world_aabb_max;
                std::vector<mesh::OsgbPagedLodInfo> paged_lods = std::move(item.tile.paged_lods);
                mesh::OsgbParsedTile tile_to_upload = std::move(item.tile);
                ready_uploads_.erase(ready_uploads_.begin() + static_cast<std::ptrdiff_t>(idx));

                std::size_t out_gpu_bytes = 0u;
                auto handle_res = uploader.upload_tile(std::move(tile_to_upload), out_gpu_bytes);
                ++uploads_done;
                if (!handle_res) {
                    nodes_[nid].state = NodeState::Failed;
                    ++failed_nodes_;
                    failed_any = true;
                    state_changed = true;
                    set_error(handle_res.error());
                    if (nodes_[nid].is_root) {
                        recompute_bounds_state();
                    }
                    continue;
                }
                if (*handle_res == 0u) {
                    nodes_[nid].state = NodeState::Failed;
                    ++failed_nodes_;
                    failed_any = true;
                    state_changed = true;
                    set_error("GPU tile uploader returned invalid handle 0");
                    if (nodes_[nid].is_root) {
                        recompute_bounds_state();
                    }
                    continue;
                }

                Node& n = nodes_[nid];
                n.gpu_handle = *handle_res;
                n.gpu_bytes = out_gpu_bytes;
                n.state = NodeState::ResidentGpu;
                resident_gpu_bytes_ += out_gpu_bytes;
                ++resident_gpu_nodes_;
                uploaded_any = true;
                state_changed = true;

                apply_decoded_metadata(nid, has_bounds, aabb_min, aabb_max, paged_lods);
            }

            const FrustumPlanes frustum = extract_frustum_planes(cam);
            std::vector<WorkJob> enqueue_batch;
            std::vector<NodeId> next_traversed;
            std::vector<std::uint8_t> active_stack(nodes_.size(), 0u);

            for (const NodeId rid : root_ids_) {
                (void)traverse_node(
                    rid,
                    0,
                    true,
                    frustum,
                    cam,
                    settings,
                    enqueue_batch,
                    next_draws,
                    next_traversed,
                    active_stack);
            }
            flush_enqueue_batch(enqueue_batch);
            last_traversed_nodes_ = std::move(next_traversed);
        }

        const bool evicted_any = evict_lru_if_needed(uploader);
        if (evicted_any) {
            state_changed = true;
            // Remove any draw item whose node might have been evicted (cannot happen for current_frame nodes).
            std::erase_if(next_draws, [this](const SavedDraw& d) {
                return d.node_id >= nodes_.size() || nodes_[d.node_id].state != NodeState::ResidentGpu;
            });
        }

        bool draws_changed = (next_draws.size() != last_draws_.size());
        if (!draws_changed) {
            for (std::size_t i = 0u; i < next_draws.size(); ++i) {
                if (next_draws[i].gpu_handle != last_draws_[i].gpu_handle ||
                    next_draws[i].lod_depth != last_draws_[i].lod_depth) {
                    draws_changed = true;
                    break;
                }
            }
        }
        last_draws_ = std::move(next_draws);

        out_draws.reserve(last_draws_.size());
        for (const SavedDraw& d : last_draws_) {
            out_draws.push_back(OsgbDrawItem{
                .gpu_handle = d.gpu_handle,
                .lod_depth = d.lod_depth,
            });
        }

        std::size_t active_worker_jobs = 0u;
        {
            std::lock_guard<std::mutex> lock(worker_mutex_);
            active_worker_jobs = work_queue_.size() + inflight_count_;
        }
        const std::size_t total_queued = active_worker_jobs + ready_uploads_.size();
        publish_stats(out_draws.size(), total_queued);

        const bool jobs_active = settings.lod_freeze ? (active_worker_jobs > 0u) : (total_queued > 0u);
        return uploaded_any || evicted_any || failed_any || state_changed || draws_changed || jobs_active;
    }

    OsgbStreamStats OsgbLodStreamer::stats() const noexcept {
        std::lock_guard<std::mutex> lock(stats_mutex_);
        OsgbStreamStats snap = stats_snapshot_;
        snap.vram_budget_bytes = vram_budget_bytes_.load(std::memory_order_relaxed);
        return snap;
    }

    std::string OsgbLodStreamer::last_error() const {
        std::lock_guard<std::mutex> lock(stats_mutex_);
        return last_error_;
    }

} // namespace geosun::splat::gui
