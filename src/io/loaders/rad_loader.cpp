/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "io/loaders/rad_loader.hpp"

#include "core/logger.hpp"
#include "core/native_fs.hpp"
#include "core/path_utils.hpp"
#include "core/tensor/internal/cuda_stream_context.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstring>
#include <exception>
#include <format>
#include <limits>
#include <unordered_set>

namespace geosun::splat::io {

    namespace {

        constexpr std::uint32_t kMaxStagingSlots = 12u;
        constexpr std::size_t kMaxPinnedStagingBytes = 64u * 1024u * 1024u;
        constexpr std::uint32_t kAsyncWorkerCount = 2u;

        [[nodiscard]] std::string lower_ext(const std::filesystem::path& path) {
            std::string ext = core::path_to_utf8(path.extension());
            for (char& c : ext) {
                c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            }
            return ext;
        }

        [[nodiscard]] double dist_to_page_box(const glm::dvec3& p, const RadPageHeader& hdr) noexcept {
            const double dx = (p.x < hdr.origin[0])
                                  ? (hdr.origin[0] - p.x)
                                  : ((p.x > hdr.origin[0] + hdr.extent[0]) ? (p.x - (hdr.origin[0] + hdr.extent[0])) : 0.0);
            const double dy = (p.y < hdr.origin[1])
                                  ? (hdr.origin[1] - p.y)
                                  : ((p.y > hdr.origin[1] + hdr.extent[1]) ? (p.y - (hdr.origin[1] + hdr.extent[1])) : 0.0);
            const double dz = (p.z < hdr.origin[2])
                                  ? (hdr.origin[2] - p.z)
                                  : ((p.z > hdr.origin[2] + hdr.extent[2]) ? (p.z - (hdr.origin[2] + hdr.extent[2])) : 0.0);
            return std::sqrt(dx * dx + dy * dy + dz * dz);
        }

        [[nodiscard]] bool page_in_view_cone(
            const glm::dvec3& cam_pos,
            const glm::dvec3& cam_fwd,
            const float cos_half_fov,
            const RadPageHeader& hdr) noexcept {
            if (cos_half_fov <= -0.99f) {
                return true;
            }
            const double fwd_len = glm::length(cam_fwd);
            if (!(fwd_len > 1e-9)) {
                return true;
            }
            const glm::dvec3 fwd = cam_fwd / fwd_len;
            // Exact near-plane cull: reject AABBs completely behind the camera even when their bounding sphere touches cam_pos.
            const double px = (fwd.x >= 0.0) ? (hdr.origin[0] + hdr.extent[0]) : hdr.origin[0];
            const double py = (fwd.y >= 0.0) ? (hdr.origin[1] + hdr.extent[1]) : hdr.origin[1];
            const double pz = (fwd.z >= 0.0) ? (hdr.origin[2] + hdr.extent[2]) : hdr.origin[2];
            if ((px - cam_pos.x) * fwd.x + (py - cam_pos.y) * fwd.y + (pz - cam_pos.z) * fwd.z < -0.25) {
                return false;
            }
            const glm::dvec3 center(
                hdr.origin[0] + 0.5 * hdr.extent[0],
                hdr.origin[1] + 0.5 * hdr.extent[1],
                hdr.origin[2] + 0.5 * hdr.extent[2]);
            const double radius = 0.5 * std::sqrt(
                static_cast<double>(hdr.extent[0]) * hdr.extent[0] +
                static_cast<double>(hdr.extent[1]) * hdr.extent[1] +
                static_cast<double>(hdr.extent[2]) * hdr.extent[2]);
            const glm::dvec3 v = center - cam_pos;
            const double d = glm::length(v);
            if (d <= radius * 1.15 + 1.0) {
                return true;
            }
            // Exact conservative sphere-cone intersection: angle(v, fwd) <= half_fov + asin(radius / d)
            // <=> cos_a >= cos(half_fov + beta) = cos_fov * cos_beta - sin_fov * sin_beta.
            const double cos_fov = std::clamp(static_cast<double>(cos_half_fov), -1.0, 1.0);
            const double sin_fov = std::sqrt(std::max(0.0, 1.0 - cos_fov * cos_fov));
            const double sin_beta = std::min(1.0, radius / d);
            if (cos_fov < 0.0 && sin_beta >= sin_fov) {
                return true;
            }
            const double cos_beta = std::sqrt(std::max(0.0, 1.0 - sin_beta * sin_beta));
            const double cos_a = glm::dot(v, fwd) / d;
            return cos_a >= cos_fov * cos_beta - sin_fov * sin_beta;
        }

        [[nodiscard]] bool page_in_frustum(
            const glm::dvec3& cam_pos,
            const glm::dvec3& cam_fwd,
            const RadViewFrustum& fr,
            const RadPageHeader& hdr) noexcept {
            const double fwd_len = glm::length(cam_fwd);
            const double right_len = glm::length(fr.cam_right);
            const double up_len = glm::length(fr.cam_up);
            if (!(fwd_len > 1e-9) || !(right_len > 1e-9) || !(up_len > 1e-9) ||
                !(fr.tan_half_fov_x > 1e-4f) || !(fr.tan_half_fov_y > 1e-4f)) {
                return true;
            }
            const glm::dvec3 fwd = cam_fwd / fwd_len;
            const glm::dvec3 right = fr.cam_right / right_len;
            const glm::dvec3 up = fr.cam_up / up_len;
            // Slight 8% conservative margin pre-warms pages right before they enter the viewport edge.
            const double tx = static_cast<double>(fr.tan_half_fov_x) * 1.08;
            const double ty = static_cast<double>(fr.tan_half_fov_y) * 1.08;

            const double bmin[3] = {hdr.origin[0], hdr.origin[1], hdr.origin[2]};
            const double bmax[3] = {
                hdr.origin[0] + static_cast<double>(hdr.extent[0]),
                hdr.origin[1] + static_cast<double>(hdr.extent[1]),
                hdr.origin[2] + static_cast<double>(hdr.extent[2]),
            };
            const glm::dvec3 planes[5] = {
                fwd,
                fwd * tx + right,
                fwd * tx - right,
                fwd * ty + up,
                fwd * ty - up,
            };
            constexpr double thresholds[5] = {-0.25, 0.0, 0.0, 0.0, 0.0};
            for (int i = 0; i < 5; ++i) {
                const glm::dvec3& n = planes[i];
                const double px = (n.x >= 0.0) ? bmax[0] : bmin[0];
                const double py = (n.y >= 0.0) ? bmax[1] : bmin[1];
                const double pz = (n.z >= 0.0) ? bmax[2] : bmin[2];
                if ((px - cam_pos.x) * n.x + (py - cam_pos.y) * n.y + (pz - cam_pos.z) * n.z < thresholds[i]) {
                    return false;
                }
            }
            return true;
        }

        [[nodiscard]] double center_priority_boost(
            const glm::dvec3& cam_pos,
            const glm::dvec3& cam_fwd,
            const RadPageHeader& hdr) noexcept {
            const double fwd_len = glm::length(cam_fwd);
            if (!(fwd_len > 1e-9)) {
                return 1.0;
            }
            const glm::dvec3 center(
                hdr.origin[0] + 0.5 * hdr.extent[0],
                hdr.origin[1] + 0.5 * hdr.extent[1],
                hdr.origin[2] + 0.5 * hdr.extent[2]);
            const glm::dvec3 v = center - cam_pos;
            const double d = glm::length(v);
            if (!(d > 1e-6)) {
                return 1.5;
            }
            const double cos_a = std::max(0.0, glm::dot(v, cam_fwd) / (d * fwd_len));
            return 1.0 + 0.75 * cos_a * cos_a;
        }

    } // namespace

    bool RadLoader::canLoad(const std::filesystem::path& path) const {
        std::error_code ec;
        return core::native_fs::is_regular_file(path, ec) && lower_ext(path) == ".rad";
    }

    Result<LoadResult> RadLoader::load(
        const std::filesystem::path& path,
        const LoadOptions& options) {
        const auto t0 = std::chrono::steady_clock::now();
        auto dir_res = read_rad_directory(path);
        if (!dir_res) {
            return make_error(ErrorCode::CORRUPTED_DATA, dir_res.error(), path);
        }
        const auto& dir = *dir_res;

        // Cold-start fast path: decode ONLY Chunk 0 (root page, <= 64K splats) immediately!
        auto root_recs = read_rad_page_records(dir, dir.header.root_page_index);
        if (!root_recs || root_recs->empty()) {
            return make_error(
                ErrorCode::CORRUPTED_DATA,
                root_recs ? "RAD root page (Chunk 0) is empty" : root_recs.error(),
                path);
        }
        auto splat_res = splat_data_from_diffuse_records(*root_recs, dir.header.scene_scale, core::Device::CUDA);
        if (!splat_res) {
            return make_error(ErrorCode::CORRUPTED_DATA, splat_res.error(), path);
        }

        auto tree = std::make_unique<core::SplatLodTree>();
        tree->rad_source.path = path;
        tree->rad_source.chunk_size = dir.header.page_splats;
        tree->rad_source.chunks.reserve(dir.pages.size());
        std::uint64_t running_base = 0;
        for (const auto& p : dir.pages) {
            core::SplatLodTree::ChunkFileRange cr{};
            cr.file_offset = p.compressed_offset;
            cr.file_bytes = p.compressed_bytes;
            cr.payload_offset = p.compressed_offset;
            cr.payload_bytes = p.compressed_bytes;
            cr.file_base = running_base;
            cr.file_count = p.splat_count;
            cr.base = running_base;
            cr.count = p.splat_count;
            running_base += p.splat_count;
            tree->rad_source.chunks.push_back(cr);
        }
        if (auto meta_view = map_rad_meta_sidecar(dir.meta_path); meta_view.has_value()) {
            if (meta_view->node_count == dir.pages.size() &&
                meta_view->leaf_count == dir.header.total_leaves) {
                tree->meta_view = std::move(*meta_view);
            } else {
                LOG_WARN(
                    "Ignoring mismatched RAD sidecar '{}' (meta nodes={} leaves={}, rad pages={} leaves={})",
                    core::path_to_utf8(dir.meta_path),
                    meta_view->node_count,
                    meta_view->leaf_count,
                    dir.pages.size(),
                    dir.header.total_leaves);
            }
        } else {
            LOG_WARN(
                "RAD sidecar '{}' unavailable ({}); continuing without node meta view",
                core::path_to_utf8(dir.meta_path),
                meta_view.error());
        }
        splat_res->lod_tree = std::move(tree);

        if (options.progress) {
            options.progress(100.0f, "Loaded RAD Chunk 0");
        }
        auto shared = std::make_shared<core::SplatData>(std::move(*splat_res));
        LoadResult out;
        out.data = std::move(shared);
        out.loader_used = name();
        out.load_time = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - t0);
        return out;
    }

    // =========================================================================
    // RadLodStreamer: Fixed VRAM Page Pool + Pinned DMA Staging + LRU Eviction
    // =========================================================================

    RadLodStreamer::RadLodStreamer(RadStreamerConfig config)
        : cfg_(config) {
        cfg_.max_resident_pages = std::clamp<std::uint32_t>(cfg_.max_resident_pages, 4u, 256u);
        cfg_.max_uploads_per_frame = std::max<std::uint32_t>(1u, cfg_.max_uploads_per_frame);
        cfg_.target_pixel_error = std::max(0.5f, cfg_.target_pixel_error);
    }

    void RadLodStreamer::set_config(RadStreamerConfig config) {
        config.max_resident_pages = std::clamp<std::uint32_t>(config.max_resident_pages, 4u, 256u);
        config.max_uploads_per_frame = std::max<std::uint32_t>(1u, config.max_uploads_per_frame);
        config.target_pixel_error = std::max(0.5f, config.target_pixel_error);
        const bool pool_changed = (config.max_resident_pages != cfg_.max_resident_pages) ||
                                  (config.async_decode != cfg_.async_decode);
        cfg_ = config;
        if (pool_changed && bound_) {
            reset();
        }
    }

    RadLodStreamer::~RadLodStreamer() {
        reset();
    }

    RadSoaPageView RadLodStreamer::staging_view(const StagingSlot& slot) const noexcept {
        const std::size_t cap = pool_page_splats_;
        float* const base = slot.host_base;
        return RadSoaPageView{
            base,
            base + cap * 3u,
            base + cap * 6u,
            base + cap * 9u,
            base + cap * 13u,
            pool_page_splats_,
        };
    }

    void RadLodStreamer::start_workers() {
        stop_workers();
        {
            std::lock_guard<std::mutex> lock(async_mutex_);
            worker_stop_ = false;
            worker_dir_ = std::make_shared<const RadFileDirectory>(dir_);
            pending_requests_.clear();
            in_flight_pages_.clear();
            open_worker_streams_ = 0u;
        }
        workers_.reserve(kAsyncWorkerCount);
        for (std::uint32_t i = 0; i < kAsyncWorkerCount; ++i) {
            workers_.emplace_back(&RadLodStreamer::worker_loop, this);
        }
    }

    void RadLodStreamer::stop_workers() noexcept {
        {
            std::lock_guard<std::mutex> lock(async_mutex_);
            worker_stop_ = true;
            ++generation_;
            pending_requests_.clear();
        }
        worker_cv_.notify_all();
        for (auto& t : workers_) {
            if (t.joinable()) {
                t.join();
            }
        }
        workers_.clear();
        {
            std::lock_guard<std::mutex> lock(async_mutex_);
            worker_dir_.reset();
            in_flight_pages_.clear();
            open_worker_streams_ = 0u;
        }
    }

    void RadLodStreamer::worker_loop() {
        RadPageDecodeWorkspace ws;
        std::ifstream stream;
        std::uint64_t stream_gen = 0;
        bool stream_counted_open = false;

        auto close_stream_under_lock = [&](std::unique_lock<std::mutex>& lock) {
            if (stream.is_open()) {
                lock.unlock();
                stream.close();
                lock.lock();
            }
            if (stream_counted_open) {
                if (open_worker_streams_ > 0u) {
                    --open_worker_streams_;
                }
                stream_counted_open = false;
            }
        };

        for (;;) {
            std::uint32_t slot_idx = 0xFFFFFFFFu;
            std::uint32_t page_id = 0xFFFFFFFFu;
            std::uint64_t job_gen = 0;
            std::shared_ptr<const RadFileDirectory> dir_snap;

            {
                std::unique_lock<std::mutex> lock(async_mutex_);
                auto try_claim = [&]() -> bool {
                    if (pending_requests_.empty() || !worker_dir_) {
                        return false;
                    }
                    std::uint32_t free_idx = 0xFFFFFFFFu;
                    for (std::uint32_t s = 0; s < static_cast<std::uint32_t>(staging_slots_.size()); ++s) {
                        if (staging_slots_[s].state == StagingState::Free) {
                            free_idx = s;
                            break;
                        }
                    }
                    if (free_idx == 0xFFFFFFFFu) {
                        return false;
                    }
                    while (!pending_requests_.empty()) {
                        const std::uint32_t cand = pending_requests_.front();
                        pending_requests_.pop_front();
                        if (in_flight_pages_.contains(cand)) {
                            continue;
                        }
                        slot_idx = free_idx;
                        page_id = cand;
                        job_gen = generation_;
                        dir_snap = worker_dir_;
                        in_flight_pages_.insert(page_id);
                        auto& st = staging_slots_[slot_idx];
                        st.state = StagingState::Decoding;
                        st.generation = job_gen;
                        st.page_id = page_id;
                        st.splat_count = 0u;
                        st.error.clear();
                        return true;
                    }
                    return false;
                };

                if (!worker_stop_ && !try_claim()) {
                    // Close the OS file handle before going idle so Windows never retains a sharing lock.
                    close_stream_under_lock(lock);
                    worker_cv_.wait(lock, [&]() {
                        return worker_stop_ || try_claim();
                    });
                }
                if (worker_stop_ && slot_idx == 0xFFFFFFFFu) {
                    close_stream_under_lock(lock);
                    break;
                }
                if (slot_idx == 0xFFFFFFFFu) {
                    continue;
                }
            }

            std::expected<std::uint32_t, std::string> decode_res;
            if (stream.is_open() && stream_gen != job_gen) {
                stream.close();
                if (stream_counted_open) {
                    std::lock_guard<std::mutex> lock(async_mutex_);
                    if (open_worker_streams_ > 0u) {
                        --open_worker_streams_;
                    }
                    stream_counted_open = false;
                }
            }
            if (!stream.is_open()) {
                if (!core::open_file_for_read(dir_snap->rad_path, std::ios::binary, stream)) {
                    decode_res = std::unexpected(std::format(
                        "Cannot open RAD file '{}' for async page decode",
                        core::path_to_utf8(dir_snap->rad_path)));
                } else {
                    stream_gen = job_gen;
                    std::lock_guard<std::mutex> lock(async_mutex_);
                    ++open_worker_streams_;
                    stream_counted_open = true;
                }
            }
            if (stream.is_open()) {
                try {
                    decode_res = decode_rad_page_to_soa(
                        *dir_snap, page_id, stream, ws, staging_view(staging_slots_[slot_idx]));
                } catch (const std::exception& ex) {
                    decode_res = std::unexpected(std::format("RAD async page {} decode exception: {}", page_id, ex.what()));
                } catch (...) {
                    decode_res = std::unexpected(std::format("RAD async page {} decode unknown exception", page_id));
                }
            }

            {
                std::unique_lock<std::mutex> lock(async_mutex_);
                // If no more requests are queued (or we're stopping/stale), close the OS file handle
                // BEFORE marking the slot Ready so `!has_pending_uploads()` strictly guarantees zero open handles.
                if (worker_stop_ || job_gen != generation_ || pending_requests_.empty()) {
                    close_stream_under_lock(lock);
                }
                auto& st = staging_slots_[slot_idx];
                if (worker_stop_ || job_gen != generation_) {
                    st.state = StagingState::Free;
                    st.page_id = 0xFFFFFFFFu;
                    st.splat_count = 0u;
                    st.error.clear();
                    continue;
                }
                if (decode_res) {
                    st.splat_count = *decode_res;
                    st.error.clear();
                } else {
                    st.splat_count = 0u;
                    st.error = decode_res.error();
                }
                st.state = StagingState::Ready;
            }
        }

        if (stream.is_open()) {
            stream.close();
        }
        if (stream_counted_open) {
            std::lock_guard<std::mutex> lock(async_mutex_);
            if (open_worker_streams_ > 0u) {
                --open_worker_streams_;
            }
            stream_counted_open = false;
        }
    }

    void RadLodStreamer::detach_from_splat(core::SplatData& target_splat) noexcept {
        if (!active_means_.is_valid() || !target_splat.means_raw().is_valid()) {
            return;
        }
        // Only detach when target_splat holds zero-copy slice views into `active_*_`.
        if (target_splat.means_raw().data_ptr() != active_means_.data_ptr()) {
            return;
        }
        try {
            const std::uint32_t root_id = dir_.header.root_page_index;
            const auto rit = page_to_slot_.find(root_id);
            if (rit != page_to_slot_.end() && slots_[rit->second].splat_count > 0u && pool_means_.is_valid()) {
                const std::size_t n = slots_[rit->second].splat_count;
                const std::size_t row0 = static_cast<std::size_t>(rit->second) * pool_page_splats_;
                target_splat.means_raw() = pool_means_.slice(0, row0, row0 + n).clone();
                target_splat.sh0_raw() = pool_sh0_.slice(0, row0, row0 + n).clone();
                target_splat.scaling_raw() = pool_scales_.slice(0, row0, row0 + n).clone();
                target_splat.rotation_raw() = pool_rots_.slice(0, row0, row0 + n).clone();
                target_splat.opacity_raw() = pool_opacs_.slice(0, row0, row0 + n).clone();
            } else if (target_splat.size() > 0) {
                const std::size_t keep_n = std::min<std::size_t>(
                    static_cast<std::size_t>(target_splat.size()),
                    std::max<std::size_t>(1u, pool_page_splats_));
                target_splat.means_raw() = target_splat.means_raw().slice(0, 0, keep_n).clone();
                target_splat.sh0_raw() = target_splat.sh0_raw().slice(0, 0, keep_n).clone();
                target_splat.scaling_raw() = target_splat.scaling_raw().slice(0, 0, keep_n).clone();
                target_splat.rotation_raw() = target_splat.rotation_raw().slice(0, 0, keep_n).clone();
                target_splat.opacity_raw() = target_splat.opacity_raw().slice(0, 0, keep_n).clone();
            } else {
                target_splat.means_raw() = {};
                target_splat.sh0_raw() = {};
                target_splat.scaling_raw() = {};
                target_splat.rotation_raw() = {};
                target_splat.opacity_raw() = {};
            }
            target_splat.clear_deleted();
            target_splat.note_param_layout_changed();
        } catch (const std::exception& ex) {
            (void)ex;
            LOG_WARN("Failed cloning compact RAD fallback during pool detach ({}); clearing sliced tensors", ex.what());
            target_splat.means_raw() = {};
            target_splat.sh0_raw() = {};
            target_splat.scaling_raw() = {};
            target_splat.rotation_raw() = {};
            target_splat.opacity_raw() = {};
            target_splat.note_param_layout_changed();
        }
    }

    void RadLodStreamer::reset() {
        // 1. Stop & join all background decode workers FIRST so nothing touches staging_slots_ or dir_.
        stop_workers();

        if (rad_stream_.is_open()) {
            rad_stream_.close();
        }

        // 2. Drain any in-flight GPU H2D DMAs BEFORE destroying events and freeing pinned staging memory.
        for (auto& st : staging_slots_) {
            if (st.dma_done_event != nullptr) {
                if (st.state == StagingState::InFlightDma) {
                    (void)cudaEventSynchronize(st.dma_done_event);
                }
                (void)cudaEventDestroy(st.dma_done_event);
                st.dma_done_event = nullptr;
            }
        }
        staging_slots_.clear();

        if (pinned_dma_buf_ != nullptr) {
            (void)cudaFreeHost(pinned_dma_buf_);
            pinned_dma_buf_ = nullptr;
            pinned_dma_bytes_ = 0;
        }
        pool_means_ = {};
        pool_sh0_ = {};
        pool_scales_ = {};
        pool_rots_ = {};
        pool_opacs_ = {};
        active_means_ = {};
        active_sh0_ = {};
        active_scales_ = {};
        active_rots_ = {};
        active_opacs_ = {};
        slots_.clear();
        page_to_slot_.clear();
        failed_pages_.clear();
        lru_slots_.clear();
        last_cut_pages_.clear();
        dir_ = {};
        bound_file_size_ = 0;
        bound_write_time_ = {};
        has_bound_file_meta_ = false;
        has_pending_uploads_ = false;
        bound_ = false;
        pool_page_splats_ = 0;
        pool_slots_ = 0;
        sync_dma_cursor_ = 0;
        stats_ = {};
    }

    bool RadLodStreamer::is_bound_to(const std::filesystem::path& rad_path) const noexcept {
        if (!bound_ || !has_bound_file_meta_ || dir_.rad_path != rad_path) {
            return false;
        }
        try {
            std::error_code ec;
            const std::uint64_t fsize = core::native_fs::file_size(rad_path, ec);
            if (ec || fsize != bound_file_size_) {
                return false;
            }
            const auto mtime = core::native_fs::last_write_time(rad_path, ec);
            if (ec || mtime != bound_write_time_) {
                return false;
            }
            return true;
        } catch (...) {
            return false;
        }
    }

    std::expected<void, std::string> RadLodStreamer::bind(const std::filesystem::path& rad_path) {
        if (is_bound_to(rad_path)) {
            return {};
        }
        reset();
        std::error_code ec;
        const std::uint64_t fsize = core::native_fs::file_size(rad_path, ec);
        if (ec) {
            return std::unexpected(std::format("Cannot stat RAD file '{}': {}", core::path_to_utf8(rad_path), ec.message()));
        }
        const auto mtime = core::native_fs::last_write_time(rad_path, ec);
        if (ec) {
            return std::unexpected(std::format("Cannot query RAD write time '{}': {}", core::path_to_utf8(rad_path), ec.message()));
        }
        auto dir_res = read_rad_directory(rad_path);
        if (!dir_res) {
            return std::unexpected(dir_res.error());
        }
        dir_ = std::move(*dir_res);
        stats_.total_pages = dir_.header.num_pages;
        if (auto alloc_res = ensure_pool_allocated(dir_.header.page_splats); !alloc_res) {
            reset();
            return std::unexpected(alloc_res.error());
        }
        bound_file_size_ = fsize;
        bound_write_time_ = mtime;
        has_bound_file_meta_ = true;
        bound_ = true;
        if (cfg_.async_decode) {
            try {
                start_workers();
            } catch (const std::exception& ex) {
                reset();
                return std::unexpected(std::format("Failed starting RAD async decode workers: {}", ex.what()));
            }
        }
        return {};
    }

    std::expected<void, std::string> RadLodStreamer::ensure_pool_allocated(const std::uint32_t page_splats) {
        const std::uint32_t want_slots = std::min<std::uint32_t>(
            cfg_.max_resident_pages, std::max<std::uint32_t>(1u, dir_.header.num_pages));
        pool_page_splats_ = page_splats;
        pool_slots_ = want_slots;

        const std::size_t cap_splats = static_cast<std::size_t>(pool_slots_) * pool_page_splats_;
        try {
            pool_means_ = core::Tensor::empty({cap_splats, 3u}, core::Device::CUDA, core::DataType::Float32);
            pool_sh0_ = core::Tensor::empty({cap_splats, 1u, 3u}, core::Device::CUDA, core::DataType::Float32);
            pool_scales_ = core::Tensor::empty({cap_splats, 3u}, core::Device::CUDA, core::DataType::Float32);
            pool_rots_ = core::Tensor::empty({cap_splats, 4u}, core::Device::CUDA, core::DataType::Float32);
            pool_opacs_ = core::Tensor::empty({cap_splats, 1u}, core::Device::CUDA, core::DataType::Float32);

            active_means_ = core::Tensor::empty({cap_splats, 3u}, core::Device::CUDA, core::DataType::Float32);
            active_sh0_ = core::Tensor::empty({cap_splats, 1u, 3u}, core::Device::CUDA, core::DataType::Float32);
            active_scales_ = core::Tensor::empty({cap_splats, 3u}, core::Device::CUDA, core::DataType::Float32);
            active_rots_ = core::Tensor::empty({cap_splats, 4u}, core::Device::CUDA, core::DataType::Float32);
            active_opacs_ = core::Tensor::empty({cap_splats, 1u}, core::Device::CUDA, core::DataType::Float32);
        } catch (const std::exception& ex) {
            reset();
            return std::unexpected(std::format("CUDA VRAM allocation failed for RAD page pool: {}", ex.what()));
        }
        if (!pool_means_.is_valid() || !pool_sh0_.is_valid() || !pool_scales_.is_valid() ||
            !pool_rots_.is_valid() || !pool_opacs_.is_valid() ||
            !active_means_.is_valid() || !active_sh0_.is_valid() || !active_scales_.is_valid() ||
            !active_rots_.is_valid() || !active_opacs_.is_valid()) {
            reset();
            return std::unexpected("CUDA VRAM allocation returned invalid tensor for RAD page pool");
        }

        // Multi-slot pinned host SoA staging ring (up to 12 slots, capped strictly <= 64 MiB).
        const std::size_t slot_floats = static_cast<std::size_t>(pool_page_splats_) * 14u;
        const std::size_t slot_bytes = slot_floats * sizeof(float);
        const std::uint32_t budget_slots =
            (slot_bytes > 0u)
                ? static_cast<std::uint32_t>(std::max<std::size_t>(1u, kMaxPinnedStagingBytes / slot_bytes))
                : 1u;
        const std::uint32_t staging_count = std::min<std::uint32_t>(
            {kMaxStagingSlots, budget_slots, std::max<std::uint32_t>(4u, pool_slots_)});
        pinned_dma_bytes_ = static_cast<std::size_t>(staging_count) * slot_bytes;
        if (const cudaError_t err = cudaHostAlloc(&pinned_dma_buf_, pinned_dma_bytes_, cudaHostAllocDefault);
            err != cudaSuccess) {
            pinned_dma_buf_ = nullptr;
            pinned_dma_bytes_ = 0;
            reset();
            return std::unexpected(std::format("cudaHostAlloc failed for RAD DMA staging ring: {}", cudaGetErrorString(err)));
        }

        staging_slots_.resize(staging_count);
        auto* const ring_base = static_cast<float*>(pinned_dma_buf_);
        for (std::uint32_t s = 0; s < staging_count; ++s) {
            auto& st = staging_slots_[s];
            st.host_base = ring_base + static_cast<std::size_t>(s) * slot_floats;
            st.state = StagingState::Free;
            st.generation = generation_;
            st.page_id = 0xFFFFFFFFu;
            st.splat_count = 0u;
            st.error.clear();
            if (const cudaError_t err = cudaEventCreateWithFlags(&st.dma_done_event, cudaEventDisableTiming);
                err != cudaSuccess) {
                st.dma_done_event = nullptr;
                reset();
                return std::unexpected(std::format("cudaEventCreateWithFlags failed for RAD staging ring: {}", cudaGetErrorString(err)));
            }
        }
        sync_dma_cursor_ = 0u;

        slots_.resize(pool_slots_);
        lru_slots_.clear();
        for (std::uint32_t s = 0; s < pool_slots_; ++s) {
            slots_[s].page_id = 0xFFFFFFFFu;
            slots_[s].splat_count = 0;
            lru_slots_.push_back(s);
            slots_[s].lru_it = std::prev(lru_slots_.end());
        }

        // Pool + active buffers = 2 * cap_splats * 56 B.
        stats_.vram_pool_bytes = 2u * cap_splats * 14u * sizeof(float);
        stats_.pinned_dma_bytes = pinned_dma_bytes_;
        return {};
    }

    void RadLodStreamer::sync_pool_stream(const cudaStream_t stream) {
        if (!pool_means_.is_valid()) {
            return;
        }
        if (pool_means_.stream() != stream) {
            core::waitForCUDAStream(stream, pool_means_.stream());
            pool_means_.set_stream(stream);
            pool_sh0_.set_stream(stream);
            pool_scales_.set_stream(stream);
            pool_rots_.set_stream(stream);
            pool_opacs_.set_stream(stream);
        }
        if (active_means_.is_valid() && active_means_.stream() != stream) {
            core::waitForCUDAStream(stream, active_means_.stream());
            active_means_.set_stream(stream);
            active_sh0_.set_stream(stream);
            active_scales_.set_stream(stream);
            active_rots_.set_stream(stream);
            active_opacs_.set_stream(stream);
        }
    }

    std::expected<bool, std::string> RadLodStreamer::reap_completed_dmas() {
        // Snapshot InFlightDma indices under async_mutex_ so reading `.state` never races
        // with workers transitioning other slots (Free <-> Decoding <-> Ready).
        std::vector<std::uint32_t> in_flight;
        {
            std::lock_guard<std::mutex> lock(async_mutex_);
            in_flight.reserve(staging_slots_.size());
            for (std::uint32_t s = 0; s < static_cast<std::uint32_t>(staging_slots_.size()); ++s) {
                if (staging_slots_[s].state == StagingState::InFlightDma) {
                    in_flight.push_back(s);
                }
            }
        }
        if (in_flight.empty()) {
            return false;
        }
        std::vector<std::uint32_t> completed;
        completed.reserve(in_flight.size());
        for (const std::uint32_t s : in_flight) {
            const cudaError_t q = cudaEventQuery(staging_slots_[s].dma_done_event);
            if (q == cudaSuccess) {
                completed.push_back(s);
            } else if (q != cudaErrorNotReady) {
                return std::unexpected(std::format(
                    "RAD staging DMA cudaEventQuery failed: {}", cudaGetErrorString(q)));
            }
        }
        if (completed.empty()) {
            return false;
        }
        {
            std::lock_guard<std::mutex> lock(async_mutex_);
            for (const std::uint32_t s : completed) {
                auto& st = staging_slots_[s];
                st.state = StagingState::Free;
                st.page_id = 0xFFFFFFFFu;
                st.splat_count = 0u;
                st.error.clear();
            }
        }
        if (cfg_.async_decode) {
            worker_cv_.notify_all();
        }
        return true;
    }

    std::expected<std::uint32_t, std::string> RadLodStreamer::acquire_sync_staging_slot() {
        const std::uint32_t count = static_cast<std::uint32_t>(staging_slots_.size());
        for (std::uint32_t k = 0; k < count; ++k) {
            const std::uint32_t idx = (sync_dma_cursor_ + k) % count;
            if (staging_slots_[idx].state == StagingState::Free) {
                sync_dma_cursor_ = (idx + 1u) % count;
                return idx;
            }
        }
        if (auto reaped = reap_completed_dmas(); !reaped) {
            return std::unexpected(reaped.error());
        }
        for (std::uint32_t k = 0; k < count; ++k) {
            const std::uint32_t idx = (sync_dma_cursor_ + k) % count;
            if (staging_slots_[idx].state == StagingState::Free) {
                sync_dma_cursor_ = (idx + 1u) % count;
                return idx;
            }
        }
        // All staging slots are still in-flight on GPU (e.g. tight headless sync test loop):
        // synchronize ONLY the oldest in-flight staging slot event, never the entire stream.
        const std::uint32_t idx = sync_dma_cursor_ % count;
        sync_dma_cursor_ = (idx + 1u) % count;
        if (const cudaError_t err = cudaEventSynchronize(staging_slots_[idx].dma_done_event); err != cudaSuccess) {
            return std::unexpected(std::format("RAD staging cudaEventSynchronize failed: {}", cudaGetErrorString(err)));
        }
        staging_slots_[idx].state = StagingState::Free;
        staging_slots_[idx].page_id = 0xFFFFFFFFu;
        staging_slots_[idx].splat_count = 0u;
        return idx;
    }

    std::expected<void, std::string> RadLodStreamer::launch_staging_dma_to_slot(
        const std::uint32_t staging_idx,
        const std::uint32_t vram_slot,
        const std::uint32_t n,
        const cudaStream_t stream) {
        if (n == 0u) {
            return {};
        }
        const RadSoaPageView src = staging_view(staging_slots_[staging_idx]);
        bool any_enqueued = false;
        auto check_copy = [&](const cudaError_t err, const char* what) -> std::expected<void, std::string> {
            if (err != cudaSuccess) {
                if (any_enqueued) {
                    (void)cudaStreamSynchronize(stream);
                }
                return std::unexpected(std::format("RAD H2D {} cudaMemcpyAsync failed: {}", what, cudaGetErrorString(err)));
            }
            any_enqueued = true;
            return {};
        };

        const std::size_t dst_row = static_cast<std::size_t>(vram_slot) * pool_page_splats_;
        if (auto c = check_copy(cudaMemcpyAsync(pool_means_.ptr<float>() + dst_row * 3u, src.means, static_cast<std::size_t>(n) * 3u * sizeof(float), cudaMemcpyHostToDevice, stream), "means"); !c) return std::unexpected(c.error());
        if (auto c = check_copy(cudaMemcpyAsync(pool_sh0_.ptr<float>() + dst_row * 3u, src.sh0, static_cast<std::size_t>(n) * 3u * sizeof(float), cudaMemcpyHostToDevice, stream), "sh0"); !c) return std::unexpected(c.error());
        if (auto c = check_copy(cudaMemcpyAsync(pool_scales_.ptr<float>() + dst_row * 3u, src.scales, static_cast<std::size_t>(n) * 3u * sizeof(float), cudaMemcpyHostToDevice, stream), "scales"); !c) return std::unexpected(c.error());
        if (auto c = check_copy(cudaMemcpyAsync(pool_rots_.ptr<float>() + dst_row * 4u, src.rots, static_cast<std::size_t>(n) * 4u * sizeof(float), cudaMemcpyHostToDevice, stream), "rots"); !c) return std::unexpected(c.error());
        if (auto c = check_copy(cudaMemcpyAsync(pool_opacs_.ptr<float>() + dst_row, src.opacs, static_cast<std::size_t>(n) * sizeof(float), cudaMemcpyHostToDevice, stream), "opacs"); !c) return std::unexpected(c.error());
        if (const cudaError_t err = cudaEventRecord(staging_slots_[staging_idx].dma_done_event, stream); err != cudaSuccess) {
            (void)cudaStreamSynchronize(stream);
            return std::unexpected(std::format("RAD staging cudaEventRecord failed: {}", cudaGetErrorString(err)));
        }
        return {};
    }

    std::expected<std::uint32_t, std::string> RadLodStreamer::upload_page_sync_to_slot(
        const std::uint32_t page_id,
        const std::uint32_t slot,
        const cudaStream_t stream) {
        if (!rad_stream_.is_open()) {
            if (!core::open_file_for_read(dir_.rad_path, std::ios::binary, rad_stream_)) {
                return std::unexpected("Cannot open RAD file for page upload");
            }
        }
        auto s_res = acquire_sync_staging_slot();
        if (!s_res) {
            return std::unexpected(s_res.error());
        }
        const std::uint32_t staging_idx = *s_res;
        auto n_res = decode_rad_page_to_soa(
            dir_, page_id, rad_stream_, sync_ws_, staging_view(staging_slots_[staging_idx]));
        if (!n_res) {
            return std::unexpected(n_res.error());
        }
        const std::uint32_t n = *n_res;
        if (n == 0u) {
            return 0u;
        }
        if (auto dma = launch_staging_dma_to_slot(staging_idx, slot, n, stream); !dma) {
            return std::unexpected(dma.error());
        }
        staging_slots_[staging_idx].state = StagingState::InFlightDma;
        staging_slots_[staging_idx].page_id = page_id;
        staging_slots_[staging_idx].splat_count = n;
        return n;
    }

    std::expected<void, std::string> RadLodStreamer::compact_cut_to_splat(
        core::SplatData& target_splat,
        const std::vector<std::uint32_t>& cut_pages,
        const cudaStream_t stream) {
        auto check_d2d = [](const cudaError_t err, const char* what) -> std::expected<void, std::string> {
            if (err != cudaSuccess) {
                return std::unexpected(std::format("RAD D2D {} cudaMemcpyAsync failed: {}", what, cudaGetErrorString(err)));
            }
            return {};
        };

        std::size_t total_active = 0;
        for (const std::uint32_t pid : cut_pages) {
            const auto it = page_to_slot_.find(pid);
            if (it == page_to_slot_.end()) {
                continue;
            }
            const std::uint32_t slot = it->second;
            const std::uint32_t n = slots_[slot].splat_count;
            if (n == 0u) {
                continue;
            }
            const std::size_t src_row = static_cast<std::size_t>(slot) * pool_page_splats_;
            if (auto c = check_d2d(cudaMemcpyAsync(active_means_.ptr<float>() + total_active * 3u,
                                                   pool_means_.ptr<float>() + src_row * 3u,
                                                   static_cast<std::size_t>(n) * 3u * sizeof(float), cudaMemcpyDeviceToDevice, stream),
                                   "means");
                !c) return std::unexpected(c.error());
            if (auto c = check_d2d(cudaMemcpyAsync(active_sh0_.ptr<float>() + total_active * 3u,
                                                   pool_sh0_.ptr<float>() + src_row * 3u,
                                                   static_cast<std::size_t>(n) * 3u * sizeof(float), cudaMemcpyDeviceToDevice, stream),
                                   "sh0");
                !c) return std::unexpected(c.error());
            if (auto c = check_d2d(cudaMemcpyAsync(active_scales_.ptr<float>() + total_active * 3u,
                                                   pool_scales_.ptr<float>() + src_row * 3u,
                                                   static_cast<std::size_t>(n) * 3u * sizeof(float), cudaMemcpyDeviceToDevice, stream),
                                   "scales");
                !c) return std::unexpected(c.error());
            if (auto c = check_d2d(cudaMemcpyAsync(active_rots_.ptr<float>() + total_active * 4u,
                                                   pool_rots_.ptr<float>() + src_row * 4u,
                                                   static_cast<std::size_t>(n) * 4u * sizeof(float), cudaMemcpyDeviceToDevice, stream),
                                   "rots");
                !c) return std::unexpected(c.error());
            if (auto c = check_d2d(cudaMemcpyAsync(active_opacs_.ptr<float>() + total_active,
                                                   pool_opacs_.ptr<float>() + src_row,
                                                   static_cast<std::size_t>(n) * sizeof(float), cudaMemcpyDeviceToDevice, stream),
                                   "opacs");
                !c) return std::unexpected(c.error());
            total_active += n;
        }
        if (total_active == 0u) {
            return {};
        }

        auto m = active_means_.slice(0, 0, total_active);
        auto sh0 = active_sh0_.slice(0, 0, total_active);
        auto sc = active_scales_.slice(0, 0, total_active);
        auto rot = active_rots_.slice(0, 0, total_active);
        auto op = active_opacs_.slice(0, 0, total_active);
        m.set_stream(stream);
        sh0.set_stream(stream);
        sc.set_stream(stream);
        rot.set_stream(stream);
        op.set_stream(stream);

        target_splat.means_raw() = std::move(m);
        target_splat.sh0_raw() = std::move(sh0);
        target_splat.scaling_raw() = std::move(sc);
        target_splat.rotation_raw() = std::move(rot);
        target_splat.opacity_raw() = std::move(op);
        target_splat.clear_deleted();
        target_splat.shN_raw() = {};
        target_splat.set_active_sh_degree(0);
        target_splat.set_max_sh_degree(0);
        target_splat.clear_spherical_beta();
        target_splat.set_active_trainable_count(0);
        target_splat.note_param_layout_changed();
        stats_.active_splats = total_active;
        return {};
    }

    std::expected<bool, std::string> RadLodStreamer::update_for_view(
        core::SplatData& target_splat,
        const glm::dvec3& cam_pos,
        const glm::dvec3& cam_fwd,
        const float focal_px,
        const float cos_half_fov,
        const cudaStream_t stream,
        const RadViewFrustum* const frustum) {
        has_pending_uploads_ = false;
        if (!bound_ || dir_.pages.empty()) {
            return false;
        }
        sync_pool_stream(stream);
        if (auto reaped = reap_completed_dmas(); !reaped) {
            return std::unexpected(reaped.error());
        }

        const std::uint32_t root_id = dir_.header.root_page_index;
        // Reserve 1 slot for pinned Chunk 0 whenever pool_slots_ > 1 so the fallback root is never evicted.
        const std::size_t max_cut_pages = (pool_slots_ > 1u) ? (pool_slots_ - 1u) : 1u;

        auto page_visible = [&](const RadPageHeader& hdr) noexcept -> bool {
            if (frustum != nullptr) {
                return page_in_frustum(cam_pos, cam_fwd, *frustum, hdr);
            }
            return page_in_view_cone(cam_pos, cam_fwd, cos_half_fov, hdr);
        };

        // Memoized per-frame visibility & subtree-residency queries.
        // - `is_all_renderable(pid)`: `pid` itself is resident, OR all of its visible children are recursively renderable.
        // - `has_any_res_desc(pid)`: at least one visible descendant of `pid` is currently resident in VRAM.
        // Recognizing evicted ancestors of already-resident subtrees avoids collapsing sharp regions back to coarse
        // fog when either refining deeper (stationary) or bringing 1 new peripheral sibling into view (moving).
        std::unordered_map<std::uint32_t, std::vector<std::uint32_t>> visible_children_cache;
        auto get_visible_children = [&](const std::uint32_t pid) -> const std::vector<std::uint32_t>& {
            auto [it, inserted] = visible_children_cache.try_emplace(pid);
            if (inserted) {
                const auto& p = dir_.pages[pid];
                if (p.child_count > 0u && p.first_child_page != 0xFFFFFFFFu) {
                    it->second.reserve(p.child_count);
                    for (std::uint32_t k = 0; k < p.child_count; ++k) {
                        const std::uint32_t child_id = p.first_child_page + k;
                        if (child_id < dir_.pages.size() && page_visible(dir_.pages[child_id])) {
                            it->second.push_back(child_id);
                        }
                    }
                }
            }
            return it->second;
        };

        std::vector<std::int8_t> all_rend_memo(dir_.pages.size(), -1);
        auto is_all_renderable = [&](auto&& self, const std::uint32_t pid) -> bool {
            if (pid >= dir_.pages.size()) {
                return false;
            }
            if (all_rend_memo[pid] >= 0) {
                return all_rend_memo[pid] != 0;
            }
            if (page_to_slot_.contains(pid)) {
                all_rend_memo[pid] = 1;
                return true;
            }
            const auto& vis = get_visible_children(pid);
            if (vis.empty()) {
                all_rend_memo[pid] = 0;
                return false;
            }
            for (const std::uint32_t cid : vis) {
                if (!self(self, cid)) {
                    all_rend_memo[pid] = 0;
                    return false;
                }
            }
            all_rend_memo[pid] = 1;
            return true;
        };

        std::vector<std::int8_t> any_desc_memo(dir_.pages.size(), -1);
        auto has_any_res_desc = [&](auto&& self, const std::uint32_t pid) -> bool {
            if (pid >= dir_.pages.size()) {
                return false;
            }
            if (any_desc_memo[pid] >= 0) {
                return any_desc_memo[pid] != 0;
            }
            const auto& vis = get_visible_children(pid);
            for (const std::uint32_t cid : vis) {
                if (page_to_slot_.contains(cid) || self(self, cid)) {
                    any_desc_memo[pid] = 1;
                    return true;
                }
            }
            any_desc_memo[pid] = 0;
            return false;
        };

        // Top-down view-dependent LoD cut selection (counting ONLY frustum-visible children against budget).
        std::vector<std::uint32_t> desired_cut;
        desired_cut.reserve(max_cut_pages);
        desired_cut.push_back(root_id);

        std::unordered_map<std::uint32_t, std::vector<std::uint32_t>> expanded_children;
        std::unordered_set<std::uint32_t> frontier_ready;
        if (page_to_slot_.contains(root_id) || has_any_res_desc(has_any_res_desc, root_id)) {
            frontier_ready.insert(root_id);
        }
        std::size_t pending_parent_pins = 0u;
        std::vector<std::uint32_t> best_visible;
        bool best_all_vis_directly_resident = false;
        bool best_cull_empty = false;
        bool has_unexpanded_refinable = false;

        auto page_priority_score = [&](const std::uint32_t pid) noexcept -> double {
            const auto& p = dir_.pages[pid];
            const double dist = std::max(0.25, dist_to_page_box(cam_pos, p));
            const double err_px =
                (static_cast<double>(p.geometric_error_m) * static_cast<double>(focal_px)) / dist;
            return err_px * center_priority_boost(cam_pos, cam_fwd, p);
        };

        for (;;) {
            std::size_t best_idx = desired_cut.size();
            double best_score = static_cast<double>(cfg_.target_pixel_error);
            best_visible.clear();
            best_all_vis_directly_resident = false;
            best_cull_empty = false;

            for (std::size_t i = 0; i < desired_cut.size(); ++i) {
                const std::uint32_t pid = desired_cut[i];
                const auto& p = dir_.pages[pid];
                if (p.child_count == 0u || p.first_child_page == 0xFFFFFFFFu) {
                    continue;
                }
                const auto& vis = get_visible_children(pid);
                if (vis.empty()) {
                    // Internal node whose union AABB clipped the frustum only in dead space between children:
                    // drop it from desired_cut so giant coarse upper pages never leak into the render cut.
                    if (pid != root_id && desired_cut.size() > 1u) {
                        best_idx = i;
                        best_visible.clear();
                        best_cull_empty = true;
                        break;
                    }
                    continue;
                }

                const double dist = std::max(0.25, dist_to_page_box(cam_pos, p));
                const double err_px =
                    (static_cast<double>(p.geometric_error_m) * static_cast<double>(focal_px)) / dist;
                if (err_px <= static_cast<double>(cfg_.target_pixel_error)) {
                    continue;
                }

                const bool pid_resident = page_to_slot_.contains(pid);
                bool all_vis_renderable = true;
                bool all_vis_directly_resident = true;
                for (const std::uint32_t cid : vis) {
                    if (!page_to_slot_.contains(cid)) {
                        all_vis_directly_resident = false;
                    }
                    if (!is_all_renderable(is_all_renderable, cid)) {
                        all_vis_renderable = false;
                    }
                }
                const bool any_res_desc = has_any_res_desc(has_any_res_desc, pid);
                const bool is_unroll_evicted = (!pid_resident && (all_vis_renderable || any_res_desc));

                // Account for fallback pins whenever ANY visible child is not directly resident in `page_to_slot_`,
                // guaranteeing `|desired_set U pinned_ancestors| <= pool_slots_` strictly even if a child whose
                // descendants are resident stops expanding and pins `pid`.
                const std::size_t extra_pin = (pid_resident && !all_vis_directly_resident && pid != root_id) ? 1u : 0u;
                const std::size_t next_cut_size = desired_cut.size() - 1u + vis.size();
                if (next_cut_size + pending_parent_pins + extra_pin > max_cut_pages) {
                    // If blocked only by temporary in-flight parent pins, keep pumping so next frame refines it.
                    if (pending_parent_pins > 0u && next_cut_size + extra_pin <= max_cut_pages) {
                        has_unexpanded_refinable = true;
                    }
                    continue;
                }
                if (!is_unroll_evicted && !frontier_ready.contains(pid)) {
                    has_unexpanded_refinable = true;
                    continue;
                }

                // Pure screen-space error priority with foveated center-of-screen weighting and a mild 15%
                // resident hysteresis so fine peripheral leaves never starve coarse/center pages.
                const double score =
                    page_priority_score(pid) * (all_vis_renderable ? 1.15 : 1.0);
                if (score > best_score) {
                    best_score = score;
                    best_idx = i;
                    best_visible = vis;
                    best_all_vis_directly_resident = all_vis_directly_resident;
                }
            }
            if (best_idx >= desired_cut.size()) {
                break;
            }
            const std::uint32_t parent_id = desired_cut[best_idx];
            desired_cut.erase(desired_cut.begin() + static_cast<std::ptrdiff_t>(best_idx));
            if (best_cull_empty) {
                expanded_children.emplace(parent_id, std::vector<std::uint32_t>{});
                continue;
            }
            if (page_to_slot_.contains(parent_id) && !best_all_vis_directly_resident && parent_id != root_id) {
                ++pending_parent_pins;
            }
            for (const std::uint32_t child_id : best_visible) {
                desired_cut.push_back(child_id);
                // Independent per-child frontier readiness: never let 1 newly-visible peripheral sibling
                // freeze already-resident siblings elsewhere in the scene.
                if (is_all_renderable(is_all_renderable, child_id) ||
                    has_any_res_desc(has_any_res_desc, child_id)) {
                    frontier_ready.insert(child_id);
                }
            }
            expanded_children.emplace(parent_id, best_visible);
        }

        auto touch_slot = [&](const std::uint32_t slot) noexcept {
            lru_slots_.splice(lru_slots_.begin(), lru_slots_, slots_[slot].lru_it);
            slots_[slot].lru_it = lru_slots_.begin();
        };

        // Pin Chunk 0 + all desired_cut pages + the nearest resident fallback ancestor for each missing cut page.
        std::unordered_set<std::uint32_t> desired_set(desired_cut.begin(), desired_cut.end());
        std::unordered_set<std::uint32_t> pinned_ancestors;
        pinned_ancestors.insert(root_id);
        if (const auto rit = page_to_slot_.find(root_id); rit != page_to_slot_.end()) {
            touch_slot(rit->second);
        }

        std::vector<std::uint32_t> missing_cut;
        for (const std::uint32_t pid : desired_cut) {
            if (const auto it = page_to_slot_.find(pid); it != page_to_slot_.end()) {
                ++stats_.cache_hits;
                touch_slot(it->second);
            } else {
                ++stats_.cache_misses;
                missing_cut.push_back(pid);
                std::uint32_t anc = dir_.pages[pid].parent_page;
                std::size_t guard_hops = 0;
                while (anc != 0xFFFFFFFFu && guard_hops++ < dir_.pages.size()) {
                    if (const auto ait = page_to_slot_.find(anc); ait != page_to_slot_.end()) {
                        pinned_ancestors.insert(anc);
                        touch_slot(ait->second);
                        break; // Only the nearest resident ancestor is used as fallback by emit_cut().
                    }
                    anc = dir_.pages[anc].parent_page;
                }
            }
        }

        // Order missing uploads: Chunk 0 first (if not yet resident), then highest screen-space error / center priority.
        std::sort(missing_cut.begin(), missing_cut.end(), [&](const std::uint32_t a, const std::uint32_t b) {
            const double sa = page_priority_score(a);
            const double sb = page_priority_score(b);
            if (sa != sb) {
                return sa > sb;
            }
            return a < b;
        });

        std::vector<std::uint32_t> missing_pages;
        missing_pages.reserve(missing_cut.size() + 1u);
        if (!page_to_slot_.contains(root_id) && !desired_set.contains(root_id)) {
            missing_pages.push_back(root_id);
        }
        for (const std::uint32_t pid : missing_cut) {
            missing_pages.push_back(pid);
        }

        std::unordered_set<std::uint32_t> needed_set = desired_set;
        needed_set.insert(pinned_ancestors.begin(), pinned_ancestors.end());

        auto release_satisfied_parent = [&](const std::uint32_t pid) {
            const std::uint32_t par = dir_.pages[pid].parent_page;
            if (par != 0xFFFFFFFFu && par != root_id && !desired_set.contains(par)) {
                if (const auto exp_it = expanded_children.find(par); exp_it != expanded_children.end()) {
                    bool all_kids_resident = true;
                    for (const std::uint32_t cid : exp_it->second) {
                        if (!page_to_slot_.contains(cid)) {
                            all_kids_resident = false;
                            break;
                        }
                    }
                    if (all_kids_resident) {
                        pinned_ancestors.erase(par);
                        needed_set.erase(par);
                    }
                }
            }
        };

        auto pick_victim_slot = [&]() -> std::uint32_t {
            for (auto rit = lru_slots_.rbegin(); rit != lru_slots_.rend(); ++rit) {
                const std::uint32_t cand = *rit;
                const std::uint32_t occ = slots_[cand].page_id;
                if (occ == 0xFFFFFFFFu || !needed_set.contains(occ)) {
                    return cand;
                }
            }
            return 0xFFFFFFFFu;
        };

        std::uint32_t uploaded = 0;
        if (cfg_.async_decode) {
            // Asynchronous mode: NEVER touch disk or Zstd on the render thread.
            // 1. Snapshot Ready staging slots produced by background decode workers.
            std::vector<std::uint32_t> ready_indices;
            std::uint64_t cur_gen = 0;
            {
                std::lock_guard<std::mutex> lock(async_mutex_);
                cur_gen = generation_;
                ready_indices.reserve(staging_slots_.size());
                for (std::uint32_t s = 0; s < static_cast<std::uint32_t>(staging_slots_.size()); ++s) {
                    if (staging_slots_[s].state == StagingState::Ready) {
                        ready_indices.push_back(s);
                    }
                }
            }

            std::vector<std::uint32_t> recycled_slots;
            std::vector<std::uint32_t> upload_candidates;
            recycled_slots.reserve(ready_indices.size());
            upload_candidates.reserve(ready_indices.size());

            for (const std::uint32_t s : ready_indices) {
                const auto& st = staging_slots_[s];
                if (st.generation != cur_gen) {
                    recycled_slots.push_back(s);
                    continue;
                }
                if (!st.error.empty()) {
                    LOG_WARN("RAD async page {} decode failed: {}", st.page_id, st.error);
                    failed_pages_.insert(st.page_id);
                    recycled_slots.push_back(s);
                    continue;
                }
                if (page_to_slot_.contains(st.page_id) ||
                    (!needed_set.contains(st.page_id) && st.page_id != root_id)) {
                    recycled_slots.push_back(s);
                    continue;
                }
                upload_candidates.push_back(s);
            }

            std::sort(upload_candidates.begin(), upload_candidates.end(), [&](const std::uint32_t sa, const std::uint32_t sb) {
                const std::uint32_t a = staging_slots_[sa].page_id;
                const std::uint32_t b = staging_slots_[sb].page_id;
                if (a == root_id && b != root_id) {
                    return true;
                }
                if (b == root_id && a != root_id) {
                    return false;
                }
                const double score_a = page_priority_score(a);
                const double score_b = page_priority_score(b);
                if (score_a != score_b) {
                    return score_a > score_b;
                }
                return a < b;
            });

            std::vector<std::pair<std::uint32_t, bool>> uploaded_slots; // (staging_idx, has_dma)
            uploaded_slots.reserve(upload_candidates.size());
            bool blocked_by_vram_pool = false;
            std::size_t cand_pos = 0u;
            for (; cand_pos < upload_candidates.size(); ++cand_pos) {
                if (uploaded >= cfg_.max_uploads_per_frame) {
                    break;
                }
                const std::uint32_t s = upload_candidates[cand_pos];
                const std::uint32_t pid = staging_slots_[s].page_id;
                const std::uint32_t n = staging_slots_[s].splat_count;
                const std::uint32_t victim_slot = pick_victim_slot();
                if (victim_slot == 0xFFFFFFFFu) {
                    blocked_by_vram_pool = true;
                    break;
                }
                if (slots_[victim_slot].page_id != 0xFFFFFFFFu) {
                    page_to_slot_.erase(slots_[victim_slot].page_id);
                    ++stats_.evictions;
                    slots_[victim_slot].page_id = 0xFFFFFFFFu;
                    slots_[victim_slot].splat_count = 0u;
                }
                if (auto dma = launch_staging_dma_to_slot(s, victim_slot, n, stream); !dma) {
                    // Clean up state transitions already applied before returning error.
                    {
                        std::lock_guard<std::mutex> lock(async_mutex_);
                        for (const std::uint32_t rs : recycled_slots) {
                            if (staging_slots_[rs].generation == generation_) {
                                in_flight_pages_.erase(staging_slots_[rs].page_id);
                            }
                            staging_slots_[rs].state = StagingState::Free;
                            staging_slots_[rs].page_id = 0xFFFFFFFFu;
                            staging_slots_[rs].splat_count = 0u;
                            staging_slots_[rs].error.clear();
                        }
                        for (const auto& [us, has_dma] : uploaded_slots) {
                            in_flight_pages_.erase(staging_slots_[us].page_id);
                            staging_slots_[us].state = has_dma ? StagingState::InFlightDma : StagingState::Free;
                            if (!has_dma) {
                                staging_slots_[us].page_id = 0xFFFFFFFFu;
                                staging_slots_[us].splat_count = 0u;
                                staging_slots_[us].error.clear();
                            }
                        }
                        in_flight_pages_.erase(pid);
                        staging_slots_[s].state = StagingState::Free;
                        staging_slots_[s].page_id = 0xFFFFFFFFu;
                        staging_slots_[s].splat_count = 0u;
                        staging_slots_[s].error.clear();
                    }
                    worker_cv_.notify_all();
                    stats_.resident_pages = static_cast<std::uint32_t>(page_to_slot_.size());
                    return std::unexpected(dma.error());
                }
                slots_[victim_slot].page_id = pid;
                slots_[victim_slot].splat_count = n;
                page_to_slot_[pid] = victim_slot;
                touch_slot(victim_slot);
                ++uploaded;
                uploaded_slots.emplace_back(s, n > 0u);
                release_satisfied_parent(pid);
            }

            // If VRAM pool pin pressure prevented consuming a candidate, recycle leftover Ready slots
            // so background workers can never starve waiting for a Free staging slot.
            if (blocked_by_vram_pool) {
                for (; cand_pos < upload_candidates.size(); ++cand_pos) {
                    recycled_slots.push_back(upload_candidates[cand_pos]);
                }
            }

            // 2. Commit staging transitions & publish fresh priority-ordered pending requests.
            bool have_requests = false;
            bool any_decoding_or_ready = false;
            bool have_open_streams = false;
            bool notify_workers = false;
            {
                std::lock_guard<std::mutex> lock(async_mutex_);
                for (const std::uint32_t rs : recycled_slots) {
                    auto& st = staging_slots_[rs];
                    if (st.generation == generation_) {
                        in_flight_pages_.erase(st.page_id);
                    }
                    st.state = StagingState::Free;
                    st.page_id = 0xFFFFFFFFu;
                    st.splat_count = 0u;
                    st.error.clear();
                    notify_workers = true;
                }
                for (const auto& [us, has_dma] : uploaded_slots) {
                    auto& st = staging_slots_[us];
                    in_flight_pages_.erase(st.page_id);
                    if (has_dma) {
                        st.state = StagingState::InFlightDma;
                    } else {
                        st.state = StagingState::Free;
                        st.page_id = 0xFFFFFFFFu;
                        st.splat_count = 0u;
                        st.error.clear();
                        notify_workers = true;
                    }
                }

                // Defensive anti-livelock guard: never re-enqueue pages if the VRAM pool has zero
                // evictable slots available right now.
                const bool pool_can_accept = !blocked_by_vram_pool && (pick_victim_slot() != 0xFFFFFFFFu);
                pending_requests_.clear();
                if (pool_can_accept) {
                    for (const std::uint32_t pid : missing_pages) {
                        if (!page_to_slot_.contains(pid) &&
                            !in_flight_pages_.contains(pid) &&
                            !failed_pages_.contains(pid)) {
                            pending_requests_.push_back(pid);
                        }
                    }
                }
                have_requests = !pending_requests_.empty();
                if (have_requests) {
                    notify_workers = true;
                }
                for (const auto& st : staging_slots_) {
                    if (st.state == StagingState::Decoding || st.state == StagingState::Ready) {
                        any_decoding_or_ready = true;
                        break;
                    }
                }
                have_open_streams = (open_worker_streams_ > 0u);
            }
            if (notify_workers) {
                worker_cv_.notify_all();
            }

            has_pending_uploads_ =
                have_requests ||
                any_decoding_or_ready ||
                have_open_streams ||
                (uploaded > 0u && has_unexpanded_refinable);
        } else {
            // Deterministic synchronous mode: decode directly into the pinned staging ring and launch
            // async H2D DMAs without full-stream stalls. Never evict pages in `needed_set`.
            for (const std::uint32_t pid : missing_pages) {
                if (uploaded >= cfg_.max_uploads_per_frame) {
                    break;
                }
                const std::uint32_t victim_slot = pick_victim_slot();
                if (victim_slot == 0xFFFFFFFFu) {
                    break;
                }
                if (slots_[victim_slot].page_id != 0xFFFFFFFFu) {
                    page_to_slot_.erase(slots_[victim_slot].page_id);
                    ++stats_.evictions;
                    slots_[victim_slot].page_id = 0xFFFFFFFFu;
                    slots_[victim_slot].splat_count = 0u;
                }
                auto n_res = upload_page_sync_to_slot(pid, victim_slot, stream);
                if (!n_res) {
                    if (rad_stream_.is_open()) {
                        rad_stream_.close();
                    }
                    stats_.resident_pages = static_cast<std::uint32_t>(page_to_slot_.size());
                    return std::unexpected(n_res.error());
                }
                slots_[victim_slot].page_id = pid;
                slots_[victim_slot].splat_count = *n_res;
                page_to_slot_[pid] = victim_slot;
                touch_slot(victim_slot);
                ++uploaded;
                release_satisfied_parent(pid);
            }

            has_pending_uploads_ =
                (uploaded > 0u) && ((uploaded < missing_pages.size()) || has_unexpanded_refinable);

            // Defensive Chunk 0 guarantee in sync mode: ensure root page is resident for atomic fallback.
            if (!page_to_slot_.contains(root_id)) {
                const std::uint32_t slot0 = lru_slots_.back();
                if (slots_[slot0].page_id != 0xFFFFFFFFu) {
                    page_to_slot_.erase(slots_[slot0].page_id);
                    ++stats_.evictions;
                    slots_[slot0].page_id = 0xFFFFFFFFu;
                    slots_[slot0].splat_count = 0u;
                }
                auto n0 = upload_page_sync_to_slot(root_id, slot0, stream);
                if (!n0) {
                    if (rad_stream_.is_open()) {
                        rad_stream_.close();
                    }
                    stats_.resident_pages = static_cast<std::uint32_t>(page_to_slot_.size());
                    return std::unexpected(n0.error());
                }
                slots_[slot0].page_id = root_id;
                slots_[slot0].splat_count = *n0;
                page_to_slot_[root_id] = slot0;
                touch_slot(slot0);
            }
        }

        // Top-down render cut emission (zero double-rendering):
        // - If `node` itself is resident: atomic parent->children switch (expand only when ALL visible children
        //   are renderable, otherwise emit `node` coarse so cold-start transitions have zero holes).
        // - If `node` was evicted because its finer children were already resident: preserve all renderable
        //   children directly instead of collapsing the entire scene back to a coarse root while 1 new edge
        //   sibling finishes streaming in.
        std::unordered_map<std::uint32_t, bool> expand_mode;
        auto can_render = [&](auto&& self, const std::uint32_t node) -> bool {
            const auto it = expanded_children.find(node);
            if (it == expanded_children.end()) {
                return page_to_slot_.contains(node);
            }
            if (it->second.empty()) {
                // Culled empty dead-space internal node: render nothing and report ready to parent.
                expand_mode[node] = true;
                return true;
            }
            std::size_t ready_cnt = 0u;
            for (const std::uint32_t cid : it->second) {
                if (self(self, cid)) {
                    ++ready_cnt;
                }
            }
            if (ready_cnt == it->second.size()) {
                expand_mode[node] = true;
                return true;
            }
            if (page_to_slot_.contains(node)) {
                expand_mode[node] = false;
                return true;
            }
            if (ready_cnt > 0u) {
                expand_mode[node] = true;
                return true;
            }
            expand_mode[node] = false;
            return false;
        };
        (void)can_render(can_render, root_id);

        std::vector<std::uint32_t> render_cut;
        render_cut.reserve(desired_cut.size());
        auto emit_cut = [&](auto&& self, const std::uint32_t node) -> void {
            const auto exp_it = expand_mode.find(node);
            if (exp_it != expand_mode.end() && exp_it->second) {
                for (const std::uint32_t cid : expanded_children.at(node)) {
                    self(self, cid);
                }
                return;
            }
            if (page_to_slot_.contains(node)) {
                render_cut.push_back(node);
            }
        };
        emit_cut(emit_cut, root_id);

        std::sort(render_cut.begin(), render_cut.end());
        stats_.resident_pages = static_cast<std::uint32_t>(page_to_slot_.size());
        stats_.active_cut_pages = static_cast<std::uint32_t>(render_cut.size());

        if (!has_pending_uploads_ && rad_stream_.is_open()) {
            rad_stream_.close();
        }

        if (!render_cut.empty() &&
            (render_cut != last_cut_pages_ || static_cast<std::size_t>(target_splat.size()) != stats_.active_splats)) {
            if (auto c = compact_cut_to_splat(target_splat, render_cut, stream); !c) {
                return std::unexpected(c.error());
            }
            last_cut_pages_ = std::move(render_cut);
            return true;
        }
        return false;
    }

} // namespace geosun::splat::io
