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
            tree->meta_view = std::move(*meta_view);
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
        const bool pool_changed = (config.max_resident_pages != cfg_.max_resident_pages);
        cfg_ = config;
        if (pool_changed && bound_) {
            reset();
        }
    }

    RadLodStreamer::~RadLodStreamer() {
        reset();
    }

    void RadLodStreamer::reset() {
        if (rad_stream_.is_open()) {
            rad_stream_.close();
        }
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

        // Single-page pinned DMA staging buffer: 14 float32s * page_splats (~3.5 MiB for 64K splats << 256 MiB cap).
        pinned_dma_bytes_ = static_cast<std::size_t>(pool_page_splats_) * 14u * sizeof(float);
        if (const cudaError_t err = cudaHostAlloc(&pinned_dma_buf_, pinned_dma_bytes_, cudaHostAllocDefault);
            err != cudaSuccess) {
            pinned_dma_buf_ = nullptr;
            pinned_dma_bytes_ = 0;
            reset();
            return std::unexpected(std::format("cudaHostAlloc failed for RAD DMA buffer: {}", cudaGetErrorString(err)));
        }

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

    std::expected<std::uint32_t, std::string> RadLodStreamer::upload_page_to_slot(
        const std::uint32_t page_id,
        const std::uint32_t slot,
        const cudaStream_t stream) {
        if (!rad_stream_.is_open()) {
            if (!core::open_file_for_read(dir_.rad_path, std::ios::binary, rad_stream_)) {
                return std::unexpected("Cannot open RAD file for page upload");
            }
        }
        auto recs = read_rad_page_records(dir_, page_id, rad_stream_);
        if (!recs) {
            return std::unexpected(recs.error());
        }
        const std::uint32_t n = static_cast<std::uint32_t>(
            std::min<std::size_t>(recs->size(), pool_page_splats_));
        if (n == 0u) {
            return 0u;
        }

        // Pack into contiguous SoA slices inside pinned_dma_buf_ for 5 fast async H2D DMAs.
        auto* base = static_cast<float*>(pinned_dma_buf_);
        float* h_means = base;
        float* h_sh0 = h_means + static_cast<std::size_t>(n) * 3u;
        float* h_scales = h_sh0 + static_cast<std::size_t>(n) * 3u;
        float* h_rots = h_scales + static_cast<std::size_t>(n) * 3u;
        float* h_opacs = h_rots + static_cast<std::size_t>(n) * 4u;

        for (std::uint32_t i = 0; i < n; ++i) {
            const auto& r = (*recs)[i];
            h_means[i * 3u + 0u] = r.x;
            h_means[i * 3u + 1u] = r.y;
            h_means[i * 3u + 2u] = r.z;
            h_sh0[i * 3u + 0u] = r.f_dc[0];
            h_sh0[i * 3u + 1u] = r.f_dc[1];
            h_sh0[i * 3u + 2u] = r.f_dc[2];
            h_scales[i * 3u + 0u] = r.scale[0];
            h_scales[i * 3u + 1u] = r.scale[1];
            h_scales[i * 3u + 2u] = r.scale[2];
            h_rots[i * 4u + 0u] = r.rot[0];
            h_rots[i * 4u + 1u] = r.rot[1];
            h_rots[i * 4u + 2u] = r.rot[2];
            h_rots[i * 4u + 3u] = r.rot[3];
            h_opacs[i] = r.opacity;
        }

        auto check_copy = [](const cudaError_t err, const char* what) -> std::expected<void, std::string> {
            if (err != cudaSuccess) {
                return std::unexpected(std::format("RAD H2D {} cudaMemcpyAsync failed: {}", what, cudaGetErrorString(err)));
            }
            return {};
        };

        const std::size_t dst_row = static_cast<std::size_t>(slot) * pool_page_splats_;
        if (auto c = check_copy(cudaMemcpyAsync(pool_means_.ptr<float>() + dst_row * 3u, h_means, static_cast<std::size_t>(n) * 3u * sizeof(float), cudaMemcpyHostToDevice, stream), "means"); !c) return std::unexpected(c.error());
        if (auto c = check_copy(cudaMemcpyAsync(pool_sh0_.ptr<float>() + dst_row * 3u, h_sh0, static_cast<std::size_t>(n) * 3u * sizeof(float), cudaMemcpyHostToDevice, stream), "sh0"); !c) return std::unexpected(c.error());
        if (auto c = check_copy(cudaMemcpyAsync(pool_scales_.ptr<float>() + dst_row * 3u, h_scales, static_cast<std::size_t>(n) * 3u * sizeof(float), cudaMemcpyHostToDevice, stream), "scales"); !c) return std::unexpected(c.error());
        if (auto c = check_copy(cudaMemcpyAsync(pool_rots_.ptr<float>() + dst_row * 4u, h_rots, static_cast<std::size_t>(n) * 4u * sizeof(float), cudaMemcpyHostToDevice, stream), "rots"); !c) return std::unexpected(c.error());
        if (auto c = check_copy(cudaMemcpyAsync(pool_opacs_.ptr<float>() + dst_row, h_opacs, static_cast<std::size_t>(n) * sizeof(float), cudaMemcpyHostToDevice, stream), "opacs"); !c) return std::unexpected(c.error());
        if (const cudaError_t err = cudaStreamSynchronize(stream); err != cudaSuccess) {
            return std::unexpected(std::format("RAD page DMA sync failed: {}", cudaGetErrorString(err)));
        }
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
        bool best_all_vis_renderable = false;
        bool best_cull_empty = false;
        bool has_unexpanded_refinable = false;

        for (;;) {
            std::size_t best_idx = desired_cut.size();
            double best_score = static_cast<double>(cfg_.target_pixel_error);
            best_visible.clear();
            best_all_vis_renderable = false;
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
                for (const std::uint32_t cid : vis) {
                    if (!is_all_renderable(is_all_renderable, cid)) {
                        all_vis_renderable = false;
                        break;
                    }
                }
                const bool any_res_desc = has_any_res_desc(has_any_res_desc, pid);
                const bool is_unroll_evicted = (!pid_resident && (all_vis_renderable || any_res_desc));

                // Account for fallback pins held on resident parents while non-resident child batches stream in,
                // guaranteeing `desired_set U pinned_ancestors` always fits inside `pool_slots_`.
                const std::size_t extra_pin = (pid_resident && !all_vis_renderable && pid != root_id) ? 1u : 0u;
                if (desired_cut.size() - 1u + vis.size() + pending_parent_pins + extra_pin > max_cut_pages) {
                    continue;
                }
                if (!is_unroll_evicted && !frontier_ready.contains(pid)) {
                    has_unexpanded_refinable = true;
                    continue;
                }

                // Pure screen-space error priority with foveated center-of-screen weighting and a mild 15%
                // resident hysteresis so fine peripheral leaves never starve coarse/center pages.
                const double score =
                    err_px * center_priority_boost(cam_pos, cam_fwd, p) * (all_vis_renderable ? 1.15 : 1.0);
                if (score > best_score) {
                    best_score = score;
                    best_idx = i;
                    best_visible = vis;
                    best_all_vis_renderable = all_vis_renderable;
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
            if (page_to_slot_.contains(parent_id) && !best_all_vis_renderable && parent_id != root_id) {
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
            const auto& pa = dir_.pages[a];
            const auto& pb = dir_.pages[b];
            const double sa =
                (static_cast<double>(pa.geometric_error_m) * static_cast<double>(focal_px) /
                 std::max(0.25, dist_to_page_box(cam_pos, pa))) *
                center_priority_boost(cam_pos, cam_fwd, pa);
            const double sb =
                (static_cast<double>(pb.geometric_error_m) * static_cast<double>(focal_px) /
                 std::max(0.25, dist_to_page_box(cam_pos, pb))) *
                center_priority_boost(cam_pos, cam_fwd, pb);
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

        // Upload up to `max_uploads_per_frame` missing pages via bounded pinned DMA into LRU slots.
        // Never evict a page in `needed_set` (desired_set U pinned_ancestors) to prevent LRU thrashing.
        std::uint32_t uploaded = 0;
        for (const std::uint32_t pid : missing_pages) {
            if (uploaded >= cfg_.max_uploads_per_frame) {
                break;
            }
            std::uint32_t victim_slot = 0xFFFFFFFFu;
            for (auto rit = lru_slots_.rbegin(); rit != lru_slots_.rend(); ++rit) {
                const std::uint32_t cand = *rit;
                const std::uint32_t occ = slots_[cand].page_id;
                if (occ == 0xFFFFFFFFu || !needed_set.contains(occ)) {
                    victim_slot = cand;
                    break;
                }
            }
            if (victim_slot == 0xFFFFFFFFu) {
                break;
            }
            if (slots_[victim_slot].page_id != 0xFFFFFFFFu) {
                page_to_slot_.erase(slots_[victim_slot].page_id);
                ++stats_.evictions;
                slots_[victim_slot].page_id = 0xFFFFFFFFu;
                slots_[victim_slot].splat_count = 0u;
            }
            auto n_res = upload_page_to_slot(pid, victim_slot, stream);
            if (!n_res) {
                stats_.resident_pages = static_cast<std::uint32_t>(page_to_slot_.size());
                return std::unexpected(n_res.error());
            }
            slots_[victim_slot].page_id = pid;
            slots_[victim_slot].splat_count = *n_res;
            page_to_slot_[pid] = victim_slot;
            touch_slot(victim_slot);
            ++uploaded;

            // If this upload completed an intermediate parent's visible children, release that parent
            // from pinned_ancestors/needed_set so subsequent uploads in the same frame can reclaim it.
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
        }

        has_pending_uploads_ =
            (uploaded > 0u) && ((uploaded < missing_pages.size()) || has_unexpanded_refinable);

        // Defensive Chunk 0 guarantee: ensure root page is always resident for atomic fallback.
        if (!page_to_slot_.contains(root_id)) {
            const std::uint32_t slot0 = lru_slots_.back();
            if (slots_[slot0].page_id != 0xFFFFFFFFu) {
                page_to_slot_.erase(slots_[slot0].page_id);
                ++stats_.evictions;
                slots_[slot0].page_id = 0xFFFFFFFFu;
                slots_[slot0].splat_count = 0u;
            }
            auto n0 = upload_page_to_slot(root_id, slot0, stream);
            if (!n0) {
                stats_.resident_pages = static_cast<std::uint32_t>(page_to_slot_.size());
                return std::unexpected(n0.error());
            }
            slots_[slot0].page_id = root_id;
            slots_[slot0].splat_count = *n0;
            page_to_slot_[root_id] = slot0;
            touch_slot(slot0);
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

        if (render_cut != last_cut_pages_ || static_cast<std::size_t>(target_splat.size()) != stats_.active_splats) {
            if (auto c = compact_cut_to_splat(target_splat, render_cut, stream); !c) {
                return std::unexpected(c.error());
            }
            last_cut_pages_ = std::move(render_cut);
            return true;
        }
        return false;
    }

} // namespace geosun::splat::io
