/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "mesh/extraction/adaptive_extractor.hpp"

#include "core/cuda/memory_arena.hpp"
#include "core/logger.hpp"
#include "core/tensor.hpp"
#include "core/tensor/internal/cuda_stream_context.hpp"
#include "io/cache_image_loader.hpp"
#include "mesh/cuda/adaptive_sampler.hpp"
#include "mesh/extraction/delaunay_surface.hpp"
#include "mesh/geometry/mesh_cleanup.hpp"
#include "training/rasterization/gsplat_rasterizer.hpp"

#include <cuda_runtime.h>
#include <glm/gtc/quaternion.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <limits>
#include <unordered_set>
#include <utility>
#include <vector>

namespace geosun::splat::mesh {

    namespace {

        constexpr float kAlphaThreshold = 1.0f / 255.0f;
        constexpr float kAutoVoxelDetail = 0.65f;
        constexpr float kAutoVoxelMin = 0.015f;
        constexpr float kAutoVoxelMax = 0.20f;
        constexpr float kFlatThicknessLimit = 0.05f;
        constexpr float kSampleReachFactor = 2.5f;
        constexpr float kMinAxisShare = 0.25f;
        constexpr float kEdgeLocalFactor = 8.0f;
        constexpr float kEdgeCeilingFactor = 20.0f;
        constexpr std::size_t kMinChunkPoints = 1'048'576u;
        constexpr std::size_t kMaxChunkPoints = 64'000'000u;
        constexpr std::size_t kDownloadSlicePoints = 4'194'304u;
        // Device memory per sample: xyz (12) + carve/weight/vote/solid/closest/static (24) + vc (2) = 38 B.
        constexpr std::size_t kBytesPerSampleGpu = 48u;

        struct CameraDimGuard {
            core::Camera* cam = nullptr;
            int width = 0;
            int height = 0;
            bool loaded = false;
            CameraDimGuard(core::Camera& c, const int new_w, const int new_h)
                : cam(&c),
                  width(c.image_width()),
                  height(c.image_height()),
                  loaded(c.image_size_loaded()) {
                cam->set_image_dimensions(new_w, new_h);
            }
            ~CameraDimGuard() {
                if (cam != nullptr) {
                    cam->restore_image_dimensions(width, height, loaded);
                }
            }
            CameraDimGuard(const CameraDimGuard&) = delete;
            CameraDimGuard& operator=(const CameraDimGuard&) = delete;
        };

        struct QuantKey {
            std::int64_t x = 0;
            std::int64_t y = 0;
            std::int64_t z = 0;
            bool operator==(const QuantKey&) const = default;
        };

        struct QuantKeyHash {
            std::size_t operator()(const QuantKey& k) const noexcept {
                std::uint64_t h = static_cast<std::uint64_t>(k.x) * 0x9E3779B97F4A7C15ULL;
                h ^= static_cast<std::uint64_t>(k.y) * 0xBF58476D1CE4E5B9ULL + (h << 6u) + (h >> 2u);
                h ^= static_cast<std::uint64_t>(k.z) * 0x94D049BB133111EBULL + (h << 6u) + (h >> 2u);
                return static_cast<std::size_t>(h);
            }
        };

        [[nodiscard]] double elapsed_s(const std::chrono::steady_clock::time_point t0) noexcept {
            return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        }

        [[nodiscard]] std::expected<std::pair<int, int>, std::string> compute_extract_dims(
            const core::Camera& cam,
            const int max_width) {
            const int orig_w = cam.image_width() > 0 ? cam.image_width() : cam.camera_width();
            const int orig_h = cam.image_height() > 0 ? cam.image_height() : cam.camera_height();
            if (orig_w <= 0 || orig_h <= 0) {
                return std::unexpected(std::format(
                    "Camera '{}' has invalid dimensions ({}x{})", cam.image_name(), orig_w, orig_h));
            }
            if (max_width <= 0 || orig_w <= max_width) {
                return std::pair<int, int>{orig_w, orig_h};
            }
            const double scale = static_cast<double>(max_width) / static_cast<double>(orig_w);
            const int new_h = std::max(1, static_cast<int>(std::lround(static_cast<double>(orig_h) * scale)));
            return std::pair<int, int>{max_width, new_h};
        }

        // Estimates the point-weighted median 3D spatial spacing between Gaussian centers across
        // multi-scale grids (immune to paper-thin surfel min-axis collapse).
        [[nodiscard]] std::expected<float, std::string> estimate_spatial_spacing(
            const std::vector<float>& means_xyz,
            const std::size_t num_splats) {
            constexpr std::size_t kMinPoints = 16u;
            constexpr std::uint32_t kKeyBits = 21u;
            constexpr std::uint64_t kKeyLimit = 1ULL << kKeyBits;
            constexpr float kEnoughRatio = 0.45f;
            constexpr int kRounds = 12;

            if (num_splats < kMinPoints) {
                return kAutoVoxelMin / kAutoVoxelDetail;
            }

            std::array<double, 3> low = {
                std::numeric_limits<double>::max(),
                std::numeric_limits<double>::max(),
                std::numeric_limits<double>::max(),
            };
            std::array<double, 3> high = {
                std::numeric_limits<double>::lowest(),
                std::numeric_limits<double>::lowest(),
                std::numeric_limits<double>::lowest(),
            };
            std::size_t finite_n = 0u;
            for (std::size_t i = 0; i < num_splats; ++i) {
                const float mx = means_xyz[i * 3u + 0u];
                const float my = means_xyz[i * 3u + 1u];
                const float mz = means_xyz[i * 3u + 2u];
                if (!std::isfinite(mx) || !std::isfinite(my) || !std::isfinite(mz)) {
                    continue;
                }
                low[0] = std::min(low[0], static_cast<double>(mx));
                low[1] = std::min(low[1], static_cast<double>(my));
                low[2] = std::min(low[2], static_cast<double>(mz));
                high[0] = std::max(high[0], static_cast<double>(mx));
                high[1] = std::max(high[1], static_cast<double>(my));
                high[2] = std::max(high[2], static_cast<double>(mz));
                ++finite_n;
            }
            if (finite_n < kMinPoints) {
                return std::unexpected("Insufficient finite Gaussian centers to derive voxel_size");
            }
            const double dx = high[0] - low[0];
            const double dy = high[1] - low[1];
            const double dz = high[2] - low[2];
            const double diag = std::sqrt(dx * dx + dy * dy + dz * dz);
            if (!(diag > 0.0) || !std::isfinite(diag)) {
                return std::unexpected("Degenerate Gaussian bounding box while deriving voxel_size");
            }

            std::vector<std::uint64_t> keys;
            keys.reserve(finite_n);
            std::vector<std::pair<float, std::uint32_t>> occupied;

            auto measure = [&](const float cell_size, float& result) -> bool {
                keys.clear();
                const double inv_cell = 1.0 / static_cast<double>(cell_size);
                for (std::size_t i = 0; i < num_splats; ++i) {
                    const float mx = means_xyz[i * 3u + 0u];
                    const float my = means_xyz[i * 3u + 1u];
                    const float mz = means_xyz[i * 3u + 2u];
                    if (!std::isfinite(mx) || !std::isfinite(my) || !std::isfinite(mz)) {
                        continue;
                    }
                    const auto q = [&](const double v, const int axis) -> std::uint64_t {
                        const double idx = (v - low[axis]) * inv_cell;
                        return static_cast<std::uint64_t>(
                            std::clamp(idx, 0.0, static_cast<double>(kKeyLimit - 1u)));
                    };
                    keys.push_back(
                        q(mx, 0) | (q(my, 1) << kKeyBits) | (q(mz, 2) << (2u * kKeyBits)));
                }
                if (keys.size() < kMinPoints) {
                    return false;
                }
                std::sort(keys.begin(), keys.end());
                occupied.clear();
                for (std::size_t i = 0; i < keys.size();) {
                    const std::size_t first = i;
                    while (++i < keys.size() && keys[i] == keys[first]) {
                    }
                    const std::uint64_t per_cell = i - first;
                    occupied.emplace_back(
                        cell_size / std::sqrt(static_cast<float>(per_cell)),
                        static_cast<std::uint32_t>(per_cell));
                }
                std::sort(occupied.begin(), occupied.end());
                std::uint64_t seen = 0u;
                for (const auto& [val, wt] : occupied) {
                    seen += wt;
                    if (2u * seen >= keys.size()) {
                        result = val;
                        return result <= kEnoughRatio * cell_size;
                    }
                }
                return false;
            };

            float cell = static_cast<float>(diag / 1024.0);
            float spacing = kAutoVoxelMin / kAutoVoxelDetail;
            bool enough = false;
            for (int r = 0; r < kRounds && !enough; ++r) {
                enough = measure(cell, spacing);
                if (!enough) {
                    cell *= 2.0f;
                }
            }
            if (enough) {
                for (int r = 0; r < kRounds; ++r) {
                    float finer = spacing;
                    if (!measure(0.5f * cell, finer)) {
                        break;
                    }
                    cell *= 0.5f;
                    spacing = finer;
                }
            }
            if (!std::isfinite(spacing) || !(spacing > 0.0f)) {
                return std::unexpected("Estimated spatial splat spacing is non-finite or non-positive");
            }
            return spacing;
        }

        // Generates 7 bracket samples per Gaussian (center + 6 axis endpoints floored at
        // 0.25 * max_scale so flat surfels always receive front/back normal bracket samples),
        // deduplicated at 0.35 * voxel_size, then appends camera centers as known-open vertices.
        [[nodiscard]] std::vector<glm::dvec3> generate_adaptive_samples_with_cameras(
            const std::vector<float>& means_xyz,
            const std::vector<float>& scales_xyz,
            const std::vector<float>& quats_wxyz,
            const std::vector<float>& opacities_lin,
            const std::size_t num_splats,
            const float voxel_size,
            const float dedup_factor,
            const std::vector<std::shared_ptr<core::Camera>>& cameras,
            std::size_t& out_first_open_vertex,
            const std::stop_token stop) {
            const double dedup_cell = std::max(static_cast<double>(voxel_size) * static_cast<double>(dedup_factor), 1e-4);
            const double inv_cell = 1.0 / dedup_cell;

            std::unordered_set<QuantKey, QuantKeyHash> seen;
            seen.reserve(num_splats * 3u);
            std::vector<glm::dvec3> out;
            out.reserve(num_splats * 3u + cameras.size());

            glm::dvec3 origin(0.0);
            std::size_t valid_n = 0u;
            for (std::size_t i = 0; i < num_splats; ++i) {
                const glm::dvec3 p(
                    means_xyz[i * 3u + 0u],
                    means_xyz[i * 3u + 1u],
                    means_xyz[i * 3u + 2u]);
                if (std::isfinite(p.x) && std::isfinite(p.y) && std::isfinite(p.z)) {
                    origin += p;
                    ++valid_n;
                }
            }
            if (valid_n > 0u) {
                origin /= static_cast<double>(valid_n);
            }

            auto try_add = [&](const glm::dvec3& p) {
                if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) {
                    return;
                }
                const glm::dvec3 r = p - origin;
                const QuantKey key{
                    static_cast<std::int64_t>(std::floor(r.x * inv_cell)),
                    static_cast<std::int64_t>(std::floor(r.y * inv_cell)),
                    static_cast<std::int64_t>(std::floor(r.z * inv_cell)),
                };
                if (seen.insert(key).second) {
                    out.push_back(p);
                }
            };

            for (std::size_t i = 0; i < num_splats; ++i) {
                if ((i & 0xFFFFu) == 0u && stop.stop_requested()) {
                    out_first_open_vertex = 0u;
                    return {};
                }
                const float alpha = opacities_lin[i];
                if (!(alpha > kAlphaThreshold) || !std::isfinite(alpha)) {
                    continue;
                }
                const glm::dvec3 mu(
                    means_xyz[i * 3u + 0u],
                    means_xyz[i * 3u + 1u],
                    means_xyz[i * 3u + 2u]);
                try_add(mu);

                const glm::quat q_raw(
                    quats_wxyz[i * 4u + 0u],
                    quats_wxyz[i * 4u + 1u],
                    quats_wxyz[i * 4u + 2u],
                    quats_wxyz[i * 4u + 3u]);
                const float qlen = glm::length(q_raw);
                if (!(qlen > 1e-8f) || !std::isfinite(qlen)) {
                    continue;
                }
                const glm::mat3 rot = glm::mat3_cast(q_raw / qlen);
                const float sx = scales_xyz[i * 3u + 0u];
                const float sy = scales_xyz[i * 3u + 1u];
                const float sz = scales_xyz[i * 3u + 2u];
                const float s_max = std::max({sx, sy, sz});
                if (!std::isfinite(s_max) || !(s_max > 0.0f)) {
                    continue;
                }
                const float k2 = 2.0f * std::log(alpha / kAlphaThreshold);
                const float reach = std::sqrt(std::max(k2, 0.0f)) * kSampleReachFactor;
                const float lo = kMinAxisShare * s_max;
                const float sigmas[3] = {sx, sy, sz};
                for (int axis = 0; axis < 3; ++axis) {
                    const float step = reach * std::max(sigmas[axis], lo);
                    if (!std::isfinite(step) || !(step > 0.0f)) {
                        continue;
                    }
                    const glm::dvec3 off = glm::dvec3(rot[axis]) * static_cast<double>(step);
                    try_add(mu + off);
                    try_add(mu - off);
                }
            }

            out_first_open_vertex = out.size();
            seen.clear();

            // Append camera centers as known-open double-precision hull anchors so Delaunay
            // opens outward into free space rather than capping concave gaps across the scene.
            for (const auto& cam : cameras) {
                if (!cam || !cam->R().is_valid() || !cam->T().is_valid()) {
                    continue;
                }
                const core::Tensor R_cpu = cam->R().to(core::DataType::Float32).cpu().contiguous();
                const core::Tensor T_cpu = cam->T().to(core::DataType::Float32).cpu().contiguous();
                if (R_cpu.numel() != 9 || T_cpu.numel() != 3) {
                    continue;
                }
                const float* R = R_cpu.ptr<float>();
                const float* T = T_cpu.ptr<float>();
                const glm::dvec3 c(
                    -(static_cast<double>(R[0]) * T[0] + static_cast<double>(R[3]) * T[1] + static_cast<double>(R[6]) * T[2]),
                    -(static_cast<double>(R[1]) * T[0] + static_cast<double>(R[4]) * T[1] + static_cast<double>(R[7]) * T[2]),
                    -(static_cast<double>(R[2]) * T[0] + static_cast<double>(R[5]) * T[1] + static_cast<double>(R[8]) * T[2]));
                if (std::isfinite(c.x) && std::isfinite(c.y) && std::isfinite(c.z)) {
                    out.push_back(c);
                }
            }
            return out;
        }

        [[nodiscard]] std::expected<core::Tensor, std::string> render_band_view(
            core::Camera& cam,
            core::SplatData& model,
            const int width,
            const int height,
            core::Tensor& bg_color,
            const cudaStream_t stream) {
            CameraDimGuard guard(cam, width, height);
            core::CUDAStreamGuard stream_guard(stream);
            auto res = training::gsplat_rasterize_forward(
                cam,
                model,
                bg_color,
                0, 0, 0, 0,
                1.0f,
                training::GsplatRenderMode::BAND,
                /*use_gut=*/true,
                {},
                {},
                nullptr,
                8u,
                /*enable_sb=*/false,
                0.0f,
                /*allow_speculative=*/true,
                0,
                training::ChunkCullMode::ReadOnly);
            if (!res) {
                return std::unexpected(res.error());
            }
            const cudaStream_t fwd_stream = res->second.stream;
            core::GlobalArenaManager::instance().get_arena().end_frame(res->second.frame_id, fwd_stream);
            core::Tensor band = std::move(res->first.image);
            if (!band.is_valid() || band.ndim() != 3u || band.shape()[0] != 3u ||
                band.shape()[1] != static_cast<std::size_t>(height) ||
                band.shape()[2] != static_cast<std::size_t>(width)) {
                return std::unexpected("BAND rasterizer returned unexpected tensor shape");
            }
            if (const cudaError_t err = cudaStreamSynchronize(fwd_stream); err != cudaSuccess) {
                return std::unexpected(std::format("BAND render sync failed: {}", cudaGetErrorString(err)));
            }
            band.set_stream(stream);
            return band;
        }

        [[nodiscard]] std::size_t choose_gpu_sample_chunk_capacity(const std::size_t num_points) noexcept {
            std::size_t free_bytes = 0u;
            std::size_t total_bytes = 0u;
            if (cudaMemGetInfo(&free_bytes, &total_bytes) != cudaSuccess || free_bytes == 0u) {
                return std::min<std::size_t>(num_points, 8'388'608u);
            }
            // Reserve 45% of free VRAM for sample coordinates + accumulators, leaving plenty of
            // headroom for 3DGUT BAND rasterization and mask uploads.
            const std::size_t budget = static_cast<std::size_t>(static_cast<double>(free_bytes) * 0.45);
            const std::size_t cap = std::clamp(
                budget / kBytesPerSampleGpu,
                kMinChunkPoints,
                kMaxChunkPoints);
            return std::min(num_points, cap);
        }

        struct CachedViewMask {
            std::vector<std::uint8_t> hw_bytes;
        };

        [[nodiscard]] std::expected<std::vector<CachedViewMask>, std::string> preload_classified_masks(
            const std::vector<std::shared_ptr<core::Camera>>& cameras,
            const std::vector<std::pair<int, int>>& extract_dims,
            const core::param::MaskMode mask_mode,
            const cudaStream_t stream,
            const std::stop_token stop) {
            std::vector<CachedViewMask> masks(cameras.size());
            if (mask_mode == core::param::MaskMode::None) {
                return masks;
            }
            std::size_t total_bytes = 0u;
            bool overflow = false;
            for (std::size_t vi = 0; vi < cameras.size(); ++vi) {
                if (!cameras[vi] || !cameras[vi]->has_mask()) {
                    continue;
                }
                const auto [w, h] = extract_dims[vi];
                if (w <= 0 || h <= 0) {
                    continue;
                }
                const std::size_t sw = static_cast<std::size_t>(w);
                const std::size_t sh = static_cast<std::size_t>(h);
                if (sw > std::numeric_limits<std::size_t>::max() / sh) {
                    overflow = true;
                    break;
                }
                const std::size_t bytes = sw * sh;
                if (bytes > std::numeric_limits<std::size_t>::max() - total_bytes) {
                    overflow = true;
                    break;
                }
                total_bytes += bytes;
            }
            const std::size_t avail_ram = io::get_available_physical_memory();
            const std::size_t budget =
                (avail_ram > 0u)
                    ? std::min<std::size_t>(1024ULL * 1024ULL * 1024ULL, avail_ram / 8u)
                    : 0u;
            if (overflow || total_bytes > budget) {
                LOG_INFO("Mesh: skipping mask preload ({:.1f} MiB > {:.1f} MiB budget); streaming per view",
                         static_cast<double>(total_bytes) / (1024.0 * 1024.0),
                         static_cast<double>(budget) / (1024.0 * 1024.0));
                return masks;
            }

            for (std::size_t vi = 0; vi < cameras.size(); ++vi) {
                if (stop.stop_requested()) {
                    return std::unexpected("Cancelled while preloading camera masks");
                }
                if (!cameras[vi] || !cameras[vi]->has_mask()) {
                    continue;
                }
                const auto [w, h] = extract_dims[vi];
                core::Tensor d_mask = cuda::load_classified_mask_gpu(
                    *cameras[vi], w, h, mask_mode, /*invert=*/false, /*threshold=*/0.5f, stream);
                if (d_mask.is_valid()) {
                    const core::Tensor mcpu = d_mask.cpu().contiguous();
                    const std::size_t bytes = mcpu.numel();
                    masks[vi].hw_bytes.resize(bytes);
                    std::copy_n(mcpu.ptr<std::uint8_t>(), bytes, masks[vi].hw_bytes.data());
                }
            }
            return masks;
        }

        [[nodiscard]] std::expected<void, std::string> accumulate_and_combine_occupancy(
            const std::vector<float>& points_xyz,
            const std::size_t num_points,
            core::SplatData& filtered_model,
            const cuda::StaticSplatLbvh& static_lbvh,
            const std::vector<std::shared_ptr<core::Camera>>& cameras,
            const std::vector<std::pair<int, int>>& extract_dims,
            const std::vector<MeshCameraView>& mesh_views,
            const std::vector<CachedViewMask>& cached_masks,
            const core::param::MaskMode mask_mode,
            const cuda::AdaptiveSampleParams& sample_params,
            const cudaStream_t stream,
            std::vector<float>& out_occ,
            std::vector<std::uint8_t>* out_unknown,
            const MeshProgressCallback& progress,
            const float pct_start,
            const float pct_end,
            const bool log_summary,
            const std::stop_token stop) {
            if (num_points == 0u) {
                out_occ.clear();
                if (out_unknown != nullptr) {
                    out_unknown->clear();
                }
                return {};
            }

            core::CUDAStreamGuard stream_guard(stream);
            core::Tensor bg_color = core::Tensor::zeros({3}, core::Device::CUDA);
            bg_color.set_stream(stream);
            out_occ.assign(num_points, 0.0f);
            if (out_unknown != nullptr) {
                out_unknown->assign(num_points, 0u);
            }

            const std::size_t chunk_cap = choose_gpu_sample_chunk_capacity(num_points);
            const std::size_t num_chunks = (num_points + chunk_cap - 1u) / chunk_cap;

            std::size_t voted = 0u;
            std::size_t observed_sum = 0u;
            std::size_t unknown_cnt = 0u;
            double front_sum = 0.0;
            double static_sum = 0.0;

            std::vector<float> h_carve;
            std::vector<float> h_weight;
            std::vector<float> h_vote;
            std::vector<float> h_solid;
            std::vector<float> h_closest;
            std::vector<float> h_static;
            std::vector<std::uint16_t> h_vc;

            core::Tensor d_mask_scratch;
            std::size_t d_mask_cap = 0u;

            for (std::size_t ci = 0; ci < num_chunks; ++ci) {
                if (stop.stop_requested()) {
                    return std::unexpected("Cancelled during occupancy evaluation");
                }
                const std::size_t start = ci * chunk_cap;
                const std::size_t count = std::min(chunk_cap, num_points - start);

                core::Tensor d_pts = core::Tensor::empty({count, 3u}, core::Device::CUDA, core::DataType::Float32);
                d_pts.set_stream(stream);
                if (const cudaError_t err = cudaMemcpyAsync(
                        d_pts.ptr<float>(),
                        points_xyz.data() + start * 3u,
                        count * 3u * sizeof(float),
                        cudaMemcpyHostToDevice,
                        stream);
                    err != cudaSuccess) {
                    return std::unexpected(std::format("Sample upload failed: {}", cudaGetErrorString(err)));
                }
                if (const cudaError_t err = cudaStreamSynchronize(stream); err != cudaSuccess) {
                    return std::unexpected(std::format("Sample upload sync failed: {}", cudaGetErrorString(err)));
                }

                core::Tensor d_carve = core::Tensor::zeros({count}, core::Device::CUDA, core::DataType::Float32);
                core::Tensor d_weight = core::Tensor::zeros({count}, core::Device::CUDA, core::DataType::Float32);
                core::Tensor d_vote = core::Tensor::zeros({count}, core::Device::CUDA, core::DataType::Float32);
                core::Tensor d_solid = core::Tensor::zeros({count}, core::Device::CUDA, core::DataType::Float32);
                core::Tensor d_closest = core::Tensor::zeros({count}, core::Device::CUDA, core::DataType::Float32);
                core::Tensor d_view_count = core::Tensor::zeros({count * sizeof(std::uint16_t)}, core::Device::CUDA, core::DataType::UInt8);
                d_carve.set_stream(stream);
                d_weight.set_stream(stream);
                d_vote.set_stream(stream);
                d_solid.set_stream(stream);
                d_closest.set_stream(stream);
                d_view_count.set_stream(stream);

                // Outer loop over views: each view renders BAND once and samples all points in the chunk.
                for (std::size_t vi = 0; vi < cameras.size(); ++vi) {
                    if (stop.stop_requested()) {
                        return std::unexpected("Cancelled during multi-view BAND sampling");
                    }
                    const auto [w, h] = extract_dims[vi];
                    auto band_res = render_band_view(*cameras[vi], filtered_model, w, h, bg_color, stream);
                    if (!band_res) {
                        return std::unexpected(band_res.error());
                    }
                    core::Tensor d_band = std::move(*band_res);

                    core::Tensor d_streamed_mask;
                    const std::uint8_t* mask_ptr = nullptr;
                    if (!cached_masks[vi].hw_bytes.empty()) {
                        const std::size_t mbytes = cached_masks[vi].hw_bytes.size();
                        if (!d_mask_scratch.is_valid() || d_mask_cap < mbytes) {
                            d_mask_scratch = core::Tensor::empty({mbytes}, core::Device::CUDA, core::DataType::UInt8);
                            d_mask_scratch.set_stream(stream);
                            d_mask_cap = mbytes;
                        }
                        if (const cudaError_t err = cudaMemcpyAsync(
                                d_mask_scratch.ptr<std::uint8_t>(),
                                cached_masks[vi].hw_bytes.data(),
                                mbytes,
                                cudaMemcpyHostToDevice,
                                stream);
                            err != cudaSuccess) {
                            return std::unexpected(std::format(
                                "Mask upload failed on view {}: {}", vi, cudaGetErrorString(err)));
                        }
                        mask_ptr = d_mask_scratch.ptr<std::uint8_t>();
                    } else if (mask_mode != core::param::MaskMode::None &&
                               cameras[vi] && cameras[vi]->has_mask()) {
                        d_streamed_mask = cuda::load_classified_mask_gpu(
                            *cameras[vi], w, h, mask_mode, /*invert=*/false, /*threshold=*/0.5f, stream);
                        if (d_streamed_mask.is_valid()) {
                            mask_ptr = d_streamed_mask.ptr<std::uint8_t>();
                        }
                    }

                    cuda::adaptive_sample_view(
                        d_pts.ptr<float>(),
                        static_cast<std::uint64_t>(count),
                        mesh_views[vi],
                        d_band.ptr<float>(),
                        mask_ptr,
                        sample_params,
                        d_carve.ptr<float>(),
                        d_weight.ptr<float>(),
                        d_vote.ptr<float>(),
                        d_solid.ptr<float>(),
                        d_closest.ptr<float>(),
                        reinterpret_cast<std::uint16_t*>(d_view_count.ptr<std::uint8_t>()),
                        stream);

                    if (const cudaError_t err = cudaStreamSynchronize(stream); err != cudaSuccess) {
                        return std::unexpected(std::format(
                            "adaptive_sample_view sync failed on view {}: {}", vi, cudaGetErrorString(err)));
                    }

                    if (progress) {
                        const float done_frac =
                            (static_cast<float>(ci) +
                             static_cast<float>(vi + 1u) / static_cast<float>(std::max<std::size_t>(1u, cameras.size()))) /
                            static_cast<float>(num_chunks);
                        progress({MeshStage::Extracting,
                                  pct_start + (pct_end - pct_start) * done_frac,
                                  std::format("BAND sampling view {}/{}", vi + 1u, cameras.size())});
                    }
                }

                // Evaluate persistent Karras LBVH static occupancy once for the chunk.
                core::Tensor d_static = core::Tensor::zeros({count}, core::Device::CUDA, core::DataType::Float32);
                d_static.set_stream(stream);
                std::string lbvh_err;
                if (!static_lbvh.eval(d_pts.ptr<float>(), count, d_static.ptr<float>(), &lbvh_err, stream)) {
                    return std::unexpected(lbvh_err.empty() ? "Static LBVH evaluation failed" : lbvh_err);
                }

                // Download accumulators in bounded host slices to keep CPU RAM low.
                for (std::size_t off = 0u; off < count; off += kDownloadSlicePoints) {
                    const std::size_t m = std::min(kDownloadSlicePoints, count - off);
                    h_carve.resize(m);
                    h_weight.resize(m);
                    h_vote.resize(m);
                    h_solid.resize(m);
                    h_closest.resize(m);
                    h_static.resize(m);
                    h_vc.resize(m);

                    auto copy_d2h = [&](void* dst, const void* src, const std::size_t bytes) -> bool {
                        return cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, stream) == cudaSuccess;
                    };
                    if (!copy_d2h(h_carve.data(), d_carve.ptr<float>() + off, m * sizeof(float)) ||
                        !copy_d2h(h_weight.data(), d_weight.ptr<float>() + off, m * sizeof(float)) ||
                        !copy_d2h(h_vote.data(), d_vote.ptr<float>() + off, m * sizeof(float)) ||
                        !copy_d2h(h_solid.data(), d_solid.ptr<float>() + off, m * sizeof(float)) ||
                        !copy_d2h(h_closest.data(), d_closest.ptr<float>() + off, m * sizeof(float)) ||
                        !copy_d2h(h_static.data(), d_static.ptr<float>() + off, m * sizeof(float)) ||
                        !copy_d2h(h_vc.data(),
                                  reinterpret_cast<const std::uint16_t*>(d_view_count.ptr<std::uint8_t>()) + off,
                                  m * sizeof(std::uint16_t)) ||
                        cudaStreamSynchronize(stream) != cudaSuccess) {
                        return std::unexpected("CUDA D2H copy failed during occupancy download");
                    }

                    const float vote_iso = sample_params.iso_level;
                    for (std::size_t k = 0; k < m; ++k) {
                        const std::size_t gi = start + off + k;
                        float f_front = 0.0f;
                        if (h_weight[k] > 0.0f) {
                            const float f_carved = (h_carve[k] > 0.0f)
                                                       ? std::min((vote_iso * h_solid[k]) / (2.0f * h_carve[k]), 1.0f)
                                                       : 1.0f;
                            f_front = std::min(f_carved, h_vote[k] / h_weight[k]);
                            ++voted;
                        }
                        const float fs = std::clamp(h_static[k], 0.0f, 1.0f);
                        const float ff = std::clamp(f_front, 0.0f, 1.0f);
                        out_occ[gi] = 1.0f - (1.0f - fs) * (1.0f - ff);
                        if (out_unknown != nullptr) {
                            const bool is_unk = (h_vc[k] > 0u && h_closest[k] <= 0.0f && ff >= vote_iso);
                            (*out_unknown)[gi] = is_unk ? 1u : 0u;
                            if (is_unk) {
                                ++unknown_cnt;
                            }
                        }
                        front_sum += ff;
                        static_sum += fs;
                        observed_sum += h_vc[k];
                    }
                }
            }

            if (log_summary) {
                LOG_INFO("Mesh: adaptive field voted {}/{} samples ({:.1f} views/pt, {} chunks); "
                         "mean front {:.3f}, mean static {:.3f}, unknown {}",
                         voted, num_points,
                         static_cast<double>(observed_sum) / static_cast<double>(std::max<std::size_t>(voted, 1u)),
                         num_chunks,
                         front_sum / static_cast<double>(std::max<std::size_t>(voted, 1u)),
                         static_sum / static_cast<double>(num_points),
                         unknown_cnt);
            }
            return {};
        }

    } // namespace

    std::expected<TriangleMesh, std::string> extract_adaptive_surface(
        const MeshInputScene& scene,
        const SplatMeshSettings& settings,
        const MeshProgressCallback& progress,
        const std::stop_token stop,
        float* out_voxel_size) {
        if (const auto valid = settings.validate(); !valid) {
            return std::unexpected(valid.error());
        }
        if (!scene.model || scene.model->size() == 0) {
            return std::unexpected("extract_adaptive_surface requires a non-empty splat model");
        }
        if (scene.cameras.empty()) {
            return std::unexpected("extract_adaptive_surface requires at least one camera");
        }
        if (stop.stop_requested()) {
            return std::unexpected("Cancelled before surface extraction");
        }

        const auto t_total = std::chrono::steady_clock::now();
        const cudaStream_t stream = core::getCurrentCUDAStream();
        core::CUDAStreamGuard stream_guard(stream);
        if (progress) {
            progress({MeshStage::Extracting, 2.0f, "Filtering Gaussians for surface extraction"});
        }
        auto filtered_res = filter_splats_for_mesh(*scene.model, scene, settings.max_range);
        if (!filtered_res) {
            return std::unexpected(filtered_res.error());
        }
        core::SplatData filtered = std::move(*filtered_res);
        const std::size_t num_splats = static_cast<std::size_t>(filtered.size());

        core::Tensor d_means = filtered.means_raw().to(core::Device::CUDA).to(core::DataType::Float32).contiguous();
        core::Tensor d_quats = filtered.rotation_raw().to(core::Device::CUDA).to(core::DataType::Float32).contiguous();
        core::Tensor lin_scales = filtered.scaling_raw().to(core::Device::CUDA).to(core::DataType::Float32).exp().contiguous();
        core::Tensor lin_opacities = filtered.opacity_raw().to(core::Device::CUDA).to(core::DataType::Float32).sigmoid().contiguous();
        if (lin_opacities.ndim() == 2 && lin_opacities.shape()[1] == 1u) {
            lin_opacities = lin_opacities.squeeze(1).contiguous();
        }
        const auto h_means = d_means.cpu().contiguous().to_vector();
        const auto h_scales = lin_scales.cpu().contiguous().to_vector();
        const auto h_quats = d_quats.cpu().contiguous().to_vector();
        const auto h_opacities = lin_opacities.cpu().contiguous().to_vector();

        float voxel_size = settings.voxel_size;
        float spacing = 0.0f;
        if (!(voxel_size > 0.0f)) {
            auto sp_res = estimate_spatial_spacing(h_means, num_splats);
            if (!sp_res) {
                return std::unexpected(sp_res.error());
            }
            voxel_size = std::clamp(kAutoVoxelDetail * (*sp_res), kAutoVoxelMin, kAutoVoxelMax);
            spacing = voxel_size / kAutoVoxelDetail;
            LOG_INFO("Mesh: auto voxel_size {:.4f} m (spatial spacing {:.4f} m, {} filtered splats)",
                     voxel_size, *sp_res, num_splats);
        } else {
            spacing = voxel_size / kAutoVoxelDetail;
            LOG_INFO("Mesh: configured voxel_size {:.4f} m ({} filtered splats)", voxel_size, num_splats);
        }
        if (out_voxel_size != nullptr) {
            *out_voxel_size = voxel_size;
        }

        // Precompute flat-Gaussian thickness-damped static opacities and per-splat Mahalanobis
        // cutoff q^2 so flat surfels do not inflate into solid slabs and leaf AABBs stay tight.
        const auto t_lbvh = std::chrono::steady_clock::now();
        std::vector<float> h_damped_opac(num_splats, 0.0f);
        std::vector<float> h_cutoff_q(num_splats, 0.0f);
        for (std::size_t i = 0; i < num_splats; ++i) {
            const float a = h_opacities[i];
            if (!(a > kAlphaThreshold) || !std::isfinite(a)) {
                continue;
            }
            const float sx = std::max(h_scales[i * 3u + 0u], 1e-8f);
            const float sy = std::max(h_scales[i * 3u + 1u], 1e-8f);
            const float sz = std::max(h_scales[i * 3u + 2u], 1e-8f);
            const float s_min = std::min({sx, sy, sz});
            const float s_max = std::max({sx, sy, sz});
            const float thick = std::min(s_min / s_max, 1.0f);
            const float damp = std::min(thick / kFlatThicknessLimit, 1.0f);
            h_damped_opac[i] = damp * a;
            h_cutoff_q[i] = std::min(std::max(2.0f * std::log(a / kAlphaThreshold), 0.0f), 16.0f);
        }
        core::Tensor d_damped_opac = core::Tensor::from_vector(h_damped_opac, {num_splats}, core::Device::CUDA);
        core::Tensor d_cutoff_q = core::Tensor::from_vector(h_cutoff_q, {num_splats}, core::Device::CUDA);
        std::vector<float>().swap(h_damped_opac);
        std::vector<float>().swap(h_cutoff_q);

        cuda::StaticSplatLbvh static_lbvh;
        std::string lbvh_err;
        if (!static_lbvh.build(
                d_means.ptr<float>(),
                lin_scales.ptr<float>(),
                d_quats.ptr<float>(),
                d_damped_opac.ptr<float>(),
                d_cutoff_q.ptr<float>(),
                num_splats,
                &lbvh_err,
                stream)) {
            return std::unexpected(lbvh_err.empty() ? "Failed to build static splat LBVH" : lbvh_err);
        }
        LOG_INFO("Mesh: built persistent static LBVH over {} splats in {:.2f}s", num_splats, elapsed_s(t_lbvh));

        if (progress) {
            progress({MeshStage::Extracting, 6.0f, "Generating adaptive sample points"});
        }
        const auto t_samples = std::chrono::steady_clock::now();
        const float dedup_factor =
            (settings.preset == MeshQualityPreset::Fast)
                ? 0.55f
                : ((settings.preset == MeshQualityPreset::High) ? 0.35f : 0.45f);
        std::size_t first_open_vertex = 0u;
        const std::vector<glm::dvec3> sample_pts = generate_adaptive_samples_with_cameras(
            h_means, h_scales, h_quats, h_opacities, num_splats, voxel_size, dedup_factor,
            scene.cameras, first_open_vertex, stop);
        if (stop.stop_requested()) {
            return std::unexpected("Cancelled during adaptive sample generation");
        }
        if (sample_pts.size() < 4u || first_open_vertex < 4u) {
            return std::unexpected("Insufficient adaptive sample points for exact Delaunay triangulation");
        }
        LOG_INFO("Mesh: generated {} unique adaptive samples + {} camera anchors in {:.2f}s",
                 first_open_vertex, sample_pts.size() - first_open_vertex, elapsed_s(t_samples));

        std::vector<float> sample_xyz(first_open_vertex * 3u);
        for (std::size_t i = 0; i < first_open_vertex; ++i) {
            sample_xyz[i * 3u + 0u] = static_cast<float>(sample_pts[i].x);
            sample_xyz[i * 3u + 1u] = static_cast<float>(sample_pts[i].y);
            sample_xyz[i * 3u + 2u] = static_cast<float>(sample_pts[i].z);
        }

        std::vector<std::pair<int, int>> extract_dims;
        std::vector<MeshCameraView> mesh_views;
        extract_dims.reserve(scene.cameras.size());
        mesh_views.reserve(scene.cameras.size());
        for (const auto& cam : scene.cameras) {
            const auto dims_res = compute_extract_dims(*cam, settings.extract_max_width);
            if (!dims_res) {
                return std::unexpected(dims_res.error());
            }
            extract_dims.push_back(*dims_res);
            mesh_views.push_back(make_mesh_camera_view(*cam, dims_res->first, dims_res->second));
        }

        const auto t_masks = std::chrono::steady_clock::now();
        auto cached_masks_res = preload_classified_masks(scene.cameras, extract_dims, scene.mask_mode, stream, stop);
        if (!cached_masks_res) {
            return std::unexpected(cached_masks_res.error());
        }
        std::vector<CachedViewMask> cached_masks = std::move(*cached_masks_res);
        if (scene.mask_mode != core::param::MaskMode::None) {
            LOG_INFO("Mesh: preloaded classified masks for {} views in {:.2f}s",
                     scene.cameras.size(), elapsed_s(t_masks));
        }

        cuda::AdaptiveSampleParams sample_params;
        sample_params.band_pixels = settings.band_pixels;
        sample_params.iso_level = settings.camera_vote_iso;
        sample_params.deep_weight = settings.deep_weight;
        sample_params.clean_threshold = settings.clean_threshold;

        const auto t_sample_occ = std::chrono::steady_clock::now();
        std::vector<float> cloud_occ;
        std::vector<std::uint8_t> cloud_unknown;
        const auto sample_ok = accumulate_and_combine_occupancy(
            sample_xyz,
            first_open_vertex,
            filtered,
            static_lbvh,
            scene.cameras,
            extract_dims,
            mesh_views,
            cached_masks,
            scene.mask_mode,
            sample_params,
            stream,
            cloud_occ,
            &cloud_unknown,
            progress,
            10.0f,
            55.0f,
            /*log_summary=*/true,
            stop);
        if (!sample_ok) {
            return std::unexpected(sample_ok.error());
        }
        LOG_INFO("Mesh: BAND + static occupancy sampled in {:.2f}s", elapsed_s(t_sample_occ));
        std::vector<float>().swap(sample_xyz);
        if (settings.bisect_iters == 0) {
            std::vector<CachedViewMask>().swap(cached_masks);
        }

        // Camera anchors at [first_open_vertex, total) stay strictly open (occ = 0, known).
        std::vector<float> occ(sample_pts.size(), 0.0f);
        std::copy(cloud_occ.begin(), cloud_occ.end(), occ.begin());
        std::vector<float>().swap(cloud_occ);

        std::vector<std::uint8_t> unknown_flags(sample_pts.size(), 0u);
        std::copy(cloud_unknown.begin(), cloud_unknown.end(), unknown_flags.begin());
        std::vector<std::uint8_t>().swap(cloud_unknown);

        DelaunaySurfaceOptions del_opts;
        del_opts.iso_level = settings.iso_level;
        del_opts.first_open_vertex = first_open_vertex;
        del_opts.spacing_floor = spacing;
        del_opts.edge_local_factor = kEdgeLocalFactor;
        del_opts.edge_ceiling_factor = kEdgeCeilingFactor;
        del_opts.bisect_iters = settings.bisect_iters;
        del_opts.progress = progress;
        del_opts.progress_start = 56.0f;
        del_opts.progress_end = 98.0f;
        if (settings.bisect_iters > 0) {
            del_opts.edge_occupancy_eval = [&](const std::vector<glm::vec3>& query_pts,
                                               std::vector<float>& out_eval_occ,
                                               std::string& err_out) -> bool {
                std::vector<float> q_xyz(query_pts.size() * 3u);
                for (std::size_t i = 0; i < query_pts.size(); ++i) {
                    q_xyz[i * 3u + 0u] = query_pts[i].x;
                    q_xyz[i * 3u + 1u] = query_pts[i].y;
                    q_xyz[i * 3u + 2u] = query_pts[i].z;
                }
                const auto eval_res = accumulate_and_combine_occupancy(
                    q_xyz,
                    query_pts.size(),
                    filtered,
                    static_lbvh,
                    scene.cameras,
                    extract_dims,
                    mesh_views,
                    cached_masks,
                    scene.mask_mode,
                    sample_params,
                    stream,
                    out_eval_occ,
                    nullptr,
                    {},
                    0.0f,
                    0.0f,
                    /*log_summary=*/false,
                    stop);
                if (!eval_res) {
                    err_out = eval_res.error();
                    return false;
                }
                return true;
            };
        }

        const auto t_del = std::chrono::steady_clock::now();
        auto surface_res = run_exact_delaunay_surface(sample_pts, occ, unknown_flags, del_opts, stop);
        std::vector<CachedViewMask>().swap(cached_masks);
        if (!surface_res) {
            return std::unexpected(surface_res.error());
        }
        if (surface_res->mesh.empty()) {
            return std::unexpected("Surface extraction produced an empty mesh");
        }
        LOG_INFO("Mesh: Delaunay + MarchingTets ({} blocks, {} crossing tets, {} bridge faces capped) -> "
                 "{} vertices, {} faces in {:.2f}s (extract total {:.2f}s)",
                 surface_res->block_count,
                 surface_res->crossing_tets,
                 surface_res->capped_faces,
                 surface_res->mesh.vertices.size(),
                 surface_res->mesh.faces.size(),
                 elapsed_s(t_del),
                 elapsed_s(t_total));

        compute_vertex_normals(surface_res->mesh);
        if (progress) {
            progress({MeshStage::Extracting, 100.0f, "Surface extraction complete"});
        }
        return std::move(surface_res->mesh);
    }

} // namespace geosun::splat::mesh
