/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "mesh/extraction/adaptive_extractor.hpp"

#include "core/cuda/memory_arena.hpp"
#include "core/tensor.hpp"
#include "mesh/cuda/adaptive_sampler.hpp"
#include "mesh/extraction/delaunay_surface.hpp"
#include "mesh/geometry/mesh_cleanup.hpp"
#include "training/rasterization/gsplat_rasterizer.hpp"

#include <cuda_runtime.h>
#include <glm/gtc/quaternion.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <limits>
#include <unordered_set>
#include <vector>

namespace geosun::splat::mesh {

    namespace {

        constexpr std::size_t kSampleChunkPoints = 1'048'576u;
        constexpr std::size_t kMaxBandCacheBytes = 512u * 1024u * 1024u;
        constexpr float kAxisSigmaOffset = 1.5f;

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

        [[nodiscard]] std::pair<int, int> compute_extract_dims(
            const core::Camera& cam,
            const int max_width) noexcept {
            const int orig_w = cam.image_width() > 0 ? cam.image_width() : cam.camera_width();
            const int orig_h = cam.image_height() > 0 ? cam.image_height() : cam.camera_height();
            if (max_width <= 0 || orig_w <= max_width) {
                return {orig_w, orig_h};
            }
            const double scale = static_cast<double>(max_width) / static_cast<double>(orig_w);
            const int new_h = std::max(1, static_cast<int>(std::lround(static_cast<double>(orig_h) * scale)));
            return {max_width, new_h};
        }

        [[nodiscard]] std::expected<float, std::string> derive_voxel_size(
            const std::vector<float>& means_xyz,
            const std::vector<float>& scales_xyz,
            const std::size_t num_splats) {
            std::vector<float> min_scales;
            min_scales.reserve(num_splats);
            for (std::size_t i = 0; i < num_splats; ++i) {
                const float mx = means_xyz[i * 3u + 0u];
                const float my = means_xyz[i * 3u + 1u];
                const float mz = means_xyz[i * 3u + 2u];
                if (!std::isfinite(mx) || !std::isfinite(my) || !std::isfinite(mz)) {
                    continue;
                }
                const float sx = scales_xyz[i * 3u + 0u];
                const float sy = scales_xyz[i * 3u + 1u];
                const float sz = scales_xyz[i * 3u + 2u];
                const float m = std::min({sx, sy, sz});
                if (std::isfinite(m) && m > 0.0f) {
                    min_scales.push_back(m);
                }
            }
            if (min_scales.empty()) {
                return std::unexpected("Unable to derive positive finite voxel_size from filtered Gaussians");
            }
            const std::size_t mid = min_scales.size() / 2u;
            std::nth_element(min_scales.begin(), min_scales.begin() + static_cast<std::ptrdiff_t>(mid), min_scales.end());
            const float voxel = std::clamp(min_scales[mid] * 1.5f, 0.005f, 0.5f);
            if (!std::isfinite(voxel) || !(voxel > 0.0f)) {
                return std::unexpected("Derived voxel_size is non-finite or non-positive");
            }
            return voxel;
        }

        [[nodiscard]] std::vector<glm::dvec3> generate_adaptive_samples(
            const std::vector<float>& means_xyz,
            const std::vector<float>& scales_xyz,
            const std::vector<float>& quats_wxyz,
            const std::size_t num_splats,
            const float voxel_size,
            const std::stop_token stop) {
            const double dedup_cell = std::max(static_cast<double>(voxel_size) * 0.45, 1e-4);
            const double inv_cell = 1.0 / dedup_cell;

            std::unordered_set<QuantKey, QuantKeyHash> seen;
            seen.reserve(num_splats * 3u);
            std::vector<glm::dvec3> out;
            out.reserve(num_splats * 3u);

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

            const float min_offset = voxel_size * 0.1f;
            for (std::size_t i = 0; i < num_splats; ++i) {
                if ((i & 0xFFFFu) == 0u && stop.stop_requested()) {
                    return {};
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
                const float sigmas[3] = {sx, sy, sz};
                for (int axis = 0; axis < 3; ++axis) {
                    const float step = sigmas[axis] * kAxisSigmaOffset;
                    if (!std::isfinite(step) || step < min_offset) {
                        continue;
                    }
                    const glm::dvec3 off = glm::dvec3(rot[axis]) * static_cast<double>(step);
                    try_add(mu + off);
                    try_add(mu - off);
                }
            }
            return out;
        }

        struct CachedBandView {
            MeshCameraView view{};
            std::vector<float> band_chw_cpu;
            std::vector<std::uint8_t> mask_hw_cpu;
        };

        [[nodiscard]] std::expected<core::Tensor, std::string> render_band_view(
            core::Camera& cam,
            core::SplatData& model,
            const int width,
            const int height,
            core::Tensor& bg_color) {
            CameraDimGuard guard(cam, width, height);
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
            const cudaStream_t stream = res->second.stream;
            core::GlobalArenaManager::instance().get_arena().end_frame(res->second.frame_id, stream);
            // GsplatRenderMode::BAND returns a dedicated non-aliased [3, H, W] tensor
            // in render_output.image (m0, c0, c1). Never retain render_output.alpha.
            core::Tensor band = std::move(res->first.image);
            if (!band.is_valid() || band.ndim() != 3u || band.shape()[0] != 3u) {
                return std::unexpected("BAND rasterizer returned unexpected tensor shape");
            }
            if (const cudaError_t err = cudaStreamSynchronize(stream); err != cudaSuccess) {
                return std::unexpected(std::format("BAND render sync failed: {}", cudaGetErrorString(err)));
            }
            return band;
        }

        [[nodiscard]] std::expected<void, std::string> accumulate_and_combine_occupancy(
            const std::vector<float>& points_xyz,
            const std::size_t num_points,
            core::SplatData& filtered_model,
            const core::Tensor& lin_scales,
            const core::Tensor& lin_opacities,
            const std::vector<std::shared_ptr<core::Camera>>& cameras,
            const std::vector<std::pair<int, int>>& extract_dims,
            const core::param::MaskMode mask_mode,
            const cuda::AdaptiveSampleParams& sample_params,
            std::vector<CachedBandView>* cache_out,
            std::vector<float>& out_occ,
            std::vector<std::uint8_t>* out_unknown,
            const MeshProgressCallback& progress,
            const float pct_start,
            const float pct_end,
            const std::stop_token stop) {
            if (num_points == 0u) {
                out_occ.clear();
                if (out_unknown != nullptr) {
                    out_unknown->clear();
                }
                return {};
            }

            const std::size_t num_splats = static_cast<std::size_t>(filtered_model.size());
            core::Tensor bg_color = core::Tensor::zeros({3}, core::Device::CUDA);
            core::Tensor d_means = filtered_model.means_raw().to(core::Device::CUDA).to(core::DataType::Float32).contiguous();
            core::Tensor d_quats = filtered_model.rotation_raw().to(core::Device::CUDA).to(core::DataType::Float32).contiguous();

            out_occ.assign(num_points, 0.0f);
            if (out_unknown != nullptr) {
                out_unknown->assign(num_points, 0u);
            }

            bool cache_populated =
                (cache_out != nullptr && cache_out->size() == cameras.size() && !cameras.empty() &&
                 !(*cache_out)[0].band_chw_cpu.empty());

            // Decide whether BAND buffers fit inside the bounded cache to accelerate subsequent
            // sample chunks and bisection passes.
            bool allow_cache = (cache_out != nullptr && !cache_populated);
            if (allow_cache) {
                std::size_t total_cache_bytes = 0u;
                for (std::size_t vi = 0; vi < cameras.size(); ++vi) {
                    const auto [w, h] = extract_dims[vi];
                    const std::size_t pix = static_cast<std::size_t>(w) * static_cast<std::size_t>(h);
                    total_cache_bytes += pix * (3u * sizeof(float) + 1u);
                    if (total_cache_bytes > kMaxBandCacheBytes) {
                        allow_cache = false;
                        break;
                    }
                }
                if (allow_cache) {
                    cache_out->resize(cameras.size());
                } else {
                    cache_out->clear();
                }
            }

            const std::size_t num_chunks = (num_points + kSampleChunkPoints - 1u) / kSampleChunkPoints;
            for (std::size_t ci = 0; ci < num_chunks; ++ci) {
                if (stop.stop_requested()) {
                    return std::unexpected("Cancelled during occupancy evaluation");
                }
                const std::size_t start = ci * kSampleChunkPoints;
                const std::size_t count = std::min(kSampleChunkPoints, num_points - start);

                std::vector<float> chunk_pts(
                    points_xyz.begin() + static_cast<std::ptrdiff_t>(start * 3u),
                    points_xyz.begin() + static_cast<std::ptrdiff_t>((start + count) * 3u));
                core::Tensor d_pts = core::Tensor::from_vector(chunk_pts, {count, 3u}, core::Device::CUDA);
                core::Tensor d_carve = core::Tensor::zeros({count}, core::Device::CUDA, core::DataType::Float32);
                core::Tensor d_weight = core::Tensor::zeros({count}, core::Device::CUDA, core::DataType::Float32);
                core::Tensor d_vote = core::Tensor::zeros({count}, core::Device::CUDA, core::DataType::Float32);
                core::Tensor d_solid = core::Tensor::zeros({count}, core::Device::CUDA, core::DataType::Float32);
                core::Tensor d_closest = core::Tensor::zeros({count}, core::Device::CUDA, core::DataType::Float32);
                core::Tensor d_view_count = core::Tensor::zeros({count * sizeof(std::uint16_t)}, core::Device::CUDA, core::DataType::UInt8);
                core::Tensor d_static = core::Tensor::zeros({count}, core::Device::CUDA, core::DataType::Float32);

                const bool use_cache = cache_populated;
                for (std::size_t vi = 0; vi < cameras.size(); ++vi) {
                    if (stop.stop_requested()) {
                        return std::unexpected("Cancelled during multi-view BAND sampling");
                    }
                    const auto [w, h] = extract_dims[vi];
                    MeshCameraView view;
                    core::Tensor d_band;
                    core::Tensor d_mask;

                    if (use_cache) {
                        const auto& cached = (*cache_out)[vi];
                        view = cached.view;
                        d_band = core::Tensor::from_vector(
                            cached.band_chw_cpu,
                            {3u, static_cast<std::size_t>(h), static_cast<std::size_t>(w)},
                            core::Device::CUDA);
                        if (!cached.mask_hw_cpu.empty()) {
                            d_mask = core::Tensor::empty(
                                {static_cast<std::size_t>(h), static_cast<std::size_t>(w)},
                                core::Device::CUDA,
                                core::DataType::UInt8);
                            if (const cudaError_t err = cudaMemcpy(
                                    d_mask.ptr<std::uint8_t>(),
                                    cached.mask_hw_cpu.data(),
                                    cached.mask_hw_cpu.size(),
                                    cudaMemcpyHostToDevice);
                                err != cudaSuccess) {
                                return std::unexpected(std::format(
                                    "Mask upload failed on view {}: {}", vi, cudaGetErrorString(err)));
                            }
                        }
                    } else {
                        view = make_mesh_camera_view(*cameras[vi], w, h);
                        auto band_res = render_band_view(*cameras[vi], filtered_model, w, h, bg_color);
                        if (!band_res) {
                            return std::unexpected(band_res.error());
                        }
                        d_band = std::move(*band_res);
                        if (mask_mode != core::param::MaskMode::None && cameras[vi]->has_mask()) {
                            d_mask = cuda::load_classified_mask_gpu(
                                *cameras[vi], w, h, mask_mode, /*invert=*/false, /*threshold=*/0.5f, nullptr);
                        }
                        if (allow_cache) {
                            auto& dst = (*cache_out)[vi];
                            dst.view = view;
                            dst.band_chw_cpu = d_band.cpu().contiguous().to_vector();
                            if (d_mask.is_valid()) {
                                const core::Tensor mcpu = d_mask.cpu().contiguous();
                                const std::size_t mbytes = mcpu.numel();
                                dst.mask_hw_cpu.resize(mbytes);
                                std::copy_n(mcpu.ptr<std::uint8_t>(), mbytes, dst.mask_hw_cpu.data());
                            }
                        }
                    }

                    cuda::adaptive_sample_view(
                        d_pts.ptr<float>(),
                        static_cast<std::uint64_t>(count),
                        view,
                        d_band.ptr<float>(),
                        d_mask.is_valid() ? d_mask.ptr<std::uint8_t>() : nullptr,
                        sample_params,
                        d_carve.ptr<float>(),
                        d_weight.ptr<float>(),
                        d_vote.ptr<float>(),
                        d_solid.ptr<float>(),
                        d_closest.ptr<float>(),
                        reinterpret_cast<std::uint16_t*>(d_view_count.ptr<std::uint8_t>()),
                        nullptr);

                    if (const cudaError_t err = cudaStreamSynchronize(nullptr); err != cudaSuccess) {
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
                                  std::format("BAND sampling chunk {}/{} view {}/{}",
                                              ci + 1u, num_chunks, vi + 1u, cameras.size())});
                    }
                }
                if (allow_cache && !cameras.empty()) {
                    cache_populated = true;
                    allow_cache = false;
                }

                // Evaluate centroid-subtracted Karras LBVH static occupancy over filtered Gaussians.
                if (const auto lbvh_ok = cuda::adaptive_eval_static_lbvh(
                        d_means.ptr<float>(),
                        lin_scales.ptr<float>(),
                        d_quats.ptr<float>(),
                        lin_opacities.ptr<float>(),
                        num_splats,
                        d_pts.ptr<float>(),
                        count,
                        d_static.ptr<float>(),
                        nullptr);
                    !lbvh_ok) {
                    return std::unexpected(lbvh_ok.error());
                }
                if (const cudaError_t err = cudaStreamSynchronize(nullptr); err != cudaSuccess) {
                    return std::unexpected(std::format("LBVH sync failed: {}", cudaGetErrorString(err)));
                }

                const auto h_carve = d_carve.cpu().contiguous().to_vector();
                const auto h_weight = d_weight.cpu().contiguous().to_vector();
                const auto h_vote = d_vote.cpu().contiguous().to_vector();
                const auto h_solid = d_solid.cpu().contiguous().to_vector();
                const auto h_closest = d_closest.cpu().contiguous().to_vector();
                const auto h_static = d_static.cpu().contiguous().to_vector();
                const core::Tensor h_vc_t = d_view_count.cpu().contiguous();
                const auto* h_vc = reinterpret_cast<const std::uint16_t*>(h_vc_t.ptr<std::uint8_t>());
                const float iso = sample_params.iso_level;

                for (std::size_t i = 0; i < count; ++i) {
                    float f_front = 0.0f;
                    if (h_weight[i] > 0.0f) {
                        const float f_carved = (h_carve[i] > 0.0f)
                                                   ? std::min((iso * h_solid[i]) / (2.0f * h_carve[i]), 1.0f)
                                                   : 1.0f;
                        f_front = std::min(f_carved, h_vote[i] / h_weight[i]);
                    }
                    const float fs = std::clamp(h_static[i], 0.0f, 1.0f);
                    const float ff = std::clamp(f_front, 0.0f, 1.0f);
                    out_occ[start + i] = 1.0f - (1.0f - fs) * (1.0f - ff);
                    if (out_unknown != nullptr) {
                        (*out_unknown)[start + i] =
                            (h_vc[i] > 0u && h_closest[i] <= 0.0f && ff >= iso) ? 1u : 0u;
                    }
                }
            }
            return {};
        }

    } // namespace

    std::expected<TriangleMesh, std::string> extract_adaptive_surface(
        const MeshInputScene& scene,
        const SplatMeshSettings& settings,
        const MeshProgressCallback& progress,
        const std::stop_token stop) {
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

        if (progress) {
            progress({MeshStage::Extracting, 2.0f, "Filtering Gaussians for surface extraction"});
        }
        auto filtered_res = filter_splats_for_mesh(*scene.model, scene, settings.max_range);
        if (!filtered_res) {
            return std::unexpected(filtered_res.error());
        }
        core::SplatData filtered = std::move(*filtered_res);
        const std::size_t num_splats = static_cast<std::size_t>(filtered.size());

        // Compute linear scales and opacities expected by adaptive_eval_static_lbvh.
        core::Tensor lin_scales = filtered.scaling_raw().to(core::Device::CUDA).to(core::DataType::Float32).exp().contiguous();
        core::Tensor lin_opacities = filtered.opacity_raw().to(core::Device::CUDA).to(core::DataType::Float32).sigmoid().contiguous();
        if (lin_opacities.ndim() == 2 && lin_opacities.shape()[1] == 1u) {
            lin_opacities = lin_opacities.squeeze(1).contiguous();
        }
        const auto h_means = filtered.means_raw().cpu().to(core::DataType::Float32).contiguous().to_vector();
        const auto h_scales = lin_scales.cpu().contiguous().to_vector();
        const auto h_quats = filtered.rotation_raw().cpu().to(core::DataType::Float32).contiguous().to_vector();

        float voxel_size = settings.voxel_size;
        if (!(voxel_size > 0.0f)) {
            auto derived = derive_voxel_size(h_means, h_scales, num_splats);
            if (!derived) {
                return std::unexpected(derived.error());
            }
            voxel_size = *derived;
        }

        if (progress) {
            progress({MeshStage::Extracting, 6.0f, "Generating adaptive sample points"});
        }
        const std::vector<glm::dvec3> sample_pts =
            generate_adaptive_samples(h_means, h_scales, h_quats, num_splats, voxel_size, stop);
        if (stop.stop_requested()) {
            return std::unexpected("Cancelled during adaptive sample generation");
        }
        if (sample_pts.size() < 4u) {
            return std::unexpected("Insufficient adaptive sample points for exact Delaunay triangulation");
        }

        std::vector<float> sample_xyz(sample_pts.size() * 3u);
        for (std::size_t i = 0; i < sample_pts.size(); ++i) {
            sample_xyz[i * 3u + 0u] = static_cast<float>(sample_pts[i].x);
            sample_xyz[i * 3u + 1u] = static_cast<float>(sample_pts[i].y);
            sample_xyz[i * 3u + 2u] = static_cast<float>(sample_pts[i].z);
        }

        std::vector<std::pair<int, int>> extract_dims;
        extract_dims.reserve(scene.cameras.size());
        for (const auto& cam : scene.cameras) {
            extract_dims.push_back(compute_extract_dims(*cam, settings.extract_max_width));
        }

        cuda::AdaptiveSampleParams sample_params;
        sample_params.band_pixels = settings.band_pixels;
        sample_params.iso_level = settings.iso_level;
        sample_params.deep_weight = settings.deep_weight;
        sample_params.clean_threshold = settings.clean_threshold;

        std::vector<CachedBandView> band_cache;
        std::vector<float> occ;
        std::vector<std::uint8_t> unknown_flags;
        const auto sample_ok = accumulate_and_combine_occupancy(
            sample_xyz,
            sample_pts.size(),
            filtered,
            lin_scales,
            lin_opacities,
            scene.cameras,
            extract_dims,
            scene.mask_mode,
            sample_params,
            settings.bisect_iters > 0 ? &band_cache : nullptr,
            occ,
            &unknown_flags,
            progress,
            10.0f,
            55.0f,
            stop);
        if (!sample_ok) {
            return std::unexpected(sample_ok.error());
        }

        DelaunaySurfaceOptions del_opts;
        del_opts.iso_level = settings.iso_level;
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
                    lin_scales,
                    lin_opacities,
                    scene.cameras,
                    extract_dims,
                    scene.mask_mode,
                    sample_params,
                    band_cache.empty() ? nullptr : &band_cache,
                    out_eval_occ,
                    nullptr,
                    {},
                    0.0f,
                    0.0f,
                    stop);
                if (!eval_res) {
                    err_out = eval_res.error();
                    return false;
                }
                return true;
            };
        }

        auto surface_res = run_exact_delaunay_surface(sample_pts, occ, unknown_flags, del_opts, stop);
        if (!surface_res) {
            return std::unexpected(surface_res.error());
        }
        if (surface_res->mesh.empty()) {
            return std::unexpected("Surface extraction produced an empty mesh");
        }

        compute_vertex_normals(surface_res->mesh);
        if (progress) {
            progress({MeshStage::Extracting, 100.0f, "Surface extraction complete"});
        }
        return std::move(surface_res->mesh);
    }

} // namespace geosun::splat::mesh
