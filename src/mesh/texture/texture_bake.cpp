/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "mesh/texture/texture_bake.hpp"

#include "core/cuda/memory_arena.hpp"
#include "core/image_io.hpp"
#include "core/tensor.hpp"
#include "core/tensor/internal/cuda_stream_context.hpp"
#include "core/tensor/internal/memory_pool.hpp"
#include "mesh/cuda/adaptive_sampler.hpp"
#include "mesh/cuda/mesh_bake_kernels.hpp"
#include "mesh/cuda/view_project.cuh"
#include "mesh/geometry/mesh_cleanup.hpp"
#include "training/rasterization/gsplat_rasterizer.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <format>
#include <limits>
#include <stdexcept>
#include <vector>

namespace geosun::splat::mesh {

    namespace {

        constexpr float kDefaultSharpenAmount = 0.35f;
        constexpr int kDefaultScoringMaxWidth = 1024;
        constexpr int kMaxInteriorInpaintRings = 64;
        constexpr std::size_t kRasterizerHeadroomBytes = 256u * 1024u * 1024u;
        constexpr std::size_t kBytesPerPixelBaseGpu = 140u;
        constexpr std::size_t kBytesPerPixelUnitRaysGpu = 16u;
        constexpr std::size_t kBytesPerTexelGpu =
            sizeof(cuda::BakeTexelSample) + 8u * sizeof(float);
        // Cap per-batch GPU allocation (~2.88 GB for samples + FP32 accumulators, still bounded
        // by 45% of free VRAM on smaller GPUs) so raw cudaMalloc and CudaMemoryPool never contend.
        constexpr std::size_t kMaxTexelsPerBatchCap = 48'000'000u;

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

        // Ensures pure diffuse SH0 renders even when the loaded model carries SH1-SH3 coefficients.
        struct ShDegreeGuard {
            core::SplatData* model = nullptr;
            int prev_degree = 0;
            explicit ShDegreeGuard(core::SplatData& m)
                : model(&m), prev_degree(m.get_active_sh_degree()) {
                if (prev_degree != 0) {
                    m.set_active_sh_degree(0);
                }
            }
            ~ShDegreeGuard() {
                if (model != nullptr && model->get_active_sh_degree() != prev_degree) {
                    model->set_active_sh_degree(prev_degree);
                }
            }
            ShDegreeGuard(const ShDegreeGuard&) = delete;
            ShDegreeGuard& operator=(const ShDegreeGuard&) = delete;
        };

        struct LoadedImageGuard {
            unsigned char* data = nullptr;
            ~LoadedImageGuard() {
                if (data != nullptr) {
                    core::free_image(data);
                    data = nullptr;
                }
            }
            LoadedImageGuard() = default;
            explicit LoadedImageGuard(unsigned char* ptr) : data(ptr) {}
            LoadedImageGuard(const LoadedImageGuard&) = delete;
            LoadedImageGuard& operator=(const LoadedImageGuard&) = delete;
        };

        struct CudaRawBuffer {
            void* ptr = nullptr;
            cudaStream_t stream_ = nullptr;
            CudaRawBuffer() = default;
            explicit CudaRawBuffer(const std::size_t bytes, const cudaStream_t stream = nullptr)
                : stream_(stream) {
                if (bytes > 0u) {
                    const cudaError_t err = cudaMalloc(&ptr, bytes);
                    if (err != cudaSuccess) {
                        throw std::runtime_error(std::format(
                            "CUDA allocation failed ({} bytes): {}",
                            bytes, cudaGetErrorString(err)));
                    }
                }
            }
            ~CudaRawBuffer() {
                if (ptr != nullptr) {
                    if (std::uncaught_exceptions() > 0) {
                        (void)cudaStreamSynchronize(stream_);
                    }
                    (void)cudaFree(ptr);
                    ptr = nullptr;
                }
            }
            void set_stream(const cudaStream_t s) noexcept { stream_ = s; }
            CudaRawBuffer(const CudaRawBuffer&) = delete;
            CudaRawBuffer& operator=(const CudaRawBuffer&) = delete;
            CudaRawBuffer(CudaRawBuffer&& other) noexcept : ptr(other.ptr), stream_(other.stream_) {
                other.ptr = nullptr;
                other.stream_ = nullptr;
            }
            CudaRawBuffer& operator=(CudaRawBuffer&& other) noexcept {
                if (this != &other) {
                    if (ptr != nullptr) {
                        if (std::uncaught_exceptions() > 0) {
                            (void)cudaStreamSynchronize(stream_);
                        }
                        (void)cudaFree(ptr);
                    }
                    ptr = other.ptr;
                    stream_ = other.stream_;
                    other.ptr = nullptr;
                    other.stream_ = nullptr;
                }
                return *this;
            }
            template <typename T>
            [[nodiscard]] T* as() const noexcept {
                return static_cast<T*>(ptr);
            }
        };

        [[nodiscard]] std::uint8_t linear_to_srgb_u8(const float c) noexcept {
            const float s = cuda::linear_to_srgb_channel(c);
            const long v = std::lround(std::clamp(s, 0.0f, 1.0f) * 255.0f);
            return static_cast<std::uint8_t>(std::clamp(v, 0L, 255L));
        }

        [[nodiscard]] std::pair<int, int> resolve_camera_native_dims(const core::Camera& cam) {
            if (!cam.image_path().empty()) {
                const auto [pw, ph, pc] = core::probe_image_info(cam.image_path());
                (void)pc;
                if (pw > 0 && ph > 0) {
                    return {pw, ph};
                }
            }
            const int w = cam.camera_width() > 0 ? cam.camera_width() : cam.image_width();
            const int h = cam.camera_height() > 0 ? cam.camera_height() : cam.image_height();
            return {w, h};
        }

        [[nodiscard]] int resolve_scoring_max_width(
            const SplatMeshSettings& settings,
            const int scoring_max_width) noexcept {
            const int base = (scoring_max_width > 0) ? scoring_max_width : kDefaultScoringMaxWidth;
            if (settings.texture_max_width > 0) {
                return std::min(base, settings.texture_max_width);
            }
            return base;
        }

        [[nodiscard]] std::expected<void, std::string> render_rgbd_and_median_depth(
            core::Camera& cam,
            core::SplatData& model,
            const int width,
            const int height,
            core::Tensor& bg_color,
            const cudaStream_t stream,
            core::Tensor& out_image_chw,
            core::Tensor& out_median_depth_hw) {
            CameraDimGuard dim_guard(cam, width, height);
            ShDegreeGuard sh_guard(model);

            if (!out_median_depth_hw.is_valid() ||
                out_median_depth_hw.ndim() != 2u ||
                static_cast<int>(out_median_depth_hw.shape()[0]) != height ||
                static_cast<int>(out_median_depth_hw.shape()[1]) != width ||
                out_median_depth_hw.stream() != stream) {
                out_median_depth_hw = core::Tensor::empty(
                    {static_cast<std::size_t>(height), static_cast<std::size_t>(width)},
                    core::Device::CUDA,
                    core::DataType::Float32);
                out_median_depth_hw.set_stream(stream);
            }

            core::CUDAStreamGuard stream_guard(stream);
            auto res = training::gsplat_rasterize_forward(
                cam,
                model,
                bg_color,
                0, 0, 0, 0,
                1.0f,
                training::GsplatRenderMode::RGB_D,
                /*use_gut=*/true,
                {},
                {},
                out_median_depth_hw.ptr<float>(),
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

            out_image_chw = res->first.image;
            if (!out_image_chw.is_valid() || out_image_chw.ndim() != 3u || out_image_chw.shape()[0] != 3u) {
                return std::unexpected("RGB_D rasterizer returned unexpected image tensor shape");
            }
            if (!out_image_chw.is_contiguous()) {
                out_image_chw = out_image_chw.contiguous();
            }
            if (const cudaError_t err = cudaStreamSynchronize(fwd_stream); err != cudaSuccess) {
                return std::unexpected(std::format(
                    "RGB_D render sync failed: {}", cudaGetErrorString(err)));
            }
            return {};
        }

        [[nodiscard]] std::expected<void, std::string> render_depth_and_median_depth(
            core::Camera& cam,
            core::SplatData& model,
            const int width,
            const int height,
            core::Tensor& bg_color,
            const cudaStream_t stream,
            core::Tensor& out_median_depth_hw) {
            CameraDimGuard dim_guard(cam, width, height);
            ShDegreeGuard sh_guard(model);

            if (!out_median_depth_hw.is_valid() ||
                out_median_depth_hw.ndim() != 2u ||
                static_cast<int>(out_median_depth_hw.shape()[0]) != height ||
                static_cast<int>(out_median_depth_hw.shape()[1]) != width ||
                out_median_depth_hw.stream() != stream) {
                out_median_depth_hw = core::Tensor::empty(
                    {static_cast<std::size_t>(height), static_cast<std::size_t>(width)},
                    core::Device::CUDA,
                    core::DataType::Float32);
                out_median_depth_hw.set_stream(stream);
            }

            core::CUDAStreamGuard stream_guard(stream);
            auto res = training::gsplat_rasterize_forward(
                cam,
                model,
                bg_color,
                0, 0, 0, 0,
                1.0f,
                training::GsplatRenderMode::D,
                /*use_gut=*/true,
                {},
                {},
                out_median_depth_hw.ptr<float>(),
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

            if (const cudaError_t err = cudaStreamSynchronize(fwd_stream); err != cudaSuccess) {
                return std::unexpected(std::format(
                    "Depth render sync failed: {}", cudaGetErrorString(err)));
            }
            return {};
        }

        [[nodiscard]] std::expected<std::vector<cuda::BakeFaceData>, std::string> build_face_data(
            const TriangleMesh& mesh) {
            std::vector<cuda::BakeFaceData> out;
            out.reserve(mesh.faces.size());
            const std::size_t vcount = mesh.vertices.size();
            for (std::size_t f = 0; f < mesh.faces.size(); ++f) {
                const glm::uvec3 tri = mesh.faces[f];
                if (tri.x >= vcount || tri.y >= vcount || tri.z >= vcount) {
                    return std::unexpected(std::format(
                        "Face {} references out-of-range vertex index", f));
                }
                const glm::vec3& v0 = mesh.vertices[tri.x];
                const glm::vec3& v1 = mesh.vertices[tri.y];
                const glm::vec3& v2 = mesh.vertices[tri.z];
                out.push_back({v0.x, v0.y, v0.z, v1.x, v1.y, v1.z, v2.x, v2.y, v2.z});
            }
            return out;
        }

        void load_camera_mask_gpu(
            const core::Camera& cam,
            const int width,
            const int height,
            const core::param::MaskMode mask_mode,
            const cudaStream_t stream,
            core::Tensor& out_mask_gpu) {
            if (mask_mode == core::param::MaskMode::None || !cam.has_mask()) {
                out_mask_gpu = {};
                return;
            }
            out_mask_gpu = cuda::load_classified_mask_gpu(
                cam, width, height, mask_mode, /*invert=*/false, /*threshold=*/0.5f, stream);
        }

        [[nodiscard]] std::expected<void, std::string> validate_cameras_non_null(
            const std::vector<std::shared_ptr<core::Camera>>& cameras,
            const char* caller) {
            if (cameras.empty()) {
                return std::unexpected(std::format("{} requires at least one camera", caller));
            }
            for (std::size_t i = 0; i < cameras.size(); ++i) {
                if (!cameras[i]) {
                    return std::unexpected(std::format("{} received null camera at index {}", caller, i));
                }
            }
            return {};
        }

        struct PageTexel {
            std::uint32_t px = 0u;
            std::uint32_t py = 0u;
            cuda::BakeTexelSample sample{};
        };

        struct PageEntry {
            std::size_t global_page_id = 0u;
            std::size_t unwrap_index = 0u;
            int local_page_index = 0;
            int side = 0;
            std::vector<PageTexel> texels;
            std::vector<float> photo_accum_rgb;
            std::vector<float> photo_weight;
            std::vector<float> fallback_accum_rgb;
            std::vector<float> fallback_weight;
            std::size_t remaining_strips = 0u;
        };

        struct BatchSlice {
            std::size_t page_entry_idx = 0u;
            std::size_t begin = 0u;
            std::size_t count = 0u;
        };

        struct TexelBatch {
            std::vector<BatchSlice> slices;
            std::size_t total_texels = 0u;
        };

        // Single-pass conservative CPU rasterization of one UV page into compact world-space texels.
        [[nodiscard]] std::vector<PageTexel> rasterize_page_texels_cpu(
            const TriangleMesh& mesh,
            const int page_index,
            const int side,
            const std::vector<std::int32_t>& face_best_view) {
            if (side <= 0 || mesh.faces.empty()) {
                return {};
            }
            const bool has_normals = (mesh.normals.size() == mesh.vertices.size());
            const std::size_t pixel_count = static_cast<std::size_t>(side) * static_cast<std::size_t>(side);
            std::vector<std::uint8_t> occupied(pixel_count, 0u);
            std::vector<PageTexel> out;
            out.reserve(std::min<std::size_t>(pixel_count, mesh.faces.size() * 8u));

            const double s_dim = static_cast<double>(side);
            constexpr double kBaryEps = 1e-4;

            for (std::size_t fi = 0; fi < mesh.faces.size(); ++fi) {
                if (mesh.face_page[fi] != page_index) {
                    continue;
                }
                const glm::uvec3 tri = mesh.faces[fi];
                const glm::vec3 p0 = mesh.vertices[tri.x];
                const glm::vec3 p1 = mesh.vertices[tri.y];
                const glm::vec3 p2 = mesh.vertices[tri.z];
                const glm::vec2 uv0 = mesh.uvs[tri.x];
                const glm::vec2 uv1 = mesh.uvs[tri.y];
                const glm::vec2 uv2 = mesh.uvs[tri.z];

                const glm::vec3 face_n_raw = glm::cross(p1 - p0, p2 - p0);
                const float face_n_len = glm::length(face_n_raw);
                if (!(face_n_len > 1e-12f) || !std::isfinite(face_n_len)) {
                    continue;
                }
                const glm::vec3 face_n = face_n_raw / face_n_len;

                const glm::vec3 n0 = has_normals ? mesh.normals[tri.x] : face_n;
                const glm::vec3 n1 = has_normals ? mesh.normals[tri.y] : face_n;
                const glm::vec3 n2 = has_normals ? mesh.normals[tri.z] : face_n;

                const double x0 = static_cast<double>(uv0.x) * s_dim;
                const double y0 = static_cast<double>(uv0.y) * s_dim;
                const double x1 = static_cast<double>(uv1.x) * s_dim;
                const double y1 = static_cast<double>(uv1.y) * s_dim;
                const double x2 = static_cast<double>(uv2.x) * s_dim;
                const double y2 = static_cast<double>(uv2.y) * s_dim;

                const double area2 = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0);
                const std::int32_t chosen_view =
                    (fi < face_best_view.size()) ? face_best_view[fi] : -1;

                auto emit_texel = [&](const int px, const int py,
                                      const double w0, const double w1, const double w2) {
                    const std::size_t pidx =
                        static_cast<std::size_t>(py) * static_cast<std::size_t>(side) +
                        static_cast<std::size_t>(px);
                    if (occupied[pidx] != 0u) {
                        return;
                    }
                    occupied[pidx] = 1u;
                    const float fw0 = static_cast<float>(w0);
                    const float fw1 = static_cast<float>(w1);
                    const float fw2 = static_cast<float>(w2);
                    const glm::vec3 pos = fw0 * p0 + fw1 * p1 + fw2 * p2;
                    glm::vec3 nrm = fw0 * n0 + fw1 * n1 + fw2 * n2;
                    const float nlen = glm::length(nrm);
                    nrm = (nlen > 1e-6f && std::isfinite(nlen)) ? (nrm / nlen) : face_n;

                    PageTexel t;
                    t.px = static_cast<std::uint32_t>(px);
                    t.py = static_cast<std::uint32_t>(py);
                    t.sample = {pos.x, pos.y, pos.z, nrm.x, nrm.y, nrm.z, chosen_view};
                    out.push_back(t);
                };

                const int min_x = std::clamp(static_cast<int>(std::floor(std::min({x0, x1, x2}))), 0, side - 1);
                const int max_x = std::clamp(static_cast<int>(std::ceil(std::max({x0, x1, x2}))), 0, side - 1);
                const int min_y = std::clamp(static_cast<int>(std::floor(std::min({y0, y1, y2}))), 0, side - 1);
                const int max_y = std::clamp(static_cast<int>(std::ceil(std::max({y0, y1, y2}))), 0, side - 1);

                bool emitted_any = false;
                if (std::abs(area2) > 1e-12 && std::isfinite(area2)) {
                    const double inv_area2 = 1.0 / area2;
                    for (int py = min_y; py <= max_y; ++py) {
                        const double cy = static_cast<double>(py) + 0.5;
                        for (int px = min_x; px <= max_x; ++px) {
                            const double cx = static_cast<double>(px) + 0.5;
                            const double w0 = ((x1 - cx) * (y2 - cy) - (x2 - cx) * (y1 - cy)) * inv_area2;
                            const double w1 = ((x2 - cx) * (y0 - cy) - (x0 - cx) * (y2 - cy)) * inv_area2;
                            const double w2 = 1.0 - w0 - w1;
                            if (w0 >= -kBaryEps && w1 >= -kBaryEps && w2 >= -kBaryEps) {
                                const double cw0 = std::max(0.0, w0);
                                const double cw1 = std::max(0.0, w1);
                                const double cw2 = std::max(0.0, w2);
                                const double csum = cw0 + cw1 + cw2;
                                if (csum > 0.0) {
                                    emit_texel(px, py, cw0 / csum, cw1 / csum, cw2 / csum);
                                    emitted_any = true;
                                }
                            }
                        }
                    }
                }
                if (!emitted_any) {
                    const int cpx = std::clamp(static_cast<int>(std::floor((x0 + x1 + x2) / 3.0)), 0, side - 1);
                    const int cpy = std::clamp(static_cast<int>(std::floor((y0 + y1 + y2) / 3.0)), 0, side - 1);
                    emit_texel(cpx, cpy, 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0);
                }
            }
            return out;
        }

        [[nodiscard]] std::expected<std::size_t, std::string> compute_max_texels_per_batch(
            const std::vector<std::shared_ptr<core::Camera>>& cameras,
            const int texture_max_width) {
            core::CudaMemoryPool::instance().trim_cached_memory();

            std::size_t free_bytes = 0u;
            std::size_t total_bytes = 0u;
            if (const cudaError_t err = cudaMemGetInfo(&free_bytes, &total_bytes); err != cudaSuccess) {
                return std::unexpected(std::format(
                    "cudaMemGetInfo failed during bake budget planning: {}", cudaGetErrorString(err)));
            }

            std::size_t max_view_bytes = 0u;
            for (const auto& cam : cameras) {
                if (!cam) {
                    continue;
                }
                const auto [nw, nh] = resolve_camera_native_dims(*cam);
                const auto [w, h] = core::resized_image_dimensions(nw, nh, 1, texture_max_width);
                const std::size_t pix = static_cast<std::size_t>(std::max(1, w)) *
                                        static_cast<std::size_t>(std::max(1, h));
                // Includes photo/splat/low-pass/tmp/depth/mask buffers, transient mask resize,
                // rasterizer caches (image_chw, alpha_chw, median_ids, median_deltas, last_ids,
                // depth_chw), plus unit_rays_cache for non-pinhole lenses and phase_arena headroom.
                std::size_t bpp = kBytesPerPixelBaseGpu;
                if (cam->camera_model_type() != core::CameraModelType::PINHOLE) {
                    bpp += kBytesPerPixelUnitRaysGpu;
                }
                const std::size_t bytes = pix * bpp + kRasterizerHeadroomBytes;
                max_view_bytes = std::max(max_view_bytes, bytes);
            }

            const std::size_t budget_bytes = static_cast<std::size_t>(
                static_cast<double>(free_bytes) * 0.45);
            if (budget_bytes <= max_view_bytes) {
                return std::unexpected(std::format(
                    "Insufficient free GPU memory for texture baking ({:.1f} MiB usable, {:.1f} MiB required per view)",
                    static_cast<double>(budget_bytes) / (1024.0 * 1024.0),
                    static_cast<double>(max_view_bytes) / (1024.0 * 1024.0)));
            }
            const std::size_t texel_budget = budget_bytes - max_view_bytes;
            const std::size_t max_texels = std::clamp<std::size_t>(
                texel_budget / kBytesPerTexelGpu, 1u, kMaxTexelsPerBatchCap);
            return max_texels;
        }

        [[nodiscard]] std::expected<void, std::string> compose_and_store_page(
            PageEntry& entry,
            PageStore& page_store,
            const SplatMeshSettings& settings,
            BakeStats& stats) {
            const int side = entry.side;
            const std::size_t pixel_count =
                static_cast<std::size_t>(side) * static_cast<std::size_t>(side);
            std::vector<std::uint8_t> rgb(pixel_count * 3u, 0u);
            std::vector<std::uint8_t> valid(pixel_count, 0u);
            std::vector<std::uint8_t> covered(pixel_count, 0u);

            for (std::size_t i = 0; i < entry.texels.size(); ++i) {
                const PageTexel& t = entry.texels[i];
                const std::size_t pidx =
                    static_cast<std::size_t>(t.py) * static_cast<std::size_t>(side) +
                    static_cast<std::size_t>(t.px);
                covered[pidx] = 1u;
                const float pw = entry.photo_weight[i];
                const float fw = entry.fallback_weight[i];
                if (pw > 0.0f) {
                    const float inv_w = 1.0f / pw;
                    rgb[pidx * 3u + 0u] = linear_to_srgb_u8(entry.photo_accum_rgb[i * 3u + 0u] * inv_w);
                    rgb[pidx * 3u + 1u] = linear_to_srgb_u8(entry.photo_accum_rgb[i * 3u + 1u] * inv_w);
                    rgb[pidx * 3u + 2u] = linear_to_srgb_u8(entry.photo_accum_rgb[i * 3u + 2u] * inv_w);
                    valid[pidx] = 1u;
                    ++stats.photo_baked_texels;
                } else if (fw > 0.0f) {
                    const float inv_w = 1.0f / fw;
                    rgb[pidx * 3u + 0u] = linear_to_srgb_u8(entry.fallback_accum_rgb[i * 3u + 0u] * inv_w);
                    rgb[pidx * 3u + 1u] = linear_to_srgb_u8(entry.fallback_accum_rgb[i * 3u + 1u] * inv_w);
                    rgb[pidx * 3u + 2u] = linear_to_srgb_u8(entry.fallback_accum_rgb[i * 3u + 2u] * inv_w);
                    valid[pidx] = 1u;
                    ++stats.fallback_sh0_texels;
                }
            }

            // Release accumulator arrays immediately before inpainting/JPEG encoding.
            std::vector<float>().swap(entry.photo_accum_rgb);
            std::vector<float>().swap(entry.photo_weight);
            std::vector<float>().swap(entry.fallback_accum_rgb);
            std::vector<float>().swap(entry.fallback_weight);
            std::vector<PageTexel>().swap(entry.texels);

            stats.inpainted_texels += inpaint_covered_chart_pixels(
                rgb, valid, covered, side, kMaxInteriorInpaintRings);

            // Dilate chart gutters BEFORE 2D unsharp masking so borders never sharpen against black.
            const int dilate_rings = std::max(8, settings.uv_padding);
            dilate_page_charts(rgb, valid, side, dilate_rings);

            if (settings.sharpen_textures) {
                sharpen_page_2d(rgb, side, kDefaultSharpenAmount);
            }

            if (const auto wr = page_store.write_rgb_encode_jpeg(
                    entry.global_page_id, rgb.data(), side, side, settings.jpeg_quality);
                !wr) {
                return std::unexpected(wr.error());
            }
            ++stats.pages_baked;
            return {};
        }

        struct BakeAccumulateBuffers {
            core::Tensor photo_u8_hwc;
            core::Tensor photo_lin_chw;
            core::Tensor photo_low_chw;
            core::Tensor splat_lin_chw;
            core::Tensor splat_low_chw;
            core::Tensor tmp_chw;
            core::Tensor median_depth_hw;
            core::Tensor mask_hw;
            int alloc_w = 0;
            int alloc_h = 0;

            void ensure_size(const int w, const int h, const cudaStream_t stream) {
                if (w == alloc_w && h == alloc_h && photo_lin_chw.is_valid()) {
                    return;
                }
                const std::size_t hw_w = static_cast<std::size_t>(w);
                const std::size_t hw_h = static_cast<std::size_t>(h);
                auto make_f32_chw = [&]() {
                    auto t = core::Tensor::empty({3u, hw_h, hw_w}, core::Device::CUDA, core::DataType::Float32);
                    t.set_stream(stream);
                    return t;
                };
                photo_lin_chw = make_f32_chw();
                photo_low_chw = make_f32_chw();
                splat_lin_chw = make_f32_chw();
                splat_low_chw = make_f32_chw();
                tmp_chw = make_f32_chw();
                median_depth_hw = core::Tensor::empty({hw_h, hw_w}, core::Device::CUDA, core::DataType::Float32);
                median_depth_hw.set_stream(stream);
                alloc_w = w;
                alloc_h = h;
            }
        };

        [[nodiscard]] std::expected<void, std::string> run_bake_view_onto_samples(
            core::Camera& cam,
            core::SplatData& model,
            const std::int32_t view_index,
            const core::param::MaskMode mask_mode,
            const SplatMeshSettings& settings,
            const cuda::BakeAccumulateParams& bake_params,
            core::Tensor& bg_color,
            const cudaStream_t stream,
            BakeAccumulateBuffers& bufs,
            const cuda::BakeTexelSample* d_samples,
            const std::uint64_t num_samples,
            float* d_photo_acc,
            float* d_photo_w,
            float* d_fb_acc,
            float* d_fb_w) {
            if (cam.image_path().empty()) {
                return std::unexpected(std::format(
                    "Camera '{}' has an empty image path", cam.image_name()));
            }
            auto [raw_ptr, w, h, c] = core::load_image(cam.image_path(), 1, settings.texture_max_width);
            LoadedImageGuard img_guard(raw_ptr);
            if (raw_ptr == nullptr || w <= 0 || h <= 0 || (c != 1 && c != 3 && c != 4)) {
                return std::unexpected(std::format(
                    "Failed to load camera image '{}' for baking", cam.image_name()));
            }

            bufs.ensure_size(w, h, stream);

            // Upload tightly packed HWC uint8 photo to GPU and convert sRGB -> linear CHW.
            const std::size_t img_bytes =
                static_cast<std::size_t>(w) * static_cast<std::size_t>(h) * static_cast<std::size_t>(c);
            if (!bufs.photo_u8_hwc.is_valid() || bufs.photo_u8_hwc.numel() < img_bytes) {
                bufs.photo_u8_hwc = core::Tensor::empty({img_bytes}, core::Device::CUDA, core::DataType::UInt8);
                bufs.photo_u8_hwc.set_stream(stream);
            }
            if (const cudaError_t err = cudaMemcpyAsync(
                    bufs.photo_u8_hwc.ptr<std::uint8_t>(),
                    raw_ptr,
                    img_bytes,
                    cudaMemcpyHostToDevice,
                    stream);
                err != cudaSuccess) {
                return std::unexpected(std::format(
                    "Photo H2D copy failed on view '{}': {}", cam.image_name(), cudaGetErrorString(err)));
            }
            cuda::rgb_u8_hwc_srgb_to_linear_chw_gpu(
                bufs.photo_u8_hwc.ptr<std::uint8_t>(), w, h, c,
                bufs.photo_lin_chw.ptr<float>(), stream);

            // Single-pass 3DGUT RGB_D + shutter-time median_depth render (pure diffuse SH0, enable_sb=false).
            core::Tensor splat_srgb_chw;
            if (const auto rd = render_rgbd_and_median_depth(
                    cam, model, w, h, bg_color, stream, splat_srgb_chw, bufs.median_depth_hw);
                !rd) {
                return std::unexpected(rd.error());
            }
            const std::uint64_t num_pixels =
                static_cast<std::uint64_t>(w) * static_cast<std::uint64_t>(h);
            cuda::rgb_f32_chw_srgb_to_linear_chw_gpu(
                splat_srgb_chw.ptr<float>(), num_pixels,
                bufs.splat_lin_chw.ptr<float>(), stream);

            // Load 4-band mask classified as MaskPixelClass (Keep/Sky/Ignore) via nearest-neighbor resize.
            load_camera_mask_gpu(cam, w, h, mask_mode, stream, bufs.mask_hw);
            const std::uint8_t* mask_ptr = bufs.mask_hw.is_valid() ? bufs.mask_hw.ptr<std::uint8_t>() : nullptr;

            // Identical depth-aware bilateral low-pass on both real photo and diffuse SH0 render.
            cuda::BilateralLowPassParams lp_params;
            cuda::bilateral_low_pass_masked_gpu(
                bufs.photo_lin_chw.ptr<float>(),
                bufs.median_depth_hw.ptr<float>(),
                mask_ptr,
                w, h, lp_params,
                bufs.tmp_chw.ptr<float>(),
                bufs.photo_low_chw.ptr<float>(),
                stream);
            cuda::bilateral_low_pass_masked_gpu(
                bufs.splat_lin_chw.ptr<float>(),
                bufs.median_depth_hw.ptr<float>(),
                mask_ptr,
                w, h, lp_params,
                bufs.tmp_chw.ptr<float>(),
                bufs.splat_low_chw.ptr<float>(),
                stream);

            const MeshCameraView view = make_mesh_camera_view(cam, w, h);
            cuda::mesh_bake_accumulate_gpu(
                d_samples, num_samples, view, view_index,
                bufs.photo_lin_chw.ptr<float>(),
                bufs.photo_low_chw.ptr<float>(),
                bufs.splat_lin_chw.ptr<float>(),
                bufs.splat_low_chw.ptr<float>(),
                bufs.median_depth_hw.ptr<float>(),
                mask_ptr,
                bake_params,
                d_photo_acc, d_photo_w, d_fb_acc, d_fb_w,
                stream);

            if (const cudaError_t err = cudaStreamSynchronize(stream); err != cudaSuccess) {
                return std::unexpected(std::format(
                    "Bake accumulation sync failed on view '{}': {}",
                    cam.image_name(), cudaGetErrorString(err)));
            }
            return {};
        }

        [[nodiscard]] std::expected<std::vector<FaceViewSelection>, std::string> score_mesh_set_views(
            const std::vector<const TriangleMesh*>& meshes,
            const MeshInputScene& scene,
            const SplatMeshSettings& settings,
            const MeshProgressCallback& progress,
            const float progress_start,
            const float progress_end,
            const std::stop_token stop,
            const int scoring_max_width) {
            if (const auto valid = settings.validate(); !valid) {
                return std::unexpected(valid.error());
            }
            if (stop.stop_requested()) {
                return std::unexpected("Cancelled before face view scoring");
            }

            std::vector<FaceViewSelection> results(meshes.size());
            bool any_faces = false;
            for (std::size_t m = 0; m < meshes.size(); ++m) {
                if (meshes[m] == nullptr) {
                    return std::unexpected(std::format("score_mesh_set_views received null mesh at index {}", m));
                }
                const std::size_t nf = meshes[m]->faces.size();
                results[m].best_view.assign(nf, -1);
                results[m].best_score.assign(nf, 0.0f);
                results[m].visible_view_count.assign(nf, 0u);
                results[m].unseen_face_mask.assign(nf, 1u);
                results[m].unseen_face_count = nf;
                if (nf > 0u) {
                    any_faces = true;
                }
            }
            if (!any_faces) {
                return results;
            }
            if (!scene.model || scene.model->size() == 0) {
                return std::unexpected("score_mesh_face_views requires a non-empty splat model");
            }
            if (const auto cam_ok = validate_cameras_non_null(scene.cameras, "score_mesh_face_views"); !cam_ok) {
                return std::unexpected(cam_ok.error());
            }

            struct MeshScoreGpuState {
                std::size_t num_faces = 0u;
                CudaRawBuffer d_faces;
                core::Tensor d_best_score;
                core::Tensor d_best_view;
                core::Tensor d_vis_count;
            };

            try {
                const cudaStream_t stream = core::getCurrentCUDAStream();
                std::vector<MeshScoreGpuState> states;
                states.reserve(meshes.size());
                for (std::size_t m = 0; m < meshes.size(); ++m) {
                    const std::size_t nf = meshes[m]->faces.size();
                    if (nf == 0u) {
                        states.emplace_back();
                        continue;
                    }
                    auto face_data = build_face_data(*meshes[m]);
                    if (!face_data) {
                        return std::unexpected(face_data.error());
                    }
                    MeshScoreGpuState st;
                    st.num_faces = nf;
                    st.d_faces = CudaRawBuffer(face_data->size() * sizeof(cuda::BakeFaceData), stream);
                    if (const cudaError_t err = cudaMemcpyAsync(
                            st.d_faces.ptr, face_data->data(),
                            face_data->size() * sizeof(cuda::BakeFaceData),
                            cudaMemcpyHostToDevice, stream);
                        err != cudaSuccess) {
                        return std::unexpected(std::format(
                            "Face buffer upload failed: {}", cudaGetErrorString(err)));
                    }
                    st.d_best_score = core::Tensor::zeros({nf}, core::Device::CUDA, core::DataType::Float32);
                    st.d_best_view = core::Tensor::empty({nf}, core::Device::CUDA, core::DataType::Int32);
                    st.d_vis_count = core::Tensor::zeros({nf}, core::Device::CUDA, core::DataType::Int32);
                    st.d_best_score.set_stream(stream);
                    st.d_best_view.set_stream(stream);
                    st.d_vis_count.set_stream(stream);
                    if (const cudaError_t err = cudaMemsetAsync(
                            st.d_best_view.ptr<std::int32_t>(), 0xFF, nf * sizeof(std::int32_t), stream);
                        err != cudaSuccess) {
                        return std::unexpected(std::format(
                            "best_view buffer init failed: {}", cudaGetErrorString(err)));
                    }
                    states.push_back(std::move(st));
                }

                core::Tensor bg_color = core::Tensor::zeros({3u}, core::Device::CUDA, core::DataType::Float32);
                core::Tensor d_median_depth;
                core::Tensor d_mask;
                core::SplatData& model = const_cast<core::SplatData&>(*scene.model);
                const int cap_width = resolve_scoring_max_width(settings, scoring_max_width);
                const cuda::FaceScoreParams score_params;

                // Render depth + median_depth exactly ONCE per view and score all M meshes while resident.
                for (std::size_t vi = 0; vi < scene.cameras.size(); ++vi) {
                    if (stop.stop_requested()) {
                        return std::unexpected("Cancelled during face view scoring");
                    }
                    core::Camera& cam = *scene.cameras[vi];
                    const auto [nw, nh] = resolve_camera_native_dims(cam);
                    const auto [w, h] = core::resized_image_dimensions(nw, nh, 1, cap_width);
                    if (w <= 0 || h <= 0) {
                        continue;
                    }
                    if (const auto rd = render_depth_and_median_depth(
                            cam, model, w, h, bg_color, stream, d_median_depth);
                        !rd) {
                        return std::unexpected(rd.error());
                    }
                    load_camera_mask_gpu(cam, w, h, scene.mask_mode, stream, d_mask);
                    const std::uint8_t* mask_ptr =
                        d_mask.is_valid() ? d_mask.ptr<std::uint8_t>() : nullptr;
                    const MeshCameraView view = make_mesh_camera_view(cam, w, h);

                    for (std::size_t m = 0; m < states.size(); ++m) {
                        auto& st = states[m];
                        if (st.num_faces == 0u) {
                            continue;
                        }
                        cuda::score_mesh_faces_view_gpu(
                            st.d_faces.as<cuda::BakeFaceData>(),
                            static_cast<std::uint64_t>(st.num_faces),
                            view,
                            static_cast<std::int32_t>(vi),
                            d_median_depth.ptr<float>(),
                            mask_ptr,
                            score_params,
                            st.d_best_score.ptr<float>(),
                            st.d_best_view.ptr<std::int32_t>(),
                            reinterpret_cast<std::uint32_t*>(st.d_vis_count.ptr<std::int32_t>()),
                            stream);
                    }
                    if (const cudaError_t err = cudaStreamSynchronize(stream); err != cudaSuccess) {
                        return std::unexpected(std::format(
                            "Face scoring sync failed on view '{}': {}",
                            cam.image_name(), cudaGetErrorString(err)));
                    }
                    if (progress) {
                        const float frac = static_cast<float>(vi + 1u) /
                                           static_cast<float>(scene.cameras.size());
                        progress({MeshStage::Baking,
                                  progress_start + (progress_end - progress_start) * frac,
                                  std::format("Scoring view {}/{}", vi + 1u, scene.cameras.size())});
                    }
                }

                for (std::size_t m = 0; m < states.size(); ++m) {
                    auto& st = states[m];
                    if (st.num_faces == 0u) {
                        continue;
                    }
                    auto& res = results[m];
                    res.best_score = st.d_best_score.cpu().contiguous().to_vector();
                    const core::Tensor bv_cpu = st.d_best_view.cpu().contiguous();
                    const core::Tensor vc_cpu = st.d_vis_count.cpu().contiguous();
                    const auto* bv_ptr = bv_cpu.ptr<std::int32_t>();
                    const auto* vc_ptr = reinterpret_cast<const std::uint32_t*>(vc_cpu.ptr<std::int32_t>());
                    res.unseen_face_count = 0u;
                    for (std::size_t f = 0; f < st.num_faces; ++f) {
                        res.best_view[f] = bv_ptr[f];
                        res.visible_view_count[f] = vc_ptr[f];
                        const bool unseen = (vc_ptr[f] == 0u || bv_ptr[f] < 0);
                        res.unseen_face_mask[f] = unseen ? 1u : 0u;
                        if (unseen) {
                            ++res.unseen_face_count;
                        }
                    }
                }
                return results;
            } catch (const std::exception& e) {
                return std::unexpected(std::format("Face view scoring failed: {}", e.what()));
            }
        }

        [[nodiscard]] cuda::BakeAccumulateParams make_bake_params(const SplatMeshSettings& settings) noexcept {
            cuda::BakeAccumulateParams bp;
            bp.low_freq_epsilon = settings.low_freq_epsilon;
            bp.detail_ratio_min = settings.detail_ratio_min;
            bp.detail_ratio_max = settings.detail_ratio_max;
            return bp;
        }

    } // namespace

    void sharpen_page_2d(
        const std::span<std::uint8_t> rgb,
        const int side,
        const float amount) {
        if (side <= 0 || amount <= 0.0f || !std::isfinite(amount)) {
            return;
        }
        const std::size_t expected =
            static_cast<std::size_t>(side) * static_cast<std::size_t>(side) * 3u;
        if (rgb.size() != expected) {
            throw std::invalid_argument("sharpen_page_2d: rgb span size does not match side * side * 3");
        }

        // Strictly symmetric 5-tap separable Gaussian kernel: [1, 4, 6, 4, 1] / 16.
        constexpr std::array<float, 5> kWeights = {0.0625f, 0.25f, 0.375f, 0.25f, 0.0625f};
        std::vector<float> tmp(expected, 0.0f);

        // Pass 1: horizontal 1D Gaussian blur.
        for (int y = 0; y < side; ++y) {
            const std::size_t row = static_cast<std::size_t>(y) * static_cast<std::size_t>(side);
            for (int x = 0; x < side; ++x) {
                float sr = 0.0f;
                float sg = 0.0f;
                float sb = 0.0f;
                for (int k = -2; k <= 2; ++k) {
                    const int sx = std::clamp(x + k, 0, side - 1);
                    const std::size_t sidx = (row + static_cast<std::size_t>(sx)) * 3u;
                    const float w = kWeights[static_cast<std::size_t>(k + 2)];
                    sr += w * static_cast<float>(rgb[sidx + 0u]);
                    sg += w * static_cast<float>(rgb[sidx + 1u]);
                    sb += w * static_cast<float>(rgb[sidx + 2u]);
                }
                const std::size_t didx = (row + static_cast<std::size_t>(x)) * 3u;
                tmp[didx + 0u] = sr;
                tmp[didx + 1u] = sg;
                tmp[didx + 2u] = sb;
            }
        }

        // Pass 2: vertical 1D Gaussian blur followed by unsharp masking.
        for (int y = 0; y < side; ++y) {
            for (int x = 0; x < side; ++x) {
                float br = 0.0f;
                float bg = 0.0f;
                float bb = 0.0f;
                for (int k = -2; k <= 2; ++k) {
                    const int sy = std::clamp(y + k, 0, side - 1);
                    const std::size_t sidx =
                        (static_cast<std::size_t>(sy) * static_cast<std::size_t>(side) +
                         static_cast<std::size_t>(x)) *
                        3u;
                    const float w = kWeights[static_cast<std::size_t>(k + 2)];
                    br += w * tmp[sidx + 0u];
                    bg += w * tmp[sidx + 1u];
                    bb += w * tmp[sidx + 2u];
                }
                const std::size_t didx =
                    (static_cast<std::size_t>(y) * static_cast<std::size_t>(side) +
                     static_cast<std::size_t>(x)) *
                    3u;
                const float orig_r = static_cast<float>(rgb[didx + 0u]);
                const float orig_g = static_cast<float>(rgb[didx + 1u]);
                const float orig_b = static_cast<float>(rgb[didx + 2u]);
                rgb[didx + 0u] = static_cast<std::uint8_t>(std::clamp(std::lround(orig_r + amount * (orig_r - br)), 0L, 255L));
                rgb[didx + 1u] = static_cast<std::uint8_t>(std::clamp(std::lround(orig_g + amount * (orig_g - bg)), 0L, 255L));
                rgb[didx + 2u] = static_cast<std::uint8_t>(std::clamp(std::lround(orig_b + amount * (orig_b - bb)), 0L, 255L));
            }
        }
    }

    std::size_t inpaint_covered_chart_pixels(
        const std::span<std::uint8_t> rgb,
        const std::span<std::uint8_t> valid_mask,
        const std::span<const std::uint8_t> covered_mask,
        const int side,
        const int max_rings) {
        if (side <= 0) {
            return 0u;
        }
        const std::size_t pixel_count =
            static_cast<std::size_t>(side) * static_cast<std::size_t>(side);
        if (rgb.size() != pixel_count * 3u ||
            valid_mask.size() != pixel_count ||
            covered_mask.size() != pixel_count) {
            throw std::invalid_argument("inpaint_covered_chart_pixels: buffer sizes do not match side");
        }

        std::vector<std::size_t> pending;
        for (std::size_t i = 0; i < pixel_count; ++i) {
            if (covered_mask[i] != 0u && valid_mask[i] == 0u) {
                pending.push_back(i);
            }
        }
        if (pending.empty()) {
            return 0u;
        }

        constexpr int kOffsets[8][2] = {
            {-1, 0}, {1, 0}, {0, -1}, {0, 1},
            {-1, -1}, {1, -1}, {-1, 1}, {1, 1},
        };
        struct RingFill {
            std::size_t pidx;
            std::uint8_t r;
            std::uint8_t g;
            std::uint8_t b;
        };

        std::size_t filled_total = 0u;
        std::vector<RingFill> ring_fills;
        std::vector<std::size_t> next_pending;
        ring_fills.reserve(pending.size());
        next_pending.reserve(pending.size());

        for (int ring = 0; ring < max_rings && !pending.empty(); ++ring) {
            ring_fills.clear();
            next_pending.clear();
            for (const std::size_t pidx : pending) {
                const int x = static_cast<int>(pidx % static_cast<std::size_t>(side));
                const int y = static_cast<int>(pidx / static_cast<std::size_t>(side));
                int sr = 0;
                int sg = 0;
                int sb = 0;
                int count = 0;
                for (const auto& off : kOffsets) {
                    const int nx = x + off[0];
                    const int ny = y + off[1];
                    if (nx < 0 || nx >= side || ny < 0 || ny >= side) {
                        continue;
                    }
                    const std::size_t nidx =
                        static_cast<std::size_t>(ny) * static_cast<std::size_t>(side) +
                        static_cast<std::size_t>(nx);
                    if (valid_mask[nidx] != 0u) {
                        sr += rgb[nidx * 3u + 0u];
                        sg += rgb[nidx * 3u + 1u];
                        sb += rgb[nidx * 3u + 2u];
                        ++count;
                    }
                }
                if (count > 0) {
                    ring_fills.push_back({
                        pidx,
                        static_cast<std::uint8_t>((sr + count / 2) / count),
                        static_cast<std::uint8_t>((sg + count / 2) / count),
                        static_cast<std::uint8_t>((sb + count / 2) / count),
                    });
                } else {
                    next_pending.push_back(pidx);
                }
            }
            if (ring_fills.empty()) {
                break;
            }
            // Commit newly filled ring entries atomically without double-buffer oscillation.
            for (const RingFill& f : ring_fills) {
                rgb[f.pidx * 3u + 0u] = f.r;
                rgb[f.pidx * 3u + 1u] = f.g;
                rgb[f.pidx * 3u + 2u] = f.b;
                valid_mask[f.pidx] = 1u;
            }
            filled_total += ring_fills.size();
            pending.swap(next_pending);
        }

        // Neutral gray fallback only for disconnected chart islands with zero valid views.
        for (const std::size_t pidx : pending) {
            rgb[pidx * 3u + 0u] = 128u;
            rgb[pidx * 3u + 1u] = 128u;
            rgb[pidx * 3u + 2u] = 128u;
            valid_mask[pidx] = 1u;
            ++filled_total;
        }
        return filled_total;
    }

    std::size_t fill_uncolored_vertex_colors(
        const TriangleMesh& mesh,
        const std::span<glm::u8vec3> colors,
        const std::span<std::uint8_t> has_color,
        const int max_iters) {
        const std::size_t vcount = mesh.vertices.size();
        if (colors.size() != vcount || has_color.size() != vcount) {
            throw std::invalid_argument("fill_uncolored_vertex_colors: span sizes do not match mesh vertex count");
        }
        if (vcount == 0u || max_iters <= 0) {
            return 0u;
        }

        struct VertexFill {
            std::size_t v;
            glm::u8vec3 color;
        };
        std::size_t filled_total = 0u;
        std::vector<VertexFill> fills;
        std::vector<std::array<int, 3>> sums(vcount, {0, 0, 0});
        std::vector<int> counts(vcount, 0);

        for (int iter = 0; iter < max_iters; ++iter) {
            std::fill(sums.begin(), sums.end(), std::array<int, 3>{0, 0, 0});
            std::fill(counts.begin(), counts.end(), 0);
            fills.clear();

            for (const glm::uvec3 tri : mesh.faces) {
                if (tri.x >= vcount || tri.y >= vcount || tri.z >= vcount) {
                    continue;
                }
                for (int a = 0; a < 3; ++a) {
                    const std::uint32_t va = tri[a];
                    if (has_color[va] != 0u) {
                        continue;
                    }
                    for (int b = 0; b < 3; ++b) {
                        if (a == b) {
                            continue;
                        }
                        const std::uint32_t vb = tri[b];
                        if (has_color[vb] != 0u) {
                            sums[va][0] += colors[vb].r;
                            sums[va][1] += colors[vb].g;
                            sums[va][2] += colors[vb].b;
                            ++counts[va];
                        }
                    }
                }
            }
            for (std::size_t v = 0; v < vcount; ++v) {
                if (has_color[v] == 0u && counts[v] > 0) {
                    const int c = counts[v];
                    fills.push_back({
                        v,
                        {
                            static_cast<std::uint8_t>((sums[v][0] + c / 2) / c),
                            static_cast<std::uint8_t>((sums[v][1] + c / 2) / c),
                            static_cast<std::uint8_t>((sums[v][2] + c / 2) / c),
                        },
                    });
                }
            }
            if (fills.empty()) {
                break;
            }
            // Commit newly filled vertices atomically without double-buffer oscillation.
            for (const VertexFill& f : fills) {
                colors[f.v] = f.color;
                has_color[f.v] = 1u;
            }
            filled_total += fills.size();
        }
        return filled_total;
    }

    void dilate_page_charts(
        const std::span<std::uint8_t> rgb,
        const std::span<std::uint8_t> valid_mask,
        const int side,
        const int rings) {
        if (side <= 0 || rings <= 0) {
            return;
        }
        const std::size_t pixel_count =
            static_cast<std::size_t>(side) * static_cast<std::size_t>(side);
        if (rgb.size() != pixel_count * 3u || valid_mask.size() != pixel_count) {
            throw std::invalid_argument("dilate_page_charts: buffer sizes do not match side");
        }

        constexpr int kOffsets[8][2] = {
            {-1, 0}, {1, 0}, {0, -1}, {0, 1},
            {-1, -1}, {1, -1}, {-1, 1}, {1, 1},
        };
        std::vector<std::uint8_t> next_rgb(rgb.begin(), rgb.end());
        std::vector<std::uint8_t> next_valid(valid_mask.begin(), valid_mask.end());

        for (int ring = 0; ring < rings; ++ring) {
            bool changed = false;
            for (int y = 0; y < side; ++y) {
                for (int x = 0; x < side; ++x) {
                    const std::size_t pidx =
                        static_cast<std::size_t>(y) * static_cast<std::size_t>(side) +
                        static_cast<std::size_t>(x);
                    if (valid_mask[pidx] != 0u) {
                        continue;
                    }
                    int sr = 0;
                    int sg = 0;
                    int sb = 0;
                    int count = 0;
                    for (const auto& off : kOffsets) {
                        const int nx = x + off[0];
                        const int ny = y + off[1];
                        if (nx < 0 || nx >= side || ny < 0 || ny >= side) {
                            continue;
                        }
                        const std::size_t nidx =
                            static_cast<std::size_t>(ny) * static_cast<std::size_t>(side) +
                            static_cast<std::size_t>(nx);
                        if (valid_mask[nidx] != 0u) {
                            sr += rgb[nidx * 3u + 0u];
                            sg += rgb[nidx * 3u + 1u];
                            sb += rgb[nidx * 3u + 2u];
                            ++count;
                        }
                    }
                    if (count > 0) {
                        next_rgb[pidx * 3u + 0u] = static_cast<std::uint8_t>((sr + count / 2) / count);
                        next_rgb[pidx * 3u + 1u] = static_cast<std::uint8_t>((sg + count / 2) / count);
                        next_rgb[pidx * 3u + 2u] = static_cast<std::uint8_t>((sb + count / 2) / count);
                        next_valid[pidx] = 1u;
                        changed = true;
                    }
                }
            }
            if (!changed) {
                break;
            }
            std::copy(next_rgb.begin(), next_rgb.end(), rgb.begin());
            std::copy(next_valid.begin(), next_valid.end(), valid_mask.begin());
        }
    }

    std::expected<FaceViewSelection, std::string> score_mesh_face_views(
        const TriangleMesh& mesh,
        const MeshInputScene& scene,
        const SplatMeshSettings& settings,
        const MeshProgressCallback& progress,
        const std::stop_token stop,
        const int scoring_max_width) {
        const std::vector<const TriangleMesh*> single = {&mesh};
        auto res = score_mesh_set_views(
            single, scene, settings, progress, 0.0f, 100.0f, stop, scoring_max_width);
        if (!res) {
            return std::unexpected(res.error());
        }
        return std::move((*res)[0]);
    }

    std::expected<void, std::string> bake_vertex_colors(
        TriangleMesh& mesh,
        const MeshInputScene& scene,
        const SplatMeshSettings& settings,
        const MeshProgressCallback& progress,
        const std::stop_token stop,
        const FaceViewSelection* precomputed_selection) {
        if (const auto valid = settings.validate(); !valid) {
            return std::unexpected(valid.error());
        }
        if (stop.stop_requested()) {
            return std::unexpected("Cancelled before vertex color baking");
        }
        const std::size_t vcount = mesh.vertices.size();
        if (vcount == 0u || mesh.faces.empty()) {
            mesh.colors.assign(vcount, glm::u8vec3(128u));
            return {};
        }
        if (!scene.model || scene.model->size() == 0) {
            return std::unexpected("bake_vertex_colors requires a non-empty splat model");
        }
        if (const auto cam_ok = validate_cameras_non_null(scene.cameras, "bake_vertex_colors"); !cam_ok) {
            return std::unexpected(cam_ok.error());
        }
        if (mesh.normals.size() != vcount) {
            compute_vertex_normals(mesh);
        }

        FaceViewSelection owned_sel;
        const FaceViewSelection* sel_ptr = nullptr;
        if (precomputed_selection != nullptr &&
            precomputed_selection->best_score.size() == mesh.faces.size() &&
            precomputed_selection->best_view.size() == mesh.faces.size()) {
            sel_ptr = precomputed_selection;
        } else {
            auto sel = score_mesh_face_views(mesh, scene, settings, progress, stop, kDefaultScoringMaxWidth);
            if (!sel) {
                return std::unexpected(sel.error());
            }
            owned_sel = std::move(*sel);
            sel_ptr = &owned_sel;
        }

        std::vector<float> best_vscore(vcount, 0.0f);
        std::vector<std::int32_t> best_vview(vcount, -1);
        for (std::size_t f = 0; f < mesh.faces.size(); ++f) {
            const float sc = sel_ptr->best_score[f];
            const std::int32_t bv = sel_ptr->best_view[f];
            if (bv < 0 || !(sc > 0.0f)) {
                continue;
            }
            const glm::uvec3 tri = mesh.faces[f];
            for (int k = 0; k < 3; ++k) {
                const std::uint32_t vi = tri[k];
                if (vi < vcount && sc > best_vscore[vi]) {
                    best_vscore[vi] = sc;
                    best_vview[vi] = bv;
                }
            }
        }

        std::vector<cuda::BakeTexelSample> host_samples(vcount);
        for (std::size_t i = 0; i < vcount; ++i) {
            const glm::vec3 p = mesh.vertices[i];
            const glm::vec3 n = mesh.normals[i];
            host_samples[i] = {p.x, p.y, p.z, n.x, n.y, n.z, best_vview[i]};
        }

        // Vertex colors only sample at mesh vertex spacing, so cap vertex-color render width
        // to extract_max_width (if narrower than texture_max_width) for much faster PLY export.
        SplatMeshSettings vtx_settings = settings;
        if (settings.extract_max_width > 0) {
            vtx_settings.texture_max_width =
                (settings.texture_max_width > 0)
                    ? std::min(settings.texture_max_width, settings.extract_max_width)
                    : settings.extract_max_width;
        }
        try {
            const cudaStream_t stream = core::getCurrentCUDAStream();
            auto max_texels_res = compute_max_texels_per_batch(scene.cameras, vtx_settings.texture_max_width);
            if (!max_texels_res) {
                return std::unexpected(max_texels_res.error());
            }
            const std::size_t chunk_cap = *max_texels_res;
            const cuda::BakeAccumulateParams bake_params = make_bake_params(vtx_settings);
            core::Tensor bg_color = core::Tensor::zeros({3u}, core::Device::CUDA, core::DataType::Float32);
            core::SplatData& model = const_cast<core::SplatData&>(*scene.model);
            BakeAccumulateBuffers bufs;

            std::vector<glm::u8vec3> out_colors(vcount, glm::u8vec3(128u));
            std::vector<std::uint8_t> has_color(vcount, 0u);

            const std::size_t num_chunks = (vcount + chunk_cap - 1u) / chunk_cap;
            for (std::size_t ci = 0; ci < num_chunks; ++ci) {
                const std::size_t begin = ci * chunk_cap;
                const std::size_t count = std::min(chunk_cap, vcount - begin);

                CudaRawBuffer d_samples(count * sizeof(cuda::BakeTexelSample), stream);
                if (const cudaError_t err = cudaMemcpyAsync(
                        d_samples.ptr, host_samples.data() + begin,
                        count * sizeof(cuda::BakeTexelSample),
                        cudaMemcpyHostToDevice, stream);
                    err != cudaSuccess) {
                    return std::unexpected(std::format(
                        "Vertex bake sample upload failed: {}", cudaGetErrorString(err)));
                }
                core::Tensor d_photo_acc = core::Tensor::zeros({count, 3u}, core::Device::CUDA, core::DataType::Float32);
                core::Tensor d_photo_w = core::Tensor::zeros({count}, core::Device::CUDA, core::DataType::Float32);
                core::Tensor d_fb_acc = core::Tensor::zeros({count, 3u}, core::Device::CUDA, core::DataType::Float32);
                core::Tensor d_fb_w = core::Tensor::zeros({count}, core::Device::CUDA, core::DataType::Float32);
                d_photo_acc.set_stream(stream);
                d_photo_w.set_stream(stream);
                d_fb_acc.set_stream(stream);
                d_fb_w.set_stream(stream);

                for (std::size_t vi = 0; vi < scene.cameras.size(); ++vi) {
                    if (stop.stop_requested()) {
                        return std::unexpected("Cancelled during vertex color baking");
                    }
                    if (const auto res = run_bake_view_onto_samples(
                            *scene.cameras[vi], model, static_cast<std::int32_t>(vi),
                            scene.mask_mode, vtx_settings, bake_params, bg_color, stream, bufs,
                            d_samples.as<cuda::BakeTexelSample>(),
                            static_cast<std::uint64_t>(count),
                            d_photo_acc.ptr<float>(), d_photo_w.ptr<float>(),
                            d_fb_acc.ptr<float>(), d_fb_w.ptr<float>());
                        !res) {
                        return std::unexpected(res.error());
                    }
                    if (progress) {
                        const float frac =
                            (static_cast<float>(ci) +
                             static_cast<float>(vi + 1u) / static_cast<float>(scene.cameras.size())) /
                            static_cast<float>(num_chunks);
                        progress({MeshStage::Baking, frac * 100.0f,
                                  std::format("Baking vertex colors view {}/{}",
                                              vi + 1u, scene.cameras.size())});
                    }
                }

                const auto h_pa = d_photo_acc.cpu().contiguous().to_vector();
                const auto h_pw = d_photo_w.cpu().contiguous().to_vector();
                const auto h_fa = d_fb_acc.cpu().contiguous().to_vector();
                const auto h_fw = d_fb_w.cpu().contiguous().to_vector();
                for (std::size_t i = 0; i < count; ++i) {
                    const std::size_t gv = begin + i;
                    if (h_pw[i] > 0.0f) {
                        const float inv_w = 1.0f / h_pw[i];
                        out_colors[gv] = {
                            linear_to_srgb_u8(h_pa[i * 3u + 0u] * inv_w),
                            linear_to_srgb_u8(h_pa[i * 3u + 1u] * inv_w),
                            linear_to_srgb_u8(h_pa[i * 3u + 2u] * inv_w),
                        };
                        has_color[gv] = 1u;
                    } else if (h_fw[i] > 0.0f) {
                        const float inv_w = 1.0f / h_fw[i];
                        out_colors[gv] = {
                            linear_to_srgb_u8(h_fa[i * 3u + 0u] * inv_w),
                            linear_to_srgb_u8(h_fa[i * 3u + 1u] * inv_w),
                            linear_to_srgb_u8(h_fa[i * 3u + 2u] * inv_w),
                        };
                        has_color[gv] = 1u;
                    }
                }
            }

            // Fill remaining uncolored vertices from adjacent valid vertices along mesh faces.
            (void)fill_uncolored_vertex_colors(mesh, out_colors, has_color, 8);

            mesh.colors = std::move(out_colors);
            return {};
        } catch (const std::exception& e) {
            return std::unexpected(std::format("Vertex color baking failed: {}", e.what()));
        }
    }

    std::expected<BakeStats, std::string> bake_atlas_textures(
        const std::vector<UnwrapResult*>& unwrapped,
        const MeshInputScene& scene,
        PageStore& page_store,
        const SplatMeshSettings& settings,
        const MeshProgressCallback& progress,
        const std::stop_token stop) {
        if (const auto valid = settings.validate(); !valid) {
            return std::unexpected(valid.error());
        }
        if (stop.stop_requested()) {
            return std::unexpected("Cancelled before atlas texture baking");
        }
        if (!page_store.is_open()) {
            return std::unexpected("bake_atlas_textures requires an open PageStore");
        }
        if (!scene.model || scene.model->size() == 0) {
            return std::unexpected("bake_atlas_textures requires a non-empty splat model");
        }
        if (const auto cam_ok = validate_cameras_non_null(scene.cameras, "bake_atlas_textures"); !cam_ok) {
            return std::unexpected(cam_ok.error());
        }

        std::size_t total_pages = 0u;
        for (std::size_t u = 0; u < unwrapped.size(); ++u) {
            const UnwrapResult* item = unwrapped[u];
            if (item == nullptr) {
                return std::unexpected(std::format("unwrapped[{}] is null", u));
            }
            const TriangleMesh& m = item->mesh;
            if (!m.faces.empty()) {
                if (m.uvs.size() != m.vertices.size()) {
                    return std::unexpected(std::format("unwrapped[{}] has mismatched UV count", u));
                }
                if (m.face_page.size() != m.faces.size()) {
                    return std::unexpected(std::format("unwrapped[{}] has mismatched face_page count", u));
                }
            }
            for (const int sz : item->page_sizes) {
                if (sz <= 0) {
                    return std::unexpected(std::format("unwrapped[{}] has non-positive page size {}", u, sz));
                }
            }
            total_pages += item->page_sizes.size();
        }
        if (page_store.page_count() < total_pages) {
            return std::unexpected(std::format(
                "PageStore capacity ({}) is smaller than required page count ({})",
                page_store.page_count(), total_pages));
        }

        BakeStats stats;
        if (total_pages == 0u) {
            return stats;
        }

        // Step 1: Score ALL unwrapped meshes in a single V-view depth pass (not M * V renders).
        std::vector<const TriangleMesh*> score_meshes;
        score_meshes.reserve(unwrapped.size());
        for (const UnwrapResult* item : unwrapped) {
            score_meshes.push_back(&item->mesh);
        }
        auto selections = score_mesh_set_views(
            score_meshes, scene, settings, progress, 0.0f, 20.0f, stop, kDefaultScoringMaxWidth);
        if (!selections) {
            return std::unexpected(selections.error());
        }
        std::vector<std::vector<std::int32_t>> mesh_best_views(unwrapped.size());
        for (std::size_t u = 0; u < unwrapped.size(); ++u) {
            mesh_best_views[u] = std::move((*selections)[u].best_view);
        }

        // Step 2: Single-pass CPU texel rasterization cached once per page.
        std::vector<PageEntry> pages;
        pages.reserve(total_pages);
        std::size_t global_page_id = 0u;
        for (std::size_t u = 0; u < unwrapped.size(); ++u) {
            const UnwrapResult& item = *unwrapped[u];
            for (std::size_t lp = 0; lp < item.page_sizes.size(); ++lp) {
                if (stop.stop_requested()) {
                    return std::unexpected("Cancelled during UV page rasterization");
                }
                PageEntry entry;
                entry.global_page_id = global_page_id++;
                entry.unwrap_index = u;
                entry.local_page_index = static_cast<int>(lp);
                entry.side = item.page_sizes[lp];
                entry.texels = rasterize_page_texels_cpu(
                    item.mesh, entry.local_page_index, entry.side, mesh_best_views[u]);
                const std::size_t tc = entry.texels.size();
                entry.photo_accum_rgb.assign(tc * 3u, 0.0f);
                entry.photo_weight.assign(tc, 0.0f);
                entry.fallback_accum_rgb.assign(tc * 3u, 0.0f);
                entry.fallback_weight.assign(tc, 0.0f);
                stats.total_covered_texels += tc;
                pages.push_back(std::move(entry));
            }
        }

        try {
            // Step 3: Partition pages into VRAM-budgeted batches, splitting oversized pages into strips.
            auto max_texels_res = compute_max_texels_per_batch(scene.cameras, settings.texture_max_width);
            if (!max_texels_res) {
                return std::unexpected(max_texels_res.error());
            }
            const std::size_t max_texels_per_batch = *max_texels_res;

            std::vector<TexelBatch> batches;
            TexelBatch current;
            for (std::size_t pi = 0; pi < pages.size(); ++pi) {
                const std::size_t tc = pages[pi].texels.size();
                if (tc == 0u) {
                    continue;
                }
                std::size_t offset = 0u;
                while (offset < tc) {
                    if (current.total_texels == max_texels_per_batch) {
                        batches.push_back(std::move(current));
                        current = {};
                    }
                    const std::size_t room = max_texels_per_batch - current.total_texels;
                    const std::size_t take = std::min(room, tc - offset);
                    current.slices.push_back({pi, offset, take});
                    current.total_texels += take;
                    ++pages[pi].remaining_strips;
                    offset += take;
                }
            }
            if (!current.slices.empty()) {
                batches.push_back(std::move(current));
            }

            // Immediately compose any zero-texel pages cleanly.
            for (auto& p : pages) {
                if (p.remaining_strips == 0u) {
                    if (const auto cs = compose_and_store_page(p, page_store, settings, stats); !cs) {
                        return std::unexpected(cs.error());
                    }
                }
            }

            // Step 4: Execute single-pass RGB_D + median_depth view loop per VRAM-budgeted batch.
            const cudaStream_t stream = core::getCurrentCUDAStream();
            const cuda::BakeAccumulateParams bake_params = make_bake_params(settings);
            core::Tensor bg_color = core::Tensor::zeros({3u}, core::Device::CUDA, core::DataType::Float32);
            core::SplatData& model = const_cast<core::SplatData&>(*scene.model);
            BakeAccumulateBuffers bufs;
            stats.batches = batches.size();

            for (std::size_t bi = 0; bi < batches.size(); ++bi) {
                if (stop.stop_requested()) {
                    return std::unexpected("Cancelled before texture bake batch");
                }
                const TexelBatch& batch = batches[bi];
                std::vector<cuda::BakeTexelSample> batch_samples;
                batch_samples.reserve(batch.total_texels);
                for (const BatchSlice& sl : batch.slices) {
                    const auto& texels = pages[sl.page_entry_idx].texels;
                    for (std::size_t k = 0; k < sl.count; ++k) {
                        batch_samples.push_back(texels[sl.begin + k].sample);
                    }
                }

                core::CudaMemoryPool::instance().trim_cached_memory();
                CudaRawBuffer d_samples(batch.total_texels * sizeof(cuda::BakeTexelSample), stream);
                if (const cudaError_t err = cudaMemcpyAsync(
                        d_samples.ptr, batch_samples.data(),
                        batch.total_texels * sizeof(cuda::BakeTexelSample),
                        cudaMemcpyHostToDevice, stream);
                    err != cudaSuccess) {
                    return std::unexpected(std::format(
                        "Batch sample upload failed: {}", cudaGetErrorString(err)));
                }
                std::vector<cuda::BakeTexelSample>().swap(batch_samples);

                core::Tensor d_photo_acc = core::Tensor::zeros({batch.total_texels, 3u}, core::Device::CUDA, core::DataType::Float32);
                core::Tensor d_photo_w = core::Tensor::zeros({batch.total_texels}, core::Device::CUDA, core::DataType::Float32);
                core::Tensor d_fb_acc = core::Tensor::zeros({batch.total_texels, 3u}, core::Device::CUDA, core::DataType::Float32);
                core::Tensor d_fb_w = core::Tensor::zeros({batch.total_texels}, core::Device::CUDA, core::DataType::Float32);
                d_photo_acc.set_stream(stream);
                d_photo_w.set_stream(stream);
                d_fb_acc.set_stream(stream);
                d_fb_w.set_stream(stream);

                for (std::size_t vi = 0; vi < scene.cameras.size(); ++vi) {
                    if (stop.stop_requested()) {
                        return std::unexpected("Cancelled during atlas texture baking");
                    }
                    if (const auto res = run_bake_view_onto_samples(
                            *scene.cameras[vi], model, static_cast<std::int32_t>(vi),
                            scene.mask_mode, settings, bake_params, bg_color, stream, bufs,
                            d_samples.as<cuda::BakeTexelSample>(),
                            static_cast<std::uint64_t>(batch.total_texels),
                            d_photo_acc.ptr<float>(), d_photo_w.ptr<float>(),
                            d_fb_acc.ptr<float>(), d_fb_w.ptr<float>());
                        !res) {
                        return std::unexpected(res.error());
                    }
                    ++stats.views_rendered;

                    if (progress) {
                        const float frac =
                            (static_cast<float>(bi) +
                             static_cast<float>(vi + 1u) / static_cast<float>(scene.cameras.size())) /
                            static_cast<float>(std::max<std::size_t>(1u, batches.size()));
                        progress({MeshStage::Baking, 20.0f + frac * 80.0f,
                                  std::format("Baking batch {}/{} view {}/{}",
                                              bi + 1u, batches.size(), vi + 1u, scene.cameras.size())});
                    }
                }

                // Scatter accumulated strips back into host PageEntry buffers and compose completed pages.
                const auto h_pa = d_photo_acc.cpu().contiguous().to_vector();
                const auto h_pw = d_photo_w.cpu().contiguous().to_vector();
                const auto h_fa = d_fb_acc.cpu().contiguous().to_vector();
                const auto h_fw = d_fb_w.cpu().contiguous().to_vector();

                std::size_t cursor = 0u;
                for (const BatchSlice& sl : batch.slices) {
                    PageEntry& entry = pages[sl.page_entry_idx];
                    std::copy_n(h_pa.data() + cursor * 3u, sl.count * 3u,
                                entry.photo_accum_rgb.data() + sl.begin * 3u);
                    std::copy_n(h_pw.data() + cursor, sl.count,
                                entry.photo_weight.data() + sl.begin);
                    std::copy_n(h_fa.data() + cursor * 3u, sl.count * 3u,
                                entry.fallback_accum_rgb.data() + sl.begin * 3u);
                    std::copy_n(h_fw.data() + cursor, sl.count,
                                entry.fallback_weight.data() + sl.begin);
                    cursor += sl.count;
                    if (--entry.remaining_strips == 0u) {
                        if (stop.stop_requested()) {
                            return std::unexpected("Cancelled during page composition");
                        }
                        if (const auto cs = compose_and_store_page(entry, page_store, settings, stats); !cs) {
                            return std::unexpected(cs.error());
                        }
                    }
                }
            }

            if (progress) {
                progress({MeshStage::Baking, 100.0f, "Texture baking complete"});
            }
            return stats;
        } catch (const std::exception& e) {
            return std::unexpected(std::format("Atlas texture baking failed: {}", e.what()));
        }
    }

} // namespace geosun::splat::mesh
