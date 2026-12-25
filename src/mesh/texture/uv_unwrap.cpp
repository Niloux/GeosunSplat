/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "mesh/texture/uv_unwrap.hpp"

#include <xatlas.h>

#include <tbb/blocked_range.h>
#include <tbb/parallel_for.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <format>
#include <limits>
#include <memory>
#include <mutex>

namespace geosun::splat::mesh {

    namespace {

        constexpr double kMinCrossLength = 1e-12;
        constexpr float kUvBoundTolerance = 1e-5f;
        constexpr std::uint32_t kInvalidRemap = std::numeric_limits<std::uint32_t>::max();

        struct AtlasDeleter {
            void operator()(xatlas::Atlas* atlas) const noexcept {
                if (atlas != nullptr) {
                    xatlas::Destroy(atlas);
                }
            }
        };

        void silence_xatlas_stdout_once() noexcept {
            static std::once_flag once;
            std::call_once(once, [] { xatlas::SetPrint(nullptr, false); });
        }

        [[nodiscard]] bool is_finite_vec3(const glm::vec3& v) noexcept {
            return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
        }

        bool xatlas_progress_callback(
            xatlas::ProgressCategory /*category*/,
            int /*progress*/,
            void* user_data) {
            const auto* stop = static_cast<const std::stop_token*>(user_data);
            return stop == nullptr || !stop->stop_requested();
        }

    } // namespace

    std::expected<UnwrapResult, std::string> unwrap_mesh_uvs(
        const TriangleMesh& input,
        const float texel_size,
        const int max_page_size,
        const int padding,
        std::stop_token stop) {
        if (stop.stop_requested()) {
            return std::unexpected("UV unwrap cancelled");
        }
        if (padding < 0) {
            return std::unexpected(std::format(
                "Invalid UV padding {}: must be non-negative", padding));
        }
        if (max_page_size <= 0) {
            return std::unexpected(std::format(
                "Invalid max_page_size {}: must be positive", max_page_size));
        }
        if (max_page_size <= padding * 2) {
            return std::unexpected(std::format(
                "Invalid max_page_size {} for padding {}: page size must exceed 2 * padding",
                max_page_size, padding));
        }
        if (!std::isfinite(texel_size) || texel_size < 0.0f) {
            return std::unexpected(std::format(
                "Invalid texel_size {}: must be finite and non-negative", texel_size));
        }
        const float texels_per_unit = (texel_size > 0.0f) ? (1.0f / texel_size) : 0.0f;
        if (texel_size > 0.0f && !std::isfinite(texels_per_unit)) {
            return std::unexpected(std::format(
                "Invalid texel_size {}: 1.0 / texel_size is not finite", texel_size));
        }

        const bool has_normals = !input.normals.empty();
        if (has_normals && input.normals.size() != input.vertices.size()) {
            return std::unexpected(std::format(
                "Input mesh normals count ({}) does not match vertices count ({})",
                input.normals.size(), input.vertices.size()));
        }
        const bool has_colors = !input.colors.empty();
        if (has_colors && input.colors.size() != input.vertices.size()) {
            return std::unexpected(std::format(
                "Input mesh colors count ({}) does not match vertices count ({})",
                input.colors.size(), input.vertices.size()));
        }

        UnwrapResult result;
        const std::size_t input_vert_count = input.vertices.size();

        std::vector<std::uint32_t> orig_to_compact(input_vert_count, kInvalidRemap);
        std::vector<std::uint32_t> compact_to_orig;
        std::vector<glm::vec3> compact_positions;
        std::vector<glm::vec3> compact_normals;
        std::vector<std::uint32_t> compact_indices;
        compact_indices.reserve(input.faces.size() * 3u);

        auto remap_vertex = [&](const std::uint32_t orig_idx) -> std::uint32_t {
            std::uint32_t& slot = orig_to_compact[orig_idx];
            if (slot != kInvalidRemap) {
                return slot;
            }
            const std::uint32_t next = static_cast<std::uint32_t>(compact_positions.size());
            slot = next;
            compact_to_orig.push_back(orig_idx);
            compact_positions.push_back(input.vertices[orig_idx]);
            if (has_normals) {
                compact_normals.push_back(input.normals[orig_idx]);
            }
            return next;
        };

        for (const glm::uvec3& face : input.faces) {
            if (face.x >= input_vert_count || face.y >= input_vert_count || face.z >= input_vert_count) {
                ++result.dropped_degenerate_faces;
                continue;
            }
            if (face.x == face.y || face.y == face.z || face.z == face.x) {
                ++result.dropped_degenerate_faces;
                continue;
            }
            const glm::vec3& p0 = input.vertices[face.x];
            const glm::vec3& p1 = input.vertices[face.y];
            const glm::vec3& p2 = input.vertices[face.z];
            if (!is_finite_vec3(p0) || !is_finite_vec3(p1) || !is_finite_vec3(p2)) {
                ++result.dropped_degenerate_faces;
                continue;
            }
            const glm::dvec3 e1 = glm::dvec3(p1) - glm::dvec3(p0);
            const glm::dvec3 e2 = glm::dvec3(p2) - glm::dvec3(p0);
            const double cross_len = glm::length(glm::cross(e1, e2));
            if (!std::isfinite(cross_len) || cross_len <= kMinCrossLength) {
                ++result.dropped_degenerate_faces;
                continue;
            }

            if (compact_positions.size() + 3u >= kInvalidRemap ||
                compact_indices.size() + 3u > std::numeric_limits<std::uint32_t>::max()) {
                return std::unexpected("Input mesh exceeds xatlas 32-bit vertex/index limit");
            }

            compact_indices.push_back(remap_vertex(face.x));
            compact_indices.push_back(remap_vertex(face.y));
            compact_indices.push_back(remap_vertex(face.z));
        }

        if (compact_indices.empty()) {
            return result;
        }
        if (stop.stop_requested()) {
            return std::unexpected("UV unwrap cancelled");
        }

        silence_xatlas_stdout_once();
        std::unique_ptr<xatlas::Atlas, AtlasDeleter> atlas(xatlas::Create());
        if (!atlas) {
            return std::unexpected("xatlas::Create failed");
        }
        xatlas::SetProgressCallback(atlas.get(), xatlas_progress_callback, &stop);

        xatlas::MeshDecl decl;
        decl.vertexPositionData = compact_positions.data();
        decl.vertexPositionStride = static_cast<std::uint32_t>(sizeof(glm::vec3));
        decl.vertexCount = static_cast<std::uint32_t>(compact_positions.size());
        if (has_normals) {
            decl.vertexNormalData = compact_normals.data();
            decl.vertexNormalStride = static_cast<std::uint32_t>(sizeof(glm::vec3));
        }
        decl.indexData = compact_indices.data();
        decl.indexCount = static_cast<std::uint32_t>(compact_indices.size());
        decl.indexFormat = xatlas::IndexFormat::UInt32;

        const xatlas::AddMeshError add_err = xatlas::AddMesh(atlas.get(), decl, 1u);
        if (add_err != xatlas::AddMeshError::Success) {
            return std::unexpected(std::format(
                "xatlas::AddMesh failed: {}", xatlas::StringForEnum(add_err)));
        }

        xatlas::ChartOptions chart_opts;
        xatlas::PackOptions pack_opts;
        pack_opts.texelsPerUnit = texels_per_unit;
        pack_opts.resolution = static_cast<std::uint32_t>(max_page_size);
        pack_opts.padding = static_cast<std::uint32_t>(padding);
        pack_opts.bilinear = true;
        pack_opts.blockAlign = true;
        pack_opts.bruteForce = false;
        pack_opts.createImage = false;

        xatlas::Generate(atlas.get(), chart_opts, pack_opts);
        if (stop.stop_requested()) {
            return std::unexpected("UV unwrap cancelled");
        }
        if (atlas->meshCount != 1u || atlas->meshes == nullptr) {
            return std::unexpected("xatlas::Generate did not produce an output mesh");
        }

        const xatlas::Mesh& out_mesh = atlas->meshes[0];
        if ((out_mesh.indexCount % 3u) != 0u) {
            return std::unexpected(std::format(
                "xatlas produced non-triangle index count {}", out_mesh.indexCount));
        }
        if (atlas->atlasCount > 0u && (atlas->width == 0u || atlas->height == 0u)) {
            return std::unexpected(std::format(
                "xatlas produced invalid atlas dimensions {}x{}", atlas->width, atlas->height));
        }
        if (atlas->atlasCount > static_cast<std::uint32_t>(std::numeric_limits<std::int32_t>::max())) {
            return std::unexpected("xatlas atlas page count exceeds int32 limit");
        }

        // With both texelsPerUnit > 0 and resolution > 0, xatlas sets width == height == max_page_size.
        // If texel_size == 0 (auto-estimate), use max(width, height) so both U and V stay in [0, 1]
        // without stretching onto a square texture page.
        const std::uint32_t page_dim = std::max(atlas->width, atlas->height);
        if (page_dim > static_cast<std::uint32_t>(std::numeric_limits<int>::max())) {
            return std::unexpected(std::format(
                "xatlas atlas dimension {} exceeds int limit", page_dim));
        }
        const float inv_page_dim = page_dim > 0u ? (1.0f / static_cast<float>(page_dim)) : 0.0f;

        result.page_sizes.assign(atlas->atlasCount, static_cast<int>(page_dim));

        TriangleMesh& dst = result.mesh;
        dst.vertices.resize(out_mesh.vertexCount);
        dst.uvs.resize(out_mesh.vertexCount);
        if (has_normals) {
            dst.normals.resize(out_mesh.vertexCount);
        }
        if (has_colors) {
            dst.colors.resize(out_mesh.vertexCount);
        }

        for (std::uint32_t v = 0; v < out_mesh.vertexCount; ++v) {
            const xatlas::Vertex& xv = out_mesh.vertexArray[v];
            if (xv.xref >= compact_to_orig.size()) {
                return std::unexpected(std::format(
                    "xatlas vertex {} references out-of-range xref {}", v, xv.xref));
            }
            const std::uint32_t orig_idx = compact_to_orig[xv.xref];
            dst.vertices[v] = input.vertices[orig_idx];
            if (has_normals) {
                dst.normals[v] = input.normals[orig_idx];
            }
            if (has_colors) {
                dst.colors[v] = input.colors[orig_idx];
            }

            if (xv.atlasIndex >= 0) {
                if (page_dim == 0u || static_cast<std::uint32_t>(xv.atlasIndex) >= atlas->atlasCount) {
                    return std::unexpected(std::format(
                        "xatlas vertex {} references invalid atlasIndex {}", v, xv.atlasIndex));
                }
                const float u = xv.uv[0] * inv_page_dim;
                const float v_coord = xv.uv[1] * inv_page_dim;
                if (!std::isfinite(u) || !std::isfinite(v_coord) ||
                    u < -kUvBoundTolerance || u > 1.0f + kUvBoundTolerance ||
                    v_coord < -kUvBoundTolerance || v_coord > 1.0f + kUvBoundTolerance) {
                    return std::unexpected(std::format(
                        "xatlas produced out-of-range UV ({}, {}) for vertex {}",
                        u, v_coord, v));
                }
                dst.uvs[v] = {
                    std::clamp(u, 0.0f, 1.0f),
                    std::clamp(v_coord, 0.0f, 1.0f),
                };
            } else {
                dst.uvs[v] = {0.0f, 0.0f};
            }
        }

        const std::uint32_t face_count = out_mesh.indexCount / 3u;
        dst.faces.resize(face_count);
        for (std::uint32_t f = 0; f < face_count; ++f) {
            const std::uint32_t i0 = out_mesh.indexArray[f * 3u + 0u];
            const std::uint32_t i1 = out_mesh.indexArray[f * 3u + 1u];
            const std::uint32_t i2 = out_mesh.indexArray[f * 3u + 2u];
            if (i0 >= out_mesh.vertexCount || i1 >= out_mesh.vertexCount || i2 >= out_mesh.vertexCount) {
                return std::unexpected(std::format(
                    "xatlas face {} references out-of-range vertex index", f));
            }
            dst.faces[f] = {i0, i1, i2};
        }

        dst.face_page.assign(face_count, -1);
        for (std::uint32_t c = 0; c < out_mesh.chartCount; ++c) {
            const xatlas::Chart& chart = out_mesh.chartArray[c];
            if (chart.atlasIndex >= atlas->atlasCount) {
                return std::unexpected(std::format(
                    "xatlas chart {} references invalid atlasIndex {}", c, chart.atlasIndex));
            }
            const std::int32_t page = static_cast<std::int32_t>(chart.atlasIndex);
            for (std::uint32_t k = 0; k < chart.faceCount; ++k) {
                const std::uint32_t fi = chart.faceArray[k];
                if (fi >= face_count) {
                    return std::unexpected(std::format(
                        "xatlas chart {} references out-of-range face {}", c, fi));
                }
                dst.face_page[fi] = page;
            }
        }

        return result;
    }

    std::expected<std::vector<std::expected<UnwrapResult, std::string>>, std::string>
    unwrap_mesh_batch(
        const std::span<const UnwrapBatchItem> items,
        std::stop_token stop) {
        if (stop.stop_requested()) {
            return std::unexpected("UV unwrap batch cancelled");
        }
        std::vector<std::expected<UnwrapResult, std::string>> results(items.size());
        tbb::parallel_for(
            tbb::blocked_range<std::size_t>(0, items.size()),
            [&](const tbb::blocked_range<std::size_t>& range) {
                for (std::size_t i = range.begin(); i < range.end(); ++i) {
                    if (stop.stop_requested()) {
                        results[i] = std::unexpected("UV unwrap cancelled");
                        continue;
                    }
                    const UnwrapBatchItem& item = items[i];
                    if (item.mesh == nullptr) {
                        results[i] = std::unexpected(std::format(
                            "UV unwrap batch item {} has null mesh pointer", i));
                        continue;
                    }
                    results[i] = unwrap_mesh_uvs(
                        *item.mesh,
                        item.texel_size,
                        item.max_page_size,
                        item.padding,
                        stop);
                }
            });
        if (stop.stop_requested()) {
            return std::unexpected("UV unwrap batch cancelled");
        }
        return results;
    }

} // namespace geosun::splat::mesh
