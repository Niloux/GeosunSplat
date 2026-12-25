/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "mesh/export/ply_writer.hpp"

#include "core/native_fs.hpp"
#include "core/path_utils.hpp"

#include <atomic>
#include <bit>
#include <cstdint>
#include <cstring>
#include <format>
#include <fstream>
#include <limits>
#include <sstream>
#include <vector>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace geosun::splat::mesh {

    namespace {

        std::atomic<std::uint64_t> g_tmp_seq{0};

        std::filesystem::path make_temp_sibling_path(const std::filesystem::path& dst) {
            const std::uint64_t seq = g_tmp_seq.fetch_add(1u, std::memory_order_relaxed);
#ifdef _WIN32
            const std::wstring suffix =
                L"." + std::to_wstring(GetCurrentProcessId()) + L"." + std::to_wstring(seq) + L".tmp";
            return std::filesystem::path(dst.native() + suffix);
#else
            const std::string suffix = "." + std::to_string(seq) + ".tmp";
            return std::filesystem::path(dst.native() + suffix);
#endif
        }

        void remove_best_effort(const std::filesystem::path& path) noexcept {
            std::error_code ec;
            core::native_fs::remove(path, ec);
        }

    } // namespace

    std::expected<void, std::string> write_binary_ply_atomic(
        const std::filesystem::path& output_path,
        const TriangleMesh& mesh) {
        static_assert(std::endian::native == std::endian::little,
                      "write_binary_ply_atomic assumes little-endian host");

        if (output_path.empty()) {
            return std::unexpected("PLY output path is empty");
        }
        const std::size_t nv = mesh.vertices.size();
        const std::size_t nf = mesh.faces.size();
        if (nv > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
            return std::unexpected("PLY vertex count exceeds int32 face index range");
        }
        for (std::size_t i = 0; i < nf; ++i) {
            const auto& f = mesh.faces[i];
            if (f.x >= nv || f.y >= nv || f.z >= nv) {
                return std::unexpected(std::format(
                    "PLY face {} references out-of-range vertex index ({}, {}, {}) for {} vertices",
                    i, f.x, f.y, f.z, nv));
            }
        }

        if (!mesh.normals.empty() && mesh.normals.size() != nv) {
            return std::unexpected(std::format(
                "PLY normal count ({}) does not match vertex count ({})",
                mesh.normals.size(), nv));
        }
        if (!mesh.colors.empty() && mesh.colors.size() != nv) {
            return std::unexpected(std::format(
                "PLY color count ({}) does not match vertex count ({})",
                mesh.colors.size(), nv));
        }

        const bool has_normals = !mesh.normals.empty();
        const bool has_colors = !mesh.colors.empty();

        if (const auto parent = output_path.parent_path(); !parent.empty()) {
            std::error_code ec;
            core::native_fs::create_directories(parent, ec);
            if (ec) {
                return std::unexpected(std::format(
                    "Failed to create PLY output directory '{}': {}",
                    core::path_to_utf8(parent), ec.message()));
            }
        }

        const std::filesystem::path tmp_path = make_temp_sibling_path(output_path);
        std::ofstream out;
        if (!core::open_file_for_write(tmp_path, std::ios::binary | std::ios::trunc, out) || !out) {
            return std::unexpected(std::format(
                "Failed to open temporary PLY file for writing: '{}'",
                core::path_to_utf8(tmp_path)));
        }

        std::ostringstream hdr;
        hdr << "ply\n"
            << "format binary_little_endian 1.0\n"
            << "element vertex " << nv << "\n"
            << "property float x\n"
            << "property float y\n"
            << "property float z\n";
        if (has_normals) {
            hdr << "property float nx\n"
                << "property float ny\n"
                << "property float nz\n";
        }
        if (has_colors) {
            hdr << "property uchar red\n"
                << "property uchar green\n"
                << "property uchar blue\n";
        }
        hdr << "element face " << nf << "\n"
            << "property list uchar int vertex_indices\n"
            << "end_header\n";

        const std::string header_str = hdr.str();
        out.write(header_str.data(), static_cast<std::streamsize>(header_str.size()));
        if (!out) {
            out.close();
            remove_best_effort(tmp_path);
            return std::unexpected(std::format(
                "Failed writing PLY header to '{}'", core::path_to_utf8(tmp_path)));
        }

        constexpr std::size_t kChunkElems = 65536u;
        const std::size_t v_stride =
            3u * sizeof(float) + (has_normals ? 3u * sizeof(float) : 0u) + (has_colors ? 3u : 0u);
        std::vector<char> staging;
        staging.reserve(std::min(nv, kChunkElems) * v_stride);

        for (std::size_t base = 0; base < nv; base += kChunkElems) {
            const std::size_t count = std::min(kChunkElems, nv - base);
            staging.resize(count * v_stride);
            char* dst = staging.data();
            for (std::size_t i = 0; i < count; ++i) {
                const std::size_t vi = base + i;
                const glm::vec3& p = mesh.vertices[vi];
                std::memcpy(dst, &p.x, 3u * sizeof(float));
                dst += 3u * sizeof(float);
                if (has_normals) {
                    const glm::vec3& n = mesh.normals[vi];
                    std::memcpy(dst, &n.x, 3u * sizeof(float));
                    dst += 3u * sizeof(float);
                }
                if (has_colors) {
                    const glm::u8vec3& c = mesh.colors[vi];
                    std::memcpy(dst, &c.x, 3u);
                    dst += 3u;
                }
            }
            out.write(staging.data(), static_cast<std::streamsize>(staging.size()));
            if (!out) {
                out.close();
                remove_best_effort(tmp_path);
                return std::unexpected(std::format(
                    "Failed writing PLY vertex payload to '{}'", core::path_to_utf8(tmp_path)));
            }
        }

        constexpr std::size_t kFaceStride = 1u + 3u * sizeof(std::int32_t);
        staging.reserve(std::min(nf, kChunkElems) * kFaceStride);
        for (std::size_t base = 0; base < nf; base += kChunkElems) {
            const std::size_t count = std::min(kChunkElems, nf - base);
            staging.resize(count * kFaceStride);
            char* dst = staging.data();
            for (std::size_t i = 0; i < count; ++i) {
                const glm::uvec3& f = mesh.faces[base + i];
                const std::uint8_t n_idx = 3u;
                const std::int32_t idx[3] = {
                    static_cast<std::int32_t>(f.x),
                    static_cast<std::int32_t>(f.y),
                    static_cast<std::int32_t>(f.z),
                };
                *dst = static_cast<char>(n_idx);
                std::memcpy(dst + 1u, idx, sizeof(idx));
                dst += kFaceStride;
            }
            out.write(staging.data(), static_cast<std::streamsize>(staging.size()));
            if (!out) {
                out.close();
                remove_best_effort(tmp_path);
                return std::unexpected(std::format(
                    "Failed writing PLY face payload to '{}'", core::path_to_utf8(tmp_path)));
            }
        }

        out.flush();
        if (!out) {
            out.close();
            remove_best_effort(tmp_path);
            return std::unexpected(std::format(
                "Failed flushing PLY file '{}'", core::path_to_utf8(tmp_path)));
        }
        out.close();
        if (out.fail()) {
            remove_best_effort(tmp_path);
            return std::unexpected(std::format(
                "Failed closing PLY file '{}'", core::path_to_utf8(tmp_path)));
        }

        std::error_code ec;
        core::native_fs::rename(tmp_path, output_path, ec);
        if (ec) {
            remove_best_effort(tmp_path);
            return std::unexpected(std::format(
                "Failed to atomically move '{}' to '{}': {}",
                core::path_to_utf8(tmp_path),
                core::path_to_utf8(output_path),
                ec.message()));
        }
        return {};
    }

} // namespace geosun::splat::mesh
