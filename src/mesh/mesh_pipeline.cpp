/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "mesh/mesh_pipeline.hpp"

#include "core/logger.hpp"
#include "core/native_fs.hpp"
#include "core/path_utils.hpp"
#include "core/tensor/internal/memory_pool.hpp"
#include "mesh/export/osgb_writer.hpp"
#include "mesh/export/ply_writer.hpp"
#include "mesh/extraction/adaptive_extractor.hpp"
#include "mesh/geometry/mesh_cleanup.hpp"
#include "mesh/geometry/mesh_hole_fill.hpp"
#include "mesh/geometry/mesh_simplify.hpp"
#include "mesh/lod/quadtree_hlod.hpp"
#include "mesh/texture/page_store.hpp"
#include "mesh/texture/texture_bake.hpp"
#include "mesh/texture/uv_unwrap.hpp"

#include "tinyply.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <format>
#include <fstream>
#include <limits>
#include <memory>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace geosun::splat::mesh {

    namespace {

        constexpr std::size_t kMinUnseenPatchFaces = 16u;
        constexpr std::size_t kMaxEdgeSampleFaces = 65536u;
        constexpr std::uint64_t kMinEstimatedPageBytes = 256u * 1024u;
        constexpr float kGlobalSimplifyTargetError = 0.02f;

        [[nodiscard]] bool has_ply_extension(const std::filesystem::path& path) {
            std::string ext = core::path_to_utf8(path.extension());
            std::transform(ext.begin(), ext.end(), ext.begin(), [](unsigned char c) {
                return static_cast<char>(std::tolower(c));
            });
            return ext == ".ply";
        }

        [[nodiscard]] std::string model_stem_or_default(const MeshInputScene& scene) {
            if (!scene.model_path.empty()) {
                const std::string stem = core::path_to_utf8(scene.model_path.stem());
                if (!stem.empty()) {
                    return stem;
                }
            }
            return "model";
        }

        [[nodiscard]] double read_scalar_as_double(
            const std::uint8_t* ptr,
            const tinyply::Type t) noexcept {
            switch (t) {
            case tinyply::Type::INT8: {
                std::int8_t v = 0;
                std::memcpy(&v, ptr, sizeof(v));
                return static_cast<double>(v);
            }
            case tinyply::Type::UINT8: {
                std::uint8_t v = 0;
                std::memcpy(&v, ptr, sizeof(v));
                return static_cast<double>(v);
            }
            case tinyply::Type::INT16: {
                std::int16_t v = 0;
                std::memcpy(&v, ptr, sizeof(v));
                return static_cast<double>(v);
            }
            case tinyply::Type::UINT16: {
                std::uint16_t v = 0;
                std::memcpy(&v, ptr, sizeof(v));
                return static_cast<double>(v);
            }
            case tinyply::Type::INT32: {
                std::int32_t v = 0;
                std::memcpy(&v, ptr, sizeof(v));
                return static_cast<double>(v);
            }
            case tinyply::Type::UINT32: {
                std::uint32_t v = 0;
                std::memcpy(&v, ptr, sizeof(v));
                return static_cast<double>(v);
            }
            case tinyply::Type::FLOAT32: {
                float v = 0.0f;
                std::memcpy(&v, ptr, sizeof(v));
                return static_cast<double>(v);
            }
            case tinyply::Type::FLOAT64: {
                double v = 0.0;
                std::memcpy(&v, ptr, sizeof(v));
                return v;
            }
            default:
                return 0.0;
            }
        }

        [[nodiscard]] std::int64_t read_index_as_i64(
            const std::uint8_t* ptr,
            const tinyply::Type t) noexcept {
            switch (t) {
            case tinyply::Type::INT8: {
                std::int8_t v = 0;
                std::memcpy(&v, ptr, sizeof(v));
                return static_cast<std::int64_t>(v);
            }
            case tinyply::Type::UINT8: {
                std::uint8_t v = 0;
                std::memcpy(&v, ptr, sizeof(v));
                return static_cast<std::int64_t>(v);
            }
            case tinyply::Type::INT16: {
                std::int16_t v = 0;
                std::memcpy(&v, ptr, sizeof(v));
                return static_cast<std::int64_t>(v);
            }
            case tinyply::Type::UINT16: {
                std::uint16_t v = 0;
                std::memcpy(&v, ptr, sizeof(v));
                return static_cast<std::int64_t>(v);
            }
            case tinyply::Type::INT32: {
                std::int32_t v = 0;
                std::memcpy(&v, ptr, sizeof(v));
                return static_cast<std::int64_t>(v);
            }
            case tinyply::Type::UINT32: {
                std::uint32_t v = 0;
                std::memcpy(&v, ptr, sizeof(v));
                return static_cast<std::int64_t>(v);
            }
            default:
                return -1;
            }
        }

        [[nodiscard]] std::expected<TriangleMesh, std::string> load_ply_mesh(
            const std::filesystem::path& ply_path) {
            std::ifstream in;
            if (!core::open_file_for_read(ply_path, std::ios::binary, in) || !in) {
                return std::unexpected(std::format(
                    "Failed to open input mesh PLY '{}'", core::path_to_utf8(ply_path)));
            }

            try {
                tinyply::PlyFile file;
                if (!file.parse_header(in)) {
                    return std::unexpected(std::format(
                        "Failed to parse PLY header of '{}'", core::path_to_utf8(ply_path)));
                }

                bool has_normals = false;
                bool has_colors = false;
                std::string face_prop_name;
                for (const auto& elem : file.get_elements()) {
                    if (elem.name == "vertex") {
                        bool nx = false, ny = false, nz = false;
                        bool cr = false, cg = false, cb = false;
                        for (const auto& p : elem.properties) {
                            nx = nx || (p.name == "nx");
                            ny = ny || (p.name == "ny");
                            nz = nz || (p.name == "nz");
                            cr = cr || (p.name == "red");
                            cg = cg || (p.name == "green");
                            cb = cb || (p.name == "blue");
                        }
                        has_normals = nx && ny && nz;
                        has_colors = cr && cg && cb;
                    } else if (elem.name == "face") {
                        for (const auto& p : elem.properties) {
                            if (p.name == "vertex_indices" || p.name == "vertex_index") {
                                face_prop_name = p.name;
                                break;
                            }
                        }
                    }
                }
                if (face_prop_name.empty()) {
                    return std::unexpected(std::format(
                        "Input mesh PLY '{}' has no face vertex_indices property",
                        core::path_to_utf8(ply_path)));
                }

                auto verts_data = file.request_properties_from_element("vertex", {"x", "y", "z"});
                std::shared_ptr<tinyply::PlyData> norms_data;
                if (has_normals) {
                    norms_data = file.request_properties_from_element("vertex", {"nx", "ny", "nz"});
                }
                std::shared_ptr<tinyply::PlyData> cols_data;
                if (has_colors) {
                    cols_data = file.request_properties_from_element("vertex", {"red", "green", "blue"});
                }
                auto faces_data = file.request_properties_from_element("face", {face_prop_name}, 3);

                file.read(in);

                if (!verts_data || !faces_data || verts_data->count == 0u || faces_data->count == 0u) {
                    return std::unexpected(std::format(
                        "Input mesh PLY '{}' is empty", core::path_to_utf8(ply_path)));
                }
                if (verts_data->count > static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max())) {
                    return std::unexpected("Input mesh PLY vertex count exceeds uint32 range");
                }

                TriangleMesh mesh;
                const std::size_t nv = verts_data->count;
                const std::size_t nf = faces_data->count;
                const std::size_t v_stride = static_cast<std::size_t>(tinyply::PropertyTable.at(verts_data->t).stride);
                const auto* vp = verts_data->buffer.get_const();

                mesh.vertices.resize(nv);
                for (std::size_t i = 0; i < nv; ++i) {
                    const double x = read_scalar_as_double(vp + (i * 3u + 0u) * v_stride, verts_data->t);
                    const double y = read_scalar_as_double(vp + (i * 3u + 1u) * v_stride, verts_data->t);
                    const double z = read_scalar_as_double(vp + (i * 3u + 2u) * v_stride, verts_data->t);
                    if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z)) {
                        return std::unexpected(std::format(
                            "Input mesh PLY '{}' contains non-finite vertex {}",
                            core::path_to_utf8(ply_path), i));
                    }
                    mesh.vertices[i] = glm::vec3(static_cast<float>(x), static_cast<float>(y), static_cast<float>(z));
                }

                if (norms_data && norms_data->count == nv) {
                    const std::size_t n_stride = static_cast<std::size_t>(tinyply::PropertyTable.at(norms_data->t).stride);
                    const auto* np = norms_data->buffer.get_const();
                    mesh.normals.resize(nv);
                    for (std::size_t i = 0; i < nv; ++i) {
                        const double nx = read_scalar_as_double(np + (i * 3u + 0u) * n_stride, norms_data->t);
                        const double ny = read_scalar_as_double(np + (i * 3u + 1u) * n_stride, norms_data->t);
                        const double nz = read_scalar_as_double(np + (i * 3u + 2u) * n_stride, norms_data->t);
                        mesh.normals[i] = glm::vec3(static_cast<float>(nx), static_cast<float>(ny), static_cast<float>(nz));
                    }
                }

                if (cols_data && cols_data->count == nv) {
                    const std::size_t c_stride = static_cast<std::size_t>(tinyply::PropertyTable.at(cols_data->t).stride);
                    const auto* cp = cols_data->buffer.get_const();
                    mesh.colors.resize(nv);
                    for (std::size_t i = 0; i < nv; ++i) {
                        const auto clamp_u8 = [](const double val) -> std::uint8_t {
                            return static_cast<std::uint8_t>(std::clamp(std::lround(val), 0L, 255L));
                        };
                        mesh.colors[i] = glm::u8vec3(
                            clamp_u8(read_scalar_as_double(cp + (i * 3u + 0u) * c_stride, cols_data->t)),
                            clamp_u8(read_scalar_as_double(cp + (i * 3u + 1u) * c_stride, cols_data->t)),
                            clamp_u8(read_scalar_as_double(cp + (i * 3u + 2u) * c_stride, cols_data->t)));
                    }
                }

                const std::size_t f_stride = static_cast<std::size_t>(tinyply::PropertyTable.at(faces_data->t).stride);
                if (faces_data->buffer.size_bytes() != nf * 3u * f_stride) {
                    return std::unexpected(std::format(
                        "Input mesh PLY '{}' contains non-triangular faces",
                        core::path_to_utf8(ply_path)));
                }
                const auto* fp = faces_data->buffer.get_const();
                mesh.faces.resize(nf);
                for (std::size_t i = 0; i < nf; ++i) {
                    const std::int64_t a = read_index_as_i64(fp + (i * 3u + 0u) * f_stride, faces_data->t);
                    const std::int64_t b = read_index_as_i64(fp + (i * 3u + 1u) * f_stride, faces_data->t);
                    const std::int64_t c = read_index_as_i64(fp + (i * 3u + 2u) * f_stride, faces_data->t);
                    if (a < 0 || b < 0 || c < 0 ||
                        static_cast<std::size_t>(a) >= nv ||
                        static_cast<std::size_t>(b) >= nv ||
                        static_cast<std::size_t>(c) >= nv) {
                        return std::unexpected(std::format(
                            "Input mesh PLY '{}' face {} has out-of-range index ({}, {}, {})",
                            core::path_to_utf8(ply_path), i, a, b, c));
                    }
                    mesh.faces[i] = glm::uvec3(
                        static_cast<std::uint32_t>(a),
                        static_cast<std::uint32_t>(b),
                        static_cast<std::uint32_t>(c));
                }

                if (mesh.normals.empty()) {
                    compute_vertex_normals(mesh);
                }
                return mesh;
            } catch (const std::exception& e) {
                return std::unexpected(std::format(
                    "Failed loading input mesh PLY '{}': {}",
                    core::path_to_utf8(ply_path), e.what()));
            }
        }

        [[nodiscard]] float derive_cleanup_voxel_size(
            const TriangleMesh& mesh,
            const float configured_voxel) {
            if (configured_voxel > 0.0f) {
                return configured_voxel;
            }
            const std::size_t nf = mesh.faces.size();
            if (nf == 0u) {
                return 0.01f;
            }
            const std::size_t step = std::max<std::size_t>(1u, nf / kMaxEdgeSampleFaces);
            std::vector<float> lengths;
            lengths.reserve(std::min(nf, kMaxEdgeSampleFaces) * 3u);
            for (std::size_t fi = 0; fi < nf; fi += step) {
                const auto& f = mesh.faces[fi];
                const glm::dvec3 p0(mesh.vertices[f.x]);
                const glm::dvec3 p1(mesh.vertices[f.y]);
                const glm::dvec3 p2(mesh.vertices[f.z]);
                const double e0 = glm::length(p1 - p0);
                const double e1 = glm::length(p2 - p1);
                const double e2 = glm::length(p0 - p2);
                if (std::isfinite(e0) && e0 > 0.0) {
                    lengths.push_back(static_cast<float>(e0));
                }
                if (std::isfinite(e1) && e1 > 0.0) {
                    lengths.push_back(static_cast<float>(e1));
                }
                if (std::isfinite(e2) && e2 > 0.0) {
                    lengths.push_back(static_cast<float>(e2));
                }
            }
            if (lengths.empty()) {
                return 0.01f;
            }
            const std::size_t mid = lengths.size() / 2u;
            std::nth_element(
                lengths.begin(),
                lengths.begin() + static_cast<std::ptrdiff_t>(mid),
                lengths.end());
            return std::clamp(lengths[mid], 1e-4f, 1.0f);
        }

        [[nodiscard]] double elapsed_s(const std::chrono::steady_clock::time_point t0) noexcept {
            return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        }

        // Drops connected unseen patches (>= kMinUnseenPatchFaces) and records every edge shared
        // between a kept face and a dropped face in `out_protected_rim_edges`, then compacts
        // vertices and remaps the protected rim edge keys so subsequent hole filling never
        // re-closes dropped unseen patches. Uses a flat sorted edge array to avoid heap-heavy maps.
        std::size_t drop_unseen_patches_preserving_rim(
            TriangleMesh& mesh,
            const std::vector<std::uint8_t>& unseen_face_mask,
            std::unordered_set<std::uint64_t>& out_protected_rim_edges) {
            const std::size_t nf = mesh.faces.size();
            if (nf == 0u || unseen_face_mask.size() != nf) {
                return 0u;
            }

            struct FlatEdge {
                std::uint64_t key = 0;
                std::uint32_t face = 0;
            };
            std::vector<FlatEdge> flat_edges;
            flat_edges.reserve(nf * 3u);
            for (std::size_t fi = 0; fi < nf; ++fi) {
                const auto& f = mesh.faces[fi];
                const auto f32 = static_cast<std::uint32_t>(fi);
                flat_edges.push_back({edge_key(f.x, f.y), f32});
                flat_edges.push_back({edge_key(f.y, f.z), f32});
                flat_edges.push_back({edge_key(f.z, f.x), f32});
            }
            std::sort(flat_edges.begin(), flat_edges.end(), [](const FlatEdge& a, const FlatEdge& b) {
                return a.key < b.key;
            });

            // Build compact CSR adjacency among unseen faces only.
            std::vector<std::size_t> adj_deg(nf, 0u);
            for (std::size_t i = 0; i < flat_edges.size();) {
                std::size_t j = i + 1u;
                while (j < flat_edges.size() && flat_edges[j].key == flat_edges[i].key) {
                    ++j;
                }
                const std::size_t span = j - i;
                if (span >= 2u) {
                    std::size_t unseen_in_span = 0u;
                    for (std::size_t k = i; k < j; ++k) {
                        if (unseen_face_mask[flat_edges[k].face] != 0u) {
                            ++unseen_in_span;
                        }
                    }
                    if (unseen_in_span >= 2u) {
                        for (std::size_t k = i; k < j; ++k) {
                            const std::uint32_t fi = flat_edges[k].face;
                            if (unseen_face_mask[fi] != 0u) {
                                adj_deg[fi] += (unseen_in_span - 1u);
                            }
                        }
                    }
                }
                i = j;
            }

            std::vector<std::size_t> adj_off(nf + 1u, 0u);
            for (std::size_t fi = 0; fi < nf; ++fi) {
                adj_off[fi + 1u] = adj_off[fi] + adj_deg[fi];
            }
            std::vector<std::uint32_t> adj_nb(adj_off[nf]);
            std::vector<std::size_t> adj_cur = adj_off;
            for (std::size_t i = 0; i < flat_edges.size();) {
                std::size_t j = i + 1u;
                while (j < flat_edges.size() && flat_edges[j].key == flat_edges[i].key) {
                    ++j;
                }
                if (j - i >= 2u) {
                    for (std::size_t a = i; a < j; ++a) {
                        const std::uint32_t fa = flat_edges[a].face;
                        if (unseen_face_mask[fa] == 0u) {
                            continue;
                        }
                        for (std::size_t b = i; b < j; ++b) {
                            if (a == b) {
                                continue;
                            }
                            const std::uint32_t fb = flat_edges[b].face;
                            if (unseen_face_mask[fb] != 0u) {
                                adj_nb[adj_cur[fa]++] = fb;
                            }
                        }
                    }
                }
                i = j;
            }

            std::vector<std::uint8_t> visited(nf, 0u);
            std::vector<std::uint8_t> drop_face(nf, 0u);
            std::vector<std::uint32_t> stack;
            std::vector<std::uint32_t> component;
            std::size_t total_dropped = 0u;

            for (std::size_t fi = 0; fi < nf; ++fi) {
                if (unseen_face_mask[fi] == 0u || visited[fi] != 0u) {
                    continue;
                }
                stack.clear();
                component.clear();
                visited[fi] = 1u;
                stack.push_back(static_cast<std::uint32_t>(fi));
                while (!stack.empty()) {
                    const std::uint32_t cur = stack.back();
                    stack.pop_back();
                    component.push_back(cur);
                    for (std::size_t ei = adj_off[cur]; ei < adj_off[cur + 1u]; ++ei) {
                        const std::uint32_t nb = adj_nb[ei];
                        if (visited[nb] == 0u) {
                            visited[nb] = 1u;
                            stack.push_back(nb);
                        }
                    }
                }
                if (component.size() >= kMinUnseenPatchFaces) {
                    for (const std::uint32_t df : component) {
                        drop_face[df] = 1u;
                    }
                    total_dropped += component.size();
                }
            }

            if (total_dropped == 0u || total_dropped >= nf) {
                return 0u;
            }

            // Record every edge bordering both a kept face and a dropped face BEFORE compaction.
            std::vector<std::uint64_t> old_rim_edges;
            for (std::size_t i = 0; i < flat_edges.size();) {
                std::size_t j = i + 1u;
                while (j < flat_edges.size() && flat_edges[j].key == flat_edges[i].key) {
                    ++j;
                }
                bool any_kept = false;
                bool any_dropped = false;
                for (std::size_t k = i; k < j; ++k) {
                    if (drop_face[flat_edges[k].face] != 0u) {
                        any_dropped = true;
                    } else {
                        any_kept = true;
                    }
                }
                if (any_kept && any_dropped) {
                    old_rim_edges.push_back(flat_edges[i].key);
                }
                i = j;
            }
            std::vector<FlatEdge>().swap(flat_edges);

            const std::size_t nv = mesh.vertices.size();
            constexpr std::uint32_t kUnused = std::numeric_limits<std::uint32_t>::max();
            std::vector<std::uint32_t> remap(nv, kUnused);
            std::vector<glm::vec3> new_verts;
            std::vector<glm::vec3> new_normals;
            std::vector<glm::u8vec3> new_colors;
            std::vector<glm::uvec3> new_faces;
            const bool keep_normals = mesh.normals.size() == nv;
            const bool keep_colors = mesh.colors.size() == nv;
            new_verts.reserve(nv);
            if (keep_normals) {
                new_normals.reserve(nv);
            }
            if (keep_colors) {
                new_colors.reserve(nv);
            }
            new_faces.reserve(nf - total_dropped);

            for (std::size_t fi = 0; fi < nf; ++fi) {
                if (drop_face[fi] != 0u) {
                    continue;
                }
                const auto& f = mesh.faces[fi];
                const std::uint32_t corners[3] = {f.x, f.y, f.z};
                std::uint32_t out_f[3] = {};
                for (int k = 0; k < 3; ++k) {
                    std::uint32_t& slot = remap[corners[k]];
                    if (slot == kUnused) {
                        slot = static_cast<std::uint32_t>(new_verts.size());
                        new_verts.push_back(mesh.vertices[corners[k]]);
                        if (keep_normals) {
                            new_normals.push_back(mesh.normals[corners[k]]);
                        }
                        if (keep_colors) {
                            new_colors.push_back(mesh.colors[corners[k]]);
                        }
                    }
                    out_f[k] = slot;
                }
                new_faces.emplace_back(out_f[0], out_f[1], out_f[2]);
            }

            mesh.vertices.swap(new_verts);
            mesh.faces.swap(new_faces);
            if (keep_normals) {
                mesh.normals.swap(new_normals);
            } else {
                mesh.normals.clear();
            }
            if (keep_colors) {
                mesh.colors.swap(new_colors);
            } else {
                mesh.colors.clear();
            }

            out_protected_rim_edges.reserve(old_rim_edges.size());
            for (const std::uint64_t ek : old_rim_edges) {
                const auto a = static_cast<std::uint32_t>(ek >> 32u);
                const auto b = static_cast<std::uint32_t>(ek & 0xFFFFFFFFu);
                if (a < remap.size() && b < remap.size() &&
                    remap[a] != kUnused && remap[b] != kUnused) {
                    out_protected_rim_edges.insert(edge_key(remap[a], remap[b]));
                }
            }
            return total_dropped;
        }

    } // namespace

    std::expected<MeshBuildResult, std::string> run_mesh_pipeline(
        const MeshInputScene& scene,
        const std::filesystem::path& output_path,
        const SplatMeshSettings& settings,
        const MeshProgressCallback& progress,
        const std::stop_token stop) {
        const auto t_start = std::chrono::steady_clock::now();

        if (stop.stop_requested()) {
            return std::unexpected("Mesh pipeline cancelled");
        }
        if (output_path.empty()) {
            return std::unexpected("Mesh output path is empty");
        }
        if (const auto valid = settings.validate(); !valid) {
            return std::unexpected(valid.error());
        }
        if (!scene.model || scene.model->size() == 0u) {
            return std::unexpected("Mesh pipeline requires a non-empty splat model");
        }
        if (scene.cameras.empty()) {
            return std::unexpected("Mesh pipeline requires at least one camera");
        }

        const bool want_ply =
            settings.format == MeshOutputFormat::Ply || settings.format == MeshOutputFormat::Both;
        const bool want_osgb =
            settings.format == MeshOutputFormat::Osgb || settings.format == MeshOutputFormat::Both;
        const std::string stem = model_stem_or_default(scene);

        std::filesystem::path ply_path;
        std::filesystem::path osgb_dir;
        if (settings.format == MeshOutputFormat::Ply) {
            ply_path = has_ply_extension(output_path)
                           ? output_path
                           : (output_path / core::utf8_to_path(stem + "_mesh.ply"));
        } else if (settings.format == MeshOutputFormat::Osgb) {
            osgb_dir = output_path;
        } else {
            osgb_dir = output_path;
            ply_path = osgb_dir / core::utf8_to_path(stem + "_mesh.ply");
        }

        std::filesystem::path scratch_dir = settings.page_scratch_dir;
        if (scratch_dir.empty()) {
            scratch_dir = want_osgb ? osgb_dir : ply_path.parent_path();
        }
        if (scratch_dir.empty()) {
            scratch_dir = std::filesystem::path(".");
        }

        MeshBuildResult result;
        result.stats.input_splats = scene.model->size();

        // Stage 1: Load existing mesh PLY (--from-mesh) or run M1 adaptive surface extraction.
        TriangleMesh mesh;
        float resolved_voxel = settings.voxel_size;
        std::optional<FaceViewSelection> reusable_view_sel;
        if (!settings.from_mesh_path.empty()) {
            if (progress) {
                progress({MeshStage::Loading, 0.0f, "Loading input mesh PLY"});
            }
            auto loaded_res = load_ply_mesh(settings.from_mesh_path);
            if (!loaded_res) {
                return std::unexpected(loaded_res.error());
            }
            mesh = std::move(*loaded_res);
            result.stats.extracted_vertices = mesh.vertices.size();
            result.stats.extracted_faces = mesh.faces.size();
            resolved_voxel = derive_cleanup_voxel_size(mesh, settings.voxel_size);
            if (progress) {
                progress({MeshStage::Loading, 100.0f, "Input mesh PLY loaded"});
            }
        } else {
            auto extracted_res = extract_adaptive_surface(scene, settings, progress, stop, &resolved_voxel);
            core::CudaMemoryPool::instance().trim_cached_memory();
            if (!extracted_res) {
                return std::unexpected(extracted_res.error());
            }
            mesh = std::move(*extracted_res);
            result.stats.extracted_vertices = mesh.vertices.size();
            result.stats.extracted_faces = mesh.faces.size();
            if (!(resolved_voxel > 0.0f)) {
                resolved_voxel = derive_cleanup_voxel_size(mesh, settings.voxel_size);
            }

            if (stop.stop_requested()) {
                return std::unexpected("Mesh pipeline cancelled");
            }

            // Stage 2: Error-bounded simplification FIRST so raw MarchingTets micro-triangles
            // decimate cleanly before topology cleanup, view scoring, and hole filling.
            const auto t_simp = std::chrono::steady_clock::now();
            const float auto_err_factor =
                (settings.preset == MeshQualityPreset::Fast)
                    ? 1.25f
                    : ((settings.preset == MeshQualityPreset::High) ? 0.6f : 0.9f);
            const float max_world_err =
                (settings.simplify_error > 0.0f) ? settings.simplify_error : (auto_err_factor * resolved_voxel);
            [[maybe_unused]] const std::size_t raw_faces_before_simp = mesh.faces.size();
            const std::size_t min_target =
                (settings.target_faces > 0u) ? std::min(settings.target_faces, mesh.faces.size()) : 4u;
            if (max_world_err > 0.0f && mesh.faces.size() > min_target) {
                if (progress) {
                    progress({MeshStage::Cleaning, 2.0f, "Simplifying extracted surface"});
                }
                // Drop facet-noisy MarchingTets normals so QEM simplifies strictly by world error.
                mesh.normals.clear();
                auto simp_res = simplify_mesh_world_error(
                    mesh, max_world_err, min_target, {}, /*prune_islands=*/true);
                if (!simp_res) {
                    return std::unexpected(simp_res.error());
                }
                compute_vertex_normals(mesh);
                LOG_INFO("Mesh: world-error simplify (tol {:.4f} m) {} -> {} faces ({} verts) in {:.2f}s",
                         max_world_err, raw_faces_before_simp, mesh.faces.size(),
                         mesh.vertices.size(), elapsed_s(t_simp));
            }

            if (stop.stop_requested()) {
                return std::unexpected("Mesh pipeline cancelled");
            }

            // Stage 3: Topology, spurious long-edge / debris, and spike cleanup on simplified mesh.
            const auto t_topo = std::chrono::steady_clock::now();
            MeshCleanupOptions topo_opts;
            topo_opts.min_component_faces = 32u;
            topo_opts.spurious_edge_factor = 30.0f;
            topo_opts.spurious_component_factor = 10.0f;
            topo_opts.remove_spikes = true;
            topo_opts.relax_tangential = false;
            topo_opts.smooth_surface = false;
            topo_opts.fill_small_holes = false;
            topo_opts.progress = progress;
            auto topo_res = clean_mesh_geometry(mesh, resolved_voxel, nullptr, topo_opts, stop);
            if (!topo_res) {
                return std::unexpected(topo_res.error());
            }
            LOG_INFO("Mesh: topology cleanup -> {} verts, {} faces (degen {}, dup {}, nm {}, comp {}, spurious {}, spikes {}) in {:.2f}s",
                     mesh.vertices.size(), mesh.faces.size(),
                     topo_res->dropped_degenerate_faces,
                     topo_res->removed_duplicate_faces,
                     topo_res->removed_non_manifold_faces,
                     topo_res->removed_small_component_faces,
                     topo_res->removed_spurious_faces,
                     topo_res->removed_spike_faces,
                     elapsed_s(t_topo));

            if (stop.stop_requested()) {
                return std::unexpected("Mesh pipeline cancelled");
            }

            // Stage 4: Single-pass view scoring -> rim-preserving unseen-patch drop.
            const auto t_score = std::chrono::steady_clock::now();
            const int scoring_w = (settings.extract_max_width > 0)
                                      ? std::min(1024, settings.extract_max_width)
                                      : 1024;
            auto view_sel = score_mesh_face_views(mesh, scene, settings, progress, stop, scoring_w);
            if (!view_sel) {
                return std::unexpected(view_sel.error());
            }
            std::unordered_set<std::uint64_t> protected_rim_edges;
            std::size_t unseen_dropped = 0u;
            if (view_sel->unseen_face_count > 0u) {
                unseen_dropped = drop_unseen_patches_preserving_rim(
                    mesh, view_sel->unseen_face_mask, protected_rim_edges);
            }
            LOG_INFO("Mesh: view scoring ({} unseen faces, {} dropped in patches) in {:.2f}s",
                     view_sel->unseen_face_count, unseen_dropped, elapsed_s(t_score));

            if (stop.stop_requested()) {
                return std::unexpected("Mesh pipeline cancelled");
            }

            // Stage 5: Tangential relaxation, CSR Taubin smoothing, and rim-protected hole fill.
            const auto t_finish = std::chrono::steady_clock::now();
            const std::unordered_set<std::uint64_t>* rim_ptr =
                protected_rim_edges.empty() ? nullptr : &protected_rim_edges;
            (void)relax_mesh_tangential(mesh, 2, 0.35f, rim_ptr, stop);
            if (stop.stop_requested()) {
                return std::unexpected("Mesh pipeline cancelled");
            }
            if (settings.smooth_surface && settings.smooth_iters > 0) {
                (void)smooth_mesh_taubin_csr(mesh, settings.smooth_iters, 0.5f, -0.53f, rim_ptr, stop);
                if (stop.stop_requested()) {
                    return std::unexpected("Mesh pipeline cancelled");
                }
            }
            std::size_t filled_holes = 0u;
            if (settings.fill_small_holes && settings.max_hole_edges >= 3) {
                filled_holes = fill_small_mesh_holes(mesh, settings.max_hole_edges, rim_ptr, stop);
                if (stop.stop_requested()) {
                    return std::unexpected("Mesh pipeline cancelled");
                }
            }
            compute_vertex_normals(mesh);
            LOG_INFO("Mesh: relax/smooth/hole-fill ({} holes filled) -> {} verts, {} faces in {:.2f}s",
                     filled_holes, mesh.vertices.size(), mesh.faces.size(), elapsed_s(t_finish));

            if (unseen_dropped == 0u && filled_holes == 0u &&
                view_sel->best_view.size() == mesh.faces.size()) {
                reusable_view_sel = std::move(*view_sel);
            }
        }

        if (stop.stop_requested()) {
            return std::unexpected("Mesh pipeline cancelled");
        }

        // Optional hard global face-count cap (--target-faces) before PLY/HLOD export.
        if (settings.target_faces > 0u && mesh.faces.size() > settings.target_faces) {
            auto simp_res = simplify_mesh_local_origin(
                mesh, settings.target_faces, kGlobalSimplifyTargetError, {}, /*prune_islands=*/true);
            if (!simp_res) {
                return std::unexpected(simp_res.error());
            }
            compute_vertex_normals(mesh);
            reusable_view_sel.reset();
        }

        // Stage 6a: Vertex-colored binary PLY export (skips HLOD/UV/PageStore/bake when format==Ply).
        if (want_ply) {
            const auto t_ply = std::chrono::steady_clock::now();
            TriangleMesh ply_mesh = want_osgb ? mesh : std::move(mesh);
            if (auto bake_res = bake_vertex_colors(
                    ply_mesh, scene, settings, progress, stop,
                    reusable_view_sel.has_value() ? &(*reusable_view_sel) : nullptr);
                !bake_res) {
                return std::unexpected(bake_res.error());
            }
            if (stop.stop_requested()) {
                return std::unexpected("Mesh pipeline cancelled");
            }
            if (progress) {
                progress({MeshStage::Exporting, 0.0f, "Writing binary PLY mesh"});
            }
            if (auto wr = write_binary_ply_atomic(ply_path, ply_mesh); !wr) {
                return std::unexpected(wr.error());
            }
            LOG_INFO("Mesh: baked & wrote PLY ({} verts, {} faces) in {:.2f}s",
                     ply_mesh.vertices.size(), ply_mesh.faces.size(), elapsed_s(t_ply));
            result.ply_path = ply_path;
            if (!want_osgb) {
                result.stats.final_vertices = ply_mesh.vertices.size();
                result.stats.final_faces = ply_mesh.faces.size();
                result.stats.elapsed_seconds =
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
                if (progress) {
                    progress({MeshStage::Exporting, 100.0f, "PLY export complete"});
                }
                return result;
            }
        }

        // Stage 6b: Smart3D Quadtree HLOD -> parallel xatlas UV unwrap -> RAII PageStore ->
        // occlusion-safe linear-light SH0-anchored baking -> payload-atomic OSGB v91 export.
        const auto t_hlod = std::chrono::steady_clock::now();
        auto hlod_res = build_smart3d_quadtree_hlod(mesh, settings, progress, stop);
        if (!hlod_res) {
            return std::unexpected(hlod_res.error());
        }
        HlodTree tree = std::move(*hlod_res);
        result.stats.tile_count = tree.macro_roots.size();
        result.stats.hlod_node_count = tree.nodes.size();
        LOG_INFO("Mesh: built HLOD ({} macro-tiles, {} nodes, leaf {:.1f} m) in {:.2f}s",
                 tree.macro_roots.size(), tree.nodes.size(), tree.leaf_size_m, elapsed_s(t_hlod));

        if (stop.stop_requested()) {
            return std::unexpected("Mesh pipeline cancelled");
        }

        const float auto_texel_factor =
            (settings.preset == MeshQualityPreset::Fast) ? 0.4f : 0.25f;
        const float effective_texel_size =
            (settings.texel_size > 0.0f)
                ? settings.texel_size
                : std::clamp(auto_texel_factor * std::max(resolved_voxel, 1e-3f), 0.002f, 0.10f);

        // Compute each HLOD node's height above its deepest leaf (0 = leaf, +1 per parent level)
        // so coarser LOD nodes double texel size per level like standard Smart3D MIP pyramids.
        std::vector<int> subtree_height(tree.nodes.size(), -1);
        auto compute_height = [&](auto& self, const int idx) -> int {
            int& cached = subtree_height[static_cast<std::size_t>(idx)];
            if (cached >= 0) {
                return cached;
            }
            const auto& children = tree.nodes[static_cast<std::size_t>(idx)].children;
            if (children.empty()) {
                cached = 0;
                return 0;
            }
            int max_child = 0;
            for (const int ch : children) {
                max_child = std::max(max_child, self(self, ch));
            }
            cached = max_child + 1;
            return cached;
        };
        for (std::size_t ni = 0; ni < tree.nodes.size(); ++ni) {
            (void)compute_height(compute_height, static_cast<int>(ni));
        }

        std::vector<UnwrapBatchItem> unwrap_items;
        unwrap_items.reserve(tree.nodes.size());
        for (std::size_t ni = 0; ni < tree.nodes.size(); ++ni) {
            const int h = std::clamp(subtree_height[ni], 0, 5);
            const float node_texel = std::ldexp(effective_texel_size, h);
            unwrap_items.push_back(UnwrapBatchItem{
                &tree.nodes[ni].mesh,
                node_texel,
                settings.texture_size,
                settings.uv_padding,
            });
        }

        const auto t_uv = std::chrono::steady_clock::now();
        auto unwrap_batch_res = unwrap_mesh_batch(unwrap_items, stop);
        if (!unwrap_batch_res) {
            return std::unexpected(unwrap_batch_res.error());
        }
        auto& unwrap_results = *unwrap_batch_res;
        if (unwrap_results.size() != tree.nodes.size()) {
            return std::unexpected("UV unwrap batch returned unexpected node count");
        }

        std::vector<UnwrapResult> unwrapped_ok;
        unwrapped_ok.reserve(tree.nodes.size());
        std::vector<std::size_t> node_page_offsets;
        node_page_offsets.reserve(tree.nodes.size());
        std::size_t total_pages = 0u;
        std::uint64_t estimated_bytes = 0u;

        for (std::size_t ni = 0; ni < unwrap_results.size(); ++ni) {
            if (!unwrap_results[ni]) {
                return std::unexpected(std::format(
                    "UV unwrap failed for HLOD node '{}': {}",
                    tree.nodes[ni].id, unwrap_results[ni].error()));
            }
            node_page_offsets.push_back(total_pages);
            for (const int side : unwrap_results[ni]->page_sizes) {
                const std::uint64_t px = static_cast<std::uint64_t>(std::max(side, 0));
                estimated_bytes += std::max<std::uint64_t>(kMinEstimatedPageBytes, (px * px * 3u) / 4u);
            }
            total_pages += unwrap_results[ni]->page_sizes.size();
            unwrapped_ok.push_back(std::move(*unwrap_results[ni]));
        }

        if (total_pages == 0u) {
            return std::unexpected("UV unwrap produced zero atlas texture pages");
        }
        LOG_INFO("Mesh: UV unwrapped {} HLOD nodes -> {} atlas pages (texel {:.4f} m) in {:.2f}s",
                 tree.nodes.size(), total_pages, effective_texel_size, elapsed_s(t_uv));

        {
            std::error_code ec;
            core::native_fs::create_directories(scratch_dir, ec);
            if (ec) {
                return std::unexpected(std::format(
                    "Failed to create PageStore scratch directory '{}': {}",
                    core::path_to_utf8(scratch_dir), ec.message()));
            }
        }

        auto store_res = PageStore::create(scratch_dir, total_pages, estimated_bytes);
        if (!store_res) {
            return std::unexpected(store_res.error());
        }
        std::unique_ptr<PageStore> page_store = std::move(*store_res);

        std::vector<UnwrapResult*> unwrap_ptrs;
        unwrap_ptrs.reserve(unwrapped_ok.size());
        for (UnwrapResult& item : unwrapped_ok) {
            unwrap_ptrs.push_back(&item);
        }

        const auto t_bake = std::chrono::steady_clock::now();
        auto bake_res = bake_atlas_textures(unwrap_ptrs, scene, *page_store, settings, progress, stop);
        if (!bake_res) {
            return std::unexpected(bake_res.error());
        }
        LOG_INFO("Mesh: baked {} atlas pages ({} batches, {} photo texels, {} fallback texels, {} inpainted) in {:.2f}s",
                 bake_res->pages_baked, bake_res->batches, bake_res->photo_baked_texels,
                 bake_res->fallback_sh0_texels, bake_res->inpainted_texels, elapsed_s(t_bake));

        if (stop.stop_requested()) {
            return std::unexpected("Mesh pipeline cancelled");
        }

        std::size_t leaf_verts = 0u;
        std::size_t leaf_faces = 0u;
        for (std::size_t ni = 0; ni < tree.nodes.size(); ++ni) {
            tree.nodes[ni].mesh = std::move(unwrapped_ok[ni].mesh);
            if (tree.nodes[ni].children.empty()) {
                leaf_verts += tree.nodes[ni].mesh.vertices.size();
                leaf_faces += tree.nodes[ni].mesh.faces.size();
            }
        }

        OsgbWriteOptions osgb_opts;
        osgb_opts.srs = settings.osgb_srs.empty() ? "ENU:0,0" : settings.osgb_srs;
        osgb_opts.srs_origin = settings.osgb_origin.has_value()
                                   ? *settings.osgb_origin
                                   : scene.world_origin;
        osgb_opts.write_metadata = settings.osgb_write_metadata;

        const auto t_osgb = std::chrono::steady_clock::now();
        auto osgb_res = write_osgb_hlod_atomic_with_page_offsets(
            osgb_dir, tree, *page_store, node_page_offsets, osgb_opts, progress, stop);
        page_store->release();
        if (!osgb_res) {
            return std::unexpected(osgb_res.error());
        }

        result.osgb_path = *osgb_res;
        result.osgb_dir = osgb_dir;
        result.stats.texture_page_count = total_pages;
        result.stats.final_vertices = leaf_verts;
        result.stats.final_faces = leaf_faces;
        result.stats.elapsed_seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        LOG_INFO("Mesh: wrote OSGB v91 ({} tiles, {} nodes, {} pages) in {:.2f}s; total pipeline {:.2f}s",
                 tree.macro_roots.size(), tree.nodes.size(), total_pages,
                 elapsed_s(t_osgb), result.stats.elapsed_seconds);
        return result;
    }

} // namespace geosun::splat::mesh
