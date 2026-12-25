/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "mesh/mesh_pipeline.hpp"

#include "core/native_fs.hpp"
#include "core/path_utils.hpp"
#include "mesh/export/osgb_writer.hpp"
#include "mesh/export/ply_writer.hpp"
#include "mesh/extraction/adaptive_extractor.hpp"
#include "mesh/geometry/mesh_cleanup.hpp"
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

        // Drops connected unseen patches (>= kMinUnseenPatchFaces) and records every edge shared
        // between a kept face and a dropped face in `out_protected_rim_edges`, then compacts
        // vertices and remaps the protected rim edge keys so subsequent hole filling never
        // re-closes dropped unseen patches.
        std::size_t drop_unseen_patches_preserving_rim(
            TriangleMesh& mesh,
            const std::vector<std::uint8_t>& unseen_face_mask,
            std::unordered_set<std::uint64_t>& out_protected_rim_edges) {
            const std::size_t nf = mesh.faces.size();
            if (nf == 0u || unseen_face_mask.size() != nf) {
                return 0u;
            }

            std::unordered_map<std::uint64_t, std::vector<std::uint32_t>> edge_to_faces;
            edge_to_faces.reserve(nf * 2u);
            for (std::size_t fi = 0; fi < nf; ++fi) {
                const auto& f = mesh.faces[fi];
                const auto f32 = static_cast<std::uint32_t>(fi);
                edge_to_faces[edge_key(f.x, f.y)].push_back(f32);
                edge_to_faces[edge_key(f.y, f.z)].push_back(f32);
                edge_to_faces[edge_key(f.z, f.x)].push_back(f32);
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
                    const auto& f = mesh.faces[cur];
                    const std::uint64_t eks[3] = {
                        edge_key(f.x, f.y),
                        edge_key(f.y, f.z),
                        edge_key(f.z, f.x),
                    };
                    for (const std::uint64_t ek : eks) {
                        const auto it = edge_to_faces.find(ek);
                        if (it == edge_to_faces.end()) {
                            continue;
                        }
                        for (const std::uint32_t nb : it->second) {
                            if (unseen_face_mask[nb] != 0u && visited[nb] == 0u) {
                                visited[nb] = 1u;
                                stack.push_back(nb);
                            }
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
            std::unordered_set<std::uint64_t> old_rim_edges;
            for (const auto& [ek, inc_faces] : edge_to_faces) {
                bool any_kept = false;
                bool any_dropped = false;
                for (const std::uint32_t fi : inc_faces) {
                    if (drop_face[fi] != 0u) {
                        any_dropped = true;
                    } else {
                        any_kept = true;
                    }
                }
                if (any_kept && any_dropped) {
                    old_rim_edges.insert(ek);
                }
            }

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
            if (progress) {
                progress({MeshStage::Loading, 100.0f, "Input mesh PLY loaded"});
            }
        } else {
            auto extracted_res = extract_adaptive_surface(scene, settings, progress, stop);
            if (!extracted_res) {
                return std::unexpected(extracted_res.error());
            }
            mesh = std::move(*extracted_res);
            result.stats.extracted_vertices = mesh.vertices.size();
            result.stats.extracted_faces = mesh.faces.size();

            if (stop.stop_requested()) {
                return std::unexpected("Mesh pipeline cancelled");
            }

            // Stage 2: Single-pass view scoring -> rim-preserving unseen-patch drop -> cleanup.
            auto view_sel = score_mesh_face_views(mesh, scene, settings, progress, stop);
            if (!view_sel) {
                return std::unexpected(view_sel.error());
            }
            std::unordered_set<std::uint64_t> protected_rim_edges;
            if (view_sel->unseen_face_count > 0u) {
                (void)drop_unseen_patches_preserving_rim(
                    mesh, view_sel->unseen_face_mask, protected_rim_edges);
            }

            if (stop.stop_requested()) {
                return std::unexpected("Mesh pipeline cancelled");
            }

            const float cleanup_voxel = derive_cleanup_voxel_size(mesh, settings.voxel_size);
            MeshCleanupOptions clean_opts;
            clean_opts.smooth_surface = settings.smooth_surface;
            clean_opts.smooth_iters = settings.smooth_iters;
            clean_opts.fill_small_holes = settings.fill_small_holes;
            clean_opts.max_hole_edges = settings.max_hole_edges;
            clean_opts.progress = progress;
            auto clean_res = clean_mesh_geometry(
                mesh,
                cleanup_voxel,
                protected_rim_edges.empty() ? nullptr : &protected_rim_edges,
                clean_opts,
                stop);
            if (!clean_res) {
                return std::unexpected(clean_res.error());
            }
        }

        if (stop.stop_requested()) {
            return std::unexpected("Mesh pipeline cancelled");
        }

        // Optional global face-count decimation before PLY/HLOD export.
        if (settings.target_faces > 0u && mesh.faces.size() > settings.target_faces) {
            auto simp_res = simplify_mesh_local_origin(
                mesh, settings.target_faces, kGlobalSimplifyTargetError, {}, /*prune_islands=*/true);
            if (!simp_res) {
                return std::unexpected(simp_res.error());
            }
            compute_vertex_normals(mesh);
        }

        // Stage 3a: Vertex-colored binary PLY export (skips HLOD/UV/PageStore/bake when format==Ply).
        if (want_ply) {
            TriangleMesh ply_mesh = want_osgb ? mesh : std::move(mesh);
            if (auto bake_res = bake_vertex_colors(ply_mesh, scene, settings, progress, stop); !bake_res) {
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

        // Stage 3b: Smart3D Quadtree HLOD -> parallel xatlas UV unwrap -> RAII PageStore ->
        // occlusion-safe linear-light SH0-anchored baking -> payload-atomic OSGB v91 export.
        auto hlod_res = build_smart3d_quadtree_hlod(mesh, settings, progress, stop);
        if (!hlod_res) {
            return std::unexpected(hlod_res.error());
        }
        HlodTree tree = std::move(*hlod_res);
        result.stats.tile_count = tree.macro_roots.size();
        result.stats.hlod_node_count = tree.nodes.size();

        if (stop.stop_requested()) {
            return std::unexpected("Mesh pipeline cancelled");
        }

        std::vector<UnwrapBatchItem> unwrap_items;
        unwrap_items.reserve(tree.nodes.size());
        for (const HlodNode& node : tree.nodes) {
            unwrap_items.push_back(UnwrapBatchItem{
                &node.mesh,
                settings.texel_size,
                settings.texture_size,
                settings.uv_padding,
            });
        }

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

        auto bake_res = bake_atlas_textures(unwrap_ptrs, scene, *page_store, settings, progress, stop);
        if (!bake_res) {
            return std::unexpected(bake_res.error());
        }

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
        return result;
    }

} // namespace geosun::splat::mesh
