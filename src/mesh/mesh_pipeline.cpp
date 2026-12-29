/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#define GLM_ENABLE_EXPERIMENTAL

#include "mesh/mesh_pipeline.hpp"

#include "core/environment.hpp"
#include "core/logger.hpp"
#include "core/native_fs.hpp"
#include "core/path_utils.hpp"
#include "core/tensor/internal/memory_pool.hpp"
#include "io/scene_policy.hpp"
#include "mesh/export/osgb_writer.hpp"
#include "mesh/export/ply_writer.hpp"
#include "mesh/extraction/adaptive_extractor.hpp"
#include "mesh/geometry/mesh_cleanup.hpp"
#include "mesh/geometry/mesh_hole_fill.hpp"
#include "mesh/geometry/mesh_simplify.hpp"
#include "mesh/io/tile_shard_store.hpp"
#include "mesh/lod/mesh_clipper.hpp"
#include "mesh/lod/quadtree_hlod.hpp"
#include "mesh/reader/ply_mesh_reader.hpp"
#include "mesh/texture/page_store.hpp"
#include "mesh/texture/texture_bake.hpp"
#include "mesh/texture/uv_unwrap.hpp"

#include <glm/gtc/matrix_inverse.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtx/euler_angles.hpp>
#include <meshoptimizer.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <format>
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

        [[nodiscard]] std::vector<glm::dvec3> extract_camera_world_centers(
            const std::vector<std::shared_ptr<core::Camera>>& cameras) {
            std::vector<glm::dvec3> out(cameras.size(), glm::dvec3(0.0));
            for (std::size_t i = 0u; i < cameras.size(); ++i) {
                const auto& cam = cameras[i];
                if (!cam || !cam->R().is_valid() || !cam->T().is_valid()) {
                    continue;
                }
                const core::Tensor R_cpu = cam->R().to(core::DataType::Float32).cpu().contiguous();
                const core::Tensor T_cpu = cam->T().to(core::DataType::Float32).cpu().contiguous();
                if (R_cpu.numel() != 9u || T_cpu.numel() != 3u) {
                    continue;
                }
                const float* R = R_cpu.ptr<float>();
                const float* T = T_cpu.ptr<float>();
                out[i] = glm::dvec3(
                    -(static_cast<double>(R[0]) * T[0] + static_cast<double>(R[3]) * T[1] + static_cast<double>(R[6]) * T[2]),
                    -(static_cast<double>(R[1]) * T[0] + static_cast<double>(R[4]) * T[1] + static_cast<double>(R[7]) * T[2]),
                    -(static_cast<double>(R[2]) * T[0] + static_cast<double>(R[5]) * T[1] + static_cast<double>(R[8]) * T[2]));
            }
            return out;
        }

        [[nodiscard]] double xy_distance_to_box(
            const glm::dvec3& p,
            const glm::dvec2& bmin,
            const glm::dvec2& bmax) noexcept {
            double dx = 0.0;
            double dy = 0.0;
            if (p.x < bmin.x) dx = bmin.x - p.x;
            else if (p.x > bmax.x) dx = p.x - bmax.x;
            if (p.y < bmin.y) dy = bmin.y - p.y;
            else if (p.y > bmax.y) dy = p.y - bmax.y;
            return std::sqrt(dx * dx + dy * dy);
        }

        [[nodiscard]] std::vector<std::shared_ptr<core::Camera>> select_cameras_for_xy_region(
            const std::vector<std::shared_ptr<core::Camera>>& all_cameras,
            const std::vector<glm::dvec3>& cam_centers,
            const glm::dvec2& bmin,
            const glm::dvec2& bmax,
            const double radius_m,
            const std::size_t max_count = 0u) {
            std::vector<std::pair<double, std::size_t>> in_range;
            std::vector<std::pair<double, std::size_t>> all_scored;
            in_range.reserve(all_cameras.size());
            all_scored.reserve(all_cameras.size());
            for (std::size_t i = 0u; i < all_cameras.size(); ++i) {
                const double d = xy_distance_to_box(cam_centers[i], bmin, bmax);
                all_scored.emplace_back(d, i);
                if (d <= radius_m) {
                    in_range.emplace_back(d, i);
                }
            }
            if (in_range.empty() && !all_scored.empty()) {
                const std::size_t fallback_k = std::min<std::size_t>(16u, all_scored.size());
                std::partial_sort(
                    all_scored.begin(),
                    all_scored.begin() + static_cast<std::ptrdiff_t>(fallback_k),
                    all_scored.end());
                in_range.assign(
                    all_scored.begin(),
                    all_scored.begin() + static_cast<std::ptrdiff_t>(fallback_k));
            }
            // Keep deterministic index ordering for reproducible view scoring & baking.
            std::sort(in_range.begin(), in_range.end(), [](const auto& a, const auto& b) {
                return a.second < b.second;
            });
            std::vector<std::shared_ptr<core::Camera>> selected;
            if (max_count > 0u && in_range.size() > max_count) {
                selected.reserve(max_count);
                for (std::size_t k = 0u; k < max_count; ++k) {
                    const std::size_t pick = (k * in_range.size()) / max_count;
                    selected.push_back(all_cameras[in_range[pick].second]);
                }
            } else {
                selected.reserve(in_range.size());
                for (const auto& [dist, idx] : in_range) {
                    (void)dist;
                    selected.push_back(all_cameras[idx]);
                }
            }
            return selected;
        }

        [[nodiscard]] std::expected<TileSpatialFilter, std::string> build_tile_spatial_filter(
            const MeshInputScene& scene,
            const float max_range) {
            TileSpatialFilter filter;
            if (scene.roi_cropbox.has_value()) {
                const auto& box = *scene.roi_cropbox;
                const glm::vec3 bmin{box[0], box[1], box[2]};
                const glm::vec3 bmax{box[3], box[4], box[5]};
                if (!std::isfinite(bmin.x) || !std::isfinite(bmin.y) || !std::isfinite(bmin.z) ||
                    !std::isfinite(bmax.x) || !std::isfinite(bmax.y) || !std::isfinite(bmax.z) ||
                    !(bmin.x < bmax.x && bmin.y < bmax.y && bmin.z < bmax.z)) {
                    return std::unexpected("Invalid ROI cropbox bounds for tiled spatial filter");
                }
                const glm::vec3 center = 0.5f * (bmin + bmax);
                filter.box_half_extents = 0.5f * (bmax - bmin);
                glm::mat4 box_to_world = glm::translate(glm::mat4{1.0f}, center);
                if (scene.roi_cropbox_rotation.has_value()) {
                    const auto& deg = *scene.roi_cropbox_rotation;
                    box_to_world *= glm::eulerAngleXYZ(
                        glm::radians(deg[0]), glm::radians(deg[1]), glm::radians(deg[2]));
                }
                filter.world_to_box = glm::inverse(box_to_world);
                filter.has_cropbox = true;
            }
            if (std::isfinite(max_range) && max_range > 0.0f && !scene.cameras.empty()) {
                filter.max_range = max_range;
                filter.camera_centers.reserve(scene.cameras.size());
                glm::vec3 cmin(std::numeric_limits<float>::infinity());
                glm::vec3 cmax(-std::numeric_limits<float>::infinity());
                for (const auto& cam : scene.cameras) {
                    if (!cam || !cam->R().is_valid() || !cam->T().is_valid()) {
                        continue;
                    }
                    const core::Tensor R_cpu = cam->R().to(core::DataType::Float32).cpu().contiguous();
                    const core::Tensor T_cpu = cam->T().to(core::DataType::Float32).cpu().contiguous();
                    if (R_cpu.numel() != 9u || T_cpu.numel() != 3u) {
                        continue;
                    }
                    const float* R = R_cpu.ptr<float>();
                    const float* T = T_cpu.ptr<float>();
                    const glm::vec3 c(
                        -(R[0] * T[0] + R[3] * T[1] + R[6] * T[2]),
                        -(R[1] * T[0] + R[4] * T[1] + R[7] * T[2]),
                        -(R[2] * T[0] + R[5] * T[1] + R[8] * T[2]));
                    if (std::isfinite(c.x) && std::isfinite(c.y) && std::isfinite(c.z)) {
                        filter.camera_centers.push_back(c);
                        cmin = glm::min(cmin, c);
                        cmax = glm::max(cmax, c);
                    }
                }
                if (!filter.camera_centers.empty()) {
                    filter.has_camera_bbox = true;
                    filter.camera_bbox_min = cmin;
                    filter.camera_bbox_max = cmax;
                }
            }
            return filter;
        }

        void append_mesh_into(TriangleMesh& dst, const TriangleMesh& src) {
            if (src.vertices.empty() || src.faces.empty()) {
                return;
            }
            const auto base_v = static_cast<std::uint32_t>(dst.vertices.size());
            const bool keep_normals = (dst.vertices.empty() || dst.normals.size() == dst.vertices.size()) &&
                                      (src.normals.size() == src.vertices.size());
            const bool keep_colors = (dst.vertices.empty() || dst.colors.size() == dst.vertices.size()) &&
                                     (src.colors.size() == src.vertices.size());
            dst.vertices.insert(dst.vertices.end(), src.vertices.begin(), src.vertices.end());
            if (keep_normals) {
                dst.normals.insert(dst.normals.end(), src.normals.begin(), src.normals.end());
            } else {
                dst.normals.clear();
            }
            if (keep_colors) {
                dst.colors.insert(dst.colors.end(), src.colors.begin(), src.colors.end());
            } else {
                dst.colors.clear();
            }
            dst.faces.reserve(dst.faces.size() + src.faces.size());
            for (const auto& f : src.faces) {
                dst.faces.emplace_back(f.x + base_v, f.y + base_v, f.z + base_v);
            }
        }

        [[nodiscard]] std::expected<MeshBuildResult, std::string> run_tiled_streaming_mesh_pipeline(
            const MeshInputScene& scene,
            const std::filesystem::path& ply_path,
            const std::filesystem::path& osgb_dir,
            const std::filesystem::path& scratch_dir,
            const bool want_ply,
            const bool want_osgb,
            const SplatMeshSettings& settings,
            const MeshProgressCallback& progress,
            const std::stop_token stop) {
            const auto t_start = std::chrono::steady_clock::now();

            // Resolve world-origin-aligned macro-tile and leaf grid dimensions so every leaf cut
            // plane aligns exactly with macro-tile boundaries.
            float target_macro_m = settings.macro_tile_size;
#ifndef GSPLAT_DELIVERY_MODE
            if (!(target_macro_m > 0.0f)) {
                if (const auto env_m = core::environment::value("GSPLAT_MESH_MACRO_TILE_M");
                    env_m && !env_m->empty()) {
                    char* end_p = nullptr;
                    const double v = std::strtod(env_m->c_str(), &end_p);
                    if (end_p != env_m->c_str() && std::isfinite(v) && v > 0.0) {
                        target_macro_m = static_cast<float>(v);
                    }
                }
            }
#endif
            if (!(target_macro_m > 0.0f)) {
                const double vram_gb = io::query_training_gpu_vram_gib().value_or(12.0);
                target_macro_m = (vram_gb <= 10.0) ? 50.0f : ((vram_gb <= 16.0) ? 100.0f : 200.0f);
                if (scene.tile_manifest_path.has_value()) {
                    const auto mf = read_tile_shard_manifest(*scene.tile_manifest_path);
                    if (!mf) {
                        return std::unexpected(mf.error());
                    }
                    if (mf->macro_tile_size_m > 0.0) {
                        target_macro_m = std::min(target_macro_m, static_cast<float>(mf->macro_tile_size_m));
                    }
                }
            }

            int macro_span_cells = 4;
            float leaf_size_m = 50.0f;
            float macro_tile_size_m = target_macro_m;
            if (settings.tile_size > 0.0f) {
                leaf_size_m = settings.tile_size;
                macro_span_cells = 1;
                while (macro_span_cells < 8 &&
                       static_cast<float>(macro_span_cells * 2) * leaf_size_m <= target_macro_m * 1.25f) {
                    macro_span_cells *= 2;
                }
                macro_tile_size_m = static_cast<float>(macro_span_cells) * leaf_size_m;
            } else {
                macro_span_cells = (target_macro_m >= 80.0f) ? 4 : ((target_macro_m >= 20.0f) ? 2 : 1);
                leaf_size_m = target_macro_m / static_cast<float>(macro_span_cells);
                macro_tile_size_m = target_macro_m;
            }

            const float halo_m =
                (settings.tile_halo_m > 0.0f)
                    ? settings.tile_halo_m
                    : std::clamp(0.16f * macro_tile_size_m, std::min(8.0f, 0.35f * macro_tile_size_m), 20.0f);

            if (progress) {
                progress({MeshStage::Loading, 5.0f, "Building spatial tile shards"});
            }

            auto spatial_filter_res = build_tile_spatial_filter(scene, settings.max_range);
            if (!spatial_filter_res) {
                return std::unexpected(spatial_filter_res.error());
            }
            const TileSpatialFilter& spatial_filter = *spatial_filter_res;
            const TileSpatialFilter* spatial_filter_ptr =
                (spatial_filter.has_cropbox ||
                 (spatial_filter.max_range > 0.0f &&
                  (!spatial_filter.camera_centers.empty() || spatial_filter.has_camera_bbox)))
                    ? &spatial_filter
                    : nullptr;

            std::expected<TileShardStore, std::string> store_res =
                std::unexpected(std::string("No valid splat source for tiled streaming"));
            if (scene.tile_manifest_path.has_value()) {
                store_res = TileShardStore::open_from_manifest(
                    *scene.tile_manifest_path, macro_tile_size_m, halo_m, stop);
            } else if (scene.defer_monolithic_model_load) {
                store_res = TileShardStore::create_from_ply(
                    scene.model_path, scratch_dir, macro_tile_size_m, halo_m, stop, spatial_filter_ptr);
            } else if (scene.model && scene.model->size() > 0u) {
                store_res = TileShardStore::create_from_splat_data(
                    *scene.model, scratch_dir, macro_tile_size_m, halo_m, stop, spatial_filter_ptr);
            }
            if (!store_res) {
                return std::unexpected(store_res.error());
            }
            TileShardStore store = std::move(*store_res);
            if (store.macro_tiles().empty()) {
                return std::unexpected("TileShardStore discovered zero non-empty macro-tiles");
            }

            const float resolved_voxel =
                (settings.voxel_size > 0.0f)
                    ? settings.voxel_size
                    : std::clamp(0.65f * store.estimated_spatial_spacing(), 0.015f, 0.20f);
            const float auto_texel_factor =
                (settings.preset == MeshQualityPreset::Fast)
                    ? 0.70f
                    : ((settings.preset == MeshQualityPreset::High) ? 0.30f : 0.48f);
            const float effective_texel_size =
                (settings.texel_size > 0.0f)
                    ? settings.texel_size
                    : std::clamp(auto_texel_factor * std::max(resolved_voxel, 1e-3f), 0.002f, 0.10f);
            const float max_world_err = resolve_simplify_world_error(settings, resolved_voxel);
            const float base_skirt_depth = std::clamp(3.0f * std::max(max_world_err, resolved_voxel), 0.02f, 0.35f);

            LOG_INFO("Mesh [tiled]: {} macro-tiles (macro={:.1f}m, leaf={:.1f}m, halo={:.1f}m, voxel={:.4f}m, texel={:.4f}m, {} splats)",
                     store.macro_tiles().size(), macro_tile_size_m, leaf_size_m, halo_m,
                     resolved_voxel, effective_texel_size, store.total_input_splats());

            std::optional<OsgbStreamingWriter> osgb_writer;
            OsgbWriteOptions osgb_opts;
            if (want_osgb) {
                osgb_opts.srs = settings.osgb_srs.empty() ? "ENU:0,0" : settings.osgb_srs;
                osgb_opts.srs_origin = settings.osgb_origin.has_value()
                                           ? *settings.osgb_origin
                                           : scene.world_origin;
                osgb_opts.write_metadata = settings.osgb_write_metadata;
                auto wr_res = OsgbStreamingWriter::begin(osgb_dir, osgb_opts);
                if (!wr_res) {
                    return std::unexpected(wr_res.error());
                }
                osgb_writer = std::move(*wr_res);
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

            const std::vector<glm::dvec3> cam_centers = extract_camera_world_centers(scene.cameras);
            const double cam_radius_m = std::max(
                static_cast<double>(halo_m) + 45.0,
                (settings.max_range > 0.0f) ? static_cast<double>(settings.max_range) : 60.0);

            MeshBuildResult result;
            result.stats.input_splats = store.total_input_splats();

            std::vector<UpperPyramidInput> macro_root_inputs;
            macro_root_inputs.reserve(store.macro_tiles().size());
            TriangleMesh stitched_ply;
            int max_macro_tree_depth = 0;

            const std::size_t num_tiles = store.macro_tiles().size();
            for (std::size_t ti = 0u; ti < num_tiles; ++ti) {
                if (stop.stop_requested()) {
                    return std::unexpected("Mesh tiled streaming pipeline cancelled");
                }
                const auto& tile = store.macro_tiles()[ti];
                const float tile_pct = 100.0f * (static_cast<float>(ti) / static_cast<float>(std::max<std::size_t>(1u, num_tiles)));
                if (progress) {
                    progress({MeshStage::Extracting, tile_pct,
                              std::format("Processing macro-tile {}/{} ({})", ti + 1u, num_tiles, tile.id)});
                }

                auto splats_res = store.load_macro_tile_splats(ti, stop);
                if (!splats_res) {
                    return std::unexpected(splats_res.error());
                }
                if (splats_res->size() == 0u) {
                    continue;
                }

                MeshInputScene tile_scene;
                tile_scene.model = std::make_unique<core::SplatData>(std::move(*splats_res));
                tile_scene.cameras = select_cameras_for_xy_region(
                    scene.cameras, cam_centers, tile.core_min, tile.core_max, cam_radius_m, 0u);
                tile_scene.roi_cropbox = scene.roi_cropbox;
                tile_scene.roi_cropbox_rotation = scene.roi_cropbox_rotation;
                tile_scene.mask_mode = scene.mask_mode;
                tile_scene.has_masks = scene.has_masks;
                tile_scene.has_solid_mask_band = scene.has_solid_mask_band;
                tile_scene.has_rolling_shutter = scene.has_rolling_shutter;
                tile_scene.world_origin = scene.world_origin;
                tile_scene.model_path = scene.model_path;
                tile_scene.data_path = scene.data_path;
                tile_scene.scene_bundle = scene.scene_bundle;

                // 1. Halo-padded surface extraction with locked global voxel_size and canonical dedup.
                auto extracted_res = extract_adaptive_surface_for_tile(
                    *tile_scene.model, tile_scene, tile_scene.cameras, settings,
                    resolved_voxel, /*allow_stream_simplify=*/false, {}, stop);
                core::CudaMemoryPool::instance().trim_cached_memory();
                if (!extracted_res) {
                    return std::unexpected(std::format(
                        "Surface extraction failed on macro-tile '{}': {}",
                        tile.id, extracted_res.error()));
                }
                if (!extracted_res->has_value()) {
                    LOG_INFO("Mesh [tiled]: skipping empty edge macro-tile '{}' (no surface crossing)", tile.id);
                    tile_scene.model.reset();
                    continue;
                }
                TriangleMesh halo_mesh = std::move(**extracted_res);
                result.stats.extracted_vertices += halo_mesh.vertices.size();
                result.stats.extracted_faces += halo_mesh.faces.size();

                // 2. Cleanup, view scoring, relax, smooth, hole fill, and pre-clip smooth normals
                //    strictly on the halo-padded mesh BEFORE clipping to the macro-tile core.
                //    Skip centroid-shifted vertex merging (MarchingTets already welds deterministically
                //    in world coords) and lock spurious/spike thresholds to global `resolved_voxel`
                //    so adjacent macro-tiles make identical cleanup decisions on shared seams.
                MeshCleanupOptions topo_opts;
                topo_opts.merge_distance_factor = 0.0f;
                topo_opts.min_component_faces = 32u;
                topo_opts.spurious_edge_factor = 30.0f;
                topo_opts.spurious_component_factor = 10.0f;
                topo_opts.remove_spikes = true;
                topo_opts.deterministic_world_thresholds = true;
                topo_opts.relax_tangential = false;
                topo_opts.smooth_surface = false;
                topo_opts.fill_small_holes = false;
                auto topo_res = clean_mesh_geometry(halo_mesh, resolved_voxel, nullptr, topo_opts, stop);
                if (!topo_res) {
                    return std::unexpected(topo_res.error());
                }
                if (halo_mesh.faces.empty()) {
                    continue;
                }

                const int scoring_w = (settings.extract_max_width > 0)
                                          ? std::min(1024, settings.extract_max_width)
                                          : 1024;
                auto view_sel = score_mesh_face_views(halo_mesh, tile_scene, settings, {}, stop, scoring_w);
                if (!view_sel) {
                    return std::unexpected(view_sel.error());
                }
                std::unordered_set<std::uint64_t> protected_rim_edges;
                if (view_sel->unseen_face_count > 0u) {
                    (void)drop_unseen_patches_preserving_rim(
                        halo_mesh, view_sel->unseen_face_mask, protected_rim_edges);
                }
                if (halo_mesh.faces.empty()) {
                    continue;
                }

                const std::unordered_set<std::uint64_t>* rim_ptr =
                    protected_rim_edges.empty() ? nullptr : &protected_rim_edges;
                (void)relax_mesh_tangential(halo_mesh, 2, 0.35f, rim_ptr, stop);
                if (stop.stop_requested()) {
                    return std::unexpected("Mesh tiled streaming pipeline cancelled");
                }
                if (settings.smooth_surface && settings.smooth_iters > 0) {
                    (void)smooth_mesh_taubin_csr(halo_mesh, settings.smooth_iters, 0.5f, -0.53f, rim_ptr, stop);
                    if (stop.stop_requested()) {
                        return std::unexpected("Mesh tiled streaming pipeline cancelled");
                    }
                }
                if (settings.fill_small_holes && settings.max_hole_edges >= 3) {
                    (void)fill_small_mesh_holes(halo_mesh, settings.max_hole_edges, rim_ptr, stop);
                    if (stop.stop_requested()) {
                        return std::unexpected("Mesh tiled streaming pipeline cancelled");
                    }
                }
                compute_vertex_normals(halo_mesh);

                // 3. Exact double-precision clip to macro-tile core box [core_min, core_max].
                auto clip_res = clip_mesh_to_xy_box(
                    halo_mesh, tile.core_min.x, tile.core_max.x, tile.core_min.y, tile.core_max.y, stop);
                halo_mesh = TriangleMesh{};
                if (!clip_res) {
                    return std::unexpected(clip_res.error());
                }
                ClippedCell clipped = std::move(*clip_res);
                if (clipped.mesh.faces.empty()) {
                    continue;
                }

                // 4. Boundary-locked QEM simplification: simplifies interior to `max_world_err`
                //    while locking shared cut-plane vertices, preserving cross-tile components
                //    (`prune_islands = false`), and restoring compatible pre-clip boundary normals.
                if (max_world_err > 0.0f && clipped.mesh.faces.size() > 4u) {
                    std::vector<BoundaryNormalSample> boundary_normals;
                    std::vector<std::uint8_t> locks(clipped.mesh.vertices.size(), 0u);
                    const bool has_bn = clipped.mesh.normals.size() == clipped.mesh.vertices.size();
                    for (std::size_t vi = 0u; vi < clipped.boundary_vertex_mask.size(); ++vi) {
                        if (clipped.boundary_vertex_mask[vi] != 0u) {
                            locks[vi] = static_cast<std::uint8_t>(meshopt_SimplifyVertex_Lock);
                            if (has_bn) {
                                boundary_normals.push_back(BoundaryNormalSample{
                                    clipped.mesh.vertices[vi],
                                    clipped.mesh.normals[vi],
                                });
                            }
                        }
                    }
                    clipped.mesh.normals.clear();
                    auto simp_res = simplify_mesh_world_error(
                        clipped.mesh, max_world_err, 4u, locks, /*prune_islands=*/false);
                    if (!simp_res) {
                        return std::unexpected(simp_res.error());
                    }
                    if (clipped.mesh.faces.empty()) {
                        continue;
                    }
                    compute_vertex_normals(clipped.mesh);
                    restore_compatible_boundary_normals(clipped.mesh, boundary_normals);
                }

                if (want_ply) {
                    TriangleMesh tile_ply = want_osgb ? clipped.mesh : std::move(clipped.mesh);
                    if (auto vb = bake_vertex_colors(tile_ply, tile_scene, settings, {}, stop, nullptr); !vb) {
                        return std::unexpected(vb.error());
                    }
                    append_mesh_into(stitched_ply, tile_ply);
                }

                if (want_osgb) {
                    auto hlod_res = build_single_macro_tile_hlod(
                        clipped.mesh, tile.mx, tile.my, leaf_size_m, macro_span_cells, settings, stop);
                    clipped = ClippedCell{};
                    if (!hlod_res) {
                        return std::unexpected(hlod_res.error());
                    }
                    HlodTree tile_tree = std::move(*hlod_res);
                    max_macro_tree_depth = std::max(max_macro_tree_depth, tile_tree.max_depth);

                    // Save lightweight untextured macro-root geometry (~15k-30k faces) for Phase 2.
                    const int root_idx = tile_tree.macro_roots[0];
                    const HlodNode& root_node = tile_tree.nodes[static_cast<std::size_t>(root_idx)];
                    macro_root_inputs.push_back(UpperPyramidInput{
                        .mx = tile.mx,
                        .my = tile.my,
                        .id = root_node.id,
                        .data_rel_path = root_node.id + "/" + root_node.id + ".osgb",
                        .sphere_center = root_node.sphere_center,
                        .sphere_radius = root_node.sphere_radius,
                        .mesh = root_node.mesh,
                    });

                    // Compute node heights for MIP texel scaling within this macro-tile.
                    std::vector<int> subtree_height(tile_tree.nodes.size(), -1);
                    auto compute_height = [&](auto& self, const int idx) -> int {
                        int& cached = subtree_height[static_cast<std::size_t>(idx)];
                        if (cached >= 0) return cached;
                        const auto& chs = tile_tree.nodes[static_cast<std::size_t>(idx)].children;
                        if (chs.empty()) return cached = 0;
                        int mh = 0;
                        for (const int ch : chs) mh = std::max(mh, self(self, ch));
                        return cached = mh + 1;
                    };
                    for (std::size_t ni = 0u; ni < tile_tree.nodes.size(); ++ni) {
                        (void)compute_height(compute_height, static_cast<int>(ni));
                    }

                    std::vector<UnwrapBatchItem> unwrap_items;
                    unwrap_items.reserve(tile_tree.nodes.size());
                    for (std::size_t ni = 0u; ni < tile_tree.nodes.size(); ++ni) {
                        const int h = std::clamp(subtree_height[ni], 0, 5);
                        unwrap_items.push_back(UnwrapBatchItem{
                            &tile_tree.nodes[ni].mesh,
                            std::ldexp(effective_texel_size, h),
                            settings.texture_size,
                            settings.uv_padding,
                        });
                    }
                    auto unwrap_res = unwrap_mesh_batch(unwrap_items, stop, {});
                    if (!unwrap_res) {
                        return std::unexpected(unwrap_res.error());
                    }

                    std::vector<UnwrapResult> unwrapped_ok;
                    std::vector<std::size_t> tile_page_offsets;
                    unwrapped_ok.reserve(tile_tree.nodes.size());
                    tile_page_offsets.reserve(tile_tree.nodes.size());
                    std::size_t tile_pages = 0u;
                    std::uint64_t tile_est_bytes = 0u;
                    for (std::size_t ni = 0u; ni < tile_tree.nodes.size(); ++ni) {
                        if (!(*unwrap_res)[ni]) {
                            return std::unexpected(std::format(
                                "UV unwrap failed for macro-tile node '{}': {}",
                                tile_tree.nodes[ni].id, (*unwrap_res)[ni].error()));
                        }
                        tile_page_offsets.push_back(tile_pages);
                        for (const int side : (*unwrap_res)[ni]->page_sizes) {
                            const auto px = static_cast<std::uint64_t>(std::max(side, 0));
                            tile_est_bytes += std::max<std::uint64_t>(kMinEstimatedPageBytes, (px * px * 3u) / 4u);
                        }
                        tile_pages += (*unwrap_res)[ni]->page_sizes.size();
                        unwrapped_ok.push_back(std::move(*(*unwrap_res)[ni]));
                        tile_tree.nodes[ni].mesh = TriangleMesh{};
                    }
                    if (tile_pages == 0u) {
                        return std::unexpected(std::format(
                            "UV unwrap produced zero pages for macro-tile '{}'", tile.id));
                    }

                    auto tile_ps_res = PageStore::create(scratch_dir, tile_pages, tile_est_bytes);
                    if (!tile_ps_res) {
                        return std::unexpected(tile_ps_res.error());
                    }
                    std::unique_ptr<PageStore> tile_ps = std::move(*tile_ps_res);

                    std::vector<UnwrapResult*> unwrap_ptrs;
                    unwrap_ptrs.reserve(unwrapped_ok.size());
                    for (UnwrapResult& u : unwrapped_ok) {
                        unwrap_ptrs.push_back(&u);
                    }
                    auto bake_res = bake_atlas_textures(unwrap_ptrs, tile_scene, *tile_ps, settings, {}, stop);
                    if (!bake_res) {
                        return std::unexpected(bake_res.error());
                    }

                    bool any_skirts_added = false;
                    for (std::size_t ni = 0u; ni < tile_tree.nodes.size(); ++ni) {
                        HlodNode& node = tile_tree.nodes[ni];
                        node.mesh = std::move(unwrapped_ok[ni].mesh);
                        if (settings.add_lod_skirts) {
                            const double x_lo = node.has_xy_bounds ? node.bounds_min.x : tile.core_min.x;
                            const double x_hi = node.has_xy_bounds ? node.bounds_max.x : tile.core_max.x;
                            const double y_lo = node.has_xy_bounds ? node.bounds_min.y : tile.core_min.y;
                            const double y_hi = node.has_xy_bounds ? node.bounds_max.y : tile.core_max.y;
                            const float node_span = static_cast<float>(std::max(x_hi - x_lo, y_hi - y_lo));
                            const float max_skirt = std::max(0.35f, 0.03f * node_span);
                            const float node_skirt = std::clamp(
                                std::ldexp(base_skirt_depth, std::clamp(subtree_height[ni], 0, 4)),
                                0.02f, max_skirt);
                            if (append_lod_boundary_skirts(node.mesh, x_lo, x_hi, y_lo, y_hi, node_skirt) > 0u) {
                                any_skirts_added = true;
                            }
                        }
                        if (node.children.empty()) {
                            result.stats.final_vertices += node.mesh.vertices.size();
                            result.stats.final_faces += node.mesh.faces.size();
                        }
                    }
                    if (any_skirts_added) {
                        expand_hlod_tree_spheres_to_geometry(tile_tree);
                        const HlodNode& updated_root = tile_tree.nodes[static_cast<std::size_t>(root_idx)];
                        macro_root_inputs.back().sphere_center = updated_root.sphere_center;
                        macro_root_inputs.back().sphere_radius = updated_root.sphere_radius;
                    }

                    if (auto wr = osgb_writer->write_macro_tile_subtree(tile_tree, *tile_ps, tile_page_offsets, stop);
                        !wr) {
                        return std::unexpected(wr.error());
                    }
                    tile_ps->release();
                    result.stats.hlod_node_count += tile_tree.nodes.size();
                    result.stats.texture_page_count += tile_pages;
                }

                // Free per-tile GPU/CPU resources completely before loading the next macro-tile.
                tile_scene.model.reset();
                core::CudaMemoryPool::instance().trim_cached_memory();
            }

            if (want_ply) {
                if (stitched_ply.faces.empty()) {
                    return std::unexpected("Tiled mesh pipeline produced zero faces for PLY export");
                }
                if (auto wr = write_binary_ply_atomic(ply_path, stitched_ply); !wr) {
                    return std::unexpected(wr.error());
                }
                result.ply_path = ply_path;
                if (!want_osgb) {
                    result.stats.final_vertices = stitched_ply.vertices.size();
                    result.stats.final_faces = stitched_ply.faces.size();
                    result.stats.elapsed_seconds = elapsed_s(t_start);
                    store.cleanup();
                    return result;
                }
                stitched_ply = TriangleMesh{};
            }

            if (want_osgb) {
                if (macro_root_inputs.empty()) {
                    return std::unexpected("Tiled mesh pipeline produced zero non-empty macro-tiles");
                }
                result.stats.tile_count = macro_root_inputs.size();

                if (progress) {
                    progress({MeshStage::Exporting, 10.0f, "Building upper macro-pyramid"});
                }
                auto pyramid_res = build_upper_macro_pyramid(
                    std::move(macro_root_inputs), macro_tile_size_m, settings, stop);
                if (!pyramid_res) {
                    return std::unexpected(pyramid_res.error());
                }
                UpperPyramidPlan pyramid = std::move(*pyramid_res);

                // Phase 2: bake & write each synthesized upper-pyramid node (empty when <= 4 macro-tiles).
                std::unordered_map<std::string, std::pair<glm::dvec3, double>> published_spheres;
                published_spheres.reserve(pyramid.upper_nodes.size());
                for (std::size_t ui = 0u; ui < pyramid.upper_nodes.size(); ++ui) {
                    if (stop.stop_requested()) {
                        return std::unexpected("Mesh upper-pyramid export cancelled");
                    }
                    UpperPyramidNode& up = pyramid.upper_nodes[ui];
                    const int mip_shift = std::clamp(max_macro_tree_depth + up.height_above_macro, 1, 6);
                    UnwrapBatchItem item{
                        &up.node.mesh,
                        std::ldexp(effective_texel_size, mip_shift),
                        settings.texture_size,
                        settings.uv_padding,
                    };
                    auto uw_res = unwrap_mesh_batch({&item, 1u}, stop, {});
                    if (!uw_res) {
                        return std::unexpected(std::format(
                            "UV unwrap failed for upper pyramid node '{}': {}", up.node.id, uw_res.error()));
                    }
                    if (uw_res->empty()) {
                        return std::unexpected(std::format(
                            "UV unwrap returned empty batch for upper pyramid node '{}'", up.node.id));
                    }
                    if (!(*uw_res)[0]) {
                        return std::unexpected(std::format(
                            "UV unwrap failed for upper pyramid node '{}': {}", up.node.id, (*uw_res)[0].error()));
                    }
                    UnwrapResult uw = std::move(*(*uw_res)[0]);
                    const std::size_t up_pages = uw.page_sizes.size();
                    std::uint64_t up_bytes = 0u;
                    for (const int side : uw.page_sizes) {
                        const auto px = static_cast<std::uint64_t>(std::max(side, 0));
                        up_bytes += std::max<std::uint64_t>(kMinEstimatedPageBytes, (px * px * 3u) / 4u);
                    }
                    auto up_ps_res = PageStore::create(scratch_dir, std::max<std::size_t>(1u, up_pages), up_bytes);
                    if (!up_ps_res) {
                        return std::unexpected(up_ps_res.error());
                    }
                    std::unique_ptr<PageStore> up_ps = std::move(*up_ps_res);

                    // Bounded proxy splats (<= 2M) + <= 96 spatially subsampled cameras keep Phase 2 VRAM < 1.5 GB.
                    auto proxy_splats = store.load_region_proxy_splats(
                        up.bounds_min, up.bounds_max, 2'000'000u, stop);
                    if (!proxy_splats) {
                        return std::unexpected(proxy_splats.error());
                    }
                    MeshInputScene up_scene;
                    up_scene.model = std::make_unique<core::SplatData>(std::move(*proxy_splats));
                    up_scene.cameras = select_cameras_for_xy_region(
                        scene.cameras, cam_centers, up.bounds_min, up.bounds_max, 40.0, 96u);
                    up_scene.roi_cropbox = scene.roi_cropbox;
                    up_scene.roi_cropbox_rotation = scene.roi_cropbox_rotation;
                    up_scene.mask_mode = scene.mask_mode;
                    up_scene.has_masks = scene.has_masks;
                    up_scene.has_solid_mask_band = scene.has_solid_mask_band;
                    up_scene.has_rolling_shutter = scene.has_rolling_shutter;
                    up_scene.world_origin = scene.world_origin;

                    std::vector<UnwrapResult*> up_ptrs{&uw};
                    if (auto br = bake_atlas_textures(up_ptrs, up_scene, *up_ps, settings, {}, stop); !br) {
                        return std::unexpected(br.error());
                    }
                    up.node.mesh = std::move(uw.mesh);
                    if (settings.add_lod_skirts) {
                        const double x_lo = up.node.has_xy_bounds ? up.node.bounds_min.x : up.bounds_min.x;
                        const double x_hi = up.node.has_xy_bounds ? up.node.bounds_max.x : up.bounds_max.x;
                        const double y_lo = up.node.has_xy_bounds ? up.node.bounds_min.y : up.bounds_min.y;
                        const double y_hi = up.node.has_xy_bounds ? up.node.bounds_max.y : up.bounds_max.y;
                        const float node_span = static_cast<float>(std::max(x_hi - x_lo, y_hi - y_lo));
                        const float max_skirt = std::max(0.35f, 0.03f * node_span);
                        const float up_skirt = std::clamp(
                            std::ldexp(base_skirt_depth, std::clamp(max_macro_tree_depth + up.height_above_macro, 1, 6)),
                            0.02f, max_skirt);
                        (void)append_lod_boundary_skirts(
                            up.node.mesh, x_lo, x_hi, y_lo, y_hi, up_skirt);
                    }
                    // Expand bounding sphere to strictly enclose newly appended skirts and any
                    // already-expanded child upper-pyramid spheres.
                    {
                        double max_r = up.node.sphere_radius;
                        for (const std::string& ch_rel : up.child_rel_paths) {
                            if (const auto it = published_spheres.find(ch_rel); it != published_spheres.end()) {
                                const double d = glm::length(it->second.first - up.node.sphere_center) + it->second.second;
                                if (std::isfinite(d) && d > max_r) {
                                    max_r = d;
                                }
                            }
                        }
                        for (const glm::vec3& v : up.node.mesh.vertices) {
                            const double d = glm::length(glm::dvec3(v) - up.node.sphere_center);
                            if (std::isfinite(d) && d > max_r) {
                                max_r = d;
                            }
                        }
                        if (max_r > up.node.sphere_radius) {
                            up.node.sphere_radius = max_r * (1.0 + 1e-12);
                        }
                        published_spheres[up.data_rel_path] = {up.node.sphere_center, up.node.sphere_radius};
                    }
                    if (auto wr = osgb_writer->write_upper_pyramid_node(
                            up.node, up.child_rel_paths, *up_ps, 0u, stop);
                        !wr) {
                        return std::unexpected(wr.error());
                    }
                    up.node.mesh = TriangleMesh{};
                    up_ps->release();
                    up_scene.model.reset();
                    core::CudaMemoryPool::instance().trim_cached_memory();
                    result.stats.hlod_node_count += 1u;
                    result.stats.texture_page_count += up_pages;
                }

                std::vector<OsgbRootRef> top_refs;
                top_refs.reserve(pyramid.top_roots.size());
                for (const auto& tr : pyramid.top_roots) {
                    glm::dvec3 sc = tr.sphere_center;
                    double sr = tr.sphere_radius;
                    if (const auto it = published_spheres.find(tr.data_rel_path); it != published_spheres.end()) {
                        sc = it->second.first;
                        sr = it->second.second;
                    }
                    top_refs.push_back(OsgbRootRef{
                        .id = tr.id,
                        .data_rel_path = tr.data_rel_path,
                        .sphere_center = sc,
                        .sphere_radius = sr,
                    });
                }
                auto pub_res = osgb_writer->publish_atomic(top_refs, stop);
                if (!pub_res) {
                    return std::unexpected(pub_res.error());
                }
                result.osgb_path = *pub_res;
                result.osgb_dir = osgb_dir;
            }

            store.cleanup();
            result.stats.elapsed_seconds = elapsed_s(t_start);
            LOG_INFO("Mesh [tiled]: completed ({} macro-tiles, {} nodes, {} pages) in {:.2f}s",
                     result.stats.tile_count, result.stats.hlod_node_count,
                     result.stats.texture_page_count, result.stats.elapsed_seconds);
            if (progress) {
                progress({MeshStage::Exporting, 100.0f, "OSGB export complete"});
            }
            return result;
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
        const bool has_streaming_source =
            scene.tile_manifest_path.has_value() || scene.defer_monolithic_model_load;
        if (!has_streaming_source && (!scene.model || scene.model->size() == 0u)) {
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

#ifndef GSPLAT_DELIVERY_MODE
        const bool env_force_stream = core::environment::flag("GSPLAT_MESH_TILED_STREAMING", false);
#else
        constexpr bool env_force_stream = false;
#endif
        const bool use_tiled_streaming =
            settings.from_mesh_path.empty() &&
            settings.tiled_streaming != MeshTiledStreamingMode::Disabled &&
            (has_streaming_source ||
             settings.tiled_streaming == MeshTiledStreamingMode::Force ||
             env_force_stream);
        if (use_tiled_streaming) {
            return run_tiled_streaming_mesh_pipeline(
                scene, ply_path, osgb_dir, scratch_dir, want_ply, want_osgb, settings, progress, stop);
        }

        if (!scene.model || scene.model->size() == 0u) {
            return std::unexpected(
                "Non-tiled mesh pipeline requires a loaded non-empty splat model "
                "(cannot run when model load was deferred or manifest-backed with tiled streaming disabled or --from-mesh)");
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
            auto loaded_res = geosun::splat::mesh::load_ply_mesh(settings.from_mesh_path);
            if (!loaded_res) {
                return std::unexpected(loaded_res.error());
            }
            mesh = std::move(loaded_res->mesh);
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
            const float max_world_err = resolve_simplify_world_error(settings, resolved_voxel);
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

        // Stage 6b: Smart3D Quadtree HLOD -> parallel planar-cluster UV unwrap -> RAII PageStore ->
        // occlusion-safe linear-light SH0-anchored baking -> payload-atomic OSGB v91 export.
        reusable_view_sel.reset();
        const auto t_hlod = std::chrono::steady_clock::now();
        auto hlod_res = build_smart3d_quadtree_hlod(mesh, settings, progress, stop);
        if (!hlod_res) {
            return std::unexpected(hlod_res.error());
        }
        HlodTree tree = std::move(*hlod_res);
        // Release full-scene mesh immediately after HLOD construction to minimize host RAM during UV & baking.
        mesh = TriangleMesh{};
        result.stats.tile_count = tree.macro_roots.size();
        result.stats.hlod_node_count = tree.nodes.size();
        LOG_INFO("Mesh: built HLOD ({} macro-tiles, {} nodes, leaf {:.1f} m) in {:.2f}s",
                 tree.macro_roots.size(), tree.nodes.size(), tree.leaf_size_m, elapsed_s(t_hlod));

        if (stop.stop_requested()) {
            return std::unexpected("Mesh pipeline cancelled");
        }

        const float auto_texel_factor =
            (settings.preset == MeshQualityPreset::Fast)
                ? 0.70f
                : ((settings.preset == MeshQualityPreset::High) ? 0.30f : 0.48f);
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
        auto unwrap_batch_res = unwrap_mesh_batch(unwrap_items, stop, progress);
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
            // Release pre-unwrap node geometry now that unwrapped_ok owns the baked input mesh.
            tree.nodes[ni].mesh = TriangleMesh{};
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
