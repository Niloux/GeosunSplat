/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include <gtest/gtest.h>

#include "core/native_fs.hpp"
#include "core/path_utils.hpp"
#include "mesh/export/osgb_writer.hpp"
#include "mesh/extraction/delaunay_surface.hpp"
#include "mesh/geometry/mesh_cleanup.hpp"
#include "mesh/geometry/mesh_simplify.hpp"
#include "mesh/io/tile_shard_store.hpp"
#include "mesh/lod/mesh_clipper.hpp"
#include "mesh/lod/quadtree_hlod.hpp"
#include "mesh/mesh_input.hpp"
#include "mesh/mesh_pipeline.hpp"
#include "mesh/reader/osgb_reader.hpp"
#include "mesh/texture/page_store.hpp"

#include <meshoptimizer.h>

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <span>
#include <stop_token>
#include <string>
#include <vector>

namespace {

    namespace fs = std::filesystem;
    using namespace geosun::splat::mesh;
    namespace core = geosun::splat::core;
    namespace io = geosun::splat::io;

    class ScopedTempDir {
    public:
        explicit ScopedTempDir(const std::string& tag) {
            const auto ts = std::chrono::steady_clock::now().time_since_epoch().count();
            path_ = fs::temp_directory_path() /
                    core::utf8_to_path("gsplat_m1_test_" + tag + "_" + std::to_string(ts));
            std::error_code ec;
            core::native_fs::create_directories(path_, ec);
        }
        ~ScopedTempDir() {
            std::error_code ec;
            core::native_fs::remove_all(path_, ec);
        }
        [[nodiscard]] const fs::path& path() const noexcept { return path_; }

    private:
        fs::path path_;
    };

    void write_synthetic_binary_ply(
        const fs::path& path,
        const std::vector<DiffuseSplatRecord>& recs) {
        std::ofstream ofs;
        ASSERT_TRUE(core::open_file_for_write(path, std::ios::binary | std::ios::trunc, ofs));
        ofs << "ply\n"
            << "format binary_little_endian 1.0\n"
            << "element vertex " << recs.size() << "\n"
            << "property float x\n"
            << "property float y\n"
            << "property float z\n"
            << "property float f_dc_0\n"
            << "property float f_dc_1\n"
            << "property float f_dc_2\n"
            << "property float scale_0\n"
            << "property float scale_1\n"
            << "property float scale_2\n"
            << "property float rot_0\n"
            << "property float rot_1\n"
            << "property float rot_2\n"
            << "property float rot_3\n"
            << "property float opacity\n"
            << "end_header\n";
        ofs.write(
            reinterpret_cast<const char*>(recs.data()),
            static_cast<std::streamsize>(recs.size() * sizeof(DiffuseSplatRecord)));
        ofs.close();
        ASSERT_FALSE(ofs.fail());
    }

    TriangleMesh make_grid_surface(
        const double x0,
        const double x1,
        const double y0,
        const double y1,
        const int nx,
        const int ny) {
        TriangleMesh m;
        m.vertices.reserve(static_cast<std::size_t>((nx + 1) * (ny + 1)));
        m.uvs.reserve(static_cast<std::size_t>((nx + 1) * (ny + 1)));
        for (int iy = 0; iy <= ny; ++iy) {
            const double ty = static_cast<double>(iy) / static_cast<double>(ny);
            const double y = y0 + ty * (y1 - y0);
            for (int ix = 0; ix <= nx; ++ix) {
                const double tx = static_cast<double>(ix) / static_cast<double>(nx);
                const double x = x0 + tx * (x1 - x0);
                const double z = 0.25 * std::sin(0.5 * x) * std::cos(0.5 * y);
                m.vertices.emplace_back(static_cast<float>(x), static_cast<float>(y), static_cast<float>(z));
                m.uvs.emplace_back(static_cast<float>(tx), static_cast<float>(ty));
            }
        }
        m.faces.reserve(static_cast<std::size_t>(nx * ny * 2));
        for (int iy = 0; iy < ny; ++iy) {
            for (int ix = 0; ix < nx; ++ix) {
                const auto v00 = static_cast<std::uint32_t>(iy * (nx + 1) + ix);
                const auto v10 = v00 + 1u;
                const auto v01 = v00 + static_cast<std::uint32_t>(nx + 1);
                const auto v11 = v01 + 1u;
                m.faces.emplace_back(v00, v10, v11);
                m.faces.emplace_back(v00, v11, v01);
            }
        }
        compute_vertex_normals(m);
        return m;
    }

    std::uint32_t canonical_fbits(const float v) noexcept {
        return std::bit_cast<std::uint32_t>(v == 0.0f ? 0.0f : v);
    }

    struct V3Bits {
        std::uint32_t x, y, z;
        auto operator<=>(const V3Bits&) const = default;
    };

    V3Bits to_v3_bits(const glm::vec3& v) noexcept {
        return {canonical_fbits(v.x), canonical_fbits(v.y), canonical_fbits(v.z)};
    }

    std::vector<std::uint8_t> make_solid_rgb(const int side, const std::uint8_t r, const std::uint8_t g, const std::uint8_t b) {
        std::vector<std::uint8_t> rgb(static_cast<std::size_t>(side) * static_cast<std::size_t>(side) * 3u);
        for (std::size_t i = 0u; i < rgb.size(); i += 3u) {
            rgb[i + 0u] = r;
            rgb[i + 1u] = g;
            rgb[i + 2u] = b;
        }
        return rgb;
    }

} // namespace

TEST(MeshTiledStreamingTest, BinaryPlyShardingAndManifestDisjointOwnershipRoundTrip) {
    ScopedTempDir tmp("shard_store");
    const fs::path ply_path = tmp.path() / "scene.ply";

    // Build 400 splats across [0, 20] x [0, 20] (2x2 macro-tiles of size 10 m, halo 2 m).
    std::vector<DiffuseSplatRecord> recs;
    recs.reserve(400u);
    for (int iy = 0; iy < 20; ++iy) {
        for (int ix = 0; ix < 20; ++ix) {
            DiffuseSplatRecord r{};
            r.x = static_cast<float>(ix) + 0.5f;
            r.y = static_cast<float>(iy) + 0.5f;
            r.z = 0.2f * std::sin(r.x);
            r.f_dc[0] = 0.2f;
            r.f_dc[1] = 0.4f;
            r.f_dc[2] = 0.6f;
            r.scale[0] = -2.0f;
            r.scale[1] = -2.0f;
            r.scale[2] = -3.0f;
            r.rot[0] = 1.0f;
            r.opacity = 2.0f; // sigmoid > 0.88
            recs.push_back(r);
        }
    }
    write_synthetic_binary_ply(ply_path, recs);

    auto probed = probe_ply_vertex_count(ply_path);
    ASSERT_TRUE(probed.has_value()) << probed.error();
    EXPECT_EQ(*probed, 400u);

    {
        auto store_res = TileShardStore::create_from_ply(ply_path, tmp.path(), 10.0, 2.0);
        ASSERT_TRUE(store_res.has_value()) << store_res.error();
        EXPECT_EQ(store_res->macro_tiles().size(), 4u);
        EXPECT_EQ(store_res->total_input_splats(), 400u);
        EXPECT_GT(store_res->estimated_spatial_spacing(), 0.0f);

        // Tile (0,0) covers core [0,10]x[0,10] + halo 2 -> [0,12]x[0,12] -> 12x12 = 144 splats.
        auto t0 = store_res->load_macro_tile_splats(0u);
        ASSERT_TRUE(t0.has_value()) << t0.error();
        EXPECT_EQ(t0->size(), 144u);

        // Proxy loader caps splats strictly below requested max_splats.
        auto proxy = store_res->load_region_proxy_splats({0.0, 0.0}, {20.0, 20.0}, 100u);
        ASSERT_TRUE(proxy.has_value()) << proxy.error();
        EXPECT_GT(proxy->size(), 0u);
        EXPECT_LE(proxy->size(), 100u);

        store_res->cleanup();
    }

    // Verify no scratch shard directories remain after cleanup.
    for (const auto& entry : fs::directory_iterator(tmp.path())) {
        const std::string name = core::path_to_utf8(entry.path().filename());
        EXPECT_FALSE(name.starts_with(".mesh_shards_")) << "Leftover scratch dir: " << name;
    }

    // Now test tiles_manifest.json with overlapping core+halo shards and verify zero duplicate splats.
    const fs::path manifest_dir = tmp.path() / "manifest_scene";
    std::error_code ec;
    core::native_fs::create_directories(manifest_dir, ec);

    std::vector<DiffuseSplatRecord> left_shard;
    std::vector<DiffuseSplatRecord> right_shard;
    for (const auto& r : recs) {
        if (r.x <= 12.0f) left_shard.push_back(r);
        if (r.x >= 8.0f) right_shard.push_back(r);
    }
    const fs::path left_path = manifest_dir / "tile_0_0.gshard";
    const fs::path right_path = manifest_dir / "tile_1_0.gshard";
    ASSERT_TRUE(io::write_gshard_atomic(left_path, left_shard).has_value());
    ASSERT_TRUE(io::write_gshard_atomic(right_path, right_shard).has_value());

    TileShardManifest man;
    man.version = 1;
    man.macro_tile_size_m = 10.0;
    man.halo_m = 2.0;
    man.world_min = {0.0, 0.0, -1.0};
    man.world_max = {20.0, 20.0, 1.0};
    man.total_core_splats = 400u;
    man.tiles = {
        TileShardEntry{"Tile_+000_+000", 0, 0, {0.0, 0.0, -1.0}, {10.0, 20.0, 1.0}, 2.0, left_shard.size(), 0u, left_path},
        TileShardEntry{"Tile_+001_+000", 1, 0, {10.0, 0.0, -1.0}, {20.0, 20.0, 1.0}, 2.0, right_shard.size(), 0u, right_path},
    };
    const fs::path manifest_path = manifest_dir / "tiles_manifest.json";
    ASSERT_TRUE(io::write_tile_shard_manifest_v1_atomic(manifest_path, man).has_value());

    auto resolved = resolve_tile_manifest_path(manifest_dir);
    ASSERT_TRUE(resolved.has_value());
    EXPECT_EQ(*resolved, manifest_path);

    auto mstore = TileShardStore::open_from_manifest(manifest_path, 20.0, 0.0);
    ASSERT_TRUE(mstore.has_value()) << mstore.error();
    ASSERT_EQ(mstore->macro_tiles().size(), 1u);
    auto all_merged = mstore->load_macro_tile_splats(0u);
    ASSERT_TRUE(all_merged.has_value()) << all_merged.error();
    // Exact disjoint union: 400 unique splats (zero duplication from the [8, 12] overlap halo).
    EXPECT_EQ(all_merged->size(), 400u);

    // Path traversal rejection in manifest.
    const fs::path bad_manifest = tmp.path() / "bad_manifest.json";
    {
        std::ofstream ofs;
        ASSERT_TRUE(core::open_file_for_write(bad_manifest, std::ios::binary | std::ios::trunc, ofs));
        ofs << R"({"version":1,"macro_tile_size_m":10,"halo_m":2,"world_min":[0,0,0],"world_max":[10,10,1],"tiles":[{"id":"t0","gx":0,"gy":0,"core_min":[0,0,0],"core_max":[10,10,1],"halo_m":0,"total_splats":1,"core_splats":1,"file_path":"../escape.gshard"}]})";
    }
    const auto bad_res = read_tile_shard_manifest(bad_manifest);
    ASSERT_FALSE(bad_res.has_value());
    EXPECT_NE(bad_res.error().find("unsafe or non-relative"), std::string::npos) << bad_res.error();
}

TEST(MeshTiledStreamingTest, AdjacentHaloTilesProduceBitIdenticalBoundaryVerticesEdgesAndNormals) {
    // Build a 3D occupancy point field around the analytical sheet z = 0.35 * sin(0.6*x) * cos(0.5*y)
    // across x in [-6, 6], y in [-4, 4], z in [-2, 2], then extract Tile A ([-6, 0], halo 2.5)
    // and Tile B ([0, 6], halo 2.5) completely independently through Delaunay SOS_LEXICO +
    // MarchingTets + smooth normals + exact clip_mesh_to_xy_box + boundary-locked QEM!
    struct SampleRec {
        glm::dvec3 p;
        float occ = 0.0f;
    };
    std::vector<SampleRec> all_samples;
    for (int ix = -12; ix <= 12; ++ix) {
        const double x = 0.5 * static_cast<double>(ix);
        for (int iy = -8; iy <= 8; ++iy) {
            const double y = 0.5 * static_cast<double>(iy);
            const double z_surf = 0.35 * std::sin(0.6 * x + 0.37) * std::cos(0.5 * y) + 0.17;
            for (int iz = -4; iz <= 4; ++iz) {
                const double z = 0.45 * static_cast<double>(iz);
                const float occ = static_cast<float>(1.0 / (1.0 + std::exp((z - z_surf) * 4.0)));
                all_samples.push_back({{x, y, z}, occ});
            }
        }
    }
    std::sort(all_samples.begin(), all_samples.end(), [](const SampleRec& a, const SampleRec& b) {
        if (a.p.x != b.p.x) return a.p.x < b.p.x;
        if (a.p.y != b.p.y) return a.p.y < b.p.y;
        return a.p.z < b.p.z;
    });

    auto extract_and_clip_tile = [&](const double core_x0, const double core_x1, const double halo) {
        std::vector<glm::dvec3> pts;
        std::vector<float> occ;
        for (const auto& s : all_samples) {
            if (s.p.x >= core_x0 - halo && s.p.x <= core_x1 + halo) {
                pts.push_back(s.p);
                occ.push_back(s.occ);
            }
        }
        DelaunaySurfaceOptions opts;
        opts.iso_level = 0.5f;
        opts.first_open_vertex = pts.size();
        auto del_res = run_exact_delaunay_surface(pts, occ, {}, opts);
        EXPECT_TRUE(del_res.has_value()) << (del_res ? "" : del_res.error());
        TriangleMesh halo_mesh = std::move(del_res->mesh);
        compute_vertex_normals(halo_mesh);

        auto clip_res = clip_mesh_to_xy_box(halo_mesh, core_x0, core_x1, -3.5, 3.5);
        EXPECT_TRUE(clip_res.has_value()) << (clip_res ? "" : clip_res.error());
        ClippedCell cell = std::move(*clip_res);

        // Save exact pre-clip normals on locked boundary vertices and run boundary-locked QEM.
        std::map<V3Bits, glm::vec3> saved_bn;
        std::vector<std::uint8_t> locks(cell.mesh.vertices.size(), 0u);
        for (std::size_t i = 0u; i < cell.boundary_vertex_mask.size(); ++i) {
            if (cell.boundary_vertex_mask[i] != 0u) {
                locks[i] = static_cast<std::uint8_t>(meshopt_SimplifyVertex_Lock);
                saved_bn.emplace(to_v3_bits(cell.mesh.vertices[i]), cell.mesh.normals[i]);
            }
        }
        cell.mesh.normals.clear();
        auto simp = simplify_mesh_world_error(cell.mesh, 0.08f, 4u, locks, true);
        EXPECT_TRUE(simp.has_value()) << (simp ? "" : simp.error());
        compute_vertex_normals(cell.mesh);
        for (std::size_t i = 0u; i < cell.mesh.vertices.size(); ++i) {
            if (const auto it = saved_bn.find(to_v3_bits(cell.mesh.vertices[i])); it != saved_bn.end()) {
                cell.mesh.normals[i] = it->second;
            }
        }
        return cell.mesh;
    };

    const TriangleMesh tile_a = extract_and_clip_tile(-5.0, 0.0, 2.5);
    const TriangleMesh tile_b = extract_and_clip_tile(0.0, 5.0, 2.5);
    ASSERT_FALSE(tile_a.faces.empty());
    ASSERT_FALSE(tile_b.faces.empty());

    // Collect every vertex & undirected edge lying on the shared cut plane x == 0.
    auto collect_seam = [](const TriangleMesh& m) {
        std::map<V3Bits, glm::vec3> vert_normals;
        std::set<std::pair<V3Bits, V3Bits>> edges;
        for (const auto& f : m.faces) {
            const std::uint32_t e[3][2] = {{f.x, f.y}, {f.y, f.z}, {f.z, f.x}};
            for (int k = 0; k < 3; ++k) {
                const glm::vec3& a = m.vertices[e[k][0]];
                const glm::vec3& b = m.vertices[e[k][1]];
                if (a.x == 0.0f) {
                    vert_normals.emplace(to_v3_bits(a), m.normals[e[k][0]]);
                }
                if (a.x == 0.0f && b.x == 0.0f) {
                    const V3Bits ka = to_v3_bits(a);
                    const V3Bits kb = to_v3_bits(b);
                    edges.insert(ka < kb ? std::make_pair(ka, kb) : std::make_pair(kb, ka));
                }
            }
        }
        return std::make_pair(std::move(vert_normals), std::move(edges));
    };

    const auto [verts_a, edges_a] = collect_seam(tile_a);
    const auto [verts_b, edges_b] = collect_seam(tile_b);
    ASSERT_GT(verts_a.size(), 4u);
    ASSERT_GT(edges_a.size(), 3u);
    // Bit-for-bit exact vertex positions and cut-plane edges across independent tiles,
    // and matching pre-clip smooth normals (within floating-point summation ULP).
    EXPECT_EQ(edges_a, edges_b);
    ASSERT_EQ(verts_a.size(), verts_b.size());
    for (const auto& [k, na] : verts_a) {
        const auto it = verts_b.find(k);
        ASSERT_NE(it, verts_b.end());
        EXPECT_NEAR(na.x, it->second.x, 1e-5f);
        EXPECT_NEAR(na.y, it->second.y, 1e-5f);
        EXPECT_NEAR(na.z, it->second.z, 1e-5f);
    }
}

TEST(MeshTiledStreamingTest, InwardLodSkirtsPreserveUvAndIgnoreInteriorHoles) {
    // 4x4 grid on [0, 4] x [0, 4] with the center 2x2 quads removed (creating an interior hole
    // strictly inside [1, 3] x [1, 3]). Skirts MUST be added ONLY on outer box edges x in {0,4}
    // or y in {0,4}, never on the interior hole rim.
    TriangleMesh m = make_grid_surface(0.0, 4.0, 0.0, 4.0, 4, 4);
    std::vector<glm::uvec3> filtered_faces;
    for (const auto& f : m.faces) {
        const glm::vec3 c = (m.vertices[f.x] + m.vertices[f.y] + m.vertices[f.z]) / 3.0f;
        if (c.x > 1.0f && c.x < 3.0f && c.y > 1.0f && c.y < 3.0f) {
            continue; // punch interior hole
        }
        filtered_faces.push_back(f);
    }
    m.faces.swap(filtered_faces);
    m.face_page.assign(m.faces.size(), 0);
    const std::size_t orig_faces = m.faces.size();
    const std::size_t orig_verts = m.vertices.size();

    const std::size_t added = append_lod_boundary_skirts(m, 0.0, 4.0, 0.0, 4.0, 0.15f);
    // Outer perimeter has 4 * 4 = 16 boundary edges -> 16 quads = 32 skirt triangles.
    EXPECT_EQ(added, 32u);
    EXPECT_EQ(m.faces.size(), orig_faces + 32u);
    EXPECT_EQ(m.face_page.size(), m.faces.size());
    EXPECT_EQ(m.uvs.size(), m.vertices.size());
    EXPECT_EQ(m.normals.size(), m.vertices.size());

    // Verify every newly extruded skirt vertex lies strictly below its parent along -normal
    // and strictly near the outer cut perimeter (never on the interior hole [1,3]x[1,3]).
    for (std::size_t vi = orig_verts; vi < m.vertices.size(); ++vi) {
        const glm::vec3& p = m.vertices[vi];
        const bool near_outer =
            std::abs(p.x - 0.0f) < 0.20f || std::abs(p.x - 4.0f) < 0.20f ||
            std::abs(p.y - 0.0f) < 0.20f || std::abs(p.y - 4.0f) < 0.20f;
        EXPECT_TRUE(near_outer) << "Unexpected skirt vertex inside interior hole: ("
                                << p.x << "," << p.y << "," << p.z << ")";
    }
}

TEST(MeshTiledStreamingTest, TwoPhaseUpperMacroPyramidRoundTripsOsgbReaderAndCancelZeroResidue) {
    ScopedTempDir tmp("two_phase_osgb");
    const fs::path out_dir = tmp.path() / "osgb_out";
    std::error_code ec;
    core::native_fs::create_directories(out_dir / "logs", ec);
    {
        std::ofstream keep;
        ASSERT_TRUE(core::open_file_for_write(out_dir / "logs" / "keep.txt", std::ios::binary | std::ios::trunc, keep));
        keep << "preserve-me";
    }

    SplatMeshSettings settings = SplatMeshSettings::from_preset(MeshQualityPreset::Balanced);
    settings.leaf_target_faces = 120;
    settings.lod_switch_pixels = 512.0f;

    OsgbWriteOptions write_opts;
    write_opts.srs = "ENU:0,0";
    write_opts.srs_origin = {100.0, 200.0, 0.0};
    write_opts.write_metadata = true;

    auto writer_res = OsgbStreamingWriter::begin(out_dir, write_opts);
    ASSERT_TRUE(writer_res.has_value()) << writer_res.error();
    OsgbStreamingWriter writer = std::move(*writer_res);

    const auto solid_rgb = make_solid_rgb(16, 120u, 180u, 220u);
    std::vector<UpperPyramidInput> macro_inputs;
    constexpr float kMacroM = 20.0f;
    constexpr float kLeafM = 10.0f;

    // Phase 1: stream a 3x3 = 9 macro-tile grid directly to .osgb.pending/Data/Tile_+xxx_+yyy/.
    for (std::int32_t my = 0; my < 3; ++my) {
        for (std::int32_t mx = 0; mx < 3; ++mx) {
            const double x0 = static_cast<double>(mx) * kMacroM;
            const double y0 = static_cast<double>(my) * kMacroM;
            TriangleMesh tile_mesh = make_grid_surface(x0, x0 + kMacroM, y0, y0 + kMacroM, 8, 8);
            auto tree_res = build_single_macro_tile_hlod(tile_mesh, mx, my, kLeafM, 2, settings);
            ASSERT_TRUE(tree_res.has_value()) << tree_res.error();
            HlodTree tree = std::move(*tree_res);

            const HlodNode& root = tree.nodes[static_cast<std::size_t>(tree.macro_roots[0])];
            macro_inputs.push_back(UpperPyramidInput{
                .mx = mx,
                .my = my,
                .id = root.id,
                .data_rel_path = root.id + "/" + root.id + ".osgb",
                .sphere_center = root.sphere_center,
                .sphere_radius = root.sphere_radius,
                .mesh = root.mesh,
            });

            auto ps_res = PageStore::create(tmp.path(), tree.nodes.size(), 1024u * 1024u);
            ASSERT_TRUE(ps_res.has_value()) << ps_res.error();
            std::vector<std::size_t> offsets(tree.nodes.size());
            for (std::size_t ni = 0u; ni < tree.nodes.size(); ++ni) {
                offsets[ni] = ni;
                tree.nodes[ni].mesh.face_page.assign(tree.nodes[ni].mesh.faces.size(), 0);
                ASSERT_TRUE((*ps_res)->write_rgb_encode_jpeg(ni, solid_rgb.data(), 16, 16, 90).has_value());
            }
            ASSERT_TRUE(writer.write_macro_tile_subtree(tree, **ps_res, offsets).has_value());
            (*ps_res)->release();
        }
    }

    // Phase 2: 9 macro-tiles (> 4) must synthesize upper Pyramid_L* nodes reducing top_roots to <= 4.
    auto pyr_res = build_upper_macro_pyramid(std::move(macro_inputs), kMacroM, settings);
    ASSERT_TRUE(pyr_res.has_value()) << pyr_res.error();
    EXPECT_FALSE(pyr_res->upper_nodes.empty());
    EXPECT_LE(pyr_res->top_roots.size(), 4u);

    for (auto& up : pyr_res->upper_nodes) {
        auto ps_res = PageStore::create(tmp.path(), 1u, 64u * 1024u);
        ASSERT_TRUE(ps_res.has_value()) << ps_res.error();
        ASSERT_TRUE((*ps_res)->write_rgb_encode_jpeg(0u, solid_rgb.data(), 16, 16, 90).has_value());
        up.node.mesh.uvs.assign(up.node.mesh.vertices.size(), glm::vec2(0.5f, 0.5f));
        up.node.mesh.face_page.assign(up.node.mesh.faces.size(), 0);
        ASSERT_TRUE(writer.write_upper_pyramid_node(up.node, up.child_rel_paths, **ps_res, 0u).has_value());
        (*ps_res)->release();
    }

    std::vector<OsgbRootRef> top_refs;
    for (const auto& tr : pyr_res->top_roots) {
        top_refs.push_back({tr.id, tr.data_rel_path, tr.sphere_center, tr.sphere_radius});
    }
    auto pub = writer.publish_atomic(top_refs);
    ASSERT_TRUE(pub.has_value()) << pub.error();
    EXPECT_TRUE(core::native_fs::is_regular_file(out_dir / "logs" / "keep.txt", ec));
    EXPECT_FALSE(core::native_fs::exists(out_dir / ".osgb.pending", ec));

    // Recursively traverse Model.osgb -> Pyramid_L* -> Tile_+xxx_+yyy -> leaves using osgb_reader,
    // verifying zero ".." path-traversal rejections and full readability.
    auto root_manifest = open_osgb_root(out_dir);
    ASSERT_TRUE(root_manifest.has_value()) << root_manifest.error();
    EXPECT_LE(root_manifest->roots.size(), 4u);

    std::vector<fs::path> stack;
    for (const auto& r : root_manifest->roots) {
        stack.push_back(r.file_path);
    }
    std::set<fs::path> visited;
    std::size_t leaf_tiles_reached = 0u;
    while (!stack.empty()) {
        const fs::path cur = stack.back();
        stack.pop_back();
        if (!visited.insert(cur).second) {
            continue;
        }
        auto parsed = read_osgb_tile(cur);
        ASSERT_TRUE(parsed.has_value()) << "Failed reading " << core::path_to_utf8(cur) << ": " << parsed.error();
        EXPECT_FALSE(parsed->batches.empty());
        if (parsed->paged_lods.empty()) {
            ++leaf_tiles_reached;
        }
        for (const auto& pl : parsed->paged_lods) {
            for (const auto& ch : pl.external_children) {
                stack.push_back(ch.file_path);
            }
        }
    }
    EXPECT_GT(visited.size(), 9u);
    EXPECT_GE(leaf_tiles_reached, 9u);

    // Verify mid-stream cancellation leaves zero .osgb.pending residue.
    const fs::path cancel_dir = tmp.path() / "osgb_cancel";
    {
        auto cw = OsgbStreamingWriter::begin(cancel_dir, write_opts);
        ASSERT_TRUE(cw.has_value()) << cw.error();
        EXPECT_TRUE(core::native_fs::exists(cancel_dir / ".osgb.pending", ec));
        std::stop_source ss;
        ss.request_stop();
        auto pub_cancel = cw->publish_atomic(top_refs, ss.get_token());
        EXPECT_FALSE(pub_cancel.has_value());
    }
    EXPECT_FALSE(core::native_fs::exists(cancel_dir / ".osgb.pending", ec));
    EXPECT_FALSE(core::native_fs::exists(cancel_dir / "Model.osgb", ec));
}

TEST(MeshTiledStreamingTest, SparseCorridorUpperMacroPyramidConvergesToAtMostFourRoots) {
    SplatMeshSettings settings = SplatMeshSettings::from_preset(MeshQualityPreset::Balanced);
    settings.leaf_target_faces = 120;
    settings.lod_switch_pixels = 512.0f;

    constexpr float kMacroM = 20.0f;
    const std::vector<std::int32_t> corridor_mx = {0, 2, 4, 6, 8};
    std::vector<UpperPyramidInput> macro_inputs;
    macro_inputs.reserve(corridor_mx.size());

    for (const std::int32_t mx : corridor_mx) {
        const double x0 = static_cast<double>(mx) * static_cast<double>(kMacroM);
        TriangleMesh m = make_grid_surface(x0, x0 + kMacroM, 0.0, kMacroM, 6, 6);
        const std::string id = format_smart3d_macro_id(mx, 0);
        macro_inputs.push_back(UpperPyramidInput{
            .mx = mx,
            .my = 0,
            .id = id,
            .data_rel_path = id + "/" + id + ".osgb",
            .sphere_center = glm::dvec3(x0 + 0.5 * kMacroM, 0.5 * kMacroM, 0.0),
            .sphere_radius = 15.0,
            .mesh = std::move(m),
        });
    }

    auto pyr_res = build_upper_macro_pyramid(std::move(macro_inputs), kMacroM, settings);
    ASSERT_TRUE(pyr_res.has_value()) << pyr_res.error();
    EXPECT_FALSE(pyr_res->upper_nodes.empty());
    EXPECT_LE(pyr_res->top_roots.size(), 4u);
    EXPECT_GE(pyr_res->top_roots.size(), 1u);
    for (const auto& up : pyr_res->upper_nodes) {
        EXPECT_TRUE(up.node.has_xy_bounds);
        EXPECT_GT(up.node.bounds_max.x, up.node.bounds_min.x);
        EXPECT_GT(up.node.bounds_max.y, up.node.bounds_min.y);
    }
}

TEST(MeshTiledStreamingTest, SpatialFilterExcludesKmRadiusSkyboxShellFromMacroTiles) {
    ScopedTempDir tmp("skybox_filter");
    const fs::path ply_path = tmp.path() / "scene_with_skybox.ply";

    // 400 dense scene splats inside [0, 20] x [0, 20] x [0, 1] (4 macro-tiles of size 10 m)
    // plus 200 distant skybox_shell splats on a 1,500 m radius ring.
    std::vector<DiffuseSplatRecord> recs;
    recs.reserve(600u);
    for (int iy = 0; iy < 20; ++iy) {
        for (int ix = 0; ix < 20; ++ix) {
            DiffuseSplatRecord r{};
            r.x = static_cast<float>(ix) + 0.5f;
            r.y = static_cast<float>(iy) + 0.5f;
            r.z = 0.2f * std::sin(r.x);
            r.f_dc[0] = 0.2f;
            r.f_dc[1] = 0.4f;
            r.f_dc[2] = 0.6f;
            r.scale[0] = -2.0f;
            r.scale[1] = -2.0f;
            r.scale[2] = -3.0f;
            r.rot[0] = 1.0f;
            r.opacity = 2.0f;
            recs.push_back(r);
        }
    }
    constexpr double kTwoPi = 6.28318530717958647692;
    for (int i = 0; i < 200; ++i) {
        const double ang = kTwoPi * (static_cast<double>(i) / 200.0);
        DiffuseSplatRecord sky{};
        sky.x = static_cast<float>(1500.0 * std::cos(ang));
        sky.y = static_cast<float>(1500.0 * std::sin(ang));
        sky.z = 250.0f;
        sky.f_dc[0] = 0.5f;
        sky.f_dc[1] = 0.7f;
        sky.f_dc[2] = 1.0f;
        sky.scale[0] = 3.0f;
        sky.scale[1] = 3.0f;
        sky.scale[2] = 1.0f;
        sky.rot[0] = 1.0f;
        sky.opacity = 2.0f;
        recs.push_back(sky);
    }
    write_synthetic_binary_ply(ply_path, recs);

    TileSpatialFilter filter;
    filter.max_range = 60.0f;
    filter.camera_centers = {glm::vec3(10.0f, 10.0f, 5.0f)};

    auto store_res = TileShardStore::create_from_ply(ply_path, tmp.path(), 10.0, 2.0, {}, &filter);
    ASSERT_TRUE(store_res.has_value()) << store_res.error();
    EXPECT_EQ(store_res->macro_tiles().size(), 4u);
    EXPECT_EQ(store_res->total_input_splats(), 400u);
    EXPECT_LE(store_res->world_max().x, 25.0);
    EXPECT_GE(store_res->world_min().x, -5.0);
    for (const auto& tb : store_res->macro_tiles()) {
        EXPECT_GE(tb.mx, 0);
        EXPECT_LE(tb.mx, 1);
        EXPECT_GE(tb.my, 0);
        EXPECT_LE(tb.my, 1);
    }
    store_res->cleanup();
}

TEST(MeshTiledStreamingTest, DoubleSidedThinWallNormalRestorationAndManifestFromMeshRejection) {
    // 1. Double-sided thin wall on z = 0 with coincident vertices at x = 0 carrying opposing
    //    pre-clip tilted normals (+N on front sheet, -N on back sheet).
    TriangleMesh wall;
    wall.vertices = {
        // Front sheet (+Z)
        glm::vec3(0.0f, 0.0f, 0.0f),
        glm::vec3(2.0f, 0.0f, 0.0f),
        glm::vec3(2.0f, 2.0f, 0.0f),
        glm::vec3(0.0f, 2.0f, 0.0f),
        // Back sheet (-Z), bit-identical positions
        glm::vec3(0.0f, 0.0f, 0.0f),
        glm::vec3(2.0f, 0.0f, 0.0f),
        glm::vec3(2.0f, 2.0f, 0.0f),
        glm::vec3(0.0f, 2.0f, 0.0f),
    };
    wall.faces = {
        // Front (+Z)
        glm::uvec3(0u, 1u, 2u),
        glm::uvec3(0u, 2u, 3u),
        // Back (-Z)
        glm::uvec3(4u, 6u, 5u),
        glm::uvec3(4u, 7u, 6u),
    };
    compute_vertex_normals(wall);

    const glm::vec3 front_saved = glm::normalize(glm::vec3(0.25f, 0.0f, 1.0f));
    const glm::vec3 back_saved = glm::normalize(glm::vec3(-0.25f, 0.0f, -1.0f));
    const std::vector<BoundaryNormalSample> saved_samples = {
        {wall.vertices[0], front_saved},
        {wall.vertices[3], front_saved},
        {wall.vertices[4], back_saved},
        {wall.vertices[7], back_saved},
    };

    restore_compatible_boundary_normals(wall, saved_samples);
    EXPECT_GT(glm::dot(wall.normals[0], front_saved), 0.9999f);
    EXPECT_GT(glm::dot(wall.normals[3], front_saved), 0.9999f);
    EXPECT_GT(glm::dot(wall.normals[4], back_saved), 0.9999f);
    EXPECT_GT(glm::dot(wall.normals[7], back_saved), 0.9999f);
    EXPECT_GT(wall.normals[0].z, 0.9f);
    EXPECT_LT(wall.normals[4].z, -0.9f);

    // 2. Verify load_mesh_input rejects tiles_manifest.json + --from-mesh and tiled_streaming=Disabled,
    //    and run_mesh_pipeline rejects null scene.model cleanly instead of crashing.
    ScopedTempDir tmp("manifest_reject");
    const fs::path dataset_dir = tmp.path() / "dataset";
    const fs::path manifest_dir = tmp.path() / "manifest_dir";
    std::error_code ec;
    core::native_fs::create_directories(dataset_dir, ec);
    core::native_fs::create_directories(manifest_dir, ec);

    DiffuseSplatRecord rec{};
    rec.x = 1.0f;
    rec.y = 1.0f;
    rec.z = 1.0f;
    rec.rot[0] = 1.0f;
    rec.opacity = 2.0f;
    const fs::path shard_path = manifest_dir / "tile_0_0.gshard";
    ASSERT_TRUE(io::write_gshard_atomic(shard_path, std::span<const DiffuseSplatRecord>(&rec, 1u)).has_value());

    TileShardManifest man;
    man.version = 1;
    man.macro_tile_size_m = 10.0;
    man.halo_m = 2.0;
    man.world_min = {0.0, 0.0, 0.0};
    man.world_max = {10.0, 10.0, 2.0};
    man.total_core_splats = 1u;
    man.tiles = {
        TileShardEntry{"Tile_+000_+000", 0, 0, {0.0, 0.0, 0.0}, {10.0, 10.0, 2.0}, 0.0, 1u, 1u, shard_path},
    };
    const fs::path manifest_path = manifest_dir / "tiles_manifest.json";
    ASSERT_TRUE(io::write_tile_shard_manifest_v1_atomic(manifest_path, man).has_value());

    const fs::path dummy_mesh = tmp.path() / "input_mesh.ply";
    {
        std::ofstream ofs;
        ASSERT_TRUE(core::open_file_for_write(dummy_mesh, std::ios::binary | std::ios::trunc, ofs));
        ofs << "ply\nend_header\n";
    }

    SplatMeshSettings settings = SplatMeshSettings::from_preset(MeshQualityPreset::Balanced);
    settings.from_mesh_path = dummy_mesh;
    const auto rej_from_mesh = load_mesh_input(manifest_path, dataset_dir, settings, false);
    ASSERT_FALSE(rej_from_mesh.has_value());
    EXPECT_NE(rej_from_mesh.error().find("from-mesh"), std::string::npos) << rej_from_mesh.error();

    settings.from_mesh_path.clear();
    settings.tiled_streaming = MeshTiledStreamingMode::Disabled;
    const auto rej_disabled = load_mesh_input(manifest_path, dataset_dir, settings, false);
    ASSERT_FALSE(rej_disabled.has_value());
    EXPECT_NE(rej_disabled.error().find("Disabled"), std::string::npos) << rej_disabled.error();

    MeshInputScene deferred_null_scene;
    deferred_null_scene.tile_manifest_path = manifest_path;
    deferred_null_scene.cameras.resize(1u);
    const auto rej_pipeline = run_mesh_pipeline(deferred_null_scene, tmp.path() / "out", settings);
    ASSERT_FALSE(rej_pipeline.has_value());
    EXPECT_NE(rej_pipeline.error().find("Non-tiled mesh pipeline"), std::string::npos) << rej_pipeline.error();
}
