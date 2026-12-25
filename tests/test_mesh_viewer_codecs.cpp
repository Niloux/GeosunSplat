/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/native_fs.hpp"
#include "core/path_utils.hpp"
#include "mesh/export/ply_writer.hpp"
#include "mesh/reader/ply_mesh_reader.hpp"

#include <glm/glm.hpp>
#include <gtest/gtest.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

namespace {

    namespace fs = std::filesystem;
    namespace nfs = geosun::splat::core::native_fs;
    namespace mesh = geosun::splat::mesh;

    struct ScopedTempDir {
        fs::path path;

        explicit ScopedTempDir(const std::string& tag) {
            const auto ticks = std::chrono::steady_clock::now().time_since_epoch().count();
            path = nfs::temp_directory_path() /
                   geosun::splat::core::utf8_to_path("geosunsplat_ply_reader_" + tag + "_" + std::to_string(ticks));
            std::error_code ec;
            nfs::remove_all(path, ec);
            nfs::create_directories(path, ec);
        }

        ~ScopedTempDir() {
            std::error_code ec;
            nfs::remove_all(path, ec);
        }
    };

    void write_bytes_file(const fs::path& path, const std::string& content) {
        std::error_code ec;
        if (const auto parent = path.parent_path(); !parent.empty()) {
            nfs::create_directories(parent, ec);
        }
        std::ofstream out;
        ASSERT_TRUE(geosun::splat::core::open_file_for_write(path, std::ios::binary | std::ios::trunc, out));
        out.write(content.data(), static_cast<std::streamsize>(content.size()));
        out.flush();
        ASSERT_TRUE(out.good());
    }

    template <typename T>
    void append_le(std::string& dst, const T value) {
        const auto* p = reinterpret_cast<const char*>(&value);
        dst.append(p, sizeof(T));
    }

    TEST(PlyMeshReaderTest, ProbeDistinguishesMeshSplatAndPointCloud) {
        ScopedTempDir temp("probe");

        // 1. Binary triangle-mesh PLY produced by write_binary_ply_atomic -> true.
        const fs::path bin_mesh_path = temp.path / "binary_mesh.ply";
        mesh::TriangleMesh tri_mesh;
        tri_mesh.vertices = {{0.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}};
        tri_mesh.faces = {{0u, 1u, 2u}};
        ASSERT_TRUE(mesh::write_binary_ply_atomic(bin_mesh_path, tri_mesh).has_value());
        const auto bin_probe = mesh::probe_ply_is_triangle_mesh(bin_mesh_path);
        ASSERT_TRUE(bin_probe.has_value()) << bin_probe.error();
        EXPECT_TRUE(*bin_probe);

        // 2. ASCII triangle-mesh PLY with element face 2 and vertex_index -> true.
        const fs::path ascii_mesh_path = temp.path / "ascii_mesh.ply";
        write_bytes_file(
            ascii_mesh_path,
            "ply\n"
            "format ascii 1.0\n"
            "element vertex 4\n"
            "property float x\n"
            "property float y\n"
            "property float z\n"
            "element face 2\n"
            "property list uchar int vertex_index\n"
            "element edge 1\n"
            "property int vertex1\n"
            "end_header\n"
            "0 0 0\n1 0 0\n1 1 0\n0 1 0\n"
            "3 0 1 2\n3 0 2 3\n"
            "0\n");
        const auto ascii_probe = mesh::probe_ply_is_triangle_mesh(ascii_mesh_path);
        ASSERT_TRUE(ascii_probe.has_value()) << ascii_probe.error();
        EXPECT_TRUE(*ascii_probe);

        // 3. 3DGS-like PLY (f_dc_0, no element face, followed by binary payload) -> false.
        const fs::path splat_path = temp.path / "splat.ply";
        std::string splat_data =
            "ply\n"
            "format binary_little_endian 1.0\n"
            "element vertex 4\n"
            "property float x\n"
            "property float y\n"
            "property float z\n"
            "property float f_dc_0\n"
            "end_header\n";
        splat_data.append(4u * 4u * sizeof(float), '\x11');
        write_bytes_file(splat_path, splat_data);
        const auto splat_probe = mesh::probe_ply_is_triangle_mesh(splat_path);
        ASSERT_TRUE(splat_probe.has_value()) << splat_probe.error();
        EXPECT_FALSE(*splat_probe);

        // 4. Point-cloud PLY with element face 0 -> false.
        const fs::path pc_path = temp.path / "pointcloud.ply";
        write_bytes_file(
            pc_path,
            "ply\n"
            "format ascii 1.0\n"
            "element vertex 4\n"
            "property float x\n"
            "property float y\n"
            "property float z\n"
            "element face 0\n"
            "property list uchar int vertex_indices\n"
            "end_header\n"
            "0 0 0\n1 0 0\n0 1 0\n0 0 1\n");
        const auto pc_probe = mesh::probe_ply_is_triangle_mesh(pc_path);
        ASSERT_TRUE(pc_probe.has_value()) << pc_probe.error();
        EXPECT_FALSE(*pc_probe);

        // 5. Missing file -> unexpected.
        const auto missing_probe = mesh::probe_ply_is_triangle_mesh(temp.path / "does_not_exist.ply");
        EXPECT_FALSE(missing_probe.has_value());

        // 6. Non-PLY header -> unexpected.
        const fs::path bad_header_path = temp.path / "not_a_ply.ply";
        write_bytes_file(bad_header_path, "notply\nformat ascii 1.0\nend_header\n");
        const auto bad_probe = mesh::probe_ply_is_triangle_mesh(bad_header_path);
        EXPECT_FALSE(bad_probe.has_value());

        // 7. Header without end_header within 65536 bytes -> unexpected.
        const fs::path long_header_path = temp.path / "long_header.ply";
        std::string long_hdr = "ply\nformat ascii 1.0\n";
        while (long_hdr.size() < 70000u) {
            long_hdr += "comment padding comment padding comment padding comment padding\n";
        }
        long_hdr += "end_header\n";
        write_bytes_file(long_header_path, long_hdr);
        const auto long_probe = mesh::probe_ply_is_triangle_mesh(long_header_path);
        EXPECT_FALSE(long_probe.has_value());
    }

    TEST(PlyMeshReaderTest, LoadsBinaryAsciiFloatColorsUvsQuadsAndUnicodePath) {
        ScopedTempDir temp("load");

        // 1. Binary PLY under a Chinese subdirectory.
        const fs::path bin_path = temp.path / geosun::splat::core::utf8_to_path("测试网格") / "mesh.ply";
        mesh::TriangleMesh src;
        src.vertices = {
            {-1.25f, 0.5f, 2.0f},
            {3.5f, -0.75f, 2.0f},
            {0.0f, 4.25f, -1.5f},
        };
        src.normals = {
            {0.0f, 0.0f, 1.0f},
            {0.0f, 1.0f, 0.0f},
            {1.0f, 0.0f, 0.0f},
        };
        src.colors = {
            {10u, 20u, 30u},
            {200u, 100u, 50u},
            {255u, 0u, 128u},
        };
        src.faces = {{0u, 1u, 2u}};
        ASSERT_TRUE(mesh::write_binary_ply_atomic(bin_path, src).has_value());

        const auto bin_loaded = mesh::load_ply_mesh(bin_path);
        ASSERT_TRUE(bin_loaded.has_value()) << bin_loaded.error();
        EXPECT_TRUE(bin_loaded->has_vertex_colors);
        EXPECT_FALSE(bin_loaded->has_uvs);
        EXPECT_FALSE(bin_loaded->normals_synthesized);
        ASSERT_EQ(bin_loaded->mesh.vertices.size(), 3u);
        ASSERT_EQ(bin_loaded->mesh.normals.size(), 3u);
        ASSERT_EQ(bin_loaded->mesh.colors.size(), 3u);
        ASSERT_EQ(bin_loaded->mesh.faces.size(), 1u);
        for (std::size_t i = 0; i < 3u; ++i) {
            EXPECT_FLOAT_EQ(bin_loaded->mesh.vertices[i].x, src.vertices[i].x);
            EXPECT_FLOAT_EQ(bin_loaded->mesh.vertices[i].y, src.vertices[i].y);
            EXPECT_FLOAT_EQ(bin_loaded->mesh.vertices[i].z, src.vertices[i].z);
            EXPECT_FLOAT_EQ(bin_loaded->mesh.normals[i].x, src.normals[i].x);
            EXPECT_FLOAT_EQ(bin_loaded->mesh.normals[i].y, src.normals[i].y);
            EXPECT_FLOAT_EQ(bin_loaded->mesh.normals[i].z, src.normals[i].z);
            EXPECT_EQ(bin_loaded->mesh.colors[i], src.colors[i]);
        }
        EXPECT_EQ(bin_loaded->mesh.faces[0], glm::uvec3(0u, 1u, 2u));
        EXPECT_DOUBLE_EQ(bin_loaded->bounds_min.x, -1.25);
        EXPECT_DOUBLE_EQ(bin_loaded->bounds_min.y, -0.75);
        EXPECT_DOUBLE_EQ(bin_loaded->bounds_min.z, -1.5);
        EXPECT_DOUBLE_EQ(bin_loaded->bounds_max.x, 3.5);
        EXPECT_DOUBLE_EQ(bin_loaded->bounds_max.y, 4.25);
        EXPECT_DOUBLE_EQ(bin_loaded->bounds_max.z, 2.0);

        // 2. ASCII PLY with normalized float [0, 1] RGB, u/v UVs, no normals, and a 4-vertex quad face.
        const fs::path ascii_path = temp.path / "quad_float_uv.ply";
        write_bytes_file(
            ascii_path,
            "ply\n"
            "format ascii 1.0\n"
            "element vertex 4\n"
            "property float x\n"
            "property float y\n"
            "property float z\n"
            "property float red\n"
            "property float green\n"
            "property float blue\n"
            "property float u\n"
            "property float v\n"
            "element face 1\n"
            "property list uchar int vertex_indices\n"
            "end_header\n"
            "0 0 0 1.0 0.0 0.5 0.0 0.0\n"
            "2 0 0 0.0 1.0 0.0 1.0 0.0\n"
            "2 3 0 0.0 0.0 1.0 1.0 1.0\n"
            "0 3 0 0.2 0.4 0.8 0.0 1.0\n"
            "4 0 1 2 3\n");

        const auto ascii_loaded = mesh::load_ply_mesh(ascii_path);
        ASSERT_TRUE(ascii_loaded.has_value()) << ascii_loaded.error();
        EXPECT_TRUE(ascii_loaded->has_vertex_colors);
        EXPECT_TRUE(ascii_loaded->has_uvs);
        EXPECT_TRUE(ascii_loaded->normals_synthesized);
        ASSERT_EQ(ascii_loaded->mesh.vertices.size(), 4u);
        ASSERT_EQ(ascii_loaded->mesh.faces.size(), 2u);
        EXPECT_EQ(ascii_loaded->mesh.faces[0], glm::uvec3(0u, 1u, 2u));
        EXPECT_EQ(ascii_loaded->mesh.faces[1], glm::uvec3(0u, 2u, 3u));
        EXPECT_EQ(ascii_loaded->mesh.colors[0], glm::u8vec3(255u, 0u, 128u));
        EXPECT_EQ(ascii_loaded->mesh.colors[1], glm::u8vec3(0u, 255u, 0u));
        EXPECT_EQ(ascii_loaded->mesh.colors[2], glm::u8vec3(0u, 0u, 255u));
        EXPECT_EQ(ascii_loaded->mesh.colors[3], glm::u8vec3(51u, 102u, 204u));
        ASSERT_EQ(ascii_loaded->mesh.uvs.size(), 4u);
        EXPECT_FLOAT_EQ(ascii_loaded->mesh.uvs[2].x, 1.0f);
        EXPECT_FLOAT_EQ(ascii_loaded->mesh.uvs[2].y, 1.0f);
        ASSERT_EQ(ascii_loaded->mesh.normals.size(), 4u);
        for (const auto& n : ascii_loaded->mesh.normals) {
            EXPECT_TRUE(std::isfinite(n.x) && std::isfinite(n.y) && std::isfinite(n.z));
            EXPECT_NEAR(glm::length(n), 1.0f, 1e-4f);
            EXPECT_NEAR(n.z, 1.0f, 1e-4f);
        }

        // 3. Binary PLY with mixed triangle + quad variable-length face lists, double XYZ, and non-finite normals.
        const fs::path mixed_path = temp.path / "mixed_tri_quad_double.ply";
        std::string mixed =
            "ply\n"
            "format binary_little_endian 1.0\n"
            "element vertex 5\n"
            "property double x\n"
            "property double y\n"
            "property double z\n"
            "property float nx\n"
            "property float ny\n"
            "property float nz\n"
            "property float s\n"
            "property float t\n"
            "element face 2\n"
            "property list uchar uint vertex_indices\n"
            "end_header\n";
        const double pts[5][3] = {
            {1000000.125, 0.0, 0.0},
            {1000001.125, 0.0, 0.0},
            {1000001.125, 1.0, 0.0},
            {1000000.125, 1.0, 0.0},
            {1000000.625, 2.0, 0.0},
        };
        const float nan_f = std::numeric_limits<float>::quiet_NaN();
        for (int i = 0; i < 5; ++i) {
            append_le(mixed, pts[i][0]);
            append_le(mixed, pts[i][1]);
            append_le(mixed, pts[i][2]);
            append_le(mixed, i == 2 ? nan_f : 0.0f);
            append_le(mixed, 0.0f);
            append_le(mixed, 1.0f);
            append_le(mixed, static_cast<float>(i) * 0.25f);
            append_le(mixed, static_cast<float>(i) * 0.1f);
        }
        // Face 0: quad (0, 1, 2, 3) -> 2 tris
        mixed.push_back(static_cast<char>(4u));
        append_le<std::uint32_t>(mixed, 0u);
        append_le<std::uint32_t>(mixed, 1u);
        append_le<std::uint32_t>(mixed, 2u);
        append_le<std::uint32_t>(mixed, 3u);
        // Face 1: tri (3, 2, 4) -> 1 tri
        mixed.push_back(static_cast<char>(3u));
        append_le<std::uint32_t>(mixed, 3u);
        append_le<std::uint32_t>(mixed, 2u);
        append_le<std::uint32_t>(mixed, 4u);
        write_bytes_file(mixed_path, mixed);

        const auto mixed_loaded = mesh::load_ply_mesh(mixed_path);
        ASSERT_TRUE(mixed_loaded.has_value()) << mixed_loaded.error();
        EXPECT_FALSE(mixed_loaded->has_vertex_colors);
        EXPECT_TRUE(mixed_loaded->has_uvs);
        EXPECT_TRUE(mixed_loaded->normals_synthesized);
        ASSERT_EQ(mixed_loaded->mesh.faces.size(), 3u);
        EXPECT_EQ(mixed_loaded->mesh.faces[0], glm::uvec3(0u, 1u, 2u));
        EXPECT_EQ(mixed_loaded->mesh.faces[1], glm::uvec3(0u, 2u, 3u));
        EXPECT_EQ(mixed_loaded->mesh.faces[2], glm::uvec3(3u, 2u, 4u));
        EXPECT_DOUBLE_EQ(mixed_loaded->bounds_min.x, 1000000.125);
        EXPECT_DOUBLE_EQ(mixed_loaded->bounds_max.x, 1000001.125);
        EXPECT_DOUBLE_EQ(mixed_loaded->bounds_max.y, 2.0);
        for (const auto& n : mixed_loaded->mesh.normals) {
            EXPECT_TRUE(std::isfinite(n.x) && std::isfinite(n.y) && std::isfinite(n.z));
            EXPECT_NEAR(glm::length(n), 1.0f, 1e-4f);
        }
    }

    TEST(PlyMeshReaderTest, RejectsNonFiniteAndOutOfRangeIndices) {
        ScopedTempDir temp("reject");

        // 1. NaN vertex coordinate.
        const fs::path nan_path = temp.path / "nan_vertex.ply";
        write_bytes_file(
            nan_path,
            "ply\n"
            "format ascii 1.0\n"
            "element vertex 3\n"
            "property float x\n"
            "property float y\n"
            "property float z\n"
            "element face 1\n"
            "property list uchar int vertex_indices\n"
            "end_header\n"
            "0 0 0\n"
            "nan 0 0\n"
            "0 1 0\n"
            "3 0 1 2\n");
        const auto nan_res = mesh::load_ply_mesh(nan_path);
        EXPECT_FALSE(nan_res.has_value());

        // 2. Out-of-range face index (>= nv).
        const fs::path oor_path = temp.path / "oor_index.ply";
        write_bytes_file(
            oor_path,
            "ply\n"
            "format ascii 1.0\n"
            "element vertex 3\n"
            "property float x\n"
            "property float y\n"
            "property float z\n"
            "element face 1\n"
            "property list uchar int vertex_indices\n"
            "end_header\n"
            "0 0 0\n"
            "1 0 0\n"
            "0 1 0\n"
            "3 0 1 3\n");
        const auto oor_res = mesh::load_ply_mesh(oor_path);
        EXPECT_FALSE(oor_res.has_value());

        // 3. Negative face index.
        const fs::path neg_path = temp.path / "neg_index.ply";
        write_bytes_file(
            neg_path,
            "ply\n"
            "format ascii 1.0\n"
            "element vertex 3\n"
            "property float x\n"
            "property float y\n"
            "property float z\n"
            "element face 1\n"
            "property list uchar int vertex_indices\n"
            "end_header\n"
            "0 0 0\n"
            "1 0 0\n"
            "0 1 0\n"
            "3 0 -1 2\n");
        const auto neg_res = mesh::load_ply_mesh(neg_path);
        EXPECT_FALSE(neg_res.has_value());

        // 4. Polygon with fewer than 3 indices.
        const fs::path deg_poly_path = temp.path / "edge_face.ply";
        write_bytes_file(
            deg_poly_path,
            "ply\n"
            "format ascii 1.0\n"
            "element vertex 3\n"
            "property float x\n"
            "property float y\n"
            "property float z\n"
            "element face 1\n"
            "property list uchar int vertex_indices\n"
            "end_header\n"
            "0 0 0\n"
            "1 0 0\n"
            "0 1 0\n"
            "2 0 1\n");
        const auto deg_res = mesh::load_ply_mesh(deg_poly_path);
        EXPECT_FALSE(deg_res.has_value());
    }

    TEST(PlyMeshReaderTest, HandlesFloatColorClampAndDoubleToFloatOverflow) {
        ScopedTempDir temp("overflow");

        // 1. Large finite float color 1e20 (outside long long range) clamps to 255, -1e20 clamps to 0.
        const fs::path big_color_path = temp.path / "big_float_color.ply";
        write_bytes_file(
            big_color_path,
            "ply\n"
            "format ascii 1.0\n"
            "element vertex 3\n"
            "property float x\n"
            "property float y\n"
            "property float z\n"
            "property float red\n"
            "property float green\n"
            "property float blue\n"
            "element face 1\n"
            "property list uchar int vertex_indices\n"
            "end_header\n"
            "0 0 0 1e20 -1e20 128.4\n"
            "1 0 0 0 255 0\n"
            "0 1 0 0 0 255\n"
            "3 0 1 2\n");
        const auto color_res = mesh::load_ply_mesh(big_color_path);
        ASSERT_TRUE(color_res.has_value()) << color_res.error();
        ASSERT_EQ(color_res->mesh.colors.size(), 3u);
        EXPECT_EQ(color_res->mesh.colors[0], glm::u8vec3(255u, 0u, 128u));

        // 2. Finite double vertex coordinate 1e40 overflows float -> rejected.
        const fs::path big_vert_path = temp.path / "big_double_vertex.ply";
        write_bytes_file(
            big_vert_path,
            "ply\n"
            "format ascii 1.0\n"
            "element vertex 3\n"
            "property double x\n"
            "property double y\n"
            "property double z\n"
            "element face 1\n"
            "property list uchar int vertex_indices\n"
            "end_header\n"
            "0 0 0\n"
            "1e40 0 0\n"
            "0 1 0\n"
            "3 0 1 2\n");
        const auto vert_res = mesh::load_ply_mesh(big_vert_path);
        EXPECT_FALSE(vert_res.has_value());

        // 3. Finite double normal component 1e40 overflows float -> triggers synthesis.
        const fs::path big_norm_path = temp.path / "big_double_normal.ply";
        write_bytes_file(
            big_norm_path,
            "ply\n"
            "format ascii 1.0\n"
            "element vertex 3\n"
            "property float x\n"
            "property float y\n"
            "property float z\n"
            "property double nx\n"
            "property double ny\n"
            "property double nz\n"
            "element face 1\n"
            "property list uchar int vertex_indices\n"
            "end_header\n"
            "0 0 0 1e40 0 1\n"
            "1 0 0 0 0 1\n"
            "0 1 0 0 0 1\n"
            "3 0 1 2\n");
        const auto norm_res = mesh::load_ply_mesh(big_norm_path);
        ASSERT_TRUE(norm_res.has_value()) << norm_res.error();
        EXPECT_TRUE(norm_res->normals_synthesized);
        ASSERT_EQ(norm_res->mesh.normals.size(), 3u);
        for (const auto& n : norm_res->mesh.normals) {
            EXPECT_TRUE(std::isfinite(n.x) && std::isfinite(n.y) && std::isfinite(n.z));
            EXPECT_NEAR(glm::length(n), 1.0f, 1e-4f);
            EXPECT_NEAR(n.z, 1.0f, 1e-4f);
        }

        // 4. Finite double UV component 1e40 overflows float -> rejected.
        const fs::path big_uv_path = temp.path / "big_double_uv.ply";
        write_bytes_file(
            big_uv_path,
            "ply\n"
            "format ascii 1.0\n"
            "element vertex 3\n"
            "property float x\n"
            "property float y\n"
            "property float z\n"
            "property double u\n"
            "property double v\n"
            "element face 1\n"
            "property list uchar int vertex_indices\n"
            "end_header\n"
            "0 0 0 1e40 0\n"
            "1 0 0 1 0\n"
            "0 1 0 0 1\n"
            "3 0 1 2\n");
        const auto uv_res = mesh::load_ply_mesh(big_uv_path);
        EXPECT_FALSE(uv_res.has_value());
    }

} // namespace
