/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/native_fs.hpp"
#include "core/path_utils.hpp"
#include "mesh/export/osgb_writer.hpp"
#include "mesh/export/ply_writer.hpp"
#include "mesh/reader/osgb_reader.hpp"
#include "mesh/reader/ply_mesh_reader.hpp"
#include "mesh/texture/page_store.hpp"

#include <glm/glm.hpp>
#include <gtest/gtest.h>
#include <zlib.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

#ifdef GSPLAT_ENABLE_GUI
#include "core/image_io.hpp"
#include "gui/mesh_viewer/d3d11_mesh_renderer.hpp"
#include "gui/mesh_viewer/mesh_render_types.hpp"
#include "gui/mesh_viewer/osgb_lod_streamer.hpp"
#include "gui/nav_camera.hpp"
#include <d3d11.h>
#include <glm/gtc/matrix_transform.hpp>
#include <wrl/client.h>
#include <thread>
#include <unordered_map>
#endif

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

    // -------------------------------------------------------------------------
    // OsgbReaderTest helpers & cases
    // -------------------------------------------------------------------------

    class SyntheticOsgWriter {
    public:
        explicit SyntheticOsgWriter(const bool use_brackets) : use_brackets_(use_brackets) {}

        [[nodiscard]] const std::vector<std::uint8_t>& data() const noexcept { return buf_; }

        template <typename T>
        void pod(const T& v) {
            const auto* p = reinterpret_cast<const std::uint8_t*>(&v);
            buf_.insert(buf_.end(), p, p + sizeof(T));
        }

        void bytes(const void* src, const std::size_t n) {
            if (n > 0u) {
                const auto* p = static_cast<const std::uint8_t*>(src);
                buf_.insert(buf_.end(), p, p + n);
            }
        }

        void boolean(const bool v) {
            buf_.push_back(v ? std::uint8_t{1u} : std::uint8_t{0u});
        }

        void str(const std::string_view s) {
            pod(static_cast<std::int32_t>(s.size()));
            if (!s.empty()) {
                bytes(s.data(), s.size());
            }
        }

        void begin_bracket() {
            if (!use_brackets_) {
                return;
            }
            brackets_.push_back(buf_.size());
            pod(std::int32_t{0});
        }

        void end_bracket() {
            if (!use_brackets_) {
                return;
            }
            const std::size_t start = brackets_.back();
            brackets_.pop_back();
            const auto size = static_cast<std::int32_t>(buf_.size() - start);
            std::memcpy(buf_.data() + start, &size, sizeof(size));
        }

        void object_fields() {
            str({});               // Name
            pod(std::int32_t{1});  // DataVariance = STATIC
            boolean(false);        // UserDataContainer
        }

        void node_fields() {
            boolean(false); // InitialBound
            boolean(false); // ComputeBoundingSphereCallback
            boolean(false); // UpdateCallback
            boolean(false); // EventCallback
            boolean(false); // CullCallback
            boolean(true);  // CullingActive
            pod(std::uint32_t{0xFFFFFFFFu});
            boolean(false); // StateSet
        }

        void write_image_inline_data(
            const std::uint32_t id,
            const std::uint32_t version,
            const std::string_view file_name,
            const std::int32_t s,
            const std::int32_t t,
            const std::int32_t internal_format,
            const std::int32_t pixel_format,
            const std::vector<std::uint8_t>& payload,
            const std::vector<std::uint32_t>& mip_offsets,
            const std::int32_t origin = 0) {
            if (version >= 95u) {
                str("osg::Image");
            }
            pod(id);
            str(file_name);
            pod(std::int32_t{1}); // STORE_INLINE
            pod(std::int32_t{0}); // IMAGE_INLINE_DATA
            pod(origin);          // 0 = BOTTOM_LEFT, 1 = TOP_LEFT
            pod(s);
            pod(t);
            pod(std::int32_t{1}); // r = 1
            pod(internal_format);
            pod(pixel_format);
            pod(std::int32_t{0x1401}); // GL_UNSIGNED_BYTE
            pod(std::int32_t{1});      // packing
            pod(std::int32_t{0});      // allocation mode
            pod(static_cast<std::uint32_t>(payload.size()));
            bytes(payload.data(), payload.size());
            pod(static_cast<std::uint32_t>(mip_offsets.size()));
            for (const std::uint32_t off : mip_offsets) {
                pod(off);
            }
            begin_bracket();
            object_fields();
            end_bracket();
        }

        void write_texture2d_with_image(
            const std::uint32_t tex_id,
            const std::uint32_t img_id,
            const std::uint32_t version,
            const std::string_view file_name,
            const std::int32_t s,
            const std::int32_t t,
            const std::int32_t internal_format,
            const std::int32_t pixel_format,
            const std::vector<std::uint8_t>& payload,
            const std::vector<std::uint32_t>& mip_offsets,
            const std::int32_t origin = 0) {
            str("osg::Texture2D");
            pod(tex_id);
            begin_bracket();
            object_fields();
            boolean(false); // StateAttribute UpdateCallback
            boolean(false); // StateAttribute EventCallback
            boolean(true);
            pod(std::uint32_t{0x812Fu}); // WRAP_S
            boolean(true);
            pod(std::uint32_t{0x812Fu}); // WRAP_T
            boolean(true);
            pod(std::uint32_t{0x812Fu}); // WRAP_R
            boolean(true);
            pod(std::uint32_t{0x2703u}); // MIN_FILTER
            boolean(true);
            pod(std::uint32_t{0x2601u}); // MAG_FILTER
            pod(4.0f);                   // MaxAnisotropy
            boolean(true);               // UseHardwareMipMapGeneration
            boolean(false);              // UnRefImageDataAfterApply
            boolean(false);              // ClientStorageHint
            boolean(true);               // ResizeNonPowerOfTwoHint
            const double border[4] = {0.0, 0.0, 0.0, 0.0};
            bytes(border, sizeof(border));
            pod(std::int32_t{0});        // BorderWidth
            pod(std::int32_t{0});        // InternalFormatMode
            boolean(false);              // InternalFormat
            boolean(false);              // SourceFormat
            boolean(false);              // SourceType
            boolean(false);              // ShadowComparison
            pod(std::int32_t{0x0203});   // GL_LEQUAL
            pod(std::int32_t{0x1909});   // GL_LUMINANCE
            pod(0.0f);                   // ShadowAmbient
            if (version >= 95u) {
                boolean(false);          // ImageAttachment
            }
            if (version >= 108u) {
                const std::int32_t swizzle[4] = {0x1903, 0x1904, 0x1905, 0x1906};
                bytes(swizzle, sizeof(swizzle));
            }
            boolean(true); // has Image
            write_image_inline_data(
                img_id, version, file_name, s, t, internal_format, pixel_format, payload, mip_offsets, origin);
            pod(std::int32_t{0}); // TextureWidth
            pod(std::int32_t{0}); // TextureHeight
            end_bracket();
        }

        void write_stateset_with_tex(
            const std::uint32_t ss_id,
            const std::uint32_t tex_id,
            const std::uint32_t img_id,
            const std::uint32_t version,
            const std::string_view file_name,
            const std::int32_t s,
            const std::int32_t t,
            const std::int32_t internal_format,
            const std::int32_t pixel_format,
            const std::vector<std::uint8_t>& payload,
            const std::vector<std::uint32_t>& mip_offsets,
            const std::int32_t origin = 0) {
            str("osg::StateSet");
            pod(ss_id);
            begin_bracket();
            object_fields();
            boolean(false); // ModeList
            boolean(false); // AttributeList
            boolean(false); // TextureModeList
            boolean(true);  // TextureAttributeList
            pod(std::uint32_t{1});
            begin_bracket();
            pod(std::uint32_t{1});
            begin_bracket();
            write_texture2d_with_image(
                tex_id, img_id, version, file_name, s, t, internal_format, pixel_format, payload, mip_offsets, origin);
            pod(std::int32_t{1}); // ON
            end_bracket();
            end_bracket();
            boolean(false);       // UniformList
            pod(std::int32_t{0}); // RenderingHint
            pod(std::int32_t{0}); // RenderBinMode
            pod(std::int32_t{0}); // BinNumber
            str({});              // BinName
            boolean(true);        // NestRenderBins
            boolean(false);       // UpdateCallback
            boolean(false);       // EventCallback
            end_bracket();
        }

        void write_vec3_array_object(const std::uint32_t id, const std::vector<glm::vec3>& vals) {
            str("osg::Vec3Array");
            pod(id);
            begin_bracket();
            object_fields();
            pod(std::int32_t{4}); // BIND_PER_VERTEX
            boolean(false);       // Normalize
            boolean(false);       // PreserveDataType
            pod(static_cast<std::uint32_t>(vals.size()));
            begin_bracket();
            bytes(vals.data(), vals.size() * sizeof(glm::vec3));
            end_bracket();
            end_bracket();
        }

        void write_vec2_array_object(const std::uint32_t id, const std::vector<glm::vec2>& vals) {
            str("osg::Vec2Array");
            pod(id);
            begin_bracket();
            object_fields();
            pod(std::int32_t{4}); // BIND_PER_VERTEX
            boolean(false);       // Normalize
            boolean(false);       // PreserveDataType
            pod(static_cast<std::uint32_t>(vals.size()));
            begin_bracket();
            bytes(vals.data(), vals.size() * sizeof(glm::vec2));
            end_bracket();
            end_bracket();
        }

        void write_drawable_fields_with_stateset(
            const std::uint32_t ss_id,
            const std::uint32_t tex_id,
            const std::uint32_t img_id,
            const std::uint32_t version,
            const std::string_view file_name,
            const std::int32_t s,
            const std::int32_t t,
            const std::int32_t internal_format,
            const std::int32_t pixel_format,
            const std::vector<std::uint8_t>& payload,
            const std::vector<std::uint32_t>& mip_offsets,
            const std::int32_t origin = 0) {
            boolean(true); // StateSet
            write_stateset_with_tex(
                ss_id, tex_id, img_id, version, file_name, s, t, internal_format, pixel_format, payload, mip_offsets, origin);
            boolean(false); // InitialBound
            boolean(false); // ComputeBoundingBoxCallback
            boolean(false); // Shape
            boolean(true);  // SupportsDisplayList
            boolean(false); // UseDisplayList
            boolean(true);  // UseVertexBufferObjects
            boolean(false); // UpdateCallback
            boolean(false); // EventCallback
            boolean(false); // CullCallback
            boolean(false); // DrawCallback
        }

    private:
        bool use_brackets_ = false;
        std::vector<std::uint8_t> buf_;
        std::vector<std::size_t> brackets_;
    };

    void write_synthetic_osgb(
        const fs::path& path,
        const std::uint32_t version,
        const std::uint32_t attributes,
        const std::vector<std::uint8_t>& payload,
        const bool compress_zlib = true) {
        std::string file;
        append_le<std::uint32_t>(file, 0x6C910EA1u);
        append_le<std::uint32_t>(file, 0x1AFB4545u);
        append_le<std::uint32_t>(file, 1u); // WRITE_SCENE
        append_le<std::uint32_t>(file, version);
        append_le<std::uint32_t>(file, attributes);
        if (compress_zlib) {
            append_le<std::uint32_t>(file, 4u);
            file.append("zlib", 4);
            z_stream strm{};
            ASSERT_EQ(deflateInit2(&strm, 6, Z_DEFLATED, 15 + 16, 8, Z_DEFAULT_STRATEGY), Z_OK);
            strm.next_in = const_cast<Bytef*>(payload.data());
            strm.avail_in = static_cast<uInt>(payload.size());
            std::uint8_t chunk[16384];
            int ret = Z_OK;
            do {
                strm.next_out = chunk;
                strm.avail_out = sizeof(chunk);
                ret = deflate(&strm, Z_FINISH);
                ASSERT_NE(ret, Z_STREAM_ERROR);
                const std::size_t have = sizeof(chunk) - strm.avail_out;
                file.append(reinterpret_cast<const char*>(chunk), have);
            } while (strm.avail_out == 0u);
            deflateEnd(&strm);
            ASSERT_EQ(ret, Z_STREAM_END);
        } else {
            append_le<std::uint32_t>(file, 1u);
            file.push_back('0');
            file.append(reinterpret_cast<const char*>(payload.data()), payload.size());
        }
        write_bytes_file(path, file);
    }

    TEST(OsgbReaderTest, RoundTripsWriterV91TreeAndMetadata) {
        ScopedTempDir temp("osgb_roundtrip");
        const fs::path osgb_dir = temp.path / fs::path(u8"倾斜测试");

        // Create a 2-level HLOD tree with 1 macro-root and 2 children.
        const glm::dvec3 root_origin(1500.5, -2400.25, 30.75);
        mesh::HlodTree tree;
        tree.leaf_size_m = 20.0f;
        tree.macro_tile_size_m = 40.0f;
        tree.max_depth = 1;

        auto make_quad = [](const glm::dvec3& origin, const std::int32_t page) {
            mesh::TriangleMesh m;
            m.vertices = {
                {static_cast<float>(origin.x - 1.0), static_cast<float>(origin.y - 1.0), static_cast<float>(origin.z)},
                {static_cast<float>(origin.x + 1.0), static_cast<float>(origin.y - 1.0), static_cast<float>(origin.z)},
                {static_cast<float>(origin.x + 1.0), static_cast<float>(origin.y + 1.0), static_cast<float>(origin.z)},
                {static_cast<float>(origin.x - 1.0), static_cast<float>(origin.y + 1.0), static_cast<float>(origin.z)},
            };
            m.normals = {{0.0f, 0.0f, 1.0f}, {0.0f, 0.0f, 1.0f}, {0.0f, 0.0f, 1.0f}, {0.0f, 0.0f, 1.0f}};
            m.uvs = {{0.1f, 0.2f}, {0.9f, 0.2f}, {0.9f, 0.8f}, {0.1f, 0.8f}};
            m.faces = {{0u, 1u, 2u}, {0u, 2u, 3u}};
            m.face_page = {page, page};
            return m;
        };

        mesh::HlodNode root;
        root.id = "Tile_+000_+000";
        root.level = 0;
        root.local_origin = root_origin;
        root.sphere_center = root_origin;
        root.sphere_radius = 15.0;
        root.switch_px = 640.0f;
        root.mesh = make_quad(root_origin, 0);
        root.children = {1, 2};

        mesh::HlodNode child0;
        child0.id = "Tile_+000_+000_L1_0";
        child0.level = 1;
        child0.local_origin = root_origin + glm::dvec3(-5.0, 0.0, 0.0);
        child0.sphere_center = child0.local_origin;
        child0.sphere_radius = 8.0;
        child0.mesh = make_quad(child0.local_origin, 0);

        mesh::HlodNode child1;
        child1.id = "Tile_+000_+000_L1_1";
        child1.level = 1;
        child1.local_origin = root_origin + glm::dvec3(5.0, 0.0, 0.0);
        child1.sphere_center = child1.local_origin;
        child1.sphere_radius = 8.0;
        child1.mesh = make_quad(child1.local_origin, 0);

        tree.nodes = {std::move(root), std::move(child0), std::move(child1)};
        tree.macro_roots = {0};

        auto store_res = mesh::PageStore::create(temp.path, 3u, 64u * 1024u);
        ASSERT_TRUE(store_res.has_value()) << store_res.error();
        auto store = std::move(*store_res);
        std::vector<std::uint8_t> rgb(32u * 32u * 3u, 180u);
        for (std::size_t p = 0; p < 3u; ++p) {
            ASSERT_TRUE(store->write_rgb_encode_jpeg(p, rgb.data(), 32, 32, 90).has_value());
        }

        mesh::OsgbWriteOptions opts;
        opts.srs = "ENU:30.5,114.3";
        opts.srs_origin = glm::dvec3(100.5, 200.25, 15.0);
        opts.write_metadata = true;
        ASSERT_TRUE(mesh::write_osgb_hlod_atomic(osgb_dir, tree, *store, opts).has_value());

        EXPECT_TRUE(mesh::is_osgb_directory(osgb_dir));

        const auto manifest_res = mesh::open_osgb_root(osgb_dir);
        ASSERT_TRUE(manifest_res.has_value()) << manifest_res.error();
        ASSERT_TRUE(manifest_res->metadata.has_value());
        EXPECT_EQ(manifest_res->metadata->srs, "ENU:30.5,114.3");
        ASSERT_TRUE(manifest_res->metadata->srs_origin.has_value());
        EXPECT_DOUBLE_EQ(manifest_res->metadata->srs_origin->x, 100.5);
        EXPECT_DOUBLE_EQ(manifest_res->metadata->srs_origin->y, 200.25);
        EXPECT_DOUBLE_EQ(manifest_res->metadata->srs_origin->z, 15.0);
        ASSERT_EQ(manifest_res->roots.size(), 1u);

        const auto tile_res = mesh::read_osgb_tile(manifest_res->roots[0].file_path);
        ASSERT_TRUE(tile_res.has_value()) << tile_res.error();
        EXPECT_EQ(tile_res->osg_version, 91u);
        ASSERT_EQ(tile_res->textures.size(), 1u);
        EXPECT_EQ(tile_res->textures[0].format, mesh::OsgbTextureFormat::Rgba8);
        EXPECT_EQ(tile_res->textures[0].width, 32u);
        EXPECT_EQ(tile_res->textures[0].height, 32u);
        ASSERT_EQ(tile_res->textures[0].mips.size(), 1u);
        EXPECT_EQ(tile_res->textures[0].bytes.size(), 32u * 32u * 4u);

        ASSERT_EQ(tile_res->batches.size(), 1u);
        const auto& batch = tile_res->batches[0];
        EXPECT_EQ(batch.texture_index, 0);
        EXPECT_DOUBLE_EQ(batch.local_origin.x, root_origin.x);
        EXPECT_DOUBLE_EQ(batch.local_origin.y, root_origin.y);
        EXPECT_DOUBLE_EQ(batch.local_origin.z, root_origin.z);
        ASSERT_EQ(batch.uvs.size(), 4u);
        EXPECT_NEAR(batch.uvs[0].x, 0.1f, 1e-5f);
        EXPECT_NEAR(batch.uvs[0].y, 0.2f, 1e-5f); // double V-flip restores original top-down UV
        EXPECT_NEAR(batch.uvs[2].x, 0.9f, 1e-5f);
        EXPECT_NEAR(batch.uvs[2].y, 0.8f, 1e-5f);
        EXPECT_TRUE(tile_res->has_bounds);
        EXPECT_NEAR(tile_res->world_aabb_min.x, root_origin.x - 1.0, 1e-4);
        EXPECT_NEAR(tile_res->world_aabb_max.x, root_origin.x + 1.0, 1e-4);

        ASSERT_EQ(tile_res->paged_lods.size(), 1u);
        const auto& plod = tile_res->paged_lods[0];
        EXPECT_EQ(plod.range_mode, mesh::OsgbRangeMode::PixelSizeOnScreen);
        EXPECT_TRUE(plod.has_inline_range);
        EXPECT_FLOAT_EQ(plod.inline_range_min, 0.0f);
        EXPECT_FLOAT_EQ(plod.inline_range_max, 640.0f);
        ASSERT_EQ(plod.external_children.size(), 2u);
        EXPECT_FLOAT_EQ(plod.external_children[0].range_min, 640.0f);
        for (const auto& child : plod.external_children) {
            const auto child_tile = mesh::read_osgb_tile(child.file_path);
            ASSERT_TRUE(child_tile.has_value()) << child_tile.error();
            EXPECT_EQ(child_tile->osg_version, 91u);
            EXPECT_EQ(child_tile->batches.size(), 1u);
            EXPECT_TRUE(child_tile->paged_lods.empty());
        }

        // Verify shared object_id texture deduplication across two drawables in one Geode.
        SyntheticOsgWriter w(false);
        std::vector<std::uint8_t> dxt_img(64u, 0xAAu); // 8x8 DXT5 (64 bytes)
        w.str("osg::Geode");
        w.pod(1u);
        w.object_fields();
        w.node_fields();
        w.boolean(true);
        w.pod(std::uint32_t{2}); // 2 Geometries sharing tex_id=10
        for (std::uint32_t gi = 0; gi < 2u; ++gi) {
            w.str("osg::Geometry");
            w.pod(2u + gi * 10u);
            w.object_fields();
            w.boolean(true); // StateSet
            w.str("osg::StateSet");
            w.pod(3u + gi * 10u);
            w.object_fields();
            w.boolean(false); // ModeList
            w.boolean(false); // AttributeList
            w.boolean(false); // TextureModeList
            w.boolean(true);  // TextureAttributeList
            w.pod(std::uint32_t{1});
            w.pod(std::uint32_t{1});
            if (gi == 0u) {
                w.write_texture2d_with_image(
                    10u, 11u, 91u, "shared.dxt5", 8, 8, 0x83F3, 0x83F3, dxt_img, {});
            } else {
                w.str("osg::Texture2D");
                w.pod(10u); // reuse existing Texture2D object ID
            }
            w.pod(std::int32_t{1}); // ON
            w.boolean(false);       // UniformList
            w.pod(std::int32_t{0});
            w.pod(std::int32_t{0});
            w.pod(std::int32_t{0});
            w.str({});
            w.boolean(true);
            w.boolean(false);
            w.boolean(false);
            w.boolean(false); // Drawable InitialBound
            w.boolean(false); // ComputeBoundingBoxCallback
            w.boolean(false); // Shape
            w.boolean(true);
            w.boolean(false);
            w.boolean(true);
            w.boolean(false);
            w.boolean(false);
            w.boolean(false);
            w.boolean(false);
            // PrimitiveSetList (v91)
            w.pod(std::uint32_t{1});
            w.pod(std::int32_t{54}); // ID_DRAWELEMENTS_UINT
            w.pod(std::int32_t{4});  // GL_TRIANGLES
            w.pod(std::int32_t{3});
            const std::uint32_t idx[3] = {0u, 1u, 2u};
            w.bytes(idx, sizeof(idx));
            // VertexData
            w.boolean(true);
            w.boolean(true);
            w.pod(100u + gi);
            w.pod(std::int32_t{16}); // ID_VEC3_ARRAY
            w.pod(std::int32_t{3});
            const glm::vec3 verts[3] = {{0, 0, 0}, {1, 0, 0}, {0, 1, 0}};
            w.bytes(verts, sizeof(verts));
            w.boolean(false);
            w.pod(std::int32_t{4});
            w.pod(std::int32_t{0});
            w.boolean(false); // NormalData
            w.boolean(false); // ColorData
            w.boolean(false); // SecondaryColorData
            w.boolean(false); // FogCoordData
            w.boolean(false); // TexCoordData
            w.boolean(false); // VertexAttribData
            w.boolean(false); // FastPathHint
        }
        const fs::path dedup_path = temp.path / "dedup_shared_tex.osgb";
        write_synthetic_osgb(dedup_path, 91u, 0u, w.data());
        const auto dedup_res = mesh::read_osgb_tile(dedup_path);
        ASSERT_TRUE(dedup_res.has_value()) << dedup_res.error();
        EXPECT_EQ(dedup_res->textures.size(), 1u);
        ASSERT_EQ(dedup_res->batches.size(), 2u);
        EXPECT_EQ(dedup_res->batches[0].texture_index, 0);
        EXPECT_EQ(dedup_res->batches[1].texture_index, 0);
    }

    TEST(OsgbReaderTest, ParsesV112ObjectArraysBinaryBracketsAndDxt1Dxt5Mips) {
        ScopedTempDir temp("osgb_v112");
        const fs::path tile_path = temp.path / "v112_dxt.osgb";

        std::vector<std::uint8_t> dxt1_bytes(160u, 0x33u); // 16x16 (128 B) + 8x8 (32 B)
        std::vector<std::uint8_t> dxt5_bytes(64u, 0x77u);  // 8x8 (64 B)

        SyntheticOsgWriter w(true); // attributes = 0x04 binary block brackets
        w.str("osg::Geode");
        w.pod(1u);
        w.begin_bracket();
        w.object_fields();
        w.node_fields();
        w.boolean(true);
        w.pod(std::uint32_t{2});
        w.begin_bracket();

        const std::vector<glm::vec3> verts = {{0.0f, 0.0f, 0.0f}, {2.0f, 0.0f, 0.0f}, {0.0f, 2.0f, 0.0f}};
        const std::vector<glm::vec2> uvs = {{0.0f, 0.25f}, {1.0f, 0.25f}, {0.0f, 0.75f}};
        const std::uint32_t indices[3] = {0u, 1u, 2u};

        // Geometry 0: DXT1 16x16 with 2 mips (128 B + 32 B)
        w.str("osg::Geometry");
        w.pod(2u);
        w.begin_bracket();
        w.object_fields();
        w.write_drawable_fields_with_stateset(
            3u, 4u, 5u, 112u, "mip_dxt1.dds", 16, 16, 0x83F0, 0x83F0, dxt1_bytes, {128u});
        // PrimitiveSetList (v112: numInstances included!)
        w.pod(std::uint32_t{1});
        w.begin_bracket();
        w.pod(std::int32_t{54}); // ID_DRAWELEMENTS_UINT
        w.pod(std::int32_t{4});  // GL_TRIANGLES
        w.pod(std::uint32_t{1}); // numInstances
        w.pod(std::int32_t{3});
        w.bytes(indices, sizeof(indices));
        w.end_bracket();
        // v112 object-serialized VertexArray
        w.boolean(true);
        w.write_vec3_array_object(6u, verts);
        w.boolean(false); // NormalArray
        w.boolean(false); // ColorArray
        w.boolean(false); // SecondaryColorArray
        w.boolean(false); // FogCoordArray
        w.boolean(true);  // TexCoordArrayList
        w.pod(std::uint32_t{1});
        w.begin_bracket();
        w.write_vec2_array_object(7u, uvs);
        w.end_bracket();
        w.boolean(false); // VertexAttribArrayList
        w.end_bracket();  // Geometry 0

        // Geometry 1: DXT5 8x8 with 1 mip (64 B)
        w.str("osg::Geometry");
        w.pod(12u);
        w.begin_bracket();
        w.object_fields();
        w.write_drawable_fields_with_stateset(
            13u, 14u, 15u, 112u, "single_dxt5.dds", 8, 8, 0x83F3, 0x83F3, dxt5_bytes, {});
        w.pod(std::uint32_t{1});
        w.begin_bracket();
        w.pod(std::int32_t{54});
        w.pod(std::int32_t{4});
        w.pod(std::uint32_t{2}); // numInstances
        w.pod(std::int32_t{3});
        w.bytes(indices, sizeof(indices));
        w.end_bracket();
        w.boolean(true);
        w.write_vec3_array_object(16u, verts);
        w.boolean(false);
        w.boolean(false);
        w.boolean(false);
        w.boolean(false);
        w.boolean(false); // TexCoordArrayList
        w.boolean(false); // VertexAttribArrayList
        w.end_bracket();  // Geometry 1

        w.end_bracket(); // Drawables
        w.end_bracket(); // Geode

        write_synthetic_osgb(tile_path, 112u, 0x04u, w.data());

        const auto parsed = mesh::read_osgb_tile(tile_path);
        ASSERT_TRUE(parsed.has_value()) << parsed.error();
        EXPECT_EQ(parsed->osg_version, 112u);
        ASSERT_EQ(parsed->textures.size(), 2u);

        const auto& tex0 = parsed->textures[0];
        EXPECT_EQ(tex0.format, mesh::OsgbTextureFormat::Bc1);
        EXPECT_EQ(tex0.width, 16u);
        EXPECT_EQ(tex0.height, 16u);
        ASSERT_EQ(tex0.mips.size(), 2u);
        EXPECT_EQ(tex0.mips[0].width, 16u);
        EXPECT_EQ(tex0.mips[0].height, 16u);
        EXPECT_EQ(tex0.mips[0].row_pitch, 32u); // 4 blocks * 8 B
        EXPECT_EQ(tex0.mips[0].byte_offset, 0u);
        EXPECT_EQ(tex0.mips[0].byte_size, 128u);
        EXPECT_EQ(tex0.mips[1].width, 8u);
        EXPECT_EQ(tex0.mips[1].height, 8u);
        EXPECT_EQ(tex0.mips[1].row_pitch, 16u); // 2 blocks * 8 B
        EXPECT_EQ(tex0.mips[1].byte_offset, 128u);
        EXPECT_EQ(tex0.mips[1].byte_size, 32u);

        const auto& tex1 = parsed->textures[1];
        EXPECT_EQ(tex1.format, mesh::OsgbTextureFormat::Bc3);
        EXPECT_EQ(tex1.width, 8u);
        EXPECT_EQ(tex1.height, 8u);
        ASSERT_EQ(tex1.mips.size(), 1u);
        EXPECT_EQ(tex1.mips[0].row_pitch, 32u); // 2 blocks * 16 B
        EXPECT_EQ(tex1.mips[0].byte_size, 64u);

        ASSERT_EQ(parsed->batches.size(), 2u);
        EXPECT_EQ(parsed->batches[0].indices, (std::vector<std::uint32_t>{0u, 1u, 2u}));
        ASSERT_EQ(parsed->batches[0].uvs.size(), 3u);
        EXPECT_NEAR(parsed->batches[0].uvs[0].y, 0.75f, 1e-5f); // V-flipped 0.25 -> 0.75
        EXPECT_EQ(parsed->batches[0].texture_index, 0);
        EXPECT_EQ(parsed->batches[1].texture_index, 1);
    }

    TEST(OsgbReaderTest, SynthesizesVirtualRootForDataDirectoryWithoutModelOsgb) {
        ScopedTempDir temp("osgb_virtual_root");
        const fs::path osgb_dir = temp.path / "no_model_osgb";

        mesh::HlodTree tree;
        mesh::HlodNode root;
        root.id = "Tile_+000_+000";
        root.local_origin = {0.0, 0.0, 0.0};
        root.sphere_center = {0.0, 0.0, 0.0};
        root.sphere_radius = 5.0;
        root.mesh.vertices = {{0.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}};
        root.mesh.normals = {{0.0f, 0.0f, 1.0f}, {0.0f, 0.0f, 1.0f}, {0.0f, 0.0f, 1.0f}};
        root.mesh.faces = {{0u, 1u, 2u}};
        tree.nodes = {std::move(root)};
        tree.macro_roots = {0};

        auto store_res = mesh::PageStore::create(temp.path, 1u, 4096u);
        ASSERT_TRUE(store_res.has_value()) << store_res.error();
        mesh::OsgbWriteOptions opts;
        opts.write_metadata = false;
        ASSERT_TRUE(mesh::write_osgb_hlod_atomic(osgb_dir, tree, **store_res, opts).has_value());

        std::error_code ec;
        nfs::remove(osgb_dir / "Model.osgb", ec);
        ASSERT_FALSE(ec);
        ASSERT_FALSE(nfs::exists(osgb_dir / "Model.osgb"));

        EXPECT_TRUE(mesh::is_osgb_directory(osgb_dir));
        const auto manifest = mesh::open_osgb_root(osgb_dir);
        ASSERT_TRUE(manifest.has_value()) << manifest.error();
        ASSERT_EQ(manifest->roots.size(), 1u);
        EXPECT_EQ(manifest->roots[0].file_path.filename(), "Tile_+000_+000.osgb");

        // A SceneBundle / COLMAP directory containing scene.dat must return false.
        const fs::path colmap_dir = temp.path / "scene_bundle";
        write_bytes_file(colmap_dir / "scene.dat", "GSB1");
        write_bytes_file(colmap_dir / "Model.osgb", "dummy");
        EXPECT_FALSE(mesh::is_osgb_directory(colmap_dir));
    }

    TEST(OsgbReaderTest, RejectsPathTraversalUnsupportedVersionAndTruncatedDxt) {
        ScopedTempDir temp("osgb_reject");

        auto make_pagedlod_payload = [](const std::string_view child_name) {
            SyntheticOsgWriter w(false);
            w.str("osg::PagedLOD");
            w.pod(1u);
            w.object_fields();
            w.node_fields();
            w.pod(std::int32_t{1}); // USER_DEFINED_CENTER
            w.boolean(true);
            w.pod(0.0);
            w.pod(0.0);
            w.pod(0.0);
            w.pod(10.0);
            w.pod(std::int32_t{1}); // PIXEL_SIZE_ON_SCREEN
            w.boolean(true);
            w.pod(std::uint32_t{1});
            w.pod(0.0f);
            w.pod(100.0f);
            w.boolean(true);  // DatabasePath
            w.boolean(false); // empty
            w.pod(std::uint32_t{0});
            w.boolean(false);
            w.boolean(true);
            w.pod(std::uint32_t{1});
            w.str(child_name);
            w.pod(std::uint32_t{1});
            w.pod(0.0f);
            w.pod(1.0f);
            w.boolean(false); // no inline children
            return w.data();
        };

        // 1. Path traversal in PagedLOD child filename.
        const fs::path trav1 = temp.path / "trav_dotdot.osgb";
        write_synthetic_osgb(trav1, 91u, 0u, make_pagedlod_payload("../evil.osgb"));
        EXPECT_FALSE(mesh::read_osgb_tile(trav1).has_value());

        const fs::path trav2 = temp.path / "trav_abs.osgb";
        write_synthetic_osgb(trav2, 91u, 0u, make_pagedlod_payload("C:/evil.osgb"));
        EXPECT_FALSE(mesh::read_osgb_tile(trav2).has_value());

        // 2. Unsupported OSG versions (142 and 70).
        const fs::path ver142 = temp.path / "ver142.osgb";
        write_synthetic_osgb(ver142, 142u, 0u, make_pagedlod_payload("ok.osgb"));
        EXPECT_FALSE(mesh::read_osgb_tile(ver142).has_value());

        const fs::path ver70 = temp.path / "ver70.osgb";
        write_synthetic_osgb(ver70, 70u, 0u, make_pagedlod_payload("ok.osgb"));
        EXPECT_FALSE(mesh::read_osgb_tile(ver70).has_value());

        // 3. Corrupt zlib bytes.
        const fs::path bad_zlib = temp.path / "bad_zlib.osgb";
        std::string corrupt;
        append_le<std::uint32_t>(corrupt, 0x6C910EA1u);
        append_le<std::uint32_t>(corrupt, 0x1AFB4545u);
        append_le<std::uint32_t>(corrupt, 1u);
        append_le<std::uint32_t>(corrupt, 91u);
        append_le<std::uint32_t>(corrupt, 0u);
        append_le<std::uint32_t>(corrupt, 4u);
        corrupt.append("zlib", 4);
        corrupt.append("\x1F\x8B\xDE\xAD\xBE\xEF\x00\x00", 8);
        write_bytes_file(bad_zlib, corrupt);
        EXPECT_FALSE(mesh::read_osgb_tile(bad_zlib).has_value());

        // Helper for single-image Texture2D tile inside Geode.
        auto make_single_img_tile = [](
                                        const std::int32_t s,
                                        const std::int32_t t,
                                        const std::int32_t fmt,
                                        const std::vector<std::uint8_t>& img_bytes,
                                        const std::vector<std::uint32_t>& mips) {
            SyntheticOsgWriter w(false);
            w.str("osg::Geode");
            w.pod(1u);
            w.object_fields();
            w.node_fields();
            w.boolean(true);
            w.pod(std::uint32_t{1});
            w.str("osg::Geometry");
            w.pod(2u);
            w.object_fields();
            w.write_drawable_fields_with_stateset(3u, 4u, 5u, 91u, "bad.dds", s, t, fmt, fmt, img_bytes, mips);
            w.pod(std::uint32_t{0}); // PrimitiveSetList
            w.boolean(false);
            w.boolean(false);
            w.boolean(false);
            w.boolean(false);
            w.boolean(false);
            w.boolean(false);
            w.boolean(false);
            w.boolean(false); // FastPathHint
            return w.data();
        };

        // 4. Truncated DXT1 buffer (8x8 expects 32 B, provide 16 B).
        const fs::path trunc_dxt = temp.path / "trunc_dxt1.osgb";
        write_synthetic_osgb(
            trunc_dxt, 91u, 0u, make_single_img_tile(8, 8, 0x83F0, std::vector<std::uint8_t>(16u, 0u), {}));
        EXPECT_FALSE(mesh::read_osgb_tile(trunc_dxt).has_value());

        // 5. Non-4-aligned top-level DXT1 width (width = 6).
        const fs::path unaligned_dxt = temp.path / "unaligned_dxt1.osgb";
        write_synthetic_osgb(
            unaligned_dxt, 91u, 0u, make_single_img_tile(6, 4, 0x83F0, std::vector<std::uint8_t>(16u, 0u), {}));
        EXPECT_FALSE(mesh::read_osgb_tile(unaligned_dxt).has_value());

        // 6. Unknown GL compressed format (0x8E8C BC7).
        const fs::path bc7 = temp.path / "unknown_bc7.osgb";
        write_synthetic_osgb(
            bc7, 91u, 0u, make_single_img_tile(4, 4, 0x8E8C, std::vector<std::uint8_t>(16u, 0u), {}));
        EXPECT_FALSE(mesh::read_osgb_tile(bc7).has_value());
    }

    TEST(OsgbReaderTest, FlipsBottomLeftDxt1AndDxt5BlocksAndMips) {
        ScopedTempDir temp("osgb_dxt_flip");

        auto make_dxt1_block = [](const std::uint8_t tag,
                                  const std::uint8_t r0,
                                  const std::uint8_t r1,
                                  const std::uint8_t r2,
                                  const std::uint8_t r3) -> std::array<std::uint8_t, 8> {
            return {tag, 0x00u, 0x11u, 0x22u, r0, r1, r2, r3};
        };
        auto pack_dxt5_alpha_rows = [](const std::array<std::uint16_t, 4>& rows) -> std::array<std::uint8_t, 6> {
            const std::uint64_t bits =
                static_cast<std::uint64_t>(rows[0] & 0x0FFFu) |
                (static_cast<std::uint64_t>(rows[1] & 0x0FFFu) << 12u) |
                (static_cast<std::uint64_t>(rows[2] & 0x0FFFu) << 24u) |
                (static_cast<std::uint64_t>(rows[3] & 0x0FFFu) << 36u);
            std::array<std::uint8_t, 6> out{};
            for (int i = 0; i < 6; ++i) {
                out[static_cast<std::size_t>(i)] =
                    static_cast<std::uint8_t>((bits >> (static_cast<unsigned>(i) * 8u)) & 0xFFu);
            }
            return out;
        };
        auto make_dxt5_block = [&](const std::uint8_t tag,
                                   const std::array<std::uint16_t, 4>& a_rows,
                                   const std::array<std::uint8_t, 4>& c_rows) -> std::array<std::uint8_t, 16> {
            const auto a = pack_dxt5_alpha_rows(a_rows);
            return {
                tag, 0xFEu,
                a[0], a[1], a[2], a[3], a[4], a[5],
                0x33u, 0x44u, 0x55u, 0x66u,
                c_rows[0], c_rows[1], c_rows[2], c_rows[3],
            };
        };
        auto write_single_img = [&](const fs::path& p,
                                    const std::int32_t s,
                                    const std::int32_t t,
                                    const std::int32_t fmt,
                                    const std::vector<std::uint8_t>& img_bytes,
                                    const std::vector<std::uint32_t>& mips,
                                    const std::int32_t origin) {
            SyntheticOsgWriter w(false);
            w.str("osg::Geode");
            w.pod(1u);
            w.object_fields();
            w.node_fields();
            w.boolean(true);
            w.pod(std::uint32_t{1});
            w.str("osg::Geometry");
            w.pod(2u);
            w.object_fields();
            w.write_drawable_fields_with_stateset(
                3u, 4u, 5u, 91u, "dxt_flip.dds", s, t, fmt, fmt, img_bytes, mips, origin);
            w.pod(std::uint32_t{0}); // PrimitiveSetList
            w.boolean(false);
            w.boolean(false);
            w.boolean(false);
            w.boolean(false);
            w.boolean(false);
            w.boolean(false);
            w.boolean(false);
            w.boolean(false); // FastPathHint
            write_synthetic_osgb(p, 91u, 0u, w.data());
        };

        // 1. DXT1 8x8 with 4 mips: 8x8 (32 B), 4x4 (8 B), 2x2 (8 B), 1x1 (8 B) -> total 56 B.
        std::vector<std::uint8_t> dxt1;
        auto push = [&](const auto& arr) { dxt1.insert(dxt1.end(), arr.begin(), arr.end()); };
        const auto m0_b00 = make_dxt1_block(0xA0u, 0x01u, 0x02u, 0x03u, 0x04u);
        const auto m0_b10 = make_dxt1_block(0xA1u, 0x11u, 0x12u, 0x13u, 0x14u);
        const auto m0_b01 = make_dxt1_block(0xB0u, 0x21u, 0x22u, 0x23u, 0x24u);
        const auto m0_b11 = make_dxt1_block(0xB1u, 0x31u, 0x32u, 0x33u, 0x34u);
        const auto m1_b00 = make_dxt1_block(0xC0u, 0x41u, 0x42u, 0x43u, 0x44u);
        const auto m2_b00 = make_dxt1_block(0xD0u, 0x51u, 0x52u, 0x53u, 0x54u); // 2x2: swap 0<->1
        const auto m3_b00 = make_dxt1_block(0xE0u, 0x61u, 0x62u, 0x63u, 0x64u); // 1x1: no-op
        push(m0_b00);
        push(m0_b10);
        push(m0_b01);
        push(m0_b11);
        push(m1_b00);
        push(m2_b00);
        push(m3_b00);
        const std::vector<std::uint32_t> dxt1_mips = {32u, 40u, 48u};

        const fs::path dxt1_bl = temp.path / "dxt1_bl.osgb";
        const fs::path dxt1_tl = temp.path / "dxt1_tl.osgb";
        write_single_img(dxt1_bl, 8, 8, 0x83F0, dxt1, dxt1_mips, 0);
        write_single_img(dxt1_tl, 8, 8, 0x83F0, dxt1, dxt1_mips, 1);

        const auto r1_bl = mesh::read_osgb_tile(dxt1_bl);
        const auto r1_tl = mesh::read_osgb_tile(dxt1_tl);
        ASSERT_TRUE(r1_bl.has_value()) << r1_bl.error();
        ASSERT_TRUE(r1_tl.has_value()) << r1_tl.error();
        EXPECT_EQ(r1_tl->textures[0].bytes, dxt1); // TOP_LEFT untouched

        const auto& b1 = r1_bl->textures[0].bytes;
        ASSERT_EQ(b1.size(), 56u);
        auto expect_bytes = [&](const std::size_t off, const auto& expected) {
            for (std::size_t i = 0; i < expected.size(); ++i) {
                EXPECT_EQ(b1[off + i], expected[i]) << "offset=" << (off + i);
            }
        };
        // Block row 1 moved to row 0 with color index rows reversed.
        expect_bytes(0u, make_dxt1_block(0xB0u, 0x24u, 0x23u, 0x22u, 0x21u));
        expect_bytes(8u, make_dxt1_block(0xB1u, 0x34u, 0x33u, 0x32u, 0x31u));
        expect_bytes(16u, make_dxt1_block(0xA0u, 0x04u, 0x03u, 0x02u, 0x01u));
        expect_bytes(24u, make_dxt1_block(0xA1u, 0x14u, 0x13u, 0x12u, 0x11u));
        expect_bytes(32u, make_dxt1_block(0xC0u, 0x44u, 0x43u, 0x42u, 0x41u)); // 4x4
        expect_bytes(40u, make_dxt1_block(0xD0u, 0x52u, 0x51u, 0x53u, 0x54u)); // 2x2: swap 0<->1 only
        expect_bytes(48u, make_dxt1_block(0xE0u, 0x61u, 0x62u, 0x63u, 0x64u)); // 1x1: no-op

        // 2. DXT5 8x8 (2x2 blocks, 64 B): verifies block row swap + 48-bit alpha row flip + color flip.
        std::vector<std::uint8_t> dxt5;
        auto push5 = [&](const auto& arr) { dxt5.insert(dxt5.end(), arr.begin(), arr.end()); };
        const std::array<std::uint16_t, 4> a0 = {0x123u, 0x456u, 0x789u, 0xABCu};
        const std::array<std::uint16_t, 4> a1 = {0x0F1u, 0x0E2u, 0x0D3u, 0x0C4u};
        const std::array<std::uint16_t, 4> a2 = {0x111u, 0x222u, 0x333u, 0x444u};
        const std::array<std::uint16_t, 4> a3 = {0x555u, 0x666u, 0x777u, 0x888u};
        push5(make_dxt5_block(0x10u, a0, {0x01u, 0x02u, 0x03u, 0x04u}));
        push5(make_dxt5_block(0x11u, a1, {0x11u, 0x12u, 0x13u, 0x14u}));
        push5(make_dxt5_block(0x20u, a2, {0x21u, 0x22u, 0x23u, 0x24u}));
        push5(make_dxt5_block(0x21u, a3, {0x31u, 0x32u, 0x33u, 0x34u}));

        const fs::path dxt5_bl = temp.path / "dxt5_bl.osgb";
        const fs::path dxt5_tl = temp.path / "dxt5_tl.osgb";
        write_single_img(dxt5_bl, 8, 8, 0x83F3, dxt5, {}, 0);
        write_single_img(dxt5_tl, 8, 8, 0x83F3, dxt5, {}, 1);

        const auto r5_bl = mesh::read_osgb_tile(dxt5_bl);
        const auto r5_tl = mesh::read_osgb_tile(dxt5_tl);
        ASSERT_TRUE(r5_bl.has_value()) << r5_bl.error();
        ASSERT_TRUE(r5_tl.has_value()) << r5_tl.error();
        EXPECT_EQ(r5_tl->textures[0].bytes, dxt5); // TOP_LEFT untouched

        const auto& b5 = r5_bl->textures[0].bytes;
        ASSERT_EQ(b5.size(), 64u);
        auto expect5 = [&](const std::size_t off, const auto& expected) {
            for (std::size_t i = 0; i < expected.size(); ++i) {
                EXPECT_EQ(b5[off + i], expected[i]) << "offset=" << (off + i);
            }
        };
        expect5(0u, make_dxt5_block(0x20u, {0x444u, 0x333u, 0x222u, 0x111u}, {0x24u, 0x23u, 0x22u, 0x21u}));
        expect5(16u, make_dxt5_block(0x21u, {0x888u, 0x777u, 0x666u, 0x555u}, {0x34u, 0x33u, 0x32u, 0x31u}));
        expect5(32u, make_dxt5_block(0x10u, {0xABCu, 0x789u, 0x456u, 0x123u}, {0x04u, 0x03u, 0x02u, 0x01u}));
        expect5(48u, make_dxt5_block(0x11u, {0x0C4u, 0x0D3u, 0x0E2u, 0x0F1u}, {0x14u, 0x13u, 0x12u, 0x11u}));
    }

    TEST(OsgbReaderTest, DecodesBottomLeftDxtWithNonBlockAlignedMipChainToRgba8) {
        ScopedTempDir temp("osgb_dxt_unaligned_mip");

        auto make_dxt1_2color = [](const std::uint16_t c0,
                                   const std::uint16_t c1,
                                   const std::array<std::uint8_t, 4>& rows) -> std::array<std::uint8_t, 8> {
            return {
                static_cast<std::uint8_t>(c0 & 0xFFu),
                static_cast<std::uint8_t>((c0 >> 8u) & 0xFFu),
                static_cast<std::uint8_t>(c1 & 0xFFu),
                static_cast<std::uint8_t>((c1 >> 8u) & 0xFFu),
                rows[0], rows[1], rows[2], rows[3],
            };
        };
        auto make_dxt5_solid = [](const std::uint8_t a0,
                                  const std::uint8_t a1,
                                  const std::array<std::uint8_t, 4>& a_idx,
                                  const std::uint16_t c0,
                                  const std::uint16_t c1,
                                  const std::array<std::uint8_t, 4>& c_rows) -> std::array<std::uint8_t, 16> {
            std::uint64_t abits = 0u;
            for (std::uint32_t ly = 0u; ly < 4u; ++ly) {
                for (std::uint32_t lx = 0u; lx < 4u; ++lx) {
                    abits |= static_cast<std::uint64_t>(a_idx[ly] & 0x7u) << ((ly * 4u + lx) * 3u);
                }
            }
            return {
                a0, a1,
                static_cast<std::uint8_t>((abits >> 0u) & 0xFFu),
                static_cast<std::uint8_t>((abits >> 8u) & 0xFFu),
                static_cast<std::uint8_t>((abits >> 16u) & 0xFFu),
                static_cast<std::uint8_t>((abits >> 24u) & 0xFFu),
                static_cast<std::uint8_t>((abits >> 32u) & 0xFFu),
                static_cast<std::uint8_t>((abits >> 40u) & 0xFFu),
                static_cast<std::uint8_t>(c0 & 0xFFu),
                static_cast<std::uint8_t>((c0 >> 8u) & 0xFFu),
                static_cast<std::uint8_t>(c1 & 0xFFu),
                static_cast<std::uint8_t>((c1 >> 8u) & 0xFFu),
                c_rows[0], c_rows[1], c_rows[2], c_rows[3],
            };
        };
        auto write_single_img = [&](const fs::path& p,
                                    const std::int32_t s,
                                    const std::int32_t t,
                                    const std::int32_t fmt,
                                    const std::vector<std::uint8_t>& img_bytes,
                                    const std::vector<std::uint32_t>& mips,
                                    const std::int32_t origin) {
            SyntheticOsgWriter w(false);
            w.str("osg::Geode");
            w.pod(1u);
            w.object_fields();
            w.node_fields();
            w.boolean(true);
            w.pod(std::uint32_t{1});
            w.str("osg::Geometry");
            w.pod(2u);
            w.object_fields();
            w.write_drawable_fields_with_stateset(
                3u, 4u, 5u, 91u, "unaligned_mip.dds", s, t, fmt, fmt, img_bytes, mips, origin);
            w.pod(std::uint32_t{0});
            w.boolean(false);
            w.boolean(false);
            w.boolean(false);
            w.boolean(false);
            w.boolean(false);
            w.boolean(false);
            w.boolean(false);
            w.boolean(false);
            write_synthetic_osgb(p, 91u, 0u, w.data());
        };

        // 1. DXT1 12x12 -> 6x6 (mip_h = 6 > 4 && 6 % 4 != 0) with origin = 0 (BOTTOM_LEFT).
        std::vector<std::uint8_t> dxt1_12;
        auto push8 = [&](const auto& a) { dxt1_12.insert(dxt1_12.end(), a.begin(), a.end()); };
        // by=0: red (0xF800) / green (0x07E0), row indices: 0x00 (c0), 0x00 (c0), 0x55 (c1), 0x55 (c1)
        for (int bx = 0; bx < 3; ++bx) {
            push8(make_dxt1_2color(0xF800u, 0x07E0u, {0x00u, 0x00u, 0x55u, 0x55u}));
        }
        // by=1: cyan (0x07FF) / blue (0x001F), all index 0 (cyan)
        for (int bx = 0; bx < 3; ++bx) {
            push8(make_dxt1_2color(0x07FFu, 0x001Fu, {0x00u, 0x00u, 0x00u, 0x00u}));
        }
        // by=2: blue (0x001F) / red (0xF800), row 0..2 = c0 (blue), row 3 = c1 (red) -> c0<c1 so 1-bit alpha mode, c1=index 1 is opaque red!
        for (int bx = 0; bx < 3; ++bx) {
            push8(make_dxt1_2color(0x001Fu, 0xF800u, {0x00u, 0x00u, 0x00u, 0x55u}));
        }
        // mip 1: 6x6 (2x2 blocks = 32 B)
        for (int i = 0; i < 4; ++i) {
            push8(make_dxt1_2color(0xFFFFu, 0x0000u, {0x00u, 0x00u, 0x00u, 0x00u}));
        }
        const fs::path dxt1_path = temp.path / "dxt1_12x12_bl.osgb";
        write_single_img(dxt1_path, 12, 12, 0x83F0, dxt1_12, {72u}, 0);

        const auto r1 = mesh::read_osgb_tile(dxt1_path);
        ASSERT_TRUE(r1.has_value()) << r1.error();
        ASSERT_EQ(r1->textures.size(), 1u);
        const auto& t1 = r1->textures[0];
        EXPECT_EQ(t1.format, mesh::OsgbTextureFormat::Rgba8);
        EXPECT_EQ(t1.width, 12u);
        EXPECT_EQ(t1.height, 12u);
        ASSERT_EQ(t1.mips.size(), 1u);
        ASSERT_EQ(t1.bytes.size(), 12u * 12u * 4u);

        auto px = [](const mesh::OsgbTexturePayload& t, const std::uint32_t x, const std::uint32_t y) {
            const std::size_t off = (static_cast<std::size_t>(y) * t.width + x) * 4u;
            return glm::u8vec4(t.bytes[off], t.bytes[off + 1u], t.bytes[off + 2u], t.bytes[off + 3u]);
        };
        // After vertical flip:
        //   dst y=0  <- src y=11 (by=2, ly=3): Red (255, 0, 0, 255)
        //   dst y=1  <- src y=10 (by=2, ly=2): Blue (0, 0, 255, 255)
        //   dst y=4  <- src y=7  (by=1, ly=3): Cyan (0, 255, 255, 255)
        //   dst y=8  <- src y=3  (by=0, ly=3): Green (0, 255, 0, 255)
        //   dst y=11 <- src y=0  (by=0, ly=0): Red (255, 0, 0, 255)
        for (std::uint32_t x = 0u; x < 12u; ++x) {
            EXPECT_EQ(px(t1, x, 0u), glm::u8vec4(255u, 0u, 0u, 255u)) << "x=" << x;
            EXPECT_EQ(px(t1, x, 1u), glm::u8vec4(0u, 0u, 255u, 255u)) << "x=" << x;
            EXPECT_EQ(px(t1, x, 4u), glm::u8vec4(0u, 255u, 255u, 255u)) << "x=" << x;
            EXPECT_EQ(px(t1, x, 8u), glm::u8vec4(0u, 255u, 0u, 255u)) << "x=" << x;
            EXPECT_EQ(px(t1, x, 11u), glm::u8vec4(255u, 0u, 0u, 255u)) << "x=" << x;
        }

        // 2. DXT5 8x12 -> 4x6 (mip_h = 6 > 4 && 6 % 4 != 0) with origin = 0 (BOTTOM_LEFT).
        std::vector<std::uint8_t> dxt5_8x12;
        auto push16 = [&](const auto& a) { dxt5_8x12.insert(dxt5_8x12.end(), a.begin(), a.end()); };
        // by=0: a0=210 > a1=70, row 0 idx=0 (210), row 1..3 idx=2 ((6*210+70)/7 = 190); color=Red
        for (int bx = 0; bx < 2; ++bx) {
            push16(make_dxt5_solid(210u, 70u, {0u, 2u, 2u, 2u}, 0xF800u, 0x0000u, {0x00u, 0x00u, 0x00u, 0x00u}));
        }
        // by=1: a0=50 <= a1=200, row 0..3 idx=6 (0); color=Green
        for (int bx = 0; bx < 2; ++bx) {
            push16(make_dxt5_solid(50u, 200u, {6u, 6u, 6u, 6u}, 0x07E0u, 0x0000u, {0x00u, 0x00u, 0x00u, 0x00u}));
        }
        // by=2: a0=50 <= a1=200, row 0..2 idx=7 (255), row 3 idx=1 (200); color=Blue
        for (int bx = 0; bx < 2; ++bx) {
            push16(make_dxt5_solid(50u, 200u, {7u, 7u, 7u, 1u}, 0x001Fu, 0x0000u, {0x00u, 0x00u, 0x00u, 0x00u}));
        }
        // mip 1: 4x6 (1x2 blocks = 32 B)
        for (int i = 0; i < 2; ++i) {
            push16(make_dxt5_solid(255u, 0u, {0u, 0u, 0u, 0u}, 0xFFFFu, 0x0000u, {0x00u, 0x00u, 0x00u, 0x00u}));
        }
        const fs::path dxt5_path = temp.path / "dxt5_8x12_bl.osgb";
        write_single_img(dxt5_path, 8, 12, 0x83F3, dxt5_8x12, {96u}, 0);

        const auto r5 = mesh::read_osgb_tile(dxt5_path);
        ASSERT_TRUE(r5.has_value()) << r5.error();
        ASSERT_EQ(r5->textures.size(), 1u);
        const auto& t5 = r5->textures[0];
        EXPECT_EQ(t5.format, mesh::OsgbTextureFormat::Rgba8);
        EXPECT_EQ(t5.width, 8u);
        EXPECT_EQ(t5.height, 12u);
        ASSERT_EQ(t5.mips.size(), 1u);
        EXPECT_EQ(px(t5, 0u, 0u), glm::u8vec4(0u, 0u, 255u, 200u));
        EXPECT_EQ(px(t5, 7u, 1u), glm::u8vec4(0u, 0u, 255u, 255u));
        EXPECT_EQ(px(t5, 3u, 5u), glm::u8vec4(0u, 255u, 0u, 0u));
        EXPECT_EQ(px(t5, 0u, 10u), glm::u8vec4(255u, 0u, 0u, 190u));
        EXPECT_EQ(px(t5, 7u, 11u), glm::u8vec4(255u, 0u, 0u, 210u));

        // 3. Standard PoT 8x8 -> 4x4 -> 2x2 -> 1x1 origin = 0 DXT1 remains lossless Bc1.
        std::vector<std::uint8_t> dxt1_pot(56u, 0u);
        const fs::path dxt1_pot_path = temp.path / "dxt1_8x8_bl.osgb";
        write_single_img(dxt1_pot_path, 8, 8, 0x83F0, dxt1_pot, {32u, 40u, 48u}, 0);
        const auto r_pot = mesh::read_osgb_tile(dxt1_pot_path);
        ASSERT_TRUE(r_pot.has_value()) << r_pot.error();
        ASSERT_EQ(r_pot->textures.size(), 1u);
        EXPECT_EQ(r_pot->textures[0].format, mesh::OsgbTextureFormat::Bc1);
        EXPECT_EQ(r_pot->textures[0].mips.size(), 4u);
    }

    TEST(OsgbReaderTest, BroadcastsBindOverallSingleElementNormalAndColor) {
        ScopedTempDir temp("osgb_bind_overall");

        const std::vector<glm::vec3> verts = {{0.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}};
        const glm::vec3 single_normal{0.0f, 1.0f, 0.0f};
        const glm::u8vec4 single_color{12u, 200u, 55u, 255u};
        const std::uint32_t indices[3] = {0u, 1u, 2u};

        // 1. v112 object-serialized Array with BIND_OVERALL (1).
        {
            SyntheticOsgWriter w(true);
            w.str("osg::Geode");
            w.pod(1u);
            w.begin_bracket();
            w.object_fields();
            w.node_fields();
            w.boolean(true);
            w.pod(std::uint32_t{1});
            w.begin_bracket();
            w.str("osg::Geometry");
            w.pod(2u);
            w.begin_bracket();
            w.object_fields();
            w.boolean(false); // StateSet
            w.boolean(false); // InitialBound
            w.boolean(false); // ComputeBoundingBoxCallback
            w.boolean(false); // Shape
            w.boolean(true);
            w.boolean(false);
            w.boolean(true);
            w.boolean(false);
            w.boolean(false);
            w.boolean(false);
            w.boolean(false);
            w.pod(std::uint32_t{1});
            w.begin_bracket();
            w.pod(std::int32_t{54}); // ID_DRAWELEMENTS_UINT
            w.pod(std::int32_t{4});  // GL_TRIANGLES
            w.pod(std::uint32_t{1}); // numInstances
            w.pod(std::int32_t{3});
            w.bytes(indices, sizeof(indices));
            w.end_bracket();
            // VertexArray
            w.boolean(true);
            w.write_vec3_array_object(10u, verts);
            // NormalArray: 1-element BIND_OVERALL
            w.boolean(true);
            w.str("osg::Vec3Array");
            w.pod(11u);
            w.begin_bracket();
            w.object_fields();
            w.pod(std::int32_t{1}); // BIND_OVERALL
            w.boolean(false);
            w.boolean(false);
            w.pod(std::uint32_t{1});
            w.begin_bracket();
            w.bytes(&single_normal, sizeof(single_normal));
            w.end_bracket();
            w.end_bracket();
            // ColorArray: 1-element BIND_OVERALL Vec4ubArray
            w.boolean(true);
            w.str("osg::Vec4ubArray");
            w.pod(12u);
            w.begin_bracket();
            w.object_fields();
            w.pod(std::int32_t{1}); // BIND_OVERALL
            w.boolean(true);
            w.boolean(false);
            w.pod(std::uint32_t{1});
            w.begin_bracket();
            w.bytes(&single_color, sizeof(single_color));
            w.end_bracket();
            w.end_bracket();
            w.boolean(false); // SecondaryColorArray
            w.boolean(false); // FogCoordArray
            w.boolean(false); // TexCoordArrayList
            w.boolean(false); // VertexAttribArrayList
            w.end_bracket();  // Geometry
            w.end_bracket();  // Drawables
            w.end_bracket();  // Geode

            const fs::path p = temp.path / "bind_overall_v112.osgb";
            write_synthetic_osgb(p, 112u, 0x04u, w.data());
            const auto parsed = mesh::read_osgb_tile(p);
            ASSERT_TRUE(parsed.has_value()) << parsed.error();
            ASSERT_EQ(parsed->batches.size(), 1u);
            const auto& b = parsed->batches[0];
            EXPECT_TRUE(b.has_vertex_colors);
            ASSERT_EQ(b.normals.size(), 3u);
            ASSERT_EQ(b.colors.size(), 3u);
            for (std::size_t i = 0; i < 3u; ++i) {
                EXPECT_FLOAT_EQ(b.normals[i].x, single_normal.x);
                EXPECT_FLOAT_EQ(b.normals[i].y, single_normal.y);
                EXPECT_FLOAT_EQ(b.normals[i].z, single_normal.z);
                EXPECT_EQ(b.colors[i], single_color);
            }
        }

        // 2. v91 legacy ArrayData with BIND_OVERALL (1).
        {
            SyntheticOsgWriter w(false);
            w.str("osg::Geode");
            w.pod(1u);
            w.object_fields();
            w.node_fields();
            w.boolean(true);
            w.pod(std::uint32_t{1});
            w.str("osg::Geometry");
            w.pod(2u);
            w.object_fields();
            w.boolean(false);
            w.boolean(false);
            w.boolean(false);
            w.boolean(false);
            w.boolean(true);
            w.boolean(false);
            w.boolean(true);
            w.boolean(false);
            w.boolean(false);
            w.boolean(false);
            w.boolean(false);
            w.pod(std::uint32_t{1});
            w.pod(std::int32_t{54});
            w.pod(std::int32_t{4});
            w.pod(std::int32_t{3});
            w.bytes(indices, sizeof(indices));
            // VertexData
            w.boolean(true);
            w.boolean(true);
            w.pod(1u);
            w.pod(std::int32_t{16}); // ID_VEC3_ARRAY
            w.pod(std::int32_t{3});
            w.bytes(verts.data(), verts.size() * sizeof(glm::vec3));
            w.boolean(false);
            w.pod(std::int32_t{4}); // BIND_PER_VERTEX
            w.pod(std::int32_t{0});
            // NormalData: 1-element BIND_OVERALL
            w.boolean(true);
            w.boolean(true);
            w.pod(2u);
            w.pod(std::int32_t{16}); // ID_VEC3_ARRAY
            w.pod(std::int32_t{1});
            w.bytes(&single_normal, sizeof(single_normal));
            w.boolean(false);
            w.pod(std::int32_t{1}); // BIND_OVERALL
            w.pod(std::int32_t{0});
            // ColorData: 1-element BIND_OVERALL Vec4ubArray
            w.boolean(true);
            w.boolean(true);
            w.pod(3u);
            w.pod(std::int32_t{11}); // ID_VEC4UB_ARRAY
            w.pod(std::int32_t{1});
            w.bytes(&single_color, sizeof(single_color));
            w.boolean(false);
            w.pod(std::int32_t{1}); // BIND_OVERALL
            w.pod(std::int32_t{1});
            w.boolean(false); // SecondaryColorData
            w.boolean(false); // FogCoordData
            w.boolean(false); // TexCoordData
            w.boolean(false); // VertexAttribData
            w.boolean(false); // FastPathHint

            const fs::path p = temp.path / "bind_overall_v91.osgb";
            write_synthetic_osgb(p, 91u, 0u, w.data());
            const auto parsed = mesh::read_osgb_tile(p);
            ASSERT_TRUE(parsed.has_value()) << parsed.error();
            ASSERT_EQ(parsed->batches.size(), 1u);
            const auto& b = parsed->batches[0];
            EXPECT_TRUE(b.has_vertex_colors);
            ASSERT_EQ(b.normals.size(), 3u);
            ASSERT_EQ(b.colors.size(), 3u);
            for (std::size_t i = 0; i < 3u; ++i) {
                EXPECT_FLOAT_EQ(b.normals[i].x, single_normal.x);
                EXPECT_FLOAT_EQ(b.normals[i].y, single_normal.y);
                EXPECT_FLOAT_EQ(b.normals[i].z, single_normal.z);
                EXPECT_EQ(b.colors[i], single_color);
            }
        }
    }

    TEST(OsgbReaderTest, ReplaysInstancedGeodeAcrossMatrixTransformsAndRejectsTypeMismatch) {
        ScopedTempDir temp("osgb_instancing");

        auto write_translation = [](SyntheticOsgWriter& w, const glm::dvec3& t) {
            const double mat[16] = {
                1.0, 0.0, 0.0, 0.0,
                0.0, 1.0, 0.0, 0.0,
                0.0, 0.0, 1.0, 0.0,
                t.x, t.y, t.z, 1.0,
            };
            w.bytes(mat, sizeof(mat));
        };

        // 1. Group -> [MatrixTransform(10, 20, 30) -> Geode(id=20), MatrixTransform(-5, 15, 0) -> Geode(id=20)]
        SyntheticOsgWriter w(false);
        w.str("osg::Group");
        w.pod(1u);
        w.object_fields();
        w.node_fields();
        w.boolean(true);
        w.pod(std::uint32_t{2});

        // Child 0: defines Geode id=20 with Geometry id=21
        w.str("osg::MatrixTransform");
        w.pod(10u);
        w.object_fields();
        w.node_fields();
        w.boolean(true);
        w.pod(std::uint32_t{1});
        w.str("osg::Geode");
        w.pod(20u);
        w.object_fields();
        w.node_fields();
        w.boolean(true);
        w.pod(std::uint32_t{1});
        w.str("osg::Geometry");
        w.pod(21u);
        w.object_fields();
        w.boolean(false); // StateSet
        w.boolean(false); // InitialBound
        w.boolean(false); // ComputeBoundingBoxCallback
        w.boolean(false); // Shape
        w.boolean(true);
        w.boolean(false);
        w.boolean(true);
        w.boolean(false);
        w.boolean(false);
        w.boolean(false);
        w.boolean(false);
        w.pod(std::uint32_t{1});
        w.pod(std::int32_t{54});
        w.pod(std::int32_t{4});
        w.pod(std::int32_t{3});
        const std::uint32_t idx[3] = {0u, 1u, 2u};
        w.bytes(idx, sizeof(idx));
        w.boolean(true); // VertexData
        w.boolean(true);
        w.pod(1u);               // legacy array id=1 (separate from object id=1)
        w.pod(std::int32_t{16}); // ID_VEC3_ARRAY
        w.pod(std::int32_t{3});
        const glm::vec3 verts[3] = {{0.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}};
        w.bytes(verts, sizeof(verts));
        w.boolean(false);
        w.pod(std::int32_t{4});
        w.pod(std::int32_t{0});
        w.boolean(false); // NormalData
        w.boolean(false); // ColorData
        w.boolean(false); // SecondaryColorData
        w.boolean(false); // FogCoordData
        w.boolean(false); // TexCoordData
        w.boolean(false); // VertexAttribData
        w.boolean(false); // FastPathHint
        w.pod(std::int32_t{0});
        write_translation(w, {10.0, 20.0, 30.0});

        // Child 1: references existing Geode id=20
        w.str("osg::MatrixTransform");
        w.pod(11u);
        w.object_fields();
        w.node_fields();
        w.boolean(true);
        w.pod(std::uint32_t{1});
        w.str("osg::Geode");
        w.pod(20u);
        w.pod(std::int32_t{0});
        write_translation(w, {-5.0, 15.0, 0.0});

        const fs::path inst_path = temp.path / "instanced_geode.osgb";
        write_synthetic_osgb(inst_path, 91u, 0u, w.data());
        const auto parsed = mesh::read_osgb_tile(inst_path);
        ASSERT_TRUE(parsed.has_value()) << parsed.error();
        ASSERT_EQ(parsed->batches.size(), 2u);
        EXPECT_DOUBLE_EQ(parsed->batches[0].local_origin.x, 10.0);
        EXPECT_DOUBLE_EQ(parsed->batches[0].local_origin.y, 20.0);
        EXPECT_DOUBLE_EQ(parsed->batches[0].local_origin.z, 30.0);
        EXPECT_DOUBLE_EQ(parsed->batches[1].local_origin.x, -5.0);
        EXPECT_DOUBLE_EQ(parsed->batches[1].local_origin.y, 15.0);
        EXPECT_DOUBLE_EQ(parsed->batches[1].local_origin.z, 0.0);
        EXPECT_TRUE(parsed->has_bounds);
        EXPECT_DOUBLE_EQ(parsed->world_aabb_min.x, -5.0);
        EXPECT_DOUBLE_EQ(parsed->world_aabb_max.x, 11.0);
        EXPECT_DOUBLE_EQ(parsed->world_aabb_min.z, 0.0);
        EXPECT_DOUBLE_EQ(parsed->world_aabb_max.z, 30.0);

        // 2. Cross-slot UniqueID mismatch: Image id=5 later referenced as osg::Group id=5 -> unexpected.
        SyntheticOsgWriter bad(false);
        bad.str("osg::Group");
        bad.pod(1u);
        bad.object_fields();
        bad.node_fields();
        bad.boolean(true);
        bad.pod(std::uint32_t{2});
        bad.str("osg::Geode");
        bad.pod(2u);
        bad.object_fields();
        bad.node_fields();
        bad.boolean(true);
        bad.pod(std::uint32_t{1});
        bad.str("osg::Geometry");
        bad.pod(3u);
        bad.object_fields();
        bad.write_drawable_fields_with_stateset(
            4u, 6u, 5u, 91u, "img.dxt5", 4, 4, 0x83F3, 0x83F3, std::vector<std::uint8_t>(16u, 0u), {}, 1);
        bad.pod(std::uint32_t{0});
        bad.boolean(false);
        bad.boolean(false);
        bad.boolean(false);
        bad.boolean(false);
        bad.boolean(false);
        bad.boolean(false);
        bad.boolean(false);
        bad.boolean(false);
        // Cross-slot reference to Image id=5 as osg::Group
        bad.str("osg::Group");
        bad.pod(5u);

        const fs::path mismatch_path = temp.path / "uid_mismatch.osgb";
        write_synthetic_osgb(mismatch_path, 91u, 0u, bad.data());
        EXPECT_FALSE(mesh::read_osgb_tile(mismatch_path).has_value());
    }

    TEST(OsgbReaderTest, RejectsDrawArraysSignedOverflowAndExcessiveCumulativeIndices) {
        ScopedTempDir temp("osgb_index_budget");

        auto write_geode_with_draw_arrays = [&](const fs::path& path,
                                                const std::vector<std::pair<std::int32_t, std::int32_t>>& ranges) {
            SyntheticOsgWriter w(false);
            w.str("osg::Geode");
            w.pod(1u);
            w.object_fields();
            w.node_fields();
            w.boolean(true);
            w.pod(std::uint32_t{1});
            w.str("osg::Geometry");
            w.pod(2u);
            w.object_fields();
            w.boolean(false); // StateSet
            w.boolean(false); // InitialBound
            w.boolean(false); // ComputeBoundingBoxCallback
            w.boolean(false); // Shape
            w.boolean(true);
            w.boolean(false);
            w.boolean(true);
            w.boolean(false);
            w.boolean(false);
            w.boolean(false);
            w.boolean(false);
            w.pod(static_cast<std::uint32_t>(ranges.size()));
            for (const auto& [first, count] : ranges) {
                w.pod(std::int32_t{50}); // ID_DRAWARRAYS
                w.pod(std::int32_t{4});  // GL_TRIANGLES
                w.pod(first);
                w.pod(count);
            }
            w.boolean(false);
            w.boolean(false);
            w.boolean(false);
            w.boolean(false);
            w.boolean(false);
            w.boolean(false);
            w.boolean(false);
            w.boolean(false); // FastPathHint
            write_synthetic_osgb(path, 91u, 0u, w.data());
        };

        // 1. Signed int32 overflow in DrawArrays (INT32_MAX + 3 would be UB if computed as int32).
        const fs::path overflow_path = temp.path / "drawarrays_overflow.osgb";
        write_geode_with_draw_arrays(overflow_path, {{std::numeric_limits<std::int32_t>::max(), 4}});
        EXPECT_FALSE(mesh::read_osgb_tile(overflow_path).has_value());

        // 2. Cumulative index budget exceeded (65 * 999,999 = 64,999,935 > 64,000,000).
        const fs::path budget_path = temp.path / "drawarrays_budget.osgb";
        std::vector<std::pair<std::int32_t, std::int32_t>> many(65u, {0, 999999});
        write_geode_with_draw_arrays(budget_path, many);
        EXPECT_FALSE(mesh::read_osgb_tile(budget_path).has_value());
    }

    TEST(OsgbReaderTest, RejectsNestedUniqueIdSelfCollisionWithoutThrowing) {
        ScopedTempDir temp("osgb_self_collision");

        // Geometry id=2 embeds a StateSet reusing the SAME UniqueID=2.
        // ParsingInProgress must reject the collision cleanly with std::unexpected (no std::bad_variant_access).
        SyntheticOsgWriter w(false);
        w.str("osg::Geode");
        w.pod(1u);
        w.object_fields();
        w.node_fields();
        w.boolean(true);
        w.pod(std::uint32_t{1});
        w.str("osg::Geometry");
        w.pod(2u);
        w.object_fields();
        w.write_drawable_fields_with_stateset(
            2u, 4u, 5u, 91u, "collide.dxt5", 4, 4, 0x83F3, 0x83F3, std::vector<std::uint8_t>(16u, 0u), {}, 1);
        w.pod(std::uint32_t{0}); // PrimitiveSetList
        w.boolean(false);
        w.boolean(false);
        w.boolean(false);
        w.boolean(false);
        w.boolean(false);
        w.boolean(false);
        w.boolean(false);
        w.boolean(false); // FastPathHint

        const fs::path collide_path = temp.path / "self_collision.osgb";
        write_synthetic_osgb(collide_path, 91u, 0u, w.data());

        std::expected<mesh::OsgbParsedTile, std::string> res;
        EXPECT_NO_THROW(res = mesh::read_osgb_tile(collide_path));
        EXPECT_FALSE(res.has_value());
    }

#ifdef GSPLAT_ENABLE_GUI

    namespace gui = geosun::splat::gui;

    gui::CameraEntry make_camera_entry(
        const glm::vec3& pos,
        const glm::mat3& r_c2w,
        const int width,
        const int height,
        const float fx,
        const float fy,
        const float cx,
        const float cy,
        const geosun::splat::core::CameraModelType model_type = geosun::splat::core::CameraModelType::PINHOLE) {
        gui::CameraEntry e;
        e.width = width;
        e.height = height;
        e.fx = fx;
        e.fy = fy;
        e.cx = cx;
        e.cy = cy;
        e.model_type = model_type;
        e.world_pos = pos;
        e.cam_to_world_rot = glm::normalize(glm::quat_cast(r_c2w));
        constexpr float kPi = 3.14159265358979323846f;
        e.vfov_deg = 2.0f * std::atan(0.5f * static_cast<float>(height) / std::max(fy, 1e-3f)) * (180.0f / kPi);
        const glm::mat3 r_w2c = glm::transpose(r_c2w);
        e.r_w2c = {
            r_w2c[0][0], r_w2c[1][0], r_w2c[2][0],
            r_w2c[0][1], r_w2c[1][1], r_w2c[2][1],
            r_w2c[0][2], r_w2c[1][2], r_w2c[2][2],
        };
        const glm::vec3 t = -(r_w2c * pos);
        e.t_w2c = {t.x, t.y, t.z};
        return e;
    }

    void snap_nav_to_camera(gui::NavCamera& nav, const gui::CameraEntry& cam) {
        nav.jumpToCamera(cam, 0, true);
        nav.update(1.0f);
    }

    TEST(MeshViewProjectionTest, MatchesNavCameraAndReversedZAtLargeCoordinates) {
        constexpr int kW = 1280;
        constexpr int kH = 720;

        gui::NavCamera nav;
        nav.setVfovDeg(58.0f);
        nav.frameBounds(glm::vec3(-10.0f, -5.0f, -8.0f), glm::vec3(12.0f, 7.0f, 9.0f));

        const gui::MeshCameraParams cam = gui::compute_mesh_camera_params(
            nav, nullptr, gui::ViewportLensMode::Pinhole, glm::dvec3(0.0), 30.0f, kW, kH);
        EXPECT_FALSE(cam.forced_perspective_fallback);
        EXPECT_GE(cam.near_z, 0.01f);
        EXPECT_LE(cam.near_z, 0.5f);

        // Compare clip-matrix projection against NavCamera::projectWorldPoint across off-axis points.
        const glm::mat4 clip_ident = gui::build_tile_clip_matrix(cam, glm::dmat4(1.0));
        const glm::dmat4 non_ident_xform =
            glm::translate(glm::dmat4(1.0), glm::dvec3(3.25, -2.5, 4.75));
        const glm::mat4 clip_xform = gui::build_tile_clip_matrix(cam, non_ident_xform);

        const std::vector<glm::vec3> world_pts = {
            {0.0f, 0.0f, 0.0f},
            {5.0f, -2.0f, 3.0f},
            {-6.0f, 4.0f, -3.5f},
            {2.5f, 3.5f, 6.0f},
            {-4.0f, -3.0f, 5.0f},
        };
        int projected_count = 0;
        for (const glm::vec3& wp : world_pts) {
            ImVec2 nav_px{};
            if (!nav.projectWorldPoint(wp, ImVec2(0.0f, 0.0f), ImVec2(static_cast<float>(kW), static_cast<float>(kH)), nav_px)) {
                continue;
            }
            ++projected_count;

            const glm::vec4 c0 = clip_ident * glm::vec4(wp, 1.0f);
            ASSERT_GT(c0.w, 0.0f);
            const float u0 = ((c0.x / c0.w) + 1.0f) * 0.5f * static_cast<float>(kW);
            const float v0 = (1.0f - (c0.y / c0.w)) * 0.5f * static_cast<float>(kH);
            EXPECT_NEAR(u0, nav_px.x, 1e-4f);
            EXPECT_NEAR(v0, nav_px.y, 1e-4f);

            const glm::vec3 local_pt = glm::vec3(glm::dvec3(wp) - glm::dvec3(3.25, -2.5, 4.75));
            const glm::vec4 c1 = clip_xform * glm::vec4(local_pt, 1.0f);
            ASSERT_GT(c1.w, 0.0f);
            const float u1 = ((c1.x / c1.w) + 1.0f) * 0.5f * static_cast<float>(kW);
            const float v1 = (1.0f - (c1.y / c1.w)) * 0.5f * static_cast<float>(kH);
            EXPECT_NEAR(u1, nav_px.x, 1e-4f);
            EXPECT_NEAR(v1, nav_px.y, 1e-4f);
        }
        EXPECT_EQ(projected_count, static_cast<int>(world_pts.size()));

        // Near plane clamping checks.
        const gui::MeshCameraParams cam_large_diag = gui::compute_mesh_camera_params(
            nav, nullptr, gui::ViewportLensMode::Pinhole, glm::dvec3(0.0), 100000.0f, kW, kH);
        EXPECT_FLOAT_EQ(cam_large_diag.near_z, 0.5f);

        const gui::MeshCameraParams cam_small_diag = gui::compute_mesh_camera_params(
            nav, nullptr, gui::ViewportLensMode::Pinhole, glm::dvec3(0.0), 10.0f, kW, kH);
        EXPECT_FLOAT_EQ(cam_small_diag.near_z, 0.01f);

        gui::NavCamera close_nav;
        close_nav.frameBounds(glm::vec3(-1.0f), glm::vec3(1.0f));
        ASSERT_LT(close_nav.orbitDistance(), 5.0f);
        const gui::MeshCameraParams cam_close = gui::compute_mesh_camera_params(
            close_nav, nullptr, gui::ViewportLensMode::Pinhole, glm::dvec3(0.0), 2000.0f, kW, kH);
        EXPECT_LE(cam_close.near_z, 0.05f);
        EXPECT_GE(cam_close.near_z, 0.01f);

        // MatchCamera with asymmetric PINHOLE intrinsics + uniform scale.
        const float src_w = 1920.0f;
        const float src_h = 1080.0f;
        const gui::CameraEntry pinhole_cam = make_camera_entry(
            glm::vec3(0.0f),
            glm::mat3(1.0f),
            1920,
            1080,
            1100.0f,
            1050.0f,
            0.62f * src_w,
            0.41f * src_h,
            geosun::splat::core::CameraModelType::PINHOLE);
        snap_nav_to_camera(nav, pinhole_cam);
        const gui::MeshCameraParams matched = gui::compute_mesh_camera_params(
            nav, &pinhole_cam, gui::ViewportLensMode::MatchCamera, glm::dvec3(0.0), 1000.0f, 1000, 900);
        EXPECT_FALSE(matched.forced_perspective_fallback);
        const float s = std::min(1000.0f / src_w, 900.0f / src_h);
        const float exp_fx = pinhole_cam.fx * s;
        const float exp_fy = pinhole_cam.fy * s;
        const float exp_cx = 0.5f * 1000.0f + (pinhole_cam.cx - 0.5f * src_w) * s;
        const float exp_cy = 0.5f * 900.0f + (pinhole_cam.cy - 0.5f * src_h) * s;
        EXPECT_NEAR(matched.fx, exp_fx, 1e-4f);
        EXPECT_NEAR(matched.fy, exp_fy, 1e-4f);
        EXPECT_NEAR(matched.cx, exp_cx, 1e-4f);
        EXPECT_NEAR(matched.cy, exp_cy, 1e-4f);

        const glm::mat4 matched_clip = gui::build_tile_clip_matrix(matched, glm::dmat4(1.0));
        const glm::vec4 cp = matched_clip * glm::vec4(1.5f, -0.8f, 5.0f, 1.0f);
        const float u_m = ((cp.x / cp.w) + 1.0f) * 0.5f * 1000.0f;
        const float v_m = (1.0f - (cp.y / cp.w)) * 0.5f * 900.0f;
        EXPECT_NEAR(u_m, exp_fx * (1.5f / 5.0f) + exp_cx, 1e-4f);
        EXPECT_NEAR(v_m, exp_fy * (-0.8f / 5.0f) + exp_cy, 1e-4f);

        // Fisheye / Equirectangular modes force perspective fallback.
        const gui::MeshCameraParams fish_mode = gui::compute_mesh_camera_params(
            nav, &pinhole_cam, gui::ViewportLensMode::Fisheye, glm::dvec3(0.0), 1000.0f, kW, kH);
        EXPECT_TRUE(fish_mode.forced_perspective_fallback);
        const gui::MeshCameraParams eq_mode = gui::compute_mesh_camera_params(
            nav, &pinhole_cam, gui::ViewportLensMode::Equirectangular, glm::dvec3(0.0), 1000.0f, kW, kH);
        EXPECT_TRUE(eq_mode.forced_perspective_fallback);

        const gui::CameraEntry fisheye_cam = make_camera_entry(
            glm::vec3(0.0f),
            glm::mat3(1.0f),
            1920,
            1080,
            900.0f,
            900.0f,
            960.0f,
            540.0f,
            geosun::splat::core::CameraModelType::FISHEYE);
        const gui::MeshCameraParams match_fish = gui::compute_mesh_camera_params(
            nav, &fisheye_cam, gui::ViewportLensMode::MatchCamera, glm::dvec3(0.0), 1000.0f, kW, kH);
        EXPECT_TRUE(match_fish.forced_perspective_fallback);

        // Reversed-Z infinite far checks.
        const glm::mat4 identity_clip = gui::build_tile_clip_matrix(matched, glm::dmat4(1.0));
        auto z_ndc_at = [&](const float z_cam) {
            const glm::vec4 c = identity_clip * glm::vec4(0.0f, 0.0f, z_cam, 1.0f);
            return c.z / c.w;
        };
        EXPECT_NEAR(z_ndc_at(matched.near_z), 1.0f, 1e-5f);
        EXPECT_GT(z_ndc_at(10.0f), z_ndc_at(100.0f));
        EXPECT_GT(z_ndc_at(100.0f), z_ndc_at(10000.0f));
        EXPECT_GT(z_ndc_at(10000.0f), 0.0f);

        // Frustum extraction & sphere culling checks (camera at origin looking +Z).
        const gui::FrustumPlanes frustum = gui::extract_frustum_planes(matched);
        EXPECT_TRUE(gui::sphere_in_frustum(frustum, matched, glm::dvec3(0.0, 0.0, 20.0), 1.0));
        EXPECT_FALSE(gui::sphere_in_frustum(frustum, matched, glm::dvec3(0.0, 0.0, -10.0), 1.0));
        EXPECT_FALSE(gui::sphere_in_frustum(frustum, matched, glm::dvec3(50.0, 0.0, 10.0), 1.0));
        EXPECT_TRUE(gui::sphere_in_frustum(frustum, matched, glm::dvec3(0.0, 0.0, -0.5), 1.0));

        // Double-precision UTM origin check.
        const glm::dvec3 utm_origin(500000.0, 3500000.0, 120.0);
        const glm::dvec3 vert_offset(0.123, -0.456, 0.789);
        gui::NavCamera utm_nav;
        utm_nav.setVfovDeg(60.0f);
        utm_nav.frameBounds(glm::vec3(-20.0f), glm::vec3(20.0f));
        const gui::MeshCameraParams utm_cam = gui::compute_mesh_camera_params(
            utm_nav, nullptr, gui::ViewportLensMode::Pinhole, utm_origin, 500.0f, kW, kH);
        const glm::dmat4 tile_utm = glm::translate(glm::dmat4(1.0), utm_origin);
        const glm::mat4 tile_cam_mat = gui::build_tile_cam_matrix(utm_cam, tile_utm);
        const glm::vec3 got_cam_pt = glm::vec3(tile_cam_mat * glm::vec4(glm::vec3(vert_offset), 1.0f));

        const glm::dvec3 rel = (utm_origin + vert_offset) - utm_cam.cam_world;
        const glm::dvec3 exp_cam_pt(
            utm_cam.r_w2c[0] * rel.x + utm_cam.r_w2c[1] * rel.y + utm_cam.r_w2c[2] * rel.z,
            utm_cam.r_w2c[3] * rel.x + utm_cam.r_w2c[4] * rel.y + utm_cam.r_w2c[5] * rel.z,
            utm_cam.r_w2c[6] * rel.x + utm_cam.r_w2c[7] * rel.y + utm_cam.r_w2c[8] * rel.z);
        EXPECT_LT(glm::length(glm::dvec3(got_cam_pt) - exp_cam_pt), 1e-4);
    }

    class MockGpuTileUploader final : public gui::IGpuTileUploader {
    public:
        std::size_t bytes_per_tile = 1024u;
        std::size_t upload_count = 0u;
        std::size_t upload_attempts = 0u;
        std::size_t release_count = 0u;
        std::size_t fail_on_attempt = 0u;
        std::unordered_map<gui::GpuTileHandle, std::size_t> live_handles;
        std::unordered_map<gui::GpuTileHandle, glm::dvec3> handle_center;

        std::expected<gui::GpuTileHandle, std::string> upload_tile(
            mesh::OsgbParsedTile&& tile,
            std::size_t& out_gpu_bytes) override {
            ++upload_attempts;
            if (fail_on_attempt != 0u && upload_attempts == fail_on_attempt) {
                return std::unexpected("simulated upload failure");
            }
            const gui::GpuTileHandle h = next_handle_++;
            out_gpu_bytes = bytes_per_tile;
            live_handles.emplace(h, bytes_per_tile);
            if (tile.has_bounds) {
                handle_center.emplace(h, 0.5 * (tile.world_aabb_min + tile.world_aabb_max));
            }
            ++upload_count;
            return h;
        }

        void release_tile(const gui::GpuTileHandle handle) override {
            const auto it = live_handles.find(handle);
            if (it != live_handles.end()) {
                live_handles.erase(it);
                ++release_count;
            }
        }

        [[nodiscard]] std::size_t live_bytes() const noexcept {
            std::size_t sum = 0u;
            for (const auto& [h, b] : live_handles) {
                (void)h;
                sum += b;
            }
            return sum;
        }

    private:
        gui::GpuTileHandle next_handle_ = 1u;
    };

    void write_streamer_test_osgb_tree(
        const fs::path& osgb_dir,
        const fs::path& store_dir,
        const std::vector<glm::dvec3>& root_centers,
        const bool include_children_on_first_root,
        const float switch_px = 400.0f) {
        auto make_quad = [](const glm::dvec3& origin, const std::int32_t page) {
            mesh::TriangleMesh m;
            m.vertices = {
                {static_cast<float>(origin.x - 1.0), static_cast<float>(origin.y - 1.0), static_cast<float>(origin.z)},
                {static_cast<float>(origin.x + 1.0), static_cast<float>(origin.y - 1.0), static_cast<float>(origin.z)},
                {static_cast<float>(origin.x + 1.0), static_cast<float>(origin.y + 1.0), static_cast<float>(origin.z)},
                {static_cast<float>(origin.x - 1.0), static_cast<float>(origin.y + 1.0), static_cast<float>(origin.z)},
            };
            m.normals = {{0.0f, 0.0f, 1.0f}, {0.0f, 0.0f, 1.0f}, {0.0f, 0.0f, 1.0f}, {0.0f, 0.0f, 1.0f}};
            m.uvs = {{0.0f, 0.0f}, {1.0f, 0.0f}, {1.0f, 1.0f}, {0.0f, 1.0f}};
            m.faces = {{0u, 1u, 2u}, {0u, 2u, 3u}};
            m.face_page = {page, page};
            return m;
        };

        mesh::HlodTree tree;
        tree.leaf_size_m = 4.0f;
        tree.macro_tile_size_m = 8.0f;
        tree.max_depth = include_children_on_first_root ? 1 : 0;

        std::size_t node_count = 0u;
        for (std::size_t ri = 0u; ri < root_centers.size(); ++ri) {
            mesh::HlodNode root;
            root.id = "Tile_+00" + std::to_string(ri) + "_+000";
            root.level = 0;
            root.local_origin = root_centers[ri];
            root.sphere_center = root_centers[ri];
            root.sphere_radius = 4.0;
            root.switch_px = switch_px;
            root.mesh = make_quad(root_centers[ri], 0);
            const int root_idx = static_cast<int>(tree.nodes.size());
            tree.macro_roots.push_back(root_idx);
            tree.nodes.push_back(std::move(root));
            ++node_count;

            if (ri == 0u && include_children_on_first_root) {
                for (int ci = 0; ci < 2; ++ci) {
                    mesh::HlodNode child;
                    child.id = "Tile_+000_+000_L1_" + std::to_string(ci);
                    child.level = 1;
                    child.local_origin = root_centers[ri] + glm::dvec3(ci == 0 ? -1.5 : 1.5, 0.0, 0.0);
                    child.sphere_center = child.local_origin;
                    child.sphere_radius = 2.0;
                    child.mesh = make_quad(child.local_origin, 0);
                    const int child_idx = static_cast<int>(tree.nodes.size());
                    tree.nodes[static_cast<std::size_t>(root_idx)].children.push_back(child_idx);
                    tree.nodes.push_back(std::move(child));
                    ++node_count;
                }
            }
        }

        auto store_res = mesh::PageStore::create(store_dir, node_count, 64u * 1024u);
        ASSERT_TRUE(store_res.has_value()) << store_res.error();
        auto store = std::move(*store_res);
        const std::vector<std::uint8_t> rgb(16u * 16u * 3u, 160u);
        for (std::size_t p = 0u; p < node_count; ++p) {
            ASSERT_TRUE(store->write_rgb_encode_jpeg(p, rgb.data(), 16, 16, 90).has_value());
        }

        mesh::OsgbWriteOptions opts;
        opts.write_metadata = false;
        ASSERT_TRUE(mesh::write_osgb_hlod_atomic(osgb_dir, tree, *store, opts).has_value());
    }

    TEST(OsgbLodStreamerTest, FrustumCullHoleFreeSwitchLruAndCancel) {
        ScopedTempDir temp("osgb_streamer");
        const fs::path osgb_dir_a = temp.path / "tree_a";
        const fs::path osgb_dir_b = temp.path / "tree_b";

        // Root 0 at (0, 0, 10) in front of camera; Root 1 at (0, 0, -50) behind camera.
        write_streamer_test_osgb_tree(
            osgb_dir_a,
            temp.path / "store_a",
            {glm::dvec3(0.0, 0.0, 10.0), glm::dvec3(0.0, 0.0, -50.0)},
            true,
            400.0f);
        write_streamer_test_osgb_tree(
            osgb_dir_b,
            temp.path / "store_b",
            {glm::dvec3(0.0, 0.0, 12.0)},
            false,
            400.0f);

        auto manifest_a = mesh::open_osgb_root(osgb_dir_a);
        ASSERT_TRUE(manifest_a.has_value()) << manifest_a.error();
        auto manifest_b = mesh::open_osgb_root(osgb_dir_b);
        ASSERT_TRUE(manifest_b.has_value()) << manifest_b.error();

        auto make_cam_at = [](const glm::vec3& pos, const glm::mat3& r_c2w = glm::mat3(1.0f)) {
            gui::NavCamera nav;
            const gui::CameraEntry entry = make_camera_entry(pos, r_c2w, 1280, 720, 623.5f, 623.5f, 640.0f, 360.0f);
            snap_nav_to_camera(nav, entry);
            return gui::compute_mesh_camera_params(
                nav, nullptr, gui::ViewportLensMode::Pinhole, glm::dvec3(0.0), 100.0f, 1280, 720);
        };

        MockGpuTileUploader uploader;
        uploader.bytes_per_tile = 1024u;
        gui::OsgbLodStreamer streamer(2u);
        streamer.open(*manifest_a, 64u * 1024u * 1024u);

        gui::MeshRenderSettings settings;
        std::vector<gui::OsgbDrawItem> draws;

        // 1. Far pose: only Root 0 is visible; Root 1 behind camera must be culled.
        // At z=-10 looking +Z toward z=10 (dist=20, radius=4, fy=623.5): px ≈ 249 < 400.
        const gui::MeshCameraParams cam_far = make_cam_at(glm::vec3(0.0f, 0.0f, -10.0f));
        for (int i = 0; i < 200; ++i) {
            streamer.update_and_collect(cam_far, settings, uploader, draws, 4u, 10.0);
            if (streamer.stats().queued_jobs == 0u && !draws.empty()) {
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        ASSERT_EQ(draws.size(), 1u);
        EXPECT_EQ(uploader.upload_count, 1u);
        const gui::GpuTileHandle root0_handle = draws[0].gpu_handle;
        EXPECT_NE(root0_handle, 0u);
        EXPECT_EQ(draws[0].lod_depth, 0);
        EXPECT_EQ(streamer.stats().resident_nodes, 1u);
        EXPECT_EQ(streamer.stats().failed_nodes, 0u);

        // 2. lod_freeze == true keeps traversal frozen at Root 0 even when moving past switch_px.
        // At z=2 looking +Z toward z=10 (dist=8, radius=4, fy=623.5): px ≈ 623.5 >= 400.
        const gui::MeshCameraParams cam_close = make_cam_at(glm::vec3(0.0f, 0.0f, 2.0f));
        settings.lod_freeze = true;
        for (int i = 0; i < 20; ++i) {
            streamer.update_and_collect(cam_close, settings, uploader, draws, 1u, 10.0);
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        ASSERT_EQ(draws.size(), 1u);
        EXPECT_EQ(draws[0].gpu_handle, root0_handle);
        EXPECT_EQ(uploader.upload_count, 1u);

        // 3. Unfreeze and switch with max_uploads_per_frame = 1:
        //    While only 1 of 2 children is uploaded, parent MUST stay in out_draws (zero holes!).
        settings.lod_freeze = false;
        bool saw_partial_parent_fallback = false;
        bool switched_to_children = false;
        for (int i = 0; i < 200; ++i) {
            streamer.update_and_collect(cam_close, settings, uploader, draws, 1u, 10.0);
            if (uploader.upload_count == 2u) {
                ASSERT_EQ(draws.size(), 1u) << "Parent must remain visible while only 1 of 2 children is uploaded";
                EXPECT_EQ(draws[0].gpu_handle, root0_handle);
                saw_partial_parent_fallback = true;
            } else if (uploader.upload_count == 3u) {
                ASSERT_EQ(draws.size(), 2u) << "Must switch cleanly to both children once all children are resident";
                EXPECT_NE(draws[0].gpu_handle, root0_handle);
                EXPECT_NE(draws[1].gpu_handle, root0_handle);
                EXPECT_EQ(draws[0].lod_depth, 1);
                EXPECT_EQ(draws[1].lod_depth, 1);
                switched_to_children = true;
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        EXPECT_TRUE(saw_partial_parent_fallback);
        EXPECT_TRUE(switched_to_children);
        EXPECT_EQ(streamer.stats().gpu_bytes, 3u * uploader.bytes_per_tile);

        // 4. Tight VRAM budget while moving camera away: evict off-screen LRU leaves first, then parent.
        const gui::MeshCameraParams cam_away = make_cam_at(glm::vec3(0.0f, 0.0f, 100.0f));
        streamer.set_vram_budget(2u * uploader.bytes_per_tile);
        streamer.update_and_collect(cam_away, settings, uploader, draws, 4u, 10.0);
        EXPECT_TRUE(draws.empty());
        EXPECT_EQ(streamer.stats().gpu_bytes, 2u * uploader.bytes_per_tile);
        EXPECT_EQ(uploader.live_bytes(), 2u * uploader.bytes_per_tile);
        EXPECT_EQ(uploader.release_count, 1u);
        // Root 0 must still be resident after only 1 leaf is evicted.
        EXPECT_TRUE(uploader.live_handles.contains(root0_handle));

        streamer.set_vram_budget(0u);
        streamer.update_and_collect(cam_away, settings, uploader, draws, 4u, 10.0);
        EXPECT_EQ(streamer.stats().gpu_bytes, 0u);
        EXPECT_EQ(uploader.live_handles.size(), 0u);
        EXPECT_EQ(uploader.release_count, 3u);

        // Moving back with adequate budget re-streams cleanly.
        streamer.set_vram_budget(64u * 1024u * 1024u);
        for (int i = 0; i < 200; ++i) {
            streamer.update_and_collect(cam_far, settings, uploader, draws, 4u, 10.0);
            if (streamer.stats().queued_jobs == 0u && !draws.empty()) {
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        ASSERT_EQ(draws.size(), 1u);
        EXPECT_EQ(streamer.stats().failed_nodes, 0u);

        // 5. Virtual Data/ root (no Model.osgb, has_sphere == false) must still load and report bounds.
        std::error_code ec;
        nfs::remove(osgb_dir_b / "Model.osgb", ec);
        ASSERT_FALSE(ec);
        auto manifest_virtual = mesh::open_osgb_root(osgb_dir_b);
        ASSERT_TRUE(manifest_virtual.has_value()) << manifest_virtual.error();
        ASSERT_EQ(manifest_virtual->roots.size(), 1u);
        EXPECT_FALSE(manifest_virtual->roots[0].has_sphere);

        streamer.open(*manifest_virtual, 64u * 1024u * 1024u);
        for (int i = 0; i < 200; ++i) {
            streamer.update_and_collect(cam_far, settings, uploader, draws, 4u, 10.0);
            if (streamer.stats().queued_jobs == 0u && !draws.empty()) {
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        EXPECT_TRUE(streamer.stats().bounds_ready);
        EXPECT_NEAR(streamer.stats().world_aabb_min.z, 12.0, 1e-3);
        ASSERT_EQ(draws.size(), 1u);

        // 5b. Root LOD range sphere must remain immutable (no sqrt(3) inflation) across evict/reload cycles.
        mesh::OsgbRootManifest manifest_ranged = *manifest_a;
        manifest_ranged.roots.resize(1u);
        manifest_ranged.roots[0].range_min = 0.0f;
        manifest_ranged.roots[0].range_max = 320.0f; // cam_far px ≈ 249.4 < 320; sqrt(3) inflation => 432 >= 320
        streamer.open(manifest_ranged, 64u * 1024u * 1024u);
        for (int cycle = 0; cycle < 3; ++cycle) {
            streamer.set_vram_budget(64u * 1024u * 1024u);
            for (int i = 0; i < 200; ++i) {
                streamer.update_and_collect(cam_far, settings, uploader, draws, 4u, 10.0);
                if (streamer.stats().queued_jobs == 0u) {
                    break;
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
            }
            ASSERT_EQ(draws.size(), 1u) << "Root vanished on reload cycle " << cycle;
            streamer.set_vram_budget(0u);
            streamer.update_and_collect(cam_away, settings, uploader, draws, 4u, 10.0);
            EXPECT_EQ(streamer.stats().gpu_bytes, 0u);
        }

        // 5c. 2-root virtual manifest with 1 valid + 1 missing root (decode failure) -> bounds_ready == true.
        mesh::OsgbRootManifest manifest_decode_fail = *manifest_virtual;
        manifest_decode_fail.roots.push_back(mesh::OsgbRootEntry{
            .file_path = temp.path / "missing_virtual_root.osgb",
            .has_sphere = false,
        });
        streamer.open(manifest_decode_fail, 64u * 1024u * 1024u);
        for (int i = 0; i < 200; ++i) {
            streamer.update_and_collect(cam_far, settings, uploader, draws, 4u, 10.0);
            if (streamer.stats().queued_jobs == 0u) {
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        EXPECT_TRUE(streamer.stats().bounds_ready);
        EXPECT_EQ(streamer.stats().failed_nodes, 1u);
        EXPECT_EQ(streamer.stats().resident_nodes, 1u);
        ASSERT_EQ(draws.size(), 1u);

        // 5d. 2-root virtual manifest with 1 upload failure -> bounds_ready == true.
        mesh::OsgbRootManifest manifest_upload_fail = *manifest_virtual;
        manifest_upload_fail.roots.push_back(mesh::OsgbRootEntry{
            .file_path = manifest_a->roots[0].file_path,
            .has_sphere = false,
        });
        uploader.fail_on_attempt = uploader.upload_attempts + 2u;
        streamer.open(manifest_upload_fail, 64u * 1024u * 1024u);
        for (int i = 0; i < 200; ++i) {
            streamer.update_and_collect(cam_far, settings, uploader, draws, 4u, 10.0);
            if (streamer.stats().queued_jobs == 0u) {
                break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
        }
        uploader.fail_on_attempt = 0u;
        EXPECT_TRUE(streamer.stats().bounds_ready);
        EXPECT_EQ(streamer.stats().failed_nodes, 1u);
        EXPECT_EQ(streamer.stats().resident_nodes, 1u);
        ASSERT_EQ(draws.size(), 1u);

        // 6. Rapid open()/unload() mid-decode discards stale generations and shutdown() joins cleanly.
        const std::size_t uploads_before_cancel = uploader.upload_count;
        streamer.open(*manifest_a, 64u * 1024u * 1024u);
        streamer.update_and_collect(cam_close, settings, uploader, draws, 4u, 10.0); // enqueue A
        streamer.open(*manifest_b, 64u * 1024u * 1024u);
        streamer.unload(uploader);
        EXPECT_EQ(streamer.stats().queued_jobs, 0u);
        EXPECT_EQ(streamer.stats().resident_nodes, 0u);
        EXPECT_EQ(streamer.stats().gpu_bytes, 0u);
        EXPECT_TRUE(uploader.live_handles.empty());
        {
            const fs::path renamed_a = manifest_a->roots[0].file_path.parent_path() / "Model_tmp_check.osgb";
            std::error_code rename_ec;
            nfs::rename(manifest_a->roots[0].file_path, renamed_a, rename_ec);
            EXPECT_FALSE(rename_ec) << "unload() must release Win32 file handles before returning: "
                                    << rename_ec.message();
            if (!rename_ec) {
                nfs::rename(renamed_a, manifest_a->roots[0].file_path, rename_ec);
                ASSERT_FALSE(rename_ec);
            }
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(25));
        EXPECT_EQ(streamer.stats().queued_jobs, 0u);
        EXPECT_EQ(streamer.stats().resident_nodes, 0u);
        EXPECT_EQ(streamer.stats().gpu_bytes, 0u);
        EXPECT_TRUE(uploader.live_handles.empty());
        EXPECT_EQ(uploader.upload_count, uploads_before_cancel);

        streamer.open(*manifest_a, 64u * 1024u * 1024u);
        streamer.update_and_collect(cam_far, settings, uploader, draws, 4u, 10.0);
        streamer.shutdown(uploader);
        EXPECT_TRUE(uploader.live_handles.empty());
        EXPECT_EQ(streamer.stats().gpu_bytes, 0u);
    }

    // -------------------------------------------------------------------------
    // D3D11MeshRendererTest (headless WARP device)
    // -------------------------------------------------------------------------

    mesh::OsgbParsedTile make_facing_quad_tile(
        const float x_min,
        const float x_max,
        const float y_min,
        const float y_max,
        const float z,
        const glm::u8vec4 color,
        const int texture_index = -1,
        const bool with_vertex_colors = true,
        const bool with_normals = true) {
        mesh::OsgbParsedTile tile;
        tile.has_bounds = true;
        tile.world_aabb_min = glm::dvec3(x_min, y_min, z);
        tile.world_aabb_max = glm::dvec3(x_max, y_max, z);

        mesh::OsgbDrawBatch batch;
        batch.world_transform = glm::dmat4(1.0);
        batch.local_origin = glm::dvec3(0.0);
        // Outward-facing CCW toward -Z_cam in OpenCV (+X right, +Y down, +Z forward):
        // top-left -> bottom-left -> bottom-right -> top-right.
        batch.positions = {
            {x_min, y_min, z},
            {x_min, y_max, z},
            {x_max, y_max, z},
            {x_max, y_min, z},
        };
        if (with_normals) {
            batch.normals = {
                {0.0f, 0.0f, -1.0f},
                {0.0f, 0.0f, -1.0f},
                {0.0f, 0.0f, -1.0f},
                {0.0f, 0.0f, -1.0f},
            };
        }
        // D3D11 top-left UV convention (matching osgb_reader's flipped output):
        // v = 0 at top (y_min), v = 1 at bottom (y_max).
        batch.uvs = {
            {0.0f, 0.0f},
            {0.0f, 1.0f},
            {1.0f, 1.0f},
            {1.0f, 0.0f},
        };
        if (with_vertex_colors) {
            batch.colors = {color, color, color, color};
            batch.has_vertex_colors = true;
        }
        batch.indices = {0u, 1u, 2u, 0u, 2u, 3u};
        batch.texture_index = texture_index;
        batch.world_aabb_min = tile.world_aabb_min;
        batch.world_aabb_max = tile.world_aabb_max;
        tile.batches.push_back(std::move(batch));
        return tile;
    }

    glm::u8vec4 sample_rgba(const std::vector<std::uint8_t>& rgba, const int w, const int x, const int y) {
        const std::size_t off = (static_cast<std::size_t>(y) * static_cast<std::size_t>(w) + static_cast<std::size_t>(x)) * 4u;
        return glm::u8vec4(rgba[off + 0u], rgba[off + 1u], rgba[off + 2u], rgba[off + 3u]);
    }

    TEST(D3D11MeshRendererTest, RendersTexturedShadedNormalLodWireframeAndVFlip) {
        Microsoft::WRL::ComPtr<ID3D11Device> device;
        Microsoft::WRL::ComPtr<ID3D11DeviceContext> context;
        const D3D_FEATURE_LEVEL levels[] = {D3D_FEATURE_LEVEL_11_0, D3D_FEATURE_LEVEL_10_0};
        D3D_FEATURE_LEVEL created_level{};
        const HRESULT hr = D3D11CreateDevice(
            nullptr,
            D3D_DRIVER_TYPE_WARP,
            nullptr,
            0u,
            levels,
            2u,
            D3D11_SDK_VERSION,
            &device,
            &created_level,
            &context);
        ASSERT_TRUE(SUCCEEDED(hr)) << "Failed to create WARP D3D11 device: 0x" << std::hex << hr;

        gui::D3D11MeshRenderer renderer;
        std::string err;
        ASSERT_TRUE(renderer.initialize(device.Get(), context.Get(), err)) << err;
        EXPECT_TRUE(renderer.initialized());

        // Camera at origin looking along +Z in OpenCV coordinates (+X right, +Y down, +Z forward).
        constexpr int kW = 200;
        constexpr int kH = 150;
        gui::MeshCameraParams cam{};
        cam.r_w2c = {1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f};
        cam.cam_world = glm::dvec3(0.0, 0.0, 0.0);
        cam.fx = 150.0f;
        cam.fy = 150.0f;
        cam.cx = 100.0f;
        cam.cy = 75.0f;
        cam.width = kW;
        cam.height = kH;
        cam.near_z = 0.1f;

        gui::MeshRenderSettings settings{};
        settings.bg_rgb = {0.0f, 0.0f, 0.0f};

        std::vector<std::uint8_t> rgba;
        int rw = 0;
        int rh = 0;

        // 1. Textured quad with top-half red (255,0,0,255) and bottom-half blue (0,0,255,255)
        //    in D3D11 top-left order matching osgb_reader's output (no double V-flip!).
        mesh::OsgbParsedTile tex_tile = make_facing_quad_tile(
            -1.0f, 1.0f, -1.0f, 1.0f, 2.0f, glm::u8vec4(255u), 0, true, true);
        mesh::OsgbTexturePayload tex;
        tex.format = mesh::OsgbTextureFormat::Rgba8;
        tex.width = 4u;
        tex.height = 4u;
        tex.mips.push_back(mesh::OsgbMipLevel{
            .width = 4u,
            .height = 4u,
            .row_pitch = 16u,
            .byte_offset = 0u,
            .byte_size = 64u,
        });
        tex.bytes.resize(64u);
        for (std::uint32_t y = 0u; y < 4u; ++y) {
            for (std::uint32_t x = 0u; x < 4u; ++x) {
                const std::size_t off = (static_cast<std::size_t>(y) * 4u + x) * 4u;
                tex.bytes[off + 0u] = (y < 2u) ? 255u : 0u;
                tex.bytes[off + 1u] = 0u;
                tex.bytes[off + 2u] = (y >= 2u) ? 255u : 0u;
                tex.bytes[off + 3u] = 255u;
            }
        }
        tex_tile.textures.push_back(std::move(tex));

        std::size_t tex_bytes = 0u;
        const auto tex_handle = renderer.upload_tile(std::move(tex_tile), tex_bytes);
        ASSERT_TRUE(tex_handle.has_value()) << tex_handle.error();
        EXPECT_GT(tex_bytes, 0u);

        // Save/restore D3D11 state verification: bind a dummy RTV and viewport before render().
        D3D11_TEXTURE2D_DESC dummy_desc{};
        dummy_desc.Width = 32u;
        dummy_desc.Height = 32u;
        dummy_desc.MipLevels = 1u;
        dummy_desc.ArraySize = 1u;
        dummy_desc.Format = DXGI_FORMAT_R8G8B8A8_UNORM;
        dummy_desc.SampleDesc.Count = 1u;
        dummy_desc.BindFlags = D3D11_BIND_RENDER_TARGET | D3D11_BIND_SHADER_RESOURCE;
        Microsoft::WRL::ComPtr<ID3D11Texture2D> dummy_tex;
        Microsoft::WRL::ComPtr<ID3D11RenderTargetView> dummy_rtv;
        Microsoft::WRL::ComPtr<ID3D11ShaderResourceView> dummy_srv;
        ASSERT_TRUE(SUCCEEDED(device->CreateTexture2D(&dummy_desc, nullptr, &dummy_tex)));
        ASSERT_TRUE(SUCCEEDED(device->CreateRenderTargetView(dummy_tex.Get(), nullptr, &dummy_rtv)));
        ASSERT_TRUE(SUCCEEDED(device->CreateShaderResourceView(dummy_tex.Get(), nullptr, &dummy_srv)));
        ID3D11RenderTargetView* dummy_rtv_ptr = dummy_rtv.Get();
        context->OMSetRenderTargets(1u, &dummy_rtv_ptr, nullptr);
        D3D11_VIEWPORT dummy_vp{};
        dummy_vp.TopLeftX = 3.0f;
        dummy_vp.TopLeftY = 5.0f;
        dummy_vp.Width = 17.0f;
        dummy_vp.Height = 19.0f;
        dummy_vp.MinDepth = 0.0f;
        dummy_vp.MaxDepth = 1.0f;
        context->RSSetViewports(1u, &dummy_vp);

        const gui::OsgbDrawItem tex_draw{.gpu_handle = *tex_handle, .lod_depth = 0};
        settings.display_mode = gui::MeshDisplayMode::Textured;
        ASSERT_TRUE(renderer.render(cam, settings, std::span(&tex_draw, 1u), err)) << err;
        EXPECT_TRUE(renderer.valid());
        EXPECT_NE(renderer.srv(), nullptr);
        EXPECT_EQ(renderer.imgui_tex_id(), reinterpret_cast<void*>(renderer.srv()));
        EXPECT_EQ(renderer.width(), kW);
        EXPECT_EQ(renderer.height(), kH);
        EXPECT_NEAR(renderer.uv_max_x(), (static_cast<float>(kW) - 0.5f) / 256.0f, 1e-5f);
        EXPECT_NEAR(renderer.uv_max_y(), (static_cast<float>(kH) - 0.5f) / 256.0f, 1e-5f);
        EXPECT_EQ(renderer.last_rendered_triangles(), 2u);

        // Verify caller RTV, viewport restored and PS SRV slot 0 unbound.
        Microsoft::WRL::ComPtr<ID3D11RenderTargetView> after_rtv;
        Microsoft::WRL::ComPtr<ID3D11DepthStencilView> after_dsv;
        context->OMGetRenderTargets(1u, &after_rtv, &after_dsv);
        EXPECT_EQ(after_rtv.Get(), dummy_rtv.Get());
        EXPECT_EQ(after_dsv.Get(), nullptr);
        D3D11_VIEWPORT after_vp{};
        UINT vp_count = 1u;
        context->RSGetViewports(&vp_count, &after_vp);
        EXPECT_EQ(vp_count, 1u);
        EXPECT_FLOAT_EQ(after_vp.TopLeftX, dummy_vp.TopLeftX);
        EXPECT_FLOAT_EQ(after_vp.TopLeftY, dummy_vp.TopLeftY);
        EXPECT_FLOAT_EQ(after_vp.Width, dummy_vp.Width);
        EXPECT_FLOAT_EQ(after_vp.Height, dummy_vp.Height);
        Microsoft::WRL::ComPtr<ID3D11ShaderResourceView> after_srv;
        context->PSGetShaderResources(0u, 1u, &after_srv);
        EXPECT_EQ(after_srv.Get(), nullptr);

        ASSERT_TRUE(renderer.readback_rgba8(rgba, rw, rh));
        ASSERT_EQ(rw, kW);
        ASSERT_EQ(rh, kH);
        const glm::u8vec4 upper_px = sample_rgba(rgba, rw, 100, 40);
        const glm::u8vec4 lower_px = sample_rgba(rgba, rw, 100, 110);
        EXPECT_GT(upper_px.r, 220u);
        EXPECT_LT(upper_px.g, 30u);
        EXPECT_LT(upper_px.b, 30u);
        EXPECT_GT(lower_px.b, 220u);
        EXPECT_LT(lower_px.r, 30u);
        EXPECT_LT(lower_px.g, 30u);

        // 2. Backface culling check matching OpenCV +Y down screen handedness:
        //    Left triangle (x in [-1.1, -0.1]) has outward CCW winding toward -Z_cam.
        //    Right triangle (x in [0.1, 1.1]) has reversed CW winding away from camera.
        mesh::OsgbParsedTile cull_tile;
        mesh::OsgbDrawBatch cull_batch;
        cull_batch.world_transform = glm::dmat4(1.0);
        cull_batch.positions = {
            // Left triangle: top -> bottom-left -> bottom-right (e1 x e2 -> -Z_cam)
            {-0.6f, -0.6f, 2.0f},
            {-1.1f, 0.6f, 2.0f},
            {-0.1f, 0.6f, 2.0f},
            // Right triangle: top -> bottom-right -> bottom-left (e1 x e2 -> +Z_cam)
            {0.6f, -0.6f, 2.0f},
            {1.1f, 0.6f, 2.0f},
            {0.1f, 0.6f, 2.0f},
        };
        cull_batch.colors = std::vector<glm::u8vec4>(6u, glm::u8vec4(255u, 0u, 255u, 255u));
        cull_batch.has_vertex_colors = true;
        cull_batch.indices = {0u, 1u, 2u, 3u, 4u, 5u};
        cull_batch.texture_index = -1;
        cull_tile.batches.push_back(std::move(cull_batch));

        std::size_t cull_bytes = 0u;
        const auto cull_handle = renderer.upload_tile(std::move(cull_tile), cull_bytes);
        ASSERT_TRUE(cull_handle.has_value()) << cull_handle.error();
        const gui::OsgbDrawItem cull_draw{.gpu_handle = *cull_handle, .lod_depth = 0};
        settings.display_mode = gui::MeshDisplayMode::Textured;
        settings.backface_culling = true;
        ASSERT_TRUE(renderer.render(cam, settings, std::span(&cull_draw, 1u), err)) << err;
        ASSERT_TRUE(renderer.readback_rgba8(rgba, rw, rh));
        // Centroids: x = +/-0.6, y = +0.2, z = 2.0 -> screen (100 +/- 45, 75 + 15) = (55, 90) and (145, 90).
        const glm::u8vec4 left_tri_px = sample_rgba(rgba, rw, 55, 90);
        const glm::u8vec4 right_tri_px = sample_rgba(rgba, rw, 145, 90);
        EXPECT_GT(left_tri_px.r, 200u);
        EXPECT_GT(left_tri_px.b, 200u);
        EXPECT_LT(right_tri_px.r, 5u);
        EXPECT_LT(right_tri_px.g, 5u);
        EXPECT_LT(right_tri_px.b, 5u);

        settings.backface_culling = false;
        ASSERT_TRUE(renderer.render(cam, settings, std::span(&cull_draw, 1u), err)) << err;
        ASSERT_TRUE(renderer.readback_rgba8(rgba, rw, rh));
        EXPECT_GT(sample_rgba(rgba, rw, 145, 90).r, 200u);

        // 3. Reversed-Z depth ordering independent of draw order.
        std::size_t far_bytes = 0u;
        std::size_t near_bytes = 0u;
        const auto far_red = renderer.upload_tile(
            make_facing_quad_tile(-2.0f, 2.0f, -2.0f, 2.0f, 5.0f, glm::u8vec4(255u, 0u, 0u, 255u)),
            far_bytes);
        const auto near_green = renderer.upload_tile(
            make_facing_quad_tile(-1.0f, 1.0f, -1.0f, 1.0f, 2.0f, glm::u8vec4(0u, 255u, 0u, 255u)),
            near_bytes);
        ASSERT_TRUE(far_red.has_value()) << far_red.error();
        ASSERT_TRUE(near_green.has_value()) << near_green.error();

        const gui::OsgbDrawItem order_far_first[2] = {
            {.gpu_handle = *far_red, .lod_depth = 0},
            {.gpu_handle = *near_green, .lod_depth = 0},
        };
        const gui::OsgbDrawItem order_near_first[2] = {
            {.gpu_handle = *near_green, .lod_depth = 0},
            {.gpu_handle = *far_red, .lod_depth = 0},
        };
        for (const auto* order : {order_far_first, order_near_first}) {
            ASSERT_TRUE(renderer.render(cam, settings, std::span(order, 2u), err)) << err;
            ASSERT_TRUE(renderer.readback_rgba8(rgba, rw, rh));
            const glm::u8vec4 center = sample_rgba(rgba, rw, 100, 75);
            EXPECT_GT(center.g, 220u);
            EXPECT_LT(center.r, 30u);
            EXPECT_LT(center.b, 30u);
        }

        // 4. Native BC1 (DXT1) single 4x4 block upload (solid bright cyan RGB565 0x07FF)
        //    and explicit rejection of non-4-aligned BC1 dimensions.
        mesh::OsgbParsedTile bc1_tile = make_facing_quad_tile(
            -1.0f, 1.0f, -1.0f, 1.0f, 2.0f, glm::u8vec4(255u), 0, true, true);
        mesh::OsgbTexturePayload bc1_tex;
        bc1_tex.format = mesh::OsgbTextureFormat::Bc1;
        bc1_tex.width = 4u;
        bc1_tex.height = 4u;
        bc1_tex.mips.push_back(mesh::OsgbMipLevel{
            .width = 4u,
            .height = 4u,
            .row_pitch = 8u,
            .byte_offset = 0u,
            .byte_size = 8u,
        });
        bc1_tex.bytes = {0xFFu, 0x07u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u};
        bc1_tile.textures.push_back(std::move(bc1_tex));

        std::size_t bc1_bytes = 0u;
        const auto bc1_handle = renderer.upload_tile(std::move(bc1_tile), bc1_bytes);
        ASSERT_TRUE(bc1_handle.has_value()) << bc1_handle.error();
        EXPECT_GT(bc1_bytes, 0u);
        const gui::OsgbDrawItem bc1_draw{.gpu_handle = *bc1_handle, .lod_depth = 0};
        ASSERT_TRUE(renderer.render(cam, settings, std::span(&bc1_draw, 1u), err)) << err;
        ASSERT_TRUE(renderer.readback_rgba8(rgba, rw, rh));
        const glm::u8vec4 bc1_px = sample_rgba(rgba, rw, 100, 75);
        EXPECT_LT(bc1_px.r, 30u);
        EXPECT_GT(bc1_px.g, 220u);
        EXPECT_GT(bc1_px.b, 220u);

        const std::size_t gpu_bytes_before_bad = renderer.total_gpu_bytes();
        mesh::OsgbParsedTile bad_bc1_tile = make_facing_quad_tile(
            -1.0f, 1.0f, -1.0f, 1.0f, 2.0f, glm::u8vec4(255u), 0, true, true);
        mesh::OsgbTexturePayload bad_bc1_tex;
        bad_bc1_tex.format = mesh::OsgbTextureFormat::Bc1;
        bad_bc1_tex.width = 6u;
        bad_bc1_tex.height = 4u;
        bad_bc1_tex.mips.push_back(mesh::OsgbMipLevel{
            .width = 6u,
            .height = 4u,
            .row_pitch = 16u,
            .byte_offset = 0u,
            .byte_size = 16u,
        });
        bad_bc1_tex.bytes.assign(16u, 0u);
        bad_bc1_tile.textures.push_back(std::move(bad_bc1_tex));
        std::size_t bad_bytes = 0u;
        const auto bad_bc1_handle = renderer.upload_tile(std::move(bad_bc1_tile), bad_bytes);
        EXPECT_FALSE(bad_bc1_handle.has_value());
        EXPECT_EQ(renderer.total_gpu_bytes(), gpu_bytes_before_bad);

        // 5. Shaded, Normal, LodLevel (distinct lod_depth colors), wireframe overlay, and upload_ply.
        settings.display_mode = gui::MeshDisplayMode::Shaded;
        ASSERT_TRUE(renderer.render(cam, settings, std::span(&tex_draw, 1u), err)) << err;
        ASSERT_TRUE(renderer.readback_rgba8(rgba, rw, rh));
        const glm::u8vec4 shaded_px = sample_rgba(rgba, rw, 100, 75);
        EXPECT_GT(shaded_px.r, 80u);
        EXPECT_GT(shaded_px.g, 80u);
        EXPECT_GT(shaded_px.b, 80u);

        settings.display_mode = gui::MeshDisplayMode::Normal;
        ASSERT_TRUE(renderer.render(cam, settings, std::span(&tex_draw, 1u), err)) << err;
        ASSERT_TRUE(renderer.readback_rgba8(rgba, rw, rh));
        const glm::u8vec4 normal_px = sample_rgba(rgba, rw, 100, 75);
        // World normal (0, 0, -1) -> n * 0.5 + 0.5 = (0.5, 0.5, 0.0).
        EXPECT_NEAR(normal_px.r, 128, 12);
        EXPECT_NEAR(normal_px.g, 128, 12);
        EXPECT_LT(normal_px.b, 20u);

        settings.display_mode = gui::MeshDisplayMode::LodLevel;
        const gui::OsgbDrawItem lod0{.gpu_handle = *tex_handle, .lod_depth = 0};
        const gui::OsgbDrawItem lod1{.gpu_handle = *tex_handle, .lod_depth = 1};
        ASSERT_TRUE(renderer.render(cam, settings, std::span(&lod0, 1u), err)) << err;
        ASSERT_TRUE(renderer.readback_rgba8(rgba, rw, rh));
        const glm::u8vec4 lod0_px = sample_rgba(rgba, rw, 100, 75);
        ASSERT_TRUE(renderer.render(cam, settings, std::span(&lod1, 1u), err)) << err;
        ASSERT_TRUE(renderer.readback_rgba8(rgba, rw, rh));
        const glm::u8vec4 lod1_px = sample_rgba(rgba, rw, 100, 75);
        EXPECT_NE(lod0_px, lod1_px);

        settings.display_mode = gui::MeshDisplayMode::Shaded;
        settings.wireframe_overlay = true;
        ASSERT_TRUE(renderer.render(cam, settings, std::span(&tex_draw, 1u), err)) << err;
        settings.wireframe_overlay = false;

        mesh::LoadedPlyMesh ply;
        ply.mesh.vertices = {{-1.0f, -1.0f, 2.0f}, {-1.0f, 1.0f, 2.0f}, {1.0f, 1.0f, 2.0f}};
        ply.mesh.normals = {{0.0f, 0.0f, -1.0f}, {0.0f, 0.0f, -1.0f}, {0.0f, 0.0f, -1.0f}};
        ply.mesh.colors = {{240u, 180u, 40u}, {240u, 180u, 40u}, {240u, 180u, 40u}};
        ply.mesh.faces = {{0u, 1u, 2u}};
        ply.has_vertex_colors = true;
        std::size_t ply_bytes = 0u;
        const auto ply_handle = renderer.upload_ply(ply, ply_bytes);
        ASSERT_TRUE(ply_handle.has_value()) << ply_handle.error();
        const gui::OsgbDrawItem ply_draw{.gpu_handle = *ply_handle, .lod_depth = 0};
        settings.display_mode = gui::MeshDisplayMode::Textured;
        ASSERT_TRUE(renderer.render(cam, settings, std::span(&ply_draw, 1u), err)) << err;
        ASSERT_TRUE(renderer.readback_rgba8(rgba, rw, rh));
        const glm::u8vec4 ply_px = sample_rgba(rgba, rw, 70, 105);
        EXPECT_GT(ply_px.r, 200u);
        EXPECT_GT(ply_px.g, 150u);
        EXPECT_LT(ply_px.b, 70u);

        // 6. Save PNG screenshot under Chinese UTF-8 path.
        ScopedTempDir temp("d3d11_shot");
        const fs::path shot_path = temp.path / geosun::splat::core::utf8_to_path("截屏测试/shot.png");
        ASSERT_TRUE(renderer.save_screenshot_png(shot_path, err)) << err;
        EXPECT_TRUE(nfs::exists(shot_path));
        const auto [pw, ph, pc] = geosun::splat::core::get_image_info(shot_path);
        EXPECT_EQ(pw, kW);
        EXPECT_EQ(ph, kH);
        EXPECT_EQ(pc, 4);

        renderer.shutdown();
        EXPECT_FALSE(renderer.initialized());
        EXPECT_EQ(renderer.total_gpu_bytes(), 0u);
    }

#endif // GSPLAT_ENABLE_GUI

} // namespace
