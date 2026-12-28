/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "mesh/export/osgb_writer.hpp"

#include "core/native_fs.hpp"
#include "core/path_utils.hpp"

#include <tbb/blocked_range.h>
#include <tbb/parallel_for.h>
#include <zlib.h>

#include <atomic>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <format>
#include <fstream>
#include <limits>
#include <map>
#include <mutex>
#include <set>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace geosun::splat::mesh {

    namespace {

        // OSG v91 binary format constants verified against upstream OpenSceneGraph:
        // - src/osgDB/OutputStream.cpp, InputStream.cpp, Compressors.cpp
        // - include/osgDB/DataTypes, OutputStream, Serializer
        // - src/osgPlugins/osg/BinaryStreamOperator.h, ReaderWriterOSG2.cpp
        // - src/osgWrappers/serializers/osg/{Object,Node,Group,Transform,MatrixTransform,
        //   LOD,PagedLOD,Geode,Drawable,Geometry,StateSet,StateAttribute,Texture,Texture2D,
        //   Image,Array,PrimitiveSet}.cpp
        // - include/osg/{Object,Transform,LOD,StateAttribute,StateSet,Texture,Array,Image}
        constexpr std::uint32_t kOsgHeaderLow = 0x6C910EA1u;
        constexpr std::uint32_t kOsgHeaderHigh = 0x1AFB4545u;
        constexpr std::uint32_t kOsgWriteScene = 1u;
        constexpr std::uint32_t kOsgVersion = 91u;
        constexpr std::uint32_t kOsgAttributes = 0u; // no custom domains, no schema, no binary brackets

        constexpr std::int32_t kDataVarianceStatic = 1; // osg::Object::DYNAMIC=0, STATIC=1, UNSPECIFIED=2
        constexpr std::uint32_t kDefaultNodeMask = 0xFFFFFFFFu;
        constexpr std::int32_t kReferenceFrameRelative = 0; // osg::Transform::RELATIVE_RF
        constexpr std::int32_t kCenterModeUserDefined = 1;  // osg::LOD::USER_DEFINED_CENTER
        constexpr std::int32_t kRangeModePixelSizeOnScreen = 1; // osg::LOD::PIXEL_SIZE_ON_SCREEN
        constexpr std::int32_t kImageWriteHintStoreInline = 1;  // osg::Image::STORE_INLINE
        constexpr std::int32_t kImageInlineFile = 1;            // osgDB::IMAGE_INLINE_FILE

        constexpr std::int32_t kIdVec4ubArray = 11;
        constexpr std::int32_t kIdVec2Array = 15;
        constexpr std::int32_t kIdVec3Array = 16;
        constexpr std::int32_t kIdDrawElementsUInt = 54;
        constexpr std::int32_t kBindPerVertex = 4;

        constexpr std::int32_t kGlTriangles = 0x0004;
        constexpr std::uint32_t kGlLighting = 0x0B50u;
        constexpr std::uint32_t kGlTexture2D = 0x0DE1u;
        constexpr std::uint32_t kGlClampToEdge = 0x812Fu;
        constexpr std::uint32_t kGlLinearMipmapLinear = 0x2703u;
        constexpr std::uint32_t kGlLinear = 0x2601u;
        constexpr std::int32_t kGlLequal = 0x0203;
        constexpr std::int32_t kGlLuminance = 0x1909;

        constexpr std::int32_t kStateAttrOff = 0x0;
        constexpr std::int32_t kStateAttrOn = 0x1;
        constexpr std::int32_t kStateAttrOverride = 0x2;
        constexpr float kMaxAnisotropy = 4.0f;

        constexpr std::size_t kZlibChunkBytes = 32768u;
        // Level 1 matches OSG ZLibCompressor framing while running ~4x faster on JPEG-dominated tiles.
        constexpr int kZlibLevel = 1;

        [[nodiscard]] bool is_finite_dvec3(const glm::dvec3& v) noexcept {
            return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
        }

        [[nodiscard]] bool is_safe_osgb_id(const std::string_view id) noexcept {
            if (id.empty() || id == "." || id == "..") {
                return false;
            }
            for (const char ch : id) {
                if (ch == '/' || ch == '\\' || ch == ':' || ch == '\0') {
                    return false;
                }
            }
            return true;
        }

        [[nodiscard]] std::string escape_xml(const std::string_view s) {
            std::string out;
            out.reserve(s.size());
            for (const char ch : s) {
                switch (ch) {
                case '&':
                    out.append("&amp;");
                    break;
                case '<':
                    out.append("&lt;");
                    break;
                case '>':
                    out.append("&gt;");
                    break;
                case '"':
                    out.append("&quot;");
                    break;
                case '\'':
                    out.append("&apos;");
                    break;
                default:
                    out.push_back(ch);
                    break;
                }
            }
            return out;
        }

        [[nodiscard]] std::string format_origin_component(double v) {
            if (v == 0.0) {
                v = 0.0;
            }
            return std::format("{:.15g}", v);
        }

        void remove_all_best_effort(const std::filesystem::path& path) noexcept {
            std::error_code ec;
            core::native_fs::remove_all(path, ec);
        }

        [[nodiscard]] std::expected<bool, std::string> checked_exists(
            const std::filesystem::path& path,
            const std::string_view label) {
            std::error_code ec;
            const bool ex = core::native_fs::exists(path, ec);
            if (ec) {
                return std::unexpected(std::format(
                    "Failed checking {} '{}': {}",
                    label, core::path_to_utf8(path), ec.message()));
            }
            return ex;
        }

        [[nodiscard]] std::expected<void, std::string> checked_remove_all(
            const std::filesystem::path& path,
            const std::string_view label) {
            std::error_code ec;
            core::native_fs::remove_all(path, ec);
            if (ec) {
                return std::unexpected(std::format(
                    "Failed removing {} '{}': {}",
                    label, core::path_to_utf8(path), ec.message()));
            }
            std::error_code check_ec;
            const bool still_exists = core::native_fs::exists(path, check_ec);
            if (check_ec) {
                return std::unexpected(std::format(
                    "Failed verifying removal of {} '{}': {}",
                    label, core::path_to_utf8(path), check_ec.message()));
            }
            if (still_exists) {
                return std::unexpected(std::format(
                    "Failed removing {} '{}': path still exists after removal",
                    label, core::path_to_utf8(path)));
            }
            return {};
        }

        [[nodiscard]] std::expected<void, std::string> checked_remove_file(
            const std::filesystem::path& path,
            const std::string_view label) {
            std::error_code ec;
            core::native_fs::remove(path, ec);
            if (ec) {
                return std::unexpected(std::format(
                    "Failed removing {} '{}': {}",
                    label, core::path_to_utf8(path), ec.message()));
            }
            std::error_code check_ec;
            const bool still_exists = core::native_fs::exists(path, check_ec);
            if (check_ec) {
                return std::unexpected(std::format(
                    "Failed verifying removal of {} '{}': {}",
                    label, core::path_to_utf8(path), check_ec.message()));
            }
            if (still_exists) {
                return std::unexpected(std::format(
                    "Failed removing {} '{}': file still exists after removal",
                    label, core::path_to_utf8(path)));
            }
            return {};
        }

        struct PendingDirGuard {
            std::filesystem::path path;
            bool active = false;
            PendingDirGuard(std::filesystem::path p, const bool a)
                : path(std::move(p)), active(a) {}
            ~PendingDirGuard() noexcept {
                if (active && !path.empty()) {
                    remove_all_best_effort(path);
                }
            }
            PendingDirGuard(const PendingDirGuard&) = delete;
            PendingDirGuard& operator=(const PendingDirGuard&) = delete;
        };

        class OsgV91Writer {
        public:
            OsgV91Writer() {
                buf_.reserve(64u * 1024u);
            }

            [[nodiscard]] const std::vector<std::uint8_t>& buffer() const noexcept {
                return buf_;
            }

            void write_bool(const bool v) {
                const std::uint8_t b = v ? 1u : 0u;
                buf_.push_back(b);
            }

            template <typename T>
            void write_pod(const T& v) {
                const auto* p = reinterpret_cast<const std::uint8_t*>(&v);
                buf_.insert(buf_.end(), p, p + sizeof(T));
            }

            void write_bytes(const void* data, const std::size_t size) {
                if (size > 0u) {
                    const auto* p = static_cast<const std::uint8_t*>(data);
                    buf_.insert(buf_.end(), p, p + size);
                }
            }

            void write_string(const std::string_view s) {
                const auto len = static_cast<std::int32_t>(s.size());
                write_pod(len);
                if (!s.empty()) {
                    write_bytes(s.data(), s.size());
                }
            }

            std::uint32_t alloc_object_id() noexcept {
                return next_object_id_++;
            }

            std::uint32_t alloc_array_id() noexcept {
                return next_array_id_++;
            }

            void write_object_header(const std::string_view class_name, const std::uint32_t id) {
                write_string(class_name);
                write_pod(id);
            }

            void write_object_fields(const std::string_view name = {}) {
                write_string(name);
                write_pod(kDataVarianceStatic);
                write_bool(false); // UserDataContainer = nullptr (v91 >= 77)
            }

            void write_node_fields() {
                write_bool(false); // InitialBound
                write_bool(false); // ComputeBoundingSphereCallback
                write_bool(false); // UpdateCallback
                write_bool(false); // EventCallback
                write_bool(false); // CullCallback
                write_bool(true);  // CullingActive
                write_pod(kDefaultNodeMask);
                write_bool(false); // StateSet
            }

            void write_translation_matrix(const glm::dvec3& t) {
                // OpenGL row-vector osg::Matrixd: translation occupies row 3 (m[12..14]).
                const double mat[16] = {
                    1.0, 0.0, 0.0, 0.0,
                    0.0, 1.0, 0.0, 0.0,
                    0.0, 0.0, 1.0, 0.0,
                    t.x, t.y, t.z, 1.0,
                };
                write_bytes(mat, sizeof(mat));
            }

            void write_image_inline_jpeg(
                const std::size_t global_page_id,
                const std::string_view file_name,
                const std::span<const std::uint8_t> jpeg) {
                // v91 (< 95) omits ClassName inside OutputStream::writeImage.
                if (const auto it = page_image_ids_.find(global_page_id); it != page_image_ids_.end()) {
                    write_pod(it->second);
                    return;
                }
                const std::uint32_t id = alloc_object_id();
                page_image_ids_.emplace(global_page_id, id);
                write_pod(id);
                write_string(file_name);
                write_pod(kImageWriteHintStoreInline);
                write_pod(kImageInlineFile);
                write_pod(static_cast<std::uint32_t>(jpeg.size()));
                write_bytes(jpeg.data(), jpeg.size());
                write_object_fields();
            }

            void write_texture2d(
                const std::size_t global_page_id,
                const std::string_view image_filename,
                const std::span<const std::uint8_t> jpeg) {
                if (const auto it = page_texture_ids_.find(global_page_id); it != page_texture_ids_.end()) {
                    write_object_header("osg::Texture2D", it->second);
                    return;
                }
                const std::uint32_t id = alloc_object_id();
                page_texture_ids_.emplace(global_page_id, id);
                write_object_header("osg::Texture2D", id);
                write_object_fields();
                // osg::StateAttribute
                write_bool(false); // UpdateCallback
                write_bool(false); // EventCallback
                // osg::Texture (v91 < 95: no ImageAttachment, no Swizzle, no MinLOD/MaxLOD/LODBias)
                write_bool(true);
                write_pod(kGlClampToEdge); // WRAP_S
                write_bool(true);
                write_pod(kGlClampToEdge); // WRAP_T
                write_bool(true);
                write_pod(kGlClampToEdge); // WRAP_R
                write_bool(true);
                write_pod(kGlLinearMipmapLinear); // MIN_FILTER
                write_bool(true);
                write_pod(kGlLinear); // MAG_FILTER
                write_pod(kMaxAnisotropy);
                write_bool(true);  // UseHardwareMipMapGeneration
                write_bool(false); // UnRefImageDataAfterApply
                write_bool(false); // ClientStorageHint
                write_bool(true);  // ResizeNonPowerOfTwoHint
                const double border_color[4] = {0.0, 0.0, 0.0, 0.0};
                write_bytes(border_color, sizeof(border_color));
                write_pod(std::int32_t{0}); // BorderWidth
                write_pod(std::int32_t{0}); // InternalFormatMode = USE_IMAGE_DATA_FORMAT
                write_bool(false);          // InternalFormat
                write_bool(false);          // SourceFormat
                write_bool(false);          // SourceType
                write_bool(false);          // ShadowComparison
                write_pod(kGlLequal);       // ShadowCompareFunc
                write_pod(kGlLuminance);    // ShadowTextureMode
                write_pod(0.0f);            // ShadowAmbient
                // osg::Texture2D
                write_bool(true); // has Image
                write_image_inline_jpeg(global_page_id, image_filename, jpeg);
                write_pod(std::int32_t{0}); // TextureWidth
                write_pod(std::int32_t{0}); // TextureHeight
            }

            void write_textured_stateset(
                const std::size_t global_page_id,
                const std::string_view image_filename,
                const std::span<const std::uint8_t> jpeg) {
                write_object_header("osg::StateSet", alloc_object_id());
                write_object_fields();
                // ModeList: GL_LIGHTING = OFF | OVERRIDE
                write_bool(true);
                write_pod(std::uint32_t{1});
                write_pod(kGlLighting);
                write_pod(kStateAttrOff | kStateAttrOverride);
                // AttributeList
                write_bool(false);
                // TextureModeList: unit 0 GL_TEXTURE_2D = ON
                write_bool(true);
                write_pod(std::uint32_t{1});
                write_pod(std::uint32_t{1});
                write_pod(kGlTexture2D);
                write_pod(kStateAttrOn);
                // TextureAttributeList: unit 0 Texture2D = ON
                write_bool(true);
                write_pod(std::uint32_t{1});
                write_pod(std::uint32_t{1});
                write_texture2d(global_page_id, image_filename, jpeg);
                write_pod(kStateAttrOn);
                // UniformList
                write_bool(false);
                write_pod(std::int32_t{0}); // RenderingHint = DEFAULT_BIN
                write_pod(std::int32_t{0}); // RenderBinMode = INHERIT_RENDERBIN_DETAILS
                write_pod(std::int32_t{0}); // BinNumber
                write_string({});           // BinName
                write_bool(true);           // NestRenderBins
                write_bool(false);          // UpdateCallback
                write_bool(false);          // EventCallback
                // No DefineList in v91 (< 151).
            }

            void write_untextured_stateset() {
                write_object_header("osg::StateSet", alloc_object_id());
                write_object_fields();
                write_bool(true);
                write_pod(std::uint32_t{1});
                write_pod(kGlLighting);
                write_pod(kStateAttrOff | kStateAttrOverride);
                write_bool(false); // AttributeList
                write_bool(false); // TextureModeList
                write_bool(false); // TextureAttributeList
                write_bool(false); // UniformList
                write_pod(std::int32_t{0});
                write_pod(std::int32_t{0});
                write_pod(std::int32_t{0});
                write_string({});
                write_bool(true);
                write_bool(false);
                write_bool(false);
            }

            void write_array_data_vec3(const std::vector<glm::vec3>& values) {
                write_bool(true); // UserSerializer active
                write_bool(true); // hasArray
                write_pod(alloc_array_id());
                write_pod(kIdVec3Array);
                write_pod(static_cast<std::int32_t>(values.size()));
                if (!values.empty()) {
                    write_bytes(values.data(), values.size() * sizeof(glm::vec3));
                }
                write_bool(false); // hasIndices
                write_pod(kBindPerVertex);
                write_pod(std::int32_t{0}); // Normalize = 0
            }

            void write_array_data_vec2(const std::vector<glm::vec2>& values) {
                write_bool(true); // hasArray
                write_pod(alloc_array_id());
                write_pod(kIdVec2Array);
                write_pod(static_cast<std::int32_t>(values.size()));
                if (!values.empty()) {
                    write_bytes(values.data(), values.size() * sizeof(glm::vec2));
                }
                write_bool(false); // hasIndices
                write_pod(kBindPerVertex);
                write_pod(std::int32_t{0}); // Normalize = 0
            }

            void write_array_data_vec4ub(const std::vector<glm::u8vec4>& values) {
                write_bool(true); // UserSerializer active
                write_bool(true); // hasArray
                write_pod(alloc_array_id());
                write_pod(kIdVec4ubArray);
                write_pod(static_cast<std::int32_t>(values.size()));
                if (!values.empty()) {
                    write_bytes(values.data(), values.size() * sizeof(glm::u8vec4));
                }
                write_bool(false); // hasIndices
                write_pod(kBindPerVertex);
                write_pod(std::int32_t{0}); // Normalize = 0
            }

        private:
            std::vector<std::uint8_t> buf_;
            std::uint32_t next_object_id_ = 1u;
            std::uint32_t next_array_id_ = 1u;
            std::unordered_map<std::size_t, std::uint32_t> page_image_ids_;
            std::unordered_map<std::size_t, std::uint32_t> page_texture_ids_;
        };

        [[nodiscard]] std::expected<void, std::string> write_gzip_osgb_file(
            const std::filesystem::path& dst_path,
            const std::vector<std::uint8_t>& payload) {
            if (payload.size() > static_cast<std::size_t>(std::numeric_limits<uInt>::max())) {
                return std::unexpected(std::format(
                    "OSGB uncompressed payload exceeds zlib uInt limit ({} bytes) for '{}'",
                    payload.size(), core::path_to_utf8(dst_path)));
            }

            if (const auto parent = dst_path.parent_path(); !parent.empty()) {
                std::error_code ec;
                core::native_fs::create_directories(parent, ec);
                if (ec) {
                    return std::unexpected(std::format(
                        "Failed to create OSGB directory '{}': {}",
                        core::path_to_utf8(parent), ec.message()));
                }
            }

            // Open and verify stream BEFORE running deflate.
            std::ofstream out;
            if (!core::open_file_for_write(dst_path, std::ios::binary | std::ios::trunc, out) || !out) {
                return std::unexpected(std::format(
                    "Failed to open OSGB file for writing: '{}'",
                    core::path_to_utf8(dst_path)));
            }

            const std::uint32_t header[6] = {
                kOsgHeaderLow,
                kOsgHeaderHigh,
                kOsgWriteScene,
                kOsgVersion,
                kOsgAttributes,
                4u,
            };
            out.write(reinterpret_cast<const char*>(header), sizeof(header));
            out.write("zlib", 4);
            if (!out) {
                out.close();
                return std::unexpected(std::format(
                    "Failed writing OSGB header to '{}'", core::path_to_utf8(dst_path)));
            }

            z_stream strm{};
            const int init_rc = deflateInit2(
                &strm,
                kZlibLevel,
                Z_DEFLATED,
                15 + 16, // gzip framing matching OSG ZLibCompressor
                8,
                Z_DEFAULT_STRATEGY);
            if (init_rc != Z_OK) {
                out.close();
                return std::unexpected(std::format(
                    "zlib deflateInit2 failed ({}) for '{}'", init_rc, core::path_to_utf8(dst_path)));
            }

            strm.next_in = const_cast<Bytef*>(payload.data());
            strm.avail_in = static_cast<uInt>(payload.size());
            std::uint8_t chunk[kZlibChunkBytes];
            int ret = Z_OK;
            do {
                strm.next_out = chunk;
                strm.avail_out = static_cast<uInt>(sizeof(chunk));
                ret = deflate(&strm, Z_FINISH);
                if (ret == Z_STREAM_ERROR) {
                    (void)deflateEnd(&strm);
                    out.close();
                    return std::unexpected(std::format(
                        "zlib deflate failed (Z_STREAM_ERROR) for '{}'",
                        core::path_to_utf8(dst_path)));
                }
                const std::size_t have = sizeof(chunk) - static_cast<std::size_t>(strm.avail_out);
                if (have > 0u) {
                    out.write(reinterpret_cast<const char*>(chunk), static_cast<std::streamsize>(have));
                    if (!out) {
                        (void)deflateEnd(&strm);
                        out.close();
                        return std::unexpected(std::format(
                            "Failed writing compressed OSGB payload to '{}'",
                            core::path_to_utf8(dst_path)));
                    }
                }
            } while (strm.avail_out == 0u);

            (void)deflateEnd(&strm);
            if (ret != Z_STREAM_END) {
                out.close();
                return std::unexpected(std::format(
                    "zlib deflate did not reach Z_STREAM_END ({}) for '{}'",
                    ret, core::path_to_utf8(dst_path)));
            }

            out.flush();
            if (!out) {
                out.close();
                return std::unexpected(std::format(
                    "Failed flushing OSGB file '{}'", core::path_to_utf8(dst_path)));
            }
            out.close();
            if (out.fail()) {
                return std::unexpected(std::format(
                    "Failed closing OSGB file '{}'", core::path_to_utf8(dst_path)));
            }
            return {};
        }

        [[nodiscard]] std::expected<void, std::string> write_metadata_xml(
            const std::filesystem::path& dst_path,
            const OsgbWriteOptions& options) {
            std::ofstream out;
            if (!core::open_file_for_write(dst_path, std::ios::binary | std::ios::trunc, out) || !out) {
                return std::unexpected(std::format(
                    "Failed to open metadata.xml for writing: '{}'",
                    core::path_to_utf8(dst_path)));
            }
            const std::string xml = std::format(
                "<?xml version=\"1.0\" encoding=\"utf-8\"?>\n"
                "<ModelMetadata version=\"1\">\n"
                "\t<SRS>{}</SRS>\n"
                "\t<SRSOrigin>{},{},{}</SRSOrigin>\n"
                "</ModelMetadata>\n",
                escape_xml(options.srs),
                format_origin_component(options.srs_origin.x),
                format_origin_component(options.srs_origin.y),
                format_origin_component(options.srs_origin.z));
            out.write(xml.data(), static_cast<std::streamsize>(xml.size()));
            out.flush();
            if (!out) {
                out.close();
                return std::unexpected(std::format(
                    "Failed writing metadata.xml to '{}'", core::path_to_utf8(dst_path)));
            }
            out.close();
            if (out.fail()) {
                return std::unexpected(std::format(
                    "Failed closing metadata.xml '{}'", core::path_to_utf8(dst_path)));
            }
            return {};
        }

        struct GroupedGeometry {
            std::int32_t local_page = -1;
            std::vector<std::uint32_t> indices;
            std::vector<glm::vec3> vertices;
            std::vector<glm::vec3> normals;
            std::vector<glm::u8vec4> colors;
            std::vector<glm::vec2> uvs;
        };

        [[nodiscard]] std::expected<std::vector<GroupedGeometry>, std::string> build_node_geometries(
            const HlodNode& node) {
            const TriangleMesh& mesh = node.mesh;
            const std::size_t nv = mesh.vertices.size();
            const std::size_t nf = mesh.faces.size();
            if (!mesh.normals.empty() && mesh.normals.size() != nv) {
                return std::unexpected(std::format(
                    "HLOD node '{}' has mismatched normals count ({} vs {} vertices)",
                    node.id, mesh.normals.size(), nv));
            }
            if (!mesh.colors.empty() && mesh.colors.size() != nv) {
                return std::unexpected(std::format(
                    "HLOD node '{}' has mismatched colors count ({} vs {} vertices)",
                    node.id, mesh.colors.size(), nv));
            }
            if (!mesh.uvs.empty() && mesh.uvs.size() != nv) {
                return std::unexpected(std::format(
                    "HLOD node '{}' has mismatched UVs count ({} vs {} vertices)",
                    node.id, mesh.uvs.size(), nv));
            }
            const bool has_normals = !mesh.normals.empty();
            const bool has_colors = !mesh.colors.empty();
            const bool has_uvs = !mesh.uvs.empty();
            const bool has_face_page = !mesh.face_page.empty();

            if (has_face_page && mesh.face_page.size() != nf) {
                return std::unexpected(std::format(
                    "HLOD node '{}' has mismatched face_page count ({} vs {} faces)",
                    node.id, mesh.face_page.size(), nf));
            }

            // Group faces strictly by texture page so each page emits at most ONE osg::Geometry
            // and ONE embedded JPEG.
            std::map<std::int32_t, std::vector<std::size_t>> page_faces;
            for (std::size_t fi = 0; fi < nf; ++fi) {
                const auto& f = mesh.faces[fi];
                if (f.x >= nv || f.y >= nv || f.z >= nv) {
                    return std::unexpected(std::format(
                        "HLOD node '{}' face {} has out-of-range vertex index ({}, {}, {}) for {} vertices",
                        node.id, fi, f.x, f.y, f.z, nv));
                }
                const std::int32_t page = has_face_page ? mesh.face_page[fi] : -1;
                if (page >= 0 && !has_uvs) {
                    return std::unexpected(std::format(
                        "HLOD node '{}' references texture page {} without per-vertex UVs",
                        node.id, page));
                }
                page_faces[page >= 0 ? page : -1].push_back(fi);
            }

            constexpr std::uint32_t kUnmapped = std::numeric_limits<std::uint32_t>::max();
            std::vector<std::uint32_t> remap(nv, kUnmapped);
            std::vector<std::uint32_t> touched;
            std::vector<GroupedGeometry> groups;
            groups.reserve(page_faces.size());

            for (const auto& [page_key, face_indices] : page_faces) {
                GroupedGeometry gg;
                gg.local_page = page_key;
                gg.indices.reserve(face_indices.size() * 3u);
                touched.clear();

                for (const std::size_t fi : face_indices) {
                    const glm::uvec3& f = mesh.faces[fi];
                    const std::uint32_t corners[3] = {f.x, f.y, f.z};
                    for (const std::uint32_t src_v : corners) {
                        std::uint32_t dst_v = remap[src_v];
                        if (dst_v == kUnmapped) {
                            dst_v = static_cast<std::uint32_t>(gg.vertices.size());
                            remap[src_v] = dst_v;
                            touched.push_back(src_v);
                            const glm::dvec3 shifted = glm::dvec3(mesh.vertices[src_v]) - node.local_origin;
                            gg.vertices.emplace_back(
                                static_cast<float>(shifted.x),
                                static_cast<float>(shifted.y),
                                static_cast<float>(shifted.z));
                            if (has_normals) {
                                gg.normals.push_back(mesh.normals[src_v]);
                            }
                            if (page_key >= 0) {
                                const glm::vec2& uv = mesh.uvs[src_v];
                                gg.uvs.emplace_back(uv.x, 1.0f - uv.y); // OpenGL V-flip
                            } else if (has_colors) {
                                const glm::u8vec3& c = mesh.colors[src_v];
                                gg.colors.emplace_back(c.r, c.g, c.b, std::uint8_t{255u});
                            }
                        }
                        gg.indices.push_back(dst_v);
                    }
                }

                for (const std::uint32_t src_v : touched) {
                    remap[src_v] = kUnmapped;
                }
                groups.push_back(std::move(gg));
            }
            return groups;
        }

        [[nodiscard]] std::expected<void, std::string> write_geode(
            OsgV91Writer& w,
            const HlodNode& node,
            const std::size_t node_page_offset,
            const PageStore& page_store,
            const std::vector<GroupedGeometry>& groups) {
            w.write_object_header("osg::Geode", w.alloc_object_id());
            w.write_object_fields();
            w.write_node_fields();

            w.write_bool(!groups.empty());
            if (groups.empty()) {
                return {};
            }
            w.write_pod(static_cast<std::uint32_t>(groups.size()));

            for (const GroupedGeometry& gg : groups) {
                std::vector<std::uint8_t> jpeg;
                std::size_t global_page = 0u;
                std::string image_filename;
                if (gg.local_page >= 0) {
                    global_page = node_page_offset + static_cast<std::size_t>(gg.local_page);
                    auto jpg_res = page_store.read_jpeg(global_page);
                    if (!jpg_res) {
                        return std::unexpected(std::format(
                            "Failed reading JPEG page {} for HLOD node '{}': {}",
                            global_page, node.id, jpg_res.error()));
                    }
                    jpeg = std::move(*jpg_res);
                    image_filename = std::format("{}_p{}.jpg", node.id, gg.local_page);
                }

                w.write_object_header("osg::Geometry", w.alloc_object_id());
                w.write_object_fields();
                // osg::Drawable (v91 < 142: NOT derived from osg::Node!)
                w.write_bool(true); // StateSet
                if (gg.local_page >= 0) {
                    w.write_textured_stateset(global_page, image_filename, jpeg);
                } else {
                    w.write_untextured_stateset();
                }
                w.write_bool(false); // InitialBound
                w.write_bool(false); // ComputeBoundingBoxCallback
                w.write_bool(false); // Shape
                w.write_bool(true);  // SupportsDisplayList
                w.write_bool(false); // UseDisplayList
                w.write_bool(true);  // UseVertexBufferObjects
                w.write_bool(false); // UpdateCallback
                w.write_bool(false); // EventCallback
                w.write_bool(false); // CullCallback
                w.write_bool(false); // DrawCallback

                // osg::Geometry (v91 < 112: inline PrimitiveSetList + ArrayData)
                w.write_pod(std::uint32_t{1}); // 1 DrawElementsUInt
                w.write_pod(kIdDrawElementsUInt);
                w.write_pod(kGlTriangles);
                // No numInstances in v91 (<= 96).
                if (gg.indices.size() > static_cast<std::size_t>(std::numeric_limits<std::int32_t>::max())) {
                    return std::unexpected(std::format(
                        "HLOD node '{}' geometry index count exceeds int32 limit", node.id));
                }
                w.write_pod(static_cast<std::int32_t>(gg.indices.size()));
                if (!gg.indices.empty()) {
                    w.write_bytes(gg.indices.data(), gg.indices.size() * sizeof(std::uint32_t));
                }

                w.write_array_data_vec3(gg.vertices); // VertexData
                if (!gg.normals.empty()) {
                    w.write_array_data_vec3(gg.normals); // NormalData
                } else {
                    w.write_bool(false);
                }
                if (!gg.colors.empty()) {
                    w.write_array_data_vec4ub(gg.colors); // ColorData
                } else {
                    w.write_bool(false);
                }
                w.write_bool(false); // SecondaryColorData
                w.write_bool(false); // FogCoordData
                if (!gg.uvs.empty()) {
                    w.write_bool(true);            // TexCoordData active
                    w.write_pod(std::uint32_t{1}); // unit 0 only
                    w.write_array_data_vec2(gg.uvs);
                } else {
                    w.write_bool(false);
                }
                w.write_bool(false); // VertexAttribData
                w.write_bool(false); // FastPathHint (1 bool byte in v91)
            }
            return {};
        }

        [[nodiscard]] std::expected<std::vector<std::uint8_t>, std::string> serialize_hlod_node(
            const HlodTree& tree,
            const int node_idx,
            const std::size_t node_page_offset,
            const PageStore& page_store) {
            const HlodNode& node = tree.nodes[static_cast<std::size_t>(node_idx)];
            auto groups_res = build_node_geometries(node);
            if (!groups_res) {
                return std::unexpected(groups_res.error());
            }

            OsgV91Writer w;
            // osg::Group
            w.write_object_header("osg::Group", w.alloc_object_id());
            w.write_object_fields();
            w.write_node_fields();
            w.write_bool(true);
            w.write_pod(std::uint32_t{1});

            // osg::MatrixTransform
            w.write_object_header("osg::MatrixTransform", w.alloc_object_id());
            w.write_object_fields();
            w.write_node_fields();
            w.write_bool(true);
            w.write_pod(std::uint32_t{1});

            if (node.children.empty()) {
                // Leaf node: omit degenerate PagedLOD wrapper (Group -> MatrixTransform -> Geode).
                if (auto gr = write_geode(w, node, node_page_offset, page_store, *groups_res); !gr) {
                    return std::unexpected(gr.error());
                }
            } else {
                // Non-leaf node: Group -> MatrixTransform -> PagedLOD (inline Geode child 0 + external children).
                w.write_object_header("osg::PagedLOD", w.alloc_object_id());
                w.write_object_fields();
                w.write_node_fields();
                // osg::LOD
                w.write_pod(kCenterModeUserDefined);
                w.write_bool(true); // UserCenter
                const glm::dvec3 local_center = node.sphere_center - node.local_origin;
                w.write_pod(local_center.x);
                w.write_pod(local_center.y);
                w.write_pod(local_center.z);
                w.write_pod(node.sphere_radius);
                w.write_pod(kRangeModePixelSizeOnScreen);
                w.write_bool(true); // RangeList
                const std::uint32_t num_ranges = static_cast<std::uint32_t>(1u + node.children.size());
                w.write_pod(num_ranges);
                w.write_pod(0.0f);
                w.write_pod(node.switch_px);
                for (std::size_t ci = 0; ci < node.children.size(); ++ci) {
                    w.write_pod(node.switch_px);
                    w.write_pod(std::numeric_limits<float>::max());
                }
                // osg::PagedLOD (no osg::Group, no FrameNumberOfLastTraversal at v91 >= 70)
                w.write_bool(true);  // DatabasePath UserSerializer always checked true
                w.write_bool(false); // empty DatabasePath -> relative to current file directory
                w.write_pod(std::uint32_t{1}); // NumChildrenThatCannotBeExpired = 1 (protect inline child 0)
                w.write_bool(false);           // DisableExternalChildrenPaging
                w.write_bool(true);            // RangeDataList
                w.write_pod(num_ranges);
                w.write_string({}); // child 0 is inline
                for (const int child_idx : node.children) {
                    const HlodNode& child = tree.nodes[static_cast<std::size_t>(child_idx)];
                    w.write_string(child.id + ".osgb");
                }
                w.write_pod(num_ranges); // PriorityList
                for (std::uint32_t i = 0; i < num_ranges; ++i) {
                    w.write_pod(0.0f);
                    w.write_pod(1.0f);
                }
                // Inline Children: child 0 Geode.
                w.write_bool(true);
                w.write_pod(std::uint32_t{1});
                if (auto gr = write_geode(w, node, node_page_offset, page_store, *groups_res); !gr) {
                    return std::unexpected(gr.error());
                }
            }

            // Transform::ReferenceFrame and MatrixTransform::Matrix follow Group::Children.
            w.write_pod(kReferenceFrameRelative);
            w.write_translation_matrix(node.local_origin);
            return std::vector<std::uint8_t>(w.buffer());
        }

        [[nodiscard]] std::vector<std::uint8_t> serialize_model_root(const HlodTree& tree) {
            OsgV91Writer w;
            w.write_object_header("osg::Group", w.alloc_object_id());
            w.write_object_fields();
            w.write_node_fields();
            w.write_bool(true);
            w.write_pod(static_cast<std::uint32_t>(tree.macro_roots.size()));

            for (const int root_idx : tree.macro_roots) {
                const HlodNode& root = tree.nodes[static_cast<std::size_t>(root_idx)];
                w.write_object_header("osg::PagedLOD", w.alloc_object_id());
                w.write_object_fields();
                w.write_node_fields();
                // osg::LOD (world ENU coordinates, no parent MatrixTransform)
                w.write_pod(kCenterModeUserDefined);
                w.write_bool(true); // UserCenter
                w.write_pod(root.sphere_center.x);
                w.write_pod(root.sphere_center.y);
                w.write_pod(root.sphere_center.z);
                w.write_pod(root.sphere_radius);
                w.write_pod(kRangeModePixelSizeOnScreen);
                w.write_bool(true); // RangeList
                w.write_pod(std::uint32_t{1});
                w.write_pod(0.0f);
                w.write_pod(std::numeric_limits<float>::max());
                // osg::PagedLOD
                w.write_bool(true);  // DatabasePath check
                w.write_bool(false); // empty DatabasePath
                w.write_pod(std::uint32_t{0}); // NumChildrenThatCannotBeExpired = 0 (all external)
                w.write_bool(false);           // DisableExternalChildrenPaging
                w.write_bool(true);            // RangeDataList
                w.write_pod(std::uint32_t{1});
                w.write_string("Data/" + root.id + "/" + root.id + ".osgb");
                w.write_pod(std::uint32_t{1});
                w.write_pod(0.0f);
                w.write_pod(1.0f);
                w.write_bool(false); // No inline children
            }
            return std::vector<std::uint8_t>(w.buffer());
        }

        struct ValidatedTreePlan {
            std::vector<std::size_t> page_offsets;
            std::vector<int> reachable_nodes;
            std::vector<std::string> node_macro_dir;
        };

        [[nodiscard]] std::expected<ValidatedTreePlan, std::string> validate_tree_and_build_plan(
            const HlodTree& tree,
            const PageStore& page_store,
            const std::span<const std::size_t> explicit_page_offsets,
            const OsgbWriteOptions& options) {
            if (tree.nodes.empty() || tree.macro_roots.empty()) {
                return std::unexpected("Cannot export an empty HlodTree");
            }
            if (!is_finite_dvec3(options.srs_origin)) {
                return std::unexpected("OSGB srs_origin contains non-finite values");
            }
            if (!explicit_page_offsets.empty() && explicit_page_offsets.size() != tree.nodes.size()) {
                return std::unexpected(std::format(
                    "node_page_offsets size ({}) does not match HlodTree node count ({})",
                    explicit_page_offsets.size(), tree.nodes.size()));
            }

            ValidatedTreePlan plan;
            plan.page_offsets.resize(tree.nodes.size(), 0u);
            plan.node_macro_dir.resize(tree.nodes.size());

            // Validate/infer sequential page offsets across tree.nodes.
            std::size_t running_page = 0u;
            bool any_textured_face = false;
            for (std::size_t ni = 0; ni < tree.nodes.size(); ++ni) {
                const HlodNode& node = tree.nodes[ni];
                if (!explicit_page_offsets.empty()) {
                    plan.page_offsets[ni] = explicit_page_offsets[ni];
                } else {
                    plan.page_offsets[ni] = running_page;
                }

                std::int32_t max_page = -1;
                if (!node.mesh.face_page.empty()) {
                    if (node.mesh.face_page.size() != node.mesh.faces.size()) {
                        return std::unexpected(std::format(
                            "HLOD node '{}' face_page size ({}) != face count ({})",
                            node.id, node.mesh.face_page.size(), node.mesh.faces.size()));
                    }
                    for (const std::int32_t fp : node.mesh.face_page) {
                        if (fp >= 0) {
                            any_textured_face = true;
                            max_page = std::max(max_page, fp);
                            const std::size_t gp = plan.page_offsets[ni] + static_cast<std::size_t>(fp);
                            if (gp >= page_store.page_count()) {
                                return std::unexpected(std::format(
                                    "HLOD node '{}' references global texture page {} >= PageStore capacity {}",
                                    node.id, gp, page_store.page_count()));
                            }
                        }
                    }
                }
                if (explicit_page_offsets.empty() && max_page >= 0) {
                    running_page += static_cast<std::size_t>(max_page) + 1u;
                }
            }
            if (any_textured_face && !page_store.is_open()) {
                return std::unexpected("PageStore must be open when exporting textured OSGB nodes");
            }

            // Walk macro_roots to validate reachability, acyclicity, unique ownership, and safe IDs.
            std::vector<std::uint8_t> visited(tree.nodes.size(), 0u);
            std::set<std::string> seen_macro_dirs;
            for (const int root_idx : tree.macro_roots) {
                if (root_idx < 0 || static_cast<std::size_t>(root_idx) >= tree.nodes.size()) {
                    return std::unexpected(std::format(
                        "HlodTree macro_root index {} out of range ({})",
                        root_idx, tree.nodes.size()));
                }
                const HlodNode& root = tree.nodes[static_cast<std::size_t>(root_idx)];
                if (!is_safe_osgb_id(root.id)) {
                    return std::unexpected(std::format("Invalid macro-root OSGB id '{}'", root.id));
                }
                if (!seen_macro_dirs.insert(root.id).second) {
                    return std::unexpected(std::format("Duplicate macro-root OSGB id '{}'", root.id));
                }

                std::set<std::string> seen_in_macro;
                std::vector<int> stack{root_idx};
                while (!stack.empty()) {
                    const int cur_idx = stack.back();
                    stack.pop_back();
                    const auto cur_u = static_cast<std::size_t>(cur_idx);
                    if (visited[cur_u] != 0u) {
                        return std::unexpected(std::format(
                            "HlodTree contains a cycle or shared child referencing node index {}", cur_idx));
                    }
                    visited[cur_u] = 1u;
                    const HlodNode& node = tree.nodes[cur_u];
                    if (!is_safe_osgb_id(node.id)) {
                        return std::unexpected(std::format("Invalid HLOD node id '{}'", node.id));
                    }
                    if (!seen_in_macro.insert(node.id).second) {
                        return std::unexpected(std::format(
                            "Duplicate HLOD node id '{}' inside macro-tile '{}'", node.id, root.id));
                    }
                    if (!is_finite_dvec3(node.local_origin) ||
                        !is_finite_dvec3(node.sphere_center) ||
                        !std::isfinite(node.sphere_radius) || node.sphere_radius < 0.0) {
                        return std::unexpected(std::format(
                            "HLOD node '{}' has invalid origin or bounding sphere", node.id));
                    }
                    if (!node.children.empty() &&
                        (!std::isfinite(node.switch_px) || !(node.switch_px > 0.0f))) {
                        return std::unexpected(std::format(
                            "Non-leaf HLOD node '{}' has invalid switch_px {}", node.id, node.switch_px));
                    }
                    if (node.mesh.faces.empty()) {
                        return std::unexpected(std::format("HLOD node '{}' has empty mesh", node.id));
                    }
                    if (!node.mesh.normals.empty() && node.mesh.normals.size() != node.mesh.vertices.size()) {
                        return std::unexpected(std::format(
                            "HLOD node '{}' normals count mismatch", node.id));
                    }
                    if (!node.mesh.uvs.empty() && node.mesh.uvs.size() != node.mesh.vertices.size()) {
                        return std::unexpected(std::format(
                            "HLOD node '{}' UVs count mismatch", node.id));
                    }
                    if (!node.mesh.colors.empty() && node.mesh.colors.size() != node.mesh.vertices.size()) {
                        return std::unexpected(std::format(
                            "HLOD node '{}' colors count mismatch", node.id));
                    }

                    plan.node_macro_dir[cur_u] = root.id;
                    plan.reachable_nodes.push_back(cur_idx);

                    for (const int child_idx : node.children) {
                        if (child_idx < 0 || static_cast<std::size_t>(child_idx) >= tree.nodes.size()) {
                            return std::unexpected(std::format(
                                "HLOD node '{}' references out-of-range child index {}",
                                node.id, child_idx));
                        }
                        stack.push_back(child_idx);
                    }
                }
            }
            return plan;
        }

    } // namespace

    std::expected<std::filesystem::path, std::string>
    write_osgb_hlod_atomic_with_page_offsets(
        const std::filesystem::path& output_dir,
        const HlodTree& tree,
        const PageStore& page_store,
        const std::span<const std::size_t> node_page_offsets,
        const OsgbWriteOptions& options,
        const MeshProgressCallback& progress,
        const std::stop_token stop) {
        static_assert(std::endian::native == std::endian::little,
                      "write_osgb_hlod_atomic assumes little-endian host");

        if (stop.stop_requested()) {
            return std::unexpected("OSGB export cancelled");
        }
        if (output_dir.empty()) {
            return std::unexpected("OSGB output directory is empty");
        }

        auto plan_res = validate_tree_and_build_plan(tree, page_store, node_page_offsets, options);
        if (!plan_res) {
            return std::unexpected(plan_res.error());
        }
        const ValidatedTreePlan& plan = *plan_res;

        {
            const auto out_exists = checked_exists(output_dir, "OSGB output path");
            if (!out_exists) {
                return std::unexpected(out_exists.error());
            }
            if (*out_exists) {
                std::error_code ec;
                const bool is_dir = core::native_fs::is_directory(output_dir, ec);
                if (ec) {
                    return std::unexpected(std::format(
                        "Failed checking whether OSGB output path '{}' is a directory: {}",
                        core::path_to_utf8(output_dir), ec.message()));
                }
                if (!is_dir) {
                    return std::unexpected(std::format(
                        "OSGB output path '{}' exists and is not a directory",
                        core::path_to_utf8(output_dir)));
                }
            } else {
                std::error_code ec;
                core::native_fs::create_directories(output_dir, ec);
                if (ec) {
                    return std::unexpected(std::format(
                        "Failed to create OSGB output directory '{}': {}",
                        core::path_to_utf8(output_dir), ec.message()));
                }
            }
        }

        const std::filesystem::path pending_dir = output_dir / ".osgb.pending";
        const std::filesystem::path pending_data = pending_dir / "Data";
        const std::filesystem::path pending_model = pending_dir / "Model.osgb";
        const std::filesystem::path pending_meta = pending_dir / "metadata.xml";
        const std::filesystem::path final_data = output_dir / "Data";
        const std::filesystem::path old_data = output_dir / ".osgb.old_data";
        const std::filesystem::path final_model = output_dir / "Model.osgb";
        const std::filesystem::path old_model = output_dir / ".osgb.old_model";
        const std::filesystem::path final_meta = output_dir / "metadata.xml";
        const std::filesystem::path old_meta = output_dir / ".osgb.old_meta";

        auto clear_stale_backup = [](const std::filesystem::path& backup_path,
                                     const std::filesystem::path& live_path,
                                     const std::string_view label,
                                     const bool is_dir) -> std::expected<void, std::string> {
            const auto bk_exists = checked_exists(backup_path, label);
            if (!bk_exists) {
                return std::unexpected(bk_exists.error());
            }
            if (!*bk_exists) {
                return {};
            }
            const auto live_exists = checked_exists(live_path, "live OSGB artifact");
            if (!live_exists) {
                return std::unexpected(live_exists.error());
            }
            if (!*live_exists) {
                return std::unexpected(std::format(
                    "Found interrupted publish backup '{}' without '{}'; recover before re-exporting",
                    core::path_to_utf8(backup_path), core::path_to_utf8(live_path)));
            }
            return is_dir ? checked_remove_all(backup_path, label)
                          : checked_remove_file(backup_path, label);
        };

        if (auto r = clear_stale_backup(old_data, final_data, "stale OSGB Data backup", true); !r) {
            return std::unexpected(r.error());
        }
        if (auto r = clear_stale_backup(old_model, final_model, "stale Model.osgb backup", false); !r) {
            return std::unexpected(r.error());
        }
        if (auto r = clear_stale_backup(old_meta, final_meta, "stale metadata.xml backup", false); !r) {
            return std::unexpected(r.error());
        }

        if (auto r = checked_remove_all(pending_dir, "stale OSGB staging directory"); !r) {
            return std::unexpected(r.error());
        }
        {
            std::error_code ec;
            core::native_fs::create_directories(pending_data, ec);
            if (ec) {
                return std::unexpected(std::format(
                    "Failed to create staging directory '{}': {}",
                    core::path_to_utf8(pending_dir), ec.message()));
            }
        }

        PendingDirGuard pending_guard{pending_dir, true};

        // Pre-create all macro-tile subdirectories once so parallel tile writers never race on mkdir.
        {
            std::unordered_set<std::string> created_dirs;
            for (const int node_idx : plan.reachable_nodes) {
                const std::string& dir_name = plan.node_macro_dir[static_cast<std::size_t>(node_idx)];
                if (created_dirs.insert(dir_name).second) {
                    const std::filesystem::path dir_path = pending_data / core::utf8_to_path(dir_name);
                    std::error_code ec;
                    core::native_fs::create_directories(dir_path, ec);
                    if (ec) {
                        return std::unexpected(std::format(
                            "Failed to create OSGB tile directory '{}': {}",
                            core::path_to_utf8(dir_path), ec.message()));
                    }
                }
            }
        }

        const std::size_t total_nodes = plan.reachable_nodes.size();
        std::atomic<bool> failed{false};
        std::atomic<std::size_t> written_count{0u};
        std::mutex err_mutex;
        std::string first_error;
        std::mutex progress_mutex;

        tbb::parallel_for(
            tbb::blocked_range<std::size_t>(0u, total_nodes, 1u),
            [&](const tbb::blocked_range<std::size_t>& range) {
                for (std::size_t i = range.begin(); i < range.end(); ++i) {
                    if (failed.load(std::memory_order_relaxed)) {
                        return;
                    }
                    if (stop.stop_requested()) {
                        std::lock_guard<std::mutex> lk(err_mutex);
                        if (first_error.empty()) {
                            first_error = "OSGB export cancelled";
                        }
                        failed.store(true, std::memory_order_release);
                        return;
                    }
                    const int node_idx = plan.reachable_nodes[i];
                    const auto node_u = static_cast<std::size_t>(node_idx);
                    const HlodNode& node = tree.nodes[node_u];

                    auto bytes_res = serialize_hlod_node(tree, node_idx, plan.page_offsets[node_u], page_store);
                    if (!bytes_res) {
                        std::lock_guard<std::mutex> lk(err_mutex);
                        if (first_error.empty()) {
                            first_error = bytes_res.error();
                        }
                        failed.store(true, std::memory_order_release);
                        return;
                    }

                    const std::filesystem::path node_path =
                        pending_data / core::utf8_to_path(plan.node_macro_dir[node_u]) /
                        core::utf8_to_path(node.id + ".osgb");
                    if (auto wr = write_gzip_osgb_file(node_path, *bytes_res); !wr) {
                        std::lock_guard<std::mutex> lk(err_mutex);
                        if (first_error.empty()) {
                            first_error = wr.error();
                        }
                        failed.store(true, std::memory_order_release);
                        return;
                    }

                    const std::size_t done = written_count.fetch_add(1u, std::memory_order_relaxed) + 1u;
                    if (progress) {
                        std::lock_guard<std::mutex> lk(progress_mutex);
                        const float pct = 90.0f * (static_cast<float>(done) /
                                                   static_cast<float>(std::max<std::size_t>(1u, total_nodes)));
                        progress({MeshStage::Exporting, pct, std::format("Wrote {}", node.id)});
                    }
                }
            });

        if (failed.load(std::memory_order_acquire)) {
            return std::unexpected(first_error.empty() ? "OSGB export failed" : first_error);
        }

        if (stop.stop_requested()) {
            return std::unexpected("OSGB export cancelled");
        }

        const std::vector<std::uint8_t> model_bytes = serialize_model_root(tree);
        if (auto wr = write_gzip_osgb_file(pending_model, model_bytes); !wr) {
            return std::unexpected(wr.error());
        }

        if (options.write_metadata) {
            if (auto mr = write_metadata_xml(pending_meta, options); !mr) {
                return std::unexpected(mr.error());
            }
        }

        // Payload-only atomic publish: never touch `<output_dir>/logs/` or sibling `.ply`/`.sog`.
        const auto has_final_data = checked_exists(final_data, "previous OSGB Data directory");
        if (!has_final_data) {
            return std::unexpected(has_final_data.error());
        }
        const auto has_final_model = checked_exists(final_model, "previous Model.osgb");
        if (!has_final_model) {
            return std::unexpected(has_final_model.error());
        }
        const auto has_final_meta = checked_exists(final_meta, "previous metadata.xml");
        if (!has_final_meta) {
            return std::unexpected(has_final_meta.error());
        }

        bool moved_old_data = false;
        bool moved_old_model = false;
        bool moved_old_meta = false;
        bool moved_new_data = false;
        bool moved_new_model = false;
        bool moved_new_meta = false;

        auto rollback = [&]() noexcept {
            std::error_code rb_ec;
            if (moved_new_meta) {
                rb_ec.clear();
                core::native_fs::rename(final_meta, pending_meta, rb_ec);
            }
            if (moved_old_meta) {
                rb_ec.clear();
                core::native_fs::rename(old_meta, final_meta, rb_ec);
            }
            if (moved_new_model) {
                rb_ec.clear();
                core::native_fs::rename(final_model, pending_model, rb_ec);
            }
            if (moved_old_model) {
                rb_ec.clear();
                core::native_fs::rename(old_model, final_model, rb_ec);
            }
            if (moved_new_data) {
                rb_ec.clear();
                core::native_fs::rename(final_data, pending_data, rb_ec);
            }
            if (moved_old_data) {
                rb_ec.clear();
                core::native_fs::rename(old_data, final_data, rb_ec);
            }
        };

        std::error_code ec;
        if (*has_final_data) {
            core::native_fs::rename(final_data, old_data, ec);
            if (ec) {
                return std::unexpected(std::format(
                    "Failed to stage previous Data directory '{}' aside: {}",
                    core::path_to_utf8(final_data), ec.message()));
            }
            moved_old_data = true;
        }
        if (*has_final_model) {
            core::native_fs::rename(final_model, old_model, ec);
            if (ec) {
                const std::string err_msg = ec.message();
                rollback();
                return std::unexpected(std::format(
                    "Failed to stage previous Model.osgb '{}' aside: {}",
                    core::path_to_utf8(final_model), err_msg));
            }
            moved_old_model = true;
        }
        if (*has_final_meta) {
            core::native_fs::rename(final_meta, old_meta, ec);
            if (ec) {
                const std::string err_msg = ec.message();
                rollback();
                return std::unexpected(std::format(
                    "Failed to stage previous metadata.xml '{}' aside: {}",
                    core::path_to_utf8(final_meta), err_msg));
            }
            moved_old_meta = true;
        }

        core::native_fs::rename(pending_data, final_data, ec);
        if (ec) {
            const std::string err_msg = ec.message();
            rollback();
            return std::unexpected(std::format(
                "Failed to publish OSGB Data directory '{}': {}",
                core::path_to_utf8(final_data), err_msg));
        }
        moved_new_data = true;

        core::native_fs::rename(pending_model, final_model, ec);
        if (ec) {
            const std::string err_msg = ec.message();
            rollback();
            return std::unexpected(std::format(
                "Failed to publish Model.osgb to '{}': {}",
                core::path_to_utf8(final_model), err_msg));
        }
        moved_new_model = true;

        if (options.write_metadata) {
            core::native_fs::rename(pending_meta, final_meta, ec);
            if (ec) {
                const std::string err_msg = ec.message();
                rollback();
                return std::unexpected(std::format(
                    "Failed to publish metadata.xml to '{}': {}",
                    core::path_to_utf8(final_meta), err_msg));
            }
            moved_new_meta = true;
        } else if (moved_old_meta) {
            if (auto rm = checked_remove_file(old_meta, "previous metadata.xml"); !rm) {
                rollback();
                return std::unexpected(rm.error());
            }
            moved_old_meta = false;
        }

        std::string cleanup_err;
        if (moved_old_data) {
            if (auto rm = checked_remove_all(old_data, "previous OSGB Data backup"); !rm) {
                cleanup_err = rm.error();
            }
        }
        if (moved_old_model) {
            if (auto rm = checked_remove_file(old_model, "previous Model.osgb backup"); !rm) {
                if (!cleanup_err.empty()) {
                    cleanup_err += "; ";
                }
                cleanup_err += rm.error();
            }
        }
        if (moved_old_meta) {
            if (auto rm = checked_remove_file(old_meta, "previous metadata.xml backup"); !rm) {
                if (!cleanup_err.empty()) {
                    cleanup_err += "; ";
                }
                cleanup_err += rm.error();
            }
        }
        pending_guard.active = false;
        if (auto rm = checked_remove_all(pending_dir, "OSGB staging directory"); !rm) {
            if (!cleanup_err.empty()) {
                cleanup_err += "; ";
            }
            cleanup_err += rm.error();
        }
        if (!cleanup_err.empty()) {
            return std::unexpected(std::format(
                "OSGB publish committed, but cleanup failed: {}", cleanup_err));
        }

        if (progress) {
            progress({MeshStage::Exporting, 100.0f, "OSGB export complete"});
        }
        return final_model;
    }

    std::expected<std::filesystem::path, std::string> write_osgb_hlod_atomic(
        const std::filesystem::path& output_dir,
        const HlodTree& tree,
        const PageStore& page_store,
        const OsgbWriteOptions& options,
        const MeshProgressCallback& progress,
        const std::stop_token stop) {
        return write_osgb_hlod_atomic_with_page_offsets(
            output_dir, tree, page_store, {}, options, progress, stop);
    }

    namespace {

        [[nodiscard]] bool is_safe_downward_rel_path(const std::string_view rel) noexcept {
            if (rel.empty() || rel.front() == '/' || rel.front() == '\\') {
                return false;
            }
            std::size_t pos = 0u;
            while (pos < rel.size()) {
                const std::size_t slash = rel.find_first_of("/\\", pos);
                const std::string_view seg =
                    (slash == std::string_view::npos) ? rel.substr(pos) : rel.substr(pos, slash - pos);
                if (seg.empty() || seg == "." || seg == ".." || seg.find(':') != std::string_view::npos) {
                    return false;
                }
                if (slash == std::string_view::npos) {
                    break;
                }
                pos = slash + 1u;
            }
            return true;
        }

        [[nodiscard]] std::expected<std::vector<std::uint8_t>, std::string> serialize_upper_pyramid_node_bytes(
            const HlodNode& node,
            const std::span<const std::string> child_data_rel_paths,
            const std::size_t node_page_offset,
            const PageStore& page_store) {
            if (!is_safe_osgb_id(node.id)) {
                return std::unexpected(std::format("Invalid upper pyramid OSGB node id '{}'", node.id));
            }
            if (!is_finite_dvec3(node.local_origin) ||
                !is_finite_dvec3(node.sphere_center) ||
                !std::isfinite(node.sphere_radius) || node.sphere_radius < 0.0) {
                return std::unexpected(std::format(
                    "Upper pyramid OSGB node '{}' has invalid origin or bounding sphere", node.id));
            }
            if (child_data_rel_paths.empty()) {
                return std::unexpected(std::format(
                    "Upper pyramid OSGB node '{}' must reference at least one child", node.id));
            }
            for (const std::string& rel : child_data_rel_paths) {
                if (!is_safe_downward_rel_path(rel)) {
                    return std::unexpected(std::format(
                        "Upper pyramid OSGB node '{}' has unsafe child path '{}'", node.id, rel));
                }
            }
            if (!std::isfinite(node.switch_px) || !(node.switch_px > 0.0f)) {
                return std::unexpected(std::format(
                    "Upper pyramid OSGB node '{}' has invalid switch_px {}", node.id, node.switch_px));
            }
            if (node.mesh.faces.empty()) {
                return std::unexpected(std::format(
                    "Upper pyramid OSGB node '{}' has empty mesh", node.id));
            }
            if (!node.mesh.normals.empty() && node.mesh.normals.size() != node.mesh.vertices.size()) {
                return std::unexpected(std::format(
                    "Upper pyramid OSGB node '{}' normals count mismatch ({} vs {} vertices)",
                    node.id, node.mesh.normals.size(), node.mesh.vertices.size()));
            }
            if (!node.mesh.uvs.empty() && node.mesh.uvs.size() != node.mesh.vertices.size()) {
                return std::unexpected(std::format(
                    "Upper pyramid OSGB node '{}' UVs count mismatch ({} vs {} vertices)",
                    node.id, node.mesh.uvs.size(), node.mesh.vertices.size()));
            }
            if (!node.mesh.colors.empty() && node.mesh.colors.size() != node.mesh.vertices.size()) {
                return std::unexpected(std::format(
                    "Upper pyramid OSGB node '{}' colors count mismatch ({} vs {} vertices)",
                    node.id, node.mesh.colors.size(), node.mesh.vertices.size()));
            }

            auto groups_res = build_node_geometries(node);
            if (!groups_res) {
                return std::unexpected(groups_res.error());
            }

            OsgV91Writer w;
            // osg::Group
            w.write_object_header("osg::Group", w.alloc_object_id());
            w.write_object_fields();
            w.write_node_fields();
            w.write_bool(true);
            w.write_pod(std::uint32_t{1});

            // osg::MatrixTransform
            w.write_object_header("osg::MatrixTransform", w.alloc_object_id());
            w.write_object_fields();
            w.write_node_fields();
            w.write_bool(true);
            w.write_pod(std::uint32_t{1});

            // osg::PagedLOD (inline Geode child 0 + external downward children relative to Data/)
            w.write_object_header("osg::PagedLOD", w.alloc_object_id());
            w.write_object_fields();
            w.write_node_fields();
            w.write_pod(kCenterModeUserDefined);
            w.write_bool(true);
            const glm::dvec3 local_center = node.sphere_center - node.local_origin;
            w.write_pod(local_center.x);
            w.write_pod(local_center.y);
            w.write_pod(local_center.z);
            w.write_pod(node.sphere_radius);
            w.write_pod(kRangeModePixelSizeOnScreen);
            w.write_bool(true);
            const auto num_ranges = static_cast<std::uint32_t>(1u + child_data_rel_paths.size());
            w.write_pod(num_ranges);
            w.write_pod(0.0f);
            w.write_pod(node.switch_px);
            for (std::size_t ci = 0; ci < child_data_rel_paths.size(); ++ci) {
                w.write_pod(node.switch_px);
                w.write_pod(std::numeric_limits<float>::max());
            }
            w.write_bool(true);  // DatabasePath check
            w.write_bool(false); // empty DatabasePath -> relative to Data/
            w.write_pod(std::uint32_t{1}); // NumChildrenThatCannotBeExpired = 1 (inline child 0)
            w.write_bool(false);           // DisableExternalChildrenPaging
            w.write_bool(true);            // RangeDataList
            w.write_pod(num_ranges);
            w.write_string({});
            for (const std::string& rel : child_data_rel_paths) {
                w.write_string(rel);
            }
            w.write_pod(num_ranges);
            for (std::uint32_t i = 0; i < num_ranges; ++i) {
                w.write_pod(0.0f);
                w.write_pod(1.0f);
            }
            w.write_bool(true);
            w.write_pod(std::uint32_t{1});
            if (auto gr = write_geode(w, node, node_page_offset, page_store, *groups_res); !gr) {
                return std::unexpected(gr.error());
            }

            w.write_pod(kReferenceFrameRelative);
            w.write_translation_matrix(node.local_origin);
            return std::vector<std::uint8_t>(w.buffer());
        }

        [[nodiscard]] std::expected<std::vector<std::uint8_t>, std::string> serialize_model_root_refs(
            const std::span<const OsgbRootRef> roots) {
            if (roots.empty()) {
                return std::unexpected("Cannot serialize Model.osgb with zero top-level roots");
            }
            OsgV91Writer w;
            w.write_object_header("osg::Group", w.alloc_object_id());
            w.write_object_fields();
            w.write_node_fields();
            w.write_bool(true);
            w.write_pod(static_cast<std::uint32_t>(roots.size()));

            for (const OsgbRootRef& root : roots) {
                if (!is_safe_downward_rel_path(root.data_rel_path)) {
                    return std::unexpected(std::format(
                        "Unsafe OSGB root relative path '{}'", root.data_rel_path));
                }
                if (!is_finite_dvec3(root.sphere_center) ||
                    !std::isfinite(root.sphere_radius) || root.sphere_radius < 0.0) {
                    return std::unexpected(std::format(
                        "Invalid OSGB root bounding sphere for '{}'", root.id));
                }
                w.write_object_header("osg::PagedLOD", w.alloc_object_id());
                w.write_object_fields();
                w.write_node_fields();
                w.write_pod(kCenterModeUserDefined);
                w.write_bool(true);
                w.write_pod(root.sphere_center.x);
                w.write_pod(root.sphere_center.y);
                w.write_pod(root.sphere_center.z);
                w.write_pod(root.sphere_radius);
                w.write_pod(kRangeModePixelSizeOnScreen);
                w.write_bool(true);
                w.write_pod(std::uint32_t{1});
                w.write_pod(0.0f);
                w.write_pod(std::numeric_limits<float>::max());
                w.write_bool(true);
                w.write_bool(false);
                w.write_pod(std::uint32_t{0});
                w.write_bool(false);
                w.write_bool(true);
                w.write_pod(std::uint32_t{1});
                w.write_string("Data/" + root.data_rel_path);
                w.write_pod(std::uint32_t{1});
                w.write_pod(0.0f);
                w.write_pod(1.0f);
                w.write_bool(false);
            }
            return std::vector<std::uint8_t>(w.buffer());
        }

    } // namespace

    OsgbStreamingWriter::~OsgbStreamingWriter() noexcept {
        abort();
    }

    OsgbStreamingWriter::OsgbStreamingWriter(OsgbStreamingWriter&& other) noexcept
        : output_dir_(std::move(other.output_dir_)),
          pending_dir_(std::move(other.pending_dir_)),
          pending_data_(std::move(other.pending_data_)),
          options_(std::move(other.options_)),
          active_(other.active_) {
        other.active_ = false;
    }

    OsgbStreamingWriter& OsgbStreamingWriter::operator=(OsgbStreamingWriter&& other) noexcept {
        if (this != &other) {
            abort();
            output_dir_ = std::move(other.output_dir_);
            pending_dir_ = std::move(other.pending_dir_);
            pending_data_ = std::move(other.pending_data_);
            options_ = std::move(other.options_);
            active_ = other.active_;
            other.active_ = false;
        }
        return *this;
    }

    void OsgbStreamingWriter::abort() noexcept {
        if (active_ && !pending_dir_.empty()) {
            remove_all_best_effort(pending_dir_);
        }
        active_ = false;
    }

    std::expected<OsgbStreamingWriter, std::string> OsgbStreamingWriter::begin(
        const std::filesystem::path& output_dir,
        const OsgbWriteOptions& options) {
        static_assert(std::endian::native == std::endian::little,
                      "OsgbStreamingWriter assumes little-endian host");
        if (output_dir.empty()) {
            return std::unexpected("OSGB output directory is empty");
        }
        if (!is_finite_dvec3(options.srs_origin)) {
            return std::unexpected("OSGB srs_origin contains non-finite values");
        }

        const auto out_exists = checked_exists(output_dir, "OSGB output path");
        if (!out_exists) {
            return std::unexpected(out_exists.error());
        }
        if (*out_exists) {
            std::error_code ec;
            const bool is_dir = core::native_fs::is_directory(output_dir, ec);
            if (ec) {
                return std::unexpected(std::format(
                    "Failed checking whether OSGB output path '{}' is a directory: {}",
                    core::path_to_utf8(output_dir), ec.message()));
            }
            if (!is_dir) {
                return std::unexpected(std::format(
                    "OSGB output path '{}' exists and is not a directory",
                    core::path_to_utf8(output_dir)));
            }
        } else {
            std::error_code ec;
            core::native_fs::create_directories(output_dir, ec);
            if (ec) {
                return std::unexpected(std::format(
                    "Failed to create OSGB output directory '{}': {}",
                    core::path_to_utf8(output_dir), ec.message()));
            }
        }

        const std::filesystem::path pending_dir = output_dir / ".osgb.pending";
        const std::filesystem::path pending_data = pending_dir / "Data";
        const std::filesystem::path final_data = output_dir / "Data";
        const std::filesystem::path old_data = output_dir / ".osgb.old_data";
        const std::filesystem::path final_model = output_dir / "Model.osgb";
        const std::filesystem::path old_model = output_dir / ".osgb.old_model";
        const std::filesystem::path final_meta = output_dir / "metadata.xml";
        const std::filesystem::path old_meta = output_dir / ".osgb.old_meta";

        auto clear_stale_backup = [](const std::filesystem::path& backup_path,
                                     const std::filesystem::path& live_path,
                                     const std::string_view label,
                                     const bool is_dir) -> std::expected<void, std::string> {
            const auto bk_exists = checked_exists(backup_path, label);
            if (!bk_exists) {
                return std::unexpected(bk_exists.error());
            }
            if (!*bk_exists) {
                return {};
            }
            const auto live_exists = checked_exists(live_path, "live OSGB artifact");
            if (!live_exists) {
                return std::unexpected(live_exists.error());
            }
            if (!*live_exists) {
                return std::unexpected(std::format(
                    "Found interrupted publish backup '{}' without '{}'; recover before re-exporting",
                    core::path_to_utf8(backup_path), core::path_to_utf8(live_path)));
            }
            return is_dir ? checked_remove_all(backup_path, label)
                          : checked_remove_file(backup_path, label);
        };

        if (auto r = clear_stale_backup(old_data, final_data, "stale OSGB Data backup", true); !r) {
            return std::unexpected(r.error());
        }
        if (auto r = clear_stale_backup(old_model, final_model, "stale Model.osgb backup", false); !r) {
            return std::unexpected(r.error());
        }
        if (auto r = clear_stale_backup(old_meta, final_meta, "stale metadata.xml backup", false); !r) {
            return std::unexpected(r.error());
        }
        if (auto r = checked_remove_all(pending_dir, "stale OSGB staging directory"); !r) {
            return std::unexpected(r.error());
        }

        std::error_code ec;
        core::native_fs::create_directories(pending_data, ec);
        if (ec) {
            return std::unexpected(std::format(
                "Failed to create staging directory '{}': {}",
                core::path_to_utf8(pending_data), ec.message()));
        }

        OsgbStreamingWriter writer;
        writer.output_dir_ = output_dir;
        writer.pending_dir_ = pending_dir;
        writer.pending_data_ = pending_data;
        writer.options_ = options;
        writer.active_ = true;
        return writer;
    }

    std::expected<void, std::string> OsgbStreamingWriter::write_macro_tile_subtree(
        const HlodTree& tile_tree,
        const PageStore& page_store,
        const std::span<const std::size_t> node_page_offsets,
        const std::stop_token stop) {
        if (!active_) {
            return std::unexpected("OsgbStreamingWriter is not active");
        }
        if (stop.stop_requested()) {
            return std::unexpected("OSGB export cancelled");
        }
        auto plan_res = validate_tree_and_build_plan(tile_tree, page_store, node_page_offsets, options_);
        if (!plan_res) {
            return std::unexpected(plan_res.error());
        }
        const ValidatedTreePlan& plan = *plan_res;

        {
            std::unordered_set<std::string> created_dirs;
            for (const int node_idx : plan.reachable_nodes) {
                const std::string& dir_name = plan.node_macro_dir[static_cast<std::size_t>(node_idx)];
                if (created_dirs.insert(dir_name).second) {
                    const std::filesystem::path dir_path = pending_data_ / core::utf8_to_path(dir_name);
                    std::error_code ec;
                    core::native_fs::create_directories(dir_path, ec);
                    if (ec) {
                        return std::unexpected(std::format(
                            "Failed to create OSGB tile directory '{}': {}",
                            core::path_to_utf8(dir_path), ec.message()));
                    }
                }
            }
        }

        std::atomic<bool> failed{false};
        std::mutex err_mutex;
        std::string first_error;

        tbb::parallel_for(
            tbb::blocked_range<std::size_t>(0u, plan.reachable_nodes.size(), 1u),
            [&](const tbb::blocked_range<std::size_t>& range) {
                for (std::size_t i = range.begin(); i < range.end(); ++i) {
                    if (failed.load(std::memory_order_relaxed)) {
                        return;
                    }
                    if (stop.stop_requested()) {
                        std::lock_guard<std::mutex> lk(err_mutex);
                        if (first_error.empty()) {
                            first_error = "OSGB export cancelled";
                        }
                        failed.store(true, std::memory_order_release);
                        return;
                    }
                    const int node_idx = plan.reachable_nodes[i];
                    const auto node_u = static_cast<std::size_t>(node_idx);
                    const HlodNode& node = tile_tree.nodes[node_u];

                    auto bytes_res = serialize_hlod_node(
                        tile_tree, node_idx, plan.page_offsets[node_u], page_store);
                    if (!bytes_res) {
                        std::lock_guard<std::mutex> lk(err_mutex);
                        if (first_error.empty()) {
                            first_error = bytes_res.error();
                        }
                        failed.store(true, std::memory_order_release);
                        return;
                    }

                    const std::filesystem::path node_path =
                        pending_data_ / core::utf8_to_path(plan.node_macro_dir[node_u]) /
                        core::utf8_to_path(node.id + ".osgb");
                    if (auto wr = write_gzip_osgb_file(node_path, *bytes_res); !wr) {
                        std::lock_guard<std::mutex> lk(err_mutex);
                        if (first_error.empty()) {
                            first_error = wr.error();
                        }
                        failed.store(true, std::memory_order_release);
                        return;
                    }
                }
            });

        if (failed.load(std::memory_order_acquire)) {
            return std::unexpected(first_error.empty() ? "OSGB macro-tile write failed" : first_error);
        }
        return {};
    }

    std::expected<void, std::string> OsgbStreamingWriter::write_upper_pyramid_node(
        const HlodNode& node,
        const std::span<const std::string> child_data_rel_paths,
        const PageStore& page_store,
        const std::size_t node_page_offset,
        const std::stop_token stop) {
        if (!active_) {
            return std::unexpected("OsgbStreamingWriter is not active");
        }
        if (stop.stop_requested()) {
            return std::unexpected("OSGB export cancelled");
        }
        auto bytes_res = serialize_upper_pyramid_node_bytes(
            node, child_data_rel_paths, node_page_offset, page_store);
        if (!bytes_res) {
            return std::unexpected(bytes_res.error());
        }
        const std::filesystem::path dst_path = pending_data_ / core::utf8_to_path(node.id + ".osgb");
        return write_gzip_osgb_file(dst_path, *bytes_res);
    }

    std::expected<std::filesystem::path, std::string> OsgbStreamingWriter::publish_atomic(
        const std::span<const OsgbRootRef> top_level_roots,
        const std::stop_token stop) {
        if (!active_) {
            return std::unexpected("OsgbStreamingWriter is not active");
        }
        if (stop.stop_requested()) {
            return std::unexpected("OSGB export cancelled");
        }

        const std::filesystem::path pending_model = pending_dir_ / "Model.osgb";
        const std::filesystem::path pending_meta = pending_dir_ / "metadata.xml";
        const std::filesystem::path final_data = output_dir_ / "Data";
        const std::filesystem::path old_data = output_dir_ / ".osgb.old_data";
        const std::filesystem::path final_model = output_dir_ / "Model.osgb";
        const std::filesystem::path old_model = output_dir_ / ".osgb.old_model";
        const std::filesystem::path final_meta = output_dir_ / "metadata.xml";
        const std::filesystem::path old_meta = output_dir_ / ".osgb.old_meta";

        auto model_bytes = serialize_model_root_refs(top_level_roots);
        if (!model_bytes) {
            return std::unexpected(model_bytes.error());
        }
        if (auto wr = write_gzip_osgb_file(pending_model, *model_bytes); !wr) {
            return std::unexpected(wr.error());
        }
        if (options_.write_metadata) {
            if (auto mr = write_metadata_xml(pending_meta, options_); !mr) {
                return std::unexpected(mr.error());
            }
        }

        const auto has_final_data = checked_exists(final_data, "previous OSGB Data directory");
        if (!has_final_data) {
            return std::unexpected(has_final_data.error());
        }
        const auto has_final_model = checked_exists(final_model, "previous Model.osgb");
        if (!has_final_model) {
            return std::unexpected(has_final_model.error());
        }
        const auto has_final_meta = checked_exists(final_meta, "previous metadata.xml");
        if (!has_final_meta) {
            return std::unexpected(has_final_meta.error());
        }

        bool moved_old_data = false;
        bool moved_old_model = false;
        bool moved_old_meta = false;
        bool moved_new_data = false;
        bool moved_new_model = false;
        bool moved_new_meta = false;

        auto rollback = [&]() noexcept {
            std::error_code rb_ec;
            if (moved_new_meta) {
                rb_ec.clear();
                core::native_fs::rename(final_meta, pending_meta, rb_ec);
            }
            if (moved_old_meta) {
                rb_ec.clear();
                core::native_fs::rename(old_meta, final_meta, rb_ec);
            }
            if (moved_new_model) {
                rb_ec.clear();
                core::native_fs::rename(final_model, pending_model, rb_ec);
            }
            if (moved_old_model) {
                rb_ec.clear();
                core::native_fs::rename(old_model, final_model, rb_ec);
            }
            if (moved_new_data) {
                rb_ec.clear();
                core::native_fs::rename(final_data, pending_data_, rb_ec);
            }
            if (moved_old_data) {
                rb_ec.clear();
                core::native_fs::rename(old_data, final_data, rb_ec);
            }
        };

        std::error_code ec;
        if (*has_final_data) {
            core::native_fs::rename(final_data, old_data, ec);
            if (ec) {
                return std::unexpected(std::format(
                    "Failed to stage previous Data directory '{}' aside: {}",
                    core::path_to_utf8(final_data), ec.message()));
            }
            moved_old_data = true;
        }
        if (*has_final_model) {
            core::native_fs::rename(final_model, old_model, ec);
            if (ec) {
                const std::string err_msg = ec.message();
                rollback();
                return std::unexpected(std::format(
                    "Failed to stage previous Model.osgb '{}' aside: {}",
                    core::path_to_utf8(final_model), err_msg));
            }
            moved_old_model = true;
        }
        if (*has_final_meta) {
            core::native_fs::rename(final_meta, old_meta, ec);
            if (ec) {
                const std::string err_msg = ec.message();
                rollback();
                return std::unexpected(std::format(
                    "Failed to stage previous metadata.xml '{}' aside: {}",
                    core::path_to_utf8(final_meta), err_msg));
            }
            moved_old_meta = true;
        }

        core::native_fs::rename(pending_data_, final_data, ec);
        if (ec) {
            const std::string err_msg = ec.message();
            rollback();
            return std::unexpected(std::format(
                "Failed to publish OSGB Data directory '{}': {}",
                core::path_to_utf8(final_data), err_msg));
        }
        moved_new_data = true;

        core::native_fs::rename(pending_model, final_model, ec);
        if (ec) {
            const std::string err_msg = ec.message();
            rollback();
            return std::unexpected(std::format(
                "Failed to publish Model.osgb to '{}': {}",
                core::path_to_utf8(final_model), err_msg));
        }
        moved_new_model = true;

        if (options_.write_metadata) {
            core::native_fs::rename(pending_meta, final_meta, ec);
            if (ec) {
                const std::string err_msg = ec.message();
                rollback();
                return std::unexpected(std::format(
                    "Failed to publish metadata.xml to '{}': {}",
                    core::path_to_utf8(final_meta), err_msg));
            }
            moved_new_meta = true;
        } else if (moved_old_meta) {
            if (auto rm = checked_remove_file(old_meta, "previous metadata.xml"); !rm) {
                rollback();
                return std::unexpected(rm.error());
            }
            moved_old_meta = false;
        }

        std::string cleanup_err;
        if (moved_old_data) {
            if (auto rm = checked_remove_all(old_data, "previous OSGB Data backup"); !rm) {
                cleanup_err = rm.error();
            }
        }
        if (moved_old_model) {
            if (auto rm = checked_remove_file(old_model, "previous Model.osgb backup"); !rm) {
                if (!cleanup_err.empty()) cleanup_err += "; ";
                cleanup_err += rm.error();
            }
        }
        if (moved_old_meta) {
            if (auto rm = checked_remove_file(old_meta, "previous metadata.xml backup"); !rm) {
                if (!cleanup_err.empty()) cleanup_err += "; ";
                cleanup_err += rm.error();
            }
        }
        active_ = false;
        if (auto rm = checked_remove_all(pending_dir_, "OSGB staging directory"); !rm) {
            if (!cleanup_err.empty()) cleanup_err += "; ";
            cleanup_err += rm.error();
        }
        if (!cleanup_err.empty()) {
            return std::unexpected(std::format(
                "OSGB publish committed, but cleanup failed: {}", cleanup_err));
        }
        return final_model;
    }

} // namespace geosun::splat::mesh
