/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "core/collision_volume.hpp"
#include "core/logger.hpp"
#include "core/native_fs.hpp"
#include "core/path_utils.hpp"
#include "splat_mesh.hpp"
#include <algorithm>
#include <cfloat>
#include <cstring>
#include <format>
#include <fstream>
#include <map>
#include <string_view>
#include <vector>
#include <zlib.h>

// Writes the small part of OpenSceneGraph's binary format these models use, so that they need no OSG libraries or
// plugins to make. The bytes match what OSG 3.6.5 writes for the same scene graph, field by field: its serializers
// write every field of a class and its base classes in a fixed order, whether or not it holds a default. A reader
// matches them up by position, so the order below is not a choice.
namespace lfs::training {
    namespace {
        using core::collisionError;

        constexpr uint32_t kOsgVersion = 161; // OSG 3.6.5
        constexpr uint32_t kSceneFile = 1;
        constexpr uint32_t kBinaryBrackets = 4;
        constexpr uint32_t kUnspecifiedVariance = 2, kStaticVariance = 1;
        constexpr uint32_t kCenterUserDefined = 1, kRangePixelSize = 1;
        constexpr uint32_t kBindPerVertex = 4, kTriangles = 4;
        constexpr uint32_t kGlArrayBuffer = 0x8892, kGlElementBuffer = 0x8893, kGlStaticDraw = 0x88e4;
        constexpr uint32_t kGlLighting = 0x0b50, kGlTexture2D = 0x0de1;
        constexpr uint32_t kGlClampToEdge = 0x812f, kGlClamp = 0x2900, kGlLinearMipmapLinear = 0x2703, kGlLinear = 0x2601;
        constexpr uint32_t kGlLequal = 0x0203, kGlLuminance = 0x1909;
        constexpr uint32_t kImageInlineFile = 1;

        // DasViewer's own model layout. The model is in the dataset's local coordinates; this origin only gives it a place.
        constexpr const char* kMetadata = "<?xml version=\"1.0\" encoding=\"utf-8\"?>\n"
                                          "<ModelMetadata version=\"1\">\n"
                                          "\t<SRS>ENU:31.0,121.0</SRS>\n"
                                          "\t<SRSOrigin>0,0,0</SRSOrigin>\n"
                                          "\t<Texture>\n\t\t<ColorSource>Visible</ColorSource>\n\t</Texture>\n"
                                          "</ModelMetadata>\n";

        class OsgbStream {
        public:
            void bytes(const void* data, const size_t size) {
                const auto* begin = static_cast<const char*>(data);
                buffer_.insert(buffer_.end(), begin, begin + size);
            }
            void flag(const bool value) { buffer_.push_back(value ? 1 : 0); }
            void u32(const uint32_t value) { bytes(&value, sizeof(value)); }
            void f32(const float value) { bytes(&value, sizeof(value)); }
            void f64(const double value) { bytes(&value, sizeof(value)); }
            void text(const std::string_view value) {
                u32(static_cast<uint32_t>(value.size()));
                bytes(value.data(), value.size());
            }
            void zeros(const size_t count) { buffer_.resize(buffer_.size() + count, 0); }
            // A bracket holds the size of what it encloses, itself included, so that a reader can skip a class it lacks.
            void open() {
                brackets_.push_back(buffer_.size());
                zeros(sizeof(uint64_t));
            }
            void close() {
                const size_t at = brackets_.back();
                brackets_.pop_back();
                const uint64_t size = buffer_.size() - at;
                std::memcpy(buffer_.data() + at, &size, sizeof(size));
            }
            [[nodiscard]] const std::vector<char>& data() const { return buffer_; }

        private:
            std::vector<char> buffer_;
            std::vector<size_t> brackets_;
        };

        // osg::Object
        void write_object_fields(OsgbStream& out, const uint32_t variance = kUnspecifiedVariance) {
            out.text("");      // name
            out.u32(variance); // data variance
            out.flag(false);   // user data
        }

        // osg::Node, up to its state set
        void write_node_fields(OsgbStream& out) {
            out.zeros(5);         // initial bound, compute bound, update, event and cull callbacks
            out.flag(true);       // culling active
            out.u32(0xffffffffu); // node mask
        }

        // Numbers each object; a reference to one already written is its name and number alone.
        struct ObjectIds {
            uint32_t next = 1;
            uint32_t operator()() { return next++; }
        };

        void write_buffer_object(OsgbStream& out, const std::string_view name, const uint32_t id, const uint32_t target) {
            out.text(name);
            out.open();
            out.u32(id);
            write_object_fields(out);
            out.u32(target);
            out.u32(kGlStaticDraw);
            out.flag(false); // copy data and release
            out.close();
        }

        void write_reference(OsgbStream& out, const std::string_view name, const uint32_t id) {
            out.text(name);
            out.open();
            out.u32(id);
            out.close();
        }

        void write_vertex_array(OsgbStream& out, const std::string_view name, const uint32_t id, uint32_t& buffer_id, ObjectIds& ids, const void* data, const uint32_t count, const size_t element_size) {
            out.text(name);
            out.open();
            out.u32(id);
            write_object_fields(out);
            out.flag(true); // buffer object, one for all arrays of the level
            if (buffer_id == 0) {
                buffer_id = ids();
                write_buffer_object(out, "osg::VertexBufferObject", buffer_id, kGlArrayBuffer);
            } else {
                write_reference(out, "osg::VertexBufferObject", buffer_id);
            }
            out.u32(kBindPerVertex);
            out.zeros(2); // normalize, preserve data type
            out.u32(count);
            out.bytes(data, count * element_size);
            out.close();
        }

        // osg::Texture2D, up to its image: clamped, mipmapped, otherwise as OSG makes them.
        void write_texture_fields(OsgbStream& out) {
            write_object_fields(out);
            out.zeros(2); // update and event callbacks
            for (const uint32_t mode : {kGlClampToEdge, kGlClampToEdge, kGlClamp, kGlLinearMipmapLinear, kGlLinear}) {
                out.flag(true);
                out.u32(mode); // wrap s, t, r; min and mag filter
            }
            out.f32(1.f);       // max anisotropy
            out.flag(true);     // hardware mipmaps
            out.flag(true);     // unref the image once it is on the GPU
            out.flag(false);    // client storage
            out.flag(true);     // resize non power of two
            out.zeros(32);      // border color
            out.zeros(4);       // border width
            out.zeros(4);       // internal format mode
            out.zeros(3);       // internal format, source format, source type
            out.zeros(1);       // shadow comparison
            out.u32(kGlLequal); // shadow compare function
            out.u32(kGlLuminance); // shadow texture mode
            out.f32(0.f); // shadow ambient
            out.flag(true);
            out.text("RGBA"); // swizzle
            out.f32(0.f);     // min LOD
            out.f32(-1.f);    // max LOD
            out.f32(0.f);     // LOD bias
        }

        // A piece of one level that one file holds: a run of faces over a few pages, so that no file grows past a few
        // megabytes however much detail a level carries.
        constexpr size_t kFragmentPages = 2;
        constexpr size_t kFragmentFaces = 50'000;

        struct Fragment {
            size_t first_page = 0, last_page = 0; // pages of the level, last exclusive
            size_t first_face = 0, last_face = 0; // faces of the level, last exclusive
        };

        // Splits a level into fragments of at most kFragmentPages pages and kFragmentFaces faces. A page with more
        // faces than that stands alone and is cut by face; its image then repeats in each of its fragments.
        [[nodiscard]] std::vector<Fragment> split_level_fragments(const SplatMesh& all, const TileLevel& level) {
            std::vector<Fragment> fragments;
            const size_t pages_end = level.first_page + level.page_count;
            size_t page = level.first_page;
            while (page < pages_end) {
                const size_t page_first = all.page_first_face[page], page_last = all.page_first_face[page + 1];
                if (page_last - page_first > kFragmentFaces) {
                    for (size_t face = page_first; face < page_last; face += kFragmentFaces)
                        fragments.push_back({page, page + 1, face, std::min(face + kFragmentFaces, page_last)});
                    ++page;
                    continue;
                }
                Fragment piece{page, page, page_first, page_first};
                while (page < pages_end) {
                    const size_t end = all.page_first_face[page + 1];
                    if (page > piece.first_page &&
                        (page + 1 - piece.first_page > kFragmentPages || end - piece.first_face > kFragmentFaces))
                        break;
                    ++page;
                    piece.last_page = page;
                    piece.last_face = end;
                }
                fragments.push_back(piece);
            }
            return fragments;
        }

        // One fragment of a level: its faces, one drawable per page, sharing the vertices the fragment's faces use.
        void write_fragment_geode(OsgbStream& out, ObjectIds& ids, const SplatMesh& all, const TileLevel& level,
                                  const Fragment& fragment, const std::string& stem) {
            // The fragment's own vertices, in the order its faces first reach them.
            std::vector<int32_t> remap(level.vertex_count, -1);
            std::vector<std::array<float, 3>> positions, normals;
            std::vector<std::array<float, 2>> coordinates;
            const size_t faces = fragment.last_face - fragment.first_face;
            positions.reserve(faces);
            normals.reserve(faces);
            coordinates.reserve(faces);
            for (size_t f = fragment.first_face; f < fragment.last_face; ++f)
                for (const auto vertex : all.faces[f]) {
                    auto& target = remap[size_t(vertex) - level.first_vertex];
                    if (target >= 0)
                        continue;
                    target = static_cast<int32_t>(positions.size());
                    positions.push_back(all.vertices[size_t(vertex)]);
                    normals.push_back(all.normals[size_t(vertex)]);
                    const auto& uv = all.uvs[size_t(vertex)];
                    // A JPEG's first row is the top of the texture, which OSG counts from the bottom.
                    coordinates.push_back({uv[0], 1.f - uv[1]});
                }
            const size_t pages = fragment.last_page - fragment.first_page;
            out.text("osg::Geode");
            out.open();
            out.u32(ids());
            write_object_fields(out);
            write_node_fields(out);
            out.flag(false); // state set
            out.flag(true);
            out.u32(static_cast<uint32_t>(pages));
            out.open();
            uint32_t vertices_id = 0, normals_id = 0, coordinates_id = 0, buffer_id = 0;
            std::vector<uint32_t> indices;
            for (size_t p = 0; p < pages; ++p) {
                const size_t page = fragment.first_page + p;
                const auto name = std::format("{}_{}.jpg", stem, p);
                // bake_texture already stores each page as JPEG 95, so the OSGB image is those bytes.
                const auto& jpeg = all.pages[page];

                out.text("osg::Geometry");
                out.open();
                out.u32(ids());
                write_object_fields(out);
                write_node_fields(out);
                out.flag(true); // state set
                out.text("osg::StateSet");
                out.open();
                out.u32(ids());
                write_object_fields(out);
                // The photos already hold the light of the scene.
                out.flag(true);
                out.u32(1);
                out.open();
                out.u32(kGlLighting);
                out.u32(0); // off
                out.close();
                out.flag(false); // attributes
                out.flag(true);  // texture modes
                out.u32(1);
                out.open();
                out.u32(1);
                out.open();
                out.u32(kGlTexture2D);
                out.u32(1); // on
                out.close();
                out.close();
                out.flag(true); // texture attributes
                out.u32(1);
                out.open();
                out.u32(1);
                out.open();
                out.text("osg::Texture2D");
                out.open();
                out.u32(ids());
                write_texture_fields(out);
                out.flag(true); // image, its JPEG within the file
                out.text("osg::Image");
                out.u32(ids());
                out.text(name);
                out.u32(0); // write hint
                out.u32(kImageInlineFile);
                out.u32(static_cast<uint32_t>(jpeg.size()));
                out.bytes(jpeg.data(), jpeg.size());
                write_object_fields(out, kStaticVariance);
                const auto side = static_cast<uint32_t>(all.page_side(page));
                out.u32(side); // width
                out.u32(side); // height
                out.close();
                out.u32(0); // attribute value
                out.close();
                out.close();
                out.flag(false); // uniforms
                out.zeros(16);   // rendering hint, bin mode, bin number, bin name
                out.flag(true);  // nest render bins
                out.zeros(2);    // update and event callbacks
                out.flag(false); // defines
                out.close();

                // osg::Drawable
                out.zeros(3);         // initial bound, compute bound callback, shape
                out.flag(true);       // supports display list
                out.flag(false);      // use display list
                out.flag(true);       // use vertex buffer objects
                out.u32(0xffffffffu); // node mask
                out.flag(true);       // culling active

                // osg::Geometry
                out.u32(1); // primitive sets
                out.text("osg::DrawElementsUInt");
                out.open();
                out.u32(ids());
                write_object_fields(out);
                out.flag(true);
                write_buffer_object(out, "osg::ElementBufferObject", ids(), kGlElementBuffer);
                out.u32(0); // instances
                out.u32(kTriangles);
                const size_t first = std::max(all.page_first_face[page], fragment.first_face);
                const size_t last = std::min(all.page_first_face[page + 1], fragment.last_face);
                indices.resize((last - first) * 3);
                for (size_t f = first; f < last; ++f)
                    for (size_t c = 0; c < 3; ++c)
                        indices[(f - first) * 3 + c] = static_cast<uint32_t>(remap[size_t(all.faces[f][c]) - level.first_vertex]);
                out.u32(static_cast<uint32_t>(indices.size()));
                out.bytes(indices.data(), indices.size() * sizeof(uint32_t));
                out.close();

                const auto count = static_cast<uint32_t>(positions.size());
                out.flag(true);
                if (vertices_id == 0) {
                    vertices_id = ids();
                    write_vertex_array(out, "osg::Vec3Array", vertices_id, buffer_id, ids, positions.data(), count, sizeof(float) * 3);
                } else {
                    write_reference(out, "osg::Vec3Array", vertices_id);
                }
                out.flag(true);
                if (normals_id == 0) {
                    normals_id = ids();
                    write_vertex_array(out, "osg::Vec3Array", normals_id, buffer_id, ids, normals.data(), count, sizeof(float) * 3);
                } else {
                    write_reference(out, "osg::Vec3Array", normals_id);
                }
                out.zeros(3); // color, secondary color and fog coordinate arrays
                out.u32(1);   // texture coordinate arrays
                if (coordinates_id == 0) {
                    coordinates_id = ids();
                    write_vertex_array(out, "osg::Vec2Array", coordinates_id, buffer_id, ids, coordinates.data(), count, sizeof(float) * 2);
                } else {
                    write_reference(out, "osg::Vec2Array", coordinates_id);
                }
                out.u32(0); // vertex attribute arrays
                out.close();
            }
            out.close();
            out.close();
        }

        // A file that holds only children: a level's files and the model's root.
        template <class Children>
        void write_group(OsgbStream& out, ObjectIds& ids, const size_t count, Children children) {
            out.text("osg::Group");
            out.open();
            out.u32(ids());
            write_object_fields(out);
            write_node_fields(out);
            out.flag(false); // state set
            out.flag(true);  // children
            out.u32(static_cast<uint32_t>(count));
            out.open();
            children();
            out.close();
            out.close();
        }

        // Shows the named file while the model spans between the two pixel sizes: the level's own fragments up to
        // its detail, the next finer level's file from there on. No database path keeps the name relative to the file
        // that holds it, wherever the model moves to.
        void write_file_paged_lod(OsgbStream& out, ObjectIds& ids, const std::array<float, 3>& center, const float radius,
                                  const std::string& file, const float min, const float max) {
            out.text("osg::PagedLOD");
            out.open();
            out.u32(ids());
            write_object_fields(out);
            write_node_fields(out);
            out.flag(false); // state set
            // osg::LOD
            out.u32(kCenterUserDefined);
            out.flag(true);
            for (const float value : {center[0], center[1], center[2], radius})
                out.f64(value);
            out.u32(kRangePixelSize);
            out.flag(true);
            out.u32(1);
            out.open();
            for (const float value : {min, max})
                out.f32(value);
            out.close();
            // osg::PagedLOD
            out.flag(true);
            out.flag(false); // no database path: the file is found beside this one
            out.u32(0);      // children that cannot expire
            out.flag(false); // disable external paging
            out.flag(true);
            out.u32(1);
            out.open();
            out.text(file);
            out.close();
            out.u32(1);
            out.open();
            out.f32(0.f); // priority offset
            out.f32(1.f); // priority scale
            out.close();
            out.flag(false); // no inline child: the file above is the only one
            out.close();
        }

        void write_osgb_file(const std::vector<char>& scene, const std::filesystem::path& path) {
            const auto failed = [&] { return collisionError("mesh.write_failed", "Could not write the mesh; check disk space and permissions", ErrorCode::Unavailable, core::path_to_utf8(path)); };
            std::ofstream file(core::native_fs::native_path(path), std::ios::binary | std::ios::trunc);
            OsgbStream header;
            header.u32(0x6c910ea1u);
            header.u32(0x1afb4545u);
            header.u32(kSceneFile);
            header.u32(kOsgVersion);
            header.u32(kBinaryBrackets);
            header.text("zlib");
            file.write(header.data().data(), std::streamsize(header.data().size()));

            z_stream stream{};
            // 16 asks for gzip framing, which OSG's reader expects.
            if (deflateInit2(&stream, 6, Z_DEFLATED, 15 + 16, 8, Z_DEFAULT_STRATEGY) != Z_OK)
                throw failed();
            stream.next_in = reinterpret_cast<Bytef*>(const_cast<char*>(scene.data()));
            stream.avail_in = static_cast<uInt>(scene.size());
            std::vector<char> chunk(size_t{1} << 20);
            int result = Z_OK;
            do {
                stream.next_out = reinterpret_cast<Bytef*>(chunk.data());
                stream.avail_out = static_cast<uInt>(chunk.size());
                result = deflate(&stream, Z_FINISH);
                file.write(chunk.data(), std::streamsize(chunk.size() - stream.avail_out));
            } while (result == Z_OK);
            deflateEnd(&stream);
            file.close();
            if (result != Z_STREAM_END || !file)
                throw failed();
        }

        // One level of one tile as files: its fragments, and the next finer level, paged in as the tile fills the
        // screen. The coarsest level's file is the tile's entry, which the model's root names.
        void write_level_files(const TiledMesh& tiled, const std::filesystem::path& folder, const TileLevel& level,
                               const size_t level_count, const std::string& name) {
            const auto& all = tiled.combined;
            const size_t label = level_count - 1 - level.level; // 0 at the coarsest level
            const auto fragments = split_level_fragments(all, level);
            std::vector<std::string> files;
            files.reserve(fragments.size());
            for (size_t i = 0; i < fragments.size(); ++i) {
                const auto file = std::format("{}_L{}_{}.osgb", name, label, i);
                OsgbStream scene;
                ObjectIds ids;
                write_fragment_geode(scene, ids, all, level, fragments[i], file.substr(0, file.size() - 5));
                write_osgb_file(scene.data(), folder / core::utf8_to_path(file));
                files.push_back(file);
            }
            // The fragments share the level's range, so a level appears and goes as one, file by file.
            const float full_detail = 2.f * level.radius / level.texel;
            const bool finer = level.level > 0;
            OsgbStream scene;
            ObjectIds ids;
            write_group(scene, ids, files.size() + (finer ? 1 : 0), [&] {
                for (const auto& file : files)
                    write_file_paged_lod(scene, ids, level.center, level.radius, file, 0.f, finer ? full_detail : FLT_MAX);
                if (finer)
                    write_file_paged_lod(scene, ids, level.center, level.radius, std::format("{}_L{}.osgb", name, label + 1), full_detail, FLT_MAX);
            });
            const auto file = label == 0 ? name + ".osgb" : std::format("{}_L{}.osgb", name, label);
            write_osgb_file(scene.data(), folder / core::utf8_to_path(file));
        }

        struct TileWrite {
            size_t finest = 0;          // into TiledMesh::levels
            std::string name;
            std::vector<size_t> levels; // into TiledMesh::levels, finest first
        };

        // The root the folder opens: one node per top-level tile, each paged in from its own folder. As DasViewer's
        // own models do, opening it draws every tile's coarse level before any detail arrives.
        void write_model_file(const TiledMesh& tiled, const std::filesystem::path& folder, const std::vector<TileWrite>& tiles) {
            OsgbStream scene;
            ObjectIds ids;
            write_group(scene, ids, tiles.size(), [&] {
                for (const auto& tile : tiles) {
                    const auto& level = tiled.levels[tile.finest];
                    write_file_paged_lod(scene, ids, level.center, level.radius,
                                         std::format("Data/{}/{}.osgb", tile.name, tile.name), 0.f, FLT_MAX);
                }
            });
            write_osgb_file(scene.data(), folder / "Model.osgb");
        }
    } // namespace

    void write_splat_mesh_osgb(const TiledMesh& tiled, const std::filesystem::path& folder, const core::ProgressCallback& progress, const std::stop_token stop) {
        const auto data = folder / "Data";
        core::native_fs::create_directories(data);
        {
            std::ofstream metadata(core::native_fs::native_path(folder / "metadata.xml"), std::ios::binary | std::ios::trunc);
            metadata << kMetadata;
            metadata.close();
            if (!metadata)
                throw collisionError("mesh.write_failed", "Could not write the mesh; check disk space and permissions", ErrorCode::Unavailable, core::path_to_utf8(folder));
        }
        // The levels of a tile stay together, finest first; the tiles come in the order of the splits, so neighbors
        // in the list are neighbors in space.
        std::map<size_t, std::vector<size_t>> by_tile;
        for (size_t i = 0; i < tiled.levels.size(); ++i)
            by_tile[tiled.levels[i].tile].push_back(i);
        const auto tile_name = [](const size_t tile) { return std::format("Tile_+{:03}_+{:03}", tile / 1000, tile % 1000); };
        std::vector<TileWrite> tiles;
        size_t files = 0;
        for (auto& [tile, levels] : by_tile) {
            std::ranges::sort(levels, [&](const size_t a, const size_t b) { return tiled.levels[a].level < tiled.levels[b].level; });
            files += levels.size();
            tiles.push_back({levels.front(), tile_name(tile), std::move(levels)});
        }
        size_t done = 0;
        for (const auto& tile : tiles) {
            const auto tile_folder = data / core::utf8_to_path(tile.name);
            core::native_fs::create_directories(tile_folder);
            for (const size_t index : tile.levels) {
                core::reportProgress(stop, progress, float(done++) / float(files), std::string(core::collisionStage("mesh.stage_write", "Writing model")));
                write_level_files(tiled, tile_folder, tiled.levels[index], tile.levels.size(), tile.name);
            }
        }
        write_model_file(tiled, folder, tiles);
        LOG_INFO("Mesh: model written to {} as {} tiles, {} levels in all", core::path_to_utf8(folder), tiles.size(), files);
    }

} // namespace lfs::training
