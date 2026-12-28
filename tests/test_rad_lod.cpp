/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include <gtest/gtest.h>

#include "core/native_fs.hpp"
#include "io/formats/rad_format.hpp"
#include "io/formats/rad_lod_builder.hpp"
#include "io/loader_service.hpp"
#include "io/loaders/rad_loader.hpp"
#include "io/tile_shard_format.hpp"

#include <glm/glm.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <random>
#include <string>
#include <thread>
#include <vector>

namespace geosun::splat::io {
    namespace {

        struct TempDirGuard {
            std::filesystem::path dir;
            explicit TempDirGuard(const char* prefix) {
                const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
                dir = std::filesystem::temp_directory_path() /
                      (std::string("geosunsplat_") + prefix + "_" + std::to_string(stamp));
                std::filesystem::create_directories(dir);
            }
            ~TempDirGuard() {
                std::error_code ec;
                std::filesystem::remove_all(dir, ec);
            }
        };

        std::vector<DiffuseSplatRecord> make_tile_splats(
            const std::size_t count,
            const glm::vec3& bmin,
            const glm::vec3& bmax,
            const std::uint32_t seed) {
            std::mt19937 rng(seed);
            std::uniform_real_distribution<float> u01(0.0f, 1.0f);
            std::vector<DiffuseSplatRecord> out(count);
            for (std::size_t i = 0; i < count; ++i) {
                auto& s = out[i];
                s.x = bmin.x + u01(rng) * (bmax.x - bmin.x);
                s.y = bmin.y + u01(rng) * (bmax.y - bmin.y);
                s.z = bmin.z + u01(rng) * (bmax.z - bmin.z);
                s.f_dc[0] = (u01(rng) - 0.5f) * 2.0f;
                s.f_dc[1] = (u01(rng) - 0.5f) * 2.0f;
                s.f_dc[2] = (u01(rng) - 0.5f) * 2.0f;
                s.opacity = -1.0f + u01(rng) * 4.0f;
                s.scale[0] = -3.8f + u01(rng) * 1.4f;
                s.scale[1] = -3.8f + u01(rng) * 1.4f;
                s.scale[2] = -4.2f + u01(rng) * 1.0f;
                float qw = 0.5f + u01(rng);
                float qx = (u01(rng) - 0.5f) * 0.6f;
                float qy = (u01(rng) - 0.5f) * 0.6f;
                float qz = (u01(rng) - 0.5f) * 0.6f;
                const float inv_n = 1.0f / std::sqrt(qw * qw + qx * qx + qy * qy + qz * qz);
                s.rot[0] = qw * inv_n;
                s.rot[1] = qx * inv_n;
                s.rot[2] = qy * inv_n;
                s.rot[3] = qz * inv_n;
            }
            return out;
        }

        void verify_parent_child_containment(const std::filesystem::path& rad_path) {
            const auto dir_res = read_rad_directory(rad_path);
            ASSERT_TRUE(dir_res.has_value()) << dir_res.error();
            const auto& dir = *dir_res;

            const auto meta_res = map_rad_meta_sidecar(dir.meta_path);
            ASSERT_TRUE(meta_res.has_value()) << meta_res.error();
            const auto& meta = *meta_res;
            ASSERT_EQ(meta.node_count, dir.pages.size());

            // Verify RadMetaLinksQ::packed upper 8 flag bits (bit0 = leaf, bit1 = root).
            for (std::size_t fi = 0; fi < dir.pages.size(); ++fi) {
                const std::uint32_t flags = (meta.links[fi].packed >> 24u) & 0xFFu;
                EXPECT_EQ((flags & 1u) != 0u, dir.pages[fi].child_count == 0u) << "page " << fi;
                EXPECT_EQ((flags & 2u) != 0u, fi == 0u) << "page " << fi;
            }

            // Compute exact decoded splat AABB for every page.
            std::vector<glm::dvec3> smin(dir.pages.size(), glm::dvec3(std::numeric_limits<double>::infinity()));
            std::vector<glm::dvec3> smax(dir.pages.size(), glm::dvec3(-std::numeric_limits<double>::infinity()));
            for (std::uint32_t i = 0; i < dir.pages.size(); ++i) {
                const auto recs = read_rad_page_records(dir, i);
                ASSERT_TRUE(recs.has_value()) << recs.error();
                ASSERT_FALSE(recs->empty()) << "page " << i;
                for (const auto& r : *recs) {
                    smin[i].x = std::min(smin[i].x, static_cast<double>(r.x));
                    smin[i].y = std::min(smin[i].y, static_cast<double>(r.y));
                    smin[i].z = std::min(smin[i].z, static_cast<double>(r.z));
                    smax[i].x = std::max(smax[i].x, static_cast<double>(r.x));
                    smax[i].y = std::max(smax[i].y, static_cast<double>(r.y));
                    smax[i].z = std::max(smax[i].z, static_cast<double>(r.z));
                }
            }

            // Verify every internal page strictly encloses all linked children and its own splats
            // stay inside the union of its linked children's splat AABBs.
            for (std::uint32_t pi = 0; pi < dir.pages.size(); ++pi) {
                const auto& p = dir.pages[pi];
                if (p.child_count == 0u) {
                    continue;
                }
                glm::dvec3 union_cmin(std::numeric_limits<double>::infinity());
                glm::dvec3 union_cmax(-std::numeric_limits<double>::infinity());
                for (std::uint32_t k = 0; k < p.child_count; ++k) {
                    const std::uint32_t ci = p.first_child_page + k;
                    ASSERT_LT(ci, dir.pages.size());
                    const auto& c = dir.pages[ci];
                    EXPECT_EQ(c.parent_page, pi);
                    for (int a = 0; a < 3; ++a) {
                        const double p_lo = p.origin[a];
                        const double p_hi = p.origin[a] + static_cast<double>(p.extent[a]);
                        const double c_lo = c.origin[a];
                        const double c_hi = c.origin[a] + static_cast<double>(c.extent[a]);
                        EXPECT_LE(p_lo, c_lo + 1e-4) << "parent " << pi << " child " << ci << " axis " << a;
                        EXPECT_GE(p_hi, c_hi - 1e-4) << "parent " << pi << " child " << ci << " axis " << a;
                        // Child's decoded splat AABB is contained within parent's AABB.
                        const double qtol = std::max(2e-3, 2.0 * static_cast<double>(c.extent[a]) / 65535.0);
                        EXPECT_GE(smin[ci][a], p_lo - qtol) << "parent " << pi << " child " << ci << " axis " << a;
                        EXPECT_LE(smax[ci][a], p_hi + qtol) << "parent " << pi << " child " << ci << " axis " << a;
                        union_cmin[a] = std::min(union_cmin[a], smin[ci][a]);
                        union_cmax[a] = std::max(union_cmax[a], smax[ci][a]);
                    }
                }
                // Parent's own clustered splat centroids must lie within the union of its children's splat AABBs.
                for (int a = 0; a < 3; ++a) {
                    const double qtol = std::max(3e-3, 2.5 * static_cast<double>(p.extent[a]) / 65535.0);
                    EXPECT_GE(smin[pi][a], union_cmin[a] - qtol) << "parent " << pi << " axis " << a;
                    EXPECT_LE(smax[pi][a], union_cmax[a] + qtol) << "parent " << pi << " axis " << a;
                }
            }
        }

        TEST(RadLodTest, QuantizationAndZstdRoundTripAtKmWorldCoords) {
            // 15 km ENU world coordinates with 20 m local page span -> sub-mm quantization precision.
            const auto src = make_tile_splats(
                2048u,
                glm::vec3(15000.0f, -8000.0f, 250.0f),
                glm::vec3(15020.0f, -7980.0f, 270.0f),
                12345u);

            RadPageHeader hdr{};
            std::vector<RadQuantSplat> quant;
            quantize_rad_page(src, hdr, quant);
            ASSERT_EQ(quant.size(), src.size());
            EXPECT_EQ(hdr.splat_count, static_cast<std::uint32_t>(src.size()));
            EXPECT_GT(hdr.geometric_error_m, 0.0f);

            const auto comp = compress_rad_page(quant, 3);
            ASSERT_TRUE(comp.has_value()) << comp.error();
            EXPECT_GT(comp->size(), 0u);

            const auto decomp = decompress_rad_page(*comp, hdr.splat_count);
            ASSERT_TRUE(decomp.has_value()) << decomp.error();
            ASSERT_EQ(decomp->size(), quant.size());

            std::vector<DiffuseSplatRecord> dst;
            dequantize_rad_page(hdr, *decomp, dst);
            ASSERT_EQ(dst.size(), src.size());

            double max_pos_err = 0.0;
            float max_scale_err = 0.0f;
            for (std::size_t i = 0; i < src.size(); ++i) {
                const double dx = static_cast<double>(dst[i].x) - static_cast<double>(src[i].x);
                const double dy = static_cast<double>(dst[i].y) - static_cast<double>(src[i].y);
                const double dz = static_cast<double>(dst[i].z) - static_cast<double>(src[i].z);
                max_pos_err = std::max(max_pos_err, std::sqrt(dx * dx + dy * dy + dz * dz));
                for (int k = 0; k < 3; ++k) {
                    max_scale_err = std::max(max_scale_err, std::abs(dst[i].scale[k] - src[i].scale[k]));
                }
                const float qn = std::sqrt(
                    dst[i].rot[0] * dst[i].rot[0] + dst[i].rot[1] * dst[i].rot[1] +
                    dst[i].rot[2] * dst[i].rot[2] + dst[i].rot[3] * dst[i].rot[3]);
                EXPECT_NEAR(qn, 1.0f, 1e-4f);
            }
            EXPECT_LT(max_pos_err, 3e-3);
            EXPECT_LT(max_scale_err, 0.05f);
        }

        TEST(RadLodTest, BuildFromManifestAndPlyColdStartAndStreamingLruEviction) {
            TempDirGuard tmp("rad_lod");
            const auto shards_dir = tmp.dir / "shards";
            std::filesystem::create_directories(shards_dir);

            TileShardManifest manifest;
            manifest.macro_tile_size_m = 20.0;
            manifest.halo_m = 2.0;
            manifest.scene_scale = 20.0f;
            manifest.world_min = {-20.0, -20.0, 0.0};
            manifest.world_max = {20.0, 20.0, 8.0};
            manifest.base_dir = tmp.dir;

            constexpr std::size_t kPerTile = 6000u;
            for (int gy = 0; gy < 2; ++gy) {
                for (int gx = 0; gx < 2; ++gx) {
                    const int idx = gy * 2 + gx;
                    const glm::vec3 bmin(-20.0f + gx * 20.0f, -20.0f + gy * 20.0f, 0.0f);
                    const glm::vec3 bmax(bmin.x + 20.0f, bmin.y + 20.0f, 8.0f);
                    const auto recs = make_tile_splats(kPerTile, bmin, bmax, 100u + static_cast<std::uint32_t>(idx));
                    const std::string id = "B000" + std::to_string(idx);
                    const auto rel = std::filesystem::path("shards") / (id + ".gshard");
                    const auto full = tmp.dir / rel;
                    const auto w = write_gshard_atomic(full, recs);
                    ASSERT_TRUE(w.has_value()) << w.error();

                    TileShardEntry e;
                    e.id = id;
                    e.file_path = full;
                    e.gx = gx;
                    e.gy = gy;
                    e.core_min = {bmin.x, bmin.y, bmin.z};
                    e.core_max = {bmax.x, bmax.y, bmax.z};
                    e.halo_m = 2.0;
                    e.core_splats = recs.size();
                    e.total_splats = recs.size();
                    manifest.tiles.push_back(std::move(e));
                    manifest.total_core_splats += recs.size();
                }
            }
            const auto manifest_path = tmp.dir / "tiles_manifest.json";
            ASSERT_TRUE(write_tile_shard_manifest_v1_atomic(manifest_path, manifest).has_value());

            const auto ply_path = tmp.dir / "stitched.ply";
            const auto stitch = stitch_manifest_cores_to_ply_atomic(manifest, ply_path);
            ASSERT_TRUE(stitch.has_value()) << stitch.error();
            EXPECT_EQ(*stitch, 4u * kPerTile);

            // Build .rad from manifest AND from stitched PLY with small page_splats=1024 to exercise multi-level LoD.
            RadBuildConfig bcfg;
            bcfg.page_splats = 1024u;
            bcfg.cluster_ratio = 4u;
            bcfg.zstd_level = 1;

            const auto rad_from_manifest = tmp.dir / "scene_manifest.rad";
            const auto sum_m = build_rad_from_manifest(manifest_path, rad_from_manifest, bcfg);
            ASSERT_TRUE(sum_m.has_value()) << sum_m.error();
            EXPECT_GE(sum_m->num_pages, 25u);
            EXPECT_GE(sum_m->max_lod_level, 1u);
            EXPECT_EQ(sum_m->total_leaves, 4u * kPerTile);
            EXPECT_GT(sum_m->rad_file_bytes, 0u);
            EXPECT_GT(sum_m->meta_file_bytes, 0u);

            const auto rad_from_ply = tmp.dir / "scene_ply.rad";
            const auto sum_p = build_rad_from_ply(ply_path, rad_from_ply, bcfg);
            ASSERT_TRUE(sum_p.has_value()) << sum_p.error();
            EXPECT_EQ(sum_p->total_leaves, 4u * kPerTile);
            EXPECT_GE(sum_p->num_pages, 25u);

            verify_parent_child_containment(rad_from_manifest);
            verify_parent_child_containment(rad_from_ply);

            // Verify zero leftover .pending staging files.
            for (const auto& entry : std::filesystem::directory_iterator(tmp.dir)) {
                const auto name = entry.path().filename().string();
                EXPECT_EQ(name.find(".pending"), std::string::npos) << "Unexpected staging residue: " << name;
            }

            // Cold-start open via LoaderService: must dispatch to RAD and decode ONLY Chunk 0 (<= 1024 splats).
            LoaderService service;
            auto loaded = service.load(rad_from_manifest);
            ASSERT_TRUE(loaded.has_value()) << loaded.error().message;
            EXPECT_EQ(loaded->loader_used, "RAD");
            ASSERT_TRUE(std::holds_alternative<std::shared_ptr<core::SplatData>>(loaded->data));
            auto splat = std::get<std::shared_ptr<core::SplatData>>(loaded->data);
            ASSERT_NE(splat, nullptr);
            EXPECT_LE(splat->size(), bcfg.page_splats);
            EXPECT_GT(splat->size(), 0u);
            ASSERT_NE(splat->lod_tree, nullptr);
            EXPECT_TRUE(splat->lod_tree->rad_source.valid());
            EXPECT_TRUE(splat->lod_tree->meta_view.valid());
            EXPECT_EQ(splat->lod_tree->total_nodes(), sum_m->num_pages);
            for (std::size_t fi = 0; fi < splat->lod_tree->total_nodes(); ++fi) {
                const auto c = splat->lod_tree->center_at(fi);
                const float sz = splat->lod_tree->size_at(fi);
                EXPECT_TRUE(std::isfinite(c.x) && std::isfinite(c.y) && std::isfinite(c.z));
                EXPECT_TRUE(std::isfinite(sz) && sz > 0.0f);
            }

            // Streaming LoD + LRU eviction under tight VRAM budget (8 resident pages < 25+ total pages).
            RadStreamerConfig scfg;
            scfg.max_resident_pages = 8u;
            scfg.max_uploads_per_frame = 4u;
            scfg.target_pixel_error = 1.5f;
            RadLodStreamer streamer(scfg);
            const auto bound = streamer.bind(rad_from_manifest);
            ASSERT_TRUE(bound.has_value()) << bound.error();
            EXPECT_LE(streamer.stats().pinned_dma_bytes, 64u * 1024u * 1024u);

            // Far overview -> stays coarse on Chunk 0.
            auto upd_far = streamer.update_for_view(
                *splat, glm::dvec3(0.0, 0.0, 5000.0), glm::dvec3(0.0, 0.0, -1.0), 800.0f, 0.5f, nullptr);
            ASSERT_TRUE(upd_far.has_value()) << upd_far.error();
            EXPECT_EQ(streamer.stats().active_cut_pages, 1u);
            EXPECT_LE(streamer.stats().resident_pages, scfg.max_resident_pages);

            // Sweep close views across all 4 quadrants to force refinement AND LRU evictions.
            const std::array<glm::dvec3, 4> close_views = {
                glm::dvec3(-10.0, -10.0, 4.0),
                glm::dvec3(10.0, -10.0, 4.0),
                glm::dvec3(-10.0, 10.0, 4.0),
                glm::dvec3(10.0, 10.0, 4.0),
            };
            std::uint32_t max_cut_pages = 0;
            for (int pass = 0; pass < 3; ++pass) {
                for (const auto& pos : close_views) {
                    auto upd = streamer.update_for_view(
                        *splat, pos, glm::dvec3(0.0, 0.0, -1.0), 1200.0f, 0.4f, nullptr);
                    ASSERT_TRUE(upd.has_value()) << upd.error();
                    EXPECT_LE(streamer.stats().resident_pages, scfg.max_resident_pages);
                    EXPECT_GT(splat->size(), 0u);
                    max_cut_pages = std::max(max_cut_pages, streamer.stats().active_cut_pages);
                }
            }
            EXPECT_GT(max_cut_pages, 1u);
            EXPECT_GT(streamer.stats().evictions, 0u);
            EXPECT_GT(streamer.stats().cache_hits, 0u);
            EXPECT_LE(streamer.stats().resident_pages, scfg.max_resident_pages);
        }

        TEST(RadLodTest, LargeManifest72TilesHierarchicalRootAndStreaming) {
            TempDirGuard tmp("rad_72tiles");
            const auto shards_dir = tmp.dir / "shards";
            std::filesystem::create_directories(shards_dir);

            TileShardManifest manifest;
            manifest.macro_tile_size_m = 20.0;
            manifest.halo_m = 2.0;
            manifest.scene_scale = 90.0f;
            manifest.world_min = {0.0, 0.0, 0.0};
            manifest.world_max = {180.0, 160.0, 6.0};
            manifest.base_dir = tmp.dir;

            constexpr int kNx = 9;
            constexpr int kNy = 8;
            constexpr std::size_t kPerTile = 256u;
            for (int gy = 0; gy < kNy; ++gy) {
                for (int gx = 0; gx < kNx; ++gx) {
                    const int idx = gy * kNx + gx;
                    const glm::vec3 bmin(gx * 20.0f, gy * 20.0f, 0.0f);
                    const glm::vec3 bmax(bmin.x + 20.0f, bmin.y + 20.0f, 6.0f);
                    const auto recs = make_tile_splats(kPerTile, bmin, bmax, 1000u + static_cast<std::uint32_t>(idx));
                    const std::string id = "T" + std::to_string(idx);
                    const auto full = shards_dir / (id + ".gshard");
                    ASSERT_TRUE(write_gshard_atomic(full, recs).has_value());

                    TileShardEntry e;
                    e.id = id;
                    e.file_path = full;
                    e.gx = gx;
                    e.gy = gy;
                    e.core_min = {bmin.x, bmin.y, bmin.z};
                    e.core_max = {bmax.x, bmax.y, bmax.z};
                    e.halo_m = 2.0;
                    e.core_splats = recs.size();
                    e.total_splats = recs.size();
                    manifest.tiles.push_back(std::move(e));
                    manifest.total_core_splats += recs.size();
                }
            }
            // Add a halo-only tile (core_splats == 0 && total_splats > 0) to verify it is skipped.
            {
                const auto halo_recs = make_tile_splats(
                    128u, glm::vec3(180.0f, 0.0f, 0.0f), glm::vec3(200.0f, 20.0f, 6.0f), 9999u);
                const auto halo_path = shards_dir / "THALO.gshard";
                ASSERT_TRUE(write_gshard_atomic(halo_path, halo_recs).has_value());
                TileShardEntry e;
                e.id = "THALO";
                e.file_path = halo_path;
                e.gx = kNx;
                e.gy = 0;
                e.core_min = {180.0, 0.0, 0.0};
                e.core_max = {200.0, 20.0, 6.0};
                e.halo_m = 2.0;
                e.core_splats = 0u;
                e.total_splats = halo_recs.size();
                manifest.tiles.push_back(std::move(e));
            }

            const auto manifest_path = tmp.dir / "tiles_manifest.json";
            ASSERT_TRUE(write_tile_shard_manifest_v1_atomic(manifest_path, manifest).has_value());

            RadBuildConfig bcfg;
            bcfg.page_splats = 1024u;
            bcfg.cluster_ratio = 8u;
            bcfg.zstd_level = 1;
            const auto rad_path = tmp.dir / "city72.rad";
            const auto sum = build_rad_from_manifest(manifest_path, rad_path, bcfg);
            ASSERT_TRUE(sum.has_value()) << sum.error();
            EXPECT_EQ(sum->total_leaves, static_cast<std::uint64_t>(kNx * kNy) * kPerTile);
            EXPECT_GE(sum->max_lod_level, 2u);

            const auto dir = read_rad_directory(rad_path);
            ASSERT_TRUE(dir.has_value()) << dir.error();
            ASSERT_FALSE(dir->pages.empty());
            EXPECT_GE(dir->pages[0].child_count, 2u);
            EXPECT_LE(dir->pages[0].child_count, 8u);
            verify_parent_child_containment(rad_path);

            std::shared_ptr<core::SplatData> splat;
            {
                LoaderService service;
                auto loaded = service.load(rad_path);
                ASSERT_TRUE(loaded.has_value()) << loaded.error().message;
                splat = std::get<std::shared_ptr<core::SplatData>>(std::move(loaded->data));
                ASSERT_NE(splat, nullptr);
            }

            RadStreamerConfig scfg;
            scfg.max_resident_pages = 16u;
            scfg.max_uploads_per_frame = 4u;
            scfg.target_pixel_error = 1.5f;
            RadLodStreamer streamer(scfg);
            ASSERT_TRUE(streamer.bind(rad_path).has_value());

            // Close view over tile (4, 4): must refine cleanly past Chunk 0 under 16-page budget.
            int frames = 0;
            do {
                auto upd = streamer.update_for_view(
                    *splat, glm::dvec3(90.0, 90.0, 5.0), glm::dvec3(0.0, 0.0, -1.0), 1200.0f, 0.5f, nullptr);
                ASSERT_TRUE(upd.has_value()) << upd.error();
                EXPECT_LE(streamer.stats().resident_pages, scfg.max_resident_pages);
                EXPECT_GT(splat->size(), 0u);
                ++frames;
            } while (streamer.has_pending_uploads() && frames < 32);

            EXPECT_FALSE(streamer.has_pending_uploads());
            EXPECT_GT(streamer.stats().active_cut_pages, 1u);
            EXPECT_LE(streamer.stats().resident_pages, scfg.max_resident_pages);
        }

        TEST(RadLodTest, RejectsCorruptRadAndMetaFiles) {
            TempDirGuard tmp("rad_corrupt");
            const auto shards_dir = tmp.dir / "shards";
            std::filesystem::create_directories(shards_dir);

            // Build a small valid 3-level .rad + .rad.meta as a template for targeted corruptions.
            TileShardManifest manifest;
            manifest.macro_tile_size_m = 20.0;
            manifest.scene_scale = 20.0f;
            manifest.base_dir = tmp.dir;
            for (int i = 0; i < 2; ++i) {
                const auto recs = make_tile_splats(
                    2500u,
                    glm::vec3(static_cast<float>(i) * 20.0f, 0.0f, 0.0f),
                    glm::vec3(static_cast<float>(i) * 20.0f + 20.0f, 20.0f, 5.0f),
                    300u + static_cast<std::uint32_t>(i));
                const auto fp = shards_dir / ("C" + std::to_string(i) + ".gshard");
                ASSERT_TRUE(write_gshard_atomic(fp, recs).has_value());
                TileShardEntry e;
                e.id = "C" + std::to_string(i);
                e.file_path = fp;
                e.core_splats = recs.size();
                e.total_splats = recs.size();
                manifest.tiles.push_back(std::move(e));
                manifest.total_core_splats += recs.size();
            }
            const auto mp = tmp.dir / "tiles_manifest.json";
            ASSERT_TRUE(write_tile_shard_manifest_v1_atomic(mp, manifest).has_value());

            RadBuildConfig bcfg;
            bcfg.page_splats = 1024u;
            bcfg.cluster_ratio = 4u;
            bcfg.zstd_level = 1;
            const auto good_rad = tmp.dir / "good.rad";
            const auto good_meta = tmp.dir / "good.rad.meta";
            ASSERT_TRUE(build_rad_from_manifest(mp, good_rad, bcfg).has_value());

            auto read_bytes = [](const std::filesystem::path& p) {
                std::ifstream ifs(p, std::ios::binary);
                return std::vector<std::uint8_t>(std::istreambuf_iterator<char>(ifs), {});
            };
            auto write_bytes = [](const std::filesystem::path& p, const std::vector<std::uint8_t>& data) {
                std::ofstream ofs(p, std::ios::binary | std::ios::trunc);
                ofs.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
            };

            const auto rad_bytes = read_bytes(good_rad);
            const auto meta_bytes = read_bytes(good_meta);
            ASSERT_GE(rad_bytes.size(), sizeof(RadFileHeader) + 3u * sizeof(RadPageHeader));
            ASSERT_GE(meta_bytes.size(), sizeof(RadMetaFileHeader));

            // 1) Truncated .rad
            {
                const auto p = tmp.dir / "trunc.rad";
                write_bytes(p, std::vector<std::uint8_t>(rad_bytes.begin(), rad_bytes.begin() + 32));
                EXPECT_FALSE(read_rad_directory(p).has_value());
            }
            // 2) Excessive page_splats (> 1,048,576)
            {
                auto b = rad_bytes;
                RadFileHeader h{};
                std::memcpy(&h, b.data(), sizeof(h));
                h.page_splats = 2'000'000u;
                std::memcpy(b.data(), &h, sizeof(h));
                const auto p = tmp.dir / "huge_page_splats.rad";
                write_bytes(p, b);
                EXPECT_FALSE(read_rad_directory(p).has_value());
            }
            // 3) Cyclic parent_page (1 -> 2 -> 1)
            {
                auto b = rad_bytes;
                RadFileHeader h{};
                std::memcpy(&h, b.data(), sizeof(h));
                ASSERT_GE(h.num_pages, 3u);
                auto* pages = reinterpret_cast<RadPageHeader*>(b.data() + h.page_table_offset);
                pages[1].parent_page = 2u;
                pages[2].parent_page = 1u;
                const auto p = tmp.dir / "cyclic_parent.rad";
                write_bytes(p, b);
                EXPECT_FALSE(read_rad_directory(p).has_value());
            }
            // 4) Out-of-bounds child range
            {
                auto b = rad_bytes;
                RadFileHeader h{};
                std::memcpy(&h, b.data(), sizeof(h));
                auto* pages = reinterpret_cast<RadPageHeader*>(b.data() + h.page_table_offset);
                pages[0].first_child_page = h.num_pages - 1u;
                pages[0].child_count = 4u;
                const auto p = tmp.dir / "oob_child.rad";
                write_bytes(p, b);
                EXPECT_FALSE(read_rad_directory(p).has_value());
            }
            // 5) Truncated .rad.meta
            {
                const auto p = tmp.dir / "trunc.rad.meta";
                write_bytes(p, std::vector<std::uint8_t>(meta_bytes.begin(), meta_bytes.begin() + 24));
                EXPECT_FALSE(map_rad_meta_sidecar(p).has_value());
            }
            // 6) Unaligned chunks_offset in .rad.meta
            {
                auto b = meta_bytes;
                b.resize(b.size() + 16u, 0u);
                RadMetaFileHeader mh{};
                std::memcpy(&mh, b.data(), sizeof(mh));
                mh.chunks_offset = sizeof(RadMetaFileHeader) + 1u;
                std::memcpy(b.data(), &mh, sizeof(mh));
                const auto p = tmp.dir / "unaligned.rad.meta";
                write_bytes(p, b);
                EXPECT_FALSE(map_rad_meta_sidecar(p).has_value());
            }
            // 7) chunks_offset < sizeof(RadMetaFileHeader)
            {
                auto b = meta_bytes;
                RadMetaFileHeader mh{};
                std::memcpy(&mh, b.data(), sizeof(mh));
                mh.chunks_offset = 16u;
                std::memcpy(b.data(), &mh, sizeof(mh));
                const auto p = tmp.dir / "small_off.rad.meta";
                write_bytes(p, b);
                EXPECT_FALSE(map_rad_meta_sidecar(p).has_value());
            }
            // 8) chunk_count too small for node_count
            {
                auto b = meta_bytes;
                b.resize(200'000u, 0u);
                RadMetaFileHeader mh{};
                std::memcpy(&mh, b.data(), sizeof(mh));
                mh.node_count = core::SplatLodTree::kChunkSplats + 100u;
                mh.chunk_count = 1u;
                std::memcpy(b.data(), &mh, sizeof(mh));
                const auto p = tmp.dir / "small_chunks.rad.meta";
                write_bytes(p, b);
                EXPECT_FALSE(map_rad_meta_sidecar(p).has_value());
            }
            // 9) Overflowing node_count (UINT64_MAX)
            {
                auto b = meta_bytes;
                RadMetaFileHeader mh{};
                std::memcpy(&mh, b.data(), sizeof(mh));
                mh.node_count = std::numeric_limits<std::uint64_t>::max();
                mh.chunk_count = 1u;
                std::memcpy(b.data(), &mh, sizeof(mh));
                const auto p = tmp.dir / "overflow_nodes.rad.meta";
                write_bytes(p, b);
                EXPECT_FALSE(map_rad_meta_sidecar(p).has_value());
            }
        }

        TEST(RadLodTest, DoublePrecisionSpatialPlyAndMalformedPlyRejection) {
            TempDirGuard tmp("rad_ply_edge");

            // Guard quantize_rad_page against NaN/Inf inputs (no UB).
            {
                std::vector<DiffuseSplatRecord> dirty = make_tile_splats(
                    16u, glm::vec3(0.0f), glm::vec3(1.0f), 77u);
                dirty[0].x = std::numeric_limits<float>::quiet_NaN();
                dirty[1].scale[0] = std::numeric_limits<float>::infinity();
                dirty[2].opacity = -std::numeric_limits<float>::quiet_NaN();
                RadPageHeader hdr{};
                std::vector<RadQuantSplat> q;
                quantize_rad_page(dirty, hdr, q);
                ASSERT_EQ(q.size(), dirty.size());
                EXPECT_TRUE(std::isfinite(hdr.geometric_error_m));
                EXPECT_TRUE(std::isfinite(hdr.origin[0]) && std::isfinite(hdr.extent[0]));
            }

            // 1) Valid float64 (double) precision PLY with unsorted quadrants + trailing element face 0.
            const auto dbl_ply = tmp.dir / "double_unsorted.ply";
            constexpr std::size_t kQuadSplats = 1024u;
            std::vector<DiffuseSplatRecord> all_splats;
            all_splats.reserve(4u * kQuadSplats);
            const std::array<glm::vec3, 4> qmins = {
                glm::vec3(0.0f, 0.0f, 0.0f),
                glm::vec3(180.0f, 0.0f, 0.0f),
                glm::vec3(0.0f, 180.0f, 0.0f),
                glm::vec3(180.0f, 180.0f, 0.0f),
            };
            for (std::size_t q = 0; q < 4u; ++q) {
                const auto pts = make_tile_splats(
                    kQuadSplats, qmins[q], qmins[q] + glm::vec3(20.0f, 20.0f, 4.0f), 500u + static_cast<std::uint32_t>(q));
                all_splats.insert(all_splats.end(), pts.begin(), pts.end());
            }
            // Shuffle globally to simulate unsorted PLY input.
            std::mt19937 shuf_rng(42u);
            std::shuffle(all_splats.begin(), all_splats.end(), shuf_rng);

            {
                std::ofstream ofs(dbl_ply, std::ios::binary | std::ios::trunc);
                ofs << "ply\n"
                    << "format binary_little_endian 1.0\n"
                    << "element vertex " << all_splats.size() << "\n"
                    << "property double x\n"
                    << "property double y\n"
                    << "property double z\n"
                    << "property uchar dummy_tag\n"
                    << "property double f_dc_0\n"
                    << "property double f_dc_1\n"
                    << "property double f_dc_2\n"
                    << "property double opacity\n"
                    << "property double scale_0\n"
                    << "property double scale_1\n"
                    << "property double scale_2\n"
                    << "property double rot_0\n"
                    << "property double rot_1\n"
                    << "property double rot_2\n"
                    << "property double rot_3\n"
                    << "element face 0\n"
                    << "end_header\n";
                for (const auto& s : all_splats) {
                    auto wd = [&](float v) {
                        const double dv = static_cast<double>(v);
                        ofs.write(reinterpret_cast<const char*>(&dv), sizeof(dv));
                    };
                    wd(s.x);
                    wd(s.y);
                    wd(s.z);
                    const std::uint8_t tag = 7u;
                    ofs.write(reinterpret_cast<const char*>(&tag), sizeof(tag));
                    wd(s.f_dc[0]);
                    wd(s.f_dc[1]);
                    wd(s.f_dc[2]);
                    wd(s.opacity);
                    wd(s.scale[0]);
                    wd(s.scale[1]);
                    wd(s.scale[2]);
                    wd(s.rot[0]);
                    wd(s.rot[1]);
                    wd(s.rot[2]);
                    wd(s.rot[3]);
                }
            }

            RadBuildConfig bcfg;
            bcfg.page_splats = 1024u;
            bcfg.cluster_ratio = 4u;
            bcfg.zstd_level = 1;
            const auto dbl_rad = tmp.dir / "double_unsorted.rad";
            // Pass chunk_splats = 1024 (< 4096) to exercise multi-chunk spatial grid bucketing!
            const auto sum = build_rad_from_ply(dbl_ply, dbl_rad, bcfg, 1024u);
            ASSERT_TRUE(sum.has_value()) << sum.error();
            EXPECT_EQ(sum->total_leaves, all_splats.size());
            verify_parent_child_containment(dbl_rad);

            // Leaf pages must have tight local extents (<= 30 m), NOT the full 200 m scene span!
            const auto dir = read_rad_directory(dbl_rad);
            ASSERT_TRUE(dir.has_value()) << dir.error();
            for (const auto& p : dir->pages) {
                if (p.child_count == 0u) {
                    EXPECT_LT(p.extent[0], 40.0f);
                    EXPECT_LT(p.extent[1], 40.0f);
                }
            }

            // 2) Missing required property (no rot_3) -> rejected.
            {
                const auto bad = tmp.dir / "missing_rot3.ply";
                std::ofstream ofs(bad, std::ios::binary | std::ios::trunc);
                ofs << "ply\nformat binary_little_endian 1.0\nelement vertex 1\n"
                    << "property float x\nproperty float y\nproperty float z\n"
                    << "property float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\n"
                    << "property float opacity\n"
                    << "property float scale_0\nproperty float scale_1\nproperty float scale_2\n"
                    << "property float rot_0\nproperty float rot_1\nproperty float rot_2\n"
                    << "end_header\n";
                const std::array<float, 13> row{};
                ofs.write(reinterpret_cast<const char*>(row.data()), static_cast<std::streamsize>(sizeof(row)));
                ofs.close();
                EXPECT_FALSE(build_rad_from_ply(bad, tmp.dir / "bad1.rad", bcfg).has_value());
            }
            // 3) Non-vertex element preceding vertex -> rejected.
            {
                const auto bad = tmp.dir / "non_vertex_first.ply";
                std::ofstream ofs(bad, std::ios::binary | std::ios::trunc);
                ofs << "ply\nformat binary_little_endian 1.0\n"
                    << "element camera 1\nproperty float focal\n"
                    << "element vertex 1\n"
                    << "property float x\nproperty float y\nproperty float z\n"
                    << "property float f_dc_0\nproperty float f_dc_1\nproperty float f_dc_2\n"
                    << "property float opacity\n"
                    << "property float scale_0\nproperty float scale_1\nproperty float scale_2\n"
                    << "property float rot_0\nproperty float rot_1\nproperty float rot_2\nproperty float rot_3\n"
                    << "end_header\n";
                const std::array<float, 15> row{};
                ofs.write(reinterpret_cast<const char*>(row.data()), static_cast<std::streamsize>(sizeof(row)));
                ofs.close();
                EXPECT_FALSE(build_rad_from_ply(bad, tmp.dir / "bad2.rad", bcfg).has_value());
            }
            // 4) Non-numeric vertex count -> rejected cleanly (no uncaught exception).
            {
                const auto bad = tmp.dir / "bad_vcount.ply";
                std::ofstream ofs(bad, std::ios::binary | std::ios::trunc);
                ofs << "ply\nformat binary_little_endian 1.0\nelement vertex not_a_number\n"
                    << "property float x\nend_header\n";
                ofs.close();
                EXPECT_FALSE(build_rad_from_ply(bad, tmp.dir / "bad3.rad", bcfg).has_value());
            }
        }

        TEST(RadLodTest, AtomicParentToChildCutAndPendingUploadsAndRebindOnOverwrite) {
            TempDirGuard tmp("rad_atomic_cut");
            const auto shards_dir = tmp.dir / "shards";
            std::filesystem::create_directories(shards_dir);

            TileShardManifest manifest;
            manifest.macro_tile_size_m = 20.0;
            manifest.scene_scale = 20.0f;
            manifest.base_dir = tmp.dir;
            for (int gy = 0; gy < 2; ++gy) {
                for (int gx = 0; gx < 2; ++gx) {
                    const int idx = gy * 2 + gx;
                    const glm::vec3 bmin(-20.0f + gx * 20.0f, -20.0f + gy * 20.0f, 0.0f);
                    const glm::vec3 bmax(bmin.x + 20.0f, bmin.y + 20.0f, 6.0f);
                    const auto recs = make_tile_splats(1024u, bmin, bmax, 700u + static_cast<std::uint32_t>(idx));
                    const auto fp = shards_dir / ("Q" + std::to_string(idx) + ".gshard");
                    ASSERT_TRUE(write_gshard_atomic(fp, recs).has_value());
                    TileShardEntry e;
                    e.id = "Q" + std::to_string(idx);
                    e.file_path = fp;
                    e.core_splats = recs.size();
                    e.total_splats = recs.size();
                    manifest.tiles.push_back(std::move(e));
                    manifest.total_core_splats += recs.size();
                }
            }
            const auto mp = tmp.dir / "tiles_manifest.json";
            ASSERT_TRUE(write_tile_shard_manifest_v1_atomic(mp, manifest).has_value());

            RadBuildConfig bcfg;
            bcfg.page_splats = 1024u;
            bcfg.cluster_ratio = 4u;
            bcfg.zstd_level = 1;
            const auto rad_path = tmp.dir / "atomic4.rad";
            ASSERT_TRUE(build_rad_from_manifest(mp, rad_path, bcfg).has_value());

            const auto dir = read_rad_directory(rad_path);
            ASSERT_TRUE(dir.has_value()) << dir.error();
            ASSERT_EQ(dir->pages.size(), 5u); // 1 root + 4 leaf quadrant pages
            ASSERT_EQ(dir->pages[0].child_count, 4u);
            const std::size_t root_splats = dir->pages[0].splat_count;
            std::size_t children_total_splats = 0;
            for (std::uint32_t k = 0; k < 4u; ++k) {
                children_total_splats += dir->pages[dir->pages[0].first_child_page + k].splat_count;
            }

            std::shared_ptr<core::SplatData> splat;
            {
                LoaderService service;
                auto loaded = service.load(rad_path);
                ASSERT_TRUE(loaded.has_value()) << loaded.error().message;
                splat = std::get<std::shared_ptr<core::SplatData>>(std::move(loaded->data));
                ASSERT_NE(splat, nullptr);
            }

            // Binding a nonexistent file must fail cleanly and leave streamer unbound with 0 VRAM.
            RadStreamerConfig scfg;
            scfg.max_resident_pages = 8u;
            scfg.max_uploads_per_frame = 1u;
            scfg.target_pixel_error = 1.5f;
            RadLodStreamer streamer(scfg);
            EXPECT_FALSE(streamer.bind(tmp.dir / "does_not_exist.rad").has_value());
            EXPECT_FALSE(streamer.is_bound_to(tmp.dir / "does_not_exist.rad"));
            EXPECT_EQ(streamer.stats().vram_pool_bytes, 0u);

            ASSERT_TRUE(streamer.bind(rad_path).has_value());
            EXPECT_TRUE(streamer.is_bound_to(rad_path));

            // Pump 1 upload/frame at a close omnidirectional view (all 4 children desired).
            // Frames 1..4 must stay atomically on Chunk 0 (zero double-rendering with partial children),
            // and Frame 5 must switch atomically to all 4 children with has_pending_uploads() == false!
            for (int frame = 1; frame <= 4; ++frame) {
                auto upd = streamer.update_for_view(
                    *splat, glm::dvec3(0.0, 0.0, 4.0), glm::dvec3(0.0, 0.0, -1.0), 1200.0f, -1.0f, nullptr);
                ASSERT_TRUE(upd.has_value()) << upd.error();
                EXPECT_EQ(streamer.stats().active_cut_pages, 1u) << "frame " << frame;
                EXPECT_EQ(static_cast<std::size_t>(splat->size()), root_splats) << "frame " << frame;
                EXPECT_TRUE(streamer.has_pending_uploads()) << "frame " << frame;
            }

            auto upd5 = streamer.update_for_view(
                *splat, glm::dvec3(0.0, 0.0, 4.0), glm::dvec3(0.0, 0.0, -1.0), 1200.0f, -1.0f, nullptr);
            ASSERT_TRUE(upd5.has_value()) << upd5.error();
            EXPECT_EQ(streamer.stats().active_cut_pages, 4u);
            EXPECT_EQ(static_cast<std::size_t>(splat->size()), children_total_splats);
            EXPECT_FALSE(streamer.has_pending_uploads());

            // Release memory-mapped .rad.meta handle before overwriting rad_path on Windows,
            // then verify is_bound_to detects the changed file size/mtime and rebinds cleanly.
            splat.reset();
            manifest.tiles.pop_back();
            manifest.total_core_splats = 3u * 1024u;
            ASSERT_TRUE(write_tile_shard_manifest_v1_atomic(mp, manifest).has_value());
            ASSERT_TRUE(build_rad_from_manifest(mp, rad_path, bcfg).has_value());
            EXPECT_FALSE(streamer.is_bound_to(rad_path));
            ASSERT_TRUE(streamer.bind(rad_path).has_value());
            EXPECT_TRUE(streamer.is_bound_to(rad_path));
        }

        TEST(RadLodTest, StationaryViewMultiLevelTreeConvergesWithoutOscillation) {
            TempDirGuard tmp("rad_stationary_no_osc");
            const auto shards_dir = tmp.dir / "shards";
            std::filesystem::create_directories(shards_dir);

            // 10 tiles * 8192 splats = 81,920 leaves with page_splats=1024 -> 3+ LoD levels (80+ leaf pages + L1/L2/L0),
            // matching multi-block scenes where L2/L3 pages evict L1 ancestors from a bounded VRAM pool.
            TileShardManifest manifest;
            manifest.macro_tile_size_m = 20.0;
            manifest.halo_m = 2.0;
            manifest.scene_scale = 50.0f;
            manifest.world_min = {0.0, 0.0, 0.0};
            manifest.world_max = {100.0, 40.0, 6.0};
            manifest.base_dir = tmp.dir;

            constexpr std::size_t kPerTile = 8192u;
            for (int gy = 0; gy < 2; ++gy) {
                for (int gx = 0; gx < 5; ++gx) {
                    const int idx = gy * 5 + gx;
                    const glm::vec3 bmin(gx * 20.0f, gy * 20.0f, 0.0f);
                    const glm::vec3 bmax(bmin.x + 20.0f, bmin.y + 20.0f, 6.0f);
                    const auto recs = make_tile_splats(kPerTile, bmin, bmax, 900u + static_cast<std::uint32_t>(idx));
                    const auto fp = shards_dir / ("B" + std::to_string(idx) + ".gshard");
                    ASSERT_TRUE(write_gshard_atomic(fp, recs).has_value());
                    TileShardEntry e;
                    e.id = "B" + std::to_string(idx);
                    e.gx = gx;
                    e.gy = gy;
                    e.core_min = {bmin.x, bmin.y, bmin.z};
                    e.core_max = {bmax.x, bmax.y, bmax.z};
                    e.halo_m = 2.0;
                    e.core_splats = recs.size();
                    e.total_splats = recs.size();
                    e.file_path = fp;
                    manifest.tiles.push_back(std::move(e));
                    manifest.total_core_splats += recs.size();
                }
            }
            const auto mp = tmp.dir / "tiles_manifest.json";
            ASSERT_TRUE(write_tile_shard_manifest_v1_atomic(mp, manifest).has_value());

            RadBuildConfig bcfg;
            bcfg.page_splats = 1024u;
            bcfg.cluster_ratio = 4u;
            bcfg.zstd_level = 1;
            const auto rad_path = tmp.dir / "park_like.rad";
            const auto built = build_rad_from_manifest(mp, rad_path, bcfg);
            ASSERT_TRUE(built.has_value()) << built.error();
            ASSERT_GE(built->max_lod_level, 2u);
            ASSERT_GE(built->num_pages, 80u);

            LoaderService service;
            auto loaded = service.load(rad_path);
            ASSERT_TRUE(loaded.has_value()) << loaded.error().message;
            auto splat = std::get<std::shared_ptr<core::SplatData>>(std::move(loaded->data));
            ASSERT_NE(splat, nullptr);

            RadStreamerConfig scfg;
            scfg.max_resident_pages = 18u;
            scfg.max_uploads_per_frame = 4u;
            scfg.target_pixel_error = 1.0f;
            RadLodStreamer streamer(scfg);
            ASSERT_TRUE(streamer.bind(rad_path).has_value());

            const glm::dvec3 cam_pos(50.0, 20.0, 12.0);
            const glm::dvec3 cam_fwd(0.0, 0.0, -1.0);
            const float focal_px = 1200.0f;
            const float cos_half_fov = 0.55f;

            std::uint32_t prev_cut_pages = 0;
            bool converged = false;
            int converged_frame = -1;
            for (int frame = 1; frame <= 40; ++frame) {
                auto upd = streamer.update_for_view(*splat, cam_pos, cam_fwd, focal_px, cos_half_fov, nullptr);
                ASSERT_TRUE(upd.has_value()) << upd.error();
                const auto st = streamer.stats();
                EXPECT_LE(st.resident_pages, scfg.max_resident_pages);
                // Stationary view must refine monotonically without collapsing back to coarse levels.
                EXPECT_GE(st.active_cut_pages, prev_cut_pages)
                    << "Cut collapsed on stationary frame " << frame
                    << " (prev=" << prev_cut_pages << ", cur=" << st.active_cut_pages
                    << ", splats=" << st.active_splats << ")";
                prev_cut_pages = st.active_cut_pages;
                if (!streamer.has_pending_uploads() && !(*upd)) {
                    converged = true;
                    converged_frame = frame;
                    break;
                }
            }
            EXPECT_TRUE(converged) << "Stationary .rad view failed to converge within 40 frames (oscillating/thrashing)";
            EXPECT_GT(streamer.stats().active_cut_pages, 4u);

            // Once converged, repeated frames on the exact same view must trigger 0 evictions and 0 cut rebuilds.
            const std::uint64_t evictions_at_conv = streamer.stats().evictions;
            const std::uint32_t cut_at_conv = streamer.stats().active_cut_pages;
            for (int extra = 0; extra < 5; ++extra) {
                auto upd = streamer.update_for_view(*splat, cam_pos, cam_fwd, focal_px, cos_half_fov, nullptr);
                ASSERT_TRUE(upd.has_value()) << upd.error();
                EXPECT_FALSE(*upd) << "Unexpected cut change after convergence at frame " << converged_frame;
                EXPECT_FALSE(streamer.has_pending_uploads());
                EXPECT_EQ(streamer.stats().evictions, evictions_at_conv);
                EXPECT_EQ(streamer.stats().active_cut_pages, cut_at_conv);
            }
        }

        TEST(RadLodTest, RotatingCameraMultiLevelTreeNeverCollapsesToCoarseRoot) {
            TempDirGuard tmp("rad_rotating_no_collapse");
            const auto shards_dir = tmp.dir / "shards";
            std::filesystem::create_directories(shards_dir);

            // 10 tiles * 8192 splats -> 4-level hierarchy (root -> 2 upper -> 10 tile roots -> 80 leaves).
            TileShardManifest manifest;
            manifest.macro_tile_size_m = 20.0;
            manifest.halo_m = 2.0;
            manifest.scene_scale = 50.0f;
            manifest.world_min = {0.0, 0.0, 0.0};
            manifest.world_max = {100.0, 40.0, 6.0};
            manifest.base_dir = tmp.dir;

            constexpr std::size_t kPerTile = 8192u;
            for (int gy = 0; gy < 2; ++gy) {
                for (int gx = 0; gx < 5; ++gx) {
                    const int idx = gy * 5 + gx;
                    const glm::vec3 bmin(gx * 20.0f, gy * 20.0f, 0.0f);
                    const glm::vec3 bmax(bmin.x + 20.0f, bmin.y + 20.0f, 6.0f);
                    const auto recs = make_tile_splats(kPerTile, bmin, bmax, 1100u + static_cast<std::uint32_t>(idx));
                    const auto fp = shards_dir / ("B" + std::to_string(idx) + ".gshard");
                    ASSERT_TRUE(write_gshard_atomic(fp, recs).has_value());
                    TileShardEntry e;
                    e.id = "B" + std::to_string(idx);
                    e.gx = gx;
                    e.gy = gy;
                    e.core_min = {bmin.x, bmin.y, bmin.z};
                    e.core_max = {bmax.x, bmax.y, bmax.z};
                    e.halo_m = 2.0;
                    e.core_splats = recs.size();
                    e.total_splats = recs.size();
                    e.file_path = fp;
                    manifest.tiles.push_back(std::move(e));
                    manifest.total_core_splats += recs.size();
                }
            }
            const auto mp = tmp.dir / "tiles_manifest.json";
            ASSERT_TRUE(write_tile_shard_manifest_v1_atomic(mp, manifest).has_value());

            RadBuildConfig bcfg;
            bcfg.page_splats = 1024u;
            bcfg.cluster_ratio = 4u;
            bcfg.zstd_level = 1;
            const auto rad_path = tmp.dir / "park_rotate.rad";
            ASSERT_TRUE(build_rad_from_manifest(mp, rad_path, bcfg).has_value());

            LoaderService service;
            auto loaded = service.load(rad_path);
            ASSERT_TRUE(loaded.has_value()) << loaded.error().message;
            auto splat = std::get<std::shared_ptr<core::SplatData>>(std::move(loaded->data));
            ASSERT_NE(splat, nullptr);

            RadStreamerConfig scfg;
            scfg.max_resident_pages = 18u;
            scfg.max_uploads_per_frame = 4u;
            scfg.target_pixel_error = 1.0f;
            RadLodStreamer streamer(scfg);
            ASSERT_TRUE(streamer.bind(rad_path).has_value());

            const glm::dvec3 cam_pos(50.0, 20.0, 4.0);
            const float focal_px = 1200.0f;
            const float cos_half_fov = 0.65f;

            // Warm up stationary view at yaw=0 until refined.
            for (int f = 0; f < 20; ++f) {
                auto upd = streamer.update_for_view(
                    *splat, cam_pos, glm::dvec3(0.0, 1.0, 0.0), focal_px, cos_half_fov, nullptr);
                ASSERT_TRUE(upd.has_value()) << upd.error();
            }
            ASSERT_GE(streamer.stats().active_cut_pages, 10u);

            // Rotate camera continuously 6 deg/frame: active cut must NEVER collapse to coarse root (< 6 pages).
            std::uint32_t min_cut = 1000u;
            for (int step = 1; step <= 45; ++step) {
                const double ang = static_cast<double>(step) * (6.0 * 3.14159265358979323846 / 180.0);
                const glm::dvec3 fwd(std::sin(ang), std::cos(ang), 0.0);
                auto upd = streamer.update_for_view(*splat, cam_pos, fwd, focal_px, cos_half_fov, nullptr);
                ASSERT_TRUE(upd.has_value()) << upd.error();
                const auto st = streamer.stats();
                EXPECT_LE(st.resident_pages, scfg.max_resident_pages);
                min_cut = std::min(min_cut, st.active_cut_pages);
                EXPECT_GE(st.active_cut_pages, 6u)
                    << "Cut collapsed during camera rotation at step " << step
                    << " (yaw=" << (step * 6) << " deg, cut=" << st.active_cut_pages
                    << ", splats=" << st.active_splats << ")";
            }
            EXPECT_GE(min_cut, 6u);

            // Exact 5-plane RadViewFrustum must keep forward pages sharp without collapsing while rotating.
            RadViewFrustum fr{};
            fr.tan_half_fov_x = 1.0f;
            fr.tan_half_fov_y = 0.58f;
            for (int step = 1; step <= 20; ++step) {
                const double ang = static_cast<double>(step) * (10.0 * 3.14159265358979323846 / 180.0);
                const glm::dvec3 fwd(std::sin(ang), std::cos(ang), 0.0);
                fr.cam_right = glm::dvec3(std::cos(ang), -std::sin(ang), 0.0);
                fr.cam_up = glm::dvec3(0.0, 0.0, 1.0);
                auto upd = streamer.update_for_view(*splat, cam_pos, fwd, focal_px, cos_half_fov, nullptr, &fr);
                ASSERT_TRUE(upd.has_value()) << upd.error();
                EXPECT_GE(streamer.stats().active_cut_pages, 6u) << "Frustum cut collapsed at step " << step;
            }
        }

        TEST(RadLodTest, DecodeRadPageToSoaMatchesRecordDecode) {
            TempDirGuard tmp("rad_soa_parity");
            const auto shards_dir = tmp.dir / "shards";
            std::filesystem::create_directories(shards_dir);

            const auto recs = make_tile_splats(2048u, glm::vec3(-10.0f, -5.0f, 0.0f), glm::vec3(15.0f, 25.0f, 8.0f), 4242u);
            const auto fp = shards_dir / "S0.gshard";
            ASSERT_TRUE(write_gshard_atomic(fp, recs).has_value());

            TileShardManifest manifest;
            manifest.macro_tile_size_m = 30.0;
            manifest.scene_scale = 30.0f;
            manifest.base_dir = tmp.dir;
            TileShardEntry e;
            e.id = "S0";
            e.file_path = fp;
            e.core_splats = recs.size();
            e.total_splats = recs.size();
            manifest.tiles.push_back(std::move(e));
            manifest.total_core_splats = recs.size();
            const auto mp = tmp.dir / "tiles_manifest.json";
            ASSERT_TRUE(write_tile_shard_manifest_v1_atomic(mp, manifest).has_value());

            RadBuildConfig bcfg;
            bcfg.page_splats = 1024u;
            bcfg.cluster_ratio = 4u;
            bcfg.zstd_level = 1;
            const auto rad_path = tmp.dir / "parity.rad";
            ASSERT_TRUE(build_rad_from_manifest(mp, rad_path, bcfg).has_value());

            const auto dir = read_rad_directory(rad_path);
            ASSERT_TRUE(dir.has_value()) << dir.error();
            ASSERT_GE(dir->pages.size(), 2u);

            std::ifstream ifs;
            ASSERT_TRUE(core::open_file_for_read(rad_path, std::ios::binary, ifs));
            RadPageDecodeWorkspace ws;

            const std::uint32_t cap = dir->header.page_splats;
            std::vector<float> means(static_cast<std::size_t>(cap) * 3u);
            std::vector<float> sh0(static_cast<std::size_t>(cap) * 3u);
            std::vector<float> scales(static_cast<std::size_t>(cap) * 3u);
            std::vector<float> rots(static_cast<std::size_t>(cap) * 4u);
            std::vector<float> opacs(cap);
            RadSoaPageView view{means.data(), sh0.data(), scales.data(), rots.data(), opacs.data(), cap};

            for (std::uint32_t pid = 0; pid < dir->pages.size(); ++pid) {
                const auto expected = read_rad_page_records(*dir, pid, ifs);
                ASSERT_TRUE(expected.has_value()) << expected.error();
                const auto got_n = decode_rad_page_to_soa(*dir, pid, ifs, ws, view);
                ASSERT_TRUE(got_n.has_value()) << got_n.error();
                ASSERT_EQ(*got_n, expected->size());
                for (std::size_t i = 0; i < expected->size(); ++i) {
                    const auto& r = (*expected)[i];
                    EXPECT_NEAR(means[i * 3u + 0u], r.x, 1e-6f);
                    EXPECT_NEAR(means[i * 3u + 1u], r.y, 1e-6f);
                    EXPECT_NEAR(means[i * 3u + 2u], r.z, 1e-6f);
                    EXPECT_NEAR(sh0[i * 3u + 0u], r.f_dc[0], 1e-6f);
                    EXPECT_NEAR(sh0[i * 3u + 1u], r.f_dc[1], 1e-6f);
                    EXPECT_NEAR(sh0[i * 3u + 2u], r.f_dc[2], 1e-6f);
                    EXPECT_NEAR(scales[i * 3u + 0u], r.scale[0], 1e-5f);
                    EXPECT_NEAR(scales[i * 3u + 1u], r.scale[1], 1e-5f);
                    EXPECT_NEAR(scales[i * 3u + 2u], r.scale[2], 1e-5f);
                    EXPECT_NEAR(rots[i * 4u + 0u], r.rot[0], 1e-5f);
                    EXPECT_NEAR(rots[i * 4u + 1u], r.rot[1], 1e-5f);
                    EXPECT_NEAR(rots[i * 4u + 2u], r.rot[2], 1e-5f);
                    EXPECT_NEAR(rots[i * 4u + 3u], r.rot[3], 1e-5f);
                    EXPECT_NEAR(opacs[i], r.opacity, 1e-6f);
                }
            }

            // Capacity too small must fail explicitly rather than truncating.
            RadSoaPageView tiny_view = view;
            tiny_view.capacity = 1u;
            EXPECT_FALSE(decode_rad_page_to_soa(*dir, 0u, ifs, ws, tiny_view).has_value());
        }

        TEST(RadLodTest, AsyncBackgroundStreamingConvergesNonBlockingAndReleasesFileHandles) {
            TempDirGuard tmp("rad_async_stream");
            const auto shards_dir = tmp.dir / "shards";
            std::filesystem::create_directories(shards_dir);

            TileShardManifest manifest;
            manifest.macro_tile_size_m = 20.0;
            manifest.halo_m = 2.0;
            manifest.scene_scale = 50.0f;
            manifest.world_min = {0.0, 0.0, 0.0};
            manifest.world_max = {100.0, 40.0, 6.0};
            manifest.base_dir = tmp.dir;

            constexpr std::size_t kPerTile = 8192u;
            for (int gy = 0; gy < 2; ++gy) {
                for (int gx = 0; gx < 5; ++gx) {
                    const int idx = gy * 5 + gx;
                    const glm::vec3 bmin(gx * 20.0f, gy * 20.0f, 0.0f);
                    const glm::vec3 bmax(bmin.x + 20.0f, bmin.y + 20.0f, 6.0f);
                    const auto recs = make_tile_splats(kPerTile, bmin, bmax, 1300u + static_cast<std::uint32_t>(idx));
                    const auto fp = shards_dir / ("A" + std::to_string(idx) + ".gshard");
                    ASSERT_TRUE(write_gshard_atomic(fp, recs).has_value());
                    TileShardEntry e;
                    e.id = "A" + std::to_string(idx);
                    e.gx = gx;
                    e.gy = gy;
                    e.core_min = {bmin.x, bmin.y, bmin.z};
                    e.core_max = {bmax.x, bmax.y, bmax.z};
                    e.halo_m = 2.0;
                    e.core_splats = recs.size();
                    e.total_splats = recs.size();
                    e.file_path = fp;
                    manifest.tiles.push_back(std::move(e));
                    manifest.total_core_splats += recs.size();
                }
            }
            const auto mp = tmp.dir / "tiles_manifest.json";
            ASSERT_TRUE(write_tile_shard_manifest_v1_atomic(mp, manifest).has_value());

            RadBuildConfig bcfg;
            bcfg.page_splats = 1024u;
            bcfg.cluster_ratio = 4u;
            bcfg.zstd_level = 1;
            const auto rad_path = tmp.dir / "async_scene.rad";
            ASSERT_TRUE(build_rad_from_manifest(mp, rad_path, bcfg).has_value());

            std::shared_ptr<core::SplatData> splat;
            {
                LoaderService service;
                auto loaded = service.load(rad_path);
                ASSERT_TRUE(loaded.has_value()) << loaded.error().message;
                splat = std::get<std::shared_ptr<core::SplatData>>(std::move(loaded->data));
                ASSERT_NE(splat, nullptr);
            }

            RadStreamerConfig scfg;
            scfg.max_resident_pages = 18u;
            scfg.max_uploads_per_frame = 4u;
            scfg.target_pixel_error = 1.0f;
            scfg.async_decode = true;
            RadLodStreamer streamer(scfg);
            ASSERT_TRUE(streamer.bind(rad_path).has_value());
            EXPECT_LE(streamer.stats().pinned_dma_bytes, 64u * 1024u * 1024u);

            const glm::dvec3 cam_pos(50.0, 20.0, 8.0);
            const glm::dvec3 cam_fwd(0.0, 1.0, 0.0);
            const float focal_px = 1200.0f;
            const float cos_half_fov = 0.55f;

            // Frame 1 in async mode must NOT synchronously block and upload pages on the render thread:
            // it enqueues root page to background workers and preserves Chunk 0 already in `splat`.
            const std::size_t initial_splats = splat->size();
            auto upd0 = streamer.update_for_view(*splat, cam_pos, cam_fwd, focal_px, cos_half_fov, nullptr);
            ASSERT_TRUE(upd0.has_value()) << upd0.error();
            EXPECT_EQ(streamer.stats().resident_pages, 0u);
            EXPECT_TRUE(streamer.has_pending_uploads());
            EXPECT_EQ(splat->size(), initial_splats);

            // Pump frames with short sleeps until async background workers decode and converge.
            std::uint32_t prev_cut = 0;
            bool converged = false;
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
            while (std::chrono::steady_clock::now() < deadline) {
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
                auto upd = streamer.update_for_view(*splat, cam_pos, cam_fwd, focal_px, cos_half_fov, nullptr);
                ASSERT_TRUE(upd.has_value()) << upd.error();
                const auto st = streamer.stats();
                EXPECT_LE(st.resident_pages, scfg.max_resident_pages);
                EXPECT_GE(st.active_cut_pages, prev_cut);
                prev_cut = st.active_cut_pages;
                if (!streamer.has_pending_uploads() && !(*upd) && st.active_cut_pages > 8u) {
                    converged = true;
                    break;
                }
            }
            ASSERT_TRUE(converged) << "Async .rad streamer did not converge within 10 s";
            EXPECT_GT(splat->size(), initial_splats);

            // Rotating camera under async decode must stay smooth without collapsing back to coarse root.
            for (int step = 1; step <= 18; ++step) {
                const double ang = static_cast<double>(step) * (10.0 * 3.14159265358979323846 / 180.0);
                const glm::dvec3 fwd(std::sin(ang), std::cos(ang), 0.0);
                auto upd = streamer.update_for_view(*splat, cam_pos, fwd, focal_px, cos_half_fov, nullptr);
                ASSERT_TRUE(upd.has_value()) << upd.error();
                EXPECT_GE(streamer.stats().active_cut_pages, 6u);
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
            }

            // Wait until idle, then verify background workers released file handles cleanly so Windows
            // can overwrite rad_path while streamer is still bound (without requiring explicit reset()).
            const auto idle_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
            while (streamer.has_pending_uploads() && std::chrono::steady_clock::now() < idle_deadline) {
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
                ASSERT_TRUE(streamer.update_for_view(*splat, cam_pos, cam_fwd, focal_px, cos_half_fov, nullptr).has_value());
            }
            EXPECT_FALSE(streamer.has_pending_uploads());

            // Release only the .rad.meta mmap in `splat`, keeping `streamer` bound and idle:
            // overwriting `rad_path` must succeed if workers closed their ifstream on idle.
            splat.reset();
            ASSERT_TRUE(build_rad_from_manifest(mp, rad_path, bcfg).has_value());

            // Reload splat and exercise rapid bind/reset lifecycle churn to verify clean worker shutdown
            // and safe synchronization of any in-flight DMAs.
            {
                LoaderService service;
                auto loaded = service.load(rad_path);
                ASSERT_TRUE(loaded.has_value()) << loaded.error().message;
                splat = std::get<std::shared_ptr<core::SplatData>>(std::move(loaded->data));
                ASSERT_NE(splat, nullptr);
            }
            for (int c = 0; c < 4; ++c) {
                streamer.reset();
                ASSERT_TRUE(streamer.bind(rad_path).has_value());
                ASSERT_TRUE(streamer.update_for_view(*splat, cam_pos, cam_fwd, focal_px, cos_half_fov, nullptr).has_value());
            }
            streamer.reset();
        }

        TEST(RadLodTest, AsyncCorruptPageDirectoryLinkageAndDetachFullVramRelease) {
            TempDirGuard tmp("rad_corrupt_and_detach");
            const auto shards_dir = tmp.dir / "shards";
            std::filesystem::create_directories(shards_dir);

            TileShardManifest manifest;
            manifest.macro_tile_size_m = 20.0;
            manifest.scene_scale = 20.0f;
            manifest.base_dir = tmp.dir;
            for (int gy = 0; gy < 2; ++gy) {
                for (int gx = 0; gx < 2; ++gx) {
                    const int idx = gy * 2 + gx;
                    const glm::vec3 bmin(-20.0f + gx * 20.0f, -20.0f + gy * 20.0f, 0.0f);
                    const glm::vec3 bmax(bmin.x + 20.0f, bmin.y + 20.0f, 6.0f);
                    const auto recs = make_tile_splats(1024u, bmin, bmax, 2100u + static_cast<std::uint32_t>(idx));
                    const auto fp = shards_dir / ("C" + std::to_string(idx) + ".gshard");
                    ASSERT_TRUE(write_gshard_atomic(fp, recs).has_value());
                    TileShardEntry e;
                    e.id = "C" + std::to_string(idx);
                    e.file_path = fp;
                    e.core_splats = recs.size();
                    e.total_splats = recs.size();
                    manifest.tiles.push_back(std::move(e));
                    manifest.total_core_splats += recs.size();
                }
            }
            const auto mp = tmp.dir / "tiles_manifest.json";
            ASSERT_TRUE(write_tile_shard_manifest_v1_atomic(mp, manifest).has_value());

            RadBuildConfig bcfg;
            bcfg.page_splats = 1024u;
            bcfg.cluster_ratio = 4u;
            bcfg.max_tile_root_splats = 0u; // Must clamp >= 1 without hanging (Minor #1).
            bcfg.zstd_level = 1;
            const auto rad_path = tmp.dir / "corrupt_test.rad";
            ASSERT_TRUE(build_rad_from_manifest(mp, rad_path, bcfg).has_value());

            const auto dir = read_rad_directory(rad_path);
            ASSERT_TRUE(dir.has_value()) << dir.error();
            ASSERT_EQ(dir->pages.size(), 5u);

            // 1. Directory bidirectional validation (I6): mismatched child->parent linkage & non-empty root parent must fail.
            {
                const auto bad_link = tmp.dir / "bad_parent_link.rad";
                std::filesystem::copy_file(rad_path, bad_link, std::filesystem::copy_options::overwrite_existing);
                std::fstream fs(bad_link, std::ios::binary | std::ios::in | std::ios::out);
                ASSERT_TRUE(fs.is_open());
                RadPageHeader p1 = dir->pages[1];
                p1.parent_page = 0xFFFFFFFFu; // Child 1 claims no parent while root 0 lists child 1.
                fs.seekp(static_cast<std::streamoff>(dir->header.page_table_offset + sizeof(RadPageHeader) * 1u));
                fs.write(reinterpret_cast<const char*>(&p1), sizeof(p1));
                fs.close();
                EXPECT_FALSE(read_rad_directory(bad_link).has_value());
            }
            {
                const auto bad_root = tmp.dir / "bad_root_parent.rad";
                std::filesystem::copy_file(rad_path, bad_root, std::filesystem::copy_options::overwrite_existing);
                std::fstream fs(bad_root, std::ios::binary | std::ios::in | std::ios::out);
                ASSERT_TRUE(fs.is_open());
                RadPageHeader p0 = dir->pages[0];
                p0.parent_page = 1u; // Root must have parent_page == 0xFFFFFFFFu.
                fs.seekp(static_cast<std::streamoff>(dir->header.page_table_offset));
                fs.write(reinterpret_cast<const char*>(&p0), sizeof(p0));
                fs.close();
                EXPECT_FALSE(read_rad_directory(bad_root).has_value());
            }

            // 2. Corrupt one leaf page Zstd payload on disk and verify async streamer records failure,
            // converges without infinite retries, preserves fallback rendering, and releases OS handles.
            {
                const auto corrupt_rad = tmp.dir / "corrupt_leaf.rad";
                std::filesystem::copy_file(rad_path, corrupt_rad, std::filesystem::copy_options::overwrite_existing);
                std::filesystem::copy_file(dir->meta_path, tmp.dir / "corrupt_leaf.rad.meta",
                                           std::filesystem::copy_options::overwrite_existing);
                {
                    std::fstream fs(corrupt_rad, std::ios::binary | std::ios::in | std::ios::out);
                    ASSERT_TRUE(fs.is_open());
                    const auto& leaf = dir->pages[1];
                    ASSERT_GT(leaf.compressed_bytes, 4u);
                    std::vector<std::uint8_t> junk(static_cast<std::size_t>(leaf.compressed_bytes), 0xABu);
                    fs.seekp(static_cast<std::streamoff>(leaf.compressed_offset));
                    fs.write(reinterpret_cast<const char*>(junk.data()), static_cast<std::streamsize>(junk.size()));
                }

                std::shared_ptr<core::SplatData> splat;
                {
                    LoaderService service;
                    auto loaded = service.load(corrupt_rad);
                    ASSERT_TRUE(loaded.has_value()) << loaded.error().message;
                    splat = std::get<std::shared_ptr<core::SplatData>>(std::move(loaded->data));
                    ASSERT_NE(splat, nullptr);
                }
                RadStreamerConfig scfg;
                scfg.max_resident_pages = 8u;
                scfg.max_uploads_per_frame = 2u;
                scfg.target_pixel_error = 1.0f;
                scfg.async_decode = true;
                RadLodStreamer streamer(scfg);
                ASSERT_TRUE(streamer.bind(corrupt_rad).has_value());

                bool settled = false;
                const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
                while (std::chrono::steady_clock::now() < deadline) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(2));
                    auto upd = streamer.update_for_view(
                        *splat, glm::dvec3(0.0, 0.0, 4.0), glm::dvec3(0.0, 0.0, -1.0), 1200.0f, -1.0f, nullptr);
                    ASSERT_TRUE(upd.has_value()) << upd.error();
                    if (!streamer.has_pending_uploads()) {
                        settled = true;
                        break;
                    }
                }
                EXPECT_TRUE(settled) << "Async streamer spun infinitely on corrupt page";
                EXPECT_GT(splat->size(), 0u);

                // Verify detach_from_splat() breaks zero-copy `active_*_` slice ownership (I1)
                // AND Windows can overwrite corrupt_rad while idle streamer is still bound.
                const void* sliced_ptr = splat->means_raw().data_ptr();
                streamer.detach_from_splat(*splat);
                EXPECT_NE(splat->means_raw().data_ptr(), sliced_ptr);
                EXPECT_GT(splat->size(), 0u);
                splat.reset();
                ASSERT_TRUE(build_rad_from_manifest(mp, corrupt_rad, bcfg).has_value());
            }
        }

        TEST(RadLodTest, AsyncTightBudgetZoomOutAndCrossStreamConvergesWithoutLivelock) {
            TempDirGuard tmp("rad_c1_pin_budget");
            const auto shards_dir = tmp.dir / "shards";
            std::filesystem::create_directories(shards_dir);

            TileShardManifest manifest;
            manifest.macro_tile_size_m = 20.0;
            manifest.halo_m = 2.0;
            manifest.scene_scale = 50.0f;
            manifest.world_min = {0.0, 0.0, 0.0};
            manifest.world_max = {100.0, 40.0, 6.0};
            manifest.base_dir = tmp.dir;

            constexpr std::size_t kPerTile = 8192u;
            for (int gy = 0; gy < 2; ++gy) {
                for (int gx = 0; gx < 5; ++gx) {
                    const int idx = gy * 5 + gx;
                    const glm::vec3 bmin(gx * 20.0f, gy * 20.0f, 0.0f);
                    const glm::vec3 bmax(bmin.x + 20.0f, bmin.y + 20.0f, 6.0f);
                    const auto recs = make_tile_splats(kPerTile, bmin, bmax, 3100u + static_cast<std::uint32_t>(idx));
                    const auto fp = shards_dir / ("P" + std::to_string(idx) + ".gshard");
                    ASSERT_TRUE(write_gshard_atomic(fp, recs).has_value());
                    TileShardEntry e;
                    e.id = "P" + std::to_string(idx);
                    e.gx = gx;
                    e.gy = gy;
                    e.core_min = {bmin.x, bmin.y, bmin.z};
                    e.core_max = {bmax.x, bmax.y, bmax.z};
                    e.core_splats = recs.size();
                    e.total_splats = recs.size();
                    e.file_path = fp;
                    manifest.tiles.push_back(std::move(e));
                    manifest.total_core_splats += recs.size();
                }
            }
            const auto mp = tmp.dir / "tiles_manifest.json";
            ASSERT_TRUE(write_tile_shard_manifest_v1_atomic(mp, manifest).has_value());

            RadBuildConfig bcfg;
            bcfg.page_splats = 1024u;
            bcfg.cluster_ratio = 4u;
            bcfg.zstd_level = 1;
            const auto rad_path = tmp.dir / "tight_pin.rad";
            ASSERT_TRUE(build_rad_from_manifest(mp, rad_path, bcfg).has_value());

            std::shared_ptr<core::SplatData> splat;
            {
                LoaderService service;
                auto loaded = service.load(rad_path);
                ASSERT_TRUE(loaded.has_value()) << loaded.error().message;
                splat = std::get<std::shared_ptr<core::SplatData>>(std::move(loaded->data));
                ASSERT_NE(splat, nullptr);
            }

            cudaStream_t custom_stream = nullptr;
            ASSERT_EQ(cudaStreamCreateWithFlags(&custom_stream, cudaStreamNonBlocking), cudaSuccess);
            struct StreamGuard {
                cudaStream_t s;
                ~StreamGuard() {
                    if (s) {
                        (void)cudaStreamSynchronize(s);
                        (void)cudaStreamDestroy(s);
                    }
                }
            } sg{custom_stream};

            RadStreamerConfig scfg;
            scfg.max_resident_pages = 10u; // Deliberately tight budget (< total tree pages) to exercise C1/I2
            scfg.max_uploads_per_frame = 2u;
            scfg.target_pixel_error = 1.0f;
            scfg.async_decode = true;
            RadLodStreamer streamer(scfg);
            ASSERT_TRUE(streamer.bind(rad_path).has_value());
            EXPECT_TRUE(streamer.is_bound_to_path(rad_path));

            // Zoom out across 5 distances from close (where intermediate L1 ancestors are evicted while L2 leaves
            // stay resident) to medium/far so evicted ancestors re-enter desired_cut under full VRAM pin pressure.
            const std::array<double, 5> heights = {4.0, 9.0, 16.0, 28.0, 60.0};
            for (const double z : heights) {
                const glm::dvec3 cam_pos(50.0, 20.0, z);
                const glm::dvec3 cam_fwd(0.0, 0.25, -0.968);
                bool converged = false;
                const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
                while (std::chrono::steady_clock::now() < deadline) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(2));
                    auto upd = streamer.update_for_view(*splat, cam_pos, cam_fwd, 1200.0f, 0.5f, custom_stream);
                    ASSERT_TRUE(upd.has_value()) << upd.error();
                    EXPECT_LE(streamer.stats().resident_pages, scfg.max_resident_pages);
                    if (!streamer.has_pending_uploads()) {
                        converged = true;
                        break;
                    }
                }
                ASSERT_TRUE(converged) << "Livelock or non-convergence at zoom height z=" << z;
                EXPECT_GT(splat->size(), 0u);
            }

            // Runtime set_config() toggling async_decode while bound must reset cleanly and rebind without races.
            scfg.async_decode = false;
            scfg.max_resident_pages = 12u;
            streamer.set_config(scfg);
            EXPECT_FALSE(streamer.is_bound_to_path(rad_path));
            ASSERT_TRUE(streamer.bind(rad_path).has_value());
            ASSERT_TRUE(streamer.update_for_view(
                *splat, glm::dvec3(50.0, 20.0, 8.0), glm::dvec3(0.0, 0.0, -1.0), 1200.0f, 0.5f, custom_stream).has_value());
            ASSERT_EQ(cudaStreamSynchronize(custom_stream), cudaSuccess);
            streamer.detach_from_splat(*splat);
            streamer.reset();
        }

        TEST(RadLodTest, SmallestThreeQuaternionPreserves180DegreeOrientation) {
            // Build records covering:
            //   - exact identity & 90/180 deg axis rotations
            //   - near-180 deg rotations (qw -> 0) where dropping qw caused up to 13.4 deg error
            //   - 256 pseudo-random rotations across all of SO(3)
            std::vector<DiffuseSplatRecord> records;
            auto push_quat = [&](float w, float x, float y, float z) {
                const float inv_n = 1.0f / std::sqrt(w * w + x * x + y * y + z * z);
                DiffuseSplatRecord r{};
                r.x = 1.0f;
                r.y = 2.0f;
                r.z = 3.0f;
                r.scale[0] = -2.0f;
                r.scale[1] = -2.0f;
                r.scale[2] = -4.0f;
                r.rot[0] = w * inv_n;
                r.rot[1] = x * inv_n;
                r.rot[2] = y * inv_n;
                r.rot[3] = z * inv_n;
                records.push_back(r);
            };
            push_quat(1.0f, 0.0f, 0.0f, 0.0f);       // identity
            push_quat(0.0f, 1.0f, 0.0f, 0.0f);       // exact 180 deg X
            push_quat(0.0f, 0.0f, 1.0f, 0.0f);       // exact 180 deg Y
            push_quat(0.0f, 0.0f, 0.0f, 1.0f);       // exact 180 deg Z
            push_quat(0.002f, 0.7071f, 0.7071f, 0.0f);
            push_quat(0.001f, 0.57735f, 0.57735f, 0.57735f);
            push_quat(0.004f, -0.8f, 0.6f, 0.0f);
            push_quat(0.0f, 0.6f, -0.8f, 0.0f);
            std::mt19937 rng(12345u);
            std::normal_distribution<float> norm(0.0f, 1.0f);
            for (int i = 0; i < 256; ++i) {
                push_quat(norm(rng), norm(rng), norm(rng), norm(rng));
            }

            RadPageHeader hdr{};
            std::vector<RadQuantSplat> quant;
            quantize_rad_page(records, hdr, quant);
            ASSERT_EQ(quant.size(), records.size());

            std::vector<DiffuseSplatRecord> decoded;
            dequantize_rad_page(hdr, quant, decoded);
            ASSERT_EQ(decoded.size(), records.size());

            auto angle_err_deg = [](const float a[4], const float b[4]) -> double {
                const double na = std::sqrt(static_cast<double>(a[0]) * a[0] + static_cast<double>(a[1]) * a[1] +
                                            static_cast<double>(a[2]) * a[2] + static_cast<double>(a[3]) * a[3]);
                const double nb = std::sqrt(static_cast<double>(b[0]) * b[0] + static_cast<double>(b[1]) * b[1] +
                                            static_cast<double>(b[2]) * b[2] + static_cast<double>(b[3]) * b[3]);
                const double dot = std::clamp(
                    std::abs(static_cast<double>(a[0]) * b[0] + static_cast<double>(a[1]) * b[1] +
                             static_cast<double>(a[2]) * b[2] + static_cast<double>(a[3]) * b[3]) /
                        (na * nb),
                    0.0, 1.0);
                return 2.0 * std::acos(dot) * (180.0 / 3.14159265358979323846);
            };

            double max_err = 0.0;
            double sum_sq_err = 0.0;
            for (std::size_t i = 0; i < records.size(); ++i) {
                const double err = angle_err_deg(records[i].rot, decoded[i].rot);
                max_err = std::max(max_err, err);
                sum_sq_err += err * err;
                EXPECT_LT(err, 1.8) << "dequantize_rad_page rotation error " << err << " deg at idx=" << i;
            }
            const double rms_err = std::sqrt(sum_sq_err / static_cast<double>(records.size()));
            EXPECT_LT(rms_err, 0.70) << "dequantize_rad_page RMS rotation error too high";
            // Exact identity and 180-deg axis rotations must decode with near-zero error.
            for (std::size_t i = 0; i < 4; ++i) {
                EXPECT_LT(angle_err_deg(records[i].rot, decoded[i].rot), 1e-4) << "axis rotation idx=" << i;
            }

            // Also verify decode_rad_page_to_soa matches dequantize_rad_page identically via a 1-page .rad file.
            TempDirGuard tmp("rad_s3_quat");
            const auto rad_path = tmp.dir / "quat.rad";
            const auto comp_res = compress_rad_page(quant, 3);
            ASSERT_TRUE(comp_res.has_value()) << comp_res.error();
            RadFileHeader file_hdr{};
            file_hdr.num_pages = 1u;
            file_hdr.page_splats = 512u;
            file_hdr.total_nodes = 1u;
            file_hdr.total_leaves = 1u;
            file_hdr.page_table_offset = sizeof(RadFileHeader);
            hdr.compressed_offset = sizeof(RadFileHeader) + sizeof(RadPageHeader);
            hdr.compressed_bytes = comp_res->size();
            {
                std::ofstream out(rad_path, std::ios::binary);
                ASSERT_TRUE(out.is_open());
                out.write(reinterpret_cast<const char*>(&file_hdr), sizeof(file_hdr));
                out.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
                out.write(reinterpret_cast<const char*>(comp_res->data()),
                          static_cast<std::streamsize>(comp_res->size()));
            }
            const auto dir_res = read_rad_directory(rad_path);
            ASSERT_TRUE(dir_res.has_value()) << dir_res.error();
            std::ifstream in(rad_path, std::ios::binary);
            ASSERT_TRUE(in.is_open());
            RadPageDecodeWorkspace ws;
            const std::uint32_t cnt = dir_res->pages[0].splat_count;
            std::vector<float> means(cnt * 3u), sh0(cnt * 3u), scales(cnt * 3u), rots(cnt * 4u), opacs(cnt);
            RadSoaPageView soa{means.data(), sh0.data(), scales.data(), rots.data(), opacs.data(), cnt};
            const auto soa_res = decode_rad_page_to_soa(*dir_res, 0u, in, ws, soa);
            ASSERT_TRUE(soa_res.has_value()) << soa_res.error();
            ASSERT_EQ(*soa_res, cnt);
            for (std::uint32_t j = 0; j < cnt; ++j) {
                for (int k = 0; k < 4; ++k) {
                    EXPECT_FLOAT_EQ(decoded[j].rot[k], rots[j * 4u + static_cast<std::uint32_t>(k)])
                        << "SoA decode diverged from dequantize_rad_page on splat " << j << " comp " << k;
                }
            }

            // Corrupt 0xFF/0xFF/0xFF quaternion bytes must still decode safely to a finite unit quaternion.
            RadQuantSplat corrupt_q{};
            corrupt_q.q0 = 0xFFu;
            corrupt_q.q1 = 0xFFu;
            corrupt_q.q2 = 0xFFu;
            std::vector<RadQuantSplat> corrupt_vec{corrupt_q};
            std::vector<DiffuseSplatRecord> corrupt_dec;
            dequantize_rad_page(hdr, corrupt_vec, corrupt_dec);
            ASSERT_EQ(corrupt_dec.size(), 1u);
            const float cn = std::sqrt(
                corrupt_dec[0].rot[0] * corrupt_dec[0].rot[0] +
                corrupt_dec[0].rot[1] * corrupt_dec[0].rot[1] +
                corrupt_dec[0].rot[2] * corrupt_dec[0].rot[2] +
                corrupt_dec[0].rot[3] * corrupt_dec[0].rot[3]);
            EXPECT_TRUE(std::isfinite(cn));
            EXPECT_NEAR(cn, 1.0f, 1e-5f);

            // Stale v1 .rad header must be rejected loudly by read_rad_directory.
            const auto v1_path = tmp.dir / "stale_v1.rad";
            RadFileHeader v1_hdr = file_hdr;
            v1_hdr.version = 1u;
            {
                std::ofstream out_v1(v1_path, std::ios::binary);
                ASSERT_TRUE(out_v1.is_open());
                out_v1.write(reinterpret_cast<const char*>(&v1_hdr), sizeof(v1_hdr));
                out_v1.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
                out_v1.write(reinterpret_cast<const char*>(comp_res->data()),
                             static_cast<std::streamsize>(comp_res->size()));
            }
            EXPECT_FALSE(read_rad_directory(v1_path).has_value());
        }

    } // namespace
} // namespace geosun::splat::io
