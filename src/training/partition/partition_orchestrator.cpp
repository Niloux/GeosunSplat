/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#define GLM_ENABLE_EXPERIMENTAL

#include "training/partition/partition_orchestrator.hpp"

#include "core/environment.hpp"
#include "core/logger.hpp"
#include "core/native_fs.hpp"
#include "core/path_utils.hpp"
#include "core/point_cloud.hpp"
#include "core/scene.hpp"
#include "core/skybox_shell.hpp"
#include "core/splat_data.hpp"
#include "core/tensor.hpp"
#include "io/atomic_output_path.hpp"
#include "io/init_shards_reader.hpp"
#include "training/components/global_appearance.hpp"
#include "training/trainer.hpp"

#include <cuda_runtime.h>
#include <glm/gtc/matrix_inverse.hpp>
#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtx/euler_angles.hpp>
#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <format>
#include <fstream>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace geosun::splat::training::partition {

    namespace {

        constexpr float kShC0 = 0.28209479177387814f;
        constexpr std::uint64_t kFnv1a64Offset = 14695981039346656037ULL;
        constexpr std::uint64_t kFnv1a64Prime = 1099511628211ULL;

        void fnv1a_mix(std::uint64_t& h, const void* data, const std::size_t bytes) noexcept {
            const auto* p = static_cast<const std::uint8_t*>(data);
            for (std::size_t i = 0; i < bytes; ++i) {
                h ^= static_cast<std::uint64_t>(p[i]);
                h *= kFnv1a64Prime;
            }
        }

        template <typename T>
        void fnv1a_mix_pod(std::uint64_t& h, const T& val) noexcept {
            fnv1a_mix(h, &val, sizeof(T));
        }

        void fnv1a_mix_double(std::uint64_t& h, const double v) noexcept {
            const double canonical = (v == 0.0) ? 0.0 : v;
            fnv1a_mix(h, &canonical, sizeof(canonical));
        }

        void fnv1a_mix_float(std::uint64_t& h, const float v) noexcept {
            const float canonical = (v == 0.0f) ? 0.0f : v;
            fnv1a_mix(h, &canonical, sizeof(canonical));
        }

        void fnv1a_mix_string(std::uint64_t& h, const std::string_view s) noexcept {
            const std::uint64_t len = static_cast<std::uint64_t>(s.size());
            fnv1a_mix_pod(h, len);
            if (!s.empty()) {
                fnv1a_mix(h, s.data(), s.size());
            }
        }

        void fnv1a_mix_cropbox(
            std::uint64_t& h,
            const std::optional<std::array<float, 6>>& cropbox,
            const std::optional<std::array<float, 3>>& cropbox_rotation) noexcept {
            const std::uint8_t has_cb = cropbox.has_value() ? 1u : 0u;
            fnv1a_mix_pod(h, has_cb);
            if (cropbox.has_value()) {
                for (const float v : *cropbox) {
                    fnv1a_mix_float(h, v);
                }
            }
            const std::uint8_t has_rot = cropbox_rotation.has_value() ? 1u : 0u;
            fnv1a_mix_pod(h, has_rot);
            if (cropbox_rotation.has_value()) {
                for (const float v : *cropbox_rotation) {
                    fnv1a_mix_float(h, v);
                }
            }
        }

        [[nodiscard]] std::string canonical_utf8_path(const std::filesystem::path& path) {
            if (path.empty()) {
                return {};
            }
            std::error_code ec;
            auto normalized = core::native_fs::weakly_canonical(path, ec);
            if (ec || normalized.empty()) {
                ec.clear();
                normalized = core::native_fs::absolute(path, ec).lexically_normal();
                if (ec || normalized.empty()) {
                    normalized = path.lexically_normal();
                }
            } else {
                normalized = normalized.lexically_normal();
            }
            return core::path_to_utf8(normalized);
        }

        [[nodiscard]] std::optional<std::uint64_t> json_u64_field(
            const nlohmann::json& j,
            const char* key) noexcept {
            if (!j.is_object() || !j.contains(key)) {
                return std::nullopt;
            }
            const auto& v = j.at(key);
            if (!v.is_number_unsigned()) {
                return std::nullopt;
            }
            return v.get<std::uint64_t>();
        }

        [[nodiscard]] std::optional<double> env_double(const char* name) {
#ifdef GSPLAT_DELIVERY_MODE
            (void)name;
            return std::nullopt;
#else
            const auto v = core::environment::value(name);
            if (!v || v->empty()) {
                return std::nullopt;
            }
            char* end = nullptr;
            const double d = std::strtod(v->c_str(), &end);
            if (end == v->c_str() || !std::isfinite(d)) {
                return std::nullopt;
            }
            return d;
#endif
        }

        [[nodiscard]] std::optional<std::size_t> env_size(const char* name) {
#ifdef GSPLAT_DELIVERY_MODE
            (void)name;
            return std::nullopt;
#else
            const auto v = core::environment::value(name);
            if (!v || v->empty()) {
                return std::nullopt;
            }
            return core::environment::unsigned_integer<std::size_t>(*v);
#endif
        }

        [[nodiscard]] std::expected<void, std::string> write_json_atomic(
            const std::filesystem::path& path,
            const nlohmann::json& j) {
            if (const auto parent = path.parent_path(); !parent.empty()) {
                std::error_code ec;
                (void)core::native_fs::create_directories(parent, ec);
                if (ec) {
                    return std::unexpected(std::format(
                        "Failed creating directory '{}': {}", core::path_to_utf8(parent), ec.message()));
                }
            }
            std::string payload = j.dump(2);
            payload.push_back('\n');
            const auto pending = io::make_atomic_staging_path(path, ".json.pending");
            {
                std::ofstream ofs;
                if (!core::open_file_for_write(pending, std::ios::binary | std::ios::trunc, ofs)) {
                    return std::unexpected(std::format("Cannot write '{}'", core::path_to_utf8(pending)));
                }
                ofs.write(payload.data(), static_cast<std::streamsize>(payload.size()));
                ofs.flush();
                if (!ofs) {
                    ofs.close();
                    io::remove_file_if_exists(pending);
                    return std::unexpected("Failed writing pending JSON");
                }
            }
            if (const auto pub = io::publish_atomic_file(pending, path); !pub) {
                io::remove_file_if_exists(pending);
                return std::unexpected(pub.error());
            }
            return {};
        }

        struct JsonReadResult {
            bool exists = false;
            bool valid = false;
            nlohmann::json value;
            std::string error;
        };

        [[nodiscard]] JsonReadResult try_read_json_strict(const std::filesystem::path& path) {
            JsonReadResult out;
            std::error_code ec;
            if (!core::native_fs::is_regular_file(path, ec)) {
                return out;
            }
            out.exists = true;
            std::ifstream ifs;
            if (!core::open_file_for_read(path, std::ios::binary, ifs)) {
                out.error = "无法读取文件: " + core::path_to_utf8(path.filename());
                return out;
            }
            try {
                out.value = nlohmann::json::parse(ifs);
                if (!out.value.is_object()) {
                    out.error = "JSON 根对象无效: " + core::path_to_utf8(path.filename());
                    return out;
                }
                out.valid = true;
            } catch (const std::exception& e) {
                out.error = std::format("JSON 解析失败 ({}): {}", core::path_to_utf8(path.filename()), e.what());
            } catch (...) {
                out.error = "JSON 解析失败: " + core::path_to_utf8(path.filename());
            }
            return out;
        }

        [[nodiscard]] std::optional<nlohmann::json> try_read_json(const std::filesystem::path& path) {
            auto r = try_read_json_strict(path);
            if (!r.valid) {
                return std::nullopt;
            }
            return std::move(r.value);
        }

        [[nodiscard]] std::vector<std::shared_ptr<core::Camera>> filter_training_cameras(
            const core::Scene& scene,
            const core::param::TrainingParameters& base_params) {
            std::vector<std::shared_ptr<core::Camera>> out;
            const auto active = scene.getActiveCameras();
            const bool holdout = base_params.optimization.holds_out_eval_images();
            out.reserve(active.size());
            for (const auto& cam : active) {
                if (!cam || !cam->has_image()) {
                    continue;
                }
                if (holdout && cam->split() == core::CameraSplit::Eval) {
                    continue;
                }
                cam->set_split(core::CameraSplit::Train);
                out.push_back(cam);
            }
            return out;
        }

        struct GlobalRoiFilter {
            bool active = false;
            glm::vec3 min_local{0.0f};
            glm::vec3 max_local{0.0f};
            glm::mat4 world_to_box{1.0f};

            [[nodiscard]] bool contains(const float x, const float y, const float z) const noexcept {
                if (!active) {
                    return true;
                }
                const glm::vec4 p = world_to_box * glm::vec4(x, y, z, 1.0f);
                return p.x >= min_local.x && p.x <= max_local.x &&
                       p.y >= min_local.y && p.y <= max_local.y &&
                       p.z >= min_local.z && p.z <= max_local.z;
            }
        };

        [[nodiscard]] GlobalRoiFilter build_global_roi_filter(const core::param::TrainingParameters& params) {
            GlobalRoiFilter f;
            if (!params.cropbox.has_value()) {
                return f;
            }
            const auto& b = *params.cropbox;
            const glm::vec3 bmin{b[0], b[1], b[2]};
            const glm::vec3 bmax{b[3], b[4], b[5]};
            if (!(bmin.x < bmax.x && bmin.y < bmax.y && bmin.z < bmax.z)) {
                return f;
            }
            const glm::vec3 center = 0.5f * (bmin + bmax);
            const glm::vec3 half = 0.5f * (bmax - bmin);
            glm::mat4 box_to_world = glm::translate(glm::mat4{1.0f}, center);
            if (params.cropbox_rotation.has_value()) {
                const auto& deg = *params.cropbox_rotation;
                box_to_world *= glm::eulerAngleXYZ(
                    glm::radians(deg[0]), glm::radians(deg[1]), glm::radians(deg[2]));
            }
            f.world_to_box = glm::inverse(box_to_world);
            f.min_local = -half;
            f.max_local = half;
            f.active = true;
            return f;
        }

        // Builds a PointCloud cropped to `[halo_min, halo_max]` from init_shards (preferred)
        // or the master initial PointCloud, supplemented with Stage-1 coarse splats inside
        // the Halo if the local seed count is sparse.
        [[nodiscard]] std::expected<std::shared_ptr<core::PointCloud>, std::string> build_block_init_point_cloud(
            const std::optional<io::InitShardIndex>& init_shards,
            const std::shared_ptr<core::PointCloud>& fallback_pc,
            const std::filesystem::path& coarse_gshard_path,
            const glm::dvec3& halo_min,
            const glm::dvec3& halo_max,
            const std::size_t max_init_points,
            const std::stop_token stop) {
            std::vector<float> xyz;
            std::vector<std::uint8_t> rgb;

            // Priority 1: high-density GeosunPre init_shards (5 cm LAS voxels).
            if (init_shards.has_value()) {
                auto loaded = io::load_init_shard_points_in_box(
                    *init_shards, halo_min, halo_max, max_init_points);
                if (!loaded) {
                    return std::unexpected(loaded.error());
                }
                xyz = std::move(loaded->xyz);
                rgb = std::move(loaded->rgb);
            }

            // Priority 2: crop master initial PointCloud (points3D.ply).
            if (xyz.empty() && fallback_pc && fallback_pc->size() > 0 &&
                fallback_pc->means.is_valid() && fallback_pc->colors.is_valid()) {
                const core::Tensor m_cpu = fallback_pc->means.to(core::DataType::Float32).cpu().contiguous();
                const core::Tensor c_cpu = fallback_pc->colors.cpu().contiguous();
                const std::size_t n = static_cast<std::size_t>(fallback_pc->size());
                const float* pm = m_cpu.ptr<float>();
                const bool col_u8 = (c_cpu.dtype() == core::DataType::UInt8);
                const std::uint8_t* pc_u8 = col_u8 ? c_cpu.ptr<std::uint8_t>() : nullptr;
                const float* pc_f32 = col_u8 ? nullptr : c_cpu.ptr<float>();

                std::vector<std::size_t> inside;
                inside.reserve(n / 2u + 64u);
                for (std::size_t i = 0; i < n; ++i) {
                    const float x = pm[i * 3u + 0u];
                    const float y = pm[i * 3u + 1u];
                    const float z = pm[i * 3u + 2u];
                    if (x >= halo_min.x && x <= halo_max.x &&
                        y >= halo_min.y && y <= halo_max.y &&
                        z >= halo_min.z && z <= halo_max.z) {
                        inside.push_back(i);
                    }
                }
                const std::size_t stride =
                    (inside.size() > max_init_points && max_init_points > 0u)
                        ? std::max<std::size_t>(1u, (inside.size() + max_init_points - 1u) / max_init_points)
                        : 1u;
                xyz.reserve(std::min(inside.size(), max_init_points) * 3u);
                rgb.reserve(std::min(inside.size(), max_init_points) * 3u);
                for (std::size_t k = 0; k < inside.size() && (xyz.size() / 3u) < max_init_points; k += stride) {
                    const std::size_t idx = inside[k];
                    xyz.push_back(pm[idx * 3u + 0u]);
                    xyz.push_back(pm[idx * 3u + 1u]);
                    xyz.push_back(pm[idx * 3u + 2u]);
                    if (col_u8) {
                        rgb.push_back(pc_u8[idx * 3u + 0u]);
                        rgb.push_back(pc_u8[idx * 3u + 1u]);
                        rgb.push_back(pc_u8[idx * 3u + 2u]);
                    } else {
                        for (std::size_t ch = 0; ch < 3u; ++ch) {
                            const float v = std::clamp(pc_f32[idx * 3u + ch], 0.0f, 1.0f);
                            rgb.push_back(static_cast<std::uint8_t>(std::lround(v * 255.0f)));
                        }
                    }
                }
            }

            // Supplement from Stage-1 coarse splats inside Halo if seed points are sparse (< 25K).
            if ((xyz.size() / 3u) < 25'000u && !coarse_gshard_path.empty()) {
                const auto st = io::stream_gshard_records(
                    coarse_gshard_path,
                    0u,
                    [&](const std::span<const io::DiffuseSplatRecord> chunk) {
                        for (const auto& r : chunk) {
                            if ((xyz.size() / 3u) >= max_init_points) {
                                return false;
                            }
                            if (r.x >= halo_min.x && r.x <= halo_max.x &&
                                r.y >= halo_min.y && r.y <= halo_max.y &&
                                r.z >= halo_min.z && r.z <= halo_max.z) {
                                xyz.push_back(r.x);
                                xyz.push_back(r.y);
                                xyz.push_back(r.z);
                                for (int ch = 0; ch < 3; ++ch) {
                                    const float c = std::clamp(0.5f + kShC0 * r.f_dc[ch], 0.0f, 1.0f);
                                    rgb.push_back(static_cast<std::uint8_t>(std::lround(c * 255.0f)));
                                }
                            }
                        }
                        return true;
                    },
                    stop);
                if (!st) {
                    return std::unexpected(st.error());
                }
            }

            const std::size_t n_pts = xyz.size() / 3u;
            if (n_pts == 0u) {
                return std::shared_ptr<core::PointCloud>{nullptr};
            }
            auto means = core::Tensor::from_vector(xyz, {n_pts, 3u}, core::Device::CPU);
            auto colors = core::Tensor::empty_pageable_host({n_pts, 3u}, core::DataType::UInt8);
            std::memcpy(colors.ptr<std::uint8_t>(), rgb.data(), rgb.size());
            return std::make_shared<core::PointCloud>(std::move(means), std::move(colors));
        }

        // Clears any leftover `.pending` files from interrupted runs in a directory.
        void cleanup_stale_pending_files(const std::filesystem::path& dir) {
            std::error_code ec;
            if (!core::native_fs::is_directory(dir, ec)) {
                return;
            }
            for (const auto& entry : core::native_fs::directory_iterator(dir, ec)) {
                if (ec) break;
                const auto p = core::native_fs::entry_path(dir, entry.path());
                const std::string name = core::path_to_utf8(p.filename());
                if (name.find(".pending") != std::string::npos) {
                    io::remove_file_if_exists(p);
                }
            }
        }

        // Removes all per-block `.done.json` markers when upstream Stage-1 or partition plan changes.
        void invalidate_block_done_files(const std::filesystem::path& blocks_state_dir) {
            std::error_code ec;
            if (!core::native_fs::is_directory(blocks_state_dir, ec)) {
                return;
            }
            for (const auto& entry : core::native_fs::directory_iterator(blocks_state_dir, ec)) {
                if (ec) break;
                const auto p = core::native_fs::entry_path(blocks_state_dir, entry.path());
                const std::string name = core::path_to_utf8(p.filename());
                if (name.ends_with(".done.json")) {
                    io::remove_file_if_exists(p);
                }
            }
        }

        // Strips SB lobes (when requested), splits active splats into Core prefix [0, core_splats)
        // + Halo suffix [core_splats, total_splats), optionally enforces global ROI cropbox, and
        // writes atomic GSHARD01 shard.
        [[nodiscard]] std::expected<std::pair<std::size_t, std::size_t>, std::string> save_block_shard_atomic(
            core::SplatData& model,
            const PartitionBlock& block,
            const GlobalRoiFilter& global_roi,
            const bool apply_global_roi_crop,
            const std::filesystem::path& shard_path) {
            // Ensure frozen tail & SB are stripped before extraction.
            if (model.has_frozen_tail()) {
                model.strip_frozen_tail();
            }
            if (model.has_spherical_beta()) {
                model.clear_spherical_beta();
            }
            auto extracted = io::extract_diffuse_splat_records(model);
            if (!extracted) {
                return std::unexpected(extracted.error());
            }

            std::vector<io::DiffuseSplatRecord> core_recs;
            std::vector<io::DiffuseSplatRecord> halo_recs;
            core_recs.reserve(extracted->size());
            halo_recs.reserve(extracted->size() / 4u + 64u);

            for (const auto& r : *extracted) {
                const glm::dvec3 p(r.x, r.y, r.z);
                if (!block.contains_halo_point(p)) {
                    continue;
                }
                if (apply_global_roi_crop && !global_roi.contains(r.x, r.y, r.z)) {
                    continue;
                }
                if (block.owns_core_point(p)) {
                    core_recs.push_back(r);
                } else {
                    halo_recs.push_back(r);
                }
            }

            const std::size_t core_count = core_recs.size();
            core_recs.insert(core_recs.end(), halo_recs.begin(), halo_recs.end());
            const std::size_t total_count = core_recs.size();

            if (const auto w = io::write_gshard_atomic(shard_path, core_recs); !w) {
                return std::unexpected(w.error());
            }
            return std::pair<std::size_t, std::size_t>{core_count, total_count};
        }

    } // namespace

    double compute_block_halo_cap_multiplier(const PartitionBlock& block) noexcept {
        if (!(block.halo_m > 0.0) || !std::isfinite(block.halo_m)) {
            return 1.0;
        }
        const double core_dx = block.core_max.x - block.core_min.x;
        const double core_dy = block.core_max.y - block.core_min.y;
        const double core_dz = block.core_max.z - block.core_min.z;
        if (!(core_dx > 1e-3 && core_dy > 1e-3 && core_dz > 1e-3) ||
            !std::isfinite(core_dx) || !std::isfinite(core_dy) || !std::isfinite(core_dz) ||
            !std::isfinite(block.halo_min.x) || !std::isfinite(block.halo_max.x) ||
            !std::isfinite(block.halo_min.y) || !std::isfinite(block.halo_max.y) ||
            !std::isfinite(block.halo_min.z) || !std::isfinite(block.halo_max.z)) {
            return 1.0;
        }
        const double x_pad_neg = block.has_neighbor_x_neg
                                     ? std::clamp(block.core_min.x - block.halo_min.x, 0.0, block.halo_m)
                                     : 0.0;
        const double x_pad_pos = block.has_neighbor_x_pos
                                     ? std::clamp(block.halo_max.x - block.core_max.x, 0.0, block.halo_m)
                                     : 0.0;
        const double y_pad_neg = block.has_neighbor_y_neg
                                     ? std::clamp(block.core_min.y - block.halo_min.y, 0.0, block.halo_m)
                                     : 0.0;
        const double y_pad_pos = block.has_neighbor_y_pos
                                     ? std::clamp(block.halo_max.y - block.core_max.y, 0.0, block.halo_m)
                                     : 0.0;
        const double z_pad_neg = block.has_neighbor_z_neg
                                     ? std::clamp(block.core_min.z - block.halo_min.z, 0.0, block.halo_m)
                                     : 0.0;
        const double z_pad_pos = block.has_neighbor_z_pos
                                     ? std::clamp(block.halo_max.z - block.core_max.z, 0.0, block.halo_m)
                                     : 0.0;
        const double rx = (core_dx + x_pad_neg + x_pad_pos) / core_dx;
        const double ry = (core_dy + y_pad_neg + y_pad_pos) / core_dy;
        const double rz = (core_dz + z_pad_neg + z_pad_pos) / core_dz;
        const double mult = rx * ry * rz;
        if (!std::isfinite(mult)) {
            return 1.0;
        }
        return std::clamp(mult, 1.0, 1.65);
    }

    PartitionRunConfig build_partition_run_config(
        const core::param::TrainingParameters& base_params,
        const io::PartitionPolicyDecision& decision) {
        PartitionRunConfig cfg;
        cfg.target_block_splats = static_cast<std::size_t>(
            std::max<uint64_t>(1'500'000ULL, decision.target_block_splats));
        cfg.max_block_splats = static_cast<std::size_t>(
            std::max<uint64_t>(cfg.target_block_splats + 500'000ULL, decision.max_block_splats));

        // Stage-1 coarse scaffold scales elastically with GPU VRAM (2.2M on 8 GiB up to 8.0M
        // on 32+ GiB) for sharper global geometry and PPISP/Skybox anchoring.
        const uint64_t s1_vram_ref =
            decision.single_gpu_max_cap > 0u ? decision.single_gpu_max_cap : 32'000'000ULL;
        const uint64_t s1_cap_raw = static_cast<uint64_t>(
            std::llround(std::min(static_cast<double>(cfg.target_block_splats) * 0.55,
                                  static_cast<double>(s1_vram_ref) * 0.25) /
                         100'000.0) *
            100'000LL);
        cfg.stage1_max_cap = static_cast<std::size_t>(
            std::clamp<uint64_t>(s1_cap_raw, 1'500'000ULL, 8'000'000ULL));

        // Ensure Stage-1 covers at least ~2.5 epochs even on 10k-20k+ image scenes so per-frame
        // PPISP parameters converge before freezing into Stage-2.
        const std::size_t s1_from_base = base_params.optimization.iterations / 4u;
        const std::size_t s1_from_epochs =
            decision.train_images > 0u
                ? static_cast<std::size_t>(std::llround(
                      std::min(2.5 * static_cast<double>(decision.train_images), 35'000.0) / 1000.0)) *
                      1000u
                : 0u;
        const std::size_t s1_raw = std::min<std::size_t>(std::max(s1_from_base, s1_from_epochs), 35'000u);
        const std::size_t s1_rounded = ((s1_raw + 500u) / 1000u) * 1000u;
        cfg.stage1_iterations = std::clamp<std::size_t>(s1_rounded, 10'000u, 35'000u);

        // Frozen Stage-1 proxy splats scale continuously with GPU VRAM (400k at 8 GiB -> 1.5M at 30+ GiB).
        const double safe_vram_gb =
            (std::isfinite(decision.vram_gb) && decision.vram_gb > 0.0) ? decision.vram_gb : 0.0;
        const uint64_t proxy_rounded = static_cast<uint64_t>(
            std::llround((safe_vram_gb * 50'000.0) / 50'000.0) * 50'000LL);
        cfg.max_proxy_splats = static_cast<std::size_t>(
            std::clamp<uint64_t>(proxy_rounded, 400'000ULL, 1'500'000ULL));

#ifndef GSPLAT_DELIVERY_MODE
        if (const auto v = env_size("GSPLAT_PARTITION_TARGET_BLOCKS")) {
            cfg.force_block_count = *v;
        }
        if (const auto v = env_size("GSPLAT_PARTITION_MAX_BLOCK_SPLATS"); v && *v >= 100'000u) {
            cfg.max_block_splats = *v;
            cfg.target_block_splats = std::min(cfg.target_block_splats, *v);
        }
        bool halo_m_env_set = false;
        if (const auto v = env_double("GSPLAT_PARTITION_HALO_M"); v && *v >= 0.0) {
            cfg.halo_m = *v;
            halo_m_env_set = true;
        }
        const auto adaptive_halo_env = core::environment::value("GSPLAT_PARTITION_ADAPTIVE_HALO");
        if (adaptive_halo_env && !adaptive_halo_env->empty()) {
            cfg.adaptive_halo = core::environment::flag("GSPLAT_PARTITION_ADAPTIVE_HALO", cfg.adaptive_halo);
        } else if (halo_m_env_set) {
            cfg.adaptive_halo = false;
        }
        if (const auto v = env_size("GSPLAT_PARTITION_ASSIGN_MAX_WIDTH");
            v && *v >= 64u && *v <= static_cast<std::size_t>(std::numeric_limits<int>::max())) {
            cfg.assign_render_max_width = static_cast<int>(*v);
        }
        if (const auto v = env_double("GSPLAT_PARTITION_CUMULATIVE_VIS_STOP");
            v && *v > 0.1 && *v <= 1.0) {
            cfg.camera_cumulative_vis_stop = *v;
        }
        if (const auto v = env_double("GSPLAT_PARTITION_ALIGN_M"); v && *v >= 0.0) {
            cfg.macro_tile_align_m = *v;
        }
        if (const auto v = env_size("GSPLAT_PARTITION_PROXY_SPLATS")) {
            cfg.max_proxy_splats = *v;
        }
        if (core::environment::flag("GSPLAT_PARTITION_DISABLE_PROXY", false)) {
            cfg.enable_frozen_proxy = false;
        }
        if (const auto v = env_size("GSPLAT_PARTITION_STAGE1_ITERS"); v && *v > 0u) {
            cfg.stage1_iterations = *v;
        }
        if (const auto v = env_size("GSPLAT_PARTITION_STAGE1_MAX_WIDTH"); v && *v >= 256u) {
            cfg.stage1_max_width = static_cast<int>(*v);
        }
        if (const auto v = env_size("GSPLAT_PARTITION_STAGE1_MAX_CAP"); v && *v >= 50'000u) {
            cfg.stage1_max_cap = *v;
        }
        if (const auto v = env_size("GSPLAT_PARTITION_BLOCK_ITERS"); v && *v > 0u) {
            cfg.stage2_explicit_block_iters = *v;
        }
#endif
        return cfg;
    }

    std::pair<glm::dvec3, glm::dvec3> compute_robust_scene_bounds(
        const std::span<const glm::dvec3> coarse_pts,
        const std::span<const glm::dvec3> camera_centers) {
        std::vector<glm::dvec3> finite_cams;
        finite_cams.reserve(camera_centers.size());
        glm::dvec3 cam_min(std::numeric_limits<double>::infinity());
        glm::dvec3 cam_max(-std::numeric_limits<double>::infinity());
        for (const auto& c : camera_centers) {
            if (!std::isfinite(c.x) || !std::isfinite(c.y) || !std::isfinite(c.z)) {
                continue;
            }
            finite_cams.push_back(c);
            cam_min = glm::min(cam_min, c);
            cam_max = glm::max(cam_max, c);
        }

        std::array<std::vector<double>, 3> axes;
        for (auto& v : axes) {
            v.reserve(coarse_pts.size());
        }
        for (const auto& p : coarse_pts) {
            if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.z)) {
                continue;
            }
            axes[0].push_back(p.x);
            axes[1].push_back(p.y);
            axes[2].push_back(p.z);
        }

        const bool has_coarse = !axes[0].empty();
        glm::dvec3 q_lo(0.0);
        glm::dvec3 q_hi(0.0);
        if (has_coarse) {
            const std::size_t n = axes[0].size();
            const std::size_t lo_idx = static_cast<std::size_t>(std::floor(0.005 * static_cast<double>(n - 1u)));
            const std::size_t hi_idx = static_cast<std::size_t>(std::ceil(0.995 * static_cast<double>(n - 1u)));
            for (int a = 0; a < 3; ++a) {
                auto& v = axes[static_cast<std::size_t>(a)];
                std::nth_element(v.begin(), v.begin() + static_cast<std::ptrdiff_t>(lo_idx), v.end());
                q_lo[a] = v[lo_idx];
                if (hi_idx == lo_idx) {
                    q_hi[a] = q_lo[a];
                } else {
                    std::nth_element(v.begin() + static_cast<std::ptrdiff_t>(lo_idx + 1u),
                                     v.begin() + static_cast<std::ptrdiff_t>(hi_idx),
                                     v.end());
                    q_hi[a] = v[hi_idx];
                }
            }
        }

        if (finite_cams.empty()) {
            if (!has_coarse) {
                return {glm::dvec3(-10.0), glm::dvec3(10.0)};
            }
            return {q_lo, q_hi};
        }

        double b_med = 0.0;
        if (finite_cams.size() >= 2u) {
            constexpr std::size_t kMaxSub = 2048u;
            std::vector<glm::dvec3> sub_storage;
            std::span<const glm::dvec3> sub_cams = finite_cams;
            if (finite_cams.size() > kMaxSub) {
                sub_storage.reserve(kMaxSub);
                const std::size_t n_cam = finite_cams.size();
                for (std::size_t i = 0; i < kMaxSub; ++i) {
                    const std::size_t idx = (i * (n_cam - 1u)) / (kMaxSub - 1u);
                    sub_storage.push_back(finite_cams[idx]);
                }
                sub_cams = sub_storage;
            }
            std::vector<double> nn_dists;
            nn_dists.reserve(sub_cams.size());
            for (std::size_t i = 0; i < sub_cams.size(); ++i) {
                double best_d2 = std::numeric_limits<double>::infinity();
                for (std::size_t j = 0; j < sub_cams.size(); ++j) {
                    if (i == j) {
                        continue;
                    }
                    const glm::dvec3 d = sub_cams[i] - sub_cams[j];
                    const double d2 = glm::dot(d, d);
                    if (d2 < best_d2) {
                        best_d2 = d2;
                    }
                }
                nn_dists.push_back(std::isfinite(best_d2) ? std::sqrt(best_d2) : 0.0);
            }
            const std::size_t mid = nn_dists.size() / 2u;
            std::nth_element(nn_dists.begin(), nn_dists.begin() + static_cast<std::ptrdiff_t>(mid), nn_dists.end());
            b_med = nn_dists[mid];
            if ((nn_dists.size() & 1u) == 0u) {
                const double lo_mid = *std::max_element(
                    nn_dists.begin(), nn_dists.begin() + static_cast<std::ptrdiff_t>(mid));
                b_med = 0.5 * (lo_mid + b_med);
            }
        }

        const double margin_xy = std::clamp(b_med * 15.0, 25.0, 250.0);
        const double margin_z = std::clamp(b_med * 10.0, 15.0, 120.0);
        const glm::dvec3 safe_min = cam_min - glm::dvec3(margin_xy, margin_xy, margin_z);
        const glm::dvec3 safe_max = cam_max + glm::dvec3(margin_xy, margin_xy, margin_z);
        const glm::dvec3 cam_pad_min = cam_min - glm::dvec3(2.0);
        const glm::dvec3 cam_pad_max = cam_max + glm::dvec3(2.0);

        if (!has_coarse) {
            return {cam_pad_min, cam_pad_max};
        }

        glm::dvec3 out_min(0.0);
        glm::dvec3 out_max(0.0);
        for (int a = 0; a < 3; ++a) {
            const double inter_lo = std::max(q_lo[a], safe_min[a]);
            const double inter_hi = std::min(q_hi[a], safe_max[a]);
            if (inter_lo <= inter_hi) {
                out_min[a] = std::min(inter_lo, cam_pad_min[a]);
                out_max[a] = std::max(inter_hi, cam_pad_max[a]);
            } else {
                out_min[a] = cam_pad_min[a];
                out_max[a] = cam_pad_max[a];
            }
        }
        return {out_min, out_max};
    }

    void reweight_density_samples_with_init_shards(
        const io::InitShardIndex& init_shards,
        std::vector<DensitySample>& density_samples,
        std::vector<glm::dvec3>& scene_sample_pts) {
        const double ts = init_shards.tile_size_m;
        if (!std::isfinite(ts) || ts <= 0.0 || init_shards.total_points == 0u) {
            return;
        }
        auto tile_key = [](const std::int32_t gx, const std::int32_t gy) noexcept -> std::uint64_t {
            return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(gx)) << 32) |
                   static_cast<std::uint64_t>(static_cast<std::uint32_t>(gy));
        };
        std::unordered_map<std::uint64_t, std::uint64_t> tile_init_pts;
        tile_init_pts.reserve(init_shards.tiles.size());
        for (const auto& t : init_shards.tiles) {
            tile_init_pts[tile_key(t.gx, t.gy)] = t.point_count;
        }
        std::unordered_map<std::uint64_t, std::size_t> tile_coarse_cnt;
        tile_coarse_cnt.reserve(init_shards.tiles.size());
        for (const auto& s : density_samples) {
            const std::int32_t gx = static_cast<std::int32_t>(std::floor(s.pos.x / ts));
            const std::int32_t gy = static_cast<std::int32_t>(std::floor(s.pos.y / ts));
            ++tile_coarse_cnt[tile_key(gx, gy)];
        }
        const double base_pts_per_sample =
            static_cast<double>(init_shards.total_points) /
            static_cast<double>(std::max<std::size_t>(1u, density_samples.size()));
        const double safe_base = std::max(1e-6, base_pts_per_sample);
        for (auto& s : density_samples) {
            const std::int32_t gx = static_cast<std::int32_t>(std::floor(s.pos.x / ts));
            const std::int32_t gy = static_cast<std::int32_t>(std::floor(s.pos.y / ts));
            const std::uint64_t k = tile_key(gx, gy);
            const auto it_pts = tile_init_pts.find(k);
            const auto it_cnt = tile_coarse_cnt.find(k);
            if (it_pts != tile_init_pts.end() && it_cnt != tile_coarse_cnt.end() && it_cnt->second > 0u) {
                const double per_sample =
                    static_cast<double>(it_pts->second) / static_cast<double>(it_cnt->second);
                s.weight = std::clamp(per_sample / safe_base, 0.25, 4.0);
            }
        }
        for (const auto& t : init_shards.tiles) {
            if (t.point_count == 0u) {
                continue;
            }
            const std::uint64_t key = tile_key(t.gx, t.gy);
            if (tile_coarse_cnt.find(key) != tile_coarse_cnt.end()) {
                continue;
            }
            const double raw_w = static_cast<double>(t.point_count) / safe_base;
            const std::size_t k = std::clamp<std::size_t>(
                static_cast<std::size_t>(std::max<long long>(1, std::llround(std::min(raw_w, 64.0)))),
                1u, 64u);
            const double each_w = raw_w / static_cast<double>(k);
            const std::size_t nx = static_cast<std::size_t>(std::ceil(std::sqrt(static_cast<double>(k))));
            const std::size_t ny = (k + nx - 1u) / nx;
            const double z_mid = 0.5 * (static_cast<double>(t.z_min) + static_cast<double>(t.z_max));
            for (std::size_t i = 0; i < k; ++i) {
                const std::size_t iy = i / nx;
                const std::size_t ix = i % nx;
                const std::size_t cols_in_row = (iy + 1u == ny) ? (k - iy * nx) : nx;
                const glm::dvec3 p(
                    (static_cast<double>(t.gx) +
                     (static_cast<double>(ix) + 0.5) / static_cast<double>(cols_in_row)) *
                        ts,
                    (static_cast<double>(t.gy) +
                     (static_cast<double>(iy) + 0.5) / static_cast<double>(ny)) *
                        ts,
                    z_mid);
                density_samples.push_back({p, each_w});
                scene_sample_pts.push_back(p);
            }
        }
    }

    std::size_t estimate_partition_scene_splats(
        const std::uint64_t geom_point_count,
        const std::uint64_t init_point_count,
        const std::size_t train_camera_count,
        const double roi_frac,
        const std::size_t fallback_cap) noexcept {
        const double clamped_roi = std::isfinite(roi_frac) ? std::clamp(roi_frac, 0.05, 1.0) : 1.0;
        const double raw_geom = std::max(
            3.0 * static_cast<double>(geom_point_count),
            2.0 * static_cast<double>(init_point_count));
        const std::uint64_t c_geom =
            static_cast<std::uint64_t>(std::max<long long>(0, std::llround(raw_geom * clamped_roi)));
        const std::uint64_t c_views = static_cast<std::uint64_t>(train_camera_count) * 12000ULL;
        const std::uint64_t c_est =
            (c_geom > 0u && c_views > 0u) ? std::min(c_geom, c_views) : std::max(c_geom, c_views);
        if (c_est > 0u) {
            return static_cast<std::size_t>(
                std::min<std::uint64_t>(
                    c_est, static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())));
        }
        return fallback_cap;
    }

    PartitionFingerprints compute_partition_fingerprints(
        const core::param::TrainingParameters& base_params,
        const PartitionRunConfig& config,
        const std::span<const std::string> train_camera_names) {
        PartitionFingerprints fp;

        // 1. dataset_fingerprint: canonical UTF-8 data_path + scene.dat file size/header summary
        //    (if present) + train_cam_count + hash of sorted camera image names.
        {
            std::uint64_t h = kFnv1a64Offset;
            fnv1a_mix_string(h, canonical_utf8_path(base_params.dataset.data_path));

            const std::filesystem::path bundle_path = base_params.dataset.data_path / "scene.dat";
            std::error_code ec;
            const bool has_bundle_file = core::native_fs::is_regular_file(bundle_path, ec) && !ec;
            const std::uint8_t bundle_present = has_bundle_file ? 1u : 0u;
            fnv1a_mix_pod(h, bundle_present);
            if (has_bundle_file) {
                const std::uint64_t sz = static_cast<std::uint64_t>(core::native_fs::file_size(bundle_path, ec));
                fnv1a_mix_pod(h, ec ? std::uint64_t{0} : sz);
                if (const auto bundle_res = io::read_scene_bundle_cached(bundle_path);
                    bundle_res.has_value() && *bundle_res != nullptr) {
                    const auto& b = **bundle_res;
                    const std::uint8_t parsed_ok = 1u;
                    fnv1a_mix_pod(h, parsed_ok);
                    fnv1a_mix_pod(h, b.flags);
                    fnv1a_mix_pod(h, b.registered_images);
                    fnv1a_mix_pod(h, b.selected_images);
                    fnv1a_mix_pod(h, b.init_point_count);
                    fnv1a_mix_pod(h, b.geom_point_count);
                    for (const double v : b.cropbox) {
                        fnv1a_mix_double(h, v);
                    }
                    for (const double v : b.cropbox_rotation) {
                        fnv1a_mix_double(h, v);
                    }
                    const std::uint64_t rs_cnt = static_cast<std::uint64_t>(b.rs_cameras.size());
                    const std::uint64_t img_cnt = static_cast<std::uint64_t>(b.images.size());
                    fnv1a_mix_pod(h, rs_cnt);
                    fnv1a_mix_pod(h, img_cnt);
                } else {
                    const std::uint8_t parsed_ok = 0u;
                    fnv1a_mix_pod(h, parsed_ok);
                }
            }

            const std::uint64_t cam_count = static_cast<std::uint64_t>(train_camera_names.size());
            fnv1a_mix_pod(h, cam_count);
            std::vector<std::string_view> sorted_names;
            sorted_names.reserve(train_camera_names.size());
            for (const auto& name : train_camera_names) {
                sorted_names.emplace_back(name);
            }
            std::sort(sorted_names.begin(), sorted_names.end());
            for (const auto name : sorted_names) {
                fnv1a_mix_string(h, name);
            }
            fp.dataset_fingerprint = h;
        }

        // 2. stage1_config_hash
        {
            std::uint64_t h = kFnv1a64Offset;
            fnv1a_mix_pod(h, config.stage1_max_width);
            const std::uint64_t s1_cap = static_cast<std::uint64_t>(config.stage1_max_cap);
            const std::uint64_t s1_iters = static_cast<std::uint64_t>(config.stage1_iterations);
            fnv1a_mix_pod(h, s1_cap);
            fnv1a_mix_pod(h, s1_iters);
            fnv1a_mix_pod(h, base_params.dataset.resize_factor);
            fnv1a_mix_pod(h, base_params.dataset.max_width);
            fnv1a_mix_cropbox(h, base_params.cropbox, base_params.cropbox_rotation);
            fnv1a_mix_pod(h, base_params.dataset.test_every);
            const std::uint8_t eval_all_b = base_params.optimization.eval_all ? 1u : 0u;
            const std::uint8_t enable_eval_b = base_params.optimization.enable_eval ? 1u : 0u;
            fnv1a_mix_pod(h, eval_all_b);
            fnv1a_mix_pod(h, enable_eval_b);
            fnv1a_mix_string(h, canonical_utf8_path(base_params.dataset.val_list_path));
            const std::uint32_t app_bundle_ver = GlobalAppearanceBundle::kVersion;
            const std::uint8_t use_exp_b = base_params.optimization.use_exposure_correction ? 1u : 0u;
            const std::uint8_t bilat_active_b = base_params.optimization.bilateral_grid_active() ? 1u : 0u;
            const std::int32_t bg_mode_i = static_cast<std::int32_t>(base_params.optimization.bg_mode);
            fnv1a_mix_pod(h, app_bundle_ver);
            fnv1a_mix_pod(h, use_exp_b);
            fnv1a_mix_pod(h, bilat_active_b);
            fnv1a_mix_pod(h, base_params.optimization.bilateral_grid_X);
            fnv1a_mix_pod(h, base_params.optimization.bilateral_grid_Y);
            fnv1a_mix_pod(h, base_params.optimization.bilateral_grid_W);
            fnv1a_mix_pod(h, bg_mode_i);
            fp.stage1_config_hash = h;
        }

        // 3. plan_config_hash
        {
            constexpr std::uint32_t kPlannerAlgoVersion = 2u;
            std::uint64_t h = kFnv1a64Offset;
            fnv1a_mix_pod(h, kPlannerAlgoVersion);
            fnv1a_mix_pod(h, fp.dataset_fingerprint);
            fnv1a_mix_double(h, config.macro_tile_align_m);
            fnv1a_mix_double(h, config.halo_m);
            const std::uint8_t adaptive_halo_b = config.adaptive_halo ? 1u : 0u;
            fnv1a_mix_pod(h, adaptive_halo_b);
            fnv1a_mix_double(h, config.min_block_extent_m);
            const std::uint64_t t_splats = static_cast<std::uint64_t>(config.target_block_splats);
            const std::uint64_t m_splats = static_cast<std::uint64_t>(config.max_block_splats);
            const std::uint64_t f_blocks = static_cast<std::uint64_t>(config.force_block_count);
            fnv1a_mix_pod(h, t_splats);
            fnv1a_mix_pod(h, m_splats);
            fnv1a_mix_pod(h, f_blocks);
            fnv1a_mix_cropbox(h, base_params.cropbox, base_params.cropbox_rotation);
            fp.plan_config_hash = h;
        }

        // 4. stage2_config_hash
        {
            constexpr std::uint32_t kStage2AlgoVersion = 2u;
            std::uint64_t h = kFnv1a64Offset;
            fnv1a_mix_pod(h, kStage2AlgoVersion);
            const std::uint32_t app_bundle_ver = GlobalAppearanceBundle::kVersion;
            const std::uint8_t use_exp_b = base_params.optimization.use_exposure_correction ? 1u : 0u;
            const std::uint8_t bilat_active_b = base_params.optimization.bilateral_grid_active() ? 1u : 0u;
            const std::int32_t bg_mode_i = static_cast<std::int32_t>(base_params.optimization.bg_mode);
            const std::uint8_t proxy_en = config.enable_frozen_proxy ? 1u : 0u;
            const std::uint64_t proxy_max = static_cast<std::uint64_t>(config.max_proxy_splats);
            const std::uint64_t s2_min = static_cast<std::uint64_t>(config.stage2_min_block_iters);
            const std::uint64_t s2_max = static_cast<std::uint64_t>(config.stage2_max_block_iters);
            const std::uint64_t s2_exp = static_cast<std::uint64_t>(config.stage2_explicit_block_iters);
            const std::uint64_t max_blk_cam = static_cast<std::uint64_t>(config.max_blocks_per_camera);
            const std::uint64_t min_cam_blk = static_cast<std::uint64_t>(config.min_cameras_per_block);
            fnv1a_mix_pod(h, app_bundle_ver);
            fnv1a_mix_pod(h, use_exp_b);
            fnv1a_mix_pod(h, bilat_active_b);
            fnv1a_mix_pod(h, bg_mode_i);
            fnv1a_mix_pod(h, config.assign_render_max_width);
            fnv1a_mix_double(h, config.camera_cumulative_vis_stop);
            fnv1a_mix_double(h, config.camera_max_range_m);
            fnv1a_mix_double(h, config.camera_tau_vis);
            fnv1a_mix_pod(h, max_blk_cam);
            fnv1a_mix_pod(h, min_cam_blk);
            fnv1a_mix_pod(h, proxy_en);
            fnv1a_mix_pod(h, proxy_max);
            fnv1a_mix_float(h, config.seam_guard_band_m);
            fnv1a_mix_float(h, config.seam_guard_max_sigma_m);
            fnv1a_mix_double(h, config.stage2_iters_per_camera);
            fnv1a_mix_pod(h, s2_min);
            fnv1a_mix_pod(h, s2_max);
            fnv1a_mix_pod(h, s2_exp);
            fnv1a_mix_pod(h, base_params.dataset.resize_factor);
            fnv1a_mix_pod(h, base_params.dataset.max_width);
            fp.stage2_config_hash = h;
        }

        return fp;
    }

    PartitionRunConfig resolve_force_partition_config(
        const PartitionRunConfig& base_cfg,
        const std::uint64_t estimated_scene_cap,
        const glm::dvec3& scene_extent_m,
        const bool force_partition,
        std::string* note_out) {
        if (note_out) {
            note_out->clear();
        }
        PartitionRunConfig cfg = base_cfg;
        if (!force_partition) {
            return cfg;
        }
        if (cfg.force_block_count == 0u) {
            cfg.force_block_count = 4u;
            const std::size_t est = static_cast<std::size_t>(
                std::min<std::uint64_t>(estimated_scene_cap, static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())));
            cfg.max_block_splats = std::max<std::size_t>(est / 3u, 250'000u);
            cfg.target_block_splats = std::min(cfg.target_block_splats, cfg.max_block_splats);
        }

        const double max_xy = std::max(scene_extent_m.x, scene_extent_m.y);
        if (std::isfinite(max_xy) && max_xy > 0.0) {
            if (max_xy < 8.0) {
                if (note_out) {
                    *note_out = std::format(
                        "当前场景水平跨度仅 {:.1f} m（< 8 m），无法进一步切分为多块，将保持 1 块执行",
                        max_xy);
                }
            } else {
                const double required_span = 2.0 * std::max(cfg.min_block_extent_m, 2.0 * cfg.halo_m);
                if (max_xy < required_span) {
                    const double target_min_ext = std::clamp(max_xy * 0.42, 4.0, cfg.min_block_extent_m);
                    const double target_halo = std::clamp(target_min_ext * 0.45, 2.0, cfg.halo_m);
                    cfg.min_block_extent_m = target_min_ext;
                    cfg.halo_m = target_halo;
                    if (note_out) {
                        *note_out = std::format(
                            "强制分块已按场景跨度 ({:.1f} m) 自适应收缩最小块边长至 {:.1f} m、Halo 至 {:.1f} m",
                            max_xy, cfg.min_block_extent_m, cfg.halo_m);
                    }
                }
            }
        }
        return cfg;
    }

    std::expected<void, std::string> save_partition_run_config_atomic(
        const std::filesystem::path& path,
        const PartitionRunConfig& config,
        const bool holdout_eval_views) {
        nlohmann::json j;
        j["version"] = 3;
        j["holdout_eval_views"] = holdout_eval_views;
        j["stage1_max_width"] = config.stage1_max_width;
        j["stage1_max_cap"] = static_cast<std::uint64_t>(config.stage1_max_cap);
        j["stage1_iterations"] = static_cast<std::uint64_t>(config.stage1_iterations);
        j["macro_tile_align_m"] = config.macro_tile_align_m;
        j["halo_m"] = config.halo_m;
        j["adaptive_halo"] = config.adaptive_halo;
        j["min_block_extent_m"] = config.min_block_extent_m;
        j["target_block_splats"] = static_cast<std::uint64_t>(config.target_block_splats);
        j["max_block_splats"] = static_cast<std::uint64_t>(config.max_block_splats);
        j["force_block_count"] = static_cast<std::uint64_t>(config.force_block_count);
        j["assign_render_max_width"] = config.assign_render_max_width;
        j["camera_cumulative_vis_stop"] = config.camera_cumulative_vis_stop;
        j["camera_max_range_m"] = config.camera_max_range_m;
        j["camera_tau_vis"] = config.camera_tau_vis;
        j["max_blocks_per_camera"] = static_cast<std::uint64_t>(config.max_blocks_per_camera);
        j["min_cameras_per_block"] = static_cast<std::uint64_t>(config.min_cameras_per_block);
        j["enable_frozen_proxy"] = config.enable_frozen_proxy;
        j["max_proxy_splats"] = static_cast<std::uint64_t>(config.max_proxy_splats);
        j["seam_guard_band_m"] = config.seam_guard_band_m;
        j["seam_guard_max_sigma_m"] = config.seam_guard_max_sigma_m;
        j["stage2_iters_per_camera"] = config.stage2_iters_per_camera;
        j["stage2_min_block_iters"] = static_cast<std::uint64_t>(config.stage2_min_block_iters);
        j["stage2_max_block_iters"] = static_cast<std::uint64_t>(config.stage2_max_block_iters);
        j["stage2_explicit_block_iters"] = static_cast<std::uint64_t>(config.stage2_explicit_block_iters);
        j["stitch_ply"] = config.stitch_ply;
        return write_json_atomic(path, j);
    }

    namespace {
        [[nodiscard]] std::expected<SavedPartitionRunConfig, std::string> parse_partition_run_config_json(
            const nlohmann::json& j) {
            try {
                if (!j.contains("version") || !j.at("version").is_number_unsigned() ||
                    j.at("version").get<std::uint64_t>() != 3u) {
                    return std::unexpected("Unsupported run_config.json version (expected 3)");
                }
                SavedPartitionRunConfig out;
                if (j.contains("holdout_eval_views") && j.at("holdout_eval_views").is_boolean()) {
                    out.holdout_eval_views = j.at("holdout_eval_views").get<bool>();
                }
                auto& c = out.config;
                if (j.contains("stage1_max_width")) c.stage1_max_width = j.at("stage1_max_width").get<int>();
                if (j.contains("stage1_max_cap")) c.stage1_max_cap = static_cast<std::size_t>(j.at("stage1_max_cap").get<std::uint64_t>());
                if (j.contains("stage1_iterations")) c.stage1_iterations = static_cast<std::size_t>(j.at("stage1_iterations").get<std::uint64_t>());
                if (j.contains("macro_tile_align_m")) c.macro_tile_align_m = j.at("macro_tile_align_m").get<double>();
                if (j.contains("halo_m")) c.halo_m = j.at("halo_m").get<double>();
                if (j.contains("adaptive_halo")) c.adaptive_halo = j.at("adaptive_halo").get<bool>();
                if (j.contains("min_block_extent_m")) c.min_block_extent_m = j.at("min_block_extent_m").get<double>();
                if (j.contains("target_block_splats")) c.target_block_splats = static_cast<std::size_t>(j.at("target_block_splats").get<std::uint64_t>());
                if (j.contains("max_block_splats")) c.max_block_splats = static_cast<std::size_t>(j.at("max_block_splats").get<std::uint64_t>());
                if (j.contains("force_block_count")) c.force_block_count = static_cast<std::size_t>(j.at("force_block_count").get<std::uint64_t>());
                if (j.contains("assign_render_max_width")) c.assign_render_max_width = j.at("assign_render_max_width").get<int>();
                if (j.contains("camera_cumulative_vis_stop")) c.camera_cumulative_vis_stop = j.at("camera_cumulative_vis_stop").get<double>();
                if (j.contains("camera_max_range_m")) c.camera_max_range_m = j.at("camera_max_range_m").get<double>();
                if (j.contains("camera_tau_vis")) c.camera_tau_vis = j.at("camera_tau_vis").get<double>();
                if (j.contains("max_blocks_per_camera")) c.max_blocks_per_camera = static_cast<std::size_t>(j.at("max_blocks_per_camera").get<std::uint64_t>());
                if (j.contains("min_cameras_per_block")) c.min_cameras_per_block = static_cast<std::size_t>(j.at("min_cameras_per_block").get<std::uint64_t>());
                if (j.contains("enable_frozen_proxy")) c.enable_frozen_proxy = j.at("enable_frozen_proxy").get<bool>();
                if (j.contains("max_proxy_splats")) c.max_proxy_splats = static_cast<std::size_t>(j.at("max_proxy_splats").get<std::uint64_t>());
                if (j.contains("seam_guard_band_m")) c.seam_guard_band_m = j.at("seam_guard_band_m").get<float>();
                if (j.contains("seam_guard_max_sigma_m")) c.seam_guard_max_sigma_m = j.at("seam_guard_max_sigma_m").get<float>();
                if (j.contains("stage2_iters_per_camera")) c.stage2_iters_per_camera = j.at("stage2_iters_per_camera").get<double>();
                if (j.contains("stage2_min_block_iters")) c.stage2_min_block_iters = static_cast<std::size_t>(j.at("stage2_min_block_iters").get<std::uint64_t>());
                if (j.contains("stage2_max_block_iters")) c.stage2_max_block_iters = static_cast<std::size_t>(j.at("stage2_max_block_iters").get<std::uint64_t>());
                if (j.contains("stage2_explicit_block_iters")) c.stage2_explicit_block_iters = static_cast<std::size_t>(j.at("stage2_explicit_block_iters").get<std::uint64_t>());
                if (j.contains("stitch_ply")) c.stitch_ply = j.at("stitch_ply").get<bool>();
                return out;
            } catch (const std::exception& e) {
                return std::unexpected(std::format("Invalid run_config.json field: {}", e.what()));
            }
        }
    } // namespace

    std::expected<SavedPartitionRunConfig, std::string> load_partition_run_config(
        const std::filesystem::path& path) {
        const auto jr = try_read_json_strict(path);
        if (!jr.exists) {
            return std::unexpected("run_config.json does not exist");
        }
        if (!jr.valid) {
            return std::unexpected(jr.error);
        }
        return parse_partition_run_config_json(jr.value);
    }

    PartitionStateInspection inspect_partition_state_dir(
        const std::filesystem::path& output_dir,
        const std::optional<PartitionFingerprints>& current_fps) {
        PartitionStateInspection out;
        if (output_dir.empty()) {
            return out;
        }

        const std::filesystem::path state_dir = output_dir / "partition_state";
        const std::filesystem::path stage1_dir = state_dir / "stage1";
        const std::filesystem::path blocks_dir = state_dir / "blocks";
        const std::filesystem::path shards_dir = output_dir / "shards";
        const std::filesystem::path manifest_path = output_dir / "tiles_manifest.json";

        std::error_code ec;
        const bool has_state_dir = core::native_fs::is_directory(state_dir, ec);
        const bool has_shards_dir = core::native_fs::is_directory(shards_dir, ec);
        out.has_manifest = core::native_fs::is_regular_file(manifest_path, ec);
        if (!has_state_dir && !has_shards_dir && !out.has_manifest) {
            return out;
        }
        out.has_partition_state = true;

        bool legacy_run_config_v1 = false;
        bool legacy_run_config_v2 = false;
        const std::filesystem::path run_cfg_path = state_dir / "run_config.json";
        if (core::native_fs::is_regular_file(run_cfg_path, ec)) {
            const auto rc_jr = try_read_json_strict(run_cfg_path);
            if (!rc_jr.valid) {
                out.compat = PartitionResumeCompat::Corrupted;
                out.status_detail = "分块配置文件损坏: " + rc_jr.error;
                return out;
            }
            const auto ver = json_u64_field(rc_jr.value, "version");
            if (ver.has_value() && *ver == 1u) {
                legacy_run_config_v1 = true;
            } else if (ver.has_value() && *ver == 2u) {
                legacy_run_config_v2 = true;
            } else {
                const auto loaded_cfg = parse_partition_run_config_json(rc_jr.value);
                if (!loaded_cfg) {
                    out.compat = PartitionResumeCompat::Corrupted;
                    out.status_detail = "分块配置文件损坏: " + loaded_cfg.error();
                    return out;
                }
                out.has_saved_run_config = true;
                out.saved_run_config = loaded_cfg->config;
                out.saved_holdout_eval_views = loaded_cfg->holdout_eval_views;
            }
        }

        const std::filesystem::path stage1_done_path = stage1_dir / "stage1_done.json";
        const std::filesystem::path coarse_gshard_path = stage1_dir / "coarse_model.gshard";
        const std::filesystem::path global_app_path = stage1_dir / "global_appearance.gsb";
        const auto s1_jr = try_read_json_strict(stage1_done_path);
        if (s1_jr.exists && !s1_jr.valid) {
            out.compat = PartitionResumeCompat::Corrupted;
            out.status_detail = "Stage 1 状态文件损坏: " + s1_jr.error;
            return out;
        }

        std::optional<std::uint64_t> stored_ds;
        std::optional<std::uint64_t> stored_s1;
        if (s1_jr.valid) {
            stored_ds = json_u64_field(s1_jr.value, "dataset_fingerprint");
            stored_s1 = json_u64_field(s1_jr.value, "stage1_config_hash");
            const auto probed = io::probe_gshard_count(coarse_gshard_path);
            const bool has_app = core::native_fs::is_regular_file(global_app_path, ec);
            if (probed && *probed > 0u && has_app) {
                out.stage1_done = true;
            }
        }

        const std::filesystem::path plan_path = state_dir / "partition_plan.json";
        const std::filesystem::path plan_meta_path = state_dir / "partition_plan_meta.json";
        const auto plan_meta_jr = try_read_json_strict(plan_meta_path);
        if (plan_meta_jr.exists && !plan_meta_jr.valid) {
            out.compat = PartitionResumeCompat::Corrupted;
            out.status_detail = "分块规划元数据损坏: " + plan_meta_jr.error;
            return out;
        }

        std::optional<std::uint64_t> stored_plan_ds;
        std::optional<std::uint64_t> stored_plan_s1;
        std::optional<std::uint64_t> stored_plan_cfg;
        std::optional<std::uint64_t> stored_plan_hash;
        if (plan_meta_jr.valid) {
            stored_plan_ds = json_u64_field(plan_meta_jr.value, "dataset_fingerprint");
            stored_plan_s1 = json_u64_field(plan_meta_jr.value, "stage1_config_hash");
            stored_plan_cfg = json_u64_field(plan_meta_jr.value, "plan_config_hash");
            stored_plan_hash = json_u64_field(plan_meta_jr.value, "plan_hash");
        }

        std::optional<PartitionPlan> loaded_plan;
        if (core::native_fs::is_regular_file(plan_path, ec)) {
            auto pr = load_partition_plan(plan_path);
            if (!pr) {
                out.compat = PartitionResumeCompat::Corrupted;
                out.status_detail = "分块规划文件损坏: " + pr.error();
                return out;
            }
            loaded_plan = std::move(*pr);
            out.has_plan = true;
            out.total_blocks = static_cast<int>(loaded_plan->blocks.size());
        }

        if (stored_ds.has_value()) {
            out.stored_dataset_fingerprint = *stored_ds;
        } else if (stored_plan_ds.has_value()) {
            out.stored_dataset_fingerprint = *stored_plan_ds;
        }

        bool any_stage2_mismatch = false;
        if (loaded_plan.has_value()) {
            for (const auto& blk : loaded_plan->blocks) {
                const std::filesystem::path blk_done = blocks_dir / ("block_" + blk.id + ".done.json");
                const std::filesystem::path shard_path = shards_dir / ("block_" + blk.id + ".gshard");
                const auto bjr = try_read_json_strict(blk_done);
                if (!bjr.valid) {
                    continue;
                }
                const auto bh = json_u64_field(bjr.value, "plan_hash");
                const auto bds = json_u64_field(bjr.value, "dataset_fingerprint");
                const auto bs2 = json_u64_field(bjr.value, "stage2_config_hash");
                const auto bcore = json_u64_field(bjr.value, "core_splats");
                const auto btot = json_u64_field(bjr.value, "total_splats");
                const auto probed = io::probe_gshard_count(shard_path);
                if (bh.has_value() && *bh == loaded_plan->plan_hash &&
                    bcore.has_value() && btot.has_value() && *bcore <= *btot &&
                    probed && *probed == *btot) {
                    if (!stored_ds.has_value() && bds.has_value()) {
                        out.stored_dataset_fingerprint = *bds;
                    }
                    ++out.completed_blocks;
                    if (current_fps.has_value()) {
                        if (bds.has_value() && *bds != current_fps->dataset_fingerprint) {
                            out.compat = PartitionResumeCompat::DatasetMismatch;
                            out.status_detail = "该目录的分块缓存属于另一数据集，禁止续训，请新建目录或选择覆盖";
                            return out;
                        }
                        if (!bs2.has_value() || *bs2 != current_fps->stage2_config_hash) {
                            any_stage2_mismatch = true;
                        }
                    }
                }
            }
        }

        if (!current_fps.has_value()) {
            if (legacy_run_config_v1) {
                out.compat = PartitionResumeCompat::InvalidateAll;
                out.status_detail = "检测到旧版分块缓存格式（v1），续训将从 Stage 1 起重新计算并清空已有分块";
            } else if (legacy_run_config_v2) {
                if (out.stage1_done) {
                    out.compat = PartitionResumeCompat::PartialInvalidatePlan;
                    out.status_detail = "检测到旧版分块缓存格式（v2），将沿用 Stage 1，但会重新切块并重训各块";
                } else {
                    out.compat = PartitionResumeCompat::InvalidateAll;
                    out.status_detail = "检测到旧版分块缓存格式（v2），续训将从 Stage 1 起重新计算并清空已有分块";
                }
            } else {
                out.compat = PartitionResumeCompat::ExactResume;
            }
            return out;
        }

        if ((stored_ds.has_value() && *stored_ds != current_fps->dataset_fingerprint) ||
            (stored_plan_ds.has_value() && *stored_plan_ds != current_fps->dataset_fingerprint)) {
            out.compat = PartitionResumeCompat::DatasetMismatch;
            out.status_detail = "该目录的分块缓存属于另一数据集，禁止续训，请新建目录或选择覆盖";
            return out;
        }

        if (legacy_run_config_v1) {
            out.compat = PartitionResumeCompat::InvalidateAll;
            out.status_detail = "检测到旧版分块缓存格式（v1），续训将从 Stage 1 起重新计算并清空已有分块";
            return out;
        }

        if (out.stage1_done && (!stored_s1.has_value() || *stored_s1 != current_fps->stage1_config_hash)) {
            out.compat = PartitionResumeCompat::InvalidateAll;
            out.status_detail = "Stage 1 配置与缓存不一致，续训将从 Stage 1 起重新计算并清空已有分块";
            return out;
        }

        if (legacy_run_config_v2) {
            if (out.stage1_done) {
                out.compat = PartitionResumeCompat::PartialInvalidatePlan;
                out.status_detail = "检测到旧版分块缓存格式（v2），将沿用 Stage 1，但会重新切块并重训各块";
            } else {
                out.compat = PartitionResumeCompat::InvalidateAll;
                out.status_detail = "检测到旧版分块缓存格式（v2），续训将从 Stage 1 起重新计算并清空已有分块";
            }
            return out;
        }

        if (out.has_plan &&
            (!stored_plan_cfg.has_value() || *stored_plan_cfg != current_fps->plan_config_hash ||
             (stored_plan_s1.has_value() && *stored_plan_s1 != current_fps->stage1_config_hash) ||
             (stored_plan_hash.has_value() && loaded_plan.has_value() && *stored_plan_hash != loaded_plan->plan_hash))) {
            out.compat = PartitionResumeCompat::PartialInvalidatePlan;
            out.status_detail = "分块规划参数与缓存不一致，将沿用 Stage 1，但会重新切块并重训各块";
            return out;
        }

        if (any_stage2_mismatch) {
            out.compat = PartitionResumeCompat::PartialInvalidateStage2;
            out.status_detail = "Stage 2 训练参数与缓存不一致，将沿用 Stage 1 与切块规划，但已有分块需重新训练";
            return out;
        }

        out.compat = PartitionResumeCompat::ExactResume;
        return out;
    }

    struct PartitionRunner::Impl {
        core::param::TrainingParameters base_params;
        PartitionRunConfig config;
        PartitionOrchestrator::ProgressCallback progress_cb;

        std::filesystem::path out_dir;
        std::filesystem::path state_dir;
        std::filesystem::path stage1_dir;
        std::filesystem::path blocks_state_dir;
        std::filesystem::path shards_dir;
        std::filesystem::path coarse_gshard_path;
        std::filesystem::path global_app_path;
        std::filesystem::path stage1_done_path;
        std::filesystem::path plan_path;
        std::filesystem::path plan_meta_path;
        std::filesystem::path run_config_path;

        core::Scene master_scene;
        std::vector<std::shared_ptr<core::Camera>> all_train_cameras;
        PartitionFingerprints fp{};
        std::optional<nlohmann::json> existing_stage1_done;

        bool prepared = false;
        bool stage1_finished = false;
        bool stage1_cached = false;
        bool plan_ready = false;
        float scene_scale = 1.0f;

        std::shared_ptr<core::PointCloud> master_init_pc;
        glm::vec3 data_origin{0.0f};
        core::Tensor scene_center;
        bool images_have_alpha = false;
        GlobalRoiFilter global_roi{};
        bool apply_global_roi_crop = false;
        std::optional<io::InitShardIndex> init_shards;

        PartitionPlan plan;
        CameraAssignmentSummary cam_assign;
        std::vector<std::size_t> block_planned_iters;
        std::vector<bool> block_pre_resumed;
        io::TileShardManifest manifest;
        PartitionRunSummary summary;
        std::chrono::steady_clock::time_point stage2_t0{};

        mutable std::mutex state_mutex;
        PartitionRuntimeSnapshot snap{};
        bool clock_running = false;
        double accum_active_sec = 0.0;
        std::chrono::steady_clock::time_point clock_start{};
        std::size_t stage1_work_iters = 0;
        std::size_t total_work_iters = 0;
        std::size_t completed_work_iters = 0;

        [[nodiscard]] double active_elapsed_locked() const noexcept {
            double sec = accum_active_sec;
            if (clock_running) {
                sec += std::chrono::duration<double>(std::chrono::steady_clock::now() - clock_start).count();
            }
            return std::max(0.0, sec);
        }

        void start_clock_locked() noexcept {
            if (!clock_running) {
                clock_start = std::chrono::steady_clock::now();
                clock_running = true;
            }
        }

        void pause_clock_locked() noexcept {
            if (clock_running) {
                accum_active_sec +=
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - clock_start).count();
                clock_running = false;
            }
        }

        void recompute_progress_locked(const std::size_t active_step_done) noexcept {
            snap.elapsed_seconds = active_elapsed_locked();
            const std::size_t denom = std::max<std::size_t>(1u, total_work_iters);
            const std::size_t done = std::min(denom, completed_work_iters + active_step_done);
            const float train_frac = static_cast<float>(done) / static_cast<float>(denom);
            snap.overall_progress = std::clamp(0.02f + 0.91f * train_frac, 0.02f, 0.93f);
            if (done > 25u && snap.elapsed_seconds > 0.2 && done < denom) {
                const double rate = static_cast<double>(done) / snap.elapsed_seconds;
                if (rate > 1e-3 && std::isfinite(rate)) {
                    snap.eta_seconds = static_cast<double>(denom - done) / rate;
                } else {
                    snap.eta_seconds.reset();
                }
            } else {
                snap.eta_seconds.reset();
            }
        }
    };

    class PartitionRunner::ActiveTrainerScope {
    public:
        ActiveTrainerScope(PartitionRunner& runner, std::unique_ptr<Trainer> trainer)
            : runner_(runner) {
            if (trainer && runner_.pause_requested_.load(std::memory_order_acquire)) {
                trainer->request_pause();
            }
            std::unique_lock<std::shared_mutex> lk(runner_.active_trainer_mutex_);
            runner_.active_trainer_ = std::move(trainer);
        }

        ~ActiveTrainerScope() {
            shutdown_and_release();
        }

        ActiveTrainerScope(const ActiveTrainerScope&) = delete;
        ActiveTrainerScope& operator=(const ActiveTrainerScope&) = delete;

        // Detaches the trainer from concurrent readers while returning ownership to the
        // caller so post-train extraction/cleanup runs without racing GUI rendering.
        [[nodiscard]] std::unique_ptr<Trainer> detach_keep_alive() noexcept {
            std::unique_ptr<Trainer> local;
            {
                std::unique_lock<std::shared_mutex> lk(runner_.active_trainer_mutex_);
                local = std::move(runner_.active_trainer_);
            }
            return local;
        }

        void shutdown_and_release() noexcept {
            std::unique_ptr<Trainer> local = detach_keep_alive();
            if (local) {
                local->shutdown();
                local.reset();
            }
        }

    private:
        PartitionRunner& runner_;
    };

    PartitionRunner::PartitionRunner(
        core::param::TrainingParameters base_params,
        PartitionRunConfig config,
        PartitionOrchestrator::ProgressCallback progress_cb)
        : impl_(std::make_unique<Impl>()) {
        impl_->base_params = std::move(base_params);
        impl_->config = std::move(config);
        impl_->progress_cb = std::move(progress_cb);
    }

    PartitionRunner::~PartitionRunner() {
        std::unique_ptr<Trainer> local;
        {
            std::unique_lock<std::shared_mutex> lk(active_trainer_mutex_);
            local = std::move(active_trainer_);
        }
        if (local) {
            local->shutdown();
            local.reset();
        }
    }

    PartitionRuntimeSnapshot PartitionRunner::snapshot() const {
        std::lock_guard<std::mutex> lk(impl_->state_mutex);
        PartitionRuntimeSnapshot out = impl_->snap;
        out.elapsed_seconds = impl_->active_elapsed_locked();
        return out;
    }

    bool PartitionRunner::request_pause() noexcept {
        pause_requested_.store(true, std::memory_order_release);
        {
            std::shared_lock<std::shared_mutex> lk(active_trainer_mutex_);
            if (active_trainer_) {
                active_trainer_->request_pause();
            }
        }
        {
            std::lock_guard<std::mutex> lk(impl_->state_mutex);
            impl_->pause_clock_locked();
            impl_->snap.paused = true;
            ++impl_->snap.revision;
        }
        return true;
    }

    bool PartitionRunner::request_resume() noexcept {
        pause_requested_.store(false, std::memory_order_release);
        {
            std::shared_lock<std::shared_mutex> lk(active_trainer_mutex_);
            if (active_trainer_) {
                active_trainer_->request_resume();
            }
        }
        {
            std::lock_guard<std::mutex> lk(impl_->state_mutex);
            if (impl_->snap.active) {
                impl_->start_clock_locked();
            }
            impl_->snap.paused = false;
            ++impl_->snap.revision;
        }
        return true;
    }

    bool PartitionRunner::is_paused() const noexcept {
        return pause_requested_.load(std::memory_order_acquire);
    }

    void PartitionRunner::set_post_phase(
        const PartitionPhase phase,
        std::string label,
        const float overall_progress,
        std::filesystem::path rad_path) {
        std::lock_guard<std::mutex> lk(impl_->state_mutex);
        impl_->snap.phase = phase;
        impl_->snap.stage_label = std::move(label);
        impl_->snap.overall_progress = std::clamp(overall_progress, 0.0f, 1.0f);
        impl_->snap.current_block_index = -1;
        impl_->snap.eta_seconds.reset();
        if (!rad_path.empty()) {
            impl_->snap.rad_path = std::move(rad_path);
        }
        ++impl_->snap.revision;
    }

    void PartitionRunner::mark_terminal(const PartitionPhase phase, std::string label) {
        std::lock_guard<std::mutex> lk(impl_->state_mutex);
        impl_->pause_clock_locked();
        impl_->snap.active = false;
        impl_->snap.paused = false;
        impl_->snap.phase = phase;
        if (!label.empty()) {
            impl_->snap.stage_label = std::move(label);
        }
        if (phase == PartitionPhase::Completed) {
            impl_->snap.overall_progress = 1.0f;
            impl_->snap.eta_seconds = 0.0;
        } else {
            impl_->snap.eta_seconds.reset();
        }
        impl_->snap.current_block_index = -1;
        impl_->snap.elapsed_seconds = impl_->active_elapsed_locked();
        ++impl_->snap.revision;
    }

    std::size_t PartitionRunner::block_count() const noexcept {
        return impl_->plan.blocks.size();
    }

    std::expected<void, std::string> PartitionRunner::prepare(const std::stop_token stop) {
        auto fail = [&](std::string msg) -> std::expected<void, std::string> {
            mark_terminal(PartitionPhase::Failed, "准备阶段失败");
            return std::unexpected(std::move(msg));
        };
        auto cancel = [&](std::string msg) -> std::expected<void, std::string> {
            mark_terminal(PartitionPhase::Cancelled, "已取消");
            return std::unexpected(std::move(msg));
        };

        {
            std::lock_guard<std::mutex> lk(impl_->state_mutex);
            impl_->snap.active = true;
            impl_->snap.phase = PartitionPhase::Preparing;
            impl_->snap.stage_label = "准备数据集与分块状态";
            impl_->snap.overall_progress = 0.01f;
            impl_->snap.paused = pause_requested_.load(std::memory_order_acquire);
            if (!impl_->snap.paused) {
                impl_->start_clock_locked();
            }
            ++impl_->snap.revision;
        }

        const auto& base_params = impl_->base_params;
        const auto& config = impl_->config;
        if (base_params.dataset.data_path.empty() || base_params.dataset.output_path.empty()) {
            return fail("PartitionOrchestrator requires non-empty data_path and output_path");
        }
        if (std::ranges::find(base_params.export_formats, core::param::OutputFormat::SOG) !=
            base_params.export_formats.end()) {
            return fail("Partitioned training does not support SOG export yet; use --export ply");
        }

        impl_->out_dir = base_params.dataset.output_path;
        impl_->state_dir = impl_->out_dir / "partition_state";
        impl_->stage1_dir = impl_->state_dir / "stage1";
        impl_->blocks_state_dir = impl_->state_dir / "blocks";
        impl_->shards_dir = impl_->out_dir / "shards";

        impl_->coarse_gshard_path = impl_->stage1_dir / "coarse_model.gshard";
        impl_->global_app_path = impl_->stage1_dir / "global_appearance.gsb";
        impl_->stage1_done_path = impl_->stage1_dir / "stage1_done.json";
        impl_->plan_path = impl_->state_dir / "partition_plan.json";
        impl_->plan_meta_path = impl_->state_dir / "partition_plan_meta.json";
        impl_->run_config_path = impl_->state_dir / "run_config.json";

        // Load clean full-res master scene metadata up front so dataset fingerprinting
        // validates resume safety before creating, cleaning, or overwriting any state.
        if (const auto loaded = loadTrainingDataIntoScene(base_params, impl_->master_scene); !loaded) {
            return fail("Failed loading master scene metadata: " + loaded.error());
        }
        if (stop.stop_requested()) {
            return cancel("Cancelled during master scene loading");
        }
        impl_->all_train_cameras = filter_training_cameras(impl_->master_scene, base_params);
        if (impl_->all_train_cameras.empty()) {
            return fail("No active training cameras available for partitioning");
        }
        std::vector<std::string> train_cam_names;
        train_cam_names.reserve(impl_->all_train_cameras.size());
        for (const auto& cam : impl_->all_train_cameras) {
            train_cam_names.push_back(cam->image_name());
        }
        impl_->fp = compute_partition_fingerprints(base_params, config, train_cam_names);

        // Fail loudly before mutating output_path if existing partition state belongs to another dataset.
        impl_->existing_stage1_done = try_read_json(impl_->stage1_done_path);
        if (impl_->existing_stage1_done.has_value()) {
            if (const auto stored_ds = json_u64_field(*impl_->existing_stage1_done, "dataset_fingerprint");
                stored_ds.has_value() && *stored_ds != impl_->fp.dataset_fingerprint) {
                return fail(
                    "Output directory contains partition state from a different dataset; "
                    "choose a new output directory or clear partition_state");
            }
        }
        if (const auto existing_plan_meta = try_read_json(impl_->plan_meta_path); existing_plan_meta.has_value()) {
            if (const auto stored_ds = json_u64_field(*existing_plan_meta, "dataset_fingerprint");
                stored_ds.has_value() && *stored_ds != impl_->fp.dataset_fingerprint) {
                return fail(
                    "Output directory contains partition plan from a different dataset; "
                    "choose a new output directory or clear partition_state");
            }
        }
        {
            std::error_code ec;
            if (core::native_fs::is_directory(impl_->blocks_state_dir, ec)) {
                for (const auto& entry : std::filesystem::directory_iterator(impl_->blocks_state_dir, ec)) {
                    if (ec) {
                        break;
                    }
                    if (!entry.is_regular_file(ec)) {
                        continue;
                    }
                    const std::string fname = core::path_to_utf8(entry.path().filename());
                    if (!fname.starts_with("block_") || !fname.ends_with(".done.json")) {
                        continue;
                    }
                    if (const auto blk_done = try_read_json(entry.path()); blk_done.has_value()) {
                        if (const auto stored_ds = json_u64_field(*blk_done, "dataset_fingerprint");
                            stored_ds.has_value() && *stored_ds != impl_->fp.dataset_fingerprint) {
                            return fail(
                                "Output directory contains partition block state from a different dataset; "
                                "choose a new output directory or clear partition_state");
                        }
                    }
                }
            }
        }

        {
            std::error_code ec;
            (void)core::native_fs::create_directories(impl_->stage1_dir, ec);
            (void)core::native_fs::create_directories(impl_->blocks_state_dir, ec);
            (void)core::native_fs::create_directories(impl_->shards_dir, ec);
            if (ec) {
                return fail(std::format(
                    "Failed creating partition output directories under '{}': {}",
                    core::path_to_utf8(impl_->out_dir), ec.message()));
            }
        }

        cleanup_stale_pending_files(impl_->out_dir);
        cleanup_stale_pending_files(impl_->state_dir);
        cleanup_stale_pending_files(impl_->stage1_dir);
        cleanup_stale_pending_files(impl_->blocks_state_dir);
        cleanup_stale_pending_files(impl_->shards_dir);

        if (const auto wcfg = save_partition_run_config_atomic(
                impl_->run_config_path, config, base_params.optimization.holds_out_eval_images());
            !wcfg) {
            return fail("Failed writing partition run_config.json: " + wcfg.error());
        }

        impl_->prepared = true;
        return {};
    }

    std::expected<void, std::string> PartitionRunner::run_stage1(const std::stop_token stop) {
        if (!impl_->prepared) {
            return std::unexpected("PartitionRunner::run_stage1 called before prepare()");
        }
        auto fail = [&](std::string msg) -> std::expected<void, std::string> {
            mark_terminal(PartitionPhase::Failed, "Stage 1 失败");
            return std::unexpected(std::move(msg));
        };
        auto cancel = [&](std::string msg) -> std::expected<void, std::string> {
            mark_terminal(PartitionPhase::Cancelled, "已取消");
            return std::unexpected(std::move(msg));
        };

        const auto& base_params = impl_->base_params;
        const auto& config = impl_->config;
        const auto& fp = impl_->fp;

        const auto stage1_t0 = std::chrono::steady_clock::now();
        impl_->stage1_cached = false;
        if (impl_->existing_stage1_done.has_value()) {
            const auto stored_ds = json_u64_field(*impl_->existing_stage1_done, "dataset_fingerprint");
            const auto stored_s1 = json_u64_field(*impl_->existing_stage1_done, "stage1_config_hash");
            const auto probed = io::probe_gshard_count(impl_->coarse_gshard_path);
            std::error_code ec;
            const bool has_app = core::native_fs::is_regular_file(impl_->global_app_path, ec);
            if (stored_ds.has_value() && *stored_ds == fp.dataset_fingerprint &&
                stored_s1.has_value() && *stored_s1 == fp.stage1_config_hash &&
                probed && *probed > 0u && has_app) {
                impl_->stage1_cached = true;
                impl_->summary.resumed_stage1 = true;
                impl_->scene_scale = (impl_->existing_stage1_done->contains("scene_scale") &&
                                      impl_->existing_stage1_done->at("scene_scale").is_number())
                                         ? static_cast<float>(impl_->existing_stage1_done->at("scene_scale").get<double>())
                                         : 1.0f;
#ifndef GSPLAT_DELIVERY_MODE
                LOG_INFO("Partition Stage-1: resuming completed coarse scaffold ({} splats, scale={:.3f})",
                         *probed, impl_->scene_scale);
#endif
            }
        }

        if (impl_->stage1_cached) {
            std::lock_guard<std::mutex> lk(impl_->state_mutex);
            impl_->snap.stage1_resumed = true;
            impl_->stage1_work_iters = 0u;
            ++impl_->snap.revision;
        } else {
            if (stop.stop_requested()) {
                return cancel("Cancelled before Stage-1 coarse scaffold");
            }
            io::remove_file_if_exists(impl_->plan_path);
            io::remove_file_if_exists(impl_->plan_meta_path);
            invalidate_block_done_files(impl_->blocks_state_dir);

            {
                std::lock_guard<std::mutex> lk(impl_->state_mutex);
                impl_->stage1_work_iters = config.stage1_iterations;
                impl_->total_work_iters = std::max<std::size_t>(config.stage1_iterations * 3u, 1u);
                impl_->completed_work_iters = 0u;
                impl_->snap.phase = PartitionPhase::Stage1Coarse;
                ++impl_->snap.stage_epoch;
                impl_->snap.stage_label = "Stage 1 · 全局外观与粗糙脚手架";
                impl_->snap.current_block_index = -1;
                impl_->snap.current_step = 0;
                impl_->snap.total_steps = static_cast<int>(config.stage1_iterations);
                impl_->snap.current_loss = 0.0f;
                impl_->snap.active_splats = 0;
                ++impl_->snap.revision;
            }
            if (impl_->progress_cb) {
                impl_->progress_cb({.stage = "stage1_coarse", .current_step = 0, .total_steps = static_cast<int>(config.stage1_iterations)});
            }

            core::param::TrainingParameters s1_params = base_params;
            s1_params.dataset.output_path = impl_->stage1_dir;
            s1_params.dataset.max_width =
                (base_params.dataset.max_width > 0)
                    ? std::min(base_params.dataset.max_width, config.stage1_max_width)
                    : config.stage1_max_width;
            s1_params.dataset.resize_factor = 1;
            s1_params.optimization = base_params.optimization.scaled_to_iterations(config.stage1_iterations);
            s1_params.optimization.headless = true;
            s1_params.optimization.enable_eval = false;
            s1_params.optimization.eval_all = false;
            s1_params.optimization.eval_steps.clear();
            s1_params.optimization.save_steps.clear();
            s1_params.optimization.max_cap = static_cast<int>(config.stage1_max_cap);
            s1_params.optimization.resolve_mrnf_capacity_defaults();
            s1_params.export_formats.clear();
            s1_params.overrides = {};

            core::Scene s1_scene;
            if (const auto loaded = loadTrainingDataIntoScene(base_params, s1_scene); !loaded) {
                return fail("Stage-1 loadTrainingDataIntoScene failed: " + loaded.error());
            }
            if (stop.stop_requested()) {
                return cancel("Cancelled during Stage-1 data loading");
            }
            auto s1_train_cams = filter_training_cameras(s1_scene, base_params);
            if (s1_train_cams.empty()) {
                return fail("Stage-1 has zero training cameras");
            }
            s1_scene.setCameras(std::move(s1_train_cams));
            s1_params.dataset.val_list_path.clear();

            if (const auto init_res = initializeTrainingModel(s1_params, s1_scene); !init_res) {
                return fail("Stage-1 initializeTrainingModel failed: " + init_res.error());
            }
            auto* s1_model = s1_scene.getTrainingModel();
            impl_->scene_scale = s1_model->get_scene_scale();

            auto s1_trainer = std::make_unique<Trainer>(s1_scene);
            s1_trainer->set_write_training_config_on_start(false);
            s1_trainer->set_write_eval_summary_on_eval(false);
            s1_trainer->set_write_eval_report_on_finish(false);
            s1_trainer->set_appearance_settlement_min_visits(3);
            if (const auto tr_init = s1_trainer->initialize(s1_params); !tr_init) {
                s1_trainer->shutdown();
                return fail("Stage-1 trainer initialize failed: " + tr_init.error());
            }

            Trainer* const tr_raw = s1_trainer.get();
            tr_raw->set_progress_callback([this, tr_raw, s1_model](const int iter, const int total) {
                {
                    std::lock_guard<std::mutex> lk(impl_->state_mutex);
                    impl_->snap.current_step = iter;
                    impl_->snap.total_steps = total;
                    impl_->snap.current_loss = tr_raw->get_current_loss();
                    if (s1_model) {
                        impl_->snap.active_splats = static_cast<std::int64_t>(s1_model->active_trainable_count());
                    }
                    impl_->recompute_progress_locked(static_cast<std::size_t>(std::max(0, iter)));
                    ++impl_->snap.revision;
                }
                if (impl_->progress_cb) {
                    impl_->progress_cb({.stage = "stage1_coarse", .current_step = iter, .total_steps = total});
                }
            });

            ActiveTrainerScope scope(*this, std::move(s1_trainer));
            const auto tr_res = tr_raw->train(stop);
            // Detach from GUI readers before mutating/extracting/shutting down Stage-1 model.
            auto local_s1 = scope.detach_keep_alive();
            if (!tr_res) {
                if (local_s1) local_s1->shutdown();
                return fail("Stage-1 training failed: " + format_for_developer(tr_res.error()));
            }
            if (stop.stop_requested()) {
                if (local_s1) local_s1->shutdown();
                local_s1.reset();
                s1_scene.clear();
                core::Tensor::trim_memory_pool();
                return cancel("Cancelled during Stage-1 coarse scaffold");
            }

            if (const auto app_res = local_s1->export_global_appearance(impl_->global_app_path); !app_res) {
                local_s1->shutdown();
                return fail("Stage-1 export_global_appearance failed: " + app_res.error());
            }

            if (!s1_model || s1_model->size() == 0) {
                local_s1->shutdown();
                return fail("Stage-1 produced an empty coarse model");
            }
            if (s1_model->has_spherical_beta()) {
                s1_model->clear_spherical_beta();
            }
            impl_->scene_scale = s1_model->get_scene_scale();
            auto coarse_recs = io::extract_diffuse_splat_records(*s1_model);
            if (!coarse_recs || coarse_recs->empty()) {
                local_s1->shutdown();
                return fail("Failed extracting Stage-1 coarse splats");
            }
            if (const auto w = io::write_gshard_atomic(impl_->coarse_gshard_path, *coarse_recs); !w) {
                local_s1->shutdown();
                return fail("Failed writing Stage-1 coarse scaffold: " + w.error());
            }

            const std::size_t coarse_count = coarse_recs->size();
            local_s1->shutdown();
            local_s1.reset();
            s1_scene.clear();
            core::Tensor::trim_memory_pool();
            (void)cudaDeviceSynchronize();

            nlohmann::json done_j;
            done_j["version"] = 2;
            done_j["dataset_fingerprint"] = fp.dataset_fingerprint;
            done_j["stage1_config_hash"] = fp.stage1_config_hash;
            done_j["coarse_splats"] = static_cast<std::uint64_t>(coarse_count);
            done_j["scene_scale"] = static_cast<double>(impl_->scene_scale);
            if (const auto w = write_json_atomic(impl_->stage1_done_path, done_j); !w) {
                return fail(w.error());
            }
            {
                std::lock_guard<std::mutex> lk(impl_->state_mutex);
                impl_->completed_work_iters += impl_->stage1_work_iters;
                ++impl_->snap.revision;
            }
        }

        impl_->summary.stage1_seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - stage1_t0).count();
        impl_->stage1_finished = true;

        if (stop.stop_requested()) {
            return cancel("Cancelled after Stage-1");
        }
        return {};
    }

    std::expected<void, std::string> PartitionRunner::build_or_load_plan(const std::stop_token stop) {
        if (!impl_->stage1_finished) {
            return std::unexpected("PartitionRunner::build_or_load_plan called before run_stage1()");
        }
        auto fail = [&](std::string msg) -> std::expected<void, std::string> {
            mark_terminal(PartitionPhase::Failed, "分块规划失败");
            return std::unexpected(std::move(msg));
        };
        auto cancel = [&](std::string msg) -> std::expected<void, std::string> {
            mark_terminal(PartitionPhase::Cancelled, "已取消");
            return std::unexpected(std::move(msg));
        };

        {
            std::lock_guard<std::mutex> lk(impl_->state_mutex);
            impl_->snap.phase = PartitionPhase::Planning;
            impl_->snap.stage_label = "空间密度采样与分块规划";
            impl_->snap.current_block_index = -1;
            impl_->snap.current_step = 0;
            impl_->snap.total_steps = 1;
            ++impl_->snap.revision;
        }
        if (impl_->progress_cb) {
            impl_->progress_cb({.stage = "planning", .current_step = 0, .total_steps = 1});
        }

        const auto& base_params = impl_->base_params;
        const auto& config = impl_->config;
        const auto& fp = impl_->fp;

        impl_->master_init_pc = impl_->master_scene.getInitialPointCloud();
        impl_->data_origin = impl_->master_scene.getTrainingDataOrigin();
        impl_->scene_center = impl_->master_scene.getSceneCenter();
        impl_->images_have_alpha = impl_->master_scene.imagesHaveAlpha();
        impl_->global_roi = build_global_roi_filter(base_params);
        impl_->apply_global_roi_crop = base_params.optimization.crop_to_cropbox && impl_->global_roi.active;

        {
            const auto shards_candidate = base_params.dataset.data_path / "sparse" / "0" / "init_shards";
            if (const auto idx = io::read_init_shard_index(shards_candidate); idx.has_value()) {
                impl_->init_shards = *idx;
#ifndef GSPLAT_DELIVERY_MODE
                LOG_INFO("Partition: discovered GeosunPre init_shards ({} tiles, {} high-density points)",
                         impl_->init_shards->tiles.size(), impl_->init_shards->total_points);
#endif
            }
        }

        std::vector<glm::dvec3> cam_centers;
        cam_centers.reserve(impl_->all_train_cameras.size());
        for (const auto& cam : impl_->all_train_cameras) {
            const auto pos = cam->cam_position().to(core::DataType::Float32).cpu().contiguous();
            const float* p = pos.ptr<float>();
            cam_centers.emplace_back(p[0], p[1], p[2]);
        }

        std::vector<DensitySample> density_samples;
        std::vector<glm::dvec3> scene_sample_pts;
        glm::dvec3 world_min(std::numeric_limits<double>::infinity());
        glm::dvec3 world_max(-std::numeric_limits<double>::infinity());
        std::uint64_t total_coarse_valid = 0u;
        std::uint64_t in_roi_coarse_valid = 0u;

        {
            const auto probed = io::probe_gshard_count(impl_->coarse_gshard_path);
            const std::uint64_t total_c = probed.value_or(0u);
            const std::uint64_t stride = std::max<std::uint64_t>(1u, total_c / 65536u);
            density_samples.reserve(static_cast<std::size_t>(std::min<std::uint64_t>(total_c, 65536u)));
            scene_sample_pts.reserve(static_cast<std::size_t>(std::min<std::uint64_t>(total_c, 65536u)));
            std::uint64_t idx = 0;
            const auto st = io::stream_gshard_records(
                impl_->coarse_gshard_path,
                0u,
                [&](const std::span<const io::DiffuseSplatRecord> chunk) {
                    for (const auto& r : chunk) {
                        if (!std::isfinite(r.x) || !std::isfinite(r.y) || !std::isfinite(r.z)) {
                            continue;
                        }
                        if (impl_->global_roi.active) {
                            ++total_coarse_valid;
                            if (impl_->global_roi.contains(r.x, r.y, r.z)) {
                                ++in_roi_coarse_valid;
                            }
                        }
                        if ((idx++ % stride) == 0u) {
                            const glm::dvec3 p(r.x, r.y, r.z);
                            density_samples.push_back({p, 1.0});
                            scene_sample_pts.push_back(p);
                        }
                    }
                    return true;
                },
                stop);
            if (!st) {
                return stop.stop_requested() ? cancel(st.error()) : fail(st.error());
            }
        }

        if (impl_->init_shards.has_value()) {
            const auto& init_shards = *impl_->init_shards;
            world_min = glm::dvec3(init_shards.world_min[0], init_shards.world_min[1], init_shards.world_min[2]);
            world_max = glm::dvec3(init_shards.world_max[0], init_shards.world_max[1], init_shards.world_max[2]);
            reweight_density_samples_with_init_shards(init_shards, density_samples, scene_sample_pts);
        } else if (!impl_->global_roi.active) {
            const auto [rmin, rmax] = compute_robust_scene_bounds(scene_sample_pts, cam_centers);
            world_min = rmin;
            world_max = rmax;
        }

        if (base_params.cropbox.has_value()) {
            const auto& cb = *base_params.cropbox;
            const glm::dvec3 cb_min(cb[0], cb[1], cb[2]);
            const glm::dvec3 cb_max(cb[3], cb[4], cb[5]);
            if (cb_min.x < cb_max.x && cb_min.y < cb_max.y && cb_min.z < cb_max.z) {
                if (!base_params.cropbox_rotation.has_value()) {
                    world_min = cb_min;
                    world_max = cb_max;
                } else {
                    const glm::vec3 center = 0.5f * (glm::vec3(cb_min) + glm::vec3(cb_max));
                    const glm::vec3 half = 0.5f * (glm::vec3(cb_max) - glm::vec3(cb_min));
                    const auto& deg = *base_params.cropbox_rotation;
                    const glm::mat4 rot =
                        glm::translate(glm::mat4{1.0f}, center) *
                        glm::eulerAngleXYZ(glm::radians(deg[0]), glm::radians(deg[1]), glm::radians(deg[2]));
                    glm::dvec3 rmin(std::numeric_limits<double>::infinity());
                    glm::dvec3 rmax(-std::numeric_limits<double>::infinity());
                    for (int c = 0; c < 8; ++c) {
                        const glm::vec3 loc(
                            (c & 1) ? half.x : -half.x,
                            (c & 2) ? half.y : -half.y,
                            (c & 4) ? half.z : -half.z);
                        const glm::vec4 wp = rot * glm::vec4(loc, 1.0f);
                        rmin = glm::min(rmin, glm::dvec3(wp.x, wp.y, wp.z));
                        rmax = glm::max(rmax, glm::dvec3(wp.x, wp.y, wp.z));
                    }
                    world_min = rmin;
                    world_max = rmax;
                }
            }
        }
        for (int a = 0; a < 3; ++a) {
            if (!std::isfinite(world_min[a]) || !std::isfinite(world_max[a]) || world_max[a] <= world_min[a]) {
                world_min[a] = -10.0;
                world_max[a] = 10.0;
            }
        }
        if (!impl_->apply_global_roi_crop) {
            world_min -= glm::dvec3(2.0);
            world_max += glm::dvec3(2.0);
        }

        {
            auto in_plan_bounds = [&](const glm::dvec3& p) noexcept {
                if (p.x < world_min.x || p.x > world_max.x ||
                    p.y < world_min.y || p.y > world_max.y ||
                    p.z < world_min.z || p.z > world_max.z) {
                    return false;
                }
                if (impl_->global_roi.active &&
                    !impl_->global_roi.contains(static_cast<float>(p.x), static_cast<float>(p.y), static_cast<float>(p.z))) {
                    return false;
                }
                return true;
            };
            std::erase_if(density_samples, [&](const DensitySample& s) { return !in_plan_bounds(s.pos); });
            std::erase_if(scene_sample_pts, [&](const glm::dvec3& p) { return !in_plan_bounds(p); });
        }

        bool plan_reused = false;
        if (impl_->stage1_cached) {
            const auto plan_meta = try_read_json(impl_->plan_meta_path);
            const auto existing = load_partition_plan(impl_->plan_path);
            if (plan_meta.has_value() && existing.has_value()) {
                const auto stored_ds = json_u64_field(*plan_meta, "dataset_fingerprint");
                const auto stored_s1 = json_u64_field(*plan_meta, "stage1_config_hash");
                const auto stored_pc = json_u64_field(*plan_meta, "plan_config_hash");
                const auto stored_ph = json_u64_field(*plan_meta, "plan_hash");
                if (stored_ds.has_value() && *stored_ds == fp.dataset_fingerprint &&
                    stored_s1.has_value() && *stored_s1 == fp.stage1_config_hash &&
                    stored_pc.has_value() && *stored_pc == fp.plan_config_hash &&
                    stored_ph.has_value() && *stored_ph == existing->plan_hash) {
                    impl_->plan = *existing;
                    plan_reused = true;
#ifndef GSPLAT_DELIVERY_MODE
                    LOG_INFO("Partition: resumed saved partition_plan.json ({} blocks, hash={:#x})",
                             impl_->plan.blocks.size(), impl_->plan.plan_hash);
#endif
                }
            }
        }
        if (!plan_reused) {
            invalidate_block_done_files(impl_->blocks_state_dir);

            std::size_t total_est_splats = static_cast<std::size_t>(std::max(base_params.optimization.max_cap, 1'500'000));
            if (const auto bundle = io::read_scene_bundle_cached(base_params.dataset.data_path / "scene.dat");
                bundle.has_value() && *bundle != nullptr) {
                const double roi_frac =
                    impl_->global_roi.active
                        ? std::clamp(
                              static_cast<double>(in_roi_coarse_valid) /
                                  static_cast<double>(std::max<std::uint64_t>(1u, total_coarse_valid)),
                              0.05, 1.0)
                        : 1.0;
                total_est_splats = estimate_partition_scene_splats(
                    (*bundle)->geom_point_count,
                    (*bundle)->init_point_count,
                    impl_->all_train_cameras.size(),
                    roi_frac,
                    total_est_splats);
            }

            PartitionPlannerConfig planner_cfg;
            planner_cfg.macro_tile_align_m = config.macro_tile_align_m;
            planner_cfg.halo_m = config.halo_m;
            planner_cfg.adaptive_halo = config.adaptive_halo;
            planner_cfg.min_block_extent_m = config.min_block_extent_m;
            planner_cfg.target_block_splats = config.target_block_splats;
            planner_cfg.max_block_splats = config.max_block_splats;
            planner_cfg.force_block_count = config.force_block_count;
            auto planned = plan_scene_partition(
                density_samples, cam_centers, world_min, world_max, total_est_splats, planner_cfg);
            if (!planned) {
                return fail("Partition planning failed: " + planned.error());
            }
            impl_->plan = std::move(*planned);
            if (const auto saved = save_partition_plan_atomic(impl_->plan_path, impl_->plan); !saved) {
                return fail(saved.error());
            }
            nlohmann::json plan_meta_j;
            plan_meta_j["version"] = 1;
            plan_meta_j["dataset_fingerprint"] = fp.dataset_fingerprint;
            plan_meta_j["stage1_config_hash"] = fp.stage1_config_hash;
            plan_meta_j["plan_config_hash"] = fp.plan_config_hash;
            plan_meta_j["plan_hash"] = impl_->plan.plan_hash;
            if (const auto wm = write_json_atomic(impl_->plan_meta_path, plan_meta_j); !wm) {
                return fail(wm.error());
            }
#ifndef GSPLAT_DELIVERY_MODE
            LOG_INFO("Partition: planned {} blocks (est_total={}, max_block={}, halo={}m, z_split={})",
                     impl_->plan.blocks.size(), total_est_splats, config.max_block_splats,
                     impl_->plan.halo_m, impl_->plan.has_z_split ? "yes" : "no");
#endif
        }

        BlockCameraAssignerConfig cam_cfg;
        cam_cfg.max_range_m = config.camera_max_range_m;
        cam_cfg.tau_vis = config.camera_tau_vis;
        cam_cfg.cumulative_vis_stop = config.camera_cumulative_vis_stop;
        cam_cfg.assign_render_max_width = config.assign_render_max_width;
        cam_cfg.max_blocks_per_camera = config.max_blocks_per_camera;
        cam_cfg.min_cameras_per_block = config.min_cameras_per_block;
        if (impl_->plan.blocks.size() > 1u) {
            std::expected<CameraAssignmentSummary, std::string> assigned;
            {
                auto coarse_recs = io::read_gshard_all(impl_->coarse_gshard_path);
                if (!coarse_recs || coarse_recs->empty()) {
                    return fail(std::format(
                        "Failed reading Stage-1 coarse scaffold for rendered camera assignment: {}",
                        coarse_recs ? "empty coarse scaffold" : coarse_recs.error()));
                }
                auto coarse_splats = io::splat_data_from_diffuse_records(
                    *coarse_recs, impl_->scene_scale, core::Device::CUDA);
                coarse_recs->clear();
                coarse_recs->shrink_to_fit();
                if (!coarse_splats) {
                    core::Tensor::trim_memory_pool();
                    return fail("Failed uploading Stage-1 coarse scaffold for camera assignment: " +
                                coarse_splats.error());
                }
                assigned = assign_cameras_to_blocks_rendered(
                    impl_->plan, impl_->all_train_cameras, *coarse_splats, cam_cfg, stop);
            }
            core::Tensor::trim_memory_pool();
            // assign_cameras_to_blocks_rendered synchronizes its stream via RasterCacheGuard before returning.
            if (!assigned) {
                return stop.stop_requested()
                           ? cancel(assigned.error())
                           : fail("Rendered camera assignment failed: " + assigned.error());
            }
            impl_->cam_assign = std::move(*assigned);
        } else {
            impl_->cam_assign = assign_cameras_to_blocks(
                impl_->plan, impl_->all_train_cameras, scene_sample_pts, cam_cfg);
        }
        impl_->summary.blocks_total = impl_->plan.blocks.size();
        impl_->summary.avg_blocks_per_camera = impl_->cam_assign.avg_blocks_per_camera;
        impl_->summary.max_blocks_per_camera = impl_->cam_assign.max_blocks_per_camera_observed;

#ifndef GSPLAT_DELIVERY_MODE
        LOG_INFO("Partition cameras: avg_blocks/cam={:.2f} max_blocks/cam={} block_cams=[{}, {}]",
                 impl_->cam_assign.avg_blocks_per_camera, impl_->cam_assign.max_blocks_per_camera_observed,
                 impl_->cam_assign.min_cameras_in_any_block, impl_->cam_assign.max_cameras_in_any_block);
#endif

        impl_->manifest = io::TileShardManifest{};
        impl_->manifest.version = 1;
        impl_->manifest.macro_tile_size_m = impl_->plan.macro_tile_align_m > 0.0 ? impl_->plan.macro_tile_align_m : 50.0;
        impl_->manifest.halo_m = impl_->plan.halo_m;
        impl_->manifest.scene_scale = impl_->scene_scale;
        impl_->manifest.world_min = impl_->plan.world_min;
        impl_->manifest.world_max = impl_->plan.world_max;
        impl_->manifest.total_core_splats = 0;
        impl_->manifest.base_dir = impl_->out_dir;
        impl_->manifest.tiles.reserve(impl_->plan.blocks.size());

        impl_->block_planned_iters.assign(impl_->plan.blocks.size(), 0u);
        impl_->block_pre_resumed.assign(impl_->plan.blocks.size(), false);
        std::vector<PartitionBlockRuntimeInfo> rt_blocks;
        rt_blocks.reserve(impl_->plan.blocks.size());
        std::size_t stage2_work = 0u;
        int pre_resumed_cnt = 0;

        for (std::size_t bi = 0; bi < impl_->plan.blocks.size(); ++bi) {
            const auto& blk = impl_->plan.blocks[bi];
            const std::size_t cam_cnt = impl_->cam_assign.block_camera_indices[bi].size();
            const std::size_t blk_iters =
                (config.stage2_explicit_block_iters > 0u)
                    ? config.stage2_explicit_block_iters
                    : std::clamp<std::size_t>(
                          static_cast<std::size_t>(std::llround(
                              config.stage2_iters_per_camera * static_cast<double>(cam_cnt) / 1000.0)) *
                              1000u,
                          config.stage2_min_block_iters,
                          config.stage2_max_block_iters);
            impl_->block_planned_iters[bi] = blk_iters;

            PartitionBlockRuntimeInfo info;
            info.id = blk.id;
            info.gx = blk.gx;
            info.gy = blk.gy;
            info.gz = blk.gz;
            info.core_min = blk.core_min;
            info.core_max = blk.core_max;
            info.halo_min = blk.halo_min;
            info.halo_max = blk.halo_max;
            info.halo_m = blk.halo_m;
            info.estimated_splats = blk.estimated_splats;
            info.assigned_cameras = cam_cnt;
            info.planned_iters = static_cast<int>(blk_iters);

            const std::filesystem::path shard_path = impl_->shards_dir / ("block_" + blk.id + ".gshard");
            const std::filesystem::path block_done_path = impl_->blocks_state_dir / ("block_" + blk.id + ".done.json");
            if (const auto done_j = try_read_json(block_done_path)) {
                const auto stored_hash = json_u64_field(*done_j, "plan_hash");
                const auto stored_ds = json_u64_field(*done_j, "dataset_fingerprint");
                const auto stored_s2 = json_u64_field(*done_j, "stage2_config_hash");
                const auto stored_core = json_u64_field(*done_j, "core_splats");
                const auto stored_total = json_u64_field(*done_j, "total_splats");
                const auto probed = io::probe_gshard_count(shard_path);
                if (stored_hash.has_value() && *stored_hash == impl_->plan.plan_hash &&
                    stored_ds.has_value() && *stored_ds == fp.dataset_fingerprint &&
                    stored_s2.has_value() && *stored_s2 == fp.stage2_config_hash &&
                    stored_core.has_value() && stored_total.has_value() &&
                    *stored_core <= *stored_total &&
                    probed && *probed == *stored_total) {
                    impl_->block_pre_resumed[bi] = true;
                    info.status = PartitionBlockStatus::Resumed;
                    info.core_splats_written = static_cast<std::size_t>(*stored_core);
                    info.current_iter = info.planned_iters;
                    ++pre_resumed_cnt;
                }
            }
            if (!impl_->block_pre_resumed[bi]) {
                stage2_work += blk_iters;
            }
            rt_blocks.push_back(std::move(info));
        }

        {
            std::lock_guard<std::mutex> lk(impl_->state_mutex);
            impl_->total_work_iters = std::max<std::size_t>(1u, impl_->stage1_work_iters + stage2_work);
            impl_->snap.blocks = std::move(rt_blocks);
            impl_->snap.blocks_total = static_cast<int>(impl_->plan.blocks.size());
            impl_->snap.blocks_done = pre_resumed_cnt;
            impl_->snap.blocks_resumed = pre_resumed_cnt;
            impl_->snap.blocks_skipped = 0;
            impl_->snap.has_z_split = impl_->plan.has_z_split;
            impl_->snap.world_min = impl_->plan.world_min;
            impl_->snap.world_max = impl_->plan.world_max;
            impl_->recompute_progress_locked(0u);
            ++impl_->snap.revision;
        }

        impl_->stage2_t0 = std::chrono::steady_clock::now();
        impl_->plan_ready = true;
        return {};
    }

    std::expected<void, std::string> PartitionRunner::run_block(
        const std::size_t bi,
        const std::stop_token stop) {
        if (!impl_->plan_ready) {
            return std::unexpected("PartitionRunner::run_block called before build_or_load_plan()");
        }
        if (bi >= impl_->plan.blocks.size()) {
            return std::unexpected("PartitionRunner::run_block index out of range");
        }
        auto fail = [&](std::string msg) -> std::expected<void, std::string> {
            {
                std::lock_guard<std::mutex> lk(impl_->state_mutex);
                if (bi < impl_->snap.blocks.size()) {
                    impl_->snap.blocks[bi].status = PartitionBlockStatus::Failed;
                }
            }
            mark_terminal(PartitionPhase::Failed, std::format("Block {} 失败", impl_->plan.blocks[bi].id));
            return std::unexpected(std::move(msg));
        };
        auto cancel = [&](std::string msg) -> std::expected<void, std::string> {
            mark_terminal(PartitionPhase::Cancelled, "已取消");
            return std::unexpected(std::move(msg));
        };

        if (stop.stop_requested()) {
            return cancel(std::format("Cancelled before Stage-2 block {}/{}", bi + 1, impl_->plan.blocks.size()));
        }

        const auto& base_params = impl_->base_params;
        const auto& config = impl_->config;
        const auto& fp = impl_->fp;
        const auto& plan = impl_->plan;
        const auto& blk = plan.blocks[bi];
        const std::filesystem::path shard_path = impl_->shards_dir / ("block_" + blk.id + ".gshard");
        const std::filesystem::path block_done_path = impl_->blocks_state_dir / ("block_" + blk.id + ".done.json");

        // Resume check: skip completed block iff done.json matches plan_hash, dataset_fingerprint,
        // and stage2_config_hash, and the shard header matches stored_total.
        if (const auto done_j = try_read_json(block_done_path)) {
            const auto stored_hash = json_u64_field(*done_j, "plan_hash");
            const auto stored_ds = json_u64_field(*done_j, "dataset_fingerprint");
            const auto stored_s2 = json_u64_field(*done_j, "stage2_config_hash");
            const auto stored_core = json_u64_field(*done_j, "core_splats");
            const auto stored_total = json_u64_field(*done_j, "total_splats");
            const auto probed = io::probe_gshard_count(shard_path);
            if (stored_hash.has_value() && *stored_hash == plan.plan_hash &&
                stored_ds.has_value() && *stored_ds == fp.dataset_fingerprint &&
                stored_s2.has_value() && *stored_s2 == fp.stage2_config_hash &&
                stored_core.has_value() && stored_total.has_value() &&
                *stored_core <= *stored_total &&
                probed && *probed == *stored_total) {
                ++impl_->summary.blocks_resumed;
                ++impl_->summary.blocks_completed;
                io::TileShardEntry entry;
                entry.id = blk.id;
                entry.gx = blk.gx;
                entry.gy = blk.gy;
                entry.core_min = blk.core_min;
                entry.core_max = blk.core_max;
                entry.halo_m = blk.halo_m;
                entry.total_splats = static_cast<std::size_t>(*stored_total);
                entry.core_splats = static_cast<std::size_t>(*stored_core);
                entry.file_path = shard_path;
                impl_->manifest.total_core_splats += entry.core_splats;
                impl_->manifest.tiles.push_back(std::move(entry));
                {
                    std::lock_guard<std::mutex> lk(impl_->state_mutex);
                    if (bi < impl_->snap.blocks.size()) {
                        impl_->snap.blocks[bi].status = PartitionBlockStatus::Resumed;
                        impl_->snap.blocks[bi].core_splats_written = static_cast<std::size_t>(*stored_core);
                    }
                    ++impl_->snap.revision;
                }
#ifndef GSPLAT_DELIVERY_MODE
                LOG_INFO("Partition Stage-2 [{}/{}] {}: resumed completed shard (core={}, total={})",
                         bi + 1, plan.blocks.size(), blk.id, static_cast<std::size_t>(*stored_core),
                         static_cast<std::size_t>(*stored_total));
#endif
                return {};
            }
        }

        const auto blk_t0 = std::chrono::steady_clock::now();
        const auto& cam_indices = impl_->cam_assign.block_camera_indices[bi];
        std::vector<std::shared_ptr<core::Camera>> blk_cameras;
        blk_cameras.reserve(cam_indices.size());
        for (const std::size_t ci : cam_indices) {
            blk_cameras.push_back(impl_->all_train_cameras[ci]);
        }

        const std::size_t blk_iters = impl_->block_planned_iters[bi];
        const std::size_t max_cap_hi = std::max<std::size_t>(100'000u, config.max_block_splats);
        const std::size_t max_cap_lo = std::min<std::size_t>(500'000u, max_cap_hi);
        const double halo_cap_mult = compute_block_halo_cap_multiplier(blk);
        const double scaled_est = static_cast<double>(blk.estimated_splats) * halo_cap_mult;
        const std::size_t halo_adjusted_est =
            (std::isfinite(scaled_est) && scaled_est < static_cast<double>(max_cap_hi))
                ? static_cast<std::size_t>(std::llround(scaled_est))
                : max_cap_hi;
        const std::size_t blk_max_cap = std::clamp<std::size_t>(
            std::max(halo_adjusted_est, config.target_block_splats / 2u),
            max_cap_lo,
            max_cap_hi);

        core::param::TrainingParameters blk_params = base_params;
        blk_params.dataset.output_path = impl_->state_dir / ("run_" + blk.id);
        blk_params.dataset.val_list_path.clear();
        blk_params.optimization = base_params.optimization.scaled_to_iterations(blk_iters);
        blk_params.optimization.headless = true;
        blk_params.optimization.enable_eval = false;
        blk_params.optimization.eval_all = false;
        blk_params.optimization.eval_steps.clear();
        blk_params.optimization.save_steps.clear();
        blk_params.optimization.max_cap = static_cast<int>(blk_max_cap);
        blk_params.optimization.crop_to_cropbox = false;
        blk_params.optimization.resolve_mrnf_capacity_defaults();
        blk_params.cropbox = std::array<float, 6>{
            static_cast<float>(blk.halo_min.x), static_cast<float>(blk.halo_min.y), static_cast<float>(blk.halo_min.z),
            static_cast<float>(blk.halo_max.x), static_cast<float>(blk.halo_max.y), static_cast<float>(blk.halo_max.z),
        };
        blk_params.cropbox_rotation = std::nullopt;
        blk_params.export_formats.clear();
        blk_params.overrides = {};

        const std::size_t max_seed_pts = std::min<std::size_t>(blk_max_cap / 2u, 4'000'000u);
        auto blk_pc = build_block_init_point_cloud(
            impl_->init_shards, impl_->master_init_pc, impl_->coarse_gshard_path,
            blk.halo_min, blk.halo_max, max_seed_pts, stop);
        if (!blk_pc) {
            return stop.stop_requested()
                       ? cancel(std::format("Cancelled during block {} init point cloud", blk.id))
                       : fail(std::format("Block {} init point cloud failed: {}", blk.id, blk_pc.error()));
        }
        if (!*blk_pc) {
            if (const auto w = io::write_gshard_atomic(shard_path, {}); !w) {
                return fail(std::format("Block {} empty shard write failed: {}", blk.id, w.error()));
            }
            nlohmann::json done_j;
            done_j["plan_hash"] = plan.plan_hash;
            done_j["dataset_fingerprint"] = fp.dataset_fingerprint;
            done_j["stage2_config_hash"] = fp.stage2_config_hash;
            done_j["block_id"] = blk.id;
            done_j["core_splats"] = std::uint64_t{0};
            done_j["total_splats"] = std::uint64_t{0};
            done_j["iterations"] = std::uint64_t{0};
            done_j["proxy_splats"] = std::uint64_t{0};
            done_j["skipped_empty"] = true;
            done_j["seconds"] = 0.0;
            if (const auto w = write_json_atomic(block_done_path, done_j); !w) {
                return fail(w.error());
            }
            ++impl_->summary.blocks_completed;
            io::TileShardEntry entry;
            entry.id = blk.id;
            entry.gx = blk.gx;
            entry.gy = blk.gy;
            entry.core_min = blk.core_min;
            entry.core_max = blk.core_max;
            entry.halo_m = blk.halo_m;
            entry.total_splats = 0u;
            entry.core_splats = 0u;
            entry.file_path = shard_path;
            impl_->manifest.tiles.push_back(std::move(entry));
            {
                std::lock_guard<std::mutex> lk(impl_->state_mutex);
                if (bi < impl_->snap.blocks.size()) {
                    impl_->snap.blocks[bi].status = PartitionBlockStatus::SkippedEmpty;
                    impl_->snap.blocks[bi].core_splats_written = 0u;
                }
                ++impl_->snap.blocks_done;
                ++impl_->snap.blocks_skipped;
                impl_->completed_work_iters += blk_iters;
                impl_->recompute_progress_locked(0u);
                ++impl_->snap.revision;
            }
#ifndef GSPLAT_DELIVERY_MODE
            LOG_INFO("Partition Stage-2 [{}/{}] {}: skipped empty block (0 init points in Halo)",
                     bi + 1, plan.blocks.size(), blk.id);
#endif
            return {};
        }

        core::Scene blk_scene;
        blk_scene.setCameras(std::move(blk_cameras));
        blk_scene.setInitialPointCloud(std::move(*blk_pc));
        blk_scene.setTrainingDataOrigin(impl_->data_origin);
        blk_scene.setSceneCenter(impl_->scene_center.is_valid() ? impl_->scene_center.clone() : core::Tensor{});
        blk_scene.setImagesHaveAlpha(impl_->images_have_alpha);

        if (const auto init_res = initializeTrainingModel(blk_params, blk_scene); !init_res) {
            return fail(std::format("Block {} model init failed: {}", blk.id, init_res.error()));
        }
        auto* blk_model = blk_scene.getTrainingModel();
        blk_model->set_scene_scale(impl_->scene_scale);

        std::size_t proxy_count = 0;
        if (config.enable_frozen_proxy && config.max_proxy_splats > 0u && plan.blocks.size() > 1u) {
            CoarseProxyConfig pcfg;
            pcfg.max_proxy_splats = config.max_proxy_splats;
            const double max_xy = std::max(blk.core_max.x - blk.core_min.x, blk.core_max.y - blk.core_min.y);
            pcfg.near_band_m = std::clamp(0.6 * max_xy, 25.0, 60.0);
            pcfg.mid_band_m = std::clamp(2.0 * max_xy, 80.0, 180.0);
            auto proxy_res = sample_coarse_exterior_proxy(
                impl_->coarse_gshard_path, blk.halo_min, blk.halo_max, impl_->scene_scale, pcfg, core::Device::CUDA, stop);
            if (!proxy_res) {
                return stop.stop_requested()
                           ? cancel(std::format("Cancelled during block {} coarse proxy sampling", blk.id))
                           : fail(std::format("Block {} coarse proxy failed: {}", blk.id, proxy_res.error()));
            }
            if (proxy_res->has_value()) {
                proxy_count = static_cast<std::size_t>((*proxy_res)->size());
                blk_model->append_frozen_tail(**proxy_res);
            }
        }

#ifndef GSPLAT_DELIVERY_MODE
        LOG_INFO("Partition Stage-2 [{}/{}] {}: cams={} iters={} max_cap={} init={} proxy={}",
                 bi + 1, plan.blocks.size(), blk.id, blk_scene.getAllCameras().size(),
                 blk_iters, blk_max_cap, blk_model->active_trainable_count(), proxy_count);
#endif

        auto blk_trainer = std::make_unique<Trainer>(blk_scene);
        blk_trainer->set_write_training_config_on_start(false);
        blk_trainer->set_write_eval_summary_on_eval(false);
        blk_trainer->set_write_eval_report_on_finish(false);
        blk_trainer->set_global_appearance_frozen_path(impl_->global_app_path);

        if (config.seam_guard_band_m > 0.0f && config.seam_guard_max_sigma_m > 0.0f && plan.blocks.size() > 1u) {
            const float eff_band_m = std::min(config.seam_guard_band_m, 0.5f * static_cast<float>(blk.halo_m));
            const std::uint8_t nmask = static_cast<std::uint8_t>(
                (blk.has_neighbor_x_neg ? 1u : 0u) |
                (blk.has_neighbor_x_pos ? 2u : 0u) |
                (blk.has_neighbor_y_neg ? 4u : 0u) |
                (blk.has_neighbor_y_pos ? 8u : 0u) |
                (blk.has_neighbor_z_neg ? 16u : 0u) |
                (blk.has_neighbor_z_pos ? 32u : 0u));
            if (eff_band_m > 0.0f && nmask != 0u) {
                kernels::SeamScaleGuardConfig sgc;
                sgc.enabled = true;
                sgc.core_min[0] = static_cast<float>(blk.core_min.x);
                sgc.core_min[1] = static_cast<float>(blk.core_min.y);
                sgc.core_min[2] = static_cast<float>(blk.core_min.z);
                sgc.core_max[0] = static_cast<float>(blk.core_max.x);
                sgc.core_max[1] = static_cast<float>(blk.core_max.y);
                sgc.core_max[2] = static_cast<float>(blk.core_max.z);
                sgc.band_width_m = eff_band_m;
                sgc.max_log_scale = std::log(config.seam_guard_max_sigma_m);
                sgc.guard_z_faces = plan.has_z_split;
                sgc.neighbor_face_mask = nmask;
                blk_trainer->set_seam_scale_guard(sgc);
            }
        }

        if (const auto tr_init = blk_trainer->initialize(blk_params); !tr_init) {
            blk_trainer->shutdown();
            return fail(std::format("Block {} trainer init failed: {}", blk.id, tr_init.error()));
        }

        const int b_idx = static_cast<int>(bi);
        const int b_tot = static_cast<int>(plan.blocks.size());
        const std::string b_id = blk.id;
        {
            std::lock_guard<std::mutex> lk(impl_->state_mutex);
            impl_->snap.phase = PartitionPhase::Stage2Block;
            ++impl_->snap.stage_epoch;
            impl_->snap.stage_label = std::format("Stage 2 · {} ({}/{})", b_id, b_idx + 1, b_tot);
            impl_->snap.current_block_index = b_idx;
            impl_->snap.current_step = 0;
            impl_->snap.total_steps = static_cast<int>(blk_iters);
            impl_->snap.current_loss = 0.0f;
            impl_->snap.active_splats = static_cast<std::int64_t>(blk_model->active_trainable_count());
            if (bi < impl_->snap.blocks.size()) {
                impl_->snap.blocks[bi].status = PartitionBlockStatus::Running;
                impl_->snap.blocks[bi].current_iter = 0;
            }
            impl_->recompute_progress_locked(0u);
            ++impl_->snap.revision;
        }

        Trainer* const tr_raw = blk_trainer.get();
        tr_raw->set_progress_callback([this, tr_raw, blk_model, bi, b_idx, b_tot, b_id](const int iter, const int total) {
            {
                std::lock_guard<std::mutex> lk(impl_->state_mutex);
                impl_->snap.current_step = iter;
                impl_->snap.total_steps = total;
                impl_->snap.current_loss = tr_raw->get_current_loss();
                if (blk_model) {
                    impl_->snap.active_splats = static_cast<std::int64_t>(blk_model->active_trainable_count());
                }
                if (bi < impl_->snap.blocks.size()) {
                    impl_->snap.blocks[bi].current_iter = iter;
                }
                impl_->recompute_progress_locked(static_cast<std::size_t>(std::max(0, iter)));
                ++impl_->snap.revision;
            }
            if (impl_->progress_cb) {
                impl_->progress_cb({
                    .stage = "stage2_block",
                    .current_step = iter,
                    .total_steps = total,
                    .block_index = b_idx,
                    .total_blocks = b_tot,
                    .block_id = b_id,
                });
            }
        });

        ActiveTrainerScope scope(*this, std::move(blk_trainer));
        const auto tr_res = tr_raw->train(stop);
        // Detach before save_block_shard_atomic (which strips frozen tail / SB lobes).
        auto local_blk = scope.detach_keep_alive();
        if (!tr_res) {
            if (local_blk) local_blk->shutdown();
            return fail(std::format(
                "Block {} training failed: {}", blk.id, format_for_developer(tr_res.error())));
        }
        if (stop.stop_requested()) {
            if (local_blk) local_blk->shutdown();
            local_blk.reset();
            blk_scene.clear();
            core::Tensor::trim_memory_pool();
            return cancel(std::format("Cancelled during Stage-2 block {}", blk.id));
        }

        const auto saved_counts = save_block_shard_atomic(
            *blk_model, blk, impl_->global_roi, impl_->apply_global_roi_crop, shard_path);
        if (local_blk) local_blk->shutdown();
        local_blk.reset();
        blk_scene.clear();
        core::Tensor::trim_memory_pool();
        (void)cudaDeviceSynchronize();

        if (!saved_counts) {
            return fail(std::format("Block {} shard save failed: {}", blk.id, saved_counts.error()));
        }

        const double blk_sec =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - blk_t0).count();
        nlohmann::json done_j;
        done_j["plan_hash"] = plan.plan_hash;
        done_j["dataset_fingerprint"] = fp.dataset_fingerprint;
        done_j["stage2_config_hash"] = fp.stage2_config_hash;
        done_j["block_id"] = blk.id;
        done_j["core_splats"] = static_cast<std::uint64_t>(saved_counts->first);
        done_j["total_splats"] = static_cast<std::uint64_t>(saved_counts->second);
        done_j["iterations"] = static_cast<std::uint64_t>(blk_iters);
        done_j["proxy_splats"] = static_cast<std::uint64_t>(proxy_count);
        done_j["seconds"] = blk_sec;
        if (const auto w = write_json_atomic(block_done_path, done_j); !w) {
            return fail(w.error());
        }

        ++impl_->summary.blocks_completed;
        io::TileShardEntry entry;
        entry.id = blk.id;
        entry.gx = blk.gx;
        entry.gy = blk.gy;
        entry.core_min = blk.core_min;
        entry.core_max = blk.core_max;
        entry.halo_m = blk.halo_m;
        entry.total_splats = saved_counts->second;
        entry.core_splats = saved_counts->first;
        entry.file_path = shard_path;
        impl_->manifest.total_core_splats += saved_counts->first;
        impl_->manifest.tiles.push_back(std::move(entry));

        {
            std::lock_guard<std::mutex> lk(impl_->state_mutex);
            if (bi < impl_->snap.blocks.size()) {
                impl_->snap.blocks[bi].status = PartitionBlockStatus::Completed;
                impl_->snap.blocks[bi].current_iter = static_cast<int>(blk_iters);
                impl_->snap.blocks[bi].core_splats_written = saved_counts->first;
                impl_->snap.blocks[bi].elapsed_seconds = blk_sec;
            }
            ++impl_->snap.blocks_done;
            impl_->completed_work_iters += blk_iters;
            impl_->recompute_progress_locked(0u);
            ++impl_->snap.revision;
        }
        return {};
    }

    std::expected<PartitionRunSummary, std::string> PartitionRunner::finalize_stitch(const std::stop_token stop) {
        if (!impl_->plan_ready) {
            return std::unexpected("PartitionRunner::finalize_stitch called before build_or_load_plan()");
        }
        auto fail = [&](std::string msg) -> std::expected<PartitionRunSummary, std::string> {
            mark_terminal(PartitionPhase::Failed, "合并导出失败");
            return std::unexpected(std::move(msg));
        };
        auto cancel = [&](std::string msg) -> std::expected<PartitionRunSummary, std::string> {
            mark_terminal(PartitionPhase::Cancelled, "已取消");
            return std::unexpected(std::move(msg));
        };

        impl_->master_scene.clear();
        impl_->summary.stage2_seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - impl_->stage2_t0).count();
        impl_->summary.total_core_splats = impl_->manifest.total_core_splats;

        {
            std::lock_guard<std::mutex> lk(impl_->state_mutex);
            impl_->snap.phase = PartitionPhase::Stitching;
            impl_->snap.stage_label = "写出分块清单与拼接导出";
            impl_->snap.current_block_index = -1;
            impl_->snap.current_step = 0;
            impl_->snap.total_steps = 1;
            impl_->snap.overall_progress = 0.94f;
            impl_->snap.eta_seconds.reset();
            ++impl_->snap.revision;
        }
        if (impl_->progress_cb) {
            impl_->progress_cb({.stage = "stitching", .current_step = 0, .total_steps = 1});
        }

        const std::filesystem::path manifest_path = impl_->out_dir / "tiles_manifest.json";
        if (const auto wm = io::write_tile_shard_manifest_v1_atomic(manifest_path, impl_->manifest); !wm) {
            return fail("Failed writing tiles_manifest.json: " + wm.error());
        }
        impl_->summary.manifest_path = manifest_path;
        {
            std::lock_guard<std::mutex> lk(impl_->state_mutex);
            impl_->snap.manifest_path = manifest_path;
            ++impl_->snap.revision;
        }

        const auto& base_params = impl_->base_params;
        const auto& config = impl_->config;
        const bool want_ply =
            config.stitch_ply &&
            (base_params.export_formats.empty() ||
             std::find(base_params.export_formats.begin(), base_params.export_formats.end(),
                       core::param::OutputFormat::PLY) != base_params.export_formats.end());
        if (want_ply) {
            const std::string stem =
                base_params.dataset.output_name.empty() ? "model" : base_params.dataset.output_stem();
            const std::filesystem::path ply_path = impl_->out_dir / (stem + ".ply");

            std::vector<io::DiffuseSplatRecord> bg_recs;
            if ((base_params.optimization.export_background || base_params.export_background_variants) &&
                impl_->manifest.total_core_splats > 0u &&
                base_params.optimization.bg_mode == core::param::BackgroundMode::Skybox) {
                if (const auto sky_res = GlobalAppearanceBundle::load_background_sh_only(impl_->global_app_path);
                    sky_res.has_value() && *sky_res && !(*sky_res)->is_closed_black()) {
                    const auto& sky = **sky_res;
                    core::SkyboxSHSnapshot snap;
                    snap.degree = sky.degree();
                    snap.up_axis = sky.up_axis();
                    snap.revision = 1;
                    const auto coeffs = sky.coefficient_values();
                    std::copy_n(coeffs.begin(), std::min(coeffs.size(), snap.coeffs.size()), snap.coeffs.begin());
                    if (sky.cubemap_res() > 0) {
                        snap.cubemap_res = sky.cubemap_res();
                        snap.cubemap_residual = sky.cubemap_residual_values();
                    }
                    if (core::skybox_snapshot_is_non_black(snap)) {
                        const glm::dvec3 c = 0.5 * (impl_->plan.world_min + impl_->plan.world_max);
                        const double diag = glm::length(impl_->plan.world_max - impl_->plan.world_min);
                        core::SkyboxShellOptions shell_opts;
                        shell_opts.auto_center = false;
                        shell_opts.center = {static_cast<float>(c.x), static_cast<float>(c.y), static_cast<float>(c.z)};
                        shell_opts.radius = static_cast<float>(std::clamp(diag * 1.5, 100.0, 15000.0));
                        shell_opts.max_sh_degree = 0;
                        shell_opts.device = core::Device::CPU;
                        if (auto shell = core::build_skybox_shell_splat_data(snap, nullptr, shell_opts)) {
                            if (auto extracted = io::extract_diffuse_splat_records(*shell);
                                extracted.has_value() && !extracted->empty()) {
                                bg_recs = std::move(*extracted);
                            }
                        }
                    }
                }
            }

            if (base_params.export_background_variants) {
                const auto fg_stitched = io::stitch_manifest_cores_to_ply_atomic(impl_->manifest, ply_path, {}, stop);
                if (!fg_stitched) {
                    return stop.stop_requested() ? cancel(fg_stitched.error())
                                                 : fail("Failed stitching core shards to PLY: " + fg_stitched.error());
                }
                impl_->summary.stitched_ply_path = ply_path;
                impl_->summary.export_summary.files.push_back({
                    .format = core::param::OutputFormat::PLY,
                    .with_background = false,
                    .path = ply_path,
                    .gaussian_count = *fg_stitched,
                    .foreground_count = *fg_stitched,
                    .background_count = 0,
                });
                if (!bg_recs.empty()) {
                    const std::filesystem::path bg_ply = impl_->out_dir / (stem + "_with_background.ply");
                    const auto bg_st = io::stitch_manifest_cores_to_ply_atomic(
                        impl_->manifest, bg_ply, bg_recs, stop);
                    if (!bg_st) {
                        return stop.stop_requested() ? cancel(bg_st.error())
                                                     : fail("Failed stitching background PLY: " + bg_st.error());
                    }
                    impl_->summary.export_summary.has_background = true;
                    impl_->summary.export_summary.files.push_back({
                        .format = core::param::OutputFormat::PLY,
                        .with_background = true,
                        .path = bg_ply,
                        .gaussian_count = *bg_st,
                        .foreground_count = impl_->manifest.total_core_splats,
                        .background_count = bg_recs.size(),
                    });
                }
            } else {
                const bool include_bg = base_params.optimization.export_background && !bg_recs.empty();
                const std::span<const io::DiffuseSplatRecord> tail =
                    include_bg ? std::span<const io::DiffuseSplatRecord>(bg_recs)
                               : std::span<const io::DiffuseSplatRecord>{};
                const auto stitched = io::stitch_manifest_cores_to_ply_atomic(impl_->manifest, ply_path, tail, stop);
                if (!stitched) {
                    return stop.stop_requested() ? cancel(stitched.error())
                                                 : fail("Failed stitching core shards to PLY: " + stitched.error());
                }
                impl_->summary.stitched_ply_path = ply_path;
                impl_->summary.export_summary.has_background = include_bg;
                impl_->summary.export_summary.files.push_back({
                    .format = core::param::OutputFormat::PLY,
                    .with_background = include_bg,
                    .path = ply_path,
                    .gaussian_count = *stitched,
                    .foreground_count = impl_->manifest.total_core_splats,
                    .background_count = include_bg ? bg_recs.size() : 0u,
                });
            }
        }
        impl_->summary.export_summary.completed_iterations = static_cast<int>(base_params.optimization.iterations);

        {
            std::lock_guard<std::mutex> lk(impl_->state_mutex);
            impl_->snap.current_step = 1;
            impl_->snap.total_steps = 1;
            impl_->snap.overall_progress = 0.96f;
            ++impl_->snap.revision;
        }
        if (impl_->progress_cb) {
            impl_->progress_cb({.stage = "stitching", .current_step = 1, .total_steps = 1});
        }
        return impl_->summary;
    }

    std::expected<PartitionRunSummary, std::string> PartitionOrchestrator::run(
        const core::param::TrainingParameters& base_params,
        const PartitionRunConfig& config,
        const ProgressCallback progress_cb,
        const std::stop_token stop) {
        PartitionRunner runner(base_params, config, progress_cb);
        if (const auto r = runner.prepare(stop); !r) {
            return std::unexpected(r.error());
        }
        if (const auto r = runner.run_stage1(stop); !r) {
            return std::unexpected(r.error());
        }
        if (const auto r = runner.build_or_load_plan(stop); !r) {
            return std::unexpected(r.error());
        }
        const std::size_t n_blocks = runner.block_count();
        for (std::size_t bi = 0; bi < n_blocks; ++bi) {
            if (const auto r = runner.run_block(bi, stop); !r) {
                return std::unexpected(r.error());
            }
        }
        auto res = runner.finalize_stitch(stop);
        if (res) {
            runner.mark_terminal(PartitionPhase::Completed, "分块训练已完成");
        }
        return res;
    }

} // namespace geosun::splat::training::partition
