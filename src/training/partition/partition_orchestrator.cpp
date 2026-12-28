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

        [[nodiscard]] std::optional<nlohmann::json> try_read_json(const std::filesystem::path& path) {
            std::error_code ec;
            if (!core::native_fs::is_regular_file(path, ec)) {
                return std::nullopt;
            }
            std::ifstream ifs;
            if (!core::open_file_for_read(path, std::ios::binary, ifs)) {
                return std::nullopt;
            }
            try {
                return nlohmann::json::parse(ifs);
            } catch (...) {
                return std::nullopt;
            }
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

    PartitionRunConfig build_partition_run_config(
        const core::param::TrainingParameters& base_params,
        const io::PartitionPolicyDecision& decision) {
        PartitionRunConfig cfg;
        cfg.target_block_splats = static_cast<std::size_t>(
            std::max<uint64_t>(1'500'000ULL, decision.target_block_splats));
        cfg.max_block_splats = static_cast<std::size_t>(
            std::max<uint64_t>(cfg.target_block_splats + 500'000ULL, decision.max_block_splats));

        // Keep Stage-1 fast and strictly inside 8 GB VRAM (<= 2.0M splats, 1024 px).
        cfg.stage1_max_cap = static_cast<std::size_t>(
            std::clamp<uint64_t>(decision.single_gpu_max_cap / 5u, 1'500'000ULL, 2'500'000ULL));
        cfg.stage1_iterations = std::clamp<std::size_t>(
            base_params.optimization.iterations / 4u, 8'000u, 15'000u);

#ifndef GSPLAT_DELIVERY_MODE
        if (const auto v = env_size("GSPLAT_PARTITION_TARGET_BLOCKS")) {
            cfg.force_block_count = *v;
        }
        if (const auto v = env_size("GSPLAT_PARTITION_MAX_BLOCK_SPLATS"); v && *v >= 100'000u) {
            cfg.max_block_splats = *v;
            cfg.target_block_splats = std::min(cfg.target_block_splats, *v);
        }
        if (const auto v = env_double("GSPLAT_PARTITION_HALO_M"); v && *v >= 0.0) {
            cfg.halo_m = *v;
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
        if (const auto mode = core::environment::value("GSPLAT_PARTITION_BILATERAL_MODE")) {
            if (*mode == "off" || *mode == "disabled" || *mode == "0") {
                cfg.stage2_bilateral_mode = Stage2BilateralMode::Disabled;
            } else if (*mode == "free" || *mode == "unconstrained") {
                cfg.stage2_bilateral_mode = Stage2BilateralMode::Unconstrained;
            } else {
                cfg.stage2_bilateral_mode = Stage2BilateralMode::ZeroDcOnly;
            }
        }
#endif
        return cfg;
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
            fp.stage1_config_hash = h;
        }

        // 3. plan_config_hash
        {
            std::uint64_t h = kFnv1a64Offset;
            fnv1a_mix_pod(h, fp.dataset_fingerprint);
            fnv1a_mix_double(h, config.macro_tile_align_m);
            fnv1a_mix_double(h, config.halo_m);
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
            std::uint64_t h = kFnv1a64Offset;
            const int bilat_mode = static_cast<int>(config.stage2_bilateral_mode);
            const std::uint8_t proxy_en = config.enable_frozen_proxy ? 1u : 0u;
            const std::uint64_t proxy_max = static_cast<std::uint64_t>(config.max_proxy_splats);
            const std::uint64_t s2_min = static_cast<std::uint64_t>(config.stage2_min_block_iters);
            const std::uint64_t s2_max = static_cast<std::uint64_t>(config.stage2_max_block_iters);
            const std::uint64_t s2_exp = static_cast<std::uint64_t>(config.stage2_explicit_block_iters);
            fnv1a_mix_pod(h, bilat_mode);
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

    std::expected<PartitionRunSummary, std::string> PartitionOrchestrator::run(
        const core::param::TrainingParameters& base_params,
        const PartitionRunConfig& config,
        const ProgressCallback progress_cb,
        const std::stop_token stop) {
        if (base_params.dataset.data_path.empty() || base_params.dataset.output_path.empty()) {
            return std::unexpected("PartitionOrchestrator requires non-empty data_path and output_path");
        }
        if (std::ranges::find(base_params.export_formats, core::param::OutputFormat::SOG) !=
            base_params.export_formats.end()) {
            return std::unexpected(
                "Partitioned training does not support SOG export yet; use --export ply");
        }

        PartitionRunSummary summary;
        const std::filesystem::path out_dir = base_params.dataset.output_path;
        const std::filesystem::path state_dir = out_dir / "partition_state";
        const std::filesystem::path stage1_dir = state_dir / "stage1";
        const std::filesystem::path blocks_state_dir = state_dir / "blocks";
        const std::filesystem::path shards_dir = out_dir / "shards";

        const std::filesystem::path coarse_gshard_path = stage1_dir / "coarse_model.gshard";
        const std::filesystem::path global_app_path = stage1_dir / "global_appearance.gsb";
        const std::filesystem::path stage1_done_path = stage1_dir / "stage1_done.json";
        const std::filesystem::path plan_path = state_dir / "partition_plan.json";
        const std::filesystem::path plan_meta_path = state_dir / "partition_plan_meta.json";

        // Load clean full-res master scene metadata up front so dataset fingerprinting
        // validates resume safety before creating, cleaning, or overwriting any state.
        core::Scene master_scene;
        if (const auto loaded = loadTrainingDataIntoScene(base_params, master_scene); !loaded) {
            return std::unexpected("Failed loading master scene metadata: " + loaded.error());
        }
        if (stop.stop_requested()) {
            return std::unexpected("Cancelled during master scene loading");
        }
        const auto all_train_cameras = filter_training_cameras(master_scene, base_params);
        if (all_train_cameras.empty()) {
            return std::unexpected("No active training cameras available for partitioning");
        }
        std::vector<std::string> train_cam_names;
        train_cam_names.reserve(all_train_cameras.size());
        for (const auto& cam : all_train_cameras) {
            train_cam_names.push_back(cam->image_name());
        }
        const PartitionFingerprints fp = compute_partition_fingerprints(base_params, config, train_cam_names);

        // Fail loudly before mutating output_path if existing partition state belongs to another dataset.
        const auto existing_stage1_done = try_read_json(stage1_done_path);
        if (existing_stage1_done.has_value()) {
            if (const auto stored_ds = json_u64_field(*existing_stage1_done, "dataset_fingerprint");
                stored_ds.has_value() && *stored_ds != fp.dataset_fingerprint) {
                return std::unexpected(
                    "Output directory contains partition state from a different dataset; "
                    "choose a new output directory or clear partition_state");
            }
        }
        if (const auto existing_plan_meta = try_read_json(plan_meta_path); existing_plan_meta.has_value()) {
            if (const auto stored_ds = json_u64_field(*existing_plan_meta, "dataset_fingerprint");
                stored_ds.has_value() && *stored_ds != fp.dataset_fingerprint) {
                return std::unexpected(
                    "Output directory contains partition plan from a different dataset; "
                    "choose a new output directory or clear partition_state");
            }
        }

        {
            std::error_code ec;
            (void)core::native_fs::create_directories(stage1_dir, ec);
            (void)core::native_fs::create_directories(blocks_state_dir, ec);
            (void)core::native_fs::create_directories(shards_dir, ec);
            if (ec) {
                return std::unexpected(std::format(
                    "Failed creating partition output directories under '{}': {}",
                    core::path_to_utf8(out_dir), ec.message()));
            }
        }

        // Clean any stale `.pending` residue from a previously killed run.
        cleanup_stale_pending_files(out_dir);
        cleanup_stale_pending_files(state_dir);
        cleanup_stale_pending_files(stage1_dir);
        cleanup_stale_pending_files(blocks_state_dir);
        cleanup_stale_pending_files(shards_dir);

        float scene_scale = 1.0f;

        // =========================================================================
        // STAGE 1: Global Coarse Scaffold + Global PPISP / Skybox Appearance Anchor
        // =========================================================================
        const auto stage1_t0 = std::chrono::steady_clock::now();
        bool stage1_cached = false;
        if (existing_stage1_done.has_value()) {
            const auto stored_ds = json_u64_field(*existing_stage1_done, "dataset_fingerprint");
            const auto stored_s1 = json_u64_field(*existing_stage1_done, "stage1_config_hash");
            const auto probed = io::probe_gshard_count(coarse_gshard_path);
            std::error_code ec;
            const bool has_app = core::native_fs::is_regular_file(global_app_path, ec);
            if (stored_ds.has_value() && *stored_ds == fp.dataset_fingerprint &&
                stored_s1.has_value() && *stored_s1 == fp.stage1_config_hash &&
                probed && *probed > 0u && has_app) {
                stage1_cached = true;
                summary.resumed_stage1 = true;
                scene_scale = (existing_stage1_done->contains("scene_scale") &&
                               existing_stage1_done->at("scene_scale").is_number())
                                  ? static_cast<float>(existing_stage1_done->at("scene_scale").get<double>())
                                  : 1.0f;
#ifndef GSPLAT_DELIVERY_MODE
                LOG_INFO("Partition Stage-1: resuming completed coarse scaffold ({} splats, scale={:.3f})",
                         *probed, scene_scale);
#endif
            }
        }

        if (!stage1_cached) {
            if (stop.stop_requested()) {
                return std::unexpected("Cancelled before Stage-1 coarse scaffold");
            }
            // Stage-1 config changed or scaffold is missing: invalidate downstream plan & blocks.
            io::remove_file_if_exists(plan_path);
            io::remove_file_if_exists(plan_meta_path);
            invalidate_block_done_files(blocks_state_dir);

            if (progress_cb) {
                progress_cb({.stage = "stage1_coarse", .current_step = 0, .total_steps = static_cast<int>(config.stage1_iterations)});
            }

            core::param::TrainingParameters s1_params = base_params;
            s1_params.dataset.output_path = stage1_dir;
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
                return std::unexpected("Stage-1 loadTrainingDataIntoScene failed: " + loaded.error());
            }
            if (stop.stop_requested()) {
                return std::unexpected("Cancelled during Stage-1 data loading");
            }
            // Respect original train/val holdout split so val cameras never leak into Stage-1!
            auto s1_train_cams = filter_training_cameras(s1_scene, base_params);
            if (s1_train_cams.empty()) {
                return std::unexpected("Stage-1 has zero training cameras");
            }
            s1_scene.setCameras(std::move(s1_train_cams));
            s1_params.dataset.val_list_path.clear();

            if (const auto init_res = initializeTrainingModel(s1_params, s1_scene); !init_res) {
                return std::unexpected("Stage-1 initializeTrainingModel failed: " + init_res.error());
            }
            scene_scale = s1_scene.getTrainingModel()->get_scene_scale();

            auto s1_trainer = std::make_unique<Trainer>(s1_scene);
            s1_trainer->set_write_training_config_on_start(false);
            s1_trainer->set_write_eval_summary_on_eval(false);
            s1_trainer->set_write_eval_report_on_finish(false);
            if (const auto tr_init = s1_trainer->initialize(s1_params); !tr_init) {
                s1_trainer->shutdown();
                return std::unexpected("Stage-1 trainer initialize failed: " + tr_init.error());
            }
            if (progress_cb) {
                s1_trainer->set_progress_callback([&progress_cb](const int iter, const int total) {
                    progress_cb({.stage = "stage1_coarse", .current_step = iter, .total_steps = total});
                });
            }
            if (const auto tr_res = s1_trainer->train(stop); !tr_res) {
                s1_trainer->shutdown();
                return std::unexpected("Stage-1 training failed: " + format_for_developer(tr_res.error()));
            }
            if (stop.stop_requested()) {
                s1_trainer->shutdown();
                core::Tensor::trim_memory_pool();
                return std::unexpected("Cancelled during Stage-1 coarse scaffold");
            }

            // Export Stage-1 GlobalAppearanceBundle (PPISP + BackgroundSH) atomically.
            if (const auto app_res = s1_trainer->export_global_appearance(global_app_path); !app_res) {
                s1_trainer->shutdown();
                return std::unexpected("Stage-1 export_global_appearance failed: " + app_res.error());
            }

            // Export Stage-1 coarse SH0 scaffold atomically.
            auto* s1_model = s1_scene.getTrainingModel();
            if (!s1_model || s1_model->size() == 0) {
                s1_trainer->shutdown();
                return std::unexpected("Stage-1 produced an empty coarse model");
            }
            if (s1_model->has_spherical_beta()) {
                s1_model->clear_spherical_beta();
            }
            scene_scale = s1_model->get_scene_scale();
            auto coarse_recs = io::extract_diffuse_splat_records(*s1_model);
            if (!coarse_recs || coarse_recs->empty()) {
                s1_trainer->shutdown();
                return std::unexpected("Failed extracting Stage-1 coarse splats");
            }
            if (const auto w = io::write_gshard_atomic(coarse_gshard_path, *coarse_recs); !w) {
                s1_trainer->shutdown();
                return std::unexpected("Failed writing Stage-1 coarse scaffold: " + w.error());
            }

            const std::size_t coarse_count = coarse_recs->size();
            s1_trainer->shutdown();
            s1_trainer.reset();
            s1_scene.clear();
            core::Tensor::trim_memory_pool();
            (void)cudaDeviceSynchronize();

            nlohmann::json done_j;
            done_j["version"] = 2;
            done_j["dataset_fingerprint"] = fp.dataset_fingerprint;
            done_j["stage1_config_hash"] = fp.stage1_config_hash;
            done_j["coarse_splats"] = static_cast<std::uint64_t>(coarse_count);
            done_j["scene_scale"] = static_cast<double>(scene_scale);
            if (const auto w = write_json_atomic(stage1_done_path, done_j); !w) {
                return std::unexpected(w.error());
            }
        }
        summary.stage1_seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - stage1_t0).count();

        if (stop.stop_requested()) {
            return std::unexpected("Cancelled after Stage-1");
        }

        // =========================================================================
        // STAGE 1.5: Content-Aware Partition Plan & Local Camera Assignment
        // =========================================================================
        if (progress_cb) {
            progress_cb({.stage = "planning", .current_step = 0, .total_steps = 1});
        }
        const auto master_init_pc = master_scene.getInitialPointCloud();
        const glm::vec3 data_origin = master_scene.getTrainingDataOrigin();
        const core::Tensor scene_center = master_scene.getSceneCenter();
        const bool images_have_alpha = master_scene.imagesHaveAlpha();
        const GlobalRoiFilter global_roi = build_global_roi_filter(base_params);
        const bool apply_global_roi_crop = base_params.optimization.crop_to_cropbox && global_roi.active;

        // Check for optional GeosunPre high-density spatial init shards (GSIS0001).
        std::optional<io::InitShardIndex> init_shards;
        {
            const auto shards_candidate = base_params.dataset.data_path / "sparse" / "0" / "init_shards";
            if (const auto idx = io::read_init_shard_index(shards_candidate); idx.has_value()) {
                init_shards = *idx;
#ifndef GSPLAT_DELIVERY_MODE
                LOG_INFO("Partition: discovered GeosunPre init_shards ({} tiles, {} high-density points)",
                         init_shards->tiles.size(), init_shards->total_points);
#endif
            }
        }

        // Collect lightweight spatial samples + camera centers for partition planning & camera assignment.
        std::vector<glm::dvec3> cam_centers;
        cam_centers.reserve(all_train_cameras.size());
        for (const auto& cam : all_train_cameras) {
            const auto pos = cam->cam_position().to(core::DataType::Float32).cpu().contiguous();
            const float* p = pos.ptr<float>();
            cam_centers.emplace_back(p[0], p[1], p[2]);
        }

        std::vector<DensitySample> density_samples;
        std::vector<glm::dvec3> scene_sample_pts;
        glm::dvec3 world_min(std::numeric_limits<double>::infinity());
        glm::dvec3 world_max(-std::numeric_limits<double>::infinity());
        auto expand_bounds = [&](const glm::dvec3& p) {
            world_min = glm::min(world_min, p);
            world_max = glm::max(world_max, p);
        };

        // Always stream a bounded 64K spatial sample from Stage-1 coarse splats so sub-50m XY
        // density valleys and multi-floor Z bimodality are always preserved even when init_shards exist.
        {
            const auto probed = io::probe_gshard_count(coarse_gshard_path);
            const std::uint64_t total_c = probed.value_or(0u);
            const std::uint64_t stride = std::max<std::uint64_t>(1u, total_c / 65536u);
            density_samples.reserve(static_cast<std::size_t>(std::min<std::uint64_t>(total_c, 65536u)));
            scene_sample_pts.reserve(static_cast<std::size_t>(std::min<std::uint64_t>(total_c, 65536u)));
            std::uint64_t idx = 0;
            const auto st = io::stream_gshard_records(
                coarse_gshard_path,
                0u,
                [&](const std::span<const io::DiffuseSplatRecord> chunk) {
                    for (const auto& r : chunk) {
                        if (!std::isfinite(r.x) || !std::isfinite(r.y) || !std::isfinite(r.z)) {
                            continue;
                        }
                        const glm::dvec3 p(r.x, r.y, r.z);
                        if (!init_shards.has_value()) {
                            expand_bounds(p);
                        }
                        if ((idx++ % stride) == 0u) {
                            density_samples.push_back({p, 1.0});
                            scene_sample_pts.push_back(p);
                        }
                    }
                    return true;
                },
                stop);
            if (!st) {
                return std::unexpected(st.error());
            }
        }

        // When high-density GeosunPre init_shards exist, anchor uncropped world bounds to
        // init_shards and reweight coarse samples by each tile's LAS point density ratio.
        if (init_shards.has_value()) {
            world_min = glm::dvec3(init_shards->world_min[0], init_shards->world_min[1], init_shards->world_min[2]);
            world_max = glm::dvec3(init_shards->world_max[0], init_shards->world_max[1], init_shards->world_max[2]);
            const double ts = init_shards->tile_size_m;
            if (std::isfinite(ts) && ts > 0.0 && init_shards->total_points > 0u) {
                auto tile_key = [](const std::int32_t gx, const std::int32_t gy) noexcept -> std::uint64_t {
                    return (static_cast<std::uint64_t>(static_cast<std::uint32_t>(gx)) << 32) |
                           static_cast<std::uint64_t>(static_cast<std::uint32_t>(gy));
                };
                std::unordered_map<std::uint64_t, std::uint64_t> tile_init_pts;
                tile_init_pts.reserve(init_shards->tiles.size());
                for (const auto& t : init_shards->tiles) {
                    tile_init_pts[tile_key(t.gx, t.gy)] = t.point_count;
                }
                std::unordered_map<std::uint64_t, std::size_t> tile_coarse_cnt;
                tile_coarse_cnt.reserve(init_shards->tiles.size());
                for (const auto& s : density_samples) {
                    const std::int32_t gx = static_cast<std::int32_t>(std::floor(s.pos.x / ts));
                    const std::int32_t gy = static_cast<std::int32_t>(std::floor(s.pos.y / ts));
                    ++tile_coarse_cnt[tile_key(gx, gy)];
                }
                const double base_pts_per_sample =
                    static_cast<double>(init_shards->total_points) /
                    static_cast<double>(std::max<std::size_t>(1u, density_samples.size()));
                for (auto& s : density_samples) {
                    const std::int32_t gx = static_cast<std::int32_t>(std::floor(s.pos.x / ts));
                    const std::int32_t gy = static_cast<std::int32_t>(std::floor(s.pos.y / ts));
                    const std::uint64_t k = tile_key(gx, gy);
                    const auto it_pts = tile_init_pts.find(k);
                    const auto it_cnt = tile_coarse_cnt.find(k);
                    if (it_pts != tile_init_pts.end() && it_cnt != tile_coarse_cnt.end() && it_cnt->second > 0u) {
                        const double per_sample =
                            static_cast<double>(it_pts->second) / static_cast<double>(it_cnt->second);
                        s.weight = std::clamp(per_sample / std::max(1e-6, base_pts_per_sample), 0.25, 4.0);
                    }
                }
                // Ensure any init_shards tile with zero coarse samples is still represented.
                for (const auto& t : init_shards->tiles) {
                    const std::uint64_t k = tile_key(t.gx, t.gy);
                    if (tile_coarse_cnt.find(k) == tile_coarse_cnt.end()) {
                        const glm::dvec3 c(
                            (static_cast<double>(t.gx) + 0.5) * ts,
                            (static_cast<double>(t.gy) + 0.5) * ts,
                            0.5 * (static_cast<double>(t.z_min) + static_cast<double>(t.z_max)));
                        const double w = std::clamp(
                            static_cast<double>(t.point_count) / std::max(1e-6, base_pts_per_sample),
                            0.25, 4.0);
                        density_samples.push_back({c, w});
                        scene_sample_pts.push_back(c);
                    }
                }
            }
        }
        // Constrain world bounds to global ROI cropbox when available (avoid outlier floaters skewing cuts).
        if (base_params.cropbox.has_value()) {
            const auto& cb = *base_params.cropbox;
            const glm::dvec3 cb_min(cb[0], cb[1], cb[2]);
            const glm::dvec3 cb_max(cb[3], cb[4], cb[5]);
            if (cb_min.x < cb_max.x && cb_min.y < cb_max.y && cb_min.z < cb_max.z) {
                if (!base_params.cropbox_rotation.has_value()) {
                    world_min = cb_min;
                    world_max = cb_max;
                } else {
                    // Use rotated cropbox world AABB.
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
        // Ensure bounds strictly contain valid volume.
        for (int a = 0; a < 3; ++a) {
            if (!std::isfinite(world_min[a]) || !std::isfinite(world_max[a]) || world_max[a] <= world_min[a]) {
                world_min[a] = -10.0;
                world_max[a] = 10.0;
            }
        }
        // When global ROI cropping is inactive, pad world bounds slightly so real boundary splats
        // are not clipped by strict closed [core_min, core_max] exterior Core ownership.
        if (!apply_global_roi_crop) {
            world_min -= glm::dvec3(2.0);
            world_max += glm::dvec3(2.0);
        }

        // Filter density & visibility samples to active planning bounds (and rotated ROI if active)
        // so exterior floaters / empty rotated-ROI corners never distort partition cuts.
        {
            auto in_plan_bounds = [&](const glm::dvec3& p) noexcept {
                if (p.x < world_min.x || p.x > world_max.x ||
                    p.y < world_min.y || p.y > world_max.y ||
                    p.z < world_min.z || p.z > world_max.z) {
                    return false;
                }
                if (global_roi.active &&
                    !global_roi.contains(static_cast<float>(p.x), static_cast<float>(p.y), static_cast<float>(p.z))) {
                    return false;
                }
                return true;
            };
            std::erase_if(density_samples, [&](const DensitySample& s) { return !in_plan_bounds(s.pos); });
            std::erase_if(scene_sample_pts, [&](const glm::dvec3& p) { return !in_plan_bounds(p); });
        }

        // Load existing partition plan on resume iff plan_config_hash & dataset_fingerprint match,
        // otherwise re-plan and invalidate stale per-block `.done.json` markers.
        PartitionPlan plan;
        bool plan_reused = false;
        if (stage1_cached) {
            const auto plan_meta = try_read_json(plan_meta_path);
            const auto existing = load_partition_plan(plan_path);
            if (plan_meta.has_value() && existing.has_value()) {
                const auto stored_ds = json_u64_field(*plan_meta, "dataset_fingerprint");
                const auto stored_s1 = json_u64_field(*plan_meta, "stage1_config_hash");
                const auto stored_pc = json_u64_field(*plan_meta, "plan_config_hash");
                const auto stored_ph = json_u64_field(*plan_meta, "plan_hash");
                if (stored_ds.has_value() && *stored_ds == fp.dataset_fingerprint &&
                    stored_s1.has_value() && *stored_s1 == fp.stage1_config_hash &&
                    stored_pc.has_value() && *stored_pc == fp.plan_config_hash &&
                    stored_ph.has_value() && *stored_ph == existing->plan_hash) {
                    plan = *existing;
                    plan_reused = true;
#ifndef GSPLAT_DELIVERY_MODE
                    LOG_INFO("Partition: resumed saved partition_plan.json ({} blocks, hash={:#x})",
                             plan.blocks.size(), plan.plan_hash);
#endif
                }
            }
        }
        if (!plan_reused) {
            invalidate_block_done_files(blocks_state_dir);

            // Estimate uncapped total scene splats from bundle or coarse count.
            std::size_t total_est_splats = static_cast<std::size_t>(std::max(base_params.optimization.max_cap, 1'500'000));
            if (const auto bundle = io::read_scene_bundle_cached(base_params.dataset.data_path / "scene.dat");
                bundle.has_value() && *bundle != nullptr) {
                const uint64_t g = (*bundle)->geom_point_count;
                const uint64_t ini = (*bundle)->init_point_count;
                const uint64_t c_geom = std::max(
                    static_cast<uint64_t>(std::llround(3.0 * static_cast<double>(g))),
                    static_cast<uint64_t>(std::llround(2.0 * static_cast<double>(ini))));
                const uint64_t c_views = static_cast<uint64_t>(all_train_cameras.size()) * 12000ULL;
                const uint64_t c_est = (c_geom > 0 && c_views > 0) ? std::min(c_geom, c_views) : std::max(c_geom, c_views);
                if (c_est > 0) {
                    total_est_splats = static_cast<std::size_t>(c_est);
                }
            }

            PartitionPlannerConfig planner_cfg;
            planner_cfg.macro_tile_align_m = config.macro_tile_align_m;
            planner_cfg.halo_m = config.halo_m;
            planner_cfg.target_block_splats = config.target_block_splats;
            planner_cfg.max_block_splats = config.max_block_splats;
            planner_cfg.force_block_count = config.force_block_count;
            auto planned = plan_scene_partition(
                density_samples, cam_centers, world_min, world_max, total_est_splats, planner_cfg);
            if (!planned) {
                return std::unexpected("Partition planning failed: " + planned.error());
            }
            plan = std::move(*planned);
            if (const auto saved = save_partition_plan_atomic(plan_path, plan); !saved) {
                return std::unexpected(saved.error());
            }
            nlohmann::json plan_meta_j;
            plan_meta_j["version"] = 1;
            plan_meta_j["dataset_fingerprint"] = fp.dataset_fingerprint;
            plan_meta_j["stage1_config_hash"] = fp.stage1_config_hash;
            plan_meta_j["plan_config_hash"] = fp.plan_config_hash;
            plan_meta_j["plan_hash"] = plan.plan_hash;
            if (const auto wm = write_json_atomic(plan_meta_path, plan_meta_j); !wm) {
                return std::unexpected(wm.error());
            }
#ifndef GSPLAT_DELIVERY_MODE
            LOG_INFO("Partition: planned {} blocks (est_total={}, max_block={}, halo={}m, z_split={})",
                     plan.blocks.size(), total_est_splats, config.max_block_splats,
                     plan.halo_m, plan.has_z_split ? "yes" : "no");
#endif
        }

        // O(1)-multiplicity metric-LAS local camera assignment.
        BlockCameraAssignerConfig cam_cfg;
        cam_cfg.max_range_m = config.camera_max_range_m;
        cam_cfg.tau_vis = config.camera_tau_vis;
        cam_cfg.max_blocks_per_camera = config.max_blocks_per_camera;
        cam_cfg.min_cameras_per_block = config.min_cameras_per_block;
        const auto cam_assign = assign_cameras_to_blocks(plan, all_train_cameras, scene_sample_pts, cam_cfg);
        summary.blocks_total = plan.blocks.size();
        summary.avg_blocks_per_camera = cam_assign.avg_blocks_per_camera;
        summary.max_blocks_per_camera = cam_assign.max_blocks_per_camera_observed;

#ifndef GSPLAT_DELIVERY_MODE
        LOG_INFO("Partition cameras: avg_blocks/cam={:.2f} max_blocks/cam={} block_cams=[{}, {}]",
                 cam_assign.avg_blocks_per_camera, cam_assign.max_blocks_per_camera_observed,
                 cam_assign.min_cameras_in_any_block, cam_assign.max_cameras_in_any_block);
#endif

        // =========================================================================
        // STAGE 2: Per-Block Fine Refinement (with Frozen Exterior Proxy + Frozen PPISP/Skybox)
        // =========================================================================
        const auto stage2_t0 = std::chrono::steady_clock::now();

        io::TileShardManifest manifest;
        manifest.version = 1;
        manifest.macro_tile_size_m = plan.macro_tile_align_m > 0.0 ? plan.macro_tile_align_m : 50.0;
        manifest.halo_m = plan.halo_m;
        manifest.scene_scale = scene_scale;
        manifest.world_min = plan.world_min;
        manifest.world_max = plan.world_max;
        manifest.total_core_splats = 0;
        manifest.base_dir = out_dir;
        manifest.tiles.reserve(plan.blocks.size());

        for (std::size_t bi = 0; bi < plan.blocks.size(); ++bi) {
            if (stop.stop_requested()) {
                return std::unexpected(std::format("Cancelled before Stage-2 block {}/{}", bi + 1, plan.blocks.size()));
            }
            const auto& blk = plan.blocks[bi];
            const std::filesystem::path shard_path = shards_dir / ("block_" + blk.id + ".gshard");
            const std::filesystem::path block_done_path = blocks_state_dir / ("block_" + blk.id + ".done.json");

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
                    ++summary.blocks_resumed;
                    ++summary.blocks_completed;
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
                    manifest.total_core_splats += entry.core_splats;
                    manifest.tiles.push_back(std::move(entry));
#ifndef GSPLAT_DELIVERY_MODE
                    LOG_INFO("Partition Stage-2 [{}/{}] {}: resumed completed shard (core={}, total={})",
                             bi + 1, plan.blocks.size(), blk.id, entry.core_splats, entry.total_splats);
#endif
                    continue;
                }
            }

            const auto blk_t0 = std::chrono::steady_clock::now();
            const auto& cam_indices = cam_assign.block_camera_indices[bi];
            std::vector<std::shared_ptr<core::Camera>> blk_cameras;
            blk_cameras.reserve(cam_indices.size());
            for (const std::size_t ci : cam_indices) {
                blk_cameras.push_back(all_train_cameras[ci]);
            }

            // Linear O(S) block iteration budget proportional to local camera count.
            const std::size_t blk_iters =
                (config.stage2_explicit_block_iters > 0u)
                    ? config.stage2_explicit_block_iters
                    : std::clamp<std::size_t>(
                          static_cast<std::size_t>(std::llround(
                              config.stage2_iters_per_camera * static_cast<double>(blk_cameras.size()) / 1000.0)) *
                              1000u,
                          config.stage2_min_block_iters,
                          config.stage2_max_block_iters);

            const std::size_t blk_max_cap = std::clamp<std::size_t>(
                std::max(blk.estimated_splats, config.target_block_splats / 2u),
                500'000u,
                config.max_block_splats);

            core::param::TrainingParameters blk_params = base_params;
            blk_params.dataset.output_path = state_dir / ("run_" + blk.id);
            blk_params.dataset.val_list_path.clear();
            blk_params.optimization = base_params.optimization.scaled_to_iterations(blk_iters);
            blk_params.optimization.headless = true;
            blk_params.optimization.enable_eval = false;
            blk_params.optimization.eval_all = false;
            blk_params.optimization.eval_steps.clear();
            blk_params.optimization.save_steps.clear();
            blk_params.optimization.max_cap = static_cast<int>(blk_max_cap);
            blk_params.optimization.crop_to_cropbox = false; // Exact Core/Halo partitioning runs on export
            if (config.stage2_bilateral_mode == Stage2BilateralMode::Disabled) {
                blk_params.optimization.exposure_correction_grid_start_iter = -1;
            }
            blk_params.optimization.resolve_mrnf_capacity_defaults();
            blk_params.cropbox = std::array<float, 6>{
                static_cast<float>(blk.halo_min.x), static_cast<float>(blk.halo_min.y), static_cast<float>(blk.halo_min.z),
                static_cast<float>(blk.halo_max.x), static_cast<float>(blk.halo_max.y), static_cast<float>(blk.halo_max.z),
            };
            blk_params.cropbox_rotation = std::nullopt;
            blk_params.export_formats.clear();
            blk_params.overrides = {};

            // Build local initial PointCloud inside Core U Halo.
            const std::size_t max_seed_pts = std::min<std::size_t>(blk_max_cap / 2u, 2'000'000u);
            auto blk_pc = build_block_init_point_cloud(
                init_shards, master_init_pc, coarse_gshard_path,
                blk.halo_min, blk.halo_max, max_seed_pts, stop);
            if (!blk_pc) {
                return std::unexpected(std::format("Block {} init point cloud failed: {}", blk.id, blk_pc.error()));
            }
            if (!*blk_pc) {
                // Empty corner block (e.g. rotated ROI cropbox corner with zero init points inside Halo):
                // emit a valid empty shard and mark done instead of aborting Stage-2.
                if (const auto w = io::write_gshard_atomic(shard_path, {}); !w) {
                    return std::unexpected(std::format("Block {} empty shard write failed: {}", blk.id, w.error()));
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
                    return std::unexpected(w.error());
                }
                ++summary.blocks_completed;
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
                manifest.tiles.push_back(std::move(entry));
#ifndef GSPLAT_DELIVERY_MODE
                LOG_INFO("Partition Stage-2 [{}/{}] {}: skipped empty block (0 init points in Halo)",
                         bi + 1, plan.blocks.size(), blk.id);
#endif
                continue;
            }

            core::Scene blk_scene;
            blk_scene.setCameras(std::move(blk_cameras));
            blk_scene.setInitialPointCloud(std::move(*blk_pc));
            blk_scene.setTrainingDataOrigin(data_origin);
            blk_scene.setSceneCenter(scene_center.is_valid() ? scene_center.clone() : core::Tensor{});
            blk_scene.setImagesHaveAlpha(images_have_alpha);

            if (const auto init_res = initializeTrainingModel(blk_params, blk_scene); !init_res) {
                return std::unexpected(std::format("Block {} model init failed: {}", blk.id, init_res.error()));
            }
            auto* blk_model = blk_scene.getTrainingModel();
            blk_model->set_scene_scale(scene_scale);

            // Attach frozen exterior coarse proxy tail [N_active, N_total) — zero SB / Adam / MRNF overhead.
            std::size_t proxy_count = 0;
            if (config.enable_frozen_proxy && config.max_proxy_splats > 0u && plan.blocks.size() > 1u) {
                CoarseProxyConfig pcfg;
                pcfg.max_proxy_splats = config.max_proxy_splats;
                auto proxy_res = sample_coarse_exterior_proxy(
                    coarse_gshard_path, blk.halo_min, blk.halo_max, scene_scale, pcfg, core::Device::CUDA, stop);
                if (!proxy_res) {
                    return std::unexpected(std::format("Block {} coarse proxy failed: {}", blk.id, proxy_res.error()));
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
            blk_trainer->set_global_appearance_frozen_path(global_app_path);
            blk_trainer->set_bilateral_zero_dc_only(
                config.stage2_bilateral_mode == Stage2BilateralMode::ZeroDcOnly);

            if (config.seam_guard_band_m > 0.0f && config.seam_guard_max_sigma_m > 0.0f && plan.blocks.size() > 1u) {
                kernels::SeamScaleGuardConfig sgc;
                sgc.enabled = true;
                sgc.core_min[0] = static_cast<float>(blk.core_min.x);
                sgc.core_min[1] = static_cast<float>(blk.core_min.y);
                sgc.core_min[2] = static_cast<float>(blk.core_min.z);
                sgc.core_max[0] = static_cast<float>(blk.core_max.x);
                sgc.core_max[1] = static_cast<float>(blk.core_max.y);
                sgc.core_max[2] = static_cast<float>(blk.core_max.z);
                sgc.band_width_m = config.seam_guard_band_m;
                sgc.max_log_scale = std::log(config.seam_guard_max_sigma_m);
                sgc.guard_z_faces = plan.has_z_split;
                blk_trainer->set_seam_scale_guard(sgc);
            }

            if (const auto tr_init = blk_trainer->initialize(blk_params); !tr_init) {
                blk_trainer->shutdown();
                return std::unexpected(std::format("Block {} trainer init failed: {}", blk.id, tr_init.error()));
            }
            if (progress_cb) {
                const int b_idx = static_cast<int>(bi);
                const int b_tot = static_cast<int>(plan.blocks.size());
                const std::string b_id = blk.id;
                blk_trainer->set_progress_callback([&progress_cb, b_idx, b_tot, b_id](const int iter, const int total) {
                    progress_cb({
                        .stage = "stage2_block",
                        .current_step = iter,
                        .total_steps = total,
                        .block_index = b_idx,
                        .total_blocks = b_tot,
                        .block_id = b_id,
                    });
                });
            }
            if (const auto tr_res = blk_trainer->train(stop); !tr_res) {
                blk_trainer->shutdown();
                return std::unexpected(std::format(
                    "Block {} training failed: {}", blk.id, format_for_developer(tr_res.error())));
            }
            if (stop.stop_requested()) {
                blk_trainer->shutdown();
                blk_trainer.reset();
                blk_scene.clear();
                core::Tensor::trim_memory_pool();
                return std::unexpected(std::format("Cancelled during Stage-2 block {}", blk.id));
            }

            // Atomically write disjoint Core prefix + Halo suffix GSHARD01 shard, then free VRAM completely.
            const auto saved_counts = save_block_shard_atomic(
                *blk_model, blk, global_roi, apply_global_roi_crop, shard_path);
            blk_trainer->shutdown();
            blk_trainer.reset();
            blk_scene.clear();
            core::Tensor::trim_memory_pool();
            (void)cudaDeviceSynchronize();

            if (!saved_counts) {
                return std::unexpected(std::format("Block {} shard save failed: {}", blk.id, saved_counts.error()));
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
                return std::unexpected(w.error());
            }

            ++summary.blocks_completed;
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
            manifest.total_core_splats += saved_counts->first;
            manifest.tiles.push_back(std::move(entry));
        }

        master_scene.clear();
        summary.stage2_seconds =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - stage2_t0).count();
        summary.total_core_splats = manifest.total_core_splats;

        // =========================================================================
        // FINAL PUBLICATION: Atomic tiles_manifest.json + Out-of-Core Streaming PLY
        // =========================================================================
        if (progress_cb) {
            progress_cb({.stage = "stitching", .current_step = 0, .total_steps = 1});
        }
        const std::filesystem::path manifest_path = out_dir / "tiles_manifest.json";
        if (const auto wm = io::write_tile_shard_manifest_v1_atomic(manifest_path, manifest); !wm) {
            return std::unexpected("Failed writing tiles_manifest.json: " + wm.error());
        }
        summary.manifest_path = manifest_path;

        const bool want_ply =
            config.stitch_ply &&
            (base_params.export_formats.empty() ||
             std::find(base_params.export_formats.begin(), base_params.export_formats.end(),
                       core::param::OutputFormat::PLY) != base_params.export_formats.end());
        if (want_ply) {
            const std::string stem =
                base_params.dataset.output_name.empty() ? "model" : base_params.dataset.output_stem();
            const std::filesystem::path ply_path = out_dir / (stem + ".ply");

            // Build Stage-1 learned skybox shell on CPU whenever background export is enabled
            // (matches single-block exportFinalTrainedModel contract: default model.ply merges
            // learned non-black outdoor skybox when optimization.export_background == true).
            std::vector<io::DiffuseSplatRecord> bg_recs;
            if ((base_params.optimization.export_background || base_params.export_background_variants) &&
                manifest.total_core_splats > 0u &&
                base_params.optimization.bg_mode == core::param::BackgroundMode::Skybox) {
                if (const auto app = GlobalAppearanceBundle::load(global_app_path);
                    app.has_value() && app->has_background_sh && !app->background_closed_black) {
                    if (auto sky_res = app->instantiate_background_sh(); sky_res.has_value() && *sky_res) {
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
                            const glm::dvec3 c = 0.5 * (plan.world_min + plan.world_max);
                            const double diag = glm::length(plan.world_max - plan.world_min);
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
            }

            if (base_params.export_background_variants) {
                const auto fg_stitched = io::stitch_manifest_cores_to_ply_atomic(manifest, ply_path, {}, stop);
                if (!fg_stitched) {
                    return std::unexpected("Failed stitching core shards to PLY: " + fg_stitched.error());
                }
                summary.stitched_ply_path = ply_path;
                summary.export_summary.files.push_back({
                    .format = core::param::OutputFormat::PLY,
                    .with_background = false,
                    .path = ply_path,
                    .gaussian_count = *fg_stitched,
                    .foreground_count = *fg_stitched,
                    .background_count = 0,
                });
                if (!bg_recs.empty()) {
                    const std::filesystem::path bg_ply = out_dir / (stem + "_with_background.ply");
                    const auto bg_st = io::stitch_manifest_cores_to_ply_atomic(
                        manifest, bg_ply, bg_recs, stop);
                    if (!bg_st) {
                        return std::unexpected("Failed stitching background PLY: " + bg_st.error());
                    }
                    summary.export_summary.has_background = true;
                    summary.export_summary.files.push_back({
                        .format = core::param::OutputFormat::PLY,
                        .with_background = true,
                        .path = bg_ply,
                        .gaussian_count = *bg_st,
                        .foreground_count = manifest.total_core_splats,
                        .background_count = bg_recs.size(),
                    });
                }
            } else {
                const bool include_bg = base_params.optimization.export_background && !bg_recs.empty();
                const std::span<const io::DiffuseSplatRecord> tail =
                    include_bg ? std::span<const io::DiffuseSplatRecord>(bg_recs)
                               : std::span<const io::DiffuseSplatRecord>{};
                const auto stitched = io::stitch_manifest_cores_to_ply_atomic(manifest, ply_path, tail, stop);
                if (!stitched) {
                    return std::unexpected("Failed stitching core shards to PLY: " + stitched.error());
                }
                summary.stitched_ply_path = ply_path;
                summary.export_summary.has_background = include_bg;
                summary.export_summary.files.push_back({
                    .format = core::param::OutputFormat::PLY,
                    .with_background = include_bg,
                    .path = ply_path,
                    .gaussian_count = *stitched,
                    .foreground_count = manifest.total_core_splats,
                    .background_count = include_bg ? bg_recs.size() : 0u,
                });
            }
        }
        summary.export_summary.completed_iterations = static_cast<int>(base_params.optimization.iterations);

        if (progress_cb) {
            progress_cb({.stage = "stitching", .current_step = 1, .total_steps = 1});
        }
        return summary;
    }

} // namespace geosun::splat::training::partition
