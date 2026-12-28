/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "io/tile_shard_format.hpp"

#include "core/native_fs.hpp"
#include "core/path_utils.hpp"
#include "core/tensor.hpp"
#include "io/atomic_output_path.hpp"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <format>
#include <fstream>
#include <limits>
#include <system_error>

namespace geosun::splat::io {

    namespace {

        constexpr std::array<char, 8> kGshardMagic = {'G', 'S', 'H', 'A', 'R', 'D', '0', '1'};
        constexpr std::size_t kGshardHeaderBytes = 16u;
        constexpr std::size_t kStreamChunkRecords = 65536u;

        [[nodiscard]] bool is_finite_dvec3(const glm::dvec3& v) noexcept {
            return std::isfinite(v.x) && std::isfinite(v.y) && std::isfinite(v.z);
        }

        [[nodiscard]] bool is_ordered_bounds(const glm::dvec3& lo, const glm::dvec3& hi) noexcept {
            return is_finite_dvec3(lo) && is_finite_dvec3(hi) &&
                   lo.x <= hi.x && lo.y <= hi.y && lo.z <= hi.z;
        }

        [[nodiscard]] bool is_safe_relative_path(const std::string& p) noexcept {
            if (p.empty() || p[0] == '/' || p[0] == '\\') {
                return false;
            }
            if (p.size() >= 2 && p[1] == ':') {
                return false;
            }
            std::filesystem::path fp = core::utf8_to_path(p);
            for (const auto& comp : fp) {
                if (comp == "..") {
                    return false;
                }
            }
            return true;
        }

        [[nodiscard]] bool parse_dvec3(const nlohmann::json& j, glm::dvec3& out) noexcept {
            if (!j.is_array() || j.size() != 3u) {
                return false;
            }
            for (std::size_t i = 0; i < 3u; ++i) {
                if (!j[i].is_number()) {
                    return false;
                }
            }
            out.x = j[0].get<double>();
            out.y = j[1].get<double>();
            out.z = j[2].get<double>();
            return is_finite_dvec3(out);
        }

    } // namespace

    std::expected<void, std::string> write_gshard_atomic(
        const std::filesystem::path& path,
        const std::span<const DiffuseSplatRecord> records) {
        if (path.empty()) {
            return std::unexpected("GSHARD01 output path must not be empty");
        }
        if (const auto parent = path.parent_path(); !parent.empty()) {
            std::error_code ec;
            (void)core::native_fs::create_directories(parent, ec);
            if (ec) {
                return std::unexpected(std::format(
                    "Failed creating shard directory '{}': {}",
                    core::path_to_utf8(parent), ec.message()));
            }
        }

        const auto pending = make_atomic_staging_path(path, ".gshard.pending");
        {
            std::ofstream ofs;
            if (!core::open_file_for_write(pending, std::ios::binary | std::ios::trunc, ofs)) {
                return std::unexpected(std::format(
                    "Cannot open pending shard file '{}'", core::path_to_utf8(pending)));
            }
            ofs.write(kGshardMagic.data(), static_cast<std::streamsize>(kGshardMagic.size()));
            const std::uint64_t count = static_cast<std::uint64_t>(records.size());
            ofs.write(reinterpret_cast<const char*>(&count), sizeof(count));
            if (!records.empty()) {
                ofs.write(reinterpret_cast<const char*>(records.data()),
                          static_cast<std::streamsize>(records.size() * sizeof(DiffuseSplatRecord)));
            }
            ofs.flush();
            if (!ofs) {
                ofs.close();
                remove_file_if_exists(pending);
                return std::unexpected(std::format(
                    "Failed writing pending shard file '{}'", core::path_to_utf8(pending)));
            }
        }
        if (const auto pub = publish_atomic_file(pending, path); !pub) {
            remove_file_if_exists(pending);
            return std::unexpected(pub.error());
        }
        return {};
    }

    std::expected<std::uint64_t, std::string> probe_gshard_count(const std::filesystem::path& path) {
        std::error_code ec;
        if (!core::native_fs::is_regular_file(path, ec)) {
            return std::unexpected(std::format("Shard file does not exist: '{}'", core::path_to_utf8(path)));
        }
        const std::uint64_t file_bytes = core::native_fs::file_size(path, ec);
        if (ec || file_bytes < kGshardHeaderBytes) {
            return std::unexpected(std::format("Shard file truncated: '{}'", core::path_to_utf8(path)));
        }
        std::ifstream ifs;
        if (!core::open_file_for_read(path, std::ios::binary, ifs)) {
            return std::unexpected(std::format("Cannot open shard file '{}'", core::path_to_utf8(path)));
        }
        char magic[8]{};
        std::uint64_t count = 0;
        if (!ifs.read(magic, 8) || !ifs.read(reinterpret_cast<char*>(&count), sizeof(count))) {
            return std::unexpected(std::format("Failed reading shard header '{}'", core::path_to_utf8(path)));
        }
        if (std::memcmp(magic, kGshardMagic.data(), 8u) != 0) {
            return std::unexpected(std::format("Invalid GSHARD01 magic in '{}'", core::path_to_utf8(path)));
        }
        if (count > (std::numeric_limits<std::uint64_t>::max() - kGshardHeaderBytes) / sizeof(DiffuseSplatRecord) ||
            file_bytes != kGshardHeaderBytes + count * sizeof(DiffuseSplatRecord)) {
            return std::unexpected(std::format("GSHARD01 payload size mismatch in '{}'", core::path_to_utf8(path)));
        }
        return count;
    }

    std::expected<std::uint64_t, std::string> stream_gshard_records(
        const std::filesystem::path& path,
        const std::size_t max_records_to_read,
        const std::function<bool(std::span<const DiffuseSplatRecord>)>& on_chunk,
        const std::stop_token stop) {
        const auto count_res = probe_gshard_count(path);
        if (!count_res) {
            return std::unexpected(count_res.error());
        }
        const std::uint64_t total = *count_res;
        const std::uint64_t limit =
            (max_records_to_read > 0u) ? std::min<std::uint64_t>(total, max_records_to_read) : total;
        if (limit == 0u) {
            return 0u;
        }
        std::ifstream ifs;
        if (!core::open_file_for_read(path, std::ios::binary, ifs)) {
            return std::unexpected(std::format("Cannot open shard file '{}'", core::path_to_utf8(path)));
        }
        ifs.seekg(static_cast<std::streamoff>(kGshardHeaderBytes));
        std::vector<DiffuseSplatRecord> chunk(std::min<std::size_t>(kStreamChunkRecords, static_cast<std::size_t>(limit)));
        std::uint64_t read_total = 0;
        while (read_total < limit) {
            if (stop.stop_requested()) {
                return std::unexpected("Cancelled while streaming shard file");
            }
            const std::size_t n = static_cast<std::size_t>(
                std::min<std::uint64_t>(limit - read_total, chunk.size()));
            if (!ifs.read(reinterpret_cast<char*>(chunk.data()),
                          static_cast<std::streamsize>(n * sizeof(DiffuseSplatRecord)))) {
                return std::unexpected(std::format("Unexpected EOF reading shard '{}'", core::path_to_utf8(path)));
            }
            read_total += n;
            if (on_chunk && !on_chunk(std::span<const DiffuseSplatRecord>(chunk.data(), n))) {
                break;
            }
        }
        return read_total;
    }

    std::expected<std::vector<DiffuseSplatRecord>, std::string> read_gshard_all(
        const std::filesystem::path& path) {
        const auto count_res = probe_gshard_count(path);
        if (!count_res) {
            return std::unexpected(count_res.error());
        }
        std::vector<DiffuseSplatRecord> out;
        out.reserve(static_cast<std::size_t>(*count_res));
        const auto streamed = stream_gshard_records(
            path, 0u, [&](const std::span<const DiffuseSplatRecord> chunk) {
                out.insert(out.end(), chunk.begin(), chunk.end());
                return true;
            });
        if (!streamed) {
            return std::unexpected(streamed.error());
        }
        return out;
    }

    std::expected<std::vector<DiffuseSplatRecord>, std::string> extract_diffuse_splat_records(
        const core::SplatData& splats) {
        const std::size_t n = splats.active_trainable_count();
        if (n == 0u) {
            return std::vector<DiffuseSplatRecord>{};
        }
        auto to_cpu_f32 = [n](const core::Tensor& t) -> core::Tensor {
            core::Tensor view = (t.ndim() > 0 && t.shape()[0] > n) ? t.slice(0, 0, n) : t;
            if (view.device() != core::Device::CPU) {
                view = view.to_pageable_host();
            }
            if (view.dtype() != core::DataType::Float32) {
                view = view.to(core::DataType::Float32);
            }
            return view.contiguous();
        };

        const core::Tensor means = to_cpu_f32(splats.means_raw());
        const core::Tensor sh0 = to_cpu_f32(splats.sh0_raw());
        const core::Tensor scales = to_cpu_f32(splats.scaling_raw());
        const core::Tensor rots = to_cpu_f32(splats.rotation_raw());
        const core::Tensor opacs = to_cpu_f32(splats.opacity_raw());

        core::Tensor deleted_cpu;
        const bool* del_ptr = nullptr;
        if (splats.has_deleted_mask() && splats.deleted().numel() >= n) {
            core::Tensor dview = splats.deleted().numel() > n ? splats.deleted().slice(0, 0, n) : splats.deleted();
            deleted_cpu = (dview.device() == core::Device::CPU ? dview : dview.to_pageable_host())
                              .to(core::DataType::Bool)
                              .contiguous();
            del_ptr = deleted_cpu.ptr<bool>();
        }

        const float* pm = means.ptr<float>();
        const float* pc = sh0.ptr<float>();
        const float* ps = scales.ptr<float>();
        const float* pr = rots.ptr<float>();
        const float* po = opacs.ptr<float>();

        std::vector<DiffuseSplatRecord> out;
        out.reserve(n);
        for (std::size_t i = 0; i < n; ++i) {
            if (del_ptr != nullptr && del_ptr[i]) {
                continue;
            }
            DiffuseSplatRecord r{};
            r.x = pm[i * 3u + 0u];
            r.y = pm[i * 3u + 1u];
            r.z = pm[i * 3u + 2u];
            r.f_dc[0] = pc[i * 3u + 0u];
            r.f_dc[1] = pc[i * 3u + 1u];
            r.f_dc[2] = pc[i * 3u + 2u];
            r.scale[0] = ps[i * 3u + 0u];
            r.scale[1] = ps[i * 3u + 1u];
            r.scale[2] = ps[i * 3u + 2u];
            r.rot[0] = pr[i * 4u + 0u];
            r.rot[1] = pr[i * 4u + 1u];
            r.rot[2] = pr[i * 4u + 2u];
            r.rot[3] = pr[i * 4u + 3u];
            r.opacity = po[i];
            if (!std::isfinite(r.x) || !std::isfinite(r.y) || !std::isfinite(r.z) ||
                !std::isfinite(r.f_dc[0]) || !std::isfinite(r.f_dc[1]) || !std::isfinite(r.f_dc[2]) ||
                !std::isfinite(r.scale[0]) || !std::isfinite(r.scale[1]) || !std::isfinite(r.scale[2]) ||
                !std::isfinite(r.rot[0]) || !std::isfinite(r.rot[1]) || !std::isfinite(r.rot[2]) ||
                !std::isfinite(r.rot[3]) || !std::isfinite(r.opacity)) {
                continue;
            }
            out.push_back(r);
        }
        return out;
    }

    std::expected<core::SplatData, std::string> splat_data_from_diffuse_records(
        const std::span<const DiffuseSplatRecord> records,
        const float scene_scale,
        const core::Device device) {
        const std::size_t n = records.size();
        if (n == 0u) {
            return std::unexpected("Cannot build SplatData from empty DiffuseSplatRecord span");
        }
        auto means = core::Tensor::empty_pageable_host({n, 3u}, core::DataType::Float32);
        auto sh0 = core::Tensor::empty_pageable_host({n, 1u, 3u}, core::DataType::Float32);
        auto scales = core::Tensor::empty_pageable_host({n, 3u}, core::DataType::Float32);
        auto rots = core::Tensor::empty_pageable_host({n, 4u}, core::DataType::Float32);
        auto opacs = core::Tensor::empty_pageable_host({n, 1u}, core::DataType::Float32);

        float* pm = means.ptr<float>();
        float* pc = sh0.ptr<float>();
        float* ps = scales.ptr<float>();
        float* pr = rots.ptr<float>();
        float* po = opacs.ptr<float>();
        for (std::size_t i = 0; i < n; ++i) {
            const auto& r = records[i];
            pm[i * 3u + 0u] = r.x;
            pm[i * 3u + 1u] = r.y;
            pm[i * 3u + 2u] = r.z;
            pc[i * 3u + 0u] = r.f_dc[0];
            pc[i * 3u + 1u] = r.f_dc[1];
            pc[i * 3u + 2u] = r.f_dc[2];
            ps[i * 3u + 0u] = r.scale[0];
            ps[i * 3u + 1u] = r.scale[1];
            ps[i * 3u + 2u] = r.scale[2];
            pr[i * 4u + 0u] = r.rot[0];
            pr[i * 4u + 1u] = r.rot[1];
            pr[i * 4u + 2u] = r.rot[2];
            pr[i * 4u + 3u] = r.rot[3];
            po[i] = r.opacity;
        }

        if (device == core::Device::CUDA) {
            return core::SplatData(
                0,
                means.cuda(),
                sh0.cuda(),
                core::Tensor{},
                scales.cuda(),
                rots.cuda(),
                opacs.cuda(),
                scene_scale > 0.0f ? scene_scale : 1.0f);
        }
        return core::SplatData(
            0,
            std::move(means),
            std::move(sh0),
            core::Tensor{},
            std::move(scales),
            std::move(rots),
            std::move(opacs),
            scene_scale > 0.0f ? scene_scale : 1.0f);
    }

    std::expected<void, std::string> write_tile_shard_manifest_v1_atomic(
        const std::filesystem::path& manifest_path,
        const TileShardManifest& manifest) {
        if (manifest_path.empty() || manifest.tiles.empty() || manifest.version != 1) {
            return std::unexpected("Invalid TileShardManifest arguments");
        }
        if (!is_ordered_bounds(manifest.world_min, manifest.world_max)) {
            return std::unexpected("Manifest world bounds invalid");
        }
        const auto parent_dir = manifest_path.parent_path();
        if (!parent_dir.empty()) {
            std::error_code ec;
            (void)core::native_fs::create_directories(parent_dir, ec);
            if (ec) {
                return std::unexpected(std::format(
                    "Failed creating manifest directory '{}': {}",
                    core::path_to_utf8(parent_dir), ec.message()));
            }
        }
        const std::filesystem::path rel_base = parent_dir.empty() ? std::filesystem::path(".") : parent_dir;

        nlohmann::json root;
        root["version"] = manifest.version;
        root["macro_tile_size_m"] = manifest.macro_tile_size_m;
        root["halo_m"] = manifest.halo_m;
        root["scene_scale"] = static_cast<double>(manifest.scene_scale > 0.0f ? manifest.scene_scale : 1.0f);
        root["world_min"] = {manifest.world_min.x, manifest.world_min.y, manifest.world_min.z};
        root["world_max"] = {manifest.world_max.x, manifest.world_max.y, manifest.world_max.z};
        root["total_core_splats"] = static_cast<std::uint64_t>(manifest.total_core_splats);

        nlohmann::json tiles_json = nlohmann::json::array();
        for (const auto& entry : manifest.tiles) {
            std::string serialized_path;
            if (entry.file_path.is_relative() &&
                is_safe_relative_path(core::path_to_generic_utf8(entry.file_path))) {
                serialized_path = core::path_to_generic_utf8(entry.file_path.lexically_normal());
            } else {
                std::error_code rel_ec;
                std::filesystem::path rel = core::native_fs::relative(entry.file_path, rel_base, rel_ec);
                if (rel_ec || rel.empty()) {
                    rel = entry.file_path.lexically_relative(rel_base);
                }
                const std::string rel_utf8 = core::path_to_generic_utf8(rel);
                if (!rel.empty() && is_safe_relative_path(rel_utf8)) {
                    serialized_path = rel_utf8;
                } else {
                    serialized_path = core::path_to_generic_utf8(entry.file_path);
                }
            }
            nlohmann::json tj;
            tj["id"] = entry.id;
            tj["gx"] = entry.gx;
            tj["gy"] = entry.gy;
            tj["core_min"] = {entry.core_min.x, entry.core_min.y, entry.core_min.z};
            tj["core_max"] = {entry.core_max.x, entry.core_max.y, entry.core_max.z};
            tj["halo_m"] = entry.halo_m;
            tj["total_splats"] = static_cast<std::uint64_t>(entry.total_splats);
            tj["core_splats"] = static_cast<std::uint64_t>(entry.core_splats);
            tj["file_path"] = serialized_path;
            tiles_json.push_back(std::move(tj));
        }
        root["tiles"] = std::move(tiles_json);

        std::string payload = root.dump(2);
        payload.push_back('\n');

        const auto pending = make_atomic_staging_path(manifest_path, ".manifest.pending");
        {
            std::ofstream ofs;
            if (!core::open_file_for_write(pending, std::ios::binary | std::ios::trunc, ofs)) {
                return std::unexpected(std::format(
                    "Cannot open pending manifest '{}'", core::path_to_utf8(pending)));
            }
            ofs.write(payload.data(), static_cast<std::streamsize>(payload.size()));
            ofs.flush();
            if (!ofs) {
                ofs.close();
                remove_file_if_exists(pending);
                return std::unexpected("Failed writing pending manifest");
            }
        }
        if (const auto pub = publish_atomic_file(pending, manifest_path); !pub) {
            remove_file_if_exists(pending);
            return std::unexpected(pub.error());
        }
        return {};
    }

    std::expected<TileShardManifest, std::string> read_tile_shard_manifest_v1(
        const std::filesystem::path& manifest_path) {
        std::ifstream ifs;
        if (!core::open_file_for_read(manifest_path, std::ios::binary, ifs)) {
            return std::unexpected(std::format(
                "Cannot open manifest '{}'", core::path_to_utf8(manifest_path)));
        }
        try {
            const nlohmann::json root = nlohmann::json::parse(ifs);
            if (!root.is_object() ||
                !root.contains("version") || !root.at("version").is_number_integer() ||
                root.at("version").get<int>() != 1 ||
                !root.contains("tiles") || !root.at("tiles").is_array() || root.at("tiles").empty()) {
                return std::unexpected("Unsupported or malformed tile shard manifest");
            }
            if (!root.contains("world_min") || !root.contains("world_max")) {
                return std::unexpected("Missing world bounds in tile shard manifest");
            }

            TileShardManifest out;
            out.version = 1;
            if (root.contains("macro_tile_size_m")) {
                if (!root.at("macro_tile_size_m").is_number()) {
                    return std::unexpected("Invalid macro_tile_size_m in manifest");
                }
                out.macro_tile_size_m = root.at("macro_tile_size_m").get<double>();
                if (!std::isfinite(out.macro_tile_size_m) || out.macro_tile_size_m < 0.0) {
                    return std::unexpected("Invalid macro_tile_size_m value in manifest");
                }
            }
            if (root.contains("halo_m")) {
                if (!root.at("halo_m").is_number()) {
                    return std::unexpected("Invalid halo_m in manifest");
                }
                out.halo_m = root.at("halo_m").get<double>();
                if (!std::isfinite(out.halo_m) || out.halo_m < 0.0) {
                    return std::unexpected("Invalid halo_m value in manifest");
                }
            }
            if (root.contains("scene_scale")) {
                if (!root.at("scene_scale").is_number()) {
                    return std::unexpected("Invalid scene_scale in manifest");
                }
                const double sc = root.at("scene_scale").get<double>();
                if (!std::isfinite(sc) || sc <= 0.0) {
                    return std::unexpected("Invalid scene_scale value in manifest");
                }
                out.scene_scale = static_cast<float>(sc);
            } else {
                out.scene_scale = 1.0f;
            }
            if (root.contains("total_core_splats")) {
                if (!root.at("total_core_splats").is_number_unsigned()) {
                    return std::unexpected("Invalid total_core_splats in manifest");
                }
                out.total_core_splats = root.at("total_core_splats").get<std::size_t>();
            }
            out.base_dir = manifest_path.parent_path();
            if (!parse_dvec3(root.at("world_min"), out.world_min) ||
                !parse_dvec3(root.at("world_max"), out.world_max) ||
                !is_ordered_bounds(out.world_min, out.world_max)) {
                return std::unexpected("Invalid manifest world bounds");
            }
            for (const auto& tj : root.at("tiles")) {
                if (!tj.is_object() ||
                    !tj.contains("id") || !tj.at("id").is_string() ||
                    !tj.contains("core_min") || !tj.contains("core_max") ||
                    !tj.contains("file_path") || !tj.at("file_path").is_string()) {
                    return std::unexpected("Malformed tile entry in manifest");
                }
                TileShardEntry e;
                e.id = tj.at("id").get<std::string>();
                if (tj.contains("gx")) {
                    if (!tj.at("gx").is_number_integer()) {
                        return std::unexpected("Invalid tile gx in manifest");
                    }
                    e.gx = tj.at("gx").get<std::int32_t>();
                }
                if (tj.contains("gy")) {
                    if (!tj.at("gy").is_number_integer()) {
                        return std::unexpected("Invalid tile gy in manifest");
                    }
                    e.gy = tj.at("gy").get<std::int32_t>();
                }
                if (tj.contains("halo_m")) {
                    if (!tj.at("halo_m").is_number()) {
                        return std::unexpected("Invalid tile halo_m in manifest");
                    }
                    e.halo_m = tj.at("halo_m").get<double>();
                    if (!std::isfinite(e.halo_m) || e.halo_m < 0.0) {
                        return std::unexpected("Invalid tile halo_m value in manifest");
                    }
                }
                if (tj.contains("total_splats")) {
                    if (!tj.at("total_splats").is_number_unsigned()) {
                        return std::unexpected("Invalid tile total_splats in manifest");
                    }
                    e.total_splats = tj.at("total_splats").get<std::size_t>();
                }
                if (tj.contains("core_splats")) {
                    if (!tj.at("core_splats").is_number_unsigned()) {
                        return std::unexpected("Invalid tile core_splats in manifest");
                    }
                    e.core_splats = tj.at("core_splats").get<std::size_t>();
                }
                if (e.id.empty() ||
                    !parse_dvec3(tj.at("core_min"), e.core_min) ||
                    !parse_dvec3(tj.at("core_max"), e.core_max) ||
                    !is_ordered_bounds(e.core_min, e.core_max)) {
                    return std::unexpected("Invalid tile entry in manifest");
                }
                const std::string rel = tj.at("file_path").get<std::string>();
                if (rel.empty() || !is_safe_relative_path(rel)) {
                    return std::unexpected("Unsafe or empty tile file_path in manifest");
                }
                e.file_path = out.base_dir / core::utf8_to_path(rel);
                out.tiles.push_back(std::move(e));
            }
            return out;
        } catch (const nlohmann::json::exception& e) {
            return std::unexpected(std::format("Invalid manifest JSON: {}", e.what()));
        }
    }

    std::expected<std::size_t, std::string> stitch_manifest_cores_to_ply_atomic(
        const TileShardManifest& manifest,
        const std::filesystem::path& output_ply_path,
        const std::span<const DiffuseSplatRecord> extra_tail_records,
        const std::stop_token stop) {
        if (output_ply_path.empty() || manifest.tiles.empty()) {
            return std::unexpected("stitch_manifest_cores_to_ply_atomic requires non-empty path and manifest");
        }

        // First pass: validate shard headers and sum exact disjoint Core counts.
        std::vector<std::size_t> core_counts;
        core_counts.reserve(manifest.tiles.size());
        std::size_t total_vertices = extra_tail_records.size();
        for (const auto& entry : manifest.tiles) {
            if (stop.stop_requested()) {
                return std::unexpected("Cancelled while preparing stitched PLY");
            }
            const auto probed = probe_gshard_count(entry.file_path);
            if (!probed) {
                return std::unexpected(probed.error());
            }
            std::size_t take = 0u;
            if (entry.total_splats > 0u) {
                if (entry.core_splats > static_cast<std::size_t>(*probed)) {
                    return std::unexpected(std::format(
                        "Tile '{}' core_splats ({}) exceeds shard record count ({})",
                        entry.id, entry.core_splats, *probed));
                }
                take = entry.core_splats;
            } else if (entry.core_splats == 0u && entry.halo_m == 0.0) {
                take = static_cast<std::size_t>(*probed);
            } else {
                if (entry.core_splats > static_cast<std::size_t>(*probed)) {
                    return std::unexpected(std::format(
                        "Tile '{}' core_splats ({}) exceeds shard record count ({})",
                        entry.id, entry.core_splats, *probed));
                }
                take = entry.core_splats;
            }
            core_counts.push_back(take);
            total_vertices += take;
        }

        if (const auto parent = output_ply_path.parent_path(); !parent.empty()) {
            std::error_code ec;
            (void)core::native_fs::create_directories(parent, ec);
            if (ec) {
                return std::unexpected(std::format(
                    "Failed creating stitched PLY directory '{}': {}",
                    core::path_to_utf8(parent), ec.message()));
            }
        }

        const auto pending = make_atomic_staging_path(output_ply_path, ".ply.pending");
        {
            std::ofstream ofs;
            if (!core::open_file_for_write(pending, std::ios::binary | std::ios::trunc, ofs)) {
                return std::unexpected(std::format(
                    "Cannot open pending stitched PLY '{}'", core::path_to_utf8(pending)));
            }
            // Standard 3DGS SH0 binary_little_endian PLY layout (14 float32 properties = 56 bytes/vertex,
            // matching DiffuseSplatRecord layout except property order: x,y,z, f_dc_0..2, opacity, scale_0..2, rot_0..3).
            const std::string header = std::format(
                "ply\n"
                "format binary_little_endian 1.0\n"
                "element vertex {}\n"
                "property float x\n"
                "property float y\n"
                "property float z\n"
                "property float f_dc_0\n"
                "property float f_dc_1\n"
                "property float f_dc_2\n"
                "property float opacity\n"
                "property float scale_0\n"
                "property float scale_1\n"
                "property float scale_2\n"
                "property float rot_0\n"
                "property float rot_1\n"
                "property float rot_2\n"
                "property float rot_3\n"
                "end_header\n",
                total_vertices);
            ofs.write(header.data(), static_cast<std::streamsize>(header.size()));

            struct PlySh0Vertex {
                float x, y, z;
                float f_dc[3];
                float opacity;
                float scale[3];
                float rot[4];
            };
            static_assert(sizeof(PlySh0Vertex) == 56u);

            std::vector<PlySh0Vertex> out_chunk;
            out_chunk.reserve(kStreamChunkRecords);
            auto emit_records = [&](const std::span<const DiffuseSplatRecord> chunk) -> bool {
                out_chunk.resize(chunk.size());
                for (std::size_t i = 0; i < chunk.size(); ++i) {
                    const auto& s = chunk[i];
                    auto& d = out_chunk[i];
                    d.x = s.x;
                    d.y = s.y;
                    d.z = s.z;
                    d.f_dc[0] = s.f_dc[0];
                    d.f_dc[1] = s.f_dc[1];
                    d.f_dc[2] = s.f_dc[2];
                    d.opacity = s.opacity;
                    d.scale[0] = s.scale[0];
                    d.scale[1] = s.scale[1];
                    d.scale[2] = s.scale[2];
                    d.rot[0] = s.rot[0];
                    d.rot[1] = s.rot[1];
                    d.rot[2] = s.rot[2];
                    d.rot[3] = s.rot[3];
                }
                ofs.write(reinterpret_cast<const char*>(out_chunk.data()),
                          static_cast<std::streamsize>(out_chunk.size() * sizeof(PlySh0Vertex)));
                return static_cast<bool>(ofs);
            };

            for (std::size_t ti = 0; ti < manifest.tiles.size(); ++ti) {
                if (core_counts[ti] == 0u) {
                    continue;
                }
                const auto st = stream_gshard_records(
                    manifest.tiles[ti].file_path, core_counts[ti], emit_records, stop);
                if (!st || !ofs) {
                    ofs.close();
                    remove_file_if_exists(pending);
                    return std::unexpected(st ? "Write failure while stitching PLY" : st.error());
                }
            }
            if (!extra_tail_records.empty()) {
                for (std::size_t off = 0; off < extra_tail_records.size(); off += kStreamChunkRecords) {
                    const std::size_t n = std::min(kStreamChunkRecords, extra_tail_records.size() - off);
                    if (!emit_records(extra_tail_records.subspan(off, n))) {
                        ofs.close();
                        remove_file_if_exists(pending);
                        return std::unexpected("Write failure while appending background tail to PLY");
                    }
                }
            }
            ofs.flush();
            if (!ofs) {
                ofs.close();
                remove_file_if_exists(pending);
                return std::unexpected("Failed flushing stitched PLY");
            }
        }
        if (const auto pub = publish_atomic_file(pending, output_ply_path); !pub) {
            remove_file_if_exists(pending);
            return std::unexpected(pub.error());
        }
        return total_vertices;
    }

} // namespace geosun::splat::io
