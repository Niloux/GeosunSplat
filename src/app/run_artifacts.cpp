/* SPDX-FileCopyrightText: 2026 Geosun. All rights reserved.
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "app/run_artifacts.hpp"

#include "core/error.hpp"
#include "core/logger.hpp"
#include "core/native_fs.hpp"
#include "core/path_utils.hpp"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <Windows.h>
#endif

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <ctime>
#include <format>
#include <fstream>
#include <system_error>

namespace geosun::splat::app {
    namespace {

        namespace fs = geosun::splat::core::native_fs;

        std::string to_lower_ascii(std::string s) {
            for (char& c : s) {
                c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            }
            return s;
        }

        bool is_ascii_digit(const char c) noexcept {
            return c >= '0' && c <= '9';
        }

        bool is_timestamped_run_dirname(const std::string_view name) noexcept {
            // Matches "run_YYYYMMDD_HHMMSS" or "run_YYYYMMDD_HHMMSS_NN"
            if (name.size() < 19 || !name.starts_with("run_")) {
                return false;
            }
            for (size_t i = 4; i < 12; ++i) {
                if (!is_ascii_digit(name[i])) {
                    return false;
                }
            }
            if (name[12] != '_') {
                return false;
            }
            for (size_t i = 13; i < 19; ++i) {
                if (!is_ascii_digit(name[i])) {
                    return false;
                }
            }
            if (name.size() == 19) {
                return true;
            }
            if (name[19] != '_' || name.size() == 20) {
                return false;
            }
            for (size_t i = 20; i < name.size(); ++i) {
                if (!is_ascii_digit(name[i])) {
                    return false;
                }
            }
            return true;
        }

        bool same_path_normalized(const std::filesystem::path& a, const std::filesystem::path& b) {
            if (a.empty() || b.empty()) {
                return false;
            }
            std::error_code ec1, ec2;
            const auto na = fs::weakly_canonical(a, ec1);
            const auto nb = fs::weakly_canonical(b, ec2);
            const std::string sa = geosun::splat::core::path_to_utf8(ec1 ? a.lexically_normal() : na);
            const std::string sb = geosun::splat::core::path_to_utf8(ec2 ? b.lexically_normal() : nb);
#ifdef _WIN32
            return to_lower_ascii(sa) == to_lower_ascii(sb);
#else
            return sa == sb;
#endif
        }

#ifndef GSPLAT_DELIVERY_MODE
        std::expected<void, std::string> write_text_file_atomic(
            const std::filesystem::path& dst_path,
            const std::string_view content) {
            std::error_code ec;
            if (const auto parent = dst_path.parent_path(); !parent.empty()) {
                fs::create_directories(parent, ec);
                if (ec) {
                    return std::unexpected("Failed to create directory: " +
                                           geosun::splat::core::path_to_utf8(parent));
                }
            }
            std::filesystem::path tmp_path = dst_path;
            tmp_path += ".tmp";
            {
                std::ofstream ofs;
                if (!geosun::splat::core::open_file_for_write(
                        tmp_path, std::ios::out | std::ios::binary | std::ios::trunc, ofs)) {
                    return std::unexpected("Failed to open temp file for writing: " +
                                           geosun::splat::core::path_to_utf8(tmp_path));
                }
                ofs.write(content.data(), static_cast<std::streamsize>(content.size()));
                ofs.flush();
                if (!ofs) {
                    return std::unexpected("Failed writing temp file: " +
                                           geosun::splat::core::path_to_utf8(tmp_path));
                }
            }
#ifdef _WIN32
            const auto tmp_native = fs::native_path(tmp_path);
            const auto dst_native = fs::native_path(dst_path);
            if (!MoveFileExW(tmp_native.c_str(), dst_native.c_str(),
                             MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
                const DWORD err = GetLastError();
                fs::remove(tmp_path, ec);
                return std::unexpected("MoveFileExW failed writing '" +
                                       geosun::splat::core::path_to_utf8(dst_path) +
                                       "' (err=" + std::to_string(err) + ")");
            }
#else
            fs::rename(tmp_path, dst_path, ec);
            if (ec) {
                fs::remove(tmp_path, ec);
                return std::unexpected("Failed finalizing file: " +
                                       geosun::splat::core::path_to_utf8(dst_path));
            }
#endif
            return {};
        }

        std::optional<float> read_optional_float(const nlohmann::json& obj, const char* key) {
            if (!obj.contains(key)) {
                return std::nullopt;
            }
            const auto& val = obj[key];
            if (!val.is_number()) {
                return std::nullopt;
            }
            const float f = val.get<float>();
            return std::isfinite(f) ? std::optional<float>(f) : std::nullopt;
        }
#endif

    } // namespace

    std::string RunArtifacts::sanitize_output_stem(std::string stem) {
        if (stem.empty()) {
            return "splats";
        }
        for (char& c : stem) {
            if (c == '\\' || c == '/' || c == ':' || c == '*' ||
                c == '?' || c == '"' || c == '<' || c == '>' || c == '|') {
                c = '_';
            }
        }
        while (!stem.empty() && (stem.back() == ' ' || stem.back() == '.')) {
            stem.pop_back();
        }
        return stem.empty() ? std::string("splats") : stem;
    }

#ifndef GSPLAT_DELIVERY_MODE

    std::expected<void, std::string> RunArtifacts::save_run_config(
        const std::filesystem::path& output_dir,
        const geosun::splat::core::param::TrainingParameters& params) {
        if (output_dir.empty()) {
            return std::unexpected("Output directory is empty");
        }
        std::error_code ec;
        fs::create_directories(output_dir, ec);
        if (ec) {
            return std::unexpected("Failed to create output directory: " +
                                   geosun::splat::core::path_to_utf8(output_dir));
        }
        const auto target = (output_dir.extension() == ".json")
                                ? output_dir
                                : (output_dir / kConfigFileName);
        return geosun::splat::core::param::save_training_parameters_to_json(params, target);
    }

    std::expected<geosun::splat::core::param::TrainingParameters, std::string> RunArtifacts::load_run_config(
        const std::filesystem::path& output_dir,
        const geosun::splat::core::param::TrainingParameters& defaults) {
        if (output_dir.empty()) {
            return std::unexpected("Config path is empty");
        }
        const auto target = (output_dir.extension() == ".json")
                                ? output_dir
                                : (output_dir / kConfigFileName);
        auto loaded = geosun::splat::core::param::read_training_parameters_from_json(target, defaults);
        if (!loaded) {
            return std::unexpected(geosun::splat::format_for_developer(loaded.error()));
        }
        return std::move(*loaded);
    }

    std::vector<std::filesystem::path> RunArtifacts::discover_checkpoints(
        const std::filesystem::path& output_dir) {
        std::vector<std::filesystem::path> candidates;
        if (output_dir.empty()) {
            return candidates;
        }
        std::error_code ec;
        if (!fs::is_directory(output_dir, ec)) {
            return candidates;
        }

        auto add_unique = [&](const std::filesystem::path& p) {
            for (const auto& existing : candidates) {
                if (same_path_normalized(existing, p)) {
                    return;
                }
            }
            candidates.push_back(p);
        };

        const auto default_ckpt = output_dir / kDefaultCheckpointName;
        if (fs::is_regular_file(default_ckpt, ec)) {
            add_unique(default_ckpt);
        }

        auto scan_dir = [&](const std::filesystem::path& scan_path) {
            std::error_code scan_ec;
            if (!fs::is_directory(scan_path, scan_ec)) {
                return;
            }
            std::vector<std::filesystem::path> found;
            for (const auto& entry : fs::directory_iterator(scan_path, scan_ec)) {
                if (scan_ec) {
                    break;
                }
                if (!entry.is_regular_file(scan_ec)) {
                    continue;
                }
                const auto ext = to_lower_ascii(
                    geosun::splat::core::path_to_utf8(entry.path().extension()));
                if (ext == ".resume") {
                    found.push_back(entry.path());
                }
            }
            std::sort(found.begin(), found.end(), [](const auto& a, const auto& b) {
                const auto ha = geosun::splat::core::load_checkpoint_header(a);
                const auto hb = geosun::splat::core::load_checkpoint_header(b);
                if (ha.has_value() != hb.has_value()) {
                    return ha.has_value();
                }
                if (ha.has_value() && ha->iteration != hb->iteration) {
                    return ha->iteration > hb->iteration;
                }
                std::error_code ta_ec, tb_ec;
                const auto ta = fs::last_write_time(a, ta_ec);
                const auto tb = fs::last_write_time(b, tb_ec);
                if (!ta_ec && !tb_ec && ta != tb) {
                    return ta > tb;
                }
                return geosun::splat::core::path_to_utf8(a) > geosun::splat::core::path_to_utf8(b);
            });
            for (const auto& p : found) {
                add_unique(p);
            }
        };

        scan_dir(output_dir / "checkpoints");
        scan_dir(output_dir);
        return candidates;
    }

    CheckpointPeekInfo RunArtifacts::peek_run_checkpoint(
        const std::filesystem::path& path_or_output_dir) {
        CheckpointPeekInfo info{};
        if (path_or_output_dir.empty()) {
            info.error = "Checkpoint path is empty";
            return info;
        }
        std::error_code ec;
        std::filesystem::path target = path_or_output_dir;
        if (fs::is_directory(path_or_output_dir, ec)) {
            const auto candidates = discover_checkpoints(path_or_output_dir);
            if (candidates.empty()) {
                info.path = path_or_output_dir / kDefaultCheckpointName;
                info.error = "No .resume checkpoint found in output directory";
                return info;
            }
            target = candidates.front();
        }
        info.path = target;
        if (!fs::is_regular_file(target, ec)) {
            info.error = "Checkpoint file does not exist: " +
                         geosun::splat::core::path_to_utf8(target);
            return info;
        }
        const auto file_size = fs::file_size(target, ec);
        if (ec) {
            info.error = "Failed to stat checkpoint: " + ec.message();
            return info;
        }
        info.file_size_bytes = static_cast<uint64_t>(file_size);

        const auto hdr = geosun::splat::core::load_checkpoint_header(target);
        if (!hdr) {
            info.error = hdr.error();
            return info;
        }
        info.valid = true;
        info.version = hdr->version;
        info.iteration = hdr->iteration;
        info.num_gaussians = hdr->num_gaussians;
        info.sh_degree = hdr->sh_degree;
        info.flags = hdr->flags;
        return info;
    }

    EvalHistoryRecord RunArtifacts::make_history_record(
        const geosun::splat::training::EvalMetrics& metrics,
        const std::string_view status) {
        return EvalHistoryRecord{
            .iter = metrics.iteration,
            .psnr = metrics.psnr,
            .ssim = metrics.ssim,
            .lpips = metrics.lpips,
            .flip = metrics.flip,
            .psnr_aligned = metrics.psnr_aligned,
            .ssim_aligned = metrics.ssim_aligned,
            .lpips_aligned = metrics.lpips_aligned,
            .psnr_photo_aligned = metrics.psnr_photo_aligned,
            .solid255_alpha_lt05_frac = metrics.solid255_alpha_lt05_frac,
            .depth_absrel = metrics.depth_absrel,
            .normal_angle_deg = metrics.normal_angle_deg,
            .num_gaussians = metrics.num_gaussians,
            .status = std::string(status),
        };
    }

    std::expected<void, std::string> RunArtifacts::save_eval_summary(
        const std::filesystem::path& output_dir,
        const geosun::splat::training::EvalMetrics& metrics,
        const std::vector<EvalHistoryRecord>* history,
        const std::string_view status,
        const double train_seconds,
        const float last_loss) {
        if (output_dir.empty()) {
            return std::unexpected("Output directory is empty");
        }
        nlohmann::json ev_json = geosun::splat::training::eval_metrics_to_summary_json(metrics);
        if (!status.empty()) {
            ev_json["status"] = status;
        }
        if (train_seconds > 0.0 && std::isfinite(train_seconds)) {
            ev_json["train_seconds"] = train_seconds;
        }
        if (std::isfinite(last_loss) && last_loss != 0.0f) {
            ev_json["last_loss"] = last_loss;
        }
        if (history != nullptr && !history->empty()) {
            nlohmann::json hist_arr = nlohmann::json::array();
            for (const auto& h : *history) {
                nlohmann::json item = {
                    {"iter", h.iter},
                    {"psnr", h.psnr},
                    {"ssim", h.ssim},
                    {"num_gaussians", h.num_gaussians},
                };
                if (h.lpips.has_value() && std::isfinite(*h.lpips)) {
                    item["lpips"] = *h.lpips;
                }
                if (h.flip.has_value() && std::isfinite(*h.flip)) {
                    item["flip"] = *h.flip;
                }
                if (h.psnr_aligned.has_value() && std::isfinite(*h.psnr_aligned)) {
                    item["psnr_aligned"] = *h.psnr_aligned;
                }
                if (h.ssim_aligned.has_value() && std::isfinite(*h.ssim_aligned)) {
                    item["ssim_aligned"] = *h.ssim_aligned;
                }
                if (h.lpips_aligned.has_value() && std::isfinite(*h.lpips_aligned)) {
                    item["lpips_aligned"] = *h.lpips_aligned;
                }
                if (h.psnr_photo_aligned.has_value() && std::isfinite(*h.psnr_photo_aligned)) {
                    item["psnr_photo_aligned"] = *h.psnr_photo_aligned;
                }
                if (h.solid255_alpha_lt05_frac.has_value() && std::isfinite(*h.solid255_alpha_lt05_frac)) {
                    item["solid255_alpha_lt05_frac"] = *h.solid255_alpha_lt05_frac;
                }
                if (h.depth_absrel.has_value() && std::isfinite(*h.depth_absrel)) {
                    item["depth_absrel"] = *h.depth_absrel;
                }
                if (h.normal_angle_deg.has_value() && std::isfinite(*h.normal_angle_deg)) {
                    item["normal_angle_deg"] = *h.normal_angle_deg;
                }
                if (!h.status.empty()) {
                    item["status"] = h.status;
                }
                hist_arr.push_back(std::move(item));
            }
            ev_json["history"] = std::move(hist_arr);
        } else {
            ev_json["history"] = nlohmann::json::array();
        }
        const auto dst = (output_dir.extension() == ".json")
                             ? output_dir
                             : (output_dir / kEvalSummaryFileName);
        return write_text_file_atomic(
            dst, ev_json.dump(2, ' ', false, nlohmann::json::error_handler_t::replace) + "\n");
    }

    std::vector<EvalHistoryRecord> RunArtifacts::load_eval_history(
        const std::filesystem::path& output_dir_or_json_path,
        const int max_iter_inclusive,
        std::string* warning_out) {
        std::vector<EvalHistoryRecord> out;
        if (output_dir_or_json_path.empty()) {
            return out;
        }
        std::error_code ec;
        const auto target = fs::is_directory(output_dir_or_json_path, ec)
                                ? (output_dir_or_json_path / kEvalSummaryFileName)
                                : output_dir_or_json_path;
        if (!fs::is_regular_file(target, ec)) {
            return out;
        }
        try {
            std::ifstream ifs;
            if (!geosun::splat::core::open_file_for_read(target, std::ios::in | std::ios::binary, ifs)) {
                if (warning_out) {
                    *warning_out = "Unable to open eval_summary.json";
                }
                return out;
            }
            const auto j = nlohmann::json::parse(ifs, nullptr, false);
            if (j.is_discarded() || !j.is_object()) {
                if (warning_out) {
                    *warning_out = "Existing eval_summary.json is malformed; starting fresh eval history";
                }
                return out;
            }

            auto parse_item = [&](const nlohmann::json& item, const int iter_val) {
                if (iter_val <= 0 || iter_val > max_iter_inclusive) {
                    return;
                }
                const auto psnr_opt = read_optional_float(item, "psnr");
                const auto legacy_psnr_opt = read_optional_float(item, "mean_psnr");
                const auto chosen_psnr = psnr_opt ? psnr_opt : legacy_psnr_opt;
                if (!chosen_psnr.has_value()) {
                    return;
                }
                EvalHistoryRecord rec{};
                rec.iter = iter_val;
                rec.psnr = *chosen_psnr;
                rec.ssim = read_optional_float(item, "ssim")
                               .value_or(read_optional_float(item, "mean_ssim").value_or(0.0f));
                rec.lpips = read_optional_float(item, "lpips");
                if (!rec.lpips) {
                    rec.lpips = read_optional_float(item, "mean_lpips");
                }
                rec.flip = read_optional_float(item, "flip");
                if (!rec.flip) {
                    rec.flip = read_optional_float(item, "mean_flip");
                }
                rec.psnr_aligned = read_optional_float(item, "psnr_aligned");
                rec.ssim_aligned = read_optional_float(item, "ssim_aligned");
                rec.lpips_aligned = read_optional_float(item, "lpips_aligned");
                rec.psnr_photo_aligned = read_optional_float(item, "psnr_photo_aligned");
                rec.solid255_alpha_lt05_frac = read_optional_float(item, "solid255_alpha_lt05_frac");
                rec.depth_absrel = read_optional_float(item, "depth_absrel");
                rec.normal_angle_deg = read_optional_float(item, "normal_angle_deg");
                if (item.contains("num_gaussians") && item["num_gaussians"].is_number_integer()) {
                    rec.num_gaussians = item["num_gaussians"].get<int>();
                }
                if (item.contains("status") && item["status"].is_string()) {
                    rec.status = item["status"].get<std::string>();
                }
                out.push_back(std::move(rec));
            };

            if (j.contains("history") && j["history"].is_array() && !j["history"].empty()) {
                for (const auto& item : j["history"]) {
                    if (!item.is_object()) {
                        continue;
                    }
                    int iter_val = 0;
                    if (item.contains("iter") && item["iter"].is_number_integer()) {
                        iter_val = item["iter"].get<int>();
                    } else if (item.contains("iteration") && item["iteration"].is_number_integer()) {
                        iter_val = item["iteration"].get<int>();
                    } else {
                        continue;
                    }
                    parse_item(item, iter_val);
                }
            } else if (j.contains("iteration") && j["iteration"].is_number_integer()) {
                parse_item(j, j["iteration"].get<int>());
            } else if (j.contains("iterations") && j["iterations"].is_number_integer()) {
                parse_item(j, j["iterations"].get<int>());
            }

            std::stable_sort(out.begin(), out.end(), [](const EvalHistoryRecord& a, const EvalHistoryRecord& b) {
                return a.iter < b.iter;
            });
        } catch (const std::exception& ex) {
            out.clear();
            if (warning_out) {
                *warning_out = std::string("Failed reading existing eval_summary.json: ") + ex.what();
            }
        }
        return out;
    }

    std::vector<LossHistoryRecord> RunArtifacts::load_loss_history(
        const std::filesystem::path& output_dir_or_jsonl_path,
        const int max_iter_inclusive,
        std::string* warning_out) {
        std::vector<LossHistoryRecord> out;
        if (output_dir_or_jsonl_path.empty()) {
            return out;
        }
        std::error_code ec;
        const auto target = fs::is_directory(output_dir_or_jsonl_path, ec)
                                ? (output_dir_or_jsonl_path / kTrainDiagnosticsFileName)
                                : output_dir_or_jsonl_path;
        if (!fs::is_regular_file(target, ec)) {
            return out;
        }
        try {
            std::ifstream ifs;
            if (!geosun::splat::core::open_file_for_read(target, std::ios::in | std::ios::binary, ifs)) {
                if (warning_out) {
                    *warning_out = "Unable to open train_diagnostics.jsonl";
                }
                return out;
            }
            size_t bad_lines = 0;
            std::string line;
            while (std::getline(ifs, line)) {
                while (!line.empty() && (line.back() == '\r' || line.back() == '\n' || line.back() == ' ' || line.back() == '\t')) {
                    line.pop_back();
                }
                if (line.empty()) {
                    continue;
                }
                const auto j = nlohmann::json::parse(line, nullptr, false);
                if (j.is_discarded() || !j.is_object()) {
                    ++bad_lines;
                    continue;
                }
                if (!j.contains("iter") || !j["iter"].is_number_integer()) {
                    continue;
                }
                const int iter_val = j["iter"].get<int>();
                if (iter_val <= 0 || iter_val > max_iter_inclusive) {
                    continue;
                }
                if (j.contains("samples") && j["samples"].is_number_integer() && j["samples"].get<int>() <= 0) {
                    continue;
                }
                const auto total_opt = read_optional_float(j, "loss");
                if (!total_opt.has_value()) {
                    continue;
                }
                const float other_reg =
                    read_optional_float(j, "scale_reg").value_or(0.0f) +
                    read_optional_float(j, "erank_reg").value_or(0.0f) +
                    read_optional_float(j, "dc_reg").value_or(0.0f) +
                    read_optional_float(j, "opacity_reg").value_or(0.0f) +
                    read_optional_float(j, "ppisp_reg").value_or(0.0f);
                int64_t splats = 0;
                if (j.contains("active_splats") && j["active_splats"].is_number_integer()) {
                    splats = std::max<int64_t>(0, j["active_splats"].get<int64_t>());
                }
                LossHistoryRecord rec{
                    .iter = iter_val,
                    .total = *total_opt,
                    .photo = read_optional_float(j, "photo").value_or(0.0f),
                    .grad_res = read_optional_float(j, "grad_res").value_or(0.0f),
                    .depth = read_optional_float(j, "depth").value_or(0.0f),
                    .mask_reg = read_optional_float(j, "mask_reg").value_or(0.0f),
                    .normal = read_optional_float(j, "normal").value_or(0.0f),
                    .tv_reg = read_optional_float(j, "tv_reg").value_or(0.0f),
                    .color_var = read_optional_float(j, "color_var").value_or(0.0f),
                    .other_reg = other_reg,
                    .active_splats = splats,
                };
                out.push_back(rec);
            }
            if (bad_lines > 0 && warning_out) {
                *warning_out = std::format("Skipped {} malformed line(s) in train_diagnostics.jsonl", bad_lines);
            }
            // Keep the latest entry for any duplicate iteration (e.g., restarted run appending to same log)
            // while sorting ascending by iteration.
            std::stable_sort(out.begin(), out.end(), [](const LossHistoryRecord& a, const LossHistoryRecord& b) {
                return a.iter < b.iter;
            });
            std::vector<LossHistoryRecord> dedup;
            dedup.reserve(out.size());
            for (const auto& rec : out) {
                if (!dedup.empty() && dedup.back().iter == rec.iter) {
                    dedup.back() = rec;
                } else {
                    dedup.push_back(rec);
                }
            }
            out = std::move(dedup);
        } catch (const std::exception& ex) {
            out.clear();
            if (warning_out) {
                *warning_out = std::string("Failed reading train_diagnostics.jsonl: ") + ex.what();
            }
        }
        return out;
    }

    std::expected<void, std::string> RunArtifacts::append_metrics_csv(
        const std::filesystem::path& output_dir,
        const geosun::splat::training::EvalMetrics& metrics,
        const bool include_aligned_columns) {
        if (output_dir.empty()) {
            return std::unexpected("Output directory is empty");
        }
        std::error_code ec;
        fs::create_directories(output_dir, ec);
        if (ec) {
            return std::unexpected("Failed to create output directory: " +
                                   geosun::splat::core::path_to_utf8(output_dir));
        }
        const auto csv_path = output_dir / kMetricsCsvFileName;
        bool write_header = !fs::exists(csv_path, ec);
        bool aligned = include_aligned_columns;
        if (!write_header) {
            std::ifstream ifs;
            std::string header;
            if (geosun::splat::core::open_file_for_read(csv_path, std::ios::in | std::ios::binary, ifs) &&
                std::getline(ifs, header)) {
                if (!header.empty() && header.back() == '\r') {
                    header.pop_back();
                }
                aligned = (header == geosun::splat::training::EvalMetrics::to_csv_header(true));
            }
        }
        std::ofstream ofs;
        if (!geosun::splat::core::open_file_for_write(
                csv_path, std::ios::out | std::ios::app | std::ios::binary, ofs)) {
            return std::unexpected("Failed to open metrics.csv for append: " +
                                   geosun::splat::core::path_to_utf8(csv_path));
        }
        if (write_header) {
            ofs << geosun::splat::training::EvalMetrics::to_csv_header(aligned) << '\n';
        }
        ofs << metrics.to_csv_row(aligned) << '\n';
        ofs.flush();
        if (!ofs) {
            return std::unexpected("Failed writing metrics.csv: " +
                                   geosun::splat::core::path_to_utf8(csv_path));
        }
        return {};
    }

    std::expected<std::filesystem::path, std::string> RunArtifacts::attach_run_log(
        const std::filesystem::path& output_dir,
        const bool truncate) {
        if (output_dir.empty()) {
            return std::unexpected("Output directory is empty");
        }
        const auto log_path = output_dir / kRunLogFileName;
        std::string err;
        if (!geosun::splat::core::Logger::get().attach_file(log_path, truncate, &err)) {
            return std::unexpected(err.empty() ? "Failed to attach run log file" : err);
        }
        return log_path;
    }

    void RunArtifacts::detach_run_log() {
        auto& logger = geosun::splat::core::Logger::get();
        logger.flush();
        logger.detach_file();
    }

    OutputDirInspection RunArtifacts::inspect_output_dir(
        const std::filesystem::path& dir,
        const std::optional<geosun::splat::training::partition::PartitionFingerprints>& partition_fps) {
        OutputDirInspection out{};
        if (dir.empty()) {
            return out;
        }
        std::error_code ec;
        if (!fs::is_directory(dir, ec)) {
            return out;
        }
        out.dir_exists = true;
        out.has_log = fs::is_regular_file(dir / kRunLogFileName, ec);
        out.has_config = fs::is_regular_file(dir / kConfigFileName, ec);
        out.has_eval = fs::is_regular_file(dir / kEvalSummaryFileName, ec);
        out.has_metrics_csv = fs::is_regular_file(dir / kMetricsCsvFileName, ec);

        out.checkpoint_candidates = discover_checkpoints(dir);
        if (!out.checkpoint_candidates.empty()) {
            out.has_checkpoint = true;
            out.checkpoint_path = out.checkpoint_candidates.front();
            auto peek = peek_run_checkpoint(out.checkpoint_path);
            if (peek.valid) {
                out.checkpoint_info = std::move(peek);
            } else {
                out.checkpoint_error = peek.error;
            }
        }

        for (const auto& entry : fs::directory_iterator(dir, ec)) {
            if (ec) {
                break;
            }
            if (!entry.is_regular_file(ec)) {
                continue;
            }
            const auto ext = to_lower_ascii(
                geosun::splat::core::path_to_utf8(entry.path().extension()));
            if (ext == ".ply" || ext == ".sog" || ext == ".rad") {
                out.has_models = true;
                break;
            }
        }

        out.partition_info =
            geosun::splat::training::partition::inspect_partition_state_dir(dir, partition_fps);
        out.has_partition_artifacts = out.partition_info.has_partition_state;

        out.has_any_artifacts = out.has_log || out.has_config || out.has_eval ||
                                out.has_metrics_csv || out.has_checkpoint || out.has_models ||
                                out.has_partition_artifacts;
        return out;
    }

    std::filesystem::path RunArtifacts::make_timestamped_run_dir(const std::filesystem::path& base_dir) {
        std::filesystem::path parent = base_dir;
        const std::string leaf = geosun::splat::core::path_to_utf8(base_dir.filename());
        if (is_timestamped_run_dirname(leaf) && base_dir.has_parent_path()) {
            parent = base_dir.parent_path();
        }
        const auto now = std::chrono::system_clock::now();
        const std::time_t tt = std::chrono::system_clock::to_time_t(now);
        std::tm tm{};
#ifdef _WIN32
        localtime_s(&tm, &tt);
#else
        localtime_r(&tt, &tm);
#endif
        const std::string stamp = std::format(
            "run_{:04d}{:02d}{:02d}_{:02d}{:02d}{:02d}",
            tm.tm_year + 1900, tm.tm_mon + 1, tm.tm_mday,
            tm.tm_hour, tm.tm_min, tm.tm_sec);
        std::error_code ec;
        std::filesystem::path candidate = parent / stamp;
        if (!fs::exists(candidate, ec)) {
            return candidate;
        }
        for (int suffix = 1; suffix < 1000; ++suffix) {
            candidate = parent / std::format("{}_{:02d}", stamp, suffix);
            if (!fs::exists(candidate, ec)) {
                return candidate;
            }
        }
        return parent / std::format("{}_{}", stamp, static_cast<long long>(tt));
    }

    std::expected<void, std::string> RunArtifacts::clean_run_artifacts_for_overwrite(
        const std::filesystem::path& dir,
        const std::string_view stem,
        const std::filesystem::path& preserve_checkpoint,
        const bool cleanup_partition_artifacts) {
        if (dir.empty()) {
            return {};
        }
        std::error_code ec;
        if (!fs::is_directory(dir, ec)) {
            return {};
        }
        const std::string clean_stem = sanitize_output_stem(std::string(stem));
        std::vector<std::filesystem::path> fixed_files = {
            dir / kRunLogFileName,
            dir / kTrainDiagnosticsFileName,
            dir / kConfigFileName,
            dir / kEvalSummaryFileName,
            dir / kMetricsCsvFileName,
            dir / kDefaultCheckpointName,
            dir / (clean_stem + ".ply"),
            dir / (clean_stem + ".sog"),
            dir / (clean_stem + "_with_bg.ply"),
            dir / (clean_stem + "_with_bg.sog"),
            dir / (clean_stem + "_with_background.ply"),
            dir / (clean_stem + "_fg.ply"),
            dir / (clean_stem + "_fg.sog"),
        };
        if (cleanup_partition_artifacts) {
            fixed_files.push_back(dir / "tiles_manifest.json");
            fixed_files.push_back(dir / (clean_stem + ".rad"));
            fixed_files.push_back(dir / (clean_stem + ".rad.meta"));
        }
        for (const auto& p : fixed_files) {
            if (!preserve_checkpoint.empty() && same_path_normalized(p, preserve_checkpoint)) {
                continue;
            }
            if (fs::is_regular_file(p, ec)) {
                fs::remove(p, ec);
                if (ec) {
                    return std::unexpected("Failed removing existing artifact '" +
                                           geosun::splat::core::path_to_utf8(p) +
                                           "': " + ec.message());
                }
            }
        }
        if (cleanup_partition_artifacts) {
            for (const char* sub : {"partition_state", "shards"}) {
                const auto sub_dir = dir / sub;
                if (fs::exists(sub_dir, ec)) {
                    fs::remove_all(sub_dir, ec);
                    if (ec) {
                        return std::unexpected("Failed removing existing partition directory '" +
                                               geosun::splat::core::path_to_utf8(sub_dir) +
                                               "': " + ec.message());
                    }
                }
            }
        }
        return {};
    }

#endif // GSPLAT_DELIVERY_MODE

} // namespace geosun::splat::app
