/* Copyright (c) 2026 Geosun. All rights reserved. */

#include "app/run_artifacts.hpp"

#include "base/cuda_check.hpp"
#include "base/log.hpp"
#include "base/platform.hpp"
#include "engine/trainer.hpp"
#include "io/ply_io.hpp"
#include "io/sog_io.hpp"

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
#include <cstdio>
#include <ctime>
#include <format>
#include <fstream>
#include <system_error>

namespace geosun::splat::app {
namespace {

std::string to_lower_ascii(std::string s) {
  for (char& c : s) {
    c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  }
  return s;
}

bool is_ascii_digit(char c) noexcept {
  return c >= '0' && c <= '9';
}

bool is_timestamped_run_dirname(std::string_view name) noexcept {
  // Matches "run_YYYYMMDD_HHMMSS" or "run_YYYYMMDD_HHMMSS_NN"
  if (name.size() < 19 || !name.starts_with("run_")) return false;
  for (size_t i = 4; i < 12; ++i) {
    if (!is_ascii_digit(name[i])) return false;
  }
  if (name[12] != '_') return false;
  for (size_t i = 13; i < 19; ++i) {
    if (!is_ascii_digit(name[i])) return false;
  }
  if (name.size() == 19) return true;
  if (name[19] != '_' || name.size() == 20) return false;
  for (size_t i = 20; i < name.size(); ++i) {
    if (!is_ascii_digit(name[i])) return false;
  }
  return true;
}

bool same_path_normalized(const std::filesystem::path& a, const std::filesystem::path& b) {
  if (a.empty() || b.empty()) return false;
  std::error_code ec1, ec2;
  const auto na = std::filesystem::weakly_canonical(a, ec1);
  const auto nb = std::filesystem::weakly_canonical(b, ec2);
  const std::string sa = path_to_utf8(ec1 ? a.lexically_normal() : na);
  const std::string sb = path_to_utf8(ec2 ? b.lexically_normal() : nb);
#ifdef _WIN32
  return to_lower_ascii(sa) == to_lower_ascii(sb);
#else
  return sa == sb;
#endif
}

Status write_text_file_atomic(const std::filesystem::path& dst_path, std::string_view content) {
  std::error_code ec;
  if (const auto parent = dst_path.parent_path(); !parent.empty()) {
    std::filesystem::create_directories(parent, ec);
    if (ec) {
      return make_error("Failed to create directory: " + path_to_utf8(parent));
    }
  }
  std::filesystem::path tmp_path = dst_path;
  tmp_path += ".tmp";
  {
    std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
    if (!ofs) {
      return make_error("Failed to open temp file for writing: " + path_to_utf8(tmp_path));
    }
    ofs.write(content.data(), static_cast<std::streamsize>(content.size()));
    ofs.flush();
    if (!ofs) {
      return make_error("Failed writing temp file: " + path_to_utf8(tmp_path));
    }
  }
#ifdef _WIN32
  if (!MoveFileExW(tmp_path.c_str(), dst_path.c_str(),
                   MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
    const DWORD err = GetLastError();
    std::filesystem::remove(tmp_path, ec);
    return make_error("MoveFileExW failed writing '" + path_to_utf8(dst_path) +
                      "' (err=" + std::to_string(err) + ")");
  }
#else
  std::filesystem::rename(tmp_path, dst_path, ec);
  if (ec) {
    std::filesystem::remove(tmp_path, ec);
    return make_error("Failed finalizing file: " + path_to_utf8(dst_path));
  }
#endif
  return {};
}

}  // namespace

std::string sanitize_output_stem(std::string stem) {
  if (stem.empty()) return "splats";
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

const char* export_format_name(ExportFormat fmt) noexcept {
  return (fmt == ExportFormat::SOG) ? "sog" : "ply";
}

void log_eval_summary(std::string_view prefix, const EvalSummary& ev) {
  std::string line1 = std::format(
      "{}: views={}, {} PSNR={:.4f} dB, SSIM={:.4f}, L1={:.4f}, bias={:+.4f}",
      prefix, ev.num_views, ev.used_ppisp_eval ? "Diffuse(PPISP)" : "Diffuse",
      ev.mean_psnr, ev.mean_ssim, ev.mean_l1, ev.mean_bias);
  if (ev.mean_full_psnr > 0.0f) {
    line1 += std::format(" | Full PSNR={:.4f} dB, SSIM={:.4f}, bias={:+.4f}",
                         ev.mean_full_psnr, ev.mean_full_ssim, ev.mean_full_bias);
  }
  line1 += std::format(" | Raw PSNR={:.4f} dB, PhotoAligned={:.4f} dB",
                       ev.mean_raw_psnr, ev.mean_psnr_photo_aligned);
  if (ev.num_flip_views > 0) {
    line1 += std::format(" | FLIP={:.4f} (p95={:.4f})", ev.mean_flip, ev.mean_flip_p95);
  }
  if (ev.num_perceptual_views > 0) {
    line1 += std::format(" | LPIPS={:.4f}, DISTS={:.4f}", ev.mean_lpips, ev.mean_dists);
  }
  log::info("{}", line1);

  if (ev.num_alpha_views > 0 || ev.num_depth_views > 0) {
    std::string line2 = std::format("{} [Geom/Alpha]:", prefix);
    if (ev.num_alpha_views > 0) {
      line2 += std::format(" Alpha={:.4f}, Hole<0.95={:.2f}%, Hole<0.50={:.2f}%",
                           ev.mean_alpha, ev.mean_hole_ratio_95 * 100.0f, ev.mean_hole_ratio_50 * 100.0f);
    }
    if (ev.num_depth_views > 0) {
      line2 += std::format(" | Depth(n={}) MAE={:.4f} m, AbsRel={:.4f}, RMSE={:.4f} m, FloaterGap={:.4f} m",
                           ev.num_depth_views, ev.mean_depth_mae_m, ev.mean_depth_absrel,
                           ev.mean_depth_rmse_m, ev.mean_depth_floater_gap_m);
    }
    log::info("{}", line2);
  }
}

Result<std::vector<ExportedArtifactInfo>> export_model_artifacts(
    const std::filesystem::path& output_dir,
    std::string_view stem_in,
    const std::vector<ExportFormat>& formats,
    bool export_background_variants,
    bool strip_sb_on_ply,
    const GaussianModel& model,
    const SkyboxSH* skybox) {
  std::error_code dir_ec;
  std::filesystem::create_directories(output_dir, dir_ec);
  if (dir_ec) {
    return make_error("Failed to create output directory: " + path_to_utf8(output_dir));
  }

  const std::string stem = sanitize_output_stem(std::string(stem_in));
  const bool has_background = (skybox != nullptr && !skybox->locked_closed_black);
  const uint64_t fg_count = static_cast<uint64_t>(model.active_count());
  const uint64_t bg_shell_count = has_background ? uint64_t{32 * 64} : uint64_t{0};
  const uint64_t bg_count = fg_count + bg_shell_count;

  std::vector<ExportedArtifactInfo> exported;
  for (const ExportFormat fmt : formats) {
    const std::string ext = (fmt == ExportFormat::SOG) ? ".sog" : ".ply";
    const std::filesystem::path fg_path = output_dir / utf8_to_path(stem + ext);
    Status exp_st = (fmt == ExportFormat::SOG)
                        ? write_sog(fg_path, model)
                        : write_splat_ply(fg_path, model, strip_sb_on_ply);
    if (!exp_st) {
      return make_error("Export failed (" + path_to_utf8(fg_path) + "): " + exp_st.error());
    }
    exported.push_back(ExportedArtifactInfo{
        .format = fmt,
        .with_background = false,
        .path = fg_path,
        .gaussians = fg_count,
    });

    if (export_background_variants && has_background) {
      const std::filesystem::path bg_path =
          output_dir / utf8_to_path(stem + "_with_background" + ext);
      Status bg_st = (fmt == ExportFormat::SOG)
                         ? write_sog_with_background(bg_path, model, *skybox)
                         : write_splat_ply_with_background(bg_path, model, *skybox);
      if (!bg_st) {
        return make_error("Background export failed (" + path_to_utf8(bg_path) + "): " + bg_st.error());
      }
      exported.push_back(ExportedArtifactInfo{
          .format = fmt,
          .with_background = true,
          .path = bg_path,
          .gaussians = bg_count,
      });
    }
  }
  return exported;
}

#ifndef GSPLAT_DELIVERY_MODE

OutputDirInspection inspect_output_dir(const std::filesystem::path& dir) {
  OutputDirInspection out{};
  if (dir.empty()) return out;

  std::error_code ec;
  if (!std::filesystem::exists(dir, ec) || !std::filesystem::is_directory(dir, ec)) {
    return out;
  }
  out.dir_exists = true;

  for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
    if (ec) break;
    std::error_code file_ec;
    if (!entry.is_regular_file(file_ec)) continue;
    const std::string fname = to_lower_ascii(path_to_utf8(entry.path().filename()));
    const std::string ext = to_lower_ascii(path_to_utf8(entry.path().extension()));
    if (fname == "train.log") {
      out.has_log = true;
    } else if (fname == "train_config.json") {
      out.has_config = true;
    } else if (fname == "eval_summary.json") {
      out.has_eval = true;
    } else if (fname == "checkpoint.gsckpt") {
      out.has_checkpoint = true;
      out.checkpoint_path = entry.path();
    } else if (ext == ".ply" || ext == ".sog") {
      out.has_models = true;
    }
  }

  if (out.has_checkpoint && !out.checkpoint_path.empty()) {
    auto info = peek_checkpoint_info(out.checkpoint_path);
    if (info) {
      out.checkpoint_info = std::move(*info);
    } else {
      out.checkpoint_error = info.error();
    }
  }

  out.has_any_artifacts =
      out.has_log || out.has_config || out.has_eval || out.has_checkpoint || out.has_models;
  return out;
}

std::filesystem::path make_timestamped_run_dir(const std::filesystem::path& base_dir) {
  std::filesystem::path root = base_dir;
  // Strip trailing separator if any so filename() returns the leaf directory name.
  if (!root.empty() && root.filename().empty()) {
    root = root.parent_path();
  }
  if (!root.empty()) {
    const std::string leaf = path_to_utf8(root.filename());
    if (is_timestamped_run_dirname(leaf) && root.has_parent_path()) {
      root = root.parent_path();
    }
  }

  const auto now = std::chrono::system_clock::now();
  const auto tt = std::chrono::system_clock::to_time_t(now);
  std::tm tm_now{};
#ifdef _WIN32
  localtime_s(&tm_now, &tt);
#else
  localtime_r(&tt, &tm_now);
#endif
  char ts_buf[32]{};
  std::snprintf(ts_buf, sizeof(ts_buf), "run_%04d%02d%02d_%02d%02d%02d",
                tm_now.tm_year + 1900, tm_now.tm_mon + 1, tm_now.tm_mday,
                tm_now.tm_hour, tm_now.tm_min, tm_now.tm_sec);

  std::error_code ec;
  std::filesystem::path cand = root / utf8_to_path(ts_buf);
  if (!std::filesystem::exists(cand, ec)) {
    return cand;
  }
  for (int suffix = 1; suffix <= 999; ++suffix) {
    const std::string name = std::format("{}_{:02d}", ts_buf, suffix);
    cand = root / utf8_to_path(name);
    if (!std::filesystem::exists(cand, ec)) {
      return cand;
    }
  }
  return root / utf8_to_path(std::string(ts_buf) + "_next");
}

Status clean_run_artifacts_for_overwrite(
    const std::filesystem::path& dir,
    std::string_view stem_in,
    const std::filesystem::path& preserve_checkpoint) {
  if (dir.empty()) return {};
  std::error_code ec;
  if (!std::filesystem::exists(dir, ec) || !std::filesystem::is_directory(dir, ec)) {
    return {};
  }

  const std::string stem = sanitize_output_stem(std::string(stem_in));
  const std::vector<std::filesystem::path> targets = {
      dir / "train.log",
      dir / "train_config.json",
      dir / "eval_summary.json",
      dir / "checkpoint.gsckpt",
      dir / utf8_to_path(stem + ".sog"),
      dir / utf8_to_path(stem + "_with_background.sog"),
      dir / utf8_to_path(stem + ".ply"),
      dir / utf8_to_path(stem + "_with_background.ply"),
  };

  for (const auto& p : targets) {
    if (!preserve_checkpoint.empty() && same_path_normalized(p, preserve_checkpoint)) {
      continue;
    }
    std::error_code rm_ec;
    if (std::filesystem::exists(p, rm_ec)) {
      std::filesystem::remove(p, rm_ec);
      if (rm_ec) {
        return make_error("Failed to remove existing run artifact: " + path_to_utf8(p));
      }
    }
  }
  return {};
}

void append_eval_summary_json(nlohmann::json& j, const EvalSummary& ev) {
  j["num_views"] = ev.num_views;
  j["used_ppisp_eval"] = ev.used_ppisp_eval;
  j["mean_psnr"] = ev.mean_psnr;
  j["mean_ssim"] = ev.mean_ssim;
  j["mean_l1"] = ev.mean_l1;
  j["mean_bias"] = ev.mean_bias;
  j["mean_raw_psnr"] = ev.mean_raw_psnr;
  j["mean_raw_ssim"] = ev.mean_raw_ssim;
  j["mean_raw_l1"] = ev.mean_raw_l1;
  j["mean_raw_bias"] = ev.mean_raw_bias;
  j["mean_psnr_photo_aligned"] = ev.mean_psnr_photo_aligned;
  if (ev.mean_full_psnr > 0.0f) {
    j["mean_full_psnr"] = ev.mean_full_psnr;
    j["mean_full_ssim"] = ev.mean_full_ssim;
    j["mean_full_bias"] = ev.mean_full_bias;
    if (ev.num_flip_views > 0) {
      j["mean_full_flip"] = ev.mean_full_flip;
    }
    if (ev.num_perceptual_views > 0) {
      j["mean_full_lpips"] = ev.mean_full_lpips;
      j["mean_full_dists"] = ev.mean_full_dists;
    }
  }
  j["flip_ppd"] = ev.flip_ppd;
  j["num_flip_views"] = ev.num_flip_views;
  if (ev.num_flip_views > 0) {
    j["mean_flip"] = ev.mean_flip;
    j["mean_flip_p95"] = ev.mean_flip_p95;
  }
  j["perceptual_max_side"] = ev.perceptual_max_side;
  j["perceptual_available"] = ev.perceptual_available;
  j["num_perceptual_views"] = ev.num_perceptual_views;
  if (ev.num_perceptual_views > 0) {
    j["mean_lpips"] = ev.mean_lpips;
    j["mean_dists"] = ev.mean_dists;
  }
  j["num_alpha_views"] = ev.num_alpha_views;
  if (ev.num_alpha_views > 0) {
    j["mean_alpha"] = ev.mean_alpha;
    j["mean_hole_ratio_95"] = ev.mean_hole_ratio_95;
    j["mean_hole_ratio_50"] = ev.mean_hole_ratio_50;
  }
  j["num_depth_views"] = ev.num_depth_views;
  if (ev.num_depth_views > 0) {
    j["mean_depth_mae_m"] = ev.mean_depth_mae_m;
    j["mean_depth_absrel"] = ev.mean_depth_absrel;
    j["mean_depth_rmse_m"] = ev.mean_depth_rmse_m;
    j["mean_depth_floater_gap_m"] = ev.mean_depth_floater_gap_m;
  }

  nlohmann::json pv = nlohmann::json::array();
  for (const auto& v : ev.per_view) {
    nlohmann::json item = {
        {"uid", v.uid},
        {"width", v.width},
        {"height", v.height},
        {"psnr", v.psnr},
        {"ssim", v.ssim},
        {"l1", v.l1},
        {"raw_psnr", v.raw_psnr},
        {"psnr_photo_aligned", v.psnr_photo_aligned},
    };
    if (v.has_flip) {
      item["flip_mean"] = v.flip_mean;
      item["flip_p95"] = v.flip_p95;
    }
    if (v.has_perceptual) {
      item["lpips"] = v.lpips;
      item["dists"] = v.dists;
    }
    if (v.has_alpha) {
      item["alpha_mean"] = v.alpha_mean;
      item["hole_ratio_95"] = v.hole_ratio_95;
      item["hole_ratio_50"] = v.hole_ratio_50;
    }
    if (v.has_depth) {
      item["depth_mae_m"] = v.depth_mae_m;
      item["depth_absrel"] = v.depth_absrel;
      item["depth_rmse_m"] = v.depth_rmse_m;
      item["depth_floater_gap_m"] = v.depth_floater_gap_m;
      item["depth_valid_pixels"] = v.depth_valid_pixels;
    }
    pv.push_back(std::move(item));
  }
  j["per_view"] = std::move(pv);
}

Status write_eval_summary_json(
    const std::filesystem::path& dst_path,
    int iteration,
    double train_seconds,
    uint64_t active_gaussians,
    bool has_background,
    float last_loss,
    bool eval_all,
    const EvalSummary& ev,
    std::string_view status,
    const std::vector<EvalHistoryRecord>* history) {
  nlohmann::json ev_json = {
      {"status", std::string(status)},
      {"iterations", iteration},
      {"train_seconds", train_seconds},
      {"active_gaussians", active_gaussians},
      {"has_background", has_background},
      {"last_loss", last_loss},
      {"eval_all", eval_all},
  };
  append_eval_summary_json(ev_json, ev);

  if (history != nullptr && !history->empty()) {
    nlohmann::json hist_arr = nlohmann::json::array();
    for (const auto& h : *history) {
      nlohmann::json item = {
          {"iter", h.iter},
          {"mean_psnr", h.mean_psnr},
          {"mean_ssim", h.mean_ssim},
          {"mean_l1", h.mean_l1},
      };
      if (h.has_flip) {
        item["mean_flip"] = h.mean_flip;
        item["mean_flip_p95"] = h.mean_flip_p95;
      }
      if (h.has_perceptual) {
        item["mean_lpips"] = h.mean_lpips;
        item["mean_dists"] = h.mean_dists;
      }
      if (h.has_depth) {
        item["mean_depth_mae_m"] = h.mean_depth_mae_m;
      }
      if (h.has_alpha) {
        item["mean_hole_ratio_95"] = h.mean_hole_ratio_95;
      }
      hist_arr.push_back(std::move(item));
    }
    ev_json["history"] = std::move(hist_arr);
  }

  return write_text_file_atomic(dst_path, ev_json.dump(2));
}

std::vector<EvalHistoryRecord> read_eval_history_from_json(
    const std::filesystem::path& path,
    int max_iter_inclusive,
    std::string* warning_out) {
  std::vector<EvalHistoryRecord> out;
  std::error_code ec;
  if (path.empty() || !std::filesystem::is_regular_file(path, ec)) {
    return out;
  }

  try {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) {
      if (warning_out) *warning_out = "Unable to open existing eval_summary.json";
      return out;
    }
    const auto j = nlohmann::json::parse(ifs, nullptr, false);
    if (j.is_discarded() || !j.is_object()) {
      if (warning_out) *warning_out = "Existing eval_summary.json is malformed; starting fresh eval history";
      return out;
    }

    auto parse_item = [&](const nlohmann::json& item, int iter_val) {
      if (iter_val <= 0 || iter_val > max_iter_inclusive) return;
      if (!item.contains("mean_psnr") || !item["mean_psnr"].is_number()) return;
      EvalHistoryRecord rec{};
      rec.iter = iter_val;
      rec.mean_psnr = item.value("mean_psnr", 0.0f);
      rec.mean_ssim = item.value("mean_ssim", 0.0f);
      rec.mean_l1 = item.value("mean_l1", 0.0f);
      if (item.contains("mean_flip") && item["mean_flip"].is_number()) {
        rec.has_flip = true;
        rec.mean_flip = item["mean_flip"].get<float>();
        rec.mean_flip_p95 = item.value("mean_flip_p95", 0.0f);
      }
      if (item.contains("mean_lpips") && item["mean_lpips"].is_number() &&
          item.contains("mean_dists") && item["mean_dists"].is_number()) {
        rec.has_perceptual = true;
        rec.mean_lpips = item["mean_lpips"].get<float>();
        rec.mean_dists = item["mean_dists"].get<float>();
      }
      if (item.contains("mean_depth_mae_m") && item["mean_depth_mae_m"].is_number()) {
        rec.has_depth = true;
        rec.mean_depth_mae_m = item["mean_depth_mae_m"].get<float>();
      }
      if (item.contains("mean_hole_ratio_95") && item["mean_hole_ratio_95"].is_number()) {
        rec.has_alpha = true;
        rec.mean_hole_ratio_95 = item["mean_hole_ratio_95"].get<float>();
      }
      out.push_back(rec);
    };

    if (j.contains("history") && j["history"].is_array()) {
      for (const auto& item : j["history"]) {
        if (!item.is_object()) continue;
        if (!item.contains("iter") || !item["iter"].is_number_integer()) continue;
        parse_item(item, item["iter"].get<int>());
      }
    } else if (j.contains("iterations") && j["iterations"].is_number_integer()) {
      parse_item(j, j["iterations"].get<int>());
    }

    std::sort(out.begin(), out.end(), [](const EvalHistoryRecord& a, const EvalHistoryRecord& b) {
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

Status write_resumable_checkpoint_atomic(
    const std::filesystem::path& dst_path,
    int iteration,
    const TrainConfig& cfg,
    const OrientedCropBox& cropbox,
    const Trainer& trainer) {
  std::error_code ec;
  if (const auto parent = dst_path.parent_path(); !parent.empty()) {
    std::filesystem::create_directories(parent, ec);
    if (ec) {
      return make_error("Failed to create checkpoint directory: " + path_to_utf8(parent));
    }
  }
  const cudaStream_t s = trainer.stream();
  if (s != nullptr) {
    GSPLAT_CUDA_CHECK(cudaStreamSynchronize(s));
  }
  OptimizerStateSnapshot opt_snap;
  AppearanceStateSnapshot app_snap;
  trainer.export_checkpoint_states(opt_snap, app_snap, s);

  return save_checkpoint(dst_path, iteration, cfg, cropbox,
                         trainer.model(), trainer.skybox(), s,
                         &opt_snap, &app_snap);
}

#endif  // GSPLAT_DELIVERY_MODE

}  // namespace geosun::splat::app
