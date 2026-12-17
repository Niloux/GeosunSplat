/* Copyright (c) 2026 Geosun. All rights reserved. */

#include "app/cli_parser.hpp"
#include "base/platform.hpp"
#include "product_identity.hpp"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <format>
#include <string_view>

namespace geosun::splat::app {
namespace {

std::string to_lower_ascii(std::string_view text) {
  std::string out(text);
  for (char& ch : out) {
    ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  }
  return out;
}

std::string_view trim_view(std::string_view text) {
  while (!text.empty() && std::isspace(static_cast<unsigned char>(text.front()))) {
    text.remove_prefix(1);
  }
  while (!text.empty() && std::isspace(static_cast<unsigned char>(text.back()))) {
    text.remove_suffix(1);
  }
  return text;
}

Result<int> parse_int_bounded(std::string_view flag, std::string_view raw, int min_v, int max_v) {
  int val = 0;
  const char* b = raw.data();
  const char* e = raw.data() + raw.size();
  const auto [ptr, ec] = std::from_chars(b, e, val);
  if (ec != std::errc{} || ptr != e || val < min_v || val > max_v) {
    return make_error(std::format("Invalid integer value '{}' for {} (expected {}..{})",
                                  raw, flag, min_v, max_v));
  }
  return val;
}

Status append_export_formats(std::string_view raw, std::vector<ExportFormat>& out) {
  size_t pos = 0;
  bool any = false;
  while (pos < raw.size()) {
    size_t comma = raw.find(',', pos);
    if (comma == std::string_view::npos) comma = raw.size();
    const std::string tok = to_lower_ascii(trim_view(raw.substr(pos, comma - pos)));
    if (!tok.empty()) {
      ExportFormat fmt{};
      if (tok == "ply") {
        fmt = ExportFormat::PLY;
      } else if (tok == "sog") {
        fmt = ExportFormat::SOG;
      } else {
        return make_error(std::format("Unsupported export format '{}'", tok));
      }
      if (std::ranges::find(out, fmt) == out.end()) {
        out.push_back(fmt);
      }
      any = true;
    }
    pos = comma + 1;
  }
  if (!any) {
    return make_error("No export format specified for --export");
  }
  return {};
}

Result<log::Level> parse_log_level(std::string_view raw) {
  const std::string s = to_lower_ascii(trim_view(raw));
  if (s == "trace") return log::Level::Trace;
  if (s == "debug") return log::Level::Debug;
  if (s == "info") return log::Level::Info;
  if (s == "warn" || s == "warning") return log::Level::Warn;
  if (s == "error") return log::Level::Error;
  if (s == "critical") return log::Level::Critical;
  if (s == "off") return log::Level::Off;
  return make_error(std::format("Invalid log level '{}'", raw));
}

bool is_known_train_config_flag(std::string_view flag) {
  for (const auto& spec : train_config_specs()) {
    if (spec.cli_flag == flag) return true;
  }
  return false;
}

std::string build_help_text(bool gui_available) {
  std::string help = std::format(
      "Usage: {} [options] [dataset_or_model_path]\n\n"
      "Options:\n"
      "  -h, --help                     Show this help message\n"
      "  -v, --version                  Show version information\n"
      "  --headless                     Run headless training without GUI\n"
      "  -d, --data-path <dir>          Dataset input directory\n"
      "  -o, --output-path <dir>        Output directory\n"
      "  --output-name <name>           Output file stem (default: splats)\n"
      "  --export <ply|sog>             Export format (comma-separated or repeated)\n"
      "  --export-background-variants   Export *_with_background variants when skybox active\n"
      "  --skip-export-on-cancel        Skip export when cancelled\n"
      "  --cancel-event <name>          Win32 named cancellation event\n"
      "  --progress-file <path>         JSONL progress output file\n"
      "  -i, --iter <n>                 Training iteration override\n"
      "  --max-cap <n>                  Maximum active Gaussian budget override\n"
      "  --resize-factor <n>            Image downscale factor (1..8)\n"
      "  --gpu <index>                  CUDA GPU device index\n"
      "  --enable-eval                  Run diffuse evaluation on held-out/eval views\n"
      "  --eval-all                     Evaluate all views without test holdout\n",
      GSPLAT_PRODUCT_COMMAND);
#ifndef GSPLAT_DELIVERY_MODE
  help +=
      "  --eval-only                    Evaluate an existing model/checkpoint without training\n"
      "  --eval-weights <path>          Override perceptual_vgg16_fp16.bin path for LPIPS/DISTS\n"
      "  --config <path>                Override JSON config file\n"
      "  --checkpoint <path>            Resume training from .gsckpt or evaluate .gsckpt/.ply/.sog\n"
      "  --save-checkpoint <path>       Save resumable .gsckpt v2 checkpoint after training\n"
      "  --checkpoint-every <n>         Periodically save resumable .gsckpt every N iterations\n"
      "  --log-file <path>              Log output file path\n"
      "  --log-level <level>            trace|debug|info|warn|error|critical|off\n";
#endif
  if (!gui_available) {
    help += "\nNote: GUI is disabled in this headless build.\n";
  }
  return help;
}

std::filesystem::path resolve_abs_path(const std::string& raw) {
  std::error_code ec;
  auto p = utf8_to_path(raw);
  if (!p.is_absolute()) {
    p = std::filesystem::absolute(p, ec);
  }
  auto canon = std::filesystem::weakly_canonical(p, ec);
  return ec ? p.lexically_normal() : canon;
}

bool has_extension_ci(const std::filesystem::path& p, std::string_view ext) {
  return to_lower_ascii(path_to_utf8(p.extension())) == ext;
}

}  // namespace

Result<ParsedCli> parse_cli(int argc, const char* const* argv, bool gui_available) {
  ParsedCli out;
  std::vector<std::string> positional;

  for (int i = 1; i < argc; ++i) {
    const std::string_view raw = argv[i] ? std::string_view(argv[i]) : std::string_view{};
    if (raw.empty()) continue;

    std::string_view flag = raw;
    std::optional<std::string_view> inline_val;
    if (raw.starts_with("--")) {
      if (const size_t eq = raw.find('='); eq != std::string_view::npos) {
        flag = raw.substr(0, eq);
        inline_val = raw.substr(eq + 1);
      }
    }

    auto consume_val = [&]() -> Result<std::string_view> {
      if (inline_val.has_value()) return *inline_val;
      if (i + 1 >= argc || argv[i + 1] == nullptr) {
        return make_error(std::format("Missing value for {}", flag));
      }
      return std::string_view(argv[++i]);
    };

    auto reject_inline = [&]() -> Status {
      if (inline_val.has_value()) {
        return make_error(std::format("Unexpected value for flag {}", flag));
      }
      return {};
    };

    if (flag == "-h" || flag == "--help") {
      out.mode = AppMode::Help;
      out.help_text = build_help_text(gui_available);
      return out;
    }
    if (flag == "--version" || flag == "-v") {
      out.mode = AppMode::Version;
      return out;
    }
    if (flag == "--headless") {
      if (auto st = reject_inline(); !st) return std::unexpected(st.error());
      out.headless = true;
      continue;
    }
    if (flag == "--export-background-variants") {
      if (auto st = reject_inline(); !st) return std::unexpected(st.error());
      out.export_background_variants = true;
      continue;
    }
    if (flag == "--skip-export-on-cancel") {
      if (auto st = reject_inline(); !st) return std::unexpected(st.error());
      out.skip_export_on_cancel = true;
      continue;
    }
    if (flag == "--enable-eval") {
      if (auto st = reject_inline(); !st) return std::unexpected(st.error());
      out.enable_eval = true;
      continue;
    }
    if (flag == "--eval-all") {
      if (auto st = reject_inline(); !st) return std::unexpected(st.error());
      out.overrides.eval_all = true;
      continue;
    }
    if (flag == "--eval-only") {
      if (auto st = reject_inline(); !st) return std::unexpected(st.error());
#ifdef GSPLAT_DELIVERY_MODE
      return make_error("--eval-only is not supported in delivery builds");
#else
      out.eval_only = true;
      out.headless = true;
      continue;
#endif
    }
    if (flag == "-d" || flag == "--data-path") {
      auto v = consume_val();
      if (!v) return std::unexpected(v.error());
      out.data_path = resolve_abs_path(std::string(*v));
      continue;
    }
    if (flag == "-o" || flag == "--output-path") {
      auto v = consume_val();
      if (!v) return std::unexpected(v.error());
      out.output_path = utf8_to_path(*v);
      out.output_path_explicit = !out.output_path.empty();
      continue;
    }
    if (flag == "--output-name") {
      auto v = consume_val();
      if (!v) return std::unexpected(v.error());
      out.output_name = std::string(*v);
      continue;
    }
    if (flag == "--export") {
      auto v = consume_val();
      if (!v) return std::unexpected(v.error());
      if (auto st = append_export_formats(*v, out.export_formats); !st) {
        return std::unexpected(st.error());
      }
      continue;
    }
    if (flag == "--cancel-event") {
      auto v = consume_val();
      if (!v) return std::unexpected(v.error());
      out.cancel_event_name = std::string(*v);
      continue;
    }
    if (flag == "--progress-file") {
      auto v = consume_val();
      if (!v) return std::unexpected(v.error());
      out.progress_file = utf8_to_path(*v);
      continue;
    }
    if (flag == "-i" || flag == "--iter" || flag == "--iterations") {
      auto v = consume_val();
      if (!v) return std::unexpected(v.error());
      auto iv = parse_int_bounded(flag, *v, 1, 500000);
      if (!iv) return std::unexpected(iv.error());
      out.overrides.iterations = *iv;
      continue;
    }
    if (flag == "--max-cap") {
      auto v = consume_val();
      if (!v) return std::unexpected(v.error());
      auto iv = parse_int_bounded(flag, *v, 1000, 20000000);
      if (!iv) return std::unexpected(iv.error());
      out.overrides.max_cap = *iv;
      continue;
    }
    if (flag == "--resize-factor") {
      auto v = consume_val();
      if (!v) return std::unexpected(v.error());
      auto iv = parse_int_bounded(flag, *v, 1, 8);
      if (!iv) return std::unexpected(iv.error());
      out.overrides.resize_factor = *iv;
      continue;
    }
    if (flag == "--gpu") {
      auto v = consume_val();
      if (!v) return std::unexpected(v.error());
      auto iv = parse_int_bounded(flag, *v, 0, 63);
      if (!iv) return std::unexpected(iv.error());
      out.gpu_device = *iv;
      continue;
    }
    if (flag == "--eval-weights") {
      auto v = consume_val();
      if (!v) return std::unexpected(v.error());
#ifdef GSPLAT_DELIVERY_MODE
      return make_error("--eval-weights is not supported in delivery builds");
#else
      out.eval_weights_path = resolve_abs_path(std::string(*v));
      continue;
#endif
    }
    if (flag == "--config") {
      auto v = consume_val();
      if (!v) return std::unexpected(v.error());
#ifdef GSPLAT_DELIVERY_MODE
      return make_error("--config is not supported in delivery builds");
#else
      out.config_path = resolve_abs_path(std::string(*v));
      continue;
#endif
    }
    if (flag == "--checkpoint" || flag == "--view") {
      auto v = consume_val();
      if (!v) return std::unexpected(v.error());
      const auto p = resolve_abs_path(std::string(*v));
      if (flag == "--checkpoint") out.checkpoint_path = p;
      else out.view_path = p;
      continue;
    }
    if (flag == "--save-checkpoint") {
      auto v = consume_val();
      if (!v) return std::unexpected(v.error());
#ifdef GSPLAT_DELIVERY_MODE
      return make_error("--save-checkpoint is not supported in delivery builds");
#else
      out.save_checkpoint_path = resolve_abs_path(std::string(*v));
      continue;
#endif
    }
    if (flag == "--checkpoint-every") {
      auto v = consume_val();
      if (!v) return std::unexpected(v.error());
#ifdef GSPLAT_DELIVERY_MODE
      return make_error("--checkpoint-every is not supported in delivery builds");
#else
      auto iv = parse_int_bounded(flag, *v, 0, 500000);
      if (!iv) return std::unexpected(iv.error());
      out.checkpoint_every = *iv;
      continue;
#endif
    }
    if (flag == "--log-file") {
      auto v = consume_val();
      if (!v) return std::unexpected(v.error());
      out.log_file = utf8_to_path(*v);
      continue;
    }
    if (flag == "--log-level") {
      auto v = consume_val();
      if (!v) return std::unexpected(v.error());
      auto lvl = parse_log_level(*v);
      if (!lvl) return std::unexpected(lvl.error());
      out.log_level = *lvl;
      continue;
    }

#ifndef GSPLAT_DELIVERY_MODE
    if (flag.starts_with("--") && is_known_train_config_flag(flag)) {
      auto v = consume_val();
      if (!v) return std::unexpected(v.error());
      out.overrides.raw_config_args.emplace_back(std::string(flag), std::string(*v));
      continue;
    }
#endif

    if (raw.starts_with("-")) {
      return make_error(std::format("Unknown option: {}", raw));
    }
    positional.push_back(std::string(raw));
  }

  for (const auto& pos : positional) {
    const auto p = resolve_abs_path(pos);
    std::error_code ec;
    if (std::filesystem::is_directory(p, ec)) {
      if (out.data_path.empty()) out.data_path = p;
    } else if (has_extension_ci(p, ".json")) {
      if (out.config_path.empty()) out.config_path = p;
    } else if (has_extension_ci(p, ".ply") || has_extension_ci(p, ".sog") ||
               has_extension_ci(p, ".gsckpt") || has_extension_ci(p, ".resume")) {
      if (out.view_path.empty()) out.view_path = p;
    } else if (out.data_path.empty()) {
      out.data_path = p;
    }
  }

#ifdef GSPLAT_DELIVERY_MODE
  out.headless = true;
#else
  if (!gui_available && !out.headless && !out.data_path.empty()) {
    out.headless = true;
  }
#endif

  if (out.headless) {
    if (out.data_path.empty()) {
      return make_error("Missing required option: --data-path");
    }
    if (out.eval_only) {
      out.mode = AppMode::HeadlessEvalOnly;
      return out;
    }
    if (!out.output_path_explicit) {
#ifdef GSPLAT_DELIVERY_MODE
      return make_error("Missing required option: --output-path");
#else
      out.output_path = out.data_path / "output";
#endif
    }
    if (out.export_formats.empty()) {
      out.export_formats.push_back(ExportFormat::PLY);
    }
    out.mode = AppMode::HeadlessTrain;
    return out;
  }

  if (!gui_available) {
    return make_error("GUI is not enabled in this build; pass --headless -d <dir>");
  }
  out.mode = AppMode::Gui;
  return out;
}

}  // namespace geosun::splat::app
