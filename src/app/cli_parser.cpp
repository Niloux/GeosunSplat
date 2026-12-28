/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "app/cli_parser.hpp"

#include "app/runtime_context.hpp"
#include "core/cuda_device.hpp"
#include "core/native_fs.hpp"
#include "core/path_utils.hpp"
#include "product_identity.hpp"

#ifdef GSPLAT_ENABLE_MESH
#include "mesh/mesh_settings.hpp"
#ifndef GSPLAT_DELIVERY_MODE
#include "core/environment.hpp"
#endif

#include <glm/glm.hpp>

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <format>
#include <optional>
#include <string>
#include <string_view>

namespace geosun::splat::app {

    namespace {

        [[nodiscard]] std::string mesh_to_lower_ascii(std::string_view text) {
            std::string out(text);
            for (char& ch : out) {
                ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
            }
            return out;
        }

        [[nodiscard]] std::string_view mesh_trim_view(std::string_view text) {
            while (!text.empty() && std::isspace(static_cast<unsigned char>(text.front()))) {
                text.remove_prefix(1);
            }
            while (!text.empty() && std::isspace(static_cast<unsigned char>(text.back()))) {
                text.remove_suffix(1);
            }
            return text;
        }

        [[nodiscard]] bool mesh_has_ply_extension(const std::filesystem::path& path) {
            return mesh_to_lower_ascii(core::path_to_utf8(path.extension())) == ".ply";
        }

        [[nodiscard]] std::expected<int, std::string> mesh_parse_nonnegative_int(
            const std::string_view flag,
            const std::string_view raw) {
            int val = 0;
            const auto [ptr, ec] = std::from_chars(raw.data(), raw.data() + raw.size(), val);
            if (raw.empty() || ec != std::errc{} || ptr != raw.data() + raw.size() || val < 0) {
                return std::unexpected(std::format("Invalid non-negative integer for {}", flag));
            }
            return val;
        }

#ifndef GSPLAT_DELIVERY_MODE
        [[nodiscard]] std::expected<float, std::string> mesh_parse_nonnegative_float(
            const std::string_view flag,
            std::string_view raw) {
            raw = mesh_trim_view(raw);
            if (raw.starts_with('+')) {
                raw.remove_prefix(1);
            }
            float val = 0.0f;
            const auto [ptr, ec] = std::from_chars(raw.data(), raw.data() + raw.size(), val);
            if (raw.empty() || ec != std::errc{} || ptr != raw.data() + raw.size() ||
                !std::isfinite(val) || val < 0.0f) {
                return std::unexpected(std::format("Invalid non-negative number for {}", flag));
            }
            return val;
        }

        [[nodiscard]] bool mesh_parse_log_level(
            const std::string_view level_str,
            core::LogLevel& level,
            std::string& error) {
            const std::string normalized = mesh_to_lower_ascii(level_str);
            if (normalized == "trace")
                level = core::LogLevel::Trace;
            else if (normalized == "debug")
                level = core::LogLevel::Debug;
            else if (normalized == "info")
                level = core::LogLevel::Info;
            else if (normalized == "perf" || normalized == "performance")
                level = core::LogLevel::Performance;
            else if (normalized == "warn" || normalized == "warning")
                level = core::LogLevel::Warn;
            else if (normalized == "error")
                level = core::LogLevel::Error;
            else if (normalized == "critical")
                level = core::LogLevel::Critical;
            else if (normalized == "off")
                level = core::LogLevel::Off;
            else {
                error = std::format(
                    "Invalid log level '{}'. Use: trace, debug, info, perf, warn, error, critical, off",
                    level_str);
                return false;
            }
            return true;
        }
#endif

        [[nodiscard]] std::expected<mesh::MeshOutputFormat, std::string> mesh_parse_format(
            const std::string_view raw) {
            const std::string lower = mesh_to_lower_ascii(mesh_trim_view(raw));
            if (lower == "osgb") {
                return mesh::MeshOutputFormat::Osgb;
            }
            if (lower == "ply") {
                return mesh::MeshOutputFormat::Ply;
            }
            if (lower == "both") {
                return mesh::MeshOutputFormat::Both;
            }
            return std::unexpected(std::format("Invalid --format '{}'. Use: osgb, ply, both", raw));
        }

        [[nodiscard]] std::expected<mesh::MeshQualityPreset, std::string> mesh_parse_quality(
            const std::string_view raw) {
            const std::string lower = mesh_to_lower_ascii(mesh_trim_view(raw));
            if (lower == "fast") {
                return mesh::MeshQualityPreset::Fast;
            }
            if (lower == "balanced") {
                return mesh::MeshQualityPreset::Balanced;
            }
            if (lower == "high") {
                return mesh::MeshQualityPreset::High;
            }
            return std::unexpected(std::format("Invalid --quality '{}'. Use: fast, balanced, high", raw));
        }

        [[nodiscard]] std::expected<glm::dvec3, std::string> mesh_parse_origin(const std::string_view raw) {
            std::string_view rest = raw;
            double coords[3]{};
            for (int i = 0; i < 3; ++i) {
                const size_t comma = rest.find(',');
                if (i < 2 && comma == std::string_view::npos) {
                    return std::unexpected(std::format(
                        "Invalid --osgb-origin '{}'. Expected x,y,z", raw));
                }
                if (i == 2 && comma != std::string_view::npos) {
                    return std::unexpected(std::format(
                        "Invalid --osgb-origin '{}'. Expected x,y,z", raw));
                }
                std::string_view token = mesh_trim_view(rest.substr(0, comma));
                if (token.starts_with('+')) {
                    token.remove_prefix(1);
                }
                double value = 0.0;
                const auto [ptr, ec] = std::from_chars(token.data(), token.data() + token.size(), value);
                if (token.empty() || ec != std::errc{} || ptr != token.data() + token.size() ||
                    !std::isfinite(value)) {
                    return std::unexpected(std::format(
                        "Invalid --osgb-origin '{}'. Expected three finite numbers x,y,z", raw));
                }
                coords[i] = value;
                if (i < 2) {
                    rest.remove_prefix(comma + 1);
                }
            }
            return glm::dvec3(coords[0], coords[1], coords[2]);
        }

        [[nodiscard]] std::string mesh_help_text() {
            return std::format(
                "Usage: {} mesh --model <ply|sog> --data-path <dir> --output-path <dir> [options]\n\n"
                "Options:\n"
                "  -h, --help                     Show mesh help\n"
                "  --version                      Show version information\n"
                "  --model <path>                 Trained splat model (.ply or .sog)\n"
                "  -d, --data-path <dir>          Dataset input directory\n"
                "  -o, --output-path <dir>        Output directory (or .ply file when --format ply)\n"
                "  --format <osgb|ply|both>       Output format (default: osgb)\n"
                "  --quality <fast|balanced|high> Quality preset (default: balanced)\n"
                "  --osgb-srs <srs>               Optional SRS string for metadata.xml\n"
                "  --osgb-origin <x,y,z>          Optional SRSOrigin for metadata.xml\n"
                "  --no-osgb-metadata             Do not write metadata.xml\n"
                "  --gpu <index>                  CUDA GPU device index\n"
                "  --progress-file <path>         JSONL progress output file\n"
                "  --cancel-event <name>          Cancellation event handle name\n"
#ifndef GSPLAT_DELIVERY_MODE
                "  --voxel-size <m>               Surface extraction voxel size (0 = auto)\n"
                "  --texel-size <m>               Target texture texel size (0 = auto)\n"
                "  --texture-size <px>            Atlas page resolution (power of 2 in [256, 8192])\n"
                "  --texture-max-width <px>       Max image width for texture baking (0 = native)\n"
                "  --extract-max-width <px>       Max image width for BAND extraction (0 = native)\n"
                "  --max-range <m>                Max Gaussian range from nearest camera (0 = unlimited)\n"
                "  --tile-size <m>                Leaf tile edge length in meters (0 = auto)\n"
                "  --from-mesh <ply>              Skip extraction and use existing PLY mesh\n"
                "  --log-level <level>            Log level: trace, debug, info, perf, warn, error, critical, off\n"
                "  --log-file <file>              Optional log file path\n"
#endif
                ,
                GSPLAT_PRODUCT_COMMAND);
        }

        [[nodiscard]] std::expected<ParsedCli, std::string> parse_mesh_subcommand(
            const int argc,
            const char* const* argv) {
            ParsedCli out;
            std::string model_path_str;
            std::string data_path_str;
            std::string output_path_str;
            std::string osgb_srs_str;
            std::string progress_file_str;
            std::string cancel_event_str;
            bool osgb_srs_set = false;
            bool write_osgb_metadata = true;
            std::optional<glm::dvec3> osgb_origin;
            std::optional<int> gpu_device;
            mesh::MeshOutputFormat format = mesh::MeshOutputFormat::Osgb;
            mesh::MeshQualityPreset quality = mesh::MeshQualityPreset::Balanced;

#ifndef GSPLAT_DELIVERY_MODE
            std::optional<float> opt_voxel_size;
            std::optional<float> opt_texel_size;
            std::optional<int> opt_texture_size;
            std::optional<int> opt_texture_max_width;
            std::optional<int> opt_extract_max_width;
            std::optional<float> opt_max_range;
            std::optional<float> opt_tile_size;
            std::optional<std::string> opt_from_mesh;
            std::optional<std::string> opt_log_level;
            std::optional<std::string> opt_log_file;
#endif

            for (int i = 2; i < argc; ++i) {
                const std::string_view raw = argv[i] ? std::string_view(argv[i]) : std::string_view{};
                if (raw.empty()) {
                    continue;
                }

                std::string_view flag = raw;
                std::optional<std::string_view> inline_value;
                if (raw.starts_with("--")) {
                    if (const size_t eq = raw.find('='); eq != std::string_view::npos) {
                        flag = raw.substr(0, eq);
                        inline_value = raw.substr(eq + 1);
                    }
                }

                const auto consume_value = [&]() -> std::expected<std::string_view, std::string> {
                    if (inline_value.has_value()) {
                        return *inline_value;
                    }
                    if (i + 1 >= argc || argv[i + 1] == nullptr) {
                        return std::unexpected(std::format("Missing value for {}", flag));
                    }
                    return std::string_view(argv[++i]);
                };

                if (flag == "-h" || flag == "--help") {
                    out.mode = AppMode::Help;
                    out.help_text = mesh_help_text();
                    return out;
                }
                if (flag == "--version") {
                    out.mode = AppMode::Version;
                    return out;
                }
                if (flag == "--no-osgb-metadata") {
                    if (inline_value.has_value()) {
                        return std::unexpected(std::format("Unexpected value for {}", flag));
                    }
                    write_osgb_metadata = false;
                    continue;
                }
                if (flag == "--model") {
                    const auto val = consume_value();
                    if (!val)
                        return std::unexpected(val.error());
                    if (val->empty())
                        return std::unexpected("Value for --model cannot be empty");
                    model_path_str.assign(*val);
                    continue;
                }
                if (flag == "-d" || flag == "--data-path") {
                    const auto val = consume_value();
                    if (!val)
                        return std::unexpected(val.error());
                    if (val->empty())
                        return std::unexpected("Value for --data-path cannot be empty");
                    data_path_str.assign(*val);
                    continue;
                }
                if (flag == "-o" || flag == "--output-path") {
                    const auto val = consume_value();
                    if (!val)
                        return std::unexpected(val.error());
                    if (val->empty())
                        return std::unexpected("Value for --output-path cannot be empty");
                    output_path_str.assign(*val);
                    continue;
                }
                if (flag == "--format") {
                    const auto val = consume_value();
                    if (!val)
                        return std::unexpected(val.error());
                    const auto parsed = mesh_parse_format(*val);
                    if (!parsed)
                        return std::unexpected(parsed.error());
                    format = *parsed;
                    continue;
                }
                if (flag == "--quality") {
                    const auto val = consume_value();
                    if (!val)
                        return std::unexpected(val.error());
                    const auto parsed = mesh_parse_quality(*val);
                    if (!parsed)
                        return std::unexpected(parsed.error());
                    quality = *parsed;
                    continue;
                }
                if (flag == "--osgb-srs") {
                    const auto val = consume_value();
                    if (!val)
                        return std::unexpected(val.error());
                    if (val->empty())
                        return std::unexpected("Value for --osgb-srs cannot be empty");
                    osgb_srs_str.assign(*val);
                    osgb_srs_set = true;
                    continue;
                }
                if (flag == "--osgb-origin") {
                    const auto val = consume_value();
                    if (!val)
                        return std::unexpected(val.error());
                    const auto parsed = mesh_parse_origin(*val);
                    if (!parsed)
                        return std::unexpected(parsed.error());
                    osgb_origin = *parsed;
                    continue;
                }
                if (flag == "--gpu") {
                    const auto val = consume_value();
                    if (!val)
                        return std::unexpected(val.error());
                    const auto parsed = mesh_parse_nonnegative_int(flag, *val);
                    if (!parsed)
                        return std::unexpected(parsed.error());
                    gpu_device = *parsed;
                    continue;
                }
                if (flag == "--progress-file") {
                    const auto val = consume_value();
                    if (!val)
                        return std::unexpected(val.error());
                    progress_file_str.assign(*val);
                    continue;
                }
                if (flag == "--cancel-event") {
                    const auto val = consume_value();
                    if (!val)
                        return std::unexpected(val.error());
                    cancel_event_str.assign(*val);
                    continue;
                }
#ifndef GSPLAT_DELIVERY_MODE
                if (flag == "--voxel-size") {
                    const auto val = consume_value();
                    if (!val)
                        return std::unexpected(val.error());
                    const auto parsed = mesh_parse_nonnegative_float(flag, *val);
                    if (!parsed)
                        return std::unexpected(parsed.error());
                    opt_voxel_size = *parsed;
                    continue;
                }
                if (flag == "--texel-size") {
                    const auto val = consume_value();
                    if (!val)
                        return std::unexpected(val.error());
                    const auto parsed = mesh_parse_nonnegative_float(flag, *val);
                    if (!parsed)
                        return std::unexpected(parsed.error());
                    opt_texel_size = *parsed;
                    continue;
                }
                if (flag == "--texture-size") {
                    const auto val = consume_value();
                    if (!val)
                        return std::unexpected(val.error());
                    const auto parsed = mesh_parse_nonnegative_int(flag, *val);
                    if (!parsed)
                        return std::unexpected(parsed.error());
                    opt_texture_size = *parsed;
                    continue;
                }
                if (flag == "--texture-max-width") {
                    const auto val = consume_value();
                    if (!val)
                        return std::unexpected(val.error());
                    const auto parsed = mesh_parse_nonnegative_int(flag, *val);
                    if (!parsed)
                        return std::unexpected(parsed.error());
                    opt_texture_max_width = *parsed;
                    continue;
                }
                if (flag == "--extract-max-width") {
                    const auto val = consume_value();
                    if (!val)
                        return std::unexpected(val.error());
                    const auto parsed = mesh_parse_nonnegative_int(flag, *val);
                    if (!parsed)
                        return std::unexpected(parsed.error());
                    opt_extract_max_width = *parsed;
                    continue;
                }
                if (flag == "--max-range") {
                    const auto val = consume_value();
                    if (!val)
                        return std::unexpected(val.error());
                    const auto parsed = mesh_parse_nonnegative_float(flag, *val);
                    if (!parsed)
                        return std::unexpected(parsed.error());
                    opt_max_range = *parsed;
                    continue;
                }
                if (flag == "--tile-size") {
                    const auto val = consume_value();
                    if (!val)
                        return std::unexpected(val.error());
                    const auto parsed = mesh_parse_nonnegative_float(flag, *val);
                    if (!parsed)
                        return std::unexpected(parsed.error());
                    opt_tile_size = *parsed;
                    continue;
                }
                if (flag == "--from-mesh") {
                    const auto val = consume_value();
                    if (!val)
                        return std::unexpected(val.error());
                    if (val->empty())
                        return std::unexpected("Value for --from-mesh cannot be empty");
                    opt_from_mesh = std::string(*val);
                    continue;
                }
                if (flag == "--log-level") {
                    const auto val = consume_value();
                    if (!val)
                        return std::unexpected(val.error());
                    opt_log_level = std::string(*val);
                    continue;
                }
                if (flag == "--log-file") {
                    const auto val = consume_value();
                    if (!val)
                        return std::unexpected(val.error());
                    opt_log_file = std::string(*val);
                    continue;
                }
#endif
                return std::unexpected(std::format("Unknown option: {}", raw));
            }

            if (model_path_str.empty()) {
                return std::unexpected("Missing required option: --model");
            }
            if (data_path_str.empty()) {
                return std::unexpected("Missing required option: --data-path");
            }
            if (output_path_str.empty()) {
                return std::unexpected("Missing required option: --output-path");
            }

#ifndef GSPLAT_DELIVERY_MODE
            {
                auto level = core::LogLevel::Info;
                auto env_level = core::environment::value("GSPLAT_LOG_LEVEL");
                if (const auto geosun_level = core::environment::value("GEOSUN_LOG_LEVEL")) {
                    env_level = geosun_level;
                }
                if (env_level) {
                    std::string err;
                    if (!mesh_parse_log_level(*env_level, level, err)) {
                        return std::unexpected(err);
                    }
                }
                if (opt_log_level.has_value()) {
                    std::string err;
                    if (!mesh_parse_log_level(*opt_log_level, level, err)) {
                        return std::unexpected(err);
                    }
                }
                out.log_level = level;
                if (opt_log_file.has_value()) {
                    out.log_file = core::utf8_to_path(*opt_log_file);
                }
            }
#endif

            // Apply --quality preset first, then overlay explicit fine-tuning flags regardless of order.
            mesh::SplatMeshSettings settings = mesh::SplatMeshSettings::from_preset(quality);
            settings.format = format;
            settings.osgb_write_metadata = write_osgb_metadata;
            if (osgb_srs_set) {
                settings.osgb_srs = std::move(osgb_srs_str);
            }
            if (osgb_origin.has_value()) {
                settings.osgb_origin = *osgb_origin;
            }
#ifndef GSPLAT_DELIVERY_MODE
            if (opt_voxel_size.has_value()) {
                settings.voxel_size = *opt_voxel_size;
            }
            if (opt_texel_size.has_value()) {
                settings.texel_size = *opt_texel_size;
            }
            if (opt_texture_size.has_value()) {
                settings.texture_size = *opt_texture_size;
            }
            if (opt_texture_max_width.has_value()) {
                settings.texture_max_width = *opt_texture_max_width;
            }
            if (opt_extract_max_width.has_value()) {
                settings.extract_max_width = *opt_extract_max_width;
            }
            if (opt_max_range.has_value()) {
                settings.max_range = *opt_max_range;
            }
            if (opt_tile_size.has_value()) {
                settings.tile_size = *opt_tile_size;
            }
            if (opt_from_mesh.has_value()) {
                out.mesh_from_mesh_path = core::utf8_to_path(*opt_from_mesh);
                settings.from_mesh_path = out.mesh_from_mesh_path;
            }
#endif
            if (const auto valid = settings.validate(); !valid) {
                return std::unexpected(std::format("Invalid mesh option: {}", valid.error()));
            }

            out.mode = AppMode::HeadlessMesh;
            out.mesh_model_path = core::utf8_to_path(model_path_str);
            out.data_path = core::utf8_to_path(data_path_str);
            out.output_path = core::utf8_to_path(output_path_str);
            out.output_path_explicit = true;
            if (settings.format == mesh::MeshOutputFormat::Ply && mesh_has_ply_extension(out.output_path)) {
                out.log_root_output_path = out.output_path.parent_path();
            } else {
                out.log_root_output_path = out.output_path;
            }
            out.mesh_gpu_device = gpu_device;
            if (!progress_file_str.empty()) {
                out.mesh_progress_file = core::utf8_to_path(progress_file_str);
            }
            out.mesh_cancel_event = std::move(cancel_event_str);
            out.mesh_settings = std::move(settings);
            return out;
        }

    } // namespace

} // namespace geosun::splat::app
#endif

#ifdef GSPLAT_DELIVERY_MODE
#include "io/scene_bundle.hpp"
#include "io/scene_policy.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <charconv>
#include <cmath>
#include <filesystem>
#include <format>
#include <limits>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace geosun::splat::app {

    namespace {

        [[nodiscard]] std::string to_lower_ascii(std::string_view text) {
            std::string out(text);
            for (char& ch : out) {
                ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
            }
            return out;
        }

        [[nodiscard]] std::string_view trim_view(std::string_view text) {
            while (!text.empty() && std::isspace(static_cast<unsigned char>(text.front()))) {
                text.remove_prefix(1);
            }
            while (!text.empty() && std::isspace(static_cast<unsigned char>(text.back()))) {
                text.remove_suffix(1);
            }
            return text;
        }

        [[nodiscard]] std::filesystem::path absolute_input_path(const std::string& raw) {
            std::error_code ec;
            auto p = geosun::splat::core::utf8_to_path(raw);
            if (!p.is_absolute()) {
                p = std::filesystem::absolute(p, ec);
            }
            auto canonical = geosun::splat::core::native_fs::weakly_canonical(p, ec);
            return ec ? p.lexically_normal() : canonical;
        }

        [[nodiscard]] std::expected<int, std::string> parse_nonnegative_int(
            const std::string_view flag,
            const std::string_view raw) {
            int val = 0;
            const char* begin = raw.data();
            const char* end = raw.data() + raw.size();
            const auto [ptr, ec] = std::from_chars(begin, end, val);
            if (ec != std::errc{} || ptr != end || val < 0) {
                return std::unexpected(std::format("Invalid non-negative integer for {}", flag));
            }
            return val;
        }

        [[nodiscard]] std::expected<int, std::string> parse_positive_int(
            const std::string_view flag,
            const std::string_view raw) {
            int val = 0;
            const char* begin = raw.data();
            const char* end = raw.data() + raw.size();
            const auto [ptr, ec] = std::from_chars(begin, end, val);
            if (ec != std::errc{} || ptr != end || val <= 0) {
                return std::unexpected(std::format("Invalid positive integer for {}", flag));
            }
            return val;
        }

        [[nodiscard]] std::expected<void, std::string> append_export_formats(
            const std::string_view raw,
            std::vector<geosun::splat::core::param::OutputFormat>& out) {
            using geosun::splat::core::param::OutputFormat;
            size_t start = 0;
            bool any = false;
            while (start < raw.size()) {
                size_t end = raw.find(',', start);
                if (end == std::string_view::npos) {
                    end = raw.size();
                }
                const auto token = to_lower_ascii(trim_view(raw.substr(start, end - start)));
                if (!token.empty()) {
                    OutputFormat fmt{};
                    if (token == "ply") {
                        fmt = OutputFormat::PLY;
                    } else if (token == "sog") {
                        fmt = OutputFormat::SOG;
                    } else {
                        return std::unexpected(std::format("Unsupported export format '{}'", token));
                    }
                    if (std::ranges::find(out, fmt) == out.end()) {
                        out.push_back(fmt);
                    }
                    any = true;
                }
                start = end + 1;
            }
            if (!any) {
                return std::unexpected("No export format specified");
            }
            return {};
        }

        [[nodiscard]] std::string delivery_help_text() {
            return std::format(
                "Usage: {} --data-path <dir> --output-path <dir> [options]\n\n"
                "Options:\n"
                "  -h, --help                     Show this help message\n"
                "  --version                      Show version information\n"
                "  --headless                     Run without graphical interface\n"
                "  -d, --data-path <dir>          Dataset input directory\n"
                "  -o, --output-path <dir>        Output directory\n"
                "  --output-name <name>           Output file stem\n"
                "  --export <ply|sog>             Export format (comma-separated or repeated)\n"
                "  --export-background-variants   Export background variants\n"
                "  --skip-export-on-cancel        Skip export when cancelled\n"
                "  --cancel-event <name>          Cancellation event handle name\n"
                "  --progress-file <path>         Progress event output file\n"
                "  --iter <n>                     Training iteration override\n"
                "  --max-cap <n>                  Maximum point capacity override\n"
                "  --gpu <index>                  CUDA GPU device index\n",
                GSPLAT_PRODUCT_COMMAND);
        }

    } // namespace

    std::expected<ParsedCli, std::string> parse_cli(
        const int argc,
        const char* const* argv,
        const bool gui_available) {
        (void)gui_available;

#ifdef GSPLAT_ENABLE_MESH
        if (argc > 1 && argv != nullptr && argv[1] != nullptr &&
            std::string_view(argv[1]) == "mesh") {
            return parse_mesh_subcommand(argc, argv);
        }
#endif

        ParsedCli out;
        std::string data_path_str;
        std::string output_path_str;
        std::string output_name_str;
        std::string cancel_event_str;
        std::string progress_file_str;
        std::vector<geosun::splat::core::param::OutputFormat> export_formats;
        std::optional<int> cli_iter;
        std::optional<int> cli_max_cap;
        std::optional<int> cli_gpu;
        bool export_bg_variants = false;
        bool skip_export_on_cancel = false;

        for (int i = 1; i < argc; ++i) {
            const std::string_view raw = argv[i] ? std::string_view(argv[i]) : std::string_view{};
            if (raw.empty()) {
                continue;
            }

            std::string_view flag = raw;
            std::optional<std::string_view> inline_value;
            if (raw.starts_with("--")) {
                if (const size_t eq = raw.find('='); eq != std::string_view::npos) {
                    flag = raw.substr(0, eq);
                    inline_value = raw.substr(eq + 1);
                }
            }

            const auto consume_value = [&]() -> std::expected<std::string_view, std::string> {
                if (inline_value.has_value()) {
                    return *inline_value;
                }
                if (i + 1 >= argc || argv[i + 1] == nullptr) {
                    return std::unexpected(std::format("Missing value for {}", flag));
                }
                return std::string_view(argv[++i]);
            };

            if (flag == "-h" || flag == "--help") {
                out.mode = AppMode::Help;
                out.help_text = delivery_help_text();
                return out;
            }
            if (flag == "--version" || flag == "-v") {
                out.mode = AppMode::Version;
                return out;
            }
            if (flag == "--headless") {
                if (inline_value.has_value()) {
                    return std::unexpected(std::format("Unexpected value for {}", flag));
                }
                continue;
            }
            if (flag == "--export-background-variants") {
                if (inline_value.has_value()) {
                    return std::unexpected(std::format("Unexpected value for {}", flag));
                }
                export_bg_variants = true;
                continue;
            }
            if (flag == "--skip-export-on-cancel") {
                if (inline_value.has_value()) {
                    return std::unexpected(std::format("Unexpected value for {}", flag));
                }
                skip_export_on_cancel = true;
                continue;
            }
            if (flag == "-d" || flag == "--data-path") {
                const auto val = consume_value();
                if (!val)
                    return std::unexpected(val.error());
                data_path_str = std::string(*val);
                continue;
            }
            if (flag == "-o" || flag == "--output-path") {
                const auto val = consume_value();
                if (!val)
                    return std::unexpected(val.error());
                output_path_str = std::string(*val);
                continue;
            }
            if (flag == "--output-name") {
                const auto val = consume_value();
                if (!val)
                    return std::unexpected(val.error());
                output_name_str = std::string(*val);
                continue;
            }
            if (flag == "--export") {
                const auto val = consume_value();
                if (!val)
                    return std::unexpected(val.error());
                if (const auto res = append_export_formats(*val, export_formats); !res) {
                    return std::unexpected(res.error());
                }
                continue;
            }
            if (flag == "--cancel-event") {
                const auto val = consume_value();
                if (!val)
                    return std::unexpected(val.error());
                cancel_event_str = std::string(*val);
                continue;
            }
            if (flag == "--progress-file") {
                const auto val = consume_value();
                if (!val)
                    return std::unexpected(val.error());
                progress_file_str = std::string(*val);
                continue;
            }
            if (flag == "--iter" || flag == "-i") {
                const auto val = consume_value();
                if (!val)
                    return std::unexpected(val.error());
                const auto parsed = parse_positive_int(flag, *val);
                if (!parsed)
                    return std::unexpected(parsed.error());
                cli_iter = *parsed;
                continue;
            }
            if (flag == "--gpu") {
                const auto val = consume_value();
                if (!val)
                    return std::unexpected(val.error());
                const auto parsed = parse_nonnegative_int(flag, *val);
                if (!parsed)
                    return std::unexpected(parsed.error());
                cli_gpu = *parsed;
                continue;
            }
            if (flag == "--max-cap") {
                const auto val = consume_value();
                if (!val)
                    return std::unexpected(val.error());
                const auto parsed = parse_positive_int(flag, *val);
                if (!parsed)
                    return std::unexpected(parsed.error());
                cli_max_cap = *parsed;
                continue;
            }
            return std::unexpected(std::format("Unknown option: {}", raw));
        }

        if (data_path_str.empty()) {
            return std::unexpected("Missing required option: --data-path");
        }
        if (output_path_str.empty()) {
            return std::unexpected("Missing required option: --output-path");
        }

        auto params = std::make_unique<geosun::splat::core::param::TrainingParameters>(default_training_parameters());
        params->include_provenance = false;
        params->optimization.headless = true;

        const std::filesystem::path resolved_data_path = absolute_input_path(data_path_str);
        const std::filesystem::path resolved_output_path = geosun::splat::core::utf8_to_path(output_path_str);

        params->dataset.data_path = resolved_data_path;
        params->dataset.output_path = resolved_output_path;
        params->dataset.output_path_explicit = true;

        if (!output_name_str.empty()) {
            params->dataset.output_name = std::move(output_name_str);
        }
        if (!export_formats.empty()) {
            params->export_formats = std::move(export_formats);
        }
        params->export_background_variants = export_bg_variants;
        params->skip_export_on_cancel = skip_export_on_cancel;
        params->cancel_event_name = std::move(cancel_event_str);
        if (!progress_file_str.empty()) {
            params->progress_file = geosun::splat::core::utf8_to_path(progress_file_str);
        }

        params->gpu_device = cli_gpu;
        if (cli_gpu.has_value()) {
            if (const auto gpu_res = geosun::splat::core::select_cuda_device(cli_gpu, 0); !gpu_res) {
                return std::unexpected(std::string(gpu_res.error().user_message()));
            }
        } else {
            (void)geosun::splat::core::select_cuda_device(std::nullopt, 0);
        }

        const auto bundle = geosun::splat::io::read_scene_bundle_cached(resolved_data_path / "scene.dat");
        if (!bundle) {
            return std::unexpected(bundle.error());
        }

        geosun::splat::io::ScenePolicyOptions policy_opts;
        policy_opts.apply_adaptive_schedule = true;
        if (cli_iter) {
            policy_opts.explicit_iterations = static_cast<size_t>(*cli_iter);
            params->cli_iterations_set = true;
            params->cli_step_values_set = true;
        }
        if (cli_max_cap) {
            policy_opts.explicit_max_cap = *cli_max_cap;
            geosun::splat::core::param::merge_explicit_json_overlay(
                params->overrides.optimization_json,
                std::format(R"({{"max_cap":{}}})", *cli_max_cap));
        }
        if (const auto res = geosun::splat::io::apply_scene_bundle_policy(*params, **bundle, policy_opts); !res) {
            return std::unexpected(res.error());
        }

        if (const auto err = params->validate(); !err.empty()) {
            return std::unexpected("Invalid parameters: " + err);
        }

        {
            std::error_code ec;
            geosun::splat::core::native_fs::create_directories(params->dataset.output_path, ec);
            if (ec) {
                return std::unexpected(std::format(
                    "Failed to create output directory '{}'",
                    geosun::splat::core::path_to_utf8(params->dataset.output_path)));
            }
        }

        out.mode = AppMode::HeadlessTrain;
        out.data_path = params->dataset.data_path;
        out.output_path = params->dataset.output_path;
        out.log_root_output_path = out.output_path;
        out.output_path_explicit = true;
        out.params = std::move(params);
        return out;
    }

} // namespace geosun::splat::app

#else

#include "core/environment.hpp"
#include "core/logger.hpp"
#include "io/scene_bundle.hpp"
#include "io/scene_policy.hpp"
#ifdef GSPLAT_ENABLE_MESH
#include "mesh/reader/osgb_reader.hpp"
#endif

#include <algorithm>
#include <args.hxx>
#include <array>
#include <cctype>
#include <charconv>
#include <cmath>
#include <filesystem>
#include <format>
#include <initializer_list>
#include <nlohmann/json.hpp>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace geosun::splat::app {

    namespace {

        using OptParams = geosun::splat::core::param::OptimizationParameters;

        struct OptimizationCliBinding {
            std::string_view flag;
            std::string_view description;
            std::string (*default_display)(const OptParams&);
            bool inverted = false;
            std::string_view help_suffix;
        };

        std::string fmt_bool(const bool value) { return value ? "true" : "false"; }
        std::string fmt_int(const int value) { return std::format("{}", value); }
        std::string fmt_size(const size_t value) { return std::format("{}", value); }
        std::string fmt_float(const float value) { return std::format("{}", value); }
        std::string fmt_string(const std::string& value) { return value.empty() ? std::string("none") : value; }

        template <bool OptParams::* Member>
        std::string default_bool(const OptParams& d) {
            return fmt_bool(d.*Member);
        }

        template <int OptParams::* Member>
        std::string default_int(const OptParams& d) {
            return fmt_int(d.*Member);
        }

        template <size_t OptParams::* Member>
        std::string default_size(const OptParams& d) {
            return fmt_size(d.*Member);
        }

        template <float OptParams::* Member>
        std::string default_float(const OptParams& d) {
            return fmt_float(d.*Member);
        }

        template <std::string OptParams::* Member>
        std::string default_string(const OptParams& d) {
            return fmt_string(d.*Member);
        }

        std::string default_bg_mode(const OptParams& d) {
            return d.bg_mode == geosun::splat::core::param::BackgroundMode::Skybox ? "skybox" : "solidcolor";
        }

        std::string default_mask_mode(const OptParams& d) {
            using geosun::splat::core::param::MaskMode;
            switch (d.mask_mode) {
            case MaskMode::Ignore: return "ignore";
            case MaskMode::SegmentAndIgnore: return "segment_and_ignore";
            case MaskMode::None:
            default: return "none";
            }
        }

        constexpr std::array OPTIMIZATION_CLI_BINDINGS{
            OptimizationCliBinding{"--iter", "Maximum number of training iterations", &default_size<&OptParams::iterations>, false, "; cannot be combined with --steps-scaler"},
            OptimizationCliBinding{"--export-background", "Merge learned skybox background into the exported splat file when present", &default_bool<&OptParams::export_background>},
            OptimizationCliBinding{"--no-export-background", "Merge learned skybox background into the exported splat file when present", &default_bool<&OptParams::export_background>, true},
            OptimizationCliBinding{"--max-cap", "Maximum number of gaussians", &default_int<&OptParams::max_cap>},
            OptimizationCliBinding{"--crop", "With an active crop box, removes every splat outside it when training completes and leaves them out of every export. Stopping keeps every splat so the run can resume", &default_bool<&OptParams::crop_to_cropbox>},
            OptimizationCliBinding{"--steps-scaler", "Scale training step counts", &default_float<&OptParams::steps_scaler>, false, "; cannot be combined with --iter"},
            OptimizationCliBinding{"--bg-mode", "Background mode", &default_bg_mode, false, "; values: solid, solidcolor, skybox"},
            OptimizationCliBinding{"--mask-mode", "Attention mask behavior during training", &default_mask_mode, false, "; values: none, ignore, segment_and_ignore"},
            OptimizationCliBinding{"--use-depth-loss", "Use dataset depth maps for depth supervision", &default_bool<&OptParams::use_depth_loss>},
            OptimizationCliBinding{"--no-depth-loss", "Use dataset depth maps for depth supervision", &default_bool<&OptParams::use_depth_loss>, true},
            OptimizationCliBinding{"--use-normal-loss", "Use dataset normal maps for normal supervision", &default_bool<&OptParams::use_normal_loss>},
            OptimizationCliBinding{"--no-normal-loss", "Use dataset normal maps for normal supervision", &default_bool<&OptParams::use_normal_loss>, true},
            OptimizationCliBinding{"--no-exposure-correction", "Combine a per-photo exposure/white-balance model with a local residual grid", &default_bool<&OptParams::use_exposure_correction>, true},
            OptimizationCliBinding{"--no-calibration-correction", "Fits a small, smooth warp to every training photo that absorbs what the calibration missed (rolling shutter, stabilization, focus breathing, a slightly wrong pose)", &default_bool<&OptParams::calibration_correction>, true},
            OptimizationCliBinding{"--eval", "Run evaluation at specified steps", &default_bool<&OptParams::enable_eval>},
            OptimizationCliBinding{"--keep-all-checkpoints", "Keep every saved training checkpoint. By default, each new checkpoint replaces the previous one.", &default_bool<&OptParams::keep_all_checkpoints>},
            OptimizationCliBinding{"--eval-all", "Train on every image and evaluate all of them; no image is held out", &default_bool<&OptParams::eval_all>},
            OptimizationCliBinding{"--eval-flip", "Also compute FLIP per evaluated image and save its error map next to the evaluation images", &default_bool<&OptParams::eval_flip>},
            OptimizationCliBinding{"--eval-mask", "Scores only part of each evaluated image using a mask folder (masks:<folder>); training is not affected", &default_string<&OptParams::eval_mask>, false, ". Sources: masks:<folder> one mask per image, white pixels scored, found at the image's relative path in the folder, else by file name, as .png, .jpg, .jpeg, .mask.png or the image's own extension (a relative folder is resolved from the current directory); none clears a mask stored in a resumed checkpoint"},
            OptimizationCliBinding{"--headless", "Run without visualization", &default_bool<&OptParams::headless>},
        };

        std::string optimization_cli_help(const std::string_view flag) {
            const auto binding = std::ranges::find(OPTIMIZATION_CLI_BINDINGS, flag, &OptimizationCliBinding::flag);
            if (binding == OPTIMIZATION_CLI_BINDINGS.end()) {
                throw std::invalid_argument("Unknown optimization CLI flag: " + std::string(flag));
            }
            const auto defaults = OptParams::mrnf_defaults();
            return std::format("{}{}{} (default: {})",
                               binding->inverted ? "Disable: " : "",
                               binding->description,
                               binding->help_suffix,
                               binding->default_display(defaults));
        }

        std::string to_lower_ascii(std::string s) {
            std::ranges::transform(s, s.begin(), [](const unsigned char c) {
                return static_cast<char>(std::tolower(c));
            });
            return s;
        }

        bool detect_headless_alias(const char* const argv0) {
            if (argv0 == nullptr || argv0[0] == '\0') {
                return false;
            }
            const auto stem = to_lower_ascii(
                geosun::splat::core::path_to_utf8(geosun::splat::core::utf8_to_path(argv0).stem()));
            return stem == "geosun_3dgs_train" || stem == "geosunsplat_headless" || stem == "lfs_train";
        }

        std::filesystem::path absolute_input_path(const std::string& value) {
            const auto path = geosun::splat::core::utf8_to_path(value);
            std::error_code error;
            auto absolute = std::filesystem::absolute(path, error);
            return error ? path : absolute.lexically_normal();
        }

        std::string_view trim_view(std::string_view value) {
            constexpr std::string_view whitespace = " \t\n\r\v\f";
            const auto first = value.find_first_not_of(whitespace);
            if (first == std::string_view::npos) {
                return {};
            }
            const auto last = value.find_last_not_of(whitespace);
            return value.substr(first, last - first + 1);
        }

        std::expected<std::vector<size_t>, std::string> parse_iteration_list(
            const std::vector<std::string>& values,
            const std::string_view flag) {
            std::vector<size_t> steps;
            for (const auto& value : values) {
                std::string_view rest = value;
                while (true) {
                    const auto comma = rest.find(',');
                    auto token = trim_view(rest.substr(0, comma));
                    size_t step = 0;
                    const auto [end, error] =
                        std::from_chars(token.data(), token.data() + token.size(), step);
                    if (token.empty() || error != std::errc{} ||
                        end != token.data() + token.size() || step == 0) {
                        return std::unexpected(std::format(
                            "Invalid {} '{}'. Use positive iterations, e.g. 1000,7000,30000",
                            flag, value));
                    }
                    steps.push_back(step);
                    if (comma == std::string_view::npos) {
                        break;
                    }
                    rest.remove_prefix(comma + 1);
                }
            }
            std::ranges::sort(steps);
            steps.erase(std::unique(steps.begin(), steps.end()), steps.end());
            return steps;
        }

        constexpr std::string_view EVAL_MASK_REPORT_HELP =
            "Pixel sets scored with the evaluation mask, as a comma list of mask, unmasked, and inverted; "
            "the first set is the headline. Needs --eval-mask (default: mask)";

        std::expected<std::string, std::string> parse_eval_mask_report(const std::string_view value) {
            const auto sets = geosun::splat::core::param::parse_eval_pixel_sets(value);
            if (!sets || sets->empty()) {
                return std::unexpected(std::format(
                    "Invalid --eval-mask-report '{}': {}. Use a comma list of mask, unmasked "
                    "and inverted, the headline set first, e.g. mask,unmasked,inverted",
                    value,
                    sets ? std::string("no set listed") : std::string(sets.error().user_message())));
            }
            std::string list;
            for (const auto set : *sets) {
                list += std::format("{}{}", list.empty() ? "" : ",", geosun::splat::core::param::eval_pixel_set_name(set));
            }
            return list;
        }

        std::expected<std::string, std::string> parse_eval_mask(const std::string_view spec) {
            constexpr std::string_view expected = "Expected masks:<folder> or none";
            if (spec == "none") {
                return std::string{};
            }
            if (geosun::splat::core::param::is_eval_mask_folder(spec)) {
                const auto normalized = geosun::splat::core::param::normalize_eval_mask(spec);
                std::error_code error;
                if (geosun::splat::core::param::eval_mask_folder(spec).empty() ||
                    !geosun::splat::core::native_fs::is_directory(
                        geosun::splat::core::utf8_to_path(std::string(geosun::splat::core::param::eval_mask_folder(normalized))),
                        error)) {
                    return std::unexpected(std::format("Evaluation mask folder does not exist: {}", spec.substr(6)));
                }
                return normalized;
            }
            return std::unexpected(std::format("Invalid --eval-mask '{}'. {}", spec, expected));
        }

        std::optional<geosun::splat::core::param::BackgroundMode> parse_bg_mode(const std::string& mode) {
            using geosun::splat::core::param::BackgroundMode;
            if (mode == "solid" || mode == "solidcolor")
                return BackgroundMode::SolidColor;
            if (mode == "skybox")
                return BackgroundMode::Skybox;
            return std::nullopt;
        }

        std::optional<std::array<float, 3>> parse_bg_hex_color(std::string_view color) {
            if (color.size() != 7 || color[0] != '#') {
                return std::nullopt;
            }
            std::array<float, 3> values{};
            for (size_t i = 0; i < values.size(); ++i) {
                int channel = 0;
                const auto [ptr, ec] =
                    std::from_chars(color.data() + 1 + i * 2, color.data() + 1 + i * 2 + 2, channel, 16);
                if (ec != std::errc() || ptr != color.data() + 1 + i * 2 + 2) {
                    return std::nullopt;
                }
                values[i] = static_cast<float>(channel) / 255.0f;
            }
            return values;
        }

        std::optional<std::array<float, 3>> parse_bg_rgb_color(std::string_view color) {
            if (color.size() < 7 || color.front() != '(' || color.back() != ')') {
                return std::nullopt;
            }
            std::array<float, 3> values{};
            std::string_view inner = color.substr(1, color.size() - 2);
            for (size_t i = 0; i < values.size(); ++i) {
                const auto comma_pos = inner.find(',');
                if (i < 2 && comma_pos == std::string_view::npos) {
                    return std::nullopt;
                }
                if (i == 2 && comma_pos != std::string_view::npos) {
                    return std::nullopt;
                }
                const auto token = trim_view(inner.substr(0, comma_pos));
                int channel = 0;
                const auto [ptr, ec] = std::from_chars(token.data(), token.data() + token.size(), channel);
                if (ec != std::errc() || ptr != token.data() + token.size() || channel < 0 || channel > 255) {
                    return std::nullopt;
                }
                values[i] = static_cast<float>(channel) / 255.0f;
                if (i < 2) {
                    inner.remove_prefix(comma_pos + 1);
                }
            }
            return values;
        }

        std::optional<std::array<float, 3>> parse_bg_color(const std::string& color) {
            const auto trimmed = trim_view(color);
            if (const auto value = parse_bg_hex_color(trimmed)) {
                return value;
            }
            return parse_bg_rgb_color(trimmed);
        }

        bool parse_log_level(const std::string& level_str, geosun::splat::core::LogLevel& level, std::string& error) {
            const std::string normalized = to_lower_ascii(level_str);
            if (normalized == "trace")
                level = geosun::splat::core::LogLevel::Trace;
            else if (normalized == "debug")
                level = geosun::splat::core::LogLevel::Debug;
            else if (normalized == "info")
                level = geosun::splat::core::LogLevel::Info;
            else if (normalized == "perf" || normalized == "performance")
                level = geosun::splat::core::LogLevel::Performance;
            else if (normalized == "warn" || normalized == "warning")
                level = geosun::splat::core::LogLevel::Warn;
            else if (normalized == "error")
                level = geosun::splat::core::LogLevel::Error;
            else if (normalized == "critical")
                level = geosun::splat::core::LogLevel::Critical;
            else if (normalized == "off")
                level = geosun::splat::core::LogLevel::Off;
            else {
                error = std::format(
                    "Invalid log level '{}'. Use: trace, debug, info, perf, warn, error, critical, off",
                    level_str);
                return false;
            }
            return true;
        }

        std::optional<geosun::splat::core::param::OutputFormat> parse_export_format(const std::string& str) {
            using geosun::splat::core::param::OutputFormat;
            const std::string lower = to_lower_ascii(str);
            if (lower == "ply" || lower == ".ply")
                return OutputFormat::PLY;
            if (lower == "sog" || lower == ".sog")
                return OutputFormat::SOG;
            return std::nullopt;
        }

        std::expected<std::vector<geosun::splat::core::param::OutputFormat>, std::string> parse_export_format_list(
            const std::string& formats_str) {
            std::vector<geosun::splat::core::param::OutputFormat> formats;
            size_t start = 0;
            while (start < formats_str.size()) {
                size_t end = formats_str.find(',', start);
                if (end == std::string::npos) {
                    end = formats_str.size();
                }
                const std::string token(trim_view(std::string_view(formats_str).substr(start, end - start)));
                if (!token.empty()) {
                    const auto fmt = parse_export_format(token);
                    if (!fmt) {
                        return std::unexpected(std::format("Invalid format '{}'. Use: ply, sog", token));
                    }
                    if (std::ranges::find(formats, *fmt) == formats.end()) {
                        formats.push_back(*fmt);
                    }
                }
                start = end + 1;
            }
            if (formats.empty()) {
                return std::unexpected("No output formats specified");
            }
            return formats;
        }

        bool is_supported_view_extension(const std::filesystem::path& p) {
            const auto ext = to_lower_ascii(geosun::splat::core::path_to_utf8(p.extension()));
            if (ext == ".ply" || ext == ".sog" || ext == ".rad" || ext == ".resume") {
                return true;
            }
#ifdef GSPLAT_ENABLE_MESH
            if (ext == ".osgb") {
                return true;
            }
#endif
            return false;
        }

        std::expected<std::filesystem::path, std::string> resolve_view_file(const std::filesystem::path& view_path) {
            if (!geosun::splat::core::native_fs::exists(view_path)) {
                return std::unexpected(std::format("Path does not exist: {}", geosun::splat::core::path_to_utf8(view_path)));
            }
            if (geosun::splat::core::native_fs::is_directory(view_path)) {
#ifdef GSPLAT_ENABLE_MESH
                if (geosun::splat::mesh::is_osgb_directory(view_path)) {
                    return view_path;
                }
#endif
                std::vector<std::filesystem::path> found;
                for (const auto& entry : geosun::splat::core::native_fs::directory_iterator(view_path)) {
                    if (geosun::splat::core::native_fs::entry_is_regular_file(view_path, entry) &&
                        is_supported_view_extension(entry.path())) {
                        found.push_back(geosun::splat::core::native_fs::entry_path(view_path, entry.path()));
                    }
                }
                std::ranges::sort(found);
                if (found.empty()) {
                    return std::unexpected(
                        std::format("No supported files found in: {}", geosun::splat::core::path_to_utf8(view_path)));
                }
                return found.front();
            }
            if (!is_supported_view_extension(view_path)) {
                return std::unexpected(
                    std::format("Unsupported file format: {}", geosun::splat::core::path_to_utf8(view_path)));
            }
            return view_path;
        }

    } // namespace

    std::expected<ParsedCli, std::string> parse_cli(
        const int argc,
        const char* const* argv,
        const bool gui_available) {
        try {
#ifdef GSPLAT_ENABLE_MESH
            if (argc > 1 && argv != nullptr && argv[1] != nullptr &&
                std::string_view(argv[1]) == "mesh") {
                return parse_mesh_subcommand(argc, argv);
            }
#endif
            std::vector<std::string> args;
            if (argc > 0 && argv != nullptr) {
                args.reserve(static_cast<size_t>(argc));
                for (int i = 0; i < argc; ++i) {
                    args.emplace_back(argv[i] != nullptr ? argv[i] : "");
                }
            }
            if (args.empty()) {
                args.emplace_back("GeosunSplat");
            }

            ParsedCli out;
            out.invoked_as_headless_alias = detect_headless_alias(args.front().c_str());

            const std::string description = out.invoked_as_headless_alias
                                                ? GSPLAT_PRODUCT_NAME " (headless trainer) — CUDA training for 3D Gaussian Splatting.\n"
                                                : GSPLAT_PRODUCT_NAME " — CUDA 3D Gaussian Splatting trainer & viewer.\n";
            const std::string epilog =
                "\nEXAMPLES:\n"
                "  GeosunSplat\n"
                "  GeosunSplat ./data\n"
                "  GeosunSplat model.ply\n"
                "  GeosunSplat --headless -d ./data -o ./output --export ply,sog\n"
                "  GeosunSplat --config config.json -d ./data -o ./output\n"
                "\nNOTE:\n"
                "  Granular training hyperparameters are configured via --config <json> or the GUI panel.\n"
                "\nENVIRONMENT:\n"
                "  GSPLAT_LOG_LEVEL / GEOSUN_LOG_LEVEL        Set log level (trace/debug/info/perf/warn/error)\n"
                "  GSPLAT_LOG_DIR                             Override directory for session and crash logs\n"
                "  GSPLAT_LPIPS_WEIGHTS / GEOSUN_LPIPS_WEIGHTS  Path to LPIPS weights (.lfw)\n";

            ::args::ArgumentParser parser(description, epilog);
            parser.helpParams.width = 240;

            // =========================================================================
            // MODES & PATHS
            // =========================================================================
            ::args::Group mode_group(parser, "MODES & PATHS:");
            ::args::HelpFlag help(mode_group, "help", "Display help menu", {'h', "help"});
            ::args::Flag version(mode_group, "version", "Display version information", {'V', "version"});
            ::args::Flag headless(mode_group, "headless",
                                  optimization_cli_help("--headless"), {"headless"});
#ifdef GSPLAT_ENABLE_MESH
            ::args::ValueFlag<std::string> view_flag(
                mode_group, "file", "Open standalone .ply / .sog / .rad / .resume / .osgb or OSGB directory in GUI", {'v', "view"});
#else
            ::args::ValueFlag<std::string> view_flag(
                mode_group, "file", "Open standalone .ply / .sog / .rad / .resume in GUI", {'v', "view"});
#endif
            ::args::ValueFlag<std::string> data_path(
                mode_group, "data_path", "Path to training dataset directory", {'d', "data-path"});
            ::args::ValueFlag<std::string> output_path(
                mode_group, "output_path", "Directory for outputs and --export files", {'o', "output-path"});
            ::args::ValueFlag<std::string> output_name(
                mode_group, "output_name", "Base name for outputs and --export files", {"output-name"});
            ::args::ValueFlag<std::string> config_file(
                mode_group, "config_file", "Training configuration file (JSON)", {'c', "config"});
            ::args::ValueFlag<std::string> init_path(
                mode_group, "path", "Initialize from a splat or point cloud file", {"init"});
            ::args::ValueFlag<std::string> resume_path(
                mode_group, "path", "Resume training from a .resume checkpoint file", {"resume"});
#ifdef GSPLAT_ENABLE_MESH
            ::args::PositionalList<std::string> positional_args(
                parser, "source", "Dataset directory, model file (.ply/.sog/.rad/.resume/.osgb), OSGB directory, or config JSON");
#else
            ::args::PositionalList<std::string> positional_args(
                parser, "source", "Dataset directory, model file (.ply/.sog/.rad/.resume), or config JSON");
#endif

            // =========================================================================
            // OUTPUT & DEVICE
            // =========================================================================
            ::args::Group output_dev_sep(parser, " ");
            ::args::Group output_dev_group(parser, "OUTPUT & DEVICE:");
            ::args::ValueFlag<std::string> export_formats(
                output_dev_group, "formats",
                "Export the final trained splat: comma-separated ply, sog", {"export"});
            ::args::ValueFlag<int> sog_iterations(
                output_dev_group, "iterations", "SOG k-means iterations (default: 10)", {"sog-iterations"});
            ::args::Flag export_background(
                output_dev_group, "export_background",
                optimization_cli_help("--export-background"), {"export-background"});
            ::args::Flag no_export_background(
                output_dev_group, "no_export_background",
                optimization_cli_help("--no-export-background"), {"no-export-background"});
            ::args::Flag export_background_variants(
                output_dev_group, "export_background_variants",
                "Export both foreground-only and merged-skybox outputs when skybox is active",
                {"export-background-variants"});
            ::args::Flag no_provenance(
                output_dev_group, "no-provenance",
                "Strip identifying metadata (export id, timestamps, training info) from outputs",
                {"no-provenance"});
            ::args::ValueFlag<int> gpu_device_flag(
                output_dev_group, "index",
                "CUDA GPU device index (default: highest-VRAM GPU meeting SM requirement)", {"gpu"});
            ::args::ValueFlag<std::string> cancel_event(
                output_dev_group, "name",
                "Win32 named event that triggers graceful cancellation in headless training",
                {"cancel-event"});
            ::args::ValueFlag<std::string> progress_file(
                output_dev_group, "path",
                "Write structured JSONL progress events to this file during headless training",
                {"progress-file"});
            ::args::Flag skip_export_on_cancel(
                output_dev_group, "skip_export_on_cancel",
                "Skip final splat export when headless training is cancelled",
                {"skip-export-on-cancel"});

            // =========================================================================
            // TRAINING OVERRIDES
            // =========================================================================
            ::args::Group training_sep(parser, " ");
            ::args::Group training_group(parser, "TRAINING OVERRIDES:");
            ::args::ValueFlag<uint32_t> iterations(
                training_group, "iterations", optimization_cli_help("--iter"), {'i', "iter"});
            ::args::ValueFlag<int> max_cap(
                training_group, "max_cap", optimization_cli_help("--max-cap"), {"max-cap"});
            ::args::ValueFlag<float> steps_scaler(
                training_group, "steps_scaler", optimization_cli_help("--steps-scaler"), {"steps-scaler"});
            ::args::Flag full_budget_schedule_flag(
                training_group, "full_budget_schedule",
                "Lock scene_policy iteration and max_cap budget to full registered image count",
                {"full-budget-schedule"});
            ::args::MapFlag<std::string, int> resize_factor(
                training_group, "resize_factor",
                "Resize resolution by factor: auto (1), 1, 2, 4, 8 (default: 2)",
                {'r', "resize-factor"},
                std::unordered_map<std::string, int>{
                    {"auto", 1}, {"1", 1}, {"2", 2}, {"4", 4}, {"8", 8}});
            ::args::ValueFlag<int> max_width(
                training_group, "max_width",
                "Max width of images in px; 0 disables the cap (default: 3840)", {"max-width"});
            ::args::ValueFlag<std::string> images_folder(
                training_group, "images", "Images folder name", {"images"});
            ::args::ValueFlag<int> test_every(
                training_group, "test_every", "Use every Nth image as test", {"test-every"});
            ::args::ValueFlag<std::string> val_list_flag(
                training_group, "path",
                "Text file listing held-out validation image names (one per line)", {"val-list"});
            ::args::ValueFlag<std::uint64_t> seed_flag(
                training_group, "seed", "Deterministic training/MRNF seed", {"seed"});
            ::args::ValueFlag<std::string> cropbox(
                training_group, "x0,y0,z0,x1,y1,z1",
                "Train with a region of interest cropbox in dataset coordinates", {"cropbox"});
            ::args::ValueFlag<std::string> cropbox_rotation(
                training_group, "rx,ry,rz",
                "Rotate the --cropbox about its centre in degrees (Rx*Ry*Rz)", {"cropbox-rotation"});
            ::args::Flag crop(
                training_group, "crop", optimization_cli_help("--crop"), {"crop"});

            // =========================================================================
            // CORE SWITCHES
            // =========================================================================
            ::args::Group switches_sep(parser, " ");
            ::args::Group switches_group(parser, "CORE SWITCHES:");
            ::args::ValueFlag<std::string> bg_mode(
                switches_group, "mode", optimization_cli_help("--bg-mode"), {"bg-mode"});
            ::args::ValueFlag<std::string> bg_color(
                switches_group, "color",
                "solidcolor background color as #RRGGBB or (R,G,B) with 0-255 channels (default: #000000)",
                {"bg-color"});
            ::args::MapFlag<std::string, geosun::splat::core::param::MaskMode> mask_mode(
                switches_group, "mask_mode",
                optimization_cli_help("--mask-mode"), {"mask-mode"},
                std::unordered_map<std::string, geosun::splat::core::param::MaskMode>{
                    {"none", geosun::splat::core::param::MaskMode::None},
                    {"ignore", geosun::splat::core::param::MaskMode::Ignore},
                    {"segment_and_ignore", geosun::splat::core::param::MaskMode::SegmentAndIgnore}});
            ::args::Flag use_depth_loss(
                switches_group, "use_depth_loss",
                optimization_cli_help("--use-depth-loss"), {"use-depth-loss"});
            ::args::Flag no_depth_loss(
                switches_group, "no_depth_loss",
                optimization_cli_help("--no-depth-loss"), {"no-depth-loss"});
            ::args::Flag use_normal_loss(
                switches_group, "use_normal_loss",
                optimization_cli_help("--use-normal-loss"), {"use-normal-loss"});
            ::args::Flag no_normal_loss(
                switches_group, "no_normal_loss",
                optimization_cli_help("--no-normal-loss"), {"no-normal-loss"});
            ::args::Flag no_exposure_correction(
                switches_group, "no_exposure_correction",
                optimization_cli_help("--no-exposure-correction"), {"no-exposure-correction"});
            ::args::Flag no_calibration_correction(
                switches_group, "no_calibration_correction",
                optimization_cli_help("--no-calibration-correction"), {"no-calibration-correction"});

            // =========================================================================
            // EVAL & LOGGING
            // =========================================================================
            ::args::Group eval_sep(parser, " ");
            ::args::Group eval_group(parser, "EVAL & LOGGING:");
            ::args::Flag enable_eval(
                eval_group, "eval", optimization_cli_help("--eval"), {"eval"});
            ::args::Flag eval_all(
                eval_group, "eval_all", optimization_cli_help("--eval-all"), {"eval-all"});
            ::args::ValueFlag<std::string> eval_only_model(
                eval_group, "model_path",
                "Offline evaluation mode: score an exported .ply or .sog model without training",
                {"eval-only"});
            ::args::Flag eval_flip(
                eval_group, "eval_flip", optimization_cli_help("--eval-flip"), {"eval-flip"});
            ::args::Flag eval_align_flag(
                eval_group, "eval_align",
                "Score geometrically aligned renders even when calibration_correction is disabled",
                {"eval-align"});
            ::args::Flag eval_photo_align_flag(
                eval_group, "eval_photo_align",
                "Also score 1-DoF exposure-aligned PSNR during evaluation", {"eval-photo-align"});
            ::args::ValueFlag<std::string> eval_mask(
                eval_group, "source", optimization_cli_help("--eval-mask"), {"eval-mask"});
            ::args::ValueFlag<std::string> eval_mask_report(
                eval_group, "sets", std::string(EVAL_MASK_REPORT_HELP), {"eval-mask-report"});
            ::args::ValueFlagList<std::string> eval_steps(
                eval_group, "eval_steps",
                "Evaluation iterations as a comma list, e.g. 1000,7000,30000", {"eval-steps"});
            ::args::Flag no_save_eval_images(
                eval_group, "no_save_eval_images",
                "Disable saving of evaluation comparison images (default: enabled)", {"no-save-eval-images"});
            ::args::Flag keep_all_checkpoints(
                eval_group, "enabled",
                optimization_cli_help("--keep-all-checkpoints"), {"keep-all-checkpoints"});
            ::args::ValueFlag<std::string> profile_window(
                eval_group, "START:STOP",
                "cudaProfilerStart/Stop window [START, STOP); enables per-iter NVTX ranges", {"profile-window"});
            ::args::ValueFlag<std::string> log_level(
                eval_group, "level",
                "Log level: trace, debug, info, perf, warn, error, critical, off (default: info)",
                {"log-level"});
            ::args::Flag verbose(
                eval_group, "verbose", "Verbose output (equivalent to --log-level debug)", {"verbose"});
            ::args::Flag quiet(
                eval_group, "quiet", "Suppress non-error output (equivalent to --log-level error)",
                {'q', "quiet"});
            ::args::ValueFlag<std::string> log_file(
                eval_group, "file", "Optional log file path", {"log-file"});

            try {
                parser.Prog(args.front());
                parser.ParseArgs(std::vector<std::string>(args.begin() + 1, args.end()));
            } catch (const ::args::Help&) {
                out.mode = AppMode::Help;
                out.help_text = parser.Help();
                return out;
            } catch (const ::args::Completion& e) {
                out.mode = AppMode::Help;
                out.help_text = e.what();
                return out;
            } catch (const ::args::ParseError& e) {
                return std::unexpected(std::format("Parse error: {}\n{}", e.what(), parser.Help()));
            }

            if (help) {
                out.mode = AppMode::Help;
                out.help_text = parser.Help();
                return out;
            }
            if (version) {
                out.mode = AppMode::Version;
                return out;
            }

            const auto cli_option_present = [&args](const std::initializer_list<std::string_view> names) {
                for (size_t i = 1; i < args.size(); ++i) {
                    const std::string_view arg = args[i];
                    for (const std::string_view name : names) {
                        if (arg == name) {
                            return true;
                        }
                        if (name.starts_with("--") && arg.size() > name.size() &&
                            arg.starts_with(name) && arg[name.size()] == '=') {
                            return true;
                        }
                        if (name.size() == 2 && name[1] != '-' &&
                            arg.size() > name.size() && arg.starts_with(name)) {
                            return true;
                        }
                    }
                }
                return false;
            };

            const auto flag_given = [&args](const std::string_view flag) {
                return std::ranges::any_of(args, [flag](const std::string& arg) {
                    return arg == flag ||
                           (arg.starts_with(flag) && arg.size() > flag.size() && arg[flag.size()] == '=');
                });
            };

            if (cli_option_present({"-i", "--iter"}) && cli_option_present({"--steps-scaler"})) {
                return std::unexpected(
                    "--iter and --steps-scaler are mutually exclusive: --iter sets the iteration count exactly, "
                    "--steps-scaler rescales the default schedule");
            }
            if (export_background && no_export_background) {
                return std::unexpected("ERROR: --export-background and --no-export-background cannot be used together");
            }
            if (use_depth_loss && no_depth_loss) {
                return std::unexpected("--use-depth-loss and --no-depth-loss are mutually exclusive");
            }
            if (use_normal_loss && no_normal_loss) {
                return std::unexpected("--use-normal-loss and --no-normal-loss are mutually exclusive");
            }

            // Resolve logger configuration (applied by the executable after early exits and output_path resolution)
            {
                auto level = geosun::splat::core::LogLevel::Info;
                auto env_level = geosun::splat::core::environment::value("GSPLAT_LOG_LEVEL");
                if (const auto geosun_level = geosun::splat::core::environment::value("GEOSUN_LOG_LEVEL")) {
                    env_level = geosun_level;
                }
                if (env_level) {
                    std::string err;
                    if (!parse_log_level(std::string(*env_level), level, err)) {
                        return std::unexpected(err);
                    }
                }
                if (verbose) {
                    level = geosun::splat::core::LogLevel::Debug;
                }
                if (quiet) {
                    level = geosun::splat::core::LogLevel::Error;
                }
                if (log_level) {
                    std::string err;
                    if (!parse_log_level(::args::get(log_level), level, err)) {
                        return std::unexpected(err);
                    }
                }
                out.log_level = level;
                if (log_file) {
                    out.log_file = geosun::splat::core::utf8_to_path(::args::get(log_file));
                }
            }

            // Validate --profile-window early
            std::optional<int> parsed_profile_start;
            std::optional<int> parsed_profile_stop;
            if (profile_window) {
                const auto win = ::args::get(profile_window);
                const auto colon = win.find(':');
                if (colon == std::string::npos) {
                    return std::unexpected("--profile-window expects START:STOP (e.g. 200:500)");
                }
                try {
                    parsed_profile_start = std::stoi(win.substr(0, colon));
                    parsed_profile_stop = std::stoi(win.substr(colon + 1));
                } catch (const std::exception&) {
                    return std::unexpected("--profile-window expects integer START:STOP (e.g. 200:500)");
                }
                if (*parsed_profile_start < 0 || *parsed_profile_stop < 0 ||
                    *parsed_profile_stop <= *parsed_profile_start) {
                    return std::unexpected("--profile-window requires 0 <= START < STOP");
                }
            }

            // Resolve positional arguments
            std::filesystem::path pos_data_path;
            std::filesystem::path pos_config_path;
            std::filesystem::path pos_view_path;
            if (positional_args) {
                for (const auto& raw_pos : ::args::get(positional_args)) {
                    const auto p = geosun::splat::core::utf8_to_path(raw_pos);
                    const auto ext = to_lower_ascii(geosun::splat::core::path_to_utf8(p.extension()));
                    std::error_code ec;
                    if (ext == ".json") {
                        if (!pos_config_path.empty() || config_file) {
                            return std::unexpected("Multiple configuration files specified");
                        }
                        pos_config_path = absolute_input_path(raw_pos);
                    } else if (is_supported_view_extension(p)) {
                        if (!pos_view_path.empty() || view_flag) {
                            return std::unexpected("Multiple view files specified");
                        }
                        pos_view_path = p;
                    } else if (geosun::splat::core::native_fs::is_directory(p, ec)) {
#ifdef GSPLAT_ENABLE_MESH
                        if (geosun::splat::mesh::is_osgb_directory(p)) {
                            if (!pos_view_path.empty() || view_flag) {
                                return std::unexpected("Multiple view files specified");
                            }
                            pos_view_path = p;
                        } else
#endif
                        {
                            if (!pos_data_path.empty() || data_path) {
                                return std::unexpected("Multiple dataset directories specified");
                            }
                            pos_data_path = absolute_input_path(raw_pos);
                        }
                    } else if (geosun::splat::core::native_fs::exists(p, ec)) {
                        return std::unexpected(std::format("Unsupported file format: {}", raw_pos));
                    } else {
                        return std::unexpected(std::format("Path does not exist: {}", raw_pos));
                    }
                }
            }

            auto params = std::make_unique<geosun::splat::core::param::TrainingParameters>();
            params->include_provenance = !no_provenance;
            if (gpu_device_flag) {
                const int dev = ::args::get(gpu_device_flag);
                if (dev < 0) {
                    return std::unexpected("--gpu must be a non-negative integer");
                }
                if (const auto gpu_res = geosun::splat::core::select_cuda_device(dev, 0); !gpu_res) {
                    return std::unexpected(std::string(gpu_res.error().user_message()));
                }
                params->gpu_device = dev;
            }

            // Resolve paths (no implicit <data_dir>/trainer.json auto-discovery; pass --config explicitly).
            std::filesystem::path resolved_data_path;
            if (data_path && !::args::get(data_path).empty()) {
                resolved_data_path = absolute_input_path(::args::get(data_path));
            } else if (!pos_data_path.empty()) {
                resolved_data_path = pos_data_path;
            }

            std::filesystem::path resolved_config_path;
            if (config_file && !::args::get(config_file).empty()) {
                resolved_config_path = absolute_input_path(::args::get(config_file));
            } else if (!pos_config_path.empty()) {
                resolved_config_path = pos_config_path;
            }

            std::filesystem::path resolved_view_path;
            if (view_flag && !::args::get(view_flag).empty()) {
                auto view_res = resolve_view_file(geosun::splat::core::utf8_to_path(::args::get(view_flag)));
                if (!view_res) {
                    return std::unexpected(view_res.error());
                }
                resolved_view_path = std::move(*view_res);
            } else if (!pos_view_path.empty()) {
                auto view_res = resolve_view_file(pos_view_path);
                if (!view_res) {
                    return std::unexpected(view_res.error());
                }
                resolved_view_path = std::move(*view_res);
            }
            if (!resolved_view_path.empty()) {
                params->view_paths.push_back(resolved_view_path);
            }

            const bool has_output_flag = output_path && !::args::get(output_path).empty();
            std::filesystem::path resolved_output_path;
            if (has_output_flag) {
                resolved_output_path = geosun::splat::core::utf8_to_path(::args::get(output_path));
            }

            const bool is_eval_only = eval_only_model && !::args::get(eval_only_model).empty();
            const bool is_headless =
                !gui_available || out.invoked_as_headless_alias || bool(headless) || is_eval_only;
            if (is_headless && !resolved_view_path.empty()) {
                return std::unexpected("--view cannot be used in headless mode");
            }
            if (is_eval_only) {
                const auto model_path = absolute_input_path(::args::get(eval_only_model));
                if (!geosun::splat::core::native_fs::is_regular_file(model_path)) {
                    return std::unexpected(std::format("ERROR: --eval-only model file does not exist: {}",
                                                       geosun::splat::core::path_to_utf8(model_path)));
                }
                params->eval_only_model_path = model_path;
            }
            if (is_headless && resolved_data_path.empty()) {
                return std::unexpected(std::format(
                    "ERROR: Headless mode requires --data-path\n\n{}", parser.Help()));
            }
            if (is_headless && !has_output_flag) {
                return std::unexpected(std::format(
                    "ERROR: Training mode requires both --data-path and --output-path\n\n{}", parser.Help()));
            }

            if (!resolved_data_path.empty()) {
                params->dataset.data_path = resolved_data_path;
            }
            if (has_output_flag) {
                params->dataset.output_path = resolved_output_path;
                params->dataset.output_path_explicit = true;
                if (is_headless) {
                    std::error_code ec;
                    geosun::splat::core::native_fs::create_directories(params->dataset.output_path, ec);
                    if (ec) {
                        return std::unexpected(std::format(
                            "Failed to create output directory '{}': {}",
                            geosun::splat::core::path_to_utf8(params->dataset.output_path), ec.message()));
                    }
                }
            }

            // Validate early flags before loading JSON config
            if (init_path) {
                const auto path_str = ::args::get(init_path);
                if (!geosun::splat::core::native_fs::exists(geosun::splat::core::utf8_to_path(path_str))) {
                    return std::unexpected(std::format("Initialization file does not exist: {}", path_str));
                }
                params->init_path = geosun::splat::core::path_to_utf8(absolute_input_path(path_str));
            }
            if (resume_path) {
                if (!is_headless) {
                    return std::unexpected("--resume requires --headless");
                }
                if (!resolved_view_path.empty()) {
                    return std::unexpected("--resume cannot be combined with --view");
                }
                if (init_path) {
                    return std::unexpected("--resume cannot be combined with --init");
                }
                if (is_eval_only) {
                    return std::unexpected("--resume cannot be combined with --eval-only");
                }
                const auto path_str = ::args::get(resume_path);
                if (!geosun::splat::core::native_fs::is_regular_file(geosun::splat::core::utf8_to_path(path_str))) {
                    return std::unexpected(std::format("Resume checkpoint does not exist: {}", path_str));
                }
                params->resume_checkpoint = absolute_input_path(path_str);
            }
            if (cropbox) {
                const auto box = geosun::splat::core::param::parse_cropbox_bounds(::args::get(cropbox));
                if (!box) {
                    return std::unexpected(std::format(
                        "Invalid --cropbox '{}'. A box needs six numbers x0,y0,z0,x1,y1,z1 with each minimum below its maximum",
                        ::args::get(cropbox)));
                }
                params->cropbox = *box;
                if (!cropbox_rotation) {
                    params->cropbox_rotation = std::nullopt;
                }
            }
            if (cropbox_rotation) {
                const auto rotation = geosun::splat::core::param::parse_cropbox_rotation(::args::get(cropbox_rotation));
                if (!rotation) {
                    return std::unexpected(std::format(
                        "Invalid --cropbox-rotation '{}'. A rotation needs three finite numbers rx,ry,rz in degrees",
                        ::args::get(cropbox_rotation)));
                }
                params->cropbox_rotation = *rotation;
            }
            if (sog_iterations) {
                params->sog_iterations = ::args::get(sog_iterations);
                if (params->sog_iterations < 1) {
                    return std::unexpected("Invalid SOG options");
                }
            }
            if (export_formats) {
                auto formats = parse_export_format_list(::args::get(export_formats));
                if (!formats) {
                    return std::unexpected(formats.error());
                }
                params->export_formats = std::move(*formats);
            }
            if (cancel_event) {
                params->cancel_event_name = ::args::get(cancel_event);
            }
            if (progress_file) {
                params->progress_file = geosun::splat::core::utf8_to_path(::args::get(progress_file));
            }
            if (export_background_variants) {
                params->export_background_variants = true;
            }
            if (skip_export_on_cancel) {
                params->skip_export_on_cancel = true;
            }
            if (max_width && ::args::get(max_width) < 0) {
                return std::unexpected("ERROR: --max-width must be 0 or greater");
            }

            std::optional<geosun::splat::core::param::BackgroundMode> parsed_bg_mode;
            if (bg_mode) {
                parsed_bg_mode = parse_bg_mode(::args::get(bg_mode));
                if (!parsed_bg_mode) {
                    return std::unexpected("ERROR: --bg-mode must be one of solid, solidcolor, or skybox");
                }
            }
            std::optional<std::array<float, 3>> parsed_bg_color;
            if (bg_color) {
                parsed_bg_color = parse_bg_color(::args::get(bg_color));
                if (!parsed_bg_color) {
                    return std::unexpected("ERROR: --bg-color must be #RRGGBB or (R,G,B) with 0-255 channels");
                }
            }

            std::optional<std::vector<size_t>> eval_steps_val;
            if (cli_option_present({"--eval-steps"})) {
                auto steps = parse_iteration_list(::args::get(eval_steps), "--eval-steps");
                if (!steps) {
                    return std::unexpected(steps.error());
                }
                eval_steps_val = std::move(*steps);
            }
            std::optional<std::string> eval_mask_val;
            if (cli_option_present({"--eval-mask"})) {
                auto parsed = parse_eval_mask(::args::get(eval_mask));
                if (!parsed) {
                    return std::unexpected(parsed.error());
                }
                eval_mask_val = std::move(*parsed);
            }
            std::optional<std::string> eval_mask_report_val;
            if (cli_option_present({"--eval-mask-report"})) {
                auto parsed = parse_eval_mask_report(::args::get(eval_mask_report));
                if (!parsed) {
                    return std::unexpected(parsed.error());
                }
                eval_mask_report_val = std::move(*parsed);
            }

            // Load explicit --config or apply built-in defaults
            if (!resolved_config_path.empty()) {
                params->optimization.config_file = geosun::splat::core::path_to_utf8(resolved_config_path);
                const auto opt_result = geosun::splat::core::param::read_optim_params_from_json(
                    resolved_config_path, params->overrides);
                if (!opt_result) {
                    return std::unexpected(std::format("Config load failed: {}", opt_result.error()));
                }
                params->optimization = *opt_result;
                params->optimization.config_file = geosun::splat::core::path_to_utf8(resolved_config_path);
                if (params->overrides.cropbox && !params->cropbox.has_value()) {
                    params->cropbox = params->overrides.cropbox;
                    if (!params->cropbox_rotation.has_value()) {
                        params->cropbox_rotation = params->overrides.cropbox_rotation;
                    }
                }
            } else {
                params->optimization = default_training_parameters().optimization;
            }

            params->dataset.loading_params = geosun::splat::core::param::LoadingParams{};

            // Apply config dataset section underneath CLI overrides; paths come from CLI only.
            if (!params->overrides.dataset_json.empty()) {
                auto config_dataset = nlohmann::json::parse(params->overrides.dataset_json, nullptr, false);
                if (config_dataset.is_object()) {
                    for (const char* key : {"data_path", "output_folder", "output_path"}) {
                        config_dataset.erase(key);
                    }
                    geosun::splat::core::param::ExplicitTrainingOverrides dataset_only;
                    dataset_only.dataset_json = config_dataset.dump();
                    geosun::splat::core::param::apply_explicit_training_overrides(*params, dataset_only);
                }
            }

            // Apply CLI overrides, run scene_policy honoring both CLI and --config explicit keys, and merge overlay.
            {
                auto& opt = params->optimization;
                auto& ds = params->dataset;

                std::vector<const char*> opt_keys;
                std::vector<const char*> ds_keys;
                auto note_opt = [&](const char* key, const bool present) {
                    if (present)
                        opt_keys.push_back(key);
                };
                auto note_ds = [&](const char* key, const bool present) {
                    if (present)
                        ds_keys.push_back(key);
                };

                const bool steps_scaler_present = cli_option_present({"--steps-scaler"});
                if (steps_scaler_present) {
                    opt.steps_scaler = ::args::get(steps_scaler);
                    opt.image_count_scaler = 1.0f;
                }
                opt.apply_step_scaling();

                const bool iterations_present = cli_option_present({"-i", "--iter"});
                const std::optional<size_t> cli_iterations_val =
                    iterations_present ? std::optional<size_t>(::args::get(iterations)) : std::nullopt;
                params->cli_iterations_set = iterations_present;
                params->cli_step_values_set =
                    iterations_present || (eval_steps_val && !eval_steps_val->empty());

                if (resize_factor) {
                    ds.resize_factor = ::args::get(resize_factor);
                } else if (!params->overrides.has_dataset_key("resize_factor")) {
                    ds.resize_factor = geosun::splat::core::param::DatasetConfig{}.resize_factor;
                }
                if (max_width) {
                    ds.max_width = ::args::get(max_width);
                } else if (!params->overrides.has_dataset_key("max_width")) {
                    ds.max_width = geosun::splat::core::param::DatasetConfig{}.max_width;
                }

                const bool max_cap_present = cli_option_present({"--max-cap"});
                const bool images_present = cli_option_present({"--images"});
                const bool test_every_present = cli_option_present({"--test-every"});
                const bool val_list_present = cli_option_present({"--val-list"});
                const bool seed_present = cli_option_present({"--seed"});
                const bool mask_mode_present = cli_option_present({"--mask-mode"});
                const bool output_name_present = cli_option_present({"--output-name"});

                if (max_cap_present) opt.max_cap = ::args::get(max_cap);
                if (seed_present) opt.seed = ::args::get(seed_flag);
                if (full_budget_schedule_flag) opt.full_budget_schedule = true;
                if (images_present) ds.images = ::args::get(images_folder);
                if (test_every_present) ds.test_every = ::args::get(test_every);
                if (val_list_present) {
                    const auto vpath = absolute_input_path(::args::get(val_list_flag));
                    if (!geosun::splat::core::native_fs::is_regular_file(vpath)) {
                        return std::unexpected(std::format("ERROR: --val-list file does not exist: {}",
                                                           geosun::splat::core::path_to_utf8(vpath)));
                    }
                    ds.val_list_path = vpath;
                }
                if (output_name_present) ds.output_name = ::args::get(output_name);
                if (crop) opt.crop_to_cropbox = true;
                if (export_background) opt.export_background = true;
                if (no_export_background) opt.export_background = false;
                if (parsed_profile_start) opt.profile_start_iter = *parsed_profile_start;
                if (parsed_profile_stop) opt.profile_stop_iter = *parsed_profile_stop;
                if (no_exposure_correction) opt.use_exposure_correction = false;
                if (no_calibration_correction) opt.calibration_correction = false;
                if (enable_eval || is_eval_only) opt.enable_eval = true;
                if (eval_all) {
                    opt.eval_all = true;
                    opt.enable_eval = true;
                }
                if (eval_flip) opt.eval_flip = true;
                if (eval_align_flag) opt.eval_align = true;
                if (eval_photo_align_flag) opt.eval_photo_align = true;
                if (eval_mask_val) opt.eval_mask = *eval_mask_val;
                if (eval_mask_report_val) opt.eval_mask_report = *eval_mask_report_val;
                if (eval_mask_val && eval_mask_val->empty()) {
                    opt.eval_mask_report.clear();
                }
                opt.headless = is_headless;
                if (no_save_eval_images) opt.enable_save_eval_images = false;
                if (keep_all_checkpoints) opt.keep_all_checkpoints = true;
                if (parsed_bg_mode) opt.bg_mode = *parsed_bg_mode;
                if (parsed_bg_color) {
                    opt.bg_color = *parsed_bg_color;
                    params->cli_bg_color_set = true;
                }
                if (eval_steps_val && !eval_steps_val->empty()) {
                    opt.eval_steps = *eval_steps_val;
                }
                if (mask_mode_present) opt.mask_mode = ::args::get(mask_mode);
                if (use_depth_loss) opt.use_depth_loss = true;
                if (no_depth_loss) opt.use_depth_loss = false;
                if (use_normal_loss) opt.use_normal_loss = true;
                if (no_normal_loss) opt.use_normal_loss = false;
                ds.invert_masks = opt.invert_masks;
                ds.mask_threshold = opt.mask_threshold;

                // Apply scene.dat policy while preserving explicit keys from both CLI and --config.
                {
                    std::error_code ec;
                    const auto bundle_path = !resolved_data_path.empty()
                                                 ? (resolved_data_path / "scene.dat")
                                                 : std::filesystem::path{};
                    if (!bundle_path.empty() && geosun::splat::core::native_fs::is_regular_file(bundle_path, ec)) {
                        if (!params->gpu_device.has_value()) {
                            (void)geosun::splat::core::select_cuda_device(std::nullopt, 0);
                        }
                        const auto bundle = geosun::splat::io::read_scene_bundle_cached(bundle_path);
                        if (!bundle) {
                            return std::unexpected(bundle.error());
                        }
                        const bool cfg_iterations_present = params->overrides.has_optimization_key("iterations");
                        const bool cfg_max_cap_present = params->overrides.has_optimization_key("max_cap");
                        const bool cfg_steps_scaler_present = params->overrides.has_optimization_key("steps_scaler");
                        const bool cfg_use_depth_loss_present = params->overrides.has_optimization_key("use_depth_loss");
                        const bool cfg_use_normal_loss_present = params->overrides.has_optimization_key("use_normal_loss");
                        const bool cfg_cropbox_present = params->overrides.cropbox.has_value();

                        geosun::splat::io::ScenePolicyOptions policy_opts;
                        policy_opts.apply_adaptive_schedule = true;
                        if (cli_iterations_val) {
                            policy_opts.explicit_iterations = *cli_iterations_val;
                        } else if (cfg_iterations_present && !steps_scaler_present && !cfg_steps_scaler_present) {
                            policy_opts.explicit_iterations = opt.iterations;
                        }
                        if (max_cap_present) {
                            policy_opts.explicit_max_cap = ::args::get(max_cap);
                        } else if (cfg_max_cap_present) {
                            policy_opts.explicit_max_cap = opt.max_cap;
                        }
                        policy_opts.explicit_steps_scaler =
                            steps_scaler_present || (cfg_steps_scaler_present && !cli_iterations_val.has_value());
                        policy_opts.explicit_use_depth_loss =
                            bool(use_depth_loss) || bool(no_depth_loss) || cfg_use_depth_loss_present;
                        policy_opts.explicit_use_normal_loss =
                            bool(use_normal_loss) || bool(no_normal_loss) || cfg_use_normal_loss_present;
                        policy_opts.explicit_cropbox =
                            bool(cropbox) || cfg_cropbox_present || params->cropbox.has_value();
                        policy_opts.lock_full_budget = opt.full_budget_schedule;
                        if (const auto res =
                                geosun::splat::io::apply_scene_bundle_policy(*params, **bundle, policy_opts);
                            !res) {
                            return std::unexpected(res.error());
                        }
                    } else if (cli_iterations_val) {
                        const bool custom_steps_given =
                            steps_scaler_present || (eval_steps_val && !eval_steps_val->empty());
                        if (!custom_steps_given && opt.iterations != *cli_iterations_val) {
                            try {
                                opt.steps_scaler = 1.0f;
                                opt = opt.scaled_to_iterations(*cli_iterations_val);
                                opt.image_count_scaler = 1.0f;
                            } catch (const std::exception& e) {
                                return std::unexpected(std::format("Invalid iteration schedule: {}", e.what()));
                            }
                        } else {
                            opt.iterations = *cli_iterations_val;
                        }
                    }
                }

                note_ds("resize_factor", static_cast<bool>(resize_factor));
                note_ds("max_width", static_cast<bool>(max_width));
                note_ds("images", images_present);
                note_ds("test_every", test_every_present);
                note_ds("val_list_path", val_list_present);
                note_ds("output_name", output_name_present);

                note_opt("iterations", iterations_present);
                note_opt("max_cap", max_cap_present);
                note_opt("steps_scaler", steps_scaler_present);
                note_opt("export_background", bool(export_background) || bool(no_export_background));
                note_opt("crop_to_cropbox", bool(crop));
                note_opt("profile_start_iter", parsed_profile_start.has_value());
                note_opt("profile_stop_iter", parsed_profile_stop.has_value());
                note_opt("use_exposure_correction", bool(no_exposure_correction));
                note_opt("calibration_correction", bool(no_calibration_correction));
                note_opt("enable_eval", bool(enable_eval) || bool(eval_all) || is_eval_only);
                note_opt("eval_all", bool(eval_all));
                note_opt("eval_flip", bool(eval_flip));
                note_opt("eval_align", bool(eval_align_flag));
                note_opt("eval_photo_align", bool(eval_photo_align_flag));
                note_opt("full_budget_schedule", bool(full_budget_schedule_flag));
                note_opt("seed", seed_present);
                note_opt("eval_mask", eval_mask_val.has_value());
                note_opt("eval_mask_report",
                         eval_mask_report_val.has_value() || (eval_mask_val && eval_mask_val->empty()));
                note_opt("headless", bool(headless));
                note_opt("enable_save_eval_images", bool(no_save_eval_images));
                note_opt("keep_all_checkpoints", bool(keep_all_checkpoints));
                note_opt("bg_mode", parsed_bg_mode.has_value());
                note_opt("bg_color", parsed_bg_color.has_value());
                note_opt("eval_steps", eval_steps_val && !eval_steps_val->empty());
                note_opt("mask_mode", mask_mode_present);
                note_opt("use_depth_loss", bool(use_depth_loss) || bool(no_depth_loss));
                note_opt("use_normal_loss", bool(use_normal_loss) || bool(no_normal_loss));

                if (!opt_keys.empty()) {
                    const auto serialized = opt.to_json();
                    nlohmann::json cli_opt;
                    for (const char* key : opt_keys) {
                        if (serialized.contains(key)) {
                            cli_opt[key] = serialized[key];
                        }
                    }
                    if (!cli_opt.empty()) {
                        geosun::splat::core::param::merge_explicit_json_overlay(
                            params->overrides.optimization_json, cli_opt.dump());
                    }
                }
                if (!ds_keys.empty()) {
                    const auto serialized = ds.to_json();
                    nlohmann::json cli_ds;
                    for (const char* key : ds_keys) {
                        if (serialized.contains(key)) {
                            cli_ds[key] = serialized[key];
                        }
                    }
                    if (!cli_ds.empty()) {
                        geosun::splat::core::param::merge_explicit_json_overlay(
                            params->overrides.dataset_json, cli_ds.dump());
                    }
                }
            }

            // Post-override semantic validations
            if (params->cropbox_rotation && !params->cropbox) {
                return std::unexpected(
                    "--cropbox-rotation turns the --cropbox box about its centre: it needs --cropbox");
            }
            if (flag_given("--crop") && !params->cropbox) {
                return std::unexpected(
                    "--crop removes the splats outside the training crop box when training completes and when exporting: "
                    "it needs --cropbox");
            }
            if (flag_given("--eval-steps") && !params->optimization.enable_eval) {
                return std::unexpected("--eval-steps needs --eval or --eval-all; without them no evaluation runs");
            }
            if (flag_given("--eval-mask") && !params->optimization.enable_eval) {
                return std::unexpected("--eval-mask needs --eval or --eval-all; without them no evaluation runs");
            }
            if (flag_given("--eval-flip") && !params->optimization.enable_eval) {
                return std::unexpected("--eval-flip needs --eval or --eval-all; without them no evaluation runs");
            }
            if (flag_given("--eval-align") && !params->optimization.enable_eval) {
                return std::unexpected("--eval-align needs --eval, --eval-all, or --eval-only");
            }
            if (flag_given("--eval-photo-align") && !params->optimization.enable_eval) {
                return std::unexpected("--eval-photo-align needs --eval, --eval-all, or --eval-only");
            }
            if (flag_given("--val-list") && !params->optimization.enable_eval) {
                return std::unexpected("--val-list needs --eval or --eval-only");
            }
            if (flag_given("--val-list") && params->optimization.eval_all) {
                return std::unexpected("--val-list selects held-out images and cannot be combined with --eval-all");
            }
            if (flag_given("--val-list") && flag_given("--test-every")) {
                return std::unexpected("--val-list cannot be combined with --test-every");
            }
            if (flag_given("--eval-mask-report") && !params->optimization.enable_eval) {
                return std::unexpected("--eval-mask-report needs --eval or --eval-all; without them no evaluation runs");
            }
            if (flag_given("--eval-mask-report") && params->optimization.eval_mask.empty()) {
                return std::unexpected("--eval-mask-report needs --eval-mask");
            }
            if (params->optimization.eval_all && flag_given("--test-every")) {
                return std::unexpected(
                    "--test-every selects held-out images; --eval-all trains on every image and evaluates all of them");
            }

            if (const auto err = params->validate(); !err.empty()) {
                return std::unexpected("ERROR: " + err);
            }

            out.mode = is_eval_only ? AppMode::HeadlessEvalOnly
                                    : (is_headless ? AppMode::HeadlessTrain : AppMode::Gui);
            out.data_path = params->dataset.data_path;
            out.config_path = resolved_config_path;
            out.view_path = resolved_view_path;
            out.output_path = params->dataset.output_path;
            out.log_root_output_path = out.output_path;
            out.output_path_explicit = params->dataset.output_path_explicit;
            out.params = std::move(params);
            return out;
        } catch (const std::exception& e) {
            return std::unexpected(std::format("Unexpected error during argument parsing: {}", e.what()));
        }
    }

} // namespace geosun::splat::app
#endif
