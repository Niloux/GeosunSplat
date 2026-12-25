/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "app/cli_parser.hpp"

#include "app/runtime_context.hpp"
#include "core/cuda_device.hpp"
#include "core/native_fs.hpp"
#include "core/path_utils.hpp"
#include "product_identity.hpp"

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

namespace lfs::app {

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
            auto p = lfs::core::utf8_to_path(raw);
            if (!p.is_absolute()) {
                p = std::filesystem::absolute(p, ec);
            }
            auto canonical = lfs::core::native_fs::weakly_canonical(p, ec);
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
            std::vector<lfs::core::param::OutputFormat>& out) {
            using lfs::core::param::OutputFormat;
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

        ParsedCli out;
        std::string data_path_str;
        std::string output_path_str;
        std::string output_name_str;
        std::string cancel_event_str;
        std::string progress_file_str;
        std::string config_path_str;
        std::vector<lfs::core::param::OutputFormat> export_formats;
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
            if (flag == "-c" || flag == "--config") {
                const auto val = consume_value();
                if (!val)
                    return std::unexpected(val.error());
                config_path_str = std::string(*val);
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

        auto params = [&]() -> std::unique_ptr<lfs::core::param::TrainingParameters> {
            if (config_path_str.empty()) {
                return std::make_unique<lfs::core::param::TrainingParameters>(
                    default_training_parameters());
            }
            auto loaded = lfs::core::param::read_training_parameters_from_json(
                absolute_input_path(config_path_str), default_training_parameters());
            if (!loaded) {
                return nullptr;
            }
            auto built = std::make_unique<lfs::core::param::TrainingParameters>(std::move(*loaded));
            built->optimization.config_file = config_path_str;
            return built;
        }();
        if (!params) {
            return std::unexpected(std::format("Cannot load training config: {}", config_path_str));
        }
        params->include_provenance = false;
        params->optimization.headless = true;

        const std::filesystem::path resolved_data_path = absolute_input_path(data_path_str);
        const std::filesystem::path resolved_output_path = lfs::core::utf8_to_path(output_path_str);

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
            params->progress_file = lfs::core::utf8_to_path(progress_file_str);
        }

        params->gpu_device = cli_gpu;
        if (cli_gpu.has_value()) {
            if (const auto gpu_res = lfs::core::select_cuda_device(cli_gpu, 0); !gpu_res) {
                return std::unexpected(std::string(gpu_res.error().user_message()));
            }
        } else {
            (void)lfs::core::select_cuda_device(std::nullopt, 0);
        }

        const auto bundle = lfs::io::read_scene_bundle_cached(resolved_data_path / "scene.dat");
        if (!bundle) {
            return std::unexpected(bundle.error());
        }

        lfs::io::ScenePolicyOptions policy_opts;
        policy_opts.apply_adaptive_schedule = true;
        if (cli_iter) {
            policy_opts.explicit_iterations = static_cast<size_t>(*cli_iter);
            params->cli_iterations_set = true;
            params->cli_step_values_set = true;
        }
        if (cli_max_cap) {
            policy_opts.explicit_max_cap = *cli_max_cap;
        }
        if (const auto res = lfs::io::apply_scene_bundle_policy(*params, **bundle, policy_opts); !res) {
            return std::unexpected(res.error());
        }

        if (const auto err = params->validate(); !err.empty()) {
            return std::unexpected("Invalid parameters: " + err);
        }

        {
            std::error_code ec;
            lfs::core::native_fs::create_directories(params->dataset.output_path, ec);
            if (ec) {
                return std::unexpected(std::format(
                    "Failed to create output directory '{}'",
                    lfs::core::path_to_utf8(params->dataset.output_path)));
            }
        }

        out.mode = AppMode::HeadlessTrain;
        out.data_path = params->dataset.data_path;
        out.output_path = params->dataset.output_path;
        out.output_path_explicit = true;
        out.params = std::move(params);
        return out;
    }

} // namespace lfs::app

#else

#include "core/environment.hpp"
#include "core/error.hpp"
#include "core/logger.hpp"
#include "core/optimization_properties.hpp"
#include "core/property_registry.hpp"
#include "io/scene_bundle.hpp"
#include "io/scene_policy.hpp"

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
#include <set>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace lfs::app {

    namespace {

        enum class OptimizationCliParseType {
            Bool,
            Integer,
            Float,
            String,
            Enum,
        };

        struct OptimizationCliBinding {
            std::string_view flag;
            std::string_view property_id;
            OptimizationCliParseType parse_type;
            bool inverted = false;
            std::string_view help_suffix;
            std::string_view registry_default_alias;
            std::string_view cli_default_alias;
        };

        constexpr std::array OPTIMIZATION_CLI_BINDINGS{
            OptimizationCliBinding{"--iter", "iterations", OptimizationCliParseType::Integer, false, "; cannot be combined with --steps-scaler"},
            OptimizationCliBinding{"--strategy", "strategy", OptimizationCliParseType::String, false, "; legacy aliases: mnrf, lfs"},
            OptimizationCliBinding{"--sh-degree", "sh_degree", OptimizationCliParseType::Integer},
            OptimizationCliBinding{"--sh-degree-interval", "sh_degree_interval", OptimizationCliParseType::Integer},
            OptimizationCliBinding{"--sb-lobes", "sb_lobes", OptimizationCliParseType::Integer, false, " [0-8]; uses the gsplat rasterizer (--gut)"},
            OptimizationCliBinding{"--sb-params-lr", "sb_params_lr", OptimizationCliParseType::Float},
            OptimizationCliBinding{"--sb-color-reg", "sb_color_reg", OptimizationCliParseType::Float},
            OptimizationCliBinding{"--sb-chroma-reg", "sb_chroma_reg", OptimizationCliParseType::Float},
            OptimizationCliBinding{"--sb-min-beta", "sb_min_beta", OptimizationCliParseType::Float},
            OptimizationCliBinding{"--sb-start-iter", "sb_start_iter", OptimizationCliParseType::Integer},
            OptimizationCliBinding{"--sb-strip-on-export", "sb_strip_on_export", OptimizationCliParseType::Bool},
            OptimizationCliBinding{"--no-sb-strip-on-export", "sb_strip_on_export", OptimizationCliParseType::Bool, true},
            OptimizationCliBinding{"--export-sh-degree", "export_sh_degree", OptimizationCliParseType::Integer, false,
                                   " [-1..3]; -1 keeps model SH degree"},
            OptimizationCliBinding{"--export-background", "export_background", OptimizationCliParseType::Bool},
            OptimizationCliBinding{"--no-export-background", "export_background", OptimizationCliParseType::Bool, true},
            OptimizationCliBinding{"--morton-reorder-interval", "morton_reorder_interval", OptimizationCliParseType::Integer},
            OptimizationCliBinding{"--max-cap", "max_cap", OptimizationCliParseType::Integer},
            OptimizationCliBinding{"--min-opacity", "min_opacity", OptimizationCliParseType::Float},
            OptimizationCliBinding{"--cropbox-lr-scale", "cropbox_lr_scale", OptimizationCliParseType::Float},
            OptimizationCliBinding{"--cropbox-loss-weight", "cropbox_loss_weight", OptimizationCliParseType::Float},
            OptimizationCliBinding{"--cropbox-growth-inside", "cropbox_growth_inside", OptimizationCliParseType::Float},
            OptimizationCliBinding{"--crop", "crop_to_cropbox", OptimizationCliParseType::Bool},
            OptimizationCliBinding{"--thin-structure-weight", "thin_structure_weight", OptimizationCliParseType::Float},
            OptimizationCliBinding{"--late-lr-anneal", "late_lr_anneal", OptimizationCliParseType::Float},
            OptimizationCliBinding{"--gradient-loss-weight", "gradient_loss_weight", OptimizationCliParseType::Float},
            OptimizationCliBinding{"--densify-structure-weight", "densify_structure_weight", OptimizationCliParseType::Float},
            OptimizationCliBinding{"--color-variance-weight", "color_variance_weight", OptimizationCliParseType::Float},
            OptimizationCliBinding{"--gut-vis-opacity-entropy-reg", "gut_vis_opacity_entropy_reg", OptimizationCliParseType::Float, false,
                                   "; GUT MRNF with pixel-error densification, 0 disables (default)"},
            OptimizationCliBinding{"--color-variance-warmup-iters", "color_variance_warmup_iters", OptimizationCliParseType::Integer},
            OptimizationCliBinding{"--opacity-decay-rendered-only", "opacity_decay_rendered_only", OptimizationCliParseType::Bool},
            OptimizationCliBinding{"--no-opacity-decay-rendered-only", "opacity_decay_rendered_only", OptimizationCliParseType::Bool, true},
            OptimizationCliBinding{"--steps-scaler", "steps_scaler", OptimizationCliParseType::Float, false, "; cannot be combined with --iter"},
            OptimizationCliBinding{"--no-error-map", "use_error_map", OptimizationCliParseType::Bool, true},
            OptimizationCliBinding{"--densify-error-map", "densify_error_map", OptimizationCliParseType::Enum, false, "; values: ssim, ssim_cs"},
            OptimizationCliBinding{"--max-screen-share", "max_screen_share", OptimizationCliParseType::Float},
            OptimizationCliBinding{"--screen-share-penalty", "screen_share_penalty", OptimizationCliParseType::Float},
            OptimizationCliBinding{"--no-edge-map", "use_edge_map", OptimizationCliParseType::Bool, true},
            OptimizationCliBinding{"--growth-exchange", "growth_exchange", OptimizationCliParseType::Bool},
            OptimizationCliBinding{"--no-growth-exchange", "growth_exchange", OptimizationCliParseType::Bool, true},
            OptimizationCliBinding{"--bg-mode", "bg_mode", OptimizationCliParseType::Enum, false,
                                   "; values: solidcolor, modulation, image, random, skybox", "solid_color", "solidcolor"},
            OptimizationCliBinding{"--random", "random", OptimizationCliParseType::Bool},
            OptimizationCliBinding{"--init-num-pts", "init_num_pts", OptimizationCliParseType::Integer},
            OptimizationCliBinding{"--init-extent", "init_extent", OptimizationCliParseType::Float},
            OptimizationCliBinding{"--mask-mode", "mask_mode", OptimizationCliParseType::Enum, false,
                                   "; values: none, segment, ignore, segment_and_ignore, alpha_consistent"},
            OptimizationCliBinding{"--invert-masks", "invert_masks", OptimizationCliParseType::Bool},
            OptimizationCliBinding{"--no-alpha-as-mask", "use_alpha_as_mask", OptimizationCliParseType::Bool, true},
            OptimizationCliBinding{"--use-depth-loss", "use_depth_loss", OptimizationCliParseType::Bool},
            OptimizationCliBinding{"--depth-loss-weight", "depth_loss_weight", OptimizationCliParseType::Float},
            OptimizationCliBinding{"--depth-loss-mode", "depth_loss_mode", OptimizationCliParseType::String},
            OptimizationCliBinding{"--no-depth-auto-generate", "depth_auto_generate", OptimizationCliParseType::Bool, true},
            OptimizationCliBinding{"--use-normal-loss", "use_normal_loss", OptimizationCliParseType::Bool},
            OptimizationCliBinding{"--no-normal-auto-generate", "normal_auto_generate", OptimizationCliParseType::Bool, true},
            OptimizationCliBinding{"--normal-loss-weight", "normal_loss_weight", OptimizationCliParseType::Float},
            OptimizationCliBinding{"--normal-consistency-weight", "normal_consistency_weight", OptimizationCliParseType::Float},
            OptimizationCliBinding{"--depth-distortion-weight", "depth_distortion_weight", OptimizationCliParseType::Float},
            OptimizationCliBinding{"--normal-flatten-weight", "normal_flatten_weight", OptimizationCliParseType::Float},
            OptimizationCliBinding{"--normal-start-fraction", "normal_start_fraction", OptimizationCliParseType::Float},
            OptimizationCliBinding{"--normal-end-fraction", "normal_end_fraction", OptimizationCliParseType::Float},
            OptimizationCliBinding{"--value-only-geometry-grad", "value_only_geometry_grad", OptimizationCliParseType::Bool},
            OptimizationCliBinding{"--no-value-only-geometry-grad", "value_only_geometry_grad", OptimizationCliParseType::Bool, true},
            OptimizationCliBinding{"--ppisp-holdout-appearance", "ppisp_holdout_appearance", OptimizationCliParseType::Enum},
            OptimizationCliBinding{"--normal-loss-space", "normal_loss_space", OptimizationCliParseType::Enum},
            OptimizationCliBinding{"--enable-sparsity", "enable_sparsity", OptimizationCliParseType::Bool},
            OptimizationCliBinding{"--popspa-target-count", "popspa_target_count", OptimizationCliParseType::Integer},
            OptimizationCliBinding{"--enable-mip", "mip_filter", OptimizationCliParseType::Bool},
            OptimizationCliBinding{"--bilateral-grid", "use_bilateral_grid", OptimizationCliParseType::Bool},
            OptimizationCliBinding{"--exposure-correction", "use_exposure_correction", OptimizationCliParseType::Bool},
            OptimizationCliBinding{"--no-exposure-correction", "use_exposure_correction", OptimizationCliParseType::Bool, true},
            OptimizationCliBinding{"--ppisp-adagrad-lr", "ppisp_adagrad_lr", OptimizationCliParseType::Float},
            OptimizationCliBinding{"--bilateral-grid-adagrad-lr", "bilateral_grid_adagrad_lr", OptimizationCliParseType::Float},
            OptimizationCliBinding{"--pose-opt", "pose_opt", OptimizationCliParseType::Bool},
            OptimizationCliBinding{"--no-calibration-correction", "calibration_correction", OptimizationCliParseType::Bool, true},
            OptimizationCliBinding{"--ppisp", "ppisp", OptimizationCliParseType::Bool},
            OptimizationCliBinding{"--ppisp-exif-exposure", "ppisp_exposure_from_exif", OptimizationCliParseType::Bool},
            OptimizationCliBinding{"--no-ppisp-exif-exposure", "ppisp_exposure_from_exif", OptimizationCliParseType::Bool, true},
            OptimizationCliBinding{"--ppisp-controller", "ppisp_use_controller", OptimizationCliParseType::Bool},
            OptimizationCliBinding{"--ppisp-freeze", "ppisp_freeze_from_sidecar", OptimizationCliParseType::Bool},
            OptimizationCliBinding{"--gut", "gut", OptimizationCliParseType::Bool},
            OptimizationCliBinding{"--eval", "enable_eval", OptimizationCliParseType::Bool},
            OptimizationCliBinding{"--keep-all-checkpoints", "keep_all_checkpoints", OptimizationCliParseType::Bool},
            OptimizationCliBinding{"--no-keep-all-checkpoints", "keep_all_checkpoints", OptimizationCliParseType::Bool, true},
            OptimizationCliBinding{"--session-colors", "session_colors", OptimizationCliParseType::Bool},
            OptimizationCliBinding{"--eval-all", "eval_all", OptimizationCliParseType::Bool},
            OptimizationCliBinding{"--eval-flip", "eval_flip", OptimizationCliParseType::Bool},
            OptimizationCliBinding{"--eval-green-infill", "eval_green_infill", OptimizationCliParseType::Bool},
            OptimizationCliBinding{"--eval-space", "eval_space", OptimizationCliParseType::Enum},
            OptimizationCliBinding{"--eval-bit-depth", "eval_bit_depth", OptimizationCliParseType::Enum},
            OptimizationCliBinding{"--eval-mask", "eval_mask", OptimizationCliParseType::String, false,
                                   ". Sources: mesh:<file> pixels covered by the mesh; bbox:x0,y0,z0,x1,y1,z1 pixels covered by the axis-aligned box with that minimum and maximum corner; cropbox pixels covered by the training model's crop box; masks:<folder> one mask per image, white pixels scored, found at the image's relative path in the folder, else by file name, as .png, .jpg, .jpeg, .mask.png or the image's own extension (a relative folder is resolved from the current directory); depth:near,far solid rendered pixels whose depth lies between near and far; points or points:radius,close pixels around the initial point cloud, each point drawn as a disk of radius pixels (default 2) with gaps up to twice close pixels filled (default 3); points:<file> the same around the points of a splat or point cloud PLY; splat:<file> pixels a splat PLY covers when rendered with its positions, sizes, rotations and opacities, counting pixels whose rendered opacity reaches --eval-mask-opacity; none clears a mask stored in a resumed checkpoint. Meshes, boxes, point files and splats use the dataset's coordinates"},
            OptimizationCliBinding{"--eval-mask-opacity", "eval_mask_opacity", OptimizationCliParseType::Float, false,
                                   ". Applies to splat:<file> masks. A splat's edges fade out gradually, so the rendered opacity drops from 1 inside the subject to 0 outside over a few pixels; the cutoff picks where along that falloff the mask boundary lies. 0.5 includes a thin rim of background around the outline, 0.85 follows the outline of opaque subjects closely, and values near 1 start trimming the subject's edges"},
            OptimizationCliBinding{"--headless", "headless", OptimizationCliParseType::Bool},
            OptimizationCliBinding{"--undistort", "undistort", OptimizationCliParseType::Bool},
        };

        std::string optimization_default_display(
            const OptimizationCliBinding& binding,
            const lfs::core::prop::PropertyMeta& meta) {
            if (!meta.getter) {
                throw std::runtime_error("Optimization property has no getter: " + meta.id);
            }
            auto defaults = lfs::core::param::OptimizationParameters::mrnf_defaults();
            const auto ref = lfs::core::prop::PropertyObjectRef::cpp(&defaults);
            const auto value = meta.getter(ref);

            std::string display;
            switch (meta.type) {
            case lfs::core::prop::PropType::Bool:
                display = std::any_cast<bool>(value) ? "true" : "false";
                break;
            case lfs::core::prop::PropType::Int:
                display = std::format("{}", std::any_cast<int>(value));
                break;
            case lfs::core::prop::PropType::SizeT:
                display = std::format("{}", std::any_cast<size_t>(value));
                break;
            case lfs::core::prop::PropType::Float:
                display = std::format("{}", std::any_cast<float>(value));
                break;
            case lfs::core::prop::PropType::String:
                display = std::any_cast<std::string>(value);
                if (display.empty()) {
                    display = "none";
                }
                break;
            case lfs::core::prop::PropType::Enum: {
                const int enum_value = std::any_cast<int>(value);
                const auto item = std::ranges::find_if(meta.enum_items, [enum_value](const auto& candidate) {
                    return candidate.value == enum_value;
                });
                if (item == meta.enum_items.end()) {
                    throw std::runtime_error("Invalid default for optimization enum: " + meta.id);
                }
                display = item->wire_value.empty() ? item->identifier : item->wire_value;
                break;
            }
            default:
                throw std::runtime_error("Unsupported CLI metadata type for optimization property: " + meta.id);
            }

            if (!binding.registry_default_alias.empty() && display == binding.registry_default_alias) {
                display = binding.cli_default_alias;
            }
            return display;
        }

        std::string optimization_cli_help(const std::string_view flag) {
            lfs::core::param::ensure_optimization_properties_registered();
            const auto binding = std::ranges::find(OPTIMIZATION_CLI_BINDINGS, flag, &OptimizationCliBinding::flag);
            if (binding == OPTIMIZATION_CLI_BINDINGS.end()) {
                throw std::invalid_argument("Unknown optimization CLI flag: " + std::string(flag));
            }
            const auto meta = lfs::core::prop::PropertyRegistry::instance().get_property(
                "optimization", std::string(binding->property_id));
            if (!meta) {
                throw std::runtime_error("Missing optimization property for CLI flag: " + std::string(flag));
            }
            return std::format("{}{}{} (default: {})",
                               binding->inverted ? "Disable: " : "",
                               meta->description,
                               binding->help_suffix,
                               optimization_default_display(*binding, *meta));
        }

        const std::set<std::string> VALID_STRATEGIES = {"mcmc", "mrnf", "mnrf", "lfs", "igs+"};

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
                lfs::core::path_to_utf8(lfs::core::utf8_to_path(argv0).stem()));
            return stem == "geosun_3dgs_train" || stem == "geosunsplat_headless" || stem == "lfs_train";
        }

        std::filesystem::path absolute_input_path(const std::string& value) {
            const auto path = lfs::core::utf8_to_path(value);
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
            "Pixel sets scored with the evaluation mask, as a comma list of mask (the mask), unmasked (every valid "
            "pixel, as without the mask) and inverted (the valid pixels outside the mask); only the listed sets are "
            "scored. The first set is the headline: its scores go to metrics.csv, the log and the GUI. Every listed set "
            "gets its own entry in per_image_metrics.json. Each view is rendered and its reference decoded once and SSIM "
            "reuses its full-image map; LPIPS and FLIP run once per set. Needs --eval-mask (default: mask)";

        std::expected<std::string, std::string> parse_eval_mask_report(const std::string_view value) {
            const auto sets = lfs::core::param::parse_eval_pixel_sets(value);
            if (!sets || sets->empty()) {
                return std::unexpected(std::format(
                    "Invalid --eval-mask-report '{}': {}. Use a comma list of mask, unmasked "
                    "and inverted, the headline set first, e.g. mask,unmasked,inverted",
                    value,
                    sets ? std::string("no set listed") : std::string(sets.error().user_message())));
            }
            std::string list;
            for (const auto set : *sets) {
                list += std::format("{}{}", list.empty() ? "" : ",", lfs::core::param::eval_pixel_set_name(set));
            }
            return list;
        }

        std::expected<std::string, std::string> parse_eval_mask(const std::string_view spec) {
            constexpr std::string_view expected =
                "Expected mesh:<file>, bbox:x0,y0,z0,x1,y1,z1, cropbox, masks:<folder>, depth:near,far, "
                "points:radius,close, points:<file>, splat:<file> or none";
            if (spec == "none") {
                return std::string{};
            }
            if (lfs::core::param::is_eval_mask_cropbox(spec)) {
                return std::string(spec);
            }
            if (const auto file = lfs::core::param::eval_mask_splat_file(spec)) {
                const auto normalized = lfs::core::param::normalize_eval_mask(spec);
                std::error_code error;
                if (!lfs::core::native_fs::is_regular_file(
                        lfs::core::utf8_to_path(std::string(*lfs::core::param::eval_mask_splat_file(normalized))),
                        error)) {
                    return std::unexpected(std::format("Evaluation splat file does not exist: {}", *file));
                }
                return normalized;
            }
            if (const auto file = lfs::core::param::eval_mask_points_file(spec)) {
                const auto normalized = lfs::core::param::normalize_eval_mask(spec);
                std::error_code error;
                if (!lfs::core::native_fs::is_regular_file(
                        lfs::core::utf8_to_path(std::string(*lfs::core::param::eval_mask_points_file(normalized))),
                        error)) {
                    return std::unexpected(std::format("Evaluation points file does not exist: {}", *file));
                }
                return normalized;
            }
            if (lfs::core::param::is_eval_mask_points(spec)) {
                if (!lfs::core::param::parse_eval_mask_points(spec)) {
                    return std::unexpected(std::format(
                        "Invalid --eval-mask '{}'. Points need whole numbers radius,close with radius 0..32 and close 0..64",
                        spec));
                }
                return lfs::core::param::normalize_eval_mask(spec);
            }
            if (lfs::core::param::is_eval_mask_depth(spec)) {
                if (!lfs::core::param::parse_eval_mask_depth(spec)) {
                    return std::unexpected(std::format(
                        "Invalid --eval-mask '{}'. A depth range needs near,far with 0 <= near < far",
                        spec));
                }
                return lfs::core::param::normalize_eval_mask(spec);
            }
            if (lfs::core::param::is_eval_mask_folder(spec)) {
                const auto normalized = lfs::core::param::normalize_eval_mask(spec);
                std::error_code error;
                if (lfs::core::param::eval_mask_folder(spec).empty() ||
                    !lfs::core::native_fs::is_directory(
                        lfs::core::utf8_to_path(std::string(lfs::core::param::eval_mask_folder(normalized))),
                        error)) {
                    return std::unexpected(std::format("Evaluation mask folder does not exist: {}", spec.substr(6)));
                }
                return normalized;
            }
            if (lfs::core::param::is_eval_mask_box(spec)) {
                if (!lfs::core::param::parse_eval_mask_box(spec)) {
                    return std::unexpected(std::format(
                        "Invalid --eval-mask '{}'. A box needs six numbers x0,y0,z0,x1,y1,z1 with each minimum below its maximum",
                        spec));
                }
                return lfs::core::param::normalize_eval_mask(spec);
            }
            const auto separator = spec.find(':');
            const auto source = separator == std::string_view::npos ? spec : spec.substr(0, separator);
            if (source != "mesh") {
                return std::unexpected(std::format("Invalid --eval-mask source '{}'. {}", source, expected));
            }
            if (separator == std::string_view::npos || separator + 1 == spec.size()) {
                return std::unexpected(std::format("Invalid --eval-mask. {}", expected));
            }
            const auto path = lfs::core::param::normalize_eval_mask(spec.substr(separator + 1));
            std::error_code error;
            if (!lfs::core::native_fs::is_regular_file(lfs::core::utf8_to_path(path), error)) {
                return std::unexpected(std::format("Evaluation mesh file does not exist: {}", path));
            }
            return path;
        }

        std::optional<lfs::core::param::BackgroundMode> parse_bg_mode(const std::string& mode) {
            using lfs::core::param::BackgroundMode;
            if (mode == "solidcolor")
                return BackgroundMode::SolidColor;
            if (mode == "modulation")
                return BackgroundMode::Modulation;
            if (mode == "image")
                return BackgroundMode::Image;
            if (mode == "random")
                return BackgroundMode::Random;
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

        std::expected<std::vector<bool>, std::string> parse_add_splat_freeze_modifiers(
            const std::vector<std::string>& args) {
            std::vector<bool> freeze;
            for (size_t i = 1; i < args.size(); ++i) {
                const auto& arg = args[i];
                if (arg == "--add-splat") {
                    if (i + 1 >= args.size()) {
                        return std::unexpected("--add-splat requires a path");
                    }
                    const bool frozen = (i + 2 < args.size() && args[i + 2] == "--freeze");
                    freeze.push_back(frozen);
                    i += frozen ? 2 : 1;
                    continue;
                }
                if (arg.starts_with("--add-splat=")) {
                    const bool frozen = (i + 1 < args.size() && args[i + 1] == "--freeze");
                    freeze.push_back(frozen);
                    if (frozen) {
                        ++i;
                    }
                    continue;
                }
                if (arg == "--freeze") {
                    return std::unexpected("--freeze must immediately follow --add-splat <path>");
                }
            }
            return freeze;
        }

        bool parse_log_level(const std::string& level_str, lfs::core::LogLevel& level, std::string& error) {
            const std::string normalized = to_lower_ascii(level_str);
            if (normalized == "trace")
                level = lfs::core::LogLevel::Trace;
            else if (normalized == "debug")
                level = lfs::core::LogLevel::Debug;
            else if (normalized == "info")
                level = lfs::core::LogLevel::Info;
            else if (normalized == "perf" || normalized == "performance")
                level = lfs::core::LogLevel::Performance;
            else if (normalized == "warn" || normalized == "warning")
                level = lfs::core::LogLevel::Warn;
            else if (normalized == "error")
                level = lfs::core::LogLevel::Error;
            else if (normalized == "critical")
                level = lfs::core::LogLevel::Critical;
            else if (normalized == "off")
                level = lfs::core::LogLevel::Off;
            else {
                error = std::format(
                    "Invalid log level '{}'. Use: trace, debug, info, perf, warn, error, critical, off",
                    level_str);
                return false;
            }
            return true;
        }

        std::optional<lfs::core::param::OutputFormat> parse_export_format(const std::string& str) {
            using lfs::core::param::OutputFormat;
            const std::string lower = to_lower_ascii(str);
            if (lower == "ply" || lower == ".ply")
                return OutputFormat::PLY;
            if (lower == "sog" || lower == ".sog")
                return OutputFormat::SOG;
            return std::nullopt;
        }

        std::expected<std::vector<lfs::core::param::OutputFormat>, std::string> parse_export_format_list(
            const std::string& formats_str) {
            std::vector<lfs::core::param::OutputFormat> formats;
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
            const auto ext = to_lower_ascii(lfs::core::path_to_utf8(p.extension()));
            return ext == ".ply" || ext == ".sog" || ext == ".resume";
        }

        std::expected<std::filesystem::path, std::string> resolve_view_file(const std::filesystem::path& view_path) {
            if (!lfs::core::native_fs::exists(view_path)) {
                return std::unexpected(std::format("Path does not exist: {}", lfs::core::path_to_utf8(view_path)));
            }
            if (lfs::core::native_fs::is_directory(view_path)) {
                std::vector<std::filesystem::path> found;
                for (const auto& entry : lfs::core::native_fs::directory_iterator(view_path)) {
                    if (lfs::core::native_fs::entry_is_regular_file(view_path, entry) &&
                        is_supported_view_extension(entry.path())) {
                        found.push_back(lfs::core::native_fs::entry_path(view_path, entry.path()));
                    }
                }
                std::ranges::sort(found);
                if (found.empty()) {
                    return std::unexpected(
                        std::format("No supported files found in: {}", lfs::core::path_to_utf8(view_path)));
                }
                return found.front();
            }
            if (!is_supported_view_extension(view_path)) {
                return std::unexpected(
                    std::format("Unsupported file format: {}", lfs::core::path_to_utf8(view_path)));
            }
            return view_path;
        }

        struct SogFlags {
            ::args::ValueFlag<int> iterations, levels, chunk_count, chunk_min;
            ::args::ValueFlag<float> ratio, chunk_extent;

            explicit SogFlags(::args::Group& group)
                : iterations(group, "iterations", "SOG k-means iterations (default: 10)", {"sog-iterations"}),
                  levels(group, "value", "LOD levels including finest [1-8] (default: 4)", {"lod-levels"}),
                  chunk_count(group, "value", "Target unit size in K gaussians (default: 512)", {"lod-chunk-count"}),
                  chunk_min(group, "value", "Minimum extent split size in K gaussians (default: 8)", {"lod-chunk-min"}),
                  ratio(group, "value", "LOD keep ratio (default: 0.5)", {"lod-ratio"}),
                  chunk_extent(group, "value", "Leaf extent in world units (default: 16)", {"lod-chunk-extent"}) {}

            bool read(lfs::core::param::TrainingParameters& params) {
                if (iterations)
                    params.sog_iterations = ::args::get(iterations);
                if (levels)
                    params.lod_levels = ::args::get(levels);
                if (ratio)
                    params.lod_ratio = ::args::get(ratio);
                if (chunk_count)
                    params.lod_chunk_count = ::args::get(chunk_count);
                if (chunk_extent)
                    params.lod_chunk_extent = ::args::get(chunk_extent);
                if (chunk_min)
                    params.lod_chunk_min = ::args::get(chunk_min);
                return params.lod_levels >= 1 && params.lod_levels <= 8 &&
                       std::isfinite(params.lod_ratio) && params.lod_ratio > 0.0f && params.lod_ratio < 1.0f &&
                       params.lod_chunk_count > 0 && params.lod_chunk_min >= 0 &&
                       std::isfinite(params.lod_chunk_extent) && params.lod_chunk_extent > 0.0f &&
                       params.sog_iterations >= 1;
            }
        };

        void apply_ppisp_defaults(lfs::core::param::TrainingParameters& params) {
            auto& opt = params.optimization;
            if (!opt.ppisp_use_controller) {
                return;
            }
            if (opt.ppisp_controller_activation_step < 0) {
                opt.ppisp_controller_activation_step =
                    opt.resolved_ppisp_controller_activation_step(opt.resolved_total_iterations());
            }
        }

        const std::unordered_map<std::string, lfs::core::param::EvalSpace> EVAL_SPACES{
            {"distorted", lfs::core::param::EvalSpace::Distorted},
            {"undistorted", lfs::core::param::EvalSpace::Undistorted}};
        const std::unordered_map<std::string, lfs::core::param::EvalBitDepth> EVAL_BIT_DEPTHS{
            {"auto", lfs::core::param::EvalBitDepth::Auto},
            {"8", lfs::core::param::EvalBitDepth::Eight},
            {"16", lfs::core::param::EvalBitDepth::Sixteen},
            {"float", lfs::core::param::EvalBitDepth::Float}};

    } // namespace

    std::expected<ParsedCli, std::string> parse_cli(
        const int argc,
        const char* const* argv,
        const bool gui_available) {
        try {
            lfs::core::param::ensure_optimization_properties_registered();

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
                "  GeosunSplat --headless -d ./data -o ./output --export ply\n"
                "  GeosunSplat --config trainer.json -d ./data -o ./output\n"
                "\nENVIRONMENT:\n"
                "  GSPLAT_LOG_LEVEL / GEOSUN_LOG_LEVEL        Set log level (trace/debug/info/perf/warn/error)\n"
                "  GSPLAT_LOG_DIR                             Override directory for session and crash logs\n"
                "  GSPLAT_LPIPS_WEIGHTS / GEOSUN_LPIPS_WEIGHTS  Path to LPIPS weights (.lfw)\n";

            ::args::ArgumentParser parser(description, epilog);
            parser.helpParams.width = 240;

            // =========================================================================
            // MODE / LAUNCH
            // =========================================================================
            ::args::Group mode_group(parser, "MODE / LAUNCH:");
            ::args::HelpFlag help(mode_group, "help", "Display help menu", {'h', "help"});
            ::args::Flag version(mode_group, "version", "Display version information", {'V', "version"});
            ::args::Flag headless(mode_group, "headless",
                                  optimization_cli_help("--headless"), {"headless"});
            ::args::ValueFlag<std::string> view_flag(
                mode_group, "file", "Open standalone .ply / .sog / .resume in GUI", {'v', "view"});
            ::args::PositionalList<std::string> positional_args(
                parser, "source", "Dataset directory, model file (.ply/.sog/.resume), or trainer.json");

            // =========================================================================
            // TRAINING PATHS
            // =========================================================================
            ::args::Group paths_sep(parser, " ");
            ::args::Group paths_group(parser, "TRAINING PATHS:");
            ::args::ValueFlag<std::string> data_path(
                paths_group, "data_path", "Path to training dataset directory", {'d', "data-path"});
            ::args::ValueFlag<std::string> output_path(
                paths_group, "output_path", "Directory for outputs and --export files", {'o', "output-path"});
            ::args::ValueFlag<std::string> output_name(
                paths_group, "output_name", "Base name for outputs and --export files", {"output-name"});
            ::args::ValueFlag<std::string> config_file(
                paths_group, "config_file", "Training configuration file (JSON)", {'c', "config"});
            ::args::ValueFlag<std::string> init_path(
                paths_group, "path", "Initialize from a splat or point cloud file", {"init"});
            ::args::ValueFlagList<std::string> add_splats(
                paths_group, "path", "Append trained splat file(s) to the training model before optimizer initialization",
                {"add-splat"});
            ::args::CounterFlag freeze(
                paths_group, "freeze",
                "Freeze the immediately preceding --add-splat rows from optimizer gradients and densification",
                {"freeze"});
            ::args::ValueFlag<float> freeze_lr_scale(
                paths_group, "scale",
                "Learning-rate scale for frozen splats (0 = fully frozen, default)",
                {"freeze-lr-scale"});
            ::args::Flag exclude_export(
                paths_group, "exclude_export", "Exclude frozen --add-splat rows from PLY exports",
                {"exclude-export"});
            ::args::Flag no_provenance(
                paths_group, "no-provenance",
                "Strip identifying metadata (export id, timestamps, training info) from outputs",
                {"no-provenance"});
            ::args::ValueFlag<std::string> export_formats(
                paths_group, "formats",
                "Export the final trained splat: comma-separated ply, sog",
                {"export"});
            ::args::ValueFlag<int> gpu_device_flag(
                paths_group, "index",
                "CUDA GPU device index (default: highest-VRAM GPU meeting SM requirement)",
                {"gpu"});
            ::args::ValueFlag<std::string> cancel_event(
                paths_group, "name",
                "Win32 named event that triggers graceful cancellation in headless training",
                {"cancel-event"});
            ::args::ValueFlag<std::string> progress_file(
                paths_group, "path",
                "Write structured JSONL progress events to this file during headless training",
                {"progress-file"});
            ::args::Flag export_background_variants(
                paths_group, "export_background_variants",
                "Export both foreground-only and merged-skybox outputs when skybox is active",
                {"export-background-variants"});
            ::args::Flag skip_export_on_cancel(
                paths_group, "skip_export_on_cancel",
                "Skip final splat export when headless training is cancelled",
                {"skip-export-on-cancel"});
            SogFlags sog_flags(paths_group);

            // =========================================================================
            // TRAINING PARAMETERS
            // =========================================================================
            ::args::Group training_sep(parser, " ");
            ::args::Group training_group(parser, "TRAINING PARAMETERS:");
            ::args::ValueFlag<uint32_t> iterations(
                training_group, "iterations", optimization_cli_help("--iter"), {'i', "iter"});
            ::args::ValueFlag<std::string> strategy(
                training_group, "strategy", optimization_cli_help("--strategy"), {"strategy"});
            ::args::ValueFlag<int> sh_degree(
                training_group, "sh_degree", optimization_cli_help("--sh-degree"), {"sh-degree"});
            ::args::ValueFlag<int> sh_degree_interval(
                training_group, "sh_degree_interval",
                optimization_cli_help("--sh-degree-interval"), {"sh-degree-interval"});
            ::args::ValueFlag<int> sb_lobes(
                training_group, "sb_lobes", optimization_cli_help("--sb-lobes"), {"sb-lobes"});
            ::args::ValueFlag<float> sb_params_lr(
                training_group, "sb_params_lr",
                optimization_cli_help("--sb-params-lr"), {"sb-params-lr"});
            ::args::ValueFlag<float> sb_color_reg(
                training_group, "sb_color_reg",
                optimization_cli_help("--sb-color-reg"), {"sb-color-reg"});
            ::args::ValueFlag<float> sb_chroma_reg(
                training_group, "sb_chroma_reg",
                optimization_cli_help("--sb-chroma-reg"), {"sb-chroma-reg"});
            ::args::ValueFlag<float> sb_min_beta(
                training_group, "sb_min_beta",
                optimization_cli_help("--sb-min-beta"), {"sb-min-beta"});
            ::args::ValueFlag<int> sb_start_iter(
                training_group, "sb_start_iter",
                optimization_cli_help("--sb-start-iter"), {"sb-start-iter"});
            ::args::Flag sb_strip_on_export(
                training_group, "sb_strip_on_export",
                optimization_cli_help("--sb-strip-on-export"), {"sb-strip-on-export"});
            ::args::Flag no_sb_strip_on_export(
                training_group, "no_sb_strip_on_export",
                optimization_cli_help("--no-sb-strip-on-export"), {"no-sb-strip-on-export"});
            ::args::ValueFlag<int> export_sh_degree(
                training_group, "export_sh_degree",
                optimization_cli_help("--export-sh-degree"), {"export-sh-degree"});
            ::args::Flag export_background(
                training_group, "export_background",
                optimization_cli_help("--export-background"), {"export-background"});
            ::args::Flag no_export_background(
                training_group, "no_export_background",
                optimization_cli_help("--no-export-background"), {"no-export-background"});
            ::args::ValueFlag<int> morton_reorder_interval(
                training_group, "morton_reorder_interval",
                optimization_cli_help("--morton-reorder-interval"), {"morton-reorder-interval"});
            ::args::ValueFlag<int> max_cap(
                training_group, "max_cap", optimization_cli_help("--max-cap"), {"max-cap"});
            ::args::ValueFlag<std::uint64_t> seed_flag(
                training_group, "seed", "Deterministic training/MRNF seed", {"seed"});
            ::args::Flag sync_blob_seeding_flag(
                training_group, "sync_blob_seeding",
                "Synchronously join blob seeding at refine boundaries for deterministic evaluation",
                {"sync-blob-seeding"});
            ::args::Flag full_budget_schedule_flag(
                training_group, "full_budget_schedule",
                "Lock scene_policy iteration and max_cap budget to full registered image count",
                {"full-budget-schedule"});
            ::args::ValueFlag<float> min_opacity(
                training_group, "min_opacity", optimization_cli_help("--min-opacity"), {"min-opacity"});
            ::args::ValueFlag<std::string> cropbox(
                training_group, "x0,y0,z0,x1,y1,z1",
                "Train with a region of interest cropbox in dataset coordinates", {"cropbox"});
            ::args::ValueFlag<std::string> cropbox_rotation(
                training_group, "rx,ry,rz",
                "Rotate the --cropbox about its centre in degrees (Rx*Ry*Rz)", {"cropbox-rotation"});
            ::args::Flag crop(
                training_group, "crop", optimization_cli_help("--crop"), {"crop"});
            ::args::ValueFlag<float> cropbox_lr_scale(
                training_group, "scale",
                optimization_cli_help("--cropbox-lr-scale"), {"cropbox-lr-scale"});
            ::args::ValueFlag<float> cropbox_loss_weight(
                training_group, "weight",
                optimization_cli_help("--cropbox-loss-weight"), {"cropbox-loss-weight"});
            ::args::ValueFlag<float> cropbox_growth_inside(
                training_group, "share",
                optimization_cli_help("--cropbox-growth-inside"), {"cropbox-growth-inside"});
            ::args::ValueFlag<float> thin_structure_weight(
                training_group, "weight",
                optimization_cli_help("--thin-structure-weight"), {"thin-structure-weight"});
            ::args::ValueFlag<float> late_lr_anneal(
                training_group, "fraction",
                optimization_cli_help("--late-lr-anneal"), {"late-lr-anneal"});
            ::args::ValueFlag<float> gradient_loss_weight(
                training_group, "weight",
                optimization_cli_help("--gradient-loss-weight"), {"gradient-loss-weight"});
            ::args::ValueFlag<float> densify_structure_weight(
                training_group, "weight",
                optimization_cli_help("--densify-structure-weight"), {"densify-structure-weight"});
            ::args::ValueFlag<float> color_variance_weight(
                training_group, "weight",
                optimization_cli_help("--color-variance-weight"), {"color-variance-weight"});
            ::args::ValueFlag<int> color_variance_warmup_iters(
                training_group, "iterations",
                optimization_cli_help("--color-variance-warmup-iters"),
                {"color-variance-warmup-iters"});
            ::args::Flag opacity_decay_rendered_only(
                training_group, "enabled",
                optimization_cli_help("--opacity-decay-rendered-only"),
                {"opacity-decay-rendered-only"});
            ::args::Flag no_opacity_decay_rendered_only(
                training_group, "disabled",
                optimization_cli_help("--no-opacity-decay-rendered-only"),
                {"no-opacity-decay-rendered-only"});
            ::args::ValueFlag<float> steps_scaler(
                training_group, "steps_scaler",
                optimization_cli_help("--steps-scaler"), {"steps-scaler"});
            ::args::Flag pose_opt(
                training_group, "pose_opt", optimization_cli_help("--pose-opt"), {"pose-opt"});
            ::args::Flag no_calibration_correction(
                training_group, "no_calibration_correction",
                optimization_cli_help("--no-calibration-correction"),
                {"no-calibration-correction"});
            ::args::Flag no_error_map(
                training_group, "no_error_map",
                optimization_cli_help("--no-error-map"), {"no-error-map"});
            ::args::MapFlag<std::string, lfs::core::param::DensifyErrorMap> densify_error_map(
                training_group, "densify_error_map",
                optimization_cli_help("--densify-error-map"),
                {"densify-error-map"},
                std::unordered_map<std::string, lfs::core::param::DensifyErrorMap>{
                    {"ssim", lfs::core::param::DensifyErrorMap::Ssim},
                    {"ssim_cs", lfs::core::param::DensifyErrorMap::SsimCs}});
            ::args::ValueFlag<float> max_screen_share(
                training_group, "max_screen_share",
                optimization_cli_help("--max-screen-share"), {"max-screen-share"});
            ::args::ValueFlag<float> screen_share_penalty(
                training_group, "screen_share_penalty",
                optimization_cli_help("--screen-share-penalty"), {"screen-share-penalty"});
            ::args::ValueFlag<float> vis_opacity_entropy_reg(
                training_group, "weight",
                "Area-squared concave visible-footprint opacity sparsity weight (MRNF default: 0.9, 0 disables)",
                {"vis-opacity-entropy-reg"});
            ::args::ValueFlag<float> gut_vis_opacity_entropy_reg(
                training_group, "weight",
                optimization_cli_help("--gut-vis-opacity-entropy-reg"),
                {"gut-vis-opacity-entropy-reg"});
            ::args::ValueFlag<float> sky_nullspace_reg(
                training_group, "weight",
                "Sky-nullspace color-match opacity tie-breaker weight (MRNF default: 0.025, 0 disables)",
                {"sky-nullspace-reg"});
            ::args::Flag no_edge_map(
                training_group, "no_edge_map",
                optimization_cli_help("--no-edge-map"), {"no-edge-map"});
            ::args::Flag growth_exchange(
                training_group, "growth_exchange",
                optimization_cli_help("--growth-exchange"), {"growth-exchange"});
            ::args::Flag no_growth_exchange(
                training_group, "no_growth_exchange",
                optimization_cli_help("--no-growth-exchange"), {"no-growth-exchange"});
            ::args::ValueFlag<std::string> bg_mode(
                training_group, "mode", optimization_cli_help("--bg-mode"), {"bg-mode"});
            ::args::ValueFlag<std::string> bg_color(
                training_group, "color",
                "solidcolor background color as #RRGGBB or (R,G,B) with 0-255 channels (default: #000000)",
                {"bg-color"});
            ::args::ValueFlag<std::string> bg_image_path(
                training_group, "path", "Background image path (required when --bg-mode image)",
                {"bg-image-path", "bg-image"});
            ::args::Flag bg_match_luminance(
                training_group, "bg_match_luminance",
                "Bias random background toward each camera's mean luminance", {"bg-match-luminance"});

            // =========================================================================
            // INITIALIZATION
            // =========================================================================
            ::args::Group init_sep(parser, " ");
            ::args::Group init_group(parser, "INITIALIZATION:");
            ::args::Flag random(
                init_group, "random", optimization_cli_help("--random"), {"random"});
            ::args::ValueFlag<int> init_num_pts(
                init_group, "init_num_pts",
                optimization_cli_help("--init-num-pts"), {"init-num-pts"});
            ::args::ValueFlag<float> init_extent(
                init_group, "init_extent",
                optimization_cli_help("--init-extent"), {"init-extent"});

            // =========================================================================
            // DATASET OPTIONS
            // =========================================================================
            ::args::Group dataset_sep(parser, " ");
            ::args::Group dataset_group(parser, "DATASET OPTIONS:");
            ::args::ValueFlag<std::string> images_folder(
                dataset_group, "images", "Images folder name", {"images"});
            ::args::ValueFlag<int> test_every(
                dataset_group, "test_every", "Use every Nth image as test", {"test-every"});
            ::args::ValueFlag<std::string> val_list_flag(
                dataset_group, "path",
                "Text file listing held-out validation image names (one per line)",
                {"val-list"});
            ::args::MapFlag<std::string, int> resize_factor(
                dataset_group, "resize_factor",
                "Resize resolution by factor: auto, 1, 2, 4, 8 (default: auto)",
                {'r', "resize_factor"},
                std::unordered_map<std::string, int>{
                    {"auto", 1}, {"1", 1}, {"2", 2}, {"4", 4}, {"8", 8}});
            ::args::ValueFlag<int> max_width(
                dataset_group, "max_width",
                "Max width of images in px; 0 disables the cap (default: 3840)", {"max-width"});
            ::args::ValueFlag<int> min_track_length(
                dataset_group, "min_track_length",
                "Minimum point track length for COLMAP sparse point import; 0 disables filtering",
                {"min-track-length"});
            ::args::Flag no_cpu_cache(
                dataset_group, "no_cpu_cache", "Disable CPU memory caching (default: enabled)", {"no-cpu-cache"});
            ::args::Flag use_16bit(
                dataset_group, "use_16bit",
                "Train with 16-bit color images (HDR); caches losslessly as JPEG 2000 (default: 8-bit)",
                {"use-16bit"});
            ::args::ValueFlag<float> sharpen_amount(
                dataset_group, "amount",
                "Sharpen training images once as they are loaded and cached, 0 to 5 (default: 0)",
                {"sharpen-amount"});
            ::args::MapFlag<std::string, lfs::core::SharpenKernel> sharpen_kernel(
                dataset_group, "kernel",
                "Sharpening filter used when --sharpen-amount is above 0: usm, laplacian4, laplacian8 (default: usm)",
                {"sharpen-kernel"},
                std::unordered_map<std::string, lfs::core::SharpenKernel>{
                    {"usm", lfs::core::SharpenKernel::Usm},
                    {"laplacian4", lfs::core::SharpenKernel::Laplacian4},
                    {"laplacian8", lfs::core::SharpenKernel::Laplacian8}});
            ::args::ValueFlag<float> sharpen_radius(
                dataset_group, "px",
                "Unsharp mask blur radius in pixels, 0.3 to 10; usm only (default: 1)",
                {"sharpen-radius"});
            ::args::ValueFlag<float> sharpen_threshold(
                dataset_group, "threshold",
                "Leave brightness differences below this value (0 to 1) unsharpened (default: 0)",
                {"sharpen-threshold"});
            ::args::Flag undistort(
                dataset_group, "undistort", optimization_cli_help("--undistort"), {"undistort"});
            ::args::MapFlag<std::string, std::string> centralize(
                dataset_group, "mode",
                "Centralize dataset origin: off, by_pointcloud, by_cameras (default: off)",
                {"centralize"},
                std::unordered_map<std::string, std::string>{
                    {"off", "off"},
                    {"by_pointcloud", "by_pointcloud"},
                    {"by_cameras", "by_cameras"}});

            // =========================================================================
            // MASK / DEPTH / NORMAL OPTIONS
            // =========================================================================
            ::args::Group mask_sep(parser, " ");
            ::args::Group mask_group(parser, "MASK / DEPTH / NORMAL OPTIONS:");
            ::args::MapFlag<std::string, lfs::core::param::MaskMode> mask_mode(
                mask_group, "mask_mode",
                optimization_cli_help("--mask-mode"),
                {"mask-mode"},
                std::unordered_map<std::string, lfs::core::param::MaskMode>{
                    {"none", lfs::core::param::MaskMode::None},
                    {"segment", lfs::core::param::MaskMode::Segment},
                    {"ignore", lfs::core::param::MaskMode::Ignore},
                    {"segment_and_ignore", lfs::core::param::MaskMode::SegmentAndIgnore},
                    {"alpha_consistent", lfs::core::param::MaskMode::AlphaConsistent}});
            ::args::Flag invert_masks(
                mask_group, "invert_masks",
                optimization_cli_help("--invert-masks"), {"invert-masks"});
            ::args::Flag no_alpha_as_mask(
                mask_group, "no_alpha_as_mask",
                optimization_cli_help("--no-alpha-as-mask"), {"no-alpha-as-mask"});
            ::args::Flag use_depth_loss(
                mask_group, "use_depth_loss",
                optimization_cli_help("--use-depth-loss"), {"use-depth-loss"});
            ::args::ValueFlag<float> depth_loss_weight(
                mask_group, "depth_loss_weight",
                optimization_cli_help("--depth-loss-weight"), {"depth-loss-weight"});
            ::args::ValueFlag<std::string> depth_loss_mode(
                mask_group, "depth_loss_mode",
                optimization_cli_help("--depth-loss-mode"), {"depth-loss-mode"});
            ::args::Flag no_depth_auto_generate(
                mask_group, "no_depth_auto_generate",
                optimization_cli_help("--no-depth-auto-generate"), {"no-depth-auto-generate"});
            ::args::Flag use_normal_loss(
                mask_group, "use_normal_loss",
                optimization_cli_help("--use-normal-loss"), {"use-normal-loss"});
            ::args::Flag no_normal_auto_generate(
                mask_group, "no_normal_auto_generate",
                optimization_cli_help("--no-normal-auto-generate"), {"no-normal-auto-generate"});
            ::args::ValueFlag<float> normal_loss_weight(
                mask_group, "normal_loss_weight",
                optimization_cli_help("--normal-loss-weight"), {"normal-loss-weight"});
            ::args::ValueFlag<float> normal_consistency_weight(
                mask_group, "normal_consistency_weight",
                optimization_cli_help("--normal-consistency-weight"), {"normal-consistency-weight"});
            ::args::ValueFlag<float> depth_distortion_weight(
                mask_group, "depth_distortion_weight",
                optimization_cli_help("--depth-distortion-weight"), {"depth-distortion-weight"});
            ::args::ValueFlag<float> normal_flatten_weight(
                mask_group, "normal_flatten_weight",
                optimization_cli_help("--normal-flatten-weight"), {"normal-flatten-weight"});
            ::args::ValueFlag<float> normal_start_fraction(
                mask_group, "normal_start_fraction",
                optimization_cli_help("--normal-start-fraction"), {"normal-start-fraction"});
            ::args::ValueFlag<float> normal_end_fraction(
                mask_group, "normal_end_fraction",
                optimization_cli_help("--normal-end-fraction"), {"normal-end-fraction"});
            ::args::ValueFlag<std::string> normal_loss_space(
                mask_group, "normal_loss_space",
                optimization_cli_help("--normal-loss-space"), {"normal-loss-space"});
            ::args::Flag use_normal_bilateral_grid(
                mask_group, "use_normal_bilateral_grid",
                "Refine per-view normal priors with a coarse 8x8x4 bilateral grid",
                {"use-normal-bilateral-grid"});
            ::args::Flag value_only_geometry_grad(
                mask_group, "value_only_geometry_grad",
                optimization_cli_help("--value-only-geometry-grad"),
                {"value-only-geometry-grad"});
            ::args::Flag no_value_only_geometry_grad(
                mask_group, "no_value_only_geometry_grad",
                "Disable value-only geometry gradient isolation",
                {"no-value-only-geometry-grad"});
            ::args::ValueFlag<float> normal_bilateral_grid_lr(
                mask_group, "lr", "Learning rate for normal bilateral grid", {"normal-bilateral-grid-lr"});
            ::args::ValueFlag<float> normal_bilateral_grid_tv_weight(
                mask_group, "weight", "Total-variation weight for normal bilateral grid",
                {"normal-bilateral-grid-tv-weight"});
            ::args::ValueFlag<float> loss_saturation_threshold(
                mask_group, "threshold",
                "Mask pixels where both render and target max-channel >= threshold (0 disables)",
                {"loss-saturation-threshold"});

            // =========================================================================
            // SPARSITY OPTIMIZATION
            // =========================================================================
            ::args::Group sparsity_sep(parser, " ");
            ::args::Group sparsity_group(parser, "SPARSITY OPTIMIZATION:");
            ::args::ValueFlag<int> popspa_target_count(
                sparsity_group, "popspa_target_count",
                optimization_cli_help("--popspa-target-count"), {"popspa-target-count"});
            ::args::Flag enable_sparsity(
                sparsity_group, "enable_sparsity",
                optimization_cli_help("--enable-sparsity"), {"enable-sparsity"});

            // =========================================================================
            // RENDERING OPTIONS
            // =========================================================================
            ::args::Group rendering_sep(parser, " ");
            ::args::Group rendering_group(parser, "RENDERING OPTIONS:");
            ::args::Flag enable_mip(
                rendering_group, "enable_mip",
                optimization_cli_help("--enable-mip"), {"enable-mip"});
            ::args::Flag use_bilateral_grid(
                rendering_group, "bilateral_grid",
                optimization_cli_help("--bilateral-grid"), {"bilateral-grid"});
            ::args::Flag use_exposure_correction(
                rendering_group, "exposure_correction",
                optimization_cli_help("--exposure-correction"), {"exposure-correction"});
            ::args::Flag no_exposure_correction(
                rendering_group, "no_exposure_correction",
                optimization_cli_help("--no-exposure-correction"), {"no-exposure-correction"});
            ::args::ValueFlag<float> ppisp_adagrad_lr(
                rendering_group, "ppisp_adagrad_lr",
                optimization_cli_help("--ppisp-adagrad-lr"), {"ppisp-adagrad-lr"});
            ::args::ValueFlag<float> bilateral_grid_adagrad_lr(
                rendering_group, "bilateral_grid_adagrad_lr",
                optimization_cli_help("--bilateral-grid-adagrad-lr"), {"bilateral-grid-adagrad-lr"});
            ::args::ValueFlag<std::string> ppisp_holdout_appearance(
                rendering_group, "ppisp_holdout_appearance",
                optimization_cli_help("--ppisp-holdout-appearance"), {"ppisp-holdout-appearance"});
            ::args::Flag use_ppisp(
                rendering_group, "ppisp", optimization_cli_help("--ppisp"), {"ppisp"});
            ::args::Flag ppisp_exif_exposure(
                rendering_group, "ppisp_exif_exposure",
                optimization_cli_help("--ppisp-exif-exposure"), {"ppisp-exif-exposure"});
            ::args::Flag no_ppisp_exif_exposure(
                rendering_group, "no_ppisp_exif_exposure",
                optimization_cli_help("--no-ppisp-exif-exposure"), {"no-ppisp-exif-exposure"});
            ::args::Flag ppisp_controller(
                rendering_group, "ppisp_controller",
                optimization_cli_help("--ppisp-controller"), {"ppisp-controller"});
            ::args::Flag ppisp_freeze_from_sidecar(
                rendering_group, "ppisp_freeze",
                optimization_cli_help("--ppisp-freeze"), {"ppisp-freeze"});
            ::args::ValueFlag<std::string> ppisp_sidecar_path(
                rendering_group, "path",
                "Path to PPISP sidecar (.ppisp) used for frozen PPISP training", {"ppisp-sidecar"});
            ::args::Flag gut(
                rendering_group, "gut", optimization_cli_help("--gut"), {"gut"});

            // =========================================================================
            // OUTPUT / EVAL / TIMELAPSE
            // =========================================================================
            ::args::Group output_sep(parser, " ");
            ::args::Group output_group(parser, "OUTPUT / EVAL / TIMELAPSE:");
            ::args::Flag enable_eval(
                output_group, "eval", optimization_cli_help("--eval"), {"eval"});
            ::args::Flag eval_all(
                output_group, "eval_all", optimization_cli_help("--eval-all"), {"eval-all"});
            ::args::Flag eval_flip(
                output_group, "eval_flip", optimization_cli_help("--eval-flip"), {"eval-flip"});
            ::args::Flag eval_align_flag(
                output_group, "eval_align",
                "Score geometrically aligned renders even when calibration_correction is disabled",
                {"eval-align"});
            ::args::Flag eval_photo_align_flag(
                output_group, "eval_photo_align",
                "Also score 1-DoF exposure-aligned PSNR during evaluation",
                {"eval-photo-align"});
            ::args::ValueFlag<std::string> eval_only_model(
                output_group, "model_path",
                "Offline evaluation mode: score an exported .ply or .sog model without training",
                {"eval-only"});
            ::args::Flag eval_green_infill(
                output_group, "eval_green_infill",
                optimization_cli_help("--eval-green-infill"), {"eval-green-infill"});
            ::args::MapFlag<std::string, lfs::core::param::EvalSpace> eval_space(
                output_group, "eval_space",
                optimization_cli_help("--eval-space"), {"eval-space"}, EVAL_SPACES);
            ::args::MapFlag<std::string, lfs::core::param::EvalBitDepth> eval_bit_depth(
                output_group, "eval_bit_depth",
                optimization_cli_help("--eval-bit-depth"), {"eval-bit-depth"}, EVAL_BIT_DEPTHS);
            ::args::ValueFlag<std::string> eval_mask(
                output_group, "source", optimization_cli_help("--eval-mask"), {"eval-mask"});
            ::args::ValueFlag<float> eval_mask_opacity(
                output_group, "opacity",
                optimization_cli_help("--eval-mask-opacity"), {"eval-mask-opacity"});
            ::args::ValueFlag<std::string> eval_mask_report(
                output_group, "sets", std::string(EVAL_MASK_REPORT_HELP), {"eval-mask-report"});
            ::args::Flag no_download(
                output_group, "no_download", "Do not download optional model weights", {"no-download"});
            ::args::ValueFlagList<std::string> eval_steps(
                output_group, "eval_steps",
                "Evaluation iterations as a comma list, e.g. 1000,7000,30000", {"eval-steps"});
            ::args::Flag no_save_eval_images(
                output_group, "no_save_eval_images",
                "Disable saving of evaluation comparison images (default: enabled)", {"no-save-eval-images"});
            ::args::Flag keep_all_checkpoints(
                output_group, "enabled",
                optimization_cli_help("--keep-all-checkpoints"), {"keep-all-checkpoints"});
            ::args::Flag no_keep_all_checkpoints(
                output_group, "disabled",
                "Replace the checkpoint superseded by each new training save", {"no-keep-all-checkpoints"});
            ::args::Flag session_colors(
                output_group, "session_colors",
                optimization_cli_help("--session-colors"), {"session-colors"});
            ::args::ValueFlagList<std::string> timelapse_images(
                output_group, "timelapse_images",
                "Image filenames to render timelapse images for", {"timelapse-images"});
            ::args::ValueFlag<int> timelapse_every(
                output_group, "timelapse_every",
                "Render timelapse image every N iterations (default: 50)", {"timelapse-every"});

            // =========================================================================
            // PERF / PROFILING
            // =========================================================================
            ::args::Group perf_sep(parser, " ");
            ::args::Group perf_group(parser, "PERF / PROFILING:");
            ::args::Flag perf_bench(
                perf_group, "perf_bench",
                "Enable in-process perf bench collector (writes output/perf_bench.json)", {"perf-bench"});
            ::args::ValueFlag<int> perf_bench_warmup(
                perf_group, "N",
                "Warmup iterations excluded from steady-state metrics (default: 200)", {"perf-bench-warmup"});
            ::args::ValueFlag<std::string> profile_window(
                perf_group, "START:STOP",
                "cudaProfilerStart/Stop window [START, STOP); enables per-iter NVTX ranges", {"profile-window"});

            // =========================================================================
            // LOGGING
            // =========================================================================
            ::args::Group logging_sep(parser, " ");
            ::args::Group logging_group(parser, "LOGGING:");
            ::args::ValueFlag<std::string> log_level(
                logging_group, "level",
                "Log level: trace, debug, info, perf, warn, error, critical, off (default: info)",
                {"log-level"});
            ::args::Flag verbose(
                logging_group, "verbose", "Verbose output (equivalent to --log-level debug)", {"verbose"});
            ::args::Flag quiet(
                logging_group, "quiet", "Suppress non-error output (equivalent to --log-level error)",
                {'q', "quiet"});
            ::args::ValueFlag<std::string> log_file(
                logging_group, "file", "Optional log file path", {"log-file"});
            ::args::ValueFlag<std::string> log_filter(
                logging_group, "pattern", "Filter log messages (glob: *foo*, regex: \\\\d+)", {"log-filter"});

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
                        const bool short_joined =
                            name.size() == 2 && name[1] != '-' &&
                            arg.size() > name.size() && arg.starts_with(name);
                        if (short_joined) {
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
            const auto flag_value = [&args](const std::string_view flag) -> std::optional<std::string_view> {
                const std::string joined = std::string(flag) + "=";
                for (size_t i = 0; i < args.size(); ++i) {
                    if (args[i] == flag && i + 1 < args.size()) {
                        return args[i + 1];
                    }
                    if (args[i].starts_with(joined)) {
                        return std::string_view(args[i]).substr(joined.size());
                    }
                }
                return std::nullopt;
            };

            if (keep_all_checkpoints && no_keep_all_checkpoints) {
                return std::unexpected("--keep-all-checkpoints and --no-keep-all-checkpoints are mutually exclusive");
            }
            if (cli_option_present({"-i", "--iter"}) && cli_option_present({"--steps-scaler"})) {
                return std::unexpected(
                    "--iter and --steps-scaler are mutually exclusive: --iter sets the iteration count exactly, "
                    "--steps-scaler rescales the default schedule");
            }

            // Resolve logger configuration (applied by the executable after early exits and output_path resolution)
            {
                auto level = lfs::core::LogLevel::Info;

                auto env_level = lfs::core::environment::value("GSPLAT_LOG_LEVEL");
                if (const auto geosun_level = lfs::core::environment::value("GEOSUN_LOG_LEVEL")) {
                    env_level = geosun_level;
                }
                if (env_level) {
                    std::string err;
                    if (!parse_log_level(std::string(*env_level), level, err)) {
                        return std::unexpected(err);
                    }
                }
                if (verbose) {
                    level = lfs::core::LogLevel::Debug;
                }
                if (quiet) {
                    level = lfs::core::LogLevel::Error;
                }
                if (log_level) {
                    std::string err;
                    if (!parse_log_level(::args::get(log_level), level, err)) {
                        return std::unexpected(err);
                    }
                }
                out.log_level = level;
                if (log_file) {
                    out.log_file = lfs::core::utf8_to_path(::args::get(log_file));
                }
                if (log_filter) {
                    out.log_filter = ::args::get(log_filter);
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
                    const auto p = lfs::core::utf8_to_path(raw_pos);
                    const auto ext = to_lower_ascii(lfs::core::path_to_utf8(p.extension()));
                    std::error_code ec;
                    if (ext == ".json") {
                        if (!pos_config_path.empty() || config_file) {
                            return std::unexpected("Multiple configuration files specified");
                        }
                        pos_config_path = absolute_input_path(raw_pos);
                    } else if (ext == ".ply" || ext == ".sog" || ext == ".resume") {
                        if (!pos_view_path.empty() || view_flag) {
                            return std::unexpected("Multiple view files specified");
                        }
                        pos_view_path = p;
                    } else if (lfs::core::native_fs::is_directory(p, ec)) {
                        if (!pos_data_path.empty() || data_path) {
                            return std::unexpected("Multiple dataset directories specified");
                        }
                        pos_data_path = absolute_input_path(raw_pos);
                    } else if (lfs::core::native_fs::exists(p, ec)) {
                        return std::unexpected(std::format("Unsupported file format: {}", raw_pos));
                    } else {
                        return std::unexpected(std::format("Path does not exist: {}", raw_pos));
                    }
                }
            }

            auto params = std::make_unique<lfs::core::param::TrainingParameters>();
            params->include_provenance = !no_provenance;
            if (gpu_device_flag) {
                const int dev = ::args::get(gpu_device_flag);
                if (dev < 0) {
                    return std::unexpected("--gpu must be a non-negative integer");
                }
                if (const auto gpu_res = lfs::core::select_cuda_device(dev, 0); !gpu_res) {
                    return std::unexpected(std::string(gpu_res.error().user_message()));
                }
                params->gpu_device = dev;
            }

            // Resolve paths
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
            const bool config_explicit = !resolved_config_path.empty();
            if (!config_explicit && !resolved_data_path.empty()) {
                std::error_code ec;
                const auto candidate = resolved_data_path / "trainer.json";
                if (lfs::core::native_fs::is_regular_file(candidate, ec)) {
                    resolved_config_path = candidate;
                }
            }

            std::filesystem::path resolved_view_path;
            if (view_flag && !::args::get(view_flag).empty()) {
                auto view_res = resolve_view_file(lfs::core::utf8_to_path(::args::get(view_flag)));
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
                resolved_output_path = lfs::core::utf8_to_path(::args::get(output_path));
            }

            const bool is_eval_only = eval_only_model && !::args::get(eval_only_model).empty();
            const bool is_headless =
                !gui_available || out.invoked_as_headless_alias || bool(headless) || is_eval_only;
            if (is_headless && !resolved_view_path.empty()) {
                return std::unexpected("--view cannot be used in headless mode");
            }
            if (is_eval_only) {
                const auto model_path = absolute_input_path(::args::get(eval_only_model));
                if (!lfs::core::native_fs::is_regular_file(model_path)) {
                    return std::unexpected(std::format("ERROR: --eval-only model file does not exist: {}",
                                                       lfs::core::path_to_utf8(model_path)));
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
                    lfs::core::native_fs::create_directories(params->dataset.output_path, ec);
                    if (ec) {
                        return std::unexpected(std::format(
                            "Failed to create output directory '{}': {}",
                            lfs::core::path_to_utf8(params->dataset.output_path), ec.message()));
                    }
                }
            }

            // Validate early flags before loading JSON config
            if (init_path) {
                if (random) {
                    return std::unexpected("--init cannot be used together with --random");
                }
                const auto path_str = ::args::get(init_path);
                if (!lfs::core::native_fs::exists(lfs::core::utf8_to_path(path_str))) {
                    return std::unexpected(std::format("Initialization file does not exist: {}", path_str));
                }
                params->init_path = lfs::core::path_to_utf8(absolute_input_path(path_str));
            }

            if (cropbox) {
                const auto box = lfs::core::param::parse_eval_mask_box("bbox:" + ::args::get(cropbox));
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
                const auto rotation = lfs::core::param::parse_cropbox_rotation(::args::get(cropbox_rotation));
                if (!rotation) {
                    return std::unexpected(std::format(
                        "Invalid --cropbox-rotation '{}'. A rotation needs three finite numbers rx,ry,rz in degrees",
                        ::args::get(cropbox_rotation)));
                }
                params->cropbox_rotation = *rotation;
            }

            auto add_splat_freeze = parse_add_splat_freeze_modifiers(args);
            if (!add_splat_freeze) {
                return std::unexpected(add_splat_freeze.error());
            }
            if (add_splats) {
                const auto add_splat_values = ::args::get(add_splats);
                if (add_splat_freeze->size() != add_splat_values.size()) {
                    return std::unexpected("--add-splat parser metadata is inconsistent");
                }
                for (size_t i = 0; i < add_splat_values.size(); ++i) {
                    const auto& path_str = add_splat_values[i];
                    const auto splat_path = absolute_input_path(path_str);
                    if (!lfs::core::native_fs::exists(splat_path)) {
                        return std::unexpected(std::format("Added splat does not exist: {}", path_str));
                    }
                    params->add_splat_paths.push_back(splat_path);
                    params->add_splat_freeze.push_back((*add_splat_freeze)[i]);
                }
            }

            if (!sog_flags.read(*params)) {
                return std::unexpected("Invalid SOG LOD options");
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
                params->progress_file = lfs::core::utf8_to_path(::args::get(progress_file));
            }
            if (export_background_variants) {
                params->export_background_variants = true;
            }
            if (skip_export_on_cancel) {
                params->skip_export_on_cancel = true;
            }

            std::string requested_strategy;
            if (strategy) {
                requested_strategy = ::args::get(strategy);
                if (VALID_STRATEGIES.find(requested_strategy) == VALID_STRATEGIES.end()) {
                    return std::unexpected(std::format(
                        "ERROR: Invalid optimization strategy '{}'. Valid strategies are: mcmc, mrnf, igs+ (legacy aliases: mnrf, lfs)",
                        requested_strategy));
                }
                requested_strategy = std::string(lfs::core::param::canonical_strategy_name(requested_strategy));
            }

            if (max_width && ::args::get(max_width) < 0) {
                return std::unexpected("ERROR: --max-width must be 0 or greater");
            }
            if (min_track_length && ::args::get(min_track_length) < 0) {
                return std::unexpected("ERROR: --min-track-length must be 0 or greater");
            }
            if (sh_degree) {
                const int degree = ::args::get(sh_degree);
                if (degree < 0 || degree > 3) {
                    return std::unexpected("ERROR: --sh-degree must be 0, 1, 2, or 3");
                }
            }
            if (sb_lobes) {
                const int lobes = ::args::get(sb_lobes);
                if (lobes < 0 || lobes > 8) {
                    return std::unexpected("ERROR: --sb-lobes must be between 0 and 8 (0 disables Spherical Beta)");
                }
            }
            if (sb_params_lr && (!std::isfinite(::args::get(sb_params_lr)) || ::args::get(sb_params_lr) < 0.0f)) {
                return std::unexpected("ERROR: --sb-params-lr must be finite and >= 0");
            }
            if (sb_color_reg && (!std::isfinite(::args::get(sb_color_reg)) || ::args::get(sb_color_reg) < 0.0f)) {
                return std::unexpected("ERROR: --sb-color-reg must be finite and >= 0");
            }
            if (sb_chroma_reg && (!std::isfinite(::args::get(sb_chroma_reg)) || ::args::get(sb_chroma_reg) < 0.0f)) {
                return std::unexpected("ERROR: --sb-chroma-reg must be finite and >= 0");
            }
            if (ppisp_adagrad_lr && (!std::isfinite(::args::get(ppisp_adagrad_lr)) || ::args::get(ppisp_adagrad_lr) < 0.0f)) {
                return std::unexpected("ERROR: --ppisp-adagrad-lr must be finite and >= 0");
            }
            if (bilateral_grid_adagrad_lr &&
                (!std::isfinite(::args::get(bilateral_grid_adagrad_lr)) || ::args::get(bilateral_grid_adagrad_lr) < 0.0f)) {
                return std::unexpected("ERROR: --bilateral-grid-adagrad-lr must be finite and >= 0");
            }
            if (sb_min_beta &&
                (!std::isfinite(::args::get(sb_min_beta)) || ::args::get(sb_min_beta) < -4.0f || ::args::get(sb_min_beta) > 4.0f)) {
                return std::unexpected("ERROR: --sb-min-beta must be finite and within [-4, 4]");
            }
            if (sb_start_iter && ::args::get(sb_start_iter) < 0) {
                return std::unexpected("ERROR: --sb-start-iter must be >= 0");
            }
            if (sb_strip_on_export && no_sb_strip_on_export) {
                return std::unexpected("ERROR: --sb-strip-on-export and --no-sb-strip-on-export cannot be used together");
            }
            if (export_sh_degree) {
                const int degree = ::args::get(export_sh_degree);
                if (degree < -1 || degree > 3) {
                    return std::unexpected("ERROR: --export-sh-degree must be between -1 and 3");
                }
            }
            if (export_background && no_export_background) {
                return std::unexpected("ERROR: --export-background and --no-export-background cannot be used together");
            }
            if (value_only_geometry_grad && no_value_only_geometry_grad) {
                return std::unexpected("ERROR: --value-only-geometry-grad and --no-value-only-geometry-grad cannot be used together");
            }
            if (ppisp_holdout_appearance &&
                !lfs::core::param::ppisp_holdout_appearance_from_string(::args::get(ppisp_holdout_appearance))) {
                return std::unexpected("ERROR: --ppisp-holdout-appearance must be mean or nearest");
            }
            if (morton_reorder_interval && ::args::get(morton_reorder_interval) < 0) {
                return std::unexpected("ERROR: --morton-reorder-interval must be >= 0 (0 disables)");
            }
            if (color_variance_warmup_iters && ::args::get(color_variance_warmup_iters) < 0) {
                return std::unexpected("ERROR: --color-variance-warmup-iters must be >= 0");
            }
            if (min_opacity && (::args::get(min_opacity) < 0.0f || ::args::get(min_opacity) > 1.0f)) {
                return std::unexpected("ERROR: --min-opacity must be between 0.0 and 1.0");
            }
            if (init_num_pts && ::args::get(init_num_pts) <= 0) {
                return std::unexpected("ERROR: --init-num-pts must be greater than 0");
            }

            std::optional<lfs::core::param::BackgroundMode> parsed_bg_mode;
            if (bg_mode) {
                parsed_bg_mode = parse_bg_mode(::args::get(bg_mode));
                if (!parsed_bg_mode) {
                    return std::unexpected(
                        "ERROR: --bg-mode must be one of solidcolor, modulation, image, random, or skybox");
                }
            }
            std::optional<std::array<float, 3>> parsed_bg_color;
            if (bg_color) {
                parsed_bg_color = parse_bg_color(::args::get(bg_color));
                if (!parsed_bg_color) {
                    return std::unexpected("ERROR: --bg-color must be #RRGGBB or (R,G,B) with 0-255 channels");
                }
            }
            if (parsed_bg_mode == lfs::core::param::BackgroundMode::Image &&
                (!bg_image_path || ::args::get(bg_image_path).empty())) {
                return std::unexpected("ERROR: --bg-image-path is required when --bg-mode image");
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

            std::optional<lfs::core::param::NormalLossSpace> parsed_normal_loss_space;
            if (cli_option_present({"--normal-loss-space"})) {
                parsed_normal_loss_space =
                    lfs::core::param::normal_loss_space_from_string(::args::get(normal_loss_space));
                if (!parsed_normal_loss_space) {
                    return std::unexpected(
                        "ERROR: --normal-loss-space must be one of auto, camera-opencv, camera-opengl, or world");
                }
            }

            if (const auto value = flag_value("--sh-degree-interval");
                value && !value->empty() && value->front() == '-') {
                return std::unexpected(std::format("sh_degree_interval must be positive (got {})", *value));
            }

            // Load --config or apply base defaults
            if (!resolved_config_path.empty()) {
                params->optimization.config_file = lfs::core::path_to_utf8(resolved_config_path);
                const auto opt_result = lfs::core::param::read_optim_params_from_json(
                    resolved_config_path, params->overrides);
                if (!opt_result) {
                    return std::unexpected(std::format("Config load failed: {}", opt_result.error()));
                }
                params->optimization = *opt_result;
                params->optimization.config_file = lfs::core::path_to_utf8(resolved_config_path);
                if (params->overrides.cropbox && !params->cropbox.has_value()) {
                    params->cropbox = params->overrides.cropbox;
                    if (!params->cropbox_rotation.has_value()) {
                        params->cropbox_rotation = params->overrides.cropbox_rotation;
                    }
                }
                if (!requested_strategy.empty() &&
                    !lfs::core::param::strategy_names_match(requested_strategy, params->optimization.strategy)) {
                    if (config_explicit) {
                        return std::unexpected("--strategy conflicts with config file");
                    }
                    params->optimization =
                        lfs::core::param::OptimizationParameters::defaults_for_strategy(requested_strategy);
                    params->optimization.config_file = lfs::core::path_to_utf8(resolved_config_path);
                }
            } else {
                if (!requested_strategy.empty()) {
                    params->optimization =
                        lfs::core::param::OptimizationParameters::defaults_for_strategy(requested_strategy);
                } else {
                    params->optimization = default_training_parameters().optimization;
                }
            }

            params->dataset.loading_params = lfs::core::param::LoadingParams{};

            // Apply config dataset section underneath CLI overrides; paths come from CLI only.
            if (!params->overrides.dataset_json.empty()) {
                auto config_dataset = nlohmann::json::parse(params->overrides.dataset_json, nullptr, false);
                if (config_dataset.is_object()) {
                    for (const char* key : {"data_path", "output_folder", "output_path"}) {
                        config_dataset.erase(key);
                    }
                    lfs::core::param::ExplicitTrainingOverrides dataset_only;
                    dataset_only.dataset_json = config_dataset.dump();
                    lfs::core::param::apply_explicit_training_overrides(*params, dataset_only);
                }
            }

            // Apply CLI overrides and record ExplicitTrainingOverrides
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
                auto set_val = [](const auto& opt_val, auto& target) {
                    if (opt_val)
                        target = *opt_val;
                };
                auto set_flag = [](const bool present, bool& target) {
                    if (present)
                        target = true;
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
                const bool sh_degree_interval_present = cli_option_present({"--sh-degree-interval"});
                const bool morton_reorder_present = cli_option_present({"--morton-reorder-interval"});
                const bool color_var_warmup_present = cli_option_present({"--color-variance-warmup-iters"});

                params->cli_iterations_set = iterations_present;
                params->cli_step_values_set =
                    iterations_present || sh_degree_interval_present || morton_reorder_present ||
                    color_var_warmup_present || (eval_steps_val && !eval_steps_val->empty());
                note_opt("iterations", iterations_present);

                if (resize_factor) {
                    ds.resize_factor = ::args::get(resize_factor);
                } else if (!params->overrides.has_dataset_key("resize_factor")) {
                    ds.resize_factor = lfs::core::param::DatasetConfig{}.resize_factor;
                }
                note_ds("resize_factor", static_cast<bool>(resize_factor));

                if (max_width) {
                    ds.max_width = ::args::get(max_width);
                } else if (!params->overrides.has_dataset_key("max_width")) {
                    ds.max_width = lfs::core::param::DatasetConfig{}.max_width;
                }
                note_ds("max_width", static_cast<bool>(max_width));

                const bool min_track_present = cli_option_present({"--min-track-length"});
                if (min_track_present) {
                    ds.min_track_length = ::args::get(min_track_length);
                }
                note_ds("min_track_length", min_track_present);

                const bool no_cpu_cache_flag = static_cast<bool>(no_cpu_cache);
                if (no_cpu_cache_flag) {
                    ds.loading_params.use_cpu_memory = false;
                }
                const bool use_16bit_flag = static_cast<bool>(use_16bit);
                set_flag(use_16bit_flag, ds.loading_params.use_16bit_color);

                const bool sharpen_kernel_present = cli_option_present({"--sharpen-kernel"});
                const bool sharpen_amount_present = cli_option_present({"--sharpen-amount"});
                const bool sharpen_radius_present = cli_option_present({"--sharpen-radius"});
                const bool sharpen_threshold_present = cli_option_present({"--sharpen-threshold"});
                if (sharpen_kernel_present)
                    ds.loading_params.sharpen.kernel = ::args::get(sharpen_kernel);
                if (sharpen_amount_present)
                    ds.loading_params.sharpen.amount = ::args::get(sharpen_amount);
                if (sharpen_radius_present)
                    ds.loading_params.sharpen.radius = ::args::get(sharpen_radius);
                if (sharpen_threshold_present)
                    ds.loading_params.sharpen.threshold = ::args::get(sharpen_threshold);
                if (sharpen_radius_present && ds.loading_params.sharpen.kernel != lfs::core::SharpenKernel::Usm) {
                    LOG_WARN("--sharpen-radius only applies to the usm kernel; {} ignores it",
                             lfs::core::sharpen_kernel_name(ds.loading_params.sharpen.kernel));
                }

                const bool max_cap_present = cli_option_present({"--max-cap"});
                const bool images_present = cli_option_present({"--images"});
                const bool test_every_present = cli_option_present({"--test-every"});
                const bool val_list_present = cli_option_present({"--val-list"});
                const bool seed_present = cli_option_present({"--seed"});
                const bool thin_structure_present = cli_option_present({"--thin-structure-weight"});
                const bool late_lr_present = cli_option_present({"--late-lr-anneal"});
                const bool grad_loss_present = cli_option_present({"--gradient-loss-weight"});
                const bool densify_struct_present = cli_option_present({"--densify-structure-weight"});
                const bool color_var_present = cli_option_present({"--color-variance-weight"});
                const bool sh_degree_present = cli_option_present({"--sh-degree"});
                const bool sb_lobes_present = cli_option_present({"--sb-lobes"});
                const bool sb_params_lr_present = cli_option_present({"--sb-params-lr"});
                const bool sb_color_reg_present = cli_option_present({"--sb-color-reg"});
                const bool sb_chroma_reg_present = cli_option_present({"--sb-chroma-reg"});
                const bool ppisp_adagrad_lr_present = cli_option_present({"--ppisp-adagrad-lr"});
                const bool bilateral_grid_adagrad_lr_present = cli_option_present({"--bilateral-grid-adagrad-lr"});
                const bool sb_min_beta_present = cli_option_present({"--sb-min-beta"});
                const bool sb_start_iter_present = cli_option_present({"--sb-start-iter"});
                const bool export_sh_degree_present = cli_option_present({"--export-sh-degree"});
                const bool min_opacity_present = cli_option_present({"--min-opacity"});
                const bool eval_mask_opacity_present = cli_option_present({"--eval-mask-opacity"});
                const bool cropbox_lr_present = cli_option_present({"--cropbox-lr-scale"});
                const bool cropbox_loss_present = cli_option_present({"--cropbox-loss-weight"});
                const bool cropbox_growth_present = cli_option_present({"--cropbox-growth-inside"});
                const bool init_num_pts_present = cli_option_present({"--init-num-pts"});
                const bool init_extent_present = cli_option_present({"--init-extent"});
                const bool timelapse_images_present = cli_option_present({"--timelapse-images"});
                const bool timelapse_every_present = cli_option_present({"--timelapse-every"});
                const bool popspa_present = cli_option_present({"--popspa-target-count"});
                const bool perf_bench_warmup_present = cli_option_present({"--perf-bench-warmup"});
                const bool mask_mode_present = cli_option_present({"--mask-mode"});
                const bool depth_loss_weight_present = cli_option_present({"--depth-loss-weight"});
                const bool depth_loss_mode_present = cli_option_present({"--depth-loss-mode"});
                const bool normal_loss_weight_present = cli_option_present({"--normal-loss-weight"});
                const bool normal_consistency_present = cli_option_present({"--normal-consistency-weight"});
                const bool depth_distortion_present = cli_option_present({"--depth-distortion-weight"});
                const bool normal_flatten_present = cli_option_present({"--normal-flatten-weight"});
                const bool normal_start_present = cli_option_present({"--normal-start-fraction"});
                const bool normal_end_present = cli_option_present({"--normal-end-fraction"});
                const bool ppisp_holdout_present = cli_option_present({"--ppisp-holdout-appearance"});
                const bool loss_sat_present = cli_option_present({"--loss-saturation-threshold"});
                const bool normal_bg_lr_present = cli_option_present({"--normal-bilateral-grid-lr"});
                const bool normal_bg_tv_present = cli_option_present({"--normal-bilateral-grid-tv-weight"});
                const bool centralize_present = cli_option_present({"--centralize"});
                const bool ppisp_sidecar_present = cli_option_present({"--ppisp-sidecar"});
                const bool bg_image_present = cli_option_present({"--bg-image-path", "--bg-image"});
                const bool densify_error_map_present = cli_option_present({"--densify-error-map"});
                const bool max_screen_share_present = cli_option_present({"--max-screen-share"});
                const bool screen_share_penalty_present = cli_option_present({"--screen-share-penalty"});
                const bool vis_opacity_present = cli_option_present({"--vis-opacity-entropy-reg"});
                const bool gut_vis_opacity_present = cli_option_present({"--gut-vis-opacity-entropy-reg"});
                const bool sky_nullspace_present = cli_option_present({"--sky-nullspace-reg"});
                const bool freeze_lr_present = cli_option_present({"--freeze-lr-scale"});
                const bool output_name_present = cli_option_present({"--output-name"});

                if (max_cap_present) opt.max_cap = ::args::get(max_cap);
                if (seed_present) opt.seed = ::args::get(seed_flag);
                if (sync_blob_seeding_flag) opt.sync_blob_seeding = true;
                if (full_budget_schedule_flag) opt.full_budget_schedule = true;
                if (images_present) ds.images = ::args::get(images_folder);
                if (test_every_present) ds.test_every = ::args::get(test_every);
                if (val_list_present) {
                    const auto vpath = absolute_input_path(::args::get(val_list_flag));
                    if (!lfs::core::native_fs::is_regular_file(vpath)) {
                        return std::unexpected(std::format("ERROR: --val-list file does not exist: {}",
                                                           lfs::core::path_to_utf8(vpath)));
                    }
                    ds.val_list_path = vpath;
                }
                if (thin_structure_present) opt.thin_structure_weight = ::args::get(thin_structure_weight);
                if (late_lr_present) opt.late_lr_anneal = ::args::get(late_lr_anneal);
                if (grad_loss_present) opt.gradient_loss_weight = ::args::get(gradient_loss_weight);
                if (densify_struct_present) opt.densify_structure_weight = ::args::get(densify_structure_weight);
                if (color_var_present) opt.color_variance_weight = ::args::get(color_variance_weight);
                if (color_var_warmup_present) {
                    opt.color_variance_warmup_iters = static_cast<size_t>(::args::get(color_variance_warmup_iters));
                }
                if (opacity_decay_rendered_only) opt.opacity_decay_rendered_only = true;
                if (no_opacity_decay_rendered_only) opt.opacity_decay_rendered_only = false;
                if (crop) opt.crop_to_cropbox = true;
                if (sh_degree_interval_present) opt.sh_degree_interval = ::args::get(sh_degree_interval);
                if (morton_reorder_present) {
                    opt.morton_reorder_interval = static_cast<size_t>(::args::get(morton_reorder_interval));
                }
                if (sh_degree_present) opt.sh_degree = ::args::get(sh_degree);
                if (sb_lobes_present) opt.sb_lobes = ::args::get(sb_lobes);
                if (sb_params_lr_present) opt.sb_params_lr = ::args::get(sb_params_lr);
                if (sb_color_reg_present) opt.sb_color_reg = ::args::get(sb_color_reg);
                if (sb_chroma_reg_present) opt.sb_chroma_reg = ::args::get(sb_chroma_reg);
                if (ppisp_adagrad_lr_present) opt.ppisp_adagrad_lr = ::args::get(ppisp_adagrad_lr);
                if (bilateral_grid_adagrad_lr_present) {
                    opt.bilateral_grid_adagrad_lr = ::args::get(bilateral_grid_adagrad_lr);
                }
                if (sb_min_beta_present) opt.sb_min_beta = ::args::get(sb_min_beta);
                if (sb_start_iter_present) opt.sb_start_iter = ::args::get(sb_start_iter);
                if (sb_strip_on_export) opt.sb_strip_on_export = true;
                if (no_sb_strip_on_export) opt.sb_strip_on_export = false;
                if (export_sh_degree_present) opt.export_sh_degree = ::args::get(export_sh_degree);
                if (export_background) opt.export_background = true;
                if (no_export_background) opt.export_background = false;
                if (min_opacity_present) opt.min_opacity = ::args::get(min_opacity);
                if (cropbox_lr_present) opt.cropbox_lr_scale = ::args::get(cropbox_lr_scale);
                if (cropbox_loss_present) opt.cropbox_loss_weight = ::args::get(cropbox_loss_weight);
                if (cropbox_growth_present) opt.cropbox_growth_inside = ::args::get(cropbox_growth_inside);
                if (init_num_pts_present) opt.init_num_pts = ::args::get(init_num_pts);
                if (init_extent_present) opt.init_extent = ::args::get(init_extent);
                if (!requested_strategy.empty()) opt.strategy = requested_strategy;
                if (timelapse_images_present) ds.timelapse_images = ::args::get(timelapse_images);
                if (timelapse_every_present) ds.timelapse_every = ::args::get(timelapse_every);
                if (output_name_present) ds.output_name = ::args::get(output_name);

                if (popspa_present) opt.popspa_target_count = ::args::get(popspa_target_count);
                set_flag(bool(perf_bench), opt.perf_bench);
                if (perf_bench_warmup_present) opt.perf_bench_warmup = ::args::get(perf_bench_warmup);
                set_val(parsed_profile_start, opt.profile_start_iter);
                set_val(parsed_profile_stop, opt.profile_stop_iter);

                set_flag(bool(enable_mip), opt.mip_filter);
                set_flag(bool(use_bilateral_grid), opt.use_bilateral_grid);
                set_flag(bool(use_exposure_correction), opt.use_exposure_correction);
                if (no_exposure_correction) opt.use_exposure_correction = false;
                set_flag(bool(pose_opt), opt.pose_opt);
                if (no_calibration_correction) opt.calibration_correction = false;
                set_flag(bool(use_ppisp), opt.use_ppisp);
                set_flag(bool(ppisp_exif_exposure), opt.ppisp_exposure_from_exif);
                if (no_ppisp_exif_exposure) opt.ppisp_exposure_from_exif = false;
                set_flag(bool(ppisp_controller), opt.ppisp_use_controller);
                set_flag(bool(ppisp_freeze_from_sidecar), opt.ppisp_freeze_from_sidecar);
                if (ppisp_sidecar_present) {
                    opt.ppisp_sidecar_path = lfs::core::utf8_to_path(::args::get(ppisp_sidecar_path));
                }
                if (opt.ppisp_use_controller || opt.ppisp_freeze_from_sidecar) {
                    opt.use_ppisp = true;
                }
                set_flag(bool(enable_eval) || is_eval_only, opt.enable_eval);
                set_flag(bool(eval_all), opt.eval_all);
                set_flag(bool(eval_all), opt.enable_eval);
                set_flag(bool(eval_flip), opt.eval_flip);
                set_flag(bool(eval_align_flag), opt.eval_align);
                set_flag(bool(eval_photo_align_flag), opt.eval_photo_align);
                set_flag(bool(eval_green_infill), opt.eval_green_infill);
                set_flag(bool(eval_green_infill), opt.enable_eval);
                if (cli_option_present({"--eval-space"})) opt.eval_space = ::args::get(eval_space);
                if (cli_option_present({"--eval-bit-depth"})) opt.eval_bit_depth = ::args::get(eval_bit_depth);
                set_val(eval_mask_val, opt.eval_mask);
                if (eval_mask_opacity_present) opt.eval_mask_opacity = ::args::get(eval_mask_opacity);
                set_val(eval_mask_report_val, opt.eval_mask_report);
                if (eval_mask_val && eval_mask_val->empty()) {
                    opt.eval_mask_report.clear();
                }
                set_flag(bool(no_download), params->no_download);
                opt.headless = is_headless;
                if (no_save_eval_images) opt.enable_save_eval_images = false;
                if (keep_all_checkpoints) opt.keep_all_checkpoints = true;
                if (no_keep_all_checkpoints) opt.keep_all_checkpoints = false;
                set_flag(bool(session_colors), opt.session_colors);

                if (parsed_bg_mode) {
                    opt.bg_mode = *parsed_bg_mode;
                    opt.bg_modulation = (*parsed_bg_mode == lfs::core::param::BackgroundMode::Modulation);
                }
                set_val(parsed_bg_color, opt.bg_color);
                if (parsed_bg_color) {
                    params->cli_bg_color_set = true;
                }
                if (bg_image_present) {
                    opt.bg_image_path = lfs::core::utf8_to_path(::args::get(bg_image_path));
                }
                set_flag(bool(bg_match_luminance), opt.bg_match_luminance);
                set_flag(bool(random), opt.random);
                set_flag(bool(gut), opt.gut);
                set_flag(bool(undistort), opt.undistort);
                set_flag(bool(enable_sparsity), opt.enable_sparsity);
                if (no_error_map) opt.use_error_map = false;
                if (densify_error_map_present) opt.densify_error_map = ::args::get(densify_error_map);
                if (max_screen_share_present) opt.max_screen_share = ::args::get(max_screen_share);
                if (screen_share_penalty_present) opt.screen_share_penalty = ::args::get(screen_share_penalty);
                if (vis_opacity_present) opt.vis_opacity_entropy_reg = ::args::get(vis_opacity_entropy_reg);
                if (gut_vis_opacity_present) opt.gut_vis_opacity_entropy_reg = ::args::get(gut_vis_opacity_entropy_reg);
                if (sky_nullspace_present) opt.sky_nullspace_reg = ::args::get(sky_nullspace_reg);
                if (no_edge_map) opt.use_edge_map = false;
                if (growth_exchange) opt.growth_exchange = true;
                if (no_growth_exchange) opt.growth_exchange = false;
                if (eval_steps_val && !eval_steps_val->empty()) {
                    opt.eval_steps = *eval_steps_val;
                }
                if (freeze_lr_present) params->freeze_lr_scale = ::args::get(freeze_lr_scale);
                set_flag(bool(exclude_export), params->exclude_frozen_add_splats_from_export);

                if (mask_mode_present) opt.mask_mode = ::args::get(mask_mode);
                set_flag(bool(invert_masks), opt.invert_masks);
                if (no_alpha_as_mask) opt.use_alpha_as_mask = false;
                set_flag(bool(use_depth_loss), opt.use_depth_loss);
                if (depth_loss_weight_present) opt.depth_loss_weight = ::args::get(depth_loss_weight);
                if (depth_loss_mode_present) opt.depth_loss_mode = ::args::get(depth_loss_mode);
                if (no_depth_auto_generate) opt.depth_auto_generate = false;
                set_flag(bool(use_normal_loss), opt.use_normal_loss);
                if (no_normal_auto_generate) opt.normal_auto_generate = false;
                if (normal_loss_weight_present) opt.normal_loss_weight = ::args::get(normal_loss_weight);
                if (normal_consistency_present) opt.normal_consistency_weight = ::args::get(normal_consistency_weight);
                if (depth_distortion_present) opt.depth_distortion_weight = ::args::get(depth_distortion_weight);
                if (normal_flatten_present) opt.normal_flatten_weight = ::args::get(normal_flatten_weight);
                if (normal_start_present) opt.normal_start_fraction = ::args::get(normal_start_fraction);
                if (normal_end_present) opt.normal_end_fraction = ::args::get(normal_end_fraction);
                if (ppisp_holdout_present) {
                    opt.ppisp_holdout_appearance =
                        *lfs::core::param::ppisp_holdout_appearance_from_string(::args::get(ppisp_holdout_appearance));
                }
                set_val(parsed_normal_loss_space, opt.normal_loss_space);
                if (loss_sat_present) opt.loss_saturation_threshold = ::args::get(loss_saturation_threshold);
                set_flag(bool(use_normal_bilateral_grid), opt.use_normal_bilateral_grid);
                if (value_only_geometry_grad) opt.value_only_geometry_grad = true;
                if (no_value_only_geometry_grad) opt.value_only_geometry_grad = false;
                if (normal_bg_lr_present) opt.normal_bilateral_grid_lr = ::args::get(normal_bilateral_grid_lr);
                if (normal_bg_tv_present) opt.normal_bilateral_grid_tv_weight = ::args::get(normal_bilateral_grid_tv_weight);
                opt.bg_modulation = (opt.bg_mode == lfs::core::param::BackgroundMode::Modulation);
                ds.invert_masks = opt.invert_masks;
                ds.mask_threshold = opt.mask_threshold;
                if (centralize_present) ds.centralize_dataset = ::args::get(centralize);

                {
                    std::error_code ec;
                    const auto bundle_path = !resolved_data_path.empty()
                                                 ? (resolved_data_path / "scene.dat")
                                                 : std::filesystem::path{};
                    if (!bundle_path.empty() && lfs::core::native_fs::is_regular_file(bundle_path, ec)) {
                        if (!params->gpu_device.has_value()) {
                            (void)lfs::core::select_cuda_device(std::nullopt, 0);
                        }
                        const auto bundle = lfs::io::read_scene_bundle_cached(bundle_path);
                        if (!bundle) {
                            return std::unexpected(bundle.error());
                        }
                        lfs::io::ScenePolicyOptions policy_opts;
                        policy_opts.apply_adaptive_schedule =
                            (resolved_config_path != (resolved_data_path / "trainer.json"));
                        policy_opts.explicit_iterations = cli_iterations_val;
                        if (max_cap_present) {
                            policy_opts.explicit_max_cap = ::args::get(max_cap);
                        }
                        policy_opts.explicit_steps_scaler = steps_scaler_present;
                        policy_opts.explicit_use_depth_loss = bool(use_depth_loss);
                        policy_opts.explicit_use_normal_loss = bool(use_normal_loss);
                        policy_opts.explicit_normal_consistency_weight = normal_consistency_present;
                        policy_opts.explicit_cropbox = bool(cropbox) || params->cropbox.has_value();
                        policy_opts.lock_full_budget = opt.full_budget_schedule;
                        if (const auto res =
                                lfs::io::apply_scene_bundle_policy(*params, **bundle, policy_opts);
                            !res) {
                            return std::unexpected(res.error());
                        }
                    } else if (cli_iterations_val) {
                        const bool custom_steps_given =
                            steps_scaler_present || sh_degree_interval_present ||
                            morton_reorder_present || color_var_warmup_present ||
                            (eval_steps_val && !eval_steps_val->empty());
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

                note_ds("images", images_present);
                note_ds("test_every", test_every_present);
                note_ds("val_list_path", val_list_present);
                note_ds("timelapse_images", timelapse_images_present);
                note_ds("timelapse_every", timelapse_every_present);
                note_ds("output_name", output_name_present);
                note_ds("invert_masks", bool(invert_masks));
                note_ds("centralize_dataset", centralize_present);
                note_opt("max_cap", max_cap_present);
                note_opt("thin_structure_weight", thin_structure_present);
                note_opt("late_lr_anneal", late_lr_present);
                note_opt("gradient_loss_weight", grad_loss_present);
                note_opt("densify_structure_weight", densify_struct_present);
                note_opt("color_variance_weight", color_var_present);
                note_opt("color_variance_warmup_iters", color_var_warmup_present);
                note_opt("vis_opacity_entropy_reg", vis_opacity_present);
                note_opt("gut_vis_opacity_entropy_reg", gut_vis_opacity_present);
                note_opt("sky_nullspace_reg", sky_nullspace_present);
                note_opt("opacity_decay_rendered_only",
                         bool(opacity_decay_rendered_only) || bool(no_opacity_decay_rendered_only));
                note_opt("steps_scaler", steps_scaler_present);
                note_opt("sh_degree_interval", sh_degree_interval_present);
                note_opt("morton_reorder_interval", morton_reorder_present);
                note_opt("sh_degree", sh_degree_present);
                note_opt("sb_lobes", sb_lobes_present);
                note_opt("sb_params_lr", sb_params_lr_present);
                note_opt("sb_color_reg", sb_color_reg_present);
                note_opt("sb_chroma_reg", sb_chroma_reg_present);
                note_opt("ppisp_adagrad_lr", ppisp_adagrad_lr_present);
                note_opt("bilateral_grid_adagrad_lr", bilateral_grid_adagrad_lr_present);
                note_opt("sb_min_beta", sb_min_beta_present);
                note_opt("sb_start_iter", sb_start_iter_present);
                note_opt("sb_strip_on_export", bool(sb_strip_on_export) || bool(no_sb_strip_on_export));
                note_opt("export_sh_degree", export_sh_degree_present);
                note_opt("export_background", bool(export_background) || bool(no_export_background));
                note_opt("min_opacity", min_opacity_present);
                note_opt("cropbox_lr_scale", cropbox_lr_present);
                note_opt("cropbox_loss_weight", cropbox_loss_present);
                note_opt("cropbox_growth_inside", cropbox_growth_present);
                note_opt("crop_to_cropbox", bool(crop));
                note_opt("init_num_pts", init_num_pts_present);
                note_opt("init_extent", init_extent_present);
                note_opt("strategy", !requested_strategy.empty());
                note_opt("popspa_target_count", popspa_present);
                note_opt("perf_bench", bool(perf_bench));
                note_opt("perf_bench_warmup", perf_bench_warmup_present);
                note_opt("profile_start_iter", parsed_profile_start.has_value());
                note_opt("profile_stop_iter", parsed_profile_stop.has_value());
                note_opt("mip_filter", bool(enable_mip));
                note_opt("use_bilateral_grid", bool(use_bilateral_grid));
                note_opt("use_exposure_correction",
                         bool(use_exposure_correction) || bool(no_exposure_correction));
                note_opt("pose_opt", bool(pose_opt));
                note_opt("calibration_correction", bool(no_calibration_correction));
                note_opt("use_ppisp",
                         bool(use_ppisp) || bool(ppisp_controller) || bool(ppisp_freeze_from_sidecar));
                note_opt("ppisp_exposure_from_exif",
                         bool(ppisp_exif_exposure) || bool(no_ppisp_exif_exposure));
                note_opt("ppisp_use_controller", bool(ppisp_controller));
                note_opt("ppisp_freeze_from_sidecar", bool(ppisp_freeze_from_sidecar));
                note_opt("ppisp_sidecar_path", ppisp_sidecar_present);
                note_opt("enable_eval", bool(enable_eval) || bool(eval_all) || bool(eval_green_infill) || is_eval_only);
                note_opt("eval_all", bool(eval_all));
                note_opt("eval_flip", bool(eval_flip));
                note_opt("eval_align", bool(eval_align_flag));
                note_opt("eval_photo_align", bool(eval_photo_align_flag));
                note_opt("full_budget_schedule", bool(full_budget_schedule_flag));
                note_opt("seed", seed_present);
                note_opt("sync_blob_seeding", bool(sync_blob_seeding_flag));
                note_opt("eval_green_infill", bool(eval_green_infill));
                note_opt("eval_space", cli_option_present({"--eval-space"}));
                note_opt("eval_bit_depth", cli_option_present({"--eval-bit-depth"}));
                note_opt("eval_mask", eval_mask_val.has_value());
                note_opt("eval_mask_opacity", eval_mask_opacity_present);
                note_opt("eval_mask_report",
                         eval_mask_report_val.has_value() || (eval_mask_val && eval_mask_val->empty()));
                note_opt("headless", bool(headless));
                note_opt("enable_save_eval_images", bool(no_save_eval_images));
                note_opt("keep_all_checkpoints",
                         bool(keep_all_checkpoints) || bool(no_keep_all_checkpoints));
                note_opt("session_colors", bool(session_colors));
                note_opt("bg_mode", parsed_bg_mode.has_value());
                note_opt("bg_modulation", parsed_bg_mode.has_value());
                note_opt("bg_color", parsed_bg_color.has_value());
                note_opt("bg_image_path", bg_image_present);
                note_opt("bg_match_luminance", bool(bg_match_luminance));
                note_opt("random", bool(random));
                note_opt("gut", bool(gut));
                note_opt("undistort", bool(undistort));
                note_opt("enable_sparsity", bool(enable_sparsity));
                note_opt("use_error_map", bool(no_error_map));
                note_opt("densify_error_map", densify_error_map_present);
                note_opt("max_screen_share", max_screen_share_present);
                note_opt("screen_share_penalty", screen_share_penalty_present);
                note_opt("use_edge_map", bool(no_edge_map));
                note_opt("growth_exchange", bool(growth_exchange) || bool(no_growth_exchange));
                note_opt("eval_steps", eval_steps_val && !eval_steps_val->empty());
                note_opt("mask_mode", mask_mode_present);
                note_opt("invert_masks", bool(invert_masks));
                note_opt("use_alpha_as_mask", bool(no_alpha_as_mask));
                note_opt("use_depth_loss", bool(use_depth_loss));
                note_opt("depth_loss_weight", depth_loss_weight_present);
                note_opt("depth_loss_mode", depth_loss_mode_present);
                note_opt("depth_auto_generate", bool(no_depth_auto_generate));
                note_opt("use_normal_loss", bool(use_normal_loss));
                note_opt("normal_auto_generate", bool(no_normal_auto_generate));
                note_opt("normal_loss_weight", normal_loss_weight_present);
                note_opt("normal_consistency_weight", normal_consistency_present);
                note_opt("depth_distortion_weight", depth_distortion_present);
                note_opt("normal_flatten_weight", normal_flatten_present);
                note_opt("normal_start_fraction", normal_start_present);
                note_opt("normal_end_fraction", normal_end_present);
                note_opt("ppisp_holdout_appearance", ppisp_holdout_present);
                note_opt("normal_loss_space", parsed_normal_loss_space.has_value());
                note_opt("loss_saturation_threshold", loss_sat_present);
                note_opt("use_normal_bilateral_grid", bool(use_normal_bilateral_grid));
                note_opt("value_only_geometry_grad", bool(value_only_geometry_grad) || bool(no_value_only_geometry_grad));
                note_opt("normal_bilateral_grid_lr", normal_bg_lr_present);
                note_opt("normal_bilateral_grid_tv_weight", normal_bg_tv_present);

                if (!opt_keys.empty()) {
                    const auto serialized = opt.to_json();
                    nlohmann::json cli_opt;
                    for (const char* key : opt_keys) {
                        if (serialized.contains(key)) {
                            cli_opt[key] = serialized[key];
                            continue;
                        }
                        if (std::string_view(key) == "bg_image_path") {
                            cli_opt[key] = lfs::core::path_to_utf8(opt.bg_image_path);
                        }
                    }
                    if (!cli_opt.empty()) {
                        lfs::core::param::merge_explicit_json_overlay(
                            params->overrides.optimization_json, cli_opt.dump());
                    }
                }

                const bool sharpen_given = sharpen_kernel_present || sharpen_amount_present ||
                                           sharpen_radius_present || sharpen_threshold_present;
                if (!ds_keys.empty() || sharpen_given || no_cpu_cache_flag || use_16bit_flag) {
                    const auto serialized = ds.to_json();
                    nlohmann::json cli_ds;
                    for (const char* key : ds_keys) {
                        if (serialized.contains(key)) {
                            cli_ds[key] = serialized[key];
                        } else if (std::string_view(key) == "centralize_dataset") {
                            cli_ds[key] = ds.centralize_dataset;
                        }
                    }
                    if (no_cpu_cache_flag)
                        cli_ds["loading_params"]["use_cpu_memory"] = false;
                    if (use_16bit_flag)
                        cli_ds["loading_params"]["use_16bit_color"] = true;
                    const auto& loading = serialized["loading_params"];
                    if (sharpen_kernel_present)
                        cli_ds["loading_params"]["sharpen_kernel"] = loading["sharpen_kernel"];
                    if (sharpen_amount_present)
                        cli_ds["loading_params"]["sharpen_amount"] = loading["sharpen_amount"];
                    if (sharpen_radius_present)
                        cli_ds["loading_params"]["sharpen_radius"] = loading["sharpen_radius"];
                    if (sharpen_threshold_present)
                        cli_ds["loading_params"]["sharpen_threshold"] = loading["sharpen_threshold"];
                    if (!cli_ds.empty()) {
                        lfs::core::param::merge_explicit_json_overlay(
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
            if (params->optimization.eval_green_infill &&
                !lfs::core::param::eval_green_infill_mesh(params->optimization)) {
                return std::unexpected(std::string(lfs::core::param::kEvalGreenInfillNeedsMesh));
            }
            const auto validate_cli_nonnegative = [&flag_given](
                                                      const std::string_view flag,
                                                      const std::string_view name,
                                                      const float value) -> std::optional<std::string> {
                if (!flag_given(flag)) {
                    return std::nullopt;
                }
                if (!std::isfinite(value) || value < 0.0f) {
                    return std::format("{} must be finite and nonnegative (got {})", name, value);
                }
                return std::nullopt;
            };
            if (const auto err = validate_cli_nonnegative("--normal-loss-weight", "normal_loss_weight",
                                                          params->optimization.normal_loss_weight)) {
                return std::unexpected("ERROR: " + *err);
            }
            if (const auto err = validate_cli_nonnegative("--normal-consistency-weight", "normal_consistency_weight",
                                                          params->optimization.normal_consistency_weight)) {
                return std::unexpected("ERROR: " + *err);
            }
            if (const auto err = validate_cli_nonnegative("--depth-distortion-weight", "depth_distortion_weight",
                                                          params->optimization.depth_distortion_weight)) {
                return std::unexpected("ERROR: " + *err);
            }
            if (const auto err = validate_cli_nonnegative("--normal-flatten-weight", "normal_flatten_weight",
                                                          params->optimization.normal_flatten_weight)) {
                return std::unexpected("ERROR: " + *err);
            }
            if (const auto err = validate_cli_nonnegative("--vis-opacity-entropy-reg", "vis_opacity_entropy_reg",
                                                          params->optimization.vis_opacity_entropy_reg)) {
                return std::unexpected("ERROR: " + *err);
            }
            if (const auto err = validate_cli_nonnegative("--gut-vis-opacity-entropy-reg",
                                                          "gut_vis_opacity_entropy_reg",
                                                          params->optimization.gut_vis_opacity_entropy_reg)) {
                return std::unexpected("ERROR: " + *err);
            }
            if (const auto err = validate_cli_nonnegative("--sky-nullspace-reg", "sky_nullspace_reg",
                                                          params->optimization.sky_nullspace_reg)) {
                return std::unexpected("ERROR: " + *err);
            }
            if (flag_given("--max-screen-share") &&
                (!std::isfinite(params->optimization.max_screen_share) ||
                 params->optimization.max_screen_share < 0.0f ||
                 params->optimization.max_screen_share > 1.0f)) {
                return std::unexpected(std::format(
                    "ERROR: max_screen_share must be finite and within [0, 1] (got {})",
                    params->optimization.max_screen_share));
            }
            if (flag_given("--eval-steps") && !params->optimization.enable_eval) {
                return std::unexpected("--eval-steps needs --eval or --eval-all; without them no evaluation runs");
            }
            if (flag_given("--eval-space") && !params->optimization.undistort) {
                return std::unexpected("--eval-space needs --undistort; without it both spaces are identical");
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

            apply_ppisp_defaults(*params);

            if (const auto err = params->validate(); !err.empty()) {
                return std::unexpected("ERROR: " + err);
            }

            out.mode = is_eval_only ? AppMode::HeadlessEvalOnly
                                    : (is_headless ? AppMode::HeadlessTrain : AppMode::Gui);
            out.data_path = params->dataset.data_path;
            out.config_path = resolved_config_path;
            out.view_path = resolved_view_path;
            out.output_path = params->dataset.output_path;
            out.output_path_explicit = params->dataset.output_path_explicit;
            out.params = std::move(params);
            return out;
        } catch (const std::exception& e) {
            return std::unexpected(std::format("Unexpected error during argument parsing: {}", e.what()));
        }
    }

} // namespace lfs::app
#endif
