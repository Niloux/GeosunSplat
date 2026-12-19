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
        out.output_path_explicit = true;
        out.params = std::move(params);
        return out;
    }

} // namespace geosun::splat::app

#else

#include "core/environment.hpp"
#include "core/error.hpp"
#include "core/logger.hpp"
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

        std::string default_densify_error_map(const OptParams& d) {
            return std::string(geosun::splat::core::param::densify_error_map_name(d.densify_error_map));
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

        std::string default_ppisp_holdout_appearance(const OptParams& d) {
            return d.ppisp_holdout_appearance == geosun::splat::core::param::PPISPHoldoutAppearance::Nearest
                       ? "nearest"
                       : "mean";
        }

        std::string default_normal_loss_space(const OptParams& d) {
            return std::string(geosun::splat::core::param::normal_loss_space_name(d.normal_loss_space));
        }

        constexpr std::array OPTIMIZATION_CLI_BINDINGS{
            OptimizationCliBinding{"--iter", "Maximum number of training iterations", &default_size<&OptParams::iterations>, false, "; cannot be combined with --steps-scaler"},
            OptimizationCliBinding{"--sb-lobes", "Spherical Beta specular lobes per splat, added on top of the SH color; 0 turns it off", &default_int<&OptParams::sb_lobes>, false, " [0-8]; uses the gsplat rasterizer"},
            OptimizationCliBinding{"--sb-params-lr", "Learning rate for Spherical Beta lobe parameters", &default_float<&OptParams::sb_params_lr>},
            OptimizationCliBinding{"--sb-color-reg", "Keeps the Spherical Beta lobe colors small so lobes cannot flare in colors from new viewpoints; 0 turns it off", &default_float<&OptParams::sb_color_reg>},
            OptimizationCliBinding{"--sb-chroma-reg", "Pulls each Spherical Beta lobe's RGB channels toward neutral grey to suppress complementary green/magenta view-splitting; 0 turns it off", &default_float<&OptParams::sb_chroma_reg>},
            OptimizationCliBinding{"--sb-min-beta", "Minimum sharpness parameter beta (exponent = 4 * exp(beta)) preventing wide diffuse lobes", &default_float<&OptParams::sb_min_beta>},
            OptimizationCliBinding{"--sb-start-iter", "Iteration at which Spherical Beta lobes activate", &default_int<&OptParams::sb_start_iter>},
            OptimizationCliBinding{"--sb-strip-on-export", "Remove Spherical Beta lobes from final exported splats to deliver pure diffuse SH0", &default_bool<&OptParams::sb_strip_on_export>},
            OptimizationCliBinding{"--no-sb-strip-on-export", "Remove Spherical Beta lobes from final exported splats to deliver pure diffuse SH0", &default_bool<&OptParams::sb_strip_on_export>, true},
            OptimizationCliBinding{"--export-background", "Merge learned skybox background into the exported splat file when present", &default_bool<&OptParams::export_background>},
            OptimizationCliBinding{"--no-export-background", "Merge learned skybox background into the exported splat file when present", &default_bool<&OptParams::export_background>, true},
            OptimizationCliBinding{"--morton-reorder-interval", "Reorder Gaussians by 3D Morton code every N iterations (0 disables)", &default_size<&OptParams::morton_reorder_interval>},
            OptimizationCliBinding{"--max-cap", "Maximum number of gaussians", &default_int<&OptParams::max_cap>},
            OptimizationCliBinding{"--min-opacity", "Minimum opacity for pruning", &default_float<&OptParams::min_opacity>},
            OptimizationCliBinding{"--cropbox-lr-scale", "Scales Adam steps and refinement signals for rejected splats; strategy noise, decay, and resets remain active", &default_float<&OptParams::cropbox_lr_scale>},
            OptimizationCliBinding{"--cropbox-loss-weight", "Scales pixel losses for camera rays outside the active crop box", &default_float<&OptParams::cropbox_loss_weight>},
            OptimizationCliBinding{"--cropbox-growth-inside", "Share of new splats placed inside the active crop box", &default_float<&OptParams::cropbox_growth_inside>},
            OptimizationCliBinding{"--crop", "With an active crop box, removes every splat outside it when training completes and leaves them out of every export. Stopping keeps every splat so the run can resume", &default_bool<&OptParams::crop_to_cropbox>},
            OptimizationCliBinding{"--thin-structure-weight", "Makes errors on thin lines such as cables and branches count more so they are not blurred away; 0 turns it off, 0.5 to 1 works well", &default_float<&OptParams::thin_structure_weight>},
            OptimizationCliBinding{"--late-lr-anneal", "After growth ends, color and opacity learning slows to this fraction of normal speed by the last iteration, so the model does not memorize single photos; 1 turns it off", &default_float<&OptParams::late_lr_anneal>},
            OptimizationCliBinding{"--gradient-loss-weight", "From iteration 2000, also matches edges and fine texture of the photos to keep the result sharp; 0 turns it off", &default_float<&OptParams::gradient_loss_weight>},
            OptimizationCliBinding{"--densify-structure-weight", "Gives thin lines such as cables and branches priority when new splats are added; 0 turns it off", &default_float<&OptParams::densify_structure_weight>},
            OptimizationCliBinding{"--color-variance-weight", "Reduces noise in stochastic rendering by aligning visible splat colors; 0 disables", &default_float<&OptParams::color_variance_weight>},
            OptimizationCliBinding{"--gut-vis-opacity-entropy-reg", "Penalizes broad translucent splats during GUT MRNF refinement", &default_float<&OptParams::gut_vis_opacity_entropy_reg>, false, "; GUT MRNF with pixel-error densification, 0 disables (default)"},
            OptimizationCliBinding{"--color-variance-warmup-iters", "Completed training iterations before color variance starts", &default_size<&OptParams::color_variance_warmup_iters>},
            OptimizationCliBinding{"--opacity-decay-rendered-only", "Fades the opacity only of splats drawn since the last refinement, so splats out of view are not lost; no effect with GUT", &default_bool<&OptParams::opacity_decay_rendered_only>},
            OptimizationCliBinding{"--no-opacity-decay-rendered-only", "Fades the opacity only of splats drawn since the last refinement, so splats out of view are not lost; no effect with GUT", &default_bool<&OptParams::opacity_decay_rendered_only>, true},
            OptimizationCliBinding{"--steps-scaler", "Scale training step counts", &default_float<&OptParams::steps_scaler>, false, "; cannot be combined with --iter"},
            OptimizationCliBinding{"--no-error-map", "Weight MRNF refine signal by per-pixel SSIM error map", &default_bool<&OptParams::use_error_map>, true},
            OptimizationCliBinding{"--densify-error-map", "Densification error map: full SSIM or contrast-structure only", &default_densify_error_map, false, "; values: ssim, ssim_cs"},
            OptimizationCliBinding{"--max-screen-share", "Shrink splats that cover more than this share of the view; 0 or 1 disables", &default_float<&OptParams::max_screen_share>},
            OptimizationCliBinding{"--screen-share-penalty", "Soft hinge weight on log-scale for splats over the screen-share cap", &default_float<&OptParams::screen_share_penalty>},
            OptimizationCliBinding{"--no-edge-map", "Weight MRNF refine signal by Canny edge map on GT images", &default_bool<&OptParams::use_edge_map>, true},
            OptimizationCliBinding{"--growth-exchange", "At max_cap, recycle low-value splats to keep MRNF growth active until grow_until_iter", &default_bool<&OptParams::growth_exchange>},
            OptimizationCliBinding{"--no-growth-exchange", "At max_cap, recycle low-value splats to keep MRNF growth active until grow_until_iter", &default_bool<&OptParams::growth_exchange>, true},
            OptimizationCliBinding{"--bg-mode", "Background mode", &default_bg_mode, false, "; values: solidcolor, skybox"},
            OptimizationCliBinding{"--mask-mode", "Attention mask behavior during training", &default_mask_mode, false, "; values: none, ignore, segment_and_ignore"},
            OptimizationCliBinding{"--invert-masks", "Swap object and background in masks", &default_bool<&OptParams::invert_masks>},
            OptimizationCliBinding{"--no-alpha-as-mask", "Use alpha channel from RGBA images as mask source", &default_bool<&OptParams::use_alpha_as_mask>, true},
            OptimizationCliBinding{"--use-depth-loss", "Use dataset depth maps for depth supervision", &default_bool<&OptParams::use_depth_loss>},
            OptimizationCliBinding{"--depth-loss-weight", "Weight for depth supervision", &default_float<&OptParams::depth_loss_weight>},
            OptimizationCliBinding{"--depth-loss-mode", "Depth prior convention: ssi (auto-detect), ssi-disparity, or ssi-depth", &default_string<&OptParams::depth_loss_mode>},
            OptimizationCliBinding{"--use-normal-loss", "Use dataset normal maps for normal supervision", &default_bool<&OptParams::use_normal_loss>},
            OptimizationCliBinding{"--normal-loss-weight", "Weight for prior normal supervision", &default_float<&OptParams::normal_loss_weight>},
            OptimizationCliBinding{"--depth-distortion-weight", "Weight for the spread of depth along each ray, which thins layered surfaces (--gut)", &default_float<&OptParams::depth_distortion_weight>},
            OptimizationCliBinding{"--normal-start-fraction", "Fraction of total iterations at which normal supervision starts", &default_float<&OptParams::normal_start_fraction>},
            OptimizationCliBinding{"--normal-end-fraction", "Fraction of total iterations at which normal supervision stops; 1.0 keeps it on until the end", &default_float<&OptParams::normal_end_fraction>},
            OptimizationCliBinding{"--value-only-geometry-grad", "Keep external depth and normal supervision gradients off opacity and transmittance to prevent prior-induced fog", &default_bool<&OptParams::value_only_geometry_grad>},
            OptimizationCliBinding{"--no-value-only-geometry-grad", "Keep external depth and normal supervision gradients off opacity and transmittance to prevent prior-induced fog", &default_bool<&OptParams::value_only_geometry_grad>, true},
            OptimizationCliBinding{"--ppisp-holdout-appearance", "Nearest uses bracketing training photos from the same camera and photo folder", &default_ppisp_holdout_appearance},
            OptimizationCliBinding{"--normal-loss-space", "Normal prior coordinate space: auto, camera-opencv, camera-opengl, or world", &default_normal_loss_space},
            OptimizationCliBinding{"--exposure-correction", "Combine a per-photo exposure/white-balance model with a local residual grid", &default_bool<&OptParams::use_exposure_correction>},
            OptimizationCliBinding{"--no-exposure-correction", "Combine a per-photo exposure/white-balance model with a local residual grid", &default_bool<&OptParams::use_exposure_correction>, true},
            OptimizationCliBinding{"--no-calibration-correction", "Fits a small, smooth warp to every training photo that absorbs what the calibration missed (rolling shutter, stabilization, focus breathing, a slightly wrong pose), so photos that disagree by a pixel no longer blur the scene. Starts at step 1000, scaled with the step count; evaluation scores each held-out view as rendered and, in addition, after aligning the render to the photo.", &default_bool<&OptParams::calibration_correction>, true},
            OptimizationCliBinding{"--eval", "Run evaluation at specified steps", &default_bool<&OptParams::enable_eval>},
            OptimizationCliBinding{"--keep-all-checkpoints", "Keep every saved training checkpoint. By default, each new checkpoint replaces the previous one.", &default_bool<&OptParams::keep_all_checkpoints>},
            OptimizationCliBinding{"--no-keep-all-checkpoints", "Keep every saved training checkpoint. By default, each new checkpoint replaces the previous one.", &default_bool<&OptParams::keep_all_checkpoints>, true},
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
            "Pixel sets scored with the evaluation mask, as a comma list of mask (the mask), unmasked (every valid "
            "pixel, as without the mask) and inverted (the valid pixels outside the mask); only the listed sets are "
            "scored. The first set is the headline: its scores go to metrics.csv, the log and the GUI. Every listed set "
            "gets its own entry in per_image_metrics.json. Each view is rendered and its reference decoded once and SSIM "
            "reuses its full-image map; LPIPS and FLIP run once per set. Needs --eval-mask (default: mask)";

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
            if (mode == "solidcolor")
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
            return ext == ".ply" || ext == ".sog" || ext == ".resume";
        }

        std::expected<std::filesystem::path, std::string> resolve_view_file(const std::filesystem::path& view_path) {
            if (!geosun::splat::core::native_fs::exists(view_path)) {
                return std::unexpected(std::format("Path does not exist: {}", geosun::splat::core::path_to_utf8(view_path)));
            }
            if (geosun::splat::core::native_fs::is_directory(view_path)) {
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

        struct SogFlags {
            ::args::ValueFlag<int> iterations;

            explicit SogFlags(::args::Group& group)
                : iterations(group, "iterations", "SOG k-means iterations (default: 10)", {"sog-iterations"}) {}

            bool read(geosun::splat::core::param::TrainingParameters& params) {
                if (iterations)
                    params.sog_iterations = ::args::get(iterations);
                return params.sog_iterations >= 1;
            }
        };

    } // namespace

    std::expected<ParsedCli, std::string> parse_cli(
        const int argc,
        const char* const* argv,
        const bool gui_available) {
        try {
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
            ::args::Flag no_calibration_correction(
                training_group, "no_calibration_correction",
                optimization_cli_help("--no-calibration-correction"),
                {"no-calibration-correction"});
            ::args::Flag no_error_map(
                training_group, "no_error_map",
                optimization_cli_help("--no-error-map"), {"no-error-map"});
            ::args::MapFlag<std::string, geosun::splat::core::param::DensifyErrorMap> densify_error_map(
                training_group, "densify_error_map",
                optimization_cli_help("--densify-error-map"),
                {"densify-error-map"},
                std::unordered_map<std::string, geosun::splat::core::param::DensifyErrorMap>{
                    {"ssim", geosun::splat::core::param::DensifyErrorMap::Ssim},
                    {"ssim_cs", geosun::splat::core::param::DensifyErrorMap::SsimCs}});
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

            // =========================================================================
            // MASK / DEPTH / NORMAL OPTIONS
            // =========================================================================
            ::args::Group mask_sep(parser, " ");
            ::args::Group mask_group(parser, "MASK / DEPTH / NORMAL OPTIONS:");
            ::args::MapFlag<std::string, geosun::splat::core::param::MaskMode> mask_mode(
                mask_group, "mask_mode",
                optimization_cli_help("--mask-mode"),
                {"mask-mode"},
                std::unordered_map<std::string, geosun::splat::core::param::MaskMode>{
                    {"none", geosun::splat::core::param::MaskMode::None},
                    {"ignore", geosun::splat::core::param::MaskMode::Ignore},
                    {"segment_and_ignore", geosun::splat::core::param::MaskMode::SegmentAndIgnore}});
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
            ::args::Flag use_normal_loss(
                mask_group, "use_normal_loss",
                optimization_cli_help("--use-normal-loss"), {"use-normal-loss"});
            ::args::ValueFlag<float> normal_loss_weight(
                mask_group, "normal_loss_weight",
                optimization_cli_help("--normal-loss-weight"), {"normal-loss-weight"});
            ::args::ValueFlag<float> depth_distortion_weight(
                mask_group, "depth_distortion_weight",
                optimization_cli_help("--depth-distortion-weight"), {"depth-distortion-weight"});
            ::args::ValueFlag<float> normal_start_fraction(
                mask_group, "normal_start_fraction",
                optimization_cli_help("--normal-start-fraction"), {"normal-start-fraction"});
            ::args::ValueFlag<float> normal_end_fraction(
                mask_group, "normal_end_fraction",
                optimization_cli_help("--normal-end-fraction"), {"normal-end-fraction"});
            ::args::ValueFlag<std::string> normal_loss_space(
                mask_group, "normal_loss_space",
                optimization_cli_help("--normal-loss-space"), {"normal-loss-space"});
            ::args::Flag value_only_geometry_grad(
                mask_group, "value_only_geometry_grad",
                optimization_cli_help("--value-only-geometry-grad"),
                {"value-only-geometry-grad"});
            ::args::Flag no_value_only_geometry_grad(
                mask_group, "no_value_only_geometry_grad",
                "Disable value-only geometry gradient isolation",
                {"no-value-only-geometry-grad"});
            ::args::ValueFlag<float> loss_saturation_threshold(
                mask_group, "threshold",
                "Mask pixels where both render and target max-channel >= threshold (0 disables)",
                {"loss-saturation-threshold"});

            // =========================================================================
            // RENDERING OPTIONS
            // =========================================================================
            ::args::Group rendering_sep(parser, " ");
            ::args::Group rendering_group(parser, "RENDERING OPTIONS:");
            ::args::Flag use_exposure_correction(
                rendering_group, "exposure_correction",
                optimization_cli_help("--exposure-correction"), {"exposure-correction"});
            ::args::Flag no_exposure_correction(
                rendering_group, "no_exposure_correction",
                optimization_cli_help("--no-exposure-correction"), {"no-exposure-correction"});
            ::args::ValueFlag<std::string> ppisp_holdout_appearance(
                rendering_group, "ppisp_holdout_appearance",
                optimization_cli_help("--ppisp-holdout-appearance"), {"ppisp-holdout-appearance"});

            // =========================================================================
            // OUTPUT / EVAL
            // =========================================================================
            ::args::Group output_sep(parser, " ");
            ::args::Group output_group(parser, "OUTPUT / EVAL:");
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
            ::args::ValueFlag<std::string> eval_mask(
                output_group, "source", optimization_cli_help("--eval-mask"), {"eval-mask"});
            ::args::ValueFlag<std::string> eval_mask_report(
                output_group, "sets", std::string(EVAL_MASK_REPORT_HELP), {"eval-mask-report"});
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

            // =========================================================================
            // PERF / PROFILING
            // =========================================================================
            ::args::Group perf_sep(parser, " ");
            ::args::Group perf_group(parser, "PERF / PROFILING:");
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
                    const auto p = geosun::splat::core::utf8_to_path(raw_pos);
                    const auto ext = to_lower_ascii(geosun::splat::core::path_to_utf8(p.extension()));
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
                    } else if (geosun::splat::core::native_fs::is_directory(p, ec)) {
                        if (!pos_data_path.empty() || data_path) {
                            return std::unexpected("Multiple dataset directories specified");
                        }
                        pos_data_path = absolute_input_path(raw_pos);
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
                if (geosun::splat::core::native_fs::is_regular_file(candidate, ec)) {
                    resolved_config_path = candidate;
                }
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

            if (!sog_flags.read(*params)) {
                return std::unexpected("Invalid SOG options");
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
            if (min_track_length && ::args::get(min_track_length) < 0) {
                return std::unexpected("ERROR: --min-track-length must be 0 or greater");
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
            if (export_background && no_export_background) {
                return std::unexpected("ERROR: --export-background and --no-export-background cannot be used together");
            }
            if (value_only_geometry_grad && no_value_only_geometry_grad) {
                return std::unexpected("ERROR: --value-only-geometry-grad and --no-value-only-geometry-grad cannot be used together");
            }
            if (ppisp_holdout_appearance &&
                !geosun::splat::core::param::ppisp_holdout_appearance_from_string(::args::get(ppisp_holdout_appearance))) {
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

            std::optional<geosun::splat::core::param::BackgroundMode> parsed_bg_mode;
            if (bg_mode) {
                parsed_bg_mode = parse_bg_mode(::args::get(bg_mode));
                if (!parsed_bg_mode) {
                    return std::unexpected(
                        "ERROR: --bg-mode must be one of solidcolor or skybox");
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

            std::optional<geosun::splat::core::param::NormalLossSpace> parsed_normal_loss_space;
            if (cli_option_present({"--normal-loss-space"})) {
                parsed_normal_loss_space =
                    geosun::splat::core::param::normal_loss_space_from_string(::args::get(normal_loss_space));
                if (!parsed_normal_loss_space) {
                    return std::unexpected(
                        "ERROR: --normal-loss-space must be one of auto, camera-opencv, camera-opengl, or world");
                }
            }

            // Load --config or apply base defaults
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
                const bool morton_reorder_present = cli_option_present({"--morton-reorder-interval"});
                const bool color_var_warmup_present = cli_option_present({"--color-variance-warmup-iters"});

                params->cli_iterations_set = iterations_present;
                params->cli_step_values_set =
                    iterations_present || morton_reorder_present ||
                    color_var_warmup_present || (eval_steps_val && !eval_steps_val->empty());
                note_opt("iterations", iterations_present);

                if (resize_factor) {
                    ds.resize_factor = ::args::get(resize_factor);
                } else if (!params->overrides.has_dataset_key("resize_factor")) {
                    ds.resize_factor = geosun::splat::core::param::DatasetConfig{}.resize_factor;
                }
                note_ds("resize_factor", static_cast<bool>(resize_factor));

                if (max_width) {
                    ds.max_width = ::args::get(max_width);
                } else if (!params->overrides.has_dataset_key("max_width")) {
                    ds.max_width = geosun::splat::core::param::DatasetConfig{}.max_width;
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
                const bool sb_lobes_present = cli_option_present({"--sb-lobes"});
                const bool sb_params_lr_present = cli_option_present({"--sb-params-lr"});
                const bool sb_color_reg_present = cli_option_present({"--sb-color-reg"});
                const bool sb_chroma_reg_present = cli_option_present({"--sb-chroma-reg"});
                const bool sb_min_beta_present = cli_option_present({"--sb-min-beta"});
                const bool sb_start_iter_present = cli_option_present({"--sb-start-iter"});
                const bool min_opacity_present = cli_option_present({"--min-opacity"});
                const bool cropbox_lr_present = cli_option_present({"--cropbox-lr-scale"});
                const bool cropbox_loss_present = cli_option_present({"--cropbox-loss-weight"});
                const bool cropbox_growth_present = cli_option_present({"--cropbox-growth-inside"});
                const bool mask_mode_present = cli_option_present({"--mask-mode"});
                const bool depth_loss_weight_present = cli_option_present({"--depth-loss-weight"});
                const bool depth_loss_mode_present = cli_option_present({"--depth-loss-mode"});
                const bool normal_loss_weight_present = cli_option_present({"--normal-loss-weight"});
                const bool depth_distortion_present = cli_option_present({"--depth-distortion-weight"});
                const bool normal_start_present = cli_option_present({"--normal-start-fraction"});
                const bool normal_end_present = cli_option_present({"--normal-end-fraction"});
                const bool ppisp_holdout_present = cli_option_present({"--ppisp-holdout-appearance"});
                const bool loss_sat_present = cli_option_present({"--loss-saturation-threshold"});
                const bool densify_error_map_present = cli_option_present({"--densify-error-map"});
                const bool max_screen_share_present = cli_option_present({"--max-screen-share"});
                const bool screen_share_penalty_present = cli_option_present({"--screen-share-penalty"});
                const bool vis_opacity_present = cli_option_present({"--vis-opacity-entropy-reg"});
                const bool gut_vis_opacity_present = cli_option_present({"--gut-vis-opacity-entropy-reg"});
                const bool sky_nullspace_present = cli_option_present({"--sky-nullspace-reg"});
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
                if (morton_reorder_present) {
                    opt.morton_reorder_interval = static_cast<size_t>(::args::get(morton_reorder_interval));
                }
                if (sb_lobes_present) opt.sb_lobes = ::args::get(sb_lobes);
                if (sb_params_lr_present) opt.sb_params_lr = ::args::get(sb_params_lr);
                if (sb_color_reg_present) opt.sb_color_reg = ::args::get(sb_color_reg);
                if (sb_chroma_reg_present) opt.sb_chroma_reg = ::args::get(sb_chroma_reg);
                if (sb_min_beta_present) opt.sb_min_beta = ::args::get(sb_min_beta);
                if (sb_start_iter_present) opt.sb_start_iter = ::args::get(sb_start_iter);
                if (sb_strip_on_export) opt.sb_strip_on_export = true;
                if (no_sb_strip_on_export) opt.sb_strip_on_export = false;
                if (export_background) opt.export_background = true;
                if (no_export_background) opt.export_background = false;
                if (min_opacity_present) opt.min_opacity = ::args::get(min_opacity);
                if (cropbox_lr_present) opt.cropbox_lr_scale = ::args::get(cropbox_lr_scale);
                if (cropbox_loss_present) opt.cropbox_loss_weight = ::args::get(cropbox_loss_weight);
                if (cropbox_growth_present) opt.cropbox_growth_inside = ::args::get(cropbox_growth_inside);
                if (output_name_present) ds.output_name = ::args::get(output_name);

                set_val(parsed_profile_start, opt.profile_start_iter);
                set_val(parsed_profile_stop, opt.profile_stop_iter);

                set_flag(bool(use_exposure_correction), opt.use_exposure_correction);
                if (no_exposure_correction) opt.use_exposure_correction = false;
                if (no_calibration_correction) opt.calibration_correction = false;
                set_flag(bool(enable_eval) || is_eval_only, opt.enable_eval);
                set_flag(bool(eval_all), opt.eval_all);
                set_flag(bool(eval_all), opt.enable_eval);
                set_flag(bool(eval_flip), opt.eval_flip);
                set_flag(bool(eval_align_flag), opt.eval_align);
                set_flag(bool(eval_photo_align_flag), opt.eval_photo_align);
                set_val(eval_mask_val, opt.eval_mask);
                set_val(eval_mask_report_val, opt.eval_mask_report);
                if (eval_mask_val && eval_mask_val->empty()) {
                    opt.eval_mask_report.clear();
                }
                opt.headless = is_headless;
                if (no_save_eval_images) opt.enable_save_eval_images = false;
                if (keep_all_checkpoints) opt.keep_all_checkpoints = true;
                if (no_keep_all_checkpoints) opt.keep_all_checkpoints = false;

                if (parsed_bg_mode) {
                    opt.bg_mode = *parsed_bg_mode;
                }
                set_val(parsed_bg_color, opt.bg_color);
                if (parsed_bg_color) {
                    params->cli_bg_color_set = true;
                }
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

                if (mask_mode_present) opt.mask_mode = ::args::get(mask_mode);
                set_flag(bool(invert_masks), opt.invert_masks);
                if (no_alpha_as_mask) opt.use_alpha_as_mask = false;
                set_flag(bool(use_depth_loss), opt.use_depth_loss);
                if (depth_loss_weight_present) opt.depth_loss_weight = ::args::get(depth_loss_weight);
                if (depth_loss_mode_present) opt.depth_loss_mode = ::args::get(depth_loss_mode);
                set_flag(bool(use_normal_loss), opt.use_normal_loss);
                if (normal_loss_weight_present) opt.normal_loss_weight = ::args::get(normal_loss_weight);
                if (depth_distortion_present) opt.depth_distortion_weight = ::args::get(depth_distortion_weight);
                if (normal_start_present) opt.normal_start_fraction = ::args::get(normal_start_fraction);
                if (normal_end_present) opt.normal_end_fraction = ::args::get(normal_end_fraction);
                if (ppisp_holdout_present) {
                    opt.ppisp_holdout_appearance =
                        *geosun::splat::core::param::ppisp_holdout_appearance_from_string(::args::get(ppisp_holdout_appearance));
                }
                set_val(parsed_normal_loss_space, opt.normal_loss_space);
                if (loss_sat_present) opt.loss_saturation_threshold = ::args::get(loss_saturation_threshold);
                if (value_only_geometry_grad) opt.value_only_geometry_grad = true;
                if (no_value_only_geometry_grad) opt.value_only_geometry_grad = false;
                ds.invert_masks = opt.invert_masks;
                ds.mask_threshold = opt.mask_threshold;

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
                        geosun::splat::io::ScenePolicyOptions policy_opts;
                        policy_opts.apply_adaptive_schedule =
                            (resolved_config_path != (resolved_data_path / "trainer.json"));
                        policy_opts.explicit_iterations = cli_iterations_val;
                        if (max_cap_present) {
                            policy_opts.explicit_max_cap = ::args::get(max_cap);
                        }
                        policy_opts.explicit_steps_scaler = steps_scaler_present;
                        policy_opts.explicit_use_depth_loss = bool(use_depth_loss);
                        policy_opts.explicit_use_normal_loss = bool(use_normal_loss);
                        policy_opts.explicit_cropbox = bool(cropbox) || params->cropbox.has_value();
                        policy_opts.lock_full_budget = opt.full_budget_schedule;
                        if (const auto res =
                                geosun::splat::io::apply_scene_bundle_policy(*params, **bundle, policy_opts);
                            !res) {
                            return std::unexpected(res.error());
                        }
                    } else if (cli_iterations_val) {
                        const bool custom_steps_given =
                            steps_scaler_present ||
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
                note_ds("output_name", output_name_present);
                note_ds("invert_masks", bool(invert_masks));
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
                note_opt("morton_reorder_interval", morton_reorder_present);
                note_opt("sb_lobes", sb_lobes_present);
                note_opt("sb_params_lr", sb_params_lr_present);
                note_opt("sb_color_reg", sb_color_reg_present);
                note_opt("sb_chroma_reg", sb_chroma_reg_present);
                note_opt("sb_min_beta", sb_min_beta_present);
                note_opt("sb_start_iter", sb_start_iter_present);
                note_opt("sb_strip_on_export", bool(sb_strip_on_export) || bool(no_sb_strip_on_export));
                note_opt("export_background", bool(export_background) || bool(no_export_background));
                note_opt("min_opacity", min_opacity_present);
                note_opt("cropbox_lr_scale", cropbox_lr_present);
                note_opt("cropbox_loss_weight", cropbox_loss_present);
                note_opt("cropbox_growth_inside", cropbox_growth_present);
                note_opt("crop_to_cropbox", bool(crop));
                note_opt("profile_start_iter", parsed_profile_start.has_value());
                note_opt("profile_stop_iter", parsed_profile_stop.has_value());
                note_opt("use_exposure_correction",
                         bool(use_exposure_correction) || bool(no_exposure_correction));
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
                note_opt("keep_all_checkpoints",
                         bool(keep_all_checkpoints) || bool(no_keep_all_checkpoints));
                note_opt("bg_mode", parsed_bg_mode.has_value());
                note_opt("bg_color", parsed_bg_color.has_value());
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
                note_opt("use_normal_loss", bool(use_normal_loss));
                note_opt("normal_loss_weight", normal_loss_weight_present);
                note_opt("depth_distortion_weight", depth_distortion_present);
                note_opt("normal_start_fraction", normal_start_present);
                note_opt("normal_end_fraction", normal_end_present);
                note_opt("ppisp_holdout_appearance", ppisp_holdout_present);
                note_opt("normal_loss_space", parsed_normal_loss_space.has_value());
                note_opt("loss_saturation_threshold", loss_sat_present);
                note_opt("value_only_geometry_grad", bool(value_only_geometry_grad) || bool(no_value_only_geometry_grad));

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

                if (!ds_keys.empty() || no_cpu_cache_flag) {
                    const auto serialized = ds.to_json();
                    nlohmann::json cli_ds;
                    for (const char* key : ds_keys) {
                        if (serialized.contains(key)) {
                            cli_ds[key] = serialized[key];
                        }
                    }
                    if (no_cpu_cache_flag)
                        cli_ds["loading_params"]["use_cpu_memory"] = false;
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
            if (const auto err = validate_cli_nonnegative("--depth-distortion-weight", "depth_distortion_weight",
                                                          params->optimization.depth_distortion_weight)) {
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
            out.output_path_explicit = params->dataset.output_path_explicit;
            out.params = std::move(params);
            return out;
        } catch (const std::exception& e) {
            return std::unexpected(std::format("Unexpected error during argument parsing: {}", e.what()));
        }
    }

} // namespace geosun::splat::app
#endif
