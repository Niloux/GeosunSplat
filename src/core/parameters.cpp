/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/parameters.hpp"
#include "core/file_extensions.hpp"
#include "core/logger.hpp"
#include "core/native_fs.hpp"
#include "core/path_utils.hpp"
#include <algorithm>
#include <array>
#include <cassert>
#include <cctype>
#include <charconv>
#include <chrono>
#include <cmath>
#include <ctime>

#include <expected>
#include <filesystem>
#include <format>
#include <fstream>
#include <iomanip>
#include <limits>
#include <nlohmann/json.hpp>
#include <optional>
#include <ranges>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string_view>

namespace geosun::splat::core {
    namespace param {
        namespace {
            template <typename Enum>
            struct EnumWireItem {
                Enum value;
                std::string_view wire;
            };

            constexpr std::array<EnumWireItem<MaskMode>, 3> kMaskModeItems{{
                {MaskMode::None, "none"},
                {MaskMode::Ignore, "ignore"},
                {MaskMode::SegmentAndIgnore, "segment_and_ignore"},
            }};

            constexpr std::array<EnumWireItem<NormalLossSpace>, 4> kNormalLossSpaceItems{{
                {NormalLossSpace::Auto, "auto"},
                {NormalLossSpace::CameraOpenCV, "camera-opencv"},
                {NormalLossSpace::CameraOpenGL, "camera-opengl"},
                {NormalLossSpace::World, "world"},
            }};

            constexpr std::array<EnumWireItem<DensifyErrorMap>, 2> kDensifyErrorMapItems{{
                {DensifyErrorMap::Ssim, "ssim"},
                {DensifyErrorMap::SsimCs, "ssim_cs"},
            }};

            constexpr std::array<EnumWireItem<PPISPHoldoutAppearance>, 2> kPpispHoldoutAppearanceItems{{
                {PPISPHoldoutAppearance::Mean, "mean"},
                {PPISPHoldoutAppearance::Nearest, "nearest"},
            }};

            constexpr std::array<EnumWireItem<BackgroundMode>, 2> kBackgroundModeItems{{
                {BackgroundMode::SolidColor, "solid_color"},
                {BackgroundMode::Skybox, "skybox"},
            }};

            [[nodiscard]] bool is_json_integer(const nlohmann::json& value) {
                return value.is_number_integer() || value.is_number_unsigned();
            }

            [[nodiscard]] bool is_json_int32(const nlohmann::json& value) {
                if (!is_json_integer(value)) {
                    return false;
                }
                if (value.is_number_unsigned()) {
                    return value.get<std::uint64_t>() <= static_cast<std::uint64_t>(std::numeric_limits<int>::max());
                }
                const auto signed_val = value.get<std::int64_t>();
                return signed_val >= std::numeric_limits<int>::min() &&
                       signed_val <= std::numeric_limits<int>::max();
            }

            [[nodiscard]] bool is_json_size_t(const nlohmann::json& value) {
                if (value.is_number_unsigned()) {
                    return true;
                }
                return value.is_number_integer() && value.get<std::int64_t>() >= 0;
            }

            template <typename Enum, size_t N>
            [[nodiscard]] std::string format_enum_values(const std::array<EnumWireItem<Enum>, N>& items) {
                std::string accepted;
                for (const auto& item : items) {
                    if (!accepted.empty()) {
                        accepted += ", ";
                    }
                    accepted += item.wire;
                }
                return accepted;
            }

            struct OptimizationField {
                std::string_view key;
                bool (*validate)(const nlohmann::json& value, std::string_view key, std::string& error_out);
                void (*write)(nlohmann::json& out, const OptimizationParameters& params, std::string_view key);
                void (*read)(OptimizationParameters& params, const nlohmann::json& value, std::string_view key);
            };

            template <bool OptimizationParameters::* Member>
            constexpr OptimizationField bool_field(const std::string_view key) {
                return {
                    key,
                    [](const nlohmann::json& value, const std::string_view k, std::string& err) {
                        if (!value.is_boolean()) {
                            err = std::format("Invalid type for optimization.{}; expected boolean", k);
                            return false;
                        }
                        return true;
                    },
                    [](nlohmann::json& out, const OptimizationParameters& p, const std::string_view k) {
                        out[std::string(k)] = p.*Member;
                    },
                    [](OptimizationParameters& p, const nlohmann::json& value, std::string_view) {
                        p.*Member = value.get<bool>();
                    },
                };
            }

            template <int OptimizationParameters::* Member>
            constexpr OptimizationField int_field(const std::string_view key) {
                return {
                    key,
                    [](const nlohmann::json& value, const std::string_view k, std::string& err) {
                        if (!is_json_int32(value)) {
                            err = std::format("Invalid type for optimization.{}; expected integer", k);
                            return false;
                        }
                        return true;
                    },
                    [](nlohmann::json& out, const OptimizationParameters& p, const std::string_view k) {
                        out[std::string(k)] = p.*Member;
                    },
                    [](OptimizationParameters& p, const nlohmann::json& value, std::string_view) {
                        p.*Member = value.get<int>();
                    },
                };
            }

            template <float OptimizationParameters::* Member>
            constexpr OptimizationField float_field(const std::string_view key) {
                return {
                    key,
                    [](const nlohmann::json& value, const std::string_view k, std::string& err) {
                        if (!value.is_number()) {
                            err = std::format("Invalid type for optimization.{}; expected number", k);
                            return false;
                        }
                        return true;
                    },
                    [](nlohmann::json& out, const OptimizationParameters& p, const std::string_view k) {
                        out[std::string(k)] = p.*Member;
                    },
                    [](OptimizationParameters& p, const nlohmann::json& value, std::string_view) {
                        p.*Member = value.get<float>();
                    },
                };
            }

            template <size_t OptimizationParameters::* Member>
            constexpr OptimizationField size_field(const std::string_view key) {
                return {
                    key,
                    [](const nlohmann::json& value, const std::string_view k, std::string& err) {
                        if (!is_json_size_t(value)) {
                            err = std::format("Invalid type for optimization.{}; expected non-negative integer", k);
                            return false;
                        }
                        return true;
                    },
                    [](nlohmann::json& out, const OptimizationParameters& p, const std::string_view k) {
                        out[std::string(k)] = p.*Member;
                    },
                    [](OptimizationParameters& p, const nlohmann::json& value, std::string_view) {
                        p.*Member = value.get<size_t>();
                    },
                };
            }

            template <std::string OptimizationParameters::* Member>
            constexpr OptimizationField string_field(const std::string_view key) {
                return {
                    key,
                    [](const nlohmann::json& value, const std::string_view k, std::string& err) {
                        if (!value.is_string()) {
                            err = std::format("Invalid type for optimization.{}; expected string", k);
                            return false;
                        }
                        return true;
                    },
                    [](nlohmann::json& out, const OptimizationParameters& p, const std::string_view k) {
                        out[std::string(k)] = p.*Member;
                    },
                    [](OptimizationParameters& p, const nlohmann::json& value, std::string_view) {
                        p.*Member = value.get<std::string>();
                    },
                };
            }

            template <typename Enum, Enum OptimizationParameters::* Member, const auto& Items>
            constexpr OptimizationField enum_field(const std::string_view key) {
                return {
                    key,
                    [](const nlohmann::json& value, const std::string_view k, std::string& err) {
                        if (!value.is_string()) {
                            err = std::format("Invalid value {} for optimization field '{}'; accepted values: {}",
                                              value.dump(), k, format_enum_values(Items));
                            return false;
                        }
                        const auto wire_value = value.get<std::string>();
                        const auto it = std::ranges::find(Items, wire_value, &EnumWireItem<Enum>::wire);
                        if (it == Items.end()) {
                            err = std::format("Invalid value '{}' for optimization field '{}'; accepted values: {}",
                                              wire_value, k, format_enum_values(Items));
                            return false;
                        }
                        return true;
                    },
                    [](nlohmann::json& out, const OptimizationParameters& p, const std::string_view k) {
                        const Enum current = p.*Member;
                        const auto it = std::ranges::find(Items, current, &EnumWireItem<Enum>::value);
                        if (it == Items.end()) {
                            throw std::runtime_error(std::format("Optimization enum has an invalid value: {}", k));
                        }
                        out[std::string(k)] = it->wire;
                    },
                    [](OptimizationParameters& p, const nlohmann::json& value, const std::string_view k) {
                        const auto wire_value = value.get<std::string>();
                        const auto it = std::ranges::find(Items, wire_value, &EnumWireItem<Enum>::wire);
                        if (it != Items.end()) {
                            p.*Member = it->value;
                        } else {
                            LOG_WARN("Invalid value '{}' for optimization.{}; keeping default", wire_value, k);
                        }
                    },
                };
            }

            constexpr std::array kOptimizationFields{
                // Training control
                size_field<&OptimizationParameters::iterations>("iterations"),
                int_field<&OptimizationParameters::sb_lobes>("sb_lobes"),
                float_field<&OptimizationParameters::sb_params_lr>("sb_params_lr"),
                int_field<&OptimizationParameters::sb_start_iter>("sb_start_iter"),
                float_field<&OptimizationParameters::sb_min_beta>("sb_min_beta"),
                bool_field<&OptimizationParameters::sb_strip_on_export>("sb_strip_on_export"),
                bool_field<&OptimizationParameters::export_background>("export_background"),
                int_field<&OptimizationParameters::max_cap>("max_cap"),
                // Learning rates
                float_field<&OptimizationParameters::means_lr>("means_lr"),
                float_field<&OptimizationParameters::means_lr_end>("means_lr_end"),
                float_field<&OptimizationParameters::ray_depth_lr>("ray_depth_lr"),
                float_field<&OptimizationParameters::shs_lr>("shs_lr"),
                float_field<&OptimizationParameters::opacity_lr>("opacity_lr"),
                float_field<&OptimizationParameters::scaling_lr>("scaling_lr"),
                float_field<&OptimizationParameters::scaling_lr_end>("scaling_lr_end"),
                float_field<&OptimizationParameters::late_lr_anneal>("late_lr_anneal"),
                float_field<&OptimizationParameters::rotation_lr>("rotation_lr"),
                float_field<&OptimizationParameters::cropbox_lr_scale>("cropbox_lr_scale"),
                float_field<&OptimizationParameters::cropbox_loss_weight>("cropbox_loss_weight"),
                bool_field<&OptimizationParameters::crop_to_cropbox>("crop_to_cropbox"),
                float_field<&OptimizationParameters::cropbox_growth_inside>("cropbox_growth_inside"),
                // Loss parameters
                float_field<&OptimizationParameters::lambda_dssim>("lambda_dssim"),
                float_field<&OptimizationParameters::loss_saturation_threshold>("loss_saturation_threshold"),
                float_field<&OptimizationParameters::color_variance_weight>("color_variance_weight"),
                size_field<&OptimizationParameters::color_variance_warmup_iters>("color_variance_warmup_iters"),
                float_field<&OptimizationParameters::opacity_reg>("opacity_reg"),
                float_field<&OptimizationParameters::scale_reg>("scale_reg"),
                float_field<&OptimizationParameters::scale_reg_decay_power>("scale_reg_decay_power"),
                float_field<&OptimizationParameters::erank_reg>("erank_reg"),
                float_field<&OptimizationParameters::dc_reg>("dc_reg"),
                float_field<&OptimizationParameters::sb_color_reg>("sb_color_reg"),
                float_field<&OptimizationParameters::sb_chroma_reg>("sb_chroma_reg"),
                float_field<&OptimizationParameters::vis_opacity_entropy_reg>("vis_opacity_entropy_reg"),
                float_field<&OptimizationParameters::gut_vis_opacity_entropy_reg>("gut_vis_opacity_entropy_reg"),
                float_field<&OptimizationParameters::sky_nullspace_reg>("sky_nullspace_reg"),
                float_field<&OptimizationParameters::thin_structure_weight>("thin_structure_weight"),
                float_field<&OptimizationParameters::gradient_loss_weight>("gradient_loss_weight"),
                bool_field<&OptimizationParameters::opacity_decay_rendered_only>("opacity_decay_rendered_only"),
                float_field<&OptimizationParameters::densify_structure_weight>("densify_structure_weight"),
                // Refinement
                size_field<&OptimizationParameters::refine_every>("refine_every"),
                size_field<&OptimizationParameters::start_refine>("start_refine"),
                size_field<&OptimizationParameters::stop_refine>("stop_refine"),
                size_field<&OptimizationParameters::morton_reorder_interval>("morton_reorder_interval"),
                float_field<&OptimizationParameters::min_opacity>("min_opacity"),
                float_field<&OptimizationParameters::init_opacity>("init_opacity"),
                float_field<&OptimizationParameters::init_scaling>("init_scaling"),
                // Mask, depth, and normal parameters
                enum_field<MaskMode, &OptimizationParameters::mask_mode, kMaskModeItems>("mask_mode"),
                bool_field<&OptimizationParameters::invert_masks>("invert_masks"),
                float_field<&OptimizationParameters::mask_threshold>("mask_threshold"),
                float_field<&OptimizationParameters::mask_opacity_penalty_weight>("mask_opacity_penalty_weight"),
                float_field<&OptimizationParameters::mask_opacity_penalty_power>("mask_opacity_penalty_power"),
                bool_field<&OptimizationParameters::use_alpha_as_mask>("use_alpha_as_mask"),
                bool_field<&OptimizationParameters::use_depth_loss>("use_depth_loss"),
                float_field<&OptimizationParameters::depth_loss_weight>("depth_loss_weight"),
                string_field<&OptimizationParameters::depth_loss_mode>("depth_loss_mode"),
                bool_field<&OptimizationParameters::use_normal_loss>("use_normal_loss"),
                float_field<&OptimizationParameters::normal_loss_weight>("normal_loss_weight"),
                float_field<&OptimizationParameters::depth_distortion_weight>("depth_distortion_weight"),
                float_field<&OptimizationParameters::normal_start_fraction>("normal_start_fraction"),
                float_field<&OptimizationParameters::normal_end_fraction>("normal_end_fraction"),
                bool_field<&OptimizationParameters::value_only_geometry_grad>("value_only_geometry_grad"),
                enum_field<NormalLossSpace, &OptimizationParameters::normal_loss_space, kNormalLossSpaceItems>("normal_loss_space"),
                // Exposure correction / bilateral grid
                bool_field<&OptimizationParameters::use_exposure_correction>("use_exposure_correction"),
                int_field<&OptimizationParameters::exposure_correction_grid_start_iter>("exposure_correction_grid_start_iter"),
                int_field<&OptimizationParameters::bilateral_grid_X>("bilateral_grid_X"),
                int_field<&OptimizationParameters::bilateral_grid_Y>("bilateral_grid_Y"),
                int_field<&OptimizationParameters::bilateral_grid_W>("bilateral_grid_W"),
                float_field<&OptimizationParameters::tv_loss_weight>("tv_loss_weight"),
                // MRNF strategy parameters
                float_field<&OptimizationParameters::grow_fraction>("grow_fraction"),
                size_field<&OptimizationParameters::grow_until_iter>("grow_until_iter"),
                float_field<&OptimizationParameters::opacity_decay>("opacity_decay"),
                float_field<&OptimizationParameters::scale_decay>("scale_decay"),
                float_field<&OptimizationParameters::means_noise_weight>("means_noise_weight"),
                float_field<&OptimizationParameters::bounds_percentile>("bounds_percentile"),
                bool_field<&OptimizationParameters::use_error_map>("use_error_map"),
                enum_field<DensifyErrorMap, &OptimizationParameters::densify_error_map, kDensifyErrorMapItems>("densify_error_map"),
                float_field<&OptimizationParameters::max_screen_share>("max_screen_share"),
                float_field<&OptimizationParameters::screen_share_penalty>("screen_share_penalty"),
                bool_field<&OptimizationParameters::use_edge_map>("use_edge_map"),
                bool_field<&OptimizationParameters::growth_exchange>("growth_exchange"),
                // Flags & evaluation
                bool_field<&OptimizationParameters::calibration_correction>("calibration_correction"),
                enum_field<PPISPHoldoutAppearance, &OptimizationParameters::ppisp_holdout_appearance, kPpispHoldoutAppearanceItems>("ppisp_holdout_appearance"),
                bool_field<&OptimizationParameters::headless>("headless"),
                bool_field<&OptimizationParameters::enable_eval>("enable_eval"),
                bool_field<&OptimizationParameters::keep_all_checkpoints>("keep_all_checkpoints"),
                bool_field<&OptimizationParameters::eval_all>("eval_all"),
                bool_field<&OptimizationParameters::eval_flip>("eval_flip"),
                string_field<&OptimizationParameters::eval_mask>("eval_mask"),
                string_field<&OptimizationParameters::eval_mask_report>("eval_mask_report"),
                float_field<&OptimizationParameters::steps_scaler>("steps_scaler"),
                float_field<&OptimizationParameters::image_count_scaler>("image_count_scaler"),
                enum_field<BackgroundMode, &OptimizationParameters::bg_mode, kBackgroundModeItems>("bg_mode"),
            };

            constexpr std::array<std::string_view, 9> kExtraOptimizationKeys{{
                "strategy",
                "eval_steps",
                "save_steps",
                "enable_save_eval_images",
                "bg_color",
                "seed",
                "eval_align",
                "eval_photo_align",
                "full_budget_schedule",
            }};

            constexpr std::array<std::string_view, 13> kKnownDatasetKeys{{
                "data_path",
                "output_folder",
                "output_path",
                "images",
                "resize_factor",
                "max_width",
                "min_track_length",
                "test_every",
                "output_name",
                "invert_masks",
                "mask_threshold",
                "val_list_path",
                "loading_params",
            }};

            constexpr std::array<std::string_view, 6> kKnownLoadingParamsKeys{{
                "use_cpu_memory",
                "min_cpu_free_memory_ratio",
                "min_cpu_free_GB",
                "print_cache_status",
                "print_status_freq_num",
                "raw_cache_memory_ratio",
            }};

            [[nodiscard]] const OptimizationField* find_optimization_field(const std::string_view key) {
                const auto it = std::ranges::find(kOptimizationFields, key, &OptimizationField::key);
                return it == kOptimizationFields.end() ? nullptr : &(*it);
            }

            [[nodiscard]] bool is_known_optimization_key(const std::string_view key) {
                return find_optimization_field(key) != nullptr ||
                       std::ranges::find(kExtraOptimizationKeys, key) != kExtraOptimizationKeys.end();
            }

            [[nodiscard]] bool is_known_dataset_key(const std::string_view key) {
                return std::ranges::find(kKnownDatasetKeys, key) != kKnownDatasetKeys.end();
            }

            [[nodiscard]] bool is_known_loading_params_key(const std::string_view key) {
                return std::ranges::find(kKnownLoadingParamsKeys, key) != kKnownLoadingParamsKeys.end();
            }

            [[nodiscard]] nlohmann::json filter_known_keys(
                const nlohmann::json& obj,
                bool (*is_known)(std::string_view)) {
                nlohmann::json filtered = nlohmann::json::object();
                for (auto it = obj.begin(); it != obj.end(); ++it) {
                    if (is_known(it.key())) {
                        filtered[it.key()] = it.value();
                    } else {
                        LOG_WARN("Ignoring unknown parameter '{}'", it.key());
                    }
                }
                return filtered;
            }

            [[nodiscard]] nlohmann::json filter_dataset_json(const nlohmann::json& obj) {
                auto filtered = filter_known_keys(obj, is_known_dataset_key);
                if (const auto loading = filtered.find("loading_params");
                    loading != filtered.end() && loading->is_object()) {
                    *loading = filter_known_keys(*loading, is_known_loading_params_key);
                }
                return filtered;
            }

            [[nodiscard]] std::optional<std::string> validate_optimization_json_types(
                const nlohmann::json& json) {
                if (!json.is_object())
                    return std::nullopt;
                const auto check = [&json](const std::string_view key, const std::string_view expected, auto predicate)
                    -> std::optional<std::string> {
                    if (json.contains(key) && !predicate(json.at(key)))
                        return std::format("Invalid type for optimization.{}; expected {}", key, expected);
                    return std::nullopt;
                };
                if (auto error = check("strategy", "string", [](const auto& value) { return value.is_string(); }))
                    return error;
                if (auto error = check("enable_save_eval_images", "boolean", [](const auto& value) { return value.is_boolean(); }))
                    return error;
                if (auto error = check("seed", "non-negative integer", is_json_size_t))
                    return error;
                for (const auto key : {"eval_align", "eval_photo_align", "full_budget_schedule"}) {
                    if (auto error = check(key, "boolean", [](const auto& value) { return value.is_boolean(); }))
                        return error;
                }

                for (const auto& field : kOptimizationFields) {
                    if (!json.contains(field.key))
                        continue;
                    std::string err;
                    if (!field.validate(json.at(field.key), field.key, err))
                        return err;
                }

                for (const auto& key : {"eval_steps", "save_steps"}) {
                    if (!json.contains(key))
                        continue;
                    const auto& value = json.at(key);
                    if (!value.is_array() || !std::ranges::all_of(value, is_json_size_t)) {
                        return std::format(
                            "Invalid type for optimization.{}; expected array of non-negative integers",
                            key);
                    }
                }
                if (json.contains("bg_color")) {
                    const auto& value = json.at("bg_color");
                    if (!value.is_array() || value.size() != 3 ||
                        !std::ranges::all_of(value, [](const auto& component) { return component.is_number(); })) {
                        return "Invalid type for optimization.bg_color; expected array of 3 numbers";
                    }
                }
                return std::nullopt;
            }

            [[nodiscard]] std::optional<std::string> validate_dataset_json_types(const nlohmann::json& json) {
                if (!json.is_object())
                    return std::nullopt;
                const auto check = [&json](const std::string_view key, const std::string_view expected, auto predicate)
                    -> std::optional<std::string> {
                    if (json.contains(key) && !predicate(json.at(key)))
                        return std::format("Invalid type for dataset.{}; expected {}", key, expected);
                    return std::nullopt;
                };
                if (auto error = check("data_path", "string", [](const auto& v) { return v.is_string(); }))
                    return error;
                if (auto error = check("output_folder", "string", [](const auto& v) { return v.is_string(); }))
                    return error;
                if (auto error = check("output_path", "string", [](const auto& v) { return v.is_string(); }))
                    return error;
                if (auto error = check("images", "string", [](const auto& v) { return v.is_string(); }))
                    return error;
                if (auto error = check("resize_factor", "integer", is_json_int32))
                    return error;
                if (auto error = check("max_width", "integer", is_json_int32))
                    return error;
                if (auto error = check("min_track_length", "integer", is_json_int32))
                    return error;
                if (auto error = check("test_every", "integer", is_json_int32))
                    return error;
                if (auto error = check("output_name", "string", [](const auto& v) { return v.is_string(); }))
                    return error;
                if (auto error = check("invert_masks", "boolean", [](const auto& v) { return v.is_boolean(); }))
                    return error;
                if (auto error = check("mask_threshold", "number", [](const auto& v) { return v.is_number(); }))
                    return error;
                if (auto error = check("val_list_path", "string", [](const auto& v) { return v.is_string(); }))
                    return error;
                if (auto error = check("loading_params", "object", [](const auto& v) { return v.is_object(); }))
                    return error;
                if (json.contains("loading_params")) {
                    const auto& loading = json.at("loading_params");
                    for (const auto key : {"use_cpu_memory", "print_cache_status"}) {
                        if (loading.contains(key) && !loading.at(key).is_boolean())
                            return std::format("Invalid type for dataset.loading_params.{}; expected boolean", key);
                    }
                    for (const auto key : {"min_cpu_free_memory_ratio", "min_cpu_free_GB", "raw_cache_memory_ratio"}) {
                        if (loading.contains(key) && !loading.at(key).is_number())
                            return std::format("Invalid type for dataset.loading_params.{}; expected number", key);
                    }
                    if (loading.contains("print_status_freq_num") && !is_json_int32(loading.at("print_status_freq_num")))
                        return "Invalid type for dataset.loading_params.print_status_freq_num; expected integer";
                }
                return std::nullopt;
            }

            void write_optimization_fields(
                nlohmann::json& json,
                const OptimizationParameters& params) {
                for (const auto& field : kOptimizationFields) {
                    field.write(json, params, field.key);
                }
            }

            void read_optimization_fields(
                const nlohmann::json& json,
                OptimizationParameters& params) {
                for (auto it = json.begin(); it != json.end(); ++it) {
                    if (const auto* field = find_optimization_field(it.key())) {
                        field->read(params, it.value(), field->key);
                    } else if (std::ranges::find(kExtraOptimizationKeys, it.key()) == kExtraOptimizationKeys.end()) {
                        LOG_WARN("Ignoring unknown parameter '{}'", it.key());
                    }
                }
            }

            nlohmann::json parse_overlay_object(const std::string_view text) {
                if (text.empty())
                    return nlohmann::json::object();
                auto parsed = nlohmann::json::parse(text);
                if (!parsed.is_object())
                    return nlohmann::json::object();
                return parsed;
            }

            bool overlay_has_key(const std::string_view text, const std::string_view key) {
                if (text.empty() || key.empty())
                    return false;
                return parse_overlay_object(text).contains(key);
            }

            void apply_optimization_json_overlay(
                OptimizationParameters& params,
                const nlohmann::json& json) {
                if (json.contains("strategy")) {
                    const auto strategy = json.at("strategy").get<std::string>();
                    if (is_mrnf_strategy(strategy)) {
                        params.strategy = std::string(kStrategyMRNF);
                    } else {
                        LOG_WARN("Invalid strategy '{}' in JSON, using mrnf", strategy);
                    }
                }
                read_optimization_fields(json, params);

                if (json.contains("eval_steps")) {
                    params.eval_steps.clear();
                    for (const auto& step : json.at("eval_steps"))
                        params.eval_steps.push_back(step.get<size_t>());
                }
                if (json.contains("save_steps")) {
                    params.save_steps.clear();
                    for (const auto& step : json.at("save_steps"))
                        params.save_steps.push_back(step.get<size_t>());
                }
                if (json.contains("enable_save_eval_images"))
                    params.enable_save_eval_images = json.at("enable_save_eval_images");
                if (json.contains("bg_color") && json.at("bg_color").is_array() &&
                    json.at("bg_color").size() == 3) {
                    params.bg_color = {
                        json.at("bg_color")[0],
                        json.at("bg_color")[1],
                        json.at("bg_color")[2]};
                }
                if (json.contains("seed"))
                    params.seed = json.at("seed").get<std::uint64_t>();
                if (json.contains("eval_align"))
                    params.eval_align = json.at("eval_align").get<bool>();
                if (json.contains("eval_photo_align"))
                    params.eval_photo_align = json.at("eval_photo_align").get<bool>();
                if (json.contains("full_budget_schedule"))
                    params.full_budget_schedule = json.at("full_budget_schedule").get<bool>();

                if (json.contains("depth_loss_mode") &&
                    (params.depth_loss_mode == "pearson" ||
                     params.depth_loss_mode == "adaptive-warped-l1")) {
                    LOG_WARN(
                        "Migrating legacy depth loss mode '{}' to 'ssi'; the current depth "
                        "pipeline auto-detects whether the prior stores depth or disparity",
                        params.depth_loss_mode);
                    params.depth_loss_mode = "ssi";
                }
            }

            void apply_dataset_json_overlay(DatasetConfig& dataset, const nlohmann::json& j) {
                if (j.contains("data_path"))
                    dataset.data_path = utf8_to_path(j["data_path"].get<std::string>());
                if (j.contains("output_folder"))
                    dataset.output_path = utf8_to_path(j["output_folder"].get<std::string>());
                if (j.contains("output_path"))
                    dataset.output_path = utf8_to_path(j["output_path"].get<std::string>());
                if (j.contains("images"))
                    dataset.images = j["images"].get<std::string>();
                if (j.contains("resize_factor"))
                    dataset.resize_factor = j["resize_factor"].get<int>();
                if (j.contains("max_width"))
                    dataset.max_width = j["max_width"].get<int>();
                if (j.contains("min_track_length"))
                    dataset.min_track_length = j["min_track_length"].get<int>();
                if (j.contains("test_every"))
                    dataset.test_every = j["test_every"].get<int>();
                if (j.contains("output_name"))
                    dataset.output_name = j["output_name"].get<std::string>();
                if (j.contains("invert_masks"))
                    dataset.invert_masks = j["invert_masks"].get<bool>();
                if (j.contains("mask_threshold"))
                    dataset.mask_threshold = j["mask_threshold"].get<float>();
                if (j.contains("val_list_path"))
                    dataset.val_list_path = utf8_to_path(j["val_list_path"].get<std::string>());
                if (j.contains("loading_params") && j["loading_params"].is_object()) {
                    const auto& loading = j["loading_params"];
                    auto merged = dataset.loading_params.to_json();
                    for (auto it = loading.begin(); it != loading.end(); ++it)
                        merged[it.key()] = it.value();
                    dataset.loading_params = LoadingParams::from_json(merged);
                }
            }

            [[nodiscard]] geosun::splat::Error config_import_error(std::string detail, const std::filesystem::path& path) {
                geosun::splat::SmallFields fields;
                fields.add("path", path_to_utf8(path));
                return geosun::splat::make_error(geosun::splat::ErrorInit{
                    .code = geosun::splat::ErrorCode::InvalidArgument,
                    .domain = geosun::splat::ErrorDomain::IO,
                    .user_message = "The config file could not be imported.",
                    .detail = std::move(detail),
                    .detection = LFS_SOURCE_SITE_CURRENT(),
                    .fields = std::move(fields),
                });
            }

            std::expected<nlohmann::json, std::string> read_json_file(const std::filesystem::path& path) {
                if (!geosun::splat::core::native_fs::exists(path)) {
                    return std::unexpected(std::format("Config file not found: {}", path_to_utf8(path)));
                }

                std::ifstream file;
                if (!open_file_for_read(path, file)) {
                    return std::unexpected(std::format("Cannot open config: {}", path_to_utf8(path)));
                }

                try {
                    std::stringstream buffer;
                    buffer << file.rdbuf();
                    return nlohmann::json::parse(buffer.str());
                } catch (const nlohmann::json::parse_error& e) {
                    return std::unexpected(std::format("JSON parse error in {}: {}", path_to_utf8(path), e.what()));
                }
            }
        } // namespace

        namespace {
            template <typename Scale>
            void scale_schedule(OptimizationParameters& p, Scale scale) {
                const auto interval = [&](size_t v) { return std::max<size_t>(1, scale(v)); };
                const auto scale_nonnegative_int = [&](int& field) {
                    if (field < 0)
                        return;
                    const size_t scaled = scale(static_cast<size_t>(field));
                    field = static_cast<int>(std::min<size_t>(
                        scaled, static_cast<size_t>(std::numeric_limits<int>::max())));
                };
                p.iterations = scale(p.iterations);
                p.start_refine = scale(p.start_refine);
                p.stop_refine = scale(p.stop_refine);
                p.refine_every = interval(p.refine_every);
                p.morton_reorder_interval = scale(p.morton_reorder_interval);
                p.grow_until_iter = scale(p.grow_until_iter);
                p.color_variance_warmup_iters = scale(p.color_variance_warmup_iters);
                scale_nonnegative_int(p.sb_start_iter);
                scale_nonnegative_int(p.exposure_correction_grid_start_iter);
                for (auto* steps : {&p.eval_steps, &p.save_steps}) {
                    std::set<size_t> unique;
                    for (const size_t step : *steps) {
                        if (const size_t scaled = scale(step); scaled > 0)
                            unique.insert(scaled);
                    }
                    steps->assign(unique.begin(), unique.end());
                }
            }
        } // namespace

        void OptimizationParameters::scale_steps(const float ratio) {
            scale_schedule(*this, [ratio](const size_t step) {
                const float product = static_cast<float>(step) * ratio;
                if (!std::isfinite(product) || product >= 0x1p63f || product < -0x1p63f)
                    return std::numeric_limits<size_t>::max();
                return static_cast<size_t>(std::llround(product));
            });
        }

        OptimizationParameters OptimizationParameters::scaled_to_iterations(const size_t target) const {
            constexpr uint64_t limit = std::numeric_limits<int>::max();
            if (!iterations || iterations > limit || !target || target > limit)
                throw std::invalid_argument("Iteration count is outside the trainer range");
            const float previous_factor = steps_scaler > 0.0f ? steps_scaler : 1.0f;
            const double factor = previous_factor * (static_cast<double>(target) / iterations);
            if (!std::isfinite(factor) || factor > std::numeric_limits<float>::max())
                throw std::invalid_argument("Step scaling factor is outside the supported range");
            auto scaled = *this;
            scaled.steps_scaler = static_cast<float>(factor);
            const float legacy_ratio = scaled.steps_scaler / previous_factor;
            const uint64_t half = iterations / 2;
            // Largest input whose rounded product still fits a signed trainer step.
            const uint64_t last_reachable = ((limit + 1) * iterations - 1 - half) / target;
            const auto unreachable = [&](size_t step) { return step > last_reachable; };
            std::erase_if(scaled.eval_steps, unreachable);
            std::erase_if(scaled.save_steps, unreachable);
            scale_schedule(scaled, [&](const size_t step) {
                if (unreachable(step))
                    throw std::invalid_argument("Scaled step exceeds the trainer limit");
                if (step == iterations)
                    return target;
                const uint64_t value = (static_cast<uint64_t>(step) * target + half) / iterations;
                constexpr size_t consecutive_float_integers = size_t{1} << std::numeric_limits<float>::digits;
                if (std::max({iterations, target, step}) <= consecutive_float_integers && value <= consecutive_float_integers)
                    return static_cast<size_t>(std::llround(static_cast<float>(step) * legacy_ratio));
                return static_cast<size_t>(value);
            });
            return scaled;
        }

        float OptimizationParameters::color_variance_weight_at(const int iteration) const {
            return iteration > 0 && static_cast<size_t>(iteration) > color_variance_warmup_iters
                       ? color_variance_weight
                       : 0.0f;
        }

        int OptimizationParameters::calibration_correction_start_iteration() const {
            // A scaler of zero or below means no step scaling; the field never starts on the untrained scene.
            const float scaler = steps_scaler > 0.f ? steps_scaler : 1.f;
            return std::max(1, static_cast<int>(std::lround(CALIBRATION_CORRECTION_START_ITER * scaler)));
        }

        void OptimizationParameters::apply_step_scaling() {
            if (steps_scaler <= 0.f || steps_scaler == 1.f)
                return;
            LOG_INFO("Scaling training steps by factor: {}", steps_scaler);
            scale_steps(steps_scaler);
        }

        void OptimizationParameters::remove_step_scaling() {
            if (steps_scaler <= 0.f || steps_scaler == 1.f)
                return;
            scale_steps(1.0f / steps_scaler);
        }

        int OptimizationParameters::resolved_total_iterations() const {
            const uint64_t total = std::min(uint64_t(iterations), uint64_t(std::numeric_limits<int>::max()));
            return static_cast<int>(total);
        }

        bool OptimizationParameters::normal_supervision_active(const int iter) const {
            if (!use_normal_loss)
                return false;
            const int total = std::max(1, resolved_total_iterations());
            if (normal_start_fraction == 1.0f)
                return iter >= total;
            const float total_f = static_cast<float>(total);
            const int start_iter = static_cast<int>(normal_start_fraction * total_f);
            if (iter < start_iter)
                return false;
            // 1.0 keeps supervision on through the inclusive last iteration.
            return normal_end_fraction >= 1.0f ||
                   static_cast<float>(iter) < normal_end_fraction * total_f;
        }

        float OptimizationParameters::scale_reg_at(const int iter) const {
            if (scale_reg_decay_power < 0.0f)
                return scale_reg;
            const float p = std::max(scale_reg_decay_power, 0.0f);
            const float t = std::clamp(static_cast<float>(iter) /
                                           static_cast<float>(std::max<size_t>(iterations, 1)),
                                       0.0f, 1.0f);
            return scale_reg * (p + 1.0f) * std::pow(1.0f - t, p);
        }

        float OptimizationParameters::auto_mrnf_shs_lr(const int max_cap) {
            constexpr double kReferenceCapacity = 1'000'000.0;
            const double cap = std::max(static_cast<double>(max_cap), kReferenceCapacity);
            return static_cast<float>(0.005 * std::sqrt(kReferenceCapacity / cap));
        }

        float OptimizationParameters::auto_mrnf_grow_fraction(const int max_cap) {
            constexpr double kReferenceCapacity = 1'000'000.0;
            constexpr double kSaturationCapacity = 5'000'000.0;
            constexpr double kAtReference = 0.0758;
            constexpr double kAtSaturation = 0.12;
            const double cap = std::clamp(static_cast<double>(max_cap),
                                          kReferenceCapacity, kSaturationCapacity);
            const double t = std::log(cap / kReferenceCapacity) /
                             std::log(kSaturationCapacity / kReferenceCapacity);
            return static_cast<float>(kAtReference + t * (kAtSaturation - kAtReference));
        }

        void OptimizationParameters::resolve_mrnf_capacity_defaults() {
            if (grow_fraction < 0.0f)
                grow_fraction = auto_mrnf_grow_fraction(max_cap);
            if (shs_lr < 0.0f)
                shs_lr = auto_mrnf_shs_lr(max_cap);
        }

        bool is_eval_mask_folder(const std::string_view spec) {
            return spec.starts_with("masks:");
        }

        std::string_view eval_mask_folder(const std::string_view spec) {
            assert(is_eval_mask_folder(spec));
            return spec.substr(6);
        }

        namespace {
            template <size_t N>
            std::optional<std::array<float, N>> parse_float_list(std::string_view rest) {
                std::array<float, N> values{};
                for (size_t i = 0; i < N; ++i) {
                    const auto comma = rest.find(',');
                    if ((comma == std::string_view::npos) != (i + 1 == N))
                        return std::nullopt;
                    auto token = rest.substr(0, comma);
                    while (!token.empty() && std::isspace(static_cast<unsigned char>(token.front())))
                        token.remove_prefix(1);
                    while (!token.empty() && std::isspace(static_cast<unsigned char>(token.back())))
                        token.remove_suffix(1);
                    const auto [end, error] = std::from_chars(token.data(), token.data() + token.size(), values[i]);
                    if (token.empty() || error != std::errc{} || end != token.data() + token.size() ||
                        !std::isfinite(values[i]))
                        return std::nullopt;
                    if (comma != std::string_view::npos)
                        rest.remove_prefix(comma + 1);
                }
                return values;
            }
        } // namespace

        std::optional<std::array<float, 6>> parse_cropbox_bounds(const std::string_view spec) {
            const auto box = parse_float_list<6>(spec);
            if (!box)
                return std::nullopt;
            for (size_t axis = 0; axis < 3; ++axis) {
                if (!((*box)[axis] < (*box)[axis + 3]))
                    return std::nullopt;
            }
            return box;
        }

        std::optional<std::array<float, 3>> parse_cropbox_rotation(const std::string_view spec) {
            return parse_float_list<3>(spec);
        }

        std::string normalize_eval_mask(const std::string_view spec) {
            if (spec.empty() || spec == "none")
                return {};
            if (is_eval_mask_folder(spec)) {
                std::error_code error;
                auto absolute = std::filesystem::absolute(utf8_to_path(std::string(eval_mask_folder(spec))), error);
                if (error)
                    return std::string(spec);
                auto canonical = geosun::splat::core::native_fs::weakly_canonical(absolute, error);
                return "masks:" + path_to_utf8((error ? absolute : canonical).lexically_normal());
            }
            return std::string(spec);
        }

        geosun::splat::Result<std::vector<EvalPixelSet>> parse_eval_pixel_sets(const std::string_view list) {
            const auto invalid = [](std::string reason) {
                return geosun::splat::make_error(geosun::splat::ErrorInit{
                    .code = geosun::splat::ErrorCode::InvalidArgument,
                    .domain = geosun::splat::ErrorDomain::Core,
                    .user_message = std::move(reason),
                    .detection = LFS_SOURCE_SITE_CURRENT(),
                });
            };
            std::vector<EvalPixelSet> sets;
            if (list.empty())
                return sets;
            std::string_view rest = list;
            while (true) {
                const auto comma = rest.find(',');
                auto entry = rest.substr(0, comma);
                while (!entry.empty() && std::isspace(static_cast<unsigned char>(entry.front())))
                    entry.remove_prefix(1);
                while (!entry.empty() && std::isspace(static_cast<unsigned char>(entry.back())))
                    entry.remove_suffix(1);
                const auto set = std::ranges::find(kEvalPixelSets, entry, eval_pixel_set_name);
                if (set == kEvalPixelSets.end())
                    return invalid(entry.empty() ? std::string("empty entry") : std::format("unknown set '{}'", entry));
                if (std::ranges::find(sets, *set) != sets.end())
                    return invalid(std::format("'{}' is listed twice", entry));
                sets.push_back(*set);
                if (comma == std::string_view::npos)
                    return sets;
                rest.remove_prefix(comma + 1);
            }
        }

        nlohmann::json OptimizationParameters::to_json() const {
            nlohmann::json opt_json;
            write_optimization_fields(opt_json, *this);

            opt_json["strategy"] = std::string(kStrategyMRNF);
            opt_json["eval_steps"] = eval_steps;
            opt_json["save_steps"] = save_steps;
            opt_json["enable_save_eval_images"] = enable_save_eval_images;
            opt_json["bg_color"] = {bg_color[0], bg_color[1], bg_color[2]};
            if (seed.has_value())
                opt_json["seed"] = *seed;
            if (eval_align)
                opt_json["eval_align"] = true;
            if (eval_photo_align)
                opt_json["eval_photo_align"] = true;
            if (full_budget_schedule)
                opt_json["full_budget_schedule"] = true;
            if (!eval_mask.empty())
                opt_json["eval_mask"] = normalize_eval_mask(eval_mask);

            return opt_json;
        }

        std::string OptimizationParameters::validate() const {
            const auto invalid_nonnegative = [](const float value, const std::string_view name) -> std::string {
                if (!std::isfinite(value) || value < 0.0f)
                    return std::format("{} must be finite and nonnegative (got {})", name, value);
                return {};
            };
            const auto invalid_probability = [](const float value, const std::string_view name) -> std::string {
                if (!std::isfinite(value) || value < 0.0f || value > 1.0f)
                    return std::format("{} must be finite and within [0, 1] (got {})", name, value);
                return {};
            };
            constexpr size_t MAX_ITERATION_VALUE = static_cast<size_t>(std::numeric_limits<int>::max());

            if (!is_mrnf_strategy(strategy))
                return std::format("strategy must be 'mrnf' (got '{}')", strategy);
            if (const auto sets = parse_eval_pixel_sets(eval_mask_report); !sets)
                return std::format("eval_mask_report must be a comma list of mask, unmasked and inverted ({}: '{}')",
                                   sets.error().user_message(), eval_mask_report);
            if (!eval_mask.empty() && eval_mask != "none") {
                if (!enable_eval)
                    return "eval_mask requires evaluation to be enabled";
                if (!is_eval_mask_folder(eval_mask))
                    return std::format("eval_mask must be empty, 'none', or masks:<absolute_folder> (got '{}')", eval_mask);
                if (eval_mask_folder(eval_mask).empty() ||
                    !utf8_to_path(std::string(eval_mask_folder(eval_mask))).is_absolute())
                    return std::format("eval_mask folder must be an absolute path: {}", eval_mask);
            }
            if (iterations == 0 || iterations > MAX_ITERATION_VALUE)
                return std::format("iterations must be within [1, {}] (got {})", MAX_ITERATION_VALUE, iterations);
            for (const auto* steps : {&eval_steps, &save_steps}) {
                if (std::ranges::find(*steps, std::numeric_limits<size_t>::max()) != steps->end())
                    return "Evaluation and save steps must fit the supported step range";
            }
            if (refine_every == 0 || refine_every > MAX_ITERATION_VALUE)
                return std::format("refine_every must be within [1, {}] (got {})", MAX_ITERATION_VALUE, refine_every);
            if (morton_reorder_interval > MAX_ITERATION_VALUE)
                return std::format("morton_reorder_interval must be within [0, {}] (got {})",
                                   MAX_ITERATION_VALUE, morton_reorder_interval);
            if (start_refine > stop_refine)
                return std::format("start_refine must not exceed stop_refine ({} > {})", start_refine, stop_refine);
            if (start_refine > MAX_ITERATION_VALUE || stop_refine > MAX_ITERATION_VALUE ||
                grow_until_iter > MAX_ITERATION_VALUE)
                return "refinement iteration fields must fit in a signed int";
            if (max_cap < 0)
                return std::format("max_cap must be nonnegative (got {})", max_cap);
            if (sb_lobes < 0 || sb_lobes > 8)
                return std::format("sb_lobes must be within [0, 8] (got {})", sb_lobes);
            if (sb_lobes > 0 && !is_mrnf_strategy(strategy))
                return "sb_lobes requires the mrnf strategy";
            if (!std::isfinite(sb_params_lr) || sb_params_lr < 0.0f)
                return std::format("sb_params_lr must be finite and nonnegative (got {})", sb_params_lr);
            if (!std::isfinite(sb_min_beta) || sb_min_beta < -4.0f || sb_min_beta > 4.0f)
                return std::format("sb_min_beta must be finite and within [-4, 4] (got {})", sb_min_beta);
            if (sb_start_iter < 0)
                return std::format("sb_start_iter must be nonnegative (got {})", sb_start_iter);
            if (exposure_correction_grid_start_iter < -1)
                return std::format("exposure_correction_grid_start_iter must be >= -1 (got {})",
                                   exposure_correction_grid_start_iter);
            if (!std::isfinite(init_scaling) || init_scaling <= 0.0f)
                return std::format("init_scaling must be finite and positive (got {})", init_scaling);
            if (!std::isfinite(init_opacity) || init_opacity <= 0.0f || init_opacity >= 1.0f)
                return std::format("init_opacity must be finite and within (0, 1) (got {})", init_opacity);
            if (!std::isfinite(mask_opacity_penalty_power) || mask_opacity_penalty_power <= 0.0f)
                return std::format("mask_opacity_penalty_power must be finite and positive (got {})", mask_opacity_penalty_power);
            if (!std::isfinite(image_count_scaler) || image_count_scaler <= 0.f)
                return std::format("image_count_scaler must be finite and positive (got {})", image_count_scaler);
            if (!std::isfinite(steps_scaler))
                return std::format("steps_scaler must be finite (got {})", steps_scaler);
            if (!std::isfinite(max_screen_share))
                return std::format("max_screen_share must be finite (got {})", max_screen_share);
            if (ppisp_holdout_appearance != PPISPHoldoutAppearance::Mean && ppisp_holdout_appearance != PPISPHoldoutAppearance::Nearest)
                return "ppisp_holdout_appearance must be mean or nearest";
            if (!std::isfinite(densify_structure_weight) || densify_structure_weight < 0.0f || densify_structure_weight > 4.0f)
                return std::format("densify_structure_weight must be finite and within [0, 4] (got {})", densify_structure_weight);
            if (!std::isfinite(gradient_loss_weight) || gradient_loss_weight < 0.0f || gradient_loss_weight > 8.0f)
                return std::format("gradient_loss_weight must be finite and within [0, 8] (got {})", gradient_loss_weight);
            if (!std::isfinite(color_variance_weight) || color_variance_weight < 0.0f || color_variance_weight > 8.0f)
                return "color_variance_weight must be finite and within [0, 8]";
            if (color_variance_warmup_iters > MAX_ITERATION_VALUE)
                return "color_variance_warmup_iters must fit in a signed int";
            if (color_variance_weight > 0.0f) {
                if (color_variance_warmup_iters >= iterations)
                    return "color_variance_warmup_iters must be less than iterations when color variance is enabled";
            }
            if (!std::isfinite(thin_structure_weight) || thin_structure_weight < 0.0f || thin_structure_weight > 4.0f)
                return std::format("thin_structure_weight must be finite and within [0, 4] (got {})", thin_structure_weight);
            if (!std::isfinite(late_lr_anneal) || late_lr_anneal <= 0.0f || late_lr_anneal > 1.0f)
                return std::format("late_lr_anneal must be finite and within (0, 1] (got {})", late_lr_anneal);
            if (!std::isfinite(scale_reg_decay_power) || scale_reg_decay_power < -1.0f)
                return std::format("scale_reg_decay_power must be finite and at least -1 (got {})", scale_reg_decay_power);

            const std::array nonnegative_fields{
                std::pair{"means_lr", means_lr},
                std::pair{"means_lr_end", means_lr_end},
                std::pair{"ray_depth_lr", ray_depth_lr},
                std::pair{"shs_lr", shs_lr},
                std::pair{"opacity_lr", opacity_lr},
                std::pair{"scaling_lr", scaling_lr},
                std::pair{"scaling_lr_end", scaling_lr_end},
                std::pair{"rotation_lr", rotation_lr},
                std::pair{"opacity_reg", opacity_reg},
                std::pair{"scale_reg", scale_reg},
                std::pair{"erank_reg", erank_reg},
                std::pair{"dc_reg", dc_reg},
                std::pair{"sb_color_reg", sb_color_reg},
                std::pair{"sb_chroma_reg", sb_chroma_reg},
                std::pair{"vis_opacity_entropy_reg", vis_opacity_entropy_reg},
                std::pair{"gut_vis_opacity_entropy_reg", gut_vis_opacity_entropy_reg},
                std::pair{"sky_nullspace_reg", sky_nullspace_reg},
                std::pair{"mask_opacity_penalty_weight", mask_opacity_penalty_weight},
                std::pair{"depth_loss_weight", depth_loss_weight},
                std::pair{"normal_loss_weight", normal_loss_weight},
                std::pair{"depth_distortion_weight", depth_distortion_weight},
                std::pair{"tv_loss_weight", tv_loss_weight},
                std::pair{"means_noise_weight", means_noise_weight},
                std::pair{"screen_share_penalty", screen_share_penalty},
            };
            for (const auto& [name, value] : nonnegative_fields) {
                const bool automatic_mrnf_value = is_mrnf_strategy(strategy) && value == -1.0f &&
                                                  (std::string_view{name} == "shs_lr");
                if (auto error = invalid_nonnegative(value, name);
                    !error.empty() && !automatic_mrnf_value)
                    return error;
            }

            const std::array probability_fields{
                std::pair{"lambda_dssim", lambda_dssim},
                std::pair{"loss_saturation_threshold", loss_saturation_threshold},
                std::pair{"min_opacity", min_opacity},
                std::pair{"cropbox_lr_scale", cropbox_lr_scale},
                std::pair{"cropbox_loss_weight", cropbox_loss_weight},
                std::pair{"cropbox_growth_inside", cropbox_growth_inside},
                std::pair{"mask_threshold", mask_threshold},
                std::pair{"grow_fraction", grow_fraction},
                std::pair{"opacity_decay", opacity_decay},
                std::pair{"scale_decay", scale_decay},
                std::pair{"bounds_percentile", bounds_percentile},
                std::pair{"normal_start_fraction", normal_start_fraction},
                std::pair{"normal_end_fraction", normal_end_fraction},
            };
            for (const auto& [name, value] : probability_fields) {
                const bool automatic_mrnf_value = is_mrnf_strategy(strategy) && value == -1.0f &&
                                                  (std::string_view{name} == "grow_fraction");
                if (auto error = invalid_probability(value, name);
                    !error.empty() && !automatic_mrnf_value)
                    return error;
            }
            for (size_t i = 0; i < bg_color.size(); ++i) {
                if (auto error = invalid_probability(bg_color[i], std::format("bg_color[{}]", i)); !error.empty())
                    return error;
            }

            if (bilateral_grid_X <= 0 || bilateral_grid_Y <= 0 || bilateral_grid_W <= 0)
                return std::format("bilateral grid dimensions must be positive (got {}x{}x{})",
                                   bilateral_grid_X, bilateral_grid_Y, bilateral_grid_W);
            const uint64_t bilateral_xy = static_cast<uint64_t>(bilateral_grid_X) * bilateral_grid_Y;
            if (bilateral_xy > static_cast<uint64_t>(std::numeric_limits<int>::max()) /
                                   static_cast<uint64_t>(bilateral_grid_W))
                return std::format("bilateral grid dimensions are too large ({}x{}x{})",
                                   bilateral_grid_X, bilateral_grid_Y, bilateral_grid_W);
            if (depth_loss_mode != "ssi" && depth_loss_mode != "ssi-disparity" && depth_loss_mode != "ssi-depth")
                return "depth_loss_mode must be 'ssi', 'ssi-disparity', or 'ssi-depth'";
            if (normal_loss_space != NormalLossSpace::Auto &&
                normal_loss_space != NormalLossSpace::CameraOpenCV &&
                normal_loss_space != NormalLossSpace::CameraOpenGL &&
                normal_loss_space != NormalLossSpace::World)
                return "normal_loss_space must be 'auto', 'camera-opencv', 'camera-opengl', or 'world'";
            if (normal_start_fraction > normal_end_fraction)
                return std::format(
                    "normal_start_fraction must not exceed normal_end_fraction ({} > {})",
                    normal_start_fraction, normal_end_fraction);
            return {};
        }

        std::optional<std::string> TrainingParameters::mrnf_iteration_warning() const {
            const auto& opt = optimization;
            if (!is_mrnf_strategy(opt.strategy))
                return std::nullopt;
            const bool refine_active = opt.start_refine < opt.stop_refine;
            const bool refine_exceeds = refine_active && opt.iterations < opt.stop_refine;
            const bool growth_exceeds = opt.grow_until_iter > 0 && opt.iterations < opt.grow_until_iter;
            if (!refine_exceeds && !growth_exceeds)
                return std::nullopt;
            if (cli_iterations_set) {
                return std::format("--iter {} ends before MRNF's schedule cutoff. The configured growth cutoff is {} "
                                   "and refinement cutoff is {}. Use --steps-scaler to scale the whole schedule.",
                                   opt.iterations, opt.grow_until_iter, opt.stop_refine);
            }
            return std::format("iterations ({}) ends before MRNF's schedule cutoff (grow_until_iter={}, "
                               "stop_refine={}). Scale the schedule with steps_scaler or enable linked schedule scaling.",
                               opt.iterations, opt.grow_until_iter, opt.stop_refine);
        }

        std::string TrainingParameters::validate() const {
            if (auto error = optimization.validate(); !error.empty()) {
                return error;
            }
            if (auto error = dataset.validate(); !error.empty()) {
                return error;
            }
            return {};
        }

        std::string DatasetConfig::validate() const {
            // Exports go to output_path / output_name, so the name must stay inside it.
            if (const auto name = geosun::splat::core::utf8_to_path(output_name);
                output_name == "." || name.has_root_path() || name.has_root_name() ||
                std::ranges::any_of(name, [](const auto& part) { return part == ".."; })) {
                return "output-name must stay inside the output path (no absolute paths or '..')";
            }
            if (resize_factor != -1 && resize_factor < 1)
                return std::format("resize_factor must be -1 or positive (got {})", resize_factor);
            if (test_every <= 0)
                return std::format("test_every must be positive (got {})", test_every);
            if (max_width < 0)
                return std::format("max_width must be nonnegative (got {})", max_width);
            if (min_track_length < 0)
                return std::format("min_track_length must be nonnegative (got {})", min_track_length);
            if (!std::isfinite(mask_threshold) || mask_threshold < 0.0f || mask_threshold > 1.0f)
                return std::format("dataset mask_threshold must be finite and within [0, 1] (got {})", mask_threshold);
            if (!std::isfinite(loading_params.raw_cache_memory_ratio) ||
                loading_params.raw_cache_memory_ratio < 0.0f ||
                loading_params.raw_cache_memory_ratio > 0.9f)
                return std::format("raw_cache_memory_ratio must be finite and within [0, 0.9] (got {})",
                                   loading_params.raw_cache_memory_ratio);
            if (!std::isfinite(loading_params.min_cpu_free_memory_ratio) ||
                loading_params.min_cpu_free_memory_ratio < 0.0f ||
                loading_params.min_cpu_free_memory_ratio > 1.0f)
                return std::format("min_cpu_free_memory_ratio must be finite and within [0, 1] (got {})",
                                   loading_params.min_cpu_free_memory_ratio);
            if (!std::isfinite(loading_params.min_cpu_free_GB) || loading_params.min_cpu_free_GB < 0.0f)
                return std::format("min_cpu_free_GB must be finite and nonnegative (got {})",
                                   loading_params.min_cpu_free_GB);
            if (loading_params.print_status_freq_num <= 0)
                return std::format("print_status_freq_num must be positive (got {})",
                                   loading_params.print_status_freq_num);
            return {};
        }

        std::string DatasetConfig::output_stem() const {
            constexpr std::array kNamedFormats{OutputFormat::PLY, OutputFormat::SOG};
            const auto name = geosun::splat::core::utf8_to_path(output_name);
            const bool names_a_file_type =
                std::ranges::any_of(kNamedFormats, [&](const OutputFormat format) {
                    return geosun::splat::core::has_extension(name, output_format_extension(format));
                });
            if (!names_a_file_type)
                return output_name;
            return geosun::splat::core::path_to_utf8(std::filesystem::path(name).replace_extension());
        }

        OptimizationParameters OptimizationParameters::mrnf_defaults() {
            auto p = OptimizationParameters{};
            p.strategy = std::string(kStrategyMRNF);
            p.use_exposure_correction = true;
            p.start_refine = 0;
            p.stop_refine = 28'500;
            p.grow_until_iter = 27'500;
            p.max_cap = 5'000'000;
            p.grow_fraction = -1.0f;
            p.shs_lr = -1.0f;
            p.thin_structure_weight = 0.5f;
            p.gradient_loss_weight = 1.8f;
            p.opacity_decay_rendered_only = true;
            p.densify_structure_weight = 1.0f;
            p.min_opacity = 1.0f / 255.0f;
            p.means_lr_end = 2e-7f;
            p.opacity_lr = 0.025f;
            p.scaling_lr_end = 5e-3f;
            p.late_lr_anneal = 0.3f;
            p.lambda_dssim = 0.22f;
            p.max_screen_share = 0.08f;
            p.screen_share_penalty = 1.0f;
            p.means_lr = 2.17871e-5f;
            p.refine_every = 163;
            p.scaling_lr = 0.00828016f;
            p.rotation_lr = 0.0015f;
            p.scale_reg = 0.01f;
            p.scale_reg_decay_power = 0.4f;
            p.erank_reg = 0.001f;
            p.dc_reg = 0.001f;
            p.sb_params_lr = 0.0025f;
            p.sb_start_iter = 300;
            p.sb_color_reg = 0.15f;
            p.sb_chroma_reg = 0.6f;
            p.sb_min_beta = 0.25f;
            p.vis_opacity_entropy_reg = 0.9f;
            p.gut_vis_opacity_entropy_reg = 0.9f;
            p.loss_saturation_threshold = 0.98f;
            p.sky_nullspace_reg = 0.025f;
            p.use_error_map = true;
            p.use_edge_map = true;
            p.growth_exchange = true;
            // Tuned GeosunPre baseline (fisheye + LAS priors); scene_policy adapts iterations, max_cap and cropbox.
            p.max_cap = 3'000'000;
            p.sb_lobes = 2;
            p.sb_strip_on_export = true;
            p.bg_mode = BackgroundMode::Skybox;
            p.mask_mode = MaskMode::SegmentAndIgnore;
            p.use_depth_loss = true;
            p.use_normal_loss = true;
            p.normal_loss_weight = 0.03f;
            p.depth_distortion_weight = 0.01f;
            p.opacity_reg = 0.005f;
            p.color_variance_weight = 0.05f;
            p.color_variance_warmup_iters = 1'500;
            p.exposure_correction_grid_start_iter = 200;
            p.crop_to_cropbox = true;
            p.cropbox_loss_weight = 0.05f;
            p.cropbox_growth_inside = 0.95f;
            return p;
        }

        namespace {
            // The MRNF defaults with every stored value applied.
            OptimizationParameters optimization_from_json(const nlohmann::json& json) {
                OptimizationParameters params = OptimizationParameters::mrnf_defaults();
                apply_optimization_json_overlay(params, json);
                params.eval_mask = normalize_eval_mask(params.eval_mask);
                if (!json.contains("image_count_scaler"))
                    params.image_count_scaler = params.steps_scaler > 0.f ? params.steps_scaler : 1.f;
                return params;
            }

            [[nodiscard]] std::optional<std::string> parse_cropbox_fields_from_json(
                const nlohmann::json& json,
                std::optional<std::array<float, 6>>& cropbox,
                std::optional<std::array<float, 3>>& cropbox_rotation) {
                std::optional<std::array<float, 6>> parsed_box;
                if (json.contains("cropbox")) {
                    const auto& jbox = json["cropbox"];
                    if (!jbox.is_array() || jbox.size() != 6) {
                        return std::string(
                            "Invalid cropbox field: expected array of 6 numbers [x0, y0, z0, x1, y1, z1]");
                    }
                    std::array<float, 6> box{};
                    for (size_t i = 0; i < 6; ++i) {
                        if (!jbox[i].is_number())
                            return std::string("Invalid cropbox field: expected finite numbers");
                        const double v = jbox[i].get<double>();
                        if (!std::isfinite(v))
                            return std::string("Invalid cropbox field: expected finite numbers");
                        box[i] = static_cast<float>(v);
                    }
                    if (!(box[0] < box[3] && box[1] < box[4] && box[2] < box[5])) {
                        return std::string("Invalid cropbox field: each minimum must be below its maximum");
                    }
                    parsed_box = box;
                }

                std::optional<std::array<float, 3>> parsed_rot;
                if (json.contains("cropbox_rotation")) {
                    if (!parsed_box && !cropbox) {
                        return std::string("cropbox_rotation in config requires cropbox");
                    }
                    const auto& jrot = json["cropbox_rotation"];
                    if (!jrot.is_array() || jrot.size() != 3) {
                        return std::string(
                            "Invalid cropbox_rotation field: expected array of 3 numbers [rx, ry, rz]");
                    }
                    std::array<float, 3> rot{};
                    for (size_t i = 0; i < 3; ++i) {
                        if (!jrot[i].is_number())
                            return std::string("Invalid cropbox_rotation field: expected finite numbers");
                        const double v = jrot[i].get<double>();
                        if (!std::isfinite(v))
                            return std::string("Invalid cropbox_rotation field: expected finite numbers");
                        rot[i] = static_cast<float>(v);
                    }
                    parsed_rot = rot;
                }

                if (parsed_box) {
                    cropbox = parsed_box;
                    if (!parsed_rot)
                        cropbox_rotation = std::nullopt;
                }
                if (parsed_rot)
                    cropbox_rotation = parsed_rot;
                return std::nullopt;
            }
        } // namespace

        OptimizationParameters OptimizationParameters::from_json(const nlohmann::json& json) {
            auto params = optimization_from_json(json);
            // Parameters stored without this key were saved by a build that had no calibration correction, so the run
            // they belong to trained without it and keeps it off when resumed.
            if (!json.contains("calibration_correction"))
                params.calibration_correction = false;
            return params;
        }

        bool ExplicitTrainingOverrides::has_optimization_key(const std::string_view key) const {
            return overlay_has_key(optimization_json, key);
        }

        bool ExplicitTrainingOverrides::has_dataset_key(const std::string_view key) const {
            return overlay_has_key(dataset_json, key);
        }

        void merge_explicit_json_overlay(std::string& dst_json, const std::string_view src_json) {
            if (src_json.empty())
                return;
            auto src = parse_overlay_object(src_json);
            if (src.empty())
                return;
            auto dst = parse_overlay_object(dst_json);
            for (auto it = src.begin(); it != src.end(); ++it)
                dst[it.key()] = it.value();
            dst_json = dst.dump();
        }

        void apply_explicit_training_overrides(
            TrainingParameters& target,
            const ExplicitTrainingOverrides& overrides) {
            if (!overrides.optimization_json.empty())
                apply_optimization_json_overlay(
                    target.optimization,
                    parse_overlay_object(overrides.optimization_json));
            if (!overrides.dataset_json.empty())
                apply_dataset_json_overlay(
                    target.dataset, parse_overlay_object(overrides.dataset_json));
            if (overrides.cropbox) {
                target.cropbox = overrides.cropbox;
                target.cropbox_rotation = overrides.cropbox_rotation;
            }
        }

        std::expected<OptimizationParameters, std::string> read_optim_params_from_json(
            const std::filesystem::path& path,
            ExplicitTrainingOverrides& captured_overrides) {
            auto json_result = read_json_file(path);
            if (!json_result) {
                return std::unexpected(json_result.error());
            }

            const auto& json = *json_result;
            const auto& opt_json = json.contains("optimization") ? json["optimization"] : json;

            try {
                if (!opt_json.is_object())
                    return std::unexpected("Optimization parameters must be a JSON object");
                const nlohmann::json known_opt = filter_known_keys(opt_json, is_known_optimization_key);
                if (const auto error = validate_optimization_json_types(known_opt))
                    return std::unexpected("Error parsing optimization parameters: " + *error);
                nlohmann::json known_dataset = nlohmann::json::object();
                if (json.contains("dataset")) {
                    if (!json["dataset"].is_object())
                        return std::unexpected("Dataset parameters must be a JSON object");
                    known_dataset = filter_dataset_json(json["dataset"]);
                    if (const auto error = validate_dataset_json_types(known_dataset))
                        return std::unexpected(*error);
                }

                // A parameter file is no saved run: a key it leaves out takes the strategy's default.
                auto params = optimization_from_json(known_opt);
                if (auto error = params.validate(); !error.empty())
                    return std::unexpected("Invalid optimization parameters: " + error);
                if (!known_opt.empty())
                    captured_overrides.optimization_json = known_opt.dump();
                if (!known_dataset.empty())
                    captured_overrides.dataset_json = known_dataset.dump();
                if (const auto error = parse_cropbox_fields_from_json(
                        json, captured_overrides.cropbox, captured_overrides.cropbox_rotation)) {
                    return std::unexpected(*error);
                }
                return params;
            } catch (const std::exception& e) {
                return std::unexpected(std::format("Error parsing optimization parameters: {}", e.what()));
            }
        }

        std::expected<OptimizationParameters, std::string> read_optim_params_from_json(const std::filesystem::path& path) {
            ExplicitTrainingOverrides unused;
            return read_optim_params_from_json(path, unused);
        }

        std::expected<TrainingParameters, geosun::splat::Error> read_training_parameters_from_json(
            const std::filesystem::path& path,
            const TrainingParameters& defaults) {
            auto json_result = read_json_file(path);
            if (!json_result) {
                return std::unexpected(config_import_error(std::move(json_result.error()), path));
            }

            const auto& json = *json_result;
            const auto& opt_json = json.contains("optimization") ? json["optimization"] : json;
            if (!opt_json.is_object()) {
                return std::unexpected(config_import_error("Optimization parameters must be a JSON object", path));
            }

            try {
                const nlohmann::json known_opt = filter_known_keys(opt_json, is_known_optimization_key);
                if (const auto error = validate_optimization_json_types(known_opt)) {
                    return std::unexpected(config_import_error(*error, path));
                }

                TrainingParameters params = defaults;
                params.optimization = OptimizationParameters::mrnf_defaults();
                apply_optimization_json_overlay(params.optimization, known_opt);

                if (json.contains("dataset")) {
                    if (!json["dataset"].is_object()) {
                        return std::unexpected(config_import_error("Dataset parameters must be a JSON object", path));
                    }
                    const nlohmann::json known_dataset = filter_dataset_json(json["dataset"]);
                    if (const auto error = validate_dataset_json_types(known_dataset)) {
                        return std::unexpected(config_import_error(*error, path));
                    }
                    apply_dataset_json_overlay(params.dataset, known_dataset);
                }

                if (const auto error = parse_cropbox_fields_from_json(
                        json, params.cropbox, params.cropbox_rotation)) {
                    return std::unexpected(config_import_error(*error, path));
                }

                if (const auto error = params.optimization.validate(); !error.empty()) {
                    return std::unexpected(config_import_error("Invalid optimization parameters: " + error, path));
                }
                if (const auto error = params.dataset.validate(); !error.empty()) {
                    return std::unexpected(config_import_error("Invalid dataset parameters: " + error, path));
                }
                return params;
            } catch (const std::exception& e) {
                return std::unexpected(config_import_error(std::format("Error parsing training parameters: {}", e.what()), path));
            }
        }

        std::expected<void, std::string> save_training_parameters_to_json(
            const TrainingParameters& params,
            const std::filesystem::path& output_path) {
            try {
                auto opt_copy = params.optimization;
                opt_copy.remove_step_scaling();

                nlohmann::json json;
                json["dataset"] = params.dataset.to_json();
                json["optimization"] = opt_copy.to_json();
                if (params.cropbox)
                    json["cropbox"] = *params.cropbox;
                if (params.cropbox_rotation)
                    json["cropbox_rotation"] = *params.cropbox_rotation;

                const auto now = std::chrono::system_clock::now();
                const auto time_t_val = std::chrono::system_clock::to_time_t(now);
                std::tm tm{};
#ifdef _WIN32
                localtime_s(&tm, &time_t_val);
#else
                localtime_r(&time_t_val, &tm);
#endif
                std::stringstream ss;
                ss << std::put_time(&tm, "%Y-%m-%d %H:%M:%S");
                json["timestamp"] = ss.str();

                const std::filesystem::path filepath = (output_path.extension() == ".json")
                                                           ? output_path
                                                           : output_path / "training_config.json";
                std::ofstream file;
                if (!open_file_for_write(filepath, file)) {
                    return std::unexpected(std::format("Cannot write: {}", path_to_utf8(filepath)));
                }

                file << json.dump(4);
                LOG_INFO("Saved config: {}", path_to_utf8(filepath));
                return {};
            } catch (const std::exception& e) {
                return std::unexpected(std::format("Error saving training parameters: {}", e.what()));
            }
        }

        LoadingParams LoadingParams::from_json(const nlohmann::json& j) {
            LoadingParams params;
            for (auto it = j.begin(); it != j.end(); ++it) {
                if (!is_known_loading_params_key(it.key())) {
                    LOG_WARN("Ignoring unknown parameter '{}'", it.key());
                }
            }
            if (j.contains("use_cpu_memory")) {
                params.use_cpu_memory = j["use_cpu_memory"];
            }
            if (j.contains("min_cpu_free_memory_ratio")) {
                params.min_cpu_free_memory_ratio = j["min_cpu_free_memory_ratio"];
            }
            if (j.contains("min_cpu_free_GB")) {
                params.min_cpu_free_GB = j["min_cpu_free_GB"];
            }
            if (j.contains("print_cache_status")) {
                params.print_cache_status = j["print_cache_status"];
            }
            if (j.contains("print_status_freq_num")) {
                params.print_status_freq_num = j["print_status_freq_num"];
            }
            if (j.contains("raw_cache_memory_ratio")) {
                params.raw_cache_memory_ratio = j["raw_cache_memory_ratio"].get<float>();
            }

            return params;
        }

        nlohmann::json LoadingParams::to_json() const {
            nlohmann::json loading_json;
            loading_json["use_cpu_memory"] = use_cpu_memory;
            loading_json["min_cpu_free_memory_ratio"] = min_cpu_free_memory_ratio;
            loading_json["min_cpu_free_GB"] = min_cpu_free_GB;
            loading_json["print_cache_status"] = print_cache_status;
            loading_json["print_status_freq_num"] = print_status_freq_num;
            loading_json["raw_cache_memory_ratio"] = raw_cache_memory_ratio;

            return loading_json;
        }

        nlohmann::json DatasetConfig::to_json() const {
            nlohmann::json json;

            json["data_path"] = path_to_utf8(data_path);
            json["output_folder"] = path_to_utf8(output_path);
            json["images"] = images;
            json["resize_factor"] = resize_factor;
            json["test_every"] = test_every;
            json["max_width"] = max_width;
            json["min_track_length"] = min_track_length;
            json["loading_params"] = loading_params.to_json();
            json["invert_masks"] = invert_masks;
            json["mask_threshold"] = mask_threshold;
            if (!val_list_path.empty())
                json["val_list_path"] = path_to_utf8(val_list_path);
            if (!output_name.empty())
                json["output_name"] = output_name;

            return json;
        }

        DatasetConfig DatasetConfig::from_json(const nlohmann::json& j) {
            DatasetConfig dataset;
            for (auto it = j.begin(); it != j.end(); ++it) {
                if (!is_known_dataset_key(it.key())) {
                    LOG_WARN("Ignoring unknown parameter '{}'", it.key());
                }
            }

            // Use utf8_to_path for proper Unicode handling since JSON is UTF-8 encoded
            dataset.data_path = utf8_to_path(j.at("data_path").get<std::string>());
            dataset.images = j.at("images").get<std::string>();
            dataset.resize_factor = j.at("resize_factor").get<int>();
            dataset.max_width = j.at("max_width").get<int>();
            if (j.contains("min_track_length")) {
                dataset.min_track_length = j["min_track_length"].get<int>();
            }
            dataset.test_every = j.at("test_every").get<int>();
            dataset.output_path = utf8_to_path(j.at("output_folder").get<std::string>());

            if (j.contains("output_name")) {
                dataset.output_name = j["output_name"].get<std::string>();
            }
            if (j.contains("loading_params")) {
                dataset.loading_params = LoadingParams::from_json(j["loading_params"]);
            }
            if (j.contains("invert_masks")) {
                dataset.invert_masks = j["invert_masks"].get<bool>();
            }
            if (j.contains("mask_threshold")) {
                dataset.mask_threshold = j["mask_threshold"].get<float>();
            }
            if (j.contains("val_list_path")) {
                dataset.val_list_path = utf8_to_path(j["val_list_path"].get<std::string>());
            }

            return dataset;
        }

        namespace {
            std::string normalize_val_entry(std::string_view raw) {
                while (!raw.empty() && (raw.front() == ' ' || raw.front() == '\t' || raw.front() == '\r' || raw.front() == '\n'))
                    raw.remove_prefix(1);
                while (!raw.empty() && (raw.back() == ' ' || raw.back() == '\t' || raw.back() == '\r' || raw.back() == '\n'))
                    raw.remove_suffix(1);
                std::string out(raw);
                std::replace(out.begin(), out.end(), '\\', '/');
                while (out.size() >= 2 && out[0] == '.' && out[1] == '/')
                    out.erase(0, 2);
                return out;
            }

            std::string strip_extension(std::string_view path_str) {
                const auto slash = path_str.find_last_of('/');
                const auto dot = path_str.find_last_of('.');
                if (dot != std::string_view::npos && (slash == std::string_view::npos || dot > slash))
                    return std::string(path_str.substr(0, dot));
                return std::string(path_str);
            }
        } // namespace

        std::expected<std::unordered_set<std::string>, std::string> load_val_image_name_set(
            const std::filesystem::path& path) {
            std::ifstream in;
            if (!open_file_for_read(path, in)) {
                return std::unexpected(std::format("Failed to open --val-list file '{}'", path_to_utf8(path)));
            }
            std::unordered_set<std::string> names;
            std::string line;
            while (std::getline(in, line)) {
                const std::string trimmed = normalize_val_entry(line);
                if (trimmed.empty() || trimmed[0] == '#')
                    continue;
                names.insert(trimmed);
            }
            if (names.empty()) {
                return std::unexpected(std::format("--val-list file '{}' contains no image entries", path_to_utf8(path)));
            }
            return names;
        }

        bool is_image_in_val_list(const std::unordered_set<std::string>& val_set, const std::string_view image_name) {
            const std::string norm = normalize_val_entry(image_name);
            if (norm.empty())
                return false;
            if (val_set.contains(norm))
                return true;
            const std::string stem = strip_extension(norm);
            if (val_set.contains(stem))
                return true;
            const auto slash = norm.find_last_of('/');
            if (slash != std::string::npos) {
                const std::string_view base(norm.data() + slash + 1, norm.size() - slash - 1);
                if (val_set.contains(std::string(base)))
                    return true;
                const std::string base_stem = strip_extension(base);
                if (val_set.contains(base_stem))
                    return true;
            }
            return false;
        }

    } // namespace param
} // namespace geosun::splat::core
