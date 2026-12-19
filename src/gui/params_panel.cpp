/* Copyright (c) 2026 Geosun. All rights reserved. */

#include "gui/params_panel.hpp"

#include "app/runtime_context.hpp"
#include "app/training_session.hpp"
#include "core/path_utils.hpp"
#include "gui/gui_helpers.hpp"
#include "gui/nav_camera.hpp"
#include "gui/telemetry_math.hpp"
#include "gui/theme.hpp"
#include "gui/viewport_bridge.hpp"

#include <imgui.h>

#include <algorithm>
#include <cctype>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <sstream>
#include <string>
#include <string_view>

namespace geosun::splat::gui {

    namespace {
        using OptParams = geosun::splat::core::param::OptimizationParameters;
        using DsConfig = geosun::splat::core::param::DatasetConfig;
        using TrainParams = geosun::splat::core::param::TrainingParameters;
        using BgMode = geosun::splat::core::param::BackgroundMode;
        using MaskMode = geosun::splat::core::param::MaskMode;
        using EvalSpace = geosun::splat::core::param::EvalSpace;
        using EvalBitDepth = geosun::splat::core::param::EvalBitDepth;
        using NormalLossSpace = geosun::splat::core::param::NormalLossSpace;
        using DensifyErrorMap = geosun::splat::core::param::DensifyErrorMap;
        using PPISPHoldoutAppearance = geosun::splat::core::param::PPISPHoldoutAppearance;
        using SharpenKernel = geosun::splat::core::SharpenKernel;

        bool icontains(std::string_view hay, std::string_view needle) {
            if (needle.empty())
                return true;
            const auto it = std::search(
                hay.begin(), hay.end(), needle.begin(), needle.end(),
                [](char a, char b) {
                    return std::tolower(static_cast<unsigned char>(a)) ==
                           std::tolower(static_cast<unsigned char>(b));
                });
            return it != hay.end();
        }

        bool matchFilter(
            std::string_view label,
            std::string_view key,
            std::string_view query,
            bool only_modified,
            bool modified) {
            if (only_modified && !modified)
                return false;
            return icontains(label, query) || icontains(key, query);
        }

        bool floatDiff(float a, float b) noexcept {
            return std::abs(a - b) > 1e-6f * std::max(1.0f, std::max(std::abs(a), std::abs(b)));
        }

        bool vec3Diff(const std::array<float, 3>& a, const std::array<float, 3>& b) noexcept {
            return floatDiff(a[0], b[0]) || floatDiff(a[1], b[1]) || floatDiff(a[2], b[2]);
        }

        std::string formatStepList(const std::vector<size_t>& steps) {
            std::string out;
            for (size_t i = 0; i < steps.size(); ++i) {
                if (i > 0)
                    out += ", ";
                out += std::to_string(steps[i]);
            }
            return out;
        }

        std::vector<size_t> parseStepList(const char* text) {
            std::vector<size_t> out;
            if (!text)
                return out;
            std::stringstream ss(text);
            std::string tok;
            while (std::getline(ss, tok, ',')) {
                try {
                    const size_t v = std::stoull(tok);
                    if (v > 0)
                        out.push_back(v);
                } catch (...) {
                }
            }
            return out;
        }

        size_t hashSteps(const std::vector<size_t>& steps) noexcept {
            size_t h = steps.size();
            for (size_t v : steps)
                h = h * 1315423911u ^ v;
            return h;
        }

        int appearanceModeIndex(const OptParams& opt) noexcept {
            if (opt.use_exposure_correction)
                return 1;
            if (opt.use_ppisp && opt.use_bilateral_grid)
                return 4;
            if (opt.use_ppisp)
                return 2;
            if (opt.use_bilateral_grid)
                return 3;
            return 0;
        }

        bool beginPropertyTable(const char* table_id) {
            if (!ImGui::BeginTable(table_id, 2, ImGuiTableFlags_SizingStretchProp | ImGuiTableFlags_NoSavedSettings))
                return false;
            ImGui::TableSetupColumn("Label", ImGuiTableColumnFlags_WidthStretch, 0.48f);
            ImGui::TableSetupColumn("Control", ImGuiTableColumnFlags_WidthStretch, 0.52f);
            return true;
        }

        void drawSubHeader(const char* title, bool add_top_spacing = true) {
            if (add_top_spacing) {
                ImGui::Spacing();
                ImGui::Separator();
                ImGui::Spacing();
            }
            ImGui::PushFont(nullptr, theme::kFontSizeSmall);
            ImGui::TextColored(theme::colors::kTextMuted, "%s", title);
            ImGui::PopFont();
        }

        void drawPropertyLabel(
            const char* label,
            const char* help,
            bool modified,
            float dpi_scale,
            bool indented = false) {
            ImGui::TableNextRow();
            ImGui::TableNextColumn();
            ImGui::AlignTextToFramePadding();
            const ImVec2 base_pos = ImGui::GetCursorScreenPos();
            if (indented) {
                ImGui::GetWindowDrawList()->AddLine(
                    ImVec2(base_pos.x + 3.0f * dpi_scale, base_pos.y + 2.0f * dpi_scale),
                    ImVec2(base_pos.x + 3.0f * dpi_scale, base_pos.y + ImGui::GetFrameHeight() - 2.0f * dpi_scale),
                    theme::colors::u32(theme::colors::kBorderStrong), 1.0f);
                ImGui::SetCursorPosX(ImGui::GetCursorPosX() + 10.0f * dpi_scale);
            }
            if (modified) {
                const ImVec2 pos = ImGui::GetCursorScreenPos();
                const float r = 2.4f * dpi_scale;
                const float cy = pos.y + ImGui::GetFrameHeight() * 0.5f;
                ImGui::GetWindowDrawList()->AddCircleFilled(
                    ImVec2(pos.x + r, cy), r, theme::colors::u32(theme::colors::kAccent), 10);
                ImGui::SetCursorPosX(ImGui::GetCursorPosX() + 8.5f * dpi_scale);
                ImGui::TextColored(theme::colors::kTextPrimary, "%s", label);
            } else {
                ImGui::TextColored(indented ? theme::colors::kTextSecondary : theme::colors::kTextPrimary, "%s", label);
            }
            if (help && help[0] && ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort | ImGuiHoveredFlags_AllowWhenDisabled)) {
                ImGui::SetTooltip("%s", help);
            }
        }

        template <typename DrawFn, typename ResetFn>
        void drawPropertyControl(
            const char* id,
            bool modified,
            bool locked,
            bool stretch_item,
            DrawFn&& draw_fn,
            ResetFn&& reset_fn) {
            ImGui::TableNextColumn();
            ImGui::PushID(id);
            const float reset_slot =
                (modified && !locked) ? (ImGui::GetFrameHeight() + ImGui::GetStyle().ItemSpacing.x) : 0.0f;
            if (stretch_item)
                ImGui::SetNextItemWidth(std::max(44.0f, ImGui::GetContentRegionAvail().x - reset_slot));
            draw_fn();
            if (modified && !locked) {
                ImGui::SameLine();
                if (theme::ghostIconButton("##rst", theme::IconType::Reset, "恢复默认值"))
                    reset_fn();
            }
            ImGui::PopID();
        }

        template <typename DrawManualFn>
        void drawAutoFloat(
            float& val,
            float auto_estimate,
            float fallback_val,
            const char* auto_fmt,
            DrawManualFn&& draw_manual) {
            bool is_auto = (val < 0.0f);
            if (ImGui::Checkbox("自动##af", &is_auto))
                val = is_auto ? -1.0f : (auto_estimate > 0.0f ? auto_estimate : fallback_val);
            ImGui::SameLine();
            if (is_auto) {
                char buf[64]{};
                std::snprintf(buf, sizeof(buf), auto_fmt, auto_estimate);
                ImGui::BeginDisabled();
                ImGui::SetNextItemWidth(-FLT_MIN);
                ImGui::InputText("##af_disp", buf, sizeof(buf), ImGuiInputTextFlags_ReadOnly);
                ImGui::EndDisabled();
            } else {
                ImGui::SetNextItemWidth(-FLT_MIN);
                draw_manual();
            }
        }

        void drawAutoInt(
            int& val,
            const char* auto_label,
            int manual_default,
            float speed,
            int min_v,
            int max_v) {
            bool is_auto = (val < 0);
            if (ImGui::Checkbox("自动##ai", &is_auto))
                val = is_auto ? -1 : manual_default;
            ImGui::SameLine();
            if (is_auto) {
                char buf[64]{};
                std::snprintf(buf, sizeof(buf), "%s", auto_label);
                ImGui::BeginDisabled();
                ImGui::SetNextItemWidth(-FLT_MIN);
                ImGui::InputText("##ai_disp", buf, sizeof(buf), ImGuiInputTextFlags_ReadOnly);
                ImGui::EndDisabled();
            } else {
                ImGui::SetNextItemWidth(-FLT_MIN);
                if (ImGui::DragInt("##ai_val", &val, speed, min_v, max_v))
                    val = std::clamp(val, min_v, max_v);
            }
        }

        void drawNoticeBanner(const char* text, const ImVec4& accent_col, ImU32 fill_col, float dpi_scale) {
            ImGui::Spacing();
            const ImVec2 warn_min = ImGui::GetCursorScreenPos();
            const float warn_w = ImGui::GetContentRegionAvail().x;
            const float pad_x = 10.0f * dpi_scale;
            const float pad_y = 5.0f * dpi_scale;
            const float wrap_w = std::max(40.0f, warn_w - pad_x * 2.0f);
            const ImVec2 text_sz = ImGui::CalcTextSize(text, nullptr, false, wrap_w);
            const float box_h = text_sz.y + pad_y * 2.0f;
            ImGui::GetWindowDrawList()->AddRectFilled(
                warn_min, ImVec2(warn_min.x + warn_w, warn_min.y + box_h),
                fill_col, ImGui::GetStyle().FrameRounding);
            ImGui::Dummy(ImVec2(warn_w, box_h));
            ImGui::GetWindowDrawList()->AddText(
                ImGui::GetFont(), ImGui::GetFontSize(),
                ImVec2(warn_min.x + pad_x, warn_min.y + pad_y),
                theme::colors::u32(accent_col), text, nullptr, wrap_w);
        }

        void drawStringInput(const char* id, std::string& target, size_t cap = 256) {
            std::string buf = target;
            buf.resize(std::max(buf.size() + 32, cap), '\0');
            if (ImGui::InputText(id, buf.data(), buf.size()))
                target = buf.c_str();
        }
    } // namespace

    void ParamsPanel::rescaleSchedule(OptParams& opt, size_t new_iters) {
        if (new_iters < 100 || opt.iterations == 0 || new_iters == opt.iterations)
            return;
        try {
            auto candidate = opt.scaled_to_iterations(new_iters);
            candidate.image_count_scaler = 1.0f;
            if (candidate.validate().empty()) {
                opt = std::move(candidate);
                return;
            }
        } catch (const std::exception&) {
        }
        opt.iterations = new_iters;
    }

    void ParamsPanel::restoreLinkedSchedule(OptParams& opt, const OptParams& defaults) {
        opt.iterations = defaults.iterations;
        opt.start_refine = defaults.start_refine;
        opt.grow_until_iter = defaults.grow_until_iter;
        opt.stop_refine = defaults.stop_refine;
        opt.refine_every = defaults.refine_every;
        opt.morton_reorder_interval = defaults.morton_reorder_interval;
        opt.sb_start_iter = defaults.sb_start_iter;
        opt.exposure_correction_grid_start_iter = defaults.exposure_correction_grid_start_iter;
        opt.color_variance_warmup_iters = defaults.color_variance_warmup_iters;
        opt.ppisp_warmup_steps = defaults.ppisp_warmup_steps;
        opt.eval_steps = defaults.eval_steps;
        opt.save_steps = defaults.save_steps;
        opt.steps_scaler = defaults.steps_scaler;
        opt.image_count_scaler = defaults.image_count_scaler;
    }

    int ParamsPanel::countModifiedOnPage(
        LabParamPage page,
        const TrainParams& params,
        const TrainParams& defaults) const {
        const auto& opt = params.optimization;
        const auto& def_opt = defaults.optimization;
        const auto& ds = params.dataset;
        const auto& def_ds = defaults.dataset;
        const auto& sh = ds.loading_params.sharpen;
        const auto& def_sh = def_ds.loading_params.sharpen;

        switch (page) {
        case LabParamPage::RunData:
            return (opt.iterations != def_opt.iterations) +
                   (opt.max_cap != def_opt.max_cap) +
                   floatDiff(opt.steps_scaler, def_opt.steps_scaler) +
                   (opt.full_budget_schedule != def_opt.full_budget_schedule) +
                   (opt.seed != def_opt.seed) +
                   (ds.images != def_ds.images) +
                   (ds.resize_factor != def_ds.resize_factor) +
                   (ds.max_width != def_ds.max_width) +
                   (ds.centralize_dataset != def_ds.centralize_dataset) +
                   (ds.min_track_length != def_ds.min_track_length) +
                   (opt.random != def_opt.random) +
                   (opt.init_num_pts != def_opt.init_num_pts) +
                   floatDiff(opt.init_extent, def_opt.init_extent) +
                   (opt.init_mesh_resolution != def_opt.init_mesh_resolution) +
                   (ds.loading_params.use_16bit_color != def_ds.loading_params.use_16bit_color) +
                   floatDiff(sh.amount, def_sh.amount) +
                   (sh.kernel != def_sh.kernel) +
                   floatDiff(sh.radius, def_sh.radius) +
                   floatDiff(sh.threshold, def_sh.threshold) +
                   (ds.loading_params.use_cpu_memory != def_ds.loading_params.use_cpu_memory) +
                   floatDiff(ds.loading_params.raw_cache_memory_ratio, def_ds.loading_params.raw_cache_memory_ratio) +
                   (opt.enable_eval != def_opt.enable_eval) +
                   (ds.test_every != def_ds.test_every) +
                   (opt.eval_all != def_opt.eval_all) +
                   (opt.eval_steps != def_opt.eval_steps) +
                   (opt.enable_save_eval_images != def_opt.enable_save_eval_images) +
                   (opt.eval_space != def_opt.eval_space) +
                   (opt.eval_bit_depth != def_opt.eval_bit_depth) +
                   (opt.eval_flip != def_opt.eval_flip) +
                   (opt.eval_align != def_opt.eval_align) +
                   (opt.eval_photo_align != def_opt.eval_photo_align) +
                   (opt.eval_mask != def_opt.eval_mask) +
                   (opt.eval_mask_report != def_opt.eval_mask_report) +
                   floatDiff(opt.eval_mask_opacity, def_opt.eval_mask_opacity) +
                   (opt.save_steps != def_opt.save_steps) +
                   (opt.keep_all_checkpoints != def_opt.keep_all_checkpoints);

        case LabParamPage::Supervision:
            return (opt.mask_mode != def_opt.mask_mode) +
                   (ds.invert_masks != def_ds.invert_masks) +
                   floatDiff(ds.mask_threshold, def_ds.mask_threshold) +
                   floatDiff(opt.mask_opacity_penalty_weight, def_opt.mask_opacity_penalty_weight) +
                   floatDiff(opt.mask_opacity_penalty_power, def_opt.mask_opacity_penalty_power) +
                   (opt.use_alpha_as_mask != def_opt.use_alpha_as_mask) +
                   (opt.use_depth_loss != def_opt.use_depth_loss) +
                   floatDiff(opt.depth_loss_weight, def_opt.depth_loss_weight) +
                   (opt.depth_loss_mode != def_opt.depth_loss_mode) +
                   (opt.use_normal_loss != def_opt.use_normal_loss) +
                   floatDiff(opt.normal_loss_weight, def_opt.normal_loss_weight) +
                   (opt.normal_loss_space != def_opt.normal_loss_space) +
                   floatDiff(opt.normal_start_fraction, def_opt.normal_start_fraction) +
                   floatDiff(opt.normal_end_fraction, def_opt.normal_end_fraction) +
                   floatDiff(opt.depth_distortion_weight, def_opt.depth_distortion_weight) +
                   floatDiff(opt.normal_consistency_weight, def_opt.normal_consistency_weight) +
                   floatDiff(opt.normal_flatten_weight, def_opt.normal_flatten_weight) +
                   (opt.value_only_geometry_grad != def_opt.value_only_geometry_grad) +
                   floatDiff(opt.vis_opacity_entropy_reg, def_opt.vis_opacity_entropy_reg) +
                   floatDiff(opt.gut_vis_opacity_entropy_reg, def_opt.gut_vis_opacity_entropy_reg);

        case LabParamPage::Appearance:
            return (opt.bg_mode != def_opt.bg_mode) +
                   vec3Diff(opt.bg_color, def_opt.bg_color) +
                   (opt.bg_match_luminance != def_opt.bg_match_luminance) +
                   (opt.bg_image_path != def_opt.bg_image_path) +
                   (opt.calibration_correction != def_opt.calibration_correction) +
                   (appearanceModeIndex(opt) != appearanceModeIndex(def_opt)) +
                   (opt.exposure_correction_grid_start_iter != def_opt.exposure_correction_grid_start_iter) +
                   floatDiff(opt.ppisp_adagrad_lr, def_opt.ppisp_adagrad_lr) +
                   floatDiff(opt.ppisp_lr, def_opt.ppisp_lr) +
                   floatDiff(opt.ppisp_reg_weight, def_opt.ppisp_reg_weight) +
                   (opt.ppisp_warmup_steps != def_opt.ppisp_warmup_steps) +
                   (opt.ppisp_exposure_from_exif != def_opt.ppisp_exposure_from_exif) +
                   (opt.ppisp_holdout_appearance != def_opt.ppisp_holdout_appearance) +
                   floatDiff(opt.bilateral_grid_adagrad_lr, def_opt.bilateral_grid_adagrad_lr) +
                   floatDiff(opt.bilateral_grid_lr, def_opt.bilateral_grid_lr) +
                   floatDiff(opt.tv_loss_weight, def_opt.tv_loss_weight) +
                   (opt.bilateral_grid_X != def_opt.bilateral_grid_X ||
                    opt.bilateral_grid_Y != def_opt.bilateral_grid_Y ||
                    opt.bilateral_grid_W != def_opt.bilateral_grid_W) +
                   (opt.sb_lobes != def_opt.sb_lobes) +
                   floatDiff(opt.sb_params_lr, def_opt.sb_params_lr) +
                   floatDiff(opt.sb_color_reg, def_opt.sb_color_reg) +
                   floatDiff(opt.sb_chroma_reg, def_opt.sb_chroma_reg) +
                   floatDiff(opt.sb_min_beta, def_opt.sb_min_beta) +
                   (opt.sb_start_iter != def_opt.sb_start_iter) +
                   (opt.sb_strip_on_export != def_opt.sb_strip_on_export) +
                   (opt.export_background != def_opt.export_background) +
                   floatDiff(opt.sky_nullspace_reg, def_opt.sky_nullspace_reg);

        case LabParamPage::DensityRoi:
            return (opt.start_refine != def_opt.start_refine) +
                   (opt.grow_until_iter != def_opt.grow_until_iter) +
                   (opt.stop_refine != def_opt.stop_refine) +
                   (opt.refine_every != def_opt.refine_every) +
                   floatDiff(opt.grow_fraction, def_opt.grow_fraction) +
                   floatDiff(opt.min_opacity, def_opt.min_opacity) +
                   floatDiff(opt.init_opacity, def_opt.init_opacity) +
                   floatDiff(opt.init_scaling, def_opt.init_scaling) +
                   (opt.morton_reorder_interval != def_opt.morton_reorder_interval) +
                   floatDiff(opt.opacity_decay, def_opt.opacity_decay) +
                   (opt.opacity_decay_rendered_only != def_opt.opacity_decay_rendered_only) +
                   floatDiff(opt.scale_decay, def_opt.scale_decay) +
                   floatDiff(opt.means_noise_weight, def_opt.means_noise_weight) +
                   floatDiff(opt.bounds_percentile, def_opt.bounds_percentile) +
                   (opt.use_error_map != def_opt.use_error_map) +
                   (opt.densify_error_map != def_opt.densify_error_map) +
                   (opt.use_edge_map != def_opt.use_edge_map) +
                   (opt.growth_exchange != def_opt.growth_exchange) +
                   floatDiff(opt.densify_structure_weight, def_opt.densify_structure_weight) +
                   (opt.crop_to_cropbox != def_opt.crop_to_cropbox) +
                   floatDiff(opt.cropbox_lr_scale, def_opt.cropbox_lr_scale) +
                   floatDiff(opt.cropbox_loss_weight, def_opt.cropbox_loss_weight) +
                   floatDiff(opt.cropbox_growth_inside, def_opt.cropbox_growth_inside);

        case LabParamPage::LossOptim:
            return floatDiff(opt.lambda_dssim, def_opt.lambda_dssim) +
                   floatDiff(opt.loss_saturation_threshold, def_opt.loss_saturation_threshold) +
                   floatDiff(opt.gradient_loss_weight, def_opt.gradient_loss_weight) +
                   floatDiff(opt.thin_structure_weight, def_opt.thin_structure_weight) +
                   floatDiff(opt.color_variance_weight, def_opt.color_variance_weight) +
                   (opt.color_variance_warmup_iters != def_opt.color_variance_warmup_iters) +
                   floatDiff(opt.opacity_reg, def_opt.opacity_reg) +
                   floatDiff(opt.scale_reg, def_opt.scale_reg) +
                   floatDiff(opt.scale_reg_decay_power, def_opt.scale_reg_decay_power) +
                   floatDiff(opt.erank_reg, def_opt.erank_reg) +
                   floatDiff(opt.dc_reg, def_opt.dc_reg) +
                   floatDiff(opt.max_screen_share, def_opt.max_screen_share) +
                   floatDiff(opt.screen_share_penalty, def_opt.screen_share_penalty) +
                   (opt.mip_filter != def_opt.mip_filter) +
                   floatDiff(opt.means_lr, def_opt.means_lr) +
                   floatDiff(opt.means_lr_end, def_opt.means_lr_end) +
                   floatDiff(opt.ray_depth_lr, def_opt.ray_depth_lr) +
                   floatDiff(opt.shs_lr, def_opt.shs_lr) +
                   floatDiff(opt.opacity_lr, def_opt.opacity_lr) +
                   floatDiff(opt.scaling_lr, def_opt.scaling_lr) +
                   floatDiff(opt.scaling_lr_end, def_opt.scaling_lr_end) +
                   floatDiff(opt.rotation_lr, def_opt.rotation_lr) +
                   floatDiff(opt.late_lr_anneal, def_opt.late_lr_anneal);

        default:
            return 0;
        }
    }

    int ParamsPanel::countTotalModified(
        const TrainParams& params,
        const TrainParams& defaults) const {
        return countModifiedOnPage(LabParamPage::RunData, params, defaults) +
               countModifiedOnPage(LabParamPage::Supervision, params, defaults) +
               countModifiedOnPage(LabParamPage::Appearance, params, defaults) +
               countModifiedOnPage(LabParamPage::DensityRoi, params, defaults) +
               countModifiedOnPage(LabParamPage::LossOptim, params, defaults);
    }

    bool ParamsPanel::drawLabInspectorPage(
        LabParamPage page,
        TrainParams& params,
        const TrainParams& defaults,
        app::RunOptions& run_options,
        bool has_holdout_resume_ckpt,
        RenderSettings& render_settings,
        NavCamera& nav,
        ViewportBridge& viewport_bridge,
        app::TrainingSession& session,
        const std::vector<CameraEntry>& cams,
        bool lock_training_params,
        bool needs_dataset_reload,
        bool has_splats,
        bool has_initial_point_cloud,
        bool has_skybox,
        bool has_ppisp,
        bool has_cropbox,
        bool& show_gizmo,
        bool& show_hud,
        bool& pause_viewport_during_training,
        float dpi_scale,
        const ParamsPanelCallbacks& callbacks,
        bool& nav_dirty_out) {
        auto& opt = params.optimization;
        auto& ds = params.dataset;
        const auto& def_opt = defaults.optimization;
        const auto& def_ds = defaults.dataset;

        const size_t eh = hashSteps(opt.eval_steps);
        const size_t sh_hash = hashSteps(opt.save_steps);
        if (!steps_synced_ || eh != last_eval_hash_) {
            const auto s = formatStepList(opt.eval_steps);
            std::snprintf(eval_steps_buf_, sizeof(eval_steps_buf_), "%s", s.c_str());
            last_eval_hash_ = eh;
        }
        if (!steps_synced_ || sh_hash != last_save_hash_) {
            const auto s = formatStepList(opt.save_steps);
            std::snprintf(save_steps_buf_, sizeof(save_steps_buf_), "%s", s.c_str());
            last_save_hash_ = sh_hash;
        }
        steps_synced_ = true;
        if (lock_training_params) {
            editing_iterations_ = false;
            editing_steps_scaler_ = false;
        }

        // Top search bar + "仅改 (N)" cross-page diff filter
        const ImGuiStyle& st = ImGui::GetStyle();
        const float avail_w = ImGui::GetContentRegionAvail().x;
        const int total_mods = countTotalModified(params, defaults);
        const std::string diff_lbl = total_mods > 0 ? std::format("仅改 ({})", total_mods) : "仅改";
        const float only_mod_w = std::max(52.0f * dpi_scale, ImGui::CalcTextSize(diff_lbl.c_str()).x + st.FramePadding.x * 1.8f);
        const float search_w = std::max(72.0f * dpi_scale, avail_w - only_mod_w - st.ItemSpacing.x);

        const bool focus_now = focus_search_requested_;
        focus_search_requested_ = false;
        theme::searchInput("##LabParamSearch", "全局搜索参数 (Ctrl+F)...",
                           search_buf_, sizeof(search_buf_), search_w, dpi_scale, focus_now);
        ImGui::SameLine();
        const bool was_only_mod = only_modified_;
        if (was_only_mod) {
            ImGui::PushStyleColor(ImGuiCol_Button, theme::colors::kAccentMuted);
            ImGui::PushStyleColor(ImGuiCol_ButtonHovered, theme::colors::kAccentMuted);
            ImGui::PushStyleColor(ImGuiCol_Border, theme::colors::kAccentBorder);
            ImGui::PushStyleColor(ImGuiCol_Text, theme::colors::kAccentHover);
            ImGui::PushStyleVar(ImGuiStyleVar_FrameBorderSize, 1.0f);
        }
        if (ImGui::Button((diff_lbl + "##LabOnlyMod").c_str(), ImVec2(only_mod_w, 0.0f)))
            only_modified_ = !only_modified_;
        if (ImGui::IsItemHovered())
            ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
        if (was_only_mod) {
            ImGui::PopStyleVar();
            ImGui::PopStyleColor(4);
        }
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort))
            ImGui::SetTooltip("跨全部 5 个参数页仅显示与默认策略不同的参数");

        const std::string_view query(search_buf_);
        const bool searching = !query.empty() || only_modified_;

        ImGui::Spacing();
        const char* page_title = "运行与数据";
        if (searching) {
            page_title = (only_modified_ && query.empty()) ? "全部已修改参数" : "全局搜索结果";
        } else {
            switch (page) {
            case LabParamPage::RunData:
                page_title = "运行与数据";
                break;
            case LabParamPage::Supervision:
                page_title = "几何监督与掩码";
                break;
            case LabParamPage::Appearance:
                page_title = "外观、天空球与 SB";
                break;
            case LabParamPage::DensityRoi:
                page_title = "密度生长与 ROI 裁切";
                break;
            case LabParamPage::LossOptim:
                page_title = "损失与优化学习率";
                break;
            case LabParamPage::Viewport:
                page_title = "视口与镜头设置";
                break;
            default:
                break;
            }
        }

        const float act_btn_sz = ImGui::GetFrameHeight() * 0.85f;
        const float act_group_w = act_btn_sz * 3.0f + st.ItemSpacing.x * 1.0f;
        ImGui::AlignTextToFramePadding();
        ImGui::TextColored(theme::colors::kTextPrimary, "%s", page_title);

        if (searching || page != LabParamPage::Viewport) {
            ImGui::SameLine(std::max(ImGui::GetCursorPosX() + 8.0f, ImGui::GetWindowContentRegionMax().x - act_group_w));
            if (theme::ghostIconButton("##LabLoadJson", theme::IconType::Folder, "加载训练配置 JSON", false, act_btn_sz)) {
                if (callbacks.on_load_json)
                    callbacks.on_load_json();
            }
            ImGui::SameLine(0.0f, st.ItemSpacing.x * 0.5f);
            if (theme::ghostIconButton("##LabSaveJson", theme::IconType::Save, "保存当前配置为 JSON", false, act_btn_sz)) {
                if (callbacks.on_save_json)
                    callbacks.on_save_json();
            }
            ImGui::SameLine(0.0f, st.ItemSpacing.x * 0.5f);
            ImGui::BeginDisabled(lock_training_params);
            if (theme::ghostIconButton("##LabResetCfg", theme::IconType::Reset, "全部恢复为默认参数", false, act_btn_sz)) {
                const auto saved_data = params.dataset.data_path;
                const auto saved_out = params.dataset.output_path;
                const auto saved_out_exp = params.dataset.output_path_explicit;
                const auto saved_cfg = params.optimization.config_file;
                params = defaults;
                params.dataset.data_path = saved_data;
                params.dataset.output_path = saved_out;
                params.dataset.output_path_explicit = saved_out_exp;
                params.optimization.config_file = saved_cfg;
                session.sync_eval_mode_from_params();
                run_options.eval_mode = session.eval_mode();
                run_options.eval_interval = 5000;
                run_options.apply_eval_policy = params.optimization.eval_steps.empty();
                render_settings.show_skybox = (params.optimization.bg_mode == BgMode::Skybox);
                render_settings.enable_sb = (params.optimization.sb_lobes > 0);
                render_settings.apply_ppisp = params.optimization.ppisp_active();
                render_settings.mip_filter = params.optimization.mip_filter;
                steps_synced_ = false;
                editing_iterations_ = false;
                editing_steps_scaler_ = false;
                if (callbacks.on_camera_split_changed)
                    callbacks.on_camera_split_changed();
                if (callbacks.on_reset_defaults)
                    callbacks.on_reset_defaults();
                nav_dirty_out = true;
            }
            ImGui::EndDisabled();
        }

        ImGui::Separator();

        if (!searching && page == LabParamPage::Viewport) {
            ImGui::Spacing();
            return drawViewportParams(
                render_settings, nav, viewport_bridge, session, cams,
                has_splats, has_initial_point_cloud, has_skybox, has_ppisp, has_cropbox,
                show_gizmo, show_hud, pause_viewport_during_training, dpi_scale, nav_dirty_out,
                /*hide_outliner_overlays=*/true);
        }

        if (lock_training_params) {
            drawNoticeBanner("训练运行中，核心参数已锁定", theme::colors::kWarning, IM_COL32(245, 165, 36, 26), dpi_scale);
        } else if (needs_dataset_reload) {
            drawNoticeBanner("加载期参数已变更，点击「开始训练」时将自动重新加载数据集",
                             theme::colors::kInfo, IM_COL32(56, 189, 248, 24), dpi_scale);
        }
        if (params.mrnf_iteration_warning().has_value()) {
            const std::string warn_text = std::format(
                "MRNF 调度步数超出总迭代数 (迭代 {}，生长截止 {}，加密截止 {})，建议开启「联动缩放调度」。",
                opt.iterations, opt.grow_until_iter, opt.stop_refine);
            drawNoticeBanner(warn_text.c_str(), theme::colors::kWarning, IM_COL32(245, 165, 36, 26), dpi_scale);
        }
        if (has_holdout_resume_ckpt) {
            drawNoticeBanner("已挂载留出验证续训检查点，变更评估划分可能影响指标可比性",
                             theme::colors::kInfo, IM_COL32(56, 189, 248, 24), dpi_scale);
        }

        ImGui::Spacing();
        ImGui::BeginDisabled(lock_training_params);

        const bool show_cond = searching;
        bool any_rendered = false;

        auto show_page = [&](LabParamPage p) { return searching || page == p; };

        auto bool_row = [&](const char* label, const char* key, bool& val, bool def_v, const char* help,
                            bool indented = false, const std::function<void()>& on_change = {}) {
            const bool mod = (val != def_v);
            if (!matchFilter(label, key, query, only_modified_, mod))
                return;
            any_rendered = true;
            drawPropertyLabel(label, help, mod, dpi_scale, indented);
            drawPropertyControl(
                key, mod, lock_training_params, false,
                [&]() {
                    if (theme::toggleSwitch("##ctrl", &val) && on_change)
                        on_change();
                },
                [&]() {
                    val = def_v;
                    if (on_change)
                        on_change();
                });
        };

        auto float_row = [&](const char* label, const char* key, float& val, float def_v,
                             float speed, float min_v, float max_v, const char* fmt, const char* help,
                             bool indented = false, bool use_input = false) {
            const bool mod = floatDiff(val, def_v);
            if (!matchFilter(label, key, query, only_modified_, mod))
                return;
            any_rendered = true;
            drawPropertyLabel(label, help, mod, dpi_scale, indented);
            drawPropertyControl(
                key, mod, lock_training_params, true,
                [&]() {
                    if (use_input) {
                        if (ImGui::InputFloat("##ctrl", &val, 0.0f, 0.0f, fmt))
                            val = std::clamp(val, min_v, max_v);
                    } else {
                        if (ImGui::DragFloat("##ctrl", &val, speed, min_v, max_v, fmt))
                            val = std::clamp(val, min_v, max_v);
                    }
                },
                [&]() { val = def_v; });
        };

        auto slider_float_row = [&](const char* label, const char* key, float& val, float def_v,
                                    float min_v, float max_v, const char* fmt, const char* help,
                                    bool indented = false) {
            const bool mod = floatDiff(val, def_v);
            if (!matchFilter(label, key, query, only_modified_, mod))
                return;
            any_rendered = true;
            drawPropertyLabel(label, help, mod, dpi_scale, indented);
            drawPropertyControl(
                key, mod, lock_training_params, true,
                [&]() { ImGui::SliderFloat("##ctrl", &val, min_v, max_v, fmt); },
                [&]() { val = def_v; });
        };

        auto int_row = [&](const char* label, const char* key, int& val, int def_v,
                           float speed, int min_v, int max_v, const char* help,
                           bool indented = false, const std::function<void()>& on_change = {}) {
            const bool mod = (val != def_v);
            if (!matchFilter(label, key, query, only_modified_, mod))
                return;
            any_rendered = true;
            drawPropertyLabel(label, help, mod, dpi_scale, indented);
            drawPropertyControl(
                key, mod, lock_training_params, true,
                [&]() {
                    if (ImGui::DragInt("##ctrl", &val, speed, min_v, max_v)) {
                        val = std::clamp(val, min_v, max_v);
                        if (on_change)
                            on_change();
                    }
                },
                [&]() {
                    val = def_v;
                    if (on_change)
                        on_change();
                });
        };

        auto size_row = [&](const char* label, const char* key, size_t& val, size_t def_v,
                            float speed, int min_v, int max_v, const char* help, bool indented = false) {
            const bool mod = (val != def_v);
            if (!matchFilter(label, key, query, only_modified_, mod))
                return;
            any_rendered = true;
            drawPropertyLabel(label, help, mod, dpi_scale, indented);
            drawPropertyControl(
                key, mod, lock_training_params, true,
                [&]() {
                    int iv = static_cast<int>(std::clamp<size_t>(val, static_cast<size_t>(min_v), static_cast<size_t>(max_v)));
                    if (ImGui::DragInt("##ctrl", &iv, speed, min_v, max_v))
                        val = static_cast<size_t>(std::clamp(iv, min_v, max_v));
                },
                [&]() { val = def_v; });
        };

        auto applyLinkedIterations = [&](size_t target) {
            if (target == opt.iterations)
                return;
            if (link_schedule_to_iterations_) {
                rescaleSchedule(opt, target);
                steps_synced_ = false;
            } else {
                opt.iterations = target;
            }
        };

        auto applyStepsScaler = [&](float raw_scaler) {
            if (!std::isfinite(raw_scaler) || raw_scaler <= 0.0f)
                return;
            const float clamped = std::clamp(raw_scaler, 0.01f, 100.0f);
            const float old_scaler = opt.steps_scaler > 0.0f ? opt.steps_scaler : 1.0f;
            if (!floatDiff(clamped, old_scaler))
                return;
            auto candidate = opt;
            candidate.scale_steps(clamped / old_scaler);
            candidate.steps_scaler = clamped;
            candidate.image_count_scaler = 1.0f;
            if (candidate.validate().empty()) {
                opt = std::move(candidate);
                steps_synced_ = false;
            }
        };

        // =====================================================================
        // Page 0: Run & Data
        // =====================================================================
        if (show_page(LabParamPage::RunData)) {
            if (searching)
                drawSubHeader("运行与数据", false);
            if (beginPropertyTable("##TblRunData")) {
                // Iterations (with draft commit + linked schedule toggle)
                {
                    const bool mod = (opt.iterations != def_opt.iterations);
                    if (matchFilter("总迭代数", "iterations", query, only_modified_, mod)) {
                        any_rendered = true;
                        drawPropertyLabel("总迭代数", "训练总步数 (100 ~ 300000)", mod, dpi_scale);
                        drawPropertyControl(
                            "iterations", mod, lock_training_params, true,
                            [&]() {
                                if (!editing_iterations_)
                                    iterations_draft_ = static_cast<int>(std::clamp<size_t>(opt.iterations, 100, 300000));
                                ImGui::DragInt("##ctrl", &iterations_draft_, 200.0f, 100, 300000);
                                if (ImGui::IsItemActivated())
                                    editing_iterations_ = true;
                                if (ImGui::IsItemDeactivatedAfterEdit()) {
                                    applyLinkedIterations(static_cast<size_t>(std::clamp(iterations_draft_, 100, 300000)));
                                    editing_iterations_ = false;
                                } else if (ImGui::IsItemDeactivated()) {
                                    editing_iterations_ = false;
                                }
                            },
                            [&]() {
                                editing_iterations_ = false;
                                restoreLinkedSchedule(opt, def_opt);
                                steps_synced_ = false;
                            });
                    }
                }
                bool_row("联动缩放调度", "link_schedule iterations steps_scaler",
                         link_schedule_to_iterations_, true,
                         "修改总迭代数时，按比例同步缩放加密、生长、SB/曝光起始与评估保存步数", true);
                int_row("最大点数", "max_cap", opt.max_cap, def_opt.max_cap,
                        25000.0f, 10000, 50000000, "允许生成的最大高斯椭球数量上限");
                {
                    const bool mod = floatDiff(opt.steps_scaler, def_opt.steps_scaler);
                    if (matchFilter("步数缩放系数", "steps_scaler", query, only_modified_, mod)) {
                        any_rendered = true;
                        drawPropertyLabel("步数缩放系数", "按比例整体缩放加密与评估调度步数", mod, dpi_scale);
                        drawPropertyControl(
                            "steps_scaler", mod, lock_training_params, true,
                            [&]() {
                                if (!editing_steps_scaler_)
                                    steps_scaler_draft_ = opt.steps_scaler;
                                ImGui::InputFloat("##ctrl", &steps_scaler_draft_, 0.0f, 0.0f, "%.2f");
                                if (ImGui::IsItemActivated())
                                    editing_steps_scaler_ = true;
                                if (ImGui::IsItemDeactivatedAfterEdit()) {
                                    applyStepsScaler(steps_scaler_draft_);
                                    editing_steps_scaler_ = false;
                                } else if (ImGui::IsItemDeactivated()) {
                                    editing_steps_scaler_ = false;
                                }
                            },
                            [&]() {
                                editing_steps_scaler_ = false;
                                applyStepsScaler(def_opt.steps_scaler);
                            });
                    }
                }
                bool_row("全量预算调度", "full_budget_schedule", opt.full_budget_schedule, def_opt.full_budget_schedule,
                         "将 scene_policy 预算锁定到全部已注册图像数");
                {
                    const bool mod = (opt.seed != def_opt.seed);
                    if (matchFilter("随机种子", "seed", query, only_modified_, mod)) {
                        any_rendered = true;
                        drawPropertyLabel("随机种子", "留空为自动随机；填入非负整数启用确定性训练/MRNF", mod, dpi_scale);
                        drawPropertyControl(
                            "seed", mod, lock_training_params, true,
                            [&]() {
                                char buf[32]{};
                                if (opt.seed.has_value())
                                    std::snprintf(buf, sizeof(buf), "%llu", static_cast<unsigned long long>(*opt.seed));
                                if (ImGui::InputTextWithHint("##ctrl", "自动", buf, sizeof(buf), ImGuiInputTextFlags_CharsDecimal)) {
                                    if (buf[0] == '\0') {
                                        opt.seed.reset();
                                    } else {
                                        opt.seed = std::strtoull(buf, nullptr, 10);
                                    }
                                }
                            },
                            [&]() { opt.seed = def_opt.seed; });
                    }
                }
                ImGui::EndTable();
            }

            drawSubHeader("数据集与预处理", true);
            if (beginPropertyTable("##TblDataPrep")) {
                {
                    const bool mod = (ds.images != def_ds.images);
                    if (matchFilter("图像子目录", "images", query, only_modified_, mod)) {
                        any_rendered = true;
                        drawPropertyLabel("图像子目录", "数据集下存放训练图像的子文件夹名 (默认 images)", mod, dpi_scale);
                        drawPropertyControl("images", mod, lock_training_params, true,
                                            [&]() { drawStringInput("##ctrl", ds.images, 128); },
                                            [&]() { ds.images = def_ds.images; });
                    }
                }
                {
                    const bool mod = (ds.resize_factor != def_ds.resize_factor);
                    if (matchFilter("图像缩放", "resize_factor", query, only_modified_, mod)) {
                        any_rendered = true;
                        drawPropertyLabel("图像缩放", "图像降采样倍率 (勾选自动则按 max_width 缩放)", mod, dpi_scale);
                        drawPropertyControl("resize_factor", mod, lock_training_params, true,
                                            [&]() { drawAutoInt(ds.resize_factor, "自动", 2, 0.25f, 1, 16); },
                                            [&]() { ds.resize_factor = def_ds.resize_factor; });
                    }
                }
                int_row("最大图像宽度", "max_width", ds.max_width, def_ds.max_width,
                        16.0f, 0, 8192, "自动缩放时的最大图像宽/边像素上限 (0 为不限制)");
                {
                    const bool mod = (ds.centralize_dataset != def_ds.centralize_dataset);
                    if (matchFilter("坐标中心化", "centralize_dataset", query, only_modified_, mod)) {
                        any_rendered = true;
                        drawPropertyLabel("坐标中心化", "加载数据集时是否自动平移相机与点云坐标原点", mod, dpi_scale);
                        drawPropertyControl(
                            "centralize_dataset", mod, lock_training_params, true,
                            [&]() {
                                constexpr const char* kLabels[] = {"关闭 (off)", "按点云 (by_pointcloud)", "按相机 (by_cameras)"};
                                constexpr const char* kVals[] = {"off", "by_pointcloud", "by_cameras"};
                                int idx = (ds.centralize_dataset == "by_pointcloud") ? 1 : (ds.centralize_dataset == "by_cameras" ? 2 : 0);
                                if (theme::combo("##ctrl", &idx, kLabels, 3))
                                    ds.centralize_dataset = kVals[idx];
                            },
                            [&]() { ds.centralize_dataset = def_ds.centralize_dataset; });
                    }
                }
                int_row("最小轨迹长度", "min_track_length", ds.min_track_length, def_ds.min_track_length,
                        0.25f, 0, 50, "过滤稀疏点云时的最小三角化视角数");
                bool_row("随机点云初始化", "random", opt.random, def_opt.random,
                         "忽略稀疏点云，改用随机均匀分布点云初始化高斯");
                if (opt.random || show_cond) {
                    int_row("初始点数", "init_num_pts random", opt.init_num_pts, def_opt.init_num_pts,
                            5000.0f, 1000, 2000000, "随机初始化生成的初始高斯点数", true);
                    float_row("初始范围", "init_extent random", opt.init_extent, def_opt.init_extent,
                              0.1f, 0.1f, 100.0f, "%.2f", "随机点云包围盒半径尺度", true);
                }
                int_row("Mesh 初始化分辨率", "init_mesh_resolution mesh", opt.init_mesh_resolution, def_opt.init_mesh_resolution,
                        32.0f, 64, geosun::splat::core::param::kMaxInitMeshResolution, "使用 Mesh 初始化时的光栅分辨率上限");
                bool_row("16-bit 色彩管线", "use_16bit_color", ds.loading_params.use_16bit_color, def_ds.loading_params.use_16bit_color,
                         "以 16-bit 精度加载训练图像 (显存开销翻倍)");

                auto& sharpen = ds.loading_params.sharpen;
                const auto& def_sharpen = def_ds.loading_params.sharpen;
                slider_float_row("训练图锐化强度", "sharpen_amount sharpen", sharpen.amount, def_sharpen.amount,
                                 0.0f, geosun::splat::core::kMaxSharpenAmount, "%.2f", "训练图像预处理亮度锐化强度 (0 为关闭)");
                if (sharpen.amount > 0.0f || show_cond) {
                    const bool kmod = (sharpen.kernel != def_sharpen.kernel);
                    if (matchFilter("锐化核", "sharpen_kernel sharpen", query, only_modified_, kmod)) {
                        any_rendered = true;
                        drawPropertyLabel("锐化核", "训练图锐化滤波核类型", kmod, dpi_scale, true);
                        drawPropertyControl(
                            "sharpen_kernel", kmod, lock_training_params, true,
                            [&]() {
                                constexpr const char* kKernels[] = {"USM", "Laplacian 4", "Laplacian 8"};
                                int idx = std::clamp(static_cast<int>(sharpen.kernel), 0, 2);
                                if (theme::combo("##ctrl", &idx, kKernels, 3))
                                    sharpen.kernel = static_cast<SharpenKernel>(idx);
                            },
                            [&]() { sharpen.kernel = def_sharpen.kernel; });
                    }
                    if ((sharpen.amount > 0.0f && sharpen.kernel == SharpenKernel::Usm) || show_cond) {
                        slider_float_row("锐化半径", "sharpen_radius sharpen", sharpen.radius, def_sharpen.radius,
                                         geosun::splat::core::kMinSharpenRadius, geosun::splat::core::kMaxSharpenRadius,
                                         "%.2f", "USM 高斯核标准差半径 (输出像素)", true);
                    }
                    slider_float_row("锐化阈值", "sharpen_threshold sharpen", sharpen.threshold, def_sharpen.threshold,
                                     0.0f, 0.5f, "%.3f", "仅对高于此亮度梯度的边缘执行锐化", true);
                }
                bool_row("CPU 图像缓存", "use_cpu_memory", ds.loading_params.use_cpu_memory, def_ds.loading_params.use_cpu_memory,
                         "将解码后的图像常驻 CPU 内存以加速迭代");
                if (ds.loading_params.use_cpu_memory || show_cond) {
                    slider_float_row("解码缓存比例", "raw_cache_memory_ratio",
                                     ds.loading_params.raw_cache_memory_ratio, def_ds.loading_params.raw_cache_memory_ratio,
                                     0.0f, 0.8f, "%.2f", "原始解码缓存占系统可用内存上限比例", true);
                }
                ImGui::EndTable();
            }

            drawSubHeader("验证评估与检查点", true);
            if (!searching) {
                constexpr const char* kEvalLabels[3] = {"关闭", "阶段评估", "仅终评"};
                int mode_idx = telemetry::evalModeToUiIndex(run_options.eval_mode);
                if (theme::segmentedToggle("##LabEvalMode", kEvalLabels, 3, &mode_idx, 0.0f,
                                           nullptr, nullptr, ImGui::GetContentRegionAvail().x)) {
                    run_options.eval_mode = telemetry::evalModeFromUiIndex(mode_idx);
                    run_options.apply_eval_policy = true;
                    opt.enable_eval = (run_options.eval_mode != app::EvalMode::Off);
                    session.set_eval_policy(run_options.eval_mode, run_options.eval_interval);
                    if (callbacks.on_camera_split_changed)
                        callbacks.on_camera_split_changed();
                }
                ImGui::Spacing();
            }
            if (beginPropertyTable("##TblEvalSave")) {
                if (run_options.eval_mode == app::EvalMode::Periodic || show_cond) {
                    int_row("自动评估间隔", "eval_interval", run_options.eval_interval, 5000,
                            250.0f, 100, 500000, "阶段评估模式下每隔多少步执行一次评估", false, [&]() {
                                run_options.apply_eval_policy = true;
                                session.set_eval_policy(run_options.eval_mode, run_options.eval_interval);
                            });
                }
                bool_row("测试集评估开关", "enable_eval", opt.enable_eval, def_opt.enable_eval,
                         "是否在评估节点自动计算验证集指标", false, [&]() {
                             if (!opt.enable_eval)
                                 run_options.eval_mode = app::EvalMode::Off;
                             else if (run_options.eval_mode == app::EvalMode::Off)
                                 run_options.eval_mode = app::EvalMode::FinalOnly;
                             run_options.apply_eval_policy = true;
                             session.set_eval_policy(run_options.eval_mode, run_options.eval_interval);
                             if (callbacks.on_camera_split_changed)
                                 callbacks.on_camera_split_changed();
                         });
                if (opt.enable_eval || run_options.eval_mode != app::EvalMode::Off || show_cond) {
                    int_row("验证集间隔", "test_every", ds.test_every, def_ds.test_every,
                            0.25f, 1, 200, "每 N 张图像抽取 1 张作为验证集", true, [&]() {
                                if (callbacks.on_camera_split_changed)
                                    callbacks.on_camera_split_changed();
                            });
                    bool_row("评估全部图片", "eval_all", opt.eval_all, def_opt.eval_all,
                             "评估阶段同时统计训练集与验证集全量图片", true, [&]() {
                                 if (callbacks.on_camera_split_changed)
                                     callbacks.on_camera_split_changed();
                             });
                    {
                        const bool mod = (opt.eval_steps != def_opt.eval_steps);
                        if (matchFilter("评估节点步数", "eval_steps", query, only_modified_, mod)) {
                            any_rendered = true;
                            drawPropertyLabel("评估节点步数", "逗号分隔的自动评估迭代步数列表", mod, dpi_scale, true);
                            drawPropertyControl(
                                "eval_steps", mod, lock_training_params, true,
                                [&]() {
                                    if (ImGui::InputText("##ctrl", eval_steps_buf_, sizeof(eval_steps_buf_))) {
                                        opt.eval_steps = parseStepList(eval_steps_buf_);
                                        last_eval_hash_ = hashSteps(opt.eval_steps);
                                        run_options.apply_eval_policy = false;
                                        session.sync_eval_mode_from_params();
                                        run_options.eval_mode = session.eval_mode();
                                    }
                                },
                                [&]() {
                                    opt.eval_steps = def_opt.eval_steps;
                                    steps_synced_ = false;
                                    run_options.apply_eval_policy = opt.eval_steps.empty();
                                    session.sync_eval_mode_from_params();
                                    run_options.eval_mode = session.eval_mode();
                                });
                        }
                    }
                    bool_row("保存评估对比图", "enable_save_eval_images", opt.enable_save_eval_images, def_opt.enable_save_eval_images,
                             "评估时将渲染结果保存到输出目录", true);
                    {
                        const bool mod = (opt.eval_space != def_opt.eval_space);
                        if (matchFilter("评估图像空间", "eval_space", query, only_modified_, mod)) {
                            any_rendered = true;
                            drawPropertyLabel("评估图像空间", "评估指标对齐的参考图像空间", mod, dpi_scale, true);
                            drawPropertyControl(
                                "eval_space", mod, lock_training_params, true,
                                [&]() {
                                    constexpr const char* kSpaces[] = {"畸变原图 (distorted)", "去畸变 (undistorted)"};
                                    int idx = std::clamp(static_cast<int>(opt.eval_space), 0, 1);
                                    if (theme::combo("##ctrl", &idx, kSpaces, 2))
                                        opt.eval_space = static_cast<EvalSpace>(idx);
                                },
                                [&]() { opt.eval_space = def_opt.eval_space; });
                        }
                    }
                    {
                        const bool mod = (opt.eval_bit_depth != def_opt.eval_bit_depth);
                        if (matchFilter("评估量化位深", "eval_bit_depth", query, only_modified_, mod)) {
                            any_rendered = true;
                            drawPropertyLabel("评估量化位深", "计算指标前对渲染图像的量化位深", mod, dpi_scale, true);
                            drawPropertyControl(
                                "eval_bit_depth", mod, lock_training_params, true,
                                [&]() {
                                    constexpr const char* kBits[] = {"自动 (auto)", "8-bit", "16-bit", "Float"};
                                    int idx = std::clamp(static_cast<int>(opt.eval_bit_depth), 0, 3);
                                    if (theme::combo("##ctrl", &idx, kBits, 4))
                                        opt.eval_bit_depth = static_cast<EvalBitDepth>(idx);
                                },
                                [&]() { opt.eval_bit_depth = def_opt.eval_bit_depth; });
                        }
                    }
                    bool_row("计算 FLIP 误差", "eval_flip", opt.eval_flip, def_opt.eval_flip,
                             "评估时同步计算 NVIDIA FLIP 感知误差并输出误差图", true);
                    bool_row("评估校准对齐", "eval_align", opt.eval_align, def_opt.eval_align,
                             "即使关闭校准修正也额外计算形变对齐评分", true);
                    bool_row("评估曝光对齐", "eval_photo_align", opt.eval_photo_align, def_opt.eval_photo_align,
                             "额外统计 1-DoF 曝光对齐 PSNR", true);
                    {
                        const bool mod = (opt.eval_mask != def_opt.eval_mask);
                        if (matchFilter("评估掩码", "eval_mask", query, only_modified_, mod)) {
                            any_rendered = true;
                            drawPropertyLabel("评估掩码", "cropbox / masks:<dir> / bbox:... / depth:n,f 等；留空禁用", mod, dpi_scale, true);
                            drawPropertyControl("eval_mask", mod, lock_training_params, true,
                                                [&]() { drawStringInput("##ctrl", opt.eval_mask, 256); },
                                                [&]() { opt.eval_mask = def_opt.eval_mask; });
                        }
                    }
                    if (!opt.eval_mask.empty() || show_cond) {
                        const bool mod = (opt.eval_mask_report != def_opt.eval_mask_report);
                        if (matchFilter("掩码统计集合", "eval_mask_report", query, only_modified_, mod)) {
                            any_rendered = true;
                            drawPropertyLabel("掩码统计集合", "逗号分隔: mask, unmasked, inverted", mod, dpi_scale, true);
                            drawPropertyControl("eval_mask_report", mod, lock_training_params, true,
                                                [&]() { drawStringInput("##ctrl", opt.eval_mask_report, 128); },
                                                [&]() { opt.eval_mask_report = def_opt.eval_mask_report; });
                        }
                        slider_float_row("掩码覆盖不透明度", "eval_mask_opacity", opt.eval_mask_opacity, def_opt.eval_mask_opacity,
                                         0.0f, 1.0f, "%.2f", "判定像素被 splat 掩码覆盖的渲染不透明度阈值", true);
                    }
                }
                {
                    const bool mod = (opt.save_steps != def_opt.save_steps);
                    if (matchFilter("保存节点步数", "save_steps", query, only_modified_, mod)) {
                        any_rendered = true;
                        drawPropertyLabel("保存节点步数", "逗号分隔的自动导出快照迭代步数列表", mod, dpi_scale);
                        drawPropertyControl(
                            "save_steps", mod, lock_training_params, true,
                            [&]() {
                                if (ImGui::InputText("##ctrl", save_steps_buf_, sizeof(save_steps_buf_))) {
                                    opt.save_steps = parseStepList(save_steps_buf_);
                                    last_save_hash_ = hashSteps(opt.save_steps);
                                }
                            },
                            [&]() {
                                opt.save_steps = def_opt.save_steps;
                                steps_synced_ = false;
                            });
                    }
                }
                bool_row("保留全部快照", "keep_all_checkpoints", opt.keep_all_checkpoints, def_opt.keep_all_checkpoints,
                         "保留所有保存步数的检查点而非仅保留最新");
                ImGui::EndTable();
            }

            if (!searching && callbacks.on_open_run_settings) {
                ImGui::Spacing();
                if (theme::iconTextButton("配置输出与留存策略##LabOpenRunOpts", theme::IconType::Sliders,
                                          ImVec2(ImGui::GetContentRegionAvail().x, 0.0f))) {
                    callbacks.on_open_run_settings();
                }
            }
        }

        // =====================================================================
        // Page 1: Supervision & Masks
        // =====================================================================
        if (show_page(LabParamPage::Supervision)) {
            if (searching)
                drawSubHeader("几何监督与掩码", any_rendered);
            const bool mask_active = (opt.mask_mode != MaskMode::None);
            if (beginPropertyTable("##TblSupervision")) {
                {
                    const bool mod = (opt.mask_mode != def_opt.mask_mode);
                    if (matchFilter("Mask 模式", "mask_mode segment_and_ignore", query, only_modified_, mod)) {
                        any_rendered = true;
                        drawPropertyLabel("Mask 模式", "语义分割或忽略区域的 Mask 应用方式", mod, dpi_scale);
                        drawPropertyControl(
                            "mask_mode", mod, lock_training_params, true,
                            [&]() {
                                constexpr const char* kMaskModes[] = {"None", "Segment", "Ignore", "SegmentAndIgnore", "AlphaConsistent"};
                                int idx = std::clamp(static_cast<int>(opt.mask_mode), 0, 4);
                                if (theme::combo("##ctrl", &idx, kMaskModes, 5))
                                    opt.mask_mode = static_cast<MaskMode>(idx);
                            },
                            [&]() { opt.mask_mode = def_opt.mask_mode; });
                    }
                }
                if (mask_active || show_cond) {
                    bool_row("反转 Mask", "invert_masks", ds.invert_masks, def_ds.invert_masks,
                             "将加载的 Mask 黑白区域反转", true, [&]() { opt.invert_masks = ds.invert_masks; });
                    {
                        const bool mod = floatDiff(ds.mask_threshold, def_ds.mask_threshold);
                        if (matchFilter("Mask 阈值", "mask_threshold", query, only_modified_, mod)) {
                            any_rendered = true;
                            drawPropertyLabel("Mask 阈值", "灰度 Mask 二值化判定阈值 (0.0~1.0)", mod, dpi_scale, true);
                            drawPropertyControl(
                                "mask_threshold", mod, lock_training_params, true,
                                [&]() {
                                    if (ImGui::SliderFloat("##ctrl", &ds.mask_threshold, 0.0f, 1.0f, "%.2f"))
                                        opt.mask_threshold = ds.mask_threshold;
                                },
                                [&]() {
                                    ds.mask_threshold = def_ds.mask_threshold;
                                    opt.mask_threshold = ds.mask_threshold;
                                });
                        }
                    }
                    float_row("Mask 透明惩罚", "mask_opacity_penalty_weight",
                              opt.mask_opacity_penalty_weight, def_opt.mask_opacity_penalty_weight,
                              0.05f, 0.0f, 100.0f, "%.3f", "惩罚前景 Mask 区域外产生不透明高斯", true, true);
                    float_row("Mask 惩罚幂次", "mask_opacity_penalty_power",
                              opt.mask_opacity_penalty_power, def_opt.mask_opacity_penalty_power,
                              0.1f, 0.5f, 8.0f, "%.2f", "Mask 不透明度惩罚项的非线性幂次", true, true);
                    bool_row("Alpha 作 Mask", "use_alpha_as_mask", opt.use_alpha_as_mask, def_opt.use_alpha_as_mask,
                             "自动提取 RGBA PNG 透明通道作为 Mask", true);
                }

                bool_row("深度先验 Loss", "use_depth_loss", opt.use_depth_loss, def_opt.use_depth_loss,
                         "使用外部深度先验图监督几何结构");
                if (opt.use_depth_loss || show_cond) {
                    float_row("深度 Loss 权重", "depth_loss_weight",
                              opt.depth_loss_weight, def_opt.depth_loss_weight,
                              0.05f, 0.0f, 100.0f, "%.3f", "外部深度先验监督损失权重", true, true);
                    const bool mod = (opt.depth_loss_mode != def_opt.depth_loss_mode);
                    if (matchFilter("深度 Loss 模式", "depth_loss_mode", query, only_modified_, mod)) {
                        any_rendered = true;
                        drawPropertyLabel("深度 Loss 模式", "深度先验对齐模式 (ssi / ssi-disparity / ssi-depth)", mod, dpi_scale, true);
                        drawPropertyControl(
                            "depth_loss_mode", mod, lock_training_params, true,
                            [&]() {
                                constexpr const char* kModes[] = {"ssi", "ssi-disparity", "ssi-depth"};
                                int idx = (opt.depth_loss_mode == "ssi-disparity") ? 1 : (opt.depth_loss_mode == "ssi-depth" ? 2 : 0);
                                if (theme::combo("##ctrl", &idx, kModes, 3))
                                    opt.depth_loss_mode = kModes[idx];
                            },
                            [&]() { opt.depth_loss_mode = def_opt.depth_loss_mode; });
                    }
                }

                bool_row("法线先验 Loss", "use_normal_loss", opt.use_normal_loss, def_opt.use_normal_loss,
                         "使用外部法线先验图监督表面朝向");
                if (opt.use_normal_loss || show_cond) {
                    float_row("法线 Loss 权重", "normal_loss_weight",
                              opt.normal_loss_weight, def_opt.normal_loss_weight,
                              0.001f, 0.0f, 10.0f, "%.4f", "外部法线先验监督损失权重", true, true);
                    const bool mod = (opt.normal_loss_space != def_opt.normal_loss_space);
                    if (matchFilter("法线坐标系", "normal_loss_space", query, only_modified_, mod)) {
                        any_rendered = true;
                        drawPropertyLabel("法线坐标系", "输入法线贴图所处的坐标空间约定", mod, dpi_scale, true);
                        drawPropertyControl(
                            "normal_loss_space", mod, lock_training_params, true,
                            [&]() {
                                constexpr const char* kSpaces[] = {"自动 (auto)", "camera-opencv", "camera-opengl", "world"};
                                int idx = std::clamp(static_cast<int>(opt.normal_loss_space), 0, 3);
                                if (theme::combo("##ctrl", &idx, kSpaces, 4))
                                    opt.normal_loss_space = static_cast<NormalLossSpace>(idx);
                            },
                            [&]() { opt.normal_loss_space = def_opt.normal_loss_space; });
                    }
                    const bool fmod = floatDiff(opt.normal_start_fraction, def_opt.normal_start_fraction) ||
                                      floatDiff(opt.normal_end_fraction, def_opt.normal_end_fraction);
                    if (matchFilter("法线起止进度", "normal_start_fraction normal_end_fraction", query, only_modified_, fmod)) {
                        any_rendered = true;
                        drawPropertyLabel("法线起止进度", "法线先验监督生效的训练总进度比例区间 [start, end]", fmod, dpi_scale, true);
                        drawPropertyControl(
                            "normal_frac", fmod, lock_training_params, true,
                            [&]() {
                                if (ImGui::DragFloatRange2("##ctrl", &opt.normal_start_fraction, &opt.normal_end_fraction,
                                                           0.01f, 0.0f, 1.0f, "起 %.2f", "止 %.2f")) {
                                    opt.normal_start_fraction = std::clamp(opt.normal_start_fraction, 0.0f, 1.0f);
                                    opt.normal_end_fraction = std::clamp(opt.normal_end_fraction, opt.normal_start_fraction, 1.0f);
                                }
                            },
                            [&]() {
                                opt.normal_start_fraction = def_opt.normal_start_fraction;
                                opt.normal_end_fraction = def_opt.normal_end_fraction;
                            });
                    }
                }

                float_row("深度畸变正则", "depth_distortion_weight",
                          opt.depth_distortion_weight, def_opt.depth_distortion_weight,
                          0.001f, 0.0f, 10.0f, "%.4f", "减少沿射线方向的多层半透明重影 (--gut)", false, true);
                float_row("深度法线一致性", "normal_consistency_weight",
                          opt.normal_consistency_weight, def_opt.normal_consistency_weight,
                          0.001f, 0.0f, 10.0f, "%.4f", "强制渲染法线与深度梯度计算法线一致", false, true);
                float_row("压扁正则", "normal_flatten_weight",
                          opt.normal_flatten_weight, def_opt.normal_flatten_weight,
                          0.001f, 0.0f, 10.0f, "%.4f", "压平高斯最小轴以形成更清晰的表面", false, true);
                bool_row("几何先验仅更新位置/旋转", "value_only_geometry_grad",
                         opt.value_only_geometry_grad, def_opt.value_only_geometry_grad,
                         "阻断外部深度/法向梯度进入不透明度以抑制雾化");
                float_row("可见透明熵惩罚", "vis_opacity_entropy_reg",
                          opt.vis_opacity_entropy_reg, def_opt.vis_opacity_entropy_reg,
                          0.001f, 0.0f, 10.0f, "%.4f", "通用可见不透明度熵惩罚", false, true);
                float_row("GUT 可见透明惩罚", "gut_vis_opacity_entropy_reg",
                          opt.gut_vis_opacity_entropy_reg, def_opt.gut_vis_opacity_entropy_reg,
                          0.001f, 0.0f, 10.0f, "%.4f", "GUT 下对低可见贡献高斯的透明熵惩罚 (需 MRNF + 误差图)", false, true);
                ImGui::EndTable();
            }
        }

        // =====================================================================
        // Page 2: Appearance, Background & Spherical Beta
        // =====================================================================
        if (show_page(LabParamPage::Appearance)) {
            if (searching)
                drawSubHeader("外观、天空球与 SB", any_rendered);
            if (beginPropertyTable("##TblAppearance")) {
                auto sync_bg = [&]() {
                    render_settings.show_skybox = (opt.bg_mode == BgMode::Skybox);
                    nav_dirty_out = true;
                };
                {
                    const bool mod = (opt.bg_mode != def_opt.bg_mode);
                    if (matchFilter("背景模式", "bg_mode skybox solidcolor random image", query, only_modified_, mod)) {
                        any_rendered = true;
                        drawPropertyLabel("背景模式", "纯色 / 自定义图像 / 逐像素随机 / 可学习天空球 (Skybox)", mod, dpi_scale);
                        drawPropertyControl(
                            "bg_mode", mod, lock_training_params, true,
                            [&]() {
                                constexpr const char* kBgModes[] = {"纯色 (SolidColor)", "图像 (Image)", "随机 (Random)", "天空球 (Skybox)"};
                                int idx = std::clamp(static_cast<int>(opt.bg_mode), 0, 3);
                                if (theme::combo("##ctrl", &idx, kBgModes, 4)) {
                                    opt.bg_mode = static_cast<BgMode>(idx);
                                    sync_bg();
                                }
                            },
                            [&]() {
                                opt.bg_mode = def_opt.bg_mode;
                                sync_bg();
                            });
                    }
                }
                if (opt.bg_mode == BgMode::SolidColor || show_cond) {
                    const bool mod = vec3Diff(opt.bg_color, def_opt.bg_color);
                    if (matchFilter("训练背景色", "bg_color", query, only_modified_, mod)) {
                        any_rendered = true;
                        drawPropertyLabel("训练背景色", "纯色模式下的训练背景 RGB 颜色", mod, dpi_scale, true);
                        drawPropertyControl("bg_color", mod, lock_training_params, true,
                                            [&]() { ImGui::ColorEdit3("##ctrl", opt.bg_color.data()); },
                                            [&]() { opt.bg_color = def_opt.bg_color; });
                    }
                }
                if (opt.bg_mode == BgMode::Random || show_cond) {
                    bool_row("随机背景亮度匹配", "bg_match_luminance random",
                             opt.bg_match_luminance, def_opt.bg_match_luminance,
                             "按各相机图像平均亮度加权随机背景", true);
                }
                if (opt.bg_mode == BgMode::Image || show_cond) {
                    const bool mod = (opt.bg_image_path != def_opt.bg_image_path);
                    if (matchFilter("背景图像路径", "bg_image_path image", query, only_modified_, mod)) {
                        any_rendered = true;
                        drawPropertyLabel("背景图像路径", "图像背景模式使用的 RGB 背景图片路径", mod, dpi_scale, true);
                        drawPropertyControl(
                            "bg_image_path", mod, lock_training_params, true,
                            [&]() {
                                std::string buf = geosun::splat::core::path_to_utf8(opt.bg_image_path);
                                buf.resize(std::max<size_t>(buf.size() + 64, 512), '\0');
                                const float bw = 30.0f * dpi_scale;
                                ImGui::SetNextItemWidth(std::max(32.0f, ImGui::GetContentRegionAvail().x - bw - st.ItemSpacing.x));
                                if (ImGui::InputTextWithHint("##ctrl", "选择 RGB 背景图片...", buf.data(), buf.size()))
                                    opt.bg_image_path = geosun::splat::core::utf8_to_path(buf.c_str());
                                ImGui::SameLine();
                                if (ImGui::Button("...##pick_bg", ImVec2(bw, 0.0f)) && callbacks.on_pick_bg_image) {
                                    if (auto p = callbacks.on_pick_bg_image(); !p.empty())
                                        opt.bg_image_path = std::move(p);
                                }
                            },
                            [&]() { opt.bg_image_path = def_opt.bg_image_path; });
                    }
                }
                if (opt.bg_mode == BgMode::Skybox || show_cond) {
                    float_row("天空零空间正则", "sky_nullspace_reg",
                              opt.sky_nullspace_reg, def_opt.sky_nullspace_reg,
                              0.001f, 0.0f, 10.0f, "%.4f", "约束天空球与前景高斯之间的正交分离", true, true);
                }
                bool_row("合并导出背景", "export_background", opt.export_background, def_opt.export_background,
                         "存在非黑天空背景时，将天空穹顶壳与前景合并导出");
                bool_row("校准修正", "calibration_correction", opt.calibration_correction, def_opt.calibration_correction,
                         "训练中联合微调相机畸变/校准残差位移场");

                // Appearance mutual-exclusion combo
                {
                    const bool mod = (appearanceModeIndex(opt) != appearanceModeIndex(def_opt));
                    if (matchFilter("外观校正模式", "use_exposure_correction use_ppisp use_bilateral_grid ppisp", query, only_modified_, mod)) {
                        any_rendered = true;
                        drawPropertyLabel("外观校正模式", "逐图曝光与色彩残差校正方式 (互斥组合)", mod, dpi_scale);
                        drawPropertyControl(
                            "appearance_mode", mod, lock_training_params, true,
                            [&]() {
                                constexpr const char* kAppModes[] = {
                                    "关闭", "联合曝光校正 (推荐)", "独立 PPISP", "独立双边网格", "PPISP + 双边网格"};
                                int idx = appearanceModeIndex(opt);
                                if (theme::combo("##ctrl", &idx, kAppModes, 5)) {
                                    opt.use_exposure_correction = (idx == 1);
                                    opt.use_ppisp = (idx == 2 || idx == 4);
                                    opt.use_bilateral_grid = (idx == 3 || idx == 4);
                                    render_settings.apply_ppisp = opt.ppisp_active();
                                    nav_dirty_out = true;
                                }
                            },
                            [&]() {
                                opt.use_exposure_correction = def_opt.use_exposure_correction;
                                opt.use_ppisp = def_opt.use_ppisp;
                                opt.use_bilateral_grid = def_opt.use_bilateral_grid;
                                render_settings.apply_ppisp = opt.ppisp_active();
                                nav_dirty_out = true;
                            });
                    }
                }
                if (opt.use_exposure_correction || show_cond) {
                    int_row("曝光网格起始步", "exposure_correction_grid_start_iter",
                            opt.exposure_correction_grid_start_iter, def_opt.exposure_correction_grid_start_iter,
                            50.0f, -1, 100000, "开始启用空间曝光残差网格的迭代步 (-1 为禁用)", true);
                }
                if (opt.ppisp_active() || show_cond) {
                    if (opt.use_exposure_correction || show_cond) {
                        float_row("PPISP AdaGrad LR", "ppisp_adagrad_lr",
                                  opt.ppisp_adagrad_lr, def_opt.ppisp_adagrad_lr,
                                  0.005f, 0.0f, 10.0f, "%.4f", "联合曝光校正模式下的 PPISP AdaGrad 学习率", true, true);
                    }
                    if (!opt.use_exposure_correction || show_cond) {
                        float_row("PPISP LR", "ppisp_lr", opt.ppisp_lr, def_opt.ppisp_lr,
                                  0.0005f, 0.0f, 1.0f, "%.5f", "PPISP 外观校正模块学习率", true, true);
                    }
                    float_row("PPISP 正则", "ppisp_reg_weight", opt.ppisp_reg_weight, def_opt.ppisp_reg_weight,
                              0.0005f, 0.0f, 10.0f, "%.5f", "防止外观校正过度漂移的正则权重", true, true);
                    int_row("PPISP 预热步", "ppisp_warmup_steps", opt.ppisp_warmup_steps, def_opt.ppisp_warmup_steps,
                            50.0f, 0, 50000, "开启 PPISP 优化前的预热迭代步数", true);
                    bool_row("EXIF 初始曝光", "ppisp_exposure_from_exif",
                             opt.ppisp_exposure_from_exif, def_opt.ppisp_exposure_from_exif,
                             "从照片 EXIF 元数据初始化曝光参数", true);
                    {
                        const bool mod = (opt.ppisp_holdout_appearance != def_opt.ppisp_holdout_appearance);
                        if (matchFilter("验证集外观策略", "ppisp_holdout_appearance", query, only_modified_, mod)) {
                            any_rendered = true;
                            drawPropertyLabel("验证集外观策略", "评估验证视角时如何选择 PPISP 外观参数", mod, dpi_scale, true);
                            drawPropertyControl(
                                "ppisp_holdout", mod, lock_training_params, true,
                                [&]() {
                                    constexpr const char* kHoldout[] = {"均值 (mean)", "最近视角 (nearest)"};
                                    int idx = std::clamp(static_cast<int>(opt.ppisp_holdout_appearance), 0, 1);
                                    if (theme::combo("##ctrl", &idx, kHoldout, 2))
                                        opt.ppisp_holdout_appearance = static_cast<PPISPHoldoutAppearance>(idx);
                                },
                                [&]() { opt.ppisp_holdout_appearance = def_opt.ppisp_holdout_appearance; });
                        }
                    }
                }
                if (opt.bilateral_grid_active() || show_cond) {
                    if (opt.use_exposure_correction || show_cond) {
                        float_row("双边网格 AdaGrad LR", "bilateral_grid_adagrad_lr",
                                  opt.bilateral_grid_adagrad_lr, def_opt.bilateral_grid_adagrad_lr,
                                  0.005f, 0.0f, 10.0f, "%.4f", "联合曝光校正模式下的双边网格 AdaGrad 学习率", true, true);
                    }
                    if (!opt.use_exposure_correction || show_cond) {
                        float_row("双边网格 LR", "bilateral_grid_lr", opt.bilateral_grid_lr, def_opt.bilateral_grid_lr,
                                  0.0005f, 0.0f, 1.0f, "%.5f", "双边网格学习率", true, true);
                    }
                    float_row("TV 损失权重", "tv_loss_weight", opt.tv_loss_weight, def_opt.tv_loss_weight,
                              0.25f, 0.0f, 100.0f, "%.2f", "双边网格总变差 (Total Variation) 平滑权重", true);
                    const bool dmod = opt.bilateral_grid_X != def_opt.bilateral_grid_X ||
                                      opt.bilateral_grid_Y != def_opt.bilateral_grid_Y ||
                                      opt.bilateral_grid_W != def_opt.bilateral_grid_W;
                    if (matchFilter("网格尺寸 (X/Y/W)", "bilateral_grid_x bilateral_grid_y bilateral_grid_w", query, only_modified_, dmod)) {
                        any_rendered = true;
                        drawPropertyLabel("网格尺寸 (X/Y/W)", "空间网格分辨率 (X, Y) 与引导亮度维度 (W)", dmod, dpi_scale, true);
                        drawPropertyControl(
                            "bilateral_dims", dmod, lock_training_params, true,
                            [&]() {
                                int dims[3] = {opt.bilateral_grid_X, opt.bilateral_grid_Y, opt.bilateral_grid_W};
                                if (ImGui::DragInt3("##ctrl", dims, 0.5f, 1, 128)) {
                                    opt.bilateral_grid_X = std::max(1, dims[0]);
                                    opt.bilateral_grid_Y = std::max(1, dims[1]);
                                    opt.bilateral_grid_W = std::max(1, dims[2]);
                                }
                            },
                            [&]() {
                                opt.bilateral_grid_X = def_opt.bilateral_grid_X;
                                opt.bilateral_grid_Y = def_opt.bilateral_grid_Y;
                                opt.bilateral_grid_W = def_opt.bilateral_grid_W;
                            });
                    }
                }

                // Spherical Beta specular lobes
                {
                    const bool mod = (opt.sb_lobes != def_opt.sb_lobes);
                    if (matchFilter("SB 高光瓣数", "sb_lobes", query, only_modified_, mod)) {
                        any_rendered = true;
                        drawPropertyLabel("SB 高光瓣数", "Spherical Beta 视角高光瓣数 (0 为关闭，上限 8)", mod, dpi_scale);
                        drawPropertyControl(
                            "sb_lobes", mod, lock_training_params, true,
                            [&]() {
                                if (ImGui::SliderInt("##ctrl", &opt.sb_lobes, 0, 8))
                                    render_settings.enable_sb = (opt.sb_lobes > 0);
                            },
                            [&]() {
                                opt.sb_lobes = def_opt.sb_lobes;
                                render_settings.enable_sb = (opt.sb_lobes > 0);
                            });
                    }
                }
                if (opt.sb_lobes > 0 || show_cond) {
                    float_row("SB 学习率", "sb_params_lr", opt.sb_params_lr, def_opt.sb_params_lr,
                              0.0005f, 0.0f, 1.0f, "%.5f", "Spherical Beta 高光反射参数学习率", true, true);
                    float_row("SB 颜色正则", "sb_color_reg", opt.sb_color_reg, def_opt.sb_color_reg,
                              0.0005f, 0.0f, 10.0f, "%.5f", "SB 高光分量颜色正则权重", true, true);
                    float_row("SB 色度正则", "sb_chroma_reg", opt.sb_chroma_reg, def_opt.sb_chroma_reg,
                              0.0005f, 0.0f, 10.0f, "%.5f", "抑制 SB 波瓣 RGB 通道分化的消色差惩罚权重", true, true);
                    slider_float_row("SB 最小 Beta", "sb_min_beta", opt.sb_min_beta, def_opt.sb_min_beta,
                                     -4.0f, 4.0f, "%.2f", "Spherical Beta 瓣宽最小下限", true);
                    int_row("SB 启用步数", "sb_start_iter", opt.sb_start_iter, def_opt.sb_start_iter,
                            50.0f, 0, 100000, "激活 Spherical Beta 高光分支的起始步", true);
                    bool_row("导出剔除 SB", "sb_strip_on_export", opt.sb_strip_on_export, def_opt.sb_strip_on_export,
                             "导出标准 PLY/SOG 时剔除 SB 扩展属性", true);
                }
                ImGui::EndTable();
            }
        }

        // =====================================================================
        // Page 3: Density (MRNF) & ROI CropBox
        // =====================================================================
        if (show_page(LabParamPage::DensityRoi)) {
            if (searching)
                drawSubHeader("密度生长与 ROI 裁切", any_rendered);
            if (beginPropertyTable("##TblDensityRoi")) {
                size_row("开始加密步", "start_refine", opt.start_refine, def_opt.start_refine, 50.0f, 0, 300000, "开始执行 MRNF 加密的迭代步");
                size_row("增长终止步", "grow_until_iter", opt.grow_until_iter, def_opt.grow_until_iter, 200.0f, 0, 300000, "MRNF 停止增加高斯数量的目标步数");
                size_row("结束加密步", "stop_refine", opt.stop_refine, def_opt.stop_refine, 200.0f, 0, 300000, "停止全部致密化的迭代步");
                size_row("加密频率", "refine_every", opt.refine_every, def_opt.refine_every, 10.0f, 10, 10000, "每隔多少步执行一次加密与剪枝");
                {
                    const bool mod = floatDiff(opt.grow_fraction, def_opt.grow_fraction);
                    if (matchFilter("MRNF 增长率", "grow_fraction", query, only_modified_, mod)) {
                        any_rendered = true;
                        drawPropertyLabel("MRNF 增长率", "每次加密新增高斯点的比例 (勾选自动按 max_cap 推算)", mod, dpi_scale);
                        drawPropertyControl(
                            "grow_fraction", mod, lock_training_params, true,
                            [&]() {
                                drawAutoFloat(opt.grow_fraction, OptParams::auto_mrnf_grow_fraction(opt.max_cap),
                                              0.0758f, "自动 (~%.4f)", [&]() {
                                                  ImGui::SliderFloat("##ctrl", &opt.grow_fraction, 0.01f, 0.25f, "%.3f");
                                              });
                            },
                            [&]() { opt.grow_fraction = def_opt.grow_fraction; });
                    }
                }
                float_row("最小透明度", "min_opacity", opt.min_opacity, def_opt.min_opacity,
                          0.001f, 0.0f, 1.0f, "%.4f", "低于此不透明度的高斯将被剪枝剔除", false, true);
                slider_float_row("初始透明度", "init_opacity", opt.init_opacity, def_opt.init_opacity,
                                 0.01f, 0.99f, "%.2f", "新建高斯点的初始不透明度");
                float_row("初始尺度", "init_scaling", opt.init_scaling, def_opt.init_scaling,
                          0.01f, 0.001f, 10.0f, "%.3f", "新建高斯点的初始尺度缩放倍率", false, true);
                size_row("Morton 重排", "morton_reorder_interval", opt.morton_reorder_interval, def_opt.morton_reorder_interval,
                         100.0f, 0, 50000, "按空间 Morton 码重排显存顺序的步数间隔 (0 关闭)");
                float_row("透明度衰减", "opacity_decay", opt.opacity_decay, def_opt.opacity_decay,
                          0.0005f, 0.0f, 0.5f, "%.5f", "每步对不透明度施加的微小衰减率", false, true);
                bool_row("仅衰减可见点", "opacity_decay_rendered_only",
                         opt.opacity_decay_rendered_only, def_opt.opacity_decay_rendered_only,
                         "仅对当前视角可见的高斯应用透明度衰减", true);
                float_row("尺度衰减", "scale_decay", opt.scale_decay, def_opt.scale_decay,
                          0.0005f, 0.0f, 0.5f, "%.5f", "每步对高斯尺度施加的正则衰减率", false, true);
                float_row("位置噪声权重", "means_noise_weight", opt.means_noise_weight, def_opt.means_noise_weight,
                          1.0f, 0.0f, 1000.0f, "%.1f", "MRNF 探索性位置扰动噪声强度");
                slider_float_row("边界百分位", "bounds_percentile", opt.bounds_percentile, def_opt.bounds_percentile,
                                 0.5f, 1.0f, "%.2f", "估计场景有效范围时保留的相机/点云百分位");
                bool_row("使用误差图", "use_error_map", opt.use_error_map, def_opt.use_error_map,
                         "利用像素重建误差图引导加密采样");
                if (opt.use_error_map || show_cond) {
                    const bool mod = (opt.densify_error_map != def_opt.densify_error_map);
                    if (matchFilter("误差图类型", "densify_error_map", query, only_modified_, mod)) {
                        any_rendered = true;
                        drawPropertyLabel("误差图类型", "误差引导加密使用的 SSIM 指标形式", mod, dpi_scale, true);
                        drawPropertyControl(
                            "densify_error_map", mod, lock_training_params, true,
                            [&]() {
                                constexpr const char* kMaps[] = {"SSIM (ssim)", "SSIM-CS (ssim_cs)"};
                                int idx = std::clamp(static_cast<int>(opt.densify_error_map), 0, 1);
                                if (theme::combo("##ctrl", &idx, kMaps, 2))
                                    opt.densify_error_map = static_cast<DensifyErrorMap>(idx);
                            },
                            [&]() { opt.densify_error_map = def_opt.densify_error_map; });
                    }
                }
                bool_row("使用边缘图", "use_edge_map", opt.use_edge_map, def_opt.use_edge_map,
                         "利用图像梯度边缘引导加密采样");
                bool_row("增长交换", "growth_exchange", opt.growth_exchange, def_opt.growth_exchange,
                         "达到点数上限后置换低贡献高斯以维持加密增长");
                slider_float_row("结构加密权重", "densify_structure_weight", opt.densify_structure_weight, def_opt.densify_structure_weight,
                                 0.0f, 4.0f, "%.2f", "高频结构梯度引导加密采样的权重");

                bool_row("裁剪框训练", "crop_to_cropbox cropbox", opt.crop_to_cropbox, def_opt.crop_to_cropbox,
                         "训练完成时移除 CropBox 外部高斯");
                slider_float_row("框外 LR 缩放", "cropbox_lr_scale", opt.cropbox_lr_scale, def_opt.cropbox_lr_scale,
                                 0.0f, 1.0f, "%.2f", "CropBox 外部高斯学习率缩放因子");
                slider_float_row("框外 Loss 权重", "cropbox_loss_weight", opt.cropbox_loss_weight, def_opt.cropbox_loss_weight,
                                 0.0f, 1.0f, "%.2f", "CropBox 外部像素的损失权重比例");
                slider_float_row("框内增长比例", "cropbox_growth_inside", opt.cropbox_growth_inside, def_opt.cropbox_growth_inside,
                                 0.0f, 1.0f, "%.2f", "优先在 CropBox 内分配的新增高斯比例 (0 为自动)");
                ImGui::EndTable();
            }
        }

        // =====================================================================
        // Page 4: Loss, Regularization & Learning Rates
        // =====================================================================
        if (show_page(LabParamPage::LossOptim)) {
            if (searching)
                drawSubHeader("损失与优化学习率", any_rendered);
            if (beginPropertyTable("##TblLossOptim")) {
                slider_float_row("DSSIM 权重", "lambda_dssim", opt.lambda_dssim, def_opt.lambda_dssim,
                                 0.0f, 1.0f, "%.2f", "结构相似性损失在总损失中的权重");
                slider_float_row("过曝忽略阈值", "loss_saturation_threshold",
                                 opt.loss_saturation_threshold, def_opt.loss_saturation_threshold,
                                 0.0f, 1.0f, "%.2f", "高于该亮度的过曝像素不计入重建损失 (0 关闭)");
                slider_float_row("梯度损失权重", "gradient_loss_weight",
                                 opt.gradient_loss_weight, def_opt.gradient_loss_weight,
                                 0.0f, 8.0f, "%.2f", "高频图像梯度一致性损失权重");
                slider_float_row("细结构权重", "thin_structure_weight",
                                 opt.thin_structure_weight, def_opt.thin_structure_weight,
                                 0.0f, 4.0f, "%.2f", "强化线缆/栏杆等细长结构的保留权重");
                slider_float_row("色彩方差权重", "color_variance_weight",
                                 opt.color_variance_weight, def_opt.color_variance_weight,
                                 0.0f, 8.0f, "%.3f", "SteadySplats 色彩方差惩罚权重 (0 关闭)");
                if (opt.color_variance_weight > 0.0f || show_cond) {
                    size_row("色彩方差预热步", "color_variance_warmup_iters",
                             opt.color_variance_warmup_iters, def_opt.color_variance_warmup_iters,
                             50.0f, 0, 100000, "启用色彩方差约束前的预热迭代步数", true);
                }
                float_row("透明度正则", "opacity_reg", opt.opacity_reg, def_opt.opacity_reg,
                          0.001f, 0.0f, 10.0f, "%.4f", "抑制低贡献透明飘浮物的 L1 正则权重", false, true);
                float_row("尺度正则", "scale_reg", opt.scale_reg, def_opt.scale_reg,
                          0.001f, 0.0f, 10.0f, "%.4f", "抑制过大针状/面片高斯的尺度惩罚权重", false, true);
                float_row("尺度衰减幂", "scale_reg_decay_power", opt.scale_reg_decay_power, def_opt.scale_reg_decay_power,
                          0.1f, -1.0f, 5.0f, "%.2f", "尺度正则随训练进度的衰减幂次", false, true);
                float_row("有效秩正则", "erank_reg", opt.erank_reg, def_opt.erank_reg,
                          0.001f, 0.0f, 10.0f, "%.4f", "鼓励高斯呈现贴合表面的扁平各向异性", false, true);
                float_row("DC 颜色正则", "dc_reg", opt.dc_reg, def_opt.dc_reg,
                          0.001f, 0.0f, 10.0f, "%.4f", "球谐零阶直流颜色分量的正则约束", false, true);
                slider_float_row("最大屏幕占比", "max_screen_share", opt.max_screen_share, def_opt.max_screen_share,
                                 0.0f, 1.0f, "%.2f", "单个高斯允许覆盖的最大屏幕比例阈值");
                float_row("屏幕占比惩罚", "screen_share_penalty", opt.screen_share_penalty, def_opt.screen_share_penalty,
                          0.1f, 0.0f, 100.0f, "%.2f", "超出最大屏幕占比时的惩罚权重", false, true);
                bool_row("MIP 滤波", "mip_filter", opt.mip_filter, def_opt.mip_filter,
                         "启用抗锯齿 Mip-Splatting 滤波", false, [&]() {
                             render_settings.mip_filter = opt.mip_filter;
                             nav_dirty_out = true;
                         });

                float_row("位置学习率", "means_lr", opt.means_lr, def_opt.means_lr,
                          1e-6f, 0.0f, 1.0f, "%.2e", "高斯中心点坐标初始学习率", false, true);
                float_row("末期位置 LR", "means_lr_end", opt.means_lr_end, def_opt.means_lr_end,
                          1e-7f, 0.0f, 1.0f, "%.2e", "训练结束时位置学习率退火目标值", false, true);
                float_row("射线深度 LR", "ray_depth_lr", opt.ray_depth_lr, def_opt.ray_depth_lr,
                          0.001f, 0.0f, 1.0f, "%.4f", "沿相机射线方向的位置学习率", false, true);
                {
                    const bool mod = floatDiff(opt.shs_lr, def_opt.shs_lr);
                    if (matchFilter("SH 学习率", "shs_lr", query, only_modified_, mod)) {
                        any_rendered = true;
                        drawPropertyLabel("SH 学习率", "球谐颜色系数学习率 (勾选自动按 max_cap 缩放)", mod, dpi_scale);
                        drawPropertyControl(
                            "shs_lr", mod, lock_training_params, true,
                            [&]() {
                                drawAutoFloat(opt.shs_lr, OptParams::auto_mrnf_shs_lr(opt.max_cap),
                                              0.0025f, "自动 (~%.5f)", [&]() {
                                                  if (ImGui::InputFloat("##ctrl", &opt.shs_lr, 0.0f, 0.0f, "%.5f"))
                                                      opt.shs_lr = std::max(0.0f, opt.shs_lr);
                                              });
                            },
                            [&]() { opt.shs_lr = def_opt.shs_lr; });
                    }
                }
                float_row("透明度 LR", "opacity_lr", opt.opacity_lr, def_opt.opacity_lr,
                          0.001f, 0.0f, 1.0f, "%.5f", "高斯不透明度参数学习率", false, true);
                float_row("尺度学习率", "scaling_lr", opt.scaling_lr, def_opt.scaling_lr,
                          0.0005f, 0.0f, 1.0f, "%.5f", "高斯三轴尺度的初始学习率", false, true);
                float_row("末期尺度 LR", "scaling_lr_end", opt.scaling_lr_end, def_opt.scaling_lr_end,
                          0.0005f, 0.0f, 1.0f, "%.5f", "训练末期高斯尺度学习率退火目标", false, true);
                float_row("旋转 LR", "rotation_lr", opt.rotation_lr, def_opt.rotation_lr,
                          0.0001f, 0.0f, 1.0f, "%.5f", "高斯四元数旋转学习率", false, true);
                float_row("后期 LR 退火", "late_lr_anneal", opt.late_lr_anneal, def_opt.late_lr_anneal,
                          0.01f, 0.01f, 1.0f, "%.3f", "训练后期全局学习率衰减系数", false, true);
                ImGui::EndTable();
            }
        }

        ImGui::EndDisabled();

        if (searching && !any_rendered) {
            ImGui::Spacing();
            ImGui::TextColored(theme::colors::kTextMuted, "%s",
                               only_modified_ && query.empty()
                                   ? "当前所有参数均为默认值。"
                                   : "未找到匹配的参数。");
            if (ImGui::SmallButton("清除筛选")) {
                search_buf_[0] = '\0';
                only_modified_ = false;
            }
        }
        return false;
    }

    bool ParamsPanel::drawViewportParams(
        RenderSettings& render_settings,
        NavCamera& nav,
        ViewportBridge& viewport_bridge,
        app::TrainingSession& session,
        const std::vector<CameraEntry>& cams,
        bool has_splats,
        bool has_initial_point_cloud,
        bool has_skybox,
        bool has_ppisp,
        bool has_cropbox,
        bool& show_gizmo,
        bool& show_hud,
        bool& pause_viewport_during_training,
        float dpi_scale,
        bool& nav_dirty_out,
        bool hide_outliner_overlays) {
        const RenderSettings vp_defaults{};
        bool changed = false;
        bool reset_viewport = false;

        // Camera quick actions
        const float avail_w = ImGui::GetContentRegionAvail().x;
        const float half_w = (avail_w - ImGui::GetStyle().ItemSpacing.x) * 0.5f;
        if (theme::iconTextButton("重置主视角##VpHome", theme::IconType::Home, ImVec2(half_w, 0.0f))) {
            nav.resetHome(render_settings.vfov_deg);
            nav_dirty_out = true;
            reset_viewport = true;
        }
        ImGui::SameLine();
        if (theme::iconTextButton("重新框选##VpReframe", theme::IconType::Locate, ImVec2(half_w, 0.0f))) {
            viewport_bridge.reframeContent(session, nav);
            nav_dirty_out = true;
            reset_viewport = true;
        }

        if (beginPropertyTable("##TblVpCam")) {
            if (viewport_bridge.usesStandaloneWorldUp(session)) {
                constexpr const char* kUpLabels[] = {
                    "+Z (LAS 默认)", "-Y (COLMAP)", "+Y", "+X", "-X", "-Z"};
                constexpr glm::vec3 kUpDirs[] = {
                    {0, 0, 1}, {0, -1, 0}, {0, 1, 0}, {1, 0, 0}, {-1, 0, 0}, {0, 0, -1}};
                int up_idx = 0;
                const auto cur_up = viewport_bridge.standaloneWorldUp();
                for (int i = 0; i < 6; ++i) {
                    if (cur_up == kUpDirs[i]) {
                        up_idx = i;
                        break;
                    }
                }
                drawPropertyLabel("朝上方向", "独立模型坐标系重力朝上轴向", up_idx != 0, dpi_scale);
                drawPropertyControl(
                    "world_up", up_idx != 0, false, true,
                    [&]() {
                        if (theme::combo("##ctrl", &up_idx, kUpLabels, 6)) {
                            viewport_bridge.setStandaloneWorldUp(kUpDirs[up_idx], nav);
                            changed = true;
                        }
                    },
                    [&]() {
                        viewport_bridge.setStandaloneWorldUp(kUpDirs[0], nav);
                        changed = true;
                    });
            }

            float spd = nav.speed();
            drawPropertyLabel("漫游速度", "WASD/QE 键盘漫游移动速度 (m/s)", false, dpi_scale);
            drawPropertyControl(
                "move_speed", false, false, true,
                [&]() {
                    if (ImGui::SliderFloat("##ctrl", &spd, 0.1f, 80.0f, "%.2f m/s", ImGuiSliderFlags_Logarithmic))
                        nav.setMoveSpeed(spd);
                },
                []() {});
            ImGui::EndTable();
        }

        const glm::vec3 pos = nav.position();
        const float dist = nav.orbitDistance();
        ImGui::PushFont(nullptr, theme::kFontSizeSmall);
        ImGui::TextColored(theme::colors::kTextMuted,
                           "位置 (%.2f, %.2f, %.2f) · 视距 %.2f m", pos.x, pos.y, pos.z, dist);
        ImGui::PopFont();

        drawSubHeader("显示与镜头投影", true);
        if (beginPropertyTable("##TblVpDisp")) {
            constexpr const char* kModes[] = {"RGB 渲染", "深度伪彩", "表面法线", "Alpha 透明", "3D 点云", "椭圆环 (Rings)"};
            int mode_idx = std::clamp(static_cast<int>(render_settings.display_mode), 0, 5);
            drawPropertyLabel("显示模式", "切换 3D 视口渲染通道 (快捷键 1~6)", mode_idx != 0, dpi_scale);
            drawPropertyControl(
                "disp_mode", mode_idx != 0, false, true,
                [&]() {
                    if (theme::combo("##ctrl", &mode_idx, kModes, 6)) {
                        render_settings.display_mode = static_cast<DisplayMode>(mode_idx);
                        changed = true;
                    }
                },
                [&]() {
                    render_settings.display_mode = vp_defaults.display_mode;
                    changed = true;
                });

            constexpr const char* kLenses[] = {"透视 (Pinhole)", "匹配原相机", "鱼眼 (Fisheye)", "360° 全景 (Equirect)"};
            int lens_idx = std::clamp(static_cast<int>(render_settings.lens_mode), 0, 3);
            drawPropertyLabel("视口镜头", "透视针孔 / 匹配原相机 / 鱼眼 / 360° 等距柱状全景", lens_idx != 0, dpi_scale);
            drawPropertyControl(
                "lens_mode", lens_idx != 0, false, true,
                [&]() {
                    if (theme::combo("##ctrl", &lens_idx, kLenses, 4)) {
                        render_settings.lens_mode = static_cast<ViewportLensMode>(lens_idx);
                        changed = true;
                    }
                },
                [&]() {
                    render_settings.lens_mode = vp_defaults.lens_mode;
                    changed = true;
                });

            if (render_settings.lens_mode == ViewportLensMode::Fisheye) {
                const bool ff_mod = floatDiff(render_settings.fisheye_fov_deg, vp_defaults.fisheye_fov_deg);
                drawPropertyLabel("鱼眼视场角", "自由鱼眼模式下的水平视场角 (60°~300°)", ff_mod, dpi_scale);
                drawPropertyControl(
                    "fisheye_fov", ff_mod, false, true,
                    [&]() {
                        if (ImGui::SliderFloat("##ctrl", &render_settings.fisheye_fov_deg, 60.0f, 300.0f, "%.0f°"))
                            changed = true;
                    },
                    [&]() {
                        render_settings.fisheye_fov_deg = vp_defaults.fisheye_fov_deg;
                        changed = true;
                    });
            } else if (render_settings.lens_mode != ViewportLensMode::Equirectangular) {
                const bool vf_mod = floatDiff(render_settings.vfov_deg, vp_defaults.vfov_deg);
                drawPropertyLabel("垂直视场角", "透视投影下的垂直视场角 (20°~120°)", vf_mod, dpi_scale);
                drawPropertyControl(
                    "vfov", vf_mod, false, true,
                    [&]() {
                        if (ImGui::SliderFloat("##ctrl", &render_settings.vfov_deg, 20.0f, 120.0f, "%.0f°"))
                            changed = true;
                    },
                    [&]() {
                        render_settings.vfov_deg = vp_defaults.vfov_deg;
                        changed = true;
                    });
            }

            if (render_settings.display_mode == DisplayMode::Depth) {
                const bool dn_mod = floatDiff(render_settings.depth_near, vp_defaults.depth_near);
                drawPropertyLabel("深度近裁剪 (m)", nullptr, dn_mod, dpi_scale);
                drawPropertyControl(
                    "dnear", dn_mod, false, true,
                    [&]() {
                        if (ImGui::DragFloat("##ctrl", &render_settings.depth_near, 0.05f, 0.01f, 50.0f, "%.2f")) {
                            render_settings.depth_far = std::max(render_settings.depth_far, render_settings.depth_near + 0.1f);
                            changed = true;
                        }
                    },
                    [&]() {
                        render_settings.depth_near = vp_defaults.depth_near;
                        changed = true;
                    });

                const bool df_mod = floatDiff(render_settings.depth_far, vp_defaults.depth_far);
                drawPropertyLabel("深度远裁剪 (m)", nullptr, df_mod, dpi_scale);
                drawPropertyControl(
                    "dfar", df_mod, false, true,
                    [&]() {
                        if (ImGui::DragFloat("##ctrl", &render_settings.depth_far, 0.5f, 0.2f, 500.0f, "%.1f")) {
                            render_settings.depth_far = std::max(render_settings.depth_far, render_settings.depth_near + 0.1f);
                            changed = true;
                        }
                    },
                    [&]() {
                        render_settings.depth_far = vp_defaults.depth_far;
                        changed = true;
                    });
            } else if (render_settings.display_mode == DisplayMode::Rings) {
                const bool rw_mod = floatDiff(render_settings.ring_width, vp_defaults.ring_width);
                drawPropertyLabel("环宽度", "环模式下椭圆轮廓线的相对厚度", rw_mod, dpi_scale);
                drawPropertyControl(
                    "ring_width", rw_mod, false, true,
                    [&]() {
                        if (ImGui::SliderFloat("##ctrl", &render_settings.ring_width, 0.01f, 0.30f, "%.2f"))
                            changed = true;
                    },
                    [&]() {
                        render_settings.ring_width = vp_defaults.ring_width;
                        changed = true;
                    });
            } else if (render_settings.display_mode == DisplayMode::PointCloud) {
                if (has_splats && has_initial_point_cloud) {
                    constexpr const char* kSrcs[] = {"高斯中心", "初始点云 (SfM/LAS)"};
                    int src_idx = std::clamp(static_cast<int>(render_settings.point_cloud_source), 0, 1);
                    drawPropertyLabel("点云来源", nullptr, src_idx != 0, dpi_scale);
                    drawPropertyControl(
                        "pc_src", src_idx != 0, false, true,
                        [&]() {
                            if (theme::combo("##ctrl", &src_idx, kSrcs, 2)) {
                                render_settings.point_cloud_source = static_cast<PointCloudSource>(src_idx);
                                changed = true;
                            }
                        },
                        [&]() {
                            render_settings.point_cloud_source = vp_defaults.point_cloud_source;
                            changed = true;
                        });
                }
                const bool pr_mod = (render_settings.point_radius != vp_defaults.point_radius);
                drawPropertyLabel("点像素半径", nullptr, pr_mod, dpi_scale);
                drawPropertyControl(
                    "pc_rad", pr_mod, false, true,
                    [&]() {
                        constexpr const char* kRadOpts[] = {"0", "1", "2", "3"};
                        render_settings.point_radius = std::clamp(render_settings.point_radius, 0, 3);
                        if (theme::segmentedToggle("##ctrl", kRadOpts, 4, &render_settings.point_radius,
                                                   0.0f, nullptr, nullptr, ImGui::GetContentRegionAvail().x))
                            changed = true;
                    },
                    [&]() {
                        render_settings.point_radius = vp_defaults.point_radius;
                        changed = true;
                    });
            }

            const bool sm_mod = floatDiff(render_settings.scaling_modifier, vp_defaults.scaling_modifier);
            drawPropertyLabel("高斯缩放", "预览时临时缩放所有高斯椭球大小 (0.1~1.5)", sm_mod, dpi_scale);
            drawPropertyControl(
                "scaling_modifier", sm_mod, false, true,
                [&]() {
                    if (ImGui::SliderFloat("##ctrl", &render_settings.scaling_modifier, 0.1f, 1.5f, "%.2f"))
                        changed = true;
                },
                [&]() {
                    render_settings.scaling_modifier = vp_defaults.scaling_modifier;
                    changed = true;
                });

            if (!has_skybox || !render_settings.show_skybox) {
                drawPropertyLabel("纯色背景", "纯色背景模式下的 3D 视口底色", false, dpi_scale);
                drawPropertyControl(
                    "bg_rgb", false, false, true,
                    [&]() {
                        if (ImGui::ColorEdit3("##ctrl", render_settings.bg_rgb.data()))
                            changed = true;
                    },
                    []() {});
            }
            ImGui::EndTable();
        }

        drawSubHeader(hide_outliner_overlays ? "着色与预览开关" : "着色与叠层开关", true);
        if (beginPropertyTable("##TblVpOverlay")) {
            auto toggle_row = [&](const char* lbl, const char* tid, bool& val, bool mark_change, const char* help = nullptr) {
                drawPropertyLabel(lbl, help, false, dpi_scale);
                drawPropertyControl(tid, false, false, false, [&]() {
                    if (theme::toggleSwitch("##ctrl", &val) && mark_change)
                        changed = true;
                }, []() {});
            };
            if (!session.params().dataset.data_path.empty() || session.hasTrainer()) {
                toggle_row("训练暂停自动预览", "vp_pause_prev", pause_viewport_during_training, false,
                           "暂停训练期间的自动视口刷新（仍可手动拖动），大场景下可避免拖慢训练");
            }
            if (has_skybox)
                toggle_row("天空盒背景", "vp_sky", render_settings.show_skybox, true);
            if (has_splats) {
                toggle_row("SB 镜面高光", "vp_sb", render_settings.enable_sb, true);
                toggle_row("视口 MIP 滤波", "vp_mip", render_settings.mip_filter, true);
            }
            if (has_ppisp)
                toggle_row("实时 PPISP", "vp_ppisp", render_settings.apply_ppisp, true);
            if (!hide_outliner_overlays) {
                if (!cams.empty())
                    toggle_row("相机视锥线框", "vp_frust", render_settings.show_frustums, true);
                if (has_cropbox)
                    toggle_row("ROI 裁切盒线框", "vp_cb", render_settings.show_cropbox, true);
                toggle_row("3D 坐标轴 Gizmo", "vp_gizmo", show_gizmo, false);
                toggle_row("视口性能 HUD", "vp_hud", show_hud, false);
            }
            ImGui::EndTable();
        }

        ImGui::Spacing();
        if (theme::ghostIconTextButton("恢复默认视口设置##ResetVp", theme::IconType::Reset, ImVec2(avail_w, 0.0f))) {
            render_settings = RenderSettings{};
            show_gizmo = true;
            show_hud = true;
            reset_viewport = true;
            changed = true;
        }

        if (changed)
            nav_dirty_out = true;
        return reset_viewport;
    }

} // namespace geosun::splat::gui
