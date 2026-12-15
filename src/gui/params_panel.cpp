/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "params_panel.hpp"

#include "theme.hpp"

#include "app/runtime_context.hpp"
#include "core/path_utils.hpp"

#include <imgui.h>

#include <algorithm>
#include <cctype>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <format>
#include <sstream>
#include <string>
#include <string_view>

namespace lfs::gui {

    namespace {
        std::string toLower(std::string_view s) {
            std::string out(s);
            for (char& ch : out)
                ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
            return out;
        }

        bool matchesFilter(std::string_view query_lower, std::string_view label, std::string_view key) {
            if (query_lower.empty())
                return true;
            if (toLower(label).find(query_lower) != std::string::npos)
                return true;
            if (toLower(key).find(query_lower) != std::string::npos)
                return true;
            return false;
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

        size_t hashSteps(const std::vector<size_t>& steps) {
            size_t h = steps.size();
            for (size_t v : steps)
                h = h * 1315423911u ^ v;
            return h;
        }

        bool floatDiff(const float a, const float b) {
            return std::abs(a - b) > 1e-6f * std::max(1.0f, std::max(std::abs(a), std::abs(b)));
        }

        int appearanceModeIndex(const lfs::core::param::OptimizationParameters& opt) {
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

        template <typename DrawManualFn>
        void drawAutoFloat(
            const char* cb_id,
            const char* disp_id,
            float& val,
            const float auto_estimate,
            const float fallback_val,
            const char* auto_fmt,
            DrawManualFn&& draw_manual) {
            bool is_auto = (val < 0.0f);
            if (ImGui::Checkbox(cb_id, &is_auto)) {
                val = is_auto ? -1.0f : (auto_estimate > 0.0f ? auto_estimate : fallback_val);
            }
            ImGui::SameLine();
            if (is_auto) {
                char buf[64]{};
                std::snprintf(buf, sizeof(buf), auto_fmt, auto_estimate);
                ImGui::BeginDisabled();
                ImGui::SetNextItemWidth(-FLT_MIN);
                ImGui::InputText(disp_id, buf, sizeof(buf), ImGuiInputTextFlags_ReadOnly);
                ImGui::EndDisabled();
            } else {
                ImGui::SetNextItemWidth(-FLT_MIN);
                draw_manual();
            }
        }

        void drawAutoInt(
            const char* cb_id,
            const char* disp_id,
            const char* input_id,
            int& val,
            const char* auto_label,
            const int manual_default,
            const float speed,
            const int min_v,
            const int max_v) {
            bool is_auto = (val < 0);
            if (ImGui::Checkbox(cb_id, &is_auto)) {
                val = is_auto ? -1 : manual_default;
            }
            ImGui::SameLine();
            if (is_auto) {
                char buf[64]{};
                std::snprintf(buf, sizeof(buf), "%s", auto_label);
                ImGui::BeginDisabled();
                ImGui::SetNextItemWidth(-FLT_MIN);
                ImGui::InputText(disp_id, buf, sizeof(buf), ImGuiInputTextFlags_ReadOnly);
                ImGui::EndDisabled();
            } else {
                ImGui::SetNextItemWidth(-FLT_MIN);
                if (ImGui::DragInt(input_id, &val, speed, min_v, max_v))
                    val = std::clamp(val, min_v, max_v);
            }
        }

        void drawPathPicker(
            const char* input_id,
            const char* btn_id,
            const char* hint,
            std::filesystem::path& path,
            const std::function<std::filesystem::path()>& picker,
            const float dpi_scale) {
            std::string buf = lfs::core::path_to_utf8(path);
            buf.resize(std::max<size_t>(buf.size() + 64, 512), '\0');
            const float btn_w = 32.0f * dpi_scale;
            ImGui::SetNextItemWidth(-(btn_w + ImGui::GetStyle().ItemSpacing.x));
            if (ImGui::InputTextWithHint(input_id, hint, buf.data(), buf.size())) {
                path = lfs::core::utf8_to_path(buf.c_str());
            }
            ImGui::SameLine();
            if (ImGui::Button(btn_id, ImVec2(-FLT_MIN, 0.0f)) && picker) {
                if (auto p = picker(); !p.empty())
                    path = std::move(p);
            }
            if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayNormal)) {
                ImGui::SetTooltip("浏览选择文件");
            }
        }

        void drawNoticeBanner(const char* text, const ImVec4& accent_col, const ImU32 fill_col, const float dpi_scale) {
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

        struct SectionRowMeta {
            const char* label;
            const char* key;
            bool is_modified;
        };

        bool beginPropTable(const char* table_id) {
            if (!ImGui::BeginTable(table_id, 2, ImGuiTableFlags_SizingStretchProp | ImGuiTableFlags_NoSavedSettings))
                return false;
            ImGui::TableSetupColumn("Label", ImGuiTableColumnFlags_WidthStretch, 0.48f);
            ImGui::TableSetupColumn("Control", ImGuiTableColumnFlags_WidthStretch, 0.52f);
            return true;
        }

        template <typename DrawFn>
        void drawSimpleRow(
            const char* label, const char* tooltip, const float dpi_scale, DrawFn&& draw_widget) {
            ImGui::TableNextRow();
            ImGui::TableSetColumnIndex(0);
            ImGui::AlignTextToFramePadding();

            const ImVec2 cell_pos = ImGui::GetCursorScreenPos();
            const float cell_w = std::max(24.0f, ImGui::GetContentRegionAvail().x);
            const float fh = ImGui::GetFrameHeight();
            ImGui::PushID(label);
            ImGui::InvisibleButton("##RowHit", ImVec2(cell_w, fh));
            const bool label_hovered = ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled);
            const bool label_tip_hovered =
                ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort | ImGuiHoveredFlags_AllowWhenDisabled);
            ImGui::PopID();

            ImDrawList* dl = ImGui::GetWindowDrawList();
            const float text_x = cell_pos.x + 8.0f * dpi_scale;
            const float text_y = std::floor(cell_pos.y + (fh - ImGui::GetTextLineHeight()) * 0.5f + 0.5f);
            dl->PushClipRect(cell_pos, ImVec2(cell_pos.x + cell_w, cell_pos.y + fh), true);
            dl->AddText(ImVec2(text_x, text_y),
                        theme::colors::u32(label_hovered ? theme::colors::kTextPrimary : theme::colors::kTextSecondary),
                        label);
            dl->PopClipRect();
            if (label_tip_hovered && tooltip && tooltip[0] != '\0') {
                ImGui::BeginTooltip();
                ImGui::PushTextWrapPos(ImGui::GetFontSize() * 24.0f);
                ImGui::TextUnformatted(label);
                ImGui::Spacing();
                ImGui::TextColored(theme::colors::kTextSecondary, "%s", tooltip);
                ImGui::PopTextWrapPos();
                ImGui::EndTooltip();
            }
            ImGui::TableSetColumnIndex(1);
            ImGui::SetNextItemWidth(-FLT_MIN);
            draw_widget();
            if (label_hovered || ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
                ImGui::TableSetBgColor(ImGuiTableBgTarget_RowBg1, IM_COL32(255, 255, 255, 10));
            }
        }
    } // namespace

    void ParamsPanel::drawTrainingParams(
        lfs::core::param::TrainingParameters& params,
        RenderSettings& render_settings,
        const bool lock_training_params,
        const bool needs_dataset_reload,
        const float dpi_scale,
        const ParamsPanelCallbacks& callbacks,
        bool& nav_dirty_out) {
        auto& opt = params.optimization;
        auto& ds = params.dataset;
        const auto app_def = lfs::app::default_training_parameters();
        auto def_opt = lfs::core::param::OptimizationParameters::defaults_for_strategy(opt.strategy);
        if (opt.strategy == app_def.optimization.strategy) {
            def_opt = app_def.optimization;
        } else {
            def_opt.gut = app_def.optimization.gut;
            def_opt.pose_opt = app_def.optimization.pose_opt;
        }
        const auto& def_ds = app_def.dataset;

        // Sync editable step-list buffers when params change externally (e.g. JSON load)
        const size_t eh = hashSteps(opt.eval_steps);
        const size_t sh = hashSteps(opt.save_steps);
        if (!steps_synced_ || eh != last_eval_hash_) {
            const auto s = formatStepList(opt.eval_steps);
            std::snprintf(eval_steps_buf_, sizeof(eval_steps_buf_), "%s", s.c_str());
            last_eval_hash_ = eh;
        }
        if (!steps_synced_ || sh != last_save_hash_) {
            const auto s = formatStepList(opt.save_steps);
            std::snprintf(save_steps_buf_, sizeof(save_steps_buf_), "%s", s.c_str());
            last_save_hash_ = sh;
        }
        steps_synced_ = true;
        if (lock_training_params) {
            editing_iterations_ = false;
            editing_steps_scaler_ = false;
        }

        // Top bar: search box + "仅已改" toggle
        ImGui::Spacing();
        const ImGuiStyle& style = ImGui::GetStyle();
        const float mod_btn_w = ImGui::CalcTextSize("仅已改").x + style.FramePadding.x * 2.0f;
        const float search_w = std::max(60.0f, ImGui::GetContentRegionAvail().x - mod_btn_w - style.ItemSpacing.x);
        theme::searchInput("##ParamSearch", "搜索参数 (Ctrl+F)...",
                           search_buf_, sizeof(search_buf_), search_w, dpi_scale, focus_search_requested_);
        focus_search_requested_ = false;
        ImGui::SameLine();
        {
            if (only_modified_) {
                ImGui::PushStyleColor(ImGuiCol_Button, theme::colors::kAccentMuted);
                ImGui::PushStyleColor(ImGuiCol_ButtonHovered, theme::colors::kAccentMuted);
                ImGui::PushStyleColor(ImGuiCol_Border, theme::colors::kAccentBorder);
                ImGui::PushStyleColor(ImGuiCol_Text, theme::colors::kAccentHover);
                ImGui::PushStyleVar(ImGuiStyleVar_FrameBorderSize, 1.0f);
            }
            if (ImGui::Button("仅已改##OnlyModifiedFilter", ImVec2(-FLT_MIN, 0.0f)))
                only_modified_ = !only_modified_;
            if (ImGui::IsItemHovered())
                ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
            if (only_modified_) {
                ImGui::PopStyleVar();
                ImGui::PopStyleColor(4);
            }
            if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort))
                ImGui::SetTooltip("仅显示与策略默认值不同的参数");
        }

        if (lock_training_params) {
            drawNoticeBanner("训练运行中，核心参数已锁定", theme::colors::kWarning, IM_COL32(245, 165, 36, 26), dpi_scale);
        } else if (needs_dataset_reload) {
            drawNoticeBanner("加载期参数已变更，点击「开始训练」时将自动重新加载数据集",
                             theme::colors::kInfo, IM_COL32(56, 189, 248, 24), dpi_scale);
        }
        if (params.mrnf_iteration_warning().has_value()) {
            const std::string warn_text = std::format(
                "MRNF 调度步数超出总迭代数 (迭代 {}，生长截止 {}，加密截止 {})，训练结束前无法完成拓扑冻结与后期精修，建议开启「联动缩放调度」或调整步数缩放系数。",
                opt.iterations, opt.grow_until_iter, opt.stop_refine);
            drawNoticeBanner(warn_text.c_str(), theme::colors::kWarning, IM_COL32(245, 165, 36, 26), dpi_scale);
        }

        const std::string query = toLower(search_buf_);
        const bool filtering = !query.empty();
        const bool show_conditional_matches = filtering || only_modified_;
        bool any_match_found = false;

        bool open_defaults_confirm = false;
        ImGui::BeginDisabled(lock_training_params);

        auto beginSection = [&](
                                const char* sec_id,
                                const char* title,
                                const bool default_open,
                                std::initializer_list<SectionRowMeta> rows) -> bool {
            int modified_count = 0;
            bool has_visible_row = false;
            for (const auto& r : rows) {
                if (r.is_modified)
                    ++modified_count;
                const bool matches_q = !filtering || matchesFilter(query, r.label, r.key);
                const bool matches_m = !only_modified_ || r.is_modified;
                if (matches_q && matches_m)
                    has_visible_row = true;
            }
            if ((filtering || only_modified_) && !has_visible_row)
                return false;
            if (filtering || only_modified_)
                any_match_found = true;
            ImGui::Spacing();
            return theme::collapsingSection(sec_id, title, default_open, filtering || only_modified_, modified_count);
        };

        auto propRowImpl = [&](const char* cn_label, const char* key, const char* tooltip,
                               const bool is_modified, const int indent_level,
                               auto&& on_reset, auto&& draw_widget) {
            if (filtering && !matchesFilter(query, cn_label, key))
                return;
            if (only_modified_ && !is_modified)
                return;
            any_match_found = true;

            ImGui::TableNextRow();
            ImGui::TableSetColumnIndex(0);
            ImGui::AlignTextToFramePadding();

            const ImVec2 cell_pos = ImGui::GetCursorScreenPos();
            const float cell_w = std::max(24.0f, ImGui::GetContentRegionAvail().x);
            const float fh = ImGui::GetFrameHeight();
            const bool show_quick_reset = is_modified && !lock_training_params;
            const float quick_rst_sz = fh * 0.78f;
            auto* dl = ImGui::GetWindowDrawList();
            if (indent_level > 0) {
                const float rail_x = cell_pos.x + 6.0f * dpi_scale;
                const float pad_y = style.CellPadding.y;
                dl->AddLine(
                    ImVec2(rail_x, cell_pos.y - pad_y),
                    ImVec2(rail_x, cell_pos.y + fh + pad_y),
                    theme::colors::u32(is_modified ? theme::colors::kAccentBorder : theme::colors::kBorderStrong),
                    1.5f * dpi_scale);
            }
            if (is_modified) {
                const float dot_x = cell_pos.x + (indent_level > 0 ? 13.0f : 4.0f) * dpi_scale;
                dl->AddCircleFilled(
                    ImVec2(dot_x, cell_pos.y + fh * 0.5f),
                    2.5f * dpi_scale,
                    theme::colors::u32(theme::colors::kAccent),
                    10);
            }

            // Full-cell interactive hit target (tooltip + right-click context menu across whole label cell)
            ImGui::PushID(key);
            ImGui::SetNextItemAllowOverlap();
            ImGui::InvisibleButton("##CellHit", ImVec2(cell_w, fh));
            const bool cell_hovered = ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled);
            const bool cell_tip_hovered =
                ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort | ImGuiHoveredFlags_AllowWhenDisabled);
            if (ImGui::BeginPopupContextItem(key)) {
                if (ImGui::MenuItem("恢复此项默认值", nullptr, false, show_quick_reset)) {
                    on_reset();
                }
                ImGui::EndPopup();
            }

            const bool no_popup = !ImGui::IsPopupOpen(nullptr, ImGuiPopupFlags_AnyPopupId);
            const bool win_hovered = ImGui::IsWindowHovered(ImGuiHoveredFlags_AllowWhenBlockedByActiveItem);
            const bool mouse_in_cell = no_popup && win_hovered && !ImGui::IsAnyItemActive() &&
                                       ImGui::IsMouseHoveringRect(cell_pos, ImVec2(cell_pos.x + cell_w, cell_pos.y + fh));
            const bool draw_quick_reset = show_quick_reset && (cell_hovered || mouse_in_cell);

            bool reset_btn_hovered = false;
            if (draw_quick_reset) {
                const float rx = cell_pos.x + cell_w - quick_rst_sz - 2.0f * dpi_scale;
                const float ry = cell_pos.y + (fh - quick_rst_sz) * 0.5f;
                ImGui::SetCursorScreenPos(ImVec2(rx, ry));
                if (theme::ghostIconButton("##QuickRst", theme::IconType::Reset, "恢复此项默认值", false, quick_rst_sz)) {
                    on_reset();
                }
                reset_btn_hovered = ImGui::IsItemHovered();
            }

            const float text_x = cell_pos.x + (indent_level > 0 ? 21.0f : 11.0f) * dpi_scale;
            const float text_max_w = std::max(
                16.0f,
                cell_pos.x + cell_w - text_x - (draw_quick_reset ? (quick_rst_sz + 4.0f * dpi_scale) : 2.0f * dpi_scale));
            const std::string disp_lbl = theme::elideMiddleUtf8(cn_label, text_max_w, 0.55f);
            const float text_y = std::floor(cell_pos.y + (fh - ImGui::GetTextLineHeight()) * 0.5f + 0.5f);
            dl->PushClipRect(cell_pos, ImVec2(cell_pos.x + cell_w, cell_pos.y + fh), true);
            dl->AddText(
                ImVec2(text_x, text_y),
                theme::colors::u32(is_modified ? theme::colors::kTextPrimary
                                               : (cell_hovered ? theme::colors::kTextPrimary : theme::colors::kTextSecondary)),
                disp_lbl.c_str());
            dl->PopClipRect();

            if (cell_tip_hovered && !reset_btn_hovered) {
                ImGui::BeginTooltip();
                ImGui::PushTextWrapPos(ImGui::GetFontSize() * 24.0f);
                ImGui::TextUnformatted(cn_label);
                ImGui::TextColored(theme::colors::kTextMuted, "键名: %s", key);
                if (tooltip && tooltip[0] != '\0') {
                    ImGui::Spacing();
                    ImGui::TextColored(theme::colors::kTextSecondary, "%s", tooltip);
                }
                if (is_modified) {
                    ImGui::Spacing();
                    ImGui::TextColored(theme::colors::kAccentHover, "已修改 (点击右侧重置图标或右键可恢复默认值)");
                }
                ImGui::PopTextWrapPos();
                ImGui::EndTooltip();
            }
            ImGui::PopID();

            ImGui::TableSetColumnIndex(1);
            ImGui::SetNextItemWidth(-FLT_MIN);
            draw_widget();
            if (cell_hovered || reset_btn_hovered || ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled)) {
                ImGui::TableSetBgColor(ImGuiTableBgTarget_RowBg1, IM_COL32(255, 255, 255, 10));
            }
        };

        auto propRow = [&](const char* cn_label, const char* key, const char* tooltip,
                           const bool is_modified, auto&& on_reset, auto&& draw_widget) {
            propRowImpl(cn_label, key, tooltip, is_modified, 0, on_reset, draw_widget);
        };
        auto childRow = [&](const char* cn_label, const char* key, const char* tooltip,
                            const bool is_modified, auto&& on_reset, auto&& draw_widget) {
            propRowImpl(cn_label, key, tooltip, is_modified, 1, on_reset, draw_widget);
        };
        auto sizeField = [](const char* id, size_t& target, const int min_v, const float drag_speed) {
            int v = static_cast<int>(target);
            if (ImGui::DragInt(id, &v, drag_speed, min_v, 300000))
                target = static_cast<size_t>(std::max(min_v, v));
            if (ImGui::IsItemHovered())
                ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeEW);
        };

        // -----------------------------------------------------------------
        // 1. 核心设置 (default open)
        // -----------------------------------------------------------------
        const bool strategy_mod = (opt.strategy != app_def.optimization.strategy);
        const bool bg_color_mod =
            floatDiff(opt.bg_color[0], def_opt.bg_color[0]) ||
            floatDiff(opt.bg_color[1], def_opt.bg_color[1]) ||
            floatDiff(opt.bg_color[2], def_opt.bg_color[2]);

        auto applyLinkedIterations = [&](const size_t target) {
            if (target == opt.iterations)
                return;
            if (link_schedule_to_iterations_ && opt.iterations > 0) {
                try {
                    auto candidate = opt.scaled_to_iterations(target);
                    candidate.image_count_scaler = 1.0f;
                    if (candidate.validate().empty()) {
                        opt = std::move(candidate);
                        steps_synced_ = false;
                        return;
                    }
                } catch (const std::exception&) {
                }
            }
            opt.iterations = target;
        };

        auto applyStepsScaler = [&](const float raw_scaler) {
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

        if (beginSection("##SecCore", "核心设置", true, {
                {"总迭代数", "iterations", opt.iterations != def_opt.iterations},
                {"联动缩放调度", "link_schedule iterations steps_scaler", !link_schedule_to_iterations_},
                {"优化策略", "strategy mrnf mcmc", strategy_mod},
                {"最大点数", "max_cap", opt.max_cap != def_opt.max_cap},
                {"SH 阶数", "sh_degree", opt.sh_degree != def_opt.sh_degree},
                {"背景模式", "bg_mode skybox solidcolor random modulation image", opt.bg_mode != def_opt.bg_mode},
                {"训练背景色", "bg_color", bg_color_mod},
                {"随机背景亮度匹配", "bg_match_luminance random", opt.bg_match_luminance != def_opt.bg_match_luminance},
                {"背景图像路径", "bg_image_path image", opt.bg_image_path != def_opt.bg_image_path},
                {"校准修正", "calibration_correction", opt.calibration_correction != def_opt.calibration_correction},
                {"MIP 滤波", "mip_filter", opt.mip_filter != def_opt.mip_filter},
                {"裁剪框训练", "crop_to_cropbox cropbox", opt.crop_to_cropbox != def_opt.crop_to_cropbox},
            }) &&
            beginPropTable("##TblCore")) {
            propRow("总迭代数", "iterations", "训练总步数 (100 ~ 300000)",
                    opt.iterations != def_opt.iterations,
                    [&]() {
                        editing_iterations_ = false;
                        applyLinkedIterations(def_opt.iterations);
                    },
                    [&]() {
                        if (!editing_iterations_) {
                            iterations_draft_ = static_cast<int>(std::clamp<size_t>(opt.iterations, 100, 300000));
                        }
                        ImGui::DragInt("##iterations", &iterations_draft_, 200.0f, 100, 300000);
                        if (ImGui::IsItemHovered())
                            ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeEW);
                        if (ImGui::IsItemActivated()) {
                            editing_iterations_ = true;
                        }
                        if (ImGui::IsItemDeactivatedAfterEdit()) {
                            applyLinkedIterations(static_cast<size_t>(std::clamp(iterations_draft_, 100, 300000)));
                            editing_iterations_ = false;
                        } else if (ImGui::IsItemDeactivated()) {
                            editing_iterations_ = false;
                        }
                    });
            childRow("联动缩放调度", "link_schedule iterations steps_scaler",
                     "修改总迭代数时，按比例同步缩放加密、生长、SB/曝光起始与评估保存等调度步数",
                     !link_schedule_to_iterations_,
                     [&]() { link_schedule_to_iterations_ = true; },
                     [&]() { theme::toggleSwitch("##link_schedule", &link_schedule_to_iterations_); });
            propRow("优化策略", "strategy mrnf mcmc", "高斯加密与剪枝策略 (mrnf / mcmc)",
                    strategy_mod,
                    [&]() { opt.strategy = app_def.optimization.strategy; },
                    [&]() {
                        constexpr const char* kStrategies[] = {"mrnf", "mcmc"};
                        int strat_idx = (opt.strategy == "mcmc") ? 1 : 0;
                        if (theme::segmentedToggle("##strategy", kStrategies, 2, &strat_idx, 0.0f, nullptr, nullptr, ImGui::GetContentRegionAvail().x)) {
                            opt.strategy = kStrategies[strat_idx];
                            if (opt.strategy == "mcmc") {
                                const auto mcmc_def = lfs::core::param::OptimizationParameters::mcmc_defaults();
                                if (opt.shs_lr < 0.0f)
                                    opt.shs_lr = mcmc_def.shs_lr;
                                if (opt.grow_fraction < 0.0f)
                                    opt.grow_fraction = mcmc_def.grow_fraction;
                            }
                        }
                    });
            propRow("最大点数", "max_cap", "允许生成的最大高斯椭球数量上限",
                    opt.max_cap != def_opt.max_cap,
                    [&]() { opt.max_cap = def_opt.max_cap; },
                    [&]() {
                        if (ImGui::DragInt("##max_cap", &opt.max_cap, 25000.0f, 10000, 10000000))
                            opt.max_cap = std::max(10000, opt.max_cap);
                        if (ImGui::IsItemHovered())
                            ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeEW);
                    });
            propRow("SH 阶数", "sh_degree", "球谐函数最高阶数 (0~3)",
                    opt.sh_degree != def_opt.sh_degree,
                    [&]() { opt.sh_degree = def_opt.sh_degree; },
                    [&]() {
                        constexpr const char* kShOpts[] = {"0", "1", "2", "3"};
                        opt.sh_degree = std::clamp(opt.sh_degree, 0, 3);
                        theme::segmentedToggle("##sh_degree", kShOpts, 4, &opt.sh_degree, 0.0f, nullptr, nullptr, ImGui::GetContentRegionAvail().x);
                    });

            using BgMode = lfs::core::param::BackgroundMode;
            static_assert(static_cast<int>(BgMode::SolidColor) == 0);
            static_assert(static_cast<int>(BgMode::Modulation) == 1);
            static_assert(static_cast<int>(BgMode::Image) == 2);
            static_assert(static_cast<int>(BgMode::Random) == 3);
            static_assert(static_cast<int>(BgMode::Skybox) == 4);
            auto sync_bg_state = [&]() {
                opt.bg_modulation = (opt.bg_mode == BgMode::Modulation);
                render_settings.show_skybox = (opt.bg_mode == BgMode::Skybox);
                nav_dirty_out = true;
            };
            propRow("背景模式", "bg_mode skybox solidcolor random modulation image",
                    "训练背景合成模式：纯色 / 正弦调制 / 自定义图像 / 逐像素随机 / 可学习天空球 (Skybox)",
                    opt.bg_mode != def_opt.bg_mode,
                    [&]() {
                        opt.bg_mode = def_opt.bg_mode;
                        sync_bg_state();
                    },
                    [&]() {
                        int bg_idx = std::clamp(static_cast<int>(opt.bg_mode), 0, 4);
                        constexpr const char* kBgModes[] = {
                            "纯色 (SolidColor)",
                            "调制 (Modulation)",
                            "图像 (Image)",
                            "随机 (Random)",
                            "天空球 (Skybox)"};
                        if (theme::combo("##bg_mode", &bg_idx, kBgModes, IM_ARRAYSIZE(kBgModes))) {
                            opt.bg_mode = static_cast<BgMode>(bg_idx);
                            sync_bg_state();
                        }
                    });
            if (opt.bg_mode == BgMode::SolidColor || show_conditional_matches) {
                childRow("训练背景色", "bg_color",
                         "纯色模式下的训练背景 RGB 颜色 (不影响 3D 视口预览底色)",
                         bg_color_mod,
                         [&]() { opt.bg_color = def_opt.bg_color; },
                         [&]() { ImGui::ColorEdit3("##opt_bg_color", opt.bg_color.data()); });
            }
            if (opt.bg_mode == BgMode::Random || show_conditional_matches) {
                childRow("随机背景亮度匹配", "bg_match_luminance random",
                         "按各相机图像平均亮度加权随机背景，避免亮/暗场景偏色",
                         opt.bg_match_luminance != def_opt.bg_match_luminance,
                         [&]() { opt.bg_match_luminance = def_opt.bg_match_luminance; },
                         [&]() { theme::toggleSwitch("##bg_match_luminance", &opt.bg_match_luminance); });
            }
            if (opt.bg_mode == BgMode::Image || show_conditional_matches) {
                childRow("背景图像路径", "bg_image_path image",
                         "图像背景模式使用的 RGB 背景图片路径",
                         opt.bg_image_path != def_opt.bg_image_path,
                         [&]() { opt.bg_image_path = def_opt.bg_image_path; },
                         [&]() {
                             drawPathPicker("##bg_image_path", "...##PickBgImage", "选择 RGB 背景图片...",
                                            opt.bg_image_path, callbacks.on_pick_bg_image, dpi_scale);
                         });
            }

            propRow("校准修正", "calibration_correction", "训练中联合微调相机畸变/校准残差",
                    opt.calibration_correction != def_opt.calibration_correction,
                    [&]() { opt.calibration_correction = def_opt.calibration_correction; },
                    [&]() { theme::toggleSwitch("##calibration_correction", &opt.calibration_correction); });
            propRow("MIP 滤波", "mip_filter", "启用抗锯齿 Mip-Splatting 滤波",
                    opt.mip_filter != def_opt.mip_filter,
                    [&]() {
                        opt.mip_filter = def_opt.mip_filter;
                        render_settings.mip_filter = opt.mip_filter;
                        nav_dirty_out = true;
                    },
                    [&]() {
                        if (theme::toggleSwitch("##mip_filter", &opt.mip_filter)) {
                            render_settings.mip_filter = opt.mip_filter;
                            nav_dirty_out = true;
                        }
                    });
            propRow("裁剪框训练", "crop_to_cropbox cropbox", "仅在 Auto-CropBox 包围盒内密集重建",
                    opt.crop_to_cropbox != def_opt.crop_to_cropbox,
                    [&]() { opt.crop_to_cropbox = def_opt.crop_to_cropbox; },
                    [&]() { theme::toggleSwitch("##crop_to_cropbox", &opt.crop_to_cropbox); });
            ImGui::EndTable();
        }

        // -----------------------------------------------------------------
        // 2. 数据与加载
        // -----------------------------------------------------------------
        auto& sharpen = ds.loading_params.sharpen;
        const auto& def_sharpen = def_ds.loading_params.sharpen;
        const bool sharpen_active = sharpen.amount > 0.0f;
        const bool sharpen_usm = sharpen.kernel == lfs::core::SharpenKernel::Usm;

        if (beginSection("##SecDataset", "数据与加载", false, {
                {"图像子目录", "images", ds.images != def_ds.images},
                {"图像缩放", "resize_factor", ds.resize_factor != def_ds.resize_factor},
                {"最大图像宽度", "max_width", ds.max_width != def_ds.max_width},
                {"坐标中心化", "centralize_dataset", ds.centralize_dataset != def_ds.centralize_dataset},
                {"最小轨迹长度", "min_track_length", ds.min_track_length != def_ds.min_track_length},
                {"随机点云初始化", "random", opt.random != def_opt.random},
                {"初始点数", "init_num_pts random", opt.init_num_pts != def_opt.init_num_pts},
                {"初始范围", "init_extent random", floatDiff(opt.init_extent, def_opt.init_extent)},
                {"16-bit 色彩管线", "use_16bit_color", ds.loading_params.use_16bit_color != def_ds.loading_params.use_16bit_color},
                {"训练图锐化强度", "sharpen_amount sharpen", floatDiff(sharpen.amount, def_sharpen.amount)},
                {"锐化核", "sharpen_kernel sharpen", sharpen.kernel != def_sharpen.kernel},
                {"锐化半径", "sharpen_radius sharpen", floatDiff(sharpen.radius, def_sharpen.radius)},
                {"锐化阈值", "sharpen_threshold sharpen", floatDiff(sharpen.threshold, def_sharpen.threshold)},
                {"CPU 图像缓存", "use_cpu_memory", ds.loading_params.use_cpu_memory != def_ds.loading_params.use_cpu_memory},
                {"解码缓存比例", "raw_cache_memory_ratio", floatDiff(ds.loading_params.raw_cache_memory_ratio, def_ds.loading_params.raw_cache_memory_ratio)},
            }) &&
            beginPropTable("##TblDataset")) {
            propRow("图像子目录", "images", "数据集下存放训练图像的子文件夹名 (默认 images)",
                    ds.images != def_ds.images,
                    [&]() { ds.images = def_ds.images; },
                    [&]() {
                        char buf[128]{};
                        std::snprintf(buf, sizeof(buf), "%s", ds.images.c_str());
                        if (ImGui::InputText("##images", buf, sizeof(buf)))
                            ds.images = buf;
                    });
            propRow("图像缩放", "resize_factor", "图像降采样倍率 (勾选「自动」则按 max_width 自动缩放)",
                    ds.resize_factor != def_ds.resize_factor,
                    [&]() { ds.resize_factor = def_ds.resize_factor; },
                    [&]() {
                        drawAutoInt("##resize_factor_auto", "##resize_factor_disp", "##resize_factor",
                                    ds.resize_factor, "自动 (按 max_width)", 2, 0.25f, 1, 16);
                    });
            propRow("最大图像宽度", "max_width", "自动缩放时的最大图像宽/边像素上限",
                    ds.max_width != def_ds.max_width,
                    [&]() { ds.max_width = def_ds.max_width; },
                    [&]() {
                        if (ImGui::DragInt("##max_width", &ds.max_width, 16.0f, 256, 8192))
                            ds.max_width = std::max(256, ds.max_width);
                    });
            propRow("坐标中心化", "centralize_dataset", "加载数据集时是否自动平移相机与点云坐标原点",
                    ds.centralize_dataset != def_ds.centralize_dataset,
                    [&]() { ds.centralize_dataset = def_ds.centralize_dataset; },
                    [&]() {
                        constexpr const char* kCentLabels[] = {"关闭 (off)", "按点云 (by_pointcloud)", "按相机 (by_cameras)"};
                        constexpr const char* kCentValues[] = {"off", "by_pointcloud", "by_cameras"};
                        int idx = 0;
                        if (ds.centralize_dataset == "by_pointcloud")
                            idx = 1;
                        else if (ds.centralize_dataset == "by_cameras")
                            idx = 2;
                        if (theme::combo("##centralize_dataset", &idx, kCentLabels, IM_ARRAYSIZE(kCentLabels)))
                            ds.centralize_dataset = kCentValues[idx];
                    });
            propRow("最小轨迹长度", "min_track_length", "过滤稀疏点云时的最小三角化视角数",
                    ds.min_track_length != def_ds.min_track_length,
                    [&]() { ds.min_track_length = def_ds.min_track_length; },
                    [&]() {
                        if (ImGui::DragInt("##min_track_length", &ds.min_track_length, 0.25f, 0, 50))
                            ds.min_track_length = std::max(0, ds.min_track_length);
                    });
            propRow("随机点云初始化", "random", "忽略稀疏点云，改用随机均匀分布点云初始化高斯",
                    opt.random != def_opt.random,
                    [&]() { opt.random = def_opt.random; },
                    [&]() { theme::toggleSwitch("##random_init", &opt.random); });
            if (opt.random || show_conditional_matches) {
                childRow("初始点数", "init_num_pts random", "随机初始化生成的初始高斯点数",
                         opt.init_num_pts != def_opt.init_num_pts,
                         [&]() { opt.init_num_pts = def_opt.init_num_pts; },
                         [&]() {
                             if (ImGui::DragInt("##init_num_pts", &opt.init_num_pts, 5000.0f, 1000, 2000000))
                                 opt.init_num_pts = std::max(1000, opt.init_num_pts);
                         });
                childRow("初始范围", "init_extent random", "随机点云包围盒半径尺度",
                         floatDiff(opt.init_extent, def_opt.init_extent),
                         [&]() { opt.init_extent = def_opt.init_extent; },
                         [&]() {
                             if (ImGui::DragFloat("##init_extent", &opt.init_extent, 0.1f, 0.1f, 100.0f, "%.2f"))
                                 opt.init_extent = std::max(0.1f, opt.init_extent);
                         });
            }
            propRow("16-bit 色彩管线", "use_16bit_color", "以 16-bit 精度加载训练图像 (需图像源支持，显存开销翻倍)",
                    ds.loading_params.use_16bit_color != def_ds.loading_params.use_16bit_color,
                    [&]() { ds.loading_params.use_16bit_color = def_ds.loading_params.use_16bit_color; },
                    [&]() { theme::toggleSwitch("##use_16bit_color", &ds.loading_params.use_16bit_color); });
            propRow("训练图锐化强度", "sharpen_amount sharpen", "训练图像预处理亮度锐化强度 (0 为关闭)",
                    floatDiff(sharpen.amount, def_sharpen.amount),
                    [&]() { sharpen.amount = def_sharpen.amount; },
                    [&]() {
                        ImGui::SliderFloat("##sharpen_amount", &sharpen.amount, 0.0f, lfs::core::kMaxSharpenAmount, "%.2f");
                    });
            if (sharpen_active || show_conditional_matches) {
                static_assert(static_cast<int>(lfs::core::SharpenKernel::Usm) == 0);
                static_assert(static_cast<int>(lfs::core::SharpenKernel::Laplacian4) == 1);
                static_assert(static_cast<int>(lfs::core::SharpenKernel::Laplacian8) == 2);
                childRow("锐化核", "sharpen_kernel sharpen", "训练图锐化滤波核类型",
                         sharpen.kernel != def_sharpen.kernel,
                         [&]() { sharpen.kernel = def_sharpen.kernel; },
                         [&]() {
                             constexpr const char* kKernels[] = {"USM", "Laplacian 4", "Laplacian 8"};
                             int idx = std::clamp(static_cast<int>(sharpen.kernel), 0, 2);
                             if (theme::combo("##sharpen_kernel", &idx, kKernels, IM_ARRAYSIZE(kKernels)))
                                 sharpen.kernel = static_cast<lfs::core::SharpenKernel>(idx);
                         });
                if ((sharpen_active && sharpen_usm) || show_conditional_matches) {
                    childRow("锐化半径", "sharpen_radius sharpen", "USM 高斯核标准差半径 (输出像素)",
                             floatDiff(sharpen.radius, def_sharpen.radius),
                             [&]() { sharpen.radius = def_sharpen.radius; },
                             [&]() {
                                 ImGui::SliderFloat("##sharpen_radius", &sharpen.radius,
                                                    lfs::core::kMinSharpenRadius, lfs::core::kMaxSharpenRadius, "%.2f");
                             });
                }
                childRow("锐化阈值", "sharpen_threshold sharpen", "仅对高于此亮度梯度的边缘执行锐化 (0~1)",
                         floatDiff(sharpen.threshold, def_sharpen.threshold),
                         [&]() { sharpen.threshold = def_sharpen.threshold; },
                         [&]() { ImGui::SliderFloat("##sharpen_threshold", &sharpen.threshold, 0.0f, 0.5f, "%.3f"); });
            }
            propRow("CPU 图像缓存", "use_cpu_memory", "将解码后的图像常驻 CPU 内存以加速迭代",
                    ds.loading_params.use_cpu_memory != def_ds.loading_params.use_cpu_memory,
                    [&]() { ds.loading_params.use_cpu_memory = def_ds.loading_params.use_cpu_memory; },
                    [&]() { theme::toggleSwitch("##use_cpu_memory", &ds.loading_params.use_cpu_memory); });
            if (ds.loading_params.use_cpu_memory || show_conditional_matches) {
                childRow("解码缓存比例", "raw_cache_memory_ratio", "原始解码缓存占系统可用内存上限比例",
                         floatDiff(ds.loading_params.raw_cache_memory_ratio, def_ds.loading_params.raw_cache_memory_ratio),
                         [&]() { ds.loading_params.raw_cache_memory_ratio = def_ds.loading_params.raw_cache_memory_ratio; },
                         [&]() {
                             ImGui::SliderFloat("##raw_cache_memory_ratio",
                                                &ds.loading_params.raw_cache_memory_ratio, 0.0f, 0.8f, "%.2f");
                         });
            }
            ImGui::EndTable();
        }

        // -----------------------------------------------------------------
        // 3. 外观与高光
        // -----------------------------------------------------------------
        const bool appearance_mode_mod =
            opt.use_exposure_correction != def_opt.use_exposure_correction ||
            opt.use_ppisp != def_opt.use_ppisp ||
            opt.use_bilateral_grid != def_opt.use_bilateral_grid;
        const bool bilateral_dims_mod =
            opt.bilateral_grid_X != def_opt.bilateral_grid_X ||
            opt.bilateral_grid_Y != def_opt.bilateral_grid_Y ||
            opt.bilateral_grid_W != def_opt.bilateral_grid_W;
        const bool ppisp_active = opt.ppisp_active();
        const bool bgrid_active = opt.bilateral_grid_active();
        const bool sb_active = (opt.sb_lobes > 0);

        if (beginSection("##SecAppearance", "外观与高光", false, {
                {"外观校正模式", "use_exposure_correction use_ppisp use_bilateral_grid ppisp", appearance_mode_mod},
                {"曝光网格起始步", "exposure_correction_grid_start_iter", opt.exposure_correction_grid_start_iter != def_opt.exposure_correction_grid_start_iter},
                {"PPISP AdaGrad LR", "ppisp_adagrad_lr", floatDiff(opt.ppisp_adagrad_lr, def_opt.ppisp_adagrad_lr)},
                {"PPISP LR", "ppisp_lr", floatDiff(opt.ppisp_lr, def_opt.ppisp_lr)},
                {"PPISP 正则", "ppisp_reg_weight", floatDiff(opt.ppisp_reg_weight, def_opt.ppisp_reg_weight)},
                {"PPISP 预热步", "ppisp_warmup_steps", opt.ppisp_warmup_steps != def_opt.ppisp_warmup_steps},
                {"EXIF 初始曝光", "ppisp_exposure_from_exif", opt.ppisp_exposure_from_exif != def_opt.ppisp_exposure_from_exif},
                {"验证集外观策略", "ppisp_holdout_appearance", opt.ppisp_holdout_appearance != def_opt.ppisp_holdout_appearance},
                {"PPISP 控制器", "ppisp_use_controller", opt.ppisp_use_controller != def_opt.ppisp_use_controller},
                {"控制器 LR", "ppisp_controller_lr", floatDiff(opt.ppisp_controller_lr, def_opt.ppisp_controller_lr)},
                {"控制器激活步", "ppisp_controller_activation_step", opt.ppisp_controller_activation_step != def_opt.ppisp_controller_activation_step},
                {"蒸馏时冻结高斯", "ppisp_freeze_gaussians", opt.ppisp_freeze_gaussians_on_distill != def_opt.ppisp_freeze_gaussians_on_distill},
                {"从 Sidecar 冻结 PPISP", "ppisp_freeze_from_sidecar", opt.ppisp_freeze_from_sidecar != def_opt.ppisp_freeze_from_sidecar},
                {"PPISP Sidecar 路径", "ppisp_sidecar_path", opt.ppisp_sidecar_path != def_opt.ppisp_sidecar_path},
                {"双边网格 AdaGrad LR", "bilateral_grid_adagrad_lr", floatDiff(opt.bilateral_grid_adagrad_lr, def_opt.bilateral_grid_adagrad_lr)},
                {"双边网格 LR", "bilateral_grid_lr", floatDiff(opt.bilateral_grid_lr, def_opt.bilateral_grid_lr)},
                {"TV 损失权重", "tv_loss_weight", floatDiff(opt.tv_loss_weight, def_opt.tv_loss_weight)},
                {"网格尺寸 (X/Y/W)", "bilateral_grid_x bilateral_grid_y bilateral_grid_w", bilateral_dims_mod},
                {"SB 高光瓣数", "sb_lobes", opt.sb_lobes != def_opt.sb_lobes},
                {"SB 学习率", "sb_params_lr", floatDiff(opt.sb_params_lr, def_opt.sb_params_lr)},
                {"SB 颜色正则", "sb_color_reg", floatDiff(opt.sb_color_reg, def_opt.sb_color_reg)},
                {"SB 色度正则", "sb_chroma_reg", floatDiff(opt.sb_chroma_reg, def_opt.sb_chroma_reg)},
                {"SB 最小 Beta", "sb_min_beta", floatDiff(opt.sb_min_beta, def_opt.sb_min_beta)},
                {"SB 启用步数", "sb_start_iter", opt.sb_start_iter != def_opt.sb_start_iter},
                {"导出剔除 SB", "sb_strip_on_export", opt.sb_strip_on_export != def_opt.sb_strip_on_export},
                {"导出 SH 阶数", "export_sh_degree", opt.export_sh_degree != def_opt.export_sh_degree},
                {"合并导出背景", "export_background", opt.export_background != def_opt.export_background},
            }) &&
            beginPropTable("##TblAppearance")) {
            auto apply_appearance_mode = [&](const int idx) {
                opt.use_exposure_correction = (idx == 1);
                opt.use_ppisp = (idx == 2 || idx == 4);
                opt.use_bilateral_grid = (idx == 3 || idx == 4);
                if (!opt.use_ppisp) {
                    opt.ppisp_use_controller = false;
                    opt.ppisp_freeze_from_sidecar = false;
                }
                render_settings.apply_ppisp = opt.ppisp_active();
                nav_dirty_out = true;
            };
            propRow("外观校正模式", "use_exposure_correction use_ppisp use_bilateral_grid ppisp",
                    "逐图曝光与色彩残差校正方式 (由互斥下拉框统一控制，避免非法组合)",
                    appearance_mode_mod,
                    [&]() {
                        opt.use_exposure_correction = def_opt.use_exposure_correction;
                        opt.use_ppisp = def_opt.use_ppisp;
                        opt.use_bilateral_grid = def_opt.use_bilateral_grid;
                        if (!opt.use_ppisp) {
                            opt.ppisp_use_controller = false;
                            opt.ppisp_freeze_from_sidecar = false;
                        }
                        render_settings.apply_ppisp = opt.ppisp_active();
                        nav_dirty_out = true;
                    },
                    [&]() {
                        constexpr const char* kAppModes[] = {
                            "关闭",
                            "联合曝光校正 (推荐)",
                            "独立 PPISP",
                            "独立双边网格",
                            "独立 PPISP + 双边网格"};
                        int app_idx = appearanceModeIndex(opt);
                        if (theme::combo("##appearance_mode", &app_idx, kAppModes, IM_ARRAYSIZE(kAppModes)))
                            apply_appearance_mode(app_idx);
                    });
            if (opt.use_exposure_correction || show_conditional_matches) {
                childRow("曝光网格起始步", "exposure_correction_grid_start_iter",
                         "开始启用空间曝光残差网格的迭代步 (-1 为禁用网格部分)",
                         opt.exposure_correction_grid_start_iter != def_opt.exposure_correction_grid_start_iter,
                         [&]() { opt.exposure_correction_grid_start_iter = def_opt.exposure_correction_grid_start_iter; },
                         [&]() { ImGui::DragInt("##exposure_grid_start", &opt.exposure_correction_grid_start_iter, 50.0f, -1, 100000); });
            }
            if (ppisp_active || show_conditional_matches) {
                if (opt.use_exposure_correction || show_conditional_matches) {
                    childRow("PPISP AdaGrad LR", "ppisp_adagrad_lr", "联合曝光校正模式下的 PPISP AdaGrad 学习率",
                             floatDiff(opt.ppisp_adagrad_lr, def_opt.ppisp_adagrad_lr),
                             [&]() { opt.ppisp_adagrad_lr = def_opt.ppisp_adagrad_lr; },
                             [&]() { ImGui::InputFloat("##ppisp_adagrad_lr", &opt.ppisp_adagrad_lr, 0.0f, 0.0f, "%.4f"); });
                }
                if (!opt.use_exposure_correction || show_conditional_matches) {
                    childRow("PPISP LR", "ppisp_lr", "PPISP 外观校正模块学习率",
                             floatDiff(opt.ppisp_lr, def_opt.ppisp_lr),
                             [&]() { opt.ppisp_lr = def_opt.ppisp_lr; },
                             [&]() { ImGui::InputFloat("##ppisp_lr", &opt.ppisp_lr, 0.0f, 0.0f, "%.5f"); });
                }
                childRow("PPISP 正则", "ppisp_reg_weight", "防止外观校正过度漂移的正则权重",
                         floatDiff(opt.ppisp_reg_weight, def_opt.ppisp_reg_weight),
                         [&]() { opt.ppisp_reg_weight = def_opt.ppisp_reg_weight; },
                         [&]() { ImGui::InputFloat("##ppisp_reg_weight", &opt.ppisp_reg_weight, 0.0f, 0.0f, "%.5f"); });
                childRow("PPISP 预热步", "ppisp_warmup_steps", "开启 PPISP 优化前的预热迭代步数",
                         opt.ppisp_warmup_steps != def_opt.ppisp_warmup_steps,
                         [&]() { opt.ppisp_warmup_steps = def_opt.ppisp_warmup_steps; },
                         [&]() {
                             if (ImGui::DragInt("##ppisp_warmup_steps", &opt.ppisp_warmup_steps, 50.0f, 0, 50000))
                                 opt.ppisp_warmup_steps = std::max(0, opt.ppisp_warmup_steps);
                         });
                childRow("EXIF 初始曝光", "ppisp_exposure_from_exif", "从照片 EXIF 元数据初始化曝光参数",
                         opt.ppisp_exposure_from_exif != def_opt.ppisp_exposure_from_exif,
                         [&]() { opt.ppisp_exposure_from_exif = def_opt.ppisp_exposure_from_exif; },
                         [&]() { theme::toggleSwitch("##ppisp_exposure_from_exif", &opt.ppisp_exposure_from_exif); });

                static_assert(static_cast<int>(lfs::core::param::PPISPHoldoutAppearance::Mean) == 0);
                static_assert(static_cast<int>(lfs::core::param::PPISPHoldoutAppearance::Nearest) == 1);
                childRow("验证集外观策略", "ppisp_holdout_appearance", "评估验证视角时如何选择 PPISP 外观参数",
                         opt.ppisp_holdout_appearance != def_opt.ppisp_holdout_appearance,
                         [&]() { opt.ppisp_holdout_appearance = def_opt.ppisp_holdout_appearance; },
                         [&]() {
                             constexpr const char* kHoldout[] = {"均值 (mean)", "最近视角 (nearest)"};
                             int idx = std::clamp(static_cast<int>(opt.ppisp_holdout_appearance), 0, 1);
                             if (theme::combo("##ppisp_holdout_appearance", &idx, kHoldout, IM_ARRAYSIZE(kHoldout)))
                                 opt.ppisp_holdout_appearance = static_cast<lfs::core::param::PPISPHoldoutAppearance>(idx);
                         });
            }
            if (opt.use_ppisp || show_conditional_matches) {
                childRow("PPISP 控制器", "ppisp_use_controller", "使用神经网络控制器从图像预测新视角曝光 (仅独立 PPISP)",
                         opt.ppisp_use_controller != def_opt.ppisp_use_controller,
                         [&]() { opt.ppisp_use_controller = def_opt.ppisp_use_controller; },
                         [&]() { theme::toggleSwitch("##ppisp_use_controller", &opt.ppisp_use_controller); });
                if ((opt.use_ppisp && opt.ppisp_use_controller) || show_conditional_matches) {
                    childRow("控制器 LR", "ppisp_controller_lr", "PPISP 预测控制器学习率",
                             floatDiff(opt.ppisp_controller_lr, def_opt.ppisp_controller_lr),
                             [&]() { opt.ppisp_controller_lr = def_opt.ppisp_controller_lr; },
                             [&]() { ImGui::InputFloat("##ppisp_controller_lr", &opt.ppisp_controller_lr, 0.0f, 0.0f, "%.5f"); });
                    childRow("控制器激活步", "ppisp_controller_activation_step",
                             "开始蒸馏 PPISP 控制器的迭代步 (自动 = 末期 5000 步)",
                             opt.ppisp_controller_activation_step != def_opt.ppisp_controller_activation_step,
                             [&]() { opt.ppisp_controller_activation_step = def_opt.ppisp_controller_activation_step; },
                             [&]() {
                                 drawAutoInt("##ppisp_ctrl_act_auto", "##ppisp_ctrl_act_disp", "##ppisp_ctrl_act",
                                             opt.ppisp_controller_activation_step, "自动 (最后 5000 步)", 25000, 100.0f, 0, 300000);
                             });
                    childRow("蒸馏时冻结高斯", "ppisp_freeze_gaussians", "激活控制器蒸馏阶段冻结高斯几何与颜色",
                             opt.ppisp_freeze_gaussians_on_distill != def_opt.ppisp_freeze_gaussians_on_distill,
                             [&]() { opt.ppisp_freeze_gaussians_on_distill = def_opt.ppisp_freeze_gaussians_on_distill; },
                             [&]() { theme::toggleSwitch("##ppisp_freeze_gaussians", &opt.ppisp_freeze_gaussians_on_distill); });
                }
                childRow("从 Sidecar 冻结 PPISP", "ppisp_freeze_from_sidecar", "从预存 Sidecar 文件加载并冻结 PPISP 参数",
                         opt.ppisp_freeze_from_sidecar != def_opt.ppisp_freeze_from_sidecar,
                         [&]() { opt.ppisp_freeze_from_sidecar = def_opt.ppisp_freeze_from_sidecar; },
                         [&]() { theme::toggleSwitch("##ppisp_freeze_from_sidecar", &opt.ppisp_freeze_from_sidecar); });
                if ((opt.use_ppisp && opt.ppisp_freeze_from_sidecar) || show_conditional_matches) {
                    childRow("PPISP Sidecar 路径", "ppisp_sidecar_path", "PPISP Sidecar 文件路径",
                             opt.ppisp_sidecar_path != def_opt.ppisp_sidecar_path,
                             [&]() { opt.ppisp_sidecar_path = def_opt.ppisp_sidecar_path; },
                             [&]() {
                                 drawPathPicker("##ppisp_sidecar_path", "...##PickPpispSidecar", "选择 PPISP Sidecar...",
                                                opt.ppisp_sidecar_path, callbacks.on_pick_ppisp_sidecar, dpi_scale);
                             });
                }
            }
            if (bgrid_active || show_conditional_matches) {
                if (opt.use_exposure_correction || show_conditional_matches) {
                    childRow("双边网格 AdaGrad LR", "bilateral_grid_adagrad_lr", "联合曝光校正模式下的双边网格 AdaGrad 学习率",
                             floatDiff(opt.bilateral_grid_adagrad_lr, def_opt.bilateral_grid_adagrad_lr),
                             [&]() { opt.bilateral_grid_adagrad_lr = def_opt.bilateral_grid_adagrad_lr; },
                             [&]() { ImGui::InputFloat("##bilateral_grid_adagrad_lr", &opt.bilateral_grid_adagrad_lr, 0.0f, 0.0f, "%.4f"); });
                }
                if (!opt.use_exposure_correction || show_conditional_matches) {
                    childRow("双边网格 LR", "bilateral_grid_lr", "双边网格学习率",
                             floatDiff(opt.bilateral_grid_lr, def_opt.bilateral_grid_lr),
                             [&]() { opt.bilateral_grid_lr = def_opt.bilateral_grid_lr; },
                             [&]() { ImGui::InputFloat("##bilateral_grid_lr", &opt.bilateral_grid_lr, 0.0f, 0.0f, "%.5f"); });
                }
                childRow("TV 损失权重", "tv_loss_weight", "双边网格总变差 (Total Variation) 平滑权重",
                         floatDiff(opt.tv_loss_weight, def_opt.tv_loss_weight),
                         [&]() { opt.tv_loss_weight = def_opt.tv_loss_weight; },
                         [&]() { ImGui::DragFloat("##tv_loss_weight", &opt.tv_loss_weight, 0.25f, 0.0f, 100.0f, "%.2f"); });
                childRow("网格尺寸 (X/Y/W)", "bilateral_grid_x bilateral_grid_y bilateral_grid_w",
                         "空间网格分辨率 (X, Y) 与引导亮度维度 (W)",
                         bilateral_dims_mod,
                         [&]() {
                             opt.bilateral_grid_X = def_opt.bilateral_grid_X;
                             opt.bilateral_grid_Y = def_opt.bilateral_grid_Y;
                             opt.bilateral_grid_W = def_opt.bilateral_grid_W;
                         },
                         [&]() {
                             int dims[3] = {opt.bilateral_grid_X, opt.bilateral_grid_Y, opt.bilateral_grid_W};
                             if (ImGui::DragInt3("##bilateral_dims", dims, 0.5f, 1, 128)) {
                                 opt.bilateral_grid_X = std::max(1, dims[0]);
                                 opt.bilateral_grid_Y = std::max(1, dims[1]);
                                 opt.bilateral_grid_W = std::max(1, dims[2]);
                             }
                         });
            }

            propRow("SB 高光瓣数", "sb_lobes", "Spherical Beta 视角高光瓣数 (0 为关闭，上限 8)",
                    opt.sb_lobes != def_opt.sb_lobes,
                    [&]() {
                        opt.sb_lobes = def_opt.sb_lobes;
                        render_settings.enable_sb = (opt.sb_lobes > 0);
                    },
                    [&]() {
                        if (ImGui::SliderInt("##sb_lobes", &opt.sb_lobes, 0, 8))
                            render_settings.enable_sb = (opt.sb_lobes > 0);
                    });
            if (sb_active || show_conditional_matches) {
                childRow("SB 学习率", "sb_params_lr", "Spherical Beta 高光反射参数学习率",
                         floatDiff(opt.sb_params_lr, def_opt.sb_params_lr),
                         [&]() { opt.sb_params_lr = def_opt.sb_params_lr; },
                         [&]() { ImGui::InputFloat("##sb_params_lr", &opt.sb_params_lr, 0.0f, 0.0f, "%.5f"); });
                childRow("SB 颜色正则", "sb_color_reg", "SB 高光分量颜色正则权重",
                         floatDiff(opt.sb_color_reg, def_opt.sb_color_reg),
                         [&]() { opt.sb_color_reg = def_opt.sb_color_reg; },
                         [&]() { ImGui::InputFloat("##sb_color_reg", &opt.sb_color_reg, 0.0f, 0.0f, "%.5f"); });
                childRow("SB 色度正则", "sb_chroma_reg", "抑制 SB 波瓣 RGB 通道分化 (绿-品红伪影) 的消色差惩罚权重",
                         floatDiff(opt.sb_chroma_reg, def_opt.sb_chroma_reg),
                         [&]() { opt.sb_chroma_reg = def_opt.sb_chroma_reg; },
                         [&]() { ImGui::InputFloat("##sb_chroma_reg", &opt.sb_chroma_reg, 0.0f, 0.0f, "%.5f"); });
                childRow("SB 最小 Beta", "sb_min_beta", "Spherical Beta 瓣宽最小下限 (-4~4)",
                         floatDiff(opt.sb_min_beta, def_opt.sb_min_beta),
                         [&]() { opt.sb_min_beta = def_opt.sb_min_beta; },
                         [&]() { ImGui::SliderFloat("##sb_min_beta", &opt.sb_min_beta, -4.0f, 4.0f, "%.2f"); });
                childRow("SB 启用步数", "sb_start_iter", "激活 Spherical Beta 高光分支的起始步",
                         opt.sb_start_iter != def_opt.sb_start_iter,
                         [&]() { opt.sb_start_iter = def_opt.sb_start_iter; },
                         [&]() {
                             if (ImGui::DragInt("##sb_start_iter", &opt.sb_start_iter, 50.0f, 0, 100000))
                                 opt.sb_start_iter = std::max(0, opt.sb_start_iter);
                         });
                childRow("导出剔除 SB", "sb_strip_on_export", "导出标准 PLY/SOG 时剔除 SB 扩展属性",
                         opt.sb_strip_on_export != def_opt.sb_strip_on_export,
                         [&]() { opt.sb_strip_on_export = def_opt.sb_strip_on_export; },
                         [&]() { theme::toggleSwitch("##sb_strip_on_export", &opt.sb_strip_on_export); });
            }
            propRow("导出 SH 阶数", "export_sh_degree",
                    "自动导出时限制导出的 SH 阶数 (-1 跟随模型当前阶数，0~3 向下钳制)",
                    opt.export_sh_degree != def_opt.export_sh_degree,
                    [&]() { opt.export_sh_degree = def_opt.export_sh_degree; },
                    [&]() {
                        constexpr const char* kExportShOpts[] = {"自动 (跟随模型)", "SH 0", "SH 1", "SH 2", "SH 3"};
                        int idx = std::clamp(opt.export_sh_degree + 1, 0, 4);
                        if (theme::combo("##export_sh_degree", &idx, kExportShOpts, IM_ARRAYSIZE(kExportShOpts))) {
                            opt.export_sh_degree = idx - 1;
                        }
                    });
            propRow("合并导出背景", "export_background",
                    "存在非黑天空背景时，将天空穹顶壳与前景合并导出到同一文件",
                    opt.export_background != def_opt.export_background,
                    [&]() { opt.export_background = def_opt.export_background; },
                    [&]() { theme::toggleSwitch("##export_background", &opt.export_background); });
            ImGui::EndTable();
        }

        // -----------------------------------------------------------------
        // 4. Mask 与几何监督
        // -----------------------------------------------------------------
        const bool mask_active = (opt.mask_mode != lfs::core::param::MaskMode::None);
        const bool normal_frac_mod =
            floatDiff(opt.normal_start_fraction, def_opt.normal_start_fraction) ||
            floatDiff(opt.normal_end_fraction, def_opt.normal_end_fraction);

        if (beginSection("##SecGeom", "Mask 与几何监督", false, {
                {"Mask 模式", "mask_mode segment_and_ignore", opt.mask_mode != def_opt.mask_mode},
                {"反转 Mask", "invert_masks", ds.invert_masks != def_ds.invert_masks},
                {"Mask 阈值", "mask_threshold", floatDiff(ds.mask_threshold, def_ds.mask_threshold)},
                {"Mask 透明惩罚", "mask_opacity_penalty_weight", floatDiff(opt.mask_opacity_penalty_weight, def_opt.mask_opacity_penalty_weight)},
                {"Mask 惩罚幂次", "mask_opacity_penalty_power", floatDiff(opt.mask_opacity_penalty_power, def_opt.mask_opacity_penalty_power)},
                {"Alpha 作 Mask", "use_alpha_as_mask", opt.use_alpha_as_mask != def_opt.use_alpha_as_mask},
                {"深度先验 Loss", "use_depth_loss", opt.use_depth_loss != def_opt.use_depth_loss},
                {"深度 Loss 权重", "depth_loss_weight", floatDiff(opt.depth_loss_weight, def_opt.depth_loss_weight)},
                {"深度 Loss 模式", "depth_loss_mode", opt.depth_loss_mode != def_opt.depth_loss_mode},
                {"自动生成深度图", "depth_auto_generate", opt.depth_auto_generate != def_opt.depth_auto_generate},
                {"法线先验 Loss", "use_normal_loss", opt.use_normal_loss != def_opt.use_normal_loss},
                {"法线 Loss 权重", "normal_loss_weight", floatDiff(opt.normal_loss_weight, def_opt.normal_loss_weight)},
                {"法线坐标系", "normal_loss_space", opt.normal_loss_space != def_opt.normal_loss_space},
                {"法线起止进度", "normal_start_fraction normal_end_fraction", normal_frac_mod},
                {"自动生成法线图", "normal_auto_generate", opt.normal_auto_generate != def_opt.normal_auto_generate},
                {"法线双边网格", "use_normal_bilateral_grid", opt.use_normal_bilateral_grid != def_opt.use_normal_bilateral_grid},
                {"法线网格 LR", "normal_bilateral_grid_lr", floatDiff(opt.normal_bilateral_grid_lr, def_opt.normal_bilateral_grid_lr)},
                {"法线网格 TV", "normal_bilateral_grid_tv_weight", floatDiff(opt.normal_bilateral_grid_tv_weight, def_opt.normal_bilateral_grid_tv_weight)},
                {"去畸变", "undistort", opt.undistort != def_opt.undistort},
                {"透明度正则", "opacity_reg", floatDiff(opt.opacity_reg, def_opt.opacity_reg)},
                {"尺度正则", "scale_reg", floatDiff(opt.scale_reg, def_opt.scale_reg)},
                {"尺度衰减幂", "scale_reg_decay_power", floatDiff(opt.scale_reg_decay_power, def_opt.scale_reg_decay_power)},
                {"有效秩正则", "erank_reg", floatDiff(opt.erank_reg, def_opt.erank_reg)},
                {"DC 颜色正则", "dc_reg", floatDiff(opt.dc_reg, def_opt.dc_reg)},
                {"SH 高阶正则", "sh_rest_reg", floatDiff(opt.sh_rest_reg, def_opt.sh_rest_reg)},
                {"天空零空间正则", "sky_nullspace_reg", floatDiff(opt.sky_nullspace_reg, def_opt.sky_nullspace_reg)},
                {"深度一致性正则", "depth_coherence_reg", floatDiff(opt.depth_coherence_reg, def_opt.depth_coherence_reg)},
                {"深度畸变正则", "depth_distortion_weight", floatDiff(opt.depth_distortion_weight, def_opt.depth_distortion_weight)},
                {"深度法线一致性", "normal_consistency_weight", floatDiff(opt.normal_consistency_weight, def_opt.normal_consistency_weight)},
                {"压扁正则", "normal_flatten_weight", floatDiff(opt.normal_flatten_weight, def_opt.normal_flatten_weight)},
                {"几何先验仅更新位置/旋转", "value_only_geometry_grad", opt.value_only_geometry_grad != def_opt.value_only_geometry_grad},
                {"色彩方差权重", "color_variance_weight", floatDiff(opt.color_variance_weight, def_opt.color_variance_weight)},
                {"色彩方差预热步", "color_variance_warmup_iters", opt.color_variance_warmup_iters != def_opt.color_variance_warmup_iters},
                {"梯度损失权重", "gradient_loss_weight", floatDiff(opt.gradient_loss_weight, def_opt.gradient_loss_weight)},
                {"细结构权重", "thin_structure_weight", floatDiff(opt.thin_structure_weight, def_opt.thin_structure_weight)},
                {"GUT 可见透明惩罚", "gut_vis_opacity_entropy_reg", floatDiff(opt.gut_vis_opacity_entropy_reg, def_opt.gut_vis_opacity_entropy_reg)},
            }) &&
            beginPropTable("##TblGeom")) {
            static_assert(static_cast<int>(lfs::core::param::MaskMode::None) == 0);
            static_assert(static_cast<int>(lfs::core::param::MaskMode::Segment) == 1);
            static_assert(static_cast<int>(lfs::core::param::MaskMode::Ignore) == 2);
            static_assert(static_cast<int>(lfs::core::param::MaskMode::SegmentAndIgnore) == 3);
            static_assert(static_cast<int>(lfs::core::param::MaskMode::AlphaConsistent) == 4);
            propRow("Mask 模式", "mask_mode segment_and_ignore", "语义分割或忽略区域的 Mask 应用方式",
                    opt.mask_mode != def_opt.mask_mode,
                    [&]() { opt.mask_mode = def_opt.mask_mode; },
                    [&]() {
                        constexpr const char* kMaskModes[] = {"None", "Segment", "Ignore", "SegmentAndIgnore", "AlphaConsistent"};
                        int mask_idx = std::clamp(static_cast<int>(opt.mask_mode), 0, 4);
                        if (theme::combo("##mask_mode", &mask_idx, kMaskModes, IM_ARRAYSIZE(kMaskModes)))
                            opt.mask_mode = static_cast<lfs::core::param::MaskMode>(mask_idx);
                    });
            if (mask_active || show_conditional_matches) {
                childRow("反转 Mask", "invert_masks", "将加载的 Mask 黑白区域反转",
                         ds.invert_masks != def_ds.invert_masks,
                         [&]() {
                             ds.invert_masks = def_ds.invert_masks;
                             opt.invert_masks = ds.invert_masks;
                         },
                         [&]() {
                             if (theme::toggleSwitch("##invert_masks", &ds.invert_masks))
                                 opt.invert_masks = ds.invert_masks;
                         });
                childRow("Mask 阈值", "mask_threshold", "灰度 Mask 二值化判定阈值 (0.0~1.0)",
                         floatDiff(ds.mask_threshold, def_ds.mask_threshold),
                         [&]() {
                             ds.mask_threshold = def_ds.mask_threshold;
                             opt.mask_threshold = ds.mask_threshold;
                         },
                         [&]() {
                             if (ImGui::SliderFloat("##mask_threshold", &ds.mask_threshold, 0.0f, 1.0f, "%.2f"))
                                 opt.mask_threshold = ds.mask_threshold;
                         });
                childRow("Mask 透明惩罚", "mask_opacity_penalty_weight", "惩罚前景 Mask 区域外产生不透明高斯",
                         floatDiff(opt.mask_opacity_penalty_weight, def_opt.mask_opacity_penalty_weight),
                         [&]() { opt.mask_opacity_penalty_weight = def_opt.mask_opacity_penalty_weight; },
                         [&]() { ImGui::InputFloat("##mask_opacity_penalty_weight", &opt.mask_opacity_penalty_weight, 0.0f, 0.0f, "%.3f"); });
                childRow("Mask 惩罚幂次", "mask_opacity_penalty_power", "Mask 不透明度惩罚项的非线性幂次",
                         floatDiff(opt.mask_opacity_penalty_power, def_opt.mask_opacity_penalty_power),
                         [&]() { opt.mask_opacity_penalty_power = def_opt.mask_opacity_penalty_power; },
                         [&]() { ImGui::InputFloat("##mask_opacity_penalty_power", &opt.mask_opacity_penalty_power, 0.0f, 0.0f, "%.2f"); });
                childRow("Alpha 作 Mask", "use_alpha_as_mask", "自动提取 RGBA PNG 透明通道作为 Mask",
                         opt.use_alpha_as_mask != def_opt.use_alpha_as_mask,
                         [&]() { opt.use_alpha_as_mask = def_opt.use_alpha_as_mask; },
                         [&]() { theme::toggleSwitch("##use_alpha_as_mask", &opt.use_alpha_as_mask); });
            }

            propRow("深度先验 Loss", "use_depth_loss", "使用外部深度先验图监督几何结构",
                    opt.use_depth_loss != def_opt.use_depth_loss,
                    [&]() { opt.use_depth_loss = def_opt.use_depth_loss; },
                    [&]() { theme::toggleSwitch("##use_depth_loss", &opt.use_depth_loss); });
            if (opt.use_depth_loss || show_conditional_matches) {
                childRow("深度 Loss 权重", "depth_loss_weight", "外部深度先验监督损失权重",
                         floatDiff(opt.depth_loss_weight, def_opt.depth_loss_weight),
                         [&]() { opt.depth_loss_weight = def_opt.depth_loss_weight; },
                         [&]() { ImGui::InputFloat("##depth_loss_weight", &opt.depth_loss_weight, 0.0f, 0.0f, "%.3f"); });
                childRow("深度 Loss 模式", "depth_loss_mode", "深度先验对齐模式 (ssi 自动检测 / 视差 / 绝对深度)",
                         opt.depth_loss_mode != def_opt.depth_loss_mode,
                         [&]() { opt.depth_loss_mode = def_opt.depth_loss_mode; },
                         [&]() {
                             constexpr const char* kDepthModes[] = {"ssi", "ssi-disparity", "ssi-depth"};
                             int idx = 0;
                             if (opt.depth_loss_mode == "ssi-disparity")
                                 idx = 1;
                             else if (opt.depth_loss_mode == "ssi-depth")
                                 idx = 2;
                             if (theme::combo("##depth_loss_mode", &idx, kDepthModes, IM_ARRAYSIZE(kDepthModes)))
                                 opt.depth_loss_mode = kDepthModes[idx];
                         });
                childRow("自动生成深度图", "depth_auto_generate", "缺少深度图时使用 MoGe-2 自动生成",
                         opt.depth_auto_generate != def_opt.depth_auto_generate,
                         [&]() { opt.depth_auto_generate = def_opt.depth_auto_generate; },
                         [&]() { theme::toggleSwitch("##depth_auto_generate", &opt.depth_auto_generate); });
            }

            propRow("法线先验 Loss", "use_normal_loss", "使用外部法线先验图监督表面朝向",
                    opt.use_normal_loss != def_opt.use_normal_loss,
                    [&]() { opt.use_normal_loss = def_opt.use_normal_loss; },
                    [&]() { theme::toggleSwitch("##use_normal_loss", &opt.use_normal_loss); });
            if (opt.use_normal_loss || show_conditional_matches) {
                childRow("法线 Loss 权重", "normal_loss_weight", "外部法线先验监督损失权重",
                         floatDiff(opt.normal_loss_weight, def_opt.normal_loss_weight),
                         [&]() { opt.normal_loss_weight = def_opt.normal_loss_weight; },
                         [&]() { ImGui::InputFloat("##normal_loss_weight", &opt.normal_loss_weight, 0.0f, 0.0f, "%.4f"); });

                static_assert(static_cast<int>(lfs::core::param::NormalLossSpace::Auto) == 0);
                static_assert(static_cast<int>(lfs::core::param::NormalLossSpace::CameraOpenCV) == 1);
                static_assert(static_cast<int>(lfs::core::param::NormalLossSpace::CameraOpenGL) == 2);
                static_assert(static_cast<int>(lfs::core::param::NormalLossSpace::World) == 3);
                childRow("法线坐标系", "normal_loss_space", "输入法线贴图所处的坐标空间约定",
                         opt.normal_loss_space != def_opt.normal_loss_space,
                         [&]() { opt.normal_loss_space = def_opt.normal_loss_space; },
                         [&]() {
                             constexpr const char* kNormalSpaces[] = {"自动 (auto)", "camera-opencv", "camera-opengl", "world"};
                             int idx = std::clamp(static_cast<int>(opt.normal_loss_space), 0, 3);
                             if (theme::combo("##normal_loss_space", &idx, kNormalSpaces, IM_ARRAYSIZE(kNormalSpaces)))
                                 opt.normal_loss_space = static_cast<lfs::core::param::NormalLossSpace>(idx);
                         });
                childRow("法线起止进度", "normal_start_fraction normal_end_fraction",
                         "法线先验监督生效的训练总进度比例区间 [start, end]",
                         normal_frac_mod,
                         [&]() {
                             opt.normal_start_fraction = def_opt.normal_start_fraction;
                             opt.normal_end_fraction = def_opt.normal_end_fraction;
                         },
                         [&]() {
                             if (ImGui::DragFloatRange2("##normal_frac_range",
                                                        &opt.normal_start_fraction, &opt.normal_end_fraction,
                                                        0.01f, 0.0f, 1.0f, "起: %.2f", "止: %.2f")) {
                                 opt.normal_start_fraction = std::clamp(opt.normal_start_fraction, 0.0f, 1.0f);
                                 opt.normal_end_fraction = std::clamp(opt.normal_end_fraction, opt.normal_start_fraction, 1.0f);
                             }
                         });
                childRow("自动生成法线图", "normal_auto_generate", "缺少法线图时使用 MoGe-2 自动生成",
                         opt.normal_auto_generate != def_opt.normal_auto_generate,
                         [&]() { opt.normal_auto_generate = def_opt.normal_auto_generate; },
                         [&]() { theme::toggleSwitch("##normal_auto_generate", &opt.normal_auto_generate); });
                childRow("法线双边网格", "use_normal_bilateral_grid", "为法线监督启用局部双边平滑网格校正",
                         opt.use_normal_bilateral_grid != def_opt.use_normal_bilateral_grid,
                         [&]() { opt.use_normal_bilateral_grid = def_opt.use_normal_bilateral_grid; },
                         [&]() { theme::toggleSwitch("##use_normal_bilateral_grid", &opt.use_normal_bilateral_grid); });
                if ((opt.use_normal_loss && opt.use_normal_bilateral_grid) || show_conditional_matches) {
                    childRow("法线网格 LR", "normal_bilateral_grid_lr", "法线双边网格学习率",
                             floatDiff(opt.normal_bilateral_grid_lr, def_opt.normal_bilateral_grid_lr),
                             [&]() { opt.normal_bilateral_grid_lr = def_opt.normal_bilateral_grid_lr; },
                             [&]() { ImGui::InputFloat("##normal_bgrid_lr", &opt.normal_bilateral_grid_lr, 0.0f, 0.0f, "%.4f"); });
                    childRow("法线网格 TV", "normal_bilateral_grid_tv_weight", "法线双边网格 TV 平滑权重",
                             floatDiff(opt.normal_bilateral_grid_tv_weight, def_opt.normal_bilateral_grid_tv_weight),
                             [&]() { opt.normal_bilateral_grid_tv_weight = def_opt.normal_bilateral_grid_tv_weight; },
                             [&]() { ImGui::InputFloat("##normal_bgrid_tv", &opt.normal_bilateral_grid_tv_weight, 0.0f, 0.0f, "%.2f"); });
                }
            }

            propRow("去畸变", "undistort", "对输入的畸变相机模型执行实时去畸变",
                    opt.undistort != def_opt.undistort,
                    [&]() { opt.undistort = def_opt.undistort; },
                    [&]() { theme::toggleSwitch("##undistort", &opt.undistort); });
            propRow("透明度正则", "opacity_reg", "抑制低贡献透明飘浮物的 L1 正则权重",
                    floatDiff(opt.opacity_reg, def_opt.opacity_reg),
                    [&]() { opt.opacity_reg = def_opt.opacity_reg; },
                    [&]() { ImGui::InputFloat("##opacity_reg", &opt.opacity_reg, 0.0f, 0.0f, "%.4f"); });
            propRow("尺度正则", "scale_reg", "抑制过大针状/面片高斯的尺度惩罚权重",
                    floatDiff(opt.scale_reg, def_opt.scale_reg),
                    [&]() { opt.scale_reg = def_opt.scale_reg; },
                    [&]() { ImGui::InputFloat("##scale_reg", &opt.scale_reg, 0.0f, 0.0f, "%.4f"); });
            propRow("尺度衰减幂", "scale_reg_decay_power", "尺度正则随训练进度的衰减幂次",
                    floatDiff(opt.scale_reg_decay_power, def_opt.scale_reg_decay_power),
                    [&]() { opt.scale_reg_decay_power = def_opt.scale_reg_decay_power; },
                    [&]() { ImGui::InputFloat("##scale_reg_decay_power", &opt.scale_reg_decay_power, 0.0f, 0.0f, "%.2f"); });
            propRow("有效秩正则", "erank_reg", "鼓励高斯呈现贴合表面的扁平各向异性",
                    floatDiff(opt.erank_reg, def_opt.erank_reg),
                    [&]() { opt.erank_reg = def_opt.erank_reg; },
                    [&]() { ImGui::InputFloat("##erank_reg", &opt.erank_reg, 0.0f, 0.0f, "%.4f"); });
            propRow("DC 颜色正则", "dc_reg", "球谐零阶直流颜色分量的正则约束",
                    floatDiff(opt.dc_reg, def_opt.dc_reg),
                    [&]() { opt.dc_reg = def_opt.dc_reg; },
                    [&]() { ImGui::InputFloat("##dc_reg", &opt.dc_reg, 0.0f, 0.0f, "%.4f"); });
            propRow("SH 高阶正则", "sh_rest_reg", "抑制高频视角依赖颜色过拟合",
                    floatDiff(opt.sh_rest_reg, def_opt.sh_rest_reg),
                    [&]() { opt.sh_rest_reg = def_opt.sh_rest_reg; },
                    [&]() { ImGui::InputFloat("##sh_rest_reg", &opt.sh_rest_reg, 0.0f, 0.0f, "%.4f"); });
            propRow("天空零空间正则", "sky_nullspace_reg", "约束天空球与前景高斯之间的正交分离",
                    floatDiff(opt.sky_nullspace_reg, def_opt.sky_nullspace_reg),
                    [&]() { opt.sky_nullspace_reg = def_opt.sky_nullspace_reg; },
                    [&]() { ImGui::InputFloat("##sky_nullspace_reg", &opt.sky_nullspace_reg, 0.0f, 0.0f, "%.4f"); });
            propRow("深度一致性正则", "depth_coherence_reg", "平滑相邻像素渲染深度的空间一致性",
                    floatDiff(opt.depth_coherence_reg, def_opt.depth_coherence_reg),
                    [&]() { opt.depth_coherence_reg = def_opt.depth_coherence_reg; },
                    [&]() { ImGui::InputFloat("##depth_coherence_reg", &opt.depth_coherence_reg, 0.0f, 0.0f, "%.4f"); });
            propRow("深度畸变正则", "depth_distortion_weight", "减少沿射线方向的多层半透明重影",
                    floatDiff(opt.depth_distortion_weight, def_opt.depth_distortion_weight),
                    [&]() { opt.depth_distortion_weight = def_opt.depth_distortion_weight; },
                    [&]() { ImGui::InputFloat("##depth_distortion_weight", &opt.depth_distortion_weight, 0.0f, 0.0f, "%.4f"); });
            propRow("深度法线一致性", "normal_consistency_weight", "强制渲染法线与深度梯度计算法线一致",
                    floatDiff(opt.normal_consistency_weight, def_opt.normal_consistency_weight),
                    [&]() { opt.normal_consistency_weight = def_opt.normal_consistency_weight; },
                    [&]() { ImGui::InputFloat("##normal_consistency_weight", &opt.normal_consistency_weight, 0.0f, 0.0f, "%.4f"); });
            propRow("压扁正则", "normal_flatten_weight", "压平高斯最小轴以形成更清晰的表面",
                    floatDiff(opt.normal_flatten_weight, def_opt.normal_flatten_weight),
                    [&]() { opt.normal_flatten_weight = def_opt.normal_flatten_weight; },
                    [&]() { ImGui::InputFloat("##normal_flatten_weight", &opt.normal_flatten_weight, 0.0f, 0.0f, "%.4f"); });
            propRow("几何先验仅更新位置/旋转", "value_only_geometry_grad", "阻断外部深度/法向梯度进入不透明度以抑制雾化",
                    opt.value_only_geometry_grad != def_opt.value_only_geometry_grad,
                    [&]() { opt.value_only_geometry_grad = def_opt.value_only_geometry_grad; },
                    [&]() { theme::toggleSwitch("##value_only_geometry_grad", &opt.value_only_geometry_grad); });
            propRow("色彩方差权重", "color_variance_weight", "SteadySplats 色彩方差惩罚权重 (0 为关闭)",
                    floatDiff(opt.color_variance_weight, def_opt.color_variance_weight),
                    [&]() { opt.color_variance_weight = def_opt.color_variance_weight; },
                    [&]() { ImGui::SliderFloat("##color_variance_weight", &opt.color_variance_weight, 0.0f, 8.0f, "%.3f"); });
            if (opt.color_variance_weight > 0.0f || show_conditional_matches) {
                childRow("色彩方差预热步", "color_variance_warmup_iters", "启用色彩方差约束前的预热迭代步数",
                         opt.color_variance_warmup_iters != def_opt.color_variance_warmup_iters,
                         [&]() { opt.color_variance_warmup_iters = def_opt.color_variance_warmup_iters; },
                         [&]() { sizeField("##color_variance_warmup_iters", opt.color_variance_warmup_iters, 0, 50.0f); });
            }
            propRow("梯度损失权重", "gradient_loss_weight", "高频图像梯度一致性损失权重 (提升锐利边缘细节)",
                    floatDiff(opt.gradient_loss_weight, def_opt.gradient_loss_weight),
                    [&]() { opt.gradient_loss_weight = def_opt.gradient_loss_weight; },
                    [&]() { ImGui::SliderFloat("##gradient_loss_weight", &opt.gradient_loss_weight, 0.0f, 8.0f, "%.2f"); });
            propRow("细结构权重", "thin_structure_weight", "强化线缆/栏杆等细长结构的保留权重",
                    floatDiff(opt.thin_structure_weight, def_opt.thin_structure_weight),
                    [&]() { opt.thin_structure_weight = def_opt.thin_structure_weight; },
                    [&]() { ImGui::SliderFloat("##thin_structure_weight", &opt.thin_structure_weight, 0.0f, 4.0f, "%.2f"); });
            propRow("GUT 可见透明惩罚", "gut_vis_opacity_entropy_reg", "GUT 下对低可见贡献高斯的透明熵惩罚 (需 MRNF + 误差图)",
                    floatDiff(opt.gut_vis_opacity_entropy_reg, def_opt.gut_vis_opacity_entropy_reg),
                    [&]() { opt.gut_vis_opacity_entropy_reg = def_opt.gut_vis_opacity_entropy_reg; },
                    [&]() { ImGui::InputFloat("##gut_vis_opacity_entropy_reg", &opt.gut_vis_opacity_entropy_reg, 0.0f, 0.0f, "%.4f"); });
            ImGui::EndTable();
        }

        // -----------------------------------------------------------------
        // 5. 学习率与加密策略
        // -----------------------------------------------------------------
        const bool is_mrnf = lfs::core::param::is_mrnf_strategy(opt.strategy);
        if (beginSection("##SecOpt", "学习率与加密策略", false, {
                {"位置学习率", "means_lr", floatDiff(opt.means_lr, def_opt.means_lr)},
                {"末期位置 LR", "means_lr_end", floatDiff(opt.means_lr_end, def_opt.means_lr_end)},
                {"射线深度 LR", "ray_depth_lr", floatDiff(opt.ray_depth_lr, def_opt.ray_depth_lr)},
                {"SH 学习率", "shs_lr", floatDiff(opt.shs_lr, def_opt.shs_lr)},
                {"透明度 LR", "opacity_lr", floatDiff(opt.opacity_lr, def_opt.opacity_lr)},
                {"尺度学习率", "scaling_lr", floatDiff(opt.scaling_lr, def_opt.scaling_lr)},
                {"末期尺度 LR", "scaling_lr_end", floatDiff(opt.scaling_lr_end, def_opt.scaling_lr_end)},
                {"旋转 LR", "rotation_lr", floatDiff(opt.rotation_lr, def_opt.rotation_lr)},
                {"后期 LR 退火", "late_lr_anneal", floatDiff(opt.late_lr_anneal, def_opt.late_lr_anneal)},
                {"DSSIM 权重", "lambda_dssim", floatDiff(opt.lambda_dssim, def_opt.lambda_dssim)},
                {"SH 升阶间隔", "sh_degree_interval", opt.sh_degree_interval != def_opt.sh_degree_interval},
                {"过曝忽略阈值", "loss_saturation_threshold", floatDiff(opt.loss_saturation_threshold, def_opt.loss_saturation_threshold)},
                {"开始加密步", "start_refine", opt.start_refine != def_opt.start_refine},
                {"结束加密步", "stop_refine", opt.stop_refine != def_opt.stop_refine},
                {"加密频率", "refine_every", opt.refine_every != def_opt.refine_every},
                {"重置频率", "reset_every", opt.reset_every != def_opt.reset_every},
                {"最小透明度", "min_opacity", floatDiff(opt.min_opacity, def_opt.min_opacity)},
                {"剪枝阈值", "prune_opacity", floatDiff(opt.prune_opacity, def_opt.prune_opacity)},
                {"初始透明度", "init_opacity", floatDiff(opt.init_opacity, def_opt.init_opacity)},
                {"初始尺度", "init_scaling", floatDiff(opt.init_scaling, def_opt.init_scaling)},
                {"Morton 重排", "morton_reorder_interval", opt.morton_reorder_interval != def_opt.morton_reorder_interval},
                {"MRNF 增长率", "grow_fraction", floatDiff(opt.grow_fraction, def_opt.grow_fraction)},
                {"增长终止步", "grow_until_iter", opt.grow_until_iter != def_opt.grow_until_iter},
                {"透明度衰减", "opacity_decay", floatDiff(opt.opacity_decay, def_opt.opacity_decay)},
                {"仅衰减可见点", "opacity_decay_rendered_only", opt.opacity_decay_rendered_only != def_opt.opacity_decay_rendered_only},
                {"尺度衰减", "scale_decay", floatDiff(opt.scale_decay, def_opt.scale_decay)},
                {"位置噪声权重", "means_noise_weight", floatDiff(opt.means_noise_weight, def_opt.means_noise_weight)},
                {"边界百分位", "bounds_percentile", floatDiff(opt.bounds_percentile, def_opt.bounds_percentile)},
                {"使用误差图", "use_error_map", opt.use_error_map != def_opt.use_error_map},
                {"误差图类型", "densify_error_map", opt.densify_error_map != def_opt.densify_error_map},
                {"使用边缘图", "use_edge_map", opt.use_edge_map != def_opt.use_edge_map},
                {"增长交换", "growth_exchange", opt.growth_exchange != def_opt.growth_exchange},
                {"结构加密权重", "densify_structure_weight", floatDiff(opt.densify_structure_weight, def_opt.densify_structure_weight)},
                {"最大屏幕占比", "max_screen_share", floatDiff(opt.max_screen_share, def_opt.max_screen_share)},
                {"屏幕占比惩罚", "screen_share_penalty", floatDiff(opt.screen_share_penalty, def_opt.screen_share_penalty)},
                {"框外 LR 缩放", "cropbox_lr_scale", floatDiff(opt.cropbox_lr_scale, def_opt.cropbox_lr_scale)},
                {"框外 Loss 权重", "cropbox_loss_weight", floatDiff(opt.cropbox_loss_weight, def_opt.cropbox_loss_weight)},
                {"框内增长比例", "cropbox_growth_inside", floatDiff(opt.cropbox_growth_inside, def_opt.cropbox_growth_inside)},
            }) &&
            beginPropTable("##TblOpt")) {
            propRow("位置学习率", "means_lr", "高斯中心点坐标初始学习率",
                    floatDiff(opt.means_lr, def_opt.means_lr),
                    [&]() { opt.means_lr = def_opt.means_lr; },
                    [&]() { ImGui::InputFloat("##means_lr", &opt.means_lr, 0.0f, 0.0f, "%.2e"); });
            propRow("末期位置 LR", "means_lr_end", "训练结束时位置学习率退火目标值",
                    floatDiff(opt.means_lr_end, def_opt.means_lr_end),
                    [&]() { opt.means_lr_end = def_opt.means_lr_end; },
                    [&]() { ImGui::InputFloat("##means_lr_end", &opt.means_lr_end, 0.0f, 0.0f, "%.2e"); });
            propRow("射线深度 LR", "ray_depth_lr", "沿相机射线方向的位置学习率",
                    floatDiff(opt.ray_depth_lr, def_opt.ray_depth_lr),
                    [&]() { opt.ray_depth_lr = def_opt.ray_depth_lr; },
                    [&]() { ImGui::InputFloat("##ray_depth_lr", &opt.ray_depth_lr, 0.0f, 0.0f, "%.4f"); });
            propRow("SH 学习率", "shs_lr",
                    is_mrnf ? "球谐颜色系数的学习率 (勾选「自动」时按 max_cap 自动缩放)" : "球谐颜色系数的学习率",
                    floatDiff(opt.shs_lr, def_opt.shs_lr),
                    [&]() { opt.shs_lr = def_opt.shs_lr; },
                    [&]() {
                        if (is_mrnf) {
                            drawAutoFloat("##shs_lr_auto", "##shs_lr_disp", opt.shs_lr,
                                          lfs::core::param::OptimizationParameters::auto_mrnf_shs_lr(opt.max_cap),
                                          0.0025f, "自动 (~%.5f)",
                                          [&]() {
                                              if (ImGui::InputFloat("##shs_lr", &opt.shs_lr, 0.0f, 0.0f, "%.5f"))
                                                  opt.shs_lr = std::max(0.0f, opt.shs_lr);
                                          });
                        } else {
                            if (ImGui::InputFloat("##shs_lr", &opt.shs_lr, 0.0f, 0.0f, "%.5f"))
                                opt.shs_lr = std::max(0.0f, opt.shs_lr);
                        }
                    });
            propRow("透明度 LR", "opacity_lr", "高斯不透明度参数学习率",
                    floatDiff(opt.opacity_lr, def_opt.opacity_lr),
                    [&]() { opt.opacity_lr = def_opt.opacity_lr; },
                    [&]() { ImGui::InputFloat("##opacity_lr", &opt.opacity_lr, 0.0f, 0.0f, "%.5f"); });
            propRow("尺度学习率", "scaling_lr", "高斯三轴尺度的初始学习率",
                    floatDiff(opt.scaling_lr, def_opt.scaling_lr),
                    [&]() { opt.scaling_lr = def_opt.scaling_lr; },
                    [&]() { ImGui::InputFloat("##scaling_lr", &opt.scaling_lr, 0.0f, 0.0f, "%.5f"); });
            propRow("末期尺度 LR", "scaling_lr_end", "训练末期高斯尺度学习率退火目标",
                    floatDiff(opt.scaling_lr_end, def_opt.scaling_lr_end),
                    [&]() { opt.scaling_lr_end = def_opt.scaling_lr_end; },
                    [&]() { ImGui::InputFloat("##scaling_lr_end", &opt.scaling_lr_end, 0.0f, 0.0f, "%.5f"); });
            propRow("旋转 LR", "rotation_lr", "高斯四元数旋转学习率",
                    floatDiff(opt.rotation_lr, def_opt.rotation_lr),
                    [&]() { opt.rotation_lr = def_opt.rotation_lr; },
                    [&]() { ImGui::InputFloat("##rotation_lr", &opt.rotation_lr, 0.0f, 0.0f, "%.5f"); });
            propRow("后期 LR 退火", "late_lr_anneal", "训练后期全局学习率衰减系数",
                    floatDiff(opt.late_lr_anneal, def_opt.late_lr_anneal),
                    [&]() { opt.late_lr_anneal = def_opt.late_lr_anneal; },
                    [&]() { ImGui::InputFloat("##late_lr_anneal", &opt.late_lr_anneal, 0.0f, 0.0f, "%.3f"); });
            propRow("DSSIM 权重", "lambda_dssim", "结构相似性损失在总损失中的权重 (0~1)",
                    floatDiff(opt.lambda_dssim, def_opt.lambda_dssim),
                    [&]() { opt.lambda_dssim = def_opt.lambda_dssim; },
                    [&]() { ImGui::SliderFloat("##lambda_dssim", &opt.lambda_dssim, 0.0f, 1.0f, "%.2f"); });
            propRow("SH 升阶间隔", "sh_degree_interval", "每隔多少步开放更高一阶的球谐系数",
                    opt.sh_degree_interval != def_opt.sh_degree_interval,
                    [&]() { opt.sh_degree_interval = def_opt.sh_degree_interval; },
                    [&]() {
                        int v = static_cast<int>(opt.sh_degree_interval);
                        if (ImGui::DragInt("##sh_degree_interval", &v, 50.0f, 100, 10000))
                            opt.sh_degree_interval = static_cast<size_t>(std::max(100, v));
                    });
            propRow("过曝忽略阈值", "loss_saturation_threshold", "高于该亮度的过曝像素不计入重建损失",
                    floatDiff(opt.loss_saturation_threshold, def_opt.loss_saturation_threshold),
                    [&]() { opt.loss_saturation_threshold = def_opt.loss_saturation_threshold; },
                    [&]() { ImGui::SliderFloat("##loss_saturation_threshold", &opt.loss_saturation_threshold, 0.0f, 1.0f, "%.2f"); });

            propRow("开始加密步", "start_refine", "开始执行分裂/克隆加密的迭代步",
                    opt.start_refine != def_opt.start_refine,
                    [&]() { opt.start_refine = def_opt.start_refine; },
                    [&]() { sizeField("##start_refine", opt.start_refine, 0, 50.0f); });
            propRow("结束加密步", "stop_refine", "停止分裂/克隆加密的迭代步",
                    opt.stop_refine != def_opt.stop_refine,
                    [&]() { opt.stop_refine = def_opt.stop_refine; },
                    [&]() { sizeField("##stop_refine", opt.stop_refine, 0, 200.0f); });
            propRow("加密频率", "refine_every", "每隔多少步执行一次加密与剪枝",
                    opt.refine_every != def_opt.refine_every,
                    [&]() { opt.refine_every = def_opt.refine_every; },
                    [&]() { sizeField("##refine_every", opt.refine_every, 10, 10.0f); });
            propRow("重置频率", "reset_every", "周期性重置高透明度的步数间隔",
                    opt.reset_every != def_opt.reset_every,
                    [&]() { opt.reset_every = def_opt.reset_every; },
                    [&]() { sizeField("##reset_every", opt.reset_every, 1, 100.0f); });
            propRow("最小透明度", "min_opacity", "低于此不透明度的高斯将被剪枝剔除",
                    floatDiff(opt.min_opacity, def_opt.min_opacity),
                    [&]() { opt.min_opacity = def_opt.min_opacity; },
                    [&]() { ImGui::InputFloat("##min_opacity", &opt.min_opacity, 0.0f, 0.0f, "%.4f"); });
            propRow("剪枝阈值", "prune_opacity", "策略剪枝阶段使用的不透明度阈值",
                    floatDiff(opt.prune_opacity, def_opt.prune_opacity),
                    [&]() { opt.prune_opacity = def_opt.prune_opacity; },
                    [&]() { ImGui::InputFloat("##prune_opacity", &opt.prune_opacity, 0.0f, 0.0f, "%.4f"); });
            propRow("初始透明度", "init_opacity", "新建高斯点的初始不透明度",
                    floatDiff(opt.init_opacity, def_opt.init_opacity),
                    [&]() { opt.init_opacity = def_opt.init_opacity; },
                    [&]() { ImGui::SliderFloat("##init_opacity", &opt.init_opacity, 0.01f, 0.99f, "%.2f"); });
            propRow("初始尺度", "init_scaling", "新建高斯点的初始尺度缩放倍率",
                    floatDiff(opt.init_scaling, def_opt.init_scaling),
                    [&]() { opt.init_scaling = def_opt.init_scaling; },
                    [&]() { ImGui::InputFloat("##init_scaling", &opt.init_scaling, 0.0f, 0.0f, "%.3f"); });
            propRow("Morton 重排", "morton_reorder_interval", "按空间 Morton 码重排显存顺序的步数间隔",
                    opt.morton_reorder_interval != def_opt.morton_reorder_interval,
                    [&]() { opt.morton_reorder_interval = def_opt.morton_reorder_interval; },
                    [&]() { sizeField("##morton_reorder_interval", opt.morton_reorder_interval, 0, 100.0f); });
            propRow("MRNF 增长率", "grow_fraction",
                    is_mrnf ? "每次加密新增高斯点的比例 (勾选「自动」时按 max_cap 自动推算)" : "每次加密新增高斯点的比例",
                    floatDiff(opt.grow_fraction, def_opt.grow_fraction),
                    [&]() { opt.grow_fraction = def_opt.grow_fraction; },
                    [&]() {
                        if (is_mrnf) {
                            drawAutoFloat("##grow_frac_auto", "##grow_frac_disp", opt.grow_fraction,
                                          lfs::core::param::OptimizationParameters::auto_mrnf_grow_fraction(opt.max_cap),
                                          0.0758f, "自动 (~%.4f)",
                                          [&]() { ImGui::SliderFloat("##grow_fraction", &opt.grow_fraction, 0.01f, 0.25f, "%.3f"); });
                        } else {
                            ImGui::SliderFloat("##grow_fraction", &opt.grow_fraction, 0.01f, 0.25f, "%.3f");
                        }
                    });
            propRow("增长终止步", "grow_until_iter", "MRNF 停止增加高斯数量的目标步数",
                    opt.grow_until_iter != def_opt.grow_until_iter,
                    [&]() { opt.grow_until_iter = def_opt.grow_until_iter; },
                    [&]() { sizeField("##grow_until_iter", opt.grow_until_iter, 0, 200.0f); });
            propRow("透明度衰减", "opacity_decay", "每步对不透明度施加的微小衰减率",
                    floatDiff(opt.opacity_decay, def_opt.opacity_decay),
                    [&]() { opt.opacity_decay = def_opt.opacity_decay; },
                    [&]() { ImGui::InputFloat("##opacity_decay", &opt.opacity_decay, 0.0f, 0.0f, "%.5f"); });
            propRow("仅衰减可见点", "opacity_decay_rendered_only", "仅对当前视角可见的高斯应用透明度衰减",
                    opt.opacity_decay_rendered_only != def_opt.opacity_decay_rendered_only,
                    [&]() { opt.opacity_decay_rendered_only = def_opt.opacity_decay_rendered_only; },
                    [&]() { theme::toggleSwitch("##opacity_decay_rendered_only", &opt.opacity_decay_rendered_only); });
            propRow("尺度衰减", "scale_decay", "每步对高斯尺度施加的正则衰减率",
                    floatDiff(opt.scale_decay, def_opt.scale_decay),
                    [&]() { opt.scale_decay = def_opt.scale_decay; },
                    [&]() { ImGui::InputFloat("##scale_decay", &opt.scale_decay, 0.0f, 0.0f, "%.5f"); });
            propRow("位置噪声权重", "means_noise_weight", "MCMC / MRNF 探索性位置扰动噪声强度",
                    floatDiff(opt.means_noise_weight, def_opt.means_noise_weight),
                    [&]() { opt.means_noise_weight = def_opt.means_noise_weight; },
                    [&]() { ImGui::DragFloat("##means_noise_weight", &opt.means_noise_weight, 1.0f, 0.0f, 1000.0f, "%.1f"); });
            propRow("边界百分位", "bounds_percentile", "估计场景有效范围时保留的相机/点云百分位",
                    floatDiff(opt.bounds_percentile, def_opt.bounds_percentile),
                    [&]() { opt.bounds_percentile = def_opt.bounds_percentile; },
                    [&]() { ImGui::SliderFloat("##bounds_percentile", &opt.bounds_percentile, 0.5f, 1.0f, "%.2f"); });
            propRow("使用误差图", "use_error_map", "利用像素重建误差图引导加密采样",
                    opt.use_error_map != def_opt.use_error_map,
                    [&]() { opt.use_error_map = def_opt.use_error_map; },
                    [&]() { theme::toggleSwitch("##use_error_map", &opt.use_error_map); });
            if (opt.use_error_map || show_conditional_matches) {
                static_assert(static_cast<int>(lfs::core::param::DensifyErrorMap::Ssim) == 0);
                static_assert(static_cast<int>(lfs::core::param::DensifyErrorMap::SsimCs) == 1);
                childRow("误差图类型", "densify_error_map", "误差引导加密使用的 SSIM 指标形式",
                         opt.densify_error_map != def_opt.densify_error_map,
                         [&]() { opt.densify_error_map = def_opt.densify_error_map; },
                         [&]() {
                             constexpr const char* kErrorMaps[] = {"SSIM (ssim)", "SSIM-CS (ssim_cs)"};
                             int idx = std::clamp(static_cast<int>(opt.densify_error_map), 0, 1);
                             if (theme::combo("##densify_error_map", &idx, kErrorMaps, IM_ARRAYSIZE(kErrorMaps)))
                                 opt.densify_error_map = static_cast<lfs::core::param::DensifyErrorMap>(idx);
                         });
            }
            propRow("使用边缘图", "use_edge_map", "利用图像梯度边缘引导加密采样",
                    opt.use_edge_map != def_opt.use_edge_map,
                    [&]() { opt.use_edge_map = def_opt.use_edge_map; },
                    [&]() { theme::toggleSwitch("##use_edge_map", &opt.use_edge_map); });
            propRow("增长交换", "growth_exchange", "达到点数上限后置换低贡献高斯以维持加密增长",
                    opt.growth_exchange != def_opt.growth_exchange,
                    [&]() { opt.growth_exchange = def_opt.growth_exchange; },
                    [&]() { theme::toggleSwitch("##growth_exchange", &opt.growth_exchange); });
            propRow("结构加密权重", "densify_structure_weight", "高频结构梯度引导加密采样的权重 (0~4)",
                    floatDiff(opt.densify_structure_weight, def_opt.densify_structure_weight),
                    [&]() { opt.densify_structure_weight = def_opt.densify_structure_weight; },
                    [&]() { ImGui::SliderFloat("##densify_structure_weight", &opt.densify_structure_weight, 0.0f, 4.0f, "%.2f"); });
            propRow("最大屏幕占比", "max_screen_share", "单个高斯允许覆盖的最大屏幕比例阈值",
                    floatDiff(opt.max_screen_share, def_opt.max_screen_share),
                    [&]() { opt.max_screen_share = def_opt.max_screen_share; },
                    [&]() { ImGui::SliderFloat("##max_screen_share", &opt.max_screen_share, 0.0f, 1.0f, "%.2f"); });
            propRow("屏幕占比惩罚", "screen_share_penalty", "超出最大屏幕占比时的惩罚权重",
                    floatDiff(opt.screen_share_penalty, def_opt.screen_share_penalty),
                    [&]() { opt.screen_share_penalty = def_opt.screen_share_penalty; },
                    [&]() { ImGui::InputFloat("##screen_share_penalty", &opt.screen_share_penalty, 0.0f, 0.0f, "%.2f"); });
            propRow("框外 LR 缩放", "cropbox_lr_scale", "CropBox 外部高斯学习率缩放因子",
                    floatDiff(opt.cropbox_lr_scale, def_opt.cropbox_lr_scale),
                    [&]() { opt.cropbox_lr_scale = def_opt.cropbox_lr_scale; },
                    [&]() { ImGui::SliderFloat("##cropbox_lr_scale", &opt.cropbox_lr_scale, 0.0f, 1.0f, "%.2f"); });
            propRow("框外 Loss 权重", "cropbox_loss_weight", "CropBox 外部像素的损失权重比例",
                    floatDiff(opt.cropbox_loss_weight, def_opt.cropbox_loss_weight),
                    [&]() { opt.cropbox_loss_weight = def_opt.cropbox_loss_weight; },
                    [&]() { ImGui::SliderFloat("##cropbox_loss_weight", &opt.cropbox_loss_weight, 0.0f, 1.0f, "%.2f"); });
            propRow("框内增长比例", "cropbox_growth_inside", "优先在 CropBox 核心区域内分配的新增高斯比例",
                    floatDiff(opt.cropbox_growth_inside, def_opt.cropbox_growth_inside),
                    [&]() { opt.cropbox_growth_inside = def_opt.cropbox_growth_inside; },
                    [&]() { ImGui::SliderFloat("##cropbox_growth_inside", &opt.cropbox_growth_inside, 0.0f, 1.0f, "%.2f"); });
            ImGui::EndTable();
        }

        // -----------------------------------------------------------------
        // 6. 评估、快照与稀疏化
        // -----------------------------------------------------------------
        if (beginSection("##SecEvalSpa", "评估、快照与稀疏化", false, {
                {"测试集评估", "enable_eval", opt.enable_eval != def_opt.enable_eval},
                {"验证集间隔", "test_every", ds.test_every != def_ds.test_every},
                {"评估全部图片", "eval_all", opt.eval_all != def_opt.eval_all},
                {"评估节点步数", "eval_steps", opt.eval_steps != def_opt.eval_steps},
                {"保存评估对比图", "enable_save_eval_images", opt.enable_save_eval_images != def_opt.enable_save_eval_images},
                {"评估图像空间", "eval_space", opt.eval_space != def_opt.eval_space},
                {"评估量化位深", "eval_bit_depth", opt.eval_bit_depth != def_opt.eval_bit_depth},
                {"计算 FLIP 误差", "eval_flip", opt.eval_flip != def_opt.eval_flip},
                {"保存节点步数", "save_steps", opt.save_steps != def_opt.save_steps},
                {"保留全部快照", "keep_all_checkpoints", opt.keep_all_checkpoints != def_opt.keep_all_checkpoints},
                {"步数缩放系数", "steps_scaler", floatDiff(opt.steps_scaler, def_opt.steps_scaler)},
                {"启用稀疏化 (POPSpa)", "enable_sparsity", opt.enable_sparsity != def_opt.enable_sparsity},
                {"稀疏化目标点数", "popspa_target_count", opt.popspa_target_count != def_opt.popspa_target_count},
                {"稀疏化步数", "popspa_sparsify_steps", opt.popspa_sparsify_steps != def_opt.popspa_sparsify_steps},
                {"稀疏后微调步数", "popspa_refine_steps", opt.popspa_refine_steps != def_opt.popspa_refine_steps},
            }) &&
            beginPropTable("##TblEvalSpa")) {
            propRow("测试集评估", "enable_eval", "在评估节点自动计算验证集 PSNR / SSIM",
                    opt.enable_eval != def_opt.enable_eval,
                    [&]() { opt.enable_eval = def_opt.enable_eval; },
                    [&]() { theme::toggleSwitch("##enable_eval", &opt.enable_eval); });
            if (opt.enable_eval || show_conditional_matches) {
                childRow("验证集间隔", "test_every", "每 N 张图像抽取 1 张作为验证集",
                         ds.test_every != def_ds.test_every,
                         [&]() { ds.test_every = def_ds.test_every; },
                         [&]() {
                             if (ImGui::DragInt("##test_every", &ds.test_every, 0.25f, 1, 200))
                                 ds.test_every = std::max(1, ds.test_every);
                         });
                childRow("评估全部图片", "eval_all", "评估阶段同时统计训练集与验证集全量图片",
                         opt.eval_all != def_opt.eval_all,
                         [&]() { opt.eval_all = def_opt.eval_all; },
                         [&]() { theme::toggleSwitch("##eval_all", &opt.eval_all); });
                childRow("评估节点步数", "eval_steps", "逗号分隔的自动评估迭代步数列表",
                         opt.eval_steps != def_opt.eval_steps,
                         [&]() {
                             opt.eval_steps = def_opt.eval_steps;
                             steps_synced_ = false;
                         },
                         [&]() {
                             if (ImGui::InputText("##eval_steps", eval_steps_buf_, sizeof(eval_steps_buf_))) {
                                 opt.eval_steps = parseStepList(eval_steps_buf_);
                                 last_eval_hash_ = hashSteps(opt.eval_steps);
                             }
                         });
                childRow("保存评估对比图", "enable_save_eval_images", "评估时将渲染结果保存到输出目录",
                         opt.enable_save_eval_images != def_opt.enable_save_eval_images,
                         [&]() { opt.enable_save_eval_images = def_opt.enable_save_eval_images; },
                         [&]() { theme::toggleSwitch("##enable_save_eval_images", &opt.enable_save_eval_images); });

                static_assert(static_cast<int>(lfs::core::param::EvalSpace::Distorted) == 0);
                static_assert(static_cast<int>(lfs::core::param::EvalSpace::Undistorted) == 1);
                childRow("评估图像空间", "eval_space", "评估指标对齐的参考图像空间",
                         opt.eval_space != def_opt.eval_space,
                         [&]() { opt.eval_space = def_opt.eval_space; },
                         [&]() {
                             constexpr const char* kEvalSpaces[] = {"畸变原图 (distorted)", "去畸变 (undistorted)"};
                             int idx = std::clamp(static_cast<int>(opt.eval_space), 0, 1);
                             if (theme::combo("##eval_space", &idx, kEvalSpaces, IM_ARRAYSIZE(kEvalSpaces)))
                                 opt.eval_space = static_cast<lfs::core::param::EvalSpace>(idx);
                         });

                static_assert(static_cast<int>(lfs::core::param::EvalBitDepth::Auto) == 0);
                static_assert(static_cast<int>(lfs::core::param::EvalBitDepth::Eight) == 1);
                static_assert(static_cast<int>(lfs::core::param::EvalBitDepth::Sixteen) == 2);
                static_assert(static_cast<int>(lfs::core::param::EvalBitDepth::Float) == 3);
                childRow("评估量化位深", "eval_bit_depth", "计算指标前对渲染图像的量化位深",
                         opt.eval_bit_depth != def_opt.eval_bit_depth,
                         [&]() { opt.eval_bit_depth = def_opt.eval_bit_depth; },
                         [&]() {
                             constexpr const char* kBitDepths[] = {"自动 (auto)", "8-bit", "16-bit", "Float"};
                             int idx = std::clamp(static_cast<int>(opt.eval_bit_depth), 0, 3);
                             if (theme::combo("##eval_bit_depth", &idx, kBitDepths, IM_ARRAYSIZE(kBitDepths)))
                                 opt.eval_bit_depth = static_cast<lfs::core::param::EvalBitDepth>(idx);
                         });
                childRow("计算 FLIP 误差", "eval_flip", "评估时同步计算 NVIDIA FLIP 感知误差并输出误差图",
                         opt.eval_flip != def_opt.eval_flip,
                         [&]() { opt.eval_flip = def_opt.eval_flip; },
                         [&]() { theme::toggleSwitch("##eval_flip", &opt.eval_flip); });
            }

            propRow("保存节点步数", "save_steps", "逗号分隔的自动导出快照迭代步数列表",
                    opt.save_steps != def_opt.save_steps,
                    [&]() {
                        opt.save_steps = def_opt.save_steps;
                        steps_synced_ = false;
                    },
                    [&]() {
                        if (ImGui::InputText("##save_steps", save_steps_buf_, sizeof(save_steps_buf_))) {
                            opt.save_steps = parseStepList(save_steps_buf_);
                            last_save_hash_ = hashSteps(opt.save_steps);
                        }
                    });
            propRow("保留全部快照", "keep_all_checkpoints", "保留所有保存步数的检查点而非仅保留最新",
                    opt.keep_all_checkpoints != def_opt.keep_all_checkpoints,
                    [&]() { opt.keep_all_checkpoints = def_opt.keep_all_checkpoints; },
                    [&]() { theme::toggleSwitch("##keep_all_checkpoints", &opt.keep_all_checkpoints); });
            propRow("步数缩放系数", "steps_scaler", "按比例整体缩放加密与评估调度步数",
                    floatDiff(opt.steps_scaler, def_opt.steps_scaler),
                    [&]() {
                        editing_steps_scaler_ = false;
                        applyStepsScaler(def_opt.steps_scaler);
                    },
                    [&]() {
                        if (!editing_steps_scaler_) {
                            steps_scaler_draft_ = opt.steps_scaler;
                        }
                        ImGui::InputFloat("##steps_scaler", &steps_scaler_draft_, 0.0f, 0.0f, "%.2f");
                        if (ImGui::IsItemActivated()) {
                            editing_steps_scaler_ = true;
                        }
                        if (ImGui::IsItemDeactivatedAfterEdit()) {
                            applyStepsScaler(steps_scaler_draft_);
                            editing_steps_scaler_ = false;
                        } else if (ImGui::IsItemDeactivated()) {
                            editing_steps_scaler_ = false;
                        }
                    });
            propRow("启用稀疏化 (POPSpa)", "enable_sparsity", "启用 POPSpa 高斯点数压缩稀疏化",
                    opt.enable_sparsity != def_opt.enable_sparsity,
                    [&]() { opt.enable_sparsity = def_opt.enable_sparsity; },
                    [&]() { theme::toggleSwitch("##enable_sparsity", &opt.enable_sparsity); });
            if (opt.enable_sparsity || show_conditional_matches) {
                childRow("稀疏化目标点数", "popspa_target_count", "稀疏化压缩后的期望保留高斯数量",
                         opt.popspa_target_count != def_opt.popspa_target_count,
                         [&]() { opt.popspa_target_count = def_opt.popspa_target_count; },
                         [&]() {
                             if (ImGui::DragInt("##popspa_target_count", &opt.popspa_target_count, 4000.0f, 1000, 5000000))
                                 opt.popspa_target_count = std::max(1000, opt.popspa_target_count);
                         });
                childRow("稀疏化步数", "popspa_sparsify_steps", "POPSpa ADMM 稀疏化压缩迭代步数",
                         opt.popspa_sparsify_steps != def_opt.popspa_sparsify_steps,
                         [&]() { opt.popspa_sparsify_steps = def_opt.popspa_sparsify_steps; },
                         [&]() {
                             if (ImGui::DragInt("##popspa_sparsify_steps", &opt.popspa_sparsify_steps, 100.0f, 0, 50000))
                                 opt.popspa_sparsify_steps = std::max(0, opt.popspa_sparsify_steps);
                         });
                childRow("稀疏后微调步数", "popspa_refine_steps", "剪枝完成后恢复外观质量的微调步数",
                         opt.popspa_refine_steps != def_opt.popspa_refine_steps,
                         [&]() { opt.popspa_refine_steps = def_opt.popspa_refine_steps; },
                         [&]() {
                             if (ImGui::DragInt("##popspa_refine_steps", &opt.popspa_refine_steps, 100.0f, 0, 50000))
                                 opt.popspa_refine_steps = std::max(0, opt.popspa_refine_steps);
                         });
            }
            ImGui::EndTable();
        }

        // Footer actions (reset strategy defaults / save JSON)
        ImGui::Spacing();
        const float half_w = (ImGui::GetContentRegionAvail().x - style.ItemSpacing.x) * 0.5f;
        if (ImGui::Button("恢复策略默认", ImVec2(half_w, 0.0f))) {
            open_defaults_confirm = true;
        }
        ImGui::EndDisabled();

        if (open_defaults_confirm) {
            ImGui::OpenPopup("确认恢复策略默认##ConfirmStrategyDefaults");
        }
        ImGui::SetNextWindowPos(ImGui::GetMainViewport()->GetCenter(), ImGuiCond_Appearing, ImVec2(0.5f, 0.5f));
        if (ImGui::BeginPopupModal("确认恢复策略默认##ConfirmStrategyDefaults", nullptr, ImGuiWindowFlags_AlwaysAutoResize)) {
            ImGui::TextWrapped("将所有优化参数恢复为 %s 策略默认值？当前未保存的修改将会丢失。", opt.strategy.c_str());
            ImGui::Spacing();
            const float modal_btn_w = 110.0f * dpi_scale;
            const float total_btns_w = modal_btn_w * 2.0f + style.ItemSpacing.x;
            ImGui::SetCursorPosX(ImGui::GetCursorPosX() + std::max(0.0f, ImGui::GetContentRegionAvail().x - total_btns_w));
            if (ImGui::Button("取消", ImVec2(modal_btn_w, 0.0f)) || ImGui::IsKeyPressed(ImGuiKey_Escape)) {
                ImGui::CloseCurrentPopup();
            }
            ImGui::SameLine();
            theme::pushDangerButtonColors();
            if (ImGui::Button("确认恢复", ImVec2(modal_btn_w, 0.0f))) {
                const auto cfg = opt.config_file;
                opt = def_opt;
                opt.config_file = cfg;
                render_settings.show_skybox = (opt.bg_mode == lfs::core::param::BackgroundMode::Skybox);
                render_settings.enable_sb = (opt.sb_lobes > 0);
                render_settings.apply_ppisp = opt.ppisp_active();
                render_settings.mip_filter = opt.mip_filter;
                nav_dirty_out = true;
                steps_synced_ = false;
                editing_iterations_ = false;
                editing_steps_scaler_ = false;
                ImGui::CloseCurrentPopup();
            }
            theme::popButtonColors();
            ImGui::EndPopup();
        }

        ImGui::SameLine();
        if (ImGui::Button("保存配置 JSON", ImVec2(-1.0f, 0.0f))) {
            if (callbacks.on_save_json)
                callbacks.on_save_json();
        }

        if ((filtering || only_modified_) && !any_match_found) {
            ImGui::Spacing();
            ImGui::PushStyleColor(ImGuiCol_Text, theme::colors::kTextMuted);
            if (filtering) {
                ImGui::TextWrapped("未找到匹配 \"%s\" 的参数%s", search_buf_, only_modified_ ? " (已开启「仅已改」)" : "");
            } else {
                ImGui::TextWrapped("当前所有参数均为默认值");
            }
            ImGui::PopStyleColor();
            if (filtering && ImGui::SmallButton("清除搜索")) {
                search_buf_[0] = '\0';
            }
            if (filtering && only_modified_)
                ImGui::SameLine();
            if (only_modified_ && ImGui::SmallButton("显示全部参数")) {
                only_modified_ = false;
            }
        }
    }

    bool ParamsPanel::drawViewportParams(
        RenderSettings& render_settings,
        const bool has_splats,
        const bool has_initial_point_cloud,
        const bool has_skybox,
        const bool has_ppisp,
        const bool has_cropbox,
        bool& show_gizmo,
        bool& show_hud,
        const float dpi_scale,
        bool& nav_dirty_out) {
        ImGui::Spacing();
        if (theme::collapsingSection("##VpSecRender", "渲染通道与质量", true, false) && beginPropTable("##TblVpRender")) {
            drawSimpleRow("显示模式", "切换 3D 视口渲染通道 (快捷键 1~6)", dpi_scale, [&]() {
                constexpr const char* kDispModes[] = {
                    "RGB", "深度图 (Turbo)", "法线图", "不透明度 (Alpha)", "环模式 (Rings)", "点云模式"};
                int disp_idx = static_cast<int>(render_settings.display_mode);
                if (theme::combo("##display_mode", &disp_idx, kDispModes, IM_ARRAYSIZE(kDispModes))) {
                    render_settings.display_mode = static_cast<DisplayMode>(disp_idx);
                    nav_dirty_out = true;
                }
            });
            if (render_settings.display_mode == DisplayMode::Depth) {
                drawSimpleRow("深度范围", "深度伪彩色映射的近/远截面距离 (m)", dpi_scale, [&]() {
                    if (ImGui::DragFloatRange2("##depth_range", &render_settings.depth_near, &render_settings.depth_far,
                                               0.1f, 0.05f, 500.0f, "近: %.1fm", "远: %.1fm")) {
                        nav_dirty_out = true;
                    }
                });
            } else if (render_settings.display_mode == DisplayMode::Rings) {
                drawSimpleRow("环宽度", "环模式下椭圆边缘轮廓线的相对厚度", dpi_scale, [&]() {
                    if (ImGui::SliderFloat("##ring_width", &render_settings.ring_width, 0.01f, 0.30f, "%.2f"))
                        nav_dirty_out = true;
                });
            } else if (render_settings.display_mode == DisplayMode::PointCloud) {
                if (has_splats && has_initial_point_cloud) {
                    drawSimpleRow("点云来源", "选择显示训练/加载的高斯中心点云或初始 SfM/LAS 点云", dpi_scale, [&]() {
                        constexpr const char* kPcSources[] = {"高斯中心", "初始点云 (SfM/LAS)"};
                        int pc_src = static_cast<int>(render_settings.point_cloud_source);
                        if (theme::combo("##point_cloud_source", &pc_src, kPcSources, IM_ARRAYSIZE(kPcSources))) {
                            render_settings.point_cloud_source = static_cast<PointCloudSource>(pc_src);
                            nav_dirty_out = true;
                        }
                    });
                }
                drawSimpleRow("点云像素半径", "点云模式下每个点的像素半径", dpi_scale, [&]() {
                    constexpr const char* kRadOpts[] = {"0", "1", "2", "3"};
                    render_settings.point_radius = std::clamp(render_settings.point_radius, 0, 3);
                    if (theme::segmentedToggle("##point_radius", kRadOpts, 4, &render_settings.point_radius, 0.0f, nullptr, nullptr, ImGui::GetContentRegionAvail().x))
                        nav_dirty_out = true;
                });
            }
            drawSimpleRow("镜头模型", "选择 3D 视口的投影模型：默认透视针孔、匹配原相机、等距鱼眼或 360° 全景", dpi_scale, [&]() {
                constexpr const char* kLensModes[] = {
                    "透视 (Pinhole)", "匹配原相机", "鱼眼 (Fisheye)", "360° 全景 (Equirect)"};
                int lm = static_cast<int>(render_settings.lens_mode);
                if (theme::combo("##lens_mode", &lm, kLensModes, IM_ARRAYSIZE(kLensModes))) {
                    render_settings.lens_mode = static_cast<ViewportLensMode>(lm);
                    nav_dirty_out = true;
                }
            });
            if (render_settings.lens_mode == ViewportLensMode::Pinhole ||
                render_settings.lens_mode == ViewportLensMode::MatchCamera) {
                drawSimpleRow("视口 FOV", "透视投影下的垂直视场角 (20°~120°)", dpi_scale, [&]() {
                    if (ImGui::SliderFloat("##vfov_deg", &render_settings.vfov_deg, 20.0f, 120.0f, "%.0f°"))
                        nav_dirty_out = true;
                });
            } else if (render_settings.lens_mode == ViewportLensMode::Fisheye) {
                drawSimpleRow("鱼眼 FOV", "自由鱼眼模式下的水平视场角 (60°~300°)", dpi_scale, [&]() {
                    if (ImGui::SliderFloat("##fisheye_fov_deg", &render_settings.fisheye_fov_deg, 60.0f, 300.0f, "%.0f°"))
                        nav_dirty_out = true;
                });
            }
            drawSimpleRow("高斯缩放", "预览时临时缩放所有高斯椭球大小 (0.1~1.5)", dpi_scale, [&]() {
                if (ImGui::SliderFloat("##scaling_modifier", &render_settings.scaling_modifier, 0.1f, 1.5f, "%.2f"))
                    nav_dirty_out = true;
            });
            drawSimpleRow("视口 MIP 滤波", "在 3D 视口预览中启用 Mip-Splatting 抗锯齿", dpi_scale, [&]() {
                if (theme::toggleSwitch("##vp_mip_filter", &render_settings.mip_filter))
                    nav_dirty_out = true;
            });
            if (has_ppisp) {
                drawSimpleRow("实时 PPISP", "锁定相机视角时应用对应 PPISP 外观校正", dpi_scale, [&]() {
                    if (theme::toggleSwitch("##vp_apply_ppisp", &render_settings.apply_ppisp))
                        nav_dirty_out = true;
                });
            }
            if (has_skybox) {
                drawSimpleRow("显示 Skybox", "在 3D 视口中叠加渲染天空盒", dpi_scale, [&]() {
                    if (theme::toggleSwitch("##show_skybox", &render_settings.show_skybox))
                        nav_dirty_out = true;
                });
            }
            drawSimpleRow("背景色", "纯色背景模式下的 3D 视口底色", dpi_scale, [&]() {
                if (ImGui::ColorEdit3("##bg_rgb", render_settings.bg_rgb.data()))
                    nav_dirty_out = true;
            });
            ImGui::EndTable();
        }

        ImGui::Spacing();
        if (theme::collapsingSection("##VpSecOverlay", "视口辅助与叠加层", true, false) && beginPropTable("##TblVpOverlay")) {
            drawSimpleRow("相机视锥", "在 3D 视口叠加相机视锥线框 (点击可直接跳转视角)", dpi_scale, [&]() {
                if (theme::toggleSwitch("##show_frustums", &render_settings.show_frustums))
                    nav_dirty_out = true;
            });
            if (has_cropbox) {
                drawSimpleRow("CropBox 线框", "显示 Auto-CropBox 包围盒线框", dpi_scale, [&]() {
                    if (theme::toggleSwitch("##show_cropbox", &render_settings.show_cropbox))
                        nav_dirty_out = true;
                });
            }
            drawSimpleRow("3D 坐标轴 Gizmo", "在视口右下角显示交互式 3D 方向轴", dpi_scale, [&]() {
                theme::toggleSwitch("##show_gizmo", &show_gizmo);
            });
            drawSimpleRow("视口性能 HUD", "在视口左上角显示分辨率、渲染耗时、等效帧率与显存占用", dpi_scale, [&]() {
                theme::toggleSwitch("##show_hud", &show_hud);
            });
            ImGui::EndTable();
        }

        ImGui::Spacing();
        if (ImGui::Button("恢复视口默认设置", ImVec2(-1.0f, 0.0f))) {
            render_settings.display_mode = DisplayMode::RGB;
            render_settings.lens_mode = ViewportLensMode::Pinhole;
            render_settings.bg_rgb = {0.043f, 0.047f, 0.059f};
            render_settings.scaling_modifier = 1.0f;
            render_settings.ring_width = 0.05f;
            render_settings.vfov_deg = 90.0f;
            render_settings.fisheye_fov_deg = 160.0f;
            render_settings.depth_near = 0.2f;
            render_settings.depth_far = 35.0f;
            render_settings.point_cloud_source = PointCloudSource::Gaussians;
            render_settings.point_radius = 1;
            render_settings.show_frustums = true;
            render_settings.show_cropbox = true;
            show_gizmo = true;
            show_hud = true;
            nav_dirty_out = true;
            return true;
        }
        return false;
    }

} // namespace lfs::gui
