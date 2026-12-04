/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "params_panel.hpp"

#include "theme.hpp"

#include <imgui.h>

#include <algorithm>
#include <cctype>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <sstream>
#include <string>
#include <string_view>

namespace lfs::slim {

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
            ImGui::SetCursorPosX(ImGui::GetCursorPosX() + 6.0f * dpi_scale);
            ImGui::TextColored(theme::colors::kTextSecondary, "%s", label);
            if (tooltip && tooltip[0] != '\0' && ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) {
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
        }
    } // namespace

    void ParamsPanel::drawTrainingParams(
        lfs::core::param::TrainingParameters& params,
        RenderSettings& render_settings,
        const bool lock_training_params,
        const float dpi_scale,
        const std::function<void()>& on_save_json,
        bool& nav_dirty_out) {
        auto& opt = params.optimization;
        auto& ds = params.dataset;
        const auto def_opt = lfs::core::param::OptimizationParameters::defaults_for_strategy(opt.strategy);
        const lfs::core::param::DatasetConfig def_ds{};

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

        // Search box with embedded magnifying glass icon
        ImGui::Spacing();
        const float clear_btn_w = search_buf_[0] != '\0' ? (26.0f * dpi_scale) : 0.0f;
        const float search_w = std::max(60.0f, ImGui::GetContentRegionAvail().x - (clear_btn_w > 0.0f ? (clear_btn_w + ImGui::GetStyle().ItemSpacing.x) : 0.0f));
        const float icon_pad_l = 26.0f * dpi_scale;
        const ImVec2 search_pos = ImGui::GetCursorScreenPos();
        ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(icon_pad_l, ImGui::GetStyle().FramePadding.y));
        ImGui::SetNextItemWidth(search_w);
        ImGui::InputTextWithHint("##ParamSearch", "搜索参数 (lr / gut / sky / ppisp...)",
                                 search_buf_, sizeof(search_buf_));
        ImGui::PopStyleVar();
        {
            const float fh = ImGui::GetFrameHeight();
            theme::drawIcon(
                ImGui::GetWindowDrawList(),
                theme::IconType::Search,
                ImVec2(search_pos.x + 13.0f * dpi_scale, search_pos.y + fh * 0.5f),
                fh * 0.48f,
                theme::colors::u32(theme::colors::kTextMuted));
        }
        if (clear_btn_w > 0.0f) {
            ImGui::SameLine();
            if (ImGui::Button("×##ClearParamSearch", ImVec2(clear_btn_w, 0.0f)))
                search_buf_[0] = '\0';
        }

        if (lock_training_params) {
            ImGui::Spacing();
            const ImVec2 warn_min = ImGui::GetCursorScreenPos();
            const float warn_w = ImGui::GetContentRegionAvail().x;
            const char* lock_msg = "训练运行中，核心参数已锁定";
            const float pad_y = 5.0f * dpi_scale;
            const float box_h = ImGui::GetTextLineHeight() + pad_y * 2.0f;
            ImGui::GetWindowDrawList()->AddRectFilled(
                warn_min, ImVec2(warn_min.x + warn_w, warn_min.y + box_h),
                IM_COL32(245, 165, 36, 26), ImGui::GetStyle().FrameRounding);
            ImGui::Dummy(ImVec2(warn_w, box_h));
            ImGui::GetWindowDrawList()->AddText(
                ImVec2(warn_min.x + 10.0f * dpi_scale, warn_min.y + pad_y),
                theme::colors::u32(theme::colors::kWarning), lock_msg);
        }

        const std::string query = toLower(search_buf_);
        const bool filtering = !query.empty();
        bool any_match_found = false;

        bool open_defaults_confirm = false;
        ImGui::BeginDisabled(lock_training_params);

        // Quick preset strip (shown when not filtering)
        if (!filtering) {
            ImGui::Spacing();
            const float avail_w = ImGui::GetContentRegionAvail().x;
            const float gap = ImGui::GetStyle().ItemSpacing.x * 0.75f;
            const float btn_w = (avail_w - gap * 2.0f) / 3.0f;
            const int active_preset = (opt.iterations == 7000) ? 0
                                                               : (opt.iterations == def_opt.iterations ? 1
                                                                                                      : (opt.iterations == 50000 ? 2 : -1));
            auto drawPresetBtn = [&](const int idx, const char* lbl, const size_t target_iters) {
                const bool sel = (active_preset == idx);
                if (sel) {
                    ImGui::PushStyleColor(ImGuiCol_Button, theme::colors::kAccentMuted);
                    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, theme::colors::kAccentMuted);
                    ImGui::PushStyleColor(ImGuiCol_Text, theme::colors::kAccentHover);
                }
                const bool clicked = ImGui::Button(lbl, ImVec2(btn_w, 0.0f));
                if (sel)
                    ImGui::PopStyleColor(3);
                if (clicked) {
                    if (idx == 0) {
                        opt.iterations = 7000;
                        opt.stop_refine = 4500;
                        opt.grow_until_iter = 4500;
                        opt.eval_steps = {3500, 7000};
                        opt.save_steps = {7000};
                    } else if (idx == 1) {
                        opt.iterations = def_opt.iterations;
                        opt.stop_refine = def_opt.stop_refine;
                        opt.grow_until_iter = def_opt.grow_until_iter;
                        opt.eval_steps = def_opt.eval_steps;
                        opt.save_steps = def_opt.save_steps;
                    } else {
                        opt.iterations = target_iters;
                        opt.stop_refine = 30000;
                        opt.grow_until_iter = 30000;
                        opt.eval_steps = {7000, 30000, 50000};
                        opt.save_steps = {30000, 50000};
                    }
                    steps_synced_ = false;
                }
            };
            ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(gap, ImGui::GetStyle().ItemSpacing.y));
            drawPresetBtn(0, "快速 7k", 7000);
            ImGui::SameLine();
            drawPresetBtn(1, "均衡 30k", 30000);
            ImGui::SameLine();
            drawPresetBtn(2, "精修 50k", 50000);
            ImGui::PopStyleVar();
        }

        auto beginSection = [&](
                                const char* sec_id,
                                const char* title,
                                const bool default_open,
                                const int modified_count,
                                std::initializer_list<std::pair<const char*, const char*>> keys) -> bool {
            if (filtering) {
                bool any_match = false;
                for (const auto& [lbl, key] : keys) {
                    if (matchesFilter(query, lbl, key)) {
                        any_match = true;
                        break;
                    }
                }
                if (!any_match)
                    return false;
                any_match_found = true;
            }
            ImGui::Spacing();
            return theme::collapsingSection(sec_id, title, default_open, filtering, modified_count);
        };

        auto propRow = [&](const char* cn_label, const char* key, const char* tooltip,
                           const bool is_modified, auto&& on_reset, auto&& draw_widget) {
            if (!matchesFilter(query, cn_label, key))
                return;
            ImGui::TableNextRow();
            ImGui::TableSetColumnIndex(0);
            ImGui::AlignTextToFramePadding();

            const ImVec2 cell_pos = ImGui::GetCursorScreenPos();
            const float fh = ImGui::GetFrameHeight();
            if (is_modified) {
                ImGui::GetWindowDrawList()->AddCircleFilled(
                    ImVec2(cell_pos.x + 3.0f * dpi_scale, cell_pos.y + fh * 0.5f),
                    2.5f * dpi_scale,
                    theme::colors::u32(theme::colors::kAccent),
                    10);
            }
            ImGui::SetCursorPosX(ImGui::GetCursorPosX() + 9.0f * dpi_scale);
            ImGui::TextColored(
                is_modified ? theme::colors::kTextPrimary : theme::colors::kTextSecondary,
                "%s", cn_label);

            if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) {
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
                    ImGui::TextColored(theme::colors::kAccentHover, "已修改（右键可恢复默认值）");
                }
                ImGui::PopTextWrapPos();
                ImGui::EndTooltip();
            }

            if (ImGui::BeginPopupContextItem(key)) {
                if (ImGui::MenuItem("恢复此项默认值", nullptr, false, is_modified && !lock_training_params)) {
                    on_reset();
                }
                ImGui::EndPopup();
            }

            ImGui::TableSetColumnIndex(1);
            ImGui::SetNextItemWidth(-FLT_MIN);
            draw_widget();
        };

        // 1. Core parameters (default open)
        const int core_mods =
            (opt.iterations != def_opt.iterations ? 1 : 0) +
            (opt.gut != def_opt.gut ? 1 : 0) +
            (opt.calibration_correction != def_opt.calibration_correction ? 1 : 0) +
            (opt.bg_mode != def_opt.bg_mode ? 1 : 0) +
            (opt.mask_mode != def_opt.mask_mode ? 1 : 0) +
            (opt.sh_degree != def_opt.sh_degree ? 1 : 0) +
            (opt.sb_lobes != def_opt.sb_lobes ? 1 : 0) +
            (opt.max_cap != def_opt.max_cap ? 1 : 0) +
            (opt.use_exposure_correction != def_opt.use_exposure_correction ? 1 : 0) +
            (opt.crop_to_cropbox != def_opt.crop_to_cropbox ? 1 : 0) +
            (opt.mip_filter != def_opt.mip_filter ? 1 : 0) +
            (opt.enable_eval != def_opt.enable_eval ? 1 : 0);

        if (beginSection("##SecCore", "高频核心参数", true, core_mods, {
                {"总迭代数", "iterations"},
                {"优化策略", "strategy mrnf mcmc igs"},
                {"GUT 广义投影", "gut"},
                {"校准修正", "calibration_correction"},
                {"背景模式", "bg_mode skybox solidcolor"},
                {"Mask 模式", "mask_mode segment_and_ignore"},
                {"SH 阶数", "sh_degree"},
                {"SB 瓣数", "sb_lobes"},
                {"最大点数", "max_cap"},
                {"PPISP 曝光校正", "use_exposure_correction ppisp"},
                {"裁剪框训练", "crop_to_cropbox cropbox"},
                {"MIP 滤波", "mip_filter"},
                {"测试集评估", "enable_eval"},
            }) &&
            beginPropTable("##TblCore")) {
            propRow("总迭代数", "iterations", "训练总步数 (100 ~ 300000)",
                    opt.iterations != def_opt.iterations,
                    [&]() { opt.iterations = def_opt.iterations; },
                    [&]() {
                        int iters = static_cast<int>(opt.iterations);
                        if (ImGui::DragInt("##iterations", &iters, 200.0f, 100, 300000))
                            opt.iterations = static_cast<size_t>(std::clamp(iters, 100, 300000));
                    });
            propRow("优化策略", "strategy mrnf mcmc igs", "高斯加密与剪枝策略 (mrnf / mcmc / igs+)",
                    opt.strategy != "mrnf",
                    [&]() { opt.strategy = "mrnf"; },
                    [&]() {
                        constexpr const char* kStrategies[] = {"mrnf", "mcmc", "igs+"};
                        int strat_idx = 0;
                        if (opt.strategy == "mcmc")
                            strat_idx = 1;
                        else if (opt.strategy == "igs+")
                            strat_idx = 2;
                        if (ImGui::Combo("##strategy", &strat_idx, kStrategies, IM_ARRAYSIZE(kStrategies)))
                            opt.strategy = kStrategies[strat_idx];
                    });
            propRow("GUT 广义投影", "gut", "启用广义非针孔相机投影光栅化",
                    opt.gut != def_opt.gut,
                    [&]() {
                        opt.gut = def_opt.gut;
                        render_settings.use_gut = opt.gut;
                        nav_dirty_out = true;
                    },
                    [&]() {
                        if (theme::toggleSwitch("##gut", &opt.gut)) {
                            render_settings.use_gut = opt.gut;
                            nav_dirty_out = true;
                        }
                    });
            propRow("校准修正", "calibration_correction", "训练中联合微调相机畸变/校准残差",
                    opt.calibration_correction != def_opt.calibration_correction,
                    [&]() { opt.calibration_correction = def_opt.calibration_correction; },
                    [&]() { theme::toggleSwitch("##calibration_correction", &opt.calibration_correction); });
            propRow("背景模式", "bg_mode skybox solidcolor", "纯色背景或可学习球面天空盒 (Skybox)",
                    opt.bg_mode != def_opt.bg_mode,
                    [&]() {
                        opt.bg_mode = def_opt.bg_mode;
                        render_settings.show_skybox = (opt.bg_mode == lfs::core::param::BackgroundMode::Skybox);
                        nav_dirty_out = true;
                    },
                    [&]() {
                        int bg_idx = (opt.bg_mode == lfs::core::param::BackgroundMode::Skybox) ? 1 : 0;
                        constexpr const char* kBgModes[] = {"纯色 (SolidColor)", "天空球 (Skybox)"};
                        if (ImGui::Combo("##bg_mode", &bg_idx, kBgModes, IM_ARRAYSIZE(kBgModes))) {
                            opt.bg_mode = (bg_idx == 1) ? lfs::core::param::BackgroundMode::Skybox
                                                        : lfs::core::param::BackgroundMode::SolidColor;
                            render_settings.show_skybox = (bg_idx == 1);
                            nav_dirty_out = true;
                        }
                    });
            propRow("Mask 模式", "mask_mode segment_and_ignore", "语义分割或忽略区域的 Mask 应用方式",
                    opt.mask_mode != def_opt.mask_mode,
                    [&]() { opt.mask_mode = def_opt.mask_mode; },
                    [&]() {
                        constexpr const char* kMaskModes[] = {"None", "Segment", "Ignore", "SegmentAndIgnore", "AlphaConsistent"};
                        int mask_idx = static_cast<int>(opt.mask_mode);
                        if (ImGui::Combo("##mask_mode", &mask_idx, kMaskModes, IM_ARRAYSIZE(kMaskModes)))
                            opt.mask_mode = static_cast<lfs::core::param::MaskMode>(mask_idx);
                    });
            propRow("SH 阶数", "sh_degree", "球谐函数最高阶数 (0~3)",
                    opt.sh_degree != def_opt.sh_degree,
                    [&]() { opt.sh_degree = def_opt.sh_degree; },
                    [&]() { ImGui::SliderInt("##sh_degree", &opt.sh_degree, 0, 3); });
            propRow("SB 瓣数", "sb_lobes", "Spherical Beta 视角高光瓣数 (0 为关闭)",
                    opt.sb_lobes != def_opt.sb_lobes,
                    [&]() {
                        opt.sb_lobes = def_opt.sb_lobes;
                        render_settings.enable_sb = (opt.sb_lobes > 0);
                    },
                    [&]() {
                        if (ImGui::SliderInt("##sb_lobes", &opt.sb_lobes, 0, 4))
                            render_settings.enable_sb = (opt.sb_lobes > 0);
                    });
            propRow("最大点数", "max_cap", "允许生成的最大高斯椭球数量上限",
                    opt.max_cap != def_opt.max_cap,
                    [&]() { opt.max_cap = def_opt.max_cap; },
                    [&]() {
                        if (ImGui::DragInt("##max_cap", &opt.max_cap, 25000.0f, 10000, 10000000))
                            opt.max_cap = std::max(10000, opt.max_cap);
                    });
            propRow("PPISP 曝光校正", "use_exposure_correction ppisp", "逐图像物理成像管线曝光/白平衡校正",
                    opt.use_exposure_correction != def_opt.use_exposure_correction,
                    [&]() { opt.use_exposure_correction = def_opt.use_exposure_correction; },
                    [&]() { theme::toggleSwitch("##use_exposure_correction", &opt.use_exposure_correction); });
            propRow("裁剪框训练", "crop_to_cropbox cropbox", "仅在 Auto-CropBox 包围盒内密集重建",
                    opt.crop_to_cropbox != def_opt.crop_to_cropbox,
                    [&]() { opt.crop_to_cropbox = def_opt.crop_to_cropbox; },
                    [&]() { theme::toggleSwitch("##crop_to_cropbox", &opt.crop_to_cropbox); });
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
            propRow("测试集评估", "enable_eval", "在评估节点自动计算验证集 PSNR / SSIM",
                    opt.enable_eval != def_opt.enable_eval,
                    [&]() { opt.enable_eval = def_opt.enable_eval; },
                    [&]() { theme::toggleSwitch("##enable_eval", &opt.enable_eval); });
            ImGui::EndTable();
        }

        // 2. Dataset & Cache
        const int ds_mods =
            (ds.images != def_ds.images ? 1 : 0) +
            (ds.resize_factor != def_ds.resize_factor ? 1 : 0) +
            (ds.max_width != def_ds.max_width ? 1 : 0) +
            (ds.test_every != def_ds.test_every ? 1 : 0) +
            (ds.min_track_length != def_ds.min_track_length ? 1 : 0) +
            (ds.centralize_dataset != def_ds.centralize_dataset ? 1 : 0) +
            (ds.invert_masks != def_ds.invert_masks ? 1 : 0) +
            (floatDiff(ds.mask_threshold, def_ds.mask_threshold) ? 1 : 0) +
            (ds.loading_params.use_cpu_memory != def_ds.loading_params.use_cpu_memory ? 1 : 0) +
            (floatDiff(ds.loading_params.raw_cache_memory_ratio, def_ds.loading_params.raw_cache_memory_ratio) ? 1 : 0);

        if (beginSection("##SecDataset", "数据集与缓存", false, ds_mods, {
                {"图像子目录", "images"},
                {"降采样倍率", "resize_factor"},
                {"最大图像宽度", "max_width"},
                {"验证集间隔", "test_every"},
                {"最小轨迹长度", "min_track_length"},
                {"坐标中心化", "centralize_dataset"},
                {"反转 Mask", "invert_masks"},
                {"Mask 阈值", "mask_threshold"},
                {"CPU 图像缓存", "use_cpu_memory"},
                {"解码缓存比例", "raw_cache_memory_ratio"},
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
            propRow("降采样倍率", "resize_factor", "图像缩放因子 (-1 为根据 max_width 自动缩放)",
                    ds.resize_factor != def_ds.resize_factor,
                    [&]() { ds.resize_factor = def_ds.resize_factor; },
                    [&]() { ImGui::DragInt("##resize_factor", &ds.resize_factor, 0.25f, -1, 16); });
            propRow("最大图像宽度", "max_width", "自动缩放时的最大图像宽/边像素上限",
                    ds.max_width != def_ds.max_width,
                    [&]() { ds.max_width = def_ds.max_width; },
                    [&]() {
                        if (ImGui::DragInt("##max_width", &ds.max_width, 16.0f, 256, 8192))
                            ds.max_width = std::max(256, ds.max_width);
                    });
            propRow("验证集间隔", "test_every", "每 N 张图像抽取 1 张作为验证集",
                    ds.test_every != def_ds.test_every,
                    [&]() { ds.test_every = def_ds.test_every; },
                    [&]() {
                        if (ImGui::DragInt("##test_every", &ds.test_every, 0.25f, 1, 200))
                            ds.test_every = std::max(1, ds.test_every);
                    });
            propRow("最小轨迹长度", "min_track_length", "过滤稀疏点云时的最小三角化视角数",
                    ds.min_track_length != def_ds.min_track_length,
                    [&]() { ds.min_track_length = def_ds.min_track_length; },
                    [&]() {
                        if (ImGui::DragInt("##min_track_length", &ds.min_track_length, 0.25f, 0, 50))
                            ds.min_track_length = std::max(0, ds.min_track_length);
                    });
            propRow("坐标中心化", "centralize_dataset", "场景坐标自动中心化模式",
                    ds.centralize_dataset != def_ds.centralize_dataset,
                    [&]() { ds.centralize_dataset = def_ds.centralize_dataset; },
                    [&]() {
                        char buf[32]{};
                        std::snprintf(buf, sizeof(buf), "%s", ds.centralize_dataset.c_str());
                        if (ImGui::InputText("##centralize_dataset", buf, sizeof(buf)))
                            ds.centralize_dataset = buf;
                    });
            propRow("反转 Mask", "invert_masks", "将加载的 Mask 黑白区域反转",
                    ds.invert_masks != def_ds.invert_masks,
                    [&]() {
                        ds.invert_masks = def_ds.invert_masks;
                        opt.invert_masks = ds.invert_masks;
                    },
                    [&]() {
                        if (theme::toggleSwitch("##invert_masks", &ds.invert_masks))
                            opt.invert_masks = ds.invert_masks;
                    });
            propRow("Mask 阈值", "mask_threshold", "灰度 Mask 二值化判定阈值 (0.0~1.0)",
                    floatDiff(ds.mask_threshold, def_ds.mask_threshold),
                    [&]() {
                        ds.mask_threshold = def_ds.mask_threshold;
                        opt.mask_threshold = ds.mask_threshold;
                    },
                    [&]() {
                        if (ImGui::SliderFloat("##mask_threshold", &ds.mask_threshold, 0.0f, 1.0f, "%.2f"))
                            opt.mask_threshold = ds.mask_threshold;
                    });
            propRow("CPU 图像缓存", "use_cpu_memory", "将解码后的图像常驻 CPU 内存以加速迭代",
                    ds.loading_params.use_cpu_memory != def_ds.loading_params.use_cpu_memory,
                    [&]() { ds.loading_params.use_cpu_memory = def_ds.loading_params.use_cpu_memory; },
                    [&]() { theme::toggleSwitch("##use_cpu_memory", &ds.loading_params.use_cpu_memory); });
            propRow("解码缓存比例", "raw_cache_memory_ratio", "原始解码缓存占系统可用内存上限比例",
                    floatDiff(ds.loading_params.raw_cache_memory_ratio, def_ds.loading_params.raw_cache_memory_ratio),
                    [&]() { ds.loading_params.raw_cache_memory_ratio = def_ds.loading_params.raw_cache_memory_ratio; },
                    [&]() { ImGui::SliderFloat("##raw_cache_memory_ratio", &ds.loading_params.raw_cache_memory_ratio, 0.0f, 0.8f, "%.2f"); });
            ImGui::EndTable();
        }

        // 3. Learning rates & loss
        const int lr_mods =
            (floatDiff(opt.means_lr, def_opt.means_lr) ? 1 : 0) +
            (floatDiff(opt.means_lr_end, def_opt.means_lr_end) ? 1 : 0) +
            (floatDiff(opt.ray_depth_lr, def_opt.ray_depth_lr) ? 1 : 0) +
            (floatDiff(opt.shs_lr, def_opt.shs_lr) ? 1 : 0) +
            (floatDiff(opt.opacity_lr, def_opt.opacity_lr) ? 1 : 0) +
            (floatDiff(opt.scaling_lr, def_opt.scaling_lr) ? 1 : 0) +
            (floatDiff(opt.scaling_lr_end, def_opt.scaling_lr_end) ? 1 : 0) +
            (floatDiff(opt.rotation_lr, def_opt.rotation_lr) ? 1 : 0) +
            (floatDiff(opt.late_lr_anneal, def_opt.late_lr_anneal) ? 1 : 0) +
            (floatDiff(opt.lambda_dssim, def_opt.lambda_dssim) ? 1 : 0) +
            (opt.sh_degree_interval != def_opt.sh_degree_interval ? 1 : 0) +
            (floatDiff(opt.loss_saturation_threshold, def_opt.loss_saturation_threshold) ? 1 : 0);

        if (beginSection("##SecLR", "学习率与损失权重", false, lr_mods, {
                {"位置学习率", "means_lr"},
                {"末期位置 LR", "means_lr_end"},
                {"射线深度 LR", "ray_depth_lr"},
                {"SH 学习率", "shs_lr"},
                {"透明度 LR", "opacity_lr"},
                {"尺度学习率", "scaling_lr"},
                {"末期尺度 LR", "scaling_lr_end"},
                {"旋转 LR", "rotation_lr"},
                {"后期 LR 退火", "late_lr_anneal"},
                {"DSSIM 权重", "lambda_dssim"},
                {"SH 升阶间隔", "sh_degree_interval"},
                {"过曝忽略阈值", "loss_saturation_threshold"},
            }) &&
            beginPropTable("##TblLR")) {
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
            propRow("SH 学习率", "shs_lr", "球谐颜色系数的学习率",
                    floatDiff(opt.shs_lr, def_opt.shs_lr),
                    [&]() { opt.shs_lr = def_opt.shs_lr; },
                    [&]() { ImGui::InputFloat("##shs_lr", &opt.shs_lr, 0.0f, 0.0f, "%.5f"); });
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
            ImGui::EndTable();
        }

        // 4. Refinement & MRNF details
        const int ref_mods =
            (opt.start_refine != def_opt.start_refine ? 1 : 0) +
            (opt.stop_refine != def_opt.stop_refine ? 1 : 0) +
            (opt.refine_every != def_opt.refine_every ? 1 : 0) +
            (opt.reset_every != def_opt.reset_every ? 1 : 0) +
            (floatDiff(opt.min_opacity, def_opt.min_opacity) ? 1 : 0) +
            (floatDiff(opt.prune_opacity, def_opt.prune_opacity) ? 1 : 0) +
            (floatDiff(opt.init_opacity, def_opt.init_opacity) ? 1 : 0) +
            (floatDiff(opt.init_scaling, def_opt.init_scaling) ? 1 : 0) +
            (opt.morton_reorder_interval != def_opt.morton_reorder_interval ? 1 : 0) +
            (floatDiff(opt.grow_fraction, def_opt.grow_fraction) ? 1 : 0) +
            (opt.grow_until_iter != def_opt.grow_until_iter ? 1 : 0) +
            (floatDiff(opt.opacity_decay, def_opt.opacity_decay) ? 1 : 0) +
            (floatDiff(opt.scale_decay, def_opt.scale_decay) ? 1 : 0) +
            (floatDiff(opt.means_noise_weight, def_opt.means_noise_weight) ? 1 : 0) +
            (floatDiff(opt.bounds_percentile, def_opt.bounds_percentile) ? 1 : 0) +
            (opt.use_error_map != def_opt.use_error_map ? 1 : 0) +
            (opt.use_edge_map != def_opt.use_edge_map ? 1 : 0) +
            (floatDiff(opt.max_screen_share, def_opt.max_screen_share) ? 1 : 0) +
            (floatDiff(opt.screen_share_penalty, def_opt.screen_share_penalty) ? 1 : 0);

        if (beginSection("##SecRefine", "加密、剪枝与策略细节", false, ref_mods, {
                {"开始加密步", "start_refine"},
                {"结束加密步", "stop_refine"},
                {"加密频率", "refine_every"},
                {"重置频率", "reset_every"},
                {"最小透明度", "min_opacity"},
                {"剪枝阈值", "prune_opacity"},
                {"初始透明度", "init_opacity"},
                {"初始尺度", "init_scaling"},
                {"Morton 重排", "morton_reorder_interval"},
                {"MRNF 增长率", "grow_fraction"},
                {"增长终止步", "grow_until_iter"},
                {"透明度衰减", "opacity_decay"},
                {"尺度衰减", "scale_decay"},
                {"位置噪声权重", "means_noise_weight"},
                {"边界百分位", "bounds_percentile"},
                {"使用误差图", "use_error_map"},
                {"使用边缘图", "use_edge_map"},
                {"最大屏幕占比", "max_screen_share"},
                {"屏幕占比惩罚", "screen_share_penalty"},
            }) &&
            beginPropTable("##TblRefine")) {
            auto sizeField = [](const char* id, size_t& target, int min_v, float drag_speed) {
                int v = static_cast<int>(target);
                if (ImGui::DragInt(id, &v, drag_speed, min_v, 300000))
                    target = static_cast<size_t>(std::max(min_v, v));
            };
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
                    [&]() { sizeField("##reset_every", opt.reset_every, 0, 100.0f); });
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
            propRow("MRNF 增长率", "grow_fraction", "MRNF 每次加密新增高斯点的比例",
                    floatDiff(opt.grow_fraction, def_opt.grow_fraction),
                    [&]() { opt.grow_fraction = def_opt.grow_fraction; },
                    [&]() { ImGui::SliderFloat("##grow_fraction", &opt.grow_fraction, 0.01f, 0.25f, "%.3f"); });
            propRow("增长终止步", "grow_until_iter", "MRNF 停止增加高斯数量的目标步数",
                    opt.grow_until_iter != def_opt.grow_until_iter,
                    [&]() { opt.grow_until_iter = def_opt.grow_until_iter; },
                    [&]() { sizeField("##grow_until_iter", opt.grow_until_iter, 0, 200.0f); });
            propRow("透明度衰减", "opacity_decay", "每步对不透明度施加的微小衰减率",
                    floatDiff(opt.opacity_decay, def_opt.opacity_decay),
                    [&]() { opt.opacity_decay = def_opt.opacity_decay; },
                    [&]() { ImGui::InputFloat("##opacity_decay", &opt.opacity_decay, 0.0f, 0.0f, "%.5f"); });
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
            propRow("使用边缘图", "use_edge_map", "利用图像梯度边缘引导加密采样",
                    opt.use_edge_map != def_opt.use_edge_map,
                    [&]() { opt.use_edge_map = def_opt.use_edge_map; },
                    [&]() { theme::toggleSwitch("##use_edge_map", &opt.use_edge_map); });
            propRow("最大屏幕占比", "max_screen_share", "单个高斯允许覆盖的最大屏幕比例阈值",
                    floatDiff(opt.max_screen_share, def_opt.max_screen_share),
                    [&]() { opt.max_screen_share = def_opt.max_screen_share; },
                    [&]() { ImGui::SliderFloat("##max_screen_share", &opt.max_screen_share, 0.0f, 1.0f, "%.2f"); });
            propRow("屏幕占比惩罚", "screen_share_penalty", "超出最大屏幕占比时的惩罚权重",
                    floatDiff(opt.screen_share_penalty, def_opt.screen_share_penalty),
                    [&]() { opt.screen_share_penalty = def_opt.screen_share_penalty; },
                    [&]() { ImGui::InputFloat("##screen_share_penalty", &opt.screen_share_penalty, 0.0f, 0.0f, "%.2f"); });
            ImGui::EndTable();
        }

        // 5. Regularization & geometry supervision
        const int reg_mods =
            (floatDiff(opt.opacity_reg, def_opt.opacity_reg) ? 1 : 0) +
            (floatDiff(opt.scale_reg, def_opt.scale_reg) ? 1 : 0) +
            (floatDiff(opt.scale_reg_decay_power, def_opt.scale_reg_decay_power) ? 1 : 0) +
            (floatDiff(opt.erank_reg, def_opt.erank_reg) ? 1 : 0) +
            (floatDiff(opt.dc_reg, def_opt.dc_reg) ? 1 : 0) +
            (floatDiff(opt.sh_rest_reg, def_opt.sh_rest_reg) ? 1 : 0) +
            (floatDiff(opt.sky_nullspace_reg, def_opt.sky_nullspace_reg) ? 1 : 0) +
            (floatDiff(opt.depth_coherence_reg, def_opt.depth_coherence_reg) ? 1 : 0) +
            (floatDiff(opt.depth_distortion_weight, def_opt.depth_distortion_weight) ? 1 : 0) +
            (opt.use_depth_loss != def_opt.use_depth_loss ? 1 : 0) +
            (floatDiff(opt.depth_loss_weight, def_opt.depth_loss_weight) ? 1 : 0) +
            (opt.use_normal_loss != def_opt.use_normal_loss ? 1 : 0) +
            (floatDiff(opt.normal_loss_weight, def_opt.normal_loss_weight) ? 1 : 0) +
            (floatDiff(opt.normal_consistency_weight, def_opt.normal_consistency_weight) ? 1 : 0) +
            (floatDiff(opt.normal_flatten_weight, def_opt.normal_flatten_weight) ? 1 : 0);

        if (beginSection("##SecReg", "正则项与几何监督", false, reg_mods, {
                {"透明度正则", "opacity_reg"},
                {"尺度正则", "scale_reg"},
                {"尺度衰减幂", "scale_reg_decay_power"},
                {"有效秩正则", "erank_reg"},
                {"DC 颜色正则", "dc_reg"},
                {"SH 高阶正则", "sh_rest_reg"},
                {"天空零空间正则", "sky_nullspace_reg"},
                {"深度一致性正则", "depth_coherence_reg"},
                {"深度畸变正则", "depth_distortion_weight"},
                {"深度先验 Loss", "use_depth_loss"},
                {"深度 Loss 权重", "depth_loss_weight"},
                {"法线先验 Loss", "use_normal_loss"},
                {"法线 Loss 权重", "normal_loss_weight"},
                {"深度法线一致性", "normal_consistency_weight"},
                {"压扁正则", "normal_flatten_weight"},
            }) &&
            beginPropTable("##TblReg")) {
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
            propRow("深度先验 Loss", "use_depth_loss", "使用外部深度先验图监督几何结构",
                    opt.use_depth_loss != def_opt.use_depth_loss,
                    [&]() { opt.use_depth_loss = def_opt.use_depth_loss; },
                    [&]() { theme::toggleSwitch("##use_depth_loss", &opt.use_depth_loss); });
            propRow("深度 Loss 权重", "depth_loss_weight", "外部深度先验监督损失权重",
                    floatDiff(opt.depth_loss_weight, def_opt.depth_loss_weight),
                    [&]() { opt.depth_loss_weight = def_opt.depth_loss_weight; },
                    [&]() { ImGui::InputFloat("##depth_loss_weight", &opt.depth_loss_weight, 0.0f, 0.0f, "%.3f"); });
            propRow("法线先验 Loss", "use_normal_loss", "使用外部法线先验图监督表面朝向",
                    opt.use_normal_loss != def_opt.use_normal_loss,
                    [&]() { opt.use_normal_loss = def_opt.use_normal_loss; },
                    [&]() { theme::toggleSwitch("##use_normal_loss", &opt.use_normal_loss); });
            propRow("法线 Loss 权重", "normal_loss_weight", "外部法线先验监督损失权重",
                    floatDiff(opt.normal_loss_weight, def_opt.normal_loss_weight),
                    [&]() { opt.normal_loss_weight = def_opt.normal_loss_weight; },
                    [&]() { ImGui::InputFloat("##normal_loss_weight", &opt.normal_loss_weight, 0.0f, 0.0f, "%.4f"); });
            propRow("深度法线一致性", "normal_consistency_weight", "强制渲染法线与深度梯度计算法线一致",
                    floatDiff(opt.normal_consistency_weight, def_opt.normal_consistency_weight),
                    [&]() { opt.normal_consistency_weight = def_opt.normal_consistency_weight; },
                    [&]() { ImGui::InputFloat("##normal_consistency_weight", &opt.normal_consistency_weight, 0.0f, 0.0f, "%.4f"); });
            propRow("压扁正则", "normal_flatten_weight", "压平高斯最小轴以形成更清晰的表面",
                    floatDiff(opt.normal_flatten_weight, def_opt.normal_flatten_weight),
                    [&]() { opt.normal_flatten_weight = def_opt.normal_flatten_weight; },
                    [&]() { ImGui::InputFloat("##normal_flatten_weight", &opt.normal_flatten_weight, 0.0f, 0.0f, "%.4f"); });
            ImGui::EndTable();
        }

        // 6. Appearance (PPISP / Bilateral Grid / SB)
        const int app_mods =
            (opt.use_ppisp != def_opt.use_ppisp ? 1 : 0) +
            (floatDiff(opt.ppisp_lr, def_opt.ppisp_lr) ? 1 : 0) +
            (floatDiff(opt.ppisp_reg_weight, def_opt.ppisp_reg_weight) ? 1 : 0) +
            (opt.ppisp_warmup_steps != def_opt.ppisp_warmup_steps ? 1 : 0) +
            (opt.ppisp_exposure_from_exif != def_opt.ppisp_exposure_from_exif ? 1 : 0) +
            (opt.ppisp_use_controller != def_opt.ppisp_use_controller ? 1 : 0) +
            (floatDiff(opt.ppisp_controller_lr, def_opt.ppisp_controller_lr) ? 1 : 0) +
            (opt.exposure_correction_grid_start_iter != def_opt.exposure_correction_grid_start_iter ? 1 : 0) +
            (opt.use_bilateral_grid != def_opt.use_bilateral_grid ? 1 : 0) +
            (floatDiff(opt.bilateral_grid_lr, def_opt.bilateral_grid_lr) ? 1 : 0) +
            (floatDiff(opt.tv_loss_weight, def_opt.tv_loss_weight) ? 1 : 0) +
            (floatDiff(opt.sb_params_lr, def_opt.sb_params_lr) ? 1 : 0) +
            (floatDiff(opt.sb_color_reg, def_opt.sb_color_reg) ? 1 : 0) +
            (floatDiff(opt.sb_min_beta, def_opt.sb_min_beta) ? 1 : 0) +
            (opt.sb_start_iter != def_opt.sb_start_iter ? 1 : 0) +
            (opt.sb_strip_on_export != def_opt.sb_strip_on_export ? 1 : 0);

        if (beginSection("##SecAppearance", "外观校正与 Spherical Beta", false, app_mods, {
                {"独立 PPISP", "use_ppisp"},
                {"PPISP LR", "ppisp_lr"},
                {"PPISP 正则", "ppisp_reg_weight"},
                {"PPISP 预热步", "ppisp_warmup_steps"},
                {"EXIF 初始曝光", "ppisp_exposure_from_exif"},
                {"PPISP 控制器", "ppisp_use_controller"},
                {"控制器 LR", "ppisp_controller_lr"},
                {"曝光网格起始步", "exposure_correction_grid_start_iter"},
                {"独立双边网格", "use_bilateral_grid"},
                {"双边网格 LR", "bilateral_grid_lr"},
                {"TV 损失权重", "tv_loss_weight"},
                {"SB 学习率", "sb_params_lr"},
                {"SB 颜色正则", "sb_color_reg"},
                {"SB 最小 Beta", "sb_min_beta"},
                {"SB 启用步数", "sb_start_iter"},
                {"导出剔除 SB", "sb_strip_on_export"},
            }) &&
            beginPropTable("##TblAppearance")) {
            propRow("独立 PPISP", "use_ppisp", "启用独立的逐视角 ISP 颜色与暗角校正",
                    opt.use_ppisp != def_opt.use_ppisp,
                    [&]() { opt.use_ppisp = def_opt.use_ppisp; },
                    [&]() { theme::toggleSwitch("##use_ppisp", &opt.use_ppisp); });
            propRow("PPISP LR", "ppisp_lr", "PPISP 外观校正模块学习率",
                    floatDiff(opt.ppisp_lr, def_opt.ppisp_lr),
                    [&]() { opt.ppisp_lr = def_opt.ppisp_lr; },
                    [&]() { ImGui::InputFloat("##ppisp_lr", &opt.ppisp_lr, 0.0f, 0.0f, "%.5f"); });
            propRow("PPISP 正则", "ppisp_reg_weight", "防止外观校正过度漂移的正则权重",
                    floatDiff(opt.ppisp_reg_weight, def_opt.ppisp_reg_weight),
                    [&]() { opt.ppisp_reg_weight = def_opt.ppisp_reg_weight; },
                    [&]() { ImGui::InputFloat("##ppisp_reg_weight", &opt.ppisp_reg_weight, 0.0f, 0.0f, "%.5f"); });
            propRow("PPISP 预热步", "ppisp_warmup_steps", "开启 PPISP 优化前的预热迭代步数",
                    opt.ppisp_warmup_steps != def_opt.ppisp_warmup_steps,
                    [&]() { opt.ppisp_warmup_steps = def_opt.ppisp_warmup_steps; },
                    [&]() { ImGui::DragInt("##ppisp_warmup_steps", &opt.ppisp_warmup_steps, 50.0f, 0, 50000); });
            propRow("EXIF 初始曝光", "ppisp_exposure_from_exif", "从照片 EXIF 元数据初始化曝光参数",
                    opt.ppisp_exposure_from_exif != def_opt.ppisp_exposure_from_exif,
                    [&]() { opt.ppisp_exposure_from_exif = def_opt.ppisp_exposure_from_exif; },
                    [&]() { theme::toggleSwitch("##ppisp_exposure_from_exif", &opt.ppisp_exposure_from_exif); });
            propRow("PPISP 控制器", "ppisp_use_controller", "使用神经网络控制器从图像预测新视角曝光",
                    opt.ppisp_use_controller != def_opt.ppisp_use_controller,
                    [&]() { opt.ppisp_use_controller = def_opt.ppisp_use_controller; },
                    [&]() { theme::toggleSwitch("##ppisp_use_controller", &opt.ppisp_use_controller); });
            propRow("控制器 LR", "ppisp_controller_lr", "PPISP 预测控制器学习率",
                    floatDiff(opt.ppisp_controller_lr, def_opt.ppisp_controller_lr),
                    [&]() { opt.ppisp_controller_lr = def_opt.ppisp_controller_lr; },
                    [&]() { ImGui::InputFloat("##ppisp_controller_lr", &opt.ppisp_controller_lr, 0.0f, 0.0f, "%.5f"); });
            propRow("曝光网格起始步", "exposure_correction_grid_start_iter", "开始启用空间曝光残差网格的迭代步",
                    opt.exposure_correction_grid_start_iter != def_opt.exposure_correction_grid_start_iter,
                    [&]() { opt.exposure_correction_grid_start_iter = def_opt.exposure_correction_grid_start_iter; },
                    [&]() { ImGui::DragInt("##exposure_grid_start", &opt.exposure_correction_grid_start_iter, 50.0f, 0, 100000); });
            propRow("独立双边网格", "use_bilateral_grid", "使用双边网格平滑拟合逐帧色彩偏差",
                    opt.use_bilateral_grid != def_opt.use_bilateral_grid,
                    [&]() { opt.use_bilateral_grid = def_opt.use_bilateral_grid; },
                    [&]() { theme::toggleSwitch("##use_bilateral_grid", &opt.use_bilateral_grid); });
            propRow("双边网格 LR", "bilateral_grid_lr", "双边网格学习率",
                    floatDiff(opt.bilateral_grid_lr, def_opt.bilateral_grid_lr),
                    [&]() { opt.bilateral_grid_lr = def_opt.bilateral_grid_lr; },
                    [&]() { ImGui::InputFloat("##bilateral_grid_lr", &opt.bilateral_grid_lr, 0.0f, 0.0f, "%.5f"); });
            propRow("TV 损失权重", "tv_loss_weight", "双边网格总变差 (Total Variation) 平滑权重",
                    floatDiff(opt.tv_loss_weight, def_opt.tv_loss_weight),
                    [&]() { opt.tv_loss_weight = def_opt.tv_loss_weight; },
                    [&]() { ImGui::DragFloat("##tv_loss_weight", &opt.tv_loss_weight, 0.25f, 0.0f, 100.0f, "%.2f"); });
            propRow("SB 学习率", "sb_params_lr", "Spherical Beta 高光反射参数学习率",
                    floatDiff(opt.sb_params_lr, def_opt.sb_params_lr),
                    [&]() { opt.sb_params_lr = def_opt.sb_params_lr; },
                    [&]() { ImGui::InputFloat("##sb_params_lr", &opt.sb_params_lr, 0.0f, 0.0f, "%.5f"); });
            propRow("SB 颜色正则", "sb_color_reg", "SB 高光分量颜色正则权重",
                    floatDiff(opt.sb_color_reg, def_opt.sb_color_reg),
                    [&]() { opt.sb_color_reg = def_opt.sb_color_reg; },
                    [&]() { ImGui::InputFloat("##sb_color_reg", &opt.sb_color_reg, 0.0f, 0.0f, "%.5f"); });
            propRow("SB 最小 Beta", "sb_min_beta", "Spherical Beta 瓣宽最小下限",
                    floatDiff(opt.sb_min_beta, def_opt.sb_min_beta),
                    [&]() { opt.sb_min_beta = def_opt.sb_min_beta; },
                    [&]() { ImGui::InputFloat("##sb_min_beta", &opt.sb_min_beta, 0.0f, 0.0f, "%.3f"); });
            propRow("SB 启用步数", "sb_start_iter", "激活 Spherical Beta 高光分支的起始步",
                    opt.sb_start_iter != def_opt.sb_start_iter,
                    [&]() { opt.sb_start_iter = def_opt.sb_start_iter; },
                    [&]() { ImGui::DragInt("##sb_start_iter", &opt.sb_start_iter, 50.0f, 0, 100000); });
            propRow("导出剔除 SB", "sb_strip_on_export", "导出标准 PLY/SOG 时剔除 SB 扩展属性",
                    opt.sb_strip_on_export != def_opt.sb_strip_on_export,
                    [&]() { opt.sb_strip_on_export = def_opt.sb_strip_on_export; },
                    [&]() { theme::toggleSwitch("##sb_strip_on_export", &opt.sb_strip_on_export); });
            ImGui::EndTable();
        }

        // 7. Auto-CropBox, Mask & Pose
        const int crop_mods =
            (floatDiff(opt.cropbox_lr_scale, def_opt.cropbox_lr_scale) ? 1 : 0) +
            (floatDiff(opt.cropbox_loss_weight, def_opt.cropbox_loss_weight) ? 1 : 0) +
            (floatDiff(opt.cropbox_growth_inside, def_opt.cropbox_growth_inside) ? 1 : 0) +
            (floatDiff(opt.mask_opacity_penalty_weight, def_opt.mask_opacity_penalty_weight) ? 1 : 0) +
            (floatDiff(opt.mask_opacity_penalty_power, def_opt.mask_opacity_penalty_power) ? 1 : 0) +
            (opt.use_alpha_as_mask != def_opt.use_alpha_as_mask ? 1 : 0) +
            (opt.pose_opt != def_opt.pose_opt ? 1 : 0) +
            (opt.undistort != def_opt.undistort ? 1 : 0);

        if (beginSection("##SecCropPose", "Auto-CropBox、Mask 与姿态", false, crop_mods, {
                {"框外 LR 缩放", "cropbox_lr_scale"},
                {"框外 Loss 权重", "cropbox_loss_weight"},
                {"框内增长比例", "cropbox_growth_inside"},
                {"Mask 透明惩罚", "mask_opacity_penalty_weight"},
                {"Mask 惩罚幂次", "mask_opacity_penalty_power"},
                {"Alpha 作 Mask", "use_alpha_as_mask"},
                {"相机姿态优化", "pose_opt"},
                {"去畸变", "undistort"},
            }) &&
            beginPropTable("##TblCropPose")) {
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
            propRow("Mask 透明惩罚", "mask_opacity_penalty_weight", "惩罚前景 Mask 区域外产生不透明高斯",
                    floatDiff(opt.mask_opacity_penalty_weight, def_opt.mask_opacity_penalty_weight),
                    [&]() { opt.mask_opacity_penalty_weight = def_opt.mask_opacity_penalty_weight; },
                    [&]() { ImGui::InputFloat("##mask_opacity_penalty_weight", &opt.mask_opacity_penalty_weight, 0.0f, 0.0f, "%.3f"); });
            propRow("Mask 惩罚幂次", "mask_opacity_penalty_power", "Mask 不透明度惩罚项的非线性幂次",
                    floatDiff(opt.mask_opacity_penalty_power, def_opt.mask_opacity_penalty_power),
                    [&]() { opt.mask_opacity_penalty_power = def_opt.mask_opacity_penalty_power; },
                    [&]() { ImGui::InputFloat("##mask_opacity_penalty_power", &opt.mask_opacity_penalty_power, 0.0f, 0.0f, "%.2f"); });
            propRow("Alpha 作 Mask", "use_alpha_as_mask", "自动提取 RGBA PNG 透明通道作为 Mask",
                    opt.use_alpha_as_mask != def_opt.use_alpha_as_mask,
                    [&]() { opt.use_alpha_as_mask = def_opt.use_alpha_as_mask; },
                    [&]() { theme::toggleSwitch("##use_alpha_as_mask", &opt.use_alpha_as_mask); });
            propRow("相机姿态优化", "pose_opt", "训练时联合优化相机外参位姿 (R/t)",
                    opt.pose_opt != def_opt.pose_opt,
                    [&]() { opt.pose_opt = def_opt.pose_opt; },
                    [&]() { theme::toggleSwitch("##pose_opt", &opt.pose_opt); });
            propRow("去畸变", "undistort", "对输入的畸变相机模型执行实时去畸变",
                    opt.undistort != def_opt.undistort,
                    [&]() { opt.undistort = def_opt.undistort; },
                    [&]() { theme::toggleSwitch("##undistort", &opt.undistort); });
            ImGui::EndTable();
        }

        // 8. Evaluation Steps & Sparsification
        const int eval_mods =
            (opt.eval_all != def_opt.eval_all ? 1 : 0) +
            (opt.enable_save_eval_images != def_opt.enable_save_eval_images ? 1 : 0) +
            (floatDiff(opt.steps_scaler, def_opt.steps_scaler) ? 1 : 0) +
            (opt.eval_steps != def_opt.eval_steps ? 1 : 0) +
            (opt.save_steps != def_opt.save_steps ? 1 : 0) +
            (opt.enable_sparsity != def_opt.enable_sparsity ? 1 : 0) +
            (opt.popspa_target_count != def_opt.popspa_target_count ? 1 : 0);

        if (beginSection("##SecEvalSpa", "评估步数与稀疏化 (POPSpa)", false, eval_mods, {
                {"评估全部图片", "eval_all"},
                {"保存评估对比图", "enable_save_eval_images"},
                {"步数缩放系数", "steps_scaler"},
                {"评估节点步数", "eval_steps"},
                {"保存节点步数", "save_steps"},
                {"启用稀疏化", "enable_sparsity"},
                {"稀疏化目标点数", "popspa_target_count"},
            }) &&
            beginPropTable("##TblEvalSpa")) {
            propRow("评估全部图片", "eval_all", "评估阶段同时统计训练集与验证集全量图片",
                    opt.eval_all != def_opt.eval_all,
                    [&]() { opt.eval_all = def_opt.eval_all; },
                    [&]() { theme::toggleSwitch("##eval_all", &opt.eval_all); });
            propRow("保存评估对比图", "enable_save_eval_images", "评估时将渲染结果保存到输出目录",
                    opt.enable_save_eval_images != def_opt.enable_save_eval_images,
                    [&]() { opt.enable_save_eval_images = def_opt.enable_save_eval_images; },
                    [&]() { theme::toggleSwitch("##enable_save_eval_images", &opt.enable_save_eval_images); });
            propRow("步数缩放系数", "steps_scaler", "按比例整体缩放加密与评估调度步数",
                    floatDiff(opt.steps_scaler, def_opt.steps_scaler),
                    [&]() { opt.steps_scaler = def_opt.steps_scaler; },
                    [&]() { ImGui::InputFloat("##steps_scaler", &opt.steps_scaler, 0.0f, 0.0f, "%.2f"); });
            propRow("评估节点步数", "eval_steps", "逗号分隔的自动评估迭代步数列表",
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
            propRow("启用稀疏化", "enable_sparsity", "启用 POPSpa 高斯点数压缩稀疏化",
                    opt.enable_sparsity != def_opt.enable_sparsity,
                    [&]() { opt.enable_sparsity = def_opt.enable_sparsity; },
                    [&]() { theme::toggleSwitch("##enable_sparsity", &opt.enable_sparsity); });
            propRow("稀疏化目标点数", "popspa_target_count", "稀疏化压缩后的期望保留高斯数量",
                    opt.popspa_target_count != def_opt.popspa_target_count,
                    [&]() { opt.popspa_target_count = def_opt.popspa_target_count; },
                    [&]() {
                        if (ImGui::DragInt("##popspa_target_count", &opt.popspa_target_count, 4000.0f, 1000, 5000000))
                            opt.popspa_target_count = std::max(1000, opt.popspa_target_count);
                    });
            ImGui::EndTable();
        }

        // Footer actions (reset strategy defaults / save JSON)
        ImGui::Spacing();
        const float half_w = (ImGui::GetContentRegionAvail().x - ImGui::GetStyle().ItemSpacing.x) * 0.5f;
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
            if (ImGui::Button("取消", ImVec2(modal_btn_w, 0.0f))) {
                ImGui::CloseCurrentPopup();
            }
            ImGui::SameLine();
            theme::pushDangerButtonColors();
            if (ImGui::Button("确认恢复", ImVec2(modal_btn_w, 0.0f))) {
                const auto cfg = opt.config_file;
                opt = lfs::core::param::OptimizationParameters::defaults_for_strategy(opt.strategy);
                opt.config_file = cfg;
                steps_synced_ = false;
                ImGui::CloseCurrentPopup();
            }
            theme::popButtonColors();
            ImGui::EndPopup();
        }

        ImGui::SameLine();
        if (ImGui::Button("保存配置 JSON", ImVec2(-1.0f, 0.0f))) {
            if (on_save_json)
                on_save_json();
        }

        if (filtering && !any_match_found) {
            ImGui::Spacing();
            ImGui::PushStyleColor(ImGuiCol_Text, theme::colors::kTextMuted);
            ImGui::TextWrapped("未找到匹配 \"%s\" 的参数", search_buf_);
            ImGui::PopStyleColor();
            if (ImGui::SmallButton("清除搜索")) {
                search_buf_[0] = '\0';
            }
        }
    }

    void ParamsPanel::drawViewportParams(
        RenderSettings& render_settings,
        const bool has_skybox,
        const bool has_ppisp,
        const bool has_cropbox,
        bool& show_gizmo,
        bool& show_hud,
        const float dpi_scale,
        bool& nav_dirty_out) {
        ImGui::Spacing();
        if (theme::collapsingSection("##VpSecRender", "渲染通道与质量", true, false) && beginPropTable("##TblVpRender")) {
            drawSimpleRow("显示模式", "切换 3D 视口渲染通道 (快捷键 1~5)", dpi_scale, [&]() {
                constexpr const char* kDispModes[] = {"RGB", "深度图 (Turbo)", "法线图", "不透明度 (Alpha)", "原始点云"};
                int disp_idx = static_cast<int>(render_settings.display_mode);
                if (ImGui::Combo("##display_mode", &disp_idx, kDispModes, IM_ARRAYSIZE(kDispModes))) {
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
            } else if (render_settings.display_mode == DisplayMode::PointCloud) {
                drawSimpleRow("点云像素半径", "原始点云模式下每个点的像素半径", dpi_scale, [&]() {
                    if (ImGui::SliderInt("##point_radius", &render_settings.point_radius, 0, 3))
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
            drawSimpleRow("视口性能 HUD", "在视口左上角显示分辨率与帧耗时", dpi_scale, [&]() {
                theme::toggleSwitch("##show_hud", &show_hud);
            });
            ImGui::EndTable();
        }

        ImGui::Spacing();
        if (ImGui::Button("恢复视口默认设置", ImVec2(-1.0f, 0.0f))) {
            render_settings.display_mode = DisplayMode::RGB;
            render_settings.bg_rgb = {0.043f, 0.047f, 0.059f};
            render_settings.scaling_modifier = 1.0f;
            render_settings.depth_near = 0.2f;
            render_settings.depth_far = 35.0f;
            render_settings.point_radius = 1;
            render_settings.show_frustums = true;
            render_settings.show_cropbox = true;
            show_gizmo = true;
            show_hud = true;
            nav_dirty_out = true;
        }
    }

} // namespace lfs::slim
