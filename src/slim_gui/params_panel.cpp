/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "params_panel.hpp"

#include "theme.hpp"

#include <imgui.h>

#include <algorithm>
#include <cctype>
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
    } // namespace

    void ParamsPanel::draw(
        lfs::core::param::TrainingParameters& params,
        RenderSettings& render_settings,
        const bool lock_training_params,
        const float dpi_scale,
        const std::function<void()>& on_save_json,
        bool& nav_dirty_out) {
        auto& opt = params.optimization;
        auto& ds = params.dataset;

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

        // Search box
        ImGui::Spacing();
        const float clear_btn_w = search_buf_[0] != '\0' ? (28.0f * dpi_scale) : 0.0f;
        ImGui::SetNextItemWidth(clear_btn_w > 0.0f ? (-clear_btn_w - ImGui::GetStyle().ItemSpacing.x) : -1.0f);
        ImGui::InputTextWithHint("##ParamSearch", "搜索参数 (lr / gut / sky / ppisp / crop...)",
                                 search_buf_, sizeof(search_buf_));
        if (clear_btn_w > 0.0f) {
            ImGui::SameLine();
            if (ImGui::Button("×", ImVec2(clear_btn_w, 0.0f)))
                search_buf_[0] = '\0';
        }

        const std::string query = toLower(search_buf_);
        const bool filtering = !query.empty();

        auto beginSection = [&](const char* title, const bool default_open, std::initializer_list<std::pair<const char*, const char*>> keys) -> bool {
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
                ImGui::SetNextItemOpen(true, ImGuiCond_Always);
            } else {
                ImGui::SetNextItemOpen(default_open, ImGuiCond_Once);
            }
            return ImGui::CollapsingHeader(title);
        };

        auto showItem = [&](const char* lbl, const char* key) -> bool {
            return matchesFilter(query, lbl, key);
        };

        ImGui::BeginDisabled(lock_training_params);

        // 1. Core parameters (default open)
        if (beginSection("高频核心参数", true, {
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
                {"Auto-CropBox 裁剪训练", "crop_to_cropbox cropbox"},
                {"MIP 滤波", "mip_filter"},
                {"启用测试集评估", "enable_eval"},
            })) {
            if (showItem("总迭代数", "iterations")) {
                int iters = static_cast<int>(opt.iterations);
                if (ImGui::InputInt("总迭代数", &iters, 1000, 5000))
                    opt.iterations = static_cast<size_t>(std::clamp(iters, 100, 300000));
            }
            if (showItem("优化策略", "strategy mrnf mcmc igs")) {
                constexpr const char* kStrategies[] = {"mrnf", "mcmc", "igs+"};
                int strat_idx = 0;
                if (opt.strategy == "mcmc")
                    strat_idx = 1;
                else if (opt.strategy == "igs+")
                    strat_idx = 2;
                if (ImGui::Combo("优化策略", &strat_idx, kStrategies, IM_ARRAYSIZE(kStrategies)))
                    opt.strategy = kStrategies[strat_idx];
            }
            if (showItem("GUT 广义投影", "gut")) {
                if (ImGui::Checkbox("GUT 广义投影", &opt.gut)) {
                    render_settings.use_gut = opt.gut;
                    nav_dirty_out = true;
                }
            }
            if (showItem("校准修正", "calibration_correction"))
                ImGui::Checkbox("校准修正", &opt.calibration_correction);
            if (showItem("背景模式", "bg_mode skybox solidcolor")) {
                int bg_idx = (opt.bg_mode == lfs::core::param::BackgroundMode::Skybox) ? 1 : 0;
                constexpr const char* kBgModes[] = {"纯色 (SolidColor)", "天空球 (Skybox)"};
                if (ImGui::Combo("背景模式", &bg_idx, kBgModes, IM_ARRAYSIZE(kBgModes))) {
                    opt.bg_mode = (bg_idx == 1) ? lfs::core::param::BackgroundMode::Skybox
                                                : lfs::core::param::BackgroundMode::SolidColor;
                    render_settings.show_skybox = (bg_idx == 1);
                    nav_dirty_out = true;
                }
            }
            if (showItem("Mask 模式", "mask_mode segment_and_ignore")) {
                constexpr const char* kMaskModes[] = {"None", "Segment", "Ignore", "SegmentAndIgnore", "AlphaConsistent"};
                int mask_idx = static_cast<int>(opt.mask_mode);
                if (ImGui::Combo("Mask 模式", &mask_idx, kMaskModes, IM_ARRAYSIZE(kMaskModes)))
                    opt.mask_mode = static_cast<lfs::core::param::MaskMode>(mask_idx);
            }
            if (showItem("SH 阶数", "sh_degree"))
                ImGui::SliderInt("SH 阶数", &opt.sh_degree, 0, 3);
            if (showItem("SB 瓣数", "sb_lobes")) {
                if (ImGui::SliderInt("SB 瓣数", &opt.sb_lobes, 0, 4))
                    render_settings.enable_sb = (opt.sb_lobes > 0);
            }
            if (showItem("最大点数", "max_cap")) {
                ImGui::InputInt("最大点数 (Cap)", &opt.max_cap, 100000, 500000);
                opt.max_cap = std::max(10000, opt.max_cap);
            }
            if (showItem("PPISP 曝光校正", "use_exposure_correction ppisp"))
                ImGui::Checkbox("PPISP 曝光校正", &opt.use_exposure_correction);
            if (showItem("Auto-CropBox 裁剪训练", "crop_to_cropbox cropbox"))
                ImGui::Checkbox("Auto-CropBox 裁剪训练", &opt.crop_to_cropbox);
            if (showItem("MIP 滤波", "mip_filter")) {
                if (ImGui::Checkbox("MIP 滤波", &opt.mip_filter)) {
                    render_settings.mip_filter = opt.mip_filter;
                    nav_dirty_out = true;
                }
            }
            if (showItem("启用测试集评估", "enable_eval"))
                ImGui::Checkbox("启用测试集评估", &opt.enable_eval);
        }

        // 2. Dataset & Cache
        if (beginSection("数据集与缓存", false, {
                {"图像目录", "images"},
                {"降采样倍率", "resize_factor"},
                {"最大图像宽度", "max_width"},
                {"验证集间隔", "test_every"},
                {"最小轨迹长度", "min_track_length"},
                {"坐标中心化", "centralize_dataset"},
                {"反转 Mask", "invert_masks"},
                {"Mask 阈值", "mask_threshold"},
                {"使用内存缓存", "use_cpu_memory"},
                {"原始解码缓存比例", "raw_cache_memory_ratio"},
            })) {
            if (showItem("图像目录", "images")) {
                char buf[128]{};
                std::snprintf(buf, sizeof(buf), "%s", ds.images.c_str());
                if (ImGui::InputText("图像子目录 (images)", buf, sizeof(buf)))
                    ds.images = buf;
            }
            if (showItem("降采样倍率", "resize_factor"))
                ImGui::InputInt("降采样倍率 (-1 自动)", &ds.resize_factor);
            if (showItem("最大图像宽度", "max_width")) {
                ImGui::InputInt("最大宽 (max_width)", &ds.max_width, 256, 512);
                ds.max_width = std::max(256, ds.max_width);
            }
            if (showItem("验证集间隔", "test_every")) {
                ImGui::InputInt("评估间隔 (test_every)", &ds.test_every);
                ds.test_every = std::max(1, ds.test_every);
            }
            if (showItem("最小轨迹长度", "min_track_length")) {
                ImGui::InputInt("最小轨迹长度", &ds.min_track_length);
                ds.min_track_length = std::max(0, ds.min_track_length);
            }
            if (showItem("坐标中心化", "centralize_dataset")) {
                char buf[32]{};
                std::snprintf(buf, sizeof(buf), "%s", ds.centralize_dataset.c_str());
                if (ImGui::InputText("中心化 (centralize)", buf, sizeof(buf)))
                    ds.centralize_dataset = buf;
            }
            if (showItem("反转 Mask", "invert_masks")) {
                ImGui::Checkbox("反转 Mask", &ds.invert_masks);
                opt.invert_masks = ds.invert_masks;
            }
            if (showItem("Mask 阈值", "mask_threshold")) {
                ImGui::SliderFloat("Mask 阈值", &ds.mask_threshold, 0.0f, 1.0f, "%.2f");
                opt.mask_threshold = ds.mask_threshold;
            }
            if (showItem("使用内存缓存", "use_cpu_memory"))
                ImGui::Checkbox("启用 CPU 图像缓存", &ds.loading_params.use_cpu_memory);
            if (showItem("原始解码缓存比例", "raw_cache_memory_ratio"))
                ImGui::SliderFloat("解码缓存内存比例", &ds.loading_params.raw_cache_memory_ratio, 0.0f, 0.8f, "%.2f");
        }

        // 3. Learning rates & loss
        if (beginSection("学习率与损失权重", false, {
                {"位置学习率", "means_lr"},
                {"位置末期学习率", "means_lr_end"},
                {"射线深度 LR", "ray_depth_lr"},
                {"SH 学习率", "shs_lr"},
                {"透明度 LR", "opacity_lr"},
                {"尺度学习率", "scaling_lr"},
                {"尺度末期 LR", "scaling_lr_end"},
                {"旋转 LR", "rotation_lr"},
                {"后期 LR 退火", "late_lr_anneal"},
                {"DSSIM 权重", "lambda_dssim"},
                {"SH 升阶间隔", "sh_degree_interval"},
                {"过曝饱和阈值", "loss_saturation_threshold"},
            })) {
            if (showItem("位置学习率", "means_lr"))
                ImGui::InputFloat("means_lr", &opt.means_lr, 0.0f, 0.0f, "%.2e");
            if (showItem("位置末期学习率", "means_lr_end"))
                ImGui::InputFloat("means_lr_end", &opt.means_lr_end, 0.0f, 0.0f, "%.2e");
            if (showItem("射线深度 LR", "ray_depth_lr"))
                ImGui::InputFloat("ray_depth_lr", &opt.ray_depth_lr, 0.0f, 0.0f, "%.4f");
            if (showItem("SH 学习率", "shs_lr"))
                ImGui::InputFloat("shs_lr", &opt.shs_lr, 0.0f, 0.0f, "%.5f");
            if (showItem("透明度 LR", "opacity_lr"))
                ImGui::InputFloat("opacity_lr", &opt.opacity_lr, 0.0f, 0.0f, "%.5f");
            if (showItem("尺度学习率", "scaling_lr"))
                ImGui::InputFloat("scaling_lr", &opt.scaling_lr, 0.0f, 0.0f, "%.5f");
            if (showItem("尺度末期 LR", "scaling_lr_end"))
                ImGui::InputFloat("scaling_lr_end", &opt.scaling_lr_end, 0.0f, 0.0f, "%.5f");
            if (showItem("旋转 LR", "rotation_lr"))
                ImGui::InputFloat("rotation_lr", &opt.rotation_lr, 0.0f, 0.0f, "%.5f");
            if (showItem("后期 LR 退火", "late_lr_anneal"))
                ImGui::InputFloat("late_lr_anneal", &opt.late_lr_anneal, 0.0f, 0.0f, "%.3f");
            if (showItem("DSSIM 权重", "lambda_dssim"))
                ImGui::SliderFloat("lambda_dssim", &opt.lambda_dssim, 0.0f, 1.0f, "%.2f");
            if (showItem("SH 升阶间隔", "sh_degree_interval")) {
                int v = static_cast<int>(opt.sh_degree_interval);
                if (ImGui::InputInt("sh_degree_interval", &v, 100, 500))
                    opt.sh_degree_interval = static_cast<size_t>(std::max(100, v));
            }
            if (showItem("过曝饱和阈值", "loss_saturation_threshold"))
                ImGui::SliderFloat("过曝忽略阈值", &opt.loss_saturation_threshold, 0.0f, 1.0f, "%.2f");
        }

        // 4. Refinement & MRNF details
        if (beginSection("加密、剪枝与策略细节", false, {
                {"开始加密步", "start_refine"},
                {"结束加密步", "stop_refine"},
                {"加密频率", "refine_every"},
                {"重置频率", "reset_every"},
                {"最小透明度", "min_opacity"},
                {"剪枝阈值", "prune_opacity"},
                {"初始透明度", "init_opacity"},
                {"初始尺度", "init_scaling"},
                {"Morton 重排间隔", "morton_reorder_interval"},
                {"MRNF 增长比例", "grow_fraction"},
                {"MRNF 增长终止步", "grow_until_iter"},
                {"透明度衰减", "opacity_decay"},
                {"尺度衰减", "scale_decay"},
                {"位置噪声权重", "means_noise_weight"},
                {"边界百分位", "bounds_percentile"},
                {"使用误差图", "use_error_map"},
                {"使用边缘图", "use_edge_map"},
                {"最大屏幕占比", "max_screen_share"},
                {"屏幕占比惩罚", "screen_share_penalty"},
            })) {
            auto sizeField = [](const char* lbl, size_t& target, int min_v, int step) {
                int v = static_cast<int>(target);
                if (ImGui::InputInt(lbl, &v, step, step * 5))
                    target = static_cast<size_t>(std::max(min_v, v));
            };
            if (showItem("开始加密步", "start_refine"))
                sizeField("start_refine", opt.start_refine, 0, 100);
            if (showItem("结束加密步", "stop_refine"))
                sizeField("stop_refine", opt.stop_refine, 0, 500);
            if (showItem("加密频率", "refine_every"))
                sizeField("refine_every", opt.refine_every, 10, 50);
            if (showItem("重置频率", "reset_every"))
                sizeField("reset_every", opt.reset_every, 0, 500);
            if (showItem("最小透明度", "min_opacity"))
                ImGui::InputFloat("min_opacity", &opt.min_opacity, 0.0f, 0.0f, "%.4f");
            if (showItem("剪枝阈值", "prune_opacity"))
                ImGui::InputFloat("prune_opacity", &opt.prune_opacity, 0.0f, 0.0f, "%.4f");
            if (showItem("初始透明度", "init_opacity"))
                ImGui::SliderFloat("init_opacity", &opt.init_opacity, 0.01f, 0.99f, "%.2f");
            if (showItem("初始尺度", "init_scaling"))
                ImGui::InputFloat("init_scaling", &opt.init_scaling, 0.0f, 0.0f, "%.3f");
            if (showItem("Morton 重排间隔", "morton_reorder_interval"))
                sizeField("morton_reorder_interval", opt.morton_reorder_interval, 0, 500);
            if (showItem("MRNF 增长比例", "grow_fraction"))
                ImGui::SliderFloat("grow_fraction", &opt.grow_fraction, 0.01f, 0.25f, "%.3f");
            if (showItem("MRNF 增长终止步", "grow_until_iter"))
                sizeField("grow_until_iter", opt.grow_until_iter, 0, 1000);
            if (showItem("透明度衰减", "opacity_decay"))
                ImGui::InputFloat("opacity_decay", &opt.opacity_decay, 0.0f, 0.0f, "%.5f");
            if (showItem("尺度衰减", "scale_decay"))
                ImGui::InputFloat("scale_decay", &opt.scale_decay, 0.0f, 0.0f, "%.5f");
            if (showItem("位置噪声权重", "means_noise_weight"))
                ImGui::InputFloat("means_noise_weight", &opt.means_noise_weight, 1.0f, 10.0f, "%.1f");
            if (showItem("边界百分位", "bounds_percentile"))
                ImGui::SliderFloat("bounds_percentile", &opt.bounds_percentile, 0.5f, 1.0f, "%.2f");
            if (showItem("使用误差图", "use_error_map"))
                ImGui::Checkbox("use_error_map", &opt.use_error_map);
            if (showItem("使用边缘图", "use_edge_map"))
                ImGui::Checkbox("use_edge_map", &opt.use_edge_map);
            if (showItem("最大屏幕占比", "max_screen_share"))
                ImGui::SliderFloat("max_screen_share", &opt.max_screen_share, 0.0f, 1.0f, "%.2f");
            if (showItem("屏幕占比惩罚", "screen_share_penalty"))
                ImGui::InputFloat("screen_share_penalty", &opt.screen_share_penalty, 0.0f, 0.0f, "%.2f");
        }

        // 5. Regularization & geometry supervision
        if (beginSection("正则项与几何监督", false, {
                {"透明度正则", "opacity_reg"},
                {"尺度正则", "scale_reg"},
                {"尺度正则衰减幂", "scale_reg_decay_power"},
                {"有效秩正则", "erank_reg"},
                {"DC 颜色正则", "dc_reg"},
                {"SH 高阶正则", "sh_rest_reg"},
                {"天空零空间正则", "sky_nullspace_reg"},
                {"深度一致性正则", "depth_coherence_reg"},
                {"深度畸变正则", "depth_distortion_weight"},
                {"启用深度先验 Loss", "use_depth_loss"},
                {"深度 Loss 权重", "depth_loss_weight"},
                {"启用法线先验 Loss", "use_normal_loss"},
                {"法线 Loss 权重", "normal_loss_weight"},
                {"深度法线一致性", "normal_consistency_weight"},
                {"压扁正则", "normal_flatten_weight"},
            })) {
            if (showItem("透明度正则", "opacity_reg"))
                ImGui::InputFloat("opacity_reg", &opt.opacity_reg, 0.0f, 0.0f, "%.4f");
            if (showItem("尺度正则", "scale_reg"))
                ImGui::InputFloat("scale_reg", &opt.scale_reg, 0.0f, 0.0f, "%.4f");
            if (showItem("尺度正则衰减幂", "scale_reg_decay_power"))
                ImGui::InputFloat("scale_reg_decay_power", &opt.scale_reg_decay_power, 0.0f, 0.0f, "%.2f");
            if (showItem("有效秩正则", "erank_reg"))
                ImGui::InputFloat("erank_reg", &opt.erank_reg, 0.0f, 0.0f, "%.4f");
            if (showItem("DC 颜色正则", "dc_reg"))
                ImGui::InputFloat("dc_reg", &opt.dc_reg, 0.0f, 0.0f, "%.4f");
            if (showItem("SH 高阶正则", "sh_rest_reg"))
                ImGui::InputFloat("sh_rest_reg", &opt.sh_rest_reg, 0.0f, 0.0f, "%.4f");
            if (showItem("天空零空间正则", "sky_nullspace_reg"))
                ImGui::InputFloat("sky_nullspace_reg", &opt.sky_nullspace_reg, 0.0f, 0.0f, "%.4f");
            if (showItem("深度一致性正则", "depth_coherence_reg"))
                ImGui::InputFloat("depth_coherence_reg", &opt.depth_coherence_reg, 0.0f, 0.0f, "%.4f");
            if (showItem("深度畸变正则", "depth_distortion_weight"))
                ImGui::InputFloat("depth_distortion_weight", &opt.depth_distortion_weight, 0.0f, 0.0f, "%.4f");
            if (showItem("启用深度先验 Loss", "use_depth_loss"))
                ImGui::Checkbox("use_depth_loss", &opt.use_depth_loss);
            if (showItem("深度 Loss 权重", "depth_loss_weight"))
                ImGui::InputFloat("depth_loss_weight", &opt.depth_loss_weight, 0.0f, 0.0f, "%.3f");
            if (showItem("启用法线先验 Loss", "use_normal_loss"))
                ImGui::Checkbox("use_normal_loss", &opt.use_normal_loss);
            if (showItem("法线 Loss 权重", "normal_loss_weight"))
                ImGui::InputFloat("normal_loss_weight", &opt.normal_loss_weight, 0.0f, 0.0f, "%.4f");
            if (showItem("深度法线一致性", "normal_consistency_weight"))
                ImGui::InputFloat("normal_consistency_weight", &opt.normal_consistency_weight, 0.0f, 0.0f, "%.4f");
            if (showItem("压扁正则", "normal_flatten_weight"))
                ImGui::InputFloat("normal_flatten_weight", &opt.normal_flatten_weight, 0.0f, 0.0f, "%.4f");
        }

        // 6. Appearance (PPISP / Bilateral Grid / SB)
        if (beginSection("外观校正与 Spherical Beta", false, {
                {"独立 PPISP", "use_ppisp"},
                {"PPISP LR", "ppisp_lr"},
                {"PPISP 正则", "ppisp_reg_weight"},
                {"PPISP 预热步数", "ppisp_warmup_steps"},
                {"EXIF 初始曝光", "ppisp_exposure_from_exif"},
                {"PPISP 控制器", "ppisp_use_controller"},
                {"控制器 LR", "ppisp_controller_lr"},
                {"曝光残差网格起始步", "exposure_correction_grid_start_iter"},
                {"独立双边网格", "use_bilateral_grid"},
                {"双边网格 LR", "bilateral_grid_lr"},
                {"TV 损失权重", "tv_loss_weight"},
                {"SB 学习率", "sb_params_lr"},
                {"SB 颜色正则", "sb_color_reg"},
                {"SB 最小 Beta", "sb_min_beta"},
                {"SB 启用步数", "sb_start_iter"},
                {"导出时剔除 SB", "sb_strip_on_export"},
            })) {
            if (showItem("独立 PPISP", "use_ppisp"))
                ImGui::Checkbox("use_ppisp", &opt.use_ppisp);
            if (showItem("PPISP LR", "ppisp_lr"))
                ImGui::InputFloat("ppisp_lr", &opt.ppisp_lr, 0.0f, 0.0f, "%.5f");
            if (showItem("PPISP 正则", "ppisp_reg_weight"))
                ImGui::InputFloat("ppisp_reg_weight", &opt.ppisp_reg_weight, 0.0f, 0.0f, "%.5f");
            if (showItem("PPISP 预热步数", "ppisp_warmup_steps"))
                ImGui::InputInt("ppisp_warmup_steps", &opt.ppisp_warmup_steps, 100, 500);
            if (showItem("EXIF 初始曝光", "ppisp_exposure_from_exif"))
                ImGui::Checkbox("ppisp_exposure_from_exif", &opt.ppisp_exposure_from_exif);
            if (showItem("PPISP 控制器", "ppisp_use_controller"))
                ImGui::Checkbox("ppisp_use_controller", &opt.ppisp_use_controller);
            if (showItem("控制器 LR", "ppisp_controller_lr"))
                ImGui::InputFloat("ppisp_controller_lr", &opt.ppisp_controller_lr, 0.0f, 0.0f, "%.5f");
            if (showItem("曝光残差网格起始步", "exposure_correction_grid_start_iter"))
                ImGui::InputInt("exposure_grid_start", &opt.exposure_correction_grid_start_iter, 100, 500);
            if (showItem("独立双边网格", "use_bilateral_grid"))
                ImGui::Checkbox("use_bilateral_grid", &opt.use_bilateral_grid);
            if (showItem("双边网格 LR", "bilateral_grid_lr"))
                ImGui::InputFloat("bilateral_grid_lr", &opt.bilateral_grid_lr, 0.0f, 0.0f, "%.5f");
            if (showItem("TV 损失权重", "tv_loss_weight"))
                ImGui::InputFloat("tv_loss_weight", &opt.tv_loss_weight, 0.5f, 2.0f, "%.2f");
            if (showItem("SB 学习率", "sb_params_lr"))
                ImGui::InputFloat("sb_params_lr", &opt.sb_params_lr, 0.0f, 0.0f, "%.5f");
            if (showItem("SB 颜色正则", "sb_color_reg"))
                ImGui::InputFloat("sb_color_reg", &opt.sb_color_reg, 0.0f, 0.0f, "%.5f");
            if (showItem("SB 最小 Beta", "sb_min_beta"))
                ImGui::InputFloat("sb_min_beta", &opt.sb_min_beta, 0.0f, 0.0f, "%.3f");
            if (showItem("SB 启用步数", "sb_start_iter"))
                ImGui::InputInt("sb_start_iter", &opt.sb_start_iter, 100, 500);
            if (showItem("导出时剔除 SB", "sb_strip_on_export"))
                ImGui::Checkbox("sb_strip_on_export", &opt.sb_strip_on_export);
        }

        // 7. Auto-CropBox, Mask & Pose
        if (beginSection("Auto-CropBox、Mask 与姿态", false, {
                {"框外 LR 缩放", "cropbox_lr_scale"},
                {"框外 Loss 权重", "cropbox_loss_weight"},
                {"框内增长比例", "cropbox_growth_inside"},
                {"Mask 透明度惩罚权重", "mask_opacity_penalty_weight"},
                {"Mask 惩罚幂次", "mask_opacity_penalty_power"},
                {"自动用 RGBA Alpha 作 Mask", "use_alpha_as_mask"},
                {"相机姿态优化", "pose_opt"},
                {"去畸变", "undistort"},
            })) {
            if (showItem("框外 LR 缩放", "cropbox_lr_scale"))
                ImGui::SliderFloat("cropbox_lr_scale", &opt.cropbox_lr_scale, 0.0f, 1.0f, "%.2f");
            if (showItem("框外 Loss 权重", "cropbox_loss_weight"))
                ImGui::SliderFloat("cropbox_loss_weight", &opt.cropbox_loss_weight, 0.0f, 1.0f, "%.2f");
            if (showItem("框内增长比例", "cropbox_growth_inside"))
                ImGui::SliderFloat("cropbox_growth_inside", &opt.cropbox_growth_inside, 0.0f, 1.0f, "%.2f");
            if (showItem("Mask 透明度惩罚权重", "mask_opacity_penalty_weight"))
                ImGui::InputFloat("mask_opacity_penalty_weight", &opt.mask_opacity_penalty_weight, 0.0f, 0.0f, "%.3f");
            if (showItem("Mask 惩罚幂次", "mask_opacity_penalty_power"))
                ImGui::InputFloat("mask_opacity_penalty_power", &opt.mask_opacity_penalty_power, 0.0f, 0.0f, "%.2f");
            if (showItem("自动用 RGBA Alpha 作 Mask", "use_alpha_as_mask"))
                ImGui::Checkbox("use_alpha_as_mask", &opt.use_alpha_as_mask);
            if (showItem("相机姿态优化", "pose_opt"))
                ImGui::Checkbox("pose_opt", &opt.pose_opt);
            if (showItem("去畸变", "undistort"))
                ImGui::Checkbox("undistort", &opt.undistort);
        }

        // 8. Evaluation Steps & Sparsification
        if (beginSection("评估步数与稀疏化 (POPSpa)", false, {
                {"评估全部图片", "eval_all"},
                {"保存评估对比图", "enable_save_eval_images"},
                {"步数缩放系数", "steps_scaler"},
                {"评估节点步数", "eval_steps"},
                {"保存节点步数", "save_steps"},
                {"启用稀疏化", "enable_sparsity"},
                {"稀疏化目标点数", "popspa_target_count"},
            })) {
            if (showItem("评估全部图片", "eval_all"))
                ImGui::Checkbox("eval_all", &opt.eval_all);
            if (showItem("保存评估对比图", "enable_save_eval_images"))
                ImGui::Checkbox("enable_save_eval_images", &opt.enable_save_eval_images);
            if (showItem("步数缩放系数", "steps_scaler"))
                ImGui::InputFloat("steps_scaler", &opt.steps_scaler, 0.0f, 0.0f, "%.2f");
            if (showItem("评估节点步数", "eval_steps")) {
                if (ImGui::InputText("eval_steps", eval_steps_buf_, sizeof(eval_steps_buf_))) {
                    opt.eval_steps = parseStepList(eval_steps_buf_);
                    last_eval_hash_ = hashSteps(opt.eval_steps);
                }
            }
            if (showItem("保存节点步数", "save_steps")) {
                if (ImGui::InputText("save_steps", save_steps_buf_, sizeof(save_steps_buf_))) {
                    opt.save_steps = parseStepList(save_steps_buf_);
                    last_save_hash_ = hashSteps(opt.save_steps);
                }
            }
            if (showItem("启用稀疏化", "enable_sparsity"))
                ImGui::Checkbox("enable_sparsity", &opt.enable_sparsity);
            if (showItem("稀疏化目标点数", "popspa_target_count")) {
                ImGui::InputInt("popspa_target_count", &opt.popspa_target_count, 16000, 64000);
                opt.popspa_target_count = std::max(1000, opt.popspa_target_count);
            }
        }

        // Footer actions (reset strategy defaults / save JSON)
        ImGui::Spacing();
        const float half_w = (ImGui::GetContentRegionAvail().x - ImGui::GetStyle().ItemSpacing.x) * 0.5f;
        if (ImGui::Button("恢复策略默认", ImVec2(half_w, 0.0f))) {
            const auto cfg = opt.config_file;
            opt = lfs::core::param::OptimizationParameters::defaults_for_strategy(opt.strategy);
            opt.config_file = cfg;
            steps_synced_ = false;
        }
        ImGui::EndDisabled();

        ImGui::SameLine();
        if (ImGui::Button("保存配置 JSON", ImVec2(-1.0f, 0.0f))) {
            if (on_save_json)
                on_save_json();
        }

        // 9. Viewport Render Controls
        if (beginSection("3D 视口渲染设置", true, {
                {"显示模式", "display_mode rgb depth normal alpha pointcloud"},
                {"深度范围", "depth_near depth_far"},
                {"视锥", "frustums"},
                {"CropBox 线框", "cropbox"},
                {"Skybox", "skybox"},
                {"PPISP", "ppisp"},
                {"高斯缩放", "scaling_modifier"},
                {"背景色", "bg_rgb"},
            })) {
            constexpr const char* kDispModes[] = {"RGB", "深度图 (Turbo)", "法线图", "不透明度 (Alpha)", "原始点云"};
            int disp_idx = static_cast<int>(render_settings.display_mode);
            if (ImGui::Combo("显示模式", &disp_idx, kDispModes, IM_ARRAYSIZE(kDispModes))) {
                render_settings.display_mode = static_cast<DisplayMode>(disp_idx);
                nav_dirty_out = true;
            }
            if (render_settings.display_mode == DisplayMode::Depth) {
                if (ImGui::DragFloatRange2("深度范围", &render_settings.depth_near, &render_settings.depth_far,
                                           0.1f, 0.05f, 500.0f, "近: %.1fm", "远: %.1fm")) {
                    nav_dirty_out = true;
                }
            } else if (render_settings.display_mode == DisplayMode::PointCloud) {
                if (ImGui::SliderInt("点云像素半径", &render_settings.point_radius, 0, 3))
                    nav_dirty_out = true;
            }

            if (ImGui::Checkbox("视锥 (Frustums)", &render_settings.show_frustums))
                nav_dirty_out = true;
            ImGui::SameLine();
            if (ImGui::Checkbox("CropBox 线框", &render_settings.show_cropbox))
                nav_dirty_out = true;

            if (ImGui::Checkbox("Skybox", &render_settings.show_skybox))
                nav_dirty_out = true;
            ImGui::SameLine();
            if (ImGui::Checkbox("PPISP", &render_settings.apply_ppisp))
                nav_dirty_out = true;
            ImGui::SameLine();
            if (ImGui::Checkbox("MIP##VpMip", &render_settings.mip_filter))
                nav_dirty_out = true;

            if (ImGui::SliderFloat("高斯缩放", &render_settings.scaling_modifier, 0.1f, 1.5f, "%.2f"))
                nav_dirty_out = true;
            if (ImGui::ColorEdit3("背景色", render_settings.bg_rgb.data()))
                nav_dirty_out = true;
        }
    }

} // namespace lfs::slim
