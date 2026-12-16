/* Copyright (c) 2026 Geosun. All rights reserved. */

#include "gui/params_panel.hpp"

#include "app/training_session.hpp"
#include "gui/nav_camera.hpp"
#include "gui/theme.hpp"
#include "gui/viewport_bridge.hpp"

#include <imgui.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <cfloat>
#include <cmath>
#include <format>
#include <iterator>
#include <string>
#include <string_view>
#include <vector>

namespace geosun::splat::gui {

namespace {

bool icontains(std::string_view hay, std::string_view needle) {
  if (needle.empty()) return true;
  const auto it = std::search(
      hay.begin(), hay.end(), needle.begin(), needle.end(),
      [](char a, char b) {
        return std::tolower(static_cast<unsigned char>(a)) ==
               std::tolower(static_cast<unsigned char>(b));
      });
  return it != hay.end();
}

void rescaleSchedule(TrainConfig& cfg, int old_iters, int new_iters) {
  if (old_iters <= 0 || new_iters <= 0 || old_iters == new_iters) return;
  const double ratio = static_cast<double>(new_iters) / static_cast<double>(old_iters);
  auto scale_step = [ratio, new_iters](int& v, int min_v) {
    if (v > 0) {
      v = std::clamp(static_cast<int>(std::llround(static_cast<double>(v) * ratio)), min_v, new_iters);
    }
  };
  scale_step(cfg.stop_refine, 1);
  scale_step(cfg.grow_until_iter, 1);
  scale_step(cfg.refine_every, 10);
  scale_step(cfg.sb_start_iter, 10);
  scale_step(cfg.exposure_grid_start_iter, 10);
  scale_step(cfg.color_variance_warmup, 50);
}

bool matchFilter(
    std::string_view label,
    std::string_view key,
    std::string_view query,
    bool only_modified,
    bool modified) {
  if (only_modified && !modified) return false;
  return icontains(label, query) || icontains(key, query);
}

bool floatModified(float a, float b) {
  return std::fabs(a - b) > 1e-6f;
}

bool beginPropertyTable(const char* table_id) {
  if (!ImGui::BeginTable(table_id, 2, ImGuiTableFlags_SizingStretchProp | ImGuiTableFlags_PadOuterX)) {
    return false;
  }
  ImGui::TableSetupColumn("Label", ImGuiTableColumnFlags_WidthStretch, 0.45f);
  ImGui::TableSetupColumn("Control", ImGuiTableColumnFlags_WidthStretch, 0.55f);
  return true;
}

void drawPropertyLabel(const char* label, const char* help, bool modified, float dpi_scale) {
  ImGui::TableNextRow();
  ImGui::TableNextColumn();
  ImGui::AlignTextToFramePadding();
  if (modified) {
    const ImVec2 pos = ImGui::GetCursorScreenPos();
    const float r = 2.5f * dpi_scale;
    const float cy = pos.y + ImGui::GetFrameHeight() * 0.5f;
    ImGui::GetWindowDrawList()->AddCircleFilled(
        ImVec2(pos.x + r, cy), r, theme::colors::u32(theme::colors::kAccent));
    ImGui::SetCursorPosX(ImGui::GetCursorPosX() + 9.0f * dpi_scale);
    ImGui::TextColored(theme::colors::kTextPrimary, "%s", label);
  } else {
    ImGui::TextColored(theme::colors::kTextSecondary, "%s", label);
  }
  if (help && help[0] && ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) {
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
  if (stretch_item) {
    ImGui::SetNextItemWidth(std::max(48.0f, ImGui::GetContentRegionAvail().x - reset_slot));
  }
  draw_fn();
  if (modified && !locked) {
    ImGui::SameLine();
    if (theme::ghostIconButton("##rst", theme::IconType::Reset, "恢复默认值")) {
      reset_fn();
    }
  }
  ImGui::PopID();
}

}  // namespace

void ParamsPanel::drawTrainingParams(
    TrainConfig& cfg,
    RenderSettings& render_settings,
    bool lock_training_params,
    bool needs_dataset_reload,
    bool locked_closed_black,
    float dpi_scale,
    const ParamsPanelCallbacks& callbacks,
    bool& nav_dirty_out) {
  const TrainConfig defaults{};
  const ImGuiStyle& st = ImGui::GetStyle();
  const float avail_w = ImGui::GetContentRegionAvail().x;
  const float only_mod_w = std::max(46.0f * dpi_scale, ImGui::CalcTextSize("仅改").x + st.FramePadding.x * 2.0f);
  const float search_w = std::max(80.0f * dpi_scale, avail_w - only_mod_w - st.ItemSpacing.x);

  const bool focus_now = focus_search_requested_;
  focus_search_requested_ = false;
  theme::searchInput(
      "##ParamSearch", "搜索参数 (名称 / CLI)...",
      search_buf_, sizeof(search_buf_), search_w, dpi_scale, focus_now);
  ImGui::SameLine();
  if (only_modified_) {
    ImGui::PushStyleColor(ImGuiCol_Button, theme::colors::kAccentMuted);
    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, theme::colors::kAccentMuted);
    ImGui::PushStyleColor(ImGuiCol_Border, theme::colors::kAccentBorder);
    ImGui::PushStyleVar(ImGuiStyleVar_FrameBorderSize, 1.0f);
  }
  if (ImGui::Button("仅改##OnlyMod", ImVec2(only_mod_w, 0.0f))) {
    only_modified_ = !only_modified_;
  }
  if (only_modified_) {
    ImGui::PopStyleVar();
    ImGui::PopStyleColor(3);
  }
  if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) {
    ImGui::SetTooltip("仅显示已偏离默认值的参数");
  }

  ImGui::Spacing();
  const float btn_w = std::max(54.0f * dpi_scale, (avail_w - st.ItemSpacing.x * 2.0f) / 3.0f);
  if (theme::ghostIconTextButton("加载配置##LoadCfg", theme::IconType::Folder, ImVec2(btn_w, 0.0f))) {
    if (callbacks.on_load_json) callbacks.on_load_json();
  }
  ImGui::SameLine();
  if (theme::ghostIconTextButton("保存配置##SaveCfg", theme::IconType::Check, ImVec2(btn_w, 0.0f))) {
    if (callbacks.on_save_json) callbacks.on_save_json();
  }
  ImGui::SameLine();
  ImGui::BeginDisabled(lock_training_params);
  if (theme::ghostIconTextButton("恢复默认##ResetCfg", theme::IconType::Reset, ImVec2(btn_w, 0.0f))) {
    cfg = defaults;
    render_settings.show_skybox = cfg.use_skybox && !locked_closed_black;
    render_settings.apply_appearance = cfg.use_exposure_correction;
    render_settings.enable_sb = (cfg.sb_lobes > 0);
    nav_dirty_out = true;
  }
  ImGui::EndDisabled();

  if (lock_training_params) {
    ImGui::Spacing();
    ImGui::TextColored(theme::colors::kWarning, "训练进行中：结构参数已锁定，停止或重置后可修改。");
  }
  if (needs_dataset_reload) {
    ImGui::TextColored(theme::colors::kWarning, "分辨率或评估划分已更改，下次启动或重载数据集时生效。");
  }

  const std::string_view query(search_buf_);
  const bool searching = !query.empty() || only_modified_;

  ImGui::BeginDisabled(lock_training_params);

  if (!searching) {
    ImGui::Spacing();
    constexpr const char* kPresets[] = {"快速 (10k)", "均衡 (20k)", "精细 (30k)"};
    int preset_idx = (cfg.iterations == 10000) ? 0 : (cfg.iterations == 20000 ? 1 : (cfg.iterations == 30000 ? 2 : -1));
    if (theme::segmentedToggle("##QualityPreset", kPresets, 3, &preset_idx, 0.0f, nullptr, nullptr, avail_w)) {
      const int next_iters = (preset_idx == 0) ? 10000 : (preset_idx == 1 ? 20000 : 30000);
      if (link_schedule_to_iterations_) {
        rescaleSchedule(cfg, cfg.iterations, next_iters);
      }
      cfg.iterations = next_iters;
    }
  }

  auto bool_row = [&](const char* label, const char* key, bool& val, bool def_v, const char* help,
                      const std::function<void()>& on_change = {}) {
    const bool mod = (val != def_v);
    if (!matchFilter(label, key, query, only_modified_, mod)) return;
    drawPropertyLabel(label, help, mod, dpi_scale);
    drawPropertyControl(
        key, mod, lock_training_params, false,
        [&]() {
          if (theme::toggleSwitch("##ctrl", &val) && on_change) on_change();
        },
        [&]() {
          val = def_v;
          if (on_change) on_change();
        });
  };

  auto int_row = [&](const char* label, const char* key, int& val, int def_v,
                     int min_v, int max_v, float speed, const char* help) {
    const bool mod = (val != def_v);
    if (!matchFilter(label, key, query, only_modified_, mod)) return;
    drawPropertyLabel(label, help, mod, dpi_scale);
    drawPropertyControl(
        key, mod, lock_training_params, true,
        [&]() {
          if (ImGui::DragInt("##ctrl", &val, speed, min_v, max_v)) {
            val = std::clamp(val, min_v, max_v);
          }
        },
        [&]() { val = def_v; });
  };

  auto float_row = [&](const char* label, const char* key, float& val, float def_v,
                       float min_v, float max_v, float speed, const char* fmt, const char* help) {
    const bool mod = floatModified(val, def_v);
    if (!matchFilter(label, key, query, only_modified_, mod)) return;
    drawPropertyLabel(label, help, mod, dpi_scale);
    drawPropertyControl(
        key, mod, lock_training_params, true,
        [&]() {
          if (ImGui::DragFloat("##ctrl", &val, speed, min_v, max_v, fmt)) {
            val = std::clamp(val, min_v, max_v);
          }
        },
        [&]() { val = def_v; });
  };

  // 1. 核心与容量
  const int core_mods =
      (cfg.iterations != defaults.iterations) + (cfg.max_cap != defaults.max_cap) +
      (cfg.resize_factor != defaults.resize_factor) + (cfg.max_width != defaults.max_width) +
      (cfg.use_skybox != defaults.use_skybox) + (cfg.sb_lobes != defaults.sb_lobes) +
      (cfg.sh_degree != defaults.sh_degree) + (cfg.sb_strip_on_export != defaults.sb_strip_on_export) +
      (cfg.test_every != defaults.test_every) + (cfg.eval_all != defaults.eval_all) +
      (cfg.seed != defaults.seed);
  if (theme::collapsingSection("##SecCore", "核心与容量", true, searching, core_mods)) {
    if (beginPropertyTable("##TblCore")) {
      const bool iter_mod = (cfg.iterations != defaults.iterations);
      if (matchFilter("总迭代步数 iterations", "--iterations", query, only_modified_, iter_mod)) {
        drawPropertyLabel("总迭代步数", "总训练迭代步数；联动开启时将按比例缩放 MRNF 与外观日程。", iter_mod, dpi_scale);
        drawPropertyControl(
            "iterations", iter_mod, lock_training_params, true,
            [&]() {
              int iters = cfg.iterations;
              if (ImGui::DragInt("##ctrl", &iters, 100.0f, 100, 500000)) {
                iters = std::clamp(iters, 100, 500000);
                if (link_schedule_to_iterations_) rescaleSchedule(cfg, cfg.iterations, iters);
                cfg.iterations = iters;
              }
            },
            [&]() {
              if (link_schedule_to_iterations_) rescaleSchedule(cfg, cfg.iterations, defaults.iterations);
              cfg.iterations = defaults.iterations;
            });
      }
      if (!searching) {
        drawPropertyLabel("联动缩放日程", "调整总步数时同步缩放 MRNF/SB/外观节点。", false, dpi_scale);
        drawPropertyControl("link_sched", false, lock_training_params, false,
                            [&]() { theme::toggleSwitch("##ctrl", &link_schedule_to_iterations_); }, []() {});
      }
      const bool rf_mod = (cfg.resize_factor != defaults.resize_factor);
      if (matchFilter("图像缩放因子 resize_factor", "--resize-factor", query, only_modified_, rf_mod)) {
        drawPropertyLabel("图像缩放因子", "训练图像下采样倍率（修改后需重载数据集）。", rf_mod, dpi_scale);
        drawPropertyControl(
            "resize_factor", rf_mod, lock_training_params, true,
            [&]() {
              constexpr const char* kResizeItems[] = {"1x 原图", "2x 半分辨率 (默认)", "4x 四分之一", "8x 八分之一"};
              int idx = (cfg.resize_factor <= 1) ? 0 : (cfg.resize_factor <= 2 ? 1 : (cfg.resize_factor <= 4 ? 2 : 3));
              if (theme::combo("##ctrl", &idx, kResizeItems, 4)) {
                cfg.resize_factor = (idx == 0) ? 1 : (idx == 1 ? 2 : (idx == 2 ? 4 : 8));
              }
            },
            [&]() { cfg.resize_factor = defaults.resize_factor; });
      }
      int_row("最大图像边长", "--max-width", cfg.max_width, defaults.max_width, 256, 16384, 32.0f, "训练图像最大像素宽度。");
      int_row("高斯最大容量", "--max-cap", cfg.max_cap, defaults.max_cap, 10000, 20000000, 25000.0f, "MRNF 允许的活跃高斯点上限。");
      const bool sky_mod = (cfg.use_skybox != defaults.use_skybox);
      if (matchFilter("天空盒球谐 use_skybox", "--use-skybox", query, only_modified_, sky_mod)) {
        drawPropertyLabel("天空盒球谐",
                          locked_closed_black ? "闭黑场景已锁定禁用天空盒。" : "启用 3 阶球谐天空盒拟合无限远背景。",
                          sky_mod, dpi_scale);
        ImGui::BeginDisabled(locked_closed_black);
        drawPropertyControl(
            "use_skybox", sky_mod, lock_training_params, false,
            [&]() {
              if (theme::toggleSwitch("##ctrl", &cfg.use_skybox)) {
                render_settings.show_skybox = cfg.use_skybox && !locked_closed_black;
                nav_dirty_out = true;
              }
            },
            [&]() {
              cfg.use_skybox = defaults.use_skybox;
              render_settings.show_skybox = cfg.use_skybox && !locked_closed_black;
              nav_dirty_out = true;
            });
        ImGui::EndDisabled();
      }
      const bool sb_mod = (cfg.sb_lobes != defaults.sb_lobes);
      if (matchFilter("SB 高光瓣数 sb_lobes", "--sb-lobes", query, only_modified_, sb_mod)) {
        drawPropertyLabel("SB 高光瓣数", "Spherical Beta 镜面瓣数量（0 为纯漫反射）。", sb_mod, dpi_scale);
        drawPropertyControl(
            "sb_lobes", sb_mod, lock_training_params, true,
            [&]() {
              constexpr const char* kSbItems[] = {"0 (纯漫反射)", "2 (默认)", "3", "4"};
              int idx = (cfg.sb_lobes == 0) ? 0 : (cfg.sb_lobes <= 2 ? 1 : (cfg.sb_lobes == 3 ? 2 : 3));
              if (theme::combo("##ctrl", &idx, kSbItems, 4)) {
                cfg.sb_lobes = (idx == 0) ? 0 : (idx == 1 ? 2 : (idx == 2 ? 3 : 4));
                render_settings.enable_sb = (cfg.sb_lobes > 0);
                nav_dirty_out = true;
              }
            },
            [&]() {
              cfg.sb_lobes = defaults.sb_lobes;
              render_settings.enable_sb = (cfg.sb_lobes > 0);
              nav_dirty_out = true;
            });
      }
      int_row("漫反射 SH 阶数", "--sh-degree", cfg.sh_degree, defaults.sh_degree, 0, 0, 0.1f, "基础漫反射球谐阶数。");
      bool_row("导出剥离 SB", "--sb-strip-on-export", cfg.sb_strip_on_export, defaults.sb_strip_on_export, "导出 PLY/SOG 时剥离镜面项。");
      int_row("验证抽样间隔", "--test-every", cfg.test_every, defaults.test_every, 1, 1000, 1.0f, "每 N 帧留出 1 帧作为验证集。");
      bool_row("全量视图评估", "--eval-all", cfg.eval_all, defaults.eval_all, "不留出验证集，全部帧参与训练和评估。");
      int_row("随机种子", "--seed", cfg.seed, defaults.seed, 0, 2147483647, 1.0f, "固定训练随机种子。");
      ImGui::EndTable();
    }
  }

  // 2. 外观与曝光补偿 (矿洞/涵洞)
  const int app_mods =
      (cfg.use_exposure_correction != defaults.use_exposure_correction) +
      (cfg.exposure_grid_start_iter != defaults.exposure_grid_start_iter) +
      floatModified(cfg.exposure_lr, defaults.exposure_lr) +
      floatModified(cfg.skybox_lr, defaults.skybox_lr);
  if (theme::collapsingSection("##SecApp", "外观与曝光补偿 (矿洞/涵洞)", true, searching, app_mods)) {
    if (beginPropertyTable("##TblApp")) {
      bool_row("物理外观与曝光链", "--use-exposure-correction", cfg.use_exposure_correction,
               defaults.use_exposure_correction, "联合求解每帧曝光/白平衡、相机光栅、双边网格与眩光。",
               [&]() {
                 render_settings.apply_appearance = cfg.use_exposure_correction;
                 nav_dirty_out = true;
               });
      ImGui::BeginDisabled(!cfg.use_exposure_correction);
      int_row("双边网格起始步", "--exposure-grid-start-iter", cfg.exposure_grid_start_iter,
              defaults.exposure_grid_start_iter, 0, 500000, 20.0f, "启用单帧双边外观网格的步数（眩光为 1/4 步）。");
      float_row("外观链学习率", "--exposure-lr", cfg.exposure_lr, defaults.exposure_lr, 0.0f, 0.5f, 0.001f, "%.4f", "曝光与光栅外观参数学习率。");
      ImGui::EndDisabled();
      float_row("天空盒 SH 学习率", "--skybox-lr", cfg.skybox_lr, defaults.skybox_lr, 0.0f, 0.5f, 0.0005f, "%.5f", "3 阶天空盒球谐学习率。");
      ImGui::EndTable();
    }
  }

  // 3. 密度控制 (MRNF)
  const int mrnf_mods =
      (cfg.refine_every != defaults.refine_every) + (cfg.grow_until_iter != defaults.grow_until_iter) +
      (cfg.stop_refine != defaults.stop_refine) + (cfg.morton_reorder_interval != defaults.morton_reorder_interval) +
      (cfg.crop_to_cropbox != defaults.crop_to_cropbox) + floatModified(cfg.cropbox_loss_weight, defaults.cropbox_loss_weight) +
      floatModified(cfg.cropbox_lr_scale, defaults.cropbox_lr_scale) + floatModified(cfg.cropbox_growth_inside, defaults.cropbox_growth_inside);
  if (theme::collapsingSection("##SecMrnf", "密度控制 (MRNF)", true, searching, mrnf_mods)) {
    if (beginPropertyTable("##TblMrnf")) {
      int_row("致密化周期", "--refine-every", cfg.refine_every, defaults.refine_every, 1, 50000, 5.0f, "执行分裂/回收的步数间隔。");
      int_row("停止生长步数", "--grow-until-iter", cfg.grow_until_iter, defaults.grow_until_iter, 0, 500000, 100.0f, "允许新增高斯的截止步数。");
      int_row("停止致密化步数", "--stop-refine", cfg.stop_refine, defaults.stop_refine, 0, 500000, 100.0f, "停止全部 MRNF 重建的截止步数。");
      int_row("Morton 重排周期", "--morton-reorder-interval", cfg.morton_reorder_interval, defaults.morton_reorder_interval, 0, 500000, 50.0f, "Z-order 空间重排周期。");
      bool_row("启用 ROI 裁切盒", "--crop-to-cropbox", cfg.crop_to_cropbox, defaults.crop_to_cropbox, "强制高斯与生长约束在定向裁切盒内。");
      float_row("盒外距离惩罚", "--cropbox-loss-weight", cfg.cropbox_loss_weight, defaults.cropbox_loss_weight, 0.0f, 50.0f, 0.005f, "%.4f", "盒外高斯距离正则权重。");
      float_row("盒外 LR 缩放", "--cropbox-lr-scale", cfg.cropbox_lr_scale, defaults.cropbox_lr_scale, 0.0f, 1.0f, 0.02f, "%.3f", "裁切盒外高斯更新步长缩放比例。");
      float_row("盒内生长配额", "--cropbox-growth-inside", cfg.cropbox_growth_inside, defaults.cropbox_growth_inside, 0.0f, 1.0f, 0.01f, "%.2f", "MRNF 生长配额保留给盒内的比例。");
      ImGui::EndTable();
    }
  }

  // 4. 学习率与调度
  const int lr_mods =
      floatModified(cfg.means_lr, defaults.means_lr) + floatModified(cfg.sh0_lr, defaults.sh0_lr) +
      floatModified(cfg.opacity_lr, defaults.opacity_lr) + floatModified(cfg.scale_lr, defaults.scale_lr) +
      floatModified(cfg.quat_lr, defaults.quat_lr) + floatModified(cfg.sb_params_lr, defaults.sb_params_lr);
  if (theme::collapsingSection("##SecLr", "学习率与调度", false, searching, lr_mods)) {
    if (beginPropertyTable("##TblLr")) {
      float_row("中心位置 LR", "--means-lr", cfg.means_lr, defaults.means_lr, 0.0f, 0.1f, 0.00001f, "%.6f", "高斯 3D 坐标基础学习率。");
      float_row("SH0 漫反射 LR", "--sh0-lr", cfg.sh0_lr, defaults.sh0_lr, 0.0f, 0.5f, 0.0002f, "%.5f", "漫反射反照率学习率。");
      float_row("不透明度 LR", "--opacity-lr", cfg.opacity_lr, defaults.opacity_lr, 0.0f, 1.0f, 0.002f, "%.4f", "Logit 不透明度学习率。");
      float_row("尺度 LR", "--scale-lr", cfg.scale_lr, defaults.scale_lr, 0.0f, 0.5f, 0.0005f, "%.5f", "对数尺度学习率。");
      float_row("旋转四元数 LR", "--quat-lr", cfg.quat_lr, defaults.quat_lr, 0.0f, 0.5f, 0.0002f, "%.5f", "高斯旋转四元数学习率。");
      float_row("SB 镜面 LR", "--sb-params-lr", cfg.sb_params_lr, defaults.sb_params_lr, 0.0f, 0.5f, 0.0002f, "%.5f", "Spherical Beta 镜面参数学习率。");
      ImGui::EndTable();
    }
  }

  // 5. 光度与几何监督
  const int loss_mods =
      floatModified(cfg.lambda_dssim, defaults.lambda_dssim) +
      floatModified(cfg.gradient_loss_weight, defaults.gradient_loss_weight) +
      floatModified(cfg.thin_structure_weight, defaults.thin_structure_weight) +
      floatModified(cfg.color_variance_weight, defaults.color_variance_weight) +
      (cfg.color_variance_warmup != defaults.color_variance_warmup) +
      (cfg.use_mask != defaults.use_mask) + (cfg.use_depth_loss != defaults.use_depth_loss) +
      floatModified(cfg.depth_loss_weight, defaults.depth_loss_weight) +
      (cfg.use_normal_loss != defaults.use_normal_loss) +
      floatModified(cfg.normal_loss_weight, defaults.normal_loss_weight) +
      floatModified(cfg.depth_distortion_weight, defaults.depth_distortion_weight) +
      (cfg.value_only_geometry_grad != defaults.value_only_geometry_grad);
  if (theme::collapsingSection("##SecLosses", "光度与几何监督", false, searching, loss_mods)) {
    if (beginPropertyTable("##TblLosses")) {
      float_row("D-SSIM 权重", "--lambda-dssim", cfg.lambda_dssim, defaults.lambda_dssim, 0.0f, 1.0f, 0.01f, "%.3f", "结构相似性损失混合比例。");
      float_row("Sobel 梯度权重", "--gradient-loss-weight", cfg.gradient_loss_weight, defaults.gradient_loss_weight, 0.0f, 50.0f, 0.05f, "%.3f", "边缘空间梯度残差损失权重。");
      float_row("细结构增强权重", "--thin-structure-weight", cfg.thin_structure_weight, defaults.thin_structure_weight, 0.0f, 50.0f, 0.05f, "%.3f", "线缆/细杆等脊线特征加强权重。");
      float_row("颜色方差权重", "--color-variance-weight", cfg.color_variance_weight, defaults.color_variance_weight, 0.0f, 10.0f, 0.005f, "%.4f", "局部色差方差抑制权重。");
      int_row("方差预热步数", "--color-variance-warmup", cfg.color_variance_warmup, defaults.color_variance_warmup, 0, 500000, 50.0f, "颜色方差正则生效前预热步数。");
      bool_row("4-Band 语义掩码", "--use-mask", cfg.use_mask, defaults.use_mask, "启用 Ignore/Sky/Transition/Solid 四段掩码。");
      bool_row("启用深度监督", "--use-depth-loss", cfg.use_depth_loss, defaults.use_depth_loss, "启用激光雷达度量深度 Huber 监督。");
      float_row("深度损失权重", "--depth-loss-weight", cfg.depth_loss_weight, defaults.depth_loss_weight, 0.0f, 100.0f, 0.05f, "%.3f", "度量深度 Huber 损失权重。");
      bool_row("启用法向监督", "--use-normal-loss", cfg.use_normal_loss, defaults.use_normal_loss, "启用 OpenCV 相机空间法向对齐损失。");
      float_row("法向损失权重", "--normal-loss-weight", cfg.normal_loss_weight, defaults.normal_loss_weight, 0.0f, 10.0f, 0.001f, "%.4f", "相机空间法向对齐权重。");
      float_row("深度畸变权重", "--depth-distortion-weight", cfg.depth_distortion_weight, defaults.depth_distortion_weight, 0.0f, 10.0f, 0.002f, "%.4f", "射线权重集中度正则权重。");
      bool_row("阻断几何->Alpha", "--value-only-geometry-grad", cfg.value_only_geometry_grad, defaults.value_only_geometry_grad, "阻止外部几何残差破坏不透明度。");
      ImGui::EndTable();
    }
  }

  // 6. 几何与外观正则
  const int reg_mods =
      floatModified(cfg.opacity_reg, defaults.opacity_reg) + floatModified(cfg.scale_reg, defaults.scale_reg) +
      floatModified(cfg.erank_reg, defaults.erank_reg) + floatModified(cfg.dc_reg, defaults.dc_reg) +
      floatModified(cfg.max_screen_share, defaults.max_screen_share) + (cfg.sb_start_iter != defaults.sb_start_iter) +
      floatModified(cfg.sb_min_beta, defaults.sb_min_beta) + floatModified(cfg.sb_color_reg, defaults.sb_color_reg) +
      floatModified(cfg.sb_chroma_reg, defaults.sb_chroma_reg);
  if (theme::collapsingSection("##SecReg", "几何与外观正则", false, searching, reg_mods)) {
    if (beginPropertyTable("##TblReg")) {
      float_row("不透明度正则", "--opacity-reg", cfg.opacity_reg, defaults.opacity_reg, 0.0f, 5.0f, 0.0005f, "%.5f", "推动低贡献浮漂透明化回收。");
      float_row("尺度正则", "--scale-reg", cfg.scale_reg, defaults.scale_reg, 0.0f, 5.0f, 0.0005f, "%.5f", "抑制过大背景飞片高斯。");
      float_row("有效秩细针惩罚", "--erank-reg", cfg.erank_reg, defaults.erank_reg, 0.0f, 5.0f, 0.0002f, "%.5f", "抑制退化细针状高斯椭圆。");
      float_row("DC 颜色正则", "--dc-reg", cfg.dc_reg, defaults.dc_reg, 0.0f, 5.0f, 0.0002f, "%.5f", "SH0 直流颜色正则。");
      float_row("最大屏幕占比", "--max-screen-share", cfg.max_screen_share, defaults.max_screen_share, 0.001f, 1.0f, 0.005f, "%.3f", "单个高斯覆盖屏幕比例上限阈值。");
      int_row("SB 解锁步数", "--sb-start-iter", cfg.sb_start_iter, defaults.sb_start_iter, 0, 500000, 25.0f, "开启 Spherical Beta 镜面建模的步数。");
      float_row("SB 最小锐度", "--sb-min-beta", cfg.sb_min_beta, defaults.sb_min_beta, 0.01f, 50.0f, 0.05f, "%.3f", "镜面瓣锐度下界，防止拟合宽漫反射。");
      float_row("SB 振幅正则", "--sb-color-reg", cfg.sb_color_reg, defaults.sb_color_reg, 0.0f, 10.0f, 0.01f, "%.3f", "抑制非高光区的 SB 能量。");
      float_row("SB 色度正则", "--sb-chroma-reg", cfg.sb_chroma_reg, defaults.sb_chroma_reg, 0.0f, 10.0f, 0.01f, "%.3f", "约束 SB 高光趋向中性色。");
      ImGui::EndTable();
    }
  }

  ImGui::EndDisabled();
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
    bool has_appearance,
    bool has_cropbox,
    bool& show_gizmo,
    bool& show_hud,
    float dpi_scale,
    bool& nav_dirty_out) {
  bool reset_viewport = false;
  bool changed = false;
  const RenderSettings vp_defaults{};
  const ImGuiStyle& st = ImGui::GetStyle();
  const float avail_w = ImGui::GetContentRegionAvail().x;

  // 1. 相机与漫游控制
  if (theme::collapsingSection("##VpCam", "相机与漫游控制", true, false, 0, false)) {
    const float half_w = std::max(60.0f * dpi_scale, (avail_w - st.ItemSpacing.x) * 0.5f);
    if (theme::iconTextButton("回到全景 (H)", theme::IconType::Home, ImVec2(half_w, 0.0f))) {
      nav.resetHome();
      nav_dirty_out = true;
    }
    ImGui::SameLine();
    if (theme::iconTextButton("重新框选", theme::IconType::Locate, ImVec2(half_w, 0.0f))) {
      viewport_bridge.reframeContent(session, nav);
      nav_dirty_out = true;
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
        drawPropertyLabel("朝上方向", "独立模型坐标系重力朝上轴向。", up_idx != 0, dpi_scale);
        drawPropertyControl(
            "world_up", up_idx != 0, false, true,
            [&]() {
              if (theme::combo("##ctrl", &up_idx, kUpLabels, 6)) {
                viewport_bridge.setStandaloneWorldUp(kUpDirs[up_idx], nav);
                nav_dirty_out = true;
              }
            },
            [&]() {
              viewport_bridge.setStandaloneWorldUp(kUpDirs[0], nav);
              nav_dirty_out = true;
            });
      }

      float spd = nav.speed();
      drawPropertyLabel("漫游速度", "WASD/QE 键盘漫游移动速度 (m/s)。", false, dpi_scale);
      drawPropertyControl(
          "move_speed", false, false, true,
          [&]() {
            if (ImGui::SliderFloat("##ctrl", &spd, 0.1f, 80.0f, "%.2f m/s", ImGuiSliderFlags_Logarithmic)) {
              nav.setMoveSpeed(spd);
            }
          },
          []() {});
      ImGui::EndTable();
    }

    const glm::vec3 pos = nav.position();
    const float dist = nav.orbitDistance();
    ImGui::TextColored(theme::colors::kTextMuted,
                       "位置 (%.2f, %.2f, %.2f) · 视距 %.2f m", pos.x, pos.y, pos.z, dist);
    ImGui::TextWrapped("左键环绕 · 右键环视(+滚轮调速) · 中键平移 · 滚轮缩放 · WASD/QE");
  }

  // 2. 显示与镜头投影
  const int disp_mods =
      (render_settings.display_mode != vp_defaults.display_mode) +
      (render_settings.lens_mode != vp_defaults.lens_mode) +
      floatModified(render_settings.vfov_deg, vp_defaults.vfov_deg);
  if (theme::collapsingSection("##VpDisp", "显示与镜头投影", true, false, disp_mods)) {
    if (beginPropertyTable("##TblVpDisp")) {
      constexpr const char* kModes[] = {"RGB 渲染", "深度伪彩", "表面法线", "Alpha 透明度", "3D 点云"};
      int mode_idx = static_cast<int>(render_settings.display_mode);
      drawPropertyLabel("显示模式", nullptr, mode_idx != 0, dpi_scale);
      drawPropertyControl(
          "disp_mode", mode_idx != 0, false, true,
          [&]() {
            if (theme::combo("##ctrl", &mode_idx, kModes, 5)) {
              render_settings.display_mode = static_cast<DisplayMode>(mode_idx);
              changed = true;
            }
          },
          [&]() {
            render_settings.display_mode = vp_defaults.display_mode;
            changed = true;
          });

      constexpr const char* kLenses[] = {"透视 (Pinhole)", "匹配原相机", "鱼眼 (Fisheye)"};
      int lens_idx = static_cast<int>(render_settings.lens_mode);
      drawPropertyLabel("视口镜头", nullptr, lens_idx != 0, dpi_scale);
      drawPropertyControl(
          "lens_mode", lens_idx != 0, false, true,
          [&]() {
            if (theme::combo("##ctrl", &lens_idx, kLenses, 3)) {
              render_settings.lens_mode = static_cast<ViewportLensMode>(lens_idx);
              changed = true;
            }
          },
          [&]() {
            render_settings.lens_mode = vp_defaults.lens_mode;
            changed = true;
          });

      if (render_settings.lens_mode == ViewportLensMode::Fisheye) {
        const bool ff_mod = floatModified(render_settings.fisheye_fov_deg, vp_defaults.fisheye_fov_deg);
        drawPropertyLabel("鱼眼视场角", nullptr, ff_mod, dpi_scale);
        drawPropertyControl(
            "fisheye_fov", ff_mod, false, true,
            [&]() {
              if (ImGui::SliderFloat("##ctrl", &render_settings.fisheye_fov_deg, 60.0f, 210.0f, "%.0f°")) {
                changed = true;
              }
            },
            [&]() {
              render_settings.fisheye_fov_deg = vp_defaults.fisheye_fov_deg;
              changed = true;
            });
      } else {
        const bool vf_mod = floatModified(render_settings.vfov_deg, vp_defaults.vfov_deg);
        drawPropertyLabel("垂直视场角", nullptr, vf_mod, dpi_scale);
        drawPropertyControl(
            "vfov", vf_mod, false, true,
            [&]() {
              if (ImGui::SliderFloat("##ctrl", &render_settings.vfov_deg, 25.0f, 120.0f, "%.0f°")) {
                changed = true;
              }
            },
            [&]() {
              render_settings.vfov_deg = vp_defaults.vfov_deg;
              changed = true;
            });
      }

      if (render_settings.display_mode == DisplayMode::Depth) {
        const bool dn_mod = floatModified(render_settings.depth_near, vp_defaults.depth_near);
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

        const bool df_mod = floatModified(render_settings.depth_far, vp_defaults.depth_far);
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
      }

      if (render_settings.display_mode == DisplayMode::PointCloud) {
        if (has_splats && has_initial_point_cloud) {
          constexpr const char* kSrcs[] = {"高斯中心", "初始点云 (SfM/LAS)"};
          int src_idx = static_cast<int>(render_settings.point_cloud_source);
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
              if (ImGui::SliderInt("##ctrl", &render_settings.point_radius, 0, 3)) changed = true;
            },
            [&]() {
              render_settings.point_radius = vp_defaults.point_radius;
              changed = true;
            });
      }

      if (!has_skybox || !render_settings.show_skybox) {
        drawPropertyLabel("纯色背景", nullptr, false, dpi_scale);
        drawPropertyControl(
            "bg_rgb", false, false, true,
            [&]() {
              if (ImGui::ColorEdit3("##ctrl", render_settings.bg_rgb.data())) changed = true;
            },
            []() {});
      }
      ImGui::EndTable();
    }
  }

  // 3. 着色与辅助叠层
  if (theme::collapsingSection("##VpOverlay", "着色与辅助叠层", true, false, 0)) {
    if (beginPropertyTable("##TblVpOverlay")) {
      auto toggle_row = [&](const char* lbl, const char* tid, bool& val, bool mark_change) {
        drawPropertyLabel(lbl, nullptr, false, dpi_scale);
        drawPropertyControl(tid, false, false, false, [&]() {
          if (theme::toggleSwitch("##ctrl", &val) && mark_change) changed = true;
        }, []() {});
      };
      if (has_skybox) toggle_row("天空盒背景", "vp_sky", render_settings.show_skybox, true);
      if (has_splats) {
        toggle_row("SB 镜面高光", "vp_sb", render_settings.enable_sb, true);
        toggle_row("3DGUT Mip 抗锯齿", "vp_mip", render_settings.mip_filter, true);
      }
      if (has_appearance) toggle_row("对比外观校正", "vp_app", render_settings.apply_appearance, true);
      if (!cams.empty()) toggle_row("相机视锥线框", "vp_frust", render_settings.show_frustums, true);
      if (has_cropbox) toggle_row("ROI 裁切盒线框", "vp_cb", render_settings.show_cropbox, true);
      toggle_row("3D 坐标轴导航球", "vp_gizmo", show_gizmo, false);
      toggle_row("视口性能 HUD", "vp_hud", show_hud, false);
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
  }

  // 4. 场景相机跳转
  if (!cams.empty() && theme::collapsingSection("##VpCamJump", "场景相机跳转", false, false, 0)) {
    theme::searchInput(
        "##CamSearch", "按文件名 / ID 筛选相机...",
        cam_search_buf_, sizeof(cam_search_buf_), avail_w, dpi_scale);
    ImGui::Spacing();

    std::vector<int> filtered;
    filtered.reserve(cams.size());
    const std::string_view cam_q(cam_search_buf_);
    for (int i = 0; i < static_cast<int>(cams.size()); ++i) {
      const auto& c = cams[i];
      if (cam_q.empty() || icontains(c.name, cam_q) || icontains(std::to_string(i), cam_q)) {
        filtered.push_back(i);
      }
    }

    const int locked_idx = nav.lockedCameraIndex();
    const bool match_fov = (render_settings.lens_mode == ViewportLensMode::MatchCamera);
    ImGui::BeginChild("##CamJumpList", ImVec2(-1.0f, 180.0f * dpi_scale), ImGuiChildFlags_Borders);
    {
      ImGuiListClipper clipper;
      clipper.Begin(static_cast<int>(filtered.size()));
      while (clipper.Step()) {
        for (int row = clipper.DisplayStart; row < clipper.DisplayEnd; ++row) {
          const int idx = filtered[row];
          const auto& cam = cams[idx];
          const auto fname = theme::cameraBasename(cam.name);
          const std::string label = std::format("#{} {}{}", idx, cam.is_val ? "[Val] " : "", fname);
          if (ImGui::Selectable(label.c_str(), locked_idx == idx)) {
            nav.jumpToCamera(cam, idx, match_fov);
            nav_dirty_out = true;
          }
        }
      }
    }
    ImGui::EndChild();
  }

  if (changed) {
    nav_dirty_out = true;
  }
  return reset_viewport;
}

}  // namespace geosun::splat::gui
