/* Copyright (c) 2026 Geosun. All rights reserved. */

#include "gui/params_panel.hpp"

#include "app/run_artifacts.hpp"
#include "app/runtime_context.hpp"
#include "app/training_session.hpp"
#include "base/platform.hpp"
#include "gui/gui_helpers.hpp"
#include "gui/nav_camera.hpp"
#include "gui/telemetry_math.hpp"
#include "gui/theme.hpp"
#include "gui/viewport_bridge.hpp"

#include <imgui.h>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <format>
#include <string>
#include <string_view>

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
  return std::fabs(a - b) > std::max(1e-7f, 1e-4f * std::fabs(b));
}

bool beginPropertyTable(const char* table_id) {
  if (!ImGui::BeginTable(table_id, 2, ImGuiTableFlags_SizingStretchProp)) {
    return false;
  }
  ImGui::TableSetupColumn("Label", ImGuiTableColumnFlags_WidthStretch, 0.48f);
  ImGui::TableSetupColumn("Control", ImGuiTableColumnFlags_WidthStretch, 0.52f);
  return true;
}

void drawSubHeader(const char* title, float dpi_scale, bool add_top_spacing = true) {
  if (add_top_spacing) {
    ImGui::Spacing();
    ImGui::Separator();
    ImGui::Spacing();
  }
  ImGui::PushFont(nullptr, theme::kFontSizeSmall);
  ImGui::TextColored(theme::colors::kTextMuted, "%s", title);
  ImGui::PopFont();
  (void)dpi_scale;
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
  if (stretch_item) {
    ImGui::SetNextItemWidth(std::max(44.0f, ImGui::GetContentRegionAvail().x - reset_slot));
  }
  draw_fn();
  if (modified && !locked) {
    ImGui::SameLine();
    if (theme::ghostIconButton("##rst", theme::IconType::Reset, "恢复 Policy 默认值")) {
      reset_fn();
    }
  }
  ImGui::PopID();
}

}  // namespace

void ParamsPanel::rescaleSchedule(TrainConfig& cfg, int old_iters, int new_iters) {
  if (old_iters <= 0 || new_iters <= 0 || old_iters == new_iters) return;
  app::apply_iteration_schedule_scale(cfg, old_iters, new_iters);
}

void ParamsPanel::rescaleScheduleFrom(TrainConfig& cfg, const TrainConfig& base, int new_iters) {
  if (base.iterations <= 0 || new_iters <= 0) return;
  TrainConfig tmp = base;
  app::apply_iteration_schedule_scale(tmp, base.iterations, new_iters);
  cfg.iterations = tmp.iterations;
  cfg.stop_refine = tmp.stop_refine;
  cfg.grow_until_iter = tmp.grow_until_iter;
  cfg.morton_reorder_interval = tmp.morton_reorder_interval;
  cfg.sb_start_iter = tmp.sb_start_iter;
  cfg.exposure_grid_start_iter = tmp.exposure_grid_start_iter;
}

void ParamsPanel::restoreLinkedSchedule(TrainConfig& cfg, const TrainConfig& defaults) {
  cfg.iterations = defaults.iterations;
  cfg.stop_refine = defaults.stop_refine;
  cfg.grow_until_iter = defaults.grow_until_iter;
  cfg.morton_reorder_interval = defaults.morton_reorder_interval;
  cfg.sb_start_iter = defaults.sb_start_iter;
  cfg.exposure_grid_start_iter = defaults.exposure_grid_start_iter;
}

int ParamsPanel::countModifiedOnPage(
    LabParamPage page,
    const TrainConfig& cfg,
    const TrainConfig& defaults,
    const app::RunPersistenceOptions* run_persistence) const {
  switch (page) {
    case LabParamPage::RunData: {
      const bool eval_mode_mod = run_persistence
                                     ? (telemetry::deriveEvalUiMode(run_persistence->enable_eval, cfg.eval_all) !=
                                            telemetry::deriveEvalUiMode(true, defaults.eval_all) ||
                                        cfg.eval_all != defaults.eval_all)
                                     : (cfg.eval_all != defaults.eval_all);
      const bool eval_int_mod = run_persistence && (run_persistence->eval_interval != 5000);
      return (cfg.iterations != defaults.iterations) +
             (cfg.max_cap != defaults.max_cap) +
             (cfg.resize_factor != defaults.resize_factor) +
             (cfg.max_width != defaults.max_width) +
             eval_mode_mod +
             (cfg.test_every != defaults.test_every) +
             eval_int_mod +
             (cfg.seed != defaults.seed);
    }
    case LabParamPage::Supervision:
      return (cfg.use_mask != defaults.use_mask) +
             (cfg.use_depth_loss != defaults.use_depth_loss) +
             floatModified(cfg.depth_loss_weight, defaults.depth_loss_weight) +
             (cfg.use_normal_loss != defaults.use_normal_loss) +
             floatModified(cfg.normal_loss_weight, defaults.normal_loss_weight) +
             floatModified(cfg.depth_normal_weight, defaults.depth_normal_weight) +
             floatModified(cfg.normal_consistency_weight, defaults.normal_consistency_weight) +
             floatModified(cfg.depth_distortion_weight, defaults.depth_distortion_weight) +
             floatModified(cfg.solid_opacity_entropy_weight, defaults.solid_opacity_entropy_weight) +
             floatModified(cfg.solid_flat_weight, defaults.solid_flat_weight) +
             (cfg.value_only_geometry_grad != defaults.value_only_geometry_grad);
    case LabParamPage::Appearance:
      return (cfg.use_exposure_correction != defaults.use_exposure_correction) +
             (cfg.exposure_grid_start_iter != defaults.exposure_grid_start_iter) +
             floatModified(cfg.exposure_lr, defaults.exposure_lr) +
             (cfg.use_skybox != defaults.use_skybox) +
             floatModified(cfg.skybox_lr, defaults.skybox_lr) +
             (cfg.sb_lobes != defaults.sb_lobes) +
             (cfg.sb_start_iter != defaults.sb_start_iter) +
             floatModified(cfg.sb_params_lr, defaults.sb_params_lr) +
             floatModified(cfg.sb_min_beta, defaults.sb_min_beta) +
             floatModified(cfg.sb_color_reg, defaults.sb_color_reg) +
             floatModified(cfg.sb_chroma_reg, defaults.sb_chroma_reg) +
             (cfg.sb_strip_on_export != defaults.sb_strip_on_export);
    case LabParamPage::DensityRoi:
      return (cfg.refine_every != defaults.refine_every) +
             (cfg.grow_until_iter != defaults.grow_until_iter) +
             (cfg.stop_refine != defaults.stop_refine) +
             (cfg.morton_reorder_interval != defaults.morton_reorder_interval) +
             (cfg.crop_to_cropbox != defaults.crop_to_cropbox) +
             floatModified(cfg.cropbox_loss_weight, defaults.cropbox_loss_weight) +
             floatModified(cfg.cropbox_lr_scale, defaults.cropbox_lr_scale) +
             floatModified(cfg.cropbox_growth_inside, defaults.cropbox_growth_inside);
    case LabParamPage::LossOptim:
      return floatModified(cfg.lambda_dssim, defaults.lambda_dssim) +
             floatModified(cfg.gradient_loss_weight, defaults.gradient_loss_weight) +
             floatModified(cfg.thin_structure_weight, defaults.thin_structure_weight) +
             floatModified(cfg.opacity_reg, defaults.opacity_reg) +
             floatModified(cfg.scale_reg, defaults.scale_reg) +
             floatModified(cfg.erank_reg, defaults.erank_reg) +
             floatModified(cfg.dc_reg, defaults.dc_reg) +
             floatModified(cfg.max_screen_share, defaults.max_screen_share) +
             (cfg.use_mip_filter != defaults.use_mip_filter) +
             (cfg.raster_tile_ray_sort != defaults.raster_tile_ray_sort) +
             (cfg.raster_conservative_bounds != defaults.raster_conservative_bounds) +
             floatModified(cfg.means_lr, defaults.means_lr) +
             floatModified(cfg.sh0_lr, defaults.sh0_lr) +
             floatModified(cfg.opacity_lr, defaults.opacity_lr) +
             floatModified(cfg.scale_lr, defaults.scale_lr) +
             floatModified(cfg.quat_lr, defaults.quat_lr);
    default:
      return 0;
  }
}

int ParamsPanel::countTotalModified(
    const TrainConfig& cfg,
    const TrainConfig& defaults,
    const app::RunPersistenceOptions* run_persistence) const {
  return countModifiedOnPage(LabParamPage::RunData, cfg, defaults, run_persistence) +
         countModifiedOnPage(LabParamPage::Supervision, cfg, defaults, run_persistence) +
         countModifiedOnPage(LabParamPage::Appearance, cfg, defaults, run_persistence) +
         countModifiedOnPage(LabParamPage::DensityRoi, cfg, defaults, run_persistence) +
         countModifiedOnPage(LabParamPage::LossOptim, cfg, defaults, run_persistence);
}

bool ParamsPanel::drawLabInspectorPage(
    LabParamPage page,
    TrainConfig& cfg,
    const TrainConfig& defaults,
    const app::ScenePolicySummary& policy_summary,
    app::RunPersistenceOptions& run_persistence,
    bool has_holdout_resume_ckpt,
    RenderSettings& render_settings,
    NavCamera& nav,
    ViewportBridge& viewport_bridge,
    app::TrainingSession& session,
    const std::vector<CameraEntry>& cams,
    bool lock_training_params,
    bool needs_dataset_reload,
    bool locked_closed_black,
    bool has_splats,
    bool has_initial_point_cloud,
    bool has_skybox,
    bool has_appearance,
    bool has_cropbox,
    bool& show_gizmo,
    bool& show_hud,
    bool& pause_viewport_during_training,
    float dpi_scale,
    const ParamsPanelCallbacks& callbacks,
    bool& nav_dirty_out) {
  const ImGuiStyle& st = ImGui::GetStyle();
  const float avail_w = ImGui::GetContentRegionAvail().x;
  const int total_mods = countTotalModified(cfg, defaults, &run_persistence);
  const std::string diff_lbl = total_mods > 0 ? std::format("仅改 ({})", total_mods) : "仅改";
  const float only_mod_w = std::max(52.0f * dpi_scale, ImGui::CalcTextSize(diff_lbl.c_str()).x + st.FramePadding.x * 1.8f);
  const float search_w = std::max(72.0f * dpi_scale, avail_w - only_mod_w - st.ItemSpacing.x);

  const bool focus_now = focus_search_requested_;
  focus_search_requested_ = false;
  theme::searchInput(
      "##LabParamSearch", "全局搜索参数 / --cli...",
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
  if (ImGui::Button((diff_lbl + "##LabOnlyMod").c_str(), ImVec2(only_mod_w, 0.0f))) {
    only_modified_ = !only_modified_;
  }
  if (ImGui::IsItemHovered()) ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
  if (was_only_mod) {
    ImGui::PopStyleVar();
    ImGui::PopStyleColor(4);
  }
  if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) {
    ImGui::SetTooltip("跨全部 5 个参数页仅显示偏离 ScenePolicy 默认值的参数");
  }

  const std::string_view query(search_buf_);
  const bool searching = !query.empty() || only_modified_;

  // Page Header Row: Page Name + Load / Save / Reset JSON
  ImGui::Spacing();
  const char* page_title = "运行与数据";
  if (searching) {
    page_title = only_modified_ && query.empty() ? "全部偏离 Policy 参数" : "全局搜索结果";
  } else {
    switch (page) {
      case LabParamPage::RunData: page_title = "运行与数据"; break;
      case LabParamPage::Supervision: page_title = "几何监督与掩码"; break;
      case LabParamPage::Appearance: page_title = "外观、天空盒与 SB"; break;
      case LabParamPage::DensityRoi: page_title = "密度生长与 ROI 裁切"; break;
      case LabParamPage::LossOptim: page_title = "光度损失与核心学习率"; break;
      case LabParamPage::Viewport: page_title = "视口与镜头设置"; break;
      default: break;
    }
  }

  const float act_btn_sz = ImGui::GetFrameHeight() * 0.85f;
  const float act_group_w = act_btn_sz * 3.0f + st.ItemSpacing.x * 1.0f;
  ImGui::AlignTextToFramePadding();
  ImGui::TextColored(theme::colors::kTextPrimary, "%s", page_title);

  if (searching || page != LabParamPage::Viewport) {
    ImGui::SameLine(std::max(ImGui::GetCursorPosX() + 8.0f, ImGui::GetWindowContentRegionMax().x - act_group_w));
    if (theme::ghostIconButton("##LabLoadJson", theme::IconType::Folder, "加载训练配置 JSON", false, act_btn_sz)) {
      if (callbacks.on_load_json) callbacks.on_load_json();
    }
    ImGui::SameLine(0.0f, st.ItemSpacing.x * 0.5f);
    if (theme::ghostIconButton("##LabSaveJson", theme::IconType::Save, "保存当前配置为 JSON", false, act_btn_sz)) {
      if (callbacks.on_save_json) callbacks.on_save_json();
    }
    ImGui::SameLine(0.0f, st.ItemSpacing.x * 0.5f);
    ImGui::BeginDisabled(lock_training_params);
    if (theme::ghostIconButton("##LabResetCfg", theme::IconType::Reset, "全部恢复为 ScenePolicy 默认值", false, act_btn_sz)) {
      cfg = defaults;
      run_persistence.enable_eval = true;
      run_persistence.eval_interval = 5000;
      render_settings.show_skybox = cfg.use_skybox && !locked_closed_black;
      render_settings.apply_appearance = cfg.use_exposure_correction;
      render_settings.enable_sb = (cfg.sb_lobes > 0);
      if (callbacks.on_camera_split_changed) callbacks.on_camera_split_changed();
      if (callbacks.on_reset_defaults) callbacks.on_reset_defaults();
      nav_dirty_out = true;
    }
    ImGui::EndDisabled();
  }

  ImGui::Separator();

  if (!searching && page == LabParamPage::Viewport) {
    ImGui::Spacing();
    return drawViewportParams(
        render_settings, nav, viewport_bridge, session, cams,
        has_splats, has_initial_point_cloud, has_skybox, has_appearance, has_cropbox,
        show_gizmo, show_hud, pause_viewport_during_training, dpi_scale, nav_dirty_out,
        /*hide_outliner_overlays=*/true);
  }

  if (lock_training_params) {
    ImGui::Spacing();
    ImGui::PushFont(nullptr, theme::kFontSizeSmall);
    ImGui::TextColored(theme::colors::kWarning, "训练中参数已锁定，停止或重置后可修改。");
    ImGui::PopFont();
  }
  if (needs_dataset_reload) {
    ImGui::PushFont(nullptr, theme::kFontSizeSmall);
    ImGui::TextColored(theme::colors::kWarning, "分辨率或验证划分已改，下次开始训练生效。");
    ImGui::PopFont();
  }
  ImGui::Spacing();

  bool any_rendered = false;
  auto bool_row = [&](const char* label, const char* key, bool& val, bool def_v, const char* help,
                      bool indented = false, const std::function<void()>& on_change = {}) {
    const bool mod = (val != def_v);
    if (!matchFilter(label, key, query, only_modified_, mod)) return;
    any_rendered = true;
    drawPropertyLabel(label, help, mod, dpi_scale, indented);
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
                     int min_v, int max_v, float speed, const char* help,
                     bool indented = false, const std::function<void()>& on_change = {}) {
    const bool mod = (val != def_v);
    if (!matchFilter(label, key, query, only_modified_, mod)) return;
    any_rendered = true;
    drawPropertyLabel(label, help, mod, dpi_scale, indented);
    drawPropertyControl(
        key, mod, lock_training_params, true,
        [&]() {
          if (ImGui::DragInt("##ctrl", &val, speed, min_v, max_v)) {
            val = std::clamp(val, min_v, max_v);
            if (on_change) on_change();
          }
        },
        [&]() {
          val = def_v;
          if (on_change) on_change();
        });
  };

  auto float_row = [&](const char* label, const char* key, float& val, float def_v,
                       float min_v, float max_v, float speed, const char* fmt, const char* help,
                       bool indented = false) {
    const bool mod = floatModified(val, def_v);
    if (!matchFilter(label, key, query, only_modified_, mod)) return;
    any_rendered = true;
    drawPropertyLabel(label, help, mod, dpi_scale, indented);
    drawPropertyControl(
        key, mod, lock_training_params, true,
        [&]() {
          if (ImGui::DragFloat("##ctrl", &val, speed, min_v, max_v, fmt)) {
            val = std::clamp(val, min_v, max_v);
          }
        },
        [&]() { val = def_v; });
  };

  // Page 0: Run & Data
  if (searching || page == LabParamPage::RunData) {
    if (!searching) {
      // Output Directory control (Open Folder button stays enabled even while training)
      const auto& output_path = session.outputPath();
      std::string out_utf8 = path_to_utf8(output_path);
      std::string out_buf(std::max<size_t>(1024, out_utf8.size() + 64), '\0');
      std::memcpy(out_buf.data(), out_utf8.data(), out_utf8.size());
      const float open_sz = ImGui::GetFrameHeight();
      const float browse_w = std::max(46.0f * dpi_scale, ImGui::CalcTextSize("浏览").x + st.FramePadding.x * 1.6f);
      const double now_sec = ImGui::GetTime();
      if (output_path != cached_out_dir_path_ || (now_sec - cached_out_dir_check_sec_) >= 1.0) {
        cached_out_dir_path_ = output_path;
        cached_out_dir_check_sec_ = now_sec;
        std::error_code out_ec;
        cached_out_dir_exists_ = !output_path.empty() && std::filesystem::exists(output_path, out_ec);
      }
      const bool has_out = cached_out_dir_exists_;
      const float reserve = browse_w + st.ItemSpacing.x + (has_out ? (open_sz + st.ItemSpacing.x) : 0.0f);

      ImGui::PushFont(nullptr, theme::kFontSizeSmall);
      ImGui::AlignTextToFramePadding();
      ImGui::TextColored(theme::colors::kTextMuted, "输出目录");
      ImGui::PopFont();
      if (callbacks.on_open_run_settings) {
        const char* set_lbl = "留存与续训...";
        ImGui::PushFont(nullptr, theme::kFontSizeSmall);
        const float sw = ImGui::CalcTextSize(set_lbl).x + st.FramePadding.x * 1.4f;
        const float sh = ImGui::GetTextLineHeight() + 4.0f * dpi_scale;
        ImGui::SameLine(std::max(ImGui::GetCursorPosX() + 6.0f, ImGui::GetWindowContentRegionMax().x - sw));
        ImGui::PushStyleVar(ImGuiStyleVar_FramePadding, ImVec2(st.FramePadding.x * 0.7f, 2.0f * dpi_scale));
        if (ImGui::Button((std::string(set_lbl) + "##LabRunSettings").c_str(), ImVec2(sw, sh))) {
          callbacks.on_open_run_settings();
        }
        if (ImGui::IsItemHovered()) ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
        ImGui::PopStyleVar();
        ImGui::PopFont();
      }
      ImGui::BeginDisabled(lock_training_params);
      ImGui::SetNextItemWidth(std::max(80.0f * dpi_scale, avail_w - reserve));
      if (ImGui::InputTextWithHint("##LabOutDir", "选择或输入输出路径", out_buf.data(), out_buf.size())) {
        const auto typed = utf8_to_path(out_buf.c_str());
        session.setOutputPath(typed, !typed.empty());
        if (callbacks.on_output_dir_edited) callbacks.on_output_dir_edited(typed);
        cached_out_dir_check_sec_ = -10.0;
      }
      ImGui::SameLine();
      if (ImGui::Button("浏览##LabPickOut", ImVec2(browse_w, 0.0f))) {
        if (callbacks.on_pick_output_dir) callbacks.on_pick_output_dir();
        cached_out_dir_check_sec_ = -10.0;
      }
      if (ImGui::IsItemHovered()) ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
      ImGui::EndDisabled();
      if (has_out) {
        ImGui::SameLine();
        if (theme::ghostIconButton("##LabOpenOut", theme::IconType::Folder, "在资源管理器打开输出目录")) {
          if (callbacks.on_open_output_dir) callbacks.on_open_output_dir();
        }
      }
      ImGui::Spacing();
    }
  }

  ImGui::BeginDisabled(lock_training_params);

  // Page 0: Run & Data (property table)
  if (searching || page == LabParamPage::RunData) {
    if (beginPropertyTable("##TblPageRun")) {
      const bool iter_mod = (cfg.iterations != defaults.iterations);
      if (matchFilter("总迭代步数 iterations", "--iterations", query, only_modified_, iter_mod)) {
        any_rendered = true;
        drawPropertyLabel("总迭代步数", "总训练迭代步数；联动开启时按比例同步缩放 MRNF/SB/外观节点。", iter_mod, dpi_scale);
        drawPropertyControl(
            "iterations", iter_mod, lock_training_params, true,
            [&]() {
              int iters = cfg.iterations;
              const bool changed = ImGui::DragInt("##ctrl", &iters, 100.0f, 100, 500000);
              if (ImGui::IsItemActivated()) {
                iter_drag_active_ = true;
                iter_drag_base_ = cfg;
              }
              if (changed) {
                iters = std::clamp(iters, 100, 500000);
                if (link_schedule_to_iterations_) {
                  if (iter_drag_active_) rescaleScheduleFrom(cfg, iter_drag_base_, iters);
                  else rescaleSchedule(cfg, cfg.iterations, iters);
                } else {
                  cfg.iterations = iters;
                }
              }
              if (ImGui::IsItemDeactivated()) {
                iter_drag_active_ = false;
              }
            },
            [&]() {
              if (link_schedule_to_iterations_) restoreLinkedSchedule(cfg, defaults);
              else cfg.iterations = defaults.iterations;
            });
      }
      if (!searching) {
        drawPropertyLabel("联动缩放日程", "调整总步数时同步缩放 MRNF/SB/外观日程节点。", false, dpi_scale, true);
        drawPropertyControl("link_sched", false, lock_training_params, false,
                            [&]() { theme::toggleSwitch("##ctrl", &link_schedule_to_iterations_); }, []() {});
      }
      int_row("高斯容量上限", "--max-cap", cfg.max_cap, defaults.max_cap, 10000, 20000000, 25000.0f, "MRNF 允许的活跃高斯点上限。");

      const bool rf_mod = (cfg.resize_factor != defaults.resize_factor);
      if (matchFilter("图像下采样 resize_factor", "--resize-factor", query, only_modified_, rf_mod)) {
        any_rendered = true;
        drawPropertyLabel("图像下采样", "训练图像下采样倍率（修改后下次开始训练生效）。", rf_mod, dpi_scale);
        drawPropertyControl(
            "resize_factor", rf_mod, lock_training_params, true,
            [&]() {
              constexpr const char* kResizeItems[] = {"1x 原图", "2x 半分辨率", "4x 四分之一", "8x 八分之一"};
              int idx = (cfg.resize_factor <= 1) ? 0 : (cfg.resize_factor <= 2 ? 1 : (cfg.resize_factor <= 4 ? 2 : 3));
              if (theme::combo("##ctrl", &idx, kResizeItems, 4)) {
                cfg.resize_factor = (idx == 0) ? 1 : (idx == 1 ? 2 : (idx == 2 ? 4 : 8));
              }
            },
            [&]() { cfg.resize_factor = defaults.resize_factor; });
      }
      int_row("最大图像边长", "--max-width", cfg.max_width, defaults.max_width, 256, 16384, 32.0f, "训练图像最大像素宽度。");
      ImGui::EndTable();
    }

    const telemetry::EvalUiMode eval_mode =
        telemetry::deriveEvalUiMode(run_persistence.enable_eval, cfg.eval_all);
    const telemetry::EvalUiMode def_eval_mode =
        telemetry::deriveEvalUiMode(true, defaults.eval_all);
    const bool eval_mode_mod = (eval_mode != def_eval_mode) || (cfg.eval_all != defaults.eval_all);
    if (matchFilter("验证评估模式 验证划分 全量训练评估 跳过评估 eval_all enable_eval",
                    "--eval-all --enable-eval eval", query, only_modified_, eval_mode_mod)) {
      any_rendered = true;
      ImGui::Spacing();
      ImGui::AlignTextToFramePadding();
      if (eval_mode_mod) {
        const ImVec2 pos = ImGui::GetCursorScreenPos();
        const float r = 2.4f * dpi_scale;
        const float cy = pos.y + ImGui::GetFrameHeight() * 0.5f;
        ImGui::GetWindowDrawList()->AddCircleFilled(
            ImVec2(pos.x + r, cy), r, theme::colors::u32(theme::colors::kAccent), 10);
        ImGui::SetCursorPosX(ImGui::GetCursorPosX() + 8.5f * dpi_scale);
      }
      ImGui::TextColored(theme::colors::kTextPrimary, "验证评估模式");
      if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort | ImGuiHoveredFlags_AllowWhenDisabled)) {
        ImGui::SetTooltip(
            "留出验证：按间隔留出验证帧并自动评估；\n"
            "全量评估：全部帧参与训练并对全量帧执行评估；\n"
            "跳过评估：关闭周期与最终自动 Eval（训练后仍可手动评估）。");
      }
      if (eval_mode_mod && !lock_training_params) {
        const float rst_sz = ImGui::GetFrameHeight();
        ImGui::SameLine(std::max(ImGui::GetCursorPosX() + 6.0f, ImGui::GetWindowContentRegionMax().x - rst_sz));
        if (theme::ghostIconButton("##LabRstEvalMode", theme::IconType::Reset, "恢复 Policy 默认评估模式", false, rst_sz)) {
          run_persistence.enable_eval = true;
          cfg.eval_all = defaults.eval_all;
          cfg.test_every = defaults.test_every;
          if (callbacks.on_camera_split_changed) callbacks.on_camera_split_changed();
        }
      }

      constexpr const char* kEvalLabels[3] = {"留出验证", "全量评估", "跳过评估"};
      int mode_idx = static_cast<int>(eval_mode);
      if (theme::segmentedToggle("##LabEvalMode", kEvalLabels, 3, &mode_idx, 0.0f,
                                 nullptr, nullptr, ImGui::GetContentRegionAvail().x)) {
        telemetry::applyEvalUiMode(
            static_cast<telemetry::EvalUiMode>(mode_idx),
            has_holdout_resume_ckpt,
            defaults.test_every,
            run_persistence.enable_eval,
            cfg.eval_all,
            cfg.test_every);
        if (callbacks.on_camera_split_changed) callbacks.on_camera_split_changed();
      }
      if (!run_persistence.enable_eval && !cfg.eval_all) {
        ImGui::PushFont(nullptr, theme::kFontSizeSmall);
        ImGui::TextColored(theme::colors::kTextMuted, "已保留检查点留出划分（仅跳过自动评估）");
        ImGui::PopFont();
      }
      ImGui::Spacing();
    }

    if (beginPropertyTable("##TblPageRunEval")) {
      const telemetry::EvalUiMode cur_eval_mode =
          telemetry::deriveEvalUiMode(run_persistence.enable_eval, cfg.eval_all);
      if (searching || cur_eval_mode == telemetry::EvalUiMode::Holdout) {
        const bool te_mod = (cfg.test_every != defaults.test_every);
        if (matchFilter("验证留出间隔 test_every", "--test-every eval", query, only_modified_, te_mod)) {
          any_rendered = true;
          drawPropertyLabel("验证留出间隔", "每 N 帧留出 1 帧作为验证集（范围 2..1000）。", te_mod, dpi_scale, !searching);
          drawPropertyControl(
              "test_every", te_mod, lock_training_params, true,
              [&]() {
                if (ImGui::DragInt("##ctrl", &cfg.test_every, 1.0f, 2, 1000, "每 %d 帧")) {
                  cfg.test_every = std::clamp(cfg.test_every, 2, 1000);
                  if (callbacks.on_camera_split_changed) callbacks.on_camera_split_changed();
                }
              },
              [&]() {
                cfg.test_every = defaults.test_every;
                if (callbacks.on_camera_split_changed) callbacks.on_camera_split_changed();
              });
        }
      }
      if (searching || run_persistence.enable_eval) {
        const bool ei_mod = (run_persistence.eval_interval != 5000);
        if (matchFilter("评估周期 评估频率 eval_interval", "--eval-interval eval", query, only_modified_, ei_mod)) {
          any_rendered = true;
          drawPropertyLabel("评估周期", "阶段自动 Eval 的步数间隔；设为 0 表示仅在训练结束时执行最终 Eval。", ei_mod, dpi_scale, !searching);
          drawPropertyControl(
              "eval_interval", ei_mod, lock_training_params, true,
              [&]() {
                if (ImGui::DragInt("##ctrl", &run_persistence.eval_interval, 250.0f, 0, 500000,
                                   run_persistence.eval_interval > 0 ? "每 %d 步" : "仅结束终评")) {
                  run_persistence.eval_interval = std::clamp(run_persistence.eval_interval, 0, 500000);
                }
              },
              [&]() { run_persistence.eval_interval = 5000; });
        }
      }
      int_row("随机种子", "--seed", cfg.seed, defaults.seed, 0, 2147483647, 1.0f, "固定训练随机种子。");
      ImGui::EndTable();
    }
  }

  // Page 1: Geometry Supervision & Mask
  if (searching || page == LabParamPage::Supervision) {
    if (beginPropertyTable("##TblPageSup")) {
      const bool can_mask = !policy_summary.has_bundle || policy_summary.has_masks;
      const bool can_depth = !policy_summary.has_bundle || policy_summary.has_depths;
      const bool can_normal = !policy_summary.has_bundle || policy_summary.has_normals;

      ImGui::BeginDisabled(!can_mask);
      bool_row("4-Band 语义掩码", "--use-mask", cfg.use_mask, defaults.use_mask,
               can_mask ? "启用 Ignore/Sky/Transition/Solid 四段语义掩码。" : "当前数据集无掩码数据。");
      ImGui::EndDisabled();

      ImGui::BeginDisabled(!can_depth);
      bool_row("稀疏观测度量深度监督", "--use-depth-loss", cfg.use_depth_loss, defaults.use_depth_loss,
               can_depth ? "启用稀疏验证 LAS/SfM 度量深度红降 Cauchy 监督。" : "当前数据集无深度监督数据。");
      ImGui::EndDisabled();
      if (searching || cfg.use_depth_loss) {
        float_row("稀疏深度 Cauchy 权重", "--depth-loss-weight", cfg.depth_loss_weight, defaults.depth_loss_weight,
                  0.0f, 100.0f, 0.05f, "%.3f", "稀疏观测度量深度红降 Cauchy 损失权重。", !searching);
      }

      ImGui::BeginDisabled(!can_normal);
      bool_row("表面法向对齐监督", "--use-normal-loss", cfg.use_normal_loss, defaults.use_normal_loss,
               can_normal ? "启用解耦 OpenCV 相机系法向与多尺度深度法向闭环监督。" : "当前数据集无法向监督数据。");
      ImGui::EndDisabled();
      if (searching || cfg.use_normal_loss) {
        float_row("面片法向对齐权重", "--normal-loss-weight", cfg.normal_loss_weight, defaults.normal_loss_weight,
                  0.0f, 10.0f, 0.001f, "%.4f", "相机空间渲染面片法向对齐损失权重。", !searching);
        float_row("多尺度深度法向权重", "--depth-normal-weight", cfg.depth_normal_weight, defaults.depth_normal_weight,
                  0.0f, 10.0f, 0.001f, "%.4f", "鱼眼/卷帘双尺度射线深度派生法向闭环权重。", !searching);
      }
      float_row("内生法向自洽权重", "--normal-consistency-weight", cfg.normal_consistency_weight,
                defaults.normal_consistency_weight, 0.0f, 10.0f, 0.001f, "%.4f",
                "零外部依赖的渲染面片法向与中位深度法向自洽权重。");
      float_row("射线深度畸变权重", "--depth-distortion-weight", cfg.depth_distortion_weight,
                defaults.depth_distortion_weight, 0.0f, 10.0f, 0.002f, "%.4f", "射线权重集中度与单层压实正则权重。");
      float_row("实心双极不透明度权重", "--solid-opacity-entropy-weight", cfg.solid_opacity_entropy_weight,
                defaults.solid_opacity_entropy_weight, 0.0f, 1.0f, 0.0005f, "%.4f",
                "实心前景双峰不透明度极化正则权重。");
      float_row("实心短轴扁平权重", "--solid-flat-weight", cfg.solid_flat_weight,
                defaults.solid_flat_weight, 0.0f, 10.0f, 0.05f, "%.3f",
                "实心不透明高斯最短轴扁平压实正则权重。");
      bool_row("阻断几何→Alpha", "--value-only-geometry-grad", cfg.value_only_geometry_grad,
               defaults.value_only_geometry_grad, "阻止外部深度/法向残差破坏不透明度。");
      ImGui::EndTable();
    }
  }

  // Page 2: Appearance, Skybox & SB Specular
  if (searching || page == LabParamPage::Appearance) {
    if (!searching) drawSubHeader("物理外观与曝光链", dpi_scale, false);
    if (beginPropertyTable("##TblPageAppExp")) {
      bool_row("物理外观与曝光链", "--use-exposure-correction", cfg.use_exposure_correction,
               defaults.use_exposure_correction, "联合求解每帧曝光/白平衡、双边网格与眩光。", false,
               [&]() {
                 render_settings.apply_appearance = cfg.use_exposure_correction;
                 nav_dirty_out = true;
               });
      if (searching || cfg.use_exposure_correction) {
        int_row("双边网格起始步", "--exposure-grid-start-iter", cfg.exposure_grid_start_iter,
                defaults.exposure_grid_start_iter, 0, 500000, 20.0f,
                "启用单帧双边外观网格的步数（眩光为 1/4 步）。", !searching);
        float_row("外观链学习率", "--exposure-lr", cfg.exposure_lr, defaults.exposure_lr,
                  0.0f, 0.5f, 0.001f, "%.4f", "曝光与光栅外观参数学习率。", !searching);
      }
      ImGui::EndTable();
    }

    if (!searching) drawSubHeader("天空盒背景", dpi_scale, true);
    if (beginPropertyTable("##TblPageAppSky")) {
      const bool sky_mod = (cfg.use_skybox != defaults.use_skybox);
      if (matchFilter("3 阶球谐天空盒 天空盒球谐 use_skybox", "--use-skybox", query, only_modified_, sky_mod)) {
        any_rendered = true;
        drawPropertyLabel("3 阶球谐天空盒",
                          locked_closed_black ? "闭黑场景已自动锁定禁用天空盒。" : "启用 3 阶球谐天空盒拟合无限远背景。",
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
      if (searching || (cfg.use_skybox && !locked_closed_black)) {
        float_row("天空盒学习率", "--skybox-lr", cfg.skybox_lr, defaults.skybox_lr,
                  0.0f, 0.5f, 0.0005f, "%.5f", "3 阶天空盒球谐学习率。", !searching);
      }
      ImGui::EndTable();
    }

    if (!searching) drawSubHeader("Spherical Beta 镜面高光", dpi_scale, true);
    if (beginPropertyTable("##TblPageAppSb")) {
      const bool sb_mod = (cfg.sb_lobes != defaults.sb_lobes);
      if (matchFilter("SB 镜面瓣数 SB 高光瓣数 sb_lobes", "--sb-lobes", query, only_modified_, sb_mod)) {
        any_rendered = true;
        drawPropertyLabel("SB 镜面瓣数", "Spherical Beta 镜面瓣数量（0 为纯漫反射）。", sb_mod, dpi_scale);
        drawPropertyControl(
            "sb_lobes", sb_mod, lock_training_params, true,
            [&]() {
              constexpr const char* kSbItems[] = {"0 (纯漫反射)", "2 瓣 (默认)", "3 瓣", "4 瓣"};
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
      if (searching || cfg.sb_lobes > 0) {
        int_row("SB 解锁步数", "--sb-start-iter", cfg.sb_start_iter, defaults.sb_start_iter,
                0, 500000, 25.0f, "开启 Spherical Beta 镜面建模的步数。", !searching);
        float_row("SB 镜面学习率", "--sb-params-lr", cfg.sb_params_lr, defaults.sb_params_lr,
                  0.0f, 0.5f, 0.0002f, "%.5f", "Spherical Beta 镜面参数学习率。", !searching);
        float_row("SB 最小锐度", "--sb-min-beta", cfg.sb_min_beta, defaults.sb_min_beta,
                  0.01f, 50.0f, 0.05f, "%.3f", "镜面瓣锐度下界，防止拟合宽漫反射。", !searching);
        float_row("SB 振幅正则", "--sb-color-reg", cfg.sb_color_reg, defaults.sb_color_reg,
                  0.0f, 10.0f, 0.01f, "%.3f", "抑制非高光区的 SB 能量。", !searching);
        float_row("SB 色度正则", "--sb-chroma-reg", cfg.sb_chroma_reg, defaults.sb_chroma_reg,
                  0.0f, 10.0f, 0.01f, "%.3f", "约束 SB 高光趋向中性色。", !searching);
        bool_row("导出剥离 SB", "--sb-strip-on-export", cfg.sb_strip_on_export, defaults.sb_strip_on_export,
                 "导出 PLY/SOG 时默认剥离镜面项以兼容通用查看器。", !searching);
      }
      ImGui::EndTable();
    }
  }

  // Page 3: MRNF Density & ROI CropBox
  if (searching || page == LabParamPage::DensityRoi) {
    if (!searching) drawSubHeader("MRNF 密度控制", dpi_scale, false);
    if (beginPropertyTable("##TblPageMrnf")) {
      int_row("致密化周期", "--refine-every", cfg.refine_every, defaults.refine_every, 1, 50000, 5.0f, "执行分裂/回收的步数间隔。");
      int_row("停止生长步数", "--grow-until-iter", cfg.grow_until_iter, defaults.grow_until_iter, 0, 500000, 100.0f, "允许新增高斯的截止步数。");
      int_row("停止致密化步数", "--stop-refine", cfg.stop_refine, defaults.stop_refine, 0, 500000, 100.0f, "停止全部 MRNF 重建的截止步数。");
      int_row("Morton 重排周期", "--morton-reorder-interval", cfg.morton_reorder_interval, defaults.morton_reorder_interval, 0, 500000, 50.0f, "Z-order 空间重排周期。");
      ImGui::EndTable();
    }

    if (!searching) drawSubHeader("定向 ROI 裁切盒", dpi_scale, true);
    if (beginPropertyTable("##TblPageRoi")) {
      ImGui::BeginDisabled(!has_cropbox && !cfg.crop_to_cropbox);
      bool_row("启用 ROI 裁切盒", "--crop-to-cropbox", cfg.crop_to_cropbox, defaults.crop_to_cropbox,
               has_cropbox ? "强制高斯与生长约束在定向裁切盒内。" : "当前数据集不含定向裁切盒。");
      ImGui::EndDisabled();
      if (searching || cfg.crop_to_cropbox) {
        float_row("盒外距离惩罚", "--cropbox-loss-weight", cfg.cropbox_loss_weight, defaults.cropbox_loss_weight,
                  0.0f, 50.0f, 0.005f, "%.4f", "盒外高斯距离正则权重。", !searching);
        float_row("盒外 LR 缩放", "--cropbox-lr-scale", cfg.cropbox_lr_scale, defaults.cropbox_lr_scale,
                  0.0f, 1.0f, 0.02f, "%.3f", "裁切盒外高斯更新步长缩放比例。", !searching);
        float_row("盒内生长配额", "--cropbox-growth-inside", cfg.cropbox_growth_inside, defaults.cropbox_growth_inside,
                  0.0f, 1.0f, 0.01f, "%.2f", "MRNF 生长配额保留给盒内的比例。", !searching);
      }
      ImGui::EndTable();
    }
  }

  // Page 4: Photometric Loss, Reg & Core Gaussian LRs
  if (searching || page == LabParamPage::LossOptim) {
    if (!searching) drawSubHeader("光度细节与正则", dpi_scale, false);
    if (beginPropertyTable("##TblPageLoss")) {
      float_row("D-SSIM 权重", "--lambda-dssim", cfg.lambda_dssim, defaults.lambda_dssim, 0.0f, 1.0f, 0.01f, "%.3f", "结构相似性损失混合比例。");
      float_row("Sobel 梯度权重", "--gradient-loss-weight", cfg.gradient_loss_weight, defaults.gradient_loss_weight, 0.0f, 50.0f, 0.05f, "%.3f", "边缘空间梯度残差损失权重。");
      float_row("细结构增强权重", "--thin-structure-weight", cfg.thin_structure_weight, defaults.thin_structure_weight, 0.0f, 50.0f, 0.05f, "%.3f", "线缆/细杆等脊线特征加强权重。");
      float_row("不透明度正则", "--opacity-reg", cfg.opacity_reg, defaults.opacity_reg, 0.0f, 5.0f, 0.0005f, "%.5f", "推动低贡献浮漂透明化回收。");
      float_row("尺度正则", "--scale-reg", cfg.scale_reg, defaults.scale_reg, 0.0f, 5.0f, 0.0005f, "%.5f", "抑制过大背景飞片高斯。");
      float_row("有效秩细针惩罚", "--erank-reg", cfg.erank_reg, defaults.erank_reg, 0.0f, 5.0f, 0.0002f, "%.5f", "抑制退化细针状高斯椭圆。");
      float_row("DC 颜色正则", "--dc-reg", cfg.dc_reg, defaults.dc_reg, 0.0f, 5.0f, 0.0002f, "%.5f", "SH0 直流颜色正则。");
      float_row("最大屏幕占比", "--max-screen-share", cfg.max_screen_share, defaults.max_screen_share, 0.001f, 1.0f, 0.005f, "%.3f", "单个高斯覆盖屏幕比例上限阈值。");
      bool_row("3DGUT 标定 Mip 滤波", "--use-mip-filter", cfg.use_mip_filter, defaults.use_mip_filter,
               "启用 GOFish 鱼眼/针孔雅可比标定 2D 横向抗锯齿滤波（零深度吹厚）。");
      bool_row("Per-Tile 射线深度排序", "--raster-tile-ray-sort", cfg.raster_tile_ray_sort, defaults.raster_tile_ray_sort,
               "按每个 Tile 中心精确射线交点 tau 排序，抑制斜视角扁平高斯排序倒挂。");
      bool_row("保守边缘与 3D 视锥剔除", "--raster-conservative-bounds", cfg.raster_conservative_bounds, defaults.raster_conservative_bounds,
               "恢复中心越界鱼眼边缘高斯，补充曲率余量并用 4 平面 3D 椭球视锥剔除空 Tile。");
      ImGui::EndTable();
    }

    if (!searching) drawSubHeader("核心高斯学习率", dpi_scale, true);
    if (beginPropertyTable("##TblPageLr")) {
      float_row("中心位置 LR", "--means-lr", cfg.means_lr, defaults.means_lr, 0.0f, 0.1f, 0.00001f, "%.6f", "高斯 3D 坐标基础学习率。");
      float_row("SH0 漫反射 LR", "--sh0-lr", cfg.sh0_lr, defaults.sh0_lr, 0.0f, 0.5f, 0.0002f, "%.5f", "漫反射反照率学习率。");
      float_row("不透明度 LR", "--opacity-lr", cfg.opacity_lr, defaults.opacity_lr, 0.0f, 1.0f, 0.002f, "%.4f", "Logit 不透明度学习率。");
      float_row("尺度 LR", "--scale-lr", cfg.scale_lr, defaults.scale_lr, 0.0f, 0.5f, 0.0005f, "%.5f", "对数尺度学习率。");
      float_row("旋转四元数 LR", "--quat-lr", cfg.quat_lr, defaults.quat_lr, 0.0f, 0.5f, 0.0002f, "%.5f", "高斯旋转四元数学习率。");
      ImGui::EndTable();
    }
  }

  ImGui::EndDisabled();

  if (searching && !any_rendered) {
    ImGui::Spacing();
    ImGui::TextColored(theme::colors::kTextMuted,
                       only_modified_ && query.empty() ? "当前所有参数均与 Policy 默认值一致" : "未找到匹配的参数");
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
    bool has_appearance,
    bool has_cropbox,
    bool& show_gizmo,
    bool& show_hud,
    bool& pause_viewport_during_training,
    float dpi_scale,
    bool& nav_dirty_out,
    bool hide_outliner_overlays) {
  bool reset_viewport = false;
  bool changed = false;
  const RenderSettings vp_defaults{};
  const ImGuiStyle& st = ImGui::GetStyle();
  const float avail_w = ImGui::GetContentRegionAvail().x;

  drawSubHeader("相机与漫游", dpi_scale, false);
  const float half_w = std::max(60.0f * dpi_scale, (avail_w - st.ItemSpacing.x) * 0.5f);
  if (theme::iconTextButton("回到全景 (H)", theme::IconType::Home, ImVec2(half_w, 0.0f))) {
    nav.resetHome(render_settings.vfov_deg);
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
        if (cur_up == kUpDirs[i]) { up_idx = i; break; }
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
  ImGui::PushFont(nullptr, theme::kFontSizeSmall);
  ImGui::TextColored(theme::colors::kTextMuted,
                     "位置 (%.2f, %.2f, %.2f) · 视距 %.2f m", pos.x, pos.y, pos.z, dist);
  ImGui::PopFont();

  drawSubHeader("显示与镜头投影", dpi_scale, true);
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
        [&]() { render_settings.display_mode = vp_defaults.display_mode; changed = true; });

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
        [&]() { render_settings.lens_mode = vp_defaults.lens_mode; changed = true; });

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
          [&]() { render_settings.fisheye_fov_deg = vp_defaults.fisheye_fov_deg; changed = true; });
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
          [&]() { render_settings.vfov_deg = vp_defaults.vfov_deg; changed = true; });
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
          [&]() { render_settings.depth_near = vp_defaults.depth_near; changed = true; });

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
          [&]() { render_settings.depth_far = vp_defaults.depth_far; changed = true; });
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
            [&]() { render_settings.point_cloud_source = vp_defaults.point_cloud_source; changed = true; });
      }
      const bool pr_mod = (render_settings.point_radius != vp_defaults.point_radius);
      drawPropertyLabel("点像素半径", nullptr, pr_mod, dpi_scale);
      drawPropertyControl(
          "pc_rad", pr_mod, false, true,
          [&]() {
            if (ImGui::SliderInt("##ctrl", &render_settings.point_radius, 0, 3)) changed = true;
          },
          [&]() { render_settings.point_radius = vp_defaults.point_radius; changed = true; });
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

  drawSubHeader(hide_outliner_overlays ? "着色与预览开关" : "着色与叠层开关", dpi_scale, true);
  if (beginPropertyTable("##TblVpOverlay")) {
    auto toggle_row = [&](const char* lbl, const char* tid, bool& val, bool mark_change, const char* help = nullptr) {
      drawPropertyLabel(lbl, help, false, dpi_scale);
      drawPropertyControl(tid, false, false, false, [&]() {
        if (theme::toggleSwitch("##ctrl", &val) && mark_change) changed = true;
      }, []() {});
    };
    if (!session.dataPath().empty() || session.hasTrainer()) {
      toggle_row("训练暂停自动预览", "vp_pause_prev", pause_viewport_during_training, false,
                 "暂停训练期间的自动视口刷新（仍可手动拖动），大场景下可避免拖慢训练。");
    }
    if (has_skybox) toggle_row("天空盒背景", "vp_sky", render_settings.show_skybox, true);
    if (has_splats) {
      toggle_row("SB 镜面高光", "vp_sb", render_settings.enable_sb, true);
      toggle_row("3DGUT 标定 Mip 抗锯齿", "vp_mip", render_settings.mip_filter, true);
      toggle_row("Per-Tile 射线排序", "vp_tile_ray_sort", render_settings.tile_ray_sort, true);
      toggle_row("保守边缘与 3D 视锥剔除", "vp_cons_bounds", render_settings.conservative_bounds, true);
    }
    if (has_appearance) toggle_row("对比外观校正", "vp_app", render_settings.apply_appearance, true);
    if (!hide_outliner_overlays) {
      if (!cams.empty()) toggle_row("相机视锥线框", "vp_frust", render_settings.show_frustums, true);
      if (has_cropbox) toggle_row("ROI 裁切盒线框", "vp_cb", render_settings.show_cropbox, true);
      toggle_row("3D 坐标轴导航球", "vp_gizmo", show_gizmo, false);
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

  if (changed) {
    nav_dirty_out = true;
  }
  return reset_viewport;
}

}  // namespace geosun::splat::gui
