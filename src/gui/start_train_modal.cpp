/* Copyright (c) 2026 Geosun. All rights reserved. */

#include "gui/start_train_modal.hpp"

#include "app/run_artifacts.hpp"
#include "base/platform.hpp"
#include "gui/app_context.hpp"
#include "gui/gui_helpers.hpp"
#include "gui/telemetry_math.hpp"
#include "gui/theme.hpp"
#include "io/checkpoint_io.hpp"

#include <imgui.h>

#include <algorithm>
#include <cstdio>
#include <format>
#include <string>
#include <vector>

namespace geosun::splat::gui {

namespace {

void write_path_buf(char (&buf)[1024], const std::filesystem::path& p) {
  const std::string utf8 = path_to_utf8(p);
  std::snprintf(buf, sizeof(buf), "%s", utf8.c_str());
}

void refresh_dir_inspection(GuiAppContext& ctx, bool user_changed_dir = false) {
  auto& st = ctx.start_train_modal;
  const std::filesystem::path dir = utf8_to_path(st.output_dir_buf);
  if (user_changed_dir && dir != st.inspected_dir) {
    if (st.conflict_attached_resume) {
      ctx.clearResumeCheckpoint(true);
      st.conflict_attached_resume = false;
    }
    st.conflict_action = 0;
  }
  st.inspected_dir = dir;
  st.inspection = app::inspect_output_dir(dir);
  st.preview_timestamp_dir = dir.empty() ? std::filesystem::path{} : app::make_timestamped_run_dir(dir);
  if (!st.inspection.has_any_artifacts) {
    st.conflict_action = 0;
  } else if (st.conflict_action == 1 && !st.inspection.checkpoint_info.has_value()) {
    st.conflict_action = 0;
  }
}

std::string summarize_existing_artifacts(const app::OutputDirInspection& insp) {
  std::vector<std::string> parts;
  if (insp.has_log) parts.emplace_back("train.log");
  if (insp.has_config) parts.emplace_back("train_config.json");
  if (insp.has_eval) parts.emplace_back("eval_summary.json");
  if (insp.has_checkpoint) {
    if (insp.checkpoint_info.has_value()) {
      parts.push_back(std::format(
          "checkpoint.gsckpt (Iter {}, {} 高斯)",
          insp.checkpoint_info->iteration,
          theme::formatCount(static_cast<int64_t>(insp.checkpoint_info->splat_count))));
    } else {
      parts.emplace_back("checkpoint.gsckpt (无法解析)");
    }
  }
  if (insp.has_models) parts.emplace_back("已有 PLY/SOG 模型");

  std::string out;
  for (size_t i = 0; i < parts.size(); ++i) {
    if (i > 0) out += " · ";
    out += parts[i];
  }
  return out;
}

void rollback_modal_state(GuiAppContext& ctx) {
  auto& st = ctx.start_train_modal;
  const bool training_locked = (ctx.stats.state == app::SessionState::Training ||
                                ctx.stats.state == app::SessionState::Paused ||
                                ctx.session.isEvaluating());
  ctx.run_persistence = st.persistence_backup;
  if (!training_locked) {
    ctx.resume_ckpt_path = st.resume_path_backup;
    ctx.resume_ckpt_info = st.resume_info_backup;
    ctx.pre_resume_config_backup = st.pre_resume_config_backup_snap;
    if (st.config_backup.has_value()) {
      ctx.session.config() = *st.config_backup;
      ctx.viewport_bridge.syncRenderSettingsFromConfig(
          ctx.session.config(), ctx.session.lockedClosedBlack(), ctx.render_settings);
      ctx.syncCameraSplitFromConfig();
      ctx.nav.markDirty();
    }
  }
  st.conflict_attached_resume = false;
  st.was_open = false;
}

}  // namespace

void open_start_train_modal(
    GuiAppContext& ctx,
    bool settings_only,
    const std::filesystem::path& prefill_resume_ckpt) {
  auto& st = ctx.start_train_modal;
  st.settings_only = settings_only;
  st.was_open = false;
  st.inline_error.clear();

  // Snapshot full editable state before opening so Cancel / Esc / X restores cleanly
  st.conflict_attached_resume = false;
  st.persistence_backup = ctx.run_persistence;
  st.resume_path_backup = ctx.resume_ckpt_path;
  st.resume_info_backup = ctx.resume_ckpt_info;
  st.pre_resume_config_backup_snap = ctx.pre_resume_config_backup;
  st.config_backup = ctx.session.config();

  std::filesystem::path initial_dir = ctx.session.outputPath();
  if (initial_dir.empty() && !ctx.session.dataPath().empty()) {
    initial_dir = ctx.session.dataPath() / "output";
  }
  if (!prefill_resume_ckpt.empty() && prefill_resume_ckpt.has_parent_path()) {
    initial_dir = prefill_resume_ckpt.parent_path();
  }
  write_path_buf(st.output_dir_buf, initial_dir);
  refresh_dir_inspection(ctx);

  if (!prefill_resume_ckpt.empty()) {
    std::string err;
    if (ctx.setResumeCheckpoint(prefill_resume_ckpt, err)) {
      if (st.inspection.has_any_artifacts && st.inspection.checkpoint_info.has_value()) {
        st.conflict_action = 1;
      }
    } else {
      st.inline_error = err;
    }
  } else if (st.inspection.has_any_artifacts) {
    // Default safely to creating a new timestamped sibling directory unless already resuming from that dir's ckpt
    st.conflict_action = 0;
    if (!ctx.resume_ckpt_path.empty() && st.inspection.checkpoint_info.has_value()) {
      std::error_code ec1, ec2;
      const auto c1 = std::filesystem::weakly_canonical(ctx.resume_ckpt_path, ec1);
      const auto c2 = std::filesystem::weakly_canonical(st.inspection.checkpoint_path, ec2);
      if ((ec1 ? ctx.resume_ckpt_path : c1) == (ec2 ? st.inspection.checkpoint_path : c2)) {
        st.conflict_action = 1;
      }
    }
  }

  st.open_requested = true;
}

void draw_start_train_modal(GuiAppContext& ctx) {
  auto& st = ctx.start_train_modal;
  constexpr const char* kPopupId = "开始训练与保存设置##StartTrainModal";
  if (st.open_requested) {
    ImGui::OpenPopup(kPopupId);
    st.open_requested = false;
  }

  const float dpi = ctx.dpi_scale;
  bool modal_open = true;
  theme::ModalScope modal(kPopupId, &modal_open, 620.0f, dpi);
  if (!modal) {
    if (st.was_open) {
      rollback_modal_state(ctx);
    }
    return;
  }
  st.was_open = true;
  if (!modal_open) {
    rollback_modal_state(ctx);
    ImGui::CloseCurrentPopup();
    return;
  }

  const ImGuiStyle& style = ImGui::GetStyle();
  const float avail_w = ImGui::GetContentRegionAvail().x;
  const bool training_locked = (ctx.stats.state == app::SessionState::Training ||
                                ctx.stats.state == app::SessionState::Paused ||
                                ctx.session.isEvaluating());
  auto& cfg = ctx.session.config();

  // 1. Output Directory Picker
  if (ctx.fonts.ui_semibold) ImGui::PushFont(ctx.fonts.ui_semibold, theme::kFontSizeBody);
  ImGui::TextUnformatted("训练输出目录");
  if (ctx.fonts.ui_semibold) ImGui::PopFont();

  const std::filesystem::path cur_dir = utf8_to_path(st.output_dir_buf);
  std::error_code dir_ec;
  const bool cur_dir_exists = !cur_dir.empty() && std::filesystem::exists(cur_dir, dir_ec);
  const float browse_w = std::max(78.0f * dpi, ImGui::CalcTextSize("浏览").x + style.FramePadding.x * 2.2f);
  const float open_btn_w = cur_dir_exists ? (ImGui::GetFrameHeight() + style.ItemSpacing.x) : 0.0f;
  const float input_w = std::max(180.0f * dpi, avail_w - browse_w - style.ItemSpacing.x - open_btn_w);

  ImGui::BeginDisabled(training_locked);
  ImGui::SetNextItemWidth(input_w);
  if (ImGui::InputTextWithHint("##StartOutDir", "选择或输入本次训练保存路径", st.output_dir_buf, sizeof(st.output_dir_buf))) {
    st.inline_error.clear();
    refresh_dir_inspection(ctx, true);
  }
  ImGui::SameLine();
  if (ImGui::Button("浏览##StartPickDir", ImVec2(browse_w, 0.0f))) {
    if (auto picked = D3D11Host::pickFolder(ctx.host.hwnd(), L"选择训练输出目录"); !picked.empty()) {
      write_path_buf(st.output_dir_buf, picked);
      st.inline_error.clear();
      refresh_dir_inspection(ctx, true);
    }
  }
  if (ImGui::IsItemHovered()) ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
  ImGui::EndDisabled();

  if (cur_dir_exists) {
    ImGui::SameLine();
    if (theme::ghostIconButton("##StartOpenDir", theme::IconType::Folder, "在资源管理器打开该目录")) {
      openDirectoryInExplorer(cur_dir);
    }
  }

  // 2. Existing Artifacts Conflict Card
  if (st.inspection.has_any_artifacts && !training_locked) {
    ImGui::Spacing();
    ImGui::PushStyleColor(ImGuiCol_ChildBg, ImVec4(0.145f, 0.125f, 0.075f, 0.55f));
    ImGui::PushStyleColor(ImGuiCol_Border, ImVec4(theme::colors::kWarning.x, theme::colors::kWarning.y, theme::colors::kWarning.z, 0.45f));
    ImGui::PushStyleVar(ImGuiStyleVar_ChildRounding, 7.0f * dpi);
    ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(14.0f * dpi, 12.0f * dpi));
    ImGui::BeginChild("##ConflictBox", ImVec2(-1.0f, 0.0f),
                      ImGuiChildFlags_AutoResizeY | ImGuiChildFlags_Borders | ImGuiChildFlags_AlwaysUseWindowPadding,
                      ImGuiWindowFlags_NoScrollbar);
    {
      if (ctx.fonts.ui_semibold) ImGui::PushFont(ctx.fonts.ui_semibold, theme::kFontSizeBody);
      ImGui::TextColored(theme::colors::kWarning, "目标目录已存在历史训练产物");
      if (ctx.fonts.ui_semibold) ImGui::PopFont();

      ImGui::PushFont(nullptr, theme::kFontSizeSmall);
      ImGui::PushStyleColor(ImGuiCol_Text, theme::colors::kTextSecondary);
      const std::string summary = summarize_existing_artifacts(st.inspection);
      ImGui::TextWrapped("检测到: %s", summary.c_str());
      ImGui::PopStyleColor();
      ImGui::PopFont();

      if (st.settings_only) {
        ImGui::Spacing();
        ImGui::PushFont(nullptr, theme::kFontSizeSmall);
        ImGui::PushStyleColor(ImGuiCol_Text, theme::colors::kTextMuted);
        ImGui::TextWrapped("开始训练时将提示选择新建时间戳子目录、从检查点续训或覆盖当前目录。");
        ImGui::PopStyleColor();
        ImGui::PopFont();
        if (st.inspection.checkpoint_info.has_value()) {
          ImGui::Spacing();
          const auto& ci = *st.inspection.checkpoint_info;
          const std::string load_lbl = std::format("载入该目录检查点续训 (Iter {})##SettingsLoadCkpt", ci.iteration);
          if (ImGui::Button(load_lbl.c_str())) {
            std::string err;
            if (!ctx.setResumeCheckpoint(st.inspection.checkpoint_path, err)) {
              st.inline_error = err;
            } else {
              st.conflict_attached_resume = false;
              st.inline_error.clear();
            }
          }
          if (ImGui::IsItemHovered()) ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
        }
      } else {
        ImGui::Spacing();
        if (ImGui::RadioButton("新建时间戳子目录（推荐，互不覆盖）", &st.conflict_action, 0)) {
          if (st.conflict_attached_resume) {
            ctx.clearResumeCheckpoint(true);
            st.conflict_attached_resume = false;
          }
          st.inline_error.clear();
        }
        if (st.conflict_action == 0 && !st.preview_timestamp_dir.empty()) {
          ImGui::Indent(24.0f * dpi);
          ImGui::PushFont(ctx.fonts.mono ? ctx.fonts.mono : nullptr, theme::kFontSizeSmall);
          ImGui::PushStyleColor(ImGuiCol_Text, theme::colors::kTextMuted);
          ImGui::TextWrapped("实际保存至: %s", path_to_utf8(st.preview_timestamp_dir).c_str());
          ImGui::PopStyleColor();
          ImGui::PopFont();
          ImGui::Unindent(24.0f * dpi);
        }

        if (st.inspection.checkpoint_info.has_value()) {
          const auto& ci = *st.inspection.checkpoint_info;
          const std::string res_lbl = std::format(
              "从该目录检查点续训 (Iter {} · {} 高斯)",
              ci.iteration, theme::formatCount(static_cast<int64_t>(ci.splat_count)));
          if (ImGui::RadioButton(res_lbl.c_str(), &st.conflict_action, 1)) {
            std::string err;
            if (!ctx.setResumeCheckpoint(st.inspection.checkpoint_path, err)) {
              st.inline_error = err;
            } else {
              st.conflict_attached_resume = true;
              st.inline_error.clear();
            }
          }
          if (st.conflict_action == 1) {
            ImGui::Indent(24.0f * dpi);
            ImGui::PushFont(nullptr, theme::kFontSizeSmall);
            ImGui::PushStyleColor(ImGuiCol_Text, theme::colors::kInfo);
            ImGui::TextWrapped("已自动还原检查点参数与验证划分，将在原目录追加日志并延续 Eval 历史。");
            ImGui::PopStyleColor();
            ImGui::PopFont();
            ImGui::Unindent(24.0f * dpi);
          }
        }

        if (ImGui::RadioButton("覆盖当前目录（清理该目录旧运行产物）", &st.conflict_action, 2)) {
          if (st.conflict_attached_resume) {
            ctx.clearResumeCheckpoint(true);
            st.conflict_attached_resume = false;
          }
          st.inline_error.clear();
        }
        if (st.conflict_action == 2) {
          ImGui::Indent(24.0f * dpi);
          ImGui::PushFont(nullptr, theme::kFontSizeSmall);
          ImGui::PushStyleColor(ImGuiCol_Text, theme::colors::kDangerHover);
          ImGui::TextWrapped("将清理旧的 train.log / train_config.json / eval_summary.json / checkpoint.gsckpt 与同名导出文件（保留其他无关文件）。");
          ImGui::PopStyleColor();
          ImGui::PopFont();
          ImGui::Unindent(24.0f * dpi);
        }
      }
    }
    ImGui::EndChild();
    ImGui::PopStyleVar(2);
    ImGui::PopStyleColor(2);
  }

  ImGui::Spacing();
  ImGui::Separator();
  ImGui::Spacing();

  // 3. Checkpoint Resume Row (always accessible for cross-directory resume too)
  ImGui::BeginDisabled(training_locked);
  {
    if (ctx.fonts.ui_semibold) ImGui::PushFont(ctx.fonts.ui_semibold, theme::kFontSizeBody);
    ImGui::TextUnformatted("断点续训（可选）");
    if (ctx.fonts.ui_semibold) ImGui::PopFont();

    const bool has_resume = !ctx.resume_ckpt_path.empty() && ctx.resume_ckpt_info.has_value();
    const float pick_w = std::max(106.0f * dpi, ImGui::CalcTextSize("选择检查点").x + style.FramePadding.x * 2.0f);
    const float clr_w = has_resume ? (std::max(64.0f * dpi, ImGui::CalcTextSize("清除").x + style.FramePadding.x * 1.8f) + style.ItemSpacing.x) : 0.0f;
    const float info_w = std::max(120.0f * dpi, avail_w - pick_w - style.ItemSpacing.x - clr_w);

    ImGui::AlignTextToFramePadding();
    if (has_resume) {
      const auto& ci = *ctx.resume_ckpt_info;
      const std::string summary = std::format(
          "{}  (Iter {} · {} 高斯)",
          path_to_utf8(ctx.resume_ckpt_path.filename()),
          ci.iteration, theme::formatCount(static_cast<int64_t>(ci.splat_count)));
      const std::string elided = theme::elideMiddleUtf8(summary, info_w, 0.55f);
      ImGui::TextColored(theme::colors::kAccentHover, "%s", elided.c_str());
      if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) {
        ImGui::SetTooltip("%s", path_to_utf8(ctx.resume_ckpt_path).c_str());
      }
    } else {
      ImGui::TextColored(theme::colors::kTextMuted, "未选择（从初始点云全新开始训练）");
    }

    ImGui::SameLine(std::max(ImGui::GetCursorPosX() + 6.0f, ImGui::GetWindowContentRegionMax().x - pick_w - clr_w));
    if (ImGui::Button("选择检查点##PickCkpt", ImVec2(pick_w, 0.0f))) {
      if (auto picked = D3D11Host::pickOpenFile(
              ctx.host.hwnd(), L"选择续训检查点 (.gsckpt)",
              L"Geosun Checkpoint (*.gsckpt)", L"*.gsckpt;*.resume");
          !picked.empty()) {
        std::string err;
        if (ctx.setResumeCheckpoint(picked, err)) {
          st.conflict_attached_resume = false;
          st.inline_error.clear();
        } else {
          st.inline_error = err;
        }
      }
    }
    if (ImGui::IsItemHovered()) ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);

    if (has_resume) {
      ImGui::SameLine();
      if (ImGui::Button("清除##ClearCkpt", ImVec2(clr_w - style.ItemSpacing.x, 0.0f))) {
        ctx.clearResumeCheckpoint(true);
        st.conflict_attached_resume = false;
        if (st.conflict_action == 1) st.conflict_action = 0;
        st.inline_error.clear();
      }
      if (ImGui::IsItemHovered()) ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);

      // Pure-refinement target iteration editor (never rescales MRNF densification schedule)
      const int ckpt_it = ctx.resume_ckpt_info->iteration;
      ImGui::Spacing();
      if (ImGui::BeginTable("##TblResumeIters", 2, ImGuiTableFlags_SizingStretchProp)) {
        ImGui::TableSetupColumn("L", ImGuiTableColumnFlags_WidthFixed, 132.0f * dpi);
        ImGui::TableSetupColumn("C", ImGuiTableColumnFlags_WidthStretch);
        ImGui::TableNextRow();
        ImGui::TableSetColumnIndex(0);
        ImGui::AlignTextToFramePadding();
        ImGui::TextColored(theme::colors::kTextSecondary, "续训目标总步数");
        ImGui::TableSetColumnIndex(1);
        const float bump_w = std::max(84.0f * dpi, ImGui::CalcTextSize("+10,000").x + style.FramePadding.x * 1.8f);
        ImGui::SetNextItemWidth(std::max(100.0f * dpi, ImGui::GetContentRegionAvail().x - bump_w - style.ItemSpacing.x));
        if (ImGui::DragInt("##ResumeTargetIter", &cfg.iterations, 500.0f, ckpt_it + 1, 500000)) {
          cfg.iterations = std::clamp(cfg.iterations, 100, 500000);
          st.inline_error.clear();
        }
        ImGui::SameLine();
        if (ImGui::Button("+10,000##BumpIter", ImVec2(bump_w, 0.0f))) {
          cfg.iterations = std::min(500000, std::max(cfg.iterations, ckpt_it) + 10000);
          st.inline_error.clear();
        }
        if (ImGui::IsItemHovered()) ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
        ImGui::EndTable();
      }
      ImGui::PushFont(nullptr, theme::kFontSizeSmall);
      if (cfg.iterations <= ckpt_it) {
        ImGui::PushStyleColor(ImGuiCol_Text, theme::colors::kWarning);
        ImGui::TextWrapped("当前目标总步数 (%d) 不大于检查点步数 (%d)，请调大总步数（例如点右侧 +10,000）。",
                           cfg.iterations, ckpt_it);
        ImGui::PopStyleColor();
      } else {
        ImGui::PushStyleColor(ImGuiCol_Text, theme::colors::kTextMuted);
        ImGui::TextWrapped("将从 Iter %d 继续精调至 Iter %d（保持原 MRNF 致密化日程不变，不重新生长）。",
                           ckpt_it, cfg.iterations);
        ImGui::PopStyleColor();
      }
      ImGui::PopFont();
    }
  }
  ImGui::EndDisabled();

  ImGui::Spacing();
  ImGui::Separator();
  ImGui::Spacing();

  // 4. Auto-Persistence Options
  if (ctx.fonts.ui_semibold) ImGui::PushFont(ctx.fonts.ui_semibold, theme::kFontSizeBody);
  ImGui::TextUnformatted("自动留存与导出策略");
  if (ctx.fonts.ui_semibold) ImGui::PopFont();

  auto& p = ctx.run_persistence;
  if (ImGui::BeginTable("##TblPersistOpts", 2, ImGuiTableFlags_SizingStretchProp)) {
    const float col0_w = std::max(
        64.0f * dpi,
        ImGui::CalcTextSize("评估策略").x + style.CellPadding.x * 2.0f + 6.0f * dpi);
    ImGui::TableSetupColumn("Toggle", ImGuiTableColumnFlags_WidthFixed, col0_w);
    ImGui::TableSetupColumn("Desc", ImGuiTableColumnFlags_WidthStretch);

    auto opt_row = [&](const char* id, bool* val, const char* label, const char* hint = nullptr) {
      ImGui::TableNextRow();
      ImGui::TableSetColumnIndex(0);
      theme::toggleSwitch(id, val);
      ImGui::TableSetColumnIndex(1);
      ImGui::AlignTextToFramePadding();
      ImGui::TextWrapped("%s", label);
      if (hint && hint[0] && ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) {
        ImGui::SetTooltip("%s", hint);
      }
    };

    opt_row("##OptLogCfg", &p.save_log_and_config,
            "实时保存训练日志 (train.log) 与参数快照 (train_config.json)");

    // Eval policy & frequency row (3-state mode + conditional eval_interval)
    ImGui::TableNextRow();
    ImGui::TableSetColumnIndex(0);
    ImGui::AlignTextToFramePadding();
    ImGui::TextColored(theme::colors::kTextSecondary, "评估策略");
    ImGui::TableSetColumnIndex(1);
    {
      ImGui::BeginDisabled(training_locked);
      constexpr const char* kEvalLabels[3] = {"留出验证", "全量评估", "跳过评估"};
      const float col_avail_w = ImGui::GetContentRegionAvail().x;
      const float drag_w = 132.0f * dpi;
      const float nat_seg_w = theme::segmentedToggleWidth(kEvalLabels, 3);
      const bool fits_inline = p.enable_eval && (nat_seg_w + 10.0f * dpi + drag_w <= col_avail_w);
      const float seg_w = fits_inline ? std::min(nat_seg_w + 12.0f * dpi, col_avail_w - drag_w - 10.0f * dpi)
                                      : std::min(col_avail_w, std::max(nat_seg_w, 250.0f * dpi));
      int mode_idx = static_cast<int>(telemetry::deriveEvalUiMode(p.enable_eval, cfg.eval_all));
      if (theme::segmentedToggle("##ModalEvalMode", kEvalLabels, 3, &mode_idx, 0.0f, nullptr, nullptr, seg_w)) {
        telemetry::applyEvalUiMode(
            static_cast<telemetry::EvalUiMode>(mode_idx),
            ctx.hasHoldoutResumeCheckpoint(),
            ctx.session.policyDefaults().test_every,
            p.enable_eval,
            cfg.eval_all,
            cfg.test_every);
        ctx.syncCameraSplitFromConfig();
      }
      if (p.enable_eval) {
        if (fits_inline) {
          ImGui::SameLine(0.0f, 10.0f * dpi);
        }
        ImGui::SetNextItemWidth(fits_inline ? drag_w : std::min(168.0f * dpi, col_avail_w));
        if (ImGui::DragInt("##ModalEvalEvery", &p.eval_interval, 250.0f, 0, 500000,
                           p.eval_interval > 0 ? "每 %d 步" : "仅结束终评")) {
          p.eval_interval = std::clamp(p.eval_interval, 0, 500000);
        }
        if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort | ImGuiHoveredFlags_AllowWhenDisabled)) {
          ImGui::SetTooltip("阶段自动 Eval 步数间隔；设为 0 表示仅在训练结束时执行最终 Eval");
        }
      } else if (!cfg.eval_all) {
        ImGui::PushFont(nullptr, theme::kFontSizeSmall);
        ImGui::TextColored(theme::colors::kTextMuted, "已保留检查点留出划分（仅跳过自动评估）");
        ImGui::PopFont();
      }
      ImGui::EndDisabled();
    }

    ImGui::TableNextRow();
    ImGui::TableSetColumnIndex(0);
    ImGui::BeginDisabled(!p.enable_eval);
    theme::toggleSwitch("##OptEval", &p.save_eval_summary);
    ImGui::EndDisabled();
    ImGui::TableSetColumnIndex(1);
    ImGui::AlignTextToFramePadding();
    ImGui::PushStyleColor(ImGuiCol_Text, p.enable_eval ? theme::colors::kTextPrimary : theme::colors::kTextMuted);
    ImGui::TextWrapped("%s", p.enable_eval
                                 ? "自动保存评估报告 (eval_summary.json，每次阶段 Eval 实时刷新)"
                                 : "自动保存评估报告（当前已跳过自动评估，可训后手动评估）");
    ImGui::PopStyleColor();

    ImGui::TableNextRow();
    ImGui::TableSetColumnIndex(0);
    theme::toggleSwitch("##OptCkpt", &p.save_checkpoint);
    ImGui::TableSetColumnIndex(1);
    {
      const char* ckpt_lbl = "自动保存检查点 (checkpoint.gsckpt)";
      const float col_avail_w = ImGui::GetContentRegionAvail().x;
      const float lbl_w = ImGui::CalcTextSize(ckpt_lbl).x;
      const float drag_w = 132.0f * dpi;
      const bool fits_inline = (lbl_w + 12.0f * dpi + drag_w <= col_avail_w);
      ImGui::AlignTextToFramePadding();
      if (fits_inline) {
        ImGui::TextUnformatted(ckpt_lbl);
        ImGui::SameLine(0.0f, 12.0f * dpi);
      } else {
        ImGui::TextWrapped("%s", ckpt_lbl);
      }
      ImGui::BeginDisabled(!p.save_checkpoint);
      ImGui::SetNextItemWidth(fits_inline ? drag_w : std::min(168.0f * dpi, col_avail_w));
      if (ImGui::DragInt("##OptCkptEvery", &p.checkpoint_every, 500.0f, 0, 500000,
                         p.checkpoint_every > 0 ? "每 %d 步" : "仅完成/停止")) {
        p.checkpoint_every = std::clamp(p.checkpoint_every, 0, 500000);
      }
      if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) {
        ImGui::SetTooltip("设为 0 表示仅在训练完成或手动停止时保存；正数表示每 N 步原子覆写一次");
      }
      ImGui::EndDisabled();
    }

    ImGui::TableNextRow();
    ImGui::TableSetColumnIndex(0);
    ImGui::AlignTextToFramePadding();
    ImGui::TextColored(theme::colors::kTextSecondary, "完成后");
    ImGui::TableSetColumnIndex(1);
    ImGui::Checkbox("自动导出压缩 SOG (.sog)", &p.auto_export_sog);
    ImGui::SameLine(0.0f, 16.0f * dpi);
    ImGui::Checkbox("自动导出标准 PLY (.ply)", &p.auto_export_ply);

    const bool any_export = p.auto_export_sog || p.auto_export_ply;
    ImGui::TableNextRow();
    ImGui::TableSetColumnIndex(0);
    ImGui::BeginDisabled(!any_export);
    theme::toggleSwitch("##OptBgVar", &p.export_background_variants);
    ImGui::EndDisabled();
    ImGui::TableSetColumnIndex(1);
    ImGui::AlignTextToFramePadding();
    ImGui::PushStyleColor(ImGuiCol_Text, any_export ? theme::colors::kTextSecondary : theme::colors::kTextMuted);
    ImGui::TextWrapped("场景启用天空盒时同步导出 _with_background 版本（与命令行一致）");
    ImGui::PopStyleColor();

    ImGui::EndTable();
  }

  if (!st.inline_error.empty()) {
    ImGui::Spacing();
    ImGui::PushStyleColor(ImGuiCol_Text, theme::colors::kDanger);
    ImGui::TextWrapped("%s", st.inline_error.c_str());
    ImGui::PopStyleColor();
  }

  ImGui::Spacing();
  ImGui::Separator();
  ImGui::Spacing();

  const bool has_resume = !ctx.resume_ckpt_path.empty() && ctx.resume_ckpt_info.has_value();
  const std::string primary_lbl = st.settings_only
                                      ? std::string("保存设置")
                                      : (has_resume
                                             ? std::format("从 Iter {} 继续训练", ctx.resume_ckpt_info->iteration)
                                             : std::string("开始训练"));
  const float cancel_w = std::max(96.0f * dpi, ImGui::CalcTextSize("取消").x + style.FramePadding.x * 2.2f);
  const float ok_w = std::max(128.0f * dpi, ImGui::CalcTextSize(primary_lbl.c_str()).x + style.FramePadding.x * 2.6f);
  const float total_w = cancel_w + style.ItemSpacing.x + ok_w;

  ImGui::SetCursorPosX(ImGui::GetCursorPosX() + std::max(0.0f, ImGui::GetContentRegionAvail().x - total_w));
  if (ImGui::Button("取消##StartCancel", ImVec2(cancel_w, 0.0f)) || ImGui::IsKeyPressed(ImGuiKey_Escape)) {
    rollback_modal_state(ctx);
    ImGui::CloseCurrentPopup();
  }
  if (ImGui::IsItemHovered()) ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
  ImGui::SameLine();

  const bool iter_blocked = has_resume && (cfg.iterations <= ctx.resume_ckpt_info->iteration);
  const bool can_submit = !cur_dir.empty() && !iter_blocked &&
                          (!training_locked || st.settings_only) &&
                          (!ctx.session.isEvaluating() || st.settings_only);
  ImGui::BeginDisabled(!can_submit);
  theme::pushPrimaryButtonColors();
  if (ImGui::Button((primary_lbl + "##StartConfirm").c_str(), ImVec2(ok_w, 0.0f))) {
    if (st.settings_only) {
      if (!training_locked) {
        ctx.session.setOutputPath(cur_dir, true);
        ctx.output_dir_confirmed_for_scene = true;
      }
      st.conflict_attached_resume = false;
      st.was_open = false;
      ImGui::CloseCurrentPopup();
    } else {
      std::filesystem::path target_dir = cur_dir;
      bool append_log = false;
      bool clean_existing = false;
      if (st.inspection.has_any_artifacts) {
        if (st.conflict_action == 0) {
          target_dir = app::make_timestamped_run_dir(cur_dir);
        } else if (st.conflict_action == 1) {
          append_log = true;
        } else if (st.conflict_action == 2) {
          clean_existing = true;
        }
      }
      app::TrainingLaunchOptions launch{
          .output_dir = target_dir,
          .persistence = ctx.run_persistence,
          .resume_checkpoint_path = ctx.resume_ckpt_path,
          .append_log = append_log,
          .clean_existing_before_start = clean_existing,
      };
      std::string err;
      if (ctx.launchTraining(launch, err)) {
        st.conflict_attached_resume = false;
        st.was_open = false;
        ImGui::CloseCurrentPopup();
      } else {
        st.inline_error = err;
      }
    }
  }
  if (ImGui::IsItemHovered()) ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
  theme::popButtonColors();
  ImGui::EndDisabled();
}

}  // namespace geosun::splat::gui
