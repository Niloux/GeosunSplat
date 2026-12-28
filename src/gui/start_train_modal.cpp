/* Copyright (c) 2026 Geosun. All rights reserved. */

#include "gui/start_train_modal.hpp"

#include "app/run_artifacts.hpp"
#include "core/path_utils.hpp"
#include "gui/app_context.hpp"
#include "gui/gui_helpers.hpp"
#include "gui/telemetry_math.hpp"
#include "gui/theme.hpp"

#include <imgui.h>

#include <algorithm>
#include <cstdio>
#include <format>
#include <string>
#include <vector>

namespace geosun::splat::gui {

    namespace {
        void write_path_buf(char (&buf)[1024], const std::filesystem::path& p) {
            const std::string utf8 = geosun::splat::core::path_to_utf8(p);
            std::snprintf(buf, sizeof(buf), "%s", utf8.c_str());
        }

        void restore_partition_backup_if_attached(GuiAppContext& ctx) {
            auto& st = ctx.start_train_modal;
            if (!st.conflict_attached_partition_resume) {
                return;
            }
            ctx.run_options.partition_mode = st.options_backup.partition_mode;
            ctx.run_options.partition_holdout_eval_views = st.options_backup.partition_holdout_eval_views;
            ctx.run_options.partition_config_override = st.options_backup.partition_config_override;
            ctx.run_options.partition_config_lock_geometry = st.options_backup.partition_config_lock_geometry;
            st.conflict_attached_partition_resume = false;
        }

        void refresh_dir_inspection(GuiAppContext& ctx, bool user_changed_dir = false) {
            auto& st = ctx.start_train_modal;
            const std::filesystem::path dir = geosun::splat::core::utf8_to_path(st.output_dir_buf);
            if (user_changed_dir && dir != st.inspected_dir) {
                if (st.conflict_attached_resume) {
                    ctx.clearResumeCheckpoint(true);
                    st.conflict_attached_resume = false;
                }
                restore_partition_backup_if_attached(ctx);
                st.conflict_action = 0;
            }
            st.inspected_dir = dir;
            const auto part_fps = ctx.session.computeCurrentPartitionFingerprints(ctx.run_options);
            st.inspection = app::RunArtifacts::inspect_output_dir(dir, part_fps);
            st.preview_timestamp_dir = dir.empty() ? std::filesystem::path{} : app::RunArtifacts::make_timestamped_run_dir(dir);
            if (!st.inspection.has_any_artifacts) {
                st.conflict_action = 0;
            } else if (st.conflict_action == 1 && (!st.inspection.checkpoint_info.has_value() || !st.inspection.checkpoint_info->valid)) {
                st.conflict_action = 0;
            } else if (st.conflict_action == 3) {
                const auto compat = st.inspection.partition_info.compat;
                if (!st.inspection.has_partition_artifacts ||
                    compat == geosun::splat::training::partition::PartitionResumeCompat::DatasetMismatch ||
                    compat == geosun::splat::training::partition::PartitionResumeCompat::Corrupted) {
                    restore_partition_backup_if_attached(ctx);
                    st.conflict_action = 0;
                }
            }
        }

        std::string summarize_existing_artifacts(const app::OutputDirInspection& insp) {
            std::vector<std::string> parts;
            if (insp.has_partition_artifacts) {
                const auto& pi = insp.partition_info;
                if (pi.has_plan && pi.total_blocks > 0) {
                    parts.push_back(std::format(
                        "分块进度 ({} · 已完成 {}/{} 块)",
                        pi.stage1_done ? "Stage 1 已完成" : "Stage 1 未完成",
                        pi.completed_blocks, pi.total_blocks));
                } else if (pi.stage1_done) {
                    parts.emplace_back("分块进度 (Stage 1 已完成)");
                } else if (pi.has_manifest) {
                    parts.emplace_back("tiles_manifest.json");
                } else {
                    parts.emplace_back("partition_state/");
                }
            }
            if (insp.has_log)
                parts.emplace_back(app::RunArtifacts::kRunLogFileName);
            if (insp.has_config)
                parts.emplace_back(app::RunArtifacts::kConfigFileName);
            if (insp.has_eval)
                parts.emplace_back(app::RunArtifacts::kEvalSummaryFileName);
            if (insp.has_checkpoint) {
                if (insp.checkpoint_info.has_value() && insp.checkpoint_info->valid) {
                    parts.push_back(std::format(
                        "{} (Iter {}, {} 高斯)",
                        app::RunArtifacts::kDefaultCheckpointName,
                        insp.checkpoint_info->iteration,
                        theme::formatCount(static_cast<int64_t>(insp.checkpoint_info->num_gaussians))));
                } else {
                    parts.push_back(std::format("{} (无法解析)", app::RunArtifacts::kDefaultCheckpointName));
                }
            }
            if (insp.has_models)
                parts.emplace_back("已有 PLY/SOG/RAD 模型");

            std::string out;
            for (size_t i = 0; i < parts.size(); ++i) {
                if (i > 0)
                    out += " · ";
                out += parts[i];
            }
            return out;
        }

        void rollback_modal_state(GuiAppContext& ctx) {
            auto& st = ctx.start_train_modal;
            const bool training_locked = (ctx.stats.state == app::SessionState::Training ||
                                          ctx.stats.state == app::SessionState::Paused ||
                                          ctx.session.is_evaluating());
            ctx.run_options = st.options_backup;
            if (!training_locked) {
                ctx.resume_ckpt_path = st.resume_path_backup;
                ctx.resume_ckpt_info = st.resume_info_backup;
                ctx.pre_resume_params_backup = st.pre_resume_params_backup_snap;
                if (st.params_backup.has_value()) {
                    ctx.session.params() = *st.params_backup;
                }
                if (ctx.run_options.apply_eval_policy) {
                    if (ctx.session.eval_mode() != ctx.run_options.eval_mode ||
                        ctx.session.eval_interval() != ctx.run_options.eval_interval) {
                        ctx.session.set_eval_policy(ctx.run_options.eval_mode, ctx.run_options.eval_interval);
                    }
                } else {
                    ctx.session.sync_eval_mode_from_params();
                }
                if (st.params_backup.has_value()) {
                    ctx.viewport_bridge.syncRenderSettingsFromParams(ctx.session.params(), ctx.render_settings);
                    ctx.syncCameraSplitFromParams();
                    ctx.nav.markDirty();
                }
            }
            st.conflict_attached_resume = false;
            st.conflict_attached_partition_resume = false;
            st.was_open = false;
        }
    } // namespace

    void apply_start_train_partition_mode(GuiAppContext& ctx, const app::PartitionRunMode chosen_mode) {
        auto& st = ctx.start_train_modal;
        restore_partition_backup_if_attached(ctx);
        ctx.run_options.partition_mode = chosen_mode;
        if (st.conflict_action == 3) {
            st.conflict_action = 0;
        }
        refresh_dir_inspection(ctx, false);
    }

    void open_start_train_modal(
        GuiAppContext& ctx,
        bool settings_only,
        const std::filesystem::path& prefill_resume_ckpt) {
        auto& st = ctx.start_train_modal;
        st.settings_only = settings_only;
        st.was_open = false;
        st.inline_error.clear();

        st.conflict_attached_resume = false;
        st.conflict_attached_partition_resume = false;
        st.options_backup = ctx.run_options;
        st.resume_path_backup = ctx.resume_ckpt_path;
        st.resume_info_backup = ctx.resume_ckpt_info;
        st.pre_resume_params_backup_snap = ctx.pre_resume_params_backup;
        st.params_backup = ctx.session.params();

        std::filesystem::path initial_dir = ctx.currentOutputDir();
        if (!prefill_resume_ckpt.empty() && prefill_resume_ckpt.has_parent_path()) {
            initial_dir = prefill_resume_ckpt.parent_path();
        }
        write_path_buf(st.output_dir_buf, initial_dir);
        const std::string stem = app::RunArtifacts::sanitize_output_stem(
            ctx.run_options.output_stem.empty() ? "splats" : ctx.run_options.output_stem);
        std::snprintf(st.output_stem_buf, sizeof(st.output_stem_buf), "%s", stem.c_str());
        refresh_dir_inspection(ctx);

        if (!prefill_resume_ckpt.empty()) {
            bool already_attached = false;
            if (!ctx.resume_ckpt_path.empty() && ctx.resume_ckpt_info.has_value() && ctx.resume_ckpt_info->valid) {
                std::error_code ec1, ec2;
                const auto c1 = std::filesystem::weakly_canonical(ctx.resume_ckpt_path, ec1);
                const auto c2 = std::filesystem::weakly_canonical(prefill_resume_ckpt, ec2);
                already_attached = ((ec1 ? ctx.resume_ckpt_path : c1) == (ec2 ? prefill_resume_ckpt : c2));
            }
            if (already_attached) {
                if (st.inspection.has_any_artifacts && st.inspection.checkpoint_info.has_value() &&
                    st.inspection.checkpoint_info->valid) {
                    st.conflict_action = 1;
                }
            } else {
                std::string err;
                if (ctx.setResumeCheckpoint(prefill_resume_ckpt, err)) {
                    if (st.inspection.has_any_artifacts && st.inspection.checkpoint_info.has_value() &&
                        st.inspection.checkpoint_info->valid) {
                        st.conflict_action = 1;
                    }
                } else {
                    st.inline_error = err;
                }
            }
        } else if (st.inspection.has_any_artifacts) {
            st.conflict_action = 0;
            if (!ctx.resume_ckpt_path.empty() && st.inspection.checkpoint_info.has_value() &&
                st.inspection.checkpoint_info->valid) {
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
                                      ctx.session.is_evaluating());
        auto& opt = ctx.session.params().optimization;

        // 1. Output Directory Picker
        if (ctx.fonts.ui_semibold)
            ImGui::PushFont(ctx.fonts.ui_semibold, theme::kFontSizeBody);
        ImGui::TextUnformatted("训练输出目录");
        if (ctx.fonts.ui_semibold)
            ImGui::PopFont();

        const std::filesystem::path cur_dir = geosun::splat::core::utf8_to_path(st.output_dir_buf);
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
        if (ImGui::IsItemHovered())
            ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
        ImGui::EndDisabled();

        if (cur_dir_exists) {
            ImGui::SameLine();
            if (theme::ghostIconButton("##StartOpenDir", theme::IconType::Folder, "在资源管理器打开该目录")) {
                openDirectoryInExplorer(cur_dir);
            }
        }

        // 1.5. Spatial Partition Routing Card
        std::string routing_warn;
        const auto part_decision = ctx.session.evaluateEffectivePartitionPolicy(
            ctx.run_options.partition_mode, ctx.policy_defaults.optimization.max_cap, &routing_warn);
        std::string part_cfg_note;
        const auto resolved_part_cfg = ctx.session.resolvePartitionRunConfig(ctx.run_options, &part_cfg_note);
        {
            ImGui::Spacing();
            ImGui::PushStyleColor(ImGuiCol_ChildBg, ImVec4(0.085f, 0.095f, 0.112f, 0.72f));
            ImGui::PushStyleColor(ImGuiCol_Border, theme::colors::kBorderSubtle);
            ImGui::PushStyleVar(ImGuiStyleVar_ChildRounding, 7.0f * dpi);
            ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(12.0f * dpi, 10.0f * dpi));
            ImGui::BeginChild("##PartRouteCard", ImVec2(-1.0f, 0.0f),
                              ImGuiChildFlags_AutoResizeY | ImGuiChildFlags_Borders | ImGuiChildFlags_AlwaysUseWindowPadding,
                              ImGuiWindowFlags_NoScrollbar);
            {
                if (ctx.fonts.ui_semibold)
                    ImGui::PushFont(ctx.fonts.ui_semibold, theme::kFontSizeBody);
                ImGui::TextUnformatted("训练规模与空间分块策略");
                if (ctx.fonts.ui_semibold)
                    ImGui::PopFont();

                ImGui::SameLine();
                const char* badge_txt = part_decision.use_partitioning ? "空间分块" : "单块快速";
                const ImVec4 badge_col = part_decision.use_partitioning ? theme::colors::kAccent : theme::colors::kSuccess;
                theme::statusBadge(badge_txt, badge_col);

                ImGui::PushFont(ctx.fonts.mono ? ctx.fonts.mono : nullptr, theme::kFontSizeSmall);
                ImGui::TextColored(
                    theme::colors::kTextSecondary,
                    "显存 %.1f GB · 预估容量 %s · 单卡上限 %s",
                    part_decision.vram_gb,
                    theme::formatCount(static_cast<int64_t>(part_decision.estimated_scene_cap)).c_str(),
                    theme::formatCount(static_cast<int64_t>(part_decision.single_gpu_max_cap)).c_str());
                ImGui::PopFont();

                ImGui::Spacing();
                ImGui::BeginDisabled(training_locked);
                constexpr const char* kPartModes[3] = {"自动（推荐）", "强制分块", "强制单块"};
                int pmode = static_cast<int>(ctx.run_options.partition_mode);
                const float seg_w = std::min(ImGui::GetContentRegionAvail().x, 300.0f * dpi);
                if (theme::segmentedToggle("##ModalPartMode", kPartModes, 3, &pmode, 0.0f, nullptr, nullptr, seg_w)) {
                    apply_start_train_partition_mode(
                        ctx, static_cast<app::PartitionRunMode>(std::clamp(pmode, 0, 2)));
                }
                ImGui::EndDisabled();

                ImGui::PushFont(nullptr, theme::kFontSizeSmall);
                if (part_decision.use_partitioning) {
                    const std::string detail = (resolved_part_cfg.force_block_count > 0)
                                                   ? std::format("将启用空间分块（目标 {} 块 · 单块上限 {:.1f}M · Halo {:.1f}m）",
                                                                 resolved_part_cfg.force_block_count,
                                                                 static_cast<double>(resolved_part_cfg.max_block_splats) * 1.0e-6,
                                                                 resolved_part_cfg.halo_m)
                                                   : std::format("将启用空间分块（单块目标 {:.1f}M · 上限 {:.1f}M · Halo {:.1f}m）",
                                                                 static_cast<double>(resolved_part_cfg.target_block_splats) * 1.0e-6,
                                                                 static_cast<double>(resolved_part_cfg.max_block_splats) * 1.0e-6,
                                                                 resolved_part_cfg.halo_m);
                    ImGui::TextColored(theme::colors::kTextMuted, "%s", detail.c_str());
                    if (!part_cfg_note.empty()) {
                        ImGui::TextColored(theme::colors::kInfo, "%s", part_cfg_note.c_str());
                    }
                } else if (!routing_warn.empty()) {
                    ImGui::TextColored(theme::colors::kWarning, "%s", routing_warn.c_str());
                } else {
                    ImGui::TextColored(theme::colors::kTextMuted, "当前场景可由单卡完整承载，将走单块快速通道。");
                }
                ImGui::PopFont();
            }
            ImGui::EndChild();
            ImGui::PopStyleVar(2);
            ImGui::PopStyleColor(2);
        }

        // 2. Existing Artifacts Conflict Card
        const bool has_valid_dir_ckpt = st.inspection.checkpoint_info.has_value() && st.inspection.checkpoint_info->valid;
        const auto& pi = st.inspection.partition_info;
        const bool part_resume_blocked =
            st.inspection.has_partition_artifacts &&
            (pi.compat == geosun::splat::training::partition::PartitionResumeCompat::DatasetMismatch ||
             pi.compat == geosun::splat::training::partition::PartitionResumeCompat::Corrupted);
        const bool has_resumable_partition = st.inspection.has_partition_artifacts && !part_resume_blocked;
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
                if (ctx.fonts.ui_semibold)
                    ImGui::PushFont(ctx.fonts.ui_semibold, theme::kFontSizeBody);
                ImGui::TextColored(theme::colors::kWarning, "目标目录已存在历史训练产物");
                if (ctx.fonts.ui_semibold)
                    ImGui::PopFont();

                ImGui::PushFont(nullptr, theme::kFontSizeSmall);
                ImGui::PushStyleColor(ImGuiCol_Text, theme::colors::kTextSecondary);
                const std::string summary = summarize_existing_artifacts(st.inspection);
                ImGui::TextWrapped("检测到: %s", summary.c_str());
                ImGui::PopStyleColor();
                ImGui::PopFont();

                if (part_resume_blocked && !pi.status_detail.empty()) {
                    ImGui::Spacing();
                    ImGui::PushFont(nullptr, theme::kFontSizeSmall);
                    ImGui::TextColored(theme::colors::kDanger, "%s", pi.status_detail.c_str());
                    ImGui::PopFont();
                }

                if (st.settings_only) {
                    ImGui::Spacing();
                    ImGui::PushFont(nullptr, theme::kFontSizeSmall);
                    ImGui::PushStyleColor(ImGuiCol_Text, theme::colors::kTextMuted);
                    ImGui::TextWrapped("开始训练时将提示选择新建时间戳子目录、断点续训或覆盖当前目录。");
                    ImGui::PopStyleColor();
                    ImGui::PopFont();
                    if (has_valid_dir_ckpt) {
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
                        if (ImGui::IsItemHovered())
                            ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
                    }
                } else {
                    ImGui::Spacing();
                    if (ImGui::RadioButton("新建时间戳子目录（推荐，互不覆盖）", &st.conflict_action, 0)) {
                        if (st.conflict_attached_resume) {
                            ctx.clearResumeCheckpoint(true);
                            st.conflict_attached_resume = false;
                        }
                        restore_partition_backup_if_attached(ctx);
                        st.inline_error.clear();
                    }
                    if (st.conflict_action == 0 && !st.preview_timestamp_dir.empty()) {
                        ImGui::Indent(24.0f * dpi);
                        ImGui::PushFont(ctx.fonts.mono ? ctx.fonts.mono : nullptr, theme::kFontSizeSmall);
                        ImGui::PushStyleColor(ImGuiCol_Text, theme::colors::kTextMuted);
                        ImGui::TextWrapped("实际保存至: %s", geosun::splat::core::path_to_utf8(st.preview_timestamp_dir).c_str());
                        ImGui::PopStyleColor();
                        ImGui::PopFont();
                        ImGui::Unindent(24.0f * dpi);
                    }

                    if (has_resumable_partition) {
                        const std::string part_lbl =
                            (pi.has_plan && pi.total_blocks > 0)
                                ? std::format("继续分块续训（{} · 已完成 {}/{} 块）",
                                              pi.stage1_done ? "Stage 1 已完成" : "从 Stage 1 继续",
                                              pi.completed_blocks, pi.total_blocks)
                                : std::string("继续分块续训（复用已有 partition_state/）");
                        if (ImGui::RadioButton(part_lbl.c_str(), &st.conflict_action, 3)) {
                            if (st.conflict_attached_resume) {
                                ctx.clearResumeCheckpoint(true);
                                st.conflict_attached_resume = false;
                            }
                            if (!ctx.session.willUsePartitioning(
                                    ctx.run_options.partition_mode, ctx.policy_defaults.optimization.max_cap)) {
                                ctx.run_options.partition_mode = app::PartitionRunMode::ForcePartition;
                            }
                            if (pi.saved_run_config.has_value()) {
                                ctx.run_options.partition_config_override = *pi.saved_run_config;
                                ctx.run_options.partition_config_lock_geometry = true;
                                if (pi.saved_holdout_eval_views.has_value()) {
                                    ctx.run_options.partition_holdout_eval_views = *pi.saved_holdout_eval_views;
                                }
                            }
                            st.conflict_attached_partition_resume = true;
                            st.inline_error.clear();
                            refresh_dir_inspection(ctx, false);
                        }
                        if (st.conflict_action == 3) {
                            ImGui::Indent(24.0f * dpi);
                            ImGui::PushFont(nullptr, theme::kFontSizeSmall);
                            if (pi.compat == geosun::splat::training::partition::PartitionResumeCompat::ExactResume) {
                                ImGui::TextColored(
                                    theme::colors::kInfo,
                                    "%s",
                                    pi.has_saved_run_config
                                        ? "已自动还原上次分块配置，将直接跳过已完成阶段与分块。"
                                        : "指纹完全匹配，将直接从上次中断的分块接续训练。");
                            } else if (!pi.status_detail.empty()) {
                                ImGui::TextColored(theme::colors::kWarning, "%s", pi.status_detail.c_str());
                            }
                            ImGui::PopFont();
                            ImGui::Unindent(24.0f * dpi);
                        }
                    }

                    if (has_valid_dir_ckpt) {
                        const auto& ci = *st.inspection.checkpoint_info;
                        const std::string res_lbl = std::format(
                            "从该目录检查点续训 (Iter {} · {} 高斯)",
                            ci.iteration, theme::formatCount(static_cast<int64_t>(ci.num_gaussians)));
                        if (ImGui::RadioButton(res_lbl.c_str(), &st.conflict_action, 1)) {
                            restore_partition_backup_if_attached(ctx);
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
                            ImGui::TextWrapped("已自动还原 LFKP 检查点参数，将在原目录延续日志与 Eval 历史。");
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
                        restore_partition_backup_if_attached(ctx);
                        st.inline_error.clear();
                    }
                    if (st.conflict_action == 2) {
                        ImGui::Indent(24.0f * dpi);
                        ImGui::PushFont(nullptr, theme::kFontSizeSmall);
                        ImGui::PushStyleColor(ImGuiCol_Text, theme::colors::kDangerHover);
                        ImGui::TextWrapped("将清理旧的 %s / %s / %s / %s、分块缓存 (partition_state/、shards/、tiles_manifest.json、.rad) 与同名导出文件（保留其他无关文件）。",
                                           app::RunArtifacts::kRunLogFileName,
                                           app::RunArtifacts::kConfigFileName,
                                           app::RunArtifacts::kEvalSummaryFileName,
                                           app::RunArtifacts::kDefaultCheckpointName);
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

        const bool has_single_resume =
            !ctx.resume_ckpt_path.empty() && ctx.resume_ckpt_info.has_value() && ctx.resume_ckpt_info->valid;
        const bool effective_partition_run =
            !has_single_resume &&
            (st.conflict_action == 3 || part_decision.use_partitioning);

        ImGui::Spacing();
        ImGui::Separator();
        ImGui::Spacing();

        // 3. Checkpoint Resume Row (.resume LFKP for single-block; note for partitioned)
        ImGui::BeginDisabled(training_locked);
        if (effective_partition_run) {
            if (ctx.fonts.ui_semibold)
                ImGui::PushFont(ctx.fonts.ui_semibold, theme::kFontSizeBody);
            ImGui::TextUnformatted("断点续训");
            if (ctx.fonts.ui_semibold)
                ImGui::PopFont();
            ImGui::PushFont(nullptr, theme::kFontSizeSmall);
            ImGui::TextColored(
                theme::colors::kTextMuted,
                "分块训练按块原子保存断点至 partition_state/ 与 shards/，随时停止后选回同一输出目录即可自动续训。");
            ImGui::PopFont();
        } else {
            if (ctx.fonts.ui_semibold)
                ImGui::PushFont(ctx.fonts.ui_semibold, theme::kFontSizeBody);
            ImGui::TextUnformatted("断点续训（可选）");
            if (ctx.fonts.ui_semibold)
                ImGui::PopFont();

            const bool has_resume = !ctx.resume_ckpt_path.empty() && ctx.resume_ckpt_info.has_value() && ctx.resume_ckpt_info->valid;
            const float pick_w = std::max(106.0f * dpi, ImGui::CalcTextSize("选择检查点").x + style.FramePadding.x * 2.0f);
            const float clr_w = has_resume ? (std::max(64.0f * dpi, ImGui::CalcTextSize("清除").x + style.FramePadding.x * 1.8f) + style.ItemSpacing.x) : 0.0f;
            const float info_w = std::max(120.0f * dpi, avail_w - pick_w - style.ItemSpacing.x - clr_w);

            ImGui::AlignTextToFramePadding();
            if (has_resume) {
                const auto& ci = *ctx.resume_ckpt_info;
                const std::string summary = std::format(
                    "{}  (Iter {} · {} 高斯)",
                    geosun::splat::core::path_to_utf8(ctx.resume_ckpt_path.filename()),
                    ci.iteration, theme::formatCount(static_cast<int64_t>(ci.num_gaussians)));
                const std::string elided = theme::elideMiddleUtf8(summary, info_w, 0.55f);
                ImGui::TextColored(theme::colors::kAccentHover, "%s", elided.c_str());
                if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) {
                    ImGui::SetTooltip("%s", geosun::splat::core::path_to_utf8(ctx.resume_ckpt_path).c_str());
                }
            } else {
                ImGui::TextColored(theme::colors::kTextMuted, "未选择（从初始点云全新开始训练）");
            }

            ImGui::SameLine(std::max(ImGui::GetCursorPosX() + 6.0f, ImGui::GetWindowContentRegionMax().x - pick_w - clr_w));
            if (ImGui::Button("选择检查点##PickCkpt", ImVec2(pick_w, 0.0f))) {
                if (auto picked = D3D11Host::pickOpenFile(
                        ctx.host.hwnd(), L"选择续训检查点 (.resume)",
                        L"LFKP Checkpoint (*.resume)", L"*.resume");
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
            if (ImGui::IsItemHovered())
                ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);

            if (has_resume) {
                ImGui::SameLine();
                if (ImGui::Button("清除##ClearCkpt", ImVec2(clr_w - style.ItemSpacing.x, 0.0f))) {
                    ctx.clearResumeCheckpoint(true);
                    st.conflict_attached_resume = false;
                    if (st.conflict_action == 1)
                        st.conflict_action = 0;
                    st.inline_error.clear();
                }
                if (ImGui::IsItemHovered())
                    ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);

                const int ckpt_it = ctx.resume_ckpt_info->iteration;
                int target_iters = static_cast<int>(std::clamp<size_t>(opt.iterations, 100, 500000));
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
                    if (ImGui::DragInt("##ResumeTargetIter", &target_iters, 500.0f, ckpt_it + 1, 500000)) {
                        opt.iterations = static_cast<size_t>(std::clamp(target_iters, 100, 500000));
                        ctx.session.params().cli_iterations_set = true;
                        st.inline_error.clear();
                    }
                    ImGui::SameLine();
                    if (ImGui::Button("+10,000##BumpIter", ImVec2(bump_w, 0.0f))) {
                        opt.iterations = static_cast<size_t>(std::min(500000, std::max(target_iters, ckpt_it) + 10000));
                        ctx.session.params().cli_iterations_set = true;
                        st.inline_error.clear();
                    }
                    if (ImGui::IsItemHovered())
                        ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
                    ImGui::EndTable();
                }
                ImGui::PushFont(nullptr, theme::kFontSizeSmall);
                if (static_cast<int>(opt.iterations) <= ckpt_it) {
                    ImGui::PushStyleColor(ImGuiCol_Text, theme::colors::kWarning);
                    ImGui::TextWrapped("当前目标总步数 (%zu) 不大于检查点步数 (%d)，请调大总步数（例如点右侧 +10,000）。",
                                       opt.iterations, ckpt_it);
                    ImGui::PopStyleColor();
                } else {
                    ImGui::PushStyleColor(ImGuiCol_Text, theme::colors::kTextMuted);
                    ImGui::TextWrapped("将从 Iter %d 继续训练至 Iter %zu（保持原 MRNF 致密化日程不变）。",
                                       ckpt_it, opt.iterations);
                    ImGui::PopStyleColor();
                }
                ImGui::PopFont();
            }
        }
        ImGui::EndDisabled();

        ImGui::Spacing();
        ImGui::Separator();
        ImGui::Spacing();

        // 4. Auto-Persistence Options (Task 7 RunOptions)
        if (ctx.fonts.ui_semibold)
            ImGui::PushFont(ctx.fonts.ui_semibold, theme::kFontSizeBody);
        ImGui::TextUnformatted("自动留存与导出策略");
        if (ctx.fonts.ui_semibold)
            ImGui::PopFont();

        auto& p = ctx.run_options;
        if (ImGui::BeginTable("##TblPersistOpts", 2, ImGuiTableFlags_SizingStretchProp)) {
            const float col0_w = std::max(
                64.0f * dpi,
                ImGui::CalcTextSize("评估策略").x + style.CellPadding.x * 2.0f + 6.0f * dpi);
            ImGui::TableSetupColumn("Toggle", ImGuiTableColumnFlags_WidthFixed, col0_w);
            ImGui::TableSetupColumn("Desc", ImGuiTableColumnFlags_WidthStretch);

            ImGui::TableNextRow();
            ImGui::TableSetColumnIndex(0);
            theme::toggleSwitch("##OptLog", &p.save_log);
            ImGui::TableSetColumnIndex(1);
            ImGui::AlignTextToFramePadding();
            ImGui::TextWrapped("实时保存训练日志 (%s)", app::RunArtifacts::kRunLogFileName);

            ImGui::TableNextRow();
            ImGui::TableSetColumnIndex(0);
            theme::toggleSwitch("##OptCfg", &p.save_config);
            ImGui::TableSetColumnIndex(1);
            ImGui::AlignTextToFramePadding();
            ImGui::TextWrapped("保存参数快照 (%s)", app::RunArtifacts::kConfigFileName);

            if (effective_partition_run) {
                ImGui::TableNextRow();
                ImGui::TableSetColumnIndex(0);
                ImGui::BeginDisabled(training_locked);
                if (theme::toggleSwitch("##OptPartHoldout", &p.partition_holdout_eval_views)) {
                    refresh_dir_inspection(ctx, false);
                }
                ImGui::EndDisabled();
                ImGui::TableSetColumnIndex(1);
                ImGui::AlignTextToFramePadding();
                const int total_cams = ctx.session.trainCameraCount() + ctx.session.valCameraCount();
                const int te = std::max(2, ctx.session.params().dataset.test_every);
                const int est_val = (total_cams > 0) ? ((total_cams + te - 1) / te) : 0;
                ImGui::TextWrapped(
                    "留出验证视角 (1/%d，约 %d 张，仅用于训后评测；默认关闭 = 100%% 相机训练)",
                    te, est_val);

                ImGui::TableNextRow();
                ImGui::TableSetColumnIndex(0);
                ImGui::AlignTextToFramePadding();
                ImGui::TextColored(theme::colors::kTextSecondary, "输出文件名");
                ImGui::TableSetColumnIndex(1);
                ImGui::SetNextItemWidth(std::min(220.0f * dpi, ImGui::GetContentRegionAvail().x));
                ImGui::InputText("##OptStem", st.output_stem_buf, sizeof(st.output_stem_buf));

                ImGui::TableNextRow();
                ImGui::TableSetColumnIndex(0);
                ImGui::AlignTextToFramePadding();
                ImGui::TextColored(theme::colors::kTextSecondary, "分块产物");
                ImGui::TableSetColumnIndex(1);
                {
                    bool manifest_always = true;
                    ImGui::BeginDisabled();
                    ImGui::Checkbox("tiles_manifest.json + shards/（必选，支持直连流式 OSGB）", &manifest_always);
                    ImGui::EndDisabled();
                    ImGui::Checkbox("训完自动构建 .rad 并载入 3D 视口流式漫游", &p.auto_build_rad_preview);
                    ImGui::Checkbox("拼接导出整场标准 PLY (.ply)", &p.auto_export_partition_ply);
                    bool sog_disabled = false;
                    ImGui::BeginDisabled();
                    ImGui::Checkbox("自动导出压缩 SOG (.sog)", &sog_disabled);
                    ImGui::EndDisabled();
                    if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort | ImGuiHoveredFlags_AllowWhenDisabled)) {
                        ImGui::SetTooltip("分块模式暂不支持 SOG 导出");
                    }
                }

                const bool any_part_ply = p.auto_export_partition_ply;
                ImGui::TableNextRow();
                ImGui::TableSetColumnIndex(0);
                ImGui::BeginDisabled(!any_part_ply);
                theme::toggleSwitch("##OptBgVar", &p.export_background_variants);
                ImGui::EndDisabled();
                ImGui::TableSetColumnIndex(1);
                ImGui::AlignTextToFramePadding();
                ImGui::PushStyleColor(ImGuiCol_Text, any_part_ply ? theme::colors::kTextSecondary : theme::colors::kTextMuted);
                ImGui::TextWrapped("场景启用天空盒时同步导出 _with_background 与纯前景 PLY");
                ImGui::PopStyleColor();
            } else {
                ImGui::TableNextRow();
                ImGui::TableSetColumnIndex(0);
                ImGui::AlignTextToFramePadding();
                ImGui::TextColored(theme::colors::kTextSecondary, "评估策略");
                ImGui::TableSetColumnIndex(1);
                {
                    ImGui::BeginDisabled(training_locked);
                    constexpr const char* kEvalLabels[3] = {"关闭", "阶段评估", "仅终评"};
                    const float col_avail_w = ImGui::GetContentRegionAvail().x;
                    const float drag_w = 128.0f * dpi;
                    const float nat_seg_w = theme::segmentedToggleWidth(kEvalLabels, 3);
                    const bool show_interval = (p.eval_mode == app::EvalMode::Periodic);
                    const bool fits_inline = show_interval && (nat_seg_w + 10.0f * dpi + drag_w <= col_avail_w);
                    const float seg_w = fits_inline ? std::min(nat_seg_w + 10.0f * dpi, col_avail_w - drag_w - 10.0f * dpi)
                                                    : std::min(col_avail_w, std::max(nat_seg_w, 220.0f * dpi));
                    int mode_idx = telemetry::evalModeToUiIndex(p.eval_mode);
                    if (theme::segmentedToggle("##ModalEvalMode", kEvalLabels, 3, &mode_idx, 0.0f, nullptr, nullptr, seg_w)) {
                        p.eval_mode = telemetry::evalModeFromUiIndex(mode_idx);
                        p.apply_eval_policy = true;
                        ctx.session.set_eval_policy(p.eval_mode, p.eval_interval);
                        ctx.syncCameraSplitFromParams();
                    }
                    if (show_interval) {
                        if (fits_inline)
                            ImGui::SameLine(0.0f, 10.0f * dpi);
                        ImGui::SetNextItemWidth(fits_inline ? drag_w : std::min(168.0f * dpi, col_avail_w));
                        if (ImGui::DragInt("##ModalEvalEvery", &p.eval_interval, 250.0f, 100, 500000, "每 %d 步")) {
                            p.eval_interval = std::clamp(p.eval_interval, 100, 500000);
                            p.apply_eval_policy = true;
                            ctx.session.set_eval_policy(p.eval_mode, p.eval_interval);
                        }
                    }
                    if (p.eval_mode != app::EvalMode::Off) {
                        ImGui::Checkbox("全量评估 (eval_all，不留出验证集)", &opt.eval_all);
                        if (ImGui::IsItemDeactivatedAfterEdit() || ImGui::IsItemEdited()) {
                            ctx.syncCameraSplitFromParams();
                        }
                    }
                    ImGui::EndDisabled();
                }

                const bool eval_on = (p.eval_mode != app::EvalMode::Off);
                ImGui::TableNextRow();
                ImGui::TableSetColumnIndex(0);
                ImGui::BeginDisabled(!eval_on);
                theme::toggleSwitch("##OptEval", &p.save_eval_summary);
                ImGui::EndDisabled();
                ImGui::TableSetColumnIndex(1);
                ImGui::AlignTextToFramePadding();
                ImGui::PushStyleColor(ImGuiCol_Text, eval_on ? theme::colors::kTextPrimary : theme::colors::kTextMuted);
                ImGui::TextWrapped("%s", eval_on
                                             ? "自动保存评估报告 (eval_summary.json + metrics.csv)"
                                             : "自动保存评估报告（当前已关闭自动评估，可训后手动评估）");
                ImGui::PopStyleColor();

                ImGui::TableNextRow();
                ImGui::TableSetColumnIndex(0);
                theme::toggleSwitch("##OptCkpt", &p.save_checkpoint);
                ImGui::TableSetColumnIndex(1);
                {
                    const std::string ckpt_lbl = std::format("自动保存检查点 ({})", app::RunArtifacts::kDefaultCheckpointName);
                    const float col_avail_w = ImGui::GetContentRegionAvail().x;
                    const float lbl_w = ImGui::CalcTextSize(ckpt_lbl.c_str()).x;
                    const float drag_w = 128.0f * dpi;
                    const bool fits_inline = (lbl_w + 12.0f * dpi + drag_w <= col_avail_w);
                    ImGui::AlignTextToFramePadding();
                    if (fits_inline) {
                        ImGui::TextUnformatted(ckpt_lbl.c_str());
                        ImGui::SameLine(0.0f, 12.0f * dpi);
                    } else {
                        ImGui::TextWrapped("%s", ckpt_lbl.c_str());
                    }
                    ImGui::BeginDisabled(!p.save_checkpoint);
                    ImGui::SetNextItemWidth(fits_inline ? drag_w : std::min(168.0f * dpi, col_avail_w));
                    if (ImGui::DragInt("##OptCkptEvery", &p.checkpoint_every, 500.0f, 0, 500000,
                                       p.checkpoint_every > 0 ? "每 %d 步" : "仅完成/停止")) {
                        p.checkpoint_every = std::clamp(p.checkpoint_every, 0, 500000);
                    }
                    ImGui::EndDisabled();
                }

                ImGui::TableNextRow();
                ImGui::TableSetColumnIndex(0);
                ImGui::AlignTextToFramePadding();
                ImGui::TextColored(theme::colors::kTextSecondary, "输出文件名");
                ImGui::TableSetColumnIndex(1);
                ImGui::SetNextItemWidth(std::min(220.0f * dpi, ImGui::GetContentRegionAvail().x));
                ImGui::InputText("##OptStem", st.output_stem_buf, sizeof(st.output_stem_buf));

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
                ImGui::TextWrapped("场景启用天空盒时同步导出 _with_bg 与 _fg 版本");
                ImGui::PopStyleColor();
            }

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

        const bool has_resume = has_single_resume;
        const std::string primary_lbl = st.settings_only
                                            ? std::string("保存设置")
                                            : (has_resume
                                                   ? std::format("从 Iter {} 继续训练", ctx.resume_ckpt_info->iteration)
                                                   : (effective_partition_run
                                                          ? (st.conflict_action == 3 ? std::string("继续分块训练")
                                                                                     : std::string("开始分块训练"))
                                                          : std::string("开始训练")));
        const float cancel_w = std::max(96.0f * dpi, ImGui::CalcTextSize("取消").x + style.FramePadding.x * 2.2f);
        const float ok_w = std::max(128.0f * dpi, ImGui::CalcTextSize(primary_lbl.c_str()).x + style.FramePadding.x * 2.6f);
        const float total_w = cancel_w + style.ItemSpacing.x + ok_w;

        ImGui::SetCursorPosX(ImGui::GetCursorPosX() + std::max(0.0f, ImGui::GetContentRegionAvail().x - total_w));
        if (ImGui::Button("取消##StartCancel", ImVec2(cancel_w, 0.0f)) || ImGui::IsKeyPressed(ImGuiKey_Escape)) {
            rollback_modal_state(ctx);
            ImGui::CloseCurrentPopup();
        }
        if (ImGui::IsItemHovered())
            ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
        ImGui::SameLine();

        const bool iter_blocked = has_resume && (static_cast<int>(opt.iterations) <= ctx.resume_ckpt_info->iteration);
        const bool can_submit = !cur_dir.empty() && !iter_blocked &&
                                (!training_locked || st.settings_only) &&
                                (!ctx.session.is_evaluating() || st.settings_only);
        ImGui::BeginDisabled(!can_submit);
        theme::pushPrimaryButtonColors();
        if (ImGui::Button((primary_lbl + "##StartConfirm").c_str(), ImVec2(ok_w, 0.0f))) {
            p.output_stem = app::RunArtifacts::sanitize_output_stem(st.output_stem_buf);
            if (st.settings_only) {
                if (!training_locked) {
                    ctx.setOutputDir(cur_dir, true);
                    ctx.session.params().dataset.output_name = p.output_stem;
                    if (p.apply_eval_policy) {
                        ctx.session.set_eval_policy(p.eval_mode, p.eval_interval);
                    } else {
                        ctx.session.sync_eval_mode_from_params();
                    }
                }
                st.conflict_attached_resume = false;
                st.conflict_attached_partition_resume = false;
                st.was_open = false;
                ImGui::CloseCurrentPopup();
            } else {
                std::filesystem::path target_dir = cur_dir;
                bool clean_existing = false;
                if (st.inspection.has_any_artifacts) {
                    if (st.conflict_action == 0) {
                        target_dir = app::RunArtifacts::make_timestamped_run_dir(cur_dir);
                    } else if (st.conflict_action == 2) {
                        clean_existing = true;
                    }
                }
                app::RunOptions opts = p;
                opts.output_dir = target_dir;
                opts.resume_checkpoint = (st.conflict_action == 3) ? std::filesystem::path{} : ctx.resume_ckpt_path;
                opts.overwrite_output = clean_existing;
                std::string err;
                if (ctx.launchTraining(opts, opts.resume_checkpoint, clean_existing, err)) {
                    st.conflict_attached_resume = false;
                    st.conflict_attached_partition_resume = false;
                    st.was_open = false;
                    ImGui::CloseCurrentPopup();
                } else {
                    st.inline_error = err;
                }
            }
        }
        if (ImGui::IsItemHovered())
            ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
        theme::popButtonColors();
        ImGui::EndDisabled();
    }

} // namespace geosun::splat::gui
