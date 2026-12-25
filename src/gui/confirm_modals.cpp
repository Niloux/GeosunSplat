/* Copyright (c) 2026 Geosun. All rights reserved. */

#include "gui/confirm_modals.hpp"

#include "core/path_utils.hpp"
#include "gui/app_context.hpp"
#include "gui/export_modal.hpp"
#include "gui/theme.hpp"

#include <imgui.h>

#include <algorithm>
#include <string>

namespace geosun::splat::gui {

    void draw_confirm_modals(GuiAppContext& ctx) {
        const float dpi = ctx.dpi_scale;
        const ImGuiStyle& style = ImGui::GetStyle();

        // 1. Confirm Reset Training Modal
        if (ctx.show_reset_confirm_modal) {
            ImGui::OpenPopup("确认重置训练##ConfirmReset");
            ctx.show_reset_confirm_modal = false;
        }
        if (theme::ModalScope modal("确认重置训练##ConfirmReset", nullptr, 460.0f, dpi); modal) {
            const auto& st = ctx.stats;
            ImGui::TextWrapped(
                "确定要重置当前训练吗？\n\n"
                "当前已完成 %d / %d 步训练，重置后内存中的训练进度将被清空（已落盘到输出目录的日志与检查点文件会被保留）。",
                st.iteration, st.total_iterations);
            ImGui::Spacing();
            ImGui::Separator();
            ImGui::Spacing();

            const float btn_w = std::max(104.0f * dpi, ImGui::CalcTextSize("确认重置").x + style.FramePadding.x * 2.4f);
            const float total_w = btn_w * 2.0f + style.ItemSpacing.x;
            ImGui::SetCursorPosX(ImGui::GetCursorPosX() + std::max(0.0f, ImGui::GetContentRegionAvail().x - total_w));
            if (ImGui::Button("取消##ResetCancel", ImVec2(btn_w, 0.0f)) || ImGui::IsKeyPressed(ImGuiKey_Escape)) {
                ImGui::CloseCurrentPopup();
            }
            if (ImGui::IsItemHovered())
                ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
            ImGui::SameLine();
            theme::pushDangerButtonColors();
            if (ImGui::Button("确认重置##ResetOk", ImVec2(btn_w, 0.0f))) {
                ctx.resetTraining();
                ImGui::CloseCurrentPopup();
            }
            if (ImGui::IsItemHovered())
                ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
            theme::popButtonColors();
        }

        // 2. Confirm Replace Unexported Scene Modal
        if (ctx.show_replace_confirm_modal) {
            ImGui::OpenPopup("确认替换当前结果##ConfirmReplace");
            ctx.show_replace_confirm_modal = false;
        }
        if (theme::ModalScope modal("确认替换当前结果##ConfirmReplace", nullptr, 500.0f, dpi); modal) {
            const auto saved_ckpt = ctx.session.last_checkpoint_path();
            if (!saved_ckpt.empty()) {
                ImGui::TextWrapped(
                    "当前训练结果尚未导出为 PLY / SOG，确定要打开新内容并替换当前场景吗？\n\n"
                    "提示：检查点已自动保存至：\n%s",
                    geosun::splat::core::path_to_utf8(saved_ckpt).c_str());
            } else {
                ImGui::TextWrapped("当前训练结果尚未导出，确定要打开新内容并放弃当前结果吗？");
            }
            ImGui::Spacing();
            ImGui::Separator();
            ImGui::Spacing();

            const bool can_export = ctx.session.hasSplats() && !ctx.export_status.active && !ctx.isMeshing();
            const float b_cancel_w = std::max(88.0f * dpi, ImGui::CalcTextSize("取消").x + style.FramePadding.x * 2.2f);
            const float b_exp_w = std::max(100.0f * dpi, ImGui::CalcTextSize("先去导出").x + style.FramePadding.x * 2.2f);
            const float b_ok_w = std::max(114.0f * dpi, ImGui::CalcTextSize("放弃并打开").x + style.FramePadding.x * 2.2f);
            const float total_w = b_cancel_w + style.ItemSpacing.x +
                                  (can_export ? (b_exp_w + style.ItemSpacing.x) : 0.0f) + b_ok_w;
            ImGui::SetCursorPosX(ImGui::GetCursorPosX() + std::max(0.0f, ImGui::GetContentRegionAvail().x - total_w));

            if (ImGui::Button("取消##RepCancel", ImVec2(b_cancel_w, 0.0f)) || ImGui::IsKeyPressed(ImGuiKey_Escape)) {
                ctx.pending_scene_action = {};
                ImGui::CloseCurrentPopup();
            }
            if (ImGui::IsItemHovered())
                ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);

            bool trigger_export = false;
            if (can_export) {
                ImGui::SameLine();
                if (ImGui::Button("先去导出##RepExport", ImVec2(b_exp_w, 0.0f))) {
                    ctx.pending_scene_action = {};
                    trigger_export = true;
                    ImGui::CloseCurrentPopup();
                }
                if (ImGui::IsItemHovered())
                    ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
            }

            ImGui::SameLine();
            theme::pushDangerButtonColors();
            if (ImGui::Button("放弃并打开##RepProceed", ImVec2(b_ok_w, 0.0f))) {
                ImGui::CloseCurrentPopup();
                ctx.executePendingSceneAction();
            }
            if (ImGui::IsItemHovered())
                ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
            theme::popButtonColors();

            if (trigger_export) {
                open_export_modal(ctx, 1);
            }
        }

        // 3. Confirm Close Window Modal
        if (ctx.show_close_confirm_modal) {
            ImGui::OpenPopup("确认退出##ConfirmClose");
            ctx.show_close_confirm_modal = false;
        }

        if (ctx.closing_after_stop) {
            const auto st = ctx.stats.state;
            if (st != app::SessionState::Training && st != app::SessionState::Paused &&
                !ctx.session.is_evaluating() && !ctx.isMeshing()) {
                ctx.closing_after_stop = false;
                ctx.confirmed_close = true;
                ctx.host.requestClose();
            }
        }

        if (theme::ModalScope modal("确认退出##ConfirmClose", nullptr, 500.0f, dpi); modal) {
            const auto& st = ctx.stats;
            if (ctx.closing_after_stop) {
                const float inner_w = ImGui::GetContentRegionAvail().x;
                const float spin_r = 14.0f * dpi;
                const ImVec2 sp = ImGui::GetCursorScreenPos();
                ImGui::Dummy(ImVec2(inner_w, spin_r * 2.0f + 8.0f * dpi));
                theme::drawSpinner(
                    ImGui::GetWindowDrawList(),
                    ImVec2(sp.x + inner_w * 0.5f, sp.y + spin_r + 4.0f * dpi),
                    spin_r, 2.6f * dpi, ImGui::GetTime(),
                    theme::colors::u32(theme::colors::kAccent));
                ImGui::Spacing();
                const std::string msg = !st.finalizing_stage.empty()
                                            ? st.finalizing_stage
                                            : (ctx.isMeshing()
                                                   ? std::string("正在取消 Mesh / OSGB 生成并清理暂存资源...")
                                                   : (ctx.session.is_evaluating()
                                                          ? std::string("正在取消手动评估并安全退出...")
                                                          : std::string("正在停止训练并安全落盘检查点与日志...")));
                ImGui::TextWrapped("%s", msg.c_str());
            } else if (st.state == app::SessionState::Training || st.state == app::SessionState::Paused) {
                const bool also_meshing = ctx.isMeshing();
                if (ctx.run_options.save_checkpoint) {
                    ImGui::TextWrapped(
                        "当前训练正在运行（%d / %d 步），确定要停止训练并退出吗？\n\n"
                        "点击“停止并退出”后，程序将自动保存中断检查点 (checkpoint.resume) 并刷新日志后再安全退出。",
                        st.iteration, st.total_iterations);
                } else {
                    ImGui::TextWrapped(
                        "当前训练正在运行（%d / %d 步），且未开启自动保存检查点。确定要停止训练并退出吗？",
                        st.iteration, st.total_iterations);
                }
                if (also_meshing) {
                    ImGui::Spacing();
                    ImGui::PushStyleColor(ImGuiCol_Text, theme::colors::kWarning);
                    ImGui::TextWrapped("同时检测到后台正在生成 Mesh / OSGB，“停止并退出”将一并取消网格生成任务并等待清理完成后退出。");
                    ImGui::PopStyleColor();
                }
                ImGui::Spacing();
                ImGui::Separator();
                ImGui::Spacing();

                const float b_cancel_w = std::max(96.0f * dpi, ImGui::CalcTextSize("取消").x + style.FramePadding.x * 2.2f);
                const float b_ok_w = std::max(120.0f * dpi, ImGui::CalcTextSize("停止并退出").x + style.FramePadding.x * 2.2f);
                const float total_w = b_cancel_w + style.ItemSpacing.x + b_ok_w;
                ImGui::SetCursorPosX(ImGui::GetCursorPosX() + std::max(0.0f, ImGui::GetContentRegionAvail().x - total_w));
                if (ImGui::Button("取消##CloseCancel", ImVec2(b_cancel_w, 0.0f)) || ImGui::IsKeyPressed(ImGuiKey_Escape)) {
                    ImGui::CloseCurrentPopup();
                }
                if (ImGui::IsItemHovered())
                    ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
                ImGui::SameLine();
                theme::pushDangerButtonColors();
                if (ImGui::Button("停止并退出##CloseStopExit", ImVec2(b_ok_w, 0.0f))) {
#ifdef GSPLAT_ENABLE_MESH
                    if (ctx.isMeshing()) {
                        ctx.mesh_flow.requestCancel();
                    }
#endif
                    ctx.session.requestStopTraining();
                    ctx.closing_after_stop = true;
                }
                if (ImGui::IsItemHovered())
                    ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
                theme::popButtonColors();
            } else if (ctx.session.is_evaluating()) {
                ImGui::TextWrapped("当前正在执行手动评估，确定要取消评估并退出吗？");
                ImGui::Spacing();
                ImGui::Separator();
                ImGui::Spacing();

                const float b_cancel_w = std::max(96.0f * dpi, ImGui::CalcTextSize("继续等待").x + style.FramePadding.x * 2.2f);
                const float b_ok_w = std::max(132.0f * dpi, ImGui::CalcTextSize("取消评估并退出").x + style.FramePadding.x * 2.2f);
                const float total_w = b_cancel_w + style.ItemSpacing.x + b_ok_w;
                ImGui::SetCursorPosX(ImGui::GetCursorPosX() + std::max(0.0f, ImGui::GetContentRegionAvail().x - total_w));
                if (ImGui::Button("继续等待##CloseEvalWait", ImVec2(b_cancel_w, 0.0f)) || ImGui::IsKeyPressed(ImGuiKey_Escape)) {
                    ImGui::CloseCurrentPopup();
                }
                if (ImGui::IsItemHovered())
                    ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
                ImGui::SameLine();
                theme::pushDangerButtonColors();
                if (ImGui::Button("取消评估并退出##CloseEvalAbort", ImVec2(b_ok_w, 0.0f))) {
                    ctx.session.cancel_manual_eval();
                    ctx.closing_after_stop = true;
                }
                if (ImGui::IsItemHovered())
                    ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
                theme::popButtonColors();
            } else if (ctx.isMeshing()) {
                ImGui::TextWrapped("当前正在后台生成 Mesh / OSGB，确定要取消任务并安全退出吗？");
                ImGui::Spacing();
                ImGui::Separator();
                ImGui::Spacing();

                const float b_cancel_w = std::max(96.0f * dpi, ImGui::CalcTextSize("继续等待").x + style.FramePadding.x * 2.2f);
                const float b_ok_w = std::max(120.0f * dpi, ImGui::CalcTextSize("取消并退出").x + style.FramePadding.x * 2.2f);
                const float total_w = b_cancel_w + style.ItemSpacing.x + b_ok_w;
                ImGui::SetCursorPosX(ImGui::GetCursorPosX() + std::max(0.0f, ImGui::GetContentRegionAvail().x - total_w));
                if (ImGui::Button("继续等待##CloseMeshWait", ImVec2(b_cancel_w, 0.0f)) || ImGui::IsKeyPressed(ImGuiKey_Escape)) {
                    ImGui::CloseCurrentPopup();
                }
                if (ImGui::IsItemHovered())
                    ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
                ImGui::SameLine();
                theme::pushDangerButtonColors();
                if (ImGui::Button("取消并退出##CloseMeshAbort", ImVec2(b_ok_w, 0.0f))) {
#ifdef GSPLAT_ENABLE_MESH
                    ctx.mesh_flow.requestCancel();
#endif
                    ctx.closing_after_stop = true;
                }
                if (ImGui::IsItemHovered())
                    ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
                theme::popButtonColors();
            } else if (ctx.session.isExporting()) {
                ImGui::TextWrapped("当前正在导出模型文件，强行退出可能导致导出文件不完整。确定要中止并退出吗？");
                ImGui::Spacing();
                ImGui::Separator();
                ImGui::Spacing();

                const float b_cancel_w = std::max(96.0f * dpi, ImGui::CalcTextSize("继续等待").x + style.FramePadding.x * 2.2f);
                const float b_ok_w = std::max(120.0f * dpi, ImGui::CalcTextSize("中止并退出").x + style.FramePadding.x * 2.2f);
                const float total_w = b_cancel_w + style.ItemSpacing.x + b_ok_w;
                ImGui::SetCursorPosX(ImGui::GetCursorPosX() + std::max(0.0f, ImGui::GetContentRegionAvail().x - total_w));
                if (ImGui::Button("继续等待##CloseExpWait", ImVec2(b_cancel_w, 0.0f)) || ImGui::IsKeyPressed(ImGuiKey_Escape)) {
                    ImGui::CloseCurrentPopup();
                }
                if (ImGui::IsItemHovered())
                    ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
                ImGui::SameLine();
                theme::pushDangerButtonColors();
                if (ImGui::Button("中止并退出##CloseExpAbort", ImVec2(b_ok_w, 0.0f))) {
                    ctx.confirmed_close = true;
                    ImGui::CloseCurrentPopup();
                    ctx.host.requestClose();
                }
                if (ImGui::IsItemHovered())
                    ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
                theme::popButtonColors();
            } else {
                const auto saved_ckpt = ctx.session.last_checkpoint_path();
                if (!saved_ckpt.empty()) {
                    ImGui::TextWrapped(
                        "当前训练结果尚未导出为 PLY / SOG，确定要直接退出吗？\n\n"
                        "提示：检查点已自动保存至：\n%s",
                        geosun::splat::core::path_to_utf8(saved_ckpt).c_str());
                } else {
                    ImGui::TextWrapped("当前训练结果尚未导出，确定要直接退出吗？");
                }
                ImGui::Spacing();
                ImGui::Separator();
                ImGui::Spacing();

                const bool can_export = ctx.session.hasSplats() && !ctx.export_status.active && !ctx.isMeshing();
                const float b_cancel_w = std::max(88.0f * dpi, ImGui::CalcTextSize("取消").x + style.FramePadding.x * 2.2f);
                const float b_exp_w = std::max(100.0f * dpi, ImGui::CalcTextSize("先去导出").x + style.FramePadding.x * 2.2f);
                const float b_ok_w = std::max(104.0f * dpi, ImGui::CalcTextSize("直接退出").x + style.FramePadding.x * 2.2f);
                const float total_w = b_cancel_w + style.ItemSpacing.x +
                                      (can_export ? (b_exp_w + style.ItemSpacing.x) : 0.0f) + b_ok_w;
                ImGui::SetCursorPosX(ImGui::GetCursorPosX() + std::max(0.0f, ImGui::GetContentRegionAvail().x - total_w));

                if (ImGui::Button("取消##CloseUnexpCancel", ImVec2(b_cancel_w, 0.0f)) || ImGui::IsKeyPressed(ImGuiKey_Escape)) {
                    ImGui::CloseCurrentPopup();
                }
                if (ImGui::IsItemHovered())
                    ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);

                bool trigger_export = false;
                if (can_export) {
                    ImGui::SameLine();
                    if (ImGui::Button("先去导出##CloseUnexpExport", ImVec2(b_exp_w, 0.0f))) {
                        trigger_export = true;
                        ImGui::CloseCurrentPopup();
                    }
                    if (ImGui::IsItemHovered())
                        ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
                }

                ImGui::SameLine();
                theme::pushDangerButtonColors();
                if (ImGui::Button("直接退出##CloseUnexpExit", ImVec2(b_ok_w, 0.0f))) {
                    ctx.confirmed_close = true;
                    ImGui::CloseCurrentPopup();
                    ctx.host.requestClose();
                }
                if (ImGui::IsItemHovered())
                    ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
                theme::popButtonColors();

                if (trigger_export) {
                    open_export_modal(ctx, 1);
                }
            }
        }
    }

} // namespace geosun::splat::gui
