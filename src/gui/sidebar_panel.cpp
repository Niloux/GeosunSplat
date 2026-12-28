/* Copyright (c) 2026 Geosun. All rights reserved. */

#include "gui/sidebar_panel.hpp"

#include "core/native_fs.hpp"
#include "core/path_utils.hpp"
#include "gui/app_context.hpp"
#include "gui/export_modal.hpp"
#include "gui/gui_helpers.hpp"
#ifdef GSPLAT_ENABLE_MESH
#include "gui/mesh_modal.hpp"
#endif
#include "gui/start_train_modal.hpp"
#include "gui/telemetry_math.hpp"
#include "gui/theme.hpp"

#include <imgui.h>

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <format>
#include <functional>
#include <string>
#include <vector>

namespace geosun::splat::gui {

    namespace {
        [[nodiscard]] bool isStreamingRadModel(const GuiAppContext& ctx) noexcept {
            if (ctx.session.hasTrainer()) {
                return false;
            }
            const auto* standalone = ctx.session.standaloneSplatPtr();
            return standalone != nullptr &&
                   standalone->lod_tree != nullptr &&
                   standalone->lod_tree->rad_source.valid();
        }

        constexpr const char* kRadExportBlockedTip =
            "流式 .rad 模型仅常驻当前视口 LoD 切片，不支持直接导出 PLY / SOG 或生成 Mesh";

        void triggerManualEval(GuiAppContext& ctx) {
            std::string err;
            if (!ctx.session.request_manual_eval(ctx.run_options.save_eval_summary, err)) {
                ctx.banner_error = err;
            } else {
                ctx.banner_error.clear();
            }
        }

        std::string buildManualEvalTooltip(const GuiAppContext& ctx) {
            const int n_views = ctx.session.manual_eval_view_count();
            const bool eval_all = ctx.session.params().optimization.eval_all;
            std::string tip = eval_all
                                  ? std::format("手动全量评估当前模型（共 {} 个视角）", n_views)
                                  : std::format("手动评估当前模型（{} 个验证视角）", n_views);
            if (ctx.stats.is_roi_cropped || ctx.session.is_model_roi_cropped()) {
                tip += "\n已应用 ROI 裁切，评估当前最终模型";
            }
            if (ctx.run_options.save_eval_summary && !ctx.session.active_output_dir().empty()) {
                tip += "\n完成后自动写入 eval_summary.json";
            }
            return tip;
        }

        void drawPostRunActionRow(GuiAppContext& ctx, float row_w, bool compact) {
            const float dpi = ctx.dpi_scale;
            const float q_gap = ImGui::GetStyle().ItemSpacing.x * 0.65f;
            const auto last_run_dir = ctx.session.active_output_dir();
            const auto saved_ckpt = ctx.session.last_checkpoint_path();
            const bool has_dir = !last_run_dir.empty();
            const bool has_ckpt = !saved_ckpt.empty();
            const bool has_eval = ctx.session.hasTrainer() && ctx.session.manual_eval_view_count() > 0;
            const bool evaluating = ctx.session.is_evaluating();
            const bool exporting = ctx.export_status.active;
            const bool meshing = ctx.isMeshing();

            struct PostBtn {
                int kind = 0; // 0=dir, 1=export, 2=resume, 3=eval, 4=mesh
                const char* label = "";
                const char* short_label = "";
                const char* id = "";
                theme::IconType icon = theme::IconType::Folder;
                bool disabled = false;
            };
            std::vector<PostBtn> btns;
            btns.reserve(5);
            const bool is_streaming_rad = isStreamingRadModel(ctx);
            const bool has_manifest = !ctx.session.activeTilesManifestPath().empty();
            if (has_dir)
                btns.push_back({0, "输出目录", "目录", "##PostOpenOut", theme::IconType::Folder, false});
            btns.push_back({1, "导出", "导出", "##PostExport", theme::IconType::Export,
                            !ctx.session.hasSplats() || is_streaming_rad || exporting || evaluating || meshing});
#ifdef GSPLAT_ENABLE_MESH
            btns.push_back({4, meshing ? "进度" : "Mesh", meshing ? "进度" : "Mesh", "##PostMesh",
                            theme::IconType::Layers,
                            !meshing && ((!ctx.session.hasSplats() || is_streaming_rad) && !has_manifest || exporting || evaluating)});
#endif
            if (has_ckpt)
                btns.push_back({2, "续训", "续训", "##PostResume", theme::IconType::Play, exporting || evaluating || meshing});
            if (has_eval)
                btns.push_back({3, "评估", "评估", "##PostEval", theme::IconType::Chart, exporting || evaluating || meshing});
            if (btns.empty())
                return;

            const float gaps_total = q_gap * static_cast<float>(btns.size() - 1);
            bool use_short = compact;
            if (!use_short) {
                float nat_sum = 0.0f;
                for (const auto& b : btns)
                    nat_sum += theme::iconTextButtonWidth(b.label);
                if (nat_sum + gaps_total > row_w)
                    use_short = true;
            }

            std::vector<float> nat_w(btns.size(), 0.0f);
            float nat_sum = 0.0f;
            for (size_t i = 0; i < btns.size(); ++i) {
                nat_w[i] = theme::iconTextButtonWidth(use_short ? btns[i].short_label : btns[i].label);
                nat_sum += nat_w[i];
            }
            const float usable_w = std::max(40.0f * dpi, row_w - gaps_total);
            std::vector<float> widths(btns.size(), 0.0f);
            if (nat_sum <= usable_w) {
                const float extra = (usable_w - nat_sum) / static_cast<float>(btns.size());
                for (size_t i = 0; i < btns.size(); ++i)
                    widths[i] = nat_w[i] + extra;
            } else {
                const float scale = usable_w / std::max(1.0f, nat_sum);
                for (size_t i = 0; i < btns.size(); ++i)
                    widths[i] = std::max(36.0f * dpi, nat_w[i] * scale);
            }

            for (size_t i = 0; i < btns.size(); ++i) {
                if (i > 0)
                    ImGui::SameLine(0.0f, q_gap);
                const auto& b = btns[i];
                const std::string btn_lbl = std::string(use_short ? b.short_label : b.label) + b.id;
                ImGui::BeginDisabled(b.disabled);
                const bool clicked = theme::iconTextButton(btn_lbl.c_str(), b.icon, ImVec2(widths[i], 0.0f));
                if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort | ImGuiHoveredFlags_AllowWhenDisabled)) {
                    if (b.kind == 0)
                        ImGui::SetTooltip("在资源管理器打开本次训练输出目录");
                    else if (b.kind == 1)
                        ImGui::SetTooltip("导出 PLY / SOG 模型");
                    else if (b.kind == 2)
                        ImGui::SetTooltip("从已保存的 .resume 检查点继续训练");
                    else if (b.kind == 3)
                        ImGui::SetTooltip("%s", buildManualEvalTooltip(ctx).c_str());
                    else if (b.kind == 4)
                        ImGui::SetTooltip("%s", meshing ? "查看 Mesh / OSGB 生成进度或取消任务" : "生成 Mesh / OSGB 网格成果");
                }
                ImGui::EndDisabled();
                if (clicked) {
                    if (b.kind == 0)
                        openDirectoryInExplorer(last_run_dir);
                    else if (b.kind == 1)
                        open_export_modal(ctx, 1);
                    else if (b.kind == 2)
                        open_start_train_modal(ctx, false, saved_ckpt);
                    else if (b.kind == 3)
                        triggerManualEval(ctx);
#ifdef GSPLAT_ENABLE_MESH
                    else if (b.kind == 4)
                        open_mesh_modal(ctx);
#endif
                }
            }
        }

        void drawTrainActionRow(
            GuiAppContext& ctx,
            float row_w,
            bool compact,
            bool& request_reset_modal) {
            const ImGuiStyle& ui_style = ImGui::GetStyle();
            const float dpi = ctx.dpi_scale;
            const auto& st = ctx.stats;
            const auto& exp_st = ctx.export_status;
            const bool running = (st.state == app::SessionState::Training);
            const bool paused = (st.state == app::SessionState::Paused);
            const bool stopping = ctx.session.isStopping();
            const bool evaluating = ctx.session.is_evaluating();
            const bool meshing = ctx.isMeshing();

            const float stop_w = std::max((compact ? 54.0f : 60.0f) * dpi, theme::iconTextButtonWidth("停止"));
            const float rst_w = std::max((compact ? 54.0f : 60.0f) * dpi, theme::iconTextButtonWidth("重置"));
            const float primary_w = std::max(72.0f * dpi, row_w - stop_w - rst_w - ui_style.ItemSpacing.x * 2.0f);

            const bool primary_disabled = (exp_st.active && !running) || evaluating || stopping || meshing;
            ImGui::BeginDisabled(primary_disabled);
            if (running)
                theme::pushRestrainedCtaColors();
            else
                theme::pushPrimaryButtonColors();
            const char* primary_lbl = running ? "暂停训练" : (paused ? "继续训练" : "开始训练");
            const auto primary_icon = running ? theme::IconType::Pause : theme::IconType::Play;
            if (theme::iconTextButton(primary_lbl, primary_icon, ImVec2(primary_w, 0.0f))) {
                if (running || paused)
                    ctx.session.pauseTraining();
                else
                    ctx.startTraining();
            }
            if (running)
                theme::popRestrainedCtaColors();
            else
                theme::popButtonColors();
            ImGui::EndDisabled();

            ImGui::SameLine();
            ImGui::BeginDisabled((!running && !paused) || stopping || meshing);
            ImGui::PushStyleColor(ImGuiCol_ButtonHovered, theme::colors::kDanger);
            ImGui::PushStyleColor(ImGuiCol_ButtonActive, theme::colors::kDangerActive);
            if (theme::iconTextButton("停止", theme::IconType::Stop, ImVec2(stop_w, 0.0f))) {
                ctx.session.requestStopTraining();
            }
            ImGui::PopStyleColor(2);
            if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayNormal)) {
                ImGui::SetTooltip("停止训练 (保留当前模型以便查看或导出)");
            }
            ImGui::EndDisabled();

            ImGui::SameLine();
            const bool can_reset =
                !exp_st.active && !evaluating && !stopping && !meshing &&
                (ctx.session.hasTrainer() || ctx.session.hasRenderableContent());
            ImGui::BeginDisabled(!can_reset);
            if (theme::iconTextButton("重置", theme::IconType::Reset, ImVec2(rst_w, 0.0f))) {
                if (running || paused || st.iteration > 0)
                    request_reset_modal = true;
                else
                    ctx.resetTraining();
            }
            if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayNormal)) {
                ImGui::SetTooltip("重置训练状态");
            }
            ImGui::EndDisabled();
        }

        void drawInlineFinalizingRow(
            const std::string& text,
            float dpi,
            bool show_cancel = false,
            const std::function<void()>& on_cancel = {}) {
            const float spin_r = 5.2f * dpi;
            const float spin_slot = spin_r * 2.0f + 7.0f * dpi;
            ImGui::PushFont(nullptr, theme::kFontSizeSmall);
            const float lh = ImGui::GetTextLineHeight();
            const float cancel_sz = show_cancel ? std::max(18.0f * dpi, lh + 4.0f * dpi) : 0.0f;
            const float cancel_reserve = show_cancel ? (cancel_sz + 6.0f * dpi) : 0.0f;
            const float row_w = ImGui::GetContentRegionAvail().x;
            const float start_x = ImGui::GetCursorPosX();
            const float start_y = ImGui::GetCursorPosY();
            const ImVec2 p0 = ImGui::GetCursorScreenPos();
            theme::drawSpinner(
                ImGui::GetWindowDrawList(),
                ImVec2(p0.x + spin_r + 1.0f * dpi, p0.y + lh * 0.5f),
                spin_r, std::max(1.5f, 1.6f * dpi), ImGui::GetTime(),
                theme::colors::u32(theme::colors::kAccentHover));
            ImGui::SetCursorPosX(start_x + spin_slot);
            if (show_cancel)
                ImGui::PushTextWrapPos(start_x + std::max(spin_slot + 40.0f * dpi, row_w - cancel_reserve));
            ImGui::PushStyleColor(ImGuiCol_Text, theme::colors::kAccentHover);
            ImGui::TextWrapped("%s", text.c_str());
            ImGui::PopStyleColor();
            if (show_cancel) {
                ImGui::PopTextWrapPos();
                const float after_text_y = ImGui::GetCursorPosY();
                ImGui::SetCursorPos(ImVec2(
                    start_x + std::max(spin_slot, row_w - cancel_sz),
                    start_y + std::max(0.0f, (lh - cancel_sz) * 0.5f)));
                if (theme::ghostIconButton("##CancelEvalBtn", theme::IconType::Close, "取消当前手动评估", false, cancel_sz)) {
                    if (on_cancel)
                        on_cancel();
                }
                ImGui::SetCursorPos(ImVec2(start_x, std::max(after_text_y, start_y + cancel_sz)));
            }
            ImGui::PopFont();
        }

        void buildMilestoneTicks(
            const geosun::splat::core::param::OptimizationParameters& opt,
            int cur_iter,
            int total_it,
            std::vector<theme::MilestoneTick>& ticks,
            std::vector<std::string>& tick_labels) {
            ticks.clear();
            tick_labels.clear();
            tick_labels.reserve(4);
            auto add_tick = [&](int iter_val, const char* name) {
                if (iter_val > 0 && iter_val < total_it) {
                    tick_labels.push_back(std::format("{} (Iter {})", name, iter_val));
                    ticks.push_back(theme::MilestoneTick{
                        static_cast<float>(iter_val) / static_cast<float>(total_it),
                        tick_labels.back().c_str(),
                        cur_iter >= iter_val && cur_iter > 0,
                    });
                }
            };
            if (opt.sb_lobes > 0)
                add_tick(opt.sb_start_iter, "SB 解锁");
            if (opt.use_exposure_correction)
                add_tick(opt.exposure_correction_grid_start_iter, "曝光网格");
            add_tick(static_cast<int>(opt.grow_until_iter), "停生长");
            add_tick(static_cast<int>(opt.stop_refine), "停致密");
        }

#ifdef GSPLAT_ENABLE_MESH
        void drawMeshRenderControls(GuiAppContext& ctx, const MeshAssetInfo& minfo, const char* id_prefix) {
            const float avail_w = ImGui::GetContentRegionAvail().x;
            const bool is_osgb = (minfo.kind == MeshAssetKind::Osgb);
            constexpr const char* kMeshModes3[] = {"纹理", "白模", "法线"};
            constexpr const char* kMeshModes4[] = {"纹理", "白模", "法线", "LOD"};
            const int m_count = is_osgb ? 4 : 3;
            int mdm = static_cast<int>(ctx.mesh_render_settings.display_mode);
            if (mdm >= m_count)
                mdm = 0;
            const std::string seg_id = std::format("##{}DispSeg", id_prefix);
            if (theme::segmentedToggle(seg_id.c_str(), is_osgb ? kMeshModes4 : kMeshModes3, m_count, &mdm,
                                       0.0f, nullptr, nullptr, avail_w)) {
                ctx.mesh_render_settings.display_mode = static_cast<MeshDisplayMode>(mdm);
                ctx.nav.markDirty();
            }
            ImGui::Spacing();
            const std::string tbl_id = std::format("##{}CtrlTbl", id_prefix);
            if (ImGui::BeginTable(tbl_id.c_str(), 2, ImGuiTableFlags_SizingStretchProp)) {
                ImGui::TableSetupColumn("L", ImGuiTableColumnFlags_WidthStretch, 0.48f);
                ImGui::TableSetupColumn("C", ImGuiTableColumnFlags_WidthStretch, 0.52f);

                ImGui::TableNextRow();
                ImGui::TableNextColumn();
                ImGui::AlignTextToFramePadding();
                ImGui::TextColored(theme::colors::kTextSecondary, "线框叠加");
                ImGui::TableNextColumn();
                if (theme::toggleSwitch(std::format("##{}Wire", id_prefix).c_str(),
                                        &ctx.mesh_render_settings.wireframe_overlay)) {
                    ctx.nav.markDirty();
                }

                ImGui::TableNextRow();
                ImGui::TableNextColumn();
                ImGui::AlignTextToFramePadding();
                ImGui::TextColored(theme::colors::kTextSecondary, "背面剔除");
                ImGui::TableNextColumn();
                if (theme::toggleSwitch(std::format("##{}Cull", id_prefix).c_str(),
                                        &ctx.mesh_render_settings.backface_culling)) {
                    ctx.nav.markDirty();
                }

                if (is_osgb) {
                    ImGui::TableNextRow();
                    ImGui::TableNextColumn();
                    ImGui::AlignTextToFramePadding();
                    ImGui::TextColored(theme::colors::kTextSecondary, "LOD 精细度");
                    ImGui::TableNextColumn();
                    ImGui::SetNextItemWidth(-FLT_MIN);
                    if (ImGui::SliderFloat(std::format("##{}LodBias", id_prefix).c_str(),
                                           &ctx.mesh_render_settings.lod_bias, 0.5f, 2.0f, "%.2fx")) {
                        ctx.nav.markDirty();
                    }

                    ImGui::TableNextRow();
                    ImGui::TableNextColumn();
                    ImGui::AlignTextToFramePadding();
                    ImGui::TextColored(theme::colors::kTextSecondary, "锁定当前 LOD");
                    ImGui::TableNextColumn();
                    if (theme::toggleSwitch(std::format("##{}LodFreeze", id_prefix).c_str(),
                                            &ctx.mesh_render_settings.lod_freeze)) {
                        ctx.nav.markDirty();
                    }
                }
                ImGui::EndTable();
            }
        }

        void drawCoexistingMeshSection(GuiAppContext& ctx, const char* id_prefix) {
            if (!ctx.session.hasRenderableContent() || !ctx.mesh_viewer.hasContent())
                return;
            const std::string sec_id = std::format("##{}MeshOverlaySec", id_prefix);
            if (!theme::collapsingSection(sec_id.c_str(), "对比网格图层", true, false, 0, true))
                return;

            const auto minfo = ctx.mesh_viewer.info();
            const float avail_w = ImGui::GetContentRegionAvail().x;
            const float dpi = ctx.dpi_scale;
            const char* fmt_badge = (minfo.kind == MeshAssetKind::Osgb) ? "OSGB" : "PLY";
            const std::string name_elided = theme::elideMiddleUtf8(
                minfo.display_name, std::max(60.0f * dpi, avail_w - 58.0f * dpi), 0.65f);
            ImGui::AlignTextToFramePadding();
            ImGui::TextUnformatted(name_elided.c_str());
            if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort) && !minfo.source_path.empty()) {
                ImGui::SetTooltip("%s", core::path_to_utf8(minfo.source_path).c_str());
            }
            ImGui::SameLine(std::max(ImGui::GetCursorPosX() + 6.0f * dpi,
                                     ImGui::GetWindowContentRegionMax().x - 46.0f * dpi));
            theme::statusBadge(fmt_badge, theme::colors::kInfo);

            ImGui::PushFont(nullptr, theme::kFontSizeSmall);
            const double gpu_mb = static_cast<double>(minfo.gpu_bytes) / (1024.0 * 1024.0);
            if (minfo.kind == MeshAssetKind::Osgb) {
                ImGui::TextColored(theme::colors::kTextMuted, "%s 三角面 · 瓦片 %zu/%zu · %.1f MB",
                                   theme::formatCount(static_cast<int64_t>(minfo.triangle_count)).c_str(),
                                   minfo.drawn_tiles, minfo.resident_tiles, gpu_mb);
            } else {
                ImGui::TextColored(theme::colors::kTextMuted, "%s 三角面 · %.1f MB",
                                   theme::formatCount(static_cast<int64_t>(minfo.triangle_count)).c_str(),
                                   gpu_mb);
            }
            if (ctx.isDatasetScene() && minfo.srs_origin.has_value() && ctx.session.scenePtr() != nullptr) {
                const glm::vec3 scene_origin_f = ctx.session.scenePtr()->getTrainingDataOrigin();
                const glm::dvec3 scene_origin(scene_origin_f.x, scene_origin_f.y, scene_origin_f.z);
                const double delta = glm::length(*minfo.srs_origin - scene_origin);
                const double tol = std::max(0.05, 1e-6 * glm::length(scene_origin));
                if (delta > tol) {
                    ImGui::Spacing();
                    ImGui::PushStyleColor(ImGuiCol_Text, theme::colors::kWarning);
                    ImGui::TextWrapped(
                        "提示：OSGB SRSOrigin (%.2f, %.2f, %.2f) 与当前数据集原点 (%.2f, %.2f, %.2f) 存在偏移 (Δ=%.2f m)，已按零偏移叠加。",
                        minfo.srs_origin->x, minfo.srs_origin->y, minfo.srs_origin->z,
                        scene_origin.x, scene_origin.y, scene_origin.z, delta);
                    ImGui::PopStyleColor();
                }
            }
            ImGui::PopFont();

            ImGui::Spacing();
            const float gap = ImGui::GetStyle().ItemSpacing.x;
            const float unload_w = std::max(76.0f * dpi, ImGui::CalcTextSize("卸载图层").x + ImGui::GetStyle().FramePadding.x * 1.6f);
            const float switch_w = std::max(90.0f * dpi, avail_w - unload_w - gap);
            const char* switch_lbl = (ctx.viewport_source == GuiAppContext::ViewportSource::Mesh)
                                         ? "切回高斯 (M)"
                                         : "切到网格 (M)";
            if (ImGui::Button(std::format("{}##{}ToggleMesh", switch_lbl, id_prefix).c_str(), ImVec2(switch_w, 0.0f))) {
                ctx.viewport_source = (ctx.viewport_source == GuiAppContext::ViewportSource::Mesh)
                                          ? GuiAppContext::ViewportSource::Splat
                                          : GuiAppContext::ViewportSource::Mesh;
                ctx.nav_render_pending = true;
                ctx.nav.markDirty();
            }
            if (ImGui::IsItemHovered())
                ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
            ImGui::SameLine(0.0f, gap);
            if (ImGui::Button(std::format("卸载图层##{}UnloadMesh", id_prefix).c_str(), ImVec2(unload_w, 0.0f))) {
                ctx.unloadMeshViewer();
            }
            if (ImGui::IsItemHovered())
                ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
        }

        void drawStudioMeshInspector(GuiAppContext& ctx) {
            const ImGuiStyle& style = ImGui::GetStyle();
            const float dpi = ctx.dpi_scale;
            const auto minfo = ctx.mesh_viewer.info();
            const bool is_osgb = (minfo.kind == MeshAssetKind::Osgb);
            const float bottom_h = ImGui::GetFrameHeight() * 2.0f + style.ItemSpacing.y * 5.0f + 3.0f * dpi;
            const float scroll_h = std::max(100.0f, ImGui::GetContentRegionAvail().y - bottom_h);

            ImGui::BeginChild("##StudioMeshScroll", ImVec2(-1.0f, scroll_h), ImGuiChildFlags_None);
            {
                if (ctx.fonts.ui_semibold)
                    ImGui::PushFont(ctx.fonts.ui_semibold, theme::kFontSizeBody);
                ImGui::AlignTextToFramePadding();
                ImGui::TextUnformatted("网格 / OSGB 检视");
                if (ctx.fonts.ui_semibold)
                    ImGui::PopFont();
                if (minfo.kind != MeshAssetKind::None) {
                    const char* badge = is_osgb ? "OSGB" : "PLY";
                    ImGui::SameLine(std::max(ImGui::GetCursorPosX() + 6.0f * dpi,
                                             ImGui::GetWindowContentRegionMax().x - 48.0f * dpi));
                    theme::statusBadge(badge, theme::colors::kInfo);
                }

                const float avail_w = ImGui::GetContentRegionAvail().x;
                const std::string src_utf8 = core::path_to_utf8(minfo.source_path);
                if (!src_utf8.empty()) {
                    ImGui::TextColored(theme::colors::kTextSecondary, "%s",
                                       theme::elideMiddleUtf8(src_utf8, avail_w, 0.55f).c_str());
                    if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) {
                        ImGui::SetTooltip("%s", src_utf8.c_str());
                    }
                } else if (minfo.loading) {
                    ImGui::TextColored(theme::colors::kTextMuted, "正在加载…");
                }

                ImGui::Spacing();
                const float kpi_gap = style.ItemSpacing.x * 0.75f;
                const float tile_w = (avail_w - kpi_gap) * 0.5f;
                const std::string tri_s = theme::formatCount(static_cast<int64_t>(minfo.triangle_count));
                const std::string gpu_s = std::format("{:.1f} MB",
                                                      static_cast<double>(minfo.gpu_bytes) / (1024.0 * 1024.0));
                theme::kpiTile("三角面数", tri_s.c_str(), ctx.fonts.mono, theme::colors::kTextPrimary, tile_w);
                ImGui::SameLine(0.0f, kpi_gap);
                theme::kpiTile("显存占用", gpu_s.c_str(), ctx.fonts.mono, theme::colors::kInfo, tile_w);

                if (minfo.kind == MeshAssetKind::Ply) {
                    ImGui::Spacing();
                    if (ImGui::BeginTable("##TblPlyMeta", 2, ImGuiTableFlags_SizingStretchProp)) {
                        ImGui::TableSetupColumn("L", ImGuiTableColumnFlags_WidthStretch, 0.44f);
                        ImGui::TableSetupColumn("V", ImGuiTableColumnFlags_WidthStretch, 0.56f);
                        ImGui::TableNextRow();
                        ImGui::TableNextColumn();
                        ImGui::TextColored(theme::colors::kTextMuted, "顶点数");
                        ImGui::TableNextColumn();
                        if (ctx.fonts.mono)
                            ImGui::PushFont(ctx.fonts.mono, theme::kFontSizeSmall);
                        ImGui::TextUnformatted(theme::formatCount(static_cast<int64_t>(minfo.vertex_count)).c_str());
                        if (ctx.fonts.mono)
                            ImGui::PopFont();
                        ImGui::EndTable();
                    }
                } else if (is_osgb) {
                    ImGui::Spacing();
                    if (ImGui::BeginTable("##TblOsgbStats", 2, ImGuiTableFlags_SizingStretchProp)) {
                        ImGui::TableSetupColumn("L", ImGuiTableColumnFlags_WidthStretch, 0.44f);
                        ImGui::TableSetupColumn("V", ImGuiTableColumnFlags_WidthStretch, 0.56f);
                        auto kv = [&](const char* lbl, const std::string& val, const ImVec4& col = theme::colors::kTextPrimary) {
                            ImGui::TableNextRow();
                            ImGui::TableNextColumn();
                            ImGui::TextColored(theme::colors::kTextMuted, "%s", lbl);
                            ImGui::TableNextColumn();
                            if (ctx.fonts.mono)
                                ImGui::PushFont(ctx.fonts.mono, theme::kFontSizeSmall);
                            ImGui::TextColored(col, "%s", val.c_str());
                            if (ctx.fonts.mono)
                                ImGui::PopFont();
                        };
                        kv("已知 / 常驻", std::format("{} / {}", minfo.known_tiles, minfo.resident_tiles));
                        kv("绘制 / 队列", std::format("{} / {}", minfo.drawn_tiles, minfo.queued_tiles));
                        if (minfo.failed_tiles > 0) {
                            kv("失败瓦片", std::format("{}", minfo.failed_tiles), theme::colors::kDanger);
                        }
                        if (minfo.vram_budget_bytes > 0) {
                            kv("显存预算", std::format("{:.0f} MB",
                                                       static_cast<double>(minfo.vram_budget_bytes) / (1024.0 * 1024.0)));
                        }
                        if (!minfo.srs.empty()) {
                            kv("SRS", minfo.srs);
                        }
                        if (minfo.srs_origin.has_value()) {
                            kv("SRSOrigin", std::format("{:.2f}, {:.2f}, {:.2f}",
                                                        minfo.srs_origin->x, minfo.srs_origin->y, minfo.srs_origin->z));
                        }
                        ImGui::EndTable();
                    }
                }

                ImGui::Spacing();
                ImGui::Separator();
                ImGui::Spacing();

                if (ctx.fonts.ui_semibold)
                    ImGui::PushFont(ctx.fonts.ui_semibold, theme::kFontSizeBody);
                ImGui::TextUnformatted("显示与渲染");
                if (ctx.fonts.ui_semibold)
                    ImGui::PopFont();
                ImGui::Spacing();

                drawMeshRenderControls(ctx, minfo, "InspMesh");

                ImGui::Spacing();
                ImGui::Separator();
                ImGui::Spacing();
                if (ImGui::BeginTable("##TblMeshHud", 2, ImGuiTableFlags_SizingStretchProp)) {
                    ImGui::TableSetupColumn("L", ImGuiTableColumnFlags_WidthStretch, 0.48f);
                    ImGui::TableSetupColumn("C", ImGuiTableColumnFlags_WidthStretch, 0.52f);
                    ImGui::TableNextRow();
                    ImGui::TableNextColumn();
                    ImGui::AlignTextToFramePadding();
                    ImGui::TextColored(theme::colors::kTextSecondary, "3D 坐标轴导航球");
                    ImGui::TableNextColumn();
                    theme::toggleSwitch("##InspMeshGizmo", &ctx.show_gizmo);
                    ImGui::TableNextRow();
                    ImGui::TableNextColumn();
                    ImGui::AlignTextToFramePadding();
                    ImGui::TextColored(theme::colors::kTextSecondary, "视口性能 HUD");
                    ImGui::TableNextColumn();
                    theme::toggleSwitch("##InspMeshHud", &ctx.show_hud);
                    ImGui::EndTable();
                }
            }
            ImGui::EndChild();

            ImGui::Separator();
            ImGui::Spacing();
            const float avail_w = ImGui::GetContentRegionAvail().x;
            const float gap = style.ItemSpacing.x;
            const float half_w = (avail_w - gap) * 0.5f;
            ImGui::BeginDisabled(!ctx.mesh_viewer.renderer().valid());
            if (theme::iconTextButton("保存截图 (.png)##MeshShot", theme::IconType::Camera, ImVec2(avail_w, 0.0f))) {
                if (auto dst = D3D11Host::pickSaveFile(
                        ctx.host.hwnd(), L"保存当前视口截图", L"PNG 图像 (*.png)", L"*.png", L"png", L"screenshot.png");
                    !dst.empty()) {
                    std::string err;
                    if (ctx.mesh_viewer.saveScreenshotPng(dst, err)) {
                        ctx.showToast("已保存截图: " + core::path_to_utf8(dst.filename()),
                                      ImGui::GetTime(), ToastLevel::Success, dst.parent_path());
                    } else {
                        ctx.banner_error = err;
                        ctx.showToast(err, ImGui::GetTime(), ToastLevel::Error);
                    }
                }
            }
            ImGui::EndDisabled();

            std::error_code ec;
            const std::filesystem::path open_dir =
                core::native_fs::is_directory(minfo.source_path, ec) ? minfo.source_path : minfo.source_path.parent_path();
            ImGui::BeginDisabled(open_dir.empty());
            if (theme::iconTextButton("打开目录##MeshOpenDir", theme::IconType::Folder, ImVec2(half_w, 0.0f))) {
                openDirectoryInExplorer(open_dir);
            }
            ImGui::EndDisabled();
            ImGui::SameLine(0.0f, gap);
            if (theme::iconTextButton("关闭网格##MeshCloseBtn", theme::IconType::Close, ImVec2(half_w, 0.0f))) {
                ctx.unloadMeshViewer();
            }
        }
#endif

        void drawStudioDatasetInspector(GuiAppContext& ctx, bool& request_reset_modal) {
            const ImGuiStyle& style = ImGui::GetStyle();
            const float dpi = ctx.dpi_scale;
            const auto& st = ctx.stats;
            const auto& load_st = ctx.loading_status;
            auto& params = ctx.session.params();
            auto& opt = params.optimization;
            auto& ds = params.dataset;
            const auto& def_opt = ctx.policy_defaults.optimization;
            const auto& def_ds = ctx.policy_defaults.dataset;
            const bool evaluating = ctx.session.is_evaluating();
            const bool lock_core = (st.state == app::SessionState::Training ||
                                    st.state == app::SessionState::Paused ||
                                    load_st.active || evaluating);
            const bool running = (st.state == app::SessionState::Training);
            const bool paused = (st.state == app::SessionState::Paused);
            const auto timing = app::computeTrainingTiming(st);

            const auto last_run_dir = ctx.session.active_output_dir();
            const auto saved_ckpt = ctx.session.last_checkpoint_path();
            const bool show_post_actions =
                (st.state == app::SessionState::Completed || st.state == app::SessionState::Stopped) &&
                (!last_run_dir.empty() || ctx.session.hasSplats() || !saved_ckpt.empty() || ctx.session.hasTrainer());
            const bool show_paused_eval = paused && ctx.session.hasTrainer() && ctx.session.manual_eval_view_count() > 0;
            const bool show_finalizing = !st.finalizing_stage.empty();
            const bool show_eval_cancel = show_finalizing && evaluating;
            const bool has_progress =
                (st.iteration > 0 || running || paused || st.elapsed_seconds > 0.0 || st.last_eval.has_value());

            const float footer_pad_x = 14.0f * dpi;
            const float footer_pad_top = 11.0f * dpi;
            const float footer_pad_bot = 12.0f * dpi;
            const float panel_w = std::max(160.0f * dpi, ImGui::GetContentRegionAvail().x);
            const float footer_inner_w = std::max(100.0f * dpi, panel_w - footer_pad_x * 2.0f);

            const float body_lh = ImGui::GetTextLineHeight();
            const float frame_h = ImGui::GetFrameHeight();
            const ImVec2 base_item_spacing = style.ItemSpacing;

            ImGui::PushFont(nullptr, theme::kFontSizeSmall);
            const float small_lh = ImGui::GetTextLineHeight();
            const float mono_small_delta =
                ctx.fonts.mono ? theme::fontBaselineDelta(ctx.fonts.mono, theme::kFontSizeSmall) : 0.0f;
            float fin_text_h = 0.0f;
            if (show_finalizing) {
                const float spin_slot = (5.2f * 2.0f + 7.0f) * dpi;
                const float cancel_sz = show_eval_cancel ? std::max(18.0f * dpi, small_lh + 4.0f * dpi) : 0.0f;
                const float cancel_reserve = show_eval_cancel ? (cancel_sz + 6.0f * dpi) : 0.0f;
                const float wrap_w = std::max(40.0f * dpi, footer_inner_w - spin_slot - cancel_reserve);
                fin_text_h = std::max(std::max(small_lh, cancel_sz),
                                      ImGui::CalcTextSize(st.finalizing_stage.c_str(), nullptr, false, wrap_w).y);
            }
            ImGui::PopFont();

            if (ctx.fonts.mono)
                ImGui::PushFont(ctx.fonts.mono, theme::kFontSizeSmall);
            else
                ImGui::PushFont(nullptr, theme::kFontSizeSmall);
            const float mono_small_lh = ImGui::GetTextLineHeight();
            ImGui::PopFont();

            if (ctx.fonts.mono)
                ImGui::PushFont(ctx.fonts.mono, 17.0f);
            else
                ImGui::PushFont(nullptr, 17.0f);
            const float pct_lh = ImGui::GetTextLineHeight();
            ImGui::PopFont();

            const float row1_h = std::max(body_lh, has_progress ? pct_lh : mono_small_lh);
            const float bar_h = 5.5f * dpi + 5.0f * dpi;
            const float part_sub_bar_h = st.is_partitioned ? (4.0f * dpi + 3.5f * dpi + 4.0f * dpi + mono_small_lh) : 0.0f;
            const float kv_row_h = std::max(small_lh, mono_small_lh);
            const float kv_row_gap = 6.0f * dpi;
            const float kv_grid_h = kv_row_h * 2.0f + kv_row_gap;
            const float divider_band_h = 17.0f * dpi;

            float footer_h = footer_pad_top + row1_h + 7.0f * dpi + bar_h + part_sub_bar_h + 11.0f * dpi + frame_h + footer_pad_bot + 2.0f * dpi;
            if (has_progress)
                footer_h += 4.0f * dpi + mono_small_lh + divider_band_h + kv_grid_h;
            if (show_finalizing)
                footer_h += 8.0f * dpi + fin_text_h;
            if (show_post_actions || show_paused_eval)
                footer_h += 7.0f * dpi + frame_h;

            const float scroll_h = std::max(90.0f, ImGui::GetContentRegionAvail().y - footer_h);

            ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, ImVec2(base_item_spacing.x, 0.0f));
            ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(footer_pad_x, 12.0f * dpi));
            ImGui::BeginChild("##StudioDsScroll", ImVec2(-1.0f, scroll_h), ImGuiChildFlags_AlwaysUseWindowPadding);
            ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing, base_item_spacing);
            {
                // 1. Input Scene Summary
                {
                    if (ctx.fonts.ui_semibold)
                        ImGui::PushFont(ctx.fonts.ui_semibold, theme::kFontSizeBody);
                    ImGui::AlignTextToFramePadding();
                    ImGui::TextUnformatted("输入场景");
                    if (ctx.fonts.ui_semibold)
                        ImGui::PopFont();

                    const auto& data_path = ds.data_path;
                    if (!data_path.empty()) {
                        const float btn_sz = ImGui::GetFrameHeight() * 0.85f;
                        ImGui::SameLine(std::max(ImGui::GetCursorPosX() + 8.0f, ImGui::GetWindowContentRegionMax().x - btn_sz));
                        if (theme::ghostIconButton("##StudioOpenDs", theme::IconType::Folder, "在资源管理器打开数据集目录", false, btn_sz)) {
                            openDirectoryInExplorer(data_path);
                        }
                    }

                    const std::string title = ctx.session.sourceTitle();
                    const float box_w = ImGui::GetContentRegionAvail().x;
                    ImGui::TextUnformatted(theme::elideMiddleUtf8(title, box_w, 0.65f).c_str());
                    if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort) && !data_path.empty()) {
                        ImGui::SetTooltip("%s", geosun::splat::core::path_to_utf8(data_path).c_str());
                    }
                    ImGui::PushFont(nullptr, theme::kFontSizeSmall);
                    const int train_cams = ctx.session.trainCameraCount();
                    const int val_cams = ctx.session.valCameraCount();
                    const int total_cams = train_cams + val_cams;
                    std::string meta;
                    if (ctx.run_options.eval_mode == app::EvalMode::Off) {
                        meta = std::format("{} 训练 · 关闭自动评估", total_cams);
                    } else if (opt.eval_all) {
                        meta = std::format("{} 训练 · 全量评估", total_cams);
                    } else {
                        meta = std::format("{} 训练 · {} 验证", train_cams, val_cams);
                    }
                    if (ctx.session.cropboxGeom().has_value())
                        meta += " · ROI";
                    ImGui::TextColored(theme::colors::kTextMuted, "%s", meta.c_str());
                    ImGui::PopFont();
                }

                ImGui::Spacing();
                ImGui::Separator();
                ImGui::Spacing();

                // 1.5 Persistent Output Directory
                {
                    const std::filesystem::path disp_out = ctx.currentOutputDir();
                    std::error_code out_ec;
                    const bool out_exists = !disp_out.empty() && std::filesystem::exists(disp_out, out_ec);

                    if (ctx.fonts.ui_semibold)
                        ImGui::PushFont(ctx.fonts.ui_semibold, theme::kFontSizeBody);
                    ImGui::AlignTextToFramePadding();
                    ImGui::TextUnformatted("输出与留存");
                    if (ctx.fonts.ui_semibold)
                        ImGui::PopFont();

                    const float btn_sz = ImGui::GetFrameHeight() * 0.85f;
                    const float right_group = btn_sz * (out_exists ? 2.0f : 1.0f) + (out_exists ? style.ItemSpacing.x * 0.5f : 0.0f);
                    ImGui::SameLine(std::max(ImGui::GetCursorPosX() + 8.0f, ImGui::GetWindowContentRegionMax().x - right_group));
                    if (out_exists) {
                        if (theme::ghostIconButton("##StudioOpenOut", theme::IconType::Folder, "在资源管理器打开输出目录", false, btn_sz)) {
                            openDirectoryInExplorer(disp_out);
                        }
                        ImGui::SameLine(0.0f, style.ItemSpacing.x * 0.5f);
                    }
                    if (theme::ghostIconButton("##StudioRunOpts", theme::IconType::Sliders, "配置输出路径、自动留存与断点续训", false, btn_sz)) {
                        open_start_train_modal(ctx, true);
                    }

                    const float box_w = ImGui::GetContentRegionAvail().x;
                    const float pick_w = std::max(52.0f * dpi, ImGui::CalcTextSize("选择").x + style.FramePadding.x * 1.4f);
                    const float path_w = std::max(60.0f * dpi, box_w - pick_w - style.ItemSpacing.x);
                    const std::string out_utf8 = geosun::splat::core::path_to_utf8(disp_out);
                    const std::string shown = out_utf8.empty() ? "首次启动时确认" : theme::elideMiddleUtf8(out_utf8, path_w, 0.55f);

                    ImGui::AlignTextToFramePadding();
                    ImGui::TextColored(ctx.output_dir_confirmed_for_scene ? theme::colors::kTextPrimary : theme::colors::kTextSecondary,
                                       "%s", shown.c_str());
                    if (!out_utf8.empty() && ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) {
                        ImGui::SetTooltip("%s", out_utf8.c_str());
                    }

                    ImGui::SameLine(std::max(ImGui::GetCursorPosX() + 4.0f, ImGui::GetWindowContentRegionMax().x - pick_w));
                    ImGui::BeginDisabled(lock_core);
                    if (ImGui::Button("选择##StudioPickOut", ImVec2(pick_w, 0.0f))) {
                        if (auto picked = D3D11Host::pickFolder(ctx.host.hwnd(), L"选择训练输出目录"); !picked.empty()) {
                            ctx.setOutputDir(picked, true);
                        }
                    }
                    if (ImGui::IsItemHovered())
                        ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
                    ImGui::EndDisabled();

                    const auto& rp = ctx.run_options;
                    std::vector<std::string> tags;
                    if (rp.save_log)
                        tags.emplace_back("日志");
                    if (rp.save_config)
                        tags.emplace_back("配置");
                    if (rp.eval_mode != app::EvalMode::Off && rp.save_eval_summary)
                        tags.emplace_back("Eval");
                    if (rp.save_checkpoint) {
                        tags.push_back(rp.checkpoint_every > 0 ? std::format("每{}步检查点", rp.checkpoint_every) : "检查点");
                    }
                    if (rp.auto_export_sog)
                        tags.emplace_back("SOG");
                    if (rp.auto_export_ply)
                        tags.emplace_back("PLY");
                    std::string tag_line = tags.empty() ? "未开启自动留存" : "自动留存: ";
                    for (size_t i = 0; i < tags.size(); ++i) {
                        if (i > 0)
                            tag_line += " · ";
                        tag_line += tags[i];
                    }
                    ImGui::PushFont(nullptr, theme::kFontSizeSmall);
                    ImGui::PushStyleColor(ImGuiCol_Text, theme::colors::kTextMuted);
                    ImGui::TextWrapped("%s", tag_line.c_str());
                    ImGui::PopStyleColor();

                    if (!ctx.resume_ckpt_path.empty() && ctx.resume_ckpt_info.has_value() && ctx.resume_ckpt_info->valid) {
                        ImGui::Spacing();
                        const float clr_sz = ImGui::GetTextLineHeight() + 4.0f * dpi;
                        const std::string res_s = std::format(
                            "续训起点: Iter {} ({})",
                            ctx.resume_ckpt_info->iteration,
                            geosun::splat::core::path_to_utf8(ctx.resume_ckpt_path.filename()));
                        ImGui::TextColored(theme::colors::kAccentHover, "%s",
                                           theme::elideMiddleUtf8(res_s, std::max(60.0f * dpi, box_w - clr_sz - 6.0f * dpi), 0.55f).c_str());
                        if (!lock_core) {
                            ImGui::SameLine(std::max(ImGui::GetCursorPosX() + 4.0f, ImGui::GetWindowContentRegionMax().x - clr_sz));
                            if (theme::ghostIconButton("##StudioClrResume", theme::IconType::Close, "清除续训检查点", false, clr_sz)) {
                                ctx.clearResumeCheckpoint(true);
                            }
                        }
                    }
                    ImGui::PopFont();
                }

                ImGui::Spacing();
                ImGui::Separator();
                ImGui::Spacing();

                // 2. Iterations & Capacity
                ImGui::BeginDisabled(lock_core);
                {
                    if (ctx.fonts.ui_semibold)
                        ImGui::PushFont(ctx.fonts.ui_semibold, theme::kFontSizeBody);
                    ImGui::TextUnformatted("迭代与容量");
                    if (ctx.fonts.ui_semibold)
                        ImGui::PopFont();
                    ImGui::PushFont(nullptr, theme::kFontSizeSmall);
                    const char* ptag = "Policy 自动推导";
                    const float pw = ImGui::CalcTextSize(ptag).x;
                    ImGui::SameLine(std::max(ImGui::GetCursorPosX() + 6.0f, ImGui::GetWindowContentRegionMax().x - pw));
                    ImGui::TextColored(theme::colors::kTextMuted, "%s", ptag);
                    ImGui::PopFont();
                    ImGui::Spacing();

                    if (ImGui::BeginTable("##TblStudioCore", 2, ImGuiTableFlags_SizingStretchProp)) {
                        ImGui::TableSetupColumn("L", ImGuiTableColumnFlags_WidthStretch, 0.46f);
                        ImGui::TableSetupColumn("C", ImGuiTableColumnFlags_WidthStretch, 0.54f);

                        const bool it_mod = (opt.iterations != def_opt.iterations);
                        ImGui::TableNextRow();
                        ImGui::TableNextColumn();
                        ImGui::AlignTextToFramePadding();
                        if (it_mod) {
                            const ImVec2 p = ImGui::GetCursorScreenPos();
                            ImGui::GetWindowDrawList()->AddCircleFilled(
                                ImVec2(p.x + 2.5f * dpi, p.y + ImGui::GetFrameHeight() * 0.5f),
                                2.4f * dpi, theme::colors::u32(theme::colors::kAccent), 10);
                            ImGui::SetCursorPosX(ImGui::GetCursorPosX() + 8.5f * dpi);
                        }
                        ImGui::TextColored(it_mod ? theme::colors::kTextPrimary : theme::colors::kTextSecondary, "总迭代步数");
                        ImGui::TableNextColumn();
                        const float it_rst = (it_mod && !lock_core) ? (ImGui::GetFrameHeight() + style.ItemSpacing.x) : 0.0f;
                        ImGui::SetNextItemWidth(std::max(56.0f, ImGui::GetContentRegionAvail().x - it_rst));
                        int iters = static_cast<int>(std::clamp<size_t>(opt.iterations, 100, 300000));
                        if (ImGui::DragInt("##StudioIters", &iters, 200.0f, 100, 300000)) {
                            ParamsPanel::rescaleSchedule(opt, static_cast<size_t>(std::clamp(iters, 100, 300000)));
                        }
                        if (it_mod && !lock_core) {
                            ImGui::SameLine();
                            if (theme::ghostIconButton("##StudioRstIt", theme::IconType::Reset, "恢复 Policy 步数")) {
                                ParamsPanel::restoreLinkedSchedule(opt, def_opt);
                            }
                        }

                        const bool cap_mod = (opt.max_cap != def_opt.max_cap);
                        ImGui::TableNextRow();
                        ImGui::TableNextColumn();
                        ImGui::AlignTextToFramePadding();
                        if (cap_mod) {
                            const ImVec2 p = ImGui::GetCursorScreenPos();
                            ImGui::GetWindowDrawList()->AddCircleFilled(
                                ImVec2(p.x + 2.5f * dpi, p.y + ImGui::GetFrameHeight() * 0.5f),
                                2.4f * dpi, theme::colors::u32(theme::colors::kAccent), 10);
                            ImGui::SetCursorPosX(ImGui::GetCursorPosX() + 8.5f * dpi);
                        }
                        ImGui::TextColored(cap_mod ? theme::colors::kTextPrimary : theme::colors::kTextSecondary, "高斯容量上限");
                        ImGui::TableNextColumn();
                        const float cap_rst = (cap_mod && !lock_core) ? (ImGui::GetFrameHeight() + style.ItemSpacing.x) : 0.0f;
                        ImGui::SetNextItemWidth(std::max(56.0f, ImGui::GetContentRegionAvail().x - cap_rst));
                        if (ImGui::DragInt("##StudioCap", &opt.max_cap, 25000.0f, 10000, 50000000)) {
                            opt.max_cap = std::clamp(opt.max_cap, 10000, 50000000);
                        }
                        if (cap_mod && !lock_core) {
                            ImGui::SameLine();
                            if (theme::ghostIconButton("##StudioRstCap", theme::IconType::Reset, "恢复 Policy 容量上限")) {
                                opt.max_cap = def_opt.max_cap;
                            }
                        }

                        const bool rf_mod = (ds.resize_factor != def_ds.resize_factor);
                        ImGui::TableNextRow();
                        ImGui::TableNextColumn();
                        ImGui::AlignTextToFramePadding();
                        if (rf_mod) {
                            const ImVec2 p = ImGui::GetCursorScreenPos();
                            ImGui::GetWindowDrawList()->AddCircleFilled(
                                ImVec2(p.x + 2.5f * dpi, p.y + ImGui::GetFrameHeight() * 0.5f),
                                2.4f * dpi, theme::colors::u32(theme::colors::kAccent), 10);
                            ImGui::SetCursorPosX(ImGui::GetCursorPosX() + 8.5f * dpi);
                        }
                        ImGui::TextColored(rf_mod ? theme::colors::kTextPrimary : theme::colors::kTextSecondary, "图像下采样");
                        ImGui::TableNextColumn();
                        const float rf_rst = (rf_mod && !lock_core) ? (ImGui::GetFrameHeight() + style.ItemSpacing.x) : 0.0f;
                        ImGui::SetNextItemWidth(std::max(56.0f, ImGui::GetContentRegionAvail().x - rf_rst));
                        {
                            constexpr const char* kResizeItems[] = {"自动 (按 max_width)", "1x 原图", "2x 半分辨率", "4x 四分之一", "8x 八分之一"};
                            int idx = (ds.resize_factor < 0) ? 0 : (ds.resize_factor <= 1 ? 1 : (ds.resize_factor <= 2 ? 2 : (ds.resize_factor <= 4 ? 3 : 4)));
                            if (theme::combo("##StudioResize", &idx, kResizeItems, 5)) {
                                ds.resize_factor = (idx == 0) ? -1 : (idx == 1 ? 1 : (idx == 2 ? 2 : (idx == 3 ? 4 : 8)));
                            }
                        }
                        if (rf_mod && !lock_core) {
                            ImGui::SameLine();
                            if (theme::ghostIconButton("##StudioRstRf", theme::IconType::Reset, "恢复 Policy 下采样")) {
                                ds.resize_factor = def_ds.resize_factor;
                            }
                        }
                        ImGui::EndTable();
                    }
                }

                ImGui::Spacing();
                ImGui::Separator();
                ImGui::Spacing();

                // 3. 3-State Eval Policy
                {
                    if (ctx.fonts.ui_semibold)
                        ImGui::PushFont(ctx.fonts.ui_semibold, theme::kFontSizeBody);
                    ImGui::TextUnformatted("验证与评估策略");
                    if (ctx.fonts.ui_semibold)
                        ImGui::PopFont();
                    ImGui::Spacing();

                    constexpr const char* kEvalLabels[3] = {"关闭", "阶段评估", "仅终评"};
                    int mode_idx = telemetry::evalModeToUiIndex(ctx.run_options.eval_mode);
                    if (theme::segmentedToggle("##StudioEvalMode", kEvalLabels, 3, &mode_idx, 0.0f,
                                               nullptr, nullptr, ImGui::GetContentRegionAvail().x)) {
                        ctx.run_options.eval_mode = telemetry::evalModeFromUiIndex(mode_idx);
                        ctx.run_options.apply_eval_policy = true;
                        ctx.session.set_eval_policy(ctx.run_options.eval_mode, ctx.run_options.eval_interval);
                        ctx.syncCameraSplitFromParams();
                    }

                    if (ctx.run_options.eval_mode != app::EvalMode::Off) {
                        ImGui::Spacing();
                        if (ImGui::BeginTable("##TblStudioEval", 2, ImGuiTableFlags_SizingStretchProp)) {
                            ImGui::TableSetupColumn("L", ImGuiTableColumnFlags_WidthStretch, 0.46f);
                            ImGui::TableSetupColumn("C", ImGuiTableColumnFlags_WidthStretch, 0.54f);

                            ImGui::TableNextRow();
                            ImGui::TableNextColumn();
                            ImGui::AlignTextToFramePadding();
                            ImGui::TextColored(theme::colors::kTextSecondary, "全量评估");
                            ImGui::TableNextColumn();
                            if (theme::toggleSwitch("##StudioEvalAll", &opt.eval_all)) {
                                ctx.syncCameraSplitFromParams();
                            }

                            if (!opt.eval_all) {
                                ImGui::TableNextRow();
                                ImGui::TableNextColumn();
                                ImGui::AlignTextToFramePadding();
                                ImGui::TextColored(theme::colors::kTextSecondary, "验证留出间隔");
                                ImGui::TableNextColumn();
                                ImGui::SetNextItemWidth(-FLT_MIN);
                                if (ImGui::DragInt("##StudioTestEvery", &ds.test_every, 1.0f, 2, 1000, "每 %d 帧")) {
                                    ds.test_every = std::clamp(ds.test_every, 2, 1000);
                                    ctx.syncCameraSplitFromParams();
                                }
                            }

                            if (ctx.run_options.eval_mode == app::EvalMode::Periodic) {
                                ImGui::TableNextRow();
                                ImGui::TableNextColumn();
                                ImGui::AlignTextToFramePadding();
                                ImGui::TextColored(theme::colors::kTextSecondary, "评估间隔");
                                ImGui::TableNextColumn();
                                ImGui::SetNextItemWidth(-FLT_MIN);
                                if (ImGui::DragInt("##StudioEvalEvery", &ctx.run_options.eval_interval, 250.0f, 100, 500000, "每 %d 步")) {
                                    ctx.run_options.eval_interval = std::clamp(ctx.run_options.eval_interval, 100, 500000);
                                    ctx.run_options.apply_eval_policy = true;
                                    ctx.session.set_eval_policy(ctx.run_options.eval_mode, ctx.run_options.eval_interval);
                                }
                            }
                            ImGui::EndTable();
                        }
                    }
                }
                ImGui::EndDisabled();
                // Compact collapsible Spatial Partition Block List in Studio mode (Lab shows full tab in Outliner)
                if (const auto part_snap = ctx.session.partitionSnapshot();
                    part_snap.has_value() && !part_snap->blocks.empty()) {
                    ImGui::Spacing();
                    ImGui::Separator();
                    ImGui::Spacing();
                    const std::string hdr = std::format(
                        "分块列表 ({}/{})", part_snap->blocks_done, part_snap->blocks_total);
                    ImGui::SetNextItemOpen(!ctx.partition_blocks_collapsed_studio, ImGuiCond_Once);
                    const bool open = ImGui::CollapsingHeader((hdr + "##StudioPartBlocks").c_str());
                    ctx.partition_blocks_collapsed_studio = !open;
                    if (open) {
                        ImGui::AlignTextToFramePadding();
                        ImGui::TextColored(theme::colors::kTextSecondary, "切块时自动跟随当前块");
                        const float sw_w = std::max(16.0f, ImGui::GetFrameHeight() * 0.68f) * 1.85f;
                        ImGui::SameLine(std::max(ImGui::GetCursorPosX() + 6.0f, ImGui::GetWindowContentRegionMax().x - sw_w));
                        theme::toggleSwitch("##StudioFollowBlk", &ctx.follow_active_partition_block);
                        ImGui::Spacing();

                        const float list_h = std::min(168.0f * dpi, std::max(72.0f * dpi,
                                                                             static_cast<float>(part_snap->blocks.size()) * (ImGui::GetTextLineHeightWithSpacing() + 3.0f * dpi) + 10.0f * dpi));
                        ImGui::PushStyleColor(ImGuiCol_ChildBg, theme::colors::kBgCanvas);
                        ImGui::PushStyleVar(ImGuiStyleVar_ChildRounding, 5.0f * dpi);
                        ImGui::BeginChild("##StudioPartList", ImVec2(-1.0f, list_h), ImGuiChildFlags_Borders);
                        {
                            using BStatus = geosun::splat::training::partition::PartitionBlockStatus;
                            for (std::size_t bi = 0; bi < part_snap->blocks.size(); ++bi) {
                                const auto& blk = part_snap->blocks[bi];
                                const int idx = static_cast<int>(bi);
                                const bool sel = (idx == ctx.selected_partition_block_idx);
                                const bool is_active = (idx == part_snap->current_block_index);
                                ImGui::PushID(idx);
                                ImVec4 dot_col = theme::colors::kTextMuted;
                                std::string r_txt;
                                switch (blk.status) {
                                case BStatus::Running:
                                    dot_col = theme::colors::kAccent;
                                    r_txt = std::format("{}/{}", theme::formatCount(blk.current_iter),
                                                        theme::formatCount(std::max(1, blk.planned_iters)));
                                    break;
                                case BStatus::Completed:
                                case BStatus::Resumed:
                                    dot_col = theme::colors::kSuccess;
                                    r_txt = theme::formatCount(static_cast<int64_t>(blk.core_splats_written));
                                    break;
                                case BStatus::SkippedEmpty:
                                    r_txt = "跳过";
                                    break;
                                case BStatus::Failed:
                                    dot_col = theme::colors::kDanger;
                                    r_txt = "失败";
                                    break;
                                default:
                                    r_txt = std::format("{} 图", blk.assigned_cameras);
                                    break;
                                }
                                if (sel) {
                                    ImGui::PushStyleColor(ImGuiCol_Header, theme::colors::kAccentMuted);
                                    ImGui::PushStyleColor(ImGuiCol_HeaderHovered, theme::colors::kAccentMuted);
                                }
                                const std::string row_s = std::format("   {}{}", blk.id, is_active ? " ●" : "");
                                if (ImGui::Selectable(row_s.c_str(), sel, ImGuiSelectableFlags_SpanAllColumns)) {
                                    ctx.selected_partition_block_idx = idx;
                                    ctx.nav.frameBounds(glm::vec3(blk.core_min), glm::vec3(blk.core_max));
                                    ctx.nav.markDirty();
                                }
                                if (sel)
                                    ImGui::PopStyleColor(2);
                                const ImVec2 rmin = ImGui::GetItemRectMin();
                                const ImVec2 rmax = ImGui::GetItemRectMax();
                                const float cy = std::floor((rmin.y + rmax.y) * 0.5f + 0.5f);
                                ImGui::GetWindowDrawList()->AddCircleFilled(
                                    ImVec2(rmin.x + 6.0f * dpi, cy), 2.8f * dpi, theme::colors::u32(dot_col), 10);
                                if (!r_txt.empty()) {
                                    if (ctx.fonts.mono)
                                        ImGui::PushFont(ctx.fonts.mono, theme::kFontSizeSmall);
                                    else
                                        ImGui::PushFont(nullptr, theme::kFontSizeSmall);
                                    const ImVec2 tsz = ImGui::CalcTextSize(r_txt.c_str());
                                    ImGui::GetWindowDrawList()->AddText(
                                        ImVec2(rmax.x - tsz.x - 4.0f * dpi, std::floor((rmin.y + rmax.y - tsz.y) * 0.5f + 0.5f)),
                                        theme::colors::u32(is_active ? theme::colors::kAccentHover : theme::colors::kTextMuted),
                                        r_txt.c_str());
                                    ImGui::PopFont();
                                }
                                ImGui::PopID();
                            }
                        }
                        ImGui::EndChild();
                        ImGui::PopStyleVar();
                        ImGui::PopStyleColor();
                    }
                }
#ifdef GSPLAT_ENABLE_MESH
                ImGui::Spacing();
                drawCoexistingMeshSection(ctx, "StudioDs");
#endif
            }
            ImGui::PopStyleVar();
            ImGui::EndChild();
            ImGui::PopStyleVar();

            // Bottom Studio Training Footer
            const ImVec4 kFooterBg{0.098f, 0.108f, 0.124f, 1.0f};
            ImGui::PushStyleColor(ImGuiCol_ChildBg, kFooterBg);
            ImGui::PushStyleVar(ImGuiStyleVar_ChildRounding, 0.0f);
            ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(footer_pad_x, footer_pad_top));
            ImGui::BeginChild("##StudioTrainFooter", ImVec2(-1.0f, -1.0f),
                              ImGuiChildFlags_AlwaysUseWindowPadding, ImGuiWindowFlags_NoScrollbar);
            {
                ImDrawList* dl = ImGui::GetWindowDrawList();
                const ImVec2 fpos = ImGui::GetWindowPos();
                const ImVec2 fsz = ImGui::GetWindowSize();
                dl->AddLine(ImVec2(fpos.x, fpos.y + 0.5f), ImVec2(fpos.x + fsz.x, fpos.y + 0.5f),
                            theme::colors::u32(theme::colors::kBorderStrong), 1.0f);
                dl->AddLine(ImVec2(fpos.x + 0.5f, fpos.y), ImVec2(fpos.x + 0.5f, fpos.y + fsz.y),
                            theme::colors::u32(theme::colors::kBorderSubtle), 1.0f);

                const float card_w = ImGui::GetContentRegionAvail().x;
                const int total_it = std::max(1, st.total_iterations > 0 ? st.total_iterations : static_cast<int>(opt.iterations));
                const int pct = st.is_partitioned
                                    ? std::clamp(static_cast<int>(std::lround(st.partition_overall_progress * 100.0f)), 0, 100)
                                    : std::clamp(static_cast<int>((static_cast<long long>(st.iteration) * 100LL) / static_cast<long long>(total_it)), 0, 100);

                {
                    const float r1_y = ImGui::GetCursorPosY();
                    ImGui::SetCursorPosY(r1_y + std::floor((row1_h - body_lh) * 0.5f + 0.5f));
                    theme::statusBadge(stateLabel(st.state), stateColor(st.state));
                    const float r1_left_end_x = ImGui::GetItemRectMax().x - ImGui::GetWindowPos().x;

                    if (has_progress) {
                        const std::string pct_s = std::format("{}%", pct);
                        const ImVec4 pct_col = running
                                                   ? theme::colors::kTextPrimary
                                                   : (st.state == app::SessionState::Completed ? theme::colors::kSuccess
                                                                                               : theme::colors::kTextSecondary);
                        if (ctx.fonts.mono)
                            ImGui::PushFont(ctx.fonts.mono, 17.0f);
                        else
                            ImGui::PushFont(nullptr, 17.0f);
                        const float pw = ImGui::CalcTextSize(pct_s.c_str()).x;
                        ImGui::SameLine(std::max(r1_left_end_x + 6.0f * dpi, ImGui::GetWindowContentRegionMax().x - pw));
                        ImGui::SetCursorPosY(r1_y + std::floor((row1_h - pct_lh) * 0.5f + 0.5f));
                        ImGui::TextColored(pct_col, "%s", pct_s.c_str());
                        ImGui::PopFont();
                    } else {
                        const std::string tgt_s = std::format("目标 {} 步", theme::formatCount(total_it));
                        if (ctx.fonts.mono)
                            ImGui::PushFont(ctx.fonts.mono, theme::kFontSizeSmall);
                        else
                            ImGui::PushFont(nullptr, theme::kFontSizeSmall);
                        const float tw = ImGui::CalcTextSize(tgt_s.c_str()).x;
                        ImGui::SameLine(std::max(r1_left_end_x + 6.0f * dpi, ImGui::GetWindowContentRegionMax().x - tw));
                        ImGui::SetCursorPosY(r1_y + std::floor((row1_h - mono_small_lh) * 0.5f + 0.5f));
                        ImGui::TextColored(theme::colors::kTextSecondary, "%s", tgt_s.c_str());
                        ImGui::PopFont();
                    }
                    ImGui::SetCursorPosY(r1_y + row1_h);
                }

                ImGui::Dummy(ImVec2(0.0f, 7.0f * dpi));
                if (st.is_partitioned) {
                    theme::slimProgressBar(std::clamp(st.partition_overall_progress, 0.0f, 1.0f), 5.5f * dpi, running);
                    ImGui::Dummy(ImVec2(0.0f, 4.0f * dpi));
                    const float sub_prog =
                        (st.total_iterations > 0)
                            ? std::clamp(static_cast<float>(st.iteration) / static_cast<float>(st.total_iterations), 0.0f, 1.0f)
                            : 0.0f;
                    theme::slimProgressBar(sub_prog, 3.5f * dpi, running);
                    ImGui::Dummy(ImVec2(0.0f, 4.0f * dpi));
                    if (ctx.fonts.mono)
                        ImGui::PushFont(ctx.fonts.mono, theme::kFontSizeSmall);
                    else
                        ImGui::PushFont(nullptr, theme::kFontSizeSmall);
                    const std::string stage_disp =
                        truncateUtf8ToWidth(st.partition_stage_label.empty() ? "空间分块训练" : st.partition_stage_label, card_w);
                    ImGui::TextColored(theme::colors::kAccentHover, "%s", stage_disp.c_str());
                    ImGui::PopFont();
                } else {
                    const float progress = std::clamp(static_cast<float>(st.iteration) / static_cast<float>(total_it), 0.0f, 1.0f);
                    std::vector<theme::MilestoneTick> ticks;
                    std::vector<std::string> tick_labels;
                    buildMilestoneTicks(opt, st.iteration, total_it, ticks, tick_labels);
                    theme::milestoneProgressBar(progress, 5.5f * dpi, running, ticks.data(), static_cast<int>(ticks.size()), dpi);
                }

                if (has_progress) {
                    ImGui::Dummy(ImVec2(0.0f, 4.0f * dpi));
                    {
                        const float r3_y = ImGui::GetCursorPosY();
                        const std::string step_s = std::format("{} / {} 步", theme::formatCount(st.iteration),
                                                               theme::formatCount(total_it));
                        if (ctx.fonts.mono)
                            ImGui::PushFont(ctx.fonts.mono, theme::kFontSizeSmall);
                        else
                            ImGui::PushFont(nullptr, theme::kFontSizeSmall);
                        ImGui::TextColored(theme::colors::kTextSecondary, "%s", step_s.c_str());
                        const float r3_left_end_x = ImGui::GetItemRectMax().x - ImGui::GetWindowPos().x;

                        std::string spd_s;
                        if (timing.effective_ips > 0.01)
                            spd_s = std::format("{:.1f} it/s", timing.effective_ips);
                        else if (running)
                            spd_s = "热身中...";
                        if (!spd_s.empty()) {
                            const float sw = ImGui::CalcTextSize(spd_s.c_str()).x;
                            ImGui::SameLine(std::max(r3_left_end_x + 6.0f * dpi, ImGui::GetWindowContentRegionMax().x - sw));
                            ImGui::TextColored(theme::colors::kTextMuted, "%s", spd_s.c_str());
                        }
                        ImGui::PopFont();
                        ImGui::SetCursorPosY(r3_y + mono_small_lh);
                    }

                    {
                        const ImVec2 dmin = ImGui::GetCursorScreenPos();
                        const float line_y = std::floor(dmin.y + divider_band_h * 0.5f) + 0.5f;
                        dl->AddLine(ImVec2(dmin.x, line_y), ImVec2(dmin.x + card_w, line_y),
                                    theme::colors::u32(theme::colors::kBorderSubtle), 1.0f);
                        ImGui::Dummy(ImVec2(card_w, divider_band_h));
                    }

                    {
                        const ImVec2 grid_min = ImGui::GetCursorScreenPos();
                        const float mid_x = std::floor(grid_min.x + card_w * 0.5f) + 0.5f;
                        const float col_pad = 10.0f * dpi;
                        const float left_x0 = grid_min.x;
                        const float left_x1 = mid_x - col_pad;
                        const float right_x0 = mid_x + col_pad;
                        const float right_x1 = grid_min.x + card_w;
                        const float row0_y = grid_min.y;
                        const float row1_y = grid_min.y + kv_row_h + kv_row_gap;

                        dl->AddLine(ImVec2(mid_x, grid_min.y + 1.0f * dpi),
                                    ImVec2(mid_x, grid_min.y + kv_grid_h - 1.0f * dpi),
                                    theme::colors::u32(theme::colors::kBorderSubtle), 1.0f);

                        const std::string top_left_val =
                            st.is_partitioned
                                ? (st.partition_blocks_total > 0
                                       ? std::format("{}/{} 块", st.partition_blocks_done, st.partition_blocks_total)
                                       : std::string("规划中"))
                                : (st.last_eval.has_value() ? std::format("{:.2f} dB", st.last_eval->psnr) : "—");
                        const std::string loss_val = (st.iteration > 0 && std::isfinite(st.loss))
                                                         ? std::format("{:.4f}", st.loss)
                                                         : "—";
                        const std::string elapsed_val = formatDuration(st.elapsed_seconds);
                        const auto eff_eta = st.is_partitioned ? st.partition_eta_seconds : timing.eta_seconds;
                        const std::string eta_val = eff_eta.has_value()
                                                        ? formatDuration(*eff_eta)
                                                        : "—";

                        auto drawKvCell = [&](float x0, float x1, float y, const char* lbl, const char* short_lbl,
                                              const std::string& val, const ImVec4& val_col) {
                            const float cell_w = std::max(40.0f, x1 - x0);
                            if (ctx.fonts.mono)
                                ImGui::PushFont(ctx.fonts.mono, theme::kFontSizeSmall);
                            else
                                ImGui::PushFont(nullptr, theme::kFontSizeSmall);
                            const float vw = ImGui::CalcTextSize(val.c_str()).x;
                            ImGui::PopFont();

                            ImGui::PushFont(nullptr, theme::kFontSizeSmall);
                            const char* use_lbl = lbl;
                            float lw = ImGui::CalcTextSize(use_lbl).x;
                            if (short_lbl && lw + vw + 6.0f * dpi > cell_w) {
                                use_lbl = short_lbl;
                                lw = ImGui::CalcTextSize(use_lbl).x;
                            }
                            const float lbl_y = std::floor(y + (kv_row_h - small_lh) * 0.5f + 0.5f);
                            dl->AddText(ImVec2(x0, lbl_y), theme::colors::u32(theme::colors::kTextMuted), use_lbl);
                            ImGui::PopFont();

                            if (ctx.fonts.mono)
                                ImGui::PushFont(ctx.fonts.mono, theme::kFontSizeSmall);
                            else
                                ImGui::PushFont(nullptr, theme::kFontSizeSmall);
                            const float max_val_w = std::max(24.0f, cell_w - lw - 4.0f * dpi);
                            const std::string disp_val = theme::elideMiddleUtf8(val, max_val_w, 0.55f);
                            const float disp_vw = ImGui::CalcTextSize(disp_val.c_str()).x;
                            const float val_y = std::floor(lbl_y + mono_small_delta + 0.5f);
                            dl->AddText(ImVec2(std::max(x0 + lw + 4.0f * dpi, x1 - disp_vw), val_y),
                                        theme::colors::u32(val_col), disp_val.c_str());
                            ImGui::PopFont();
                        };

                        drawKvCell(left_x0, left_x1, row0_y,
                                   st.is_partitioned ? "分块进度" : "Eval PSNR",
                                   st.is_partitioned ? "分块" : "PSNR",
                                   top_left_val,
                                   (st.is_partitioned || st.last_eval.has_value()) ? theme::colors::kInfo : theme::colors::kTextMuted);
                        drawKvCell(left_x0, left_x1, row1_y, "当前 Loss", "Loss", loss_val,
                                   (st.iteration > 0 && std::isfinite(st.loss)) ? theme::colors::kTextPrimary : theme::colors::kTextMuted);
                        drawKvCell(right_x0, right_x1, row0_y, "已运行", nullptr, elapsed_val, theme::colors::kTextPrimary);
                        drawKvCell(right_x0, right_x1, row1_y, "预计剩余", "剩余", eta_val,
                                   (running && eff_eta.has_value()) ? theme::colors::kTextPrimary : theme::colors::kTextMuted);

                        ImGui::Dummy(ImVec2(card_w, kv_grid_h));
                        if (st.last_eval.has_value() && ImGui::IsItemHovered()) {
                            const auto& le = *st.last_eval;
                            std::string tip = std::format("SSIM {:.4f}", le.ssim);
                            if (le.lpips.has_value())
                                tip += std::format("\nLPIPS {:.4f}", *le.lpips);
                            if (le.flip.has_value())
                                tip += std::format("\nFLIP {:.4f}", *le.flip);
                            if (le.depth_absrel.has_value())
                                tip += std::format("\nDepth AbsRel {:.4f}", *le.depth_absrel);
                            if (le.normal_angle_deg.has_value())
                                tip += std::format("\nNormal {:.2f}°", *le.normal_angle_deg);
                            if (st.iteration > 0 && std::isfinite(st.loss))
                                tip += std::format("\n当前 Loss {:.5f}", st.loss);
                            ImGui::SetTooltip("%s", tip.c_str());
                        }
                    }
                }

                if (show_finalizing) {
                    ImGui::Dummy(ImVec2(0.0f, 8.0f * dpi));
                    drawInlineFinalizingRow(st.finalizing_stage, dpi, show_eval_cancel, [&]() {
                        ctx.session.cancel_manual_eval();
                    });
                }

                ImGui::Dummy(ImVec2(0.0f, 11.0f * dpi));
                drawTrainActionRow(ctx, card_w, false, request_reset_modal);

                if (show_paused_eval) {
                    ImGui::Dummy(ImVec2(0.0f, 7.0f * dpi));
                    ImGui::BeginDisabled(evaluating || ctx.export_status.active || ctx.isMeshing() || ctx.session.isTrainerBusyForModelOps());
                    if (theme::iconTextButton("手动评估当前模型##StudioPausedEval", theme::IconType::Chart, ImVec2(card_w, 0.0f))) {
                        triggerManualEval(ctx);
                    }
                    if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort | ImGuiHoveredFlags_AllowWhenDisabled)) {
                        ImGui::SetTooltip("%s", buildManualEvalTooltip(ctx).c_str());
                    }
                    ImGui::EndDisabled();
                } else if (show_post_actions) {
                    ImGui::Dummy(ImVec2(0.0f, 7.0f * dpi));
                    drawPostRunActionRow(ctx, card_w, false);
                }
            }
            ImGui::EndChild();
            ImGui::PopStyleVar(3);
            ImGui::PopStyleColor();
        }

        void drawStudioStandaloneInspector(GuiAppContext& ctx) {
            const ImGuiStyle& style = ImGui::GetStyle();
            const float dpi = ctx.dpi_scale;
            const auto ms = ctx.session.modelSummary();
            const auto& exp_st = ctx.export_status;
            const bool meshing = ctx.isMeshing();
#ifdef GSPLAT_ENABLE_MESH
            const float bottom_h = ImGui::GetFrameHeight() * 3.0f + style.ItemSpacing.y * 7.0f + 3.0f * dpi;
#else
            const float bottom_h = ImGui::GetFrameHeight() * 2.0f + style.ItemSpacing.y * 5.0f + 3.0f * dpi;
#endif
            const float scroll_h = std::max(100.0f, ImGui::GetContentRegionAvail().y - bottom_h);

            ImGui::BeginChild("##StudioPlyScroll", ImVec2(-1.0f, scroll_h), ImGuiChildFlags_None);
            {
                if (ctx.fonts.ui_semibold)
                    ImGui::PushFont(ctx.fonts.ui_semibold, theme::kFontSizeBody);
                ImGui::TextUnformatted("模型概览");
                if (ctx.fonts.ui_semibold)
                    ImGui::PopFont();
                ImGui::Spacing();

                const float avail_w = ImGui::GetContentRegionAvail().x;
                const float kpi_gap = style.ItemSpacing.x * 0.75f;
                const float tile_w = (avail_w - kpi_gap) * 0.5f;
                const std::string cnt_s = theme::formatCount(ms.splat_count);
                const std::string sh_s = ms.is_point_cloud
                                             ? "RGB 点云"
                                             : (ms.sb_lobes > 0 ? std::format("SH{} · SB {}", ms.sh_degree, ms.sb_lobes)
                                                                : std::format("SH{}", ms.sh_degree));
                theme::kpiTile(ms.is_point_cloud ? "点云点数" : "高斯点数", cnt_s.c_str(), ctx.fonts.mono, theme::colors::kTextPrimary, tile_w);
                ImGui::SameLine(0.0f, kpi_gap);
                theme::kpiTile("光照表示", sh_s.c_str(), ctx.fonts.mono, theme::colors::kInfo, tile_w);

                ImGui::Spacing();
                ImGui::Separator();
                ImGui::Spacing();

                bool vp_dirty = false;
                const float prev_vfov = ctx.render_settings.vfov_deg;
                const bool reset_vp = ctx.params_panel.drawViewportParams(
                    ctx.render_settings, ctx.nav, ctx.viewport_bridge, ctx.session,
                    ctx.viewport_bridge.cameras(), ctx.session.hasSplats(), ctx.session.hasPointCloud(),
                    ctx.stats.has_skybox, ctx.stats.has_ppisp, ctx.session.cropboxGeom().has_value(),
                    ctx.show_gizmo, ctx.show_hud, ctx.pause_viewport_during_training, dpi, vp_dirty,
                    false);
                if (reset_vp && ctx.viewport_bridge.usesStandaloneWorldUp(ctx.session)) {
                    ctx.viewport_bridge.resetStandaloneWorldUp(ctx.nav);
                }
                if (std::abs(ctx.render_settings.vfov_deg - prev_vfov) > 1e-4f ||
                    (vp_dirty && ctx.render_settings.lens_mode == ViewportLensMode::Pinhole &&
                     std::abs(ctx.nav.vfovDeg() - ctx.render_settings.vfov_deg) > 1e-4f)) {
                    ctx.nav.setVfovDeg(ctx.render_settings.vfov_deg);
                }
                if (vp_dirty)
                    ctx.nav.markDirty();
#ifdef GSPLAT_ENABLE_MESH
                ImGui::Spacing();
                drawCoexistingMeshSection(ctx, "StudioPly");
#endif
            }
            ImGui::EndChild();

            ImGui::Separator();
            ImGui::Spacing();
            const float avail_w = ImGui::GetContentRegionAvail().x;
            const bool is_streaming_rad = isStreamingRadModel(ctx);
            ImGui::BeginDisabled(!ctx.session.hasSplats() || is_streaming_rad || exp_st.active || meshing);
            theme::pushRestrainedCtaColors();
            if (theme::iconTextButton("转换 / 导出模型 (PLY · SOG)", theme::IconType::Export, ImVec2(avail_w, 0.0f))) {
                open_export_modal(ctx, 0);
            }
            theme::popRestrainedCtaColors();
            if (is_streaming_rad && ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort | ImGuiHoveredFlags_AllowWhenDisabled)) {
                ImGui::SetTooltip("%s", kRadExportBlockedTip);
            }
            ImGui::EndDisabled();
#ifdef GSPLAT_ENABLE_MESH
            ImGui::Spacing();
            const bool has_manifest = !ctx.session.activeTilesManifestPath().empty();
            ImGui::BeginDisabled(!meshing && (((!ctx.session.hasSplats() || is_streaming_rad) && !has_manifest) || exp_st.active));
            if (theme::iconTextButton(meshing ? "查看 Mesh / OSGB 进度…" : "生成 Mesh / OSGB…",
                                      theme::IconType::Layers, ImVec2(avail_w, 0.0f))) {
                open_mesh_modal(ctx);
            }
            if (is_streaming_rad && !has_manifest && !meshing &&
                ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort | ImGuiHoveredFlags_AllowWhenDisabled)) {
                ImGui::SetTooltip("%s（也可在命令面板手动选择 tiles_manifest.json 生成网格）", kRadExportBlockedTip);
            }
            ImGui::EndDisabled();
#endif
            ImGui::Spacing();
#ifdef GSPLAT_ENABLE_MESH
            const bool shot_ready = ctx.isViewingMesh() ? ctx.mesh_viewer.renderer().valid() : ctx.viewport_tex.valid();
#else
            const bool shot_ready = ctx.viewport_tex.valid();
#endif
            ImGui::BeginDisabled(!shot_ready);
            if (theme::iconTextButton("保存当前视口截图 (.png)", theme::IconType::Camera, ImVec2(avail_w, 0.0f))) {
                if (auto dst = D3D11Host::pickSaveFile(
                        ctx.host.hwnd(), L"保存当前视口截图", L"PNG 图像 (*.png)", L"*.png", L"png", L"screenshot.png");
                    !dst.empty()) {
                    std::string err;
#ifdef GSPLAT_ENABLE_MESH
                    const bool shot_ok = ctx.isViewingMesh()
                                             ? ctx.mesh_viewer.saveScreenshotPng(dst, err)
                                             : ctx.viewport_bridge.saveScreenshotPng(ctx.viewport_tex, dst, err);
#else
                    const bool shot_ok = ctx.viewport_bridge.saveScreenshotPng(ctx.viewport_tex, dst, err);
#endif
                    if (shot_ok) {
                        ctx.showToast("已保存截图: " + geosun::splat::core::path_to_utf8(dst.filename()),
                                      ImGui::GetTime(), ToastLevel::Success, dst.parent_path());
                    } else {
                        ctx.banner_error = err;
                    }
                }
            }
            ImGui::EndDisabled();
        }

        void drawLabInspectorWithRail(GuiAppContext& ctx, float body_y, float body_h, float target_right_w, bool& request_reset_modal) {
            const float dpi = ctx.dpi_scale;
            const float rail_w = 38.0f * dpi;
            const float content_w = std::max(160.0f * dpi, target_right_w - rail_w);
            const auto& st = ctx.stats;
            const auto& load_st = ctx.loading_status;
            const bool is_ds = ctx.isDatasetScene();

            const ImGuiStyle& style = ImGui::GetStyle();
            const bool running = (st.state == app::SessionState::Training);
            const bool paused = (st.state == app::SessionState::Paused);
            const bool evaluating = ctx.session.is_evaluating();
            const bool show_finalizing = !st.finalizing_stage.empty();
            const bool show_eval_cancel = show_finalizing && evaluating;
            const auto last_run_dir = ctx.session.active_output_dir();
            const auto saved_ckpt = ctx.session.last_checkpoint_path();
            const bool show_post_actions =
                is_ds && (st.state == app::SessionState::Completed || st.state == app::SessionState::Stopped) &&
                (!last_run_dir.empty() || ctx.session.hasSplats() || !saved_ckpt.empty() || ctx.session.hasTrainer());
            const bool show_paused_eval = is_ds && paused && ctx.session.hasTrainer() && ctx.session.manual_eval_view_count() > 0;
            const bool show_compact_status =
                is_ds && (running || paused || st.state == app::SessionState::Completed ||
                          st.state == app::SessionState::Stopped || show_finalizing);

            ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(11.0f * dpi, 9.0f * dpi));
            ImGui::BeginChild("##LabInspectorBody", ImVec2(content_w, body_h),
                              ImGuiChildFlags_AlwaysUseWindowPadding, ImGuiWindowFlags_NoScrollbar);
            {
                const float inner_w = std::max(100.0f * dpi, ImGui::GetContentRegionAvail().x);
                ImGui::PushFont(nullptr, theme::kFontSizeSmall);
                const float small_lh = ImGui::GetTextLineHeight();
                float fin_text_h = 0.0f;
                if (show_finalizing) {
                    const float spin_slot = (5.2f * 2.0f + 7.0f) * dpi;
                    const float cancel_sz = show_eval_cancel ? std::max(18.0f * dpi, small_lh + 4.0f * dpi) : 0.0f;
                    const float cancel_reserve = show_eval_cancel ? (cancel_sz + 6.0f * dpi) : 0.0f;
                    const float wrap_w = std::max(40.0f * dpi, inner_w - spin_slot - cancel_reserve);
                    fin_text_h = std::max(std::max(small_lh, cancel_sz),
                                          ImGui::CalcTextSize(st.finalizing_stage.c_str(), nullptr, false, wrap_w).y);
                }
                ImGui::PopFont();

                if (ctx.fonts.mono)
                    ImGui::PushFont(ctx.fonts.mono, theme::kFontSizeSmall);
                else
                    ImGui::PushFont(nullptr, theme::kFontSizeSmall);
                const float mono_small_lh = ImGui::GetTextLineHeight();
                ImGui::PopFont();

                const float item_sp = style.ItemSpacing.y;
                float foot_h = ImGui::GetFrameHeight() + item_sp * 3.0f + 1.0f + 2.0f * dpi;
#ifdef GSPLAT_ENABLE_MESH
                if (!is_ds) {
                    foot_h += ImGui::GetFrameHeight() + item_sp;
                }
#endif
                if (show_compact_status) {
                    foot_h += mono_small_lh + item_sp + 8.5f * dpi + item_sp + item_sp;
                    if (show_finalizing)
                        foot_h += fin_text_h + item_sp;
                }
                if (show_post_actions || show_paused_eval)
                    foot_h += ImGui::GetFrameHeight() + item_sp;
                const float scroll_h = std::max(80.0f, ImGui::GetContentRegionAvail().y - foot_h);
                ImGui::BeginChild("##LabPageScroll", ImVec2(-1.0f, scroll_h), ImGuiChildFlags_None);
                {
                    const bool lock_core = (st.state == app::SessionState::Training ||
                                            st.state == app::SessionState::Paused ||
                                            load_st.active || evaluating);
                    bool nav_dirty = false;
                    const float prev_vfov = ctx.render_settings.vfov_deg;
                    const LabParamPage active_page = is_ds
                                                         ? static_cast<LabParamPage>(std::clamp(ctx.lab_param_page, 0, 5))
                                                         : LabParamPage::Viewport;
                    bool reset_vp = false;
                    if (!is_ds) {
                        if (ctx.fonts.ui_semibold)
                            ImGui::PushFont(ctx.fonts.ui_semibold, theme::kFontSizeBody);
                        ImGui::TextUnformatted("视口与镜头设置");
                        if (ctx.fonts.ui_semibold)
                            ImGui::PopFont();
                        ImGui::Separator();
                        ImGui::Spacing();
                        reset_vp = ctx.params_panel.drawViewportParams(
                            ctx.render_settings, ctx.nav, ctx.viewport_bridge, ctx.session,
                            ctx.viewport_bridge.cameras(), ctx.session.hasSplats(), ctx.session.hasPointCloud(),
                            st.has_skybox, st.has_ppisp, ctx.session.cropboxGeom().has_value(),
                            ctx.show_gizmo, ctx.show_hud, ctx.pause_viewport_during_training, dpi, nav_dirty,
                            false);
                    } else {
                        reset_vp = ctx.params_panel.drawLabInspectorPage(
                            active_page,
                            ctx.session.params(),
                            ctx.policy_defaults,
                            ctx.run_options,
                            ctx.hasHoldoutResumeCheckpoint(),
                            ctx.render_settings,
                            ctx.nav,
                            ctx.viewport_bridge,
                            ctx.session,
                            ctx.viewport_bridge.cameras(),
                            lock_core,
                            ctx.session.needsDatasetReload(),
                            ctx.session.hasSplats(),
                            ctx.session.hasPointCloud(),
                            st.has_skybox,
                            st.has_ppisp,
                            ctx.session.cropboxGeom().has_value(),
                            ctx.show_gizmo,
                            ctx.show_hud,
                            ctx.pause_viewport_during_training,
                            dpi,
                            ParamsPanelCallbacks{
                                .on_load_json = [&]() {
                                    if (auto src = D3D11Host::pickOpenFile(
                                            ctx.host.hwnd(), L"加载训练配置 JSON", L"JSON 配置文件 (*.json)", L"*.json");
                                        !src.empty()) {
                                        ctx.openConfig(src);
                                    }
                                },
                                .on_save_json = [&]() {
                                    if (auto dst = D3D11Host::pickSaveFile(
                                            ctx.host.hwnd(), L"保存训练配置", L"JSON 文件 (*.json)", L"*.json", L"json", L"training_config.json");
                                        !dst.empty()) {
                                        std::string err;
                                        if (!ctx.session.saveConfigJson(dst, err)) {
                                            ctx.banner_error = err;
                                        } else {
                                            ctx.showToast("已保存配置: " + geosun::splat::core::path_to_utf8(dst.filename()),
                                                          ImGui::GetTime(), ToastLevel::Success, dst.parent_path());
                                        }
                                    }
                                },
                                .on_pick_output_dir = [&]() {
                                    if (auto p = D3D11Host::pickFolder(ctx.host.hwnd(), L"选择输出目录"); !p.empty()) {
                                        ctx.setOutputDir(p, true);
                                    }
                                },
                                .on_output_dir_edited = [&](const std::filesystem::path& typed) {
                                    ctx.setOutputDir(typed, !typed.empty());
                                },
                                .on_open_output_dir = [&]() {
                                    openDirectoryInExplorer(ctx.currentOutputDir());
                                },
                                .on_open_run_settings = [&]() {
                                    open_start_train_modal(ctx, true);
                                },
                                .on_camera_split_changed = [&]() {
                                    ctx.syncCameraSplitFromParams();
                                },
                                .on_reset_defaults = [&]() {
                                    ctx.showToast("已恢复全部参数为 Policy 默认值", ImGui::GetTime(), ToastLevel::Info);
                                },
                            },
                            nav_dirty);
                    }

                    if (reset_vp && ctx.viewport_bridge.usesStandaloneWorldUp(ctx.session)) {
                        ctx.viewport_bridge.resetStandaloneWorldUp(ctx.nav);
                    }
                    if (std::abs(ctx.render_settings.vfov_deg - prev_vfov) > 1e-4f ||
                        (nav_dirty && ctx.render_settings.lens_mode == ViewportLensMode::Pinhole &&
                         std::abs(ctx.nav.vfovDeg() - ctx.render_settings.vfov_deg) > 1e-4f)) {
                        ctx.nav.setVfovDeg(ctx.render_settings.vfov_deg);
                    }
                    if (nav_dirty)
                        ctx.nav.markDirty();
#ifdef GSPLAT_ENABLE_MESH
                    ImGui::Spacing();
                    drawCoexistingMeshSection(ctx, "LabInsp");
#endif
                }
                ImGui::EndChild();

                ImGui::Separator();
                ImGui::Spacing();
                const float row_w = ImGui::GetContentRegionAvail().x;
                if (is_ds) {
                    if (show_compact_status) {
                        const auto& opt = ctx.session.params().optimization;
                        const int total_it = std::max(1, st.total_iterations > 0 ? st.total_iterations : static_cast<int>(opt.iterations));
                        const auto timing = app::computeTrainingTiming(st);

                        ImGui::BeginGroup();
                        {
                            if (ctx.fonts.mono)
                                ImGui::PushFont(ctx.fonts.mono, theme::kFontSizeSmall);
                            else
                                ImGui::PushFont(nullptr, theme::kFontSizeSmall);
                            const float lh = ImGui::GetTextLineHeight();
                            const ImVec2 p0 = ImGui::GetCursorScreenPos();
                            const float dot_r = 3.2f * dpi;
                            ImGui::GetWindowDrawList()->AddCircleFilled(
                                ImVec2(p0.x + dot_r + 1.0f, p0.y + lh * 0.5f),
                                dot_r, theme::colors::u32(stateColor(st.state)), 10);
                            ImGui::SetCursorPosX(ImGui::GetCursorPosX() + dot_r * 2.0f + 6.0f * dpi);
                            const std::string step_s =
                                st.is_partitioned
                                    ? (st.partition_blocks_total > 0
                                           ? std::format("{} ({}/{})",
                                                         st.partition_stage_label.empty() ? "分块" : st.partition_stage_label,
                                                         st.partition_blocks_done, st.partition_blocks_total)
                                           : (st.partition_stage_label.empty() ? "分块训练" : st.partition_stage_label))
                                    : std::format("{} / {}", theme::formatCount(st.iteration), theme::formatCount(total_it));
                            ImGui::TextColored(theme::colors::kTextPrimary, "%s",
                                               truncateUtf8ToWidth(step_s, row_w * 0.54f).c_str());

                            const auto lab_eta = st.is_partitioned ? st.partition_eta_seconds : timing.eta_seconds;
                            const std::string time_s = lab_eta.has_value()
                                                           ? std::format("已运行 {} · 剩余 {}", formatDuration(st.elapsed_seconds),
                                                                         formatDuration(*lab_eta))
                                                           : std::format("已运行 {}", formatDuration(st.elapsed_seconds));
                            const float tw = ImGui::CalcTextSize(time_s.c_str()).x;
                            ImGui::SameLine(std::max(ImGui::GetCursorPosX() + 6.0f, ImGui::GetWindowContentRegionMax().x - tw));
                            ImGui::TextColored(theme::colors::kTextSecondary, "%s", time_s.c_str());
                            ImGui::PopFont();

                            if (st.is_partitioned) {
                                theme::slimProgressBar(std::clamp(st.partition_overall_progress, 0.0f, 1.0f), 3.5f * dpi, running);
                            } else {
                                const float progress = std::clamp(static_cast<float>(st.iteration) / static_cast<float>(total_it), 0.0f, 1.0f);
                                std::vector<theme::MilestoneTick> ticks;
                                std::vector<std::string> tick_labels;
                                buildMilestoneTicks(opt, st.iteration, total_it, ticks, tick_labels);
                                theme::milestoneProgressBar(progress, 3.5f * dpi, running, ticks.data(), static_cast<int>(ticks.size()), dpi);
                            }
                        }
                        ImGui::EndGroup();
                        if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort)) {
                            std::string tip = std::format("状态: {}", stateLabel(st.state));
                            if (timing.effective_ips > 0.01)
                                tip += std::format(" · {:.1f} it/s", timing.effective_ips);
                            if (st.iteration > 0 && std::isfinite(st.loss))
                                tip += std::format("\nLoss {:.5f}", st.loss);
                            if (st.last_eval.has_value())
                                tip += std::format("\nEval PSNR {:.2f} dB", st.last_eval->psnr);
                            ImGui::SetTooltip("%s", tip.c_str());
                        }
                        if (show_finalizing) {
                            drawInlineFinalizingRow(st.finalizing_stage, dpi, show_eval_cancel, [&]() {
                                ctx.session.cancel_manual_eval();
                            });
                        }
                        ImGui::Spacing();
                    }
                    drawTrainActionRow(ctx, row_w, true, request_reset_modal);
                    if (show_paused_eval) {
                        ImGui::BeginDisabled(evaluating || ctx.export_status.active || ctx.isMeshing() || ctx.session.isTrainerBusyForModelOps());
                        if (theme::iconTextButton("手动评估当前模型##LabPausedEval", theme::IconType::Chart, ImVec2(row_w, 0.0f))) {
                            triggerManualEval(ctx);
                        }
                        if (ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort | ImGuiHoveredFlags_AllowWhenDisabled)) {
                            ImGui::SetTooltip("%s", buildManualEvalTooltip(ctx).c_str());
                        }
                        ImGui::EndDisabled();
                    } else if (show_post_actions) {
                        drawPostRunActionRow(ctx, row_w, true);
                    }
                } else {
                    const bool meshing = ctx.isMeshing();
                    const bool is_streaming_rad = isStreamingRadModel(ctx);
                    const float half_w = (row_w - ImGui::GetStyle().ItemSpacing.x) * 0.5f;
                    ImGui::BeginDisabled(!ctx.session.hasSplats() || is_streaming_rad || ctx.export_status.active || meshing);
                    theme::pushRestrainedCtaColors();
                    if (theme::iconTextButton("导出模型", theme::IconType::Export, ImVec2(half_w, 0.0f))) {
                        open_export_modal(ctx, 0);
                    }
                    theme::popRestrainedCtaColors();
                    if (is_streaming_rad && ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort | ImGuiHoveredFlags_AllowWhenDisabled)) {
                        ImGui::SetTooltip("%s", kRadExportBlockedTip);
                    }
                    ImGui::EndDisabled();
                    ImGui::SameLine();
#ifdef GSPLAT_ENABLE_MESH
                    const bool lab_shot_ready = ctx.isViewingMesh() ? ctx.mesh_viewer.renderer().valid() : ctx.viewport_tex.valid();
#else
                    const bool lab_shot_ready = ctx.viewport_tex.valid();
#endif
                    ImGui::BeginDisabled(!lab_shot_ready);
                    if (theme::iconTextButton("保存截图", theme::IconType::Camera, ImVec2(half_w, 0.0f))) {
                        if (auto dst = D3D11Host::pickSaveFile(
                                ctx.host.hwnd(), L"保存当前视口截图", L"PNG 图像 (*.png)", L"*.png", L"png", L"screenshot.png");
                            !dst.empty()) {
                            std::string err;
#ifdef GSPLAT_ENABLE_MESH
                            const bool shot_ok = ctx.isViewingMesh()
                                                     ? ctx.mesh_viewer.saveScreenshotPng(dst, err)
                                                     : ctx.viewport_bridge.saveScreenshotPng(ctx.viewport_tex, dst, err);
#else
                            const bool shot_ok = ctx.viewport_bridge.saveScreenshotPng(ctx.viewport_tex, dst, err);
#endif
                            if (shot_ok) {
                                ctx.showToast("已保存截图: " + geosun::splat::core::path_to_utf8(dst.filename()),
                                              ImGui::GetTime(), ToastLevel::Success, dst.parent_path());
                            } else {
                                ctx.banner_error = err;
                            }
                        }
                    }
                    ImGui::EndDisabled();
#ifdef GSPLAT_ENABLE_MESH
                    const bool has_manifest = !ctx.session.activeTilesManifestPath().empty();
                    ImGui::BeginDisabled(!meshing && (((!ctx.session.hasSplats() || is_streaming_rad) && !has_manifest) || ctx.export_status.active));
                    if (theme::iconTextButton(meshing ? "查看 Mesh / OSGB 进度…" : "生成 Mesh / OSGB…",
                                              theme::IconType::Layers, ImVec2(row_w, 0.0f))) {
                        open_mesh_modal(ctx);
                    }
                    if (is_streaming_rad && !has_manifest && !meshing &&
                        ImGui::IsItemHovered(ImGuiHoveredFlags_DelayShort | ImGuiHoveredFlags_AllowWhenDisabled)) {
                        ImGui::SetTooltip("%s（也可在命令面板手动选择 tiles_manifest.json 生成网格）", kRadExportBlockedTip);
                    }
                    ImGui::EndDisabled();
#endif
                }
            }
            ImGui::EndChild();
            ImGui::PopStyleVar();

            // Rightmost 38px Vertical Icon Rail
            ImGui::SameLine(0.0f, 0.0f);
            ImGui::PushStyleColor(ImGuiCol_ChildBg, theme::colors::kBgSurfaceAlt);
            ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0.0f, 8.0f * dpi));
            ImGui::BeginChild("##LabIconRail", ImVec2(rail_w, body_h),
                              ImGuiChildFlags_None, ImGuiWindowFlags_NoScrollbar);
            {
                ImDrawList* dl = ImGui::GetWindowDrawList();
                const ImVec2 wpos = ImGui::GetWindowPos();
                dl->AddLine(ImVec2(wpos.x, body_y), ImVec2(wpos.x, body_y + body_h),
                            theme::colors::u32(theme::colors::kBorderSubtle), 1.0f);

                struct RailItem {
                    LabParamPage page;
                    theme::IconType icon;
                    const char* tooltip;
                    bool dataset_only;
                };
                constexpr RailItem kItems[6] = {
                    {LabParamPage::RunData, theme::IconType::File, "运行与数据（步数 / 容量 / 分辨率 / 评估）", true},
                    {LabParamPage::Supervision, theme::IconType::Shield, "几何监督与掩码（Mask / 深度 / 法向）", true},
                    {LabParamPage::Appearance, theme::IconType::Sun, "外观、天空盒与 SB 高光", true},
                    {LabParamPage::DensityRoi, theme::IconType::Sparkles, "密度生长 (MRNF) 与 ROI 裁切", true},
                    {LabParamPage::LossOptim, theme::IconType::Chart, "光度损失、正则与核心学习率", true},
                    {LabParamPage::Viewport, theme::IconType::Camera, "视口与镜头设置", false},
                };

                const bool searching = is_ds && ctx.params_panel.isSearchOrDiffActive();
                const LabParamPage rail_active_page = is_ds
                                                          ? static_cast<LabParamPage>(std::clamp(ctx.lab_param_page, 0, 5))
                                                          : LabParamPage::Viewport;
                const float btn_sz = 30.0f * dpi;
                const float pad_x = (rail_w - btn_sz) * 0.5f;

                for (int i = 0; i < 6; ++i) {
                    const auto& item = kItems[i];
                    if (item.dataset_only && !is_ds)
                        continue;

                    const bool active = !searching && (rail_active_page == item.page);
                    const int mods = item.dataset_only
                                         ? ctx.params_panel.countModifiedOnPage(
                                               item.page, ctx.session.params(), ctx.policy_defaults, &ctx.run_options)
                                         : 0;

                    ImGui::SetCursorPosX(pad_x);
                    ImGui::PushID(i);
                    const ImVec2 bmin = ImGui::GetCursorScreenPos();
                    const ImVec2 bmax(bmin.x + btn_sz, bmin.y + btn_sz);
                    const bool clicked = ImGui::InvisibleButton("##RailBtn", ImVec2(btn_sz, btn_sz));
                    const bool hovered = ImGui::IsItemHovered();
                    if (hovered)
                        ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);

                    if (active) {
                        dl->AddRectFilled(bmin, bmax, theme::colors::u32(theme::colors::kAccentMuted), 5.0f * dpi);
                        dl->AddRectFilled(
                            ImVec2(wpos.x + rail_w - 2.2f * dpi, bmin.y + 5.0f * dpi),
                            ImVec2(wpos.x + rail_w, bmax.y - 5.0f * dpi),
                            theme::colors::u32(theme::colors::kAccent), 1.0f * dpi);
                    } else if (hovered) {
                        dl->AddRectFilled(bmin, bmax, IM_COL32(255, 255, 255, 16), 5.0f * dpi);
                    }

                    const ImU32 icol = theme::colors::u32(
                        active ? theme::colors::kAccent : (hovered ? theme::colors::kTextPrimary : theme::colors::kTextMuted));
                    theme::drawIcon(dl, item.icon, ImVec2((bmin.x + bmax.x) * 0.5f, (bmin.y + bmax.y) * 0.5f),
                                    btn_sz * 0.54f, icol);

                    if (mods > 0) {
                        dl->AddCircleFilled(
                            ImVec2(bmax.x - 4.5f * dpi, bmin.y + 4.5f * dpi),
                            2.6f * dpi, theme::colors::u32(theme::colors::kAccent), 10);
                    }

                    if (hovered) {
                        if (mods > 0)
                            ImGui::SetTooltip("%s\n(%d 项偏离 Policy 默认值)", item.tooltip, mods);
                        else
                            ImGui::SetTooltip("%s", item.tooltip);
                    }
                    if (clicked) {
                        ctx.lab_param_page = static_cast<int>(item.page);
                        ctx.params_panel.clearSearchAndDiff();
                    }
                    ImGui::PopID();
                }
            }
            ImGui::EndChild();
            ImGui::PopStyleVar();
            ImGui::PopStyleColor();
        }
    } // namespace

    void draw_sidebar_panel(
        GuiAppContext& ctx,
        float body_y,
        float body_h,
        float cur_right_w,
        float target_right_w) {
        const ImGuiViewport* vp = ImGui::GetMainViewport();
        const float dpi = ctx.dpi_scale;
        const ImU32 hairline_col = theme::colors::u32(theme::colors::kBorderSubtle);

        if (cur_right_w <= 2.0f * dpi)
            return;

        const bool effective_lab = ctx.lab_mode && ctx.isDatasetScene();
        const bool full_bleed_sidebar = effective_lab || ctx.isDatasetScene();
        const float panel_x = vp->Pos.x + vp->Size.x - cur_right_w;
        ImGui::SetNextWindowPos(ImVec2(panel_x, body_y));
        ImGui::SetNextWindowSize(ImVec2(target_right_w, body_h));
        ImGui::PushStyleColor(ImGuiCol_WindowBg, theme::colors::kBgSurface);
        ImGui::PushStyleVar(ImGuiStyleVar_WindowBorderSize, 0.0f);
        ImGui::PushStyleVar(
            ImGuiStyleVar_WindowPadding,
            full_bleed_sidebar ? ImVec2(0.0f, 0.0f) : ImVec2(12.0f * dpi, 11.0f * dpi));
        ImGui::Begin("##RightInspector", nullptr,
                     ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove |
                         ImGuiWindowFlags_NoResize | ImGuiWindowFlags_NoSavedSettings |
                         ImGuiWindowFlags_NoScrollbar);

        bool request_reset_modal = false;
        if (effective_lab) {
            drawLabInspectorWithRail(ctx, body_y, body_h, target_right_w, request_reset_modal);
        } else if (ctx.isDatasetScene()) {
            drawStudioDatasetInspector(ctx, request_reset_modal);
#ifdef GSPLAT_ENABLE_MESH
        } else if (!ctx.session.hasStandaloneFile() && !ctx.session.hasRenderableContent() &&
                   (ctx.mesh_viewer.hasContent() || ctx.mesh_viewer.isLoading())) {
            drawStudioMeshInspector(ctx);
#endif
        } else {
            drawStudioStandaloneInspector(ctx);
        }

        if (request_reset_modal) {
            ctx.show_reset_confirm_modal = true;
        }

        ImGui::GetWindowDrawList()->AddLine(
            ImVec2(panel_x, body_y),
            ImVec2(panel_x, body_y + body_h),
            hairline_col, 1.0f);
        ImGui::End();
        ImGui::PopStyleVar(2);
        ImGui::PopStyleColor();

        // Left-edge drag splitter to resize Right Inspector
        if (ctx.hasLoadedScene() && ctx.inspector_open && !ctx.zen_mode) {
            const float split_w = 6.0f * dpi;
            ImGui::SetNextWindowPos(ImVec2(panel_x - split_w * 0.5f, body_y));
            ImGui::SetNextWindowSize(ImVec2(split_w, body_h));
            ImGui::PushStyleVar(ImGuiStyleVar_WindowPadding, ImVec2(0, 0));
            ImGui::Begin("##RightInspectorSplit", nullptr,
                         ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove |
                             ImGuiWindowFlags_NoBackground | ImGuiWindowFlags_NoSavedSettings);
            ImGui::InvisibleButton("##RightSplitDrag", ImVec2(split_w, body_h));
            const bool hov = ImGui::IsItemHovered();
            const bool act = ImGui::IsItemActive();
            if (hov || act) {
                ImGui::SetMouseCursor(ImGuiMouseCursor_ResizeEW);
                const ImU32 col = theme::colors::u32(act ? theme::colors::kAccent : theme::colors::kBorderStrong);
                ImGui::GetWindowDrawList()->AddLine(
                    ImVec2(panel_x + 0.5f, body_y),
                    ImVec2(panel_x + 0.5f, body_y + body_h),
                    col, 2.0f * dpi);
            }
            const bool use_lab_w = ctx.lab_mode && ctx.isDatasetScene();
            const float max_right_w_logical = std::max(290.0f, std::min(560.0f, (vp->Size.x * 0.44f) / dpi));
            if (hov && ImGui::IsMouseDoubleClicked(ImGuiMouseButton_Left)) {
                if (use_lab_w)
                    ctx.lab_inspector_width = 380.0f;
                else
                    ctx.studio_inspector_width = 332.0f;
            } else if (act) {
                const float dx = ImGui::GetIO().MouseDelta.x / dpi;
                if (use_lab_w) {
                    ctx.lab_inspector_width = std::clamp(ctx.lab_inspector_width - dx, std::min(330.0f, max_right_w_logical), max_right_w_logical);
                } else {
                    ctx.studio_inspector_width = std::clamp(ctx.studio_inspector_width - dx, 290.0f, std::min(460.0f, max_right_w_logical));
                }
            }
            ImGui::End();
            ImGui::PopStyleVar();
        }
    }

} // namespace geosun::splat::gui
