/* Copyright (c) 2026 Geosun. All rights reserved. */

#include "gui/app_context.hpp"

#include "app/run_artifacts.hpp"
#include "core/checkpoint_format.hpp"
#include "core/native_fs.hpp"
#include "core/path_utils.hpp"
#include "gui/start_train_modal.hpp"
#ifdef GSPLAT_ENABLE_MESH
#include "mesh/reader/osgb_reader.hpp"
#include "mesh/reader/ply_mesh_reader.hpp"
#endif

#include <nlohmann/json.hpp>

#include <algorithm>
#include <cctype>
#include <cmath>
#include <format>

namespace geosun::splat::gui {

    namespace {
        std::string lowerAsciiExt(const std::filesystem::path& p) {
            std::string ext = geosun::splat::core::path_to_utf8(p.extension());
            for (char& c : ext) {
                c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
            }
            return ext;
        }

        bool isSupportedStandaloneFile(const std::filesystem::path& p) {
            const std::string ext = lowerAsciiExt(p);
            return ext == ".ply" || ext == ".sog" || ext == ".rad" || ext == ".resume"
#ifdef GSPLAT_ENABLE_MESH
                   || ext == ".osgb"
#endif
                ;
        }
    } // namespace

    bool GuiAppContext::needsReplaceConfirm() const noexcept {
        return has_unexported_result && !session.isLoading() &&
               !session.isTraining() && !session.isExporting() && !session.is_evaluating() &&
               !isMeshing();
    }

    void GuiAppContext::queueReplaceAction(PendingSceneAction action) {
        pending_scene_action = std::move(action);
        pending_scene_action.active = true;
        show_replace_confirm_modal = true;
    }

    void GuiAppContext::executePendingSceneAction() {
        if (!pending_scene_action.active)
            return;
        PendingSceneAction act = std::move(pending_scene_action);
        pending_scene_action = {};
        if (!act.config_path.empty()) {
            openConfig(act.config_path);
        }
        if (!act.dataset_path.empty()) {
            openDataset(act.dataset_path, act.auto_load_config, true);
        }
#ifdef GSPLAT_ENABLE_MESH
        else if (!act.mesh_path.empty()) {
            openMeshOrOsgb(act.mesh_path, act.mesh_as_overlay, true);
        }
#endif
        else if (!act.file_path.empty()) {
            openFile(act.file_path, true);
        }
    }

    void GuiAppContext::invalidatePlotCache() {
        telemetry = {};
        telemetry_cached_revision = 0;
        telemetry_cache_valid = false;
        plot_iters.clear();
        for (auto& v : plot_loss_raw)
            v.clear();
        for (auto& v : plot_loss_ema)
            v.clear();
        plot_loss_has_data.fill(false);
        plot_color_var_raw.clear();
        plot_other_reg_raw.clear();
        plot_splats_millions.clear();
        for (auto& view : plot_x_view) {
            view = telemetry::PlotXViewState{};
        }
        plot_hover_sync_active = false;
        plot_hover_source_card = -1;
    }

    void GuiAppContext::clearViewportStateOnSceneReset() {
        viewport_bridge.clearCameras();
        viewport_tex.reset();
        compare_panel.resetResources();
        renderer.invalidatePointCloudCache();
        params_panel.clearSearchAndDiff();
        nav.clearLockedCamera();
        last_render_w = 0;
        last_render_h = 0;
        last_render_ms = 0.0;
        last_viewer_gpu_ms = 0.0;
        last_full_render_ms = 0.0;
        interact_render_ema_ms = 0.0;
        last_viewport_err_sec = -10.0;
        invalidatePlotCache();
        plot_loss_visible = {true, false, false, false, false, false, false};
        plot_expanded_card = -1;
        nav_render_pending = false;
        rad_stream_poll_pending = false;
        training_render_pending = false;
        main_tab = 0;
        zen_mode = false;
        has_unexported_result = false;
        output_dir_confirmed_for_scene = false;
        run_options.output_dir.clear();
        run_options.partition_holdout_eval_views = false;
        run_options.partition_config_override.reset();
        run_options.partition_config_lock_geometry = false;
        outliner_list_tab = 0;
        selected_partition_block_idx = -1;
        hovered_partition_block_idx = -1;
        last_seen_partition_stage_epoch = 0;
        rad_suspended_for_mesh = false;
        resume_ckpt_path.clear();
        resume_ckpt_info.reset();
        pre_resume_params_backup.reset();
    }

    void GuiAppContext::syncCameraSplitFromParams() {
        viewport_bridge.syncFromSession(session);
        compare_panel.markDirty();
    }

    void GuiAppContext::openDataset(const std::filesystem::path& dir, bool auto_load_config, bool skip_confirm) {
        if (dir.empty())
            return;
        if (isMeshing()) {
            banner_error = "正在生成 Mesh / OSGB，请等待完成或取消后再打开数据集";
            showToast(banner_error, ImGui::GetTime(), ToastLevel::Warning);
            return;
        }
#ifdef GSPLAT_ENABLE_MESH
        if (mesh::is_osgb_directory(dir)) {
            openMeshOrOsgb(dir, /*as_overlay_layer=*/false, skip_confirm);
            return;
        }
#endif
        if (!skip_confirm && needsReplaceConfirm()) {
            queueReplaceAction(PendingSceneAction{
                .active = true,
                .dataset_path = dir,
                .auto_load_config = auto_load_config,
            });
            return;
        }
        std::string err;
        if (!session.startLoadDatasetAsync(dir, err, auto_load_config)) {
            banner_error = err;
        } else {
#ifdef GSPLAT_ENABLE_MESH
            unloadMeshViewer();
#endif
            banner_error.clear();
            clearViewportStateOnSceneReset();
            viewport_bridge.syncRenderSettingsFromParams(session.params(), render_settings);
        }
    }

    void GuiAppContext::openConfig(const std::filesystem::path& file) {
        if (file.empty())
            return;
        if (isMeshing()) {
            banner_error = "正在生成 Mesh / OSGB，请等待完成或取消后再加载配置文件";
            showToast(banner_error, ImGui::GetTime(), ToastLevel::Warning);
            return;
        }
        if (session.isTraining() || session.isLoading() || session.is_evaluating()) {
            banner_error = "请先停止训练、取消评估或等待加载完成后再加载配置文件";
            return;
        }
        std::string err;
        if (session.loadConfigJson(file, err)) {
            banner_error.clear();
            run_options.eval_mode = session.eval_mode();
            run_options.apply_eval_policy = false;
            viewport_bridge.syncRenderSettingsFromParams(session.params(), render_settings);
            syncCameraSplitFromParams();
            nav.markDirty();
            showToast("已加载配置: " + geosun::splat::core::path_to_utf8(file.filename()),
                      ImGui::GetTime(), ToastLevel::Info);
        } else {
            banner_error = err;
        }
    }

    void GuiAppContext::openFile(const std::filesystem::path& file, bool skip_confirm) {
        if (file.empty())
            return;
        if (isMeshing()) {
            banner_error = "正在生成 Mesh / OSGB，请等待完成或取消后再打开模型文件";
            showToast(banner_error, ImGui::GetTime(), ToastLevel::Warning);
            return;
        }
        if (!isSupportedStandaloneFile(file)) {
#ifdef GSPLAT_ENABLE_MESH
            banner_error = "不支持的文件格式（仅支持 .ply / .sog / .rad / .osgb / .resume）";
#else
            banner_error = "不支持的文件格式（仅支持 .ply / .sog / .rad / .resume）";
#endif
            return;
        }
#ifdef GSPLAT_ENABLE_MESH
        const std::string ext = lowerAsciiExt(file);
        if (ext == ".osgb") {
            openMeshOrOsgb(file, /*as_overlay_layer=*/false, skip_confirm);
            return;
        }
        if (ext == ".ply") {
            const auto probe = mesh::probe_ply_is_triangle_mesh(file);
            if (!probe) {
                banner_error = probe.error();
                showToast(banner_error, ImGui::GetTime(), ToastLevel::Error);
                return;
            }
            if (*probe) {
                openMeshOrOsgb(file, /*as_overlay_layer=*/false, skip_confirm);
                return;
            }
        }
#endif
        if (!skip_confirm && needsReplaceConfirm()) {
            queueReplaceAction(PendingSceneAction{
                .active = true,
                .file_path = file,
            });
            return;
        }
        std::string err;
        if (!session.startLoadStandaloneFileAsync(file, err)) {
            banner_error = err;
        } else {
#ifdef GSPLAT_ENABLE_MESH
            unloadMeshViewer();
#endif
            banner_error.clear();
            clearViewportStateOnSceneReset();
        }
    }

#ifdef GSPLAT_ENABLE_MESH
    void GuiAppContext::openMeshOrOsgb(
        const std::filesystem::path& path,
        const bool as_overlay_layer,
        const bool skip_confirm) {
        if (path.empty())
            return;
        if (isMeshing()) {
            banner_error = "正在生成 Mesh / OSGB，请等待完成或取消后再打开网格";
            showToast(banner_error, ImGui::GetTime(), ToastLevel::Warning);
            return;
        }
        std::error_code fs_ec;
        if (!core::native_fs::exists(path, fs_ec) || fs_ec) {
            banner_error = std::format("网格路径不存在：{}", core::path_to_utf8(path));
            showToast(banner_error, ImGui::GetTime(), ToastLevel::Error);
            return;
        }
        fs_ec.clear();
        if (core::native_fs::is_directory(path, fs_ec) && !fs_ec) {
            if (!mesh::is_osgb_directory(path)) {
                banner_error = std::format(
                    "目录不是有效的 OSGB 场景：{}", core::path_to_utf8(path));
                showToast(banner_error, ImGui::GetTime(), ToastLevel::Error);
                return;
            }
        } else {
            fs_ec.clear();
            if (!core::native_fs::is_regular_file(path, fs_ec) || fs_ec) {
                banner_error = std::format(
                    "网格路径不是有效的文件或目录：{}", core::path_to_utf8(path));
                showToast(banner_error, ImGui::GetTime(), ToastLevel::Error);
                return;
            }
            const std::string ext = lowerAsciiExt(path);
            if (ext != ".ply" && ext != ".osgb") {
                banner_error = std::format(
                    "不支持的网格格式「{}」，仅支持 .ply、.osgb 或 OSGB 目录",
                    core::path_to_utf8(path));
                showToast(banner_error, ImGui::GetTime(), ToastLevel::Error);
                return;
            }
        }
        const bool session_busy = session.isLoading() || session.isTraining() ||
                                  session.isExporting() || session.is_evaluating() ||
                                  session.isStopping();
        if (!as_overlay_layer) {
            if (session.stats().state == app::SessionState::Paused) {
                showToast("请先停止训练后再打开独立网格", ImGui::GetTime(), ToastLevel::Warning);
                return;
            }
            if (session_busy) {
                showToast("请等待当前任务完成或停止训练后再打开独立网格", ImGui::GetTime(), ToastLevel::Warning);
                return;
            }
            if (!skip_confirm && needsReplaceConfirm()) {
                queueReplaceAction(PendingSceneAction{
                    .active = true,
                    .mesh_path = path,
                    .mesh_as_overlay = false,
                });
                return;
            }
            if (!mesh_viewer.renderer().initialized()) {
                banner_error = "Mesh D3D11 渲染器未初始化，无法打开网格";
                showToast(banner_error, ImGui::GetTime(), ToastLevel::Error);
                return;
            }
            std::string clear_err;
            if (!session.clearScene(clear_err)) {
                banner_error = clear_err;
                showToast(clear_err, ImGui::GetTime(), ToastLevel::Error);
                return;
            }
            clearViewportStateOnSceneReset();
            viewport_source = ViewportSource::Mesh;
        } else {
            if (session_busy) {
                showToast("当前正在训练、加载、评估或导出，请完成后再叠加对比网格", ImGui::GetTime(), ToastLevel::Warning);
                return;
            }
        }

        const auto dxgi_vram = host.queryProcessVram();
        const std::size_t budget_bytes =
            dxgi_vram.valid ? static_cast<std::size_t>(dxgi_vram.budget_bytes) : 0u;
        std::string err;
        if (!mesh_viewer.startLoad(path, as_overlay_layer, budget_bytes, err)) {
            mesh_load_toast_pending = false;
            banner_error = err;
            showToast(err, ImGui::GetTime(), ToastLevel::Error);
            return;
        }
        banner_error.clear();
        mesh_load_toast_pending = true;
        viewport_source = ViewportSource::Mesh;
        main_tab = 0;
        nav_render_pending = true;
        nav.markDirty();
    }

    void GuiAppContext::unloadMeshViewer() {
        mesh_viewer.unload();
        mesh_load_toast_pending = false;
        viewport_source = ViewportSource::Splat;
        if (mesh_render_settings.display_mode == MeshDisplayMode::LodLevel) {
            mesh_render_settings.display_mode = MeshDisplayMode::Textured;
        }
        nav_render_pending = true;
        nav.markDirty();
    }
#endif

    bool GuiAppContext::setResumeCheckpoint(
        const std::filesystem::path& ckpt_path, std::string& error_out) {
        if (ckpt_path.empty()) {
            error_out = "检查点路径为空";
            return false;
        }
        const auto peek = app::RunArtifacts::peek_run_checkpoint(ckpt_path);
        if (!peek.valid) {
            error_out = peek.error.empty() ? "无法读取 LFKP .resume 检查点" : peek.error;
            return false;
        }
        const auto before_params = session.params();
        if (auto ckpt_params = geosun::splat::core::load_checkpoint_params(peek.path); ckpt_params) {
            // Preserve currently loaded dataset path when resuming across directories.
            const auto saved_data = session.params().dataset.data_path;
            session.params() = std::move(*ckpt_params);
            if (!saved_data.empty()) {
                session.params().dataset.data_path = saved_data;
            }
            session.params().cli_iterations_set = false;
            session.params().overrides = {};
            session.sync_eval_mode_from_params();
            run_options.eval_mode = session.eval_mode();
            run_options.apply_eval_policy = false;
        }
        if (!pre_resume_params_backup.has_value()) {
            pre_resume_params_backup = before_params;
        }
        resume_ckpt_path = peek.path;
        resume_ckpt_info = peek;
        viewport_bridge.syncRenderSettingsFromParams(session.params(), render_settings);
        syncCameraSplitFromParams();
        nav.markDirty();
        return true;
    }

    void GuiAppContext::clearResumeCheckpoint(bool restore_prior_params) {
        if (restore_prior_params && pre_resume_params_backup.has_value()) {
            session.params() = *pre_resume_params_backup;
            session.sync_eval_mode_from_params();
            run_options.eval_mode = session.eval_mode();
            run_options.apply_eval_policy = session.params().optimization.eval_steps.empty();
            viewport_bridge.syncRenderSettingsFromParams(session.params(), render_settings);
            syncCameraSplitFromParams();
            nav.markDirty();
        }
        resume_ckpt_path.clear();
        resume_ckpt_info.reset();
        pre_resume_params_backup.reset();
    }

    bool GuiAppContext::requestStartTraining() {
        if (isMeshing()) {
            banner_error = "正在生成 Mesh / OSGB，请等待完成或取消后再启动训练";
            showToast(banner_error, ImGui::GetTime(), ToastLevel::Warning);
            return false;
        }
        if (session.isLoading() || session.isTraining() || session.isExporting() || session.is_evaluating()) {
            return false;
        }
        if (!isDatasetScene()) {
            banner_error = "请先打开数据集后再开始训练";
            return false;
        }
        const std::filesystem::path target_dir = currentOutputDir();
        const auto insp = app::RunArtifacts::inspect_output_dir(target_dir);
        bool resume_valid = true;
        if (!resume_ckpt_path.empty()) {
            if (!resume_ckpt_info.has_value() || !resume_ckpt_info->valid ||
                static_cast<int>(session.params().optimization.iterations) <= resume_ckpt_info->iteration) {
                resume_valid = false;
            }
        }
        if (output_dir_confirmed_for_scene && !target_dir.empty() && !insp.has_any_artifacts && resume_valid) {
            app::RunOptions opts = run_options;
            opts.output_dir = target_dir;
            opts.resume_checkpoint = resume_ckpt_path;
            std::string err;
            if (!launchTraining(opts, resume_ckpt_path, false, err)) {
                banner_error = err;
                return false;
            }
            return true;
        }
        open_start_train_modal(*this, false, resume_ckpt_path);
        return false;
    }

    bool GuiAppContext::launchTraining(
        const app::RunOptions& opts,
        const std::filesystem::path& resume_ckpt,
        const bool clean_existing,
        std::string& error_out) {
        if (isMeshing()) {
            error_out = "正在生成 Mesh / OSGB，请等待完成或取消后再启动训练";
            banner_error = error_out;
            showToast(error_out, ImGui::GetTime(), ToastLevel::Warning);
            return false;
        }
        // Release any active .rad VRAM streaming pool + memory-mapped standalone preview BEFORE
        // cleaning existing artifacts (prevents Windows sharing violations on .rad / .rad.meta overwrite
        // and protects 8 GB VRAM).
        renderer.releaseRadPool();
        session.releaseStandalonePreview();
        rad_stream_poll_pending = false;
        rad_suspended_for_mesh = false;

        if (clean_existing && !opts.output_dir.empty()) {
            if (auto clean_res = app::RunArtifacts::clean_run_artifacts_for_overwrite(
                    opts.output_dir, opts.output_stem, resume_ckpt, /*cleanup_partition_artifacts=*/true);
                !clean_res) {
                error_out = clean_res.error();
                banner_error = error_out;
                return false;
            }
        }

        selected_partition_block_idx = -1;
        hovered_partition_block_idx = -1;
        last_seen_partition_stage_epoch = 0;
        if (resume_ckpt.empty() && session.willUsePartitioning(opts.partition_mode, policy_defaults.optimization.max_cap)) {
            main_tab = 0;
        }

        run_options = opts;
        session.params().dataset.output_path = opts.output_dir;
        session.params().dataset.output_path_explicit = !opts.output_dir.empty();
        session.params().dataset.output_name = opts.output_stem;
        if (opts.apply_eval_policy) {
            session.set_eval_policy(opts.eval_mode, opts.eval_interval);
        } else {
            session.sync_eval_mode_from_params();
        }

        if (!resume_ckpt.empty()) {
            if (auto ckpt_params = geosun::splat::core::load_checkpoint_params(resume_ckpt); ckpt_params) {
                const auto cur_opt_j = session.params().optimization.to_json();
                const auto ckpt_opt_j = ckpt_params->optimization.to_json();
                nlohmann::json opt_delta = nlohmann::json::object();
                for (auto it = cur_opt_j.begin(); it != cur_opt_j.end(); ++it) {
                    if (!ckpt_opt_j.contains(it.key()) || ckpt_opt_j.at(it.key()) != it.value()) {
                        opt_delta[it.key()] = it.value();
                    }
                }
                for (auto it = ckpt_opt_j.begin(); it != ckpt_opt_j.end(); ++it) {
                    if (cur_opt_j.contains(it.key())) {
                        continue;
                    }
                    const std::string& k = it.key();
                    if (k == "eval_align" || k == "eval_photo_align" || k == "full_budget_schedule") {
                        opt_delta[k] = false;
                    } else if (k == "eval_mask") {
                        opt_delta[k] = std::string{};
                    }
                }
                if (!opt_delta.empty()) {
                    geosun::splat::core::param::merge_explicit_json_overlay(
                        session.params().overrides.optimization_json, opt_delta.dump());
                }
                if (session.params().optimization.iterations != ckpt_params->optimization.iterations) {
                    session.params().cli_iterations_set = true;
                }
                const auto cur_ds_j = session.params().dataset.to_json();
                const auto ckpt_ds_j = ckpt_params->dataset.to_json();
                nlohmann::json ds_delta = nlohmann::json::object();
                for (auto it = cur_ds_j.begin(); it != cur_ds_j.end(); ++it) {
                    const std::string& k = it.key();
                    if (k == "data_path" || k == "output_folder" || k == "output_path" || k == "output_name") {
                        continue;
                    }
                    if (!ckpt_ds_j.contains(k) || ckpt_ds_j.at(k) != it.value()) {
                        ds_delta[k] = it.value();
                    }
                }
                if (!ds_delta.empty()) {
                    geosun::splat::core::param::merge_explicit_json_overlay(
                        session.params().overrides.dataset_json, ds_delta.dump());
                }
            }
        }

#ifdef GSPLAT_ENABLE_MESH
        if (mesh_viewer.hasContent() || mesh_viewer.isLoading()) {
            unloadMeshViewer();
            showToast("已自动卸载对比网格以释放训练显存", ImGui::GetTime(), ToastLevel::Info);
        }
#endif

        bool ok = false;
        if (!resume_ckpt.empty()) {
            ok = session.resume_run(resume_ckpt, opts, error_out);
        } else {
            ok = session.start_run(opts, error_out);
        }
        if (!ok) {
            banner_error = error_out;
            return false;
        }

        banner_error.clear();
        output_dir_confirmed_for_scene = true;
        has_unexported_result = false;
        resume_ckpt_path.clear();
        resume_ckpt_info.reset();
        pre_resume_params_backup.reset();
        viewport_bridge.syncFromSession(session);
        viewport_bridge.syncRenderSettingsFromParams(session.params(), render_settings);
        compare_panel.resetResources();
        last_render_ms = 0.0;
        last_viewer_gpu_ms = 0.0;
        last_full_render_ms = 0.0;
        interact_render_ema_ms = 0.0;
        last_viewport_err_sec = -10.0;
        invalidatePlotCache();
        if (render_settings.display_mode == DisplayMode::PointCloud) {
            render_settings.display_mode = DisplayMode::RGB;
        }
        nav.markDirty();
        return true;
    }

    bool GuiAppContext::startTraining() {
        return requestStartTraining();
    }

    bool GuiAppContext::resetTraining() {
        if (isMeshing()) {
            banner_error = "正在生成 Mesh / OSGB，请等待完成或取消后再重置训练";
            showToast(banner_error, ImGui::GetTime(), ToastLevel::Warning);
            return false;
        }
        std::string err;
        if (!session.resetTraining(err)) {
            banner_error = err;
            return false;
        }
        banner_error.clear();
        has_unexported_result = false;
        resume_ckpt_path.clear();
        resume_ckpt_info.reset();
        pre_resume_params_backup.reset();
        viewport_bridge.syncFromSession(session);
        viewport_bridge.syncRenderSettingsFromParams(session.params(), render_settings);
        compare_panel.resetResources();
        last_render_ms = 0.0;
        last_viewer_gpu_ms = 0.0;
        last_full_render_ms = 0.0;
        interact_render_ema_ms = 0.0;
        last_viewport_err_sec = -10.0;
        invalidatePlotCache();
        if (!session.params().dataset.data_path.empty()) {
            viewport_bridge.frameLoadedContent(session, nav, render_settings);
        }
        return true;
    }

    void GuiAppContext::setUiScale(float multiplier) {
        const float clamped = std::clamp(multiplier, kUiScalePresets.front(), kUiScalePresets.back());
        if (std::abs(clamped - ui_scale_multiplier) < 1e-3f)
            return;
        ui_scale_multiplier = clamped;
        const int pct = static_cast<int>(std::lround(ui_scale_multiplier * 100.0f));
        showToast(std::format("界面缩放已切换至 {}%", pct), ImGui::GetTime(), ToastLevel::Info);
    }

    void GuiAppContext::stepUiScale(int delta) {
        int nearest = 0;
        float best_dist = 1e9f;
        for (int i = 0; i < static_cast<int>(kUiScalePresets.size()); ++i) {
            const float d = std::abs(kUiScalePresets[static_cast<size_t>(i)] - ui_scale_multiplier);
            if (d < best_dist) {
                best_dist = d;
                nearest = i;
            }
        }
        const int next = std::clamp(nearest + delta, 0, static_cast<int>(kUiScalePresets.size()) - 1);
        setUiScale(kUiScalePresets[static_cast<size_t>(next)]);
    }

    void GuiAppContext::resetUiScale() {
        setUiScale(1.0f);
    }

    void GuiAppContext::cycleUiScale() {
        int nearest = 0;
        float best_dist = 1e9f;
        for (int i = 0; i < static_cast<int>(kUiScalePresets.size()); ++i) {
            const float d = std::abs(kUiScalePresets[static_cast<size_t>(i)] - ui_scale_multiplier);
            if (d < best_dist) {
                best_dist = d;
                nearest = i;
            }
        }
        const int next = (nearest + 1) % static_cast<int>(kUiScalePresets.size());
        setUiScale(kUiScalePresets[static_cast<size_t>(next)]);
    }

    void GuiAppContext::showToast(
        const std::string& message,
        double now_sec,
        ToastLevel level,
        const std::filesystem::path& action_dir) {
        if (message.empty())
            return;
        const double duration = (level == ToastLevel::Error) ? 7.5 : (action_dir.empty() ? 4.5 : 6.5);
        toasts.push_back(ToastItem{
            .id = next_toast_id++,
            .message = message,
            .level = level,
            .created_sec = now_sec,
            .expire_sec = now_sec + duration,
            .action_dir = action_dir,
        });
        if (toasts.size() > 4) {
            toasts.erase(toasts.begin());
        }
    }

#ifdef GSPLAT_ENABLE_MESH
    void GuiAppContext::showToast(
        const std::string& message,
        double now_sec,
        ToastLevel level,
        const std::filesystem::path& action_dir,
        const std::filesystem::path& preview_mesh_path) {
        if (message.empty())
            return;
        const double duration =
            (level == ToastLevel::Error) ? 7.5 : ((action_dir.empty() && preview_mesh_path.empty()) ? 4.5 : 6.5);
        toasts.push_back(ToastItem{
            .id = next_toast_id++,
            .message = message,
            .level = level,
            .created_sec = now_sec,
            .expire_sec = now_sec + duration,
            .action_dir = action_dir,
            .preview_mesh_path = preview_mesh_path,
        });
        if (toasts.size() > 4) {
            toasts.erase(toasts.begin());
        }
    }
#endif

} // namespace geosun::splat::gui
