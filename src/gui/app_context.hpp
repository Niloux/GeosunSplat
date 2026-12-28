/* Copyright (c) 2026 Geosun. All rights reserved. */
#pragma once

#include "app/run_artifacts.hpp"
#include "app/training_session.hpp"
#include "core/parameters.hpp"
#include "gui/cuda_renderer.hpp"
#include "gui/d3d11_host.hpp"
#include "gui/image_compare.hpp"
#ifdef GSPLAT_ENABLE_MESH
#include "gui/mesh_flow.hpp"
#include "gui/mesh_viewer/mesh_render_types.hpp"
#include "gui/mesh_viewer/mesh_viewport_controller.hpp"
#endif
#include "gui/nav_camera.hpp"
#include "gui/params_panel.hpp"
#include "gui/telemetry_math.hpp"
#include "gui/theme.hpp"
#include "gui/ui_state.hpp"
#include "gui/viewport_bridge.hpp"
#include "training/trainer.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace geosun::splat::gui {

    inline constexpr std::array<float, 6> kUiScalePresets = {
        0.85f, 1.00f, 1.15f, 1.25f, 1.40f, 1.50f};

    enum class ToastLevel {
        Info,
        Success,
        Warning,
        Error,
    };

    struct ToastItem {
        uint64_t id = 0;
        std::string message;
        ToastLevel level = ToastLevel::Info;
        double created_sec = 0.0;
        double expire_sec = 0.0;
        std::filesystem::path action_dir;
#ifdef GSPLAT_ENABLE_MESH
        std::filesystem::path preview_mesh_path;
#endif
    };

    struct GuiAppContext {
        app::TrainingSession& session;
        ViewportBridge& viewport_bridge;
        D3D11Host& host;
        CudaViewportRenderer& renderer;
        CudaD3D11Texture& viewport_tex;
        NavCamera& nav;
        RenderSettings& render_settings;
        UiState& ui_state;
        const theme::Fonts& fonts;
        ParamsPanel& params_panel;
        ImageComparePanel& compare_panel;
        const std::string& gpu_label;

        float frame_dt = 1.0f / 60.0f;
        float dpi_scale = 1.0f;
        float ui_scale_multiplier = 1.0f;
        app::TrainingStats stats{};
        app::ExportStatus export_status{};
        app::LoadingStatus loading_status{};
        geosun::splat::core::param::TrainingParameters policy_defaults{};

        // Dual-Mode Progressive & Zen Layout State
        bool lab_mode = false;
        bool zen_mode = false;
        bool inspector_open = true;
        bool bottom_dock_open = false;
        float left_outliner_width = 252.0f;
        float studio_inspector_width = 332.0f;
        float lab_inspector_width = 380.0f;
        float bottom_dock_height = 250.0f;

        float left_anim = 0.0f;
        float right_anim = 0.0f;
        float bottom_anim = 0.0f;
        float viewport_overlay_alpha = 1.0f;

        int bottom_dock_tab = 0; // 0 = Curves, 1 = Perf, 2 = Logs
        int lab_param_page = 0; // 0..5 vertical icon rail

        // Outliner filters
        bool outliner_only_val = false;
        char outliner_cam_search[128]{};
        int outliner_list_tab = 0; // 0 = Cameras, 1 = Partition Blocks

        // Spatial partition UI & overlay state
        bool follow_active_partition_block = false;
        int selected_partition_block_idx = -1;
        int hovered_partition_block_idx = -1;
        uint64_t last_seen_partition_stage_epoch = 0;
        bool rad_suspended_for_mesh = false;
        bool partition_blocks_collapsed_studio = false;

        // Loss & telemetry curve view controls
        std::array<bool, telemetry::kLossChannelCount> plot_loss_visible = {
            true, false, false, false, false, false, false};
        bool plot_loss_log_scale = false;
        int plot_eval_metric = static_cast<int>(telemetry::EvalPlotMetric::Psnr);
        int plot_expanded_card = -1; // -1 = multi-card, 0 = Loss, 1 = Eval, 2 = MRNF
        std::array<telemetry::PlotXViewState, 3> plot_x_view{};
        bool plot_hover_sync_active = false;
        double plot_hover_sync_iter = 0.0;
        int plot_hover_source_card = -1;

        // Log tab state (merged in bottom telemetry dock)
        int log_filter_level = 0; // 0 = All, 1 = Warn, 2 = Error
        char log_search[128]{};
        bool log_auto_scroll = true;
        float last_log_scroll_y = 0.0f;
        std::string last_seen_log_tail;
        size_t last_seen_log_size = 0;
        bool has_unread_warn = false;
        bool has_unread_err = false;

        // Viewport overlays & toggles
        bool show_gizmo = true;
        bool show_hud = true;
        bool gizmo_click_captured = false;
        bool show_shortcuts_modal = false;
        bool show_command_palette = false;
        bool show_reset_confirm_modal = false;
        bool show_replace_confirm_modal = false;
        bool show_close_confirm_modal = false;
        bool closing_after_stop = false;
        bool confirmed_close = false;
        bool has_unexported_result = false;

        struct PendingSceneAction {
            bool active = false;
            std::filesystem::path config_path;
            std::filesystem::path dataset_path;
            std::filesystem::path file_path;
            bool auto_load_config = true;
#ifdef GSPLAT_ENABLE_MESH
            std::filesystem::path mesh_path;
            bool mesh_as_overlay = false;
#endif
        } pending_scene_action{};

        // Run persistence & checkpoint resume state (Task 7 LFKP .resume)
        app::RunOptions run_options{};
        bool output_dir_confirmed_for_scene = false;
        std::filesystem::path resume_ckpt_path;
        std::optional<app::CheckpointPeekInfo> resume_ckpt_info;
        std::optional<geosun::splat::core::param::TrainingParameters> pre_resume_params_backup;

        struct StartTrainModalState {
            bool open_requested = false;
            bool was_open = false;
            bool settings_only = false;
            bool conflict_attached_resume = false;
            bool conflict_attached_partition_resume = false;
            app::RunOptions options_backup{};
            std::filesystem::path resume_path_backup;
            std::optional<app::CheckpointPeekInfo> resume_info_backup;
            std::optional<geosun::splat::core::param::TrainingParameters> params_backup;
            std::optional<geosun::splat::core::param::TrainingParameters> pre_resume_params_backup_snap;
            char output_dir_buf[1024]{};
            char output_stem_buf[128]{};
            int conflict_action = 0; // 0 = timestamped subdir, 1 = resume LFKP ckpt, 2 = overwrite, 3 = resume partition_state
            std::filesystem::path inspected_dir;
            app::OutputDirInspection inspection{};
            std::filesystem::path preview_timestamp_dir;
            std::string inline_error;
        } start_train_modal{};

        struct ExportModalState {
            bool open_requested = false;
            int format_idx = 0; // 0 = PLY, 1 = SOG
            bool include_sb = true;
            bool include_background = true;
            char path_buf[1024]{};
            std::string inline_error;
        } export_modal{};

#ifdef GSPLAT_ENABLE_MESH
        enum class ViewportSource : int {
            Splat = 0,
            Mesh = 1,
        };

        MeshFlow mesh_flow{};
        MeshViewportController mesh_viewer;
        MeshRenderSettings mesh_render_settings{};
        ViewportSource viewport_source = ViewportSource::Splat;
        bool mesh_load_toast_pending = false;

        struct MeshModalState {
            bool initialized = false;
            bool open_requested = false;
            bool close_requested = false;
            bool minimized = false;
            bool has_completion = false;
            std::filesystem::path completed_preview_path;
            std::filesystem::path completed_action_dir;
            std::string completed_summary;
            int format_idx = 0; // 0 = OSGB, 1 = PLY, 2 = Both
            int preset_idx = 1; // 0 = Fast, 1 = Balanced, 2 = High
            bool use_model_file = false;
            char model_source_buf[1024]{};
            char dataset_buf[1024]{};
            char output_buf[1024]{};
            bool show_advanced = false;
            float voxel_size = 0.0f;
            float max_range = 0.0f;
            float tile_size = 0.0f;
            float texel_size = 0.0f;
            int texture_size = 2048;
            int extract_max_width = 1600;
            int texture_max_width = 0;
            bool respect_roi_cropbox = true;
            bool osgb_write_metadata = true;
            char osgb_srs_buf[128] = "ENU:0,0";
            char osgb_origin_buf[128]{};
            std::string inline_error;
        } mesh_modal{};
#endif

        int main_tab = 0; // 0 = 3D Viewport, 1 = Image Compare
        int prev_main_tab = 0;
        int last_render_w = 0;
        int last_render_h = 0;
        double last_render_ms = 0.0;
        double last_viewer_gpu_ms = 0.0;
        double last_full_render_ms = 0.0;
        double interact_render_ema_ms = 0.0;
        bool nav_render_pending = false;
        bool rad_stream_poll_pending = false;
        bool training_render_pending = false;
        bool pause_viewport_during_training = false;
        double last_viewport_render_sec = -10.0;
        double last_train_viewport_render_sec = -10.0;
        double last_viewport_err_sec = -10.0;
        app::SessionState prev_session_state = app::SessionState::Idle;

        // Cached telemetry snapshot & synchronized downsampled plot buffers
        app::TelemetrySnapshot telemetry{};
        uint64_t telemetry_cached_revision = 0;
        bool telemetry_cache_valid = false;
        std::vector<float> plot_iters;
        std::array<std::vector<float>, telemetry::kLossChannelCount> plot_loss_raw;
        std::array<std::vector<float>, telemetry::kLossChannelCount> plot_loss_ema;
        std::array<bool, telemetry::kLossChannelCount> plot_loss_has_data{};
        std::vector<float> plot_color_var_raw;
        std::vector<float> plot_other_reg_raw;
        std::vector<float> plot_splats_millions;

        double vram_used_gb = 0.0;
        double vram_total_gb = 0.0;
        telemetry::VramBreakdown vram_breakdown{};
        geosun::splat::training::PerfSnapshot perf_snapshot{};
        double last_vram_poll_sec = -10.0;
        char cam_filter[128]{};

        std::string banner_error;
        std::vector<ToastItem> toasts;
        uint64_t next_toast_id = 1;
        bool prev_export_active = false;
        std::string last_window_title;

        bool hasLoadedScene() const noexcept {
            return !session.params().dataset.data_path.empty() || session.hasStandaloneFile() ||
                   session.hasRenderableContent() || loading_status.active
#ifdef GSPLAT_ENABLE_MESH
                   || mesh_viewer.hasContent() || mesh_viewer.isLoading()
#endif
                ;
        }

        bool hasAnyRenderableContent() const noexcept {
#ifdef GSPLAT_ENABLE_MESH
            return session.hasRenderableContent() || mesh_viewer.hasContent();
#else
            return session.hasRenderableContent();
#endif
        }

        bool isViewingMesh() const noexcept {
#ifdef GSPLAT_ENABLE_MESH
            return mesh_viewer.hasContent() &&
                   (!session.hasRenderableContent() || viewport_source == ViewportSource::Mesh);
#else
            return false;
#endif
        }

        bool isMeshing() const noexcept {
#ifdef GSPLAT_ENABLE_MESH
            return mesh_flow.active();
#else
            return false;
#endif
        }

        bool isDatasetScene() const noexcept {
            return !session.params().dataset.data_path.empty() || session.hasTrainer();
        }

        bool hasHoldoutResumeCheckpoint() const noexcept {
            return !resume_ckpt_path.empty() && resume_ckpt_info.has_value() &&
                   resume_ckpt_info->valid && !session.params().optimization.eval_all;
        }

        std::filesystem::path currentOutputDir() const {
            if (!run_options.output_dir.empty())
                return run_options.output_dir;
            if (!session.params().dataset.output_path.empty())
                return session.params().dataset.output_path;
            if (!session.params().dataset.data_path.empty())
                return geosun::splat::core::param::default_dataset_output_path(session.params().dataset.data_path);
            return {};
        }

        void setOutputDir(const std::filesystem::path& dir, bool explicit_user) {
            run_options.output_dir = dir;
            session.params().dataset.output_path = dir;
            session.params().dataset.output_path_explicit = explicit_user;
            if (explicit_user) {
                output_dir_confirmed_for_scene = !dir.empty();
            }
        }

        bool needsReplaceConfirm() const noexcept;
        void queueReplaceAction(PendingSceneAction action);
        void executePendingSceneAction();
        void openDataset(const std::filesystem::path& dir, bool auto_load_config = true, bool skip_confirm = false);
        void openConfig(const std::filesystem::path& file);
        void openFile(const std::filesystem::path& file, bool skip_confirm = false);
#ifdef GSPLAT_ENABLE_MESH
        void openMeshOrOsgb(const std::filesystem::path& path, bool as_overlay_layer, bool skip_confirm = false);
        void unloadMeshViewer();
#endif
        bool setResumeCheckpoint(const std::filesystem::path& ckpt_path, std::string& error_out);
        void clearResumeCheckpoint(bool restore_prior_params = true);
        bool requestStartTraining();
        bool launchTraining(const app::RunOptions& opts, const std::filesystem::path& resume_ckpt,
                            bool clean_existing, std::string& error_out);
        bool startTraining();
        bool resetTraining();
        void invalidatePlotCache();
        void clearViewportStateOnSceneReset();
        void syncCameraSplitFromParams();
        void setUiScale(float multiplier);
        void stepUiScale(int delta);
        void resetUiScale();
        void cycleUiScale();
        void showToast(
            const std::string& message,
            double now_sec,
            ToastLevel level = ToastLevel::Success,
            const std::filesystem::path& action_dir = {});
#ifdef GSPLAT_ENABLE_MESH
        void showToast(
            const std::string& message,
            double now_sec,
            ToastLevel level,
            const std::filesystem::path& action_dir,
            const std::filesystem::path& preview_mesh_path);
#endif
    };

} // namespace geosun::splat::gui
