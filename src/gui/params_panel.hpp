/* Copyright (c) 2026 Geosun. All rights reserved. */
#pragma once

#include "app/training_session.hpp"
#include "core/parameters.hpp"
#include "gui/cuda_renderer.hpp"

#include <filesystem>
#include <functional>
#include <vector>

namespace geosun::splat::gui {

    struct CameraEntry;
    class NavCamera;
    class ViewportBridge;

    enum class LabParamPage : int {
        RunData = 0,
        Supervision = 1,
        Appearance = 2,
        DensityRoi = 3,
        LossOptim = 4,
        Viewport = 5,
        Count = 6,
    };

    struct ParamsPanelCallbacks {
        std::function<void()> on_load_json;
        std::function<void()> on_save_json;
        std::function<void()> on_pick_output_dir;
        std::function<void(const std::filesystem::path&)> on_output_dir_edited;
        std::function<void()> on_open_output_dir;
        std::function<void()> on_open_run_settings;
        std::function<void()> on_camera_split_changed;
        std::function<void()> on_reset_defaults;
    };

    class ParamsPanel {
    public:
        static void rescaleSchedule(
            geosun::splat::core::param::OptimizationParameters& opt,
            size_t new_iters);
        static void restoreLinkedSchedule(
            geosun::splat::core::param::OptimizationParameters& opt,
            const geosun::splat::core::param::OptimizationParameters& defaults);

        int countModifiedOnPage(
            LabParamPage page,
            const geosun::splat::core::param::TrainingParameters& params,
            const geosun::splat::core::param::TrainingParameters& defaults,
            const app::RunOptions* run_options = nullptr) const;
        int countTotalModified(
            const geosun::splat::core::param::TrainingParameters& params,
            const geosun::splat::core::param::TrainingParameters& defaults,
            const app::RunOptions* run_options = nullptr) const;
        bool isSearchOrDiffActive() const noexcept { return search_buf_[0] != '\0' || only_modified_; }
        void clearSearchAndDiff() noexcept {
            search_buf_[0] = '\0';
            only_modified_ = false;
        }
        void requestSearchFocus() noexcept { focus_search_requested_ = true; }

        bool drawLabInspectorPage(
            LabParamPage page,
            geosun::splat::core::param::TrainingParameters& params,
            const geosun::splat::core::param::TrainingParameters& defaults,
            app::RunOptions& run_options,
            bool has_holdout_resume_ckpt,
            RenderSettings& render_settings,
            NavCamera& nav,
            ViewportBridge& viewport_bridge,
            app::TrainingSession& session,
            const std::vector<CameraEntry>& cams,
            bool lock_training_params,
            bool needs_dataset_reload,
            bool has_splats,
            bool has_initial_point_cloud,
            bool has_skybox,
            bool has_ppisp,
            bool has_cropbox,
            bool& show_gizmo,
            bool& show_hud,
            bool& pause_viewport_during_training,
            float dpi_scale,
            const ParamsPanelCallbacks& callbacks,
            bool& nav_dirty_out);

        bool drawViewportParams(
            RenderSettings& render_settings,
            NavCamera& nav,
            ViewportBridge& viewport_bridge,
            app::TrainingSession& session,
            const std::vector<CameraEntry>& cams,
            bool has_splats,
            bool has_initial_point_cloud,
            bool has_skybox,
            bool has_ppisp,
            bool has_cropbox,
            bool& show_gizmo,
            bool& show_hud,
            bool& pause_viewport_during_training,
            float dpi_scale,
            bool& nav_dirty_out,
            bool hide_outliner_overlays = false);

    private:
        char search_buf_[128]{};
        bool only_modified_ = false;
        bool focus_search_requested_ = false;
        bool link_schedule_to_iterations_ = true;
        bool editing_iterations_ = false;
        int iterations_draft_ = 30000;
        bool editing_steps_scaler_ = false;
        float steps_scaler_draft_ = 1.0f;
        char eval_steps_buf_[256]{};
        char save_steps_buf_[256]{};
        size_t last_eval_hash_ = 0;
        size_t last_save_hash_ = 0;
        bool steps_synced_ = false;
        std::filesystem::path cached_out_dir_path_;
        bool cached_out_dir_exists_ = false;
        double cached_out_dir_check_sec_ = -10.0;
    };

} // namespace geosun::splat::gui
