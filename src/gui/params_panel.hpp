/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "cuda_renderer.hpp"

#include "core/parameters.hpp"

#include <filesystem>
#include <functional>

namespace lfs::gui {

    struct ParamsPanelCallbacks {
        std::function<void()> on_save_json;
        std::function<std::filesystem::path()> on_pick_bg_image;
        std::function<std::filesystem::path()> on_pick_ppisp_sidecar;
    };

    class ParamsPanel {
    public:
        void drawTrainingParams(
            lfs::core::param::TrainingParameters& params,
            RenderSettings& render_settings,
            bool lock_training_params,
            bool needs_dataset_reload,
            float dpi_scale,
            const ParamsPanelCallbacks& callbacks,
            bool& nav_dirty_out);

        void drawViewportParams(
            RenderSettings& render_settings,
            bool has_splats,
            bool has_initial_point_cloud,
            bool has_skybox,
            bool has_ppisp,
            bool has_cropbox,
            bool& show_gizmo,
            bool& show_hud,
            float dpi_scale,
            bool& nav_dirty_out);

        void requestSearchFocus() noexcept { focus_search_requested_ = true; }

    private:
        char search_buf_[128]{};
        char eval_steps_buf_[128]{};
        char save_steps_buf_[128]{};
        bool only_modified_ = false;
        bool focus_search_requested_ = false;
        bool steps_synced_ = false;
        size_t last_eval_hash_ = 0;
        size_t last_save_hash_ = 0;
        bool link_schedule_to_iterations_ = true;
        bool editing_iterations_ = false;
        int iterations_draft_ = 30000;
        bool editing_steps_scaler_ = false;
        float steps_scaler_draft_ = 1.0f;
    };

} // namespace lfs::gui
