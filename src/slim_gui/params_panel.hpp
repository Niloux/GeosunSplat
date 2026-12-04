/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "cuda_renderer.hpp"

#include "core/parameters.hpp"

#include <functional>

namespace lfs::slim {

    class ParamsPanel {
    public:
        void drawTrainingParams(
            lfs::core::param::TrainingParameters& params,
            RenderSettings& render_settings,
            bool lock_training_params,
            float dpi_scale,
            const std::function<void()>& on_save_json,
            bool& nav_dirty_out);

        void drawViewportParams(
            RenderSettings& render_settings,
            bool has_skybox,
            bool has_ppisp,
            bool has_cropbox,
            bool& show_gizmo,
            bool& show_hud,
            float dpi_scale,
            bool& nav_dirty_out);

    private:
        char search_buf_[128]{};
        char eval_steps_buf_[128]{};
        char save_steps_buf_[128]{};
        bool steps_synced_ = false;
        size_t last_eval_hash_ = 0;
        size_t last_save_hash_ = 0;
    };

} // namespace lfs::slim
