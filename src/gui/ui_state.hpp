/* Copyright (c) 2026 Geosun. All rights reserved. */
#pragma once

#include "app/training_session.hpp"

#include <filesystem>
#include <string>
#include <vector>

namespace geosun::splat::gui {

    struct RecentEntry {
        std::string path;
        bool is_dataset = false;
    };

    struct UiRunDefaults {
        app::EvalMode eval_mode = app::EvalMode::FinalOnly;
        int eval_interval = 5000;
        bool save_log = true;
        bool save_config = true;
        bool save_eval_summary = true;
        bool save_checkpoint = true;
        int checkpoint_every = 5000;
        bool auto_export_sog = true;
        bool auto_export_ply = false;
        bool export_background_variants = true;
    };

    struct UiState {
        int win_width = 1520;
        int win_height = 960;
        bool win_maximized = false;

        float left_outliner_width = 252.0f;
        float studio_inspector_width = 332.0f;
        float lab_inspector_width = 380.0f;
        float bottom_dock_height = 220.0f;
        int bottom_dock_tab = 0; // 0 = Curves, 1 = Perf, 2 = Logs
        bool bottom_dock_open = false;
        bool lab_mode = false;
        bool inspector_open = true;
        int lab_param_page = 0; // 0..5 vertical icon rail tab
        float ui_scale_multiplier = 1.0f; // 0.85f .. 1.50f

        bool show_frustums = true;
        bool show_cropbox = true;
        bool show_gizmo = true;
        bool show_hud = true;

        UiRunDefaults run_defaults{};

        std::vector<RecentEntry> recent;
    };

    UiState loadUiState();
    void saveUiState(const UiState& state);
    void pushRecent(UiState& state, const std::filesystem::path& path, bool is_dataset);

} // namespace geosun::splat::gui
