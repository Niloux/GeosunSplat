/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "app_context.hpp"

namespace lfs::gui {

    void GuiAppContext::openDataset(const std::filesystem::path& dir, const bool auto_load_config) {
        if (dir.empty())
            return;
        std::string err;
        if (!session.startLoadDatasetAsync(dir, err, auto_load_config)) {
            banner_error = err;
        } else {
            banner_error.clear();
            viewport_bridge.syncRenderSettingsFromParams(session.params(), render_settings);
        }
    }

    void GuiAppContext::openConfig(const std::filesystem::path& file) {
        if (file.empty())
            return;
        std::string err;
        if (session.loadConfigJson(file, err)) {
            banner_error.clear();
            viewport_bridge.syncRenderSettingsFromParams(session.params(), render_settings);
            nav.markDirty();
        } else {
            banner_error = err;
        }
    }

    void GuiAppContext::openFile(const std::filesystem::path& file) {
        if (file.empty())
            return;
        std::string err;
        if (!session.startLoadStandaloneFileAsync(file, err)) {
            banner_error = err;
        } else {
            banner_error.clear();
        }
    }

    bool GuiAppContext::startTraining() {
        if (partition_flow.active()) {
            banner_error = "分块训练进行中，请等待完成或先停止分块训练";
            return false;
        }
        // GUI 不在相机数超阈值时自动改走分块：单次训练便于在界面里逐步调试，
        // 需要分块时从侧栏「分块训练」手动进入（headless 仍按阈值自动切换）。
        std::string err;
        if (!session.startTraining(err)) {
            banner_error = err;
            return false;
        }
        banner_error.clear();
        viewport_bridge.syncFromSession(session);
        viewport_bridge.syncRenderSettingsFromParams(session.params(), render_settings);
        compare_panel.resetResources();
        if (render_settings.display_mode == DisplayMode::PointCloud) {
            render_settings.display_mode = DisplayMode::RGB;
        }
        nav.markDirty();
        return true;
    }

    bool GuiAppContext::resetTraining() {
        if (partition_flow.active()) {
            banner_error = "分块训练进行中，请等待完成或先停止分块训练";
            return false;
        }
        std::string err;
        if (!session.resetTraining(err)) {
            banner_error = err;
            return false;
        }
        banner_error.clear();
        viewport_bridge.syncFromSession(session);
        viewport_bridge.syncRenderSettingsFromParams(session.params(), render_settings);
        compare_panel.resetResources();
        if (!session.params().dataset.data_path.empty()) {
            viewport_bridge.frameLoadedContent(session, nav, render_settings);
        }
        compare_panel.resetResources();
        return true;
    }

    void GuiAppContext::showToast(const std::string& message, const double now_sec, const ToastLevel level) {
        export_toast = message;
        toast_level = level;
        export_toast_expire_sec = now_sec + 6.0;
    }

} // namespace lfs::gui
