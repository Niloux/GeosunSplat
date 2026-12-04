/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "app_context.hpp"

namespace lfs::gui {

    void GuiAppContext::openDataset(const std::filesystem::path& dir) {
        if (dir.empty())
            return;
        std::string err;
        if (!session.startLoadDatasetAsync(dir, err)) {
            banner_error = err;
        } else {
            banner_error.clear();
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
        std::string err;
        if (!session.startTraining(err)) {
            banner_error = err;
            return false;
        }
        banner_error.clear();
        viewport_bridge.syncFromSession(session);
        viewport_bridge.syncRenderSettingsFromParams(session.params(), render_settings);
        if (render_settings.display_mode == DisplayMode::PointCloud) {
            render_settings.display_mode = DisplayMode::RGB;
        }
        nav.markDirty();
        return true;
    }

    bool GuiAppContext::resetTraining() {
        std::string err;
        if (!session.resetTraining(err)) {
            banner_error = err;
            return false;
        }
        banner_error.clear();
        viewport_bridge.syncFromSession(session);
        viewport_bridge.syncRenderSettingsFromParams(session.params(), render_settings);
        if (!session.params().dataset.data_path.empty()) {
            viewport_bridge.frameLoadedContent(session, nav, render_settings);
        }
        compare_panel.resetResources();
        return true;
    }

    void GuiAppContext::showToast(const std::string& message, const double now_sec) {
        export_toast = message;
        export_toast_expire_sec = now_sec + 6.0;
    }

} // namespace lfs::gui
