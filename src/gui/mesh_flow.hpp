/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/splat_mesh_settings.hpp"

#include <atomic>
#include <filesystem>
#include <mutex>
#include <string>
#include <thread>

namespace lfs::gui {

    struct GuiAppContext;

    // Runs one mesh extraction from the GUI on a worker thread: renders the trained model from the
    // dataset cameras, fuses the depth into a surface and writes a vertex-colored PLY. The viewport
    // pauses while it runs, because the extractor changes the camera image sizes.
    class MeshFlow {
    public:
        MeshFlow();
        ~MeshFlow();

        MeshFlow(const MeshFlow&) = delete;
        MeshFlow& operator=(const MeshFlow&) = delete;

        void tick(GuiAppContext& ctx);
        void drawModal(GuiAppContext& ctx);

        [[nodiscard]] bool active() const noexcept { return active_.load(); }
        [[nodiscard]] bool open() const noexcept { return open_; }
        void setOpen(const bool value) noexcept { open_ = value; }

    private:
        void start(GuiAppContext& ctx);
        void cancel();
        void joinWorker();

        lfs::core::SplatMeshSettings settings_{};
        std::string output_path_;
        char output_buf_[1024]{};
        std::string osgb_path_;
        char osgb_buf_[1024]{};

        bool open_ = false;
        std::atomic<bool> active_{false};
        std::atomic<bool> done_{false};
        std::atomic<bool> ok_{false};
        std::atomic<float> progress_{0.0f};
        std::mutex status_mutex_;
        std::string status_;
        std::string error_;

        std::jthread worker_;
    };

} // namespace lfs::gui
