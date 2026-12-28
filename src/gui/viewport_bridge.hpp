/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "cuda_renderer.hpp"
#include "nav_camera.hpp"

#include "app/training_session.hpp"

#include <d3d11.h>

#include <filesystem>
#include <string>
#include <vector>

namespace geosun::splat::gui {

    class ViewportBridge {
    public:
        void syncFromSession(const geosun::splat::app::TrainingSession& session);
        void clearCameras() noexcept { cameras_.clear(); }
        void syncRenderSettingsFromParams(
            const geosun::splat::core::param::TrainingParameters& params,
            RenderSettings& settings) const;
        void frameLoadedContent(
            const geosun::splat::app::TrainingSession& session,
            NavCamera& nav,
            RenderSettings& settings) const;
        void reframeContent(
            const geosun::splat::app::TrainingSession& session,
            NavCamera& nav) const;
        bool usesStandaloneWorldUp(const geosun::splat::app::TrainingSession& session) const noexcept;
        glm::vec3 standaloneWorldUp() const noexcept { return standalone_world_up_; }
        void setStandaloneWorldUp(const glm::vec3& up, NavCamera& nav);
        void resetStandaloneWorldUp(NavCamera& nav);

        bool renderViewport(
            geosun::splat::app::TrainingSession& session,
            CudaViewportRenderer& renderer,
            ID3D11Device* d3d_device,
            CudaD3D11Texture& target,
            const NavCamera& nav,
            int width,
            int height,
            const RenderSettings& settings,
            std::string& error_out,
            bool skip_if_rad_unchanged = false,
            bool* out_skipped = nullptr) const;

        bool saveScreenshotPng(
            const CudaD3D11Texture& tex,
            const std::filesystem::path& path,
            std::string& error_out) const;

        const std::vector<CameraEntry>& cameras() const noexcept { return cameras_; }

    private:
        static constexpr glm::vec3 kDefaultStandaloneWorldUp{0.0f, 0.0f, 1.0f};
        std::vector<CameraEntry> cameras_;
        glm::vec3 standalone_world_up_ = kDefaultStandaloneWorldUp;
    };

} // namespace geosun::splat::gui
