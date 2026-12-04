/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "cuda_renderer.hpp"
#include "nav_camera.hpp"

#include <d3d11.h>
#include <imgui.h>

#include <string>

namespace lfs::slim {

    class SlimSession;

    enum class CompareChannel : int {
        GT = 0,
        Render = 1,
        Depth = 2,
        Normal = 3,
        Error = 4,
        Mask = 5,
    };

    class ImageComparePanel {
    public:
        void syncCameraIndex(int index) noexcept;
        void markDirty() noexcept { needs_refresh_ = true; }
        void resetResources();

        void draw(
            ID3D11Device* d3d_device,
            CudaViewportRenderer& renderer,
            SlimSession& session,
            const RenderSettings& render_settings,
            float dpi_scale,
            double current_time_sec,
            std::string& error_out);

        const CudaD3D11Texture* primaryExportTexture() const;

    private:
        const CudaD3D11Texture* textureForChannel(CompareChannel ch) const;
        void stepCamera(const std::vector<CameraEntry>& cams, int delta);
        void resetPanZoom() noexcept;

        CompareCapture capture_;

        int layout_mode_ = 0; // 0 = 卷帘对比 (Split), 1 = 2x2 宫格 (Grid)
        CompareChannel split_left_ = CompareChannel::GT;
        CompareChannel split_right_ = CompareChannel::Render;
        CompareChannel grid_fourth_ = CompareChannel::Depth;

        float split_pos_ = 0.5f;
        bool dragging_split_ = false;

        float zoom_ = 1.0f;
        ImVec2 pan_{0.0f, 0.0f}; // Normalized offset in image space

        int selected_cam_idx_ = 0;
        bool only_val_ = false;
        bool auto_follow_training_ = true;
        float error_gain_ = 4.0f;
        char cam_filter_[128]{};

        bool needs_refresh_ = true;
        bool need_gt_reload_ = true;
        bool need_error_recompute_ = false;
        double last_auto_refresh_sec_ = 0.0;
        int last_seen_iter_ = -1;
    };

} // namespace lfs::slim
