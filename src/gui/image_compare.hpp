/* Copyright (c) 2026 Geosun. All rights reserved. */
#pragma once

#include "app/training_session.hpp"
#include "gui/cuda_renderer.hpp"
#include "gui/nav_camera.hpp"

#include <d3d11.h>
#include <imgui.h>

#include <functional>
#include <string>
#include <vector>

namespace geosun::splat::gui {

    class ImageComparePanel {
    public:
        void syncCameraIndex(int index) noexcept;
        void markDirty() noexcept { needs_refresh_ = true; }
        void resetResources();
        size_t gpuMemoryBytes() const noexcept { return capture_.gpuMemoryBytes(); }

        void draw(
            ID3D11Device* d3d_device,
            ID3D11SamplerState* point_sampler,
            CudaViewportRenderer& renderer,
            app::TrainingSession& session,
            const std::vector<CameraEntry>& cameras,
            const RenderSettings& render_settings,
            float dpi_scale,
            double current_time_sec,
            std::string& error_out,
            ImFont* mono_font = nullptr,
            const std::function<void(int)>& on_jump_to_3d = nullptr,
            bool pause_auto_refresh = false);

        const CudaD3D11Texture* primaryExportTexture() const;

    private:
        enum class CompareMode : int {
            Separate = 0,
            SplitWipe = 1,
            Blend = 2,
        };

        enum class ErrorMapMode : int {
            L1 = 0,
            Flip = 1,
        };

        enum class BlendPair : int {
            GtVsRender = 0,
            GtVsError = 1,
            RenderVsError = 2,
            RenderVsDepth = 3,
            RenderVsNormal = 4,
            GtDepthVsRenderDepth = 5,
            GtNormalVsRenderNormal = 6,
            Count = 7,
        };

        void selectCamera(int new_idx);
        void stepCamera(const std::vector<CameraEntry>& cams, int delta);
        void selectBoundaryCamera(const std::vector<CameraEntry>& cams, bool from_end);
        void drawToolbar(
            app::TrainingSession& session,
            const std::vector<CameraEntry>& cams,
            const RenderSettings& render_settings,
            float dpi_scale,
            ImFont* mono_font,
            const std::function<void(int)>& on_jump_to_3d,
            bool pause_auto_refresh);
        void drawPane(
            ID3D11SamplerState* point_sampler,
            const CudaD3D11Texture* base,
            const ImVec2& box,
            const char* id,
            const char* caption,
            float dpi_scale,
            const CudaD3D11Texture* overlay = nullptr,
            float opacity = 0.0f,
            bool split_wipe = false,
            const char* right_caption = nullptr);
        void handleViewInput(bool allow_pan);
        void resetZoom() noexcept;

        CompareCapture capture_;

        CompareMode mode_ = CompareMode::Separate;
        float wipe_pos_ = 0.5f;
        bool dragging_wipe_ = false;
        int blend_pair_ = static_cast<int>(BlendPair::GtVsRender);
        float blend_amount_[static_cast<int>(BlendPair::Count)]{50.0f, 50.0f, 50.0f, 50.0f, 50.0f, 50.0f, 50.0f};
        bool blend_playing_ = false;
        float blend_phase_ = 0.0f;

        bool show_error_ = true;
        bool show_depth_ = false;
        bool show_gt_depth_ = false;
        bool show_normal_ = false;
        bool show_gt_normal_ = false;
        int mask_show_mode_ = 0; // 0 = 暗化遮罩, 1 = 不标记, 2 = 隐藏遮罩
        bool apply_ppisp_ = true;
        bool apply_calib_warp_ = true;

        float zoom_ = 1.0f;
        float cx_ = 0.5f;
        float cy_ = 0.5f;
        bool dragging_ = false;

        bool hot_ = false;
        bool wipe_interacted_ = false;
        bool over_zoom_badge_ = false;
        ImVec2 hot_min_{0.0f, 0.0f};
        ImVec2 hot_size_{0.0f, 0.0f};
        float hot_w_ = 0.0f;
        float hot_h_ = 0.0f;

        int selected_cam_idx_ = 0;
        bool only_val_ = false;
        bool auto_follow_training_ = true;
        ErrorMapMode error_mode_ = ErrorMapMode::L1;
        float error_gain_ = 4.0f;
        char cam_filter_[128]{};

        bool needs_refresh_ = true;
        bool need_gt_reload_ = true;
        bool need_mask_reapply_ = false;
        bool need_error_recompute_ = false;
        double last_auto_refresh_sec_ = 0.0;
        int last_seen_iter_ = -1;
        int failed_uid_ = -1;
    };

} // namespace geosun::splat::gui
