/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/camera.hpp"
#include "core/point_cloud.hpp"
#include "training/partition/partition_orchestrator.hpp"
#include "training/training_cropbox_mask.hpp"

#include <glm/glm.hpp>
#include <glm/gtc/quaternion.hpp>
#include <imgui.h>

#include <array>
#include <filesystem>
#include <optional>
#include <span>
#include <string>
#include <vector>

namespace geosun::splat::gui {

    struct CameraEntry {
        int uid = -1;
        int index = 0;
        std::string name;
        std::filesystem::path image_path;
        std::filesystem::path mask_path;
        bool is_val = false;
        geosun::splat::core::CameraModelType model_type = geosun::splat::core::CameraModelType::PINHOLE;
        int width = 0;
        int height = 0;
        float fx = 0.0f;
        float fy = 0.0f;
        float cx = 0.0f;
        float cy = 0.0f;
        std::vector<float> radial;
        std::vector<float> tangential;
        std::array<float, 9> r_w2c{}; // row-major 3x3
        std::array<float, 3> t_w2c{};
        glm::vec3 world_pos{0.0f};
        glm::quat cam_to_world_rot{1.0f, 0.0f, 0.0f, 0.0f};
        float vfov_deg = 55.0f;
    };

    struct ViewportIntrinsics {
        float fx = 0.0f;
        float fy = 0.0f;
        float cx = 0.0f;
        float cy = 0.0f;
    };

    void drawEmptyViewportBackdrop(ImDrawList* dl, ImVec2 rect_min, ImVec2 rect_max, float dpi_scale);

    class NavCamera {
    public:
        NavCamera();

        void resetHome(std::optional<float> target_vfov = std::nullopt);
        void setWorldUp(const glm::vec3& up);
        void setWorldUpFromCameras(const std::vector<CameraEntry>& cams);
        void resetWorldUp() noexcept;
        void frameBounds(const glm::vec3& min_pt, const glm::vec3& max_pt);
        void frameCameras(const std::vector<CameraEntry>& cams);
        void framePointCloud(const geosun::splat::core::PointCloud& pc);

        void jumpToCamera(const CameraEntry& cam, int index, bool match_camera_fov = false);
        void stepCamera(const std::vector<CameraEntry>& cams, int delta, bool match_camera_fov = false);
        void glideToDirection(const glm::vec3& from_target_dir);
        void setVfovDeg(float deg) noexcept;
        void clearLockedCamera() noexcept { locked_camera_idx_ = -1; }

        int lockedCameraIndex() const noexcept { return locked_camera_idx_; }
        bool isGliding() const noexcept { return gliding_; }
        bool isMouseDragging() const noexcept { return mouse_dragging_; }
        bool isInteracting() const noexcept {
            return interacting_ || mouse_dragging_ || gliding_ || zoom_damping_ || hasMomentum();
        }
        bool showSpeedToast() const noexcept { return speed_toast_timer_ > 0.0f; }
        float speedToastRemaining() const noexcept { return speed_toast_timer_; }
        bool consumeDirty() noexcept;
        void markDirty() noexcept { dirty_ = true; }

        // Adaptive preview scale: lowers resolution during active dragging/training on heavy models.
        float renderScale(float dt_seconds, double last_full_render_ms,
                          bool training_active = false, int64_t splat_count = 0,
                          float viewport_w = 0.0f, float viewport_h = 0.0f);

        // Process mouse/keyboard input inside the hovered/active/focused viewport rectangle.
        void handleInput(bool viewport_hovered, bool viewport_active, bool viewport_focused, ImVec2 viewport_size, float dt_seconds);

        // Advance smooth glide, wheel zoom damping, and roam speed toast timer.
        void update(float dt_seconds);

        // OpenCV world-to-camera matrices (row-major R_w2c [3x3] and t_w2c [3]).
        std::array<float, 9> worldToCameraMatrix3x3() const;
        std::array<float, 3> worldToCameraTranslation() const;
        ViewportIntrinsics intrinsicsForSize(int width, int height) const;

        glm::vec3 position() const noexcept { return pos_; }
        glm::quat orientation() const noexcept { return c2w_rot_; }
        float vfovDeg() const noexcept { return vfov_deg_; }
        float& speed() noexcept { return move_speed_; }
        float speed() const noexcept { return move_speed_; }
        void setMoveSpeed(float s) noexcept { move_speed_ = std::clamp(s, 0.05f, 200.0f); }
        glm::vec3 orbitTarget() const noexcept { return target_; }
        float orbitDistance() const noexcept { return orbit_dist_; }

        bool projectWorldPoint(const glm::vec3& world_pt, ImVec2 rect_min, ImVec2 rect_max, ImVec2& out_screen) const;

        int pickFrustum(
            ImVec2 mouse_pos,
            ImVec2 rect_min,
            ImVec2 rect_max,
            const std::vector<CameraEntry>& cams,
            float dpi_scale) const;

        int pickPartitionBlock(
            ImVec2 mouse_pos,
            ImVec2 rect_min,
            ImVec2 rect_max,
            std::span<const geosun::splat::training::partition::PartitionBlockRuntimeInfo> blocks,
            int selected_idx,
            float dpi_scale) const;

        void drawOverlays(
            ImDrawList* dl,
            ImVec2 rect_min,
            ImVec2 rect_max,
            const std::vector<CameraEntry>& cams,
            bool show_frustums,
            const std::optional<geosun::splat::training::TrainingCropBoxGeometry>& cropbox,
            bool show_cropbox,
            int hovered_frustum_idx = -1) const;

        void drawPartitionOverlays(
            ImDrawList* dl,
            ImVec2 rect_min,
            ImVec2 rect_max,
            std::span<const geosun::splat::training::partition::PartitionBlockRuntimeInfo> blocks,
            int active_idx,
            int selected_idx,
            int hovered_idx,
            bool show_blocks,
            bool show_halo,
            float dpi_scale) const;

        // Interactive 3D orientation axis gizmo in bottom-right corner; returns true if hovered/clicked.
        bool drawOrientationGizmo(
            ImDrawList* dl,
            ImVec2 center,
            float radius,
            float dpi_scale,
            bool allow_click);

        static CameraEntry fromCoreCamera(const geosun::splat::core::Camera& cam, int index, bool is_val);

    private:
        glm::vec3 rightVec() const;
        glm::vec3 downVec() const;
        glm::vec3 forwardVec() const;
        glm::vec3 worldUpVec() const noexcept { return -world_down_; }
        void updateOrbitTargetFromLook();
        void applyUprightOrbit(float yaw_rad, float pitch_rad);
        void applyUprightLook(float yaw_rad, float pitch_rad);
        float panDistance() const noexcept;
        bool hasMomentum() const noexcept;
        void clearMomentum() noexcept;

        // OpenCV camera axes relative to world: R_c2w columns = (right, down, forward).
        glm::vec3 pos_{0.0f, -1.5f, -4.0f};
        glm::quat c2w_rot_{1.0f, 0.0f, 0.0f, 0.0f};
        glm::vec3 target_{0.0f, 0.0f, 0.0f};
        glm::vec3 world_down_{0.0f, 1.0f, 0.0f};
        float scene_extent_ = 2.0f;
        float orbit_dist_ = 4.2f;
        float target_orbit_dist_ = 4.2f;
        glm::vec3 zoom_pivot_pending_{0.0f};
        bool zoom_damping_ = false;
        float vfov_deg_ = 60.0f;
        float move_speed_ = 4.0f;
        float speed_toast_timer_ = 0.0f;

        // Smooth inertial coasting & flight momentum
        float orbit_vel_yaw_ = 0.0f;
        float orbit_vel_pitch_ = 0.0f;
        glm::vec3 pan_velocity_{0.0f};
        glm::vec3 wasd_velocity_{0.0f};
        bool mouse_dragging_ = false;
        float drag_accum_px_ = 0.0f;
        bool drag_engaged_ = false;
        bool was_orbiting_ = false;
        bool was_panning_ = false;
        bool wasd_active_ = false;

        // Home pose (re-applied when pressing H or Home button)
        glm::vec3 home_pos_{0.0f, -1.5f, -4.0f};
        glm::quat home_rot_{1.0f, 0.0f, 0.0f, 0.0f};
        glm::vec3 home_target_{0.0f, 0.0f, 0.0f};
        float home_dist_ = 4.2f;
        float home_vfov_ = 60.0f;

        // 0.3s cubic-ease glide state
        bool gliding_ = false;
        float glide_elapsed_ = 0.0f;
        static constexpr float kGlideDuration = 0.30f;
        glm::vec3 glide_start_pos_{0.0f};
        glm::quat glide_start_rot_{1.0f, 0.0f, 0.0f, 0.0f};
        float glide_start_vfov_ = 60.0f;
        glm::vec3 glide_end_pos_{0.0f};
        glm::quat glide_end_rot_{1.0f, 0.0f, 0.0f, 0.0f};
        float glide_end_vfov_ = 60.0f;

        int locked_camera_idx_ = -1;
        bool interacting_ = false;
        bool dirty_ = true;
        float idle_timer_ = 1.0f;
        float current_scale_ = 1.0f;
    };

} // namespace geosun::splat::gui
