/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "nav_camera.hpp"

#include "theme.hpp"

#include <glm/gtc/matrix_transform.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>

namespace lfs::slim {

    namespace {
        constexpr float kPi = 3.14159265358979323846f;

        glm::quat lookRotationOpenCV(const glm::vec3& forward_dir, const glm::vec3& world_down_hint) {
            const float f_len = glm::length(forward_dir);
            const glm::vec3 f = f_len > 1e-6f ? (forward_dir / f_len) : glm::vec3(0.0f, 0.0f, 1.0f);

            glm::vec3 down_ref = world_down_hint;
            if (std::abs(glm::dot(f, down_ref)) > 0.98f)
                down_ref = glm::vec3(0.0f, 0.0f, 1.0f);

            // OpenCV camera axes: +X right, +Y down, +Z forward -> right = cross(down, forward)
            glm::vec3 r = glm::cross(down_ref, f);
            const float r_len = glm::length(r);
            r = r_len > 1e-6f ? (r / r_len) : glm::vec3(1.0f, 0.0f, 0.0f);
            const glm::vec3 d = glm::normalize(glm::cross(f, r));

            glm::mat3 m;
            m[0] = r;
            m[1] = d;
            m[2] = f;
            return glm::normalize(glm::quat_cast(m));
        }

        std::vector<float> tensorToFloatVec(const lfs::core::Tensor& t) {
            std::vector<float> out;
            if (!t.is_valid() || t.numel() == 0)
                return out;
            auto cpu = t.to(lfs::core::Device::CPU).contiguous();
            out.resize(cpu.numel());
            std::memcpy(out.data(), cpu.ptr<float>(), cpu.numel() * sizeof(float));
            return out;
        }
    } // namespace

    void drawEmptyViewportBackdrop(
        ImDrawList* dl, const ImVec2 rect_min, const ImVec2 rect_max, const float dpi_scale) {
        if (!dl)
            return;
        const float w = rect_max.x - rect_min.x;
        const float h = rect_max.y - rect_min.y;
        if (w <= 4.0f || h <= 4.0f)
            return;

        dl->PushClipRect(rect_min, rect_max, true);

        const ImVec2 center((rect_min.x + rect_max.x) * 0.5f, (rect_min.y + rect_max.y) * 0.48f);
        const float glow_r = std::min(w, h) * 0.55f;
        dl->AddCircleFilled(center, glow_r, IM_COL32(76, 139, 245, 9), 48);
        dl->AddCircleFilled(center, glow_r * 0.55f, IM_COL32(76, 139, 245, 11), 40);

        const float step = std::max(18.0f, 28.0f * dpi_scale);
        const ImU32 dot_col = IM_COL32(255, 255, 255, 15);
        const float start_x = rect_min.x + std::fmod(w * 0.5f, step);
        const float start_y = rect_min.y + std::fmod(h * 0.5f, step);
        for (float y = start_y; y < rect_max.y; y += step) {
            for (float x = start_x; x < rect_max.x; x += step) {
                dl->AddRectFilled(ImVec2(x, y), ImVec2(x + 1.5f, y + 1.5f), dot_col);
            }
        }

        dl->PopClipRect();
    }

    NavCamera::NavCamera() {
        c2w_rot_ = lookRotationOpenCV(target_ - pos_, glm::vec3(0.0f, 1.0f, 0.0f));
        home_rot_ = c2w_rot_;
        target_orbit_dist_ = orbit_dist_;
    }

    glm::vec3 NavCamera::rightVec() const {
        return glm::normalize(c2w_rot_ * glm::vec3(1.0f, 0.0f, 0.0f));
    }

    glm::vec3 NavCamera::downVec() const {
        return glm::normalize(c2w_rot_ * glm::vec3(0.0f, 1.0f, 0.0f));
    }

    glm::vec3 NavCamera::forwardVec() const {
        return glm::normalize(c2w_rot_ * glm::vec3(0.0f, 0.0f, 1.0f));
    }

    void NavCamera::updateOrbitTargetFromLook() {
        target_ = pos_ + forwardVec() * orbit_dist_;
    }

    void NavCamera::resetHome() {
        gliding_ = true;
        zoom_damping_ = false;
        glide_elapsed_ = 0.0f;
        glide_start_pos_ = pos_;
        glide_start_rot_ = c2w_rot_;
        glide_start_vfov_ = vfov_deg_;
        glide_end_pos_ = home_pos_;
        glide_end_rot_ = home_rot_;
        glide_end_vfov_ = home_vfov_;
        if (glm::dot(glide_start_rot_, glide_end_rot_) < 0.0f)
            glide_end_rot_ = -glide_end_rot_;
        target_ = home_target_;
        orbit_dist_ = home_dist_;
        target_orbit_dist_ = home_dist_;
        locked_camera_idx_ = -1;
        dirty_ = true;
    }

    void NavCamera::frameBounds(const glm::vec3& min_pt, const glm::vec3& max_pt) {
        const glm::vec3 center = 0.5f * (min_pt + max_pt);
        const float diag = std::max(glm::length(max_pt - min_pt), 1.0f);
        const float dist = diag * 1.15f;

        target_ = center;
        orbit_dist_ = dist;
        target_orbit_dist_ = dist;
        zoom_damping_ = false;
        pos_ = center + glm::vec3(0.0f, -0.35f * dist, -dist);
        c2w_rot_ = lookRotationOpenCV(target_ - pos_, glm::vec3(0.0f, 1.0f, 0.0f));
        move_speed_ = std::clamp(diag * 0.25f, 0.5f, 50.0f);

        home_pos_ = pos_;
        home_rot_ = c2w_rot_;
        home_target_ = target_;
        home_dist_ = orbit_dist_;
        home_vfov_ = vfov_deg_;
        locked_camera_idx_ = -1;
        gliding_ = false;
        dirty_ = true;
    }

    void NavCamera::frameCameras(const std::vector<CameraEntry>& cams) {
        if (cams.empty()) {
            frameBounds(glm::vec3(-2.0f), glm::vec3(2.0f));
            return;
        }
        glm::vec3 min_pt(1e30f);
        glm::vec3 max_pt(-1e30f);
        for (const auto& c : cams) {
            min_pt = glm::min(min_pt, c.world_pos);
            max_pt = glm::max(max_pt, c.world_pos);
        }
        frameBounds(min_pt, max_pt);
    }

    void NavCamera::framePointCloud(const lfs::core::PointCloud& pc) {
        if (pc.size() <= 0 || !pc.means.is_valid())
            return;
        auto cpu_means = pc.means.to(lfs::core::Device::CPU).contiguous();
        const float* pts = cpu_means.ptr<float>();
        const int64_t n = pc.size();
        const int64_t step = std::max<int64_t>(1, n / 4096);

        glm::vec3 min_pt(1e30f);
        glm::vec3 max_pt(-1e30f);
        for (int64_t i = 0; i < n; i += step) {
            const glm::vec3 p(pts[i * 3 + 0], pts[i * 3 + 1], pts[i * 3 + 2]);
            min_pt = glm::min(min_pt, p);
            max_pt = glm::max(max_pt, p);
        }
        frameBounds(min_pt, max_pt);
    }

    void NavCamera::jumpToCamera(const CameraEntry& cam, const int index) {
        gliding_ = true;
        zoom_damping_ = false;
        glide_elapsed_ = 0.0f;
        glide_start_pos_ = pos_;
        glide_start_rot_ = c2w_rot_;
        glide_start_vfov_ = vfov_deg_;

        glide_end_pos_ = cam.world_pos;
        glide_end_rot_ = cam.cam_to_world_rot;
        glide_end_vfov_ = std::clamp(cam.vfov_deg, 15.0f, 120.0f);

        // Keep shortest quaternion path during SLERP.
        if (glm::dot(glide_start_rot_, glide_end_rot_) < 0.0f)
            glide_end_rot_ = -glide_end_rot_;

        locked_camera_idx_ = index;
        dirty_ = true;
    }

    void NavCamera::stepCamera(const std::vector<CameraEntry>& cams, const int delta) {
        if (cams.empty())
            return;
        const int count = static_cast<int>(cams.size());
        int next = 0;
        if (locked_camera_idx_ >= 0 && locked_camera_idx_ < count) {
            next = (locked_camera_idx_ + delta % count + count) % count;
        } else {
            next = delta >= 0 ? 0 : (count - 1);
        }
        jumpToCamera(cams[next], next);
    }

    void NavCamera::glideToDirection(const glm::vec3& from_target_dir) {
        const float len = glm::length(from_target_dir);
        if (len < 1e-5f)
            return;
        const glm::vec3 dir = from_target_dir / len;

        gliding_ = true;
        zoom_damping_ = false;
        glide_elapsed_ = 0.0f;
        glide_start_pos_ = pos_;
        glide_start_rot_ = c2w_rot_;
        glide_start_vfov_ = vfov_deg_;

        glide_end_pos_ = target_ + dir * orbit_dist_;
        glide_end_rot_ = lookRotationOpenCV(-dir, glm::vec3(0.0f, 1.0f, 0.0f));
        glide_end_vfov_ = vfov_deg_;
        if (glm::dot(glide_start_rot_, glide_end_rot_) < 0.0f)
            glide_end_rot_ = -glide_end_rot_;

        locked_camera_idx_ = -1;
        dirty_ = true;
    }

    bool NavCamera::consumeDirty() noexcept {
        const bool was = dirty_;
        dirty_ = false;
        return was;
    }

    float NavCamera::renderScale(const float dt_seconds, const double last_full_render_ms) {
        const bool fast_gpu = (last_full_render_ms <= 20.0);
        if (fast_gpu) {
            if (current_scale_ != 1.0f) {
                current_scale_ = 1.0f;
                dirty_ = true;
            }
            return current_scale_;
        }

        if (isInteracting()) {
            idle_timer_ = 0.0f;
            if (current_scale_ != 0.6f) {
                current_scale_ = 0.6f;
                dirty_ = true;
            }
            return current_scale_;
        }

        idle_timer_ += dt_seconds;
        if (idle_timer_ >= 0.12f && current_scale_ < 1.0f) {
            current_scale_ = 1.0f;
            dirty_ = true;
        }
        return current_scale_;
    }

    void NavCamera::update(const float dt_seconds) {
        if (speed_toast_timer_ > 0.0f) {
            speed_toast_timer_ = std::max(0.0f, speed_toast_timer_ - dt_seconds);
        }

        if (gliding_) {
            glide_elapsed_ += dt_seconds;
            const float raw_t = std::clamp(glide_elapsed_ / kGlideDuration, 0.0f, 1.0f);
            // Cubic ease-out: 1 - (1 - t)^3
            const float inv = 1.0f - raw_t;
            const float t = 1.0f - inv * inv * inv;

            pos_ = glm::mix(glide_start_pos_, glide_end_pos_, t);
            c2w_rot_ = glm::normalize(glm::slerp(glide_start_rot_, glide_end_rot_, t));
            vfov_deg_ = glm::mix(glide_start_vfov_, glide_end_vfov_, t);
            updateOrbitTargetFromLook();
            target_orbit_dist_ = orbit_dist_;
            dirty_ = true;

            if (raw_t >= 1.0f) {
                gliding_ = false;
                pos_ = glide_end_pos_;
                c2w_rot_ = glide_end_rot_;
                vfov_deg_ = glide_end_vfov_;
                updateOrbitTargetFromLook();
                target_orbit_dist_ = orbit_dist_;
            }
            return;
        }

        if (zoom_damping_) {
            orbit_dist_ = theme::smoothDamp(orbit_dist_, target_orbit_dist_, 20.0f, dt_seconds);
            pos_ = target_ - forwardVec() * orbit_dist_;
            dirty_ = true;
            if (std::abs(orbit_dist_ - target_orbit_dist_) < 1e-4f) {
                orbit_dist_ = target_orbit_dist_;
                pos_ = target_ - forwardVec() * orbit_dist_;
                zoom_damping_ = false;
            }
        }
    }

    void NavCamera::handleInput(
        const bool viewport_hovered,
        const bool viewport_active,
        const bool viewport_focused,
        const ImVec2 /*viewport_size*/,
        const float dt_seconds) {
        ImGuiIO& io = ImGui::GetIO();
        interacting_ = false;

        if (!viewport_hovered && !viewport_active && !viewport_focused) {
            return;
        }

        const bool lmb = ImGui::IsMouseDown(ImGuiMouseButton_Left);
        const bool mmb = ImGui::IsMouseDown(ImGuiMouseButton_Middle);
        const bool rmb = ImGui::IsMouseDown(ImGuiMouseButton_Right);
        const ImVec2 delta = io.MouseDelta;
        const bool moved = (std::abs(delta.x) > 0.01f || std::abs(delta.y) > 0.01f);
        const bool can_drag = viewport_active;

        if (can_drag && (lmb || mmb || rmb) && moved) {
            gliding_ = false;
            zoom_damping_ = false;
            target_orbit_dist_ = orbit_dist_;
            locked_camera_idx_ = -1;
            interacting_ = true;
            dirty_ = true;
        }

        if (viewport_hovered && io.MouseWheel != 0.0f) {
            if (rmb) {
                move_speed_ = std::clamp(move_speed_ * std::pow(1.18f, io.MouseWheel), 0.1f, 200.0f);
                speed_toast_timer_ = 1.6f;
            } else {
                gliding_ = false;
                locked_camera_idx_ = -1;
                const float factor = std::pow(0.86f, io.MouseWheel);
                target_orbit_dist_ = std::clamp(target_orbit_dist_ * factor, 0.1f, 500.0f);
                zoom_damping_ = true;
                interacting_ = true;
                dirty_ = true;
            }
        }

        if (can_drag && moved) {
            if (lmb && !io.KeyShift && !io.KeyCtrl) {
                // Orbit around target
                const float yaw = -delta.x * 0.0055f;
                const float pitch = -delta.y * 0.0055f;
                const glm::quat q_yaw = glm::angleAxis(yaw, downVec());
                const glm::quat q_pitch = glm::angleAxis(pitch, rightVec());
                const glm::quat q_delta = glm::normalize(q_yaw * q_pitch);
                c2w_rot_ = glm::normalize(q_delta * c2w_rot_);
                pos_ = target_ - forwardVec() * orbit_dist_;
            } else if (mmb || (lmb && io.KeyShift)) {
                // Pan
                const float pan_scale = orbit_dist_ * 0.0014f;
                const glm::vec3 shift = (-rightVec() * delta.x - downVec() * delta.y) * pan_scale;
                pos_ += shift;
                target_ += shift;
            } else if (rmb) {
                // Free-look FPS yaw/pitch in place
                const float yaw = -delta.x * 0.0045f;
                const float pitch = -delta.y * 0.0045f;
                const glm::quat q_yaw = glm::angleAxis(yaw, downVec());
                const glm::quat q_pitch = glm::angleAxis(pitch, rightVec());
                c2w_rot_ = glm::normalize(q_yaw * q_pitch * c2w_rot_);
                updateOrbitTargetFromLook();
            }
        }

        if ((viewport_hovered || viewport_focused) && !io.WantTextInput) {
            glm::vec3 move(0.0f);
            if (ImGui::IsKeyDown(ImGuiKey_W))
                move += forwardVec();
            if (ImGui::IsKeyDown(ImGuiKey_S))
                move -= forwardVec();
            if (ImGui::IsKeyDown(ImGuiKey_D))
                move += rightVec();
            if (ImGui::IsKeyDown(ImGuiKey_A))
                move -= rightVec();
            if (ImGui::IsKeyDown(ImGuiKey_E))
                move -= downVec(); // up
            if (ImGui::IsKeyDown(ImGuiKey_Q))
                move += downVec(); // down

            if (glm::length(move) > 1e-4f) {
                const float spd = move_speed_ * (io.KeyShift ? 2.5f : 1.0f);
                const glm::vec3 step = glm::normalize(move) * spd * dt_seconds;
                pos_ += step;
                target_ += step;
                gliding_ = false;
                zoom_damping_ = false;
                target_orbit_dist_ = orbit_dist_;
                locked_camera_idx_ = -1;
                interacting_ = true;
                dirty_ = true;
            }
        }
    }

    std::array<float, 9> NavCamera::worldToCameraMatrix3x3() const {
        // R_w2c = R_c2w^T
        const glm::mat3 r_c2w = glm::mat3_cast(c2w_rot_);
        const glm::mat3 r_w2c = glm::transpose(r_c2w);
        return {
            r_w2c[0][0], r_w2c[1][0], r_w2c[2][0],
            r_w2c[0][1], r_w2c[1][1], r_w2c[2][1],
            r_w2c[0][2], r_w2c[1][2], r_w2c[2][2],
        };
    }

    std::array<float, 3> NavCamera::worldToCameraTranslation() const {
        const glm::mat3 r_c2w = glm::mat3_cast(c2w_rot_);
        const glm::mat3 r_w2c = glm::transpose(r_c2w);
        const glm::vec3 t = -(r_w2c * pos_);
        return {t.x, t.y, t.z};
    }

    ViewportIntrinsics NavCamera::intrinsicsForSize(const int width, const int height) const {
        const float half_fov_rad = (vfov_deg_ * 0.5f) * (kPi / 180.0f);
        const float fy = (0.5f * static_cast<float>(height)) / std::max(std::tan(half_fov_rad), 1e-4f);
        return ViewportIntrinsics{
            .fx = fy,
            .fy = fy,
            .cx = 0.5f * static_cast<float>(width),
            .cy = 0.5f * static_cast<float>(height),
        };
    }

    bool NavCamera::projectWorldPoint(
        const glm::vec3& world_pt, const ImVec2 rect_min, const ImVec2 rect_max, ImVec2& out_screen) const {
        const float w = rect_max.x - rect_min.x;
        const float h = rect_max.y - rect_min.y;
        if (w <= 1.0f || h <= 1.0f)
            return false;

        const glm::mat3 r_w2c = glm::transpose(glm::mat3_cast(c2w_rot_));
        const glm::vec3 pc = r_w2c * (world_pt - pos_);
        if (pc.z <= 0.05f)
            return false;

        const auto proj = intrinsicsForSize(static_cast<int>(w), static_cast<int>(h));
        out_screen.x = rect_min.x + proj.fx * (pc.x / pc.z) + proj.cx;
        out_screen.y = rect_min.y + proj.fy * (pc.y / pc.z) + proj.cy;
        return true;
    }

    int NavCamera::pickFrustum(
        const ImVec2 mouse_pos,
        const ImVec2 rect_min,
        const ImVec2 rect_max,
        const std::vector<CameraEntry>& cams,
        const float dpi_scale) const {
        if (cams.empty())
            return -1;
        if (mouse_pos.x < rect_min.x || mouse_pos.x > rect_max.x ||
            mouse_pos.y < rect_min.y || mouse_pos.y > rect_max.y) {
            return -1;
        }

        const float max_dist_sq = std::pow(14.0f * dpi_scale, 2.0f);
        float best_dist_sq = max_dist_sq;
        int best_idx = -1;
        for (size_t i = 0; i < cams.size(); ++i) {
            const bool is_active = (static_cast<int>(i) == locked_camera_idx_);
            if (is_active && !gliding_ && glm::length(cams[i].world_pos - pos_) < 0.02f)
                continue;
            ImVec2 s_apex{};
            if (!projectWorldPoint(cams[i].world_pos, rect_min, rect_max, s_apex))
                continue;
            const float dx = s_apex.x - mouse_pos.x;
            const float dy = s_apex.y - mouse_pos.y;
            const float d2 = dx * dx + dy * dy;
            if (d2 < best_dist_sq) {
                best_dist_sq = d2;
                best_idx = static_cast<int>(i);
            }
        }
        return best_idx;
    }

    void NavCamera::drawOverlays(
        ImDrawList* dl,
        const ImVec2 rect_min,
        const ImVec2 rect_max,
        const std::vector<CameraEntry>& cams,
        const bool show_frustums,
        const std::optional<lfs::training::TrainingCropBoxGeometry>& cropbox,
        const bool show_cropbox,
        const int hovered_frustum_idx) const {
        if (!dl)
            return;
        dl->PushClipRect(rect_min, rect_max, true);

        if (show_cropbox && cropbox.has_value()) {
            const glm::mat4 c2w = glm::inverse(cropbox->world_to_cropbox);
            const glm::vec3 mn = cropbox->min;
            const glm::vec3 mx = cropbox->max;
            const glm::vec3 local_corners[8] = {
                {mn.x, mn.y, mn.z}, {mx.x, mn.y, mn.z},
                {mx.x, mx.y, mn.z}, {mn.x, mx.y, mn.z},
                {mn.x, mn.y, mx.z}, {mx.x, mn.y, mx.z},
                {mx.x, mx.y, mx.z}, {mn.x, mx.y, mx.z},
            };
            ImVec2 pts[8]{};
            bool vis[8]{};
            for (int i = 0; i < 8; ++i) {
                const glm::vec4 wp = c2w * glm::vec4(local_corners[i], 1.0f);
                vis[i] = projectWorldPoint(glm::vec3(wp), rect_min, rect_max, pts[i]);
            }
            constexpr int edges[12][2] = {
                {0, 1}, {1, 2}, {2, 3}, {3, 0},
                {4, 5}, {5, 6}, {6, 7}, {7, 4},
                {0, 4}, {1, 5}, {2, 6}, {3, 7},
            };
            const ImU32 box_col = theme::colors::u32(theme::colors::kWarning);
            for (const auto& e : edges) {
                if (vis[e[0]] && vis[e[1]])
                    dl->AddLine(pts[e[0]], pts[e[1]], box_col, 1.5f);
            }
        }

        if (show_frustums && !cams.empty()) {
            const float frustum_depth = std::clamp(orbit_dist_ * 0.045f, 0.08f, 0.65f);
            for (size_t i = 0; i < cams.size(); ++i) {
                const bool is_active = (static_cast<int>(i) == locked_camera_idx_);
                const bool is_hovered = (static_cast<int>(i) == hovered_frustum_idx);
                const auto& c = cams[i];
                // Skip drawing the exact frustum we are currently snapped inside.
                if (is_active && !gliding_ && glm::length(c.world_pos - pos_) < 0.02f)
                    continue;

                const glm::mat3 r_c2w = glm::mat3_cast(c.cam_to_world_rot);
                const float aspect = (c.height > 0 && c.width > 0)
                                         ? (static_cast<float>(c.width) / static_cast<float>(c.height))
                                         : 1.333f;
                const float half_h = frustum_depth * std::tan((c.vfov_deg * 0.5f) * (kPi / 180.0f));
                const float half_w = half_h * aspect;

                const glm::vec3 apex = c.world_pos;
                const glm::vec3 corners_local[4] = {
                    {-half_w, -half_h, frustum_depth},
                    {half_w, -half_h, frustum_depth},
                    {half_w, half_h, frustum_depth},
                    {-half_w, half_h, frustum_depth},
                };

                ImVec2 s_apex{};
                if (!projectWorldPoint(apex, rect_min, rect_max, s_apex))
                    continue;

                ImVec2 s_corners[4]{};
                bool ok = true;
                for (int k = 0; k < 4; ++k) {
                    const glm::vec3 wp = apex + r_c2w * corners_local[k];
                    if (!projectWorldPoint(wp, rect_min, rect_max, s_corners[k])) {
                        ok = false;
                        break;
                    }
                }
                if (!ok)
                    continue;

                ImU32 col = IM_COL32(154, 162, 177, 115);
                float thickness = 1.0f;
                if (is_hovered) {
                    col = theme::colors::u32(theme::colors::kAccentHover);
                    thickness = 2.0f;
                } else if (is_active) {
                    col = theme::colors::u32(theme::colors::kAccent);
                    thickness = 2.0f;
                } else if (c.is_val) {
                    col = IM_COL32(245, 165, 36, 175);
                    thickness = 1.25f;
                }

                for (int k = 0; k < 4; ++k) {
                    dl->AddLine(s_apex, s_corners[k], col, thickness);
                    dl->AddLine(s_corners[k], s_corners[(k + 1) % 4], col, thickness);
                }
                if (is_hovered) {
                    dl->AddCircleFilled(s_apex, 4.0f, col, 12);
                }
            }
        }

        dl->PopClipRect();
    }

    bool NavCamera::drawOrientationGizmo(
        ImDrawList* dl,
        const ImVec2 center,
        const float radius,
        const float dpi_scale,
        const bool allow_click) {
        if (!dl)
            return false;

        struct AxisTip {
            glm::vec3 world_dir;
            const char* label;
            ImU32 color;
            bool positive;
            ImVec2 screen;
            float cam_z;
        };

        const glm::mat3 r_w2c = glm::transpose(glm::mat3_cast(c2w_rot_));
        const ImU32 col_x = IM_COL32(239, 83, 80, 255);
        const ImU32 col_y = IM_COL32(74, 222, 128, 255);
        const ImU32 col_z = IM_COL32(56, 189, 248, 255);

        std::array<AxisTip, 6> tips{{
            {{1.0f, 0.0f, 0.0f}, "X", col_x, true, {}, 0.0f},
            {{-1.0f, 0.0f, 0.0f}, "-X", IM_COL32(239, 83, 80, 125), false, {}, 0.0f},
            {{0.0f, 1.0f, 0.0f}, "Y", col_y, true, {}, 0.0f},
            {{0.0f, -1.0f, 0.0f}, "-Y", IM_COL32(74, 222, 128, 125), false, {}, 0.0f},
            {{0.0f, 0.0f, 1.0f}, "Z", col_z, true, {}, 0.0f},
            {{0.0f, 0.0f, -1.0f}, "-Z", IM_COL32(56, 189, 248, 125), false, {}, 0.0f},
        }};

        const float arm_len = radius * 0.72f;
        for (auto& tip : tips) {
            const glm::vec3 cam_v = r_w2c * tip.world_dir;
            tip.screen = ImVec2(center.x + cam_v.x * arm_len, center.y + cam_v.y * arm_len);
            tip.cam_z = cam_v.z;
        }

        // Back-to-front sort (larger cam_z is further away in OpenCV +Z forward).
        std::sort(tips.begin(), tips.end(), [](const AxisTip& a, const AxisTip& b) {
            return a.cam_z > b.cam_z;
        });

        const ImVec2 mouse = ImGui::GetMousePos();
        const float dx_c = mouse.x - center.x;
        const float dy_c = mouse.y - center.y;
        const bool mouse_inside = (dx_c * dx_c + dy_c * dy_c) <= radius * radius;

        dl->AddCircleFilled(center, radius, IM_COL32(16, 18, 24, mouse_inside ? 210 : 145), 32);
        if (mouse_inside) {
            dl->AddCircle(center, radius, theme::colors::u32(theme::colors::kBorderStrong), 32, 1.0f);
        }

        int hovered_tip = -1;
        const float hit_r_sq = std::pow(10.0f * dpi_scale, 2.0f);
        if (allow_click && mouse_inside) {
            float best_d2 = hit_r_sq;
            for (int i = 0; i < static_cast<int>(tips.size()); ++i) {
                const float dx = mouse.x - tips[i].screen.x;
                const float dy = mouse.y - tips[i].screen.y;
                const float d2 = dx * dx + dy * dy;
                if (d2 < best_d2) {
                    best_d2 = d2;
                    hovered_tip = i;
                }
            }
        }

        ImGui::PushFont(nullptr, theme::kFontSizeSmall);
        for (int i = 0; i < static_cast<int>(tips.size()); ++i) {
            const auto& tip = tips[i];
            const bool is_hov = (i == hovered_tip);
            const float dot_r = (tip.positive ? 7.5f : 5.0f) * dpi_scale * (is_hov ? 1.18f : 1.0f);
            if (tip.positive) {
                dl->AddLine(center, tip.screen, tip.color, std::max(1.5f, 1.8f * dpi_scale));
            }
            dl->AddCircleFilled(tip.screen, dot_r, tip.color, 16);
            if (is_hov) {
                dl->AddCircle(tip.screen, dot_r + 1.5f, IM_COL32(255, 255, 255, 210), 16, 1.2f);
            }
            if (tip.positive) {
                const ImVec2 tsz = ImGui::CalcTextSize(tip.label);
                dl->AddText(ImVec2(tip.screen.x - tsz.x * 0.5f, tip.screen.y - tsz.y * 0.5f),
                            IM_COL32(11, 12, 15, 255), tip.label);
            }
        }
        ImGui::PopFont();

        if (hovered_tip >= 0 && allow_click) {
            ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
            if (ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
                glideToDirection(tips[hovered_tip].world_dir);
            }
        }
        return mouse_inside;
    }

    CameraEntry NavCamera::fromCoreCamera(const lfs::core::Camera& cam, const int index, const bool is_val) {
        CameraEntry e{};
        e.uid = cam.uid();
        e.index = index;
        e.name = cam.image_name();
        e.image_path = cam.image_path();
        e.mask_path = cam.mask_path();
        e.is_val = is_val;
        e.model_type = cam.camera_model_type();
        e.width = cam.camera_width() > 0 ? cam.camera_width() : cam.image_width();
        e.height = cam.camera_height() > 0 ? cam.camera_height() : cam.image_height();
        e.fx = cam.focal_x();
        e.fy = cam.focal_y();
        e.cx = cam.center_x();
        e.cy = cam.center_y();
        e.radial = tensorToFloatVec(cam.radial_distortion());
        e.tangential = tensorToFloatVec(cam.tangential_distortion());

        const auto r_cpu = cam.R().to(lfs::core::Device::CPU).contiguous();
        const auto t_cpu = cam.T().to(lfs::core::Device::CPU).contiguous();
        const float* rp = r_cpu.ptr<float>();
        const float* tp = t_cpu.ptr<float>();
        for (int i = 0; i < 9; ++i)
            e.r_w2c[i] = rp[i];
        for (int i = 0; i < 3; ++i)
            e.t_w2c[i] = tp[i];

        // glm::mat3 constructor takes column vectors; transpose row-major W2C -> C2W directly!
        const glm::mat3 r_c2w(
            glm::vec3(rp[0], rp[1], rp[2]),
            glm::vec3(rp[3], rp[4], rp[5]),
            glm::vec3(rp[6], rp[7], rp[8]));
        e.cam_to_world_rot = glm::normalize(glm::quat_cast(r_c2w));
        e.world_pos = -(r_c2w * glm::vec3(tp[0], tp[1], tp[2]));

        if (e.fy > 1e-3f && e.height > 0) {
            e.vfov_deg = 2.0f * std::atan(0.5f * static_cast<float>(e.height) / e.fy) * (180.0f / kPi);
        } else {
            e.vfov_deg = 55.0f;
        }
        return e;
    }

} // namespace lfs::slim
