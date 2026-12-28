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

namespace geosun::splat::gui {

    namespace {
        constexpr float kPi = 3.14159265358979323846f;

        glm::quat lookRotationOpenCV(
            const glm::vec3& forward_dir,
            const glm::vec3& world_down_hint,
            const std::optional<glm::vec3>& fallback_right_hint = std::nullopt) {
            const float f_len = glm::length(forward_dir);
            const glm::vec3 f = f_len > 1e-6f ? (forward_dir / f_len) : glm::vec3(0.0f, 0.0f, 1.0f);

            glm::vec3 down_ref = world_down_hint;
            if (glm::length(down_ref) < 1e-6f)
                down_ref = glm::vec3(0.0f, 1.0f, 0.0f);
            else
                down_ref = glm::normalize(down_ref);

            // OpenCV camera axes: +X right, +Y down, +Z forward -> right = cross(down, forward)
            glm::vec3 r = glm::cross(down_ref, f);
            if (glm::length(r) < 1e-4f) {
                if (fallback_right_hint.has_value())
                    r = *fallback_right_hint - f * glm::dot(*fallback_right_hint, f);
                if (glm::length(r) < 1e-4f) {
                    const glm::vec3 alt_down =
                        (std::abs(f.z) < 0.9f) ? glm::vec3(0.0f, 0.0f, 1.0f) : glm::vec3(0.0f, 1.0f, 0.0f);
                    r = glm::cross(alt_down, f);
                }
            }
            const float r_len = glm::length(r);
            r = r_len > 1e-6f ? (r / r_len) : glm::vec3(1.0f, 0.0f, 0.0f);
            const glm::vec3 d = glm::normalize(glm::cross(f, r));

            glm::mat3 m;
            m[0] = r;
            m[1] = d;
            m[2] = f;
            return glm::normalize(glm::quat_cast(m));
        }

        glm::vec3 framedCameraPosition(const glm::vec3& center, const float dist, const glm::vec3& world_down) {
            const glm::vec3 ref = (std::abs(world_down.z) < 0.9f) ? glm::vec3(0.0f, 0.0f, 1.0f) : glm::vec3(0.0f, 1.0f, 0.0f);
            const glm::vec3 h_right = glm::normalize(glm::cross(world_down, ref));
            const glm::vec3 h_fwd = glm::normalize(glm::cross(h_right, world_down));
            return center - h_fwd * dist - world_down * (0.35f * dist);
        }

        struct UprightStepResult {
            glm::quat rot;
            float applied_pitch;
        };

        UprightStepResult stepUprightRotation(
            const glm::quat& current_rot,
            const glm::vec3& world_down_hint,
            const float yaw_rad,
            const float pitch_rad) {
            const float wd_len = glm::length(world_down_hint);
            const glm::vec3 world_down = wd_len > 1e-6f ? (world_down_hint / wd_len) : glm::vec3(0.0f, 1.0f, 0.0f);
            const glm::vec3 world_up = -world_down;

            const glm::vec3 r = glm::normalize(current_rot * glm::vec3(1.0f, 0.0f, 0.0f));
            const glm::vec3 d = glm::normalize(current_rot * glm::vec3(0.0f, 1.0f, 0.0f));
            const glm::vec3 f = glm::normalize(current_rot * glm::vec3(0.0f, 0.0f, 1.0f));

            // Keep horizontal heading from camera right axis so vertical views never snap axes.
            glm::vec3 h_right = r - world_up * glm::dot(r, world_up);
            if (glm::length(h_right) < 1e-4f) {
                h_right = glm::cross(world_down, f);
                if (glm::length(h_right) < 1e-4f) {
                    const glm::vec3 d_proj = d - world_up * glm::dot(d, world_up);
                    if (glm::length(d_proj) > 1e-4f)
                        h_right = glm::cross(world_down, glm::normalize(d_proj));
                }
                if (glm::length(h_right) < 1e-4f) {
                    const glm::vec3 ref =
                        (std::abs(world_down.z) < 0.9f) ? glm::vec3(0.0f, 0.0f, 1.0f) : glm::vec3(0.0f, 1.0f, 0.0f);
                    h_right = glm::cross(world_down, ref);
                }
            }
            h_right = glm::normalize(h_right);
            glm::vec3 h_fwd = glm::normalize(glm::cross(h_right, world_down));
            if (glm::dot(f, h_fwd) < -1e-3f) {
                h_right = -h_right;
                h_fwd = -h_fwd;
            }

            const float elev = std::atan2(glm::dot(f, world_up), glm::dot(f, h_fwd));
            constexpr float kMaxElev = 0.5f * kPi - 1e-4f;
            const float new_elev = std::clamp(elev + pitch_rad, -kMaxElev, kMaxElev);

            const glm::quat q_yaw = glm::angleAxis(yaw_rad, world_up);
            const glm::vec3 rot_right = q_yaw * h_right;
            const glm::vec3 new_right = glm::normalize(rot_right - world_up * glm::dot(rot_right, world_up));
            const glm::vec3 new_h_fwd = glm::normalize(glm::cross(new_right, world_down));

            const float c = std::cos(new_elev);
            const float s = std::sin(new_elev);
            const glm::vec3 new_fwd = glm::normalize(c * new_h_fwd + s * world_up);
            const glm::vec3 new_down = glm::normalize(s * new_h_fwd + c * world_down);

            glm::mat3 m;
            m[0] = new_right;
            m[1] = new_down;
            m[2] = new_fwd;
            glm::quat new_rot = glm::normalize(glm::quat_cast(m));
            if (glm::dot(new_rot, current_rot) < 0.0f)
                new_rot = -new_rot;
            return {new_rot, new_elev - elev};
        }

        std::vector<float> tensorToFloatVec(const geosun::splat::core::Tensor& t) {
            std::vector<float> out;
            if (!t.is_valid() || t.numel() == 0)
                return out;
            auto cpu = t.to(geosun::splat::core::Device::CPU).contiguous();
            out.resize(cpu.numel());
            std::memcpy(out.data(), cpu.ptr<float>(), cpu.numel() * sizeof(float));
            return out;
        }
    } // namespace

    namespace {
        void addRadialGradientDisc(
            ImDrawList* dl, const ImVec2 center, const float radius,
            const ImU32 center_col, const ImU32 edge_col, const int segments = 48) {
            if (!dl || radius <= 1.0f || segments < 3)
                return;
            const ImVec2 uv = ImGui::GetFontTexUvWhitePixel();
            dl->PrimReserve(segments * 3, segments + 1);
            const ImDrawIdx center_idx = static_cast<ImDrawIdx>(dl->_VtxCurrentIdx);
            dl->PrimWriteVtx(center, uv, center_col);
            for (int i = 0; i < segments; ++i) {
                const float ang = (2.0f * kPi * static_cast<float>(i)) / static_cast<float>(segments);
                dl->PrimWriteVtx(
                    ImVec2(center.x + std::cos(ang) * radius, center.y + std::sin(ang) * radius),
                    uv, edge_col);
            }
            for (int i = 0; i < segments; ++i) {
                const ImDrawIdx a = static_cast<ImDrawIdx>(center_idx + 1 + i);
                const ImDrawIdx b = static_cast<ImDrawIdx>(center_idx + 1 + ((i + 1) % segments));
                dl->PrimWriteIdx(center_idx);
                dl->PrimWriteIdx(a);
                dl->PrimWriteIdx(b);
            }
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
        const float glow_r = std::min(w, h) * 0.62f;
        addRadialGradientDisc(dl, center, glow_r, IM_COL32(43, 184, 200, 12), IM_COL32(43, 184, 200, 0), 56);
        addRadialGradientDisc(dl, center, glow_r * 0.52f, IM_COL32(58, 198, 214, 7), IM_COL32(58, 198, 214, 0), 48);

        const float step = std::max(18.0f, 28.0f * dpi_scale);
        const float max_dist = std::max(1.0f, std::sqrt(w * w + h * h) * 0.55f);
        const float start_x = rect_min.x + std::fmod(w * 0.5f, step);
        const float start_y = rect_min.y + std::fmod(h * 0.5f, step);
        for (float y = start_y; y < rect_max.y; y += step) {
            const float dy = y - center.y;
            for (float x = start_x; x < rect_max.x; x += step) {
                const float dx = x - center.x;
                const float t = std::clamp(std::sqrt(dx * dx + dy * dy) / max_dist, 0.0f, 1.0f);
                const int alpha = static_cast<int>(std::lround(15.0f - 11.0f * t));
                dl->AddRectFilled(ImVec2(x, y), ImVec2(x + 1.5f, y + 1.5f), IM_COL32(255, 255, 255, alpha));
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

    float NavCamera::panDistance() const noexcept {
        return std::min(orbit_dist_, std::max(scene_extent_ * 1.5f, 2.0f));
    }

    bool NavCamera::hasMomentum() const noexcept {
        return orbit_vel_yaw_ != 0.0f || orbit_vel_pitch_ != 0.0f ||
               glm::dot(pan_velocity_, pan_velocity_) > 0.0f ||
               glm::dot(wasd_velocity_, wasd_velocity_) > 0.0f;
    }

    void NavCamera::clearMomentum() noexcept {
        orbit_vel_yaw_ = 0.0f;
        orbit_vel_pitch_ = 0.0f;
        pan_velocity_ = glm::vec3(0.0f);
        wasd_velocity_ = glm::vec3(0.0f);
        zoom_pivot_pending_ = glm::vec3(0.0f);
        was_orbiting_ = false;
        was_panning_ = false;
        wasd_active_ = false;
    }

    void NavCamera::resetWorldUp() noexcept {
        world_down_ = glm::vec3(0.0f, 1.0f, 0.0f);
    }

    void NavCamera::setWorldUp(const glm::vec3& up) {
        world_down_ = -up;
        c2w_rot_ = lookRotationOpenCV(forwardVec(), world_down_, rightVec());
        home_pos_ = framedCameraPosition(home_target_, home_dist_, world_down_);
        home_rot_ = lookRotationOpenCV(home_target_ - home_pos_, world_down_);
        if (gliding_)
            updateOrbitTargetFromLook();
        gliding_ = false;
        zoom_damping_ = false;
        target_orbit_dist_ = orbit_dist_;
        clearMomentum();
        dirty_ = true;
    }

    void NavCamera::setWorldUpFromCameras(const std::vector<CameraEntry>& cams) {
        if (cams.empty()) {
            resetWorldUp();
            return;
        }
        glm::vec3 sum(0.0f);
        for (const auto& c : cams) {
            sum += c.cam_to_world_rot * glm::vec3(0.0f, 1.0f, 0.0f);
        }
        const float len = glm::length(sum);
        if (!std::isfinite(len) || len <= 0.25f * static_cast<float>(cams.size())) {
            resetWorldUp();
            return;
        }
        glm::vec3 d = sum / len;
        // Snap nearly-cardinal axes so standard Y-up / Z-up datasets stay perfectly level.
        if (std::abs(d.x) > 0.94f)
            d = glm::vec3(d.x >= 0.0f ? 1.0f : -1.0f, 0.0f, 0.0f);
        else if (std::abs(d.y) > 0.94f)
            d = glm::vec3(0.0f, d.y >= 0.0f ? 1.0f : -1.0f, 0.0f);
        else if (std::abs(d.z) > 0.94f)
            d = glm::vec3(0.0f, 0.0f, d.z >= 0.0f ? 1.0f : -1.0f);
        world_down_ = d;
    }

    void NavCamera::applyUprightOrbit(const float yaw_rad, const float pitch_rad) {
        const auto step = stepUprightRotation(c2w_rot_, world_down_, yaw_rad, pitch_rad);
        c2w_rot_ = step.rot;
        pos_ = target_ - forwardVec() * orbit_dist_;
        if ((pitch_rad > 0.0f && step.applied_pitch <= 1e-6f) ||
            (pitch_rad < 0.0f && step.applied_pitch >= -1e-6f)) {
            orbit_vel_pitch_ = 0.0f;
        }
    }

    void NavCamera::applyUprightLook(const float yaw_rad, const float pitch_rad) {
        const auto step = stepUprightRotation(c2w_rot_, world_down_, yaw_rad, pitch_rad);
        c2w_rot_ = step.rot;
        updateOrbitTargetFromLook();
    }

    void NavCamera::resetHome(const std::optional<float> target_vfov) {
        gliding_ = true;
        zoom_damping_ = false;
        clearMomentum();
        glide_elapsed_ = 0.0f;
        glide_start_pos_ = pos_;
        glide_start_rot_ = c2w_rot_;
        glide_start_vfov_ = vfov_deg_;
        glide_end_pos_ = home_pos_;
        glide_end_rot_ = home_rot_;
        glide_end_vfov_ = target_vfov.has_value()
                              ? std::clamp(*target_vfov, 20.0f, 120.0f)
                              : home_vfov_;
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
        scene_extent_ = std::max(diag * 0.5f, 0.5f);
        const float dist = diag * 1.15f;

        target_ = center;
        orbit_dist_ = dist;
        target_orbit_dist_ = dist;
        zoom_damping_ = false;
        clearMomentum();
        pos_ = framedCameraPosition(center, dist, world_down_);
        c2w_rot_ = lookRotationOpenCV(target_ - pos_, world_down_);
        move_speed_ = std::clamp(diag * 0.20f, 0.5f, 30.0f);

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

    void NavCamera::framePointCloud(const geosun::splat::core::PointCloud& pc) {
        if (pc.size() <= 0 || !pc.means.is_valid())
            return;
        auto cpu_means = pc.means.to(geosun::splat::core::Device::CPU).contiguous();
        const float* pts = cpu_means.ptr<float>();
        const int64_t n = pc.size();
        const int64_t step = std::max<int64_t>(1, n / 4096);

        std::vector<float> xs;
        std::vector<float> ys;
        std::vector<float> zs;
        const size_t est = static_cast<size_t>((n + step - 1) / step);
        xs.reserve(est);
        ys.reserve(est);
        zs.reserve(est);

        glm::vec3 raw_min(1e30f);
        glm::vec3 raw_max(-1e30f);
        for (int64_t i = 0; i < n; i += step) {
            const float x = pts[i * 3 + 0];
            const float y = pts[i * 3 + 1];
            const float z = pts[i * 3 + 2];
            if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z))
                continue;
            xs.push_back(x);
            ys.push_back(y);
            zs.push_back(z);
            const glm::vec3 p(x, y, z);
            raw_min = glm::min(raw_min, p);
            raw_max = glm::max(raw_max, p);
        }
        if (xs.empty())
            return;

        glm::vec3 min_pt = raw_min;
        glm::vec3 max_pt = raw_max;
        if (xs.size() >= 20) {
            const size_t lo_idx = xs.size() / 20;
            const size_t hi_idx = xs.size() - 1 - lo_idx;
            auto pct = [&](std::vector<float>& v, const size_t k) {
                std::nth_element(v.begin(), v.begin() + k, v.end());
                return v[k];
            };
            const glm::vec3 p_min(pct(xs, lo_idx), pct(ys, lo_idx), pct(zs, lo_idx));
            const glm::vec3 p_max(pct(xs, hi_idx), pct(ys, hi_idx), pct(zs, hi_idx));
            if (glm::length(p_max - p_min) >= 1e-3f) {
                min_pt = p_min;
                max_pt = p_max;
            }
        }
        frameBounds(min_pt, max_pt);
    }

    void NavCamera::jumpToCamera(const CameraEntry& cam, const int index, const bool match_camera_fov) {
        gliding_ = true;
        zoom_damping_ = false;
        clearMomentum();
        glide_elapsed_ = 0.0f;
        glide_start_pos_ = pos_;
        glide_start_rot_ = c2w_rot_;
        glide_start_vfov_ = vfov_deg_;

        glide_end_pos_ = cam.world_pos;
        glide_end_rot_ = cam.cam_to_world_rot;
        if (match_camera_fov && cam.model_type == geosun::splat::core::CameraModelType::PINHOLE) {
            glide_end_vfov_ = std::clamp(cam.vfov_deg, 20.0f, 120.0f);
        } else {
            glide_end_vfov_ = vfov_deg_;
        }
        orbit_dist_ = std::clamp(scene_extent_ * 0.35f, 1.5f, 8.0f);
        target_orbit_dist_ = orbit_dist_;

        // Keep shortest quaternion path during SLERP.
        if (glm::dot(glide_start_rot_, glide_end_rot_) < 0.0f)
            glide_end_rot_ = -glide_end_rot_;

        locked_camera_idx_ = index;
        dirty_ = true;
    }

    void NavCamera::stepCamera(const std::vector<CameraEntry>& cams, const int delta, const bool match_camera_fov) {
        if (cams.empty())
            return;
        const int count = static_cast<int>(cams.size());
        int next = 0;
        if (locked_camera_idx_ >= 0 && locked_camera_idx_ < count) {
            next = (locked_camera_idx_ + delta % count + count) % count;
        } else {
            next = delta >= 0 ? 0 : (count - 1);
        }
        jumpToCamera(cams[next], next, match_camera_fov);
    }

    void NavCamera::setVfovDeg(const float deg) noexcept {
        vfov_deg_ = std::clamp(deg, 20.0f, 120.0f);
        glide_start_vfov_ = vfov_deg_;
        glide_end_vfov_ = vfov_deg_;
        dirty_ = true;
    }

    void NavCamera::glideToDirection(const glm::vec3& from_target_dir) {
        const float len = glm::length(from_target_dir);
        if (len < 1e-5f)
            return;
        const glm::vec3 dir = from_target_dir / len;

        gliding_ = true;
        zoom_damping_ = false;
        clearMomentum();
        glide_elapsed_ = 0.0f;
        glide_start_pos_ = pos_;
        glide_start_rot_ = c2w_rot_;
        glide_start_vfov_ = vfov_deg_;

        glide_end_pos_ = target_ + dir * orbit_dist_;
        glide_end_rot_ = lookRotationOpenCV(-dir, world_down_, rightVec());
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

    float NavCamera::renderScale(
        const float dt_seconds,
        const double last_full_render_ms,
        const bool training_active,
        const int64_t splat_count,
        const float viewport_w,
        const float viewport_h) {
        if (training_active) {
            float train_preview_scale =
                (splat_count >= 2500000) ? 0.45f :
                (splat_count >= 1000000) ? 0.55f : 0.65f;
            if (viewport_w > 1.0f && viewport_h > 1.0f) {
                const float pixel_budget =
                    (splat_count >= 2500000) ? 320000.0f :
                    (splat_count >= 1000000) ? 420000.0f : 560000.0f;
                const float avail_px = viewport_w * viewport_h;
                train_preview_scale = std::clamp(std::sqrt(pixel_budget / avail_px), 0.35f, 0.75f);
            }
            if (isInteracting()) {
                idle_timer_ = 0.0f;
                if (std::abs(current_scale_ - train_preview_scale) > 0.02f) {
                    current_scale_ = train_preview_scale;
                    dirty_ = true;
                }
                return current_scale_;
            }
            idle_timer_ += dt_seconds;
            if (idle_timer_ >= 0.20f && current_scale_ < 1.0f) {
                current_scale_ = 1.0f;
                dirty_ = true;
            }
            return current_scale_;
        }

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

        const bool keep_orbit = was_orbiting_;
        const bool keep_pan = was_panning_;
        const bool keep_wasd = wasd_active_;
        was_orbiting_ = false;
        was_panning_ = false;
        wasd_active_ = false;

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

        constexpr float kCoastRate = 18.0f;
        const float safe_dt = std::max(0.0f, dt_seconds);

        if (!keep_orbit && (orbit_vel_yaw_ != 0.0f || orbit_vel_pitch_ != 0.0f)) {
            const float decay = std::exp(-safe_dt * kCoastRate);
            const float coast_dt = (1.0f - decay) / kCoastRate;
            applyUprightOrbit(orbit_vel_yaw_ * coast_dt, orbit_vel_pitch_ * coast_dt);
            orbit_vel_yaw_ *= decay;
            orbit_vel_pitch_ *= decay;
            if (std::abs(orbit_vel_yaw_) < 1e-4f && std::abs(orbit_vel_pitch_) < 1e-4f) {
                orbit_vel_yaw_ = 0.0f;
                orbit_vel_pitch_ = 0.0f;
            }
            dirty_ = true;
        }

        if (!keep_pan && glm::length(pan_velocity_) > 0.0f) {
            const float decay = std::exp(-safe_dt * kCoastRate);
            const float coast_dt = (1.0f - decay) / kCoastRate;
            const glm::vec3 step = pan_velocity_ * coast_dt;
            pos_ += step;
            target_ += step;
            pan_velocity_ *= decay;
            if (glm::length(pan_velocity_) < 1e-4f) {
                pan_velocity_ = glm::vec3(0.0f);
            }
            dirty_ = true;
        }

        if (zoom_damping_) {
            const float alpha = 1.0f - std::exp(-20.0f * safe_dt);
            orbit_dist_ += (target_orbit_dist_ - orbit_dist_) * alpha;
            const glm::vec3 pivot_step = zoom_pivot_pending_ * alpha;
            target_ += pivot_step;
            zoom_pivot_pending_ -= pivot_step;
            pos_ = target_ - forwardVec() * orbit_dist_;
            dirty_ = true;
            if (std::abs(orbit_dist_ - target_orbit_dist_) < 1e-4f &&
                glm::length(zoom_pivot_pending_) < 1e-4f) {
                orbit_dist_ = target_orbit_dist_;
                target_ += zoom_pivot_pending_;
                zoom_pivot_pending_ = glm::vec3(0.0f);
                pos_ = target_ - forwardVec() * orbit_dist_;
                zoom_damping_ = false;
            }
        }

        if (!keep_wasd && glm::length(wasd_velocity_) > 0.0f) {
            const float decay = std::exp(-14.0f * safe_dt);
            wasd_velocity_ *= decay;
            const glm::vec3 step = wasd_velocity_ * safe_dt;
            pos_ += step;
            target_ += step;
            const float stop_thresh = std::max(1e-4f, move_speed_ * 0.01f);
            if (glm::length(wasd_velocity_) < stop_thresh) {
                wasd_velocity_ = glm::vec3(0.0f);
            }
            dirty_ = true;
        }
    }

    void NavCamera::handleInput(
        const bool viewport_hovered,
        const bool viewport_active,
        const bool viewport_focused,
        const ImVec2 viewport_size,
        const float dt_seconds) {
        ImGuiIO& io = ImGui::GetIO();
        interacting_ = false;
        mouse_dragging_ = false;

        if (!viewport_hovered && !viewport_active && !viewport_focused) {
            return;
        }

        const bool lmb = ImGui::IsMouseDown(ImGuiMouseButton_Left);
        const bool mmb = ImGui::IsMouseDown(ImGuiMouseButton_Middle);
        const bool rmb = ImGui::IsMouseDown(ImGuiMouseButton_Right);
        const ImVec2 delta = io.MouseDelta;
        const bool moved = (std::abs(delta.x) > 0.01f || std::abs(delta.y) > 0.01f);
        const bool can_drag = viewport_active;
        const bool any_btn = can_drag && (lmb || mmb || rmb);
        if (!any_btn) {
            drag_accum_px_ = 0.0f;
            drag_engaged_ = false;
        } else {
            drag_accum_px_ += std::hypot(delta.x, delta.y);
            if (!drag_engaged_ && drag_accum_px_ >= 2.5f) {
                drag_engaged_ = true;
            }
        }
        mouse_dragging_ = any_btn && drag_engaged_;

        if (mouse_dragging_ && moved) {
            gliding_ = false;
            zoom_damping_ = false;
            zoom_pivot_pending_ = glm::vec3(0.0f);
            target_orbit_dist_ = orbit_dist_;
            locked_camera_idx_ = -1;
            interacting_ = true;
            dirty_ = true;
        }

        if (viewport_hovered && io.MouseWheel != 0.0f) {
            if (rmb) {
                move_speed_ = std::clamp(move_speed_ * std::pow(1.18f, io.MouseWheel), 0.05f, 200.0f);
                speed_toast_timer_ = 1.6f;
            } else {
                gliding_ = false;
                locked_camera_idx_ = -1;
                orbit_vel_yaw_ = 0.0f;
                orbit_vel_pitch_ = 0.0f;
                pan_velocity_ = glm::vec3(0.0f);

                const float min_dist = std::clamp(scene_extent_ * 0.015f, 0.05f, 0.35f);
                const float max_dist = std::max(500.0f, scene_extent_ * 20.0f);
                if (io.MouseWheel > 0.0f) {
                    const float exp_step = target_orbit_dist_ * (1.0f - std::pow(0.86f, io.MouseWheel));
                    const float floor_step = std::max(0.05f, move_speed_ * 0.10f) * io.MouseWheel;
                    const float step = std::max(exp_step, floor_step);
                    if (target_orbit_dist_ - step >= min_dist) {
                        target_orbit_dist_ -= step;
                    } else {
                        const float overshoot = step - std::max(0.0f, target_orbit_dist_ - min_dist);
                        target_orbit_dist_ = min_dist;
                        zoom_pivot_pending_ += forwardVec() * overshoot;
                    }
                } else {
                    zoom_pivot_pending_ = glm::vec3(0.0f);
                    target_orbit_dist_ = std::clamp(
                        target_orbit_dist_ * std::pow(0.86f, io.MouseWheel), min_dist, max_dist);
                }
                zoom_damping_ = true;
                interacting_ = true;
                dirty_ = true;
            }
        }

        const float dt_safe = std::max(dt_seconds, 1.0f / 240.0f);
        const float hold_decay = std::exp(-std::max(0.0f, dt_seconds) * 18.0f);

        if (can_drag && drag_engaged_) {
            if (lmb && !io.KeyShift && !io.KeyCtrl) {
                was_orbiting_ = true;
                pan_velocity_ = glm::vec3(0.0f);
                if (moved) {
                    const float yaw = -delta.x * 0.0050f;
                    const float pitch = -delta.y * 0.0050f;
                    applyUprightOrbit(yaw, pitch);
                    orbit_vel_yaw_ = glm::mix(orbit_vel_yaw_, yaw / dt_safe, 0.35f);
                    orbit_vel_pitch_ = glm::mix(orbit_vel_pitch_, pitch / dt_safe, 0.35f);
                } else {
                    orbit_vel_yaw_ *= hold_decay;
                    orbit_vel_pitch_ *= hold_decay;
                }
            } else if (mmb || (lmb && io.KeyShift)) {
                was_panning_ = true;
                orbit_vel_yaw_ = 0.0f;
                orbit_vel_pitch_ = 0.0f;
                if (moved) {
                    const float visible_h = 2.0f * panDistance() * std::tan(glm::radians(vfov_deg_ * 0.5f));
                    const float pan_scale = visible_h / std::max(viewport_size.y, 1.0f);
                    const glm::vec3 shift = (-rightVec() * delta.x - downVec() * delta.y) * pan_scale;
                    pos_ += shift;
                    target_ += shift;
                    pan_velocity_ = glm::mix(pan_velocity_, shift / dt_safe, 0.35f);
                } else {
                    pan_velocity_ *= hold_decay;
                }
            } else if (rmb) {
                orbit_vel_yaw_ = 0.0f;
                orbit_vel_pitch_ = 0.0f;
                pan_velocity_ = glm::vec3(0.0f);
                if (moved) {
                    const float yaw = -delta.x * 0.0042f;
                    const float pitch = -delta.y * 0.0042f;
                    applyUprightLook(yaw, pitch);
                }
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
                move += worldUpVec();
            if (ImGui::IsKeyDown(ImGuiKey_Q))
                move -= worldUpVec();

            if (glm::length(move) > 1e-4f) {
                const float mult = io.KeyShift ? 2.5f : (io.KeyAlt ? 0.25f : 1.0f);
                const glm::vec3 target_vel = glm::normalize(move) * (move_speed_ * mult);
                const float blend = 1.0f - std::exp(-std::max(0.0f, dt_seconds) * 14.0f);
                wasd_velocity_ = glm::mix(wasd_velocity_, target_vel, blend);
                const glm::vec3 step = wasd_velocity_ * std::max(0.0f, dt_seconds);
                pos_ += step;
                target_ += step;

                wasd_active_ = true;
                gliding_ = false;
                zoom_damping_ = false;
                zoom_pivot_pending_ = glm::vec3(0.0f);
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
        const std::optional<geosun::splat::training::TrainingCropBoxGeometry>& cropbox,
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

    int NavCamera::pickPartitionBlock(
        const ImVec2 mouse_pos,
        const ImVec2 rect_min,
        const ImVec2 rect_max,
        const std::span<const geosun::splat::training::partition::PartitionBlockRuntimeInfo> blocks,
        const int selected_idx,
        const float dpi_scale) const {
        if (blocks.empty()) {
            return -1;
        }
        if (mouse_pos.x < rect_min.x || mouse_pos.x > rect_max.x ||
            mouse_pos.y < rect_min.y || mouse_pos.y > rect_max.y) {
            return -1;
        }
        const float w = rect_max.x - rect_min.x;
        const float h = rect_max.y - rect_min.y;
        if (w <= 1.0f || h <= 1.0f) {
            return -1;
        }

        const glm::mat3 r_w2c = glm::transpose(glm::mat3_cast(c2w_rot_));
        const auto proj = intrinsicsForSize(static_cast<int>(w), static_cast<int>(h));
        constexpr float kNearZ = 0.08f;

        auto project_clipped_seg = [&](const glm::vec3& wa, const glm::vec3& wb, ImVec2& sa, ImVec2& sb) -> bool {
            glm::vec3 ca = r_w2c * (wa - pos_);
            glm::vec3 cb = r_w2c * (wb - pos_);
            if (ca.z <= kNearZ && cb.z <= kNearZ) {
                return false;
            }
            if (ca.z < kNearZ) {
                const float t = (kNearZ - ca.z) / std::max(cb.z - ca.z, 1e-5f);
                ca = ca + t * (cb - ca);
            } else if (cb.z < kNearZ) {
                const float t = (kNearZ - cb.z) / std::max(ca.z - cb.z, 1e-5f);
                cb = cb + t * (ca - cb);
            }
            sa = ImVec2(rect_min.x + proj.fx * (ca.x / ca.z) + proj.cx,
                        rect_min.y + proj.fy * (ca.y / ca.z) + proj.cy);
            sb = ImVec2(rect_min.x + proj.fx * (cb.x / cb.z) + proj.cx,
                        rect_min.y + proj.fy * (cb.y / cb.z) + proj.cy);
            return true;
        };

        auto dist_point_seg_sq = [](const ImVec2 p, const ImVec2 a, const ImVec2 b) noexcept -> float {
            const float vx = b.x - a.x;
            const float vy = b.y - a.y;
            const float wx = p.x - a.x;
            const float wy = p.y - a.y;
            const float len2 = vx * vx + vy * vy;
            const float t = (len2 > 1e-6f) ? std::clamp((wx * vx + wy * vy) / len2, 0.0f, 1.0f) : 0.0f;
            const float dx = p.x - (a.x + t * vx);
            const float dy = p.y - (a.y + t * vy);
            return dx * dx + dy * dy;
        };

        constexpr int kEdges[12][2] = {
            {0, 1}, {1, 2}, {2, 3}, {3, 0},
            {4, 5}, {5, 6}, {6, 7}, {7, 4},
            {0, 4}, {1, 5}, {2, 6}, {3, 7},
        };

        const float pick_thresh_sq = std::pow(10.0f * dpi_scale, 2.0f);
        float best_d2 = pick_thresh_sq;
        int best_idx = -1;

        for (std::size_t bi = 0; bi < blocks.size(); ++bi) {
            const auto& blk = blocks[bi];
            if (blk.status == geosun::splat::training::partition::PartitionBlockStatus::SkippedEmpty &&
                static_cast<int>(bi) != selected_idx) {
                continue;
            }
            const glm::vec3 mn(blk.core_min);
            const glm::vec3 mx(blk.core_max);
            const glm::vec3 corners[8] = {
                {mn.x, mn.y, mn.z}, {mx.x, mn.y, mn.z},
                {mx.x, mx.y, mn.z}, {mn.x, mx.y, mn.z},
                {mn.x, mn.y, mx.z}, {mx.x, mn.y, mx.z},
                {mx.x, mx.y, mx.z}, {mn.x, mx.y, mx.z},
            };
            float min_edge_d2 = best_d2;
            for (const auto& e : kEdges) {
                ImVec2 sa{}, sb{};
                if (!project_clipped_seg(corners[e[0]], corners[e[1]], sa, sb)) {
                    continue;
                }
                const float d2 = dist_point_seg_sq(mouse_pos, sa, sb);
                if (d2 < min_edge_d2) {
                    min_edge_d2 = d2;
                }
            }
            // Also allow picking the projected top-center label point.
            ImVec2 label_pt{};
            if (projectWorldPoint(glm::vec3(0.5f * (mn.x + mx.x), 0.5f * (mn.y + mx.y), mx.z),
                                  rect_min, rect_max, label_pt)) {
                const float dx = mouse_pos.x - label_pt.x;
                const float dy = mouse_pos.y - label_pt.y;
                const float ld2 = dx * dx + dy * dy;
                if (ld2 < min_edge_d2) {
                    min_edge_d2 = ld2;
                }
            }
            if (min_edge_d2 < best_d2) {
                best_d2 = min_edge_d2;
                best_idx = static_cast<int>(bi);
            }
        }
        return best_idx;
    }

    void NavCamera::drawPartitionOverlays(
        ImDrawList* dl,
        const ImVec2 rect_min,
        const ImVec2 rect_max,
        const std::span<const geosun::splat::training::partition::PartitionBlockRuntimeInfo> blocks,
        const int active_idx,
        const int selected_idx,
        const int hovered_idx,
        const bool show_blocks,
        const bool show_halo,
        const float dpi_scale) const {
        if (!dl || blocks.empty() || (!show_blocks && !show_halo)) {
            return;
        }
        const float w = rect_max.x - rect_min.x;
        const float h = rect_max.y - rect_min.y;
        if (w <= 1.0f || h <= 1.0f) {
            return;
        }

        const glm::mat3 r_w2c = glm::transpose(glm::mat3_cast(c2w_rot_));
        const auto proj = intrinsicsForSize(static_cast<int>(w), static_cast<int>(h));
        constexpr float kNearZ = 0.08f;

        auto draw_clipped_edge = [&](const glm::vec3& wa, const glm::vec3& wb,
                                     const ImU32 col, const float thickness, const bool dashed) {
            glm::vec3 ca = r_w2c * (wa - pos_);
            glm::vec3 cb = r_w2c * (wb - pos_);
            if (ca.z <= kNearZ && cb.z <= kNearZ) {
                return;
            }
            if (ca.z < kNearZ) {
                const float t = (kNearZ - ca.z) / std::max(cb.z - ca.z, 1e-5f);
                ca = ca + t * (cb - ca);
            } else if (cb.z < kNearZ) {
                const float t = (kNearZ - cb.z) / std::max(ca.z - cb.z, 1e-5f);
                cb = cb + t * (ca - cb);
            }
            const ImVec2 sa(rect_min.x + proj.fx * (ca.x / ca.z) + proj.cx,
                            rect_min.y + proj.fy * (ca.y / ca.z) + proj.cy);
            const ImVec2 sb(rect_min.x + proj.fx * (cb.x / cb.z) + proj.cx,
                            rect_min.y + proj.fy * (cb.y / cb.z) + proj.cy);
            if (!dashed) {
                dl->AddLine(sa, sb, col, thickness);
                return;
            }
            const float dx = sb.x - sa.x;
            const float dy = sb.y - sa.y;
            const float len = std::hypot(dx, dy);
            if (len < 1.0f) {
                return;
            }
            const float dash = 7.0f * dpi_scale;
            const float gap = 5.0f * dpi_scale;
            const float step = dash + gap;
            const float ux = dx / len;
            const float uy = dy / len;
            const int max_segs = std::min(160, static_cast<int>(std::ceil(len / step)));
            for (int s = 0; s < max_segs; ++s) {
                const float t0 = static_cast<float>(s) * step;
                const float t1 = std::min(len, t0 + dash);
                dl->AddLine(ImVec2(sa.x + ux * t0, sa.y + uy * t0),
                            ImVec2(sa.x + ux * t1, sa.y + uy * t1), col, thickness);
            }
        };

        auto draw_aabb = [&](const glm::dvec3& bmin_d, const glm::dvec3& bmax_d,
                             const ImU32 col, const float thickness, const bool dashed) {
            const glm::vec3 mn(bmin_d);
            const glm::vec3 mx(bmax_d);
            const glm::vec3 c[8] = {
                {mn.x, mn.y, mn.z}, {mx.x, mn.y, mn.z},
                {mx.x, mx.y, mn.z}, {mn.x, mx.y, mn.z},
                {mn.x, mn.y, mx.z}, {mx.x, mn.y, mx.z},
                {mx.x, mx.y, mx.z}, {mn.x, mx.y, mx.z},
            };
            constexpr int kEdges[12][2] = {
                {0, 1}, {1, 2}, {2, 3}, {3, 0},
                {4, 5}, {5, 6}, {6, 7}, {7, 4},
                {0, 4}, {1, 5}, {2, 6}, {3, 7},
            };
            for (const auto& e : kEdges) {
                draw_clipped_edge(c[e[0]], c[e[1]], col, thickness, dashed);
            }
        };

        auto draw_block_pill = [&](const geosun::splat::training::partition::PartitionBlockRuntimeInfo& blk,
                                   const ImU32 border_col, const ImU32 text_col) {
            ImVec2 pt{};
            const glm::vec3 anchor(
                static_cast<float>(0.5 * (blk.core_min.x + blk.core_max.x)),
                static_cast<float>(0.5 * (blk.core_min.y + blk.core_max.y)),
                static_cast<float>(blk.core_max.z));
            if (!projectWorldPoint(anchor, rect_min, rect_max, pt)) {
                return;
            }
            if (pt.x < rect_min.x + 8.0f || pt.x > rect_max.x - 8.0f ||
                pt.y < rect_min.y + 8.0f || pt.y > rect_max.y - 8.0f) {
                return;
            }
            const ImVec2 tsz = ImGui::CalcTextSize(blk.id.c_str());
            const float px = 6.0f * dpi_scale;
            const float py = 2.0f * dpi_scale;
            const ImVec2 pmin(pt.x - tsz.x * 0.5f - px, pt.y - tsz.y * 0.5f - py);
            const ImVec2 pmax(pt.x + tsz.x * 0.5f + px, pt.y + tsz.y * 0.5f + py);
            dl->AddRectFilled(pmin, pmax, IM_COL32(14, 17, 22, 215), 4.0f * dpi_scale);
            dl->AddRect(pmin, pmax, border_col, 4.0f * dpi_scale, 0, 1.0f);
            dl->AddText(ImVec2(pmin.x + px, pmin.y + py), text_col, blk.id.c_str());
        };

        dl->PushClipRect(rect_min, rect_max, true);

        using BlockStatus = geosun::splat::training::partition::PartitionBlockStatus;
        if (show_blocks) {
            // Pass 1: Non-highlighted blocks first so active/selected/hovered render cleanly on top.
            for (std::size_t bi = 0; bi < blocks.size(); ++bi) {
                const int idx = static_cast<int>(bi);
                if (idx == active_idx || idx == selected_idx || idx == hovered_idx) {
                    continue;
                }
                const auto& blk = blocks[bi];
                if (blk.status == BlockStatus::SkippedEmpty) {
                    continue;
                }
                ImU32 col = IM_COL32(142, 152, 168, 95);
                float thick = 1.0f * dpi_scale;
                if (blk.status == BlockStatus::Completed || blk.status == BlockStatus::Resumed) {
                    col = IM_COL32(62, 196, 128, 120);
                    thick = 1.15f * dpi_scale;
                } else if (blk.status == BlockStatus::Failed) {
                    col = IM_COL32(239, 83, 80, 190);
                    thick = 1.4f * dpi_scale;
                } else if (blk.status == BlockStatus::Running) {
                    col = theme::colors::u32(theme::colors::kAccent);
                    thick = 2.0f * dpi_scale;
                }
                draw_aabb(blk.core_min, blk.core_max, col, thick, false);
            }

            // Pass 2: Hovered, selected, and active blocks on top with ID pill.
            const std::array<int, 3> special = {hovered_idx, selected_idx, active_idx};
            for (int k = 0; k < 3; ++k) {
                const int idx = special[k];
                if (idx < 0 || idx >= static_cast<int>(blocks.size())) {
                    continue;
                }
                if ((k == 1 && idx == active_idx) || (k == 0 && (idx == selected_idx || idx == active_idx))) {
                    continue;
                }
                const auto& blk = blocks[static_cast<std::size_t>(idx)];
                const bool is_active = (idx == active_idx);
                const bool is_skipped = (blk.status == BlockStatus::SkippedEmpty);
                const ImU32 col = is_active
                                      ? theme::colors::u32(theme::colors::kAccent)
                                      : (idx == selected_idx
                                             ? theme::colors::u32(theme::colors::kInfo)
                                             : theme::colors::u32(theme::colors::kAccentHover));
                const float thick = is_active ? (2.2f * dpi_scale) : (1.75f * dpi_scale);
                draw_aabb(blk.core_min, blk.core_max, col, thick, is_skipped);
                draw_block_pill(blk, col, theme::colors::u32(theme::colors::kTextPrimary));
            }
        }

        // Halo dashed box: only for active and/or selected block to prevent 16+ overlapping halos.
        if (show_halo) {
            const ImU32 halo_col = IM_COL32(56, 189, 248, 170);
            if (active_idx >= 0 && active_idx < static_cast<int>(blocks.size())) {
                const auto& blk = blocks[static_cast<std::size_t>(active_idx)];
                draw_aabb(blk.halo_min, blk.halo_max, halo_col, 1.3f * dpi_scale, true);
            }
            if (selected_idx >= 0 && selected_idx < static_cast<int>(blocks.size()) && selected_idx != active_idx) {
                const auto& blk = blocks[static_cast<std::size_t>(selected_idx)];
                draw_aabb(blk.halo_min, blk.halo_max, IM_COL32(148, 197, 255, 130), 1.15f * dpi_scale, true);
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
            if (tip.positive || is_hov) {
                const ImVec2 tsz = ImGui::CalcTextSize(tip.label);
                dl->AddText(ImVec2(tip.screen.x - tsz.x * 0.5f, tip.screen.y - tsz.y * 0.5f),
                            IM_COL32(11, 12, 15, 255), tip.label);
            }
        }
        ImGui::PopFont();

        if (hovered_tip >= 0 && allow_click) {
            ImGui::SetMouseCursor(ImGuiMouseCursor_Hand);
            const auto& tip = tips[hovered_tip];
            if (tip.positive) {
                ImGui::SetTooltip("对齐到 +%s 视角", tip.label);
            } else {
                ImGui::SetTooltip("对齐到 %s 视角", tip.label);
            }
            if (ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
                glideToDirection(tip.world_dir);
            }
        }
        return mouse_inside;
    }

    CameraEntry NavCamera::fromCoreCamera(const geosun::splat::core::Camera& cam, const int index, const bool is_val) {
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

        const auto r_cpu = cam.R().to(geosun::splat::core::Device::CPU).contiguous();
        const auto t_cpu = cam.T().to(geosun::splat::core::Device::CPU).contiguous();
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

} // namespace geosun::splat::gui
