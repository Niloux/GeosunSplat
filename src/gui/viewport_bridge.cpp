/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "viewport_bridge.hpp"

#include "core/image_io.hpp"
#include "core/logger.hpp"
#include "core/path_utils.hpp"
#include "training/strategies/istrategy.hpp"

#include <glm/glm.hpp>

#include <algorithm>
#include <cmath>
#include <shared_mutex>

namespace geosun::splat::gui {

    namespace {
        void frameSplatModel(const geosun::splat::core::SplatData& splat, NavCamera& nav) {
            if (splat.size() <= 0 || !splat.means().is_valid())
                return;
            auto cpu_means = splat.means().to(geosun::splat::core::Device::CPU).contiguous();
            const float* pts = cpu_means.ptr<float>();
            const int64_t n = splat.size();
            const int64_t step = std::max<int64_t>(1, n / 4096);

            geosun::splat::core::Tensor cpu_opac;
            const float* opac_ptr = nullptr;
            if (splat.opacity_raw().is_valid() && splat.opacity_raw().numel() >= static_cast<size_t>(n)) {
                cpu_opac = splat.opacity_raw().to(geosun::splat::core::Device::CPU).contiguous();
                opac_ptr = cpu_opac.ptr<float>();
            }
            geosun::splat::core::Tensor cpu_del;
            const bool* del_ptr = nullptr;
            if (splat.deleted_mask_matches_size() && splat.deleted().is_valid()) {
                cpu_del = splat.deleted().to(geosun::splat::core::Device::CPU).contiguous();
                del_ptr = cpu_del.ptr<bool>();
            }

            auto collect_samples = [&](bool filter_low_opacity,
                                       std::vector<float>& xs,
                                       std::vector<float>& ys,
                                       std::vector<float>& zs,
                                       glm::vec3& raw_min,
                                       glm::vec3& raw_max) {
                xs.clear();
                ys.clear();
                zs.clear();
                raw_min = glm::vec3(1e30f);
                raw_max = glm::vec3(-1e30f);
                for (int64_t i = 0; i < n; i += step) {
                    if (del_ptr && del_ptr[i])
                        continue;
                    if (filter_low_opacity && opac_ptr && opac_ptr[i] < -3.5f)
                        continue;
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
            };

            std::vector<float> xs;
            std::vector<float> ys;
            std::vector<float> zs;
            const size_t est = static_cast<size_t>((n + step - 1) / step);
            xs.reserve(est);
            ys.reserve(est);
            zs.reserve(est);

            glm::vec3 raw_min(1e30f);
            glm::vec3 raw_max(-1e30f);
            collect_samples(true, xs, ys, zs, raw_min, raw_max);
            if (xs.size() < 32 && opac_ptr) {
                std::vector<float> fb_xs, fb_ys, fb_zs;
                glm::vec3 fb_min(1e30f), fb_max(-1e30f);
                collect_samples(false, fb_xs, fb_ys, fb_zs, fb_min, fb_max);
                if (fb_xs.size() > xs.size()) {
                    xs.swap(fb_xs);
                    ys.swap(fb_ys);
                    zs.swap(fb_zs);
                    raw_min = fb_min;
                    raw_max = fb_max;
                }
            }
            if (xs.empty())
                return;

            glm::vec3 min_pt = raw_min;
            glm::vec3 max_pt = raw_max;
            if (xs.size() >= 25) {
                // Outlier-resistant [p08, p92] auto-framing matching archive/v2-cleanroom.
                const size_t lo_idx = (xs.size() * 2) / 25;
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
            nav.frameBounds(min_pt, max_pt);
        }
    } // namespace

    void ViewportBridge::syncFromSession(const geosun::splat::app::TrainingSession& session) {
        cameras_.clear();
        if (const auto* scene = session.scenePtr()) {
            const auto all_cams = scene->getAllCameras();
            if (!all_cams.empty()) {
                cameras_.reserve(all_cams.size());
                for (const auto& c : all_cams) {
                    if (!c)
                        continue;
                    const bool is_val = (c->split() == geosun::splat::core::CameraSplit::Eval);
                    cameras_.push_back(NavCamera::fromCoreCamera(*c, static_cast<int>(cameras_.size()), is_val));
                }
                return;
            }
        }

        const auto& standalone_cams = session.standaloneCameras();
        if (!standalone_cams.empty()) {
            cameras_.reserve(standalone_cams.size());
            for (const auto& c : standalone_cams) {
                if (!c)
                    continue;
                cameras_.push_back(NavCamera::fromCoreCamera(*c, static_cast<int>(cameras_.size()), false));
            }
        }
    }

    void ViewportBridge::syncRenderSettingsFromParams(
        const geosun::splat::core::param::TrainingParameters& params,
        RenderSettings& settings) const {
        settings.use_gut = true;
        settings.show_skybox = (params.optimization.bg_mode == geosun::splat::core::param::BackgroundMode::Skybox);
        settings.enable_sb = (params.optimization.sb_lobes > 0);
        settings.apply_ppisp = params.optimization.ppisp_active();
    }

    bool ViewportBridge::usesStandaloneWorldUp(const geosun::splat::app::TrainingSession& session) const noexcept {
        return cameras_.empty() && session.hasStandaloneFile() && session.hasRenderableContent();
    }

    void ViewportBridge::setStandaloneWorldUp(const glm::vec3& up, NavCamera& nav) {
        if (standalone_world_up_ == up)
            return;
        standalone_world_up_ = up;
        nav.setWorldUp(up);
    }

    void ViewportBridge::resetStandaloneWorldUp(NavCamera& nav) {
        setStandaloneWorldUp(kDefaultStandaloneWorldUp, nav);
    }

    void ViewportBridge::frameLoadedContent(
        const geosun::splat::app::TrainingSession& session,
        NavCamera& nav,
        RenderSettings& settings) const {
        if (!session.hasSplats() && session.hasPointCloud()) {
            settings.display_mode = DisplayMode::PointCloud;
        } else {
            settings.display_mode = DisplayMode::RGB;
        }
        reframeContent(session, nav);
    }

    void ViewportBridge::reframeContent(
        const geosun::splat::app::TrainingSession& session,
        NavCamera& nav) const {
        if (!cameras_.empty()) {
            nav.setWorldUpFromCameras(cameras_);
        } else if (usesStandaloneWorldUp(session)) {
            nav.setWorldUp(standalone_world_up_);
        } else {
            nav.resetWorldUp();
        }

        if (const auto* splat = session.standaloneSplatPtr(); splat != nullptr && splat->size() > 0) {
            if (session.hasStreamingRadPreview()) {
                if (const auto ps = session.partitionSnapshot();
                    ps.has_value() && ps->world_max.x > ps->world_min.x && ps->world_max.y > ps->world_min.y) {
                    nav.frameBounds(glm::vec3(ps->world_min), glm::vec3(ps->world_max));
                } else if (!cameras_.empty()) {
                    nav.frameCameras(cameras_);
                } else {
                    frameSplatModel(*splat, nav);
                }
            } else {
                frameSplatModel(*splat, nav);
            }
        } else if (session.isPartitionTrainingActive()) {
            bool framed = false;
            (void)session.withActivePartitionTrainer([&](const geosun::splat::training::Trainer& trainer) {
                std::shared_lock<std::shared_mutex> render_lock(trainer.getRenderMutex());
                std::shared_lock<std::shared_mutex> access_lock(trainer.getModelAccessMutex());
                const auto& mdl = trainer.get_strategy().get_model();
                if (mdl.size() > 0) {
                    frameSplatModel(mdl, nav);
                    framed = true;
                }
            });
            if (!framed) {
                if (const auto* pc = session.initialPointCloudPtr(); pc != nullptr && pc->size() > 0) {
                    nav.framePointCloud(*pc);
                } else {
                    nav.frameCameras(cameras_);
                }
            }
        } else if (const auto* trainer = session.trainerPtr()) {
            std::shared_lock<std::shared_mutex> render_lock(trainer->getRenderMutex());
            std::shared_lock<std::shared_mutex> access_lock(trainer->getModelAccessMutex());
            const auto& mdl = trainer->get_strategy().get_model();
            if (mdl.size() > 0) {
                frameSplatModel(mdl, nav);
            } else if (const auto* pc = session.initialPointCloudPtr(); pc != nullptr && pc->size() > 0) {
                nav.framePointCloud(*pc);
            } else {
                nav.frameCameras(cameras_);
            }
        } else if (const auto* pc = session.initialPointCloudPtr(); pc != nullptr && pc->size() > 0) {
            nav.framePointCloud(*pc);
        } else {
            nav.frameCameras(cameras_);
        }

        nav.markDirty();
    }

    bool ViewportBridge::renderViewport(
        geosun::splat::app::TrainingSession& session,
        CudaViewportRenderer& renderer,
        ID3D11Device* d3d_device,
        CudaD3D11Texture& target,
        const NavCamera& nav,
        const int width,
        const int height,
        const RenderSettings& settings,
        std::string& error_out,
        const bool skip_if_rad_unchanged,
        bool* const out_skipped) const {
        if (out_skipped != nullptr) {
            *out_skipped = false;
        }
        const CameraEntry* locked_cam = nullptr;
        const int cam_idx = nav.lockedCameraIndex();
        if (cam_idx >= 0 && cam_idx < static_cast<int>(cameras_.size())) {
            locked_cam = &cameras_[cam_idx];
        }

        const auto* pc = session.initialPointCloudPtr();
        const bool has_initial_pc = (pc != nullptr && pc->size() > 0);
        const bool want_initial_pc =
            (settings.display_mode == DisplayMode::PointCloud) &&
            has_initial_pc &&
            (settings.point_cloud_source == PointCloudSource::Initial || !session.hasSplats());
        if (want_initial_pc) {
            return renderer.renderPointCloud(
                d3d_device, target, *pc, nav, width, height, settings, error_out, locked_cam);
        }

        if (session.isPartitionTrainingActive()) {
            bool rendered = false;
            bool ok = false;
            (void)session.withActivePartitionTrainer([&](geosun::splat::training::Trainer& trainer) {
                rendered = true;
                ok = renderer.renderTrainer(
                    d3d_device, target, trainer, nav, locked_cam, width, height, settings, error_out);
            });
            if (rendered && ok) {
                return true;
            }
            if (pc && pc->size() > 0) {
                return renderer.renderPointCloud(
                    d3d_device, target, *pc, nav, width, height, settings, error_out, locked_cam);
            }
            return ok;
        }

        if (auto* trainer = session.trainerPtr()) {
            const bool ok = renderer.renderTrainer(
                d3d_device, target, *trainer, nav, locked_cam, width, height, settings, error_out);
            if (!ok && pc && pc->size() > 0) {
                return renderer.renderPointCloud(
                    d3d_device, target, *pc, nav, width, height, settings, error_out, locked_cam);
            }
            return ok;
        }

        if (auto* splat = session.standaloneSplatPtr()) {
            if (splat->size() > 0) {
                return renderer.renderStandaloneSplat(
                    d3d_device,
                    target,
                    *splat,
                    nav,
                    locked_cam,
                    width,
                    height,
                    settings,
                    error_out,
                    skip_if_rad_unchanged,
                    out_skipped);
            }
        }

        if (pc && pc->size() > 0) {
            return renderer.renderPointCloud(
                d3d_device, target, *pc, nav, width, height, settings, error_out, locked_cam);
        }
        return false;
    }

    bool ViewportBridge::saveScreenshotPng(
        const CudaD3D11Texture& tex,
        const std::filesystem::path& path,
        std::string& error_out) const {
        if (path.empty()) {
            error_out = "截图保存路径为空";
            return false;
        }
        std::vector<uint8_t> rgba;
        int w = 0, h = 0;
        if (!tex.readbackRgba8(rgba, w, h) || w <= 0 || h <= 0) {
            error_out = "当前视口没有可保存的画面";
            return false;
        }
        if (!geosun::splat::core::save_png(path, rgba.data(), w, h, 4, 8, 6)) {
            error_out = "保存 PNG 截图失败: " + geosun::splat::core::path_to_utf8(path);
            return false;
        }
        LOG_INFO("Saved screenshot {}x{} to {}", w, h, geosun::splat::core::path_to_utf8(path));
        return true;
    }

} // namespace geosun::splat::gui
