/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "gui/mesh_viewer/mesh_viewport_controller.hpp"

#include "core/native_fs.hpp"
#include "core/path_utils.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <format>
#include <utility>

namespace geosun::splat::gui {

    namespace {

        constexpr std::size_t kMinVramBudgetBytes = 256ULL * 1024ULL * 1024ULL;
        constexpr std::size_t kMaxVramBudgetBytes = 1024ULL * 1024ULL * 1024ULL;
        constexpr std::size_t kDefaultVramBudgetBytes = 512ULL * 1024ULL * 1024ULL;

        [[nodiscard]] std::string to_lower_ascii(std::string s) {
            for (char& ch : s) {
                ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
            }
            return s;
        }

        [[nodiscard]] std::size_t compute_vram_budget(const std::size_t dxgi_budget_bytes) noexcept {
            if (dxgi_budget_bytes == 0u) {
                return kDefaultVramBudgetBytes;
            }
            const std::size_t pct35 =
                (dxgi_budget_bytes / 100u) * 35u + ((dxgi_budget_bytes % 100u) * 35u) / 100u;
            return std::clamp(pct35, kMinVramBudgetBytes, kMaxVramBudgetBytes);
        }

        [[nodiscard]] float compute_scene_diag(
            const glm::dvec3& aabb_min,
            const glm::dvec3& aabb_max) noexcept {
            const double d = glm::length(aabb_max - aabb_min);
            if (!std::isfinite(d) || d < 1e-4) {
                return 1.0f;
            }
            return static_cast<float>(d);
        }

        [[nodiscard]] std::string make_display_name(const std::filesystem::path& path) {
            const auto name = path.filename();
            if (!name.empty()) {
                return core::path_to_utf8(name);
            }
            return core::path_to_utf8(path);
        }

        [[nodiscard]] bool render_settings_equal(
            const MeshRenderSettings& a,
            const MeshRenderSettings& b) noexcept {
            return a.display_mode == b.display_mode &&
                   a.wireframe_overlay == b.wireframe_overlay &&
                   a.backface_culling == b.backface_culling &&
                   a.lod_bias == b.lod_bias &&
                   a.lod_freeze == b.lod_freeze &&
                   a.bg_rgb[0] == b.bg_rgb[0] &&
                   a.bg_rgb[1] == b.bg_rgb[1] &&
                   a.bg_rgb[2] == b.bg_rgb[2];
        }

        [[nodiscard]] bool camera_params_equal(
            const MeshCameraParams& a,
            const MeshCameraParams& b) noexcept {
            for (std::size_t i = 0u; i < a.r_w2c.size(); ++i) {
                if (a.r_w2c[i] != b.r_w2c[i]) {
                    return false;
                }
            }
            return a.cam_world.x == b.cam_world.x &&
                   a.cam_world.y == b.cam_world.y &&
                   a.cam_world.z == b.cam_world.z &&
                   a.fx == b.fx &&
                   a.fy == b.fy &&
                   a.cx == b.cx &&
                   a.cy == b.cy &&
                   a.width == b.width &&
                   a.height == b.height &&
                   a.near_z == b.near_z &&
                   a.forced_perspective_fallback == b.forced_perspective_fallback;
        }

    } // namespace

    MeshViewportController::~MeshViewportController() {
        shutdown();
    }

    bool MeshViewportController::initialize(
        ID3D11Device* device,
        ID3D11DeviceContext* context,
        std::string& error_out) {
        shutdown();
        return renderer_.initialize(device, context, error_out);
    }

    void MeshViewportController::cancelAndJoinLoad() noexcept {
        load_generation_.fetch_add(1u, std::memory_order_acq_rel);
        load_stop_source_.request_stop();
        if (load_thread_.joinable()) {
            load_thread_.request_stop();
            load_thread_.join();
        }
        loading_.store(false, std::memory_order_release);
        std::lock_guard<std::mutex> lk(load_mutex_);
        pending_load_.reset();
    }

    void MeshViewportController::clearActiveAsset() noexcept {
        if (streamer_) {
            streamer_->unload(renderer_);
        }
        if (ply_handle_ != 0u) {
            renderer_.release_tile(ply_handle_);
            ply_handle_ = 0u;
        }
        renderer_.release_all_tiles();
        ply_triangle_count_ = 0u;
        draw_items_.clear();
        active_kind_ = MeshAssetKind::None;
        is_overlay_layer_ = false;
        scene_origin_ = glm::dvec3(0.0);
        scene_diag_ = 1.0f;
        world_aabb_min_ = glm::dvec3(0.0);
        world_aabb_max_ = glm::dvec3(0.0);
        bounds_ready_ = false;
        deferred_frame_pending_ = false;
        has_prev_render_state_ = false;
        info_ = MeshAssetInfo{};
    }

    void MeshViewportController::unload() {
        cancelAndJoinLoad();
        clearActiveAsset();
    }

    void MeshViewportController::shutdown() {
        cancelAndJoinLoad();
        clearActiveAsset();
        if (streamer_) {
            streamer_->shutdown(renderer_);
            streamer_.reset();
        }
        renderer_.shutdown();
    }

    bool MeshViewportController::startLoad(
        const std::filesystem::path& path,
        const bool as_overlay_layer,
        const std::size_t dxgi_budget_bytes,
        std::string& error_out) {
        if (!renderer_.initialized()) {
            error_out = "MeshViewportController is not initialized";
            return false;
        }
        if (path.empty()) {
            error_out = "Mesh path is empty";
            return false;
        }
        std::error_code ec;
        if (!core::native_fs::exists(path, ec) || ec) {
            error_out = std::format("Mesh path does not exist: {}", core::path_to_utf8(path));
            return false;
        }

        MeshAssetKind kind = MeshAssetKind::None;
        if (core::native_fs::is_directory(path, ec) && !ec) {
            if (!mesh::is_osgb_directory(path)) {
                error_out = std::format(
                    "Directory is not a valid OSGB scene: {}", core::path_to_utf8(path));
                return false;
            }
            kind = MeshAssetKind::Osgb;
        } else {
            ec.clear();
            if (!core::native_fs::is_regular_file(path, ec) || ec) {
                error_out = std::format(
                    "Mesh path is neither a regular file nor a directory: {}",
                    core::path_to_utf8(path));
                return false;
            }
            const std::string ext = to_lower_ascii(core::path_to_utf8(path.extension()));
            if (ext == ".osgb") {
                kind = MeshAssetKind::Osgb;
            } else if (ext == ".ply") {
                kind = MeshAssetKind::Ply;
            } else {
                error_out = std::format(
                    "Unsupported mesh format '{}'. Expected .ply, .osgb, or an OSGB directory",
                    core::path_to_utf8(path));
                return false;
            }
        }

        cancelAndJoinLoad();
        clearActiveAsset();

        const std::size_t vram_budget = compute_vram_budget(dxgi_budget_bytes);
        const std::string display_name = make_display_name(path);
        const std::uint64_t gen = load_generation_.load(std::memory_order_acquire);

        info_.source_path = path;
        info_.display_name = display_name;
        info_.is_overlay_layer = as_overlay_layer;
        info_.vram_budget_bytes = vram_budget;
        info_.loading = true;
        loading_.store(true, std::memory_order_release);

        load_stop_source_ = std::stop_source{};
        const std::stop_token ext_stop = load_stop_source_.get_token();

        load_thread_ = std::jthread(
            [this, gen, ext_stop, path, kind, as_overlay_layer, vram_budget, display_name](
                std::stop_token thread_stop) {
                PendingLoad out;
                out.generation = gen;
                out.kind = kind;
                out.is_overlay = as_overlay_layer;
                out.vram_budget_bytes = vram_budget;
                out.path = path;
                out.display_name = display_name;

                auto cancelled = [&]() noexcept {
                    return ext_stop.stop_requested() ||
                           thread_stop.stop_requested() ||
                           load_generation_.load(std::memory_order_acquire) != gen;
                };

                try {
                    if (kind == MeshAssetKind::Ply) {
                        const auto probe = mesh::probe_ply_is_triangle_mesh(path);
                        if (cancelled()) {
                            return;
                        }
                        if (!probe) {
                            out.error = probe.error();
                        } else if (!*probe) {
                            out.error = std::format(
                                "PLY file '{}' is not a triangle mesh", core::path_to_utf8(path));
                        } else {
                            auto loaded = mesh::load_ply_mesh(path);
                            if (cancelled()) {
                                return;
                            }
                            if (!loaded) {
                                out.error = loaded.error();
                            } else {
                                out.ply = std::move(*loaded);
                                out.success = true;
                            }
                        }
                    } else {
                        auto manifest = mesh::open_osgb_root(path);
                        if (cancelled()) {
                            return;
                        }
                        if (!manifest) {
                            out.error = manifest.error();
                        } else {
                            out.manifest = std::move(*manifest);
                            out.success = true;
                        }
                    }
                } catch (const std::exception& ex) {
                    out.success = false;
                    out.error = ex.what();
                }

                std::lock_guard<std::mutex> lk(load_mutex_);
                if (cancelled()) {
                    return;
                }
                pending_load_ = std::move(out);
                loading_.store(false, std::memory_order_release);
            });
        return true;
    }

    void MeshViewportController::syncInfoFromStreamerStats(const OsgbStreamStats& st) {
        info_.known_tiles = st.known_nodes;
        info_.resident_tiles = st.resident_nodes;
        info_.drawn_tiles = st.drawn_nodes;
        info_.queued_tiles = st.queued_jobs;
        info_.failed_tiles = st.failed_nodes;
        info_.vram_budget_bytes = st.vram_budget_bytes;
        info_.bounds_ready = st.bounds_ready;
        info_.world_aabb_min = st.world_aabb_min;
        info_.world_aabb_max = st.world_aabb_max;
        info_.gpu_bytes = renderer_.total_gpu_bytes();
    }

    MeshLoadResult MeshViewportController::pollLoadCompletion() {
        std::optional<PendingLoad> ready;
        {
            std::lock_guard<std::mutex> lk(load_mutex_);
            if (pending_load_.has_value()) {
                ready = std::move(pending_load_);
                pending_load_.reset();
            }
        }

        if (ready.has_value()) {
            if (load_thread_.joinable()) {
                load_thread_.join();
            }
            if (ready->generation != load_generation_.load(std::memory_order_acquire)) {
                return {};
            }

            MeshLoadResult res;
            res.completed = true;
            res.is_overlay = ready->is_overlay;
            res.path = ready->path;
            res.display_name = ready->display_name;

            if (!ready->success) {
                clearActiveAsset();
                res.success = false;
                res.error = ready->error;
                return res;
            }

            if (ready->kind == MeshAssetKind::Ply) {
                if (!ready->ply.has_value()) {
                    clearActiveAsset();
                    res.success = false;
                    res.error = "Internal error: PLY load completed without payload";
                    return res;
                }
                std::size_t uploaded_bytes = 0u;
                auto handle = renderer_.upload_ply(*ready->ply, uploaded_bytes);
                if (!handle) {
                    clearActiveAsset();
                    res.success = false;
                    res.error = handle.error();
                    return res;
                }

                ply_handle_ = *handle;
                ply_triangle_count_ = ready->ply->mesh.faces.size();
                active_kind_ = MeshAssetKind::Ply;
                is_overlay_layer_ = ready->is_overlay;
                world_aabb_min_ = ready->ply->bounds_min;
                world_aabb_max_ = ready->ply->bounds_max;
                bounds_ready_ = true;
                scene_origin_ = ready->is_overlay
                                    ? glm::dvec3(0.0)
                                    : (0.5 * (world_aabb_min_ + world_aabb_max_));
                scene_diag_ = compute_scene_diag(world_aabb_min_, world_aabb_max_);
                deferred_frame_pending_ = false;
                has_prev_render_state_ = false;
                draw_items_.clear();
                draw_items_.push_back(OsgbDrawItem{.gpu_handle = ply_handle_, .lod_depth = 0});

                info_ = MeshAssetInfo{};
                info_.kind = MeshAssetKind::Ply;
                info_.source_path = ready->path;
                info_.display_name = ready->display_name;
                info_.vertex_count = ready->ply->mesh.vertices.size();
                info_.triangle_count = ply_triangle_count_;
                info_.gpu_bytes = renderer_.total_gpu_bytes();
                info_.vram_budget_bytes = ready->vram_budget_bytes;
                info_.is_overlay_layer = ready->is_overlay;
                info_.loading = false;
                info_.world_aabb_min = world_aabb_min_;
                info_.world_aabb_max = world_aabb_max_;
                info_.bounds_ready = true;

                res.success = true;
                res.frame_needed = !ready->is_overlay;
                res.local_bounds_min = glm::vec3(world_aabb_min_ - scene_origin_);
                res.local_bounds_max = glm::vec3(world_aabb_max_ - scene_origin_);
                return res;
            }

            if (!ready->manifest.has_value()) {
                clearActiveAsset();
                res.success = false;
                res.error = "Internal error: OSGB load completed without manifest";
                return res;
            }
            if (!streamer_) {
                streamer_ = std::make_unique<OsgbLodStreamer>();
            }
            std::string srs;
            std::optional<glm::dvec3> srs_origin;
            if (ready->manifest->metadata.has_value()) {
                srs = ready->manifest->metadata->srs;
                srs_origin = ready->manifest->metadata->srs_origin;
            }

            streamer_->open(std::move(*ready->manifest), ready->vram_budget_bytes);
            active_kind_ = MeshAssetKind::Osgb;
            is_overlay_layer_ = ready->is_overlay;
            draw_items_.clear();
            has_prev_render_state_ = false;

            const OsgbStreamStats st = streamer_->stats();
            info_ = MeshAssetInfo{};
            info_.kind = MeshAssetKind::Osgb;
            info_.source_path = ready->path;
            info_.display_name = ready->display_name;
            info_.is_overlay_layer = ready->is_overlay;
            info_.loading = false;
            info_.srs = std::move(srs);
            info_.srs_origin = srs_origin;
            syncInfoFromStreamerStats(st);

            if (st.bounds_ready) {
                world_aabb_min_ = st.world_aabb_min;
                world_aabb_max_ = st.world_aabb_max;
                bounds_ready_ = true;
                scene_origin_ = ready->is_overlay
                                    ? glm::dvec3(0.0)
                                    : (0.5 * (world_aabb_min_ + world_aabb_max_));
                scene_diag_ = compute_scene_diag(world_aabb_min_, world_aabb_max_);
                deferred_frame_pending_ = false;
                res.frame_needed = !ready->is_overlay;
                res.local_bounds_min = glm::vec3(world_aabb_min_ - scene_origin_);
                res.local_bounds_max = glm::vec3(world_aabb_max_ - scene_origin_);
            } else {
                world_aabb_min_ = glm::dvec3(0.0);
                world_aabb_max_ = glm::dvec3(0.0);
                bounds_ready_ = false;
                scene_origin_ = glm::dvec3(0.0);
                scene_diag_ = 1.0f;
                deferred_frame_pending_ = !ready->is_overlay;
                res.frame_needed = false;
            }
            res.success = true;
            return res;
        }

        if (active_kind_ == MeshAssetKind::Osgb && deferred_frame_pending_ && streamer_) {
            const OsgbStreamStats st = streamer_->stats();
            if (st.bounds_ready) {
                deferred_frame_pending_ = false;
                world_aabb_min_ = st.world_aabb_min;
                world_aabb_max_ = st.world_aabb_max;
                bounds_ready_ = true;
                scene_origin_ = is_overlay_layer_
                                    ? glm::dvec3(0.0)
                                    : (0.5 * (world_aabb_min_ + world_aabb_max_));
                scene_diag_ = compute_scene_diag(world_aabb_min_, world_aabb_max_);
                syncInfoFromStreamerStats(st);
                has_prev_render_state_ = false;

                MeshLoadResult deferred;
                deferred.completed = true;
                deferred.success = true;
                deferred.is_overlay = is_overlay_layer_;
                deferred.frame_needed = !is_overlay_layer_;
                deferred.path = info_.source_path;
                deferred.display_name = info_.display_name;
                deferred.local_bounds_min = glm::vec3(world_aabb_min_ - scene_origin_);
                deferred.local_bounds_max = glm::vec3(world_aabb_max_ - scene_origin_);
                return deferred;
            }
        }

        return {};
    }

    bool MeshViewportController::updateAndRender(
        const NavCamera& nav,
        const CameraEntry* locked_cam,
        const ViewportLensMode lens_mode,
        const int width,
        const int height,
        const MeshRenderSettings& settings,
        const bool force_render,
        std::string& error_out) {
        if (!renderer_.initialized()) {
            error_out = "MeshViewportController is not initialized";
            return false;
        }
        if (width <= 0 || height <= 0) {
            error_out = std::format("Invalid mesh viewport dimensions {}x{}", width, height);
            return false;
        }
        if (!hasContent()) {
            error_out = "No mesh content loaded";
            return false;
        }

        const MeshCameraParams cam = compute_mesh_camera_params(
            nav, locked_cam, lens_mode, scene_origin_, scene_diag_, width, height);
        info_.forced_perspective_fallback = cam.forced_perspective_fallback;

        bool needs_redraw = false;
        if (active_kind_ == MeshAssetKind::Osgb) {
            if (!streamer_) {
                error_out = "Internal error: OSGB streamer is not initialized";
                return false;
            }
            needs_redraw = streamer_->update_and_collect(cam, settings, renderer_, draw_items_);
            const OsgbStreamStats st = streamer_->stats();
            syncInfoFromStreamerStats(st);
            if (st.bounds_ready && !bounds_ready_) {
                world_aabb_min_ = st.world_aabb_min;
                world_aabb_max_ = st.world_aabb_max;
                bounds_ready_ = true;
                scene_diag_ = compute_scene_diag(world_aabb_min_, world_aabb_max_);
            }
        }

        const bool settings_changed =
            !has_prev_render_state_ ||
            !render_settings_equal(settings, last_settings_) ||
            !camera_params_equal(cam, last_cam_);

        if (!force_render && !needs_redraw && renderer_.valid() &&
            width == renderer_.width() && height == renderer_.height() &&
            !settings_changed) {
            info_.gpu_bytes = renderer_.total_gpu_bytes();
            return true;
        }

        if (!renderer_.render(cam, settings, draw_items_, error_out)) {
            has_prev_render_state_ = false;
            return false;
        }

        has_prev_render_state_ = true;
        last_settings_ = settings;
        last_cam_ = cam;
        info_.gpu_bytes = renderer_.total_gpu_bytes();
        info_.triangle_count = (active_kind_ == MeshAssetKind::Osgb)
                                   ? renderer_.last_rendered_triangles()
                                   : ply_triangle_count_;
        return true;
    }

    bool MeshViewportController::saveScreenshotPng(
        const std::filesystem::path& path,
        std::string& error_out) const {
        return renderer_.save_screenshot_png(path, error_out);
    }

    MeshAssetInfo MeshViewportController::info() const {
        MeshAssetInfo out = info_;
        out.loading = loading_.load(std::memory_order_acquire);
        out.gpu_bytes = renderer_.total_gpu_bytes();
        return out;
    }

} // namespace geosun::splat::gui
