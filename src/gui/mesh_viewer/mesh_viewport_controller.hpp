/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "gui/mesh_viewer/d3d11_mesh_renderer.hpp"
#include "gui/mesh_viewer/mesh_render_types.hpp"
#include "gui/mesh_viewer/osgb_lod_streamer.hpp"
#include "gui/nav_camera.hpp"
#include "mesh/reader/osgb_reader.hpp"
#include "mesh/reader/ply_mesh_reader.hpp"

#include <glm/glm.hpp>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <stop_token>
#include <string>
#include <thread>
#include <vector>

namespace geosun::splat::gui {

    enum class MeshAssetKind {
        None,
        Ply,
        Osgb,
    };

    struct MeshAssetInfo {
        MeshAssetKind kind = MeshAssetKind::None;
        std::filesystem::path source_path;
        std::string display_name;
        std::uint32_t osg_version = 0;
        std::size_t vertex_count = 0;
        std::size_t triangle_count = 0;
        std::size_t known_tiles = 0;
        std::size_t resident_tiles = 0;
        std::size_t drawn_tiles = 0;
        std::size_t queued_tiles = 0;
        std::size_t failed_tiles = 0;
        std::size_t gpu_bytes = 0;
        std::size_t vram_budget_bytes = 0;
        bool is_overlay_layer = false;
        bool loading = false;
        bool forced_perspective_fallback = false;
        std::string srs;
        std::optional<glm::dvec3> srs_origin;
        glm::dvec3 world_aabb_min{0.0};
        glm::dvec3 world_aabb_max{0.0};
        bool bounds_ready = false;
    };

    struct MeshLoadResult {
        bool completed = false;
        bool success = false;
        bool is_overlay = false;
        bool frame_needed = false;
        std::filesystem::path path;
        std::string display_name;
        glm::vec3 local_bounds_min{0.0f};
        glm::vec3 local_bounds_max{0.0f};
        std::string error;
    };

    class MeshViewportController {
    public:
        MeshViewportController() = default;
        ~MeshViewportController();

        MeshViewportController(const MeshViewportController&) = delete;
        MeshViewportController& operator=(const MeshViewportController&) = delete;
        MeshViewportController(MeshViewportController&&) = delete;
        MeshViewportController& operator=(MeshViewportController&&) = delete;

        bool initialize(ID3D11Device* device, ID3D11DeviceContext* context, std::string& error_out);
        void shutdown();

        bool startLoad(
            const std::filesystem::path& path,
            bool as_overlay_layer,
            std::size_t dxgi_budget_bytes,
            std::string& error_out);
        void unload();
        MeshLoadResult pollLoadCompletion();

        bool updateAndRender(
            const NavCamera& nav,
            const CameraEntry* locked_cam,
            ViewportLensMode lens_mode,
            int width,
            int height,
            const MeshRenderSettings& settings,
            bool force_render,
            std::string& error_out);

        bool saveScreenshotPng(const std::filesystem::path& path, std::string& error_out) const;

        [[nodiscard]] bool hasContent() const noexcept { return active_kind_ != MeshAssetKind::None; }
        [[nodiscard]] bool isLoading() const noexcept { return loading_.load(std::memory_order_acquire); }
        [[nodiscard]] bool isOsgb() const noexcept { return active_kind_ == MeshAssetKind::Osgb; }
        [[nodiscard]] bool isOverlayLayer() const noexcept { return is_overlay_layer_; }
        [[nodiscard]] glm::dvec3 sceneOrigin() const noexcept { return scene_origin_; }
        [[nodiscard]] float sceneDiag() const noexcept { return scene_diag_; }
        [[nodiscard]] MeshAssetInfo info() const;
        [[nodiscard]] const D3D11MeshRenderer& renderer() const noexcept { return renderer_; }
        [[nodiscard]] std::size_t gpuMemoryBytes() const noexcept { return renderer_.total_gpu_bytes(); }

    private:
        struct PendingLoad {
            std::uint64_t generation = 0;
            bool success = false;
            bool is_overlay = false;
            MeshAssetKind kind = MeshAssetKind::None;
            std::size_t vram_budget_bytes = 0;
            std::filesystem::path path;
            std::string display_name;
            std::optional<mesh::LoadedPlyMesh> ply;
            std::optional<mesh::OsgbRootManifest> manifest;
            std::string error;
        };

        void cancelAndJoinLoad() noexcept;
        void clearActiveAsset() noexcept;
        void syncInfoFromStreamerStats(const OsgbStreamStats& st);

        D3D11MeshRenderer renderer_;
        std::unique_ptr<OsgbLodStreamer> streamer_;

        std::jthread load_thread_;
        std::stop_source load_stop_source_;
        std::atomic<std::uint64_t> load_generation_{0};
        std::atomic<bool> loading_{false};
        mutable std::mutex load_mutex_;
        std::optional<PendingLoad> pending_load_;

        MeshAssetKind active_kind_ = MeshAssetKind::None;
        GpuTileHandle ply_handle_ = 0;
        std::size_t ply_triangle_count_ = 0;
        std::vector<OsgbDrawItem> draw_items_;

        bool is_overlay_layer_ = false;
        glm::dvec3 scene_origin_{0.0};
        float scene_diag_ = 1.0f;
        glm::dvec3 world_aabb_min_{0.0};
        glm::dvec3 world_aabb_max_{0.0};
        bool bounds_ready_ = false;
        bool deferred_frame_pending_ = false;

        bool has_prev_render_state_ = false;
        MeshRenderSettings last_settings_{};
        MeshCameraParams last_cam_{};

        MeshAssetInfo info_{};
    };

} // namespace geosun::splat::gui
