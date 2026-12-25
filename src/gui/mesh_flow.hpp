/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#ifdef GSPLAT_ENABLE_MESH

#include "core/splat_data.hpp"
#include "mesh/mesh_settings.hpp"
#include "mesh/mesh_types.hpp"

#include <atomic>
#include <chrono>
#include <expected>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <stop_token>
#include <string>
#include <thread>

namespace geosun::splat::app {
    class TrainingSession;
}

namespace geosun::splat::gui {

    struct MeshJobRequest {
        std::filesystem::path model_path;
        std::filesystem::path data_path;
        std::filesystem::path output_path;
        mesh::SplatMeshSettings settings;
        // Immutable diffuse-only SH0 CUDA SplatData snapshot detached from session streams.
        std::unique_ptr<core::SplatData> model_snapshot;
        // When true, load model_path directly from disk on the worker thread instead of model_snapshot.
        bool use_model_file = false;
    };

    struct MeshFlowSnapshot {
        bool active = false;
        bool cancel_requested = false;
        mesh::MeshStage stage = mesh::MeshStage::Loading;
        float percent = 0.0f;
        std::string message;
        double elapsed_seconds = 0.0;
        std::filesystem::path output_path;
        std::filesystem::path output_dir;
    };

    struct MeshFlowCompletion {
        bool succeeded = false;
        bool cancelled = false;
        std::string error;
        std::filesystem::path ply_path;
        std::filesystem::path osgb_path;
        std::filesystem::path osgb_dir;
        std::filesystem::path action_dir;
        double elapsed_seconds = 0.0;
        mesh::MeshBuildStats stats{};
    };

    [[nodiscard]] const char* mesh_stage_label_zh(mesh::MeshStage stage) noexcept;

    // Clones only diffuse SH0 core tensors (means, sh0, scaling, rotation, opacity, optional deleted mask)
    // onto CUDA, dropping shN and sb_params, and detaches the snapshot from live session streams.
    // Must be called on the UI thread while training/loading/exporting is idle or paused.
    [[nodiscard]] std::expected<std::unique_ptr<core::SplatData>, std::string>
    snapshot_session_splats_for_mesh(app::TrainingSession& session);

    class MeshFlow {
    public:
        MeshFlow() = default;
        ~MeshFlow();

        MeshFlow(const MeshFlow&) = delete;
        MeshFlow& operator=(const MeshFlow&) = delete;

        [[nodiscard]] bool active() const noexcept {
            return active_.load(std::memory_order_acquire);
        }

        bool start(MeshJobRequest request, std::string& error_out);
        void requestCancel() noexcept;
        // Reaps completed background workers and refreshes elapsed state; safe to call while minimized.
        void tick(double now_sec);
        [[nodiscard]] std::optional<MeshFlowCompletion> consumeCompletion();
        // Synchronously cancels and joins the background worker. Call strictly BEFORE session.shutdown().
        void shutdown() noexcept;

        [[nodiscard]] MeshFlowSnapshot snapshot() const;

    private:
        mutable std::mutex mutex_;
        std::atomic<bool> active_{false};
        std::atomic<bool> cancel_requested_{false};
        std::stop_source stop_source_;
        std::jthread worker_;
        std::chrono::steady_clock::time_point start_time_{};
        MeshFlowSnapshot status_{};
        std::optional<MeshFlowCompletion> pending_completion_;
        bool worker_done_ = false;
    };

} // namespace geosun::splat::gui

#endif
