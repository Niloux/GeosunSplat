/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "cuda_renderer.hpp"
#include "nav_camera.hpp"

#include "core/logger.hpp"
#include "core/parameters.hpp"
#include "core/point_cloud.hpp"
#include "core/scene.hpp"
#include "core/splat_data.hpp"
#include "training/trainer.hpp"
#include "training/training_cropbox_mask.hpp"

#include <atomic>
#include <chrono>
#include <deque>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace lfs::slim {

    class CudaD3D11Texture;

    enum class SessionState {
        Idle,
        Loading,
        DatasetReady,
        StandaloneReady,
        Training,
        Paused,
        Completed,
        Stopped,
        Failed,
    };

    struct LogLine {
        lfs::core::LogLevel level = lfs::core::LogLevel::Info;
        std::string text;
    };

    struct EvalSummary {
        float psnr = 0.0f;
        float ssim = 0.0f;
        std::optional<float> lpips;
    };

    struct ExportStatus {
        bool active = false;
        float progress = 0.0f;
        std::string label;
        std::string last_message;
        bool last_error = false;
    };

    struct LoadingStatus {
        bool active = false;
        std::string title;
        std::string stage;
    };

    struct LoadCompletion {
        bool completed = false;
        bool success = false;
        bool is_dataset = false;
        std::filesystem::path path;
        std::string error;
    };

    struct ModelSummary {
        int64_t splat_count = 0;
        int sh_degree = 0;
        bool is_point_cloud = false;
        bool has_skybox = false;
        bool has_ppisp = false;
        std::string source_name;
    };

    struct TrainingStats {
        SessionState state = SessionState::Idle;
        int iteration = 0;
        int total_iterations = 0;
        float loss = 0.0f;
        int64_t splat_count = 0;
        double elapsed_seconds = 0.0;
        std::string last_error;
        bool has_skybox = false;
        bool has_ppisp = false;
        std::optional<EvalSummary> last_eval;
    };

    class SlimSession {
    public:
        SlimSession();
        ~SlimSession();

        SlimSession(const SlimSession&) = delete;
        SlimSession& operator=(const SlimSession&) = delete;

        bool initializeRuntime(std::string& error_out);
        void shutdown();

        bool loadConfigJson(const std::filesystem::path& path, std::string& error_out);
        bool saveConfigJson(const std::filesystem::path& path, std::string& error_out) const;
        bool loadDataset(const std::filesystem::path& dir, NavCamera& nav, RenderSettings& settings, std::string& error_out);
        bool loadStandaloneFile(const std::filesystem::path& file, NavCamera& nav, RenderSettings& settings, std::string& error_out);

        bool startLoadDatasetAsync(const std::filesystem::path& dir, std::string& error_out);
        bool startLoadStandaloneFileAsync(const std::filesystem::path& file, std::string& error_out);
        LoadCompletion consumeCompletedLoad(NavCamera& nav, RenderSettings& settings);
        LoadingStatus loadingStatus() const;
        bool isLoading() const;

        bool startTraining(RenderSettings& settings, std::string& error_out);
        void pauseTraining();
        void stopTraining();
        bool resetTraining(NavCamera& nav, RenderSettings& settings, std::string& error_out);

        void pollUpdates(double dt_seconds);

        bool renderViewport(
            CudaViewportRenderer& renderer,
            ID3D11Device* d3d_device,
            CudaD3D11Texture& target,
            const NavCamera& nav,
            int width,
            int height,
            const RenderSettings& settings,
            std::string& error_out);

        bool hasRenderableContent() const noexcept;
        bool hasSplats() const noexcept;
        bool hasPointCloud() const noexcept { return initial_pc_ != nullptr && initial_pc_->size() > 0; }
        bool hasTrainer() const noexcept { return trainer_ != nullptr; }

        lfs::training::Trainer* trainerPtr() noexcept { return trainer_.get(); }
        lfs::core::SplatData* standaloneSplatPtr() noexcept { return standalone_splat_.get(); }
        std::shared_ptr<lfs::core::Camera> getCoreCameraByUid(int uid);

        bool startExportPly(const std::filesystem::path& path, std::string& error_out);
        bool startExportSog(const std::filesystem::path& path, std::string& error_out);
        bool saveCheckpoint(const std::filesystem::path& path, std::string& error_out);
        bool saveScreenshotPng(const CudaD3D11Texture& tex, const std::filesystem::path& path, std::string& error_out) const;
        ExportStatus exportStatus() const;

        lfs::core::param::TrainingParameters& params() noexcept { return params_; }
        const lfs::core::param::TrainingParameters& params() const noexcept { return params_; }

        const std::vector<CameraEntry>& cameras() const noexcept { return cameras_; }
        int trainCameraCount() const noexcept { return train_cam_count_; }
        int valCameraCount() const noexcept { return val_cam_count_; }
        const std::optional<lfs::training::TrainingCropBoxGeometry>& cropboxGeom() const noexcept { return cropbox_geom_; }

        TrainingStats stats() const;
        ModelSummary modelSummary() const;
        void clearError();
        const std::vector<float>& lossIters() const noexcept { return loss_iters_; }
        const std::vector<float>& lossValues() const noexcept { return loss_values_; }
        const std::vector<float>& lossEmaValues() const noexcept { return loss_ema_values_; }
        const std::deque<LogLine>& logs() const noexcept { return log_lines_; }
        void clearLogs() { log_lines_.clear(); }
        bool consumeTrainingRenderDirty() noexcept { return training_render_dirty_.exchange(false); }

        std::string sourceTitle() const;

    private:
        struct PendingLoadData {
            bool ready = false;
            bool success = false;
            bool is_dataset = false;
            std::filesystem::path source_path;
            std::string error;

            std::unique_ptr<lfs::core::Scene> scene;
            std::shared_ptr<lfs::core::SplatData> standalone_splat;
            std::shared_ptr<lfs::core::PointCloud> initial_pc;
            std::optional<lfs::training::TrainingCropBoxGeometry> cropbox_geom;
            std::vector<CameraEntry> cameras;
            int train_cam_count = 0;
            int val_cam_count = 0;
            lfs::core::param::TrainingParameters params;
            bool update_params = false;
            DisplayMode initial_display_mode = DisplayMode::RGB;
        };

        void joinWorker();
        void joinLoadWorker();
        void clearLoadedSceneOnUiThread();
        void extractCamerasFromScene();
        static void extractCameras(
            lfs::core::Scene& scene,
            std::vector<CameraEntry>& out_cams,
            int& out_train_count,
            int& out_val_count);
        void syncRenderSettingsFromParams(RenderSettings& settings) const;
        void frameSplatModel(const lfs::core::SplatData& splat, NavCamera& nav) const;

        bool runtime_ready_ = false;
        lfs::core::param::TrainingParameters params_;
        std::unique_ptr<lfs::core::Scene> scene_;
        std::unique_ptr<lfs::training::Trainer> trainer_;
        std::shared_ptr<lfs::core::SplatData> standalone_splat_;
        std::shared_ptr<lfs::core::PointCloud> initial_pc_;
        std::optional<lfs::training::TrainingCropBoxGeometry> cropbox_geom_;

        std::vector<CameraEntry> cameras_;
        int train_cam_count_ = 0;
        int val_cam_count_ = 0;
        std::filesystem::path standalone_path_;
        std::filesystem::path loaded_config_path_;

        std::jthread load_thread_;
        mutable std::mutex load_mutex_;
        LoadingStatus loading_status_;
        std::optional<PendingLoadData> pending_load_;

        std::jthread train_thread_;
        std::jthread export_thread_;
        mutable std::mutex export_mutex_;
        ExportStatus export_status_;
        mutable std::mutex state_mutex_;
        SessionState state_ = SessionState::Idle;
        std::string last_error_;
        double train_elapsed_sec_ = 0.0;

        int last_recorded_iter_ = -1;
        std::vector<float> loss_iters_;
        std::vector<float> loss_values_;
        std::vector<float> loss_ema_values_;
        std::atomic<bool> training_render_dirty_{false};

        uint64_t last_log_gen_ = 0;
        std::deque<LogLine> log_lines_;
        static constexpr size_t kMaxLogLines = 1500;
    };

} // namespace lfs::slim
