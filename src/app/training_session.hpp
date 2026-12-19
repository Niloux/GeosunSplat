/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/camera.hpp"
#include "core/logger.hpp"
#include "core/parameters.hpp"
#include "core/point_cloud.hpp"
#include "core/scene.hpp"
#include "core/splat_data.hpp"
#include "core/splat_export_prepare.hpp"
#include "training/las_prior_sidecar.hpp"
#include "training/trainer.hpp"
#include "training/training_cropbox_mask.hpp"

#include <atomic>
#include <deque>
#include <filesystem>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace geosun::splat::app {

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
        geosun::splat::core::LogLevel level = geosun::splat::core::LogLevel::Info;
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
        bool has_splats = false;
        bool has_point_cloud = false;
        bool params_updated = false;
        bool config_auto_loaded = false;
        std::filesystem::path path;
        std::string error;
    };

    struct ModelSummary {
        int64_t splat_count = 0;
        int sh_degree = 0;
        int active_sh_degree = 0;
        int sb_lobes = 0;
        bool is_point_cloud = false;
        bool has_skybox = false;
        bool has_ppisp = false;
        std::string source_name;
    };

    struct ExportRequest {
        geosun::splat::core::param::OutputFormat format = geosun::splat::core::param::OutputFormat::PLY;
        std::filesystem::path path;
        geosun::splat::core::SplatExportOptions options{};
        int sog_iterations = 10;
    };

    struct TrainingStats {
        SessionState state = SessionState::Idle;
        int iteration = 0;
        int total_iterations = 0;
        float loss = 0.0f;
        int64_t splat_count = 0;
        double elapsed_seconds = 0.0;
        double recent_iters_per_sec = 0.0;
        std::string last_error;
        bool has_skybox = false;
        bool has_ppisp = false;
        bool has_calib_correction = false;
        std::optional<EvalSummary> last_eval;
    };

    class TrainingSession {
    public:
        TrainingSession();
        ~TrainingSession();

        TrainingSession(const TrainingSession&) = delete;
        TrainingSession& operator=(const TrainingSession&) = delete;

        bool initializeRuntime(std::string& error_out);
        void shutdown();

        bool loadConfigJson(const std::filesystem::path& path, std::string& error_out);
        bool saveConfigJson(const std::filesystem::path& path, std::string& error_out) const;
        void setLoadedConfigPath(const std::filesystem::path& path) { loaded_config_path_ = path; }
        bool loadDataset(const std::filesystem::path& dir, std::string& error_out, bool auto_load_config = false);
        bool loadStandaloneFile(const std::filesystem::path& file, std::string& error_out);

        bool startLoadDatasetAsync(const std::filesystem::path& dir, std::string& error_out, bool auto_load_config = true);
        bool startLoadStandaloneFileAsync(const std::filesystem::path& file, std::string& error_out);
        LoadCompletion consumeCompletedLoad();
        LoadingStatus loadingStatus() const;
        bool isLoading() const;
        [[nodiscard]] bool isTraining() const noexcept;
        bool needsDatasetReload() const noexcept;

        bool startTraining(std::string& error_out);
        void pauseTraining();
        void stopTraining();
        bool resetTraining(std::string& error_out);

        void pollUpdates(double dt_seconds);

        bool hasRenderableContent() const noexcept;
        bool hasSplats() const noexcept;
        bool hasPointCloud() const noexcept { return initial_pc_ != nullptr && initial_pc_->size() > 0; }
        bool hasStandaloneFile() const noexcept { return !standalone_path_.empty(); }
        bool hasTrainer() const noexcept { return trainer_ != nullptr; }

        geosun::splat::core::Scene* scenePtr() noexcept { return scene_.get(); }
        const geosun::splat::core::Scene* scenePtr() const noexcept { return scene_.get(); }
        geosun::splat::training::Trainer* trainerPtr() noexcept { return trainer_.get(); }
        const geosun::splat::training::Trainer* trainerPtr() const noexcept { return trainer_.get(); }
        geosun::splat::core::SplatData* standaloneSplatPtr() noexcept { return standalone_splat_.get(); }
        const geosun::splat::core::SplatData* standaloneSplatPtr() const noexcept { return standalone_splat_.get(); }
        geosun::splat::core::PointCloud* initialPointCloudPtr() noexcept { return initial_pc_.get(); }
        const geosun::splat::core::PointCloud* initialPointCloudPtr() const noexcept { return initial_pc_.get(); }
        const std::vector<std::shared_ptr<geosun::splat::core::Camera>>& standaloneCameras() const noexcept {
            return standalone_cameras_;
        }
        std::shared_ptr<geosun::splat::core::Camera> getCoreCameraByUid(int uid);

        bool startExport(const ExportRequest& request, std::string& error_out);
        bool startExportPly(const std::filesystem::path& path, std::string& error_out);
        bool startExportSog(const std::filesystem::path& path, std::string& error_out);
        bool saveCheckpoint(const std::filesystem::path& path, std::string& error_out);
        ExportStatus exportStatus() const;

        geosun::splat::core::param::TrainingParameters& params() noexcept { return params_; }
        const geosun::splat::core::param::TrainingParameters& params() const noexcept { return params_; }

        int trainCameraCount() const noexcept { return train_cam_count_; }
        int valCameraCount() const noexcept { return val_cam_count_; }
        const std::optional<geosun::splat::training::TrainingCropBoxGeometry>& cropboxGeom() const noexcept {
            return cropbox_geom_;
        }
        const std::optional<geosun::splat::training::LasPriorSidecar>& lasPriorSidecar() const noexcept {
            return las_prior_sidecar_;
        }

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

            std::unique_ptr<geosun::splat::core::Scene> scene;
            std::shared_ptr<geosun::splat::core::SplatData> standalone_splat;
            std::shared_ptr<geosun::splat::core::PointCloud> initial_pc;
            std::vector<std::shared_ptr<geosun::splat::core::Camera>> standalone_cameras;
            std::optional<geosun::splat::training::TrainingCropBoxGeometry> cropbox_geom;
            std::optional<geosun::splat::training::LasPriorSidecar> las_prior_sidecar;
            int train_cam_count = 0;
            int val_cam_count = 0;
            geosun::splat::core::param::TrainingParameters params;
            bool update_params = false;
            bool config_auto_loaded = false;
        };

        struct DatasetLoadFingerprint {
            std::filesystem::path data_path;
            std::string images;
            int resize_factor = -1;
            int max_width = 3840;
            int min_track_length = 0;
            std::string centralize_dataset;
            int test_every = 8;
            bool load_masks = false;
            bool load_depths = false;
            bool load_normals = false;
            bool holds_out_eval_images = false;
            bool enable_eval = false;
            bool eval_all = false;

            bool operator==(const DatasetLoadFingerprint&) const = default;
        };

        static DatasetLoadFingerprint captureDatasetLoadFingerprint(const geosun::splat::core::param::TrainingParameters& p);

        void joinWorker();
        void joinLoadWorker();
        void clearLoadedScene();
        bool applyDatasetAutoConfig(const std::filesystem::path& dir,
                                    const std::filesystem::path& previous_data_path,
                                    bool auto_load_config,
                                    bool& out_auto_loaded,
                                    std::string& error_out);
        static void countSceneCameras(const geosun::splat::core::Scene& scene, int& out_train_count, int& out_val_count);
        std::optional<geosun::splat::core::SplatData> captureExportSnapshot(
            std::string& error_out,
            std::shared_ptr<const geosun::splat::core::SkyboxSHSnapshot>* skybox_out = nullptr) const;

        bool runtime_ready_ = false;
        geosun::splat::core::param::TrainingParameters params_;
        std::unique_ptr<geosun::splat::core::Scene> scene_;
        std::unique_ptr<geosun::splat::training::Trainer> trainer_;
        std::shared_ptr<geosun::splat::core::SplatData> standalone_splat_;
        std::shared_ptr<geosun::splat::core::PointCloud> initial_pc_;
        std::vector<std::shared_ptr<geosun::splat::core::Camera>> standalone_cameras_;
        std::optional<geosun::splat::training::TrainingCropBoxGeometry> cropbox_geom_;
        std::optional<geosun::splat::training::LasPriorSidecar> las_prior_sidecar_;

        int train_cam_count_ = 0;
        int val_cam_count_ = 0;
        std::filesystem::path standalone_path_;
        std::filesystem::path loaded_config_path_;
        std::optional<DatasetLoadFingerprint> loaded_dataset_fingerprint_;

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
        std::deque<std::pair<double, int>> speed_samples_;
        double recent_iters_per_sec_ = 0.0;

        int last_recorded_iter_ = -1;
        std::vector<float> loss_iters_;
        std::vector<float> loss_values_;
        std::vector<float> loss_ema_values_;
        std::atomic<bool> training_render_dirty_{false};

        uint64_t last_log_gen_ = 0;
        std::deque<LogLine> log_lines_;
        static constexpr size_t kMaxLogLines = 1500;
    };

} // namespace geosun::splat::app
