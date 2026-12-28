/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "app/run_artifacts.hpp"
#include "core/camera.hpp"
#include "core/logger.hpp"
#include "core/parameters.hpp"
#include "core/point_cloud.hpp"
#include "core/scene.hpp"
#include "core/splat_data.hpp"
#include "core/splat_export_prepare.hpp"
#include "io/scene_bundle.hpp"
#include "io/scene_policy.hpp"
#include "training/las_prior_sidecar.hpp"
#include "training/partition/partition_orchestrator.hpp"
#include "training/trainer.hpp"
#include "training/training_cropbox_mask.hpp"

#include <glm/glm.hpp>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <deque>
#include <filesystem>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <stop_token>
#include <streambuf>
#include <string>
#include <thread>
#include <utility>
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

    enum class EvalMode {
        Off,
        Periodic,
        FinalOnly,
    };

    enum class PartitionRunMode : int {
        Auto = 0,
        ForcePartition = 1,
        ForceSingle = 2,
    };

    struct RunOptions {
        std::filesystem::path output_dir;
        std::string output_stem = "splats";
        EvalMode eval_mode = EvalMode::Off;
        int eval_interval = 5000;
        bool save_log = true;
        bool save_config = true;
        bool save_eval_summary = true;
        bool save_checkpoint = true;
        int checkpoint_every = 5000; // 0 = save final checkpoint only
        bool auto_export_sog = true;
        bool auto_export_ply = false;
        bool export_background_variants = true;
        bool overwrite_output = false;
        bool apply_eval_policy = true; // false preserves caller-configured params_.optimization.eval_steps
        std::filesystem::path resume_checkpoint;
        PartitionRunMode partition_mode = PartitionRunMode::Auto;
        bool partition_holdout_eval_views = false;
        bool auto_build_rad_preview = true;
        bool auto_export_partition_ply = true;
        std::optional<geosun::splat::training::partition::PartitionRunConfig> partition_config_override;
        bool partition_config_lock_geometry = false;
    };

    struct RunCompletionSummary {
        bool completed = false;
        bool succeeded = false;
        bool stopped = false;
        bool was_partitioned = false;
        int final_iteration = 0;
        double elapsed_seconds = 0.0;
        std::filesystem::path output_dir;
        std::filesystem::path checkpoint_path;
        std::filesystem::path manifest_path;
        std::filesystem::path rad_path;
        bool rad_preview_loaded = false;
        std::vector<std::filesystem::path> exported_files;
        std::string error;
        std::vector<std::string> warnings;
    };

    struct LogLine {
        geosun::splat::core::LogLevel level = geosun::splat::core::LogLevel::Info;
        std::string text;
    };

    struct EvalSummary {
        float psnr = 0.0f;
        float ssim = 0.0f;
        std::optional<float> lpips;
        std::optional<float> flip;
        std::optional<float> depth_absrel;
        std::optional<float> normal_angle_deg;
    };

    struct ManualEvalStatus {
        bool completed = false;
        bool cancelled = false;
        bool success = false;
        int iter = 0;
        double elapsed_sec = 0.0;
        std::optional<EvalSummary> summary;
        std::string error;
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
        int session_start_iter = 0;
        int iteration = 0;
        int total_iterations = 0;
        float loss = 0.0f;
        int64_t splat_count = 0;
        double elapsed_seconds = 0.0;
        double recent_iters_per_sec = 0.0;
        std::optional<double> eta_seconds;
        std::string last_error;
        std::string finalizing_stage;
        bool has_skybox = false;
        bool has_ppisp = false;
        bool has_calib_correction = false;
        EvalMode eval_mode = EvalMode::FinalOnly;
        int eval_interval = 5000;
        bool is_evaluating = false;
        bool is_roi_cropped = false;
        std::optional<EvalSummary> last_eval;
        bool is_partitioned = false;
        geosun::splat::training::partition::PartitionPhase partition_phase =
            geosun::splat::training::partition::PartitionPhase::Idle;
        std::string partition_stage_label;
        int partition_block_index = -1;
        int partition_blocks_done = 0;
        int partition_blocks_total = 0;
        float partition_overall_progress = 0.0f;
        std::optional<double> partition_eta_seconds;
    };

    struct TelemetrySnapshot {
        std::vector<float> iters;
        std::vector<float> loss_total;
        std::vector<float> loss_photo;
        std::vector<float> loss_grad;
        std::vector<float> loss_depth;
        std::vector<float> loss_mask;
        std::vector<float> loss_normal;
        std::vector<float> loss_tv;
        std::vector<float> loss_color_var;
        std::vector<float> loss_other_reg;
        std::vector<float> splats_millions;
        std::vector<EvalHistoryRecord> eval_history;
        std::string series_label;
        int resume_marker_iter = 0;
        uint64_t revision = 0;
        double elapsed_seconds = 0.0;
        double recent_iters_per_sec = 0.0;
        double avg_iters_per_sec = 0.0;
        std::optional<double> eta_seconds;
        int session_start_iter = 0;
        int iteration = 0;
        int total_iterations = 0;
    };

    struct TrainingTimingMetrics {
        double avg_ips = 0.0;
        double effective_ips = 0.0;
        std::optional<double> eta_seconds;
    };

    [[nodiscard]] TrainingTimingMetrics computeTrainingTiming(const TrainingStats& stats) noexcept;

    // Steady-clock elapsed/ETA tracker that freezes cleanly while paused.
    class TrainingClockTracker {
    public:
        void reset(int start_iter = 0) noexcept;
        void start(double now_sec) noexcept;
        void pause(double now_sec) noexcept;
        [[nodiscard]] double elapsedSeconds(double now_sec) const noexcept;
        [[nodiscard]] int sessionStartIter() const noexcept { return session_start_iter_; }
        [[nodiscard]] double recentItersPerSec() const noexcept { return recent_iters_per_sec_; }
        void sampleProgress(double now_sec, int current_iter, bool actively_stepping);

    private:
        double accum_sec_ = 0.0;
        bool clock_running_ = false;
        double run_start_sec_ = 0.0;
        int session_start_iter_ = 0;
        double recent_iters_per_sec_ = 0.0;
        bool prev_stepping_ = false;
        std::deque<std::pair<double, int>> speed_samples_;
    };

    // Fixed-chunk seekable checkpoint payload: eliminates std::vector geometric 2x
    // reallocation spikes during multi-gigabyte async staging and allows progressive
    // chunk release as the background writer flushes each chunk to disk.
    struct ChunkedCheckpointPayload {
        static constexpr std::size_t kDefaultChunkBytes = 64ULL << 20;

        std::vector<std::vector<char>> chunks;
        std::size_t total_size = 0;
        std::size_t chunk_bytes = kDefaultChunkBytes;

        [[nodiscard]] bool empty() const noexcept { return total_size == 0; }
        [[nodiscard]] std::size_t size() const noexcept { return total_size; }
        void clear() noexcept {
            std::vector<std::vector<char>>{}.swap(chunks);
            total_size = 0;
        }
        [[nodiscard]] static ChunkedCheckpointPayload from_bytes(
            std::vector<char> data,
            const std::size_t chunk_size = kDefaultChunkBytes) {
            ChunkedCheckpointPayload out;
            out.chunk_bytes = std::max<std::size_t>(chunk_size, 1u);
            out.total_size = data.size();
            if (data.empty()) {
                return out;
            }
            if (data.size() <= out.chunk_bytes) {
                out.chunks.push_back(std::move(data));
                return out;
            }
            std::size_t off = 0;
            while (off < data.size()) {
                const std::size_t n = std::min(out.chunk_bytes, data.size() - off);
                out.chunks.emplace_back(data.begin() + static_cast<std::ptrdiff_t>(off),
                                        data.begin() + static_cast<std::ptrdiff_t>(off + n));
                off += n;
            }
            return out;
        }
    };

    // Seekable in-memory ostream buffer backed by fixed-size chunks for 1x-RAM
    // checkpoint staging (supports header/block length seekp backpatching without
    // contiguous doubling, and flags OOM cleanly).
    class ChunkedOstreamBuf final : public std::streambuf {
    public:
        static constexpr std::size_t kDefaultChunkBytes = ChunkedCheckpointPayload::kDefaultChunkBytes;

        explicit ChunkedOstreamBuf(
            const std::size_t chunk_bytes = kDefaultChunkBytes,
            const std::size_t estimated_total_bytes = 0)
            : chunk_bytes_(std::max<std::size_t>(chunk_bytes, 1u)),
              estimated_total_bytes_(estimated_total_bytes) {
            if (estimated_total_bytes_ > 0) {
                const std::size_t est_chunks =
                    1u + (estimated_total_bytes_ - 1u) / chunk_bytes_;
                chunks_.reserve(est_chunks);
            }
        }

        [[nodiscard]] ChunkedCheckpointPayload take_payload() noexcept {
            ChunkedCheckpointPayload out;
            out.chunks = std::move(chunks_);
            out.total_size = total_size_;
            out.chunk_bytes = chunk_bytes_;
            pos_ = 0;
            total_size_ = 0;
            return out;
        }
        [[nodiscard]] bool oom() const noexcept { return oom_; }
        [[nodiscard]] std::size_t size() const noexcept { return total_size_; }

    protected:
        int_type overflow(const int_type ch) override {
            if (traits_type::eq_int_type(ch, traits_type::eof())) {
                return traits_type::not_eof(ch);
            }
            if (oom_) {
                return traits_type::eof();
            }
            const char byte = traits_type::to_char_type(ch);
            if (!write_bytes(&byte, 1)) {
                return traits_type::eof();
            }
            return traits_type::to_int_type(byte);
        }

        std::streamsize xsputn(const char* const s, const std::streamsize count) override {
            if (count <= 0) {
                return 0;
            }
            if (oom_ || s == nullptr) {
                return 0;
            }
            if (!write_bytes(s, static_cast<std::size_t>(count))) {
                return 0;
            }
            return count;
        }

        pos_type seekoff(const off_type off,
                         const std::ios_base::seekdir dir,
                         const std::ios_base::openmode which) override {
            if ((which & std::ios_base::out) == 0 || oom_) {
                return pos_type(off_type(-1));
            }
            std::size_t base = 0;
            if (dir == std::ios_base::beg) {
                if (off < 0) {
                    return pos_type(off_type(-1));
                }
                base = 0;
            } else if (dir == std::ios_base::cur) {
                base = pos_;
            } else if (dir == std::ios_base::end) {
                base = total_size_;
            } else {
                return pos_type(off_type(-1));
            }
            if (off < 0) {
                const auto neg = static_cast<std::uint64_t>(-(off + 1)) + 1ULL;
                if (neg > base) {
                    return pos_type(off_type(-1));
                }
                pos_ = base - static_cast<std::size_t>(neg);
            } else {
                const auto delta = static_cast<std::size_t>(off);
                if (delta > std::numeric_limits<std::size_t>::max() - base ||
                    base + delta > static_cast<std::size_t>(std::numeric_limits<off_type>::max())) {
                    return pos_type(off_type(-1));
                }
                pos_ = base + delta;
            }
            return pos_type(static_cast<off_type>(pos_));
        }

        pos_type seekpos(const pos_type pos, const std::ios_base::openmode which) override {
            return seekoff(off_type(pos), std::ios_base::beg, which);
        }

    private:
        void ensure_chunk_extent(const std::size_t target_end) {
            if (target_end <= total_size_) {
                return;
            }
            const std::size_t last_chunk_idx = (target_end - 1u) / chunk_bytes_;
            const std::size_t est_full_chunks = estimated_total_bytes_ / chunk_bytes_;
            const std::size_t est_tail_bytes = estimated_total_bytes_ % chunk_bytes_;
            while (chunks_.size() <= last_chunk_idx) {
                if (!chunks_.empty() && chunks_.back().size() < chunk_bytes_) {
                    chunks_.back().resize(chunk_bytes_, 0);
                }
                std::vector<char> chunk;
                const std::size_t idx = chunks_.size();
                if (idx < last_chunk_idx || idx < est_full_chunks) {
                    chunk.reserve(chunk_bytes_);
                } else if (estimated_total_bytes_ > 0 && idx == est_full_chunks && est_tail_bytes > 0) {
                    chunk.reserve(est_tail_bytes);
                } else if (idx > 0) {
                    // Past estimated size (or unestimated multi-chunk stream): reserve a full
                    // chunk up front to prevent MSVC std::vector 1.5x overshoot (~86.5 MiB/64 MiB).
                    chunk.reserve(chunk_bytes_);
                }
                chunks_.push_back(std::move(chunk));
            }
            for (std::size_t i = 0; i < last_chunk_idx; ++i) {
                if (chunks_[i].size() < chunk_bytes_) {
                    chunks_[i].resize(chunk_bytes_, 0);
                }
            }
            const std::size_t tail_need = target_end - last_chunk_idx * chunk_bytes_;
            if (chunks_[last_chunk_idx].size() < tail_need) {
                chunks_[last_chunk_idx].resize(tail_need, 0);
            }
            total_size_ = target_end;
        }

        bool write_bytes(const char* const src, const std::size_t n) noexcept {
            try {
                if (n > std::numeric_limits<std::size_t>::max() - pos_) {
                    oom_ = true;
                    return false;
                }
                const std::size_t end_pos = pos_ + n;
                ensure_chunk_extent(end_pos);
                std::size_t remaining = n;
                std::size_t src_off = 0;
                std::size_t cur = pos_;
                while (remaining > 0) {
                    const std::size_t cidx = cur / chunk_bytes_;
                    const std::size_t coff = cur % chunk_bytes_;
                    const std::size_t take = std::min(remaining, chunk_bytes_ - coff);
                    std::memcpy(chunks_[cidx].data() + coff, src + src_off, take);
                    cur += take;
                    src_off += take;
                    remaining -= take;
                }
                pos_ = end_pos;
                return true;
            } catch (const std::bad_alloc&) {
                oom_ = true;
                return false;
            } catch (const std::length_error&) {
                oom_ = true;
                return false;
            }
        }

        std::vector<std::vector<char>> chunks_;
        std::size_t chunk_bytes_ = kDefaultChunkBytes;
        std::size_t estimated_total_bytes_ = 0;
        std::size_t pos_ = 0;
        std::size_t total_size_ = 0;
        bool oom_ = false;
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
        bool isExporting() const;
        [[nodiscard]] bool isTraining() const noexcept;
        [[nodiscard]] bool is_evaluating() const noexcept {
            return eval_in_progress_.load(std::memory_order_acquire);
        }
        bool needsDatasetReload() const noexcept;

        // Run lifecycle & persistence (Task 8 M4b primary APIs).
        bool start_run(const RunOptions& options, std::string& error_out);
        bool resume_run(const std::filesystem::path& checkpoint_path,
                        const RunOptions& options,
                        std::string& error_out);
        RunCompletionSummary consume_run_completion();
        [[nodiscard]] std::filesystem::path active_output_dir() const;
        [[nodiscard]] std::filesystem::path last_checkpoint_path() const;

        // Spatial partitioning policy, runtime access, and .rad/manifest coexistence APIs.
        [[nodiscard]] static geosun::splat::core::param::TrainingParameters preparePartitionBaseParams(
            const geosun::splat::core::param::TrainingParameters& session_params,
            const RunOptions& options);
        [[nodiscard]] static geosun::splat::io::PartitionPolicyDecision evaluatePartitionRouting(
            const geosun::splat::core::param::TrainingParameters& params,
            const geosun::splat::io::SceneBundle& bundle,
            std::optional<double> vram_gb_override,
            PartitionRunMode mode,
            int policy_default_max_cap,
            std::string* warning_out = nullptr);
        [[nodiscard]] geosun::splat::io::PartitionPolicyDecision evaluateEffectivePartitionPolicy(
            PartitionRunMode mode,
            int policy_default_max_cap = 0,
            std::string* warning_out = nullptr) const;
        [[nodiscard]] bool willUsePartitioning(
            PartitionRunMode mode,
            int policy_default_max_cap = 0) const;
        [[nodiscard]] static geosun::splat::training::partition::PartitionRunConfig resolvePartitionRunConfigForExtent(
            const geosun::splat::core::param::TrainingParameters& params,
            const geosun::splat::io::PartitionPolicyDecision& decision,
            const glm::dvec3& scene_extent_m,
            const RunOptions& options,
            std::string* note_out = nullptr);
        [[nodiscard]] geosun::splat::training::partition::PartitionRunConfig resolvePartitionRunConfig(
            const RunOptions& options,
            std::string* note_out = nullptr) const;
        [[nodiscard]] std::optional<geosun::splat::training::partition::PartitionFingerprints>
        computeCurrentPartitionFingerprints(const RunOptions& options) const;
        [[nodiscard]] std::optional<geosun::splat::training::partition::PartitionRuntimeSnapshot>
        partitionSnapshot() const;
        [[nodiscard]] bool isPartitionTrainingActive() const noexcept;
        [[nodiscard]] std::filesystem::path activeTilesManifestPath() const {
            std::lock_guard<std::mutex> lk(partition_runner_mutex_);
            return active_tiles_manifest_path_;
        }
        [[nodiscard]] bool hasStreamingRadPreview() const noexcept;
        void releaseStandalonePreview() noexcept;
        [[nodiscard]] bool isImageCompareAllowed(std::string* reason_out = nullptr) const;
        [[nodiscard]] bool consumePendingRadPreviewAttach() noexcept {
            return pending_rad_preview_attach_.exchange(false, std::memory_order_acq_rel);
        }
        bool attachPartitionRadPreview(
            const std::filesystem::path& rad_path,
            const std::filesystem::path& manifest_path,
            const geosun::splat::training::partition::PartitionRuntimeSnapshot& final_snapshot,
            std::string& error_out);

        template <typename Fn>
        bool withActivePartitionTrainer(Fn&& fn) const {
            std::shared_ptr<geosun::splat::training::partition::PartitionRunner> runner;
            {
                std::lock_guard<std::mutex> lk(partition_runner_mutex_);
                runner = partition_runner_;
            }
            if (!runner) {
                return false;
            }
            return runner->with_active_trainer(std::forward<Fn>(fn));
        }

        // 3-state eval policy & cancellable manual eval.
        void set_eval_policy(EvalMode mode, int eval_interval);
        void sync_eval_mode_from_params();
        [[nodiscard]] EvalMode eval_mode() const noexcept;
        [[nodiscard]] int eval_interval() const noexcept;
        [[nodiscard]] static std::vector<size_t> build_eval_steps(
            EvalMode mode, int eval_interval, int total_iterations);
        bool request_manual_eval(bool save_summary_json, std::string& error_out);
        void cancel_manual_eval() noexcept;
        [[nodiscard]] int manual_eval_view_count() const noexcept;
        ManualEvalStatus consume_manual_eval_completion();
        [[nodiscard]] bool is_model_roi_cropped() const noexcept;

        // Existing training controls (preserved for current v1.2.4 GUI compatibility).
        bool startTraining(std::string& error_out);
        void pauseTraining();
        void requestStopTraining();
        void stopTraining();
        bool resetTraining(std::string& error_out);
        bool clearScene(std::string& error_out);
        [[nodiscard]] bool isStopping() const noexcept { return stop_in_progress_.load(std::memory_order_acquire); }
        [[nodiscard]] bool isTrainerBusyForModelOps() const noexcept;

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
        static constexpr size_t kAsyncCkptMinFreeRamBytes = 1ULL << 30;
        static constexpr size_t kAsyncCkptChunkSlackBytes = 128ULL << 20;
        [[nodiscard]] static size_t async_checkpoint_required_ram_bytes(
            size_t estimated_payload_bytes = 0) noexcept;
        [[nodiscard]] static bool should_use_async_checkpoint_write(
            size_t available_ram_bytes,
            size_t estimated_payload_bytes = 0) noexcept;
        static bool writeSerializedCheckpointAtomic(const std::filesystem::path& dst_path,
                                                    ChunkedCheckpointPayload& payload,
                                                    std::string& error_out,
                                                    bool release_chunks_as_written = false);
        bool enqueueAsyncCheckpointWrite(const std::filesystem::path& dst_path,
                                         ChunkedCheckpointPayload&& payload,
                                         std::string& error_out);
        bool saveCheckpointAsyncPeriodic(const std::filesystem::path& dst_path, std::string& error_out);
        void waitPendingCheckpointWriter();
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
        [[nodiscard]] geosun::splat::training::PerfSnapshot perf_snapshot() const;
        [[nodiscard]] uint64_t telemetry_revision() const noexcept {
            return telemetry_revision_.load(std::memory_order_acquire);
        }
        [[nodiscard]] TelemetrySnapshot telemetry_snapshot() const;
        ModelSummary modelSummary() const;
        void clearError();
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
            std::optional<geosun::splat::io::SceneBundle> scene_bundle;
            glm::dvec3 scene_extent_m{0.0};
            int policy_default_max_cap = 0;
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
            int test_every = 8;
            bool load_masks = false;
            bool load_depths = false;
            bool load_normals = false;
            bool holds_out_eval_images = false;
            bool enable_eval = false;
            bool eval_all = false;

            bool operator==(const DatasetLoadFingerprint&) const = default;
        };

        struct DxgiVramMonitor;

        static DatasetLoadFingerprint captureDatasetLoadFingerprint(const geosun::splat::core::param::TrainingParameters& p);

        void joinWorker();
        void joinLoadWorker();
        void joinEvalWorker();
        void clearLoadedScene();
        bool applyDatasetAutoConfig(const std::filesystem::path& dir,
                                    const std::filesystem::path& previous_data_path,
                                    bool auto_load_config,
                                    bool& out_auto_loaded,
                                    std::string& error_out);
        static void countSceneCameras(const geosun::splat::core::Scene& scene, int& out_train_count, int& out_val_count);
        bool saveCheckpointAtomicLocked(const std::filesystem::path& dst_path, std::string& error_out);
        std::vector<std::filesystem::path> runAutoExports(
            const RunOptions& opts,
            std::stop_token stop_tok,
            std::vector<std::string>& warnings_out);
        std::optional<geosun::splat::core::SplatData> captureExportSnapshot(
            std::string& error_out,
            std::shared_ptr<const geosun::splat::core::SkyboxSHSnapshot>* skybox_out = nullptr) const;
        void resetTelemetryBuffers();
        void appendLossSamplesLocked(const std::vector<geosun::splat::training::LossTelemetrySample>& samples);
        bool startPartitionedRun(const RunOptions& opts, std::string& error_out);
        static glm::dvec3 estimateSceneExtentMeters(
            const std::optional<geosun::splat::training::TrainingCropBoxGeometry>& cropbox,
            const geosun::splat::core::PointCloud* pc,
            const geosun::splat::core::Scene* scene);

        bool runtime_ready_ = false;
        geosun::splat::core::param::TrainingParameters params_;
        std::unique_ptr<geosun::splat::core::Scene> scene_;
        std::unique_ptr<geosun::splat::training::Trainer> trainer_;
        std::shared_ptr<geosun::splat::core::SplatData> standalone_splat_;
        std::shared_ptr<geosun::splat::core::PointCloud> initial_pc_;
        std::vector<std::shared_ptr<geosun::splat::core::Camera>> standalone_cameras_;
        std::optional<geosun::splat::training::TrainingCropBoxGeometry> cropbox_geom_;
        std::optional<geosun::splat::training::LasPriorSidecar> las_prior_sidecar_;
        std::optional<geosun::splat::io::SceneBundle> loaded_scene_bundle_;
        glm::dvec3 scene_extent_m_{0.0};
        int policy_default_max_cap_ = 0;

        mutable std::mutex partition_runner_mutex_;
        std::shared_ptr<geosun::splat::training::partition::PartitionRunner> partition_runner_;
        std::optional<geosun::splat::training::partition::PartitionRuntimeSnapshot> last_partition_snapshot_;
        std::filesystem::path active_tiles_manifest_path_;
        std::uint64_t last_partition_stage_epoch_ = 0;
        std::shared_ptr<geosun::splat::core::SplatData> pending_rad_preview_;
        std::atomic<bool> pending_rad_preview_attach_{false};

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
        std::atomic<bool> train_worker_active_{false};
        std::atomic<bool> stop_in_progress_{false};
        std::jthread export_thread_;
        mutable std::mutex export_mutex_;
        ExportStatus export_status_;

        std::jthread eval_thread_;
        std::stop_source eval_stop_source_;
        std::atomic<bool> eval_in_progress_{false};

        std::mutex ckpt_writer_join_mutex_;
        std::thread ckpt_writer_thread_;
        ChunkedCheckpointPayload ckpt_writer_payload_;

        mutable std::mutex state_mutex_;
        SessionState state_ = SessionState::Idle;
        std::string last_error_;
        std::string finalizing_stage_;
        EvalMode eval_mode_ = EvalMode::Off;
        int eval_interval_ = 5000;
        std::filesystem::path active_output_dir_;
        std::filesystem::path last_checkpoint_path_;
        std::optional<RunCompletionSummary> pending_run_completion_;
        std::optional<ManualEvalStatus> pending_eval_completion_;
        std::optional<EvalSummary> last_eval_;
        std::vector<EvalHistoryRecord> eval_records_;
        TrainingClockTracker clock_tracker_;

        mutable std::mutex telemetry_mutex_;
        std::atomic<uint64_t> telemetry_revision_{0};
        int last_render_dirty_iter_ = -1;
        int last_recorded_iter_ = -1;
        int resume_marker_iter_ = 0;
        std::vector<float> tel_iters_;
        std::vector<float> tel_loss_total_;
        std::vector<float> tel_loss_photo_;
        std::vector<float> tel_loss_grad_;
        std::vector<float> tel_loss_depth_;
        std::vector<float> tel_loss_mask_;
        std::vector<float> tel_loss_normal_;
        std::vector<float> tel_loss_tv_;
        std::vector<float> tel_loss_color_var_;
        std::vector<float> tel_loss_other_reg_;
        std::vector<float> tel_splats_millions_;
        std::string telemetry_series_label_;
        std::vector<geosun::splat::training::LossTelemetrySample> drain_scratch_;
        static constexpr size_t kMaxTelemetrySamples = 4096;

        std::atomic<bool> training_render_dirty_{false};

        mutable std::mutex dxgi_mutex_;
        mutable std::unique_ptr<DxgiVramMonitor> dxgi_monitor_;

        uint64_t last_log_gen_ = 0;
        std::deque<LogLine> log_lines_;
        static constexpr size_t kMaxLogLines = 1500;
    };

} // namespace geosun::splat::app
