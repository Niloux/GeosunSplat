/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/error.hpp"
#include "core/export.hpp"
#include "core/tensor.hpp"
#include "io/cache_image_loader.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <future>
#include <limits>
#include <list>
#include <memory>
#include <mutex>
#include <optional>
#include <queue>
#include <set>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

struct CUstream_st;
using cudaStream_t = CUstream_st*;
struct CUevent_st;

namespace geosun::splat::io {

    class NvJpegDecoder;

    namespace config {
        constexpr size_t DEFAULT_BATCH_SIZE = 8;
        constexpr size_t DEFAULT_PREFETCH_COUNT = 8;
        constexpr size_t DEFAULT_OUTPUT_QUEUE_SIZE = 4;
        constexpr size_t DEFAULT_IO_THREADS = 2;
        constexpr size_t DEFAULT_COLD_THREADS = 2;
        constexpr size_t DEFAULT_MAX_CACHE_BYTES = 0;
        constexpr int DEFAULT_JPEG_QUALITY = 95;
        constexpr std::uintmax_t DEFAULT_MIN_SPILL_FREE_BYTES = std::uintmax_t{20} << 30;
        constexpr int DEFAULT_BATCH_TIMEOUT_MS = 3;
        constexpr int DEFAULT_OUTPUT_TIMEOUT_MS = 50;
    } // namespace config

    // Sidecar completion policy and tallying — see .codex_tmp/error-architecture-analysis.md
    // Section 7.3 (frozen) and .codex_tmp/phase-4b-loader-ledger-spec.md Section 0 for the
    // reasoning behind every choice not shown in that pseudocode.
    enum class SidecarPolicy : std::uint8_t { Required,
                                              WarnAndContinue };
    enum class SidecarKind : std::uint8_t { Mask,
                                            Depth,
                                            Normal };

    struct SidecarCount {
        std::uint64_t requested = 0;
        std::uint64_t delivered = 0;
        std::uint64_t failed = 0;
    };

    struct SidecarTally {
        SidecarCount mask;
        SidecarCount depth;
        SidecarCount normal;
    };

    struct TrainingHostCacheBudgetInput {
        std::size_t total_physical_bytes = 0;
        std::size_t available_host_bytes = 0;
        std::size_t free_vram_bytes = 0;
        std::size_t estimated_remaining_model_bytes = 0;
        std::size_t peer_host_cache_bytes = 0;
        bool wddm_shared_commit =
#ifdef _WIN32
            true;
#else
            false;
#endif
    };

    [[nodiscard]] constexpr std::size_t compute_training_host_cache_budget(
        const TrainingHostCacheBudgetInput& input) noexcept {
        if (input.total_physical_bytes == 0) {
            return 0;
        }
        constexpr std::size_t kMinBudgetBytes = std::size_t{256} << 20;
        constexpr std::size_t kMinSafetyReserveBytes = std::size_t{3} << 30;
        constexpr std::size_t kTransientGpuReserveBytes = std::size_t{4} << 30;
        constexpr std::size_t kLowRamThresholdBytes = std::size_t{40} << 30;
        constexpr std::size_t kLowRamImageCacheCapBytes = std::size_t{6} << 30;

        std::size_t max_budget =
            static_cast<std::size_t>(static_cast<double>(input.total_physical_bytes) * 0.45);
        if (input.total_physical_bytes <= kLowRamThresholdBytes) {
            const std::size_t low_ram_cap = std::min(
                kLowRamImageCacheCapBytes,
                input.total_physical_bytes / 4u);
            max_budget = std::min(max_budget, low_ram_cap);
        }
        const std::size_t min_budget =
            std::min(kMinBudgetBytes, input.total_physical_bytes / 16u);

        const std::size_t os_reserve =
            std::max(kMinSafetyReserveBytes, input.total_physical_bytes / 8u);
        std::size_t total_reserve =
            os_reserve <= std::numeric_limits<std::size_t>::max() - input.peer_host_cache_bytes
                ? os_reserve + input.peer_host_cache_bytes
                : std::numeric_limits<std::size_t>::max();

        if (input.wddm_shared_commit && input.free_vram_bytes > 0) {
            const std::size_t gpu_growth_need =
                input.estimated_remaining_model_bytes <=
                        std::numeric_limits<std::size_t>::max() - kTransientGpuReserveBytes
                    ? input.estimated_remaining_model_bytes + kTransientGpuReserveBytes
                    : std::numeric_limits<std::size_t>::max();
            const std::size_t vram_growth_cap = (input.free_vram_bytes / 10u) * 6u;
            const std::size_t wddm_reserve = std::min(vram_growth_cap, gpu_growth_need);
            total_reserve =
                total_reserve <= std::numeric_limits<std::size_t>::max() - wddm_reserve
                    ? total_reserve + wddm_reserve
                    : std::numeric_limits<std::size_t>::max();
        }

        const std::size_t available_after_reserve =
            input.available_host_bytes > total_reserve
                ? input.available_host_bytes - total_reserve
                : 0u;
        return std::clamp(available_after_reserve, min_budget, std::max(min_budget, max_budget));
    }

    constexpr size_t DECODE_FRAME_RING_CAPACITY = 14;

    struct PipelinedLoaderConfig {
        size_t jpeg_batch_size = config::DEFAULT_BATCH_SIZE;
        size_t prefetch_count = config::DEFAULT_PREFETCH_COUNT;
        size_t output_queue_size = config::DEFAULT_OUTPUT_QUEUE_SIZE;
        // Maximum number of reusable decoded RGB frame slots. Zero keeps the
        // historical 14-slot limit; training normally narrows this to the
        // tuned prefetch target plus two safety slots.
        size_t decode_frame_ring_capacity = DECODE_FRAME_RING_CAPACITY;
        size_t decoder_pool_size = config::DEFAULT_BATCH_SIZE;
        size_t io_threads = config::DEFAULT_IO_THREADS;
        size_t cold_process_threads = config::DEFAULT_COLD_THREADS;
        size_t max_cache_bytes = config::DEFAULT_MAX_CACHE_BYTES;
        int cache_jpeg_quality = config::DEFAULT_JPEG_QUALITY;
        // Optional base directory for run spill files. Empty uses %TEMP%/GeosunSplat/pipeline_runs.
        std::filesystem::path spill_base_dir;
        // A run spill never takes its volume below this much free space; an image it cannot spill is decoded again.
        std::uintmax_t min_spill_free_bytes = config::DEFAULT_MIN_SPILL_FREE_BYTES;
        std::chrono::milliseconds batch_collect_timeout{config::DEFAULT_BATCH_TIMEOUT_MS};
        std::chrono::milliseconds output_wait_timeout{config::DEFAULT_OUTPUT_TIMEOUT_MS};
        // Share of physical RAM cached images may occupy as decoded pixels; 0 caches them
        // compressed only.
        float raw_cache_memory_ratio = 0.0f;
        // Disable GPU nvJPEG decode on compact <=2.5MP datasets where CPU
        // libjpeg-turbo outpaces training and avoids GPU decoder VRAM overhead.
        bool use_gpu_jpeg_decode = true;

        // Default preserves today's unconditional "skip and continue" behavior
        // for every optional sidecar. Required fails the whole camera
        // completion instead of delivering a degraded ReadyImage.
        SidecarPolicy mask_policy = SidecarPolicy::WarnAndContinue;
        SidecarPolicy depth_policy = SidecarPolicy::WarnAndContinue;
        SidecarPolicy normal_policy = SidecarPolicy::WarnAndContinue;
    };

    /**
     * @brief Parameters for mask processing
     */
    struct MaskParams {
        bool invert = false;    // Invert mask values (1.0 - mask)
        float threshold = 0.0f; // Binary threshold: >= threshold → 1.0, else → 0.0
        bool nearest = false;   // Use nearest-neighbor downscale to preserve discrete labels
    };

    struct ImageRequest {
        size_t sequence_id;
        std::uint64_t loader_generation = 0; // internal reset-generation tag
        std::filesystem::path path;
        LoadParams params;
        // Optional mask to load alongside the image
        std::optional<std::filesystem::path> mask_path;
        // Optional depth map to load alongside the image
        std::optional<std::filesystem::path> depth_path;
        // Optional normal map to load alongside the image
        std::optional<std::filesystem::path> normal_path;
        // Convert the normal prior from OpenGL to OpenCV camera convention
        // (dataset-level decision made by the trainer's startup probe)
        bool normal_flip_yz = false;
        // Invert the sRGB display transform before the v = n*0.5+0.5 decode
        bool normal_srgb = false;
        bool normal_transform_world_to_camera = false;
        std::array<float, 9> normal_world_to_camera{};
        int aux_target_width = 0;
        int aux_target_height = 0;
        // The depth or normal prior travels at its file's size and the consumer
        // fits it to aux_target_* (geosun::splat::core::fit_depth_prior / fit_normal_prior);
        // otherwise the loader resizes it to aux_target_*.
        bool depth_own_size = false;
        bool normal_own_size = false;
        MaskParams mask_params;
        bool extract_alpha_as_mask = false;
        bool alpha_is_transparency = false;
        MaskParams alpha_mask_params;
        bool fill_masked_rgb = true;
        bool mask_keep_high_band = false;
        bool mask_keep_segment_band = false;
        std::optional<geosun::splat::core::Tensor> rgb_mask;
        std::uint64_t rgb_mask_revision = 0;
    };

    // Lifetime + cross-stream consumption guard for a reusable DecodedFrameRing slot.
    // Consumers reading the decoded frame on a CUDA stream other than the loader's
    // decode stream should bind that stream (or re-home the tensor via set_stream)
    // before dropping the lease so the ring records a GPU event before reusing the slot.
    struct LFS_IO_API DecodedFrameLease {
        virtual ~DecodedFrameLease() = default;
        virtual void bind_consumer_stream(cudaStream_t stream) noexcept = 0;
    };

    struct ReadyImage {
        size_t sequence_id;
        geosun::splat::core::Tensor tensor;              // Image tensor [C,H,W], float32
        std::optional<geosun::splat::core::Tensor> mask; // Optional mask [H,W], float32
        cudaStream_t stream = nullptr;
        // Depth and normals arrive at the request's aux_target_* size, or at their
        // file's size when depth_own_size / normal_own_size below is set.
        std::optional<geosun::splat::core::Tensor> depth;  // Optional depth [H,W], float32
        std::optional<geosun::splat::core::Tensor> normal; // Optional normals [3,H,W], float32 in [-1,1]
        // Depth and normal record readiness on different worker streams, so
        // each carries its own event; consumers must wait on both.
        CUevent_st* depth_ready_event = nullptr;
        CUevent_st* normal_ready_event = nullptr;
        std::vector<std::shared_ptr<DecodedFrameLease>> decoded_frame_leases;
        std::string error; // Non-empty for a failed primary image request
        // The request's aux_target_* (0 when unset), which own-size priors are fitted to.
        int prior_target_width = 0;
        int prior_target_height = 0;
        bool depth_own_size = false;
        bool normal_own_size = false;
    };

    // Terminal, exactly-once outcome for one accepted prefetch() sequence.
    // `outcome` owns the real ReadyImage on success and this sequence's typed
    // failure (including shutdown cancellation) otherwise.
    struct LoaderCompletion {
        std::uint64_t sequence;
        geosun::splat::Result<ReadyImage> outcome;
        SidecarTally sidecars;
    };

    /// Holds the GPU image decoders that loaders with this decoder pool size share, created up front so
    /// the first loader's first batch does not wait for decoder setup.
    class LFS_IO_API ImageDecoderWarmup {
    public:
        explicit ImageDecoderWarmup(size_t decoder_pool_size);
        ~ImageDecoderWarmup();

        ImageDecoderWarmup(const ImageDecoderWarmup&) = delete;
        ImageDecoderWarmup& operator=(const ImageDecoderWarmup&) = delete;

    private:
        size_t decoder_pool_size_ = 0;
        bool retained_ = false;
    };

    class LFS_IO_API PipelinedImageLoader {
    public:
        struct GpuMemoryStats {
            size_t output_image_bytes = 0;
            size_t output_mask_bytes = 0;
            size_t output_depth_bytes = 0;
            size_t output_normal_bytes = 0;
            size_t pending_image_bytes = 0;
            size_t pending_mask_bytes = 0;
            size_t pending_depth_bytes = 0;
            size_t pending_normal_bytes = 0;

            [[nodiscard]] size_t total_bytes() const {
                return output_image_bytes + output_mask_bytes + output_depth_bytes + output_normal_bytes +
                       pending_image_bytes + pending_mask_bytes + pending_depth_bytes + pending_normal_bytes;
            }
        };

        struct CacheStats {
            size_t jpeg_cache_entries = 0;
            size_t jpeg_cache_bytes = 0;
            size_t spill_cache_entries = 0;
            size_t spill_cache_bytes = 0;
            size_t hot_path_hits = 0;
            size_t cold_path_misses = 0;
            size_t gpu_batch_decodes = 0;
            size_t total_images_loaded = 0;
            double file_read_time_ms = 0;
            double cache_lookup_time_ms = 0;
            double gpu_decode_time_ms = 0;
            double cold_process_time_ms = 0;
            size_t total_bytes_read = 0;
            size_t total_decode_calls = 0;
            size_t cpu_decode_calls = 0;
            // Mask loading stats
            size_t masks_loaded = 0;
            size_t mask_cache_hits = 0;
            size_t mask_cache_misses = 0;
            size_t depths_loaded = 0;
            size_t normals_loaded = 0;
            // Pending pairs (for leak detection)
            size_t pending_pairs_count = 0;
            // Queue sizes (for monitoring pipeline state)
            size_t prefetch_queue_size = 0;
            size_t hot_queue_size = 0;
            size_t cold_queue_size = 0;
            size_t output_queue_size = 0;
            size_t output_image_bytes = 0;
            size_t output_mask_bytes = 0;
            size_t output_depth_bytes = 0;
            size_t output_normal_bytes = 0;
            size_t pending_image_bytes = 0;
            size_t pending_mask_bytes = 0;
            size_t pending_depth_bytes = 0;
            size_t pending_normal_bytes = 0;
            SidecarTally aggregate_sidecar_tally;
            std::uint64_t accepted_sequences = 0;
            std::uint64_t succeeded_sequences = 0;
            std::uint64_t cancelled_sequences = 0;
            std::uint64_t failed_sequences = 0;
        };

        explicit PipelinedImageLoader(PipelinedLoaderConfig config = {});
        ~PipelinedImageLoader();

        PipelinedImageLoader(const PipelinedImageLoader&) = delete;
        PipelinedImageLoader& operator=(const PipelinedImageLoader&) = delete;

        void prefetch(const std::vector<ImageRequest>& requests);
        void prefetch(size_t sequence_id, const std::filesystem::path& path, const LoadParams& params);
        // Canonicalize a run's source set before normal training consumption.
        // The encoded results remain available only in this loader's run cache.
        void canonicalize(const std::vector<ImageRequest>& requests);

        ReadyImage get();
        std::optional<ReadyImage> try_get();
        std::optional<ReadyImage> try_get_for(std::chrono::milliseconds timeout);

        [[nodiscard]] geosun::splat::Result<LoaderCompletion> get_completion();
        [[nodiscard]] std::optional<LoaderCompletion> try_get_completion();
        [[nodiscard]] std::optional<LoaderCompletion> try_get_completion_for(
            std::chrono::milliseconds timeout);

        geosun::splat::core::Tensor load_image_immediate(
            const std::filesystem::path& path, const LoadParams& params);
        // Decodes `path` on a CPU thread for the next load_image_immediate with these parameters, so that call only
        // uploads it. One image waits in host memory; nothing is allocated on the device ahead of that call.
        void decode_ahead(const std::filesystem::path& path, const LoadParams& params);

        size_t ready_count() const;
        size_t in_flight_count() const;
        void observe_training_iteration(double train_ms, double dl_wait_ms, std::size_t iter);
        void record_decode_latency(double decode_ms);
        [[nodiscard]] size_t adaptive_prefetch_target() const;
        void clear();
        void reclaim_idle_decoded_frames();
        // Evicts least recently used cached images from RAM until at least `bytes`
        // are released or none remain; returns the bytes released. When `allow_spill`
        // is false, entries are dropped immediately without disk I/O (for emergency
        // OOM recovery) and re-decoded if needed later.
        size_t release_host_cache(size_t bytes, bool allow_spill = true);
        void shutdown();
        bool is_running() const { return running_.load(); }
        CacheStats get_stats() const;
        GpuMemoryStats get_gpu_memory_stats() const;
        [[nodiscard]] size_t cached_ram_bytes() const noexcept {
            return jpeg_cache_bytes_.load(std::memory_order_relaxed);
        }
        [[nodiscard]] std::filesystem::path run_spill_directory() const;

    private:
        friend struct PipelinedImageLoaderCacheTestAccess;

        struct PrefetchedImage {
            size_t sequence_id;
            std::uint64_t loader_generation = 0;
            std::filesystem::path path;
            LoadParams params;
            std::string cache_key;
            std::shared_ptr<std::vector<uint8_t>> jpeg_data;
            std::vector<uint8_t> raw_bytes;
            bool is_cache_hit = false;
            bool is_original_jpeg = false;
            bool needs_processing = false;
            // Optional auxiliary image fields
            bool is_mask = false;        // True if this item is a mask (not an image)
            bool is_depth = false;       // True if this item is a depth map (not an image)
            bool is_normal = false;      // True if this item is a normal map (not an image)
            bool normal_flip_yz = false; // OpenGL -> OpenCV convention flip (only used if is_normal)
            bool normal_srgb = false;    // Invert sRGB encoding before decode (only used if is_normal)
            bool normal_transform_world_to_camera = false;
            std::array<float, 9> normal_world_to_camera{};
            int aux_target_width = 0;
            int aux_target_height = 0;
            bool prior_own_size = false; // depth or normal travels at its file's size
            MaskParams mask_params;      // Invert/threshold params (only used if is_mask)
            bool alpha_as_mask = false;
            bool is_alpha_mask = false;
            bool alpha_is_transparency = false;
            MaskParams alpha_mask_params;
            bool fill_masked_rgb = true;
            bool mask_keep_high_band = false;
            bool mask_keep_segment_band = false;
            bool host_oom_retried = false;
            std::optional<std::filesystem::path> rgb_mask_path;
            std::optional<geosun::splat::core::Tensor> rgb_mask;
            // Cold RGB and its sidecar share the decoded source mask. The sidecar
            // is queued first so a single cold worker can satisfy the future.
            std::shared_ptr<std::promise<geosun::splat::core::Tensor>> mask_source_promise;
            std::shared_future<geosun::splat::core::Tensor> rgb_mask_source;
        };

        // Pairing buffer: wait for the image and requested auxiliary images before output
        struct PendingPair {
            std::uint64_t loader_generation = 0;
            std::filesystem::path primary_path;
            std::optional<geosun::splat::core::Tensor> image;
            std::optional<geosun::splat::core::Tensor> mask;
            std::optional<geosun::splat::core::Tensor> depth;
            std::optional<geosun::splat::core::Tensor> normal;
            cudaStream_t stream = nullptr;
            CUevent_st* depth_ready_event = nullptr;
            CUevent_st* normal_ready_event = nullptr;
            bool mask_expected = false; // True if a mask was requested for this sequence_id
            bool depth_expected = false;
            bool normal_expected = false;
            bool mask_failed = false;
            bool depth_failed = false;
            bool normal_failed = false;
            std::vector<std::shared_ptr<DecodedFrameLease>> decoded_frame_leases;
            size_t image_bytes = 0;
            size_t mask_bytes = 0;
            size_t depth_bytes = 0;
            size_t normal_bytes = 0;
            int prior_target_width = 0;
            int prior_target_height = 0;
            bool depth_own_size = false;
            bool normal_own_size = false;
        };

        using PendingPairMap = std::unordered_map<size_t, PendingPair>;
        using PendingPairIterator = PendingPairMap::iterator;

        template <typename T>
        class ThreadSafeQueue {
        public:
            explicit ThreadSafeQueue(size_t capacity = 0)
                : capacity_(capacity) {}

            bool push(T value) {
                {
                    std::unique_lock<std::mutex> lock(mutex_);
                    not_full_cv_.wait(lock, [this] {
                        return shutdown_ || capacity_ == 0 || queue_.size() < capacity_;
                    });
                    if (shutdown_)
                        return false;
                    queue_.push(std::move(value));
                }
                cv_.notify_one();
                return true;
            }

            template <typename OnDrop>
            bool push(T value, OnDrop&& on_drop) {
                {
                    std::unique_lock<std::mutex> lock(mutex_);
                    not_full_cv_.wait(lock, [this] {
                        return shutdown_ || capacity_ == 0 || queue_.size() < capacity_;
                    });
                    if (shutdown_) {
                        on_drop(value);
                        return false;
                    }
                    queue_.push(std::move(value));
                }
                cv_.notify_one();
                return true;
            }

            T pop() {
                std::unique_lock<std::mutex> lock(mutex_);
                cv_.wait(lock, [this] { return !queue_.empty() || shutdown_; });
                if (shutdown_ && queue_.empty())
                    throw std::runtime_error("Queue shutdown");
                T value = std::move(queue_.front());
                queue_.pop();
                not_full_cv_.notify_one();
                return value;
            }

            std::optional<T> try_pop() {
                std::lock_guard<std::mutex> lock(mutex_);
                if (queue_.empty())
                    return std::nullopt;
                T value = std::move(queue_.front());
                queue_.pop();
                not_full_cv_.notify_one();
                return value;
            }

            std::optional<T> try_pop_for(std::chrono::milliseconds timeout) {
                std::unique_lock<std::mutex> lock(mutex_);
                if (!cv_.wait_for(lock, timeout, [this] { return !queue_.empty() || shutdown_; })) {
                    return std::nullopt;
                }
                if (queue_.empty())
                    return std::nullopt;
                T value = std::move(queue_.front());
                queue_.pop();
                not_full_cv_.notify_one();
                return value;
            }

            size_t size() const {
                std::lock_guard<std::mutex> lock(mutex_);
                return queue_.size();
            }

            void clear() {
                std::lock_guard<std::mutex> lock(mutex_);
                while (!queue_.empty())
                    queue_.pop();
                not_full_cv_.notify_all();
            }

            void signal_shutdown() {
                {
                    std::lock_guard<std::mutex> lock(mutex_);
                    shutdown_ = true;
                }
                cv_.notify_all();
                not_full_cv_.notify_all();
            }

        private:
            mutable std::mutex mutex_;
            std::condition_variable cv_;
            std::condition_variable not_full_cv_;
            std::queue<T> queue_;
            size_t capacity_ = 0;
            bool shutdown_ = false;
        };

        void prefetch_thread_func();
        void gpu_batch_decode_thread_func();
        void cold_process_thread_func();

        std::string make_cache_key(const std::filesystem::path& path, const LoadParams& params) const;
        bool is_jpeg_data(const std::vector<uint8_t>& data) const;
        std::vector<uint8_t> read_file(const std::filesystem::path& path) const;
        std::shared_ptr<std::vector<uint8_t>> load_cached_jpeg_blob(const std::string& cache_key);
        geosun::splat::core::Tensor decode_file_on_cpu(const std::filesystem::path& path,
                                             const LoadParams& params) const;

        enum class HostDecodeKind : uint8_t {
            UInt8,
            Float32
        };
        struct HostPixels {
            std::unique_ptr<void, void (*)(void*)> data{nullptr, nullptr};
            int width = 0;
            int height = 0;
            int channels = 0;
        };
        struct DecodeAhead {
            std::filesystem::path path;
            HostDecodeKind kind = HostDecodeKind::UInt8;
            std::future<HostPixels> pixels;
        };
        // The host decode load_image_immediate would run for these parameters, if any.
        std::optional<HostDecodeKind> host_decode_kind(const std::filesystem::path& path, const LoadParams& params);
        static HostPixels decode_on_host(const std::filesystem::path& path, HostDecodeKind kind);
        std::optional<HostPixels> take_decoded_ahead(const std::filesystem::path& path, HostDecodeKind kind) const;
        void write_derived_cache(const geosun::splat::core::Tensor& tensor,
                                 const std::string& cache_key,
                                 void* cuda_stream,
                                 const LoadParams& params);

        // Priors resized to the request's target are cached at that size after their
        // transform (Depth, DepthFloat, Normal). Priors at their own
        // size keep the file's samples (Depth8, NormalSamples*, before the normal
        // transform, which every cached visit runs again), 16-bit and float depth
        // as Depth and DepthFloat.
        enum class SidecarCacheFormat : uint8_t {
            Depth,              // lossless 16-bit sidecar of [0,1] depth
            DepthFloat,         // raw float32 depth
            Normal,             // lossless 16-bit sidecar of normals as (n+1)/2
            Depth8,             // lossless 8-bit sidecar of the depth file's samples
            NormalSamples8,     // raw RGB bytes of an 8-bit normal file
            NormalSamples16,    // lossless 16-bit sidecar of the normal file's RGB samples
            NormalSamplesFloat, // raw float32 RGB samples of the normal file
        };

        std::string make_sidecar_key(const PrefetchedImage& item, SidecarCacheFormat kind) const;
        void write_sidecar_cache(const geosun::splat::core::Tensor& tensor,
                                 const PrefetchedImage& item,
                                 SidecarCacheFormat kind,
                                 void* cuda_stream);
        geosun::splat::core::Tensor decode_cached_sidecar(const PrefetchedImage& item,
                                                void* cuda_stream);
        // A decoded depth or normal cache entry, as the first visit delivered it.
        geosun::splat::core::Tensor finish_cached_sidecar(const PrefetchedImage& item,
                                                geosun::splat::core::Tensor decoded,
                                                cudaStream_t stream) const;
        CUevent_st* record_sidecar_ready_event(cudaStream_t stream);
        std::pair<int, int> sidecar_target_size(const PrefetchedImage& item, int src_w, int src_h) const;

        struct PendingSpillItem {
            std::string key;
            std::shared_ptr<std::vector<uint8_t>> data;
            std::filesystem::path path;
            std::uint64_t spill_id = 0;
            std::uint64_t token = 0;
            size_t raw_reserved_bytes = 0;
        };

        std::shared_ptr<std::vector<uint8_t>> get_from_jpeg_cache(const std::string& cache_key);
        void put_in_jpeg_cache(const std::string& cache_key,
                               std::shared_ptr<std::vector<uint8_t>> data,
                               size_t raw_reserved_bytes = 0);
        void put_in_jpeg_cache(const std::string& cache_key,
                               std::vector<uint8_t>&& data,
                               size_t raw_reserved_bytes = 0);
        void invalidate_cache_entry(const std::string& cache_key);
        void evict_jpeg_cache_if_needed_locked(size_t required_bytes,
                                               std::vector<PendingSpillItem>& pending_spills);
        size_t extract_least_recent_until_locked(size_t cached_bytes_target,
                                                 std::vector<PendingSpillItem>& pending_spills);
        size_t drop_least_recent_batch_locked(
            size_t cached_bytes_target,
            std::shared_ptr<std::vector<uint8_t>>* dropped_out,
            size_t max_dropped,
            size_t& dropped_count) noexcept;
        void enqueue_spill_locked(const std::string& cache_key,
                                  std::shared_ptr<std::vector<uint8_t>> data,
                                  std::vector<PendingSpillItem>& pending_spills,
                                  size_t raw_reserved_bytes = 0);
        void begin_spill_batch_locked(const std::vector<PendingSpillItem>& pending_spills,
                                      std::filesystem::path& spill_folder);
        void write_spilled_items_unlocked(std::vector<PendingSpillItem> items,
                                          const std::filesystem::path& spill_folder);
        void schedule_spill_file_remove_locked(std::uint64_t spill_id,
                                               std::filesystem::path path,
                                               std::vector<std::filesystem::path>& files_to_remove);
        static void remove_files_unlocked(const std::vector<std::filesystem::path>& files);
        void relieve_host_memory_pressure();
        void relieve_host_memory_pressure_with_snapshot(std::int64_t now_ns,
                                                        size_t total_phys,
                                                        size_t available_phys);
        void cleanup_run_spill_directory();
        static void cleanup_stale_run_spill_directories();

        // Auxiliary image pairing helpers
        std::string make_mask_cache_key(
            const std::filesystem::path& path,
            const LoadParams& params) const;
        void try_complete_pair(
            size_t sequence_id,
            std::uint64_t loader_generation,
            std::optional<geosun::splat::core::Tensor> image,
            std::optional<geosun::splat::core::Tensor> mask,
            cudaStream_t stream,
            std::optional<geosun::splat::core::Tensor> depth = std::nullopt,
            std::optional<geosun::splat::core::Tensor> normal = std::nullopt,
            CUevent_st* sidecar_ready_event = nullptr,
            std::shared_ptr<DecodedFrameLease> decoded_frame_lease = nullptr);
        void try_push_ready_locked(size_t sequence_id,
                                   PendingPairIterator it,
                                   std::unique_lock<std::mutex>& pending_lock);
        void add_output_ready_bytes(const ReadyImage& ready);
        void release_output_ready_bytes(const ReadyImage& ready);
        void publish_image_failure(size_t sequence_id,
                                   std::uint64_t loader_generation,
                                   const std::filesystem::path& path,
                                   std::string message,
                                   SidecarTally tally = {},
                                   geosun::splat::ErrorCode error_code = geosun::splat::ErrorCode::DataLoss);
        void fail_sidecar_locked(size_t sequence_id,
                                 std::uint64_t loader_generation,
                                 SidecarKind kind,
                                 const std::filesystem::path& path,
                                 std::string message,
                                 std::unique_lock<std::mutex>& lock,
                                 geosun::splat::ErrorCode error_code = geosun::splat::ErrorCode::DataLoss);
        void settle_completion(std::uint64_t sequence_id,
                               std::uint64_t loader_generation,
                               geosun::splat::Result<ReadyImage> outcome,
                               SidecarTally tally);
        void accumulate_sidecar_tally(const SidecarTally& tally);
        void reconcile_ledger_on_shutdown();
        [[nodiscard]] std::optional<LoaderCompletion> take_completion(std::uint64_t sequence_id);
        void erase_pending_pair_locked(PendingPairIterator it);
        void destroy_sidecar_ready_event(CUevent_st*& event);
        void reset_pipeline_gpu_bytes();

        void publish_loader_vram_gauges() const;

        PipelinedLoaderConfig config_;
        std::atomic<bool> running_{false};
        std::vector<std::thread> io_threads_;
        std::thread gpu_decode_thread_;
        std::vector<std::thread> cold_process_threads_;

        // Non-blocking stream for the hot GPU decode path, so image decode and
        // H2D work overlap training instead of serializing on the legacy stream.
        // Images are still stream-synced before handoff (materialized on arrival).
        mutable std::mutex decode_stream_mutex_;
        mutable cudaStream_t decode_stream_ = nullptr;
        mutable std::mutex decode_ahead_mutex_;
        mutable std::optional<DecodeAhead> decode_ahead_;
        cudaStream_t sidecar_stream_ = nullptr;

        ThreadSafeQueue<ImageRequest> prefetch_queue_;
        ThreadSafeQueue<PrefetchedImage> hot_queue_;
        ThreadSafeQueue<PrefetchedImage> cold_queue_;
        ThreadSafeQueue<std::uint64_t> output_queue_;

        static constexpr std::int64_t kHostReliefCooldownNs = 5'000'000'000LL;

        struct JpegCacheEntry {
            std::shared_ptr<std::vector<uint8_t>> data;
            std::list<std::string>::iterator lru_it;
            size_t size_bytes = 0;
            size_t raw_reserved_bytes = 0;
        };
        struct InFlightSpill {
            std::shared_ptr<std::vector<uint8_t>> data;
            std::uint64_t token = 0;
            size_t size_bytes = 0;
            size_t raw_reserved_bytes = 0;
        };
        struct SpillFileRef {
            size_t readers = 0;
            bool remove_pending = false;
        };
        std::list<std::string> jpeg_lru_list_; // front = MRU, back = LRU
        std::unordered_map<std::string, JpegCacheEntry> jpeg_cache_;
        std::unordered_map<std::string, InFlightSpill> in_flight_spills_;
        size_t in_flight_spill_bytes_ = 0;
        std::unordered_map<std::uint64_t, SpillFileRef> spill_file_refs_;
        mutable std::mutex jpeg_cache_mutex_;
        std::condition_variable spill_io_cv_;
        size_t active_spill_writers_ = 0;
        std::atomic<size_t> jpeg_cache_bytes_{0};
        std::atomic<std::uint64_t> host_cache_drop_epoch_{0};
        std::atomic<std::int64_t> next_host_memory_check_ns_{0};
        std::atomic<std::int64_t> last_host_relief_ns_{0};
        mutable std::mutex avail_phys_mutex_;
        mutable std::atomic<std::int64_t> avail_phys_cache_ns_{0};
        mutable std::atomic<size_t> avail_phys_cache_bytes_{0};
        std::mutex spill_space_mutex_;
        std::int64_t spill_space_check_ns_{0};
        std::uintmax_t spill_space_cached_avail_{0};
        std::uintmax_t spill_space_written_since_check_{0};
        [[nodiscard]] size_t cached_available_physical_memory() const noexcept;
        [[nodiscard]] bool check_spill_disk_headroom(const std::filesystem::path& spill_folder,
                                                     size_t item_bytes);

        struct SpillCacheEntry {
            std::filesystem::path path;
            std::chrono::steady_clock::time_point last_access;
            size_t size_bytes = 0;
            std::uint64_t spill_id = 0;
            size_t raw_reserved_bytes = 0;
        };
        std::unordered_map<std::string, SpillCacheEntry> spill_cache_;
        std::filesystem::path spill_base_folder_;
        std::filesystem::path run_spill_folder_;
        size_t spill_cache_bytes_ = 0;
        std::uint64_t spill_sequence_ = 0;
        std::uint64_t spill_token_sequence_ = 0;
        std::atomic<bool> spill_floor_reported_{false};

        struct DecodedFrameRing;
        std::shared_ptr<DecodedFrameRing> decoded_frame_ring_;
        std::vector<geosun::splat::core::Tensor> decode_hwc_workspace_;

        // Decoded-pixel cache entries reserve their bytes here against the budget.
        size_t raw_cache_budget_bytes_ = 0;
        std::atomic<size_t> raw_cache_bytes_{0};
        [[nodiscard]] bool reserve_raw_cache(size_t bytes);

        mutable std::mutex stats_mutex_;
        mutable CacheStats stats_;
        mutable std::mutex adaptive_mutex_;
        double decode_latency_ema_ms_ = 0.0;
        double train_latency_ema_ms_ = 0.0;
        double adaptive_wait_sum_ms_ = 0.0;
        size_t adaptive_wait_samples_ = 0;
        size_t adaptive_target_ = config::DEFAULT_PREFETCH_COUNT;
        size_t adaptive_max_target_ = 12;
        size_t adaptive_low_recommendation_windows_ = 0;
        size_t adaptive_growth_cooldown_windows_ = 0;
        size_t adaptive_occupancy_ = 0;
        std::atomic<size_t> in_flight_{0};
        std::atomic<size_t> output_image_bytes_{0};
        std::atomic<size_t> output_mask_bytes_{0};
        std::atomic<size_t> output_depth_bytes_{0};
        std::atomic<size_t> output_normal_bytes_{0};
        std::atomic<size_t> pending_image_bytes_{0};
        std::atomic<size_t> pending_mask_bytes_{0};
        std::atomic<size_t> pending_depth_bytes_{0};
        std::atomic<size_t> pending_normal_bytes_{0};

        // Pairing buffer for image and auxiliary image delivery
        PendingPairMap pending_pairs_;
        mutable std::mutex pending_pairs_mutex_;

        // Sequence-keyed terminal ledger. The ledger is the sole owner of
        // settled ReadyImage payloads; output_queue_ carries only bounded
        // delivery-order tokens and therefore remains the VRAM backpressure
        // edge without being able to erase terminal metadata on shutdown.
        std::unordered_map<std::uint64_t, LoaderCompletion> ledger_;
        mutable std::mutex ledger_mutex_;
        std::condition_variable ledger_cv_;

        SidecarTally sidecar_tally_;
        mutable std::mutex sidecar_tally_mutex_;

        std::atomic<std::uint64_t> accepted_sequences_{0};
        std::atomic<std::uint64_t> succeeded_sequences_{0};
        std::atomic<std::uint64_t> failed_sequences_{0};
        std::atomic<std::uint64_t> cancelled_sequences_{0};
        std::atomic<std::uint64_t> loader_generation_{0};
        struct PinnedUploadSlot {
            void* ptr = nullptr;
            size_t capacity = 0;
            cudaEvent_t done = nullptr;
        };
        static constexpr size_t kPinnedUploadSlots = 32;
        static constexpr size_t kMaxTotalPinnedUploadBytes = 256ull * 1024ull * 1024ull;
        mutable std::mutex pinned_upload_mutex_;
        mutable std::deque<PinnedUploadSlot> pinned_upload_slots_;
        mutable size_t pinned_upload_allocated_ = 0;
        mutable size_t pinned_upload_bytes_ = 0;
        geosun::splat::core::Tensor upload_bytes_pinned_async(
            const void* src, size_t nbytes,
            const geosun::splat::core::TensorShape& shape,
            geosun::splat::core::DataType dtype,
            cudaStream_t stream) const;
        static geosun::splat::core::Tensor pinned_upload_callback(
            void* user, const void* src, size_t nbytes,
            const geosun::splat::core::TensorShape& shape,
            geosun::splat::core::DataType dtype,
            cudaStream_t stream);
        void release_pinned_upload_slots() noexcept;

        bool jpeg_decoder_retained_ = false;
        [[nodiscard]] bool use_gpu_jpeg_decoder() const;
    };

} // namespace geosun::splat::io
