/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>
#include <mutex>
#include <vector>

namespace gsplat_lfs {

    enum class GutProfStage : int {
        ProjUT = 0,
        ShGeomFwd,
        IsectDepthSort,
        IsectCountScan,
        IsectFillSort,
        RasterFwd,
        RasterBwd,
        GeomShBwd,
        BwdFusedSh0,
        BwdFusedSb,
        BwdScreenShare,
        OptVisReg,
        OptAppear,
        OptNoise,
        OptRayDepthProp,
        OptAdamBatch,
        OptRayDepthComm,
        OptPostStep,
        LossRoi,
        LossAppearFwd,
        LossPhoto,
        LossDepth,
        LossNormal,
        LossDistort,
        LossErrMap,
        LossAppearBwd,
        LossSkyboxBwd,
        OptCalib,
        OptPostBwd,
        OptSkybox,
        OptReadback,
        Count
    };

#ifdef GSPLAT_DELIVERY_MODE

    // Delivery builds strip all substage profiler state, env lookups, stage strings, and stderr output.
    inline constexpr bool gut_profile_enabled() noexcept {
        return false;
    }

    class GutSubstageProfiler {
    public:
        static GutSubstageProfiler& instance() noexcept {
            static GutSubstageProfiler inst;
            return inst;
        }
        void begin_fwd(uint32_t, cudaStream_t) noexcept {}
        void begin_bwd(cudaStream_t) noexcept {}
        void prepare_speculative_retry() noexcept {}
        void end_bwd() noexcept {}
        void mark_start(GutProfStage, cudaStream_t) noexcept {}
        void mark_stop(GutProfStage, cudaStream_t) noexcept {}
        void record_chunk_cull(uint32_t, uint32_t) noexcept {}
        void record_vis_nnz(uint32_t) noexcept {}
        void sample_active_blocks(const uint8_t*, uint32_t, cudaStream_t) noexcept {}
        void sample_tiles(const int32_t*, uint32_t, int64_t, cudaStream_t) noexcept {}
        void shutdown() noexcept {}
    };

    struct GutProfScope {
        GutProfScope(GutProfStage, cudaStream_t) noexcept {}
        ~GutProfScope() noexcept = default;
        GutProfScope(const GutProfScope&) = delete;
        GutProfScope& operator=(const GutProfScope&) = delete;
    };

#else

    inline bool gut_profile_enabled() {
        static const bool enabled = [] {
            const char* v = std::getenv("GSPLAT_GUT_PROFILE");
            return v != nullptr && v[0] != '\0' && v[0] != '0';
        }();
        return enabled;
    }

    class GutSubstageProfiler {
    public:
        static GutSubstageProfiler& instance() {
            static GutSubstageProfiler inst;
            return inst;
        }

        void begin_fwd(const uint32_t N, cudaStream_t stream) {
            if (!gut_profile_enabled())
                return;
            std::lock_guard lock(mu_);
            if (retry_pending_) {
                retry_pending_ = false;
                if (active_slot_ >= 0 && slots_[active_slot_].occupied) {
                    slots_[active_slot_].stream = stream;
                    slots_[active_slot_].n_isects = 0;
                    return;
                }
            }
            ensure_init();
            ++fwd_calls_;
            const int slot_idx = static_cast<int>((fwd_calls_ - 1) % kRingSize);
            if (slots_[slot_idx].occupied) {
                harvest_slot(slots_[slot_idx]);
            }
            active_slot_ = slot_idx;
            auto& s = slots_[slot_idx];
            s.occupied = true;
            s.warmup = (fwd_calls_ <= kWarmupCalls);
            s.N = N;
            s.stream = stream;
            s.mask = 0;
            s.n_isects = 0;
        }

        void begin_bwd(cudaStream_t stream) {
            if (!gut_profile_enabled())
                return;
            std::lock_guard lock(mu_);
            if (active_slot_ < 0 || !slots_[active_slot_].occupied)
                return;
            slots_[active_slot_].stream = stream;
        }

        void prepare_speculative_retry() {
            if (!gut_profile_enabled())
                return;
            std::lock_guard lock(mu_);
            retry_pending_ = true;
        }

        void end_bwd() {
            if (!gut_profile_enabled())
                return;
            std::lock_guard lock(mu_);
            retry_pending_ = false;
            if (fwd_calls_ > kWarmupCalls && (fwd_calls_ % kReportStride == 0)) {
                // Harvest all completed slots except the currently active one (whose post-bwd
                // optim scopes have not finished recording yet).
                for (int i = 0; i < kRingSize; ++i) {
                    if (i == active_slot_)
                        continue;
                    auto& s = slots_[i];
                    if (s.occupied && s.mask != 0 && cudaEventQuery(s.last_event) == cudaSuccess) {
                        harvest_slot(s);
                    }
                }
                print_summary("periodic");
            }
        }

        void mark_start(GutProfStage stage, cudaStream_t stream) {
            if (!gut_profile_enabled())
                return;
            std::lock_guard lock(mu_);
            if (active_slot_ < 0)
                return;
            auto& s = slots_[active_slot_];
            const int idx = static_cast<int>(stage);
            cudaEventRecord(s.start[idx], stream);
        }

        void mark_stop(GutProfStage stage, cudaStream_t stream) {
            if (!gut_profile_enabled())
                return;
            std::lock_guard lock(mu_);
            if (active_slot_ < 0)
                return;
            auto& s = slots_[active_slot_];
            const int idx = static_cast<int>(stage);
            cudaEventRecord(s.stop[idx], stream);
            s.last_event = s.stop[idx];
            s.mask |= (uint64_t{1} << idx);
        }

        void record_chunk_cull(const uint32_t culled_blocks, const uint32_t total_blocks) {
            if (!gut_profile_enabled() || total_blocks == 0u)
                return;
            std::lock_guard lock(mu_);
            if (active_slot_ < 0 || !slots_[active_slot_].occupied || slots_[active_slot_].warmup)
                return;
            ++chunk_cull_samples_;
            sum_culled_blocks_ += static_cast<double>(culled_blocks);
            sum_total_blocks_ += static_cast<double>(total_blocks);
        }

        void record_vis_nnz(const uint32_t nnz) {
            if (!gut_profile_enabled())
                return;
            std::lock_guard lock(mu_);
            if (active_slot_ < 0 || !slots_[active_slot_].occupied || slots_[active_slot_].warmup)
                return;
            ++vis_nnz_samples_;
            sum_vis_nnz_ += static_cast<double>(nnz);
        }

        void sample_active_blocks(const uint8_t* active_block_bp, const uint32_t n_warps,
                                  cudaStream_t stream) {
            if (!gut_profile_enabled() || active_block_bp == nullptr || n_warps == 0u)
                return;
            std::lock_guard lock(mu_);
            if (fwd_calls_ <= kWarmupCalls || (fwd_calls_ % 100 != 0))
                return;
            const uint32_t n_bytes = (n_warps + 7u) / 8u;
            std::vector<uint8_t> host(n_bytes);
            if (cudaMemcpyAsync(host.data(), active_block_bp, n_bytes, cudaMemcpyDeviceToHost, stream) != cudaSuccess)
                return;
            if (cudaStreamSynchronize(stream) != cudaSuccess)
                return;
            uint32_t active = 0u;
            const uint32_t full_bytes = n_warps / 8u;
            for (uint32_t i = 0; i < full_bytes; ++i) {
                uint8_t v = host[i];
                while (v != 0u) {
                    v &= static_cast<uint8_t>(v - 1u);
                    ++active;
                }
            }
            const uint32_t rem = n_warps & 7u;
            if (rem != 0u) {
                uint8_t v = static_cast<uint8_t>(host[full_bytes] & ((1u << rem) - 1u));
                while (v != 0u) {
                    v &= static_cast<uint8_t>(v - 1u);
                    ++active;
                }
            }
            ++active_block_samples_;
            sum_active_blocks_ += static_cast<double>(active);
            sum_active_total_blocks_ += static_cast<double>(n_warps);
        }

        void sample_tiles(const int32_t* tile_offsets, uint32_t n_tiles, int64_t n_isects,
                          cudaStream_t stream) {
            if (!gut_profile_enabled() || tile_offsets == nullptr || n_tiles == 0)
                return;
            std::lock_guard lock(mu_);
            if (active_slot_ >= 0) {
                slots_[active_slot_].n_isects = n_isects;
            }
            if (fwd_calls_ <= kWarmupCalls || (fwd_calls_ % 100 != 0))
                return;
            std::vector<int32_t> h_offsets(static_cast<size_t>(n_tiles) + 1u);
            if (cudaMemcpyAsync(h_offsets.data(), tile_offsets,
                                (static_cast<size_t>(n_tiles) + 1u) * sizeof(int32_t),
                                cudaMemcpyDeviceToHost, stream) != cudaSuccess) {
                return;
            }
            if (cudaStreamSynchronize(stream) != cudaSuccess)
                return;
            std::vector<int32_t> occ;
            occ.reserve(n_tiles);
            int64_t total_pairs = 0;
            for (uint32_t t = 0; t < n_tiles; ++t) {
                const int32_t c = h_offsets[t + 1] - h_offsets[t];
                if (c > 0) {
                    occ.push_back(c);
                    total_pairs += c;
                }
            }
            if (occ.empty())
                return;
            std::sort(occ.begin(), occ.end());
            const size_t k = occ.size();
            const int32_t med = occ[k / 2];
            const int32_t p95 = occ[(k * 95) / 100];
            const int32_t mx = occ.back();
            const double mean = static_cast<double>(total_pairs) / static_cast<double>(k);
            ++tile_samples_;
            sum_occ_tiles_ += static_cast<double>(k);
            sum_total_tiles_ += static_cast<double>(n_tiles);
            sum_pairs_ += static_cast<double>(total_pairs);
            sum_tile_med_ += static_cast<double>(med);
            sum_tile_mean_ += mean;
            sum_tile_p95_ += static_cast<double>(p95);
            sum_tile_max_ += static_cast<double>(mx);
            max_tile_max_ = std::max(max_tile_max_, mx);
        }

        void shutdown() noexcept {
            std::lock_guard lock(mu_);
            if (!initialized_)
                return;
            for (auto& s : slots_) {
                if (s.occupied) {
                    harvest_slot(s);
                }
                for (int i = 0; i < kStages; ++i) {
                    if (s.start[i]) {
                        (void)cudaEventDestroy(s.start[i]);
                        s.start[i] = nullptr;
                    }
                    if (s.stop[i]) {
                        (void)cudaEventDestroy(s.stop[i]);
                        s.stop[i] = nullptr;
                    }
                }
            }
            initialized_ = false;
            if (steady_frames_ > 0) {
                print_summary("final");
            }
        }

    private:
        static constexpr int kStages = static_cast<int>(GutProfStage::Count);
        static constexpr int kRingSize = 32;
        static constexpr uint64_t kWarmupCalls = 300;
        static constexpr uint64_t kReportStride = 300;

        struct Slot {
            bool occupied = false;
            bool warmup = false;
            uint32_t N = 0;
            uint64_t mask = 0;
            int64_t n_isects = 0;
            cudaStream_t stream = nullptr;
            cudaEvent_t last_event = nullptr;
            std::array<cudaEvent_t, kStages> start{};
            std::array<cudaEvent_t, kStages> stop{};
        };

        GutSubstageProfiler() = default;
        ~GutSubstageProfiler() {
            shutdown();
        }

        void ensure_init() {
            if (initialized_)
                return;
            for (auto& s : slots_) {
                for (int i = 0; i < kStages; ++i) {
                    (void)cudaEventCreate(&s.start[i]);
                    (void)cudaEventCreate(&s.stop[i]);
                }
            }
            initialized_ = true;
        }

        void harvest_slot(Slot& s) {
            if (!s.occupied)
                return;
            if (!s.warmup && s.mask != 0) {
                // Stages within a frame may execute on multiple streams (e.g. training_stream_
                // and Adam's batch_stream); synchronize every recorded stage stop event.
                for (int i = 0; i < kStages; ++i) {
                    if ((s.mask & (uint64_t{1} << i)) != 0 && s.stop[i] != nullptr) {
                        (void)cudaEventSynchronize(s.stop[i]);
                    }
                }
                ++steady_frames_;
                sum_N_ += static_cast<double>(s.N);
                sum_isects_ += static_cast<double>(s.n_isects);
                for (int i = 0; i < kStages; ++i) {
                    if ((s.mask & (uint64_t{1} << i)) != 0) {
                        float ms = 0.0f;
                        if (cudaEventElapsedTime(&ms, s.start[i], s.stop[i]) == cudaSuccess) {
                            sum_ms_[i] += static_cast<double>(ms);
                            ++count_ms_[i];
                        }
                    }
                }
            }
            s.occupied = false;
            s.mask = 0;
        }

        void print_summary(const char* tag) {
            if (steady_frames_ == 0)
                return;
            static constexpr const char* kNames[kStages] = {
                "proj_ut", "sh_geom_fwd", "isect_depth_sort", "isect_count_scan",
                "isect_fill_sort", "raster_fwd", "raster_bwd", "geom_sh_bwd",
                "  bwd_fused_sh0", "  bwd_fused_sb", "  bwd_screen_sh",
                "opt_vis_reg", "opt_appear", "opt_noise",
                "opt_ray_propose", "opt_adam_batch", "opt_ray_commit", "opt_post_step",
                "loss_roi", "loss_appear_fwd", "loss_photo", "loss_depth",
                "loss_normal", "loss_distort", "loss_err_map",
                "loss_appear_bwd", "loss_skybox_bwd",
                "opt_calib", "opt_post_bwd", "opt_skybox", "opt_readback"};
            const double inv_f = 1.0 / static_cast<double>(steady_frames_);
            const double avg_nnz = vis_nnz_samples_ > 0 ? (sum_vis_nnz_ / static_cast<double>(vis_nnz_samples_)) : 0.0;
            std::fprintf(stderr, "\n[GSPLAT_GUT_PROFILE:%s] steady_frames=%llu avg_N=%.0f avg_nnz=%.0f avg_n_isects=%.0f\n",
                         tag, static_cast<unsigned long long>(steady_frames_),
                         sum_N_ * inv_f, avg_nnz, sum_isects_ * inv_f);
            double fwd_sum = 0.0, bwd_sum = 0.0, loss_sum = 0.0, opt_sum = 0.0;
            for (int i = 0; i < kStages; ++i) {
                const double avg = count_ms_[i] > 0 ? sum_ms_[i] / static_cast<double>(count_ms_[i]) : 0.0;
                std::fprintf(stderr, "  %-18s: %7.3f ms (n=%llu)\n",
                             kNames[i], avg, static_cast<unsigned long long>(count_ms_[i]));
                if (i <= static_cast<int>(GutProfStage::RasterFwd))
                    fwd_sum += avg;
                else if (i <= static_cast<int>(GutProfStage::GeomShBwd))
                    bwd_sum += avg;
                else if (i >= static_cast<int>(GutProfStage::LossRoi) &&
                         i <= static_cast<int>(GutProfStage::LossSkyboxBwd))
                    loss_sum += avg;
                else if ((i >= static_cast<int>(GutProfStage::OptVisReg) &&
                          i <= static_cast<int>(GutProfStage::OptPostStep)) ||
                         i >= static_cast<int>(GutProfStage::OptCalib)) {
                    if (i != static_cast<int>(GutProfStage::OptPostBwd))
                        opt_sum += avg;
                }
            }
            std::fprintf(stderr, "  sum_fwd=%.3f ms | sum_loss=%.3f ms | sum_bwd=%.3f ms | sum_opt=%.3f ms\n",
                         fwd_sum, loss_sum, bwd_sum, opt_sum);
            if (chunk_cull_samples_ > 0 && sum_total_blocks_ > 0.0) {
                const double inv_c = 1.0 / static_cast<double>(chunk_cull_samples_);
                const double pct = 100.0 * sum_culled_blocks_ / sum_total_blocks_;
                std::fprintf(stderr,
                             "  %-18s: %6.2f%% (culled=%.0f/%.0f blocks, n=%llu)\n",
                             "chunk_cull", pct,
                             sum_culled_blocks_ * inv_c,
                             sum_total_blocks_ * inv_c,
                             static_cast<unsigned long long>(chunk_cull_samples_));
            }
            if (active_block_samples_ > 0 && sum_active_total_blocks_ > 0.0) {
                const double inv_a = 1.0 / static_cast<double>(active_block_samples_);
                const double pct = 100.0 * sum_active_blocks_ / sum_active_total_blocks_;
                std::fprintf(stderr,
                             "  %-18s: %6.2f%% (active=%.0f/%.0f blocks, n=%llu)\n",
                             "adam_active_blk", pct,
                             sum_active_blocks_ * inv_a,
                             sum_active_total_blocks_ * inv_a,
                             static_cast<unsigned long long>(active_block_samples_));
            }
            if (tile_samples_ > 0) {
                const double inv_t = 1.0 / static_cast<double>(tile_samples_);
                std::fprintf(stderr,
                             "  tiles(samples=%llu): occ=%.0f/%.0f pairs=%.0f med=%.1f mean=%.1f p95=%.1f avg_max=%.1f abs_max=%d\n",
                             static_cast<unsigned long long>(tile_samples_),
                             sum_occ_tiles_ * inv_t, sum_total_tiles_ * inv_t,
                             sum_pairs_ * inv_t, sum_tile_med_ * inv_t,
                             sum_tile_mean_ * inv_t, sum_tile_p95_ * inv_t,
                             sum_tile_max_ * inv_t, max_tile_max_);
            }
            std::fflush(stderr);
        }

        std::mutex mu_;
        bool initialized_ = false;
        std::array<Slot, kRingSize> slots_{};
        int active_slot_ = -1;
        bool retry_pending_ = false;
        uint64_t fwd_calls_ = 0;
        uint64_t steady_frames_ = 0;
        double sum_N_ = 0.0;
        double sum_isects_ = 0.0;
        std::array<double, kStages> sum_ms_{};
        std::array<uint64_t, kStages> count_ms_{};

        uint64_t chunk_cull_samples_ = 0;
        double sum_culled_blocks_ = 0.0;
        double sum_total_blocks_ = 0.0;
        uint64_t vis_nnz_samples_ = 0;
        double sum_vis_nnz_ = 0.0;
        uint64_t active_block_samples_ = 0;
        double sum_active_blocks_ = 0.0;
        double sum_active_total_blocks_ = 0.0;

        uint64_t tile_samples_ = 0;
        double sum_occ_tiles_ = 0.0;
        double sum_total_tiles_ = 0.0;
        double sum_pairs_ = 0.0;
        double sum_tile_med_ = 0.0;
        double sum_tile_mean_ = 0.0;
        double sum_tile_p95_ = 0.0;
        double sum_tile_max_ = 0.0;
        int32_t max_tile_max_ = 0;
    };

    struct GutProfScope {
        GutProfStage stage;
        cudaStream_t stream;
        bool active;
        GutProfScope(GutProfStage s, cudaStream_t st)
            : stage(s), stream(st), active(gut_profile_enabled()) {
            if (active)
                GutSubstageProfiler::instance().mark_start(stage, stream);
        }
        ~GutProfScope() {
            if (active)
                GutSubstageProfiler::instance().mark_stop(stage, stream);
        }
        GutProfScope(const GutProfScope&) = delete;
        GutProfScope& operator=(const GutProfScope&) = delete;
    };

#endif // GSPLAT_DELIVERY_MODE

} // namespace gsplat_lfs
