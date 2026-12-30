/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "Intersect.h"
#include "Common.h"
#include "GutProfile.h"
#include "IntersectionCount.h"
#include "Ops.h"
#include "core/environment.hpp"
#include "core/error.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cuda_runtime.h>
#include <format>
#include <limits>
#include <string_view>
#include <utility>

namespace gsplat_lfs {

    namespace {
        struct IntersectBufferCache {
            struct RollingPeak {
                static constexpr size_t kBucketCalls = 256;
                static constexpr size_t kBucketCount = 2;

                std::array<size_t, kBucketCount> maxima{};
                std::array<size_t, kBucketCount> counts{};
                size_t active_bucket = 0;
                size_t samples = 0;

                void observe(const size_t value) {
                    if (counts[active_bucket] == kBucketCalls) {
                        active_bucket = (active_bucket + 1) % kBucketCount;
                        counts[active_bucket] = 0;
                        maxima[active_bucket] = 0;
                    }
                    maxima[active_bucket] = std::max(maxima[active_bucket], value);
                    ++counts[active_bucket];
                    ++samples;
                }

                [[nodiscard]] size_t peak() const noexcept {
                    return std::max(maxima[0], maxima[1]);
                }

                [[nodiscard]] bool has_samples() const noexcept {
                    return samples != 0;
                }
            };

            size_t pair_budget = 0;
            size_t raw_pair_budget = 0;
            int64_t* h_n_isects_pinned = nullptr;
            bool h_n_isects_is_pinned = false;
            static constexpr size_t kPinnedRowCountCap = 1024;
            uint64_t* h_row_counts_pinned = nullptr;
            bool h_row_counts_is_pinned = false;
            cudaEvent_t n_isects_ready_event = nullptr;
            RollingPeak isect_peak;
            size_t call_count = 0;

            IntersectBufferCache() {
#if CUDART_VERSION >= 11020
                void* ptr = nullptr;
                if (cudaMallocHost(&ptr, sizeof(int64_t)) == cudaSuccess) {
                    h_n_isects_pinned = static_cast<int64_t*>(ptr);
                    h_n_isects_is_pinned = true;
                    *h_n_isects_pinned = 0;
                }
#endif
                if (!h_n_isects_pinned) {
                    h_n_isects_pinned = new int64_t(0);
                    h_n_isects_is_pinned = false;
                }
#if CUDART_VERSION >= 11020
                {
                    void* rptr = nullptr;
                    if (cudaMallocHost(&rptr, kPinnedRowCountCap * sizeof(uint64_t)) == cudaSuccess) {
                        h_row_counts_pinned = static_cast<uint64_t*>(rptr);
                        h_row_counts_is_pinned = true;
                    }
                }
#endif
                if (!h_row_counts_pinned) {
                    h_row_counts_pinned = new uint64_t[kPinnedRowCountCap]{};
                    h_row_counts_is_pinned = false;
                }
                if (cudaEventCreateWithFlags(&n_isects_ready_event, cudaEventDisableTiming) !=
                    cudaSuccess) {
                    n_isects_ready_event = nullptr;
                }
            }

            void finish_call(const int64_t n_isects) {
                if (n_isects >= 0) {
                    isect_peak.observe(static_cast<size_t>(n_isects));
                }
            }

            bool release() noexcept {
                pair_budget = 0;
                raw_pair_budget = 0;
                isect_peak = {};
                call_count = 0;
                // Pinned n_isects slot + event stay for the TLS lifetime so a
                // mid-process release does not break a later forward on this thread.
                const bool cub_released = release_gsplat_cub_workspace();
                const bool color_grad_released = release_gsplat_color_grad_workspace();
                return cub_released && color_grad_released;
            }

            ~IntersectBufferCache() {
                release();
                cudaEvent_t count_event = std::exchange(n_isects_ready_event, nullptr);
                if (count_event) {
                    (void)cudaEventDestroy(count_event);
                }
                if (h_n_isects_pinned) {
                    if (h_n_isects_is_pinned) {
                        (void)cudaFreeHost(h_n_isects_pinned);
                    } else {
                        delete h_n_isects_pinned;
                    }
                    h_n_isects_pinned = nullptr;
                }
                if (h_row_counts_pinned) {
                    if (h_row_counts_is_pinned) {
                        (void)cudaFreeHost(h_row_counts_pinned);
                    } else {
                        delete[] h_row_counts_pinned;
                    }
                    h_row_counts_pinned = nullptr;
                }
            }
        };

        IntersectBufferCache& get_cache() {
            static thread_local IntersectBufferCache cache;
            return cache;
        }
    } // namespace

    bool release_intersect_thread_local_cache() noexcept {
        return get_cache().release();
    }

    void finalize_speculative_intersect_count(const int64_t n_isects) {
        if (auto status = validate_intersection_count(n_isects); !status) {
            throw geosun::splat::Exception(std::move(status).error());
        }
        get_cache().finish_call(n_isects);
    }

    IntersectTileResult intersect_tile(
        const float* means2d,
        const int32_t* radii,
        const float* depths,
        const int32_t* camera_ids,
        const int32_t* gaussian_ids,
        uint32_t C,
        uint32_t N,
        uint32_t tile_size,
        uint32_t tile_width,
        uint32_t tile_height,
        bool sort,
        int32_t* tiles_per_gauss_out,
        cudaStream_t stream,
        int32_t* isect_offsets, TileRange tiles, const float* conics,
        const uint32_t* tile_sub_masks,
        const IntersectArenaHooks* arena_hooks,
        bool allow_speculative,
        int64_t spec_cap_override,
        float near_plane,
        float far_plane,
        const int32_t* compact_gids,
        uint32_t max_gid_bound) {
        auto bounds_failure = [](const std::string& message, geosun::splat::ErrorCode code = geosun::splat::ErrorCode::BoundsViolation) {
            throw geosun::splat::Exception(geosun::splat::make_error(geosun::splat::ErrorInit{
                .code = code,
                .domain = geosun::splat::ErrorDomain::Rendering,
                .user_message = message,
                .detection = LFS_SOURCE_SITE_CURRENT(),
            }));
        };
        const bool packed = (camera_ids != nullptr && gaussian_ids != nullptr);
        const uint64_t dense_elements = static_cast<uint64_t>(C) * N;
        const uint64_t tile_count = static_cast<uint64_t>(tile_width) * tile_height;
        if (C == 0 || tile_count == 0 || tile_count > INT32_MAX ||
            (!packed && dense_elements > INT32_MAX)) {
            bounds_failure("gsplat primitive or tile grid exceeds the supported index range");
        }
        if ((tiles.end == UINT32_MAX && tiles.begin != 0) ||
            (tiles.end != UINT32_MAX && (tiles.begin >= tiles.end || tiles.end > tile_count))) {
            bounds_failure("gsplat tile batch is outside the image grid");
        }
        uint32_t n_elements = packed ? 0 : static_cast<uint32_t>(dense_elements);
        uint32_t nnz = 0;

        uint32_t n_tiles = static_cast<uint32_t>(tile_count);
        uint32_t tile_n_bits = static_cast<uint32_t>(floor(log2(n_tiles))) + 1;
        uint32_t cam_n_bits = static_cast<uint32_t>(floor(log2(C))) + 1;
        if (tile_n_bits + cam_n_bits > 32) {
            bounds_failure("gsplat camera/tile key exceeds 64 bits");
        }

        IntersectTileResult result = {};
        result.tiles_per_gauss = tiles_per_gauss_out;
        result.isect_ids = nullptr;
        result.flatten_ids = nullptr;
        result.n_isects = 0;
        result.n_sort = 0;

        if (n_elements == 0 && nnz == 0) {
            return result;
        }

        auto& cache = get_cache();

        uint32_t depth_u24_min_bits = 0u;
        uint32_t depth_u24_max_bits = 0u;
        uint32_t depth_u24_shift = 0u;
        const bool use_deterministic_gid_depth = (sort && !packed && C == 1u && compact_gids != nullptr);
        const uint32_t gid_bits =
            !use_deterministic_gid_depth
                ? 0u
                : ((max_gid_bound == 0u)
                       ? 32u
                       : std::clamp<uint32_t>(
                             static_cast<uint32_t>(std::bit_width(max_gid_bound > 1u ? (max_gid_bound - 1u) : 1u)),
                             1u, 32u));
        const uint32_t det_depth_end_bit = 32u + gid_bits;
        const bool use_depth_u24 =
            sort && !packed && !use_deterministic_gid_depth &&
            compute_depth_u24_key_params(
                near_plane, far_plane, depth_u24_min_bits, depth_u24_max_bits, depth_u24_shift);

        LFS_ASSERT_MSG(arena_hooks != nullptr, "gsplat intersect_tile requires arena_hooks");
        LFS_ASSERT_MSG(arena_hooks->allocate && arena_hooks->mark && arena_hooks->rewind,
                       "gsplat arena hooks missing required callbacks");
        {
            // Update pair budget cleanly using arena headroom.
            const size_t calls_seen = cache.call_count;
            if (cache.raw_pair_budget == 0 || (calls_seen & 31u) == 0) {
                size_t free_bytes = 0, total_bytes = 0;
                LFS_CUDA_CHECK_MSG(cudaMemGetInfo(&free_bytes, &total_bytes), "gsplat pair budget");
                const size_t arena_reusable =
                    arena_hooks->available_bytes ? arena_hooks->available_bytes() : 0;
                const size_t effective_free =
                    (free_bytes <= std::numeric_limits<size_t>::max() - arena_reusable)
                        ? (free_bytes + arena_reusable)
                        : std::numeric_limits<size_t>::max();
                cache.raw_pair_budget = std::max<size_t>(
                    1, std::min<size_t>(INT32_MAX, effective_free / 32));
            }
            ++cache.call_count;
            cache.pair_budget = cache.raw_pair_budget;
            if (const auto value = geosun::splat::core::environment::value("GSPLAT_PAIR_BUDGET")) {
                const auto requested = geosun::splat::core::environment::unsigned_integer<size_t>(*value);
                if (requested && *requested > 0) {
                    cache.pair_budget = std::min(cache.pair_budget, *requested);
                }
            }
            const bool single_tile = n_tiles == 1 || (tiles.end != UINT32_MAX && tiles.end - tiles.begin == 1);
            const size_t budget = std::min<size_t>(INT32_MAX, single_tile
                                                                  ? std::max<size_t>(n_elements, cache.pair_budget)
                                                                  : cache.pair_budget);

            const uint32_t subs =
                (tile_size % kCullSubTile == 0) ? (tile_size / kCullSubTile) : 0u;
            const uint32_t mask_bits = subs * subs;
            const bool want_sub_masks = (sort && !packed) && conics != nullptr &&
                                        tile_keys_fit_sub_masks(tile_size);
            const bool use_keys32 = want_sub_masks && mask_bits > 0u &&
                                    (mask_bits + tile_n_bits + cam_n_bits <= 32u);
            const size_t key_bytes = use_keys32 ? sizeof(uint32_t) : sizeof(int64_t);
            result.sub_tile_masks = want_sub_masks;

            auto align256 = [](const size_t bytes) -> size_t {
                return (bytes + 255u) & ~size_t{255};
            };

            constexpr int64_t kMinBandPairBudget = 8LL << 20;
            constexpr int64_t kMaxBandPairBudget = 32LL << 20;
            const int64_t band_pair_budget = std::clamp<int64_t>(
                static_cast<int64_t>(budget / 8u), kMinBandPairBudget, kMaxBandPairBudget);
            const bool sentinel_safe =
                use_keys32 ? ((mask_bits + tile_n_bits + cam_n_bits) <= 32u)
                           : ((tile_n_bits + cam_n_bits) <= 31u);
            const bool can_speculate =
                allow_speculative && C == 1 && !packed && sort &&
                tiles.end == UINT32_MAX && n_elements > 0 && sentinel_safe &&
                cache.h_n_isects_pinned != nullptr && cache.h_n_isects_is_pinned &&
                cache.n_isects_ready_event != nullptr;

            int64_t spec_cap = 0;
            if (can_speculate) {
                if (spec_cap_override > 0) {
                    if (spec_cap_override <= static_cast<int64_t>(budget) &&
                        spec_cap_override <= band_pair_budget) {
                        spec_cap = spec_cap_override;
                    }
                } else if (cache.isect_peak.has_samples() && cache.isect_peak.peak() > 0) {
                    const size_t peak = cache.isect_peak.peak();
                    const size_t headroom = std::max<size_t>(peak / 8u, size_t{256});
                    const size_t cand = (peak <= std::numeric_limits<size_t>::max() - headroom)
                                            ? (peak + headroom)
                                            : static_cast<size_t>(band_pair_budget);
                    if (cand <= static_cast<size_t>(band_pair_budget) && cand <= budget) {
                        spec_cap = static_cast<int64_t>(cand);
                    }
                }
            }

            auto sort_band_to_output = [&](const int64_t band_count,
                                           const int64_t band_offset,
                                           uint32_t* band_k32,
                                           int64_t* band_k64,
                                           int32_t* band_vals_in,
                                           uint32_t* out_keys32,
                                           int64_t* out_keys64,
                                           int32_t* out_flatten_ids,
                                           void* d_cub_ws,
                                           const size_t shared_cub_bytes) {
                if (sort) {
                    size_t dummy_ws = shared_cub_bytes;
                    int64_t dummy_n = band_count;
                    uint32_t dummy_end = 0;
                    if (use_keys32) {
                        uint32_t* k_out = nullptr;
                        int32_t* v_out = nullptr;
                        radix_sort_double_buffer_u32(
                            band_count, tile_n_bits, cam_n_bits, mask_bits,
                            band_k32, band_vals_in,
                            out_keys32 + band_offset, out_flatten_ids + band_offset,
                            &k_out, &v_out,
                            dummy_ws, dummy_n, dummy_end,
                            stream, d_cub_ws, shared_cub_bytes);
                        if (k_out == band_k32) {
                            LFS_CUDA_CHECK_MSG(
                                cudaMemcpyAsync(out_keys32 + band_offset, band_k32,
                                                static_cast<size_t>(band_count) * sizeof(uint32_t),
                                                cudaMemcpyDeviceToDevice, stream),
                                "gsplat band sorted u32 keys copy");
                        }
                        if (v_out == band_vals_in) {
                            LFS_CUDA_CHECK_MSG(
                                cudaMemcpyAsync(out_flatten_ids + band_offset, band_vals_in,
                                                static_cast<size_t>(band_count) * sizeof(int32_t),
                                                cudaMemcpyDeviceToDevice, stream),
                                "gsplat band sorted flatten ids copy");
                        }
                    } else {
                        int64_t* k_out = nullptr;
                        int32_t* v_out = nullptr;
                        radix_sort_double_buffer(
                            band_count, tile_n_bits, cam_n_bits, 32u,
                            band_k64, band_vals_in,
                            out_keys64 + band_offset, out_flatten_ids + band_offset,
                            &k_out, &v_out,
                            dummy_ws, dummy_n, dummy_end,
                            stream, d_cub_ws, shared_cub_bytes);
                        if (k_out == band_k64) {
                            LFS_CUDA_CHECK_MSG(
                                cudaMemcpyAsync(out_keys64 + band_offset, band_k64,
                                                static_cast<size_t>(band_count) * sizeof(int64_t),
                                                cudaMemcpyDeviceToDevice, stream),
                                "gsplat band sorted keys copy");
                        }
                        if (v_out == band_vals_in) {
                            LFS_CUDA_CHECK_MSG(
                                cudaMemcpyAsync(out_flatten_ids + band_offset, band_vals_in,
                                                static_cast<size_t>(band_count) * sizeof(int32_t),
                                                cudaMemcpyDeviceToDevice, stream),
                                "gsplat band sorted flatten ids copy");
                        }
                    }
                } else {
                    if (use_keys32) {
                        LFS_CUDA_CHECK_MSG(
                            cudaMemcpyAsync(out_keys32 + band_offset, band_k32,
                                            static_cast<size_t>(band_count) * sizeof(uint32_t),
                                            cudaMemcpyDeviceToDevice, stream),
                            "gsplat band u32 keys copy");
                    } else {
                        LFS_CUDA_CHECK_MSG(
                            cudaMemcpyAsync(out_keys64 + band_offset, band_k64,
                                            static_cast<size_t>(band_count) * sizeof(int64_t),
                                            cudaMemcpyDeviceToDevice, stream),
                            "gsplat band keys copy");
                    }
                    LFS_CUDA_CHECK_MSG(
                        cudaMemcpyAsync(out_flatten_ids + band_offset, band_vals_in,
                                        static_cast<size_t>(band_count) * sizeof(int32_t),
                                        cudaMemcpyDeviceToDevice, stream),
                        "gsplat band flatten ids copy");
                }
            };

            auto run_lpt_tile_order = [&](const size_t scratch_base,
                                          const size_t lpt_cub_bytes,
                                          int32_t* out_tile_order) {
                arena_hooks->rewind(scratch_base);
                const size_t tile_u32_bytes = static_cast<size_t>(n_tiles) * sizeof(uint32_t);
                auto* const t_keys_a = reinterpret_cast<uint32_t*>(arena_hooks->allocate(tile_u32_bytes));
                auto* const t_keys_b = reinterpret_cast<uint32_t*>(arena_hooks->allocate(tile_u32_bytes));
                auto* const t_vals_b = reinterpret_cast<int32_t*>(arena_hooks->allocate(tile_u32_bytes));
                void* const lpt_cub_ws =
                    lpt_cub_bytes > 0 ? arena_hooks->allocate(lpt_cub_bytes) : nullptr;
                const int32_t* const sorted_tiles = sort_tiles_by_count_descending(
                    isect_offsets, n_tiles,
                    t_keys_a, t_keys_b, out_tile_order, t_vals_b,
                    stream, lpt_cub_ws, lpt_cub_bytes);
                if (sorted_tiles == t_vals_b) {
                    LFS_CUDA_CHECK_MSG(
                        cudaMemcpyAsync(out_tile_order, t_vals_b, tile_u32_bytes,
                                        cudaMemcpyDeviceToDevice, stream),
                        "gsplat LPT tile order copy");
                }
            };

            if (spec_cap > 0) {
                const bool emit_tile_order =
                    isect_offsets != nullptr && n_tiles > 1;
                const size_t out_vals_bytes =
                    checked_bytes(static_cast<size_t>(spec_cap), sizeof(int32_t), "gsplat spec flatten ids");
                const size_t out_keys_bytes =
                    checked_bytes(static_cast<size_t>(spec_cap), key_bytes, "gsplat spec intersection keys");
                const size_t out_tile_order_bytes =
                    emit_tile_order
                        ? checked_bytes(static_cast<size_t>(n_tiles), sizeof(int32_t), "gsplat spec LPT tile order")
                        : 0;
                const uint32_t begin_bit = use_keys32 ? mask_bits : 32u;
                const size_t sort_cub_bytes =
                    use_keys32
                        ? query_radix_sort_workspace_bytes_u32(
                              spec_cap, tile_n_bits, cam_n_bits, begin_bit, stream)
                        : query_radix_sort_workspace_bytes(
                              spec_cap, tile_n_bits, cam_n_bits, begin_bit, stream);
                const size_t scan_cub_bytes = query_cumsum_workspace_bytes(n_elements, stream);
                const size_t shared_cub_bytes = std::max(sort_cub_bytes, scan_cub_bytes);
                const size_t depth_cub_bytes =
                    use_deterministic_gid_depth
                        ? query_depth_sort_workspace_bytes_u64(n_elements, det_depth_end_bit, stream)
                        : (use_depth_u24 ? query_depth_sort_workspace_bytes_u24(n_elements, stream)
                                         : query_depth_sort_workspace_bytes(n_elements, stream));
                const size_t lpt_cub_bytes =
                    emit_tile_order ? query_tile_order_workspace_bytes(n_tiles, stream) : 0u;

                const size_t retained_total =
                    align256(out_vals_bytes) + align256(out_keys_bytes) + align256(out_tile_order_bytes);
                const size_t depth_order_buf_bytes =
                    align256(static_cast<size_t>(n_elements) * sizeof(int32_t));
                const size_t depth_key_bytes =
                    use_deterministic_gid_depth ? sizeof(uint64_t) : sizeof(uint32_t);
                const size_t depth_temp_peak =
                    2u * align256(static_cast<size_t>(n_elements) * depth_key_bytes) +
                    align256(static_cast<size_t>(n_elements) * sizeof(int32_t)) +
                    align256(depth_cub_bytes);
                const size_t band_temp_peak =
                    align256(static_cast<size_t>(n_elements) * sizeof(int64_t)) +
                    align256(static_cast<size_t>(n_elements) * sizeof(int32_t)) +
                    align256(shared_cub_bytes) +
                    align256(static_cast<size_t>(spec_cap) * key_bytes) +
                    align256(static_cast<size_t>(spec_cap) * sizeof(int32_t));
                const size_t lpt_temp_peak =
                    emit_tile_order
                        ? (3u * align256(static_cast<size_t>(n_tiles) * sizeof(uint32_t)) +
                           align256(lpt_cub_bytes))
                        : 0u;
                const size_t scratch_peak = std::max(
                    depth_order_buf_bytes + std::max(depth_temp_peak, band_temp_peak),
                    lpt_temp_peak);
                if (arena_hooks->reserve) {
                    arena_hooks->reserve(retained_total + scratch_peak);
                }

                const size_t rewind_mark = arena_hooks->mark();
                int32_t* const out_flatten_ids =
                    reinterpret_cast<int32_t*>(arena_hooks->allocate(out_vals_bytes));
                uint32_t* const out_keys32 =
                    use_keys32 ? reinterpret_cast<uint32_t*>(arena_hooks->allocate(out_keys_bytes)) : nullptr;
                int64_t* const out_keys64 =
                    !use_keys32 ? reinterpret_cast<int64_t*>(arena_hooks->allocate(out_keys_bytes)) : nullptr;
                int32_t* const out_tile_order =
                    emit_tile_order ? reinterpret_cast<int32_t*>(arena_hooks->allocate(out_tile_order_bytes)) : nullptr;
                // Do NOT call retain_current() yet: caller must verify *h_n_isects <= spec_cap first.
                const size_t scratch_base = arena_hooks->mark();

                struct PendingEventGuard {
                    cudaEvent_t ev = nullptr;
                    ~PendingEventGuard() {
                        if (ev != nullptr) {
                            (void)cudaEventSynchronize(ev);
                        }
                    }
                } pending_guard{};

                // Stage A: global depth pre-sort.
                const int32_t* depth_order = nullptr;
                {
                    GutProfScope prof_depth(GutProfStage::IsectDepthSort, stream);
                    const size_t elem_i32_bytes = static_cast<size_t>(n_elements) * sizeof(int32_t);
                    const size_t elem_key_bytes = static_cast<size_t>(n_elements) * depth_key_bytes;
                    int32_t* const depth_order_buf =
                        reinterpret_cast<int32_t*>(arena_hooks->allocate(elem_i32_bytes));
                    const size_t after_order = arena_hooks->mark();
                    void* const d_keys_a_raw = arena_hooks->allocate(elem_key_bytes);
                    void* const d_keys_b_raw = arena_hooks->allocate(elem_key_bytes);
                    auto* const d_vals_b = reinterpret_cast<int32_t*>(arena_hooks->allocate(elem_i32_bytes));
                    void* const d_cub_depth =
                        depth_cub_bytes > 0 ? arena_hooks->allocate(depth_cub_bytes) : nullptr;
                    const int32_t* const sorted_order =
                        use_deterministic_gid_depth
                            ? sort_by_depth_deterministic_gids(
                                  depths, compact_gids, n_elements, gid_bits,
                                  static_cast<uint64_t*>(d_keys_a_raw),
                                  static_cast<uint64_t*>(d_keys_b_raw),
                                  depth_order_buf, d_vals_b, stream,
                                  radii, d_cub_depth, depth_cub_bytes)
                            : (use_depth_u24
                                   ? sort_by_depth_u24(
                                         depths, n_elements,
                                         static_cast<uint32_t*>(d_keys_a_raw),
                                         static_cast<uint32_t*>(d_keys_b_raw),
                                         depth_order_buf, d_vals_b,
                                         depth_u24_min_bits, depth_u24_max_bits, depth_u24_shift,
                                         stream, radii, d_cub_depth, depth_cub_bytes)
                                   : sort_by_depth(
                                         depths, n_elements,
                                         static_cast<uint32_t*>(d_keys_a_raw),
                                         static_cast<uint32_t*>(d_keys_b_raw),
                                         depth_order_buf, d_vals_b, stream,
                                         radii, d_cub_depth, depth_cub_bytes));
                    if (sorted_order == d_vals_b) {
                        LFS_CUDA_CHECK_MSG(
                            cudaMemcpyAsync(depth_order_buf, d_vals_b, elem_i32_bytes,
                                            cudaMemcpyDeviceToDevice, stream),
                            "gsplat spec depth order copy");
                    }
                    depth_order = depth_order_buf;
                    arena_hooks->rewind(after_order);
                }

                // Stage B: single speculative count + async D2H + bounded fill + sentinel tail + sort + offsets.
                {
                    GutProfScope prof_fill(GutProfStage::IsectFillSort, stream);
                    auto* const d_cum_tiles = reinterpret_cast<int64_t*>(
                        arena_hooks->allocate(static_cast<size_t>(n_elements) * sizeof(int64_t)));
                    auto* const d_band_counts = reinterpret_cast<int32_t*>(
                        arena_hooks->allocate(static_cast<size_t>(n_elements) * sizeof(int32_t)));
                    void* const d_cub_ws =
                        shared_cub_bytes > 0 ? arena_hooks->allocate(shared_cub_bytes) : nullptr;
                    void* const band_keys_in =
                        arena_hooks->allocate(static_cast<size_t>(spec_cap) * key_bytes);
                    auto* const band_vals_in = reinterpret_cast<int32_t*>(
                        arena_hooks->allocate(static_cast<size_t>(spec_cap) * sizeof(int32_t)));

                    launch_intersect_tile_kernel(
                        means2d, radii, depths,
                        nullptr, nullptr,
                        C, N, nnz, packed,
                        tile_size, tile_width, tile_height,
                        nullptr, d_band_counts,
                        nullptr, nullptr,
                        stream, -1, TileRange{}, depth_order, conics, tile_sub_masks);
                    compute_cumsum_gpu(d_band_counts, d_cum_tiles, n_elements, stream,
                                       d_cub_ws, shared_cub_bytes);

                    const int64_t* const d_n_isects = d_cum_tiles + (n_elements - 1u);
                    *cache.h_n_isects_pinned = -1;
                    LFS_CUDA_CHECK_MSG(
                        cudaMemcpyAsync(cache.h_n_isects_pinned, d_n_isects,
                                        sizeof(int64_t), cudaMemcpyDeviceToHost, stream),
                        "gsplat speculative intersection-count readback");
                    const cudaError_t rec_err = cudaEventRecord(cache.n_isects_ready_event, stream);
                    if (rec_err != cudaSuccess) {
                        (void)cudaStreamSynchronize(stream);
                        LFS_CUDA_CHECK_MSG(
                            rec_err,
                            "gsplat speculative intersection-count event record");
                    }
                    pending_guard.ev = cache.n_isects_ready_event;

                    uint32_t* const band_k32 = use_keys32 ? static_cast<uint32_t*>(band_keys_in) : nullptr;
                    int64_t* const band_k64 = !use_keys32 ? static_cast<int64_t*>(band_keys_in) : nullptr;
                    // CUB DeviceRadixSortOnesweep uses 8-bit passes; when the pass count is even
                    // (e.g. 9..16 tile+cam bits -> 2 passes), starting in the output buffers makes
                    // the final pass land directly in out_keys / out_flatten_ids with zero D2D copies.
                    const uint32_t radix_sort_bits = tile_n_bits + cam_n_bits;
                    const bool fill_in_out = sort && ((((radix_sort_bits + 7u) / 8u) & 1u) == 0u);
                    uint32_t* const fill_k32 = fill_in_out ? out_keys32 : band_k32;
                    int64_t* const fill_k64 = fill_in_out ? out_keys64 : band_k64;
                    int32_t* const fill_vals = fill_in_out ? out_flatten_ids : band_vals_in;

                    launch_intersect_tile_kernel(
                        means2d, radii, depths,
                        nullptr, nullptr,
                        C, N, nnz, packed,
                        tile_size, tile_width, tile_height,
                        d_cum_tiles, nullptr,
                        fill_k64, fill_vals,
                        stream, spec_cap, TileRange{}, depth_order, conics,
                        tile_sub_masks, fill_k32, mask_bits);

                    if (use_keys32) {
                        launch_fill_isect_sentinels_tail_u32_kernel(
                            d_n_isects, fill_k32, fill_vals, spec_cap,
                            std::numeric_limits<uint32_t>::max(), stream);
                    } else {
                        launch_fill_isect_sentinels_tail_kernel(
                            d_n_isects, fill_k64, fill_vals, spec_cap,
                            std::numeric_limits<int64_t>::max(), stream);
                    }

                    if (fill_in_out) {
                        size_t dummy_ws = shared_cub_bytes;
                        int64_t dummy_n = spec_cap;
                        uint32_t dummy_end = 0;
                        if (use_keys32) {
                            uint32_t* k_out = nullptr;
                            int32_t* v_out = nullptr;
                            radix_sort_double_buffer_u32(
                                spec_cap, tile_n_bits, cam_n_bits, mask_bits,
                                out_keys32, out_flatten_ids,
                                band_k32, band_vals_in,
                                &k_out, &v_out,
                                dummy_ws, dummy_n, dummy_end,
                                stream, d_cub_ws, shared_cub_bytes);
                            if (k_out == band_k32) {
                                LFS_CUDA_CHECK_MSG(
                                    cudaMemcpyAsync(out_keys32, band_k32,
                                                    static_cast<size_t>(spec_cap) * sizeof(uint32_t),
                                                    cudaMemcpyDeviceToDevice, stream),
                                    "gsplat spec sorted u32 keys fallback copy");
                            }
                            if (v_out == band_vals_in) {
                                LFS_CUDA_CHECK_MSG(
                                    cudaMemcpyAsync(out_flatten_ids, band_vals_in,
                                                    static_cast<size_t>(spec_cap) * sizeof(int32_t),
                                                    cudaMemcpyDeviceToDevice, stream),
                                    "gsplat spec sorted flatten ids fallback copy");
                            }
                        } else {
                            int64_t* k_out = nullptr;
                            int32_t* v_out = nullptr;
                            radix_sort_double_buffer(
                                spec_cap, tile_n_bits, cam_n_bits, 32u,
                                out_keys64, out_flatten_ids,
                                band_k64, band_vals_in,
                                &k_out, &v_out,
                                dummy_ws, dummy_n, dummy_end,
                                stream, d_cub_ws, shared_cub_bytes);
                            if (k_out == band_k64) {
                                LFS_CUDA_CHECK_MSG(
                                    cudaMemcpyAsync(out_keys64, band_k64,
                                                    static_cast<size_t>(spec_cap) * sizeof(int64_t),
                                                    cudaMemcpyDeviceToDevice, stream),
                                    "gsplat spec sorted keys fallback copy");
                            }
                            if (v_out == band_vals_in) {
                                LFS_CUDA_CHECK_MSG(
                                    cudaMemcpyAsync(out_flatten_ids, band_vals_in,
                                                    static_cast<size_t>(spec_cap) * sizeof(int32_t),
                                                    cudaMemcpyDeviceToDevice, stream),
                                    "gsplat spec sorted flatten ids fallback copy");
                            }
                        }
                    } else {
                        sort_band_to_output(
                            spec_cap, 0, band_k32, band_k64, band_vals_in,
                            out_keys32, out_keys64, out_flatten_ids,
                            d_cub_ws, shared_cub_bytes);
                    }

                    if (isect_offsets != nullptr) {
                        if (use_keys32) {
                            launch_intersect_offset_u32_kernel(
                                out_keys32, static_cast<uint32_t>(spec_cap),
                                C, tile_width, tile_height, mask_bits,
                                isect_offsets, stream);
                        } else {
                            intersect_offset(
                                out_keys64, static_cast<int32_t>(spec_cap),
                                C, tile_width, tile_height,
                                isect_offsets, stream);
                        }
                    }
                }

                result.isect_keys32 = out_keys32;
                result.isect_ids = out_keys64;
                result.flatten_ids = out_flatten_ids;
                result.n_isects = spec_cap;
                result.n_sort = static_cast<int32_t>(spec_cap);
                result.tile_order = nullptr;

                if (emit_tile_order) {
                    run_lpt_tile_order(scratch_base, lpt_cub_bytes, out_tile_order);
                    result.tile_order = out_tile_order;
                }

                arena_hooks->rewind(scratch_base);
                result.speculative = IntersectSpeculativePending{
                    .count_event = cache.n_isects_ready_event,
                    .h_n_isects = cache.h_n_isects_pinned,
                    .spec_cap = spec_cap,
                    .rewind_mark = rewind_mark,
                    .retain_mark = scratch_base,
                    .active = true,
                };
                pending_guard.ev = nullptr;
                return result;
            }

            // Pass 0: count intersections per tile row (and total per splat into tiles_per_gauss_out).
            const size_t mark0 = arena_hooks->mark();
            const size_t total_rows = static_cast<size_t>(C) * static_cast<size_t>(tile_height);
            const size_t row_count_bytes = checked_bytes(total_rows, sizeof(unsigned long long), "gsplat row counts");
            auto* d_row_counts = reinterpret_cast<unsigned long long*>(arena_hooks->allocate(row_count_bytes));
            LFS_CUDA_CHECK_MSG(cudaMemsetAsync(d_row_counts, 0, row_count_bytes, stream),
                               "gsplat row count zeroing");
            {
                GutProfScope prof_count(GutProfStage::IsectCountScan, stream);
                launch_intersect_count_rows_kernel(
                    means2d, radii, nullptr,
                    C, N, nnz, packed,
                    tile_size, tile_width, tile_height,
                    want_sub_masks, tiles, conics, tile_sub_masks,
                    d_row_counts, tiles_per_gauss_out, stream);
            }
            static_assert(sizeof(unsigned long long) == sizeof(uint64_t));
            std::vector<uint64_t> fallback_row_counts;
            uint64_t* h_row_counts = cache.h_row_counts_pinned;
            if (total_rows > IntersectBufferCache::kPinnedRowCountCap || h_row_counts == nullptr) {
                fallback_row_counts.resize(total_rows);
                h_row_counts = fallback_row_counts.data();
            }
            LFS_CUDA_CHECK_MSG(
                cudaMemcpyAsync(h_row_counts, d_row_counts, row_count_bytes, cudaMemcpyDeviceToHost, stream),
                "gsplat row counts readback");
            LFS_CUDA_CHECK_MSG(cudaStreamSynchronize(stream), "gsplat row counts sync");
            arena_hooks->rewind(mark0);

            int64_t n_isects = 0;
            for (size_t r = 0; r < total_rows; ++r) {
                n_isects += static_cast<int64_t>(h_row_counts[r]);
            }
            if (auto status = validate_intersection_count(n_isects); !status) {
                throw geosun::splat::Exception(std::move(status).error());
            }
            result.n_isects = n_isects;

            if (n_isects > static_cast<int64_t>(budget)) {
                result.isect_ids = nullptr;
                result.isect_keys32 = nullptr;
                result.flatten_ids = nullptr;
                result.n_sort = 0;
                result.tile_order = nullptr;
                return result;
            }

            if (n_isects == 0) {
                if (isect_offsets != nullptr) {
                    const size_t offset_count = static_cast<size_t>(C) * static_cast<size_t>(n_tiles) + 1u;
                    LFS_CUDA_CHECK_MSG(
                        cudaMemsetAsync(isect_offsets, 0, offset_count * sizeof(int32_t), stream),
                        "gsplat empty arena intersection-offset clear");
                }
                cache.finish_call(0);
                return result;
            }

            // Partition active tile rows into bounded pair bands so radix sort scratch stays small.
            struct RowBand {
                TileRange range{};
                int64_t offset = 0;
                int64_t count = 0;
            };
            std::vector<RowBand> bands;
            int64_t max_band_n = 0;
            if (C == 1 && sort) {
                const uint32_t r_first = (tiles.end == UINT32_MAX) ? 0u : (tiles.begin / tile_width);
                const uint32_t r_last = (tiles.end == UINT32_MAX) ? tile_height : ((tiles.end - 1) / tile_width + 1);
                const uint32_t active_begin = (tiles.end == UINT32_MAX) ? 0u : tiles.begin;
                const uint32_t active_end = (tiles.end == UINT32_MAX) ? n_tiles : tiles.end;

                int64_t running_offset = 0;
                uint32_t band_r_start = r_first;
                int64_t band_acc = 0;
                for (uint32_t r = r_first; r < r_last; ++r) {
                    const int64_t row_n = static_cast<int64_t>(h_row_counts[r]);
                    if (row_n == 0) {
                        if (band_acc > 0) {
                            TileRange tr{
                                std::max(active_begin, band_r_start * tile_width),
                                std::min(active_end, r * tile_width)};
                            bands.push_back({tr, running_offset, band_acc});
                            max_band_n = std::max(max_band_n, band_acc);
                            running_offset += band_acc;
                            band_acc = 0;
                        }
                        band_r_start = r + 1;
                        continue;
                    }
                    if (band_acc > 0 && band_acc + row_n > band_pair_budget) {
                        TileRange tr{
                            std::max(active_begin, band_r_start * tile_width),
                            std::min(active_end, r * tile_width)};
                        bands.push_back({tr, running_offset, band_acc});
                        max_band_n = std::max(max_band_n, band_acc);
                        running_offset += band_acc;
                        band_r_start = r;
                        band_acc = 0;
                    }
                    band_acc += row_n;
                }
                if (band_acc > 0) {
                    TileRange tr{
                        std::max(active_begin, band_r_start * tile_width),
                        std::min(active_end, r_last * tile_width)};
                    bands.push_back({tr, running_offset, band_acc});
                    max_band_n = std::max(max_band_n, band_acc);
                    running_offset += band_acc;
                }
                LFS_ASSERT_MSG(running_offset == n_isects, "gsplat row band partition mismatch");
                if (bands.size() == 1 && tiles.end == UINT32_MAX) {
                    bands[0].range = TileRange{};
                }
            } else {
                bands.push_back({tiles, 0, n_isects});
                max_band_n = n_isects;
            }

            const bool emit_tile_order =
                isect_offsets != nullptr && C == 1 &&
                tiles.end == UINT32_MAX && n_tiles > 1 && n_isects > 0;

            const size_t out_vals_bytes = checked_bytes(static_cast<size_t>(n_isects), sizeof(int32_t), "gsplat flatten ids");
            const size_t out_keys_bytes = checked_bytes(static_cast<size_t>(n_isects), key_bytes, "gsplat intersection keys");
            const size_t out_tile_order_bytes =
                emit_tile_order ? checked_bytes(static_cast<size_t>(n_tiles), sizeof(int32_t), "gsplat LPT tile order") : 0;

            const uint32_t begin_bit = use_keys32 ? mask_bits : (sort && !packed ? 32u : 0u);
            size_t sort_cub_bytes = 0;
            if (sort) {
                for (const auto& band : bands) {
                    const size_t band_cub =
                        use_keys32
                            ? query_radix_sort_workspace_bytes_u32(
                                  band.count, tile_n_bits, cam_n_bits, begin_bit, stream)
                            : query_radix_sort_workspace_bytes(
                                  band.count, tile_n_bits, cam_n_bits, begin_bit, stream);
                    sort_cub_bytes = std::max(sort_cub_bytes, band_cub);
                }
            }
            const size_t scan_cub_bytes = query_cumsum_workspace_bytes(n_elements, stream);
            const size_t shared_cub_bytes = std::max(sort_cub_bytes, scan_cub_bytes);
            const size_t depth_cub_bytes =
                (sort && !packed)
                    ? (use_deterministic_gid_depth
                           ? query_depth_sort_workspace_bytes_u64(n_elements, det_depth_end_bit, stream)
                           : (use_depth_u24 ? query_depth_sort_workspace_bytes_u24(n_elements, stream)
                                            : query_depth_sort_workspace_bytes(n_elements, stream)))
                    : 0u;
            const size_t lpt_cub_bytes =
                emit_tile_order ? query_tile_order_workspace_bytes(n_tiles, stream) : 0u;

            const size_t retained_total =
                align256(out_vals_bytes) + align256(out_keys_bytes) + align256(out_tile_order_bytes);
            const size_t depth_order_buf_bytes =
                (sort && !packed) ? align256(static_cast<size_t>(n_elements) * sizeof(int32_t)) : 0u;
            const size_t depth_key_bytes =
                use_deterministic_gid_depth ? sizeof(uint64_t) : sizeof(uint32_t);
            const size_t depth_temp_peak =
                (sort && !packed)
                    ? (2u * align256(static_cast<size_t>(n_elements) * depth_key_bytes) +
                       align256(static_cast<size_t>(n_elements) * sizeof(int32_t)) +
                       align256(depth_cub_bytes))
                    : 0u;
            const size_t band_temp_peak =
                align256(static_cast<size_t>(n_elements) * sizeof(int64_t)) +
                align256(static_cast<size_t>(n_elements) * sizeof(int32_t)) +
                align256(shared_cub_bytes) +
                align256(static_cast<size_t>(max_band_n) * key_bytes) +
                align256(static_cast<size_t>(max_band_n) * sizeof(int32_t));
            const size_t lpt_temp_peak =
                emit_tile_order
                    ? (3u * align256(static_cast<size_t>(n_tiles) * sizeof(uint32_t)) + align256(lpt_cub_bytes))
                    : 0u;
            const size_t scratch_peak = std::max(
                depth_order_buf_bytes + std::max(depth_temp_peak, band_temp_peak),
                lpt_temp_peak);
            if (arena_hooks->reserve) {
                arena_hooks->reserve(retained_total + scratch_peak);
            }

            // Allocate retained outputs contiguously at mark0 (zero copy).
            int32_t* const out_flatten_ids =
                reinterpret_cast<int32_t*>(arena_hooks->allocate(out_vals_bytes));
            uint32_t* const out_keys32 =
                use_keys32 ? reinterpret_cast<uint32_t*>(arena_hooks->allocate(out_keys_bytes)) : nullptr;
            int64_t* const out_keys64 =
                !use_keys32 ? reinterpret_cast<int64_t*>(arena_hooks->allocate(out_keys_bytes)) : nullptr;
            int32_t* const out_tile_order =
                emit_tile_order ? reinterpret_cast<int32_t*>(arena_hooks->allocate(out_tile_order_bytes)) : nullptr;
            if (arena_hooks->retain_outputs && arena_hooks->retain_current) {
                arena_hooks->retain_current();
            }

            const size_t scratch_base = arena_hooks->mark();

            // Stage A: global depth pre-sort (temp arrays immediately reclaimed via rewind).
            const int32_t* depth_order = nullptr;
            if (sort && !packed) {
                GutProfScope prof_depth(GutProfStage::IsectDepthSort, stream);
                const size_t elem_i32_bytes = static_cast<size_t>(n_elements) * sizeof(int32_t);
                const size_t elem_key_bytes = static_cast<size_t>(n_elements) * depth_key_bytes;
                int32_t* const depth_order_buf =
                    reinterpret_cast<int32_t*>(arena_hooks->allocate(elem_i32_bytes));
                const size_t after_order = arena_hooks->mark();
                void* const d_keys_a_raw = arena_hooks->allocate(elem_key_bytes);
                void* const d_keys_b_raw = arena_hooks->allocate(elem_key_bytes);
                auto* const d_vals_b = reinterpret_cast<int32_t*>(arena_hooks->allocate(elem_i32_bytes));
                void* const d_cub_depth =
                    depth_cub_bytes > 0 ? arena_hooks->allocate(depth_cub_bytes) : nullptr;
                const int32_t* const sorted_order =
                    use_deterministic_gid_depth
                        ? sort_by_depth_deterministic_gids(
                              depths, compact_gids, n_elements, gid_bits,
                              static_cast<uint64_t*>(d_keys_a_raw),
                              static_cast<uint64_t*>(d_keys_b_raw),
                              depth_order_buf, d_vals_b, stream,
                              radii, d_cub_depth, depth_cub_bytes)
                        : (use_depth_u24
                               ? sort_by_depth_u24(
                                     depths, n_elements,
                                     static_cast<uint32_t*>(d_keys_a_raw),
                                     static_cast<uint32_t*>(d_keys_b_raw),
                                     depth_order_buf, d_vals_b,
                                     depth_u24_min_bits, depth_u24_max_bits, depth_u24_shift,
                                     stream, radii, d_cub_depth, depth_cub_bytes)
                               : sort_by_depth(
                                     depths, n_elements,
                                     static_cast<uint32_t*>(d_keys_a_raw),
                                     static_cast<uint32_t*>(d_keys_b_raw),
                                     depth_order_buf, d_vals_b, stream,
                                     radii, d_cub_depth, depth_cub_bytes));
                if (sorted_order == d_vals_b) {
                    LFS_CUDA_CHECK_MSG(
                        cudaMemcpyAsync(depth_order_buf, d_vals_b, elem_i32_bytes,
                                        cudaMemcpyDeviceToDevice, stream),
                        "gsplat depth order copy");
                }
                depth_order = depth_order_buf;
                arena_hooks->rewind(after_order);
            }

            // Stage B: band-by-band intersection fill + radix sort directly into output slices.
            {
                GutProfScope prof_fill(GutProfStage::IsectFillSort, stream);
                auto* const d_cum_tiles = reinterpret_cast<int64_t*>(
                    arena_hooks->allocate(static_cast<size_t>(n_elements) * sizeof(int64_t)));
                auto* const d_band_counts = reinterpret_cast<int32_t*>(
                    arena_hooks->allocate(static_cast<size_t>(n_elements) * sizeof(int32_t)));
                void* const d_cub_ws =
                    shared_cub_bytes > 0 ? arena_hooks->allocate(shared_cub_bytes) : nullptr;
                void* const band_keys_in = arena_hooks->allocate(static_cast<size_t>(max_band_n) * key_bytes);
                auto* const band_vals_in = reinterpret_cast<int32_t*>(
                    arena_hooks->allocate(static_cast<size_t>(max_band_n) * sizeof(int32_t)));

                for (const auto& band : bands) {
                    if (bands.size() == 1 && band.range.end == UINT32_MAX && tiles_per_gauss_out != nullptr) {
                        launch_gather_band_counts_kernel(
                            tiles_per_gauss_out, depth_order, d_band_counts, n_elements, stream);
                    } else {
                        launch_intersect_tile_kernel(
                            means2d, radii, depths,
                            nullptr, nullptr,
                            C, N, nnz, packed,
                            tile_size, tile_width, tile_height,
                            nullptr,
                            d_band_counts,
                            nullptr, nullptr,
                            stream, -1, band.range, depth_order, conics, tile_sub_masks);
                    }
                    compute_cumsum_gpu(d_band_counts, d_cum_tiles, n_elements, stream,
                                       d_cub_ws, shared_cub_bytes);

                    uint32_t* const band_k32 = use_keys32 ? static_cast<uint32_t*>(band_keys_in) : nullptr;
                    int64_t* const band_k64 = !use_keys32 ? static_cast<int64_t*>(band_keys_in) : nullptr;
                    launch_intersect_tile_kernel(
                        means2d, radii, depths,
                        nullptr, nullptr,
                        C, N, nnz, packed,
                        tile_size, tile_width, tile_height,
                        d_cum_tiles,
                        nullptr,
                        band_k64,
                        band_vals_in,
                        stream, band.count, band.range, depth_order, conics,
                        tile_sub_masks,
                        band_k32,
                        mask_bits);

                    sort_band_to_output(
                        band.count, band.offset, band_k32, band_k64, band_vals_in,
                        out_keys32, out_keys64, out_flatten_ids,
                        d_cub_ws, shared_cub_bytes);
                }

                if (isect_offsets != nullptr) {
                    if (use_keys32) {
                        launch_intersect_offset_u32_kernel(
                            out_keys32, static_cast<uint32_t>(n_isects),
                            C, tile_width, tile_height, mask_bits,
                            isect_offsets, stream);
                    } else {
                        intersect_offset(
                            out_keys64, static_cast<int32_t>(n_isects),
                            C, tile_width, tile_height,
                            isect_offsets, stream);
                    }
                }
            }

            result.isect_keys32 = out_keys32;
            result.isect_ids = out_keys64;
            result.flatten_ids = out_flatten_ids;
            result.n_sort = static_cast<int32_t>(n_isects);
            result.tile_order = nullptr;

            if (emit_tile_order) {
                run_lpt_tile_order(scratch_base, lpt_cub_bytes, out_tile_order);
                result.tile_order = out_tile_order;
            }

            arena_hooks->rewind(scratch_base);
            GutSubstageProfiler::instance().sample_tiles(isect_offsets, n_tiles, n_isects, stream);
            cache.finish_call(n_isects);
            return result;
        }
    }

    void intersect_offset(
        const int64_t* isect_ids,
        int32_t n_isects,
        uint32_t C,
        uint32_t tile_width,
        uint32_t tile_height,
        int32_t* isect_offsets,
        cudaStream_t stream) {
        const uint32_t n_keys = n_isects < 0 ? 0u : static_cast<uint32_t>(n_isects);
        if (n_keys == 0) {
            LFS_CUDA_CHECK_MSG(
                cudaMemsetAsync(isect_offsets, 0,
                                (static_cast<size_t>(C) * tile_height * tile_width + 1u) *
                                    sizeof(int32_t),
                                stream),
                "gsplat empty intersection-offset output");
            return;
        }

        launch_intersect_offset_kernel(
            isect_ids, n_keys,
            C, tile_width, tile_height,
            isect_offsets, stream);
    }

} // namespace gsplat_lfs
