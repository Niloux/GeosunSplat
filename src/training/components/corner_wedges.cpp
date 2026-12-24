/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "corner_wedges.hpp"
#include "core/assert.hpp"
#include "core/cuda_error.hpp"
#include "core/tensor/internal/cuda_stream_context.hpp"
#include "kernels/corner_wedges.hpp"

#include <algorithm>
#include <vector>

namespace geosun::splat::training {
    namespace {

        using geosun::splat::core::DataType;
        using geosun::splat::core::Device;
        using geosun::splat::core::Tensor;

        constexpr float kMinWedgeShare = 0.001f;
        constexpr float kMaxWedgeShare = 0.1f;

        // Clears the runs outside the unbroken spans of lines with a run that start at the first or the last line.
        void keep_corner_spans(int* const runs, const int lines) {
            int first = 0;
            while (first < lines && runs[first] > 0)
                ++first;
            int last = lines;
            while (last > first && runs[last - 1] > 0)
                --last;
            std::fill(runs + first, runs + last, 0);
        }

        [[nodiscard]] bool any_run(const int* const runs, const int count) {
            for (int i = 0; i < count; ++i) {
                if (runs[i] > 0)
                    return true;
            }
            return false;
        }

        // Exact integer pixel count covered by the union of the 4 edge runs (avoids GPU round-trip).
        [[nodiscard]] float compute_wedge_share_host(const int* const left,
                                                     const int* const right,
                                                     const int* const top,
                                                     const int* const bottom,
                                                     const int height,
                                                     const int width) {
            int max_top = 0;
            int max_bottom = 0;
            std::vector<int> top_cols;
            std::vector<int> bot_cols;
            top_cols.reserve(static_cast<size_t>(width));
            bot_cols.reserve(static_cast<size_t>(width));
            for (int c = 0; c < width; ++c) {
                if (top[c] > 0) {
                    max_top = std::max(max_top, top[c]);
                    top_cols.push_back(c);
                }
                if (bottom[c] > 0) {
                    max_bottom = std::max(max_bottom, bottom[c]);
                    bot_cols.push_back(c);
                }
            }
            int64_t wedge_pixels = 0;
            for (int r = 0; r < height; ++r) {
                const int c_lo = std::clamp(left[r], 0, width);
                const int c_hi = std::max(c_lo, width - std::clamp(right[r], 0, width));
                wedge_pixels += static_cast<int64_t>(width - (c_hi - c_lo));
                if (c_lo < c_hi) {
                    const bool in_top = (r < max_top);
                    const bool in_bot = (r >= height - max_bottom);
                    if (in_top && in_bot) {
                        for (int c = c_lo; c < c_hi; ++c) {
                            if (r < top[c] || r >= height - bottom[c])
                                ++wedge_pixels;
                        }
                    } else if (in_top) {
                        for (const int c : top_cols) {
                            if (c >= c_lo && c < c_hi && r < top[c])
                                ++wedge_pixels;
                        }
                    } else if (in_bot) {
                        for (const int c : bot_cols) {
                            if (c >= c_lo && c < c_hi && r >= height - bottom[c])
                                ++wedge_pixels;
                        }
                    }
                }
            }
            const int64_t total_pixels = static_cast<int64_t>(height) * static_cast<int64_t>(width);
            return total_pixels > 0
                       ? static_cast<float>(static_cast<double>(wedge_pixels) / static_cast<double>(total_pixels))
                       : 0.0f;
        }

        [[nodiscard]] kernels::EdgeRuns<const int> runs_of(const CornerWedges& wedges) {
            return {.left = wedges.left.ptr<int>(),
                    .right = wedges.right.ptr<int>(),
                    .top = wedges.top.ptr<int>(),
                    .bottom = wedges.bottom.ptr<int>()};
        }

        // Filters packed [left(H), right(H), top(W), bottom(W)] in-place; returns true if
        // the corner wedges pass the [kMinWedgeShare, kMaxWedgeShare] area gate.
        [[nodiscard]] bool filter_and_grow_runs_host(
            int* const packed_host,
            const int height,
            const int width,
            const int reach) {
            int* const left_h = packed_host;
            int* const right_h = left_h + height;
            int* const top_h = right_h + height;
            int* const bottom_h = top_h + width;
            keep_corner_spans(left_h, height);
            keep_corner_spans(right_h, height);
            keep_corner_spans(top_h, width);
            keep_corner_spans(bottom_h, width);
            if (!any_run(left_h, height) && !any_run(right_h, height) &&
                !any_run(top_h, width) && !any_run(bottom_h, width)) {
                return false;
            }
            const float share = compute_wedge_share_host(left_h, right_h, top_h, bottom_h, height, width);
            if (share < kMinWedgeShare || share > kMaxWedgeShare) {
                return false;
            }
            if (reach > 0) {
                const auto grow = [reach](int* const runs, const int count, const int limit) {
                    for (int i = 0; i < count; ++i) {
                        if (runs[i] > 0)
                            runs[i] = std::min(runs[i] + reach, limit);
                    }
                };
                grow(left_h, height, width);
                grow(right_h, height, width);
                grow(top_h, width, height);
                grow(bottom_h, width, height);
            }
            return true;
        }

        [[nodiscard]] CornerWedges slice_uploaded_wedges(
            Tensor uploaded,
            const int height,
            const int width,
            const size_t packed_len) {
            const int h_off = height;
            const int t_off = 2 * height;
            const int b_off = 2 * height + width;
            return CornerWedges{
                .height = height,
                .width = width,
                .left = uploaded.slice(0, 0, h_off),
                .right = uploaded.slice(0, h_off, t_off),
                .top = uploaded.slice(0, t_off, b_off),
                .bottom = uploaded.slice(0, b_off, static_cast<int>(packed_len)),
            };
        }

        void enqueue_edge_black_runs(
            const Tensor& image,
            int* const packed_ptr,
            const int channels,
            const int height,
            const int width,
            const cudaStream_t stream) {
            const kernels::EdgeRuns<int> gpu_runs{
                .left = packed_ptr,
                .right = packed_ptr + height,
                .top = packed_ptr + 2 * height,
                .bottom = packed_ptr + 2 * height + width,
            };
            if (image.dtype() == DataType::UInt8) {
                const auto source = image.is_contiguous() ? image : image.contiguous();
                source.sync_to_stream(stream);
                kernels::launch_edge_black_runs_u8(
                    source.ptr<uint8_t>(), channels, height, width, gpu_runs, stream);
            } else {
                const auto source = image.dtype() == DataType::Float32
                                        ? (image.is_contiguous() ? image : image.contiguous())
                                        : image.to(DataType::Float32);
                source.sync_to_stream(stream);
                kernels::launch_edge_black_runs(
                    source.ptr<float>(), channels, height, width, gpu_runs, stream);
            }
        }

    } // namespace

    void CornerWedgesProbe::sync_and_discard() noexcept {
        if (in_flight && done_event != nullptr) {
            static_cast<void>(cudaEventSynchronize(done_event));
        }
        in_flight = false;
        camera_uid = -1;
        height = 0;
        width = 0;
        packed_len = 0;
    }

    void CornerWedgesProbe::release() noexcept {
        if (in_flight && done_event != nullptr) {
            static_cast<void>(cudaEventSynchronize(done_event));
        }
        if ((upload_in_flight || upload_event_recorded) && upload_done_event != nullptr) {
            static_cast<void>(cudaEventSynchronize(upload_done_event));
        }
        in_flight = false;
        upload_in_flight = false;
        upload_event_recorded = false;
        camera_uid = -1;
        height = 0;
        width = 0;
        packed_len = 0;
        packed_gpu = {};
        if (done_event != nullptr) {
            static_cast<void>(cudaEventDestroy(done_event));
            done_event = nullptr;
        }
        if (upload_done_event != nullptr) {
            static_cast<void>(cudaEventDestroy(upload_done_event));
            upload_done_event = nullptr;
        }
        if (pinned_runs != nullptr) {
            static_cast<void>(cudaFreeHost(pinned_runs));
            pinned_runs = nullptr;
        }
        pinned_capacity = 0;
    }

    void launch_corner_wedges_probe_async(
        const Tensor& image,
        const int camera_uid,
        const cudaStream_t probe_stream,
        CornerWedgesProbe& probe) {
        LFS_ASSERT_MSG(image.ndim() == 3 && image.device() == Device::CUDA,
                       "corner wedges need a [channels, height, width] CUDA image");
        if (probe.in_flight) {
            probe.sync_and_discard();
        }
        const int channels = static_cast<int>(image.shape()[0]);
        const int height = static_cast<int>(image.shape()[1]);
        const int width = static_cast<int>(image.shape()[2]);
        const size_t packed_len = static_cast<size_t>(2 * height + 2 * width);
        if (packed_len == 0) {
            return;
        }

        if (probe.done_event == nullptr) {
            LFS_CUDA_CHECK(cudaEventCreateWithFlags(&probe.done_event, cudaEventDisableTiming));
        }
        if (probe.upload_done_event == nullptr) {
            LFS_CUDA_CHECK(cudaEventCreateWithFlags(&probe.upload_done_event, cudaEventDisableTiming));
        }
        if (probe.upload_in_flight) {
            // Order D2H overwrite of pinned_runs after any prior async H2D on upload_stream (GPU-side only).
            // Keep upload_in_flight true until done_event is actually recorded so any error before launch
            // still synchronizes upload_done_event before freeing pinned_runs.
            LFS_CUDA_CHECK(cudaStreamWaitEvent(probe_stream, probe.upload_done_event, 0));
        }
        if (probe.pinned_capacity < packed_len) {
            if (probe.pinned_runs != nullptr) {
                if ((probe.upload_in_flight || probe.upload_event_recorded) && probe.upload_done_event != nullptr) {
                    static_cast<void>(cudaEventSynchronize(probe.upload_done_event));
                    probe.upload_in_flight = false;
                    probe.upload_event_recorded = false;
                }
                static_cast<void>(cudaFreeHost(probe.pinned_runs));
                probe.pinned_runs = nullptr;
                probe.pinned_capacity = 0;
            }
            const size_t alloc_ints = std::max<size_t>(packed_len, size_t{8192});
            void* ptr = nullptr;
            LFS_CUDA_CHECK(cudaHostAlloc(&ptr, alloc_ints * sizeof(int), cudaHostAllocDefault));
            probe.pinned_runs = static_cast<int*>(ptr);
            probe.pinned_capacity = alloc_ints;
        }

        const geosun::splat::core::CUDAStreamGuard guard(probe_stream);
        if (!probe.packed_gpu.is_valid() || probe.packed_gpu.numel() < packed_len ||
            probe.packed_gpu.dtype() != DataType::Int32) {
            probe.packed_gpu = Tensor::empty(
                {std::max<size_t>(packed_len, size_t{8192})}, Device::CUDA, DataType::Int32);
        }
        probe.packed_gpu.set_stream(probe_stream);

        bool launched_on_probe_stream = false;
        try {
            enqueue_edge_black_runs(image, probe.packed_gpu.ptr<int>(), channels, height, width, probe_stream);
            launched_on_probe_stream = true;
            LFS_CUDA_CHECK(cudaMemcpyAsync(
                probe.pinned_runs, probe.packed_gpu.ptr<int>(),
                packed_len * sizeof(int), cudaMemcpyDeviceToHost, probe_stream));
            LFS_CUDA_CHECK(cudaEventRecord(probe.done_event, probe_stream));
        } catch (...) {
            // Drain probe_stream on partial-launch failure so callers can safely release `image`
            // and its DecodedFrameLease without GPU use-after-free.
            if (launched_on_probe_stream) {
                static_cast<void>(cudaStreamSynchronize(probe_stream));
            }
            throw;
        }

        probe.upload_in_flight = false;
        probe.camera_uid = camera_uid;
        probe.height = height;
        probe.width = width;
        probe.packed_len = packed_len;
        probe.in_flight = true;
    }

    std::optional<CornerWedges> finalize_corner_wedges_probe(
        CornerWedgesProbe& probe,
        const int reach,
        const cudaStream_t upload_stream) {
        LFS_ASSERT_MSG(reach >= 0, "corner wedge reach must not be negative");
        if (!probe.in_flight) {
            return std::nullopt;
        }
        LFS_CUDA_CHECK(cudaEventSynchronize(probe.done_event));
        probe.in_flight = false;
        const int height = probe.height;
        const int width = probe.width;
        const size_t packed_len = probe.packed_len;
        probe.camera_uid = -1;

        if (!filter_and_grow_runs_host(probe.pinned_runs, height, width, reach)) {
            return std::nullopt;
        }

        const geosun::splat::core::CUDAStreamGuard guard(upload_stream);
        auto uploaded = Tensor::empty({packed_len}, Device::CUDA, DataType::Int32);
        uploaded.set_stream(upload_stream);
        LFS_CUDA_CHECK(cudaMemcpyAsync(
            uploaded.data_ptr(), probe.pinned_runs,
            packed_len * sizeof(int), cudaMemcpyHostToDevice, upload_stream));
        try {
            LFS_CUDA_CHECK(cudaEventRecord(probe.upload_done_event, upload_stream));
        } catch (...) {
            static_cast<void>(cudaStreamSynchronize(upload_stream));
            throw;
        }
        probe.upload_in_flight = true;
        probe.upload_event_recorded = true;
        return slice_uploaded_wedges(std::move(uploaded), height, width, packed_len);
    }

    std::optional<CornerWedges> find_corner_wedges(const Tensor& image, const int reach) {
        LFS_ASSERT_MSG(image.ndim() == 3 && image.device() == Device::CUDA,
                       "corner wedges need a [channels, height, width] CUDA image");
        LFS_ASSERT_MSG(reach >= 0, "corner wedge reach must not be negative");
        const cudaStream_t stream = geosun::splat::core::getCurrentCUDAStream();
        const int channels = static_cast<int>(image.shape()[0]);
        const int height = static_cast<int>(image.shape()[1]);
        const int width = static_cast<int>(image.shape()[2]);

        // Pack all four edge-run arrays into one contiguous GPU buffer so readback takes a single D2H sync.
        const size_t packed_len = static_cast<size_t>(2 * height + 2 * width);
        auto packed_gpu = Tensor::empty({packed_len}, Device::CUDA, DataType::Int32);
        packed_gpu.set_stream(stream);
        enqueue_edge_black_runs(image, packed_gpu.ptr<int>(), channels, height, width, stream);

        std::vector<int> packed_host = packed_gpu.to_vector_int();
        if (!filter_and_grow_runs_host(packed_host.data(), height, width, reach)) {
            return std::nullopt;
        }

        // Single H2D upload shared across all 4 contiguous run slices.
        auto uploaded = Tensor::from_vector(packed_host, {packed_len});
        return slice_uploaded_wedges(std::move(uploaded), height, width, packed_len);
    }

    Tensor corner_wedge_weight(const CornerWedges& wedges, const int x0, const int y0, const int width,
                               const int height) {
        const cudaStream_t stream = geosun::splat::core::getCurrentCUDAStream();
        for (const auto* runs : {&wedges.left, &wedges.right, &wedges.top, &wedges.bottom})
            runs->sync_to_stream(stream);
        auto weight = Tensor::empty({static_cast<size_t>(height), static_cast<size_t>(width)}, Device::CUDA,
                                    DataType::Float32);
        kernels::launch_corner_wedge_weight(runs_of(wedges), wedges.height, wedges.width, x0, y0, width, height,
                                            weight.ptr<float>(), stream);
        return weight;
    }

} // namespace geosun::splat::training
