/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "corner_wedges.hpp"
#include "core/assert.hpp"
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

    } // namespace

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
        int* const packed_ptr = packed_gpu.ptr<int>();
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

        std::vector<int> packed_host = packed_gpu.to_vector_int();
        int* const left_h = packed_host.data();
        int* const right_h = left_h + height;
        int* const top_h = right_h + height;
        int* const bottom_h = top_h + width;
        keep_corner_spans(left_h, height);
        keep_corner_spans(right_h, height);
        keep_corner_spans(top_h, width);
        keep_corner_spans(bottom_h, width);
        if (!any_run(left_h, height) && !any_run(right_h, height) &&
            !any_run(top_h, width) && !any_run(bottom_h, width)) {
            return std::nullopt;
        }

        const float share = compute_wedge_share_host(left_h, right_h, top_h, bottom_h, height, width);
        if (share < kMinWedgeShare || share > kMaxWedgeShare)
            return std::nullopt;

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

        // Single H2D upload shared across all 4 contiguous run slices.
        auto uploaded = Tensor::from_vector(packed_host, {packed_len});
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
