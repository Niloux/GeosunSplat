/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once

#include "core/tensor.hpp"

#include <cuda_runtime.h>
#include <optional>

namespace geosun::splat::training {

    // The black a lens-corrected or straightened photo development leaves in the image corners and along its
    // borders: the pixels black in every channel (0 in 8 bits) that run in from an edge, per row from the left or the
    // right edge and per column from the top or the bottom edge, kept only in the rows (columns) that reach an image
    // corner through such runs without a break. They show no scene, so neither the training loss nor the evaluation
    // scores them. Black that touches an edge only away from the corners, or no edge, is kept, and so is a photo
    // whose corner black covers under a thousandth of it (a dark corner of the scene) or more than a tenth (a black
    // background or a night sky).
    struct CornerWedges {
        int height = 0;
        int width = 0;
        geosun::splat::core::Tensor left;   // Int32 [height] CUDA, 0 outside the corner spans
        geosun::splat::core::Tensor right;  // Int32 [height] CUDA
        geosun::splat::core::Tensor top;    // Int32 [width] CUDA
        geosun::splat::core::Tensor bottom; // Int32 [width] CUDA
    };

    // Reusable async probe state for finding corner wedges off the main training stream
    // without draining the rasterizer forward pass.
    struct CornerWedgesProbe {
        int camera_uid = -1;
        int height = 0;
        int width = 0;
        size_t packed_len = 0;
        geosun::splat::core::Tensor packed_gpu;
        int* pinned_runs = nullptr;
        size_t pinned_capacity = 0; // ints
        cudaEvent_t done_event = nullptr;
        cudaEvent_t upload_done_event = nullptr;
        bool in_flight = false;
        bool upload_in_flight = false;
        bool upload_event_recorded = false;

        CornerWedgesProbe() = default;
        ~CornerWedgesProbe() { release(); }
        CornerWedgesProbe(const CornerWedgesProbe&) = delete;
        CornerWedgesProbe& operator=(const CornerWedgesProbe&) = delete;

        void sync_and_discard() noexcept;
        void release() noexcept;
    };

    // Training and evaluation read photos resampled to their size by a Lanczos kernel of size 2,
    // so the pixels along a wedge's edge mix its black with the scene. The kernel reaches 2 pixels, but its outer
    // lobe carries little: one pixel of growth takes nearly all of the wedge's black out while masking little scene.
    inline constexpr int kResampledPhotoReach = 1;

    // Enqueues edge-black-run detection and async pinned D2H on `probe_stream` (ordered after
    // `image.stream()`). Call `finalize_corner_wedges_probe` later to consume without draining
    // `training_stream`.
    void launch_corner_wedges_probe_async(
        const geosun::splat::core::Tensor& image,
        int camera_uid,
        cudaStream_t probe_stream,
        CornerWedgesProbe& probe);

    // Synchronizes only `probe.done_event` (on `probe_stream`), filters corner spans on host,
    // and uploads non-empty wedges asynchronously onto `upload_stream`.
    [[nodiscard]] std::optional<CornerWedges> finalize_corner_wedges_probe(
        CornerWedgesProbe& probe,
        int reach,
        cudaStream_t upload_stream);

    // image: [channels, height, width] CUDA, floats in [0, 1] or bytes. Each corner span's runs grow by `reach`
    // pixels once the share is judged. Empty when the photo has too little corner black or too much. Reads back to
    // the host, so callers find the wedges once per photo and keep them.
    [[nodiscard]] std::optional<CornerWedges> find_corner_wedges(const geosun::splat::core::Tensor& image, int reach);

    // Float32 [height, width] CUDA weight of the window at (x0, y0): 0 on the wedges, 1 elsewhere.
    [[nodiscard]] geosun::splat::core::Tensor corner_wedge_weight(const CornerWedges& wedges, int x0, int y0, int width,
                                                        int height);

} // namespace geosun::splat::training
