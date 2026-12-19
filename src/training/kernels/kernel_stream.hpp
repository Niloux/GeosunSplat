/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/tensor/internal/cuda_stream_context.hpp"
#include <cuda_runtime.h>

namespace geosun::splat {

    // Launchers fall back to the thread's current CUDA stream when the caller
    // doesn't pass one, so kernel work follows the training/render stream guard
    // instead of silently landing on the legacy default stream. In namespace geosun::splat
    // so every kernel namespace (geosun::splat::training::*, geosun::splat::filters) finds it
    // unqualified.
    inline cudaStream_t resolve_stream(void* stream) {
        return stream ? static_cast<cudaStream_t>(stream) : geosun::splat::core::getCurrentCUDAStream();
    }

    inline cudaStream_t resolve_stream(cudaStream_t stream) {
        return stream ? stream : geosun::splat::core::getCurrentCUDAStream();
    }

} // namespace geosun::splat
