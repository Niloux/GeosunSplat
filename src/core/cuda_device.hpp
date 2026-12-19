/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/export.hpp"

#include <cuda_runtime.h>

#if !defined(__CUDACC__)
#include "core/error.hpp"
#include <cstddef>
#include <optional>
#include <string>
#endif

namespace geosun::splat::core {

    [[nodiscard]] LFS_CORE_API int active_cuda_device() noexcept;
    LFS_CORE_API cudaError_t bind_active_cuda_device() noexcept;

#if !defined(__CUDACC__)
    struct CudaDeviceSelection {
        int device_id = 0;
        std::string device_name;
        std::size_t total_mem_bytes = 0;
        int sm_major = 0;
        int sm_minor = 0;
        int device_count = 0;
    };

    // Selects explicit requested_device, else GEOSUN_GPU_DEVICE / GSPLAT_GPU_DEVICE,
    // else the highest-VRAM device meeting min_sm (tie-breaking on higher SM, lower index).
    [[nodiscard]] LFS_CORE_API geosun::splat::Result<CudaDeviceSelection>
    select_cuda_device(std::optional<int> requested_device, int min_sm);
#endif

} // namespace geosun::splat::core
