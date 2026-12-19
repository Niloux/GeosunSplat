/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/tensor.hpp"

#include <cuda_runtime.h>

namespace geosun::splat::training {

    [[nodiscard]] geosun::splat::core::Tensor erode_metrics_mask(
        const geosun::splat::core::Tensor& mask, int radius, cudaStream_t stream);

} // namespace geosun::splat::training
