/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#pragma once
#include "core/image_sharpen.hpp"
#include "core/tensor.hpp"

namespace geosun::splat::io {
    // Sharpens the luma of a contiguous [3,H,W] UInt8 or Float32 CUDA image and adds the same change to R, G and B.
    // Runs on `stream` without a host sync. Float32 results are put on the 16-bit grid when quantize_u16 is set.
    [[nodiscard]] geosun::splat::core::Tensor sharpen_image(const geosun::splat::core::Tensor& image, const geosun::splat::core::SharpenParams& params,
                                                  bool quantize_u16, cudaStream_t stream);
} // namespace geosun::splat::io
