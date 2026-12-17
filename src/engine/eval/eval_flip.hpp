/* Copyright (c) 2026 Geosun. All rights reserved. */
#pragma once

#include "base/phase_arena.hpp"

#include <cuda_runtime.h>
#include <cstdint>

namespace geosun::splat {

constexpr float kDefaultFlipPpd = 67.0179f;

struct FlipMetrics {
  float flip_mean = 0.0f;
  float flip_p95 = 0.0f;
  uint64_t valid_pixels = 0;
  bool has_flip = false;
};

// Computes NVIDIA LDR-FLIP (Andersson et al., HPG 2020) on two [3, H, W] sRGB [0, 1] GPU buffers.
// Transient scratch buffers are allocated from `arena` (which is reset before use).
// If `out_magma_rgba8` is non-null, writes a [H, W] Magma heatmap respecting `mask_show_mode`
// (0 = Dim excluded, 1 = Unmarked, 2 = Hide excluded).
FlipMetrics compute_ldr_flip(
    int width,
    int height,
    const float* pred_rgb_chw,
    const float* gt_rgb_chw,
    const uint8_t* mask_band,
    bool use_mask,
    float ppd,
    PhaseArena& arena,
    cudaStream_t stream = nullptr,
    uchar4* out_magma_rgba8 = nullptr,
    int mask_show_mode = 1);

}  // namespace geosun::splat
