/* Copyright (c) 2026 Geosun. All rights reserved. */
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace geosun::splat {

struct OptimizerStateSnapshot {
  int32_t num_sb_lobes = 0;
  std::vector<uint32_t> splat_steps;
  std::vector<float> m_means, v_means;
  std::vector<float> m_quats, v_quats;
  std::vector<float> m_scales, v_scales;
  std::vector<float> m_opac, v_opac;
  std::vector<float> m_sh0, v_sh0;
  std::vector<float> m_sb, v_sb;
};

struct AppearanceStateSnapshot {
  static constexpr size_t kLightGridSize = 16u * 16u * 8u;
  static constexpr size_t kBilatGridSliceSize = 3u * 16u * 16u * 8u;
  static constexpr size_t kGlareGridSize = 3u * 32u * 32u;

  int32_t num_frames = 0;
  int32_t num_lenses = 0;
  int32_t adam_step = 0;
  int32_t bilat_global_step = 0;
  int32_t glare_global_step = 0;
  std::vector<int32_t> frame_steps;
  std::vector<int32_t> bilat_steps;
  std::vector<int32_t> lens_steps;
  std::vector<int32_t> glare_steps;
  std::vector<float> light_grids, m_light, v_light;
  std::vector<float> bilateral_grids, m_bilat, v_bilat;
  std::vector<float> glare_grids, m_glare, v_glare;
  std::vector<float> exposure_ev, m_exp, v_exp;
  std::vector<float> color_offset, m_col, v_col;
};

}  // namespace geosun::splat
