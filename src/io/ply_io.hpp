/* Copyright (c) 2026 Geosun. All rights reserved. */
#pragma once

#include "base/result.hpp"
#include "model/gaussian_model.hpp"

#include <cuda_runtime.h>
#include <filesystem>

namespace geosun::splat {

Status write_splat_ply(const std::filesystem::path& path,
                       const GaussianModel& model,
                       bool strip_sb = true,
                       cudaStream_t stream = nullptr);

Status write_splat_ply_with_background(const std::filesystem::path& path,
                                       const GaussianModel& model,
                                       const SkyboxSH& skybox,
                                       float sky_radius = 0.0f,
                                       int num_theta = 32,
                                       int num_phi = 64,
                                       cudaStream_t stream = nullptr);

Status read_splat_ply(const std::filesystem::path& path,
                      GaussianModel& out_model,
                      int num_sb_lobes = 2,
                      cudaStream_t stream = nullptr);

}  // namespace geosun::splat
