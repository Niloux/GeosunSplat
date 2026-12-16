/* Copyright (c) 2026 Geosun. All rights reserved. */
#pragma once

#include "model/gaussian_model.hpp"

#include <cuda_runtime.h>
#include <filesystem>
#include <string>

#if defined(__has_include)
#if __has_include(<expected>) && \
    ((defined(_MSVC_LANG) && _MSVC_LANG >= 202302L) || __cplusplus >= 202302L)
#include "base/result.hpp"
#define GSPLAT_SOG_HAS_EXPECTED 1
#endif
#endif

namespace geosun::splat {

bool write_sog_impl(const std::filesystem::path& path,
                    const GaussianModel& model,
                    std::string& out_error,
                    cudaStream_t stream = nullptr);

bool write_sog_with_background_impl(const std::filesystem::path& path,
                                    const GaussianModel& model,
                                    const SkyboxSH& skybox,
                                    std::string& out_error,
                                    float sky_radius = 0.0f,
                                    int num_theta = 32,
                                    int num_phi = 64,
                                    cudaStream_t stream = nullptr);

bool read_sog_impl(const std::filesystem::path& path,
                   GaussianModel& out_model,
                   std::string& out_error,
                   int num_sb_lobes = 2,
                   cudaStream_t stream = nullptr);

#ifdef GSPLAT_SOG_HAS_EXPECTED
inline Status write_sog(const std::filesystem::path& path,
                        const GaussianModel& model,
                        cudaStream_t stream = nullptr) {
  std::string err;
  if (!write_sog_impl(path, model, err, stream)) return make_error(std::move(err));
  return {};
}

inline Status write_sog_with_background(const std::filesystem::path& path,
                                        const GaussianModel& model,
                                        const SkyboxSH& skybox,
                                        float sky_radius = 0.0f,
                                        int num_theta = 32,
                                        int num_phi = 64,
                                        cudaStream_t stream = nullptr) {
  std::string err;
  if (!write_sog_with_background_impl(path, model, skybox, err, sky_radius,
                                      num_theta, num_phi, stream)) {
    return make_error(std::move(err));
  }
  return {};
}

inline Status read_sog(const std::filesystem::path& path,
                       GaussianModel& out_model,
                       int num_sb_lobes = 2,
                       cudaStream_t stream = nullptr) {
  std::string err;
  if (!read_sog_impl(path, out_model, err, num_sb_lobes, stream)) {
    return make_error(std::move(err));
  }
  return {};
}
#endif

}  // namespace geosun::splat
