/* Copyright (c) 2026 Geosun. All rights reserved. */
#pragma once

#include <cuda_runtime.h>
#include <stdexcept>
#include <string>

namespace geosun::splat {

inline void throw_on_cuda_error(cudaError_t err, const char* expr, const char* file, int line) {
  if (err != cudaSuccess) {
    const char* name = cudaGetErrorName(err);
    const char* desc = cudaGetErrorString(err);
    throw std::runtime_error(
        std::string("CUDA error (") + (name ? name : "unknown") + "): " +
        (desc ? desc : "") + " at " + file + ":" + std::to_string(line) + " [" + expr + "]");
  }
}

}  // namespace geosun::splat

#define GSPLAT_CUDA_CHECK(expr) \
  ::geosun::splat::throw_on_cuda_error((expr), #expr, __FILE__, __LINE__)
