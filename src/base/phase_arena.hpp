/* Copyright (c) 2026 Geosun. All rights reserved. */
#pragma once

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <vector>

#if __has_include("engine/raster/raster_api.hpp")
#include "engine/raster/raster_api.hpp"
#else
namespace geosun::splat::raster {
struct ScratchAllocator {
  void* ctx;
  void* (*allocate)(void* ctx, size_t bytes, size_t alignment);
  uint32_t* pinned_u32 = nullptr;
};
}  // namespace geosun::splat::raster
#endif

namespace geosun::splat {

class PhaseArena {
 public:
  explicit PhaseArena(size_t virtual_reserve_bytes = size_t{4} << 30,
                      size_t chunk_bytes = size_t{32} << 20);
  ~PhaseArena();

  PhaseArena(const PhaseArena&) = delete;
  PhaseArena& operator=(const PhaseArena&) = delete;
  PhaseArena(PhaseArena&& other) noexcept;
  PhaseArena& operator=(PhaseArena&& other) noexcept;

  void reset() noexcept;
  void* allocate(size_t bytes, size_t align = 256);
  void release() noexcept;
  void trim_excess(size_t keep_mapped_bytes) noexcept;

  raster::ScratchAllocator as_scratch_allocator() noexcept;

  size_t used_bytes() const noexcept { return offset_ + fallback_used_bytes(); }
  size_t mapped_bytes() const noexcept;
  size_t peak_used_bytes() const noexcept { return peak_used_bytes_; }
  bool using_vmm() const noexcept { return use_vmm_; }

 private:
  struct VmmChunk {
    uint64_t handle = 0;  // CUmemGenericAllocationHandle
    size_t offset = 0;
    size_t size = 0;
  };

  struct FallbackSlab {
    void* ptr = nullptr;
    size_t size = 0;
    size_t offset = 0;
  };

  static void* scratch_allocate_thunk(void* ctx, size_t bytes, size_t alignment);
  void init_vmm();
  void* allocate_fallback(size_t bytes, size_t align);
  size_t fallback_used_bytes() const noexcept;

  size_t virtual_reserve_bytes_ = 0;
  size_t chunk_bytes_ = 0;
  size_t granularity_ = 0;
  int device_id_ = 0;
  int cu_device_ = 0;
  bool initialized_ = false;
  bool use_vmm_ = false;
  uint64_t va_base_ = 0;  // CUdeviceptr
  size_t mapped_bytes_ = 0;
  size_t offset_ = 0;
  size_t peak_used_bytes_ = 0;
  std::vector<VmmChunk> vmm_chunks_;
  std::vector<FallbackSlab> fallback_slabs_;
  size_t fallback_idx_ = 0;
  uint32_t* pinned_readback_ = nullptr;
};

}  // namespace geosun::splat
