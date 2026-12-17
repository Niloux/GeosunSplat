/* Copyright (c) 2026 Geosun. All rights reserved. */

#include "base/phase_arena.hpp"
#include "base/cuda_check.hpp"

#include <cuda.h>
#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>

namespace geosun::splat {

namespace {

constexpr size_t align_up(size_t value, size_t align) noexcept {
  return (value + align - 1) & ~(align - 1);
}

constexpr size_t normalize_align(size_t align) noexcept {
  if (align <= 1) return 1;
  size_t p = 1;
  while (p < align) p <<= 1;
  return p;
}

}  // namespace

PhaseArena::PhaseArena(size_t virtual_reserve_bytes, size_t chunk_bytes)
    : virtual_reserve_bytes_(virtual_reserve_bytes),
      chunk_bytes_(std::max(chunk_bytes, size_t{2} << 20)) {}

PhaseArena::~PhaseArena() { release(); }

PhaseArena::PhaseArena(PhaseArena&& other) noexcept
    : virtual_reserve_bytes_(other.virtual_reserve_bytes_),
      chunk_bytes_(other.chunk_bytes_),
      granularity_(other.granularity_),
      device_id_(other.device_id_),
      cu_device_(other.cu_device_),
      initialized_(std::exchange(other.initialized_, false)),
      use_vmm_(std::exchange(other.use_vmm_, false)),
      va_base_(std::exchange(other.va_base_, 0)),
      mapped_bytes_(std::exchange(other.mapped_bytes_, 0)),
      offset_(std::exchange(other.offset_, 0)),
      peak_used_bytes_(std::exchange(other.peak_used_bytes_, 0)),
      vmm_chunks_(std::move(other.vmm_chunks_)),
      fallback_slabs_(std::move(other.fallback_slabs_)),
      fallback_idx_(std::exchange(other.fallback_idx_, 0)),
      pinned_readback_(std::exchange(other.pinned_readback_, nullptr)) {}

PhaseArena& PhaseArena::operator=(PhaseArena&& other) noexcept {
  if (this != &other) {
    release();
    virtual_reserve_bytes_ = other.virtual_reserve_bytes_;
    chunk_bytes_ = other.chunk_bytes_;
    granularity_ = other.granularity_;
    device_id_ = other.device_id_;
    cu_device_ = other.cu_device_;
    initialized_ = std::exchange(other.initialized_, false);
    use_vmm_ = std::exchange(other.use_vmm_, false);
    va_base_ = std::exchange(other.va_base_, 0);
    mapped_bytes_ = std::exchange(other.mapped_bytes_, 0);
    offset_ = std::exchange(other.offset_, 0);
    peak_used_bytes_ = std::exchange(other.peak_used_bytes_, 0);
    vmm_chunks_ = std::move(other.vmm_chunks_);
    fallback_slabs_ = std::move(other.fallback_slabs_);
    fallback_idx_ = std::exchange(other.fallback_idx_, 0);
    pinned_readback_ = std::exchange(other.pinned_readback_, nullptr);
  }
  return *this;
}

void PhaseArena::init_vmm() {
  if (initialized_) return;
  initialized_ = true;
  use_vmm_ = false;

  if (cudaGetDevice(&device_id_) != cudaSuccess) return;
  if (cuInit(0) != CUDA_SUCCESS) return;

  CUdevice cu_dev = 0;
  if (cuDeviceGet(&cu_dev, device_id_) != CUDA_SUCCESS) return;
  cu_device_ = static_cast<int>(cu_dev);

  int vmm_supported = 0;
  if (cuDeviceGetAttribute(
          &vmm_supported, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, cu_dev) !=
          CUDA_SUCCESS ||
      vmm_supported == 0) {
    return;
  }

  CUmemAllocationProp prop{};
  prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
  prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
  prop.location.id = cu_device_;

  size_t gran = 0;
  if (cuMemGetAllocationGranularity(&gran, &prop, CU_MEM_ALLOC_GRANULARITY_MINIMUM) !=
          CUDA_SUCCESS ||
      gran == 0) {
    return;
  }
  granularity_ = gran;
  chunk_bytes_ = align_up(chunk_bytes_, granularity_);
  virtual_reserve_bytes_ = align_up(
      std::max(virtual_reserve_bytes_, chunk_bytes_), granularity_);

  CUdeviceptr ptr = 0;
  if (cuMemAddressReserve(&ptr, virtual_reserve_bytes_, granularity_, 0, 0) != CUDA_SUCCESS) {
    return;
  }
  va_base_ = static_cast<uint64_t>(ptr);
  use_vmm_ = true;
}

void PhaseArena::reset() noexcept {
  offset_ = 0;
  fallback_idx_ = 0;
  for (auto& slab : fallback_slabs_) {
    slab.offset = 0;
  }
}

void PhaseArena::release() noexcept {
  if (va_base_ != 0) {
    if (mapped_bytes_ > 0) {
      cuMemUnmap(static_cast<CUdeviceptr>(va_base_), mapped_bytes_);
    }
    for (const auto& chunk : vmm_chunks_) {
      if (chunk.handle != 0) {
        cuMemRelease(static_cast<CUmemGenericAllocationHandle>(chunk.handle));
      }
    }
    cuMemAddressFree(static_cast<CUdeviceptr>(va_base_), virtual_reserve_bytes_);
    va_base_ = 0;
  }
  vmm_chunks_.clear();
  mapped_bytes_ = 0;
  offset_ = 0;

  for (const auto& slab : fallback_slabs_) {
    if (slab.ptr != nullptr) {
      cudaFree(slab.ptr);
    }
  }
  fallback_slabs_.clear();
  fallback_idx_ = 0;
  if (pinned_readback_ != nullptr) {
    cudaFreeHost(pinned_readback_);
    pinned_readback_ = nullptr;
  }
  initialized_ = false;
  use_vmm_ = false;
}

void PhaseArena::trim_excess(size_t keep_mapped_bytes) noexcept {
  // Never trim while active allocations are in flight (caller must call after reset()).
  if (offset_ > 0 || fallback_used_bytes() > 0) {
    return;
  }
  while (!fallback_slabs_.empty() && mapped_bytes() > keep_mapped_bytes) {
    if (fallback_slabs_.back().ptr != nullptr) {
      cudaFree(fallback_slabs_.back().ptr);
    }
    fallback_slabs_.pop_back();
  }
  fallback_idx_ = 0;

  if (use_vmm_ && va_base_ != 0 && vmm_chunks_.size() > 1) {
    while (vmm_chunks_.size() > 1 && mapped_bytes_ - vmm_chunks_.back().size >= keep_mapped_bytes) {
      const auto chunk = vmm_chunks_.back();
      cuMemUnmap(static_cast<CUdeviceptr>(va_base_ + chunk.offset), chunk.size);
      if (chunk.handle != 0) {
        cuMemRelease(static_cast<CUmemGenericAllocationHandle>(chunk.handle));
      }
      mapped_bytes_ -= chunk.size;
      vmm_chunks_.pop_back();
    }
  }
}

void* PhaseArena::allocate_fallback(size_t bytes, size_t align) {
  for (size_t i = 0; i < fallback_slabs_.size(); ++i) {
    auto& slab = fallback_slabs_[i];
    const uintptr_t base = reinterpret_cast<uintptr_t>(slab.ptr);
    const uintptr_t aligned_addr = align_up(base + slab.offset, align);
    const size_t new_offset = static_cast<size_t>(aligned_addr - base) + bytes;
    if (new_offset <= slab.size) {
      slab.offset = new_offset;
      fallback_idx_ = i;
      peak_used_bytes_ = std::max(peak_used_bytes_, used_bytes());
      return reinterpret_cast<void*>(aligned_addr);
    }
  }

  const size_t slab_size = std::max(chunk_bytes_, bytes + align);
  void* ptr = nullptr;
  if (cudaMalloc(&ptr, slab_size) != cudaSuccess || ptr == nullptr) {
    (void)cudaGetLastError();
    return nullptr;
  }
  const uintptr_t base = reinterpret_cast<uintptr_t>(ptr);
  const uintptr_t aligned_addr = align_up(base, align);
  const size_t used = static_cast<size_t>(aligned_addr - base) + bytes;
  fallback_slabs_.push_back(FallbackSlab{ptr, slab_size, used});
  fallback_idx_ = fallback_slabs_.size() - 1;
  peak_used_bytes_ = std::max(peak_used_bytes_, used_bytes());
  return reinterpret_cast<void*>(aligned_addr);
}

void* PhaseArena::allocate(size_t bytes, size_t align) {
  if (bytes == 0) return nullptr;
  align = normalize_align(align);

  if (!initialized_) {
    init_vmm();
  }

  if (use_vmm_) {
    const size_t aligned_offset = align_up(offset_, align);
    const size_t needed = aligned_offset + bytes;
    if (needed <= virtual_reserve_bytes_) {
      while (needed > mapped_bytes_) {
        size_t step_size = std::min(chunk_bytes_, virtual_reserve_bytes_ - mapped_bytes_);
        step_size = align_up(step_size, granularity_);
        if (mapped_bytes_ + step_size > virtual_reserve_bytes_) {
          step_size = virtual_reserve_bytes_ - mapped_bytes_;
        }
        if (step_size == 0) {
          return allocate_fallback(bytes, align);
        }

        CUmemAllocationProp prop{};
        prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
        prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        prop.location.id = cu_device_;

        CUmemGenericAllocationHandle handle = 0;
        CUresult res = cuMemCreate(&handle, step_size, &prop, 0);
        if (res != CUDA_SUCCESS) {
          return allocate_fallback(bytes, align);
        }

        const CUdeviceptr map_va = static_cast<CUdeviceptr>(va_base_ + mapped_bytes_);
        res = cuMemMap(map_va, step_size, 0, handle, 0);
        if (res != CUDA_SUCCESS) {
          cuMemRelease(handle);
          return allocate_fallback(bytes, align);
        }

        CUmemAccessDesc access{};
        access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
        access.location.id = cu_device_;
        access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
        res = cuMemSetAccess(map_va, step_size, &access, 1);
        if (res != CUDA_SUCCESS) {
          cuMemUnmap(map_va, step_size);
          cuMemRelease(handle);
          return allocate_fallback(bytes, align);
        }

        vmm_chunks_.push_back(VmmChunk{static_cast<uint64_t>(handle), mapped_bytes_, step_size});
        mapped_bytes_ += step_size;
      }

      offset_ = needed;
      peak_used_bytes_ = std::max(peak_used_bytes_, used_bytes());
      return reinterpret_cast<void*>(static_cast<uintptr_t>(va_base_ + aligned_offset));
    }
  }

  return allocate_fallback(bytes, align);
}

size_t PhaseArena::fallback_used_bytes() const noexcept {
  size_t total = 0;
  for (const auto& slab : fallback_slabs_) {
    total += slab.offset;
  }
  return total;
}

size_t PhaseArena::mapped_bytes() const noexcept {
  size_t total = mapped_bytes_;
  for (const auto& slab : fallback_slabs_) {
    total += slab.size;
  }
  return total;
}

void* PhaseArena::scratch_allocate_thunk(void* ctx, size_t bytes, size_t alignment) {
  return static_cast<PhaseArena*>(ctx)->allocate(bytes, alignment);
}

raster::ScratchAllocator PhaseArena::as_scratch_allocator() noexcept {
  if (pinned_readback_ == nullptr) {
    if (cudaMallocHost(reinterpret_cast<void**>(&pinned_readback_), 2 * sizeof(uint32_t)) != cudaSuccess) {
      (void)cudaGetLastError();
      pinned_readback_ = nullptr;
    }
  }
  return raster::ScratchAllocator{this, &PhaseArena::scratch_allocate_thunk, pinned_readback_};
}

}  // namespace geosun::splat
