/* Copyright (c) 2026 Geosun. All rights reserved. */
#pragma once

#include "base/cuda_check.hpp"

#include <cuda_runtime.h>
#include <algorithm>
#include <cstddef>
#include <span>
#include <utility>
#include <vector>

namespace geosun::splat {

template <typename T>
class GpuBuffer {
 public:
  GpuBuffer() = default;
  ~GpuBuffer() { free(); }

  GpuBuffer(const GpuBuffer&) = delete;
  GpuBuffer& operator=(const GpuBuffer&) = delete;

  GpuBuffer(GpuBuffer&& other) noexcept
      : ptr_(std::exchange(other.ptr_, nullptr)),
        size_(std::exchange(other.size_, 0)),
        capacity_(std::exchange(other.capacity_, 0)) {}

  GpuBuffer& operator=(GpuBuffer&& other) noexcept {
    if (this != &other) {
      free();
      ptr_ = std::exchange(other.ptr_, nullptr);
      size_ = std::exchange(other.size_, 0);
      capacity_ = std::exchange(other.capacity_, 0);
    }
    return *this;
  }

  T* data() noexcept { return ptr_; }
  const T* data() const noexcept { return ptr_; }
  size_t size() const noexcept { return size_; }
  size_t capacity() const noexcept { return capacity_; }
  size_t bytes() const noexcept { return size_ * sizeof(T); }
  size_t capacity_bytes() const noexcept { return capacity_ * sizeof(T); }
  bool empty() const noexcept { return size_ == 0; }

  void reserve(size_t cap, cudaStream_t stream = nullptr) {
    if (cap <= capacity_) return;
    T* new_ptr = nullptr;
    GSPLAT_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&new_ptr), cap * sizeof(T)));
    if (ptr_ != nullptr && size_ > 0) {
      GSPLAT_CUDA_CHECK(cudaMemcpyAsync(
          new_ptr, ptr_, size_ * sizeof(T), cudaMemcpyDeviceToDevice, stream));
      GSPLAT_CUDA_CHECK(cudaStreamSynchronize(stream));
    }
    if (ptr_ != nullptr) {
      cudaFree(ptr_);
    }
    ptr_ = new_ptr;
    capacity_ = cap;
  }

  void resize(size_t n, cudaStream_t stream = nullptr) {
    if (n > capacity_) {
      reserve(n, stream);
    }
    size_ = n;
  }

  void resize_discard(size_t n) {
    if (n > capacity_) {
      free();
      T* new_ptr = nullptr;
      GSPLAT_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&new_ptr), n * sizeof(T)));
      ptr_ = new_ptr;
      capacity_ = n;
    }
    size_ = n;
  }

  bool try_reserve_discard(size_t cap) noexcept {
    if (cap <= capacity_) {
      size_ = 0;
      return true;
    }
    free();
    if (cap == 0) {
      return true;
    }
    T* new_ptr = nullptr;
    const cudaError_t err = cudaMalloc(reinterpret_cast<void**>(&new_ptr), cap * sizeof(T));
    if (err != cudaSuccess) {
      (void)cudaGetLastError();
      return false;
    }
    ptr_ = new_ptr;
    capacity_ = cap;
    size_ = 0;
    return true;
  }

  void zero(cudaStream_t stream = nullptr) {
    if (ptr_ != nullptr && size_ > 0) {
      GSPLAT_CUDA_CHECK(cudaMemsetAsync(ptr_, 0, size_ * sizeof(T), stream));
    }
  }

  void upload(std::span<const T> src, cudaStream_t stream = nullptr) {
    if (src.size() > capacity_) {
      free();
      reserve(src.size(), stream);
    }
    size_ = src.size();
    if (size_ > 0) {
      GSPLAT_CUDA_CHECK(cudaMemcpyAsync(
          ptr_, src.data(), size_ * sizeof(T), cudaMemcpyHostToDevice, stream));
    }
  }

  void download(std::vector<T>& dst, cudaStream_t stream = nullptr) const {
    dst.resize(size_);
    if (size_ > 0) {
      GSPLAT_CUDA_CHECK(cudaMemcpyAsync(
          dst.data(), ptr_, size_ * sizeof(T), cudaMemcpyDeviceToHost, stream));
      GSPLAT_CUDA_CHECK(cudaStreamSynchronize(stream));
    }
  }

  void clear() noexcept { size_ = 0; }

  void free() noexcept {
    if (ptr_ != nullptr) {
      cudaFree(ptr_);
      ptr_ = nullptr;
    }
    size_ = 0;
    capacity_ = 0;
  }

 private:
  T* ptr_ = nullptr;
  size_t size_ = 0;
  size_t capacity_ = 0;
};

template <typename T>
class PinnedBuffer {
 public:
  PinnedBuffer() = default;
  ~PinnedBuffer() { free(); }

  PinnedBuffer(const PinnedBuffer&) = delete;
  PinnedBuffer& operator=(const PinnedBuffer&) = delete;

  PinnedBuffer(PinnedBuffer&& other) noexcept
      : ptr_(std::exchange(other.ptr_, nullptr)),
        size_(std::exchange(other.size_, 0)),
        capacity_(std::exchange(other.capacity_, 0)) {}

  PinnedBuffer& operator=(PinnedBuffer&& other) noexcept {
    if (this != &other) {
      free();
      ptr_ = std::exchange(other.ptr_, nullptr);
      size_ = std::exchange(other.size_, 0);
      capacity_ = std::exchange(other.capacity_, 0);
    }
    return *this;
  }

  T* data() noexcept { return ptr_; }
  const T* data() const noexcept { return ptr_; }
  size_t size() const noexcept { return size_; }
  size_t capacity() const noexcept { return capacity_; }
  size_t bytes() const noexcept { return size_ * sizeof(T); }
  size_t capacity_bytes() const noexcept { return capacity_ * sizeof(T); }
  bool empty() const noexcept { return size_ == 0; }

  std::span<T> span() noexcept { return {ptr_, size_}; }
  std::span<const T> span() const noexcept { return {ptr_, size_}; }

  void reserve(size_t cap) {
    if (cap <= capacity_) return;
    T* new_ptr = nullptr;
    GSPLAT_CUDA_CHECK(cudaMallocHost(reinterpret_cast<void**>(&new_ptr), cap * sizeof(T)));
    if (ptr_ != nullptr && size_ > 0) {
      std::copy_n(ptr_, size_, new_ptr);
    }
    if (ptr_ != nullptr) {
      cudaFreeHost(ptr_);
    }
    ptr_ = new_ptr;
    capacity_ = cap;
  }

  void resize(size_t n) {
    if (n > capacity_) {
      reserve(n);
    }
    size_ = n;
  }

  void clear() noexcept { size_ = 0; }

  void free() noexcept {
    if (ptr_ != nullptr) {
      cudaFreeHost(ptr_);
      ptr_ = nullptr;
    }
    size_ = 0;
    capacity_ = 0;
  }

 private:
  T* ptr_ = nullptr;
  size_t size_ = 0;
  size_t capacity_ = 0;
};

}  // namespace geosun::splat
