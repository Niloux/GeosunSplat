/* Copyright (c) 2026 Geosun. All rights reserved. */
#pragma once

#include "base/gpu_buffer.hpp"
#include "io/nvjpeg_decoder.hpp"
#include "model/types.hpp"

#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <vector>

#if defined(__has_include)
#if __has_include(<expected>) && \
    ((defined(_MSVC_LANG) && _MSVC_LANG >= 202302L) || __cplusplus >= 202302L)
#include "base/result.hpp"
#define GSPLAT_PREFETCH_HAS_EXPECTED 1
#endif
#endif

namespace geosun::splat {

struct FrameBatchGpu {
  uint32_t uid = 0;
  int32_t camera_id = 0;
  int width = 0;
  int height = 0;
  float* rgb_chw = nullptr;
  const uint8_t* mask_band = nullptr;
  int sup_w = 0;
  int sup_h = 0;
  const uint16_t* depth_u16 = nullptr;
  const uint16_t* normal_oct16 = nullptr;
  float depth_min_m = 0.0f;
  float depth_max_m = 0.0f;
  float blur_weight = 1.0f;
};

struct PrefetcherOptions {
  int resize_factor = 2;
  int max_width = 3840;
  size_t ram_cache_bytes = size_t{4} << 30;
  int num_workers = 4;
  int ring_slots = 4;
  bool verify_pack_checksum = false;
};

class MappedFile {
 public:
  MappedFile() = default;
  ~MappedFile() { close(); }

  MappedFile(const MappedFile&) = delete;
  MappedFile& operator=(const MappedFile&) = delete;
  MappedFile(MappedFile&& other) noexcept;
  MappedFile& operator=(MappedFile&& other) noexcept;

  bool open(const std::filesystem::path& path, std::string& out_error);
  void close() noexcept;

  const uint8_t* data() const noexcept { return data_; }
  size_t size() const noexcept { return size_; }
  bool is_open() const noexcept { return data_ != nullptr; }

 private:
  const uint8_t* data_ = nullptr;
  size_t size_ = 0;
  void* file_handle_ = nullptr;
  void* map_handle_ = nullptr;
};

void launch_downsample_mask_2bit_priority(const uint8_t* d_packed_2bit,
                                         int src_w,
                                         int src_h,
                                         uint8_t* d_out_mask_band,
                                         int dst_w,
                                         int dst_h,
                                         cudaStream_t stream = nullptr);

class FramePrefetcher {
 public:
  FramePrefetcher();
  ~FramePrefetcher();

  FramePrefetcher(const FramePrefetcher&) = delete;
  FramePrefetcher& operator=(const FramePrefetcher&) = delete;

  bool init(std::vector<CameraFrameMeta> frames,
            const std::filesystem::path& supervision_pack_path,
            const PrefetcherOptions& options,
            std::string& out_error);

  void close();

  void enqueue_schedule(std::span<const uint32_t> frame_indices);
  bool next_frame(FrameBatchGpu& out_batch,
                  std::string& out_error,
                  cudaStream_t consumer_stream = nullptr);
  bool fetch_frame(uint32_t frame_index,
                   FrameBatchGpu& out_batch,
                   std::string& out_error,
                   cudaStream_t consumer_stream = nullptr);

#ifdef GSPLAT_PREFETCH_HAS_EXPECTED
  Status open(std::vector<CameraFrameMeta> frames,
              const std::filesystem::path& supervision_pack_path,
              const PrefetcherOptions& options = PrefetcherOptions{}) {
    std::string err;
    if (!init(std::move(frames), supervision_pack_path, options, err)) {
      return make_error(std::move(err));
    }
    return {};
  }

  Result<FrameBatchGpu> next_frame_result(cudaStream_t consumer_stream = nullptr) {
    FrameBatchGpu batch;
    std::string err;
    if (!next_frame(batch, err, consumer_stream)) {
      return make_error(std::move(err));
    }
    return batch;
  }

  Result<FrameBatchGpu> fetch_frame_result(uint32_t frame_index,
                                           cudaStream_t consumer_stream = nullptr) {
    FrameBatchGpu batch;
    std::string err;
    if (!fetch_frame(frame_index, batch, err, consumer_stream)) {
      return make_error(std::move(err));
    }
    return batch;
  }
#endif

  size_t frame_count() const noexcept;
  size_t cached_jpeg_bytes() const noexcept;
  size_t gpu_memory_bytes() const noexcept;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace geosun::splat
