/* Copyright (c) 2026 Geosun. All rights reserved. */
#pragma once

#include "base/gpu_buffer.hpp"

#include <cuda_runtime.h>
#include <atomic>
#include <cstdint>
#include <filesystem>
#include <mutex>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#if defined(__has_include)
#if __has_include(<expected>) && \
    ((defined(_MSVC_LANG) && _MSVC_LANG >= 202302L) || __cplusplus >= 202302L)
#include "base/result.hpp"
#define GSPLAT_HAS_EXPECTED_H 1
#endif
#endif

namespace geosun::splat {

struct DecodedImageGpu {
  int src_width = 0;
  int src_height = 0;
  int width = 0;
  int height = 0;
  bool used_nvjpeg = false;
  GpuBuffer<float> rgb_chw;  // [3, height, width] in [0, 1]
};

bool read_file_bytes_utf8(std::string_view utf8_path,
                          std::vector<uint8_t>& out_bytes,
                          std::string& out_error);

bool read_file_bytes_path(const std::filesystem::path& path,
                          std::vector<uint8_t>& out_bytes,
                          std::string& out_error);

class NvJpegDecoder {
 public:
  struct DecodeContext {
    void* nvjpeg_state = nullptr;
    void* tj_handle = nullptr;
    GpuBuffer<uint8_t> scratch_u8;
    PinnedBuffer<uint8_t> host_rgb;

    DecodeContext() = default;
    DecodeContext(const DecodeContext&) = delete;
    DecodeContext& operator=(const DecodeContext&) = delete;
    DecodeContext(DecodeContext&&) noexcept = default;
    DecodeContext& operator=(DecodeContext&&) noexcept = default;
  };

  NvJpegDecoder();
  ~NvJpegDecoder();

  NvJpegDecoder(const NvJpegDecoder&) = delete;
  NvJpegDecoder& operator=(const NvJpegDecoder&) = delete;

  bool init_context(DecodeContext& ctx);
  void destroy_context(DecodeContext& ctx) noexcept;

  // Enqueues decode + GPU downscale onto `stream` without host synchronization.
  // Caller must ensure `ctx` and `out` remain untouched until `stream` completes.
  bool decode_memory_async(std::span<const uint8_t> jpeg_bytes,
                           int resize_factor,
                           int max_width,
                           DecodeContext& ctx,
                           DecodedImageGpu& out,
                           std::string& out_error,
                           cudaStream_t stream = nullptr);

  bool decode_memory(std::span<const uint8_t> jpeg_bytes,
                     int resize_factor,
                     int max_width,
                     DecodedImageGpu& out,
                     std::string& out_error,
                     cudaStream_t stream = nullptr);

  bool decode_file_utf8(std::string_view utf8_path,
                        int resize_factor,
                        int max_width,
                        DecodedImageGpu& out,
                        std::string& out_error,
                        cudaStream_t stream = nullptr);

  bool decode_file(const std::filesystem::path& path,
                   int resize_factor,
                   int max_width,
                   DecodedImageGpu& out,
                   std::string& out_error,
                   cudaStream_t stream = nullptr);

#ifdef GSPLAT_HAS_EXPECTED_H
  Result<DecodedImageGpu> decode_memory(std::span<const uint8_t> jpeg_bytes,
                                        int resize_factor = 2,
                                        int max_width = 3840,
                                        cudaStream_t stream = nullptr) {
    DecodedImageGpu out;
    std::string err;
    if (!decode_memory(jpeg_bytes, resize_factor, max_width, out, err, stream)) {
      return make_error(std::move(err));
    }
    return out;
  }

  Result<DecodedImageGpu> decode_file(const std::filesystem::path& path,
                                      int resize_factor = 2,
                                      int max_width = 3840,
                                      cudaStream_t stream = nullptr) {
    DecodedImageGpu out;
    std::string err;
    if (!decode_file(path, resize_factor, max_width, out, err, stream)) {
      return make_error(std::move(err));
    }
    return out;
  }
#endif

  uint64_t nvjpeg_decode_count() const noexcept { return nvjpeg_count_.load(std::memory_order_relaxed); }
  uint64_t fallback_decode_count() const noexcept { return fallback_count_.load(std::memory_order_relaxed); }

 private:
  struct Impl;
  Impl* impl_ = nullptr;
  std::mutex mutex_;
  std::mutex default_ctx_mutex_;
  DecodeContext default_ctx_;
  std::atomic<uint64_t> nvjpeg_count_{0};
  std::atomic<uint64_t> fallback_count_{0};
};

}  // namespace geosun::splat
