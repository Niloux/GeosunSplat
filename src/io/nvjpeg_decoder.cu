/* Copyright (c) 2026 Geosun. All rights reserved. */

#include "io/nvjpeg_decoder.hpp"
#include "base/cuda_check.hpp"

#include <nvjpeg.h>
#include <turbojpeg.h>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <fstream>
#endif

#include <algorithm>
#include <cmath>
#include <utility>

namespace geosun::splat {

namespace {

std::pair<int, int> compute_target_dims(int src_w, int src_h, int resize_factor, int max_width) {
  const int rf = std::max(1, resize_factor);
  int w = std::max(1, src_w / rf);
  int h = std::max(1, src_h / rf);
  if (max_width > 0 && w > max_width) {
    h = std::max(1, static_cast<int>(std::llround(
                         static_cast<double>(h) * static_cast<double>(max_width) /
                         static_cast<double>(w))));
    w = max_width;
  }
  return {w, h};
}

__global__ void downscale_planar_u8_to_chw_f32_kernel(const uint8_t* src_planar,
                                                      int src_w,
                                                      int src_h,
                                                      int src_pitch,
                                                      float* dst_chw,
                                                      int dst_w,
                                                      int dst_h) {
  const int ox = blockIdx.x * blockDim.x + threadIdx.x;
  const int oy = blockIdx.y * blockDim.y + threadIdx.y;
  if (ox >= dst_w || oy >= dst_h) return;

  const float sx = static_cast<float>(src_w) / static_cast<float>(dst_w);
  const float sy = static_cast<float>(src_h) / static_cast<float>(dst_h);

  const float fx0 = static_cast<float>(ox) * sx;
  const float fy0 = static_cast<float>(oy) * sy;
  const float fx1 = static_cast<float>(ox + 1) * sx;
  const float fy1 = static_cast<float>(oy + 1) * sy;

  const int ix0 = max(0, static_cast<int>(floorf(fx0)));
  const int iy0 = max(0, static_cast<int>(floorf(fy0)));
  const int ix1 = min(src_w - 1, static_cast<int>(ceilf(fx1)) - 1);
  const int iy1 = min(src_h - 1, static_cast<int>(ceilf(fy1)) - 1);

  const size_t dst_plane = static_cast<size_t>(dst_w) * dst_h;
  const size_t dst_idx = static_cast<size_t>(oy) * dst_w + ox;
  const size_t src_plane = static_cast<size_t>(src_pitch) * src_h;

  for (int c = 0; c < 3; ++c) {
    const uint8_t* plane = src_planar + static_cast<size_t>(c) * src_plane;
    float sum = 0.0f;
    float wsum = 0.0f;
    for (int iy = iy0; iy <= iy1; ++iy) {
      const float wy = fminf(fy1, static_cast<float>(iy + 1)) - fmaxf(fy0, static_cast<float>(iy));
      if (wy <= 0.0f) continue;
      const uint8_t* row = plane + static_cast<size_t>(iy) * src_pitch;
      for (int ix = ix0; ix <= ix1; ++ix) {
        const float wx = fminf(fx1, static_cast<float>(ix + 1)) - fmaxf(fx0, static_cast<float>(ix));
        if (wx <= 0.0f) continue;
        const float w = wx * wy;
        sum += w * static_cast<float>(row[ix]);
        wsum += w;
      }
    }
    const float val = (wsum > 0.0f) ? (sum / (255.0f * wsum)) : 0.0f;
    dst_chw[static_cast<size_t>(c) * dst_plane + dst_idx] = val;
  }
}

__global__ void downscale_interleaved_u8_to_chw_f32_kernel(const uint8_t* src_rgb,
                                                           int src_w,
                                                           int src_h,
                                                           float* dst_chw,
                                                           int dst_w,
                                                           int dst_h) {
  const int ox = blockIdx.x * blockDim.x + threadIdx.x;
  const int oy = blockIdx.y * blockDim.y + threadIdx.y;
  if (ox >= dst_w || oy >= dst_h) return;

  const float sx = static_cast<float>(src_w) / static_cast<float>(dst_w);
  const float sy = static_cast<float>(src_h) / static_cast<float>(dst_h);

  const float fx0 = static_cast<float>(ox) * sx;
  const float fy0 = static_cast<float>(oy) * sy;
  const float fx1 = static_cast<float>(ox + 1) * sx;
  const float fy1 = static_cast<float>(oy + 1) * sy;

  const int ix0 = max(0, static_cast<int>(floorf(fx0)));
  const int iy0 = max(0, static_cast<int>(floorf(fy0)));
  const int ix1 = min(src_w - 1, static_cast<int>(ceilf(fx1)) - 1);
  const int iy1 = min(src_h - 1, static_cast<int>(ceilf(fy1)) - 1);

  float acc[3]{0.0f, 0.0f, 0.0f};
  float wsum = 0.0f;
  for (int iy = iy0; iy <= iy1; ++iy) {
    const float wy = fminf(fy1, static_cast<float>(iy + 1)) - fmaxf(fy0, static_cast<float>(iy));
    if (wy <= 0.0f) continue;
    for (int ix = ix0; ix <= ix1; ++ix) {
      const float wx = fminf(fx1, static_cast<float>(ix + 1)) - fmaxf(fx0, static_cast<float>(ix));
      if (wx <= 0.0f) continue;
      const float w = wx * wy;
      const size_t sidx = (static_cast<size_t>(iy) * src_w + ix) * 3;
      acc[0] += w * static_cast<float>(src_rgb[sidx + 0]);
      acc[1] += w * static_cast<float>(src_rgb[sidx + 1]);
      acc[2] += w * static_cast<float>(src_rgb[sidx + 2]);
      wsum += w;
    }
  }

  const size_t dst_plane = static_cast<size_t>(dst_w) * dst_h;
  const size_t dst_idx = static_cast<size_t>(oy) * dst_w + ox;
  const float inv = (wsum > 0.0f) ? (1.0f / (255.0f * wsum)) : 0.0f;
  dst_chw[0 * dst_plane + dst_idx] = acc[0] * inv;
  dst_chw[1 * dst_plane + dst_idx] = acc[1] * inv;
  dst_chw[2 * dst_plane + dst_idx] = acc[2] * inv;
}

#ifdef _WIN32
bool read_wide_file(const std::wstring& wpath,
                    std::vector<uint8_t>& out_bytes,
                    std::string& out_error) {
  HANDLE h = CreateFileW(wpath.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                         OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN,
                         nullptr);
  if (h == INVALID_HANDLE_VALUE) {
    out_error = "CreateFileW failed with GetLastError=" + std::to_string(GetLastError());
    return false;
  }

  LARGE_INTEGER fsize{};
  if (!GetFileSizeEx(h, &fsize) || fsize.QuadPart < 0) {
    const DWORD err = GetLastError();
    CloseHandle(h);
    out_error = "GetFileSizeEx failed with GetLastError=" + std::to_string(err);
    return false;
  }

  const size_t total = static_cast<size_t>(fsize.QuadPart);
  out_bytes.resize(total);
  size_t offset = 0;
  while (offset < total) {
    const DWORD chunk = static_cast<DWORD>(
        std::min<size_t>(total - offset, size_t{64} << 20));
    DWORD read_now = 0;
    if (!ReadFile(h, out_bytes.data() + offset, chunk, &read_now, nullptr)) {
      const DWORD err = GetLastError();
      CloseHandle(h);
      out_error = "ReadFile failed with GetLastError=" + std::to_string(err);
      return false;
    }
    if (read_now == 0) break;
    offset += read_now;
  }
  CloseHandle(h);
  if (offset != total) {
    out_error = "Short read while loading JPEG file";
    return false;
  }
  return true;
}
#endif

}  // namespace

bool read_file_bytes_utf8(std::string_view utf8_path,
                          std::vector<uint8_t>& out_bytes,
                          std::string& out_error) {
  if (utf8_path.empty()) {
    out_error = "Empty file path";
    return false;
  }
#ifdef _WIN32
  const int wlen = MultiByteToWideChar(
      CP_UTF8, MB_ERR_INVALID_CHARS, utf8_path.data(), static_cast<int>(utf8_path.size()),
      nullptr, 0);
  if (wlen <= 0) {
    out_error = "Invalid UTF-8 path (MultiByteToWideChar failed)";
    return false;
  }
  std::wstring wpath(static_cast<size_t>(wlen), L'\0');
  MultiByteToWideChar(
      CP_UTF8, MB_ERR_INVALID_CHARS, utf8_path.data(), static_cast<int>(utf8_path.size()),
      wpath.data(), wlen);
  return read_wide_file(wpath, out_bytes, out_error);
#else
  std::ifstream ifs(std::string(utf8_path), std::ios::binary | std::ios::ate);
  if (!ifs) {
    out_error = "Failed to open file: " + std::string(utf8_path);
    return false;
  }
  const auto sz = ifs.tellg();
  ifs.seekg(0, std::ios::beg);
  out_bytes.resize(static_cast<size_t>(sz));
  if (!ifs.read(reinterpret_cast<char*>(out_bytes.data()), sz)) {
    out_error = "Failed reading file";
    return false;
  }
  return true;
#endif
}

bool read_file_bytes_path(const std::filesystem::path& path,
                          std::vector<uint8_t>& out_bytes,
                          std::string& out_error) {
#ifdef _WIN32
  return read_wide_file(path.wstring(), out_bytes, out_error);
#else
  return read_file_bytes_utf8(path.string(), out_bytes, out_error);
#endif
}

struct NvJpegDecoder::Impl {
  nvjpegHandle_t handle = nullptr;
  bool nvjpeg_ready = false;

  Impl() {
    if (nvjpegCreateSimple(&handle) == NVJPEG_STATUS_SUCCESS) {
      nvjpeg_ready = true;
    }
  }

  ~Impl() {
    if (handle != nullptr) {
      nvjpegDestroy(handle);
      handle = nullptr;
    }
  }
};

NvJpegDecoder::NvJpegDecoder() : impl_(new Impl()) {
  init_context(default_ctx_);
}

NvJpegDecoder::~NvJpegDecoder() {
  destroy_context(default_ctx_);
  delete impl_;
  impl_ = nullptr;
}

bool NvJpegDecoder::init_context(DecodeContext& ctx) {
  if (ctx.nvjpeg_state != nullptr) return true;
  if (impl_ == nullptr || !impl_->nvjpeg_ready) return false;
  nvjpegJpegState_t st = nullptr;
  if (nvjpegJpegStateCreate(impl_->handle, &st) == NVJPEG_STATUS_SUCCESS) {
    ctx.nvjpeg_state = static_cast<void*>(st);
    return true;
  }
  return false;
}

void NvJpegDecoder::destroy_context(DecodeContext& ctx) noexcept {
  if (ctx.nvjpeg_state != nullptr) {
    nvjpegJpegStateDestroy(static_cast<nvjpegJpegState_t>(ctx.nvjpeg_state));
    ctx.nvjpeg_state = nullptr;
  }
  if (ctx.tj_handle != nullptr) {
    tjDestroy(static_cast<tjhandle>(ctx.tj_handle));
    ctx.tj_handle = nullptr;
  }
  ctx.scratch_u8.free();
  ctx.host_rgb.free();
}

bool NvJpegDecoder::decode_memory_async(std::span<const uint8_t> jpeg_bytes,
                                        int resize_factor,
                                        int max_width,
                                        DecodeContext& ctx,
                                        DecodedImageGpu& out,
                                        std::string& out_error,
                                        cudaStream_t stream) {
  if (jpeg_bytes.empty()) {
    out_error = "Empty JPEG buffer";
    return false;
  }

  if (impl_ != nullptr && impl_->nvjpeg_ready) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (ctx.nvjpeg_state == nullptr) {
      init_context(ctx);
    }
    if (ctx.nvjpeg_state != nullptr) {
      int n_components = 0;
      nvjpegChromaSubsampling_t subsampling = NVJPEG_CSS_UNKNOWN;
      int widths[NVJPEG_MAX_COMPONENT]{};
      int heights[NVJPEG_MAX_COMPONENT]{};
      const nvjpegStatus_t info_st = nvjpegGetImageInfo(
          impl_->handle, jpeg_bytes.data(), jpeg_bytes.size(),
          &n_components, &subsampling, widths, heights);

      if (info_st == NVJPEG_STATUS_SUCCESS && widths[0] > 0 && heights[0] > 0 &&
          (n_components == 1 || n_components == 3)) {
        const int src_w = widths[0];
        const int src_h = heights[0];
        const size_t plane_bytes = static_cast<size_t>(src_w) * src_h;
        ctx.scratch_u8.resize(plane_bytes * 3, stream);

        nvjpegImage_t nv_img{};
        for (int c = 0; c < 3; ++c) {
          nv_img.channel[c] = ctx.scratch_u8.data() + static_cast<size_t>(c) * plane_bytes;
          nv_img.pitch[c] = static_cast<size_t>(src_w);
        }

        const nvjpegStatus_t dec_st = nvjpegDecode(
            impl_->handle, static_cast<nvjpegJpegState_t>(ctx.nvjpeg_state),
            jpeg_bytes.data(), jpeg_bytes.size(),
            NVJPEG_OUTPUT_RGB, &nv_img, stream);

        if (dec_st == NVJPEG_STATUS_SUCCESS) {
          const auto [dst_w, dst_h] = compute_target_dims(src_w, src_h, resize_factor, max_width);
          out.src_width = src_w;
          out.src_height = src_h;
          out.width = dst_w;
          out.height = dst_h;
          out.used_nvjpeg = true;
          out.rgb_chw.resize(size_t{3} * dst_w * dst_h, stream);

          const dim3 block(16, 16);
          const dim3 grid((dst_w + 15) / 16, (dst_h + 15) / 16);
          downscale_planar_u8_to_chw_f32_kernel<<<grid, block, 0, stream>>>(
              ctx.scratch_u8.data(), src_w, src_h, src_w,
              out.rgb_chw.data(), dst_w, dst_h);
          GSPLAT_CUDA_CHECK(cudaGetLastError());
          nvjpeg_count_.fetch_add(1, std::memory_order_relaxed);
          return true;
        }
      }
    }
  }

  // Fallback to libjpeg-turbo CPU decode + pinned H2D + GPU anti-aliased downscale.
  if (ctx.tj_handle == nullptr) {
    ctx.tj_handle = tjInitDecompress();
    if (ctx.tj_handle == nullptr) {
      out_error = "tjInitDecompress failed";
      return false;
    }
  }
  tjhandle tj = static_cast<tjhandle>(ctx.tj_handle);

  int src_w = 0, src_h = 0, subsamp = 0, colorspace = 0;
  if (tjDecompressHeader3(tj, jpeg_bytes.data(), static_cast<unsigned long>(jpeg_bytes.size()),
                          &src_w, &src_h, &subsamp, &colorspace) != 0 ||
      src_w <= 0 || src_h <= 0) {
    out_error = std::string("libjpeg-turbo header error: ") + tjGetErrorStr2(tj);
    return false;
  }

  const size_t rgb_bytes = static_cast<size_t>(src_w) * src_h * 3;
  ctx.host_rgb.resize(rgb_bytes);
  if (tjDecompress2(tj, jpeg_bytes.data(), static_cast<unsigned long>(jpeg_bytes.size()),
                    ctx.host_rgb.data(), src_w, src_w * 3, src_h, TJPF_RGB, 0) != 0) {
    out_error = std::string("libjpeg-turbo decode error: ") + tjGetErrorStr2(tj);
    return false;
  }

  const auto [dst_w, dst_h] = compute_target_dims(src_w, src_h, resize_factor, max_width);
  ctx.scratch_u8.resize(rgb_bytes, stream);
  GSPLAT_CUDA_CHECK(cudaMemcpyAsync(
      ctx.scratch_u8.data(), ctx.host_rgb.data(), rgb_bytes, cudaMemcpyHostToDevice, stream));
  out.src_width = src_w;
  out.src_height = src_h;
  out.width = dst_w;
  out.height = dst_h;
  out.used_nvjpeg = false;
  out.rgb_chw.resize(size_t{3} * dst_w * dst_h, stream);

  const dim3 block(16, 16);
  const dim3 grid((dst_w + 15) / 16, (dst_h + 15) / 16);
  downscale_interleaved_u8_to_chw_f32_kernel<<<grid, block, 0, stream>>>(
      ctx.scratch_u8.data(), src_w, src_h, out.rgb_chw.data(), dst_w, dst_h);
  GSPLAT_CUDA_CHECK(cudaGetLastError());
  fallback_count_.fetch_add(1, std::memory_order_relaxed);
  return true;
}

bool NvJpegDecoder::decode_memory(std::span<const uint8_t> jpeg_bytes,
                                  int resize_factor,
                                  int max_width,
                                  DecodedImageGpu& out,
                                  std::string& out_error,
                                  cudaStream_t stream) {
  std::lock_guard<std::mutex> lock(default_ctx_mutex_);
  if (!decode_memory_async(jpeg_bytes, resize_factor, max_width, default_ctx_, out, out_error, stream)) {
    return false;
  }
  GSPLAT_CUDA_CHECK(cudaStreamSynchronize(stream));
  return true;
}

bool NvJpegDecoder::decode_file_utf8(std::string_view utf8_path,
                                     int resize_factor,
                                     int max_width,
                                     DecodedImageGpu& out,
                                     std::string& out_error,
                                     cudaStream_t stream) {
  std::vector<uint8_t> bytes;
  if (!read_file_bytes_utf8(utf8_path, bytes, out_error)) {
    return false;
  }
  return decode_memory(bytes, resize_factor, max_width, out, out_error, stream);
}

bool NvJpegDecoder::decode_file(const std::filesystem::path& path,
                                int resize_factor,
                                int max_width,
                                DecodedImageGpu& out,
                                std::string& out_error,
                                cudaStream_t stream) {
  std::vector<uint8_t> bytes;
  if (!read_file_bytes_path(path, bytes, out_error)) {
    return false;
  }
  return decode_memory(bytes, resize_factor, max_width, out, out_error, stream);
}

}  // namespace geosun::splat
