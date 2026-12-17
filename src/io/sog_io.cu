/* Copyright (c) 2026 Geosun. All rights reserved. */

#include "io/sog_io.hpp"
#include "base/cuda_check.hpp"

#include <cub/cub.cuh>
#include <nlohmann/json.hpp>
#include <webp/decode.h>
#include <webp/encode.h>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <span>
#include <unordered_map>
#include <vector>

namespace geosun::splat {

namespace {

// --- Built-in CRC32 + ZIP STORE writer/reader (zero LibArchive) ---

uint32_t crc32_ieee(const uint8_t* data, size_t len) noexcept {
  uint32_t crc = 0xFFFFFFFFu;
  for (size_t i = 0; i < len; ++i) {
    crc ^= data[i];
    for (int b = 0; b < 8; ++b) {
      crc = (crc & 1u) ? ((crc >> 1) ^ 0xEDB88320u) : (crc >> 1);
    }
  }
  return crc ^ 0xFFFFFFFFu;
}

template <typename T>
void append_le(std::vector<uint8_t>& buf, const T& v) {
  const size_t off = buf.size();
  buf.resize(off + sizeof(T));
  std::memcpy(buf.data() + off, &v, sizeof(T));
}

template <typename T>
T load_le(const uint8_t* p) noexcept {
  T v{};
  std::memcpy(&v, p, sizeof(T));
  return v;
}

struct ZipEntry {
  std::string name;
  std::vector<uint8_t> data;
};

bool write_zip_store(const std::filesystem::path& path,
                     const std::vector<ZipEntry>& entries,
                     std::string& out_error) {
  std::vector<uint8_t> archive;
  size_t est = 256;
  for (const auto& e : entries) est += 128 + e.name.size() * 2 + e.data.size();
  archive.reserve(est);

  struct CdRecord {
    std::string name;
    uint32_t crc = 0;
    uint32_t size = 0;
    uint32_t offset = 0;
  };
  std::vector<CdRecord> cd;
  cd.reserve(entries.size());

  for (const auto& e : entries) {
    if (e.data.size() > std::numeric_limits<uint32_t>::max()) {
      out_error = "SOG entry exceeds 4 GiB ZIP limit";
      return false;
    }
    const uint32_t local_off = static_cast<uint32_t>(archive.size());
    const uint32_t crc = crc32_ieee(e.data.data(), e.data.size());
    const uint32_t sz = static_cast<uint32_t>(e.data.size());
    const uint16_t nlen = static_cast<uint16_t>(e.name.size());

    append_le<uint32_t>(archive, 0x04034B50u);  // Local file header signature
    append_le<uint16_t>(archive, 20u);          // Version needed
    append_le<uint16_t>(archive, 0u);           // Flags
    append_le<uint16_t>(archive, 0u);           // Compression: STORE
    append_le<uint16_t>(archive, 0u);           // Mod time
    append_le<uint16_t>(archive, 0u);           // Mod date
    append_le<uint32_t>(archive, crc);
    append_le<uint32_t>(archive, sz);
    append_le<uint32_t>(archive, sz);
    append_le<uint16_t>(archive, nlen);
    append_le<uint16_t>(archive, 0u);           // Extra length
    archive.insert(archive.end(), e.name.begin(), e.name.end());
    archive.insert(archive.end(), e.data.begin(), e.data.end());

    cd.push_back(CdRecord{e.name, crc, sz, local_off});
  }

  const uint32_t cd_offset = static_cast<uint32_t>(archive.size());
  for (const auto& r : cd) {
    const uint16_t nlen = static_cast<uint16_t>(r.name.size());
    append_le<uint32_t>(archive, 0x02014B50u);  // Central directory signature
    append_le<uint16_t>(archive, 20u);          // Version made by
    append_le<uint16_t>(archive, 20u);          // Version needed
    append_le<uint16_t>(archive, 0u);           // Flags
    append_le<uint16_t>(archive, 0u);           // Compression: STORE
    append_le<uint16_t>(archive, 0u);           // Mod time
    append_le<uint16_t>(archive, 0u);           // Mod date
    append_le<uint32_t>(archive, r.crc);
    append_le<uint32_t>(archive, r.size);
    append_le<uint32_t>(archive, r.size);
    append_le<uint16_t>(archive, nlen);
    append_le<uint16_t>(archive, 0u);           // Extra length
    append_le<uint16_t>(archive, 0u);           // Comment length
    append_le<uint16_t>(archive, 0u);           // Disk start
    append_le<uint16_t>(archive, 0u);           // Internal attrs
    append_le<uint32_t>(archive, 0u);           // External attrs
    append_le<uint32_t>(archive, r.offset);
    archive.insert(archive.end(), r.name.begin(), r.name.end());
  }

  const uint32_t cd_size = static_cast<uint32_t>(archive.size()) - cd_offset;
  const uint16_t count = static_cast<uint16_t>(cd.size());
  append_le<uint32_t>(archive, 0x06054B50u);    // EOCD signature
  append_le<uint16_t>(archive, 0u);
  append_le<uint16_t>(archive, 0u);
  append_le<uint16_t>(archive, count);
  append_le<uint16_t>(archive, count);
  append_le<uint32_t>(archive, cd_size);
  append_le<uint32_t>(archive, cd_offset);
  append_le<uint16_t>(archive, 0u);

  std::error_code ec;
  if (path.has_parent_path()) {
    std::filesystem::create_directories(path.parent_path(), ec);
  }
  std::filesystem::path tmp = path;
  tmp += ".tmp";
  {
    std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
    if (!ofs) {
      const auto u8 = tmp.u8string();
      out_error = "Failed to open temp SOG archive: " +
                  std::string(reinterpret_cast<const char*>(u8.data()), u8.size());
      return false;
    }
    ofs.write(reinterpret_cast<const char*>(archive.data()),
              static_cast<std::streamsize>(archive.size()));
    ofs.flush();
    if (!ofs) {
      out_error = "Failed writing temp SOG archive";
      return false;
    }
  }
#ifdef _WIN32
  if (!MoveFileExW(tmp.c_str(), path.c_str(),
                   MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
    const DWORD err = GetLastError();
    std::filesystem::remove(tmp, ec);
    out_error = "MoveFileExW failed writing SOG (err=" + std::to_string(err) + ")";
    return false;
  }
#else
  std::filesystem::rename(tmp, path, ec);
  if (ec) {
    std::filesystem::remove(tmp, ec);
    out_error = "rename failed writing SOG: " + ec.message();
    return false;
  }
#endif
  return true;
}

bool read_zip_store(const std::filesystem::path& path,
                    std::unordered_map<std::string, std::vector<uint8_t>>& out_files,
                    std::string& out_error) {
  std::ifstream ifs(path, std::ios::binary | std::ios::ate);
  if (!ifs) {
    const auto u8 = path.u8string();
    out_error = "Failed to open SOG file: " +
                std::string(reinterpret_cast<const char*>(u8.data()), u8.size());
    return false;
  }
  const std::streamoff sz = ifs.tellg();
  if (sz < 22) {
    out_error = "SOG ZIP file too small";
    return false;
  }
  ifs.seekg(0, std::ios::beg);
  std::vector<uint8_t> raw(static_cast<size_t>(sz));
  if (!ifs.read(reinterpret_cast<char*>(raw.data()), sz)) {
    out_error = "Failed reading SOG file";
    return false;
  }

  size_t eocd_off = std::string::npos;
  const size_t min_off = raw.size() > 65557 ? raw.size() - 65557 : 0;
  for (size_t i = raw.size() - 22;; --i) {
    if (load_le<uint32_t>(raw.data() + i) == 0x06054B50u) {
      eocd_off = i;
      break;
    }
    if (i == min_off) break;
  }
  if (eocd_off == std::string::npos) {
    out_error = "ZIP EOCD signature not found in SOG";
    return false;
  }

  const uint16_t entry_count = load_le<uint16_t>(raw.data() + eocd_off + 10);
  const uint32_t cd_size = load_le<uint32_t>(raw.data() + eocd_off + 12);
  const uint32_t cd_off = load_le<uint32_t>(raw.data() + eocd_off + 16);
  if (static_cast<size_t>(cd_off) + cd_size > raw.size()) {
    out_error = "Invalid ZIP central directory bounds";
    return false;
  }

  size_t pos = cd_off;
  for (uint16_t i = 0; i < entry_count; ++i) {
    if (pos + 46 > raw.size() || load_le<uint32_t>(raw.data() + pos) != 0x02014B50u) {
      out_error = "Invalid ZIP central directory entry";
      return false;
    }
    const uint16_t method = load_le<uint16_t>(raw.data() + pos + 10);
    const uint32_t crc = load_le<uint32_t>(raw.data() + pos + 16);
    const uint32_t comp_sz = load_le<uint32_t>(raw.data() + pos + 20);
    const uint32_t uncomp_sz = load_le<uint32_t>(raw.data() + pos + 24);
    const uint16_t nlen = load_le<uint16_t>(raw.data() + pos + 28);
    const uint16_t elen = load_le<uint16_t>(raw.data() + pos + 30);
    const uint16_t clen = load_le<uint16_t>(raw.data() + pos + 32);
    const uint32_t local_off = load_le<uint32_t>(raw.data() + pos + 42);
    if (pos + 46 + nlen + elen + clen > raw.size()) {
      out_error = "Truncated ZIP CD entry";
      return false;
    }
    std::string name(reinterpret_cast<const char*>(raw.data() + pos + 46), nlen);
    pos += 46 + nlen + elen + clen;

    if (method != 0) {
      out_error = "Unsupported ZIP compression method in SOG (expected STORE=0): " +
                  std::to_string(method);
      return false;
    }
    if (comp_sz != uncomp_sz || static_cast<size_t>(local_off) + 30 > raw.size() ||
        load_le<uint32_t>(raw.data() + local_off) != 0x04034B50u) {
      out_error = "Invalid ZIP local header for " + name;
      return false;
    }
    const uint16_t l_nlen = load_le<uint16_t>(raw.data() + local_off + 26);
    const uint16_t l_elen = load_le<uint16_t>(raw.data() + local_off + 28);
    const size_t data_off = static_cast<size_t>(local_off) + 30 + l_nlen + l_elen;
    if (data_off + uncomp_sz > raw.size()) {
      out_error = "Truncated ZIP entry payload for " + name;
      return false;
    }
    const uint32_t actual_crc = crc32_ieee(raw.data() + data_off, uncomp_sz);
    if (actual_crc != crc) {
      out_error = "CRC32 mismatch for SOG entry " + name;
      return false;
    }
    out_files.emplace(
        std::move(name),
        std::vector<uint8_t>(raw.data() + data_off, raw.data() + data_off + uncomp_sz));
  }
  return true;
}

// --- Morton Z-order CUDA sorting ---

__device__ inline uint64_t expand_bits_21(uint32_t v) {
  uint64_t x = v & 0x1FFFFFu;
  x = (x | (x << 32)) & 0x001F00000000FFFFULL;
  x = (x | (x << 16)) & 0x001F0000FF0000FFULL;
  x = (x | (x << 8)) & 0x100F00F00F00F00FULL;
  x = (x | (x << 4)) & 0x10C30C30C30C30C3ULL;
  x = (x | (x << 2)) & 0x1249249249249249ULL;
  return x;
}

__global__ void compute_morton_keys_kernel(const float* means,
                                           size_t n,
                                           float min_x,
                                           float min_y,
                                           float min_z,
                                           float inv_span_x,
                                           float inv_span_y,
                                           float inv_span_z,
                                           uint64_t* out_keys,
                                           uint32_t* out_indices) {
  const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  const float x = fminf(1.0f, fmaxf(0.0f, (means[i * 3 + 0] - min_x) * inv_span_x));
  const float y = fminf(1.0f, fmaxf(0.0f, (means[i * 3 + 1] - min_y) * inv_span_y));
  const float z = fminf(1.0f, fmaxf(0.0f, (means[i * 3 + 2] - min_z) * inv_span_z));

  const uint32_t qx = static_cast<uint32_t>(x * 2097151.0f);
  const uint32_t qy = static_cast<uint32_t>(y * 2097151.0f);
  const uint32_t qz = static_cast<uint32_t>(z * 2097151.0f);

  out_keys[i] =
      (expand_bits_21(qx) << 2) | (expand_bits_21(qy) << 1) | expand_bits_21(qz);
  out_indices[i] = static_cast<uint32_t>(i);
}

std::vector<uint32_t> sort_morton_order(const std::vector<float>& means,
                                        cudaStream_t stream) {
  const size_t n = means.size() / 3;
  std::vector<uint32_t> order(n);
  if (n <= 1) {
    if (n == 1) order[0] = 0;
    return order;
  }

  float min_c[3] = {means[0], means[1], means[2]};
  float max_c[3] = {means[0], means[1], means[2]};
  for (size_t i = 1; i < n; ++i) {
    for (int k = 0; k < 3; ++k) {
      min_c[k] = std::min(min_c[k], means[i * 3 + k]);
      max_c[k] = std::max(max_c[k], means[i * 3 + k]);
    }
  }
  const float inv_x = 1.0f / std::max(1e-6f, max_c[0] - min_c[0]);
  const float inv_y = 1.0f / std::max(1e-6f, max_c[1] - min_c[1]);
  const float inv_z = 1.0f / std::max(1e-6f, max_c[2] - min_c[2]);

  GpuBuffer<float> d_means;
  GpuBuffer<uint64_t> d_keys_in, d_keys_out;
  GpuBuffer<uint32_t> d_idx_in, d_idx_out;
  d_means.upload(means, stream);
  d_keys_in.resize(n, stream);
  d_keys_out.resize(n, stream);
  d_idx_in.resize(n, stream);
  d_idx_out.resize(n, stream);

  constexpr int kBlock = 256;
  const int grid = static_cast<int>((n + kBlock - 1) / kBlock);
  compute_morton_keys_kernel<<<grid, kBlock, 0, stream>>>(
      d_means.data(), n, min_c[0], min_c[1], min_c[2], inv_x, inv_y, inv_z,
      d_keys_in.data(), d_idx_in.data());
  GSPLAT_CUDA_CHECK(cudaGetLastError());

  size_t temp_bytes = 0;
  GSPLAT_CUDA_CHECK(cub::DeviceRadixSort::SortPairs(
      nullptr, temp_bytes, d_keys_in.data(), d_keys_out.data(),
      d_idx_in.data(), d_idx_out.data(), static_cast<int>(n), 0, 63, stream));
  GpuBuffer<uint8_t> temp;
  temp.resize(temp_bytes, stream);
  GSPLAT_CUDA_CHECK(cub::DeviceRadixSort::SortPairs(
      temp.data(), temp_bytes, d_keys_in.data(), d_keys_out.data(),
      d_idx_in.data(), d_idx_out.data(), static_cast<int>(n), 0, 63, stream));

  d_idx_out.download(order, stream);
  return order;
}

// --- Quantization & WebP helpers ---

float symlog(float v) noexcept {
  return std::copysign(std::log1p(std::fabs(v)), v);
}

float inv_symlog(float u) noexcept {
  return std::copysign(std::expm1(std::fabs(u)), u);
}

std::array<float, 256> build_quantile_codebook(const std::vector<float>& values) {
  std::array<float, 256> cb{};
  if (values.empty()) return cb;
  const auto [it_min, it_max] = std::minmax_element(values.begin(), values.end());
  const float v_min = *it_min;
  const float v_max = *it_max;
  if (v_max <= v_min) {
    cb.fill(v_min);
    return cb;
  }

  constexpr size_t kMaxSamples = 65536;
  std::vector<float> samples;
  if (values.size() <= kMaxSamples) {
    samples = values;
  } else {
    samples.reserve(kMaxSamples);
    const double step = static_cast<double>(values.size()) / static_cast<double>(kMaxSamples);
    for (size_t i = 0; i < kMaxSamples; ++i) {
      samples.push_back(
          values[std::min(values.size() - 1, static_cast<size_t>(double(i) * step))]);
    }
  }
  std::sort(samples.begin(), samples.end());

  cb[0] = v_min;
  cb[255] = v_max;
  const size_t m = samples.size();
  for (int k = 1; k < 255; ++k) {
    const double q = static_cast<double>(k) / 255.0;
    const size_t idx = std::min(m - 1, static_cast<size_t>(q * static_cast<double>(m - 1)));
    cb[k] = samples[idx];
  }

  // 10 iterations of 1D Lloyd-Max k-means with endpoints pinned to [v_min, v_max].
  double sums[256];
  int counts[256];
  for (int it = 0; it < 10; ++it) {
    std::fill(std::begin(sums), std::end(sums), 0.0);
    std::fill(std::begin(counts), std::end(counts), 0);
    int cur = 0;
    for (const float v : samples) {
      while (cur < 255 && std::fabs(cb[cur + 1] - v) <= std::fabs(v - cb[cur])) {
        ++cur;
      }
      sums[cur] += double(v);
      counts[cur] += 1;
    }
    for (int k = 1; k < 255; ++k) {
      if (counts[k] > 0) {
        cb[k] = static_cast<float>(sums[k] / double(counts[k]));
      } else {
        cb[k] = 0.5f * (cb[k - 1] + cb[k + 1]);
      }
      if (cb[k] < cb[k - 1]) cb[k] = cb[k - 1];
    }
    cb[0] = v_min;
    cb[255] = v_max;
    for (int k = 254; k >= 1; --k) {
      if (cb[k] > cb[k + 1]) cb[k] = cb[k + 1];
    }
  }
  return cb;
}

uint8_t quantize_codebook(float val, const std::array<float, 256>& cb) noexcept {
  auto it = std::lower_bound(cb.begin(), cb.end(), val);
  if (it == cb.begin()) return 0;
  if (it == cb.end()) return 255;
  const size_t hi = static_cast<size_t>(it - cb.begin());
  const size_t lo = hi - 1;
  return (std::fabs(val - cb[lo]) <= std::fabs(cb[hi] - val))
             ? static_cast<uint8_t>(lo)
             : static_cast<uint8_t>(hi);
}

bool encode_lossless_webp(const std::vector<uint8_t>& rgba,
                          int width,
                          int height,
                          std::vector<uint8_t>& out_webp,
                          std::string& out_error) {
  uint8_t* ptr = nullptr;
  const size_t sz = WebPEncodeLosslessRGBA(rgba.data(), width, height, width * 4, &ptr);
  if (sz == 0 || ptr == nullptr) {
    out_error = "WebPEncodeLosslessRGBA failed";
    return false;
  }
  out_webp.assign(ptr, ptr + sz);
  WebPFree(ptr);
  return true;
}

bool decode_webp_rgba(const std::vector<uint8_t>& webp,
                      int& out_w,
                      int& out_h,
                      std::vector<uint8_t>& out_rgba,
                      std::string& out_error) {
  uint8_t* ptr = WebPDecodeRGBA(webp.data(), webp.size(), &out_w, &out_h);
  if (ptr == nullptr || out_w <= 0 || out_h <= 0) {
    out_error = "WebPDecodeRGBA failed";
    if (ptr != nullptr) WebPFree(ptr);
    return false;
  }
  out_rgba.assign(ptr, ptr + static_cast<size_t>(out_w) * out_h * 4);
  WebPFree(ptr);
  return true;
}

bool write_sog_from_arrays(const std::filesystem::path& path,
                           const std::vector<float>& means,
                           const std::vector<float>& quats,
                           const std::vector<float>& log_scales,
                           const std::vector<float>& logit_opacities,
                           const std::vector<float>& sh0,
                           std::string& out_error,
                           cudaStream_t stream) {
  const size_t n = logit_opacities.size();
  if (n == 0) {
    out_error = "Cannot export empty GaussianModel to SOG";
    return false;
  }

  const std::vector<uint32_t> order = sort_morton_order(means, stream);

  std::vector<float> s_means(n * 3), s_quats(n * 4), s_scales(n * 3), s_opac(n), s_sh0(n * 3);
  for (size_t dst = 0; dst < n; ++dst) {
    const size_t src = order[dst];
    for (int k = 0; k < 3; ++k) {
      s_means[dst * 3 + k] = means[src * 3 + k];
      s_scales[dst * 3 + k] = log_scales[src * 3 + k];
      s_sh0[dst * 3 + k] = sh0[src * 3 + k];
    }
    for (int k = 0; k < 4; ++k) {
      s_quats[dst * 4 + k] = quats[src * 4 + k];
    }
    s_opac[dst] = logit_opacities[src];
  }

  int width = static_cast<int>(std::ceil(std::sqrt(static_cast<double>(n))));
  width = ((width + 3) / 4) * 4;
  width = std::max(4, width);
  int height = static_cast<int>((n + width - 1) / width);
  height = std::max(1, height);
  const size_t tex_pixels = static_cast<size_t>(width) * height;

  // Means: symlog + 16-bit split
  std::array<float, 3> mins{std::numeric_limits<float>::infinity(),
                            std::numeric_limits<float>::infinity(),
                            std::numeric_limits<float>::infinity()};
  std::array<float, 3> maxs{-std::numeric_limits<float>::infinity(),
                            -std::numeric_limits<float>::infinity(),
                            -std::numeric_limits<float>::infinity()};
  std::vector<float> sym_means(n * 3);
  for (size_t i = 0; i < n; ++i) {
    for (int k = 0; k < 3; ++k) {
      const float sv = symlog(s_means[i * 3 + k]);
      sym_means[i * 3 + k] = sv;
      mins[k] = std::min(mins[k], sv);
      maxs[k] = std::max(maxs[k], sv);
    }
  }

  std::vector<uint8_t> means_l(tex_pixels * 4, 255);
  std::vector<uint8_t> means_u(tex_pixels * 4, 255);
  for (size_t i = 0; i < n; ++i) {
    for (int k = 0; k < 3; ++k) {
      const float span = std::max(1e-12f, maxs[k] - mins[k]);
      const float u = std::clamp((sym_means[i * 3 + k] - mins[k]) / span, 0.0f, 1.0f);
      const uint16_t q = static_cast<uint16_t>(std::lround(u * 65535.0f));
      means_l[i * 4 + k] = static_cast<uint8_t>(q & 0xFFu);
      means_u[i * 4 + k] = static_cast<uint8_t>((q >> 8) & 0xFFu);
    }
  }

  // Scales: 256-entry quantile codebook
  const auto scales_cb = build_quantile_codebook(s_scales);
  std::vector<uint8_t> scales_rgba(tex_pixels * 4, 255);
  for (size_t i = 0; i < n; ++i) {
    for (int k = 0; k < 3; ++k) {
      scales_rgba[i * 4 + k] = quantize_codebook(s_scales[i * 3 + k], scales_cb);
    }
  }

  // Quats: smallest-three encoding
  constexpr float kSqrt2 = 1.4142135623730950488f;
  std::vector<uint8_t> quats_rgba(tex_pixels * 4, 255);
  for (size_t i = 0; i < n; ++i) {
    float q[4]{s_quats[i * 4 + 0], s_quats[i * 4 + 1], s_quats[i * 4 + 2], s_quats[i * 4 + 3]};
    const float len = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    if (len > 1e-12f) {
      for (float& v : q) v /= len;
    } else {
      q[0] = 1.0f; q[1] = q[2] = q[3] = 0.0f;
    }
    int max_idx = 0;
    for (int k = 1; k < 4; ++k) {
      if (std::fabs(q[k]) > std::fabs(q[max_idx])) max_idx = k;
    }
    if (q[max_idx] < 0.0f) {
      for (float& v : q) v = -v;
    }
    int out_c = 0;
    for (int k = 0; k < 4; ++k) {
      if (k == max_idx) continue;
      const float norm = std::clamp(q[k] * kSqrt2 * 0.5f + 0.5f, 0.0f, 1.0f);
      quats_rgba[i * 4 + out_c] = static_cast<uint8_t>(std::lround(norm * 255.0f));
      ++out_c;
    }
    quats_rgba[i * 4 + 3] = static_cast<uint8_t>(252 + max_idx);
  }

  // SH0 + opacity
  const auto sh0_cb = build_quantile_codebook(s_sh0);
  std::vector<uint8_t> sh0_rgba(tex_pixels * 4, 255);
  for (size_t i = 0; i < n; ++i) {
    for (int k = 0; k < 3; ++k) {
      sh0_rgba[i * 4 + k] = quantize_codebook(s_sh0[i * 3 + k], sh0_cb);
    }
    const float p = 1.0f / (1.0f + std::exp(-std::clamp(s_opac[i], -20.0f, 20.0f)));
    sh0_rgba[i * 4 + 3] = static_cast<uint8_t>(std::lround(std::clamp(p, 0.0f, 1.0f) * 255.0f));
  }

  nlohmann::ordered_json meta;
  meta["version"] = 2;
  meta["count"] = n;
  meta["antialias"] = false;
  meta["means"] = {
      {"mins", {mins[0], mins[1], mins[2]}},
      {"maxs", {maxs[0], maxs[1], maxs[2]}},
      {"files", {"means_l.webp", "means_u.webp"}}};
  meta["scales"] = {
      {"codebook", std::vector<float>(scales_cb.begin(), scales_cb.end())},
      {"files", {"scales.webp"}}};
  meta["quats"] = {{"files", {"quats.webp"}}};
  meta["sh0"] = {
      {"codebook", std::vector<float>(sh0_cb.begin(), sh0_cb.end())},
      {"files", {"sh0.webp"}}};

  const std::string meta_str = meta.dump();
  std::vector<ZipEntry> entries(6);
  entries[0].name = "meta.json";
  entries[0].data.assign(meta_str.begin(), meta_str.end());
  entries[1].name = "means_l.webp";
  entries[2].name = "means_u.webp";
  entries[3].name = "scales.webp";
  entries[4].name = "quats.webp";
  entries[5].name = "sh0.webp";

  if (!encode_lossless_webp(means_l, width, height, entries[1].data, out_error) ||
      !encode_lossless_webp(means_u, width, height, entries[2].data, out_error) ||
      !encode_lossless_webp(scales_rgba, width, height, entries[3].data, out_error) ||
      !encode_lossless_webp(quats_rgba, width, height, entries[4].data, out_error) ||
      !encode_lossless_webp(sh0_rgba, width, height, entries[5].data, out_error)) {
    return false;
  }

  return write_zip_store(path, entries, out_error);
}

void gather_active(const GaussianModel& model,
                   cudaStream_t stream,
                   std::vector<float>& out_means,
                   std::vector<float>& out_quats,
                   std::vector<float>& out_scales,
                   std::vector<float>& out_opac,
                   std::vector<float>& out_sh0) {
  std::vector<float> h_m, h_q, h_s, h_o, h_c;
  std::vector<uint8_t> h_mask;
  model.means.download(h_m, stream);
  model.quats.download(h_q, stream);
  model.log_scales.download(h_s, stream);
  model.logit_opacities.download(h_o, stream);
  model.sh0.download(h_c, stream);
  model.free_mask.download(h_mask, stream);

  const size_t n = h_o.size();
  out_means.reserve(n * 3);
  out_quats.reserve(n * 4);
  out_scales.reserve(n * 3);
  out_opac.reserve(n);
  out_sh0.reserve(n * 3);
  for (size_t i = 0; i < n; ++i) {
    if (i < h_mask.size() && h_mask[i] != 0) continue;
    out_means.insert(out_means.end(), h_m.begin() + i * 3, h_m.begin() + i * 3 + 3);
    out_quats.insert(out_quats.end(), h_q.begin() + i * 4, h_q.begin() + i * 4 + 4);
    out_scales.insert(out_scales.end(), h_s.begin() + i * 3, h_s.begin() + i * 3 + 3);
    out_opac.push_back(h_o[i]);
    out_sh0.insert(out_sh0.end(), h_c.begin() + i * 3, h_c.begin() + i * 3 + 3);
  }
}

}  // namespace

bool write_sog_impl(const std::filesystem::path& path,
                    const GaussianModel& model,
                    std::string& out_error,
                    cudaStream_t stream) {
  std::vector<float> means, quats, scales, opac, sh0;
  gather_active(model, stream, means, quats, scales, opac, sh0);
  return write_sog_from_arrays(path, means, quats, scales, opac, sh0, out_error, stream);
}

bool write_sog_with_background_impl(const std::filesystem::path& path,
                                    const GaussianModel& model,
                                    const SkyboxSH& skybox,
                                    std::string& out_error,
                                    float sky_radius,
                                    int num_theta,
                                    int num_phi,
                                    cudaStream_t stream) {
  std::vector<float> means, quats, scales, opac, sh0;
  gather_active(model, stream, means, quats, scales, opac, sh0);
  if (!skybox.locked_closed_black) {
    float center[3] = {0.0f, 0.0f, 0.0f};
    float auto_radius = 10.0f;
    SkyboxSH::compute_shell_bounds(means, model.scene_scale, center, auto_radius);
    const float r = (sky_radius > 0.0f) ? sky_radius : auto_radius;
    std::vector<float> bg_m, bg_q, bg_s, bg_o, bg_c;
    skybox.build_skybox_shell_splats(r, num_theta, num_phi, bg_m, bg_q, bg_s, bg_o, bg_c, center);
    means.insert(means.end(), bg_m.begin(), bg_m.end());
    quats.insert(quats.end(), bg_q.begin(), bg_q.end());
    scales.insert(scales.end(), bg_s.begin(), bg_s.end());
    opac.insert(opac.end(), bg_o.begin(), bg_o.end());
    sh0.insert(sh0.end(), bg_c.begin(), bg_c.end());
  }
  return write_sog_from_arrays(path, means, quats, scales, opac, sh0, out_error, stream);
}

bool read_sog_impl(const std::filesystem::path& path,
                   GaussianModel& out_model,
                   std::string& out_error,
                   int num_sb_lobes,
                   cudaStream_t stream) {
  std::unordered_map<std::string, std::vector<uint8_t>> files;
  if (!read_zip_store(path, files, out_error)) {
    return false;
  }

  auto it_meta = files.find("meta.json");
  if (it_meta == files.end()) {
    out_error = "SOG missing meta.json";
    return false;
  }
  nlohmann::json meta;
  try {
    meta = nlohmann::json::parse(it_meta->second.begin(), it_meta->second.end());
  } catch (const std::exception& e) {
    out_error = std::string("SOG meta.json parse error: ") + e.what();
    return false;
  }

  const size_t count = meta.value("count", size_t{0});
  if (count == 0) {
    out_model.clear();
    return true;
  }

  const auto& mins_j = meta.at("means").at("mins");
  const auto& maxs_j = meta.at("means").at("maxs");
  const auto& scales_cb_j = meta.at("scales").at("codebook");
  const auto& sh0_cb_j = meta.at("sh0").at("codebook");

  std::array<float, 3> mins{mins_j[0].get<float>(), mins_j[1].get<float>(), mins_j[2].get<float>()};
  std::array<float, 3> maxs{maxs_j[0].get<float>(), maxs_j[1].get<float>(), maxs_j[2].get<float>()};
  std::array<float, 256> scales_cb{}, sh0_cb{};
  for (size_t k = 0; k < 256; ++k) {
    scales_cb[k] = scales_cb_j[k].get<float>();
    sh0_cb[k] = sh0_cb_j[k].get<float>();
  }

  auto need_webp = [&](const std::string& fname, std::vector<uint8_t>& rgba, int& w, int& h) -> bool {
    auto it = files.find(fname);
    if (it == files.end()) {
      out_error = "SOG missing " + fname;
      return false;
    }
    return decode_webp_rgba(it->second, w, h, rgba, out_error);
  };

  int w = 0, h = 0;
  std::vector<uint8_t> ml, mu, sc, qt, sh;
  if (!need_webp("means_l.webp", ml, w, h) ||
      !need_webp("means_u.webp", mu, w, h) ||
      !need_webp("scales.webp", sc, w, h) ||
      !need_webp("quats.webp", qt, w, h) ||
      !need_webp("sh0.webp", sh, w, h)) {
    return false;
  }
  if (static_cast<size_t>(w) * h < count) {
    out_error = "SOG texture dimensions smaller than splat count";
    return false;
  }

  constexpr float kInvSqrt2 = 0.7071067811865475244f;
  std::vector<float> means(count * 3);
  std::vector<float> quats(count * 4);
  std::vector<float> log_scales(count * 3);
  std::vector<float> logit_opacities(count);
  std::vector<float> sh0(count * 3);

  for (size_t i = 0; i < count; ++i) {
    for (int k = 0; k < 3; ++k) {
      const uint16_t q16 = static_cast<uint16_t>(ml[i * 4 + k]) |
                           (static_cast<uint16_t>(mu[i * 4 + k]) << 8);
      const float u = static_cast<float>(q16) / 65535.0f;
      const float sym = mins[k] + u * (maxs[k] - mins[k]);
      means[i * 3 + k] = inv_symlog(sym);
      log_scales[i * 3 + k] = scales_cb[sc[i * 4 + k]];
      sh0[i * 3 + k] = sh0_cb[sh[i * 4 + k]];
    }

    const int max_idx = std::clamp(static_cast<int>(qt[i * 4 + 3]) - 252, 0, 3);
    float q[4]{};
    float sum_sq = 0.0f;
    int in_c = 0;
    for (int k = 0; k < 4; ++k) {
      if (k == max_idx) continue;
      const float v = ((static_cast<float>(qt[i * 4 + in_c]) / 255.0f) - 0.5f) * (2.0f * kInvSqrt2);
      q[k] = v;
      sum_sq += v * v;
      ++in_c;
    }
    q[max_idx] = std::sqrt(std::max(0.0f, 1.0f - sum_sq));
    for (int k = 0; k < 4; ++k) quats[i * 4 + k] = q[k];

    const float alpha = std::clamp(static_cast<float>(sh[i * 4 + 3]) / 255.0f, 1e-4f, 1.0f - 1e-4f);
    logit_opacities[i] = std::log(alpha / (1.0f - alpha));
  }

  out_model.num_sb_lobes = num_sb_lobes;
  out_model.scene_scale = GaussianModel::compute_point_cloud_scale(means);
  out_model.reserve(count, stream);
  out_model.means.upload(means, stream);
  out_model.quats.upload(quats, stream);
  out_model.log_scales.upload(log_scales, stream);
  out_model.logit_opacities.upload(logit_opacities, stream);
  out_model.sh0.upload(sh0, stream);
  out_model.sb_lobes.resize(count * static_cast<size_t>(num_sb_lobes) * 6, stream);
  out_model.sb_lobes.zero(stream);
  out_model.free_mask.resize(count, stream);
  out_model.free_mask.zero(stream);
  GSPLAT_CUDA_CHECK(cudaStreamSynchronize(stream));
  return true;
}

}  // namespace geosun::splat
