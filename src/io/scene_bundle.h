/* Copyright (c) 2026 Geosun. All rights reserved. */
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
#include <zlib.h>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

namespace geosun {

struct SceneBundle {
  static constexpr uint32_t kMagic = 0x31425347u;  // "GSB1"
  static constexpr uint32_t kVersion = 4u;
  static constexpr uint8_t kModelPinhole = 1u;
  static constexpr uint8_t kModelOpenCvFisheye = 5u;

  enum Flags : uint32_t {
    kFlagHasCropbox = 1u << 0,
    kFlagHasCropboxRotation = 1u << 1,
    kFlagHasSsiDepth = 1u << 2,
    kFlagHasRayDistance = 1u << 3,
    kFlagHasNormalsCameraOpenCV = 1u << 4,
    kFlagHasMetricDepthRanges = 1u << 5,
    kFlagHasRollingShutter = 1u << 6,
    kFlagRsReadoutRows = 1u << 7,
    kFlagHasBlurWeights = 1u << 8,
    kFlagHasMasks = 1u << 9,
    kFlagHasDepths = 1u << 10,
    kFlagHasNormals = 1u << 11,
    kFlagHasSupervision = 1u << 12,
    kFlagHasSolidMaskBand = 1u << 13,
    kFlagHasSupervisionPack = 1u << 14,
    kFlagNormalsOct16 = 1u << 15,
    kFlagMasksBand2Bit = 1u << 16,
    kFlagSparseObservedDepth = 1u << 17,
  };

  struct CameraRecord {
    int32_t camera_id = 0;
    uint8_t model_id = kModelOpenCvFisheye;
    uint32_t image_width = 0;
    uint32_t image_height = 0;
    uint32_t sup_width = 0;
    uint32_t sup_height = 0;
    double readout_s = 0.0;
    std::array<double, 8> params{};
  };

  struct ImageRecord {
    std::string name;
    int32_t camera_id = 0;
    uint32_t image_id = 0;
    float blur_weight = 1.0f;
    float depth_min_m = 0.0f;
    float depth_max_m = 0.0f;
    std::array<double, 3> rs_rotation{};
    std::array<double, 3> rs_velocity{};
    std::array<double, 3> rs_translation{};
    uint64_t pack_offset = 0;
    uint32_t pack_bytes = 0;
  };

  uint32_t flags = 0;
  uint32_t registered_images = 0;
  uint32_t selected_images = 0;
  uint64_t init_point_count = 0;
  uint64_t geom_point_count = 0;
  std::array<double, 6> cropbox{};
  std::array<double, 3> cropbox_rotation{};
  std::vector<CameraRecord> cameras;
  std::vector<ImageRecord> images;
};

inline constexpr uint32_t kPackMagic = 0x4B505347u;         // "GSPK"
inline constexpr uint32_t kPackChunkMagic = 0x4B435347u;    // "GSCK"
inline constexpr uint32_t kPackTrailerMagic = 0x45505347u;  // "GSPE"
inline constexpr uint32_t kPackVersion = 1u;
inline constexpr uint16_t kMinValidSsiDepth = 1311u;

enum MaskBand : uint8_t {
  kMaskIgnore = 0u,
  kMaskSky = 1u,
  kMaskTransition = 2u,
  kMaskSolid = 3u,
};

enum PackChannel : uint8_t {
  kPackChannelMask = 1u << 0,
  kPackChannelDepth = 1u << 1,
  kPackChannelNormal = 1u << 2,
};

enum PackCodec : uint8_t {
  kPackCodecRaw = 0u,
  kPackCodecByteShuffleZlib1 = 1u,
};

struct SupervisionPackHeader {
  uint32_t magic = kPackMagic;
  uint32_t version = kPackVersion;
  uint32_t image_count = 0;
  uint32_t reserved = 0;
};

struct SupervisionPackChunkHeader {
  uint32_t chunk_magic = kPackChunkMagic;
  uint32_t image_id = 0;
  uint16_t mask_w = 0;
  uint16_t mask_h = 0;
  uint16_t sup_w = 0;
  uint16_t sup_h = 0;
  uint8_t channels = 0;
  uint8_t codec = kPackCodecByteShuffleZlib1;
  uint16_t reserved = 0;
  uint32_t uncompressed_bytes = 0;
  uint32_t compressed_bytes = 0;
};

struct SupervisionPackTrailer {
  uint32_t image_count = 0;
  uint32_t trailer_magic = kPackTrailerMagic;
  uint64_t fnv1a64 = 0;
};

struct SupervisionChunkData {
  uint32_t image_id = 0;
  uint16_t mask_w = 0;
  uint16_t mask_h = 0;
  uint16_t sup_w = 0;
  uint16_t sup_h = 0;
  uint8_t channels = 0;
  std::vector<uint8_t> mask_packed;
  std::vector<uint16_t> depth_u16;
  std::vector<uint16_t> normal_oct16;
};

struct SupervisionPackStats {
  uint64_t total_depth_pixels = 0;
  uint64_t total_normal_pixels = 0;
  std::vector<uint64_t> image_depth_pixels;
  std::vector<uint64_t> image_normal_pixels;
};

namespace detail {

inline constexpr uint64_t kFnv1a64OffsetBasis = 14695981039346656037ULL;
inline constexpr uint64_t kFnv1a64Prime = 1099511628211ULL;
inline constexpr size_t kSceneBundleHeaderBytes = 116u;
inline constexpr size_t kCameraRecordBytes = 93u;
inline constexpr size_t kImageRecordMinBytes = 107u;
inline constexpr size_t kPackFileHeaderBytes = 16u;
inline constexpr size_t kPackChunkHeaderBytes = 28u;
inline constexpr size_t kPackFileTrailerBytes = 16u;

inline uint64_t SceneBundleFnv1a64Step(uint64_t h, const uint8_t* data, size_t size) noexcept {
  for (size_t i = 0; i < size; ++i) {
    h ^= static_cast<uint64_t>(data[i]);
    h *= kFnv1a64Prime;
  }
  return h;
}

inline uint64_t SceneBundleFnv1a64(const uint8_t* data, size_t size) noexcept {
  return SceneBundleFnv1a64Step(kFnv1a64OffsetBasis, data, size);
}

template <class T>
inline void AppendPodLe(std::vector<uint8_t>& buf, const T& value) {
  const size_t offset = buf.size();
  buf.resize(offset + sizeof(T));
  std::memcpy(buf.data() + offset, &value, sizeof(T));
}

template <class T>
inline bool ReadPodLe(const uint8_t* data, size_t& offset, size_t limit, T& out) noexcept {
  if (offset > limit || sizeof(T) > limit - offset)
    return false;
  std::memcpy(&out, data + offset, sizeof(T));
  offset += sizeof(T);
  return true;
}

template <class T>
inline bool ReadPodLe(const std::vector<uint8_t>& buf, size_t& offset, size_t limit,
                      T& out) noexcept {
  return ReadPodLe(buf.data(), offset, limit, out);
}

inline std::string NormalizeBundleName(std::string s) {
  std::replace(s.begin(), s.end(), '\\', '/');
  return s;
}

inline void AtomicReplaceFile(const std::filesystem::path& tmp, const std::filesystem::path& path,
                              const char* err_msg) {
#ifdef _WIN32
  bool moved = false;
  for (int attempt = 0; attempt < 50; ++attempt) {
    if (MoveFileExW(tmp.c_str(), path.c_str(), MOVEFILE_REPLACE_EXISTING)) {
      moved = true;
      break;
    }
    const DWORD err = GetLastError();
    if (err != ERROR_ACCESS_DENIED && err != ERROR_SHARING_VIOLATION &&
        err != ERROR_LOCK_VIOLATION) {
      break;
    }
    Sleep(100);
  }
  if (!moved)
    throw std::runtime_error(err_msg);
#else
  std::error_code ec;
  std::filesystem::rename(tmp, path, ec);
  if (ec) {
    std::filesystem::remove(path, ec);
    std::filesystem::rename(tmp, path, ec);
    if (ec)
      throw std::runtime_error(err_msg);
  }
#endif
}

inline bool ExpectedPackUncompressedBytes(uint16_t mask_w, uint16_t mask_h, uint16_t sup_w,
                                          uint16_t sup_h, uint8_t channels,
                                          uint32_t& out_bytes) noexcept {
  if (channels == 0u || (channels & ~0x7u) != 0u)
    return false;
  uint64_t total = 0;
  if (channels & kPackChannelMask) {
    if (mask_w == 0u || mask_h == 0u)
      return false;
    const uint64_t mask_pixels = static_cast<uint64_t>(mask_w) * static_cast<uint64_t>(mask_h);
    total += (mask_pixels + 3ULL) / 4ULL;
  }
  if (channels & (kPackChannelDepth | kPackChannelNormal)) {
    if (sup_w == 0u || sup_h == 0u)
      return false;
    const uint64_t sup_pixels = static_cast<uint64_t>(sup_w) * static_cast<uint64_t>(sup_h);
    if (channels & kPackChannelDepth)
      total += sup_pixels * 2ULL;
    if (channels & kPackChannelNormal)
      total += sup_pixels * 2ULL;
  }
  if (total == 0ULL || total > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()))
    return false;
  out_bytes = static_cast<uint32_t>(total);
  return true;
}

inline bool ParsePackChunkHeader(const uint8_t* raw28, SupervisionPackChunkHeader& hdr) noexcept {
  size_t off = 0;
  return ReadPodLe(raw28, off, kPackChunkHeaderBytes, hdr.chunk_magic) &&
         ReadPodLe(raw28, off, kPackChunkHeaderBytes, hdr.image_id) &&
         ReadPodLe(raw28, off, kPackChunkHeaderBytes, hdr.mask_w) &&
         ReadPodLe(raw28, off, kPackChunkHeaderBytes, hdr.mask_h) &&
         ReadPodLe(raw28, off, kPackChunkHeaderBytes, hdr.sup_w) &&
         ReadPodLe(raw28, off, kPackChunkHeaderBytes, hdr.sup_h) &&
         ReadPodLe(raw28, off, kPackChunkHeaderBytes, hdr.channels) &&
         ReadPodLe(raw28, off, kPackChunkHeaderBytes, hdr.codec) &&
         ReadPodLe(raw28, off, kPackChunkHeaderBytes, hdr.reserved) &&
         ReadPodLe(raw28, off, kPackChunkHeaderBytes, hdr.uncompressed_bytes) &&
         ReadPodLe(raw28, off, kPackChunkHeaderBytes, hdr.compressed_bytes);
}

inline void SerializePackChunkHeader(const SupervisionPackChunkHeader& hdr,
                                     std::vector<uint8_t>& out) {
  AppendPodLe(out, hdr.chunk_magic);
  AppendPodLe(out, hdr.image_id);
  AppendPodLe(out, hdr.mask_w);
  AppendPodLe(out, hdr.mask_h);
  AppendPodLe(out, hdr.sup_w);
  AppendPodLe(out, hdr.sup_h);
  AppendPodLe(out, hdr.channels);
  AppendPodLe(out, hdr.codec);
  AppendPodLe(out, hdr.reserved);
  AppendPodLe(out, hdr.uncompressed_bytes);
  AppendPodLe(out, hdr.compressed_bytes);
}

inline void WriteU16ArrayLe(uint8_t* dst, const uint16_t* src, size_t count) noexcept {
  for (size_t i = 0; i < count; ++i) {
    const uint16_t v = src[i];
    dst[2 * i] = static_cast<uint8_t>(v & 0xffu);
    dst[2 * i + 1] = static_cast<uint8_t>((v >> 8) & 0xffu);
  }
}

inline void WriteU16ArrayShuffled(uint8_t* dst, const uint16_t* src, size_t count) noexcept {
  uint8_t* hi = dst + count;
  for (size_t i = 0; i < count; ++i) {
    const uint16_t v = src[i];
    dst[i] = static_cast<uint8_t>(v & 0xffu);
    hi[i] = static_cast<uint8_t>((v >> 8) & 0xffu);
  }
}

inline void ReadU16ArrayLe(const uint8_t* src, size_t count, uint16_t* dst) noexcept {
  for (size_t i = 0; i < count; ++i) {
    dst[i] = static_cast<uint16_t>(src[2 * i]) |
             (static_cast<uint16_t>(src[2 * i + 1]) << 8);
  }
}

inline void ReadU16ArrayShuffled(const uint8_t* src, size_t count, uint16_t* dst) noexcept {
  const uint8_t* hi = src + count;
  for (size_t i = 0; i < count; ++i) {
    dst[i] = static_cast<uint16_t>(src[i]) | (static_cast<uint16_t>(hi[i]) << 8);
  }
}

}  // namespace detail

inline MaskBand MaskByteToBand(uint8_t v, bool has_solid_mask_band) noexcept {
  if (!has_solid_mask_band)
    return v >= 128u ? kMaskSolid : kMaskIgnore;
  if (v < 128u)
    return kMaskIgnore;
  if (v <= 160u)
    return kMaskSky;
  if (v <= 224u)
    return kMaskTransition;
  return kMaskSolid;
}

inline uint8_t BandToMaskByte(MaskBand band) noexcept {
  switch (band) {
    case kMaskIgnore:
      return 0u;
    case kMaskSky:
      return 128u;
    case kMaskTransition:
      return 192u;
    case kMaskSolid:
      return 255u;
  }
  return 0u;
}

inline uint8_t UnpackMaskBand2Bit(const uint8_t* packed, size_t idx) noexcept {
  return static_cast<uint8_t>((packed[idx >> 2] >> ((idx & 3u) * 2u)) & 0x3u);
}

inline std::vector<uint8_t> PackMaskBands2Bit(const uint8_t* mask_u8, size_t pixel_count,
                                              bool has_solid_mask_band) {
  std::vector<uint8_t> packed((pixel_count + 3u) / 4u, 0u);
  for (size_t i = 0; i < pixel_count; ++i) {
    const uint8_t band = static_cast<uint8_t>(MaskByteToBand(mask_u8[i], has_solid_mask_band));
    packed[i >> 2] |= static_cast<uint8_t>((band & 0x3u) << ((i & 3u) * 2u));
  }
  return packed;
}

inline void UnpackMaskBands2Bit(const uint8_t* packed, size_t pixel_count, uint8_t* out_bands) {
  for (size_t i = 0; i < pixel_count; ++i)
    out_bands[i] = UnpackMaskBand2Bit(packed, i);
}

inline uint16_t EncodeOct16Normal(float nx, float ny, float nz) noexcept {
  if (!std::isfinite(nx) || !std::isfinite(ny) || !std::isfinite(nz))
    return 0u;
  const float l1 = std::abs(nx) + std::abs(ny) + std::abs(nz);
  if (!(l1 > 1e-12f))
    return 0u;
  const float inv_l1 = 1.0f / l1;
  float px = nx * inv_l1;
  float py = ny * inv_l1;
  if (nz < 0.0f) {
    const float ox = (1.0f - std::abs(py)) * (px >= 0.0f ? 1.0f : -1.0f);
    const float oy = (1.0f - std::abs(px)) * (py >= 0.0f ? 1.0f : -1.0f);
    px = ox;
    py = oy;
  }
  const int qx =
      std::clamp(static_cast<int>(std::lround((px * 0.5f + 0.5f) * 254.0f)) + 1, 1, 255);
  const int qy =
      std::clamp(static_cast<int>(std::lround((py * 0.5f + 0.5f) * 254.0f)) + 1, 1, 255);
  return static_cast<uint16_t>(qx | (qy << 8));
}

inline bool DecodeOct16Normal(uint16_t code, float& nx, float& ny, float& nz) noexcept {
  if (code == 0u) {
    nx = ny = nz = 0.0f;
    return false;
  }
  const uint32_t qx = static_cast<uint32_t>(code & 0xffu);
  const uint32_t qy = static_cast<uint32_t>((code >> 8) & 0xffu);
  if (qx == 0u || qy == 0u) {
    nx = ny = nz = 0.0f;
    return false;
  }
  float px = (static_cast<float>(qx - 1u) / 254.0f) * 2.0f - 1.0f;
  float py = (static_cast<float>(qy - 1u) / 254.0f) * 2.0f - 1.0f;
  const float pz = 1.0f - std::abs(px) - std::abs(py);
  if (pz < 0.0f) {
    const float ox = (1.0f - std::abs(py)) * (px >= 0.0f ? 1.0f : -1.0f);
    const float oy = (1.0f - std::abs(px)) * (py >= 0.0f ? 1.0f : -1.0f);
    px = ox;
    py = oy;
  }
  const float len = std::sqrt(px * px + py * py + pz * pz);
  if (!(len > 1e-6f) || !std::isfinite(len)) {
    nx = ny = nz = 0.0f;
    return false;
  }
  const float inv = 1.0f / len;
  nx = px * inv;
  ny = py * inv;
  nz = pz * inv;
  return true;
}

inline bool TryReadSceneBundle(const std::filesystem::path& path, SceneBundle& out,
                                 std::string& out_error) {
  out = SceneBundle{};
  std::error_code ec;
  if (!std::filesystem::is_regular_file(path, ec)) {
    out_error = "Missing dataset metadata";
    return false;
  }
  const uint64_t file_bytes = std::filesystem::file_size(path, ec);
  if (ec || file_bytes < detail::kSceneBundleHeaderBytes + sizeof(uint64_t) ||
      file_bytes > (256ULL << 20)) {
    out_error = "Invalid dataset metadata size";
    return false;
  }
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    out_error = "Cannot open dataset metadata";
    return false;
  }
  std::vector<uint8_t> buf(static_cast<size_t>(file_bytes));
  if (!in.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(buf.size()))) {
    out_error = "Truncated dataset metadata";
    return false;
  }

  const size_t payload_size = buf.size() - sizeof(uint64_t);
  uint64_t stored_hash = 0;
  std::memcpy(&stored_hash, buf.data() + payload_size, sizeof(uint64_t));
  if (detail::SceneBundleFnv1a64(buf.data(), payload_size) != stored_hash) {
    out_error = "Dataset metadata checksum mismatch";
    return false;
  }

  size_t off = 0;
  uint32_t magic = 0;
  uint32_t version = 0;
  uint32_t camera_count = 0;
  uint32_t image_count = 0;
  if (!detail::ReadPodLe(buf, off, payload_size, magic) || magic != SceneBundle::kMagic ||
      !detail::ReadPodLe(buf, off, payload_size, version) || version != SceneBundle::kVersion ||
      !detail::ReadPodLe(buf, off, payload_size, out.flags) ||
      !detail::ReadPodLe(buf, off, payload_size, out.registered_images) ||
      !detail::ReadPodLe(buf, off, payload_size, out.selected_images) ||
      !detail::ReadPodLe(buf, off, payload_size, out.init_point_count) ||
      !detail::ReadPodLe(buf, off, payload_size, out.geom_point_count)) {
    out_error = "Corrupt dataset metadata header";
    return false;
  }
  for (double& v : out.cropbox) {
    if (!detail::ReadPodLe(buf, off, payload_size, v) || !std::isfinite(v)) {
      out_error = "Invalid dataset metadata bounds";
      return false;
    }
  }
  for (double& v : out.cropbox_rotation) {
    if (!detail::ReadPodLe(buf, off, payload_size, v) || !std::isfinite(v)) {
      out_error = "Invalid dataset metadata rotation";
      return false;
    }
  }
  if (!detail::ReadPodLe(buf, off, payload_size, camera_count) ||
      !detail::ReadPodLe(buf, off, payload_size, image_count) ||
      camera_count > 1024u || image_count > 1000000u) {
    out_error = "Invalid dataset metadata counts";
    return false;
  }
  if (static_cast<uint64_t>(camera_count) * detail::kCameraRecordBytes >
      static_cast<uint64_t>(payload_size - off)) {
    out_error = "Invalid dataset metadata camera table size";
    return false;
  }

  out.cameras.resize(camera_count);
  for (uint32_t i = 0; i < camera_count; ++i) {
    auto& cam = out.cameras[i];
    if (!detail::ReadPodLe(buf, off, payload_size, cam.camera_id) ||
        !detail::ReadPodLe(buf, off, payload_size, cam.model_id) ||
        (cam.model_id != SceneBundle::kModelPinhole &&
         cam.model_id != SceneBundle::kModelOpenCvFisheye) ||
        !detail::ReadPodLe(buf, off, payload_size, cam.image_width) ||
        !detail::ReadPodLe(buf, off, payload_size, cam.image_height) ||
        !detail::ReadPodLe(buf, off, payload_size, cam.sup_width) ||
        !detail::ReadPodLe(buf, off, payload_size, cam.sup_height) ||
        !detail::ReadPodLe(buf, off, payload_size, cam.readout_s) ||
        !std::isfinite(cam.readout_s)) {
      out_error = "Invalid dataset metadata camera table";
      return false;
    }
    for (double& p : cam.params) {
      if (!detail::ReadPodLe(buf, off, payload_size, p) || !std::isfinite(p)) {
        out_error = "Invalid dataset metadata camera parameters";
        return false;
      }
    }
  }

  if (static_cast<uint64_t>(image_count) * detail::kImageRecordMinBytes >
      static_cast<uint64_t>(payload_size - off)) {
    out_error = "Invalid dataset metadata image table size";
    return false;
  }
  out.images.resize(image_count);
  for (uint32_t i = 0; i < image_count; ++i) {
    uint16_t name_len = 0;
    if (!detail::ReadPodLe(buf, off, payload_size, name_len) || name_len == 0 || name_len > 4096u ||
        name_len > payload_size - off) {
      out_error = "Invalid dataset metadata image entry";
      return false;
    }
    auto& rec = out.images[i];
    rec.name.assign(reinterpret_cast<const char*>(buf.data() + off), name_len);
    off += name_len;
    if (!detail::ReadPodLe(buf, off, payload_size, rec.camera_id) ||
        !detail::ReadPodLe(buf, off, payload_size, rec.image_id) ||
        !detail::ReadPodLe(buf, off, payload_size, rec.blur_weight) ||
        !detail::ReadPodLe(buf, off, payload_size, rec.depth_min_m) ||
        !detail::ReadPodLe(buf, off, payload_size, rec.depth_max_m) ||
        !std::isfinite(rec.blur_weight) || !std::isfinite(rec.depth_min_m) ||
        !std::isfinite(rec.depth_max_m)) {
      out_error = "Invalid dataset metadata image scalars";
      return false;
    }
    for (double& v : rec.rs_rotation) {
      if (!detail::ReadPodLe(buf, off, payload_size, v) || !std::isfinite(v)) {
        out_error = "Invalid dataset metadata motion";
        return false;
      }
    }
    for (double& v : rec.rs_velocity) {
      if (!detail::ReadPodLe(buf, off, payload_size, v) || !std::isfinite(v)) {
        out_error = "Invalid dataset metadata motion";
        return false;
      }
    }
    for (double& v : rec.rs_translation) {
      if (!detail::ReadPodLe(buf, off, payload_size, v) || !std::isfinite(v)) {
        out_error = "Invalid dataset metadata motion";
        return false;
      }
    }
    if (!detail::ReadPodLe(buf, off, payload_size, rec.pack_offset) ||
        !detail::ReadPodLe(buf, off, payload_size, rec.pack_bytes)) {
      out_error = "Invalid dataset metadata pack index";
      return false;
    }
  }

  if (off != payload_size) {
    out_error = "Dataset metadata size mismatch";
    return false;
  }
  return true;
}

inline SceneBundle ReadSceneBundle(const std::filesystem::path& path) {
  SceneBundle bundle;
  std::string err;
  if (!TryReadSceneBundle(path, bundle, err))
    throw std::runtime_error(err);
  return bundle;
}

inline void WriteSceneBundle(const std::filesystem::path& path, const SceneBundle& bundle) {
  if (bundle.cameras.size() > 1024u || bundle.images.size() > 1000000u)
    throw std::runtime_error("Dataset metadata exceeds limits");
  std::vector<uint8_t> buf;
  buf.reserve(detail::kSceneBundleHeaderBytes + sizeof(uint64_t) +
              bundle.cameras.size() * detail::kCameraRecordBytes +
              bundle.images.size() * 144u);

  const uint32_t magic = SceneBundle::kMagic;
  const uint32_t version = SceneBundle::kVersion;
  const uint32_t cam_count = static_cast<uint32_t>(bundle.cameras.size());
  const uint32_t img_count = static_cast<uint32_t>(bundle.images.size());
  detail::AppendPodLe(buf, magic);
  detail::AppendPodLe(buf, version);
  detail::AppendPodLe(buf, bundle.flags);
  detail::AppendPodLe(buf, bundle.registered_images);
  detail::AppendPodLe(buf, bundle.selected_images);
  detail::AppendPodLe(buf, bundle.init_point_count);
  detail::AppendPodLe(buf, bundle.geom_point_count);
  for (double v : bundle.cropbox)
    detail::AppendPodLe(buf, v);
  for (double v : bundle.cropbox_rotation)
    detail::AppendPodLe(buf, v);
  detail::AppendPodLe(buf, cam_count);
  detail::AppendPodLe(buf, img_count);

  for (const auto& cam : bundle.cameras) {
    if (cam.model_id != SceneBundle::kModelPinhole &&
        cam.model_id != SceneBundle::kModelOpenCvFisheye)
      throw std::runtime_error("Invalid camera model_id for dataset metadata");
    detail::AppendPodLe(buf, cam.camera_id);
    detail::AppendPodLe(buf, cam.model_id);
    detail::AppendPodLe(buf, cam.image_width);
    detail::AppendPodLe(buf, cam.image_height);
    detail::AppendPodLe(buf, cam.sup_width);
    detail::AppendPodLe(buf, cam.sup_height);
    detail::AppendPodLe(buf, cam.readout_s);
    for (double p : cam.params)
      detail::AppendPodLe(buf, p);
  }

  for (const auto& rec : bundle.images) {
    const std::string name = detail::NormalizeBundleName(rec.name);
    if (name.empty() || name.size() > 4096u)
      throw std::runtime_error("Invalid image name for dataset metadata");
    const uint16_t name_len = static_cast<uint16_t>(name.size());
    detail::AppendPodLe(buf, name_len);
    const size_t off = buf.size();
    buf.resize(off + name_len);
    std::memcpy(buf.data() + off, name.data(), name_len);
    detail::AppendPodLe(buf, rec.camera_id);
    detail::AppendPodLe(buf, rec.image_id);
    detail::AppendPodLe(buf, rec.blur_weight);
    detail::AppendPodLe(buf, rec.depth_min_m);
    detail::AppendPodLe(buf, rec.depth_max_m);
    for (double v : rec.rs_rotation)
      detail::AppendPodLe(buf, v);
    for (double v : rec.rs_velocity)
      detail::AppendPodLe(buf, v);
    for (double v : rec.rs_translation)
      detail::AppendPodLe(buf, v);
    detail::AppendPodLe(buf, rec.pack_offset);
    detail::AppendPodLe(buf, rec.pack_bytes);
  }

  const uint64_t hash = detail::SceneBundleFnv1a64(buf.data(), buf.size());
  detail::AppendPodLe(buf, hash);

  if (const auto parent = path.parent_path(); !parent.empty())
    std::filesystem::create_directories(parent);
  std::filesystem::path tmp = path;
  tmp += ".writing";
  {
    std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
    if (!out)
      throw std::runtime_error("Cannot create dataset metadata");
    out.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    out.flush();
    if (!out)
      throw std::runtime_error("Failed writing dataset metadata");
  }
  detail::AtomicReplaceFile(tmp, path, "Cannot finalize dataset metadata");
}

inline std::vector<uint8_t> EncodeSupervisionChunk(
    const SupervisionChunkData& chunk, uint8_t codec = kPackCodecByteShuffleZlib1) {
  if (codec != kPackCodecRaw && codec != kPackCodecByteShuffleZlib1)
    throw std::runtime_error("Unsupported supervision pack codec");
  uint32_t expected_uncompressed = 0;
  if (!detail::ExpectedPackUncompressedBytes(chunk.mask_w, chunk.mask_h, chunk.sup_w, chunk.sup_h,
                                             chunk.channels, expected_uncompressed)) {
    throw std::runtime_error("Invalid supervision chunk channel or dimension metadata");
  }
  const size_t mask_bytes =
      (chunk.channels & kPackChannelMask)
          ? (static_cast<size_t>(chunk.mask_w) * static_cast<size_t>(chunk.mask_h) + 3u) / 4u
          : 0u;
  const size_t sup_pixels = static_cast<size_t>(chunk.sup_w) * static_cast<size_t>(chunk.sup_h);
  if ((chunk.channels & kPackChannelMask) && chunk.mask_packed.size() != mask_bytes)
    throw std::runtime_error("Supervision chunk mask byte size mismatch");
  if ((chunk.channels & kPackChannelDepth) && chunk.depth_u16.size() != sup_pixels)
    throw std::runtime_error("Supervision chunk depth pixel count mismatch");
  if ((chunk.channels & kPackChannelNormal) && chunk.normal_oct16.size() != sup_pixels)
    throw std::runtime_error("Supervision chunk normal pixel count mismatch");

  std::vector<uint8_t> uncompressed(expected_uncompressed);
  size_t cursor = 0;
  if (chunk.channels & kPackChannelMask) {
    std::memcpy(uncompressed.data() + cursor, chunk.mask_packed.data(), mask_bytes);
    cursor += mask_bytes;
  }
  if (chunk.channels & kPackChannelDepth) {
    if (codec == kPackCodecByteShuffleZlib1)
      detail::WriteU16ArrayShuffled(uncompressed.data() + cursor, chunk.depth_u16.data(),
                                    sup_pixels);
    else
      detail::WriteU16ArrayLe(uncompressed.data() + cursor, chunk.depth_u16.data(), sup_pixels);
    cursor += sup_pixels * 2u;
  }
  if (chunk.channels & kPackChannelNormal) {
    if (codec == kPackCodecByteShuffleZlib1)
      detail::WriteU16ArrayShuffled(uncompressed.data() + cursor, chunk.normal_oct16.data(),
                                    sup_pixels);
    else
      detail::WriteU16ArrayLe(uncompressed.data() + cursor, chunk.normal_oct16.data(), sup_pixels);
    cursor += sup_pixels * 2u;
  }

  std::vector<uint8_t> out;
  if (codec == kPackCodecRaw) {
    out.reserve(detail::kPackChunkHeaderBytes + uncompressed.size());
    SupervisionPackChunkHeader hdr{};
    hdr.image_id = chunk.image_id;
    hdr.mask_w = chunk.mask_w;
    hdr.mask_h = chunk.mask_h;
    hdr.sup_w = chunk.sup_w;
    hdr.sup_h = chunk.sup_h;
    hdr.channels = chunk.channels;
    hdr.codec = codec;
    hdr.uncompressed_bytes = expected_uncompressed;
    hdr.compressed_bytes = expected_uncompressed;
    detail::SerializePackChunkHeader(hdr, out);
    out.insert(out.end(), uncompressed.begin(), uncompressed.end());
    return out;
  }

  if (uncompressed.size() > static_cast<size_t>(std::numeric_limits<uLong>::max()))
    throw std::runtime_error("Supervision chunk exceeds zlib size limit");
  uLongf comp_len = compressBound(static_cast<uLong>(uncompressed.size()));
  out.resize(detail::kPackChunkHeaderBytes + static_cast<size_t>(comp_len));
  const int zrc = compress2(out.data() + detail::kPackChunkHeaderBytes, &comp_len,
                            uncompressed.data(), static_cast<uLong>(uncompressed.size()),
                            Z_BEST_SPEED);
  if (zrc != Z_OK ||
      static_cast<uint64_t>(comp_len) > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max()))
    throw std::runtime_error("Supervision chunk zlib compression failed");
  out.resize(detail::kPackChunkHeaderBytes + static_cast<size_t>(comp_len));

  SupervisionPackChunkHeader hdr{};
  hdr.image_id = chunk.image_id;
  hdr.mask_w = chunk.mask_w;
  hdr.mask_h = chunk.mask_h;
  hdr.sup_w = chunk.sup_w;
  hdr.sup_h = chunk.sup_h;
  hdr.channels = chunk.channels;
  hdr.codec = codec;
  hdr.uncompressed_bytes = expected_uncompressed;
  hdr.compressed_bytes = static_cast<uint32_t>(comp_len);

  std::vector<uint8_t> hdr_bytes;
  hdr_bytes.reserve(detail::kPackChunkHeaderBytes);
  detail::SerializePackChunkHeader(hdr, hdr_bytes);
  std::memcpy(out.data(), hdr_bytes.data(), detail::kPackChunkHeaderBytes);
  return out;
}

inline bool TryDecodeSupervisionChunk(const uint8_t* chunk_bytes, size_t chunk_size,
                                      SupervisionChunkData& out, std::string& out_error) {
  out = SupervisionChunkData{};
  if (!chunk_bytes || chunk_size < detail::kPackChunkHeaderBytes) {
    out_error = "Truncated supervision pack chunk header";
    return false;
  }
  SupervisionPackChunkHeader hdr{};
  if (!detail::ParsePackChunkHeader(chunk_bytes, hdr) || hdr.chunk_magic != kPackChunkMagic) {
    out_error = "Invalid supervision pack chunk magic";
    return false;
  }
  if (hdr.codec != kPackCodecRaw && hdr.codec != kPackCodecByteShuffleZlib1) {
    out_error = "Unsupported supervision pack chunk codec";
    return false;
  }
  uint32_t expected_uncompressed = 0;
  if (!detail::ExpectedPackUncompressedBytes(hdr.mask_w, hdr.mask_h, hdr.sup_w, hdr.sup_h,
                                             hdr.channels, expected_uncompressed) ||
      hdr.uncompressed_bytes != expected_uncompressed) {
    out_error = "Invalid supervision pack chunk dimensions or uncompressed size";
    return false;
  }
  if (static_cast<uint64_t>(hdr.compressed_bytes) + detail::kPackChunkHeaderBytes != chunk_size) {
    out_error = "Supervision pack chunk size mismatch";
    return false;
  }

  const uint8_t* payload = chunk_bytes + detail::kPackChunkHeaderBytes;
  const uint8_t* raw_ptr = nullptr;
  std::vector<uint8_t> decompressed;
  if (hdr.codec == kPackCodecRaw) {
    if (hdr.compressed_bytes != hdr.uncompressed_bytes) {
      out_error = "Raw supervision pack chunk compressed_bytes mismatch";
      return false;
    }
    raw_ptr = payload;
  } else {
    decompressed.resize(expected_uncompressed);
    uLongf dest_len = static_cast<uLongf>(expected_uncompressed);
    const int zrc = uncompress(decompressed.data(), &dest_len, payload,
                               static_cast<uLong>(hdr.compressed_bytes));
    if (zrc != Z_OK || dest_len != static_cast<uLongf>(expected_uncompressed)) {
      out_error = "Failed decompressing supervision pack chunk";
      return false;
    }
    raw_ptr = decompressed.data();
  }

  out.image_id = hdr.image_id;
  out.mask_w = hdr.mask_w;
  out.mask_h = hdr.mask_h;
  out.sup_w = hdr.sup_w;
  out.sup_h = hdr.sup_h;
  out.channels = hdr.channels;

  size_t cursor = 0;
  if (hdr.channels & kPackChannelMask) {
    const size_t mask_bytes =
        (static_cast<size_t>(hdr.mask_w) * static_cast<size_t>(hdr.mask_h) + 3u) / 4u;
    out.mask_packed.assign(raw_ptr + cursor, raw_ptr + cursor + mask_bytes);
    cursor += mask_bytes;
  }
  const size_t sup_pixels = static_cast<size_t>(hdr.sup_w) * static_cast<size_t>(hdr.sup_h);
  if (hdr.channels & kPackChannelDepth) {
    out.depth_u16.resize(sup_pixels);
    if (hdr.codec == kPackCodecByteShuffleZlib1)
      detail::ReadU16ArrayShuffled(raw_ptr + cursor, sup_pixels, out.depth_u16.data());
    else
      detail::ReadU16ArrayLe(raw_ptr + cursor, sup_pixels, out.depth_u16.data());
    cursor += sup_pixels * 2u;
  }
  if (hdr.channels & kPackChannelNormal) {
    out.normal_oct16.resize(sup_pixels);
    if (hdr.codec == kPackCodecByteShuffleZlib1)
      detail::ReadU16ArrayShuffled(raw_ptr + cursor, sup_pixels, out.normal_oct16.data());
    else
      detail::ReadU16ArrayLe(raw_ptr + cursor, sup_pixels, out.normal_oct16.data());
    cursor += sup_pixels * 2u;
  }
  if (cursor != expected_uncompressed) {
    out_error = "Supervision pack chunk buffer cursor mismatch";
    return false;
  }
  return true;
}

class SupervisionPackWriter {
 public:
  SupervisionPackWriter(const std::filesystem::path& path, uint32_t image_count)
      : path_(path), tmp_(path), image_count_(image_count), io_buf_(4ULL << 20) {
    tmp_ += ".writing";
    if (const auto parent = path_.parent_path(); !parent.empty())
      std::filesystem::create_directories(parent);
    out_.rdbuf()->pubsetbuf(io_buf_.data(), static_cast<std::streamsize>(io_buf_.size()));
    out_.open(tmp_, std::ios::binary | std::ios::trunc);
    if (!out_)
      throw std::runtime_error("Cannot create supervision.pack");
    std::vector<uint8_t> hdr;
    hdr.reserve(detail::kPackFileHeaderBytes);
    detail::AppendPodLe(hdr, kPackMagic);
    detail::AppendPodLe(hdr, kPackVersion);
    detail::AppendPodLe(hdr, image_count_);
    detail::AppendPodLe(hdr, uint32_t{0});
    WriteAndHash(hdr.data(), hdr.size());
  }

  SupervisionPackWriter(const SupervisionPackWriter&) = delete;
  SupervisionPackWriter& operator=(const SupervisionPackWriter&) = delete;

  ~SupervisionPackWriter() {
    if (!finalized_) {
      out_.close();
      std::error_code ec;
      std::filesystem::remove(tmp_, ec);
    }
  }

  void WriteChunkBytes(const uint8_t* chunk_bytes, size_t chunk_size, uint64_t& out_offset,
                       uint32_t& out_bytes) {
    if (finalized_)
      throw std::runtime_error("SupervisionPackWriter already finalized");
    if (written_count_ >= image_count_)
      throw std::runtime_error("SupervisionPackWriter chunk count exceeds image_count");
    if (!chunk_bytes || chunk_size < detail::kPackChunkHeaderBytes ||
        chunk_size > static_cast<size_t>(std::numeric_limits<uint32_t>::max()))
      throw std::runtime_error("Invalid supervision pack chunk size");
    out_offset = offset_;
    out_bytes = static_cast<uint32_t>(chunk_size);
    WriteAndHash(chunk_bytes, chunk_size);
    ++written_count_;
  }

  void Finalize() {
    if (finalized_)
      return;
    if (written_count_ != image_count_)
      throw std::runtime_error("SupervisionPackWriter finalized with missing image chunks");
    std::vector<uint8_t> trailer_prefix;
    trailer_prefix.reserve(8u);
    detail::AppendPodLe(trailer_prefix, image_count_);
    detail::AppendPodLe(trailer_prefix, kPackTrailerMagic);
    WriteAndHash(trailer_prefix.data(), trailer_prefix.size());

    const uint64_t hash = fnv_hash_;
    out_.write(reinterpret_cast<const char*>(&hash), sizeof(hash));
    out_.flush();
    out_.close();
    if (!out_)
      throw std::runtime_error("Failed writing supervision.pack");
    detail::AtomicReplaceFile(tmp_, path_, "Cannot finalize supervision.pack");
    finalized_ = true;
  }

 private:
  void WriteAndHash(const uint8_t* data, size_t size) {
    out_.write(reinterpret_cast<const char*>(data), static_cast<std::streamsize>(size));
    if (!out_)
      throw std::runtime_error("Failed writing supervision.pack");
    fnv_hash_ = detail::SceneBundleFnv1a64Step(fnv_hash_, data, size);
    offset_ += static_cast<uint64_t>(size);
  }

  std::filesystem::path path_;
  std::filesystem::path tmp_;
  uint32_t image_count_ = 0;
  uint32_t written_count_ = 0;
  uint64_t offset_ = 0;
  uint64_t fnv_hash_ = detail::kFnv1a64OffsetBasis;
  bool finalized_ = false;
  std::vector<char> io_buf_;
  std::ofstream out_;
};

inline bool TryReadSupervisionPackHeaderAndTrailer(const std::filesystem::path& path,
                                                   SupervisionPackHeader& out_header,
                                                   SupervisionPackTrailer& out_trailer,
                                                   uint64_t& out_file_size,
                                                   std::string& out_error) {
  out_header = SupervisionPackHeader{};
  out_trailer = SupervisionPackTrailer{};
  out_file_size = 0;

  std::error_code ec;
  if (!std::filesystem::is_regular_file(path, ec)) {
    out_error = "Missing supervision.pack";
    return false;
  }
  out_file_size = std::filesystem::file_size(path, ec);
  if (ec || out_file_size < detail::kPackFileHeaderBytes + detail::kPackFileTrailerBytes) {
    out_error = "Invalid supervision.pack size";
    return false;
  }

  std::ifstream in(path, std::ios::binary);
  if (!in) {
    out_error = "Cannot open supervision.pack";
    return false;
  }
  std::array<uint8_t, detail::kPackFileHeaderBytes> hdr_buf{};
  if (!in.read(reinterpret_cast<char*>(hdr_buf.data()),
               static_cast<std::streamsize>(hdr_buf.size()))) {
    out_error = "Truncated supervision.pack header";
    return false;
  }
  size_t off = 0;
  if (!detail::ReadPodLe(hdr_buf.data(), off, hdr_buf.size(), out_header.magic) ||
      !detail::ReadPodLe(hdr_buf.data(), off, hdr_buf.size(), out_header.version) ||
      !detail::ReadPodLe(hdr_buf.data(), off, hdr_buf.size(), out_header.image_count) ||
      !detail::ReadPodLe(hdr_buf.data(), off, hdr_buf.size(), out_header.reserved) ||
      out_header.magic != kPackMagic || out_header.version != kPackVersion) {
    out_error = "Corrupt supervision.pack header";
    return false;
  }

  in.seekg(static_cast<std::streamoff>(out_file_size - detail::kPackFileTrailerBytes),
           std::ios::beg);
  std::array<uint8_t, detail::kPackFileTrailerBytes> tr_buf{};
  if (!in.read(reinterpret_cast<char*>(tr_buf.data()),
               static_cast<std::streamsize>(tr_buf.size()))) {
    out_error = "Truncated supervision.pack trailer";
    return false;
  }
  off = 0;
  if (!detail::ReadPodLe(tr_buf.data(), off, tr_buf.size(), out_trailer.image_count) ||
      !detail::ReadPodLe(tr_buf.data(), off, tr_buf.size(), out_trailer.trailer_magic) ||
      !detail::ReadPodLe(tr_buf.data(), off, tr_buf.size(), out_trailer.fnv1a64) ||
      out_trailer.trailer_magic != kPackTrailerMagic ||
      out_trailer.image_count != out_header.image_count) {
    out_error = "Corrupt supervision.pack trailer";
    return false;
  }
  return true;
}

inline bool TryValidateSupervisionPackIndex(const std::filesystem::path& path,
                                            const SceneBundle& bundle, std::string& out_error) {
  SupervisionPackHeader hdr{};
  SupervisionPackTrailer trailer{};
  uint64_t file_size = 0;
  if (!TryReadSupervisionPackHeaderAndTrailer(path, hdr, trailer, file_size, out_error))
    return false;
  if (hdr.image_count != bundle.images.size()) {
    out_error = "supervision.pack image_count differs from scene.dat";
    return false;
  }
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    out_error = "Cannot open supervision.pack";
    return false;
  }
  const uint64_t data_end = file_size - detail::kPackFileTrailerBytes;
  std::array<uint8_t, detail::kPackChunkHeaderBytes> ch_buf{};
  for (const auto& rec : bundle.images) {
    if (rec.pack_bytes < detail::kPackChunkHeaderBytes ||
        rec.pack_offset < detail::kPackFileHeaderBytes || rec.pack_offset > data_end ||
        static_cast<uint64_t>(rec.pack_bytes) > data_end - rec.pack_offset) {
      out_error = "supervision.pack chunk bounds invalid for " + rec.name;
      return false;
    }
    in.seekg(static_cast<std::streamoff>(rec.pack_offset), std::ios::beg);
    if (!in.read(reinterpret_cast<char*>(ch_buf.data()),
                 static_cast<std::streamsize>(ch_buf.size()))) {
      out_error = "Cannot read supervision.pack chunk header for " + rec.name;
      return false;
    }
    SupervisionPackChunkHeader ch{};
    uint32_t expected_uncomp = 0;
    if (!detail::ParsePackChunkHeader(ch_buf.data(), ch) || ch.chunk_magic != kPackChunkMagic ||
        ch.image_id != rec.image_id ||
        static_cast<uint64_t>(ch.compressed_bytes) + detail::kPackChunkHeaderBytes !=
            rec.pack_bytes ||
        (ch.codec != kPackCodecRaw && ch.codec != kPackCodecByteShuffleZlib1) ||
        !detail::ExpectedPackUncompressedBytes(ch.mask_w, ch.mask_h, ch.sup_w, ch.sup_h,
                                               ch.channels, expected_uncomp) ||
        ch.uncompressed_bytes != expected_uncomp) {
      out_error = "Corrupt supervision.pack chunk header for " + rec.name;
      return false;
    }
  }
  return true;
}

inline bool TryReadSupervisionChunk(std::ifstream& in, uint64_t offset, uint32_t bytes,
                                    SupervisionChunkData& out, std::string& out_error) {
  if (bytes < detail::kPackChunkHeaderBytes) {
    out_error = "Invalid supervision pack chunk byte size";
    return false;
  }
  std::vector<uint8_t> raw(bytes);
  in.clear();
  in.seekg(static_cast<std::streamoff>(offset), std::ios::beg);
  if (!in.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(bytes))) {
    out_error = "Truncated supervision pack chunk read";
    return false;
  }
  return TryDecodeSupervisionChunk(raw.data(), raw.size(), out, out_error);
}

inline bool TryVerifySupervisionPack(const std::filesystem::path& path, const SceneBundle& bundle,
                                     SupervisionPackStats* out_stats, std::string& out_error) {
  if (out_stats)
    *out_stats = SupervisionPackStats{};

  SupervisionPackHeader hdr{};
  SupervisionPackTrailer trailer{};
  uint64_t file_size = 0;
  if (!TryReadSupervisionPackHeaderAndTrailer(path, hdr, trailer, file_size, out_error))
    return false;
  if (hdr.image_count != bundle.images.size()) {
    out_error = "supervision.pack image_count differs from scene.dat";
    return false;
  }

  const bool expect_supervision = (bundle.flags & SceneBundle::kFlagHasSupervision) != 0u;
  const bool has_solid_band = (bundle.flags & SceneBundle::kFlagHasSolidMaskBand) != 0u;

  struct IndexedSlice {
    uint64_t offset = 0;
    uint32_t bytes = 0;
    size_t index = 0;
  };
  std::vector<IndexedSlice> slices;
  slices.reserve(bundle.images.size());
  const uint64_t data_end = file_size - detail::kPackFileTrailerBytes;
  for (size_t i = 0; i < bundle.images.size(); ++i) {
    const auto& rec = bundle.images[i];
    if (rec.pack_bytes < detail::kPackChunkHeaderBytes ||
        rec.pack_offset < detail::kPackFileHeaderBytes || rec.pack_offset > data_end ||
        static_cast<uint64_t>(rec.pack_bytes) > data_end - rec.pack_offset) {
      out_error = "Invalid supervision.pack chunk bounds for " + rec.name;
      return false;
    }
    slices.push_back({rec.pack_offset, rec.pack_bytes, i});
  }
  std::sort(slices.begin(), slices.end(), [](const IndexedSlice& a, const IndexedSlice& b) {
    return a.offset < b.offset;
  });

  uint64_t cursor = detail::kPackFileHeaderBytes;
  for (const auto& s : slices) {
    if (s.offset != cursor) {
      out_error = "supervision.pack chunks do not form a contiguous table";
      return false;
    }
    cursor += static_cast<uint64_t>(s.bytes);
  }
  if (cursor != data_end) {
    out_error = "supervision.pack trailing gap before file trailer";
    return false;
  }

  std::ifstream in(path, std::ios::binary);
  if (!in) {
    out_error = "Cannot open supervision.pack";
    return false;
  }
  std::array<uint8_t, detail::kPackFileHeaderBytes> hdr_raw{};
  if (!in.read(reinterpret_cast<char*>(hdr_raw.data()),
               static_cast<std::streamsize>(hdr_raw.size()))) {
    out_error = "Truncated supervision.pack header";
    return false;
  }
  uint64_t running_hash = detail::SceneBundleFnv1a64(hdr_raw.data(), hdr_raw.size());

  auto find_camera = [&](int32_t camera_id) -> const SceneBundle::CameraRecord* {
    for (const auto& cam : bundle.cameras) {
      if (cam.camera_id == camera_id)
        return &cam;
    }
    return nullptr;
  };

  if (out_stats) {
    out_stats->image_depth_pixels.assign(bundle.images.size(), 0);
    out_stats->image_normal_pixels.assign(bundle.images.size(), 0);
  }
  uint64_t total_depth_pixels = 0;
  uint64_t total_normal_pixels = 0;

  std::vector<uint8_t> chunk_buf;
  SupervisionChunkData chunk;
  for (const auto& s : slices) {
    const auto& rec = bundle.images[s.index];
    const auto* cam = find_camera(rec.camera_id);
    if (!cam) {
      out_error = "Missing CameraRecord in scene.dat for " + rec.name;
      return false;
    }

    chunk_buf.resize(s.bytes);
    if (!in.read(reinterpret_cast<char*>(chunk_buf.data()),
                 static_cast<std::streamsize>(s.bytes))) {
      out_error = "Truncated supervision.pack chunk for " + rec.name;
      return false;
    }
    running_hash = detail::SceneBundleFnv1a64Step(running_hash, chunk_buf.data(), chunk_buf.size());

    if (!TryDecodeSupervisionChunk(chunk_buf.data(), chunk_buf.size(), chunk, out_error)) {
      out_error += " (" + rec.name + ")";
      return false;
    }
    if (chunk.image_id != rec.image_id) {
      out_error = "supervision.pack chunk image_id mismatch for " + rec.name;
      return false;
    }

    const uint8_t expected_channels =
        expect_supervision
            ? static_cast<uint8_t>(kPackChannelMask | kPackChannelDepth | kPackChannelNormal)
            : static_cast<uint8_t>(kPackChannelMask);
    if (chunk.channels != expected_channels) {
      out_error = "supervision.pack chunk channels mismatch for " + rec.name;
      return false;
    }
    if (chunk.mask_w != cam->image_width || chunk.mask_h != cam->image_height) {
      out_error = "supervision.pack mask dimensions differ from CameraRecord for " + rec.name;
      return false;
    }
    if (expect_supervision &&
        (chunk.sup_w != cam->sup_width || chunk.sup_h != cam->sup_height)) {
      out_error = "supervision.pack supervision dimensions differ from CameraRecord for " + rec.name;
      return false;
    }
    if (!expect_supervision && (chunk.sup_w != 0u || chunk.sup_h != 0u)) {
      out_error = "Unexpected non-zero supervision dimensions in mask-only pack for " + rec.name;
      return false;
    }

    const size_t mask_pixels =
        static_cast<size_t>(chunk.mask_w) * static_cast<size_t>(chunk.mask_h);
    if (!has_solid_band) {
      for (size_t p = 0; p < mask_pixels; ++p) {
        const uint8_t b = UnpackMaskBand2Bit(chunk.mask_packed.data(), p);
        if (b != kMaskIgnore && b != kMaskSolid) {
          out_error = "Invalid 2-band mask value in supervision.pack for " + rec.name;
          return false;
        }
      }
    }

    if (expect_supervision) {
      uint64_t valid_depths = 0;
      uint64_t valid_normals = 0;
      const size_t sup_pixels =
          static_cast<size_t>(chunk.sup_w) * static_cast<size_t>(chunk.sup_h);
      for (size_t p = 0; p < sup_pixels; ++p) {
        const uint16_t d = chunk.depth_u16[p];
        const uint16_t n = chunk.normal_oct16[p];
        if (d != 0u) {
          if (d < kMinValidSsiDepth) {
            out_error = "SSI depth outside [1311..65535] in supervision.pack for " + rec.name;
            return false;
          }
          ++valid_depths;
        }
        if (n != 0u) {
          float nx = 0.0f, ny = 0.0f, nz = 0.0f;
          if (!DecodeOct16Normal(n, nx, ny, nz)) {
            out_error = "Invalid octahedral normal code in supervision.pack for " + rec.name;
            return false;
          }
          const float len = std::sqrt(nx * nx + ny * ny + nz * nz);
          if (std::abs(len - 1.0f) > 1e-4f) {
            out_error = "Non-unit decoded octahedral normal in supervision.pack for " + rec.name;
            return false;
          }
          ++valid_normals;
        }
      }
      if (valid_depths == 0u) {
        if (rec.depth_min_m != 0.0f || rec.depth_max_m != 0.0f) {
          out_error = "Zero-depth frame must have zero depth_min_m/depth_max_m for " + rec.name;
          return false;
        }
      } else if (!(rec.depth_min_m > 0.0f) || !(rec.depth_max_m > rec.depth_min_m)) {
        out_error = "Depth-bearing frame has invalid depth range for " + rec.name;
        return false;
      }
      total_depth_pixels += valid_depths;
      total_normal_pixels += valid_normals;
      if (out_stats) {
        out_stats->image_depth_pixels[s.index] = valid_depths;
        out_stats->image_normal_pixels[s.index] = valid_normals;
        out_stats->total_depth_pixels = total_depth_pixels;
        out_stats->total_normal_pixels = total_normal_pixels;
      }
    }
  }

  std::array<uint8_t, detail::kPackFileTrailerBytes> tr_raw{};
  if (!in.read(reinterpret_cast<char*>(tr_raw.data()),
               static_cast<std::streamsize>(tr_raw.size()))) {
    out_error = "Truncated supervision.pack trailer";
    return false;
  }
  running_hash = detail::SceneBundleFnv1a64Step(running_hash, tr_raw.data(), 8u);
  if (running_hash != trailer.fnv1a64) {
    out_error = "supervision.pack checksum mismatch";
    return false;
  }
  if (expect_supervision && (total_depth_pixels == 0u || total_normal_pixels == 0u)) {
    out_error = "supervision.pack contains zero valid depth or normal pixels";
    return false;
  }
  return true;
}

}  // namespace geosun
