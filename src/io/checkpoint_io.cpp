/* Copyright (c) 2026 Geosun. All rights reserved. */

#include "io/checkpoint_io.hpp"
#include "base/cuda_check.hpp"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

#include <cstring>
#include <fstream>
#include <string>
#include <vector>

namespace geosun::splat {

namespace {

constexpr uint32_t kCkptMagic = 0x504B4347u;  // "GCKP"
constexpr uint32_t kCkptVersion = 1u;

uint64_t fnv1a_64(const uint8_t* data, size_t size) noexcept {
  uint64_t h = 14695981039346656037ULL;
  for (size_t i = 0; i < size; ++i) {
    h ^= static_cast<uint64_t>(data[i]);
    h *= 1099511628211ULL;
  }
  return h;
}

template <typename T>
void append_pod(std::vector<uint8_t>& buf, const T& v) {
  const size_t off = buf.size();
  buf.resize(off + sizeof(T));
  std::memcpy(buf.data() + off, &v, sizeof(T));
}

template <typename T>
void append_vec(std::vector<uint8_t>& buf, const std::vector<T>& v) {
  if (v.empty()) return;
  const size_t bytes = v.size() * sizeof(T);
  const size_t off = buf.size();
  buf.resize(off + bytes);
  std::memcpy(buf.data() + off, v.data(), bytes);
}

template <typename T>
bool read_pod(const std::vector<uint8_t>& buf, size_t& off, size_t limit, T& out) noexcept {
  if (off > limit || sizeof(T) > limit - off) return false;
  std::memcpy(&out, buf.data() + off, sizeof(T));
  off += sizeof(T);
  return true;
}

template <typename T>
bool read_vec(const std::vector<uint8_t>& buf,
              size_t& off,
              size_t limit,
              size_t count,
              std::vector<T>& out) {
  out.resize(count);
  if (count == 0) return true;
  if (count > (limit - off) / sizeof(T)) return false;
  const size_t bytes = count * sizeof(T);
  std::memcpy(out.data(), buf.data() + off, bytes);
  off += bytes;
  return true;
}

}  // namespace

Status save_checkpoint(const std::filesystem::path& path,
                       int iteration,
                       const TrainConfig& config,
                       const OrientedCropBox& cropbox,
                       const GaussianModel& model,
                       const SkyboxSH& skybox,
                       cudaStream_t stream) {
  std::vector<float> h_means, h_quats, h_scales, h_opac, h_sh0, h_sb;
  std::vector<uint8_t> h_free;
  model.means.download(h_means, stream);
  model.quats.download(h_quats, stream);
  model.log_scales.download(h_scales, stream);
  model.logit_opacities.download(h_opac, stream);
  model.sh0.download(h_sh0, stream);
  model.sb_lobes.download(h_sb, stream);
  model.free_mask.download(h_free, stream);

  std::vector<float> h_sky_c, h_sky_m, h_sky_v;
  skybox.coeffs.download(h_sky_c, stream);
  skybox.exp_avg.download(h_sky_m, stream);
  skybox.exp_avg_sq.download(h_sky_v, stream);
  h_sky_c.resize(48, 0.0f);
  h_sky_m.resize(48, 0.0f);
  h_sky_v.resize(48, 0.0f);

  const std::string cfg_json = train_config_to_json(config, 0);
  const uint64_t splat_count = static_cast<uint64_t>(model.count());
  const uint32_t cfg_len = static_cast<uint32_t>(cfg_json.size());

  std::vector<uint8_t> buf;
  buf.reserve(4096 + cfg_len + splat_count * 100);

  append_pod(buf, kCkptMagic);
  append_pod(buf, kCkptVersion);
  append_pod(buf, static_cast<int32_t>(iteration));
  append_pod(buf, model.scene_scale);
  append_pod(buf, static_cast<int32_t>(model.num_sb_lobes));
  append_pod(buf, splat_count);

  append_pod(buf, static_cast<uint8_t>(cropbox.enabled ? 1 : 0));
  for (float v : cropbox.center) append_pod(buf, v);
  for (float v : cropbox.half_extent) append_pod(buf, v);
  for (float v : cropbox.R_world_to_box) append_pod(buf, v);

  append_pod(buf, cfg_len);
  buf.insert(buf.end(), cfg_json.begin(), cfg_json.end());

  append_pod(buf, static_cast<uint8_t>(skybox.locked_closed_black ? 1 : 0));
  append_pod(buf, static_cast<int32_t>(skybox.adam_step));
  append_vec(buf, h_sky_c);
  append_vec(buf, h_sky_m);
  append_vec(buf, h_sky_v);

  append_vec(buf, h_means);
  append_vec(buf, h_quats);
  append_vec(buf, h_scales);
  append_vec(buf, h_opac);
  append_vec(buf, h_sh0);
  append_vec(buf, h_sb);
  append_vec(buf, h_free);

  const uint64_t checksum = fnv1a_64(buf.data(), buf.size());
  append_pod(buf, checksum);

  std::error_code ec;
  if (path.has_parent_path()) {
    std::filesystem::create_directories(path.parent_path(), ec);
  }
  std::filesystem::path tmp = path;
  tmp += ".tmp";
  {
    std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
    if (!ofs) {
      return make_error("Failed to create temp checkpoint: " + tmp.string());
    }
    ofs.write(reinterpret_cast<const char*>(buf.data()),
              static_cast<std::streamsize>(buf.size()));
    ofs.flush();
    if (!ofs) {
      return make_error("Failed writing temp checkpoint");
    }
  }
#ifdef _WIN32
  if (!MoveFileExW(tmp.c_str(), path.c_str(),
                   MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
    const DWORD err = GetLastError();
    std::filesystem::remove(tmp, ec);
    return make_error("MoveFileExW failed saving checkpoint (err=" + std::to_string(err) + ")");
  }
#else
  std::filesystem::rename(tmp, path, ec);
  if (ec) {
    std::filesystem::remove(tmp, ec);
    return make_error("rename failed saving checkpoint: " + ec.message());
  }
#endif
  return {};
}

Result<CheckpointData> load_checkpoint(const std::filesystem::path& path,
                                       cudaStream_t stream) {
  std::ifstream ifs(path, std::ios::binary | std::ios::ate);
  if (!ifs) {
    return make_error("Failed to open checkpoint: " + path.string());
  }
  const std::streamoff sz = ifs.tellg();
  if (sz < 64) {
    return make_error("Checkpoint file too small");
  }
  ifs.seekg(0, std::ios::beg);
  std::vector<uint8_t> buf(static_cast<size_t>(sz));
  if (!ifs.read(reinterpret_cast<char*>(buf.data()), sz)) {
    return make_error("Failed reading checkpoint");
  }

  const size_t limit = buf.size() - sizeof(uint64_t);
  uint64_t stored_hash = 0;
  std::memcpy(&stored_hash, buf.data() + limit, sizeof(uint64_t));
  if (stored_hash != fnv1a_64(buf.data(), limit)) {
    return make_error("Checkpoint checksum mismatch");
  }

  size_t off = 0;
  uint32_t magic = 0, version = 0;
  int32_t iter = 0, num_sb_lobes = 0;
  float scene_scale = 1.0f;
  uint64_t splat_count = 0;
  if (!read_pod(buf, off, limit, magic) || !read_pod(buf, off, limit, version) ||
      !read_pod(buf, off, limit, iter) || !read_pod(buf, off, limit, scene_scale) ||
      !read_pod(buf, off, limit, num_sb_lobes) || !read_pod(buf, off, limit, splat_count)) {
    return make_error("Truncated checkpoint header");
  }
  if (magic != kCkptMagic || version != kCkptVersion) {
    return make_error("Unsupported checkpoint magic or version");
  }

  CheckpointData out;
  out.iteration = iter;
  out.model.scene_scale = scene_scale;
  out.model.num_sb_lobes = num_sb_lobes;

  uint8_t crop_en = 0;
  if (!read_pod(buf, off, limit, crop_en)) return make_error("Truncated cropbox");
  out.cropbox.enabled = (crop_en != 0);
  for (float& v : out.cropbox.center) {
    if (!read_pod(buf, off, limit, v)) return make_error("Truncated cropbox center");
  }
  for (float& v : out.cropbox.half_extent) {
    if (!read_pod(buf, off, limit, v)) return make_error("Truncated cropbox extent");
  }
  for (float& v : out.cropbox.R_world_to_box) {
    if (!read_pod(buf, off, limit, v)) return make_error("Truncated cropbox rot");
  }

  uint32_t cfg_len = 0;
  if (!read_pod(buf, off, limit, cfg_len) || cfg_len > limit - off) {
    return make_error("Truncated checkpoint config");
  }
  std::string cfg_json(reinterpret_cast<const char*>(buf.data() + off), cfg_len);
  off += cfg_len;
  auto cfg_res = train_config_from_json(cfg_json);
  if (!cfg_res) return std::unexpected(cfg_res.error());
  out.config = *cfg_res;

  uint8_t sky_black = 0;
  int32_t sky_step = 0;
  std::vector<float> h_sky_c, h_sky_m, h_sky_v;
  if (!read_pod(buf, off, limit, sky_black) || !read_pod(buf, off, limit, sky_step) ||
      !read_vec(buf, off, limit, 48, h_sky_c) ||
      !read_vec(buf, off, limit, 48, h_sky_m) ||
      !read_vec(buf, off, limit, 48, h_sky_v)) {
    return make_error("Truncated checkpoint skybox");
  }
  out.skybox.init(sky_black != 0, stream);
  out.skybox.adam_step = sky_step;
  out.skybox.coeffs.upload(h_sky_c, stream);
  out.skybox.exp_avg.upload(h_sky_m, stream);
  out.skybox.exp_avg_sq.upload(h_sky_v, stream);

  const size_t n = static_cast<size_t>(splat_count);
  std::vector<float> h_means, h_quats, h_scales, h_opac, h_sh0, h_sb;
  std::vector<uint8_t> h_free;
  if (!read_vec(buf, off, limit, n * 3, h_means) ||
      !read_vec(buf, off, limit, n * 4, h_quats) ||
      !read_vec(buf, off, limit, n * 3, h_scales) ||
      !read_vec(buf, off, limit, n, h_opac) ||
      !read_vec(buf, off, limit, n * 3, h_sh0) ||
      !read_vec(buf, off, limit, n * static_cast<size_t>(num_sb_lobes) * 6, h_sb) ||
      !read_vec(buf, off, limit, n, h_free)) {
    return make_error("Truncated checkpoint splat arrays");
  }
  if (off != limit) {
    return make_error("Unexpected trailing bytes in checkpoint");
  }

  out.model.reserve(n, stream);
  out.model.means.upload(h_means, stream);
  out.model.quats.upload(h_quats, stream);
  out.model.log_scales.upload(h_scales, stream);
  out.model.logit_opacities.upload(h_opac, stream);
  out.model.sh0.upload(h_sh0, stream);
  out.model.sb_lobes.upload(h_sb, stream);
  out.model.free_mask.upload(h_free, stream);
  GSPLAT_CUDA_CHECK(cudaStreamSynchronize(stream));
  return out;
}

}  // namespace geosun::splat
