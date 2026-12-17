/* Copyright (c) 2026 Geosun. All rights reserved. */

#include "io/checkpoint_io.hpp"
#include "base/cuda_check.hpp"
#include "base/platform.hpp"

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
constexpr uint32_t kCkptVersionV1 = 1u;
constexpr uint32_t kCkptVersion = 2u;
constexpr uint8_t kCkptFlagOptimizer = 1u << 0;
constexpr uint8_t kCkptFlagAppearance = 1u << 1;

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
                       cudaStream_t stream,
                       const OptimizerStateSnapshot* optimizer,
                       const AppearanceStateSnapshot* appearance) {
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
  const size_t n = static_cast<size_t>(splat_count);
  const size_t sb_dim = static_cast<size_t>(std::max(0, model.num_sb_lobes)) * 6u;
  const uint32_t cfg_len = static_cast<uint32_t>(cfg_json.size());

  uint8_t state_flags = 0u;
  if (optimizer != nullptr) {
    if (optimizer->num_sb_lobes != model.num_sb_lobes ||
        optimizer->splat_steps.size() != n ||
        optimizer->m_means.size() != n * 3u || optimizer->v_means.size() != n * 3u ||
        optimizer->m_quats.size() != n * 4u || optimizer->v_quats.size() != n * 4u ||
        optimizer->m_scales.size() != n * 3u || optimizer->v_scales.size() != n * 3u ||
        optimizer->m_opac.size() != n || optimizer->v_opac.size() != n ||
        optimizer->m_sh0.size() != n * 3u || optimizer->v_sh0.size() != n * 3u ||
        optimizer->m_sb.size() != n * sb_dim || optimizer->v_sb.size() != n * sb_dim) {
      return make_error("OptimizerStateSnapshot dimensions do not match GaussianModel");
    }
    state_flags |= kCkptFlagOptimizer;
  }
  if (appearance != nullptr) {
    const size_t nf = static_cast<size_t>(std::max(0, appearance->num_frames));
    const size_t nl = static_cast<size_t>(std::max(0, appearance->num_lenses));
    const size_t light_n = nl * AppearanceStateSnapshot::kLightGridSize;
    const size_t bilat_n = nf * AppearanceStateSnapshot::kBilatGridSliceSize;
    const size_t glare_n = nl * AppearanceStateSnapshot::kGlareGridSize;
    if (appearance->num_frames <= 0 || appearance->num_lenses <= 0 ||
        appearance->frame_steps.size() != nf || appearance->bilat_steps.size() != nf ||
        appearance->lens_steps.size() != nl || appearance->glare_steps.size() != nl ||
        appearance->light_grids.size() != light_n || appearance->m_light.size() != light_n ||
        appearance->v_light.size() != light_n ||
        appearance->bilateral_grids.size() != bilat_n || appearance->m_bilat.size() != bilat_n ||
        appearance->v_bilat.size() != bilat_n ||
        appearance->glare_grids.size() != glare_n || appearance->m_glare.size() != glare_n ||
        appearance->v_glare.size() != glare_n ||
        appearance->exposure_ev.size() != nf || appearance->m_exp.size() != nf ||
        appearance->v_exp.size() != nf ||
        appearance->color_offset.size() != nf * 3u || appearance->m_col.size() != nf * 3u ||
        appearance->v_col.size() != nf * 3u) {
      return make_error("AppearanceStateSnapshot dimensions are inconsistent");
    }
    state_flags |= kCkptFlagAppearance;
  }

  std::vector<uint8_t> buf;
  buf.reserve(4096 + cfg_len + splat_count * (optimizer ? 300u : 100u));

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

  append_pod(buf, state_flags);
  if ((state_flags & kCkptFlagOptimizer) != 0u) {
    append_vec(buf, optimizer->splat_steps);
    append_vec(buf, optimizer->m_means);
    append_vec(buf, optimizer->v_means);
    append_vec(buf, optimizer->m_quats);
    append_vec(buf, optimizer->v_quats);
    append_vec(buf, optimizer->m_scales);
    append_vec(buf, optimizer->v_scales);
    append_vec(buf, optimizer->m_opac);
    append_vec(buf, optimizer->v_opac);
    append_vec(buf, optimizer->m_sh0);
    append_vec(buf, optimizer->v_sh0);
    append_vec(buf, optimizer->m_sb);
    append_vec(buf, optimizer->v_sb);
  }
  if ((state_flags & kCkptFlagAppearance) != 0u) {
    append_pod(buf, appearance->num_frames);
    append_pod(buf, appearance->num_lenses);
    append_pod(buf, appearance->adam_step);
    append_pod(buf, appearance->bilat_global_step);
    append_pod(buf, appearance->glare_global_step);
    append_vec(buf, appearance->frame_steps);
    append_vec(buf, appearance->bilat_steps);
    append_vec(buf, appearance->lens_steps);
    append_vec(buf, appearance->glare_steps);
    append_vec(buf, appearance->light_grids);
    append_vec(buf, appearance->m_light);
    append_vec(buf, appearance->v_light);
    append_vec(buf, appearance->bilateral_grids);
    append_vec(buf, appearance->m_bilat);
    append_vec(buf, appearance->v_bilat);
    append_vec(buf, appearance->glare_grids);
    append_vec(buf, appearance->m_glare);
    append_vec(buf, appearance->v_glare);
    append_vec(buf, appearance->exposure_ev);
    append_vec(buf, appearance->m_exp);
    append_vec(buf, appearance->v_exp);
    append_vec(buf, appearance->color_offset);
    append_vec(buf, appearance->m_col);
    append_vec(buf, appearance->v_col);
  }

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
      return make_error("Failed to create temp checkpoint: " + path_to_utf8(tmp));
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

Result<CheckpointHeaderInfo> peek_checkpoint_info(const std::filesystem::path& path) {
  std::ifstream ifs(path, std::ios::binary | std::ios::ate);
  if (!ifs) {
    return make_error("Failed to open checkpoint: " + path_to_utf8(path));
  }
  const std::streamoff sz = ifs.tellg();
  if (sz < 64) {
    return make_error("Checkpoint file too small");
  }
  const uint64_t file_size = static_cast<uint64_t>(sz);
  ifs.seekg(0, std::ios::beg);

  constexpr size_t kFixedHeaderBytes =
      sizeof(uint32_t) * 2 + sizeof(int32_t) * 2 + sizeof(float) + sizeof(uint64_t) +
      sizeof(uint8_t) + sizeof(float) * (3 + 3 + 9) + sizeof(uint32_t);
  if (file_size < kFixedHeaderBytes + sizeof(uint64_t)) {
    return make_error("Truncated checkpoint header");
  }

  std::vector<uint8_t> hdr(kFixedHeaderBytes);
  if (!ifs.read(reinterpret_cast<char*>(hdr.data()), static_cast<std::streamsize>(hdr.size()))) {
    return make_error("Failed reading checkpoint header");
  }

  size_t off = 0;
  uint32_t magic = 0, version = 0;
  int32_t iter = 0, num_sb_lobes = 0;
  float scene_scale = 1.0f;
  uint64_t splat_count = 0;
  if (!read_pod(hdr, off, hdr.size(), magic) || !read_pod(hdr, off, hdr.size(), version) ||
      !read_pod(hdr, off, hdr.size(), iter) || !read_pod(hdr, off, hdr.size(), scene_scale) ||
      !read_pod(hdr, off, hdr.size(), num_sb_lobes) || !read_pod(hdr, off, hdr.size(), splat_count)) {
    return make_error("Truncated checkpoint header");
  }
  if (magic != kCkptMagic || (version != kCkptVersionV1 && version != kCkptVersion)) {
    return make_error("Unsupported checkpoint magic or version");
  }
  if (iter < 0 || num_sb_lobes < 0) {
    return make_error("Invalid checkpoint header values");
  }

  CheckpointHeaderInfo out{};
  out.version = version;
  out.iteration = iter;
  out.splat_count = splat_count;
  out.num_sb_lobes = num_sb_lobes;
  out.scene_scale = scene_scale;

  uint8_t crop_en = 0;
  if (!read_pod(hdr, off, hdr.size(), crop_en)) return make_error("Truncated cropbox");
  out.cropbox.enabled = (crop_en != 0);
  for (float& v : out.cropbox.center) {
    if (!read_pod(hdr, off, hdr.size(), v)) return make_error("Truncated cropbox center");
  }
  for (float& v : out.cropbox.half_extent) {
    if (!read_pod(hdr, off, hdr.size(), v)) return make_error("Truncated cropbox extent");
  }
  for (float& v : out.cropbox.R_world_to_box) {
    if (!read_pod(hdr, off, hdr.size(), v)) return make_error("Truncated cropbox rot");
  }

  uint32_t cfg_len = 0;
  if (!read_pod(hdr, off, hdr.size(), cfg_len)) {
    return make_error("Truncated checkpoint config length");
  }
  constexpr uint32_t kMaxConfigBytes = 4u * 1024u * 1024u;
  const uint64_t payload_limit = file_size - sizeof(uint64_t);
  if (cfg_len > kMaxConfigBytes || static_cast<uint64_t>(kFixedHeaderBytes) + cfg_len > payload_limit) {
    return make_error("Truncated or oversized checkpoint config");
  }

  std::string cfg_json(cfg_len, '\0');
  if (cfg_len > 0 && !ifs.read(cfg_json.data(), static_cast<std::streamsize>(cfg_len))) {
    return make_error("Failed reading checkpoint config");
  }
  auto cfg_res = train_config_from_json(cfg_json);
  if (!cfg_res) {
    return std::unexpected(cfg_res.error());
  }
  out.config = *cfg_res;
  return out;
}

Result<CheckpointData> load_checkpoint(const std::filesystem::path& path,
                                       cudaStream_t stream) {
  std::ifstream ifs(path, std::ios::binary | std::ios::ate);
  if (!ifs) {
    return make_error("Failed to open checkpoint: " + path_to_utf8(path));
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
  if (magic != kCkptMagic || (version != kCkptVersionV1 && version != kCkptVersion)) {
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
  const size_t sb_dim = static_cast<size_t>(std::max(0, num_sb_lobes)) * 6u;
  std::vector<float> h_means, h_quats, h_scales, h_opac, h_sh0, h_sb;
  std::vector<uint8_t> h_free;
  if (!read_vec(buf, off, limit, n * 3, h_means) ||
      !read_vec(buf, off, limit, n * 4, h_quats) ||
      !read_vec(buf, off, limit, n * 3, h_scales) ||
      !read_vec(buf, off, limit, n, h_opac) ||
      !read_vec(buf, off, limit, n * 3, h_sh0) ||
      !read_vec(buf, off, limit, n * sb_dim, h_sb) ||
      !read_vec(buf, off, limit, n, h_free)) {
    return make_error("Truncated checkpoint splat arrays");
  }

  if (version >= kCkptVersion) {
    uint8_t state_flags = 0u;
    if (!read_pod(buf, off, limit, state_flags)) {
      return make_error("Truncated checkpoint state flags");
    }
    if ((state_flags & kCkptFlagOptimizer) != 0u) {
      out.has_optimizer_state = true;
      out.optimizer.num_sb_lobes = num_sb_lobes;
      if (!read_vec(buf, off, limit, n, out.optimizer.splat_steps) ||
          !read_vec(buf, off, limit, n * 3u, out.optimizer.m_means) ||
          !read_vec(buf, off, limit, n * 3u, out.optimizer.v_means) ||
          !read_vec(buf, off, limit, n * 4u, out.optimizer.m_quats) ||
          !read_vec(buf, off, limit, n * 4u, out.optimizer.v_quats) ||
          !read_vec(buf, off, limit, n * 3u, out.optimizer.m_scales) ||
          !read_vec(buf, off, limit, n * 3u, out.optimizer.v_scales) ||
          !read_vec(buf, off, limit, n, out.optimizer.m_opac) ||
          !read_vec(buf, off, limit, n, out.optimizer.v_opac) ||
          !read_vec(buf, off, limit, n * 3u, out.optimizer.m_sh0) ||
          !read_vec(buf, off, limit, n * 3u, out.optimizer.v_sh0) ||
          !read_vec(buf, off, limit, n * sb_dim, out.optimizer.m_sb) ||
          !read_vec(buf, off, limit, n * sb_dim, out.optimizer.v_sb)) {
        return make_error("Truncated checkpoint optimizer state");
      }
    }
    if ((state_flags & kCkptFlagAppearance) != 0u) {
      out.has_appearance_state = true;
      auto& a = out.appearance;
      if (!read_pod(buf, off, limit, a.num_frames) ||
          !read_pod(buf, off, limit, a.num_lenses) ||
          !read_pod(buf, off, limit, a.adam_step) ||
          !read_pod(buf, off, limit, a.bilat_global_step) ||
          !read_pod(buf, off, limit, a.glare_global_step) ||
          a.num_frames <= 0 || a.num_lenses <= 0) {
        return make_error("Truncated or invalid checkpoint appearance header");
      }
      const size_t nf = static_cast<size_t>(a.num_frames);
      const size_t nl = static_cast<size_t>(a.num_lenses);
      const size_t light_n = nl * AppearanceStateSnapshot::kLightGridSize;
      const size_t bilat_n = nf * AppearanceStateSnapshot::kBilatGridSliceSize;
      const size_t glare_n = nl * AppearanceStateSnapshot::kGlareGridSize;
      if (!read_vec(buf, off, limit, nf, a.frame_steps) ||
          !read_vec(buf, off, limit, nf, a.bilat_steps) ||
          !read_vec(buf, off, limit, nl, a.lens_steps) ||
          !read_vec(buf, off, limit, nl, a.glare_steps) ||
          !read_vec(buf, off, limit, light_n, a.light_grids) ||
          !read_vec(buf, off, limit, light_n, a.m_light) ||
          !read_vec(buf, off, limit, light_n, a.v_light) ||
          !read_vec(buf, off, limit, bilat_n, a.bilateral_grids) ||
          !read_vec(buf, off, limit, bilat_n, a.m_bilat) ||
          !read_vec(buf, off, limit, bilat_n, a.v_bilat) ||
          !read_vec(buf, off, limit, glare_n, a.glare_grids) ||
          !read_vec(buf, off, limit, glare_n, a.m_glare) ||
          !read_vec(buf, off, limit, glare_n, a.v_glare) ||
          !read_vec(buf, off, limit, nf, a.exposure_ev) ||
          !read_vec(buf, off, limit, nf, a.m_exp) ||
          !read_vec(buf, off, limit, nf, a.v_exp) ||
          !read_vec(buf, off, limit, nf * 3u, a.color_offset) ||
          !read_vec(buf, off, limit, nf * 3u, a.m_col) ||
          !read_vec(buf, off, limit, nf * 3u, a.v_col)) {
        return make_error("Truncated checkpoint appearance state");
      }
    }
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
