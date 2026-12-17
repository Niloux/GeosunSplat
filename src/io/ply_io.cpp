/* Copyright (c) 2026 Geosun. All rights reserved. */

#include "io/ply_io.hpp"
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

#include <algorithm>
#include <array>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace geosun::splat {

namespace {

Status atomic_write_binary_file(const std::filesystem::path& path,
                                const std::string& header,
                                const std::vector<uint8_t>& payload) {
  std::error_code ec;
  if (path.has_parent_path()) {
    std::filesystem::create_directories(path.parent_path(), ec);
  }
  std::filesystem::path tmp = path;
  tmp += ".tmp";

  {
    std::ofstream ofs(tmp, std::ios::binary | std::ios::trunc);
    if (!ofs) {
      return make_error("Failed to create temp PLY file: " + path_to_utf8(tmp));
    }
    ofs.write(header.data(), static_cast<std::streamsize>(header.size()));
    if (!payload.empty()) {
      ofs.write(reinterpret_cast<const char*>(payload.data()),
                static_cast<std::streamsize>(payload.size()));
    }
    ofs.flush();
    if (!ofs) {
      return make_error("Failed writing PLY payload: " + path_to_utf8(tmp));
    }
  }

#ifdef _WIN32
  if (!MoveFileExW(tmp.c_str(), path.c_str(),
                   MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
    const DWORD err = GetLastError();
    std::filesystem::remove(tmp, ec);
    return make_error("MoveFileExW failed writing PLY (err=" + std::to_string(err) + ")");
  }
#else
  std::filesystem::rename(tmp, path, ec);
  if (ec) {
    std::filesystem::remove(tmp, ec);
    return make_error("rename failed writing PLY: " + ec.message());
  }
#endif
  return {};
}

Status write_splats_payload(const std::filesystem::path& path,
                            const std::vector<float>& means,
                            const std::vector<float>& quats,
                            const std::vector<float>& log_scales,
                            const std::vector<float>& logit_opacities,
                            const std::vector<float>& sh0) {
  const size_t n = logit_opacities.size();
  std::ostringstream hdr;
  hdr << "ply\n"
      << "format binary_little_endian 1.0\n"
      << "element vertex " << n << "\n"
      << "property float x\n"
      << "property float y\n"
      << "property float z\n"
      << "property float nx\n"
      << "property float ny\n"
      << "property float nz\n"
      << "property float f_dc_0\n"
      << "property float f_dc_1\n"
      << "property float f_dc_2\n"
      << "property float opacity\n"
      << "property float scale_0\n"
      << "property float scale_1\n"
      << "property float scale_2\n"
      << "property float rot_0\n"
      << "property float rot_1\n"
      << "property float rot_2\n"
      << "property float rot_3\n"
      << "end_header\n";

  // 17 float32 properties = 68 bytes per vertex (sb_lobes stripped).
  constexpr size_t kStride = 17 * sizeof(float);
  std::vector<uint8_t> payload(n * kStride);
  for (size_t i = 0; i < n; ++i) {
    float row[17]{
        means[i * 3 + 0], means[i * 3 + 1], means[i * 3 + 2],
        0.0f, 0.0f, 0.0f,
        sh0[i * 3 + 0], sh0[i * 3 + 1], sh0[i * 3 + 2],
        logit_opacities[i],
        log_scales[i * 3 + 0], log_scales[i * 3 + 1], log_scales[i * 3 + 2],
        quats[i * 4 + 0], quats[i * 4 + 1], quats[i * 4 + 2], quats[i * 4 + 3],
    };
    std::memcpy(payload.data() + i * kStride, row, kStride);
  }
  return atomic_write_binary_file(path, hdr.str(), payload);
}

void gather_active_splats(const GaussianModel& model,
                          cudaStream_t stream,
                          std::vector<float>& out_means,
                          std::vector<float>& out_quats,
                          std::vector<float>& out_log_scales,
                          std::vector<float>& out_logit_opacities,
                          std::vector<float>& out_sh0) {
  std::vector<float> h_means, h_quats, h_scales, h_opac, h_sh0;
  std::vector<uint8_t> h_mask;
  model.means.download(h_means, stream);
  model.quats.download(h_quats, stream);
  model.log_scales.download(h_scales, stream);
  model.logit_opacities.download(h_opac, stream);
  model.sh0.download(h_sh0, stream);
  model.free_mask.download(h_mask, stream);

  const size_t n = h_opac.size();
  out_means.reserve(n * 3);
  out_quats.reserve(n * 4);
  out_log_scales.reserve(n * 3);
  out_logit_opacities.reserve(n);
  out_sh0.reserve(n * 3);

  for (size_t i = 0; i < n; ++i) {
    if (i < h_mask.size() && h_mask[i] != 0) continue;
    out_means.insert(out_means.end(), h_means.begin() + i * 3, h_means.begin() + i * 3 + 3);
    out_quats.insert(out_quats.end(), h_quats.begin() + i * 4, h_quats.begin() + i * 4 + 4);
    out_log_scales.insert(out_log_scales.end(), h_scales.begin() + i * 3,
                          h_scales.begin() + i * 3 + 3);
    out_logit_opacities.push_back(h_opac[i]);
    out_sh0.insert(out_sh0.end(), h_sh0.begin() + i * 3, h_sh0.begin() + i * 3 + 3);
  }
}

}  // namespace

Status write_splat_ply(const std::filesystem::path& path,
                       const GaussianModel& model,
                       bool strip_sb,
                       cudaStream_t stream) {
  (void)strip_sb;  // Export always strips sb_lobes into diffuse SH0 PLY.
  std::vector<float> means, quats, log_scales, logit_opacities, sh0;
  gather_active_splats(model, stream, means, quats, log_scales, logit_opacities, sh0);
  return write_splats_payload(path, means, quats, log_scales, logit_opacities, sh0);
}

Status write_splat_ply_with_background(const std::filesystem::path& path,
                                       const GaussianModel& model,
                                       const SkyboxSH& skybox,
                                       float sky_radius,
                                       int num_theta,
                                       int num_phi,
                                       cudaStream_t stream) {
  std::vector<float> means, quats, log_scales, logit_opacities, sh0;
  gather_active_splats(model, stream, means, quats, log_scales, logit_opacities, sh0);

  if (!skybox.locked_closed_black) {
    float center[3] = {0.0f, 0.0f, 0.0f};
    float auto_radius = 10.0f;
    SkyboxSH::compute_shell_bounds(means, model.scene_scale, center, auto_radius);
    const float r = (sky_radius > 0.0f) ? sky_radius : auto_radius;
    std::vector<float> bg_m, bg_q, bg_s, bg_o, bg_sh0;
    skybox.build_skybox_shell_splats(r, num_theta, num_phi, bg_m, bg_q, bg_s, bg_o, bg_sh0, center);
    means.insert(means.end(), bg_m.begin(), bg_m.end());
    quats.insert(quats.end(), bg_q.begin(), bg_q.end());
    log_scales.insert(log_scales.end(), bg_s.begin(), bg_s.end());
    logit_opacities.insert(logit_opacities.end(), bg_o.begin(), bg_o.end());
    sh0.insert(sh0.end(), bg_sh0.begin(), bg_sh0.end());
  }

  return write_splats_payload(path, means, quats, log_scales, logit_opacities, sh0);
}

Status read_splat_ply(const std::filesystem::path& path,
                      GaussianModel& out_model,
                      int num_sb_lobes,
                      cudaStream_t stream) {
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs) {
    return make_error("Failed to open PLY file: " + path_to_utf8(path));
  }

  bool is_binary_le = false;
  size_t vertex_count = 0;
  bool in_vertex = false;

  struct Prop {
    std::string name;
    size_t size = 0;
    size_t offset = 0;
    bool is_float = true;
  };
  std::vector<Prop> props;
  size_t stride = 0;

  std::string line;
  bool saw_end = false;
  while (std::getline(ifs, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line == "end_header") {
      saw_end = true;
      break;
    }
    std::istringstream iss(line);
    std::string tok;
    iss >> tok;
    if (tok == "format") {
      std::string fmt;
      iss >> fmt;
      is_binary_le = (fmt == "binary_little_endian");
    } else if (tok == "element") {
      std::string elem;
      size_t cnt = 0;
      iss >> elem >> cnt;
      in_vertex = (elem == "vertex");
      if (in_vertex) vertex_count = cnt;
    } else if (tok == "property" && in_vertex) {
      std::string ptype, pname;
      iss >> ptype >> pname;
      size_t sz = 0;
      bool is_f = true;
      if (ptype == "float" || ptype == "float32") { sz = 4; is_f = true; }
      else if (ptype == "double" || ptype == "float64") { sz = 8; is_f = false; }
      else if (ptype == "uchar" || ptype == "uint8") { sz = 1; is_f = false; }
      else if (ptype == "int" || ptype == "int32" || ptype == "uint" || ptype == "uint32") { sz = 4; is_f = false; }
      else if (ptype == "short" || ptype == "int16" || ptype == "ushort" || ptype == "uint16") { sz = 2; is_f = false; }
      else return make_error("Unsupported PLY property type: " + ptype);
      props.push_back(Prop{pname, sz, stride, is_f});
      stride += sz;
    }
  }
  if (!saw_end || !is_binary_le) {
    return make_error("Invalid or non-binary-LE PLY header");
  }

  auto find_prop = [&](const std::string& name) -> int {
    for (int i = 0; i < static_cast<int>(props.size()); ++i) {
      if (props[i].name == name) return i;
    }
    return -1;
  };

  const int ix = find_prop("x"), iy = find_prop("y"), iz = find_prop("z");
  const int if0 = find_prop("f_dc_0"), if1 = find_prop("f_dc_1"), if2 = find_prop("f_dc_2");
  const int iop = find_prop("opacity");
  const int is0 = find_prop("scale_0"), is1 = find_prop("scale_1"), is2 = find_prop("scale_2");
  const int ir0 = find_prop("rot_0"), ir1 = find_prop("rot_1"), ir2 = find_prop("rot_2"),
            ir3 = find_prop("rot_3");

  if (ix < 0 || iy < 0 || iz < 0 || if0 < 0 || if1 < 0 || if2 < 0 ||
      iop < 0 || is0 < 0 || is1 < 0 || is2 < 0 || ir0 < 0 || ir1 < 0 || ir2 < 0 || ir3 < 0) {
    return make_error("PLY missing required 3DGS properties");
  }

  std::vector<uint8_t> raw(vertex_count * stride);
  if (vertex_count > 0 &&
      !ifs.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(raw.size()))) {
    return make_error("Truncated PLY vertex buffer");
  }

  auto get_f = [&](size_t v, int p_idx) -> float {
    const auto& p = props[p_idx];
    const uint8_t* ptr = raw.data() + v * stride + p.offset;
    if (p.is_float && p.size == 4) {
      float val = 0.0f;
      std::memcpy(&val, ptr, 4);
      return val;
    }
    if (!p.is_float && p.size == 8) {
      double d = 0.0;
      std::memcpy(&d, ptr, 8);
      return static_cast<float>(d);
    }
    return 0.0f;
  };

  std::vector<float> means(vertex_count * 3);
  std::vector<float> quats(vertex_count * 4);
  std::vector<float> scales(vertex_count * 3);
  std::vector<float> opac(vertex_count);
  std::vector<float> sh0(vertex_count * 3);

  for (size_t i = 0; i < vertex_count; ++i) {
    means[i * 3 + 0] = get_f(i, ix);
    means[i * 3 + 1] = get_f(i, iy);
    means[i * 3 + 2] = get_f(i, iz);
    sh0[i * 3 + 0] = get_f(i, if0);
    sh0[i * 3 + 1] = get_f(i, if1);
    sh0[i * 3 + 2] = get_f(i, if2);
    opac[i] = get_f(i, iop);
    scales[i * 3 + 0] = get_f(i, is0);
    scales[i * 3 + 1] = get_f(i, is1);
    scales[i * 3 + 2] = get_f(i, is2);
    quats[i * 4 + 0] = get_f(i, ir0);
    quats[i * 4 + 1] = get_f(i, ir1);
    quats[i * 4 + 2] = get_f(i, ir2);
    quats[i * 4 + 3] = get_f(i, ir3);
  }

  out_model.num_sb_lobes = num_sb_lobes;
  out_model.scene_scale = GaussianModel::compute_point_cloud_scale(means);
  out_model.reserve(vertex_count, stream);
  out_model.means.upload(means, stream);
  out_model.quats.upload(quats, stream);
  out_model.log_scales.upload(scales, stream);
  out_model.logit_opacities.upload(opac, stream);
  out_model.sh0.upload(sh0, stream);
  out_model.sb_lobes.resize(vertex_count * static_cast<size_t>(num_sb_lobes) * 6, stream);
  out_model.sb_lobes.zero(stream);
  out_model.free_mask.resize(vertex_count, stream);
  out_model.free_mask.zero(stream);
  GSPLAT_CUDA_CHECK(cudaStreamSynchronize(stream));
  return {};
}

}  // namespace geosun::splat
