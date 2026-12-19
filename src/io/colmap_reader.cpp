/* Copyright (c) 2026 Geosun. All rights reserved. */

#include "io/colmap_reader.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>

namespace geosun::splat {

namespace {

template <typename T>
bool read_pod(std::istream& is, T& val) {
  return static_cast<bool>(is.read(reinterpret_cast<char*>(&val), sizeof(T)));
}

int colmap_model_param_count(int32_t model_id) noexcept {
  switch (model_id) {
    case 0: return 3;   // SIMPLE_PINHOLE
    case 1: return 4;   // PINHOLE
    case 2: return 4;   // SIMPLE_RADIAL
    case 3: return 5;   // RADIAL
    case 4: return 8;   // OPENCV
    case 5: return 8;   // OPENCV_FISHEYE
    case 6: return 12;  // FULL_OPENCV
    case 7: return 5;   // FOV
    case 8: return 4;   // SIMPLE_RADIAL_FISHEYE
    case 9: return 5;   // RADIAL_FISHEYE
    case 10: return 12; // THIN_PRISM_FISHEYE
    default: return -1;
  }
}

void quat_wxyz_to_rot_row_major(double qw,
                                double qx,
                                double qy,
                                double qz,
                                double R[9]) noexcept {
  const double norm = std::sqrt(qw * qw + qx * qx + qy * qy + qz * qz);
  if (norm > 0.0) {
    const double inv = 1.0 / norm;
    qw *= inv;
    qx *= inv;
    qy *= inv;
    qz *= inv;
  } else {
    qw = 1.0;
    qx = qy = qz = 0.0;
  }
  const double xx = qx * qx, yy = qy * qy, zz = qz * qz;
  const double xy = qx * qy, xz = qx * qz, yz = qy * qz;
  const double wx = qw * qx, wy = qw * qy, wz = qw * qz;

  R[0] = 1.0 - 2.0 * (yy + zz);
  R[1] = 2.0 * (xy - wz);
  R[2] = 2.0 * (xz + wy);
  R[3] = 2.0 * (xy + wz);
  R[4] = 1.0 - 2.0 * (xx + zz);
  R[5] = 2.0 * (yz - wx);
  R[6] = 2.0 * (xz - wy);
  R[7] = 2.0 * (yz + wx);
  R[8] = 1.0 - 2.0 * (xx + yy);
}

std::string normalize_rel_path(std::string s) {
  std::replace(s.begin(), s.end(), '\\', '/');
  return s;
}

std::string path_to_utf8(const std::filesystem::path& p) {
  const auto u8 = p.u8string();
  return std::string(reinterpret_cast<const char*>(u8.data()), u8.size());
}

std::filesystem::path utf8_to_path(std::string_view s) {
  return std::filesystem::path(std::u8string(reinterpret_cast<const char8_t*>(s.data()), s.size()));
}

}  // namespace

Result<std::unordered_map<int32_t, ColmapCamera>> read_colmap_cameras_bin(
    const std::filesystem::path& path) {
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs) {
    return make_error("Failed to open cameras.bin: " + path_to_utf8(path));
  }

  uint64_t num_cameras = 0;
  if (!read_pod(ifs, num_cameras)) {
    return make_error("Truncated cameras.bin header");
  }

  std::unordered_map<int32_t, ColmapCamera> cameras;
  cameras.reserve(static_cast<size_t>(num_cameras));

  for (uint64_t i = 0; i < num_cameras; ++i) {
    int32_t cam_id = 0;
    int32_t model_id = 0;
    uint64_t width = 0;
    uint64_t height = 0;
    if (!read_pod(ifs, cam_id) || !read_pod(ifs, model_id) ||
        !read_pod(ifs, width) || !read_pod(ifs, height)) {
      return make_error("Truncated camera entry in cameras.bin");
    }

    const int n_params = colmap_model_param_count(model_id);
    if (n_params < 0) {
      return make_error("Unsupported COLMAP camera model_id: " + std::to_string(model_id));
    }
    std::array<double, 16> params{};
    if (!ifs.read(reinterpret_cast<char*>(params.data()),
                  static_cast<std::streamsize>(n_params) * sizeof(double))) {
      return make_error("Truncated camera params in cameras.bin");
    }

    ColmapCamera cam;
    cam.camera_id = cam_id;
    cam.width = static_cast<int>(width);
    cam.height = static_cast<int>(height);

    if (model_id == 0) {
      cam.model_id = 1;
      cam.fx = cam.fy = params[0];
      cam.cx = params[1];
      cam.cy = params[2];
    } else if (model_id == 1) {
      cam.model_id = 1;
      cam.fx = params[0];
      cam.fy = params[1];
      cam.cx = params[2];
      cam.cy = params[3];
    } else if (model_id == 5) {
      cam.model_id = 5;
      cam.fx = params[0];
      cam.fy = params[1];
      cam.cx = params[2];
      cam.cy = params[3];
      cam.dist[0] = params[4];
      cam.dist[1] = params[5];
      cam.dist[2] = params[6];
      cam.dist[3] = params[7];
    } else {
      return make_error("Only PINHOLE(1) and OPENCV_FISHEYE(5) are supported, got model_id=" +
                        std::to_string(model_id));
    }

    cameras.emplace(cam_id, cam);
  }
  return cameras;
}

Result<std::vector<ColmapImagePose>> read_colmap_images_bin(
    const std::filesystem::path& path) {
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs) {
    return make_error("Failed to open images.bin: " + path_to_utf8(path));
  }
  std::vector<char> io_buf(1 << 20);
  ifs.rdbuf()->pubsetbuf(io_buf.data(), static_cast<std::streamsize>(io_buf.size()));

  uint64_t num_images = 0;
  if (!read_pod(ifs, num_images)) {
    return make_error("Truncated images.bin header");
  }

  std::vector<ColmapImagePose> images;
  images.reserve(static_cast<size_t>(num_images));

  for (uint64_t i = 0; i < num_images; ++i) {
    ColmapImagePose pose;
    double qw = 1.0, qx = 0.0, qy = 0.0, qz = 0.0;
    if (!read_pod(ifs, pose.image_id) ||
        !read_pod(ifs, qw) || !read_pod(ifs, qx) || !read_pod(ifs, qy) || !read_pod(ifs, qz) ||
        !read_pod(ifs, pose.t_w2c[0]) || !read_pod(ifs, pose.t_w2c[1]) ||
        !read_pod(ifs, pose.t_w2c[2]) || !read_pod(ifs, pose.camera_id)) {
      return make_error("Truncated image entry in images.bin");
    }
    quat_wxyz_to_rot_row_major(qw, qx, qy, qz, pose.R_w2c);

    char ch = '\0';
    while (ifs.get(ch)) {
      if (ch == '\0') break;
      pose.name.push_back(ch);
    }
    if (!ifs) {
      return make_error("Truncated image name in images.bin");
    }
    pose.name = normalize_rel_path(std::move(pose.name));

    uint64_t num_points2d = 0;
    if (!read_pod(ifs, num_points2d)) {
      return make_error("Truncated points2D count in images.bin");
    }
    if (num_points2d > 0) {
      const std::streamoff skip_bytes = static_cast<std::streamoff>(num_points2d * 24ULL);
      ifs.seekg(skip_bytes, std::ios::cur);
      if (!ifs) {
        return make_error("Failed seeking past points2D in images.bin");
      }
    }
    images.push_back(std::move(pose));
  }

  return images;
}

Status read_points3d_ply_27b(const std::filesystem::path& path,
                             std::vector<float>& out_xyz,
                             std::vector<uint8_t>& out_rgb) {
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs) {
    return make_error("Failed to open points3D.ply: " + path_to_utf8(path));
  }
  std::vector<char> io_buf(4 << 20);
  ifs.rdbuf()->pubsetbuf(io_buf.data(), static_cast<std::streamsize>(io_buf.size()));

  bool is_binary_le = false;
  size_t vertex_count = 0;
  bool in_vertex = false;

  struct Prop {
    std::string name;
    std::string type;
    size_t size = 0;
    size_t offset = 0;
  };
  std::vector<Prop> props;
  size_t stride = 0;

  auto prop_size = [](const std::string& t) -> size_t {
    if (t == "float" || t == "float32" || t == "int" || t == "int32" || t == "uint" ||
        t == "uint32")
      return 4;
    if (t == "double" || t == "float64") return 8;
    if (t == "uchar" || t == "uint8" || t == "char" || t == "int8") return 1;
    if (t == "short" || t == "int16" || t == "ushort" || t == "uint16") return 2;
    return 0;
  };

  std::string line;
  bool saw_end_header = false;
  while (std::getline(ifs, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line == "end_header") {
      saw_end_header = true;
      break;
    }
    std::istringstream iss(line);
    std::string tok;
    iss >> tok;
    if (tok == "format") {
      std::string fmt;
      iss >> fmt;
      if (fmt == "binary_little_endian") is_binary_le = true;
    } else if (tok == "element") {
      std::string elem;
      size_t cnt = 0;
      iss >> elem >> cnt;
      in_vertex = (elem == "vertex");
      if (in_vertex) vertex_count = cnt;
    } else if (tok == "property" && in_vertex) {
      std::string ptype, pname;
      iss >> ptype >> pname;
      const size_t sz = prop_size(ptype);
      if (sz == 0) {
        return make_error("Unsupported PLY property type: " + ptype);
      }
      props.push_back(Prop{pname, ptype, sz, stride});
      stride += sz;
    }
  }

  if (!saw_end_header || !is_binary_le) {
    return make_error("Invalid or non-binary-LE PLY header");
  }

  out_xyz.resize(vertex_count * 3);
  out_rgb.resize(vertex_count * 3);
  if (vertex_count == 0) return {};

  // Fast path for GeosunPre 27-byte layout: float x,y,z, float nx,ny,nz, uchar r,g,b.
  const bool fast_27b =
      stride == 27 && props.size() == 9 &&
      props[0].name == "x" && props[1].name == "y" && props[2].name == "z" &&
      props[0].size == 4 && props[1].size == 4 && props[2].size == 4 &&
      props[6].name == "red" && props[7].name == "green" && props[8].name == "blue" &&
      props[6].size == 1 && props[7].size == 1 && props[8].size == 1;

  constexpr size_t kChunkVerts = 65536;
  std::vector<uint8_t> chunk(kChunkVerts * stride);

  size_t done = 0;
  if (fast_27b) {
    while (done < vertex_count) {
      const size_t batch = std::min(kChunkVerts, vertex_count - done);
      if (!ifs.read(reinterpret_cast<char*>(chunk.data()),
                    static_cast<std::streamsize>(batch * 27))) {
        return make_error("Truncated 27-byte PLY payload");
      }
      for (size_t i = 0; i < batch; ++i) {
        const uint8_t* p = chunk.data() + i * 27;
        std::memcpy(&out_xyz[(done + i) * 3], p, 12);
        out_rgb[(done + i) * 3 + 0] = p[24];
        out_rgb[(done + i) * 3 + 1] = p[25];
        out_rgb[(done + i) * 3 + 2] = p[26];
      }
      done += batch;
    }
    return {};
  }

  int idx_x = -1, idx_y = -1, idx_z = -1, idx_r = -1, idx_g = -1, idx_b = -1;
  for (int i = 0; i < static_cast<int>(props.size()); ++i) {
    if (props[i].name == "x") idx_x = i;
    else if (props[i].name == "y") idx_y = i;
    else if (props[i].name == "z") idx_z = i;
    else if (props[i].name == "red") idx_r = i;
    else if (props[i].name == "green") idx_g = i;
    else if (props[i].name == "blue") idx_b = i;
  }
  if (idx_x < 0 || idx_y < 0 || idx_z < 0) {
    return make_error("PLY missing x/y/z properties");
  }

  auto read_coord = [&](const uint8_t* row, int idx) -> float {
    const auto& pr = props[idx];
    if (pr.size == 4) {
      float v = 0.0f;
      std::memcpy(&v, row + pr.offset, 4);
      return v;
    }
    double d = 0.0;
    std::memcpy(&d, row + pr.offset, 8);
    return static_cast<float>(d);
  };

  while (done < vertex_count) {
    const size_t batch = std::min(kChunkVerts, vertex_count - done);
    if (!ifs.read(reinterpret_cast<char*>(chunk.data()),
                  static_cast<std::streamsize>(batch * stride))) {
      return make_error("Truncated PLY payload");
    }
    for (size_t i = 0; i < batch; ++i) {
      const uint8_t* row = chunk.data() + i * stride;
      out_xyz[(done + i) * 3 + 0] = read_coord(row, idx_x);
      out_xyz[(done + i) * 3 + 1] = read_coord(row, idx_y);
      out_xyz[(done + i) * 3 + 2] = read_coord(row, idx_z);
      out_rgb[(done + i) * 3 + 0] = (idx_r >= 0) ? row[props[idx_r].offset] : 128;
      out_rgb[(done + i) * 3 + 1] = (idx_g >= 0) ? row[props[idx_g].offset] : 128;
      out_rgb[(done + i) * 3 + 2] = (idx_b >= 0) ? row[props[idx_b].offset] : 128;
    }
    done += batch;
  }
  return {};
}

Status read_colmap_points3d_bin(const std::filesystem::path& path,
                                std::vector<float>& out_xyz,
                                std::vector<uint8_t>& out_rgb) {
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs) {
    return make_error("Failed to open points3D.bin: " + path_to_utf8(path));
  }
  uint64_t num_pts = 0;
  if (!read_pod(ifs, num_pts)) {
    return make_error("Truncated points3D.bin header");
  }
  out_xyz.resize(num_pts * 3);
  out_rgb.resize(num_pts * 3);
  for (uint64_t i = 0; i < num_pts; ++i) {
    uint64_t pt_id = 0;
    double xyz[3]{};
    uint8_t rgb[3]{};
    double err = 0.0;
    uint64_t track_len = 0;
    if (!read_pod(ifs, pt_id) ||
        !ifs.read(reinterpret_cast<char*>(xyz), 24) ||
        !ifs.read(reinterpret_cast<char*>(rgb), 3) ||
        !read_pod(ifs, err) ||
        !read_pod(ifs, track_len)) {
      return make_error("Truncated point in points3D.bin");
    }
    out_xyz[i * 3 + 0] = static_cast<float>(xyz[0]);
    out_xyz[i * 3 + 1] = static_cast<float>(xyz[1]);
    out_xyz[i * 3 + 2] = static_cast<float>(xyz[2]);
    out_rgb[i * 3 + 0] = rgb[0];
    out_rgb[i * 3 + 1] = rgb[1];
    out_rgb[i * 3 + 2] = rgb[2];
    if (track_len > 0) {
      ifs.seekg(static_cast<std::streamoff>(track_len * 8ULL), std::ios::cur);
    }
  }
  return {};
}

Result<ColmapDataset> load_colmap_dataset(const std::filesystem::path& dataset_dir,
                                          const geosun::SceneBundle* bundle) {
  const auto sparse_dir = dataset_dir / "sparse" / "0";
  auto cams_res = read_colmap_cameras_bin(sparse_dir / "cameras.bin");
  if (!cams_res) return std::unexpected(cams_res.error());
  auto imgs_res = read_colmap_images_bin(sparse_dir / "images.bin");
  if (!imgs_res) return std::unexpected(imgs_res.error());

  ColmapDataset dataset;

  // Read points3D.ply preferentially for Gaussian initialization, and also load
  // sparse/0/points3D.bin (when present) as pure visual SfM anchors for depth calibration.
  const auto ply_path = sparse_dir / "points3D.ply";
  const auto bin_path = sparse_dir / "points3D.bin";
  if (std::filesystem::exists(ply_path)) {
    if (auto st = read_points3d_ply_27b(ply_path, dataset.points_xyz, dataset.points_rgb); !st) {
      return std::unexpected(st.error());
    }
    if (std::filesystem::exists(bin_path)) {
      std::vector<uint8_t> sfm_rgb_unused;
      if (auto st = read_colmap_points3d_bin(bin_path, dataset.sfm_points_xyz, sfm_rgb_unused);
          !st) {
        dataset.sfm_points_xyz.clear();
      }
    }
  } else {
    if (auto st = read_colmap_points3d_bin(bin_path, dataset.points_xyz, dataset.points_rgb);
        !st) {
      return std::unexpected(st.error());
    }
    dataset.sfm_points_xyz = dataset.points_xyz;
  }

  std::unordered_map<std::string, const geosun::SceneBundle::ImageRecord*> bundle_by_name;
  std::unordered_map<uint32_t, const geosun::SceneBundle::ImageRecord*> bundle_by_id;
  std::unordered_map<int32_t, const geosun::SceneBundle::CameraRecord*> bundle_cams;
  bool bundle_has_rs = false;
  bool bundle_rs_rows = true;

  if (bundle != nullptr) {
    bundle_has_rs = (bundle->flags & geosun::SceneBundle::kFlagHasRollingShutter) != 0;
    bundle_rs_rows = (bundle->flags & geosun::SceneBundle::kFlagRsReadoutRows) != 0;
    for (const auto& c : bundle->cameras) {
      bundle_cams[c.camera_id] = &c;
    }
    for (const auto& im : bundle->images) {
      bundle_by_name[normalize_rel_path(im.name)] = &im;
      bundle_by_id[im.image_id] = &im;
    }
  }

  // Sort images deterministically by image_id so frame uids match bundle ordering.
  auto poses = std::move(*imgs_res);
  std::sort(poses.begin(), poses.end(), [](const ColmapImagePose& a, const ColmapImagePose& b) {
    return a.image_id < b.image_id;
  });

  dataset.frames.reserve(poses.size());
  for (uint32_t idx = 0; idx < static_cast<uint32_t>(poses.size()); ++idx) {
    const auto& pose = poses[idx];
    auto cam_it = cams_res->find(pose.camera_id);
    if (cam_it == cams_res->end()) {
      return make_error("Image references missing camera_id=" + std::to_string(pose.camera_id));
    }
    const auto& cam = cam_it->second;

    CameraFrameMeta meta;
    meta.uid = idx;
    meta.camera_id = pose.camera_id;
    meta.image_id = pose.image_id;
    meta.width = cam.width;
    meta.height = cam.height;
    meta.fx = static_cast<float>(cam.fx);
    meta.fy = static_cast<float>(cam.fy);
    meta.cx = static_cast<float>(cam.cx);
    meta.cy = static_cast<float>(cam.cy);
    for (int k = 0; k < 4; ++k) meta.dist[k] = static_cast<float>(cam.dist[k]);
    meta.model_id = cam.model_id;
    for (int k = 0; k < 9; ++k) meta.R_w2c[k] = static_cast<float>(pose.R_w2c[k]);
    for (int k = 0; k < 3; ++k) meta.t_w2c[k] = static_cast<float>(pose.t_w2c[k]);
    meta.image_path = path_to_utf8(dataset_dir / "images" / utf8_to_path(pose.name));

    if (bundle != nullptr) {
      const geosun::SceneBundle::ImageRecord* rec = nullptr;
      if (auto it = bundle_by_id.find(pose.image_id); it != bundle_by_id.end()) {
        rec = it->second;
      } else if (auto it2 = bundle_by_name.find(pose.name); it2 != bundle_by_name.end()) {
        rec = it2->second;
      }
      if (rec != nullptr) {
        meta.blur_weight = rec->blur_weight;
        meta.depth_min_m = rec->depth_min_m;
        meta.depth_max_m = rec->depth_max_m;
        meta.pack_offset = rec->pack_offset;
        meta.pack_bytes = rec->pack_bytes;
        meta.has_rolling_shutter = bundle_has_rs;
        meta.rs_readout_rows = bundle_rs_rows;
        for (int k = 0; k < 3; ++k) {
          meta.rs_rot[k] = static_cast<float>(rec->rs_rotation[k]);
          meta.rs_trans[k] = static_cast<float>(rec->rs_translation[k]);
        }
      }
      if (auto bc = bundle_cams.find(pose.camera_id); bc != bundle_cams.end()) {
        if (bc->second->image_width > 0 && bc->second->image_height > 0) {
          meta.width = static_cast<int>(bc->second->image_width);
          meta.height = static_cast<int>(bc->second->image_height);
          meta.fx = static_cast<float>(bc->second->params[0]);
          meta.fy = static_cast<float>(bc->second->params[1]);
          meta.cx = static_cast<float>(bc->second->params[2]);
          meta.cy = static_cast<float>(bc->second->params[3]);
          for (int k = 0; k < 4; ++k) {
            meta.dist[k] = static_cast<float>(bc->second->params[4 + k]);
          }
          meta.model_id = bc->second->model_id;
        }
      }
    }

    dataset.frames.push_back(std::move(meta));
  }

  return dataset;
}

}  // namespace geosun::splat
