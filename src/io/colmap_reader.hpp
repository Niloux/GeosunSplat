/* Copyright (c) 2026 Geosun. All rights reserved. */
#pragma once

#include "base/result.hpp"
#include "io/scene_bundle.h"
#include "model/types.hpp"

#include <cstdint>
#include <filesystem>
#include <string>
#include <unordered_map>
#include <vector>

namespace geosun::splat {

struct ColmapCamera {
  int32_t camera_id = 0;
  uint8_t model_id = 5;  // 1 = PINHOLE, 5 = OPENCV_FISHEYE
  int width = 0;
  int height = 0;
  double fx = 0.0;
  double fy = 0.0;
  double cx = 0.0;
  double cy = 0.0;
  double dist[4]{0.0, 0.0, 0.0, 0.0};
};

struct ColmapImagePose {
  uint32_t image_id = 0;
  int32_t camera_id = 0;
  double R_w2c[9]{1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};
  double t_w2c[3]{0.0, 0.0, 0.0};
  std::string name;
};

struct ColmapDataset {
  std::vector<CameraFrameMeta> frames;
  std::vector<float> points_xyz;
  std::vector<uint8_t> points_rgb;
  // Pure visual SfM 3D points (x,y,z...) loaded from sparse/0/points3D.bin when available,
  // used for startup per-camera Anchored-SSI depth calibration.
  std::vector<float> sfm_points_xyz;
};

Result<std::unordered_map<int32_t, ColmapCamera>> read_colmap_cameras_bin(
    const std::filesystem::path& path);

Result<std::vector<ColmapImagePose>> read_colmap_images_bin(
    const std::filesystem::path& path);

Status read_points3d_ply_27b(const std::filesystem::path& path,
                             std::vector<float>& out_xyz,
                             std::vector<uint8_t>& out_rgb);

Status read_colmap_points3d_bin(const std::filesystem::path& path,
                                std::vector<float>& out_xyz,
                                std::vector<uint8_t>& out_rgb);

Result<ColmapDataset> load_colmap_dataset(const std::filesystem::path& dataset_dir,
                                          const geosun::SceneBundle* bundle = nullptr);

}  // namespace geosun::splat
