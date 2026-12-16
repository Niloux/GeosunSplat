/* Copyright (c) 2026 Geosun. All rights reserved. */
#pragma once

#include <cstdint>
#include <string>

namespace geosun::splat {

enum class MaskBand : uint8_t {
  Ignore = 0,
  Sky = 1,
  Transition = 2,
  Solid = 3,
};

struct OrientedCropBox {
  float center[3]{0.0f, 0.0f, 0.0f};
  float half_extent[3]{0.0f, 0.0f, 0.0f};
  float R_world_to_box[9]{1.0f, 0.0f, 0.0f,
                          0.0f, 1.0f, 0.0f,
                          0.0f, 0.0f, 1.0f};
  bool enabled = false;
};

struct CameraFrameMeta {
  uint32_t uid = 0;
  int32_t camera_id = 0;
  uint32_t image_id = 0;
  int width = 0;
  int height = 0;
  float fx = 0.0f;
  float fy = 0.0f;
  float cx = 0.0f;
  float cy = 0.0f;
  float dist[4]{0.0f, 0.0f, 0.0f, 0.0f};
  uint8_t model_id = 5;  // 1 = PINHOLE, 5 = OPENCV_FISHEYE
  float R_w2c[9]{1.0f, 0.0f, 0.0f,
                 0.0f, 1.0f, 0.0f,
                 0.0f, 0.0f, 1.0f};
  float t_w2c[3]{0.0f, 0.0f, 0.0f};
  bool has_rolling_shutter = false;
  bool rs_readout_rows = true;
  float rs_rot[3]{0.0f, 0.0f, 0.0f};
  float rs_trans[3]{0.0f, 0.0f, 0.0f};
  float blur_weight = 1.0f;
  float depth_min_m = 0.0f;
  float depth_max_m = 0.0f;
  std::string image_path;
  uint64_t pack_offset = 0;
  uint32_t pack_bytes = 0;
};

}  // namespace geosun::splat
