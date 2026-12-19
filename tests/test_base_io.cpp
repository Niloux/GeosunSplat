/* Copyright (c) 2026 Geosun. All rights reserved. */

#include "base/gpu_buffer.hpp"
#include "base/log.hpp"
#include "base/platform.hpp"
#include "base/phase_arena.hpp"
#include "base/result.hpp"
#include "base/sha256.hpp"
#include "io/checkpoint_io.hpp"
#include "io/colmap_reader.hpp"
#include "io/frame_prefetcher.hpp"
#include "io/nvjpeg_decoder.hpp"
#include "io/ply_io.hpp"
#include "io/scene_bundle.h"
#include "io/scene_policy.hpp"
#include "io/sog_io.hpp"
#include "model/gaussian_model.hpp"
#include "model/train_config.hpp"
#include "model/types.hpp"

#include <gtest/gtest.h>
#include <turbojpeg.h>
#include <zlib.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace geosun::splat {
namespace {

class TempDirGuard {
 public:
  explicit TempDirGuard(const std::filesystem::path& p) : path_(p) {
    std::error_code ec;
    std::filesystem::remove_all(path_, ec);
    std::filesystem::create_directories(path_, ec);
  }
  ~TempDirGuard() {
    std::error_code ec;
    std::filesystem::remove_all(path_, ec);
  }
  const std::filesystem::path& path() const { return path_; }

 private:
  std::filesystem::path path_;
};

template <typename T>
void append_le(std::vector<uint8_t>& buf, const T& val) {
  const size_t off = buf.size();
  buf.resize(off + sizeof(T));
  std::memcpy(buf.data() + off, &val, sizeof(T));
}

uint64_t fnv1a_64_test(const uint8_t* data, size_t len) {
  uint64_t h = 14695981039346656037ULL;
  for (size_t i = 0; i < len; ++i) {
    h ^= static_cast<uint64_t>(data[i]);
    h *= 1099511628211ULL;
  }
  return h;
}

bool write_synthetic_jpeg(const std::filesystem::path& out_path,
                          int width,
                          int height,
                          const std::vector<uint8_t>& rgb) {
  std::error_code ec;
  std::filesystem::create_directories(out_path.parent_path(), ec);
  tjhandle tj = tjInitCompress();
  if (!tj) return false;
  unsigned char* jpeg_buf = nullptr;
  unsigned long jpeg_size = 0;
  const int rc = tjCompress2(tj, rgb.data(), width, 0, height, TJPF_RGB,
                             &jpeg_buf, &jpeg_size, TJSAMP_444, 98, TJFLAG_FASTDCT);
  if (rc != 0 || !jpeg_buf) {
    tjDestroy(tj);
    return false;
  }
  std::ofstream ofs(out_path, std::ios::binary | std::ios::trunc);
  ofs.write(reinterpret_cast<const char*>(jpeg_buf), static_cast<std::streamsize>(jpeg_size));
  const bool ok = static_cast<bool>(ofs);
  tjFree(jpeg_buf);
  tjDestroy(tj);
  return ok;
}

// --- 1. Base layer tests ---

TEST(BaseLayerTest, GpuAndPinnedBufferRoundTrip) {
  GpuBuffer<float> gbuf;
  EXPECT_TRUE(gbuf.empty());
  std::vector<float> src{1.0f, 2.5f, -3.25f, 4.0f};
  gbuf.upload(src);
  EXPECT_EQ(gbuf.size(), 4u);
  EXPECT_EQ(gbuf.bytes(), 16u);

  std::vector<float> dst;
  gbuf.download(dst);
  EXPECT_EQ(dst, src);

  gbuf.zero();
  gbuf.download(dst);
  EXPECT_EQ(dst, (std::vector<float>{0.0f, 0.0f, 0.0f, 0.0f}));

  PinnedBuffer<uint16_t> pbuf;
  pbuf.resize(8);
  EXPECT_EQ(pbuf.size(), 8u);
  pbuf.data()[3] = 4242;
  EXPECT_EQ(pbuf.span()[3], 4242);
}

TEST(BaseLayerTest, PhaseArenaVmmAllocResetAndScratch) {
  PhaseArena arena(size_t{256} << 20, size_t{4} << 20);
  void* p1 = arena.allocate(1024, 256);
  ASSERT_NE(p1, nullptr);
  EXPECT_EQ(reinterpret_cast<uintptr_t>(p1) % 256u, 0u);

  // Allocate across chunk boundary (> 4 MiB).
  void* p2 = arena.allocate(size_t{6} << 20, 512);
  ASSERT_NE(p2, nullptr);
  EXPECT_EQ(reinterpret_cast<uintptr_t>(p2) % 512u, 0u);
  EXPECT_EQ(cudaMemset(p2, 0xA5, size_t{6} << 20), cudaSuccess);
  EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);

  const size_t mapped_before = arena.mapped_bytes();
  EXPECT_TRUE(arena.using_vmm());
  EXPECT_GE(mapped_before, size_t{6} << 20);
  EXPECT_GE(arena.peak_used_bytes(), size_t{6} << 20);

  arena.reset();
  EXPECT_EQ(arena.used_bytes(), 0u);
  EXPECT_EQ(arena.mapped_bytes(), mapped_before);

  auto scratch = arena.as_scratch_allocator();
  ASSERT_NE(scratch.allocate, nullptr);
  void* p3 = scratch.allocate(scratch.ctx, 1024, 256);
  EXPECT_EQ(p3, p1);
}

// --- 2. Model tests ---

TEST(TrainConfigTest, TunedDefaultsAndStrictJsonValidation) {
  TrainConfig cfg;
  EXPECT_EQ(cfg.iterations, 30000);
  EXPECT_EQ(cfg.resize_factor, 2);
  EXPECT_EQ(cfg.max_width, 3840);
  EXPECT_EQ(cfg.test_every, 8);
  EXPECT_EQ(cfg.max_cap, 3000000);
  EXPECT_EQ(cfg.sh_degree, 0);
  EXPECT_EQ(cfg.sb_lobes, 2);
  EXPECT_FLOAT_EQ(cfg.sb_params_lr, 0.0025f);
  EXPECT_EQ(cfg.sb_start_iter, 300);
  EXPECT_FLOAT_EQ(cfg.sb_color_reg, 0.15f);
  EXPECT_FLOAT_EQ(cfg.sb_chroma_reg, 0.6f);
  EXPECT_FLOAT_EQ(cfg.sb_min_beta, 0.25f);
  EXPECT_TRUE(cfg.sb_strip_on_export);
  EXPECT_TRUE(cfg.use_skybox);
  EXPECT_TRUE(cfg.use_mask);
  EXPECT_TRUE(cfg.use_depth_loss);
  EXPECT_FLOAT_EQ(cfg.depth_loss_weight, 1.0f);
  EXPECT_TRUE(cfg.use_normal_loss);
  EXPECT_FLOAT_EQ(cfg.normal_loss_weight, 0.015f);
  EXPECT_FLOAT_EQ(cfg.normal_consistency_weight, 0.0f);
  EXPECT_FLOAT_EQ(cfg.depth_distortion_weight, 0.010f);
  EXPECT_FLOAT_EQ(cfg.vis_opacity_entropy_weight, 0.90f);
  EXPECT_FLOAT_EQ(cfg.solid_flat_weight, 0.6f);
  EXPECT_TRUE(cfg.value_only_geometry_grad);
  EXPECT_FALSE(cfg.use_mip_filter);
  EXPECT_TRUE(cfg.raster_conservative_bounds);
  EXPECT_TRUE(cfg.use_exposure_correction);
  EXPECT_EQ(cfg.exposure_grid_start_iter, 200);
  EXPECT_FLOAT_EQ(cfg.lambda_dssim, 0.22f);
  EXPECT_FLOAT_EQ(cfg.gradient_loss_weight, 1.8f);
  EXPECT_FLOAT_EQ(cfg.thin_structure_weight, 0.5f);
  EXPECT_FLOAT_EQ(cfg.color_variance_weight, 0.05f);
  EXPECT_FLOAT_EQ(cfg.opacity_reg, 0.005f);
  EXPECT_FLOAT_EQ(cfg.scale_reg, 0.01f);
  EXPECT_FLOAT_EQ(cfg.erank_reg, 0.001f);
  EXPECT_FLOAT_EQ(cfg.dc_reg, 0.001f);
  EXPECT_FLOAT_EQ(cfg.means_lr, 2.17871e-5f);
  EXPECT_FLOAT_EQ(cfg.opacity_lr, 0.025f);
  EXPECT_FLOAT_EQ(cfg.scale_lr, 0.00828016f);
  EXPECT_FLOAT_EQ(cfg.quat_lr, 0.0015f);
  EXPECT_FLOAT_EQ(cfg.max_screen_share, 0.08f);
  EXPECT_EQ(cfg.refine_every, 163);
  EXPECT_EQ(cfg.stop_refine, 28500);
  EXPECT_EQ(cfg.grow_until_iter, 27500);
  EXPECT_EQ(cfg.morton_reorder_interval, 1000);
  EXPECT_TRUE(cfg.crop_to_cropbox);
  EXPECT_FLOAT_EQ(cfg.cropbox_loss_weight, 0.05f);
  EXPECT_FLOAT_EQ(cfg.cropbox_lr_scale, 0.1f);
  EXPECT_FLOAT_EQ(cfg.cropbox_growth_inside, 0.95f);

  // Verify deprecated/dead parameters are absent from specs and rejected by JSON parser.
  for (const auto& s : train_config_specs()) {
    EXPECT_NE(s.name, "calibration_correction");
    EXPECT_NE(s.name, "color_variance_warmup");
    EXPECT_NE(s.name, "depth_normal_weight");
    EXPECT_NE(s.name, "solid_opacity_entropy_weight");
    EXPECT_NE(s.name, "raster_tile_ray_sort");
  }

  cfg.iterations = 12345;
  cfg.depth_loss_weight = 1.25f;
  cfg.use_skybox = false;
  cfg.use_mip_filter = true;
  cfg.raster_conservative_bounds = false;
  const std::string json = train_config_to_json(cfg);
  auto parsed = train_config_from_json(json);
  ASSERT_TRUE(parsed.has_value()) << parsed.error();
  EXPECT_EQ(*parsed, cfg);

  EXPECT_FALSE(train_config_from_json(R"({"calibration_correction": true})").has_value());
  EXPECT_TRUE(train_config_from_json(R"({"color_variance_weight": 0.05})").has_value());
  EXPECT_FALSE(train_config_from_json(R"({"color_variance_warmup": 1500})").has_value());
  EXPECT_FALSE(train_config_from_json(R"({"unknown_key": 1})").has_value());
  EXPECT_FALSE(train_config_from_json(R"({"iterations": 12.5})").has_value());
  EXPECT_FALSE(train_config_from_json(R"({"max_screen_share": 1.5})").has_value());
  EXPECT_FALSE(train_config_from_json(R"({"sh_degree": 1})").has_value());
  EXPECT_FALSE(train_config_from_json(R"({"raster_tile_ray_sort": true})").has_value());

  TrainConfig cli_cfg;
  EXPECT_TRUE(apply_train_config_cli_arg(cli_cfg, "--iterations", "20000").has_value());
  EXPECT_EQ(cli_cfg.iterations, 20000);
  EXPECT_FALSE(apply_train_config_cli_arg(cli_cfg, "--calibration-correction", "true").has_value());
}

TEST(GaussianModelTest, InitFromPointsCompactAndSkyboxSH) {
  std::vector<float> xyz;
  std::vector<uint8_t> rgb;
  for (int z = 0; z < 4; ++z) {
    for (int y = 0; y < 4; ++y) {
      for (int x = 0; x < 4; ++x) {
        xyz.push_back(static_cast<float>(x) * 0.5f);
        xyz.push_back(static_cast<float>(y) * 0.5f);
        xyz.push_back(static_cast<float>(z) * 0.5f);
        rgb.push_back(200);
        rgb.push_back(120);
        rgb.push_back(60);
      }
    }
  }

  GaussianModel model;
  model.init_from_points(xyz, rgb, 2, 0.2f);
  EXPECT_EQ(model.count(), 64u);
  EXPECT_EQ(model.active_count(), 64u);
  EXPECT_GT(model.scene_scale, 0.5f);

  std::vector<float> h_scales;
  model.log_scales.download(h_scales);
  // Initial scale follows v1.2.4 initial_scales.cu: clamp(0.25*(d0+d1), 1e-3, 0.1*median_size).
  // Here 4x4x4 grid of 0.5m spacing has central-80% median_size = 1.5m -> upper clamp = 0.15m.
  EXPECT_NEAR(std::exp(h_scales[0]), 0.15f, 1e-3f);

  // Mark half as deleted and compact.
  std::vector<uint8_t> h_mask(64, 0);
  for (size_t i = 0; i < 64; i += 2) h_mask[i] = 1;
  model.free_mask.upload(h_mask);
  EXPECT_EQ(model.active_count(), 32u);
  model.compact_deleted();
  EXPECT_EQ(model.count(), 32u);
  EXPECT_EQ(model.active_count(), 32u);

  // SkyboxSH closed black & active skybox gradient step.
  SkyboxSH sky_black;
  sky_black.init(true);
  CameraFrameMeta cam;
  cam.width = 16;
  cam.height = 12;
  cam.fx = cam.fy = 10.0f;
  cam.cx = 8.0f;
  cam.cy = 6.0f;
  cam.model_id = 1;
  GpuBuffer<float> d_bg;
  d_bg.resize(3 * 16 * 12);
  sky_black.render_camera_bg(cam, d_bg.data());
  std::vector<float> h_bg;
  d_bg.download(h_bg);
  for (float v : h_bg) EXPECT_FLOAT_EQ(v, 0.0f);

  SkyboxSH sky;
  sky.init(false);
  sky.render_camera_bg(cam, d_bg.data());
  GpuBuffer<float> d_vbg;
  std::vector<float> h_vbg(3 * 16 * 12, -0.01f);
  d_vbg.upload(h_vbg);
  sky.zero_grad();
  sky.accumulate_grad(cam, d_vbg.data());
  sky.step_adam(0.05f);
  std::vector<float> h_c;
  sky.coeffs.download(h_c);
  EXPECT_GT(h_c[0], 0.0f);

  std::vector<float> sm, sq, ss, so, sc;
  sky.build_skybox_shell_splats(50.0f, 8, 16, sm, sq, ss, so, sc);
  EXPECT_EQ(so.size(), 128u);
}

// --- 3. nvJPEG Chinese path + half-res GPU downscale test ---

TEST(NvJpegDecoderTest, ChineseUnicodePathGpuDecodeAndHalfResDownscale) {
  const auto base_dir = std::filesystem::temp_directory_path() / "geosun_test_nvjpeg";
  TempDirGuard guard(base_dir);
  const auto cn_dir = base_dir / std::filesystem::path(u8"测试中文路径_nvjpeg");
  const auto jpg_path = cn_dir / std::filesystem::path(u8"测试图像_01.jpg");

  constexpr int kW = 320;
  constexpr int kH = 240;
  std::vector<uint8_t> rgb(static_cast<size_t>(kW) * kH * 3);
  for (int y = 0; y < kH; ++y) {
    for (int x = 0; x < kW; ++x) {
      const size_t idx = (static_cast<size_t>(y) * kW + x) * 3;
      rgb[idx + 0] = static_cast<uint8_t>((x * 255) / (kW - 1));
      rgb[idx + 1] = static_cast<uint8_t>((y * 255) / (kH - 1));
      rgb[idx + 2] = 128;
    }
  }
  ASSERT_TRUE(write_synthetic_jpeg(jpg_path, kW, kH, rgb));

  NvJpegDecoder decoder;
  auto res = decoder.decode_file(jpg_path, 2, 3840);
  ASSERT_TRUE(res.has_value()) << res.error();
  EXPECT_TRUE(res->used_nvjpeg) << "Expected hardware/GPU nvJPEG decode rather than CPU fallback";
  EXPECT_EQ(res->src_width, kW);
  EXPECT_EQ(res->src_height, kH);
  EXPECT_EQ(res->width, kW / 2);
  EXPECT_EQ(res->height, kH / 2);

  std::vector<float> h_chw;
  res->rgb_chw.download(h_chw);
  const size_t plane = static_cast<size_t>(res->width) * res->height;
  ASSERT_EQ(h_chw.size(), plane * 3);

  // Spot check center pixel (x=80, y=60 in half-res -> ~0.5, 0.5, 0.5).
  const size_t mid = static_cast<size_t>(60) * res->width + 80;
  EXPECT_NEAR(h_chw[0 * plane + mid], 0.5f, 0.03f);
  EXPECT_NEAR(h_chw[1 * plane + mid], 0.5f, 0.03f);
  EXPECT_NEAR(h_chw[2 * plane + mid], 128.0f / 255.0f, 0.03f);
}

// --- 4. SceneBundle v3 + supervision.pack v1 + 2-bit MaskBand GPU priority downsampler ---

TEST(SupervisionPackAndSceneBundleTest, RoundTripAndMaskPriorityDownsample) {
  const auto root = std::filesystem::temp_directory_path() / "geosun_test_bundle";
  TempDirGuard guard(root);
  std::filesystem::create_directories(root / "images" / "L");
  std::filesystem::create_directories(root / "sparse" / "0");

  // 1. Write synthetic JPEG at 8x8.
  constexpr int kImgW = 8;
  constexpr int kImgH = 8;
  std::vector<uint8_t> rgb(kImgW * kImgH * 3, 200);
  const auto img_file = root / "images" / "L" / std::filesystem::path(u8"帧_001.JPG");
  ASSERT_TRUE(write_synthetic_jpeg(img_file, kImgW, kImgH, rgb));

  // 2. Build 8x8 2-bit MaskBand testing the layered 2x2 downsampling policy:
  //    Any Ignore(0) -> Ignore(0)
  //    Mixed Sky(1) + Solid(3) (+ optional Transition) -> Ignore(0)
  //    Mixed Sky(1) + Transition(2) (no Solid) -> Transition(2)
  //    Pure Sky(1) -> Sky(1)
  //    Transition(2) (pure or with Solid) -> Transition(2)
  //    Pure Solid(3) -> Solid(3)
  // Block (0,0): {Ignore(0), Sky(1), Solid(3), Transition(2)} -> Ignore(0)
  // Block (1,0): {Sky(1), Solid(3), Transition(2), Transition(2)} -> Ignore(0)
  // Block (2,0): {Solid(3), Solid(3), Solid(3), Solid(3)} -> Solid(3)
  // Block (3,0): {Sky(1), Sky(1), Sky(1), Sky(1)} -> Sky(1)
  // Block (0,1): {Solid(3), Transition(2), Transition(2), Transition(2)} -> Transition(2)
  // Block (1,1): {Transition(2), Transition(2), Transition(2), Transition(2)} -> Transition(2)
  // Block (2,1): {Sky(1), Transition(2), Transition(2), Transition(2)} -> Transition(2)
  // Block (3,1): {Sky(1), Solid(3), Solid(3), Solid(3)} -> Ignore(0)
  std::vector<uint8_t> mask_full(kImgW * kImgH, 2);  // default Transition(2)
  auto set_px = [&](int x, int y, uint8_t b) { mask_full[y * kImgW + x] = b; };
  // Block (0,0)
  set_px(0, 0, 0); set_px(1, 0, 1); set_px(0, 1, 3); set_px(1, 1, 2);
  // Block (1,0): Sky + Solid + Transition -> Ignore
  set_px(2, 0, 1); set_px(3, 0, 3); set_px(2, 1, 2); set_px(3, 1, 2);
  // Block (2,0): Pure Solid -> Solid
  set_px(4, 0, 3); set_px(5, 0, 3); set_px(4, 1, 3); set_px(5, 1, 3);
  // Block (3,0): Pure Sky -> Sky
  set_px(6, 0, 1); set_px(7, 0, 1); set_px(6, 1, 1); set_px(7, 1, 1);
  // Block (0,1): Solid + Transition -> Transition
  set_px(0, 2, 3); set_px(1, 2, 2); set_px(0, 3, 2); set_px(1, 3, 2);
  // Block (2,1): Sky + Transition (thin wire against sky) -> Transition
  set_px(4, 2, 1); set_px(5, 2, 2); set_px(4, 3, 2); set_px(5, 3, 2);
  // Block (3,1): Sky + Solid (roofline edge) -> Ignore
  set_px(6, 2, 1); set_px(7, 2, 3); set_px(6, 3, 3); set_px(7, 3, 3);

  const size_t mask_packed_bytes = (mask_full.size() + 3) / 4;
  std::vector<uint8_t> mask_packed(mask_packed_bytes, 0);
  for (size_t i = 0; i < mask_full.size(); ++i) {
    mask_packed[i >> 2] |= static_cast<uint8_t>((mask_full[i] & 0x3u) << ((i & 3u) * 2u));
  }

  // Supervision 4x4 depth_u16 & normal_oct16
  constexpr int kSupW = 4;
  constexpr int kSupH = 4;
  std::vector<uint16_t> depth_u16(kSupW * kSupH);
  std::vector<uint16_t> normal_oct16(kSupW * kSupH);
  for (int i = 0; i < kSupW * kSupH; ++i) {
    depth_u16[i] = static_cast<uint16_t>(1500 + i * 300);
    normal_oct16[i] = static_cast<uint16_t>((128 + i) | ((120 - i) << 8));
  }

  // Pack uncompressed buffer: mask_packed + byte-shuffled depth + byte-shuffled normal.
  std::vector<uint8_t> uncomp;
  uncomp.insert(uncomp.end(), mask_packed.begin(), mask_packed.end());
  for (uint16_t v : depth_u16) uncomp.push_back(static_cast<uint8_t>(v & 0xFFu));
  for (uint16_t v : depth_u16) uncomp.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
  for (uint16_t v : normal_oct16) uncomp.push_back(static_cast<uint8_t>(v & 0xFFu));
  for (uint16_t v : normal_oct16) uncomp.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));

  uLongf comp_bound = compressBound(static_cast<uLong>(uncomp.size()));
  std::vector<uint8_t> comp(comp_bound);
  ASSERT_EQ(compress2(comp.data(), &comp_bound, uncomp.data(),
                      static_cast<uLong>(uncomp.size()), Z_BEST_SPEED),
            Z_OK);
  comp.resize(comp_bound);

  // Build supervision.pack v1
  std::vector<uint8_t> pack_bytes;
  append_le<uint32_t>(pack_bytes, 0x4B505347u);  // "GSPK"
  append_le<uint32_t>(pack_bytes, 1u);
  append_le<uint32_t>(pack_bytes, 1u);
  append_le<uint32_t>(pack_bytes, 0u);

  const uint64_t chunk_offset = pack_bytes.size();
  const uint32_t chunk_bytes = static_cast<uint32_t>(28 + comp.size());
  append_le<uint32_t>(pack_bytes, 0x4B435347u);  // "GSCK"
  append_le<uint32_t>(pack_bytes, 1u);           // image_id
  append_le<uint16_t>(pack_bytes, kImgW);
  append_le<uint16_t>(pack_bytes, kImgH);
  append_le<uint16_t>(pack_bytes, kSupW);
  append_le<uint16_t>(pack_bytes, kSupH);
  pack_bytes.push_back(0x07u);                   // channels: mask + depth + normal
  pack_bytes.push_back(0x01u);                   // codec: byte_shuffle_zlib_lvl1
  append_le<uint16_t>(pack_bytes, 0u);
  append_le<uint32_t>(pack_bytes, static_cast<uint32_t>(uncomp.size()));
  append_le<uint32_t>(pack_bytes, static_cast<uint32_t>(comp.size()));
  pack_bytes.insert(pack_bytes.end(), comp.begin(), comp.end());

  append_le<uint32_t>(pack_bytes, 1u);
  append_le<uint32_t>(pack_bytes, 0x45505347u);  // "GSPE"
  const uint64_t pack_hash = fnv1a_64_test(pack_bytes.data(), pack_bytes.size());
  append_le<uint64_t>(pack_bytes, pack_hash);

  const auto pack_path = root / "supervision.pack";
  {
    std::ofstream ofs(pack_path, std::ios::binary);
    ofs.write(reinterpret_cast<const char*>(pack_bytes.data()),
              static_cast<std::streamsize>(pack_bytes.size()));
  }

  // 3. Write COLMAP cameras.bin, images.bin, points3D.ply (27B).
  {
    std::vector<uint8_t> cams;
    append_le<uint64_t>(cams, 1ULL);
    append_le<int32_t>(cams, 1);
    append_le<int32_t>(cams, 5);  // OPENCV_FISHEYE
    append_le<uint64_t>(cams, kImgW);
    append_le<uint64_t>(cams, kImgH);
    const double params[8]{4.0, 4.0, 4.0, 4.0, 0.0, 0.0, 0.0, 0.0};
    for (double p : params) append_le<double>(cams, p);
    std::ofstream ofs(root / "sparse" / "0" / "cameras.bin", std::ios::binary);
    ofs.write(reinterpret_cast<const char*>(cams.data()), static_cast<std::streamsize>(cams.size()));
  }
  {
    std::vector<uint8_t> imgs;
    append_le<uint64_t>(imgs, 1ULL);
    append_le<uint32_t>(imgs, 1u);
    const double q[4]{1.0, 0.0, 0.0, 0.0};
    const double t[3]{0.0, 0.0, 0.0};
    for (double v : q) append_le<double>(imgs, v);
    for (double v : t) append_le<double>(imgs, v);
    append_le<int32_t>(imgs, 1);
    const std::string rel = reinterpret_cast<const char*>(u8"L/帧_001.JPG");
    imgs.insert(imgs.end(), rel.begin(), rel.end());
    imgs.push_back('\0');
    append_le<uint64_t>(imgs, 0ULL);
    std::ofstream ofs(root / "sparse" / "0" / "images.bin", std::ios::binary);
    ofs.write(reinterpret_cast<const char*>(imgs.data()), static_cast<std::streamsize>(imgs.size()));
  }
  {
    std::ofstream ofs(root / "sparse" / "0" / "points3D.ply", std::ios::binary);
    ofs << "ply\nformat binary_little_endian 1.0\nelement vertex 2\n"
        << "property float x\nproperty float y\nproperty float z\n"
        << "property float nx\nproperty float ny\nproperty float nz\n"
        << "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n";
    struct Pt27 { float x, y, z, nx, ny, nz; uint8_t r, g, b; };
    static_assert(sizeof(Pt27) == 28 || true);
    uint8_t row[27]{};
    float xyz0[3]{0.0f, 0.0f, 1.0f};
    std::memcpy(row, xyz0, 12);
    row[24] = 255; row[25] = 10; row[26] = 20;
    ofs.write(reinterpret_cast<const char*>(row), 27);
    float xyz1[3]{1.0f, 0.0f, 1.0f};
    std::memcpy(row, xyz1, 12);
    row[24] = 10; row[25] = 255; row[26] = 30;
    ofs.write(reinterpret_cast<const char*>(row), 27);
  }
  {
    std::vector<uint8_t> pts;
    append_le<uint64_t>(pts, 1ULL);
    append_le<uint64_t>(pts, 42ULL);
    append_le<double>(pts, 0.5);
    append_le<double>(pts, -0.25);
    append_le<double>(pts, 2.0);
    pts.push_back(120u);
    pts.push_back(130u);
    pts.push_back(140u);
    append_le<double>(pts, 0.4);
    append_le<uint64_t>(pts, 0ULL);
    std::ofstream ofs(root / "sparse" / "0" / "points3D.bin", std::ios::binary);
    ofs.write(reinterpret_cast<const char*>(pts.data()), static_cast<std::streamsize>(pts.size()));
  }

  // 4. Write SceneBundle v4 (scene.dat)
  geosun::SceneBundle sb;
  sb.flags = geosun::SceneBundle::kFlagHasCropbox |
             geosun::SceneBundle::kFlagHasCropboxRotation |
             geosun::SceneBundle::kFlagHasMasks |
             geosun::SceneBundle::kFlagHasDepths |
             geosun::SceneBundle::kFlagHasNormals |
             geosun::SceneBundle::kFlagHasSupervision |
             geosun::SceneBundle::kFlagHasSolidMaskBand |
             geosun::SceneBundle::kFlagHasSupervisionPack |
             geosun::SceneBundle::kFlagNormalsOct16 |
             geosun::SceneBundle::kFlagMasksBand2Bit |
             geosun::SceneBundle::kFlagAnchoredMonoDepth;
  sb.registered_images = 1;
  sb.selected_images = 1;
  sb.init_point_count = 2;
  sb.geom_point_count = 200000;
  sb.cropbox = {-5.0, -5.0, -2.0, 5.0, 5.0, 6.0};
  sb.cropbox_rotation = {0.0, 0.0, 30.0};

  geosun::SceneBundle::CameraRecord crec;
  crec.camera_id = 1;
  crec.model_id = 5;
  crec.image_width = kImgW;
  crec.image_height = kImgH;
  crec.sup_width = kSupW;
  crec.sup_height = kSupH;
  crec.params = {4.0, 4.0, 4.0, 4.0, 0.0, 0.0, 0.0, 0.0};
  sb.cameras.push_back(crec);

  geosun::SceneBundle::ImageRecord irec;
  irec.name = reinterpret_cast<const char*>(u8"L/帧_001.JPG");
  irec.camera_id = 1;
  irec.image_id = 1;
  irec.blur_weight = 0.85f;
  irec.depth_min_m = 0.5f;
  irec.depth_max_m = 25.0f;
  irec.pack_offset = chunk_offset;
  irec.pack_bytes = chunk_bytes;
  sb.images.push_back(irec);

  geosun::WriteSceneBundle(root / "scene.dat", sb);

  std::string sb_err;
  geosun::SceneBundle sb_read;
  ASSERT_TRUE(geosun::TryReadSceneBundle(root / "scene.dat", sb_read, sb_err)) << sb_err;
  EXPECT_EQ(sb_read.flags, sb.flags);
  EXPECT_EQ(sb_read.images.size(), 1u);
  EXPECT_EQ(sb_read.images[0].pack_offset, chunk_offset);
  EXPECT_EQ(sb_read.images[0].pack_bytes, chunk_bytes);

  // 5. Scene policy + COLMAP load + FramePrefetcher round-trip
  auto policy = derive_scene_policy_from_device(sb_read, TrainConfig{});
  ASSERT_TRUE(policy.has_value()) << policy.error();
  EXPECT_TRUE(policy->cropbox.enabled);
  EXPECT_FALSE(policy->locked_closed_black);
  EXPECT_TRUE(policy->has_supervision);

  auto colmap = load_colmap_dataset(root, &sb_read);
  ASSERT_TRUE(colmap.has_value()) << colmap.error();
  ASSERT_EQ(colmap->frames.size(), 1u);
  EXPECT_EQ(colmap->points_xyz.size(), 6u);
  ASSERT_EQ(colmap->sfm_points_xyz.size(), 3u);
  EXPECT_FLOAT_EQ(colmap->sfm_points_xyz[0], 0.5f);
  EXPECT_FLOAT_EQ(colmap->sfm_points_xyz[1], -0.25f);
  EXPECT_FLOAT_EQ(colmap->sfm_points_xyz[2], 2.0f);
  EXPECT_FLOAT_EQ(colmap->frames[0].blur_weight, 0.85f);
  EXPECT_FLOAT_EQ(colmap->frames[0].depth_min_m, 0.5f);
  EXPECT_FLOAT_EQ(colmap->frames[0].depth_max_m, 25.0f);

  FramePrefetcher prefetcher;
  PrefetcherOptions opts;
  opts.resize_factor = 2;
  opts.num_workers = 2;
  opts.ring_slots = 2;
  ASSERT_TRUE(prefetcher.open(colmap->frames, pack_path, opts).has_value());
  uint32_t sched[1]{0};
  prefetcher.enqueue_schedule(sched);

  auto batch_res = prefetcher.next_frame_result();
  ASSERT_TRUE(batch_res.has_value()) << batch_res.error();
  const FrameBatchGpu& batch = *batch_res;
  EXPECT_EQ(batch.width, 4);
  EXPECT_EQ(batch.height, 4);
  EXPECT_EQ(batch.sup_w, 4);
  EXPECT_EQ(batch.sup_h, 4);
  ASSERT_NE(batch.mask_band, nullptr);
  ASSERT_NE(batch.depth_u16, nullptr);
  ASSERT_NE(batch.normal_oct16, nullptr);

  // Verify 2-bit MaskBand layered GPU downsampler output on 4x4 grid!
  std::vector<uint8_t> got_mask(16);
  EXPECT_EQ(cudaMemcpy(got_mask.data(), batch.mask_band, 16, cudaMemcpyDeviceToHost), cudaSuccess);
  EXPECT_EQ(got_mask[0 * 4 + 0], static_cast<uint8_t>(MaskBand::Ignore));
  EXPECT_EQ(got_mask[0 * 4 + 1], static_cast<uint8_t>(MaskBand::Ignore));
  EXPECT_EQ(got_mask[0 * 4 + 2], static_cast<uint8_t>(MaskBand::Solid));
  EXPECT_EQ(got_mask[0 * 4 + 3], static_cast<uint8_t>(MaskBand::Sky));
  EXPECT_EQ(got_mask[1 * 4 + 0], static_cast<uint8_t>(MaskBand::Transition));
  EXPECT_EQ(got_mask[1 * 4 + 1], static_cast<uint8_t>(MaskBand::Transition));
  EXPECT_EQ(got_mask[1 * 4 + 2], static_cast<uint8_t>(MaskBand::Transition));
  EXPECT_EQ(got_mask[1 * 4 + 3], static_cast<uint8_t>(MaskBand::Ignore));

  // Verify depth & normal unshuffle round-trip bit-for-bit.
  std::vector<uint16_t> got_depth(16), got_normal(16);
  EXPECT_EQ(cudaMemcpy(got_depth.data(), batch.depth_u16, 32, cudaMemcpyDeviceToHost), cudaSuccess);
  EXPECT_EQ(cudaMemcpy(got_normal.data(), batch.normal_oct16, 32, cudaMemcpyDeviceToHost), cudaSuccess);
  EXPECT_EQ(got_depth, depth_u16);
  EXPECT_EQ(got_normal, normal_oct16);
  const size_t first_epoch_cache_bytes = prefetcher.cached_jpeg_bytes();
  EXPECT_GT(first_epoch_cache_bytes, 0u);

  // Epoch 2 hit against DecodedPackCpu RAM cache: must reproduce identical outputs without cache growth.
  prefetcher.enqueue_schedule(sched);
  auto batch_res2 = prefetcher.next_frame_result();
  ASSERT_TRUE(batch_res2.has_value()) << batch_res2.error();
  std::vector<uint16_t> got_depth2(16), got_normal2(16);
  EXPECT_EQ(cudaMemcpy(got_depth2.data(), batch_res2->depth_u16, 32, cudaMemcpyDeviceToHost), cudaSuccess);
  EXPECT_EQ(cudaMemcpy(got_normal2.data(), batch_res2->normal_oct16, 32, cudaMemcpyDeviceToHost), cudaSuccess);
  EXPECT_EQ(got_depth2, depth_u16);
  EXPECT_EQ(got_normal2, normal_oct16);
  EXPECT_EQ(prefetcher.cached_jpeg_bytes(), first_epoch_cache_bytes);

  // Declaring a missing supervision.pack must fail fast instead of silently dropping supervision.
  FramePrefetcher missing_pack_pf;
  std::string missing_err;
  EXPECT_FALSE(missing_pack_pf.init(colmap->frames, root / "missing_supervision.pack", opts, missing_err));
  EXPECT_NE(missing_err.find("Required supervision pack not found"), std::string::npos);
}

TEST(SceneBundleV4ContractTest, SparseObservedDepthAndDecoupledNormalsVerifyCleanly) {
  const auto root = std::filesystem::temp_directory_path() / "geosun_test_bundle_v4_contract";
  TempDirGuard guard(root);

  EXPECT_EQ(geosun::SceneBundle::kVersion, 4u);

  constexpr uint16_t kW = 4;
  constexpr uint16_t kH = 4;
  const std::vector<uint8_t> mask_u8(kW * kH, 255u);
  std::vector<uint16_t> sparse_depth(kW * kH, 0u);
  sparse_depth[5] = 20000u;  // single sparse LAS/SfM pixel surrounded by 0 holes
  std::vector<uint16_t> dense_normal(kW * kH, geosun::EncodeOct16Normal(0.0f, 0.0f, -1.0f));
  std::vector<uint16_t> zero_depth(kW * kH, 0u);

  const auto pack_path = root / "supervision.pack";
  geosun::SceneBundle sb{};
  sb.flags = geosun::SceneBundle::kFlagHasMasks |
             geosun::SceneBundle::kFlagHasDepths |
             geosun::SceneBundle::kFlagHasNormals |
             geosun::SceneBundle::kFlagHasSupervision |
             geosun::SceneBundle::kFlagHasSupervisionPack |
             geosun::SceneBundle::kFlagNormalsOct16 |
             geosun::SceneBundle::kFlagMasksBand2Bit |
             geosun::SceneBundle::kFlagAnchoredMonoDepth;
  sb.registered_images = 2;
  sb.selected_images = 2;
  geosun::SceneBundle::CameraRecord cam{};
  cam.camera_id = 1;
  cam.model_id = geosun::SceneBundle::kModelOpenCvFisheye;
  cam.image_width = kW;
  cam.image_height = kH;
  cam.sup_width = kW;
  cam.sup_height = kH;
  cam.params = {4.0, 4.0, 2.0, 2.0, 0.0, 0.0, 0.0, 0.0};
  sb.cameras.push_back(cam);

  {
    geosun::SupervisionPackWriter writer(pack_path, 2);
    geosun::SupervisionChunkData c0{};
    c0.image_id = 1;
    c0.mask_w = kW; c0.mask_h = kH; c0.sup_w = kW; c0.sup_h = kH;
    c0.channels = geosun::kPackChannelMask | geosun::kPackChannelDepth | geosun::kPackChannelNormal;
    c0.mask_packed = geosun::PackMaskBands2Bit(mask_u8.data(), mask_u8.size(), false);
    c0.depth_u16 = sparse_depth;
    c0.normal_oct16 = dense_normal;
    auto b0 = geosun::EncodeSupervisionChunk(c0, geosun::kPackCodecByteShuffleZlib1);

    geosun::SceneBundle::ImageRecord r0{};
    r0.name = "L/0001.JPG"; r0.camera_id = 1; r0.image_id = 1;
    r0.depth_min_m = 1.0f; r0.depth_max_m = 10.0f;
    writer.WriteChunkBytes(b0.data(), b0.size(), r0.pack_offset, r0.pack_bytes);
    sb.images.push_back(r0);

    geosun::SupervisionChunkData c1 = c0;
    c1.image_id = 2;
    c1.depth_u16 = zero_depth;
    auto b1 = geosun::EncodeSupervisionChunk(c1, geosun::kPackCodecByteShuffleZlib1);
    geosun::SceneBundle::ImageRecord r1{};
    r1.name = "L/0002.JPG"; r1.camera_id = 1; r1.image_id = 2;
    r1.depth_min_m = 0.0f; r1.depth_max_m = 0.0f;
    writer.WriteChunkBytes(b1.data(), b1.size(), r1.pack_offset, r1.pack_bytes);
    sb.images.push_back(r1);
    writer.Finalize();
  }

  const auto bundle_path = root / "scene.dat";
  geosun::WriteSceneBundle(bundle_path, sb);
  std::string err;
  geosun::SupervisionPackStats stats{};
  EXPECT_TRUE(geosun::TryVerifySupervisionPack(pack_path, sb, &stats, err)) << err;
  EXPECT_EQ(stats.total_depth_pixels, 1u);
  EXPECT_EQ(stats.total_normal_pixels, 32u);
  EXPECT_EQ(stats.image_depth_pixels[1], 0u);
  EXPECT_EQ(stats.image_normal_pixels[1], 16u);

  // Non-zero depth range on a 0-depth frame must fail verification.
  sb.images[1].depth_max_m = 5.0f;
  EXPECT_FALSE(geosun::TryVerifySupervisionPack(pack_path, sb, nullptr, err));
  sb.images[1].depth_max_m = 0.0f;

  // Negative depth_min_m on a depth-bearing frame must fail verification.
  sb.images[0].depth_min_m = -0.5f;
  EXPECT_FALSE(geosun::TryVerifySupervisionPack(pack_path, sb, nullptr, err));
  sb.images[0].depth_min_m = 1.0f;

  // Pack with zero total valid depth pixels must fail even when out_stats == nullptr.
  {
    const auto zero_pack = root / "zero_depth.pack";
    geosun::SceneBundle sb_zero = sb;
    sb_zero.images.resize(1);
    sb_zero.registered_images = 1;
    sb_zero.selected_images = 1;
    geosun::SupervisionPackWriter zw(zero_pack, 1);
    geosun::SupervisionChunkData cz{};
    cz.image_id = 1; cz.mask_w = kW; cz.mask_h = kH; cz.sup_w = kW; cz.sup_h = kH;
    cz.channels = geosun::kPackChannelMask | geosun::kPackChannelDepth | geosun::kPackChannelNormal;
    cz.mask_packed = geosun::PackMaskBands2Bit(mask_u8.data(), mask_u8.size(), false);
    cz.depth_u16 = zero_depth;
    cz.normal_oct16 = dense_normal;
    auto bz = geosun::EncodeSupervisionChunk(cz, geosun::kPackCodecByteShuffleZlib1);
    sb_zero.images[0].depth_min_m = 0.0f;
    sb_zero.images[0].depth_max_m = 0.0f;
    zw.WriteChunkBytes(bz.data(), bz.size(), sb_zero.images[0].pack_offset, sb_zero.images[0].pack_bytes);
    zw.Finalize();
    EXPECT_FALSE(geosun::TryVerifySupervisionPack(zero_pack, sb_zero, nullptr, err));
  }

  // Legacy v3 scene.dat must be rejected explicitly.
  std::ifstream in(bundle_path, std::ios::binary);
  std::vector<uint8_t> raw((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  in.close();
  const uint32_t v3 = 3u;
  std::memcpy(raw.data() + 4, &v3, 4);
  const uint64_t hash = geosun::detail::SceneBundleFnv1a64(raw.data(), raw.size() - 8);
  std::memcpy(raw.data() + raw.size() - 8, &hash, 8);
  const auto v3_path = root / "legacy_v3.dat";
  std::ofstream out(v3_path, std::ios::binary);
  out.write(reinterpret_cast<const char*>(raw.data()), static_cast<std::streamsize>(raw.size()));
  out.close();
  geosun::SceneBundle loaded{};
  EXPECT_FALSE(geosun::TryReadSceneBundle(v3_path, loaded, err));
}

TEST(ScenePolicyTest, FreeVramClampsCapAndEvalSplitMatchesOrder) {
  geosun::SceneBundle sb{};
  sb.registered_images = 600;
  sb.init_point_count = 2000000;
  sb.geom_point_count = 2500000;
  const size_t total_24g = size_t{24} << 30;
  const size_t free_tight = size_t{1536} << 20;  // 1.5 GiB free -> ~0.5 GiB usable -> ~1.92M splats

  const auto tight = derive_scene_policy(sb, TrainConfig{}, total_24g, free_tight);
  const auto unknown_free = derive_scene_policy(sb, TrainConfig{}, total_24g, 0);
  EXPECT_LT(tight.config.max_cap, unknown_free.config.max_cap);
  EXPECT_GT(tight.config.max_cap, 100000);
  EXPECT_FLOAT_EQ(tight.config.sh0_lr, compute_policy_sh0_lr(tight.config.max_cap));

  std::vector<CameraFrameMeta> frames(8);
  for (int i = 0; i < 8; ++i) {
    frames[i].uid = static_cast<uint32_t>(i);
    frames[i].image_path = (i % 2 == 0) ? ("R/" + std::to_string(i)) : ("L/" + std::to_string(i));
  }
  const auto mask = compute_eval_split_mask(frames, 4, false);
  // Sorted paths: L/1 (rank 0 -> eval), L/3, L/5, L/7, R/0 (rank 4 -> eval), R/2, R/4, R/6
  EXPECT_EQ(mask[1], 1u);
  EXPECT_EQ(mask[0], 1u);
  int eval_cnt = 0;
  for (uint8_t v : mask) eval_cnt += (v != 0u);
  EXPECT_EQ(eval_cnt, 2);
}

TEST(FramePrefetcherTest, AsyncMultiSlotNonBlockingStreamAndInterleavedEval) {
  const auto root = std::filesystem::temp_directory_path() / "geosun_test_async_prefetch";
  TempDirGuard guard(root);

  constexpr int kW = 16;
  constexpr int kH = 16;
  constexpr int kNumFrames = 4;
  std::vector<CameraFrameMeta> frames(kNumFrames);
  for (int i = 0; i < kNumFrames; ++i) {
    const uint8_t r_val = static_cast<uint8_t>(40 + i * 50);
    std::vector<uint8_t> rgb(static_cast<size_t>(kW) * kH * 3);
    for (size_t p = 0; p < static_cast<size_t>(kW) * kH; ++p) {
      rgb[p * 3 + 0] = r_val;
      rgb[p * 3 + 1] = 100;
      rgb[p * 3 + 2] = 180;
    }
    const auto p = root / ("frame_" + std::to_string(i) + ".jpg");
    ASSERT_TRUE(write_synthetic_jpeg(p, kW, kH, rgb));
    frames[i].uid = static_cast<uint32_t>(i);
    frames[i].camera_id = 1;
    frames[i].image_id = static_cast<uint32_t>(i + 1);
    frames[i].width = kW;
    frames[i].height = kH;
    frames[i].image_path = p.string();
  }

  FramePrefetcher prefetcher;
  PrefetcherOptions opts{};
  opts.resize_factor = 2;
  opts.num_workers = 2;
  opts.ring_slots = 3;
  ASSERT_TRUE(prefetcher.open(frames, {}, opts).has_value());

  cudaStream_t consumer_stream = nullptr;
  ASSERT_EQ(cudaStreamCreateWithFlags(&consumer_stream, cudaStreamNonBlocking), cudaSuccess);

  const uint32_t sched[6] = {0, 1, 2, 3, 0, 1};
  prefetcher.enqueue_schedule(sched);

  auto check_batch = [&](const FrameBatchGpu& batch, uint32_t expected_uid) {
    EXPECT_EQ(batch.uid, expected_uid);
    EXPECT_EQ(batch.width, kW / 2);
    EXPECT_EQ(batch.height, kH / 2);
    const size_t plane = static_cast<size_t>(batch.width) * batch.height;
    std::vector<float> host_rgb(3 * plane);
    ASSERT_EQ(cudaMemcpyAsync(host_rgb.data(), batch.rgb_chw, host_rgb.size() * sizeof(float),
                              cudaMemcpyDeviceToHost, consumer_stream),
              cudaSuccess);
    ASSERT_EQ(cudaStreamSynchronize(consumer_stream), cudaSuccess);
    const float expected_r = static_cast<float>(40 + expected_uid * 50) / 255.0f;
    EXPECT_NEAR(host_rgb[0], expected_r, 0.04f);
    EXPECT_NEAR(host_rgb[plane], 100.0f / 255.0f, 0.04f);
    EXPECT_NEAR(host_rgb[2 * plane], 180.0f / 255.0f, 0.04f);
  };

  for (int k = 0; k < 2; ++k) {
    auto res = prefetcher.next_frame_result(consumer_stream);
    ASSERT_TRUE(res.has_value()) << res.error();
    check_batch(*res, sched[k]);
  }

  // Interleaved fetch_frame must use isolated eval_slot and not disturb scheduled ring frames.
  auto eval_res = prefetcher.fetch_frame_result(3, consumer_stream);
  ASSERT_TRUE(eval_res.has_value()) << eval_res.error();
  check_batch(*eval_res, 3u);

  for (int k = 2; k < 6; ++k) {
    auto res = prefetcher.next_frame_result(consumer_stream);
    ASSERT_TRUE(res.has_value()) << res.error();
    check_batch(*res, sched[k]);
  }

  // Exhausted schedule returns clean error instead of blocking.
  EXPECT_FALSE(prefetcher.next_frame_result(consumer_stream).has_value());

  prefetcher.close();
  EXPECT_EQ(cudaStreamDestroy(consumer_stream), cudaSuccess);
}

// --- 5. PLY, SOG (ZIP + WebP), and Checkpoint round-trip tests ---

TEST(PlySogCheckpointTest, RoundTripAccuracyAndBackgroundExport) {
  const auto dir = std::filesystem::temp_directory_path() / "geosun_test_exports";
  TempDirGuard guard(dir);

  constexpr size_t kN = 128;
  std::vector<float> xyz(kN * 3);
  std::vector<uint8_t> rgb(kN * 3);
  for (size_t i = 0; i < kN; ++i) {
    xyz[i * 3 + 0] = static_cast<float>(i % 8) * 0.4f - 1.4f;
    xyz[i * 3 + 1] = static_cast<float>((i / 8) % 4) * 0.5f - 0.75f;
    xyz[i * 3 + 2] = static_cast<float>(i / 32) * 0.6f + 0.5f;
    rgb[i * 3 + 0] = static_cast<uint8_t>((i * 7) % 256);
    rgb[i * 3 + 1] = static_cast<uint8_t>((i * 13 + 50) % 256);
    rgb[i * 3 + 2] = static_cast<uint8_t>((i * 19 + 100) % 256);
  }

  GaussianModel model;
  model.init_from_points(xyz, rgb, 2, 0.7f);
  SkyboxSH sky;
  sky.init(false);

  // PLY round-trip
  const auto ply_path = dir / "splats.ply";
  ASSERT_TRUE(write_splat_ply(ply_path, model).has_value());
  GaussianModel ply_loaded;
  ASSERT_TRUE(read_splat_ply(ply_path, ply_loaded).has_value());
  EXPECT_EQ(ply_loaded.count(), kN);

  std::vector<float> m0, m1;
  model.means.download(m0);
  ply_loaded.means.download(m1);
  for (size_t i = 0; i < m0.size(); ++i) {
    EXPECT_FLOAT_EQ(m0[i], m1[i]);
  }

  // PLY with background
  const auto ply_bg_path = dir / "splats_with_background.ply";
  ASSERT_TRUE(write_splat_ply_with_background(ply_bg_path, model, sky, 25.0f, 8, 16).has_value());
  GaussianModel ply_bg_loaded;
  ASSERT_TRUE(read_splat_ply(ply_bg_path, ply_bg_loaded).has_value());
  EXPECT_EQ(ply_bg_loaded.count(), kN + 128u);

  // SOG round-trip (built-in ZIP STORE + CRC32 + libwebp + Morton + quantile codebooks)
  const auto sog_path = dir / "splats.sog";
  ASSERT_TRUE(write_sog(sog_path, model).has_value());
  GaussianModel sog_loaded;
  ASSERT_TRUE(read_sog(sog_path, sog_loaded).has_value());
  EXPECT_EQ(sog_loaded.count(), kN);

  std::vector<float> sm, ss, sq, sc;
  sog_loaded.means.download(sm);
  sog_loaded.log_scales.download(ss);
  sog_loaded.quats.download(sq);
  sog_loaded.sh0.download(sc);
  for (size_t i = 0; i < kN; ++i) {
    const float qn = std::sqrt(sq[i * 4 + 0] * sq[i * 4 + 0] + sq[i * 4 + 1] * sq[i * 4 + 1] +
                               sq[i * 4 + 2] * sq[i * 4 + 2] + sq[i * 4 + 3] * sq[i * 4 + 3]);
    EXPECT_NEAR(qn, 1.0f, 1e-2f);
    EXPECT_TRUE(std::isfinite(sm[i * 3 + 0]));
    EXPECT_TRUE(std::isfinite(ss[i * 3 + 0]));
    EXPECT_TRUE(std::isfinite(sc[i * 3 + 0]));
  }

  // SOG with background
  const auto sog_bg_path = dir / "splats_with_background.sog";
  ASSERT_TRUE(write_sog_with_background(sog_bg_path, model, sky, 25.0f, 8, 16).has_value());
  GaussianModel sog_bg_loaded;
  ASSERT_TRUE(read_sog(sog_bg_path, sog_bg_loaded).has_value());
  EXPECT_EQ(sog_bg_loaded.count(), kN + 128u);

  // Checkpoint .gsckpt v2 round-trip (with optimizer + appearance state)
  TrainConfig cfg;
  cfg.iterations = 18000;
  OrientedCropBox box;
  box.enabled = true;
  box.center[0] = 1.5f;
  box.half_extent[2] = 4.0f;
  OptimizerStateSnapshot opt_snap{};
  opt_snap.num_sb_lobes = model.num_sb_lobes;
  opt_snap.splat_steps.assign(kN, 1000u);
  opt_snap.m_means.assign(kN * 3, 0.125f);
  opt_snap.v_means.assign(kN * 3, 0.25f);
  opt_snap.m_quats.assign(kN * 4, 0.05f);
  opt_snap.v_quats.assign(kN * 4, 0.06f);
  opt_snap.m_scales.assign(kN * 3, 0.07f);
  opt_snap.v_scales.assign(kN * 3, 0.08f);
  opt_snap.m_opac.assign(kN, 0.09f);
  opt_snap.v_opac.assign(kN, 0.10f);
  opt_snap.m_sh0.assign(kN * 3, 0.11f);
  opt_snap.v_sh0.assign(kN * 3, 0.12f);
  if (model.num_sb_lobes > 0) {
    opt_snap.m_sb.assign(kN * static_cast<size_t>(model.num_sb_lobes) * 6, 0.13f);
    opt_snap.v_sb.assign(kN * static_cast<size_t>(model.num_sb_lobes) * 6, 0.14f);
  }
  AppearanceStateSnapshot app_snap{};
  app_snap.num_frames = 4;
  app_snap.num_lenses = 2;
  app_snap.adam_step = 999;
  app_snap.bilat_global_step = 700;
  app_snap.glare_global_step = 850;
  app_snap.frame_steps.assign(4, 250);
  app_snap.bilat_steps.assign(4, 175);
  app_snap.lens_steps.assign(2, 500);
  app_snap.glare_steps.assign(2, 425);
  const size_t n_light = size_t(2) * AppearanceStateSnapshot::kLightGridSize;
  app_snap.light_grids.assign(n_light, 0.04f);
  app_snap.m_light.assign(n_light, 0.001f);
  app_snap.v_light.assign(n_light, 0.002f);
  const size_t n_bilat = size_t(4) * AppearanceStateSnapshot::kBilatGridSliceSize;
  app_snap.bilateral_grids.assign(n_bilat, 0.25f);
  app_snap.m_bilat.assign(n_bilat, 0.01f);
  app_snap.v_bilat.assign(n_bilat, 0.02f);
  const size_t n_glare = size_t(2) * AppearanceStateSnapshot::kGlareGridSize;
  app_snap.glare_grids.assign(n_glare, 0.03f);
  app_snap.m_glare.assign(n_glare, 0.001f);
  app_snap.v_glare.assign(n_glare, 0.002f);
  app_snap.exposure_ev.assign(4, 0.05f);
  app_snap.m_exp.assign(4, 0.01f);
  app_snap.v_exp.assign(4, 0.02f);
  app_snap.color_offset.assign(12, 0.02f);
  app_snap.m_col.assign(12, 0.003f);
  app_snap.v_col.assign(12, 0.004f);

  const auto ckpt_path = dir / "iter_1000.gsckpt";
  ASSERT_TRUE(save_checkpoint(ckpt_path, 1000, cfg, box, model, sky, nullptr, &opt_snap, &app_snap).has_value());
  auto ckpt_res = load_checkpoint(ckpt_path);
  ASSERT_TRUE(ckpt_res.has_value()) << ckpt_res.error();
  EXPECT_EQ(ckpt_res->iteration, 1000);
  EXPECT_EQ(ckpt_res->config.iterations, 18000);
  EXPECT_TRUE(ckpt_res->cropbox.enabled);
  EXPECT_FLOAT_EQ(ckpt_res->cropbox.center[0], 1.5f);
  EXPECT_EQ(ckpt_res->model.count(), kN);
  ASSERT_TRUE(ckpt_res->has_optimizer_state);
  ASSERT_EQ(ckpt_res->optimizer.splat_steps.size(), kN);
  EXPECT_EQ(ckpt_res->optimizer.splat_steps[0], 1000u);
  EXPECT_EQ(ckpt_res->optimizer.m_means.size(), kN * 3);
  EXPECT_FLOAT_EQ(ckpt_res->optimizer.m_means[0], 0.125f);
  ASSERT_TRUE(ckpt_res->has_appearance_state);
  EXPECT_EQ(ckpt_res->appearance.adam_step, 999);
  EXPECT_EQ(ckpt_res->appearance.bilat_global_step, 700);
  EXPECT_EQ(ckpt_res->appearance.glare_global_step, 850);
  EXPECT_FLOAT_EQ(ckpt_res->appearance.exposure_ev[0], 0.05f);
  EXPECT_FLOAT_EQ(ckpt_res->appearance.bilateral_grids[0], 0.25f);
}

TEST(Sha256Test, NistStandardVectors) {
  EXPECT_EQ(sha256_hex(sha256_bytes("", 0)),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
  EXPECT_EQ(sha256_hex(sha256_bytes("abc", 3)),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");

  std::vector<uint8_t> buf(1024);
  for (size_t i = 0; i < buf.size(); ++i) {
    buf[i] = static_cast<uint8_t>((i * 37u + 13u) & 0xFFu);
  }
  const Sha256Digest single = sha256_bytes(buf.data(), buf.size());
  Sha256Hasher h;
  const size_t chunks[] = {1, 7, 63, 64, 129, 255, 505};
  size_t off = 0;
  for (size_t c : chunks) {
    h.update(buf.data() + off, c);
    off += c;
  }
  ASSERT_EQ(off, buf.size());
  const Sha256Digest streamed = h.finalize();
  EXPECT_EQ(streamed, single);
  EXPECT_EQ(sha256_hex(streamed).size(), 64u);
}

TEST(BaseLayerTest, LogSetAndCloseFilePreservesHistoryAndSupportsUtf8Path) {
  TempDirGuard tmp(std::filesystem::temp_directory_path() / "gsplat_log_attach_test");
  const auto log_path = tmp.path() / utf8_to_path("测试日志目录") / "train.log";

  log::clear_history();
  log::init(log::Level::Info);
  log::info("before-attach-marker");

  std::string err;
  ASSERT_TRUE(log::set_log_file(log_path, true, &err)) << err;
  log::info("line-one-marker");
  log::close_log_file();
  log::info("after-detach-marker");

  auto read_all = [](const std::filesystem::path& p) {
    std::ifstream ifs(p, std::ios::binary);
    return std::string((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
  };

  const std::string c1 = read_all(log_path);
  EXPECT_NE(c1.find("line-one-marker"), std::string::npos);
  EXPECT_EQ(c1.find("before-attach-marker"), std::string::npos);
  EXPECT_EQ(c1.find("after-detach-marker"), std::string::npos);

  const auto snap = log::snapshot();
  bool saw_before = false, saw_one = false, saw_after = false;
  for (const auto& e : snap) {
    if (e.text.find("before-attach-marker") != std::string::npos) saw_before = true;
    if (e.text.find("line-one-marker") != std::string::npos) saw_one = true;
    if (e.text.find("after-detach-marker") != std::string::npos) saw_after = true;
  }
  EXPECT_TRUE(saw_before);
  EXPECT_TRUE(saw_one);
  EXPECT_TRUE(saw_after);

  ASSERT_TRUE(log::set_log_file(log_path, false, &err)) << err;
  log::info("line-two-marker");
  log::close_log_file();
  const std::string c2 = read_all(log_path);
  EXPECT_NE(c2.find("line-one-marker"), std::string::npos);
  EXPECT_NE(c2.find("line-two-marker"), std::string::npos);

  ASSERT_TRUE(log::set_log_file(log_path, true, &err)) << err;
  log::info("line-three-marker");
  log::close_log_file();
  const std::string c3 = read_all(log_path);
  EXPECT_EQ(c3.find("line-one-marker"), std::string::npos);
  EXPECT_NE(c3.find("line-three-marker"), std::string::npos);
}

TEST(IoLayerTest, PeekCheckpointInfoReadsHeaderAndRejectsCorruptFiles) {
  TempDirGuard tmp(std::filesystem::temp_directory_path() / "gsplat_ckpt_peek_test");
  const auto ckpt_path = tmp.path() / utf8_to_path("中文目录") / utf8_to_path("检查点.gsckpt");

  std::vector<float> xyz = {0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 2.0f, -1.0f, 0.5f, 1.5f};
  std::vector<uint8_t> rgb = {255, 0, 0, 0, 255, 0, 0, 0, 255};
  GaussianModel model;
  model.init_from_points(xyz, rgb, 2, 0.5f);
  SkyboxSH sky;
  sky.init(false);
  TrainConfig cfg{};
  cfg.iterations = 12345;
  cfg.test_every = 7;
  cfg.sb_lobes = 2;
  OrientedCropBox box{};
  box.enabled = true;
  box.center[0] = 1.0f;
  box.center[1] = 2.0f;
  box.center[2] = 3.0f;
  box.half_extent[0] = 4.0f;
  box.half_extent[1] = 5.0f;
  box.half_extent[2] = 6.0f;

  ASSERT_TRUE(save_checkpoint(ckpt_path, 4500, cfg, box, model, sky).has_value());

  auto info = peek_checkpoint_info(ckpt_path);
  ASSERT_TRUE(info.has_value()) << info.error();
  EXPECT_EQ(info->version, 2u);
  EXPECT_EQ(info->iteration, 4500);
  EXPECT_EQ(info->splat_count, 3u);
  EXPECT_EQ(info->num_sb_lobes, 2);
  EXPECT_TRUE(info->cropbox.enabled);
  EXPECT_FLOAT_EQ(info->cropbox.center[0], 1.0f);
  EXPECT_FLOAT_EQ(info->cropbox.center[2], 3.0f);
  EXPECT_EQ(info->config.iterations, 12345);
  EXPECT_EQ(info->config.test_every, 7);
  EXPECT_EQ(info->config.sb_lobes, 2);

  const auto bad_magic = tmp.path() / "bad_magic.gsckpt";
  {
    std::ofstream ofs(bad_magic, std::ios::binary);
    std::string garbage(128, 'X');
    ofs.write(garbage.data(), static_cast<std::streamsize>(garbage.size()));
  }
  EXPECT_FALSE(peek_checkpoint_info(bad_magic).has_value());

  const auto truncated = tmp.path() / "truncated.gsckpt";
  {
    std::ofstream ofs(truncated, std::ios::binary);
    ofs.write("GCKP", 4);
  }
  EXPECT_FALSE(peek_checkpoint_info(truncated).has_value());
}

}  // namespace
}  // namespace geosun::splat
