/* Copyright (c) 2026 Geosun. All rights reserved. */

#include "base/cuda_check.hpp"
#include "base/gpu_buffer.hpp"
#include "base/phase_arena.hpp"
#include "base/platform.hpp"
#include "engine/appearance/physical_appearance_chain.hpp"
#include "engine/density/mrnf_controller.hpp"
#include "engine/eval/eval_flip.hpp"
#include "engine/eval/eval_geom_alpha.hpp"
#include "engine/eval/eval_vgg_perceptual.hpp"
#include "engine/eval/evaluator.hpp"
#include "engine/losses/geometry_losses.hpp"
#include "engine/losses/splat_regularizer.hpp"
#include "engine/losses/photometric_losses.hpp"
#include "engine/optim/joint_adam_optimizer.hpp"
#include "engine/trainer.hpp"
#include "app/headless_runner.hpp"
#include "app/training_session.hpp"
#include "io/ply_io.hpp"
#include "io/scene_bundle.h"
#include "io/sog_io.hpp"
#include <nlohmann/json.hpp>

#include <gtest/gtest.h>
#include <turbojpeg.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <random>
#include <shared_mutex>
#include <thread>
#include <vector>

namespace geosun::splat {
namespace {

uint16_t encode_depth_u16(float d, float d_min, float d_max) {
  float t = std::clamp((d - d_min) / std::max(d_max - d_min, 1e-6f), 0.0f, 1.0f);
  float u = 0.02f + 0.98f * t;
  return static_cast<uint16_t>(std::clamp(int(std::lround(u * 65535.0f)), 1311, 65535));
}

uint16_t encode_oct16_normal(float nx, float ny, float nz) {
  float l1 = std::abs(nx) + std::abs(ny) + std::abs(nz);
  if (l1 < 1e-8f) return 0;
  float px = nx / l1;
  float py = ny / l1;
  if (nz < 0.0f) {
    float rx = (1.0f - std::abs(py)) * (px >= 0.0f ? 1.0f : -1.0f);
    float ry = (1.0f - std::abs(px)) * (py >= 0.0f ? 1.0f : -1.0f);
    px = rx;
    py = ry;
  }
  int qx = std::clamp(int(std::lround((px * 0.5f + 0.5f) * 254.0f)) + 1, 1, 255);
  int qy = std::clamp(int(std::lround((py * 0.5f + 0.5f) * 254.0f)) + 1, 1, 255);
  return static_cast<uint16_t>(qx | (qy << 8));
}

float dot_host(const std::vector<float>& a, const std::vector<float>& b) {
  double s = 0.0;
  for (size_t i = 0; i < a.size(); ++i) s += double(a[i]) * double(b[i]);
  return float(s);
}

// ============================================================================
// 1. Central finite-difference gradient check on fused PhysicalAppearanceChain
// ============================================================================
TEST(PhysicalAppearanceChainTest, CentralFiniteDifferenceParity) {
  const int W = 16, H = 16;
  const int hw = W * H;

  AppearanceConfig cfg{};
  cfg.enabled = true;
  cfg.grid_start_iter = 200;
  cfg.glare_start_iter = 50;

  PhysicalAppearanceChain chain;
  chain.init(2, 1, cfg);

  // Populate non-zero appearance parameters on GPU
  std::vector<float> h_light(AppearanceConfig::kLightGridSize);
  for (size_t i = 0; i < h_light.size(); ++i) h_light[i] = -0.3f + 0.0002f * float(i % 128);
  GSPLAT_CUDA_CHECK(cudaMemcpy(chain.light_grids_data(), h_light.data(),
                               h_light.size() * sizeof(float), cudaMemcpyHostToDevice));

  std::vector<float> h_bilat(2 * AppearanceConfig::kBilatGridSliceSize);
  for (size_t i = 0; i < h_bilat.size(); ++i) h_bilat[i] = 0.15f * std::sin(0.1f * float(i));
  GSPLAT_CUDA_CHECK(cudaMemcpy(chain.bilateral_grids_data(), h_bilat.data(),
                               h_bilat.size() * sizeof(float), cudaMemcpyHostToDevice));

  std::vector<float> h_glare(AppearanceConfig::kGlareGridSize);
  for (size_t i = 0; i < h_glare.size(); ++i) h_glare[i] = 0.05f + 0.02f * std::cos(0.2f * float(i));
  GSPLAT_CUDA_CHECK(cudaMemcpy(chain.glare_grids_data(), h_glare.data(),
                               h_glare.size() * sizeof(float), cudaMemcpyHostToDevice));

  std::vector<float> h_exp = {0.25f, -0.25f};
  std::vector<float> h_col = {0.10f, -0.05f, -0.05f, -0.10f, 0.05f, 0.05f};
  GSPLAT_CUDA_CHECK(cudaMemcpy(chain.exposure_ev_data(), h_exp.data(), h_exp.size() * sizeof(float), cudaMemcpyHostToDevice));
  GSPLAT_CUDA_CHECK(cudaMemcpy(chain.color_offset_data(), h_col.data(), h_col.size() * sizeof(float), cudaMemcpyHostToDevice));

  std::vector<float> h_raw(3 * hw), h_alpha(hw), h_depth(hw), h_bg(3 * hw), h_w(3 * hw);
  for (int i = 0; i < hw; ++i) {
    h_alpha[i] = 0.65f + 0.30f * float(i % 7) / 6.0f;
    h_depth[i] = (0.8f + 12.0f * float(i) / float(hw)) * h_alpha[i];
    for (int c = 0; c < 3; ++c) {
      h_bg[c * hw + i] = 0.12f + 0.03f * float(c);
      h_raw[c * hw + i] = 0.35f + 0.25f * float((i + c * 5) % 11) / 10.0f;
      h_w[c * hw + i] = 0.4f + 0.1f * float((i * 3 + c) % 9);
    }
  }

  GpuBuffer<float> d_raw, d_alpha, d_depth, d_bg, d_corr, d_lit, d_w;
  GpuBuffer<float> d_v_raw, d_v_alpha, d_v_bg;
  d_raw.upload(h_raw);
  d_alpha.upload(h_alpha);
  d_depth.upload(h_depth);
  d_bg.upload(h_bg);
  d_w.upload(h_w);
  d_corr.resize(3 * hw);
  d_lit.resize(3 * hw);
  d_v_raw.resize(3 * hw);
  d_v_alpha.resize(hw);
  d_v_bg.resize(3 * hw);

  AppearanceForwardInput fin{};
  fin.frame_idx = 0;
  fin.lens_idx = 0;
  fin.iter = 250;
  fin.width = W;
  fin.height = H;
  fin.depth_min_m = 0.5f;
  fin.depth_max_m = 20.0f;
  fin.raw_rgb = d_raw.data();
  fin.alpha = d_alpha.data();
  fin.expected_depth = d_depth.data();
  fin.bg_rgb = d_bg.data();
  fin.bg_is_image = true;

  AppearanceForwardOutput fout{};
  fout.corrected_rgb = d_corr.data();
  fout.spatially_lit_rgb = d_lit.data();

  chain.forward(fin, fout);
  d_v_alpha.zero();
  d_v_bg.zero();
  chain.zero_grads();

  AppearanceBackwardInput bin{};
  bin.frame_idx = 0;
  bin.lens_idx = 0;
  bin.iter = 250;
  bin.width = W;
  bin.height = H;
  bin.depth_min_m = 0.5f;
  bin.depth_max_m = 20.0f;
  bin.raw_rgb = d_raw.data();
  bin.alpha = d_alpha.data();
  bin.expected_depth = d_depth.data();
  bin.bg_rgb = d_bg.data();
  bin.bg_is_image = true;
  bin.v_corrected_rgb = d_w.data();

  AppearanceBackwardOutput bout{};
  bout.v_raw_rgb = d_v_raw.data();
  bout.v_alpha_accum = d_v_alpha.data();
  bout.v_bg_rgb_accum = d_v_bg.data();

  chain.backward(bin, bout);
  GSPLAT_CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<float> g_raw, g_alpha, g_bg, g_light, g_bilat, g_glare, g_exp, g_col;
  d_v_raw.download(g_raw);
  d_v_alpha.download(g_alpha);
  d_v_bg.download(g_bg);

  g_light.resize(AppearanceConfig::kLightGridSize);
  GSPLAT_CUDA_CHECK(cudaMemcpy(g_light.data(), chain.v_light_grids_data(), g_light.size() * sizeof(float), cudaMemcpyDeviceToHost));
  g_bilat.resize(AppearanceConfig::kBilatGridSliceSize);
  GSPLAT_CUDA_CHECK(cudaMemcpy(g_bilat.data(), chain.v_bilateral_grids_data(), g_bilat.size() * sizeof(float), cudaMemcpyDeviceToHost));
  g_glare.resize(AppearanceConfig::kGlareGridSize);
  GSPLAT_CUDA_CHECK(cudaMemcpy(g_glare.data(), chain.v_glare_grids_data(), g_glare.size() * sizeof(float), cudaMemcpyDeviceToHost));
  g_exp.resize(1);
  GSPLAT_CUDA_CHECK(cudaMemcpy(g_exp.data(), chain.v_exposure_ev_data(), sizeof(float), cudaMemcpyDeviceToHost));
  g_col.resize(3);
  GSPLAT_CUDA_CHECK(cudaMemcpy(g_col.data(), chain.v_color_offset_data(), 3 * sizeof(float), cudaMemcpyDeviceToHost));

  auto eval_L = [&]() -> float {
    chain.forward(fin, fout);
    std::vector<float> corr;
    d_corr.download(corr);
    return dot_host(corr, h_w);
  };

  const float eps = 1e-3f;
  auto check_fd = [&](float* dev_ptr, int idx, float analytic, const char* label) {
    float orig = 0.0f;
    GSPLAT_CUDA_CHECK(cudaMemcpy(&orig, dev_ptr + idx, sizeof(float), cudaMemcpyDeviceToHost));
    float p = orig + eps, m = orig - eps;
    GSPLAT_CUDA_CHECK(cudaMemcpy(dev_ptr + idx, &p, sizeof(float), cudaMemcpyHostToDevice));
    float lp = eval_L();
    GSPLAT_CUDA_CHECK(cudaMemcpy(dev_ptr + idx, &m, sizeof(float), cudaMemcpyHostToDevice));
    float lm = eval_L();
    GSPLAT_CUDA_CHECK(cudaMemcpy(dev_ptr + idx, &orig, sizeof(float), cudaMemcpyHostToDevice));
    float fd = (lp - lm) / (2.0f * eps);
    EXPECT_NEAR(analytic, fd, std::max(5e-3f, 2e-2f * std::abs(fd))) << label << " idx=" << idx;
  };

  check_fd(d_raw.data(), 0 * hw + 55, g_raw[0 * hw + 55], "raw_rgb");
  check_fd(d_raw.data(), 2 * hw + 137, g_raw[2 * hw + 137], "raw_rgb");
  {
    // Test exact T_bg = 1 - alpha derivative with detached foreground depth d_fg = expected_depth / alpha.
    const int idx = 90;
    float orig_a = h_alpha[idx];
    float orig_d = h_depth[idx];
    float d_fg = orig_d / orig_a;
    float ap = orig_a + eps, am = orig_a - eps;
    float dp_v = d_fg * ap, dm_v = d_fg * am;
    GSPLAT_CUDA_CHECK(cudaMemcpy(d_alpha.data() + idx, &ap, sizeof(float), cudaMemcpyHostToDevice));
    GSPLAT_CUDA_CHECK(cudaMemcpy(d_depth.data() + idx, &dp_v, sizeof(float), cudaMemcpyHostToDevice));
    float lp = eval_L();
    GSPLAT_CUDA_CHECK(cudaMemcpy(d_alpha.data() + idx, &am, sizeof(float), cudaMemcpyHostToDevice));
    GSPLAT_CUDA_CHECK(cudaMemcpy(d_depth.data() + idx, &dm_v, sizeof(float), cudaMemcpyHostToDevice));
    float lm = eval_L();
    GSPLAT_CUDA_CHECK(cudaMemcpy(d_alpha.data() + idx, &orig_a, sizeof(float), cudaMemcpyHostToDevice));
    GSPLAT_CUDA_CHECK(cudaMemcpy(d_depth.data() + idx, &orig_d, sizeof(float), cudaMemcpyHostToDevice));
    float fd = (lp - lm) / (2.0f * eps);
    EXPECT_NEAR(g_alpha[idx], fd, std::max(5e-3f, 2e-2f * std::abs(fd))) << "alpha idx=90";
  }
  check_fd(d_bg.data(), 1 * hw + 90, g_bg[1 * hw + 90], "bg_rgb");
  check_fd(chain.exposure_ev_data(), 0, g_exp[0], "exposure_ev");
  check_fd(chain.color_offset_data(), 1, g_col[1], "color_offset");

  // Check sampled interior grid entries with non-zero gradients
  int max_l_idx = int(std::max_element(g_light.begin(), g_light.end()) - g_light.begin());
  int max_b_idx = int(std::max_element(g_bilat.begin(), g_bilat.end()) - g_bilat.begin());
  int max_g_idx = int(std::max_element(g_glare.begin(), g_glare.end()) - g_glare.begin());
  check_fd(chain.light_grids_data(), max_l_idx, g_light[max_l_idx], "light_grid");
  check_fd(chain.bilateral_grids_data(), max_b_idx, g_bilat[max_b_idx], "bilateral_grid");
  check_fd(chain.glare_grids_data(), max_g_idx, g_glare[max_g_idx], "glare_grid");
}

// ============================================================================
// 2. Mine vs Ambient synthetic gauge-anchor test
// ============================================================================
TEST(PhysicalAppearanceChainTest, MineVsAmbientGaugeAnchors) {
  const int W = 16, H = 16;
  const int hw = W * H;
  const int num_frames = 4;

  // Depth bands per quadrant/row: near=2.0m, mid=8.0m, far=24.0m
  std::vector<float> h_raw(3 * hw, 0.5f), h_alpha(hw, 1.0f), h_depth(hw);
  for (int y = 0; y < H; ++y) {
    float d = (y < H / 3) ? 2.0f : ((y < 2 * H / 3) ? 8.0f : 24.0f);
    for (int x = 0; x < W; ++x) h_depth[y * W + x] = d;
  }

  GpuBuffer<float> d_raw, d_alpha, d_depth, d_corr, d_v_corr, d_v_raw;
  d_raw.upload(h_raw);
  d_alpha.upload(h_alpha);
  d_depth.upload(h_depth);
  d_corr.resize(3 * hw);
  d_v_corr.resize(3 * hw);
  d_v_raw.resize(3 * hw);

  auto run_synthetic = [&](bool is_mine) {
    AppearanceConfig cfg{};
    cfg.enabled = true;
    cfg.grid_start_iter = 350;
    cfg.glare_start_iter = 450;
    cfg.anchor_near_weight = 0.5f;
    cfg.anchor_monotonic_weight = 4.0f;
    cfg.light_smooth_weight = 0.02f;

    PhysicalAppearanceChain chain;
    chain.init(num_frames, 1, cfg);

    // Prepare target GT per frame
    const float frame_ev[4] = {0.4f, -0.4f, 0.2f, -0.2f};  // zero-mean across frames
    std::vector<GpuBuffer<float>> d_gts(num_frames);
    for (int f = 0; f < num_frames; ++f) {
      std::vector<float> gt(3 * hw);
      for (int y = 0; y < H; ++y) {
        float depth_ev = 0.0f;
        if (is_mine) {
          depth_ev = (y < H / 3) ? 0.0f : ((y < 2 * H / 3) ? -2.0f : -4.0f);
        }
        float scale = std::exp2(depth_ev + frame_ev[f]);
        for (int x = 0; x < W; ++x) {
          for (int c = 0; c < 3; ++c) gt[c * hw + y * W + x] = 0.5f * scale;
        }
      }
      d_gts[f].upload(gt);
    }

    if (!is_mine) {
      // Perturb far CameraLightGrid positive (+1.5 EV) in ambient test to verify anchor pushes back to ~0 EV
      std::vector<float> perturb(AppearanceConfig::kLightGridSize, 0.0f);
      for (int z = 5; z < AppearanceConfig::kLightGridZ; ++z) {
        for (int yx = 0; yx < 256; ++yx) {
          perturb[z * 256 + yx] = 1.5f;
        }
      }
      GSPLAT_CUDA_CHECK(cudaMemcpy(chain.light_grids_data(), perturb.data(),
                                   perturb.size() * sizeof(float), cudaMemcpyHostToDevice));
    }

    for (int it = 0; it < 420; ++it) {
      chain.zero_grads();
      for (int f = 0; f < num_frames; ++f) {
        AppearanceForwardInput fin{};
        fin.frame_idx = f;
        fin.lens_idx = 0;
        fin.iter = it;
        fin.width = W;
        fin.height = H;
        fin.depth_min_m = 0.25f;
        fin.depth_max_m = 64.0f;
        fin.raw_rgb = d_raw.data();
        fin.alpha = d_alpha.data();
        fin.expected_depth = d_depth.data();

        AppearanceForwardOutput fout{};
        fout.corrected_rgb = d_corr.data();
        chain.forward(fin, fout);

        // Compute L2 gradient 2*(corr - gt)/HW on host for clean test supervision
        std::vector<float> corr, gt;
        d_corr.download(corr);
        d_gts[f].download(gt);
        std::vector<float> g(3 * hw);
        for (size_t k = 0; k < g.size(); ++k) g[k] = 2.0f * (corr[k] - gt[k]) / float(hw);
        d_v_corr.upload(g);

        AppearanceBackwardInput bin{};
        bin.frame_idx = f;
        bin.lens_idx = 0;
        bin.iter = it;
        bin.width = W;
        bin.height = H;
        bin.depth_min_m = 0.25f;
        bin.depth_max_m = 64.0f;
        bin.raw_rgb = d_raw.data();
        bin.alpha = d_alpha.data();
        bin.expected_depth = d_depth.data();
        bin.v_corrected_rgb = d_v_corr.data();

        AppearanceBackwardOutput bout{};
        bout.v_raw_rgb = d_v_raw.data();
        chain.backward(bin, bout);
      }
      chain.step(it, 0.08f);
    }

    std::vector<float> lgrid, exp_ev, col_off, bilat;
    chain.download_light_grids(lgrid);
    chain.download_exposure_ev(exp_ev);
    chain.download_color_offset(col_off);
    chain.download_bilateral_grids(bilat);

    // Check Gauge Anchor (a): zero cross-frame EV & color drift
    float mean_exp = std::accumulate(exp_ev.begin(), exp_ev.end(), 0.0f) / float(num_frames);
    EXPECT_NEAR(mean_exp, 0.0f, 1e-5f);
    for (int c = 0; c < 3; ++c) {
      float mc = 0.0f;
      for (int f = 0; f < num_frames; ++f) mc += col_off[f * 3 + c];
      EXPECT_NEAR(mc / float(num_frames), 0.0f, 1e-5f);
    }

    // Check Gauge Anchor (c): DC-free BilateralGrid per frame slice
    const int kSlice = AppearanceConfig::kBilatGridX * AppearanceConfig::kBilatGridY * AppearanceConfig::kBilatGridZ;
    for (int s = 0; s < num_frames * 3; ++s) {
      double m = 0.0;
      for (int k = 0; k < kSlice; ++k) m += bilat[s * kSlice + k];
      EXPECT_NEAR(float(m / kSlice), 0.0f, 1e-5f);
    }

    // Average light grid at near bin z=3 (top band y in [0..4], ~2.0m)
    // and far bin z=6 (bottom band y in [11..15], ~24m)
    auto mean_z_band = [&](int z, int y_lo, int y_hi) {
      double s = 0.0;
      int cnt = 0;
      for (int y = y_lo; y <= y_hi; ++y) {
        for (int x = 0; x < 16; ++x) {
          s += lgrid[(z * 16 + y) * 16 + x];
          ++cnt;
        }
      }
      return float(s / cnt);
    };
    return std::pair<float, float>{mean_z_band(3, 0, 4), mean_z_band(6, 11, 15)};
  };

  auto [mine_near, mine_far] = run_synthetic(true);
  EXPECT_NEAR(mine_near, 0.0f, 0.25f);
  EXPECT_LT(mine_far, -3.5f);  // Headlamp -4 EV far decay allowed freely!

  auto [amb_near, amb_far] = run_synthetic(false);
  EXPECT_NEAR(amb_near, 0.0f, 0.15f);
  EXPECT_NEAR(amb_far, 0.0f, 0.20f);  // Ambient stays near 0 EV!
}

TEST(PhysicalAppearanceChainTest, GlareResidualGatingAndFarZeroEvAnchor) {
  AppearanceConfig cfg{};
  cfg.enabled = true;
  cfg.grid_start_iter = 0;
  cfg.glare_start_iter = 0;
  cfg.glare_l1 = 0.38f;
  cfg.glare_tau = 0.06f;

  PhysicalAppearanceChain chain;
  chain.init(1, 1, cfg);

  // 1. Pre-Adam L1 gating test on CameraVeilingGlare:
  // Threshold is glare_l1 / kGlareGridSize = 0.38 / 3072 ~= 1.237e-4.
  // Cell 0 receives sub-threshold negative noise (-5e-5); Cell 1 receives strong residual (-5e-3).
  std::vector<float> h_v_glare(AppearanceConfig::kGlareGridSize, 0.0f);
  for (int step = 0; step < 30; ++step) {
    chain.zero_grads();
    h_v_glare[0] = -5e-5f;
    h_v_glare[1] = -5e-3f;
    GSPLAT_CUDA_CHECK(cudaMemcpy(chain.v_glare_grids_data(), h_v_glare.data(),
                                 h_v_glare.size() * sizeof(float), cudaMemcpyHostToDevice));
    chain.step(step, 0.01f);
  }
  std::vector<float> h_glare;
  chain.download_glare_grids(h_glare);
  EXPECT_FLOAT_EQ(h_glare[0], 0.0f);
  EXPECT_GT(h_glare[1], 0.01f);

  // 2. Far-zone 0 EV soft anchor resistance to ambient drift without photometric drive:
  std::vector<float> h_light(AppearanceConfig::kLightGridSize, 0.0f);
  for (int z = 5; z < AppearanceConfig::kLightGridZ; ++z) {
    for (int yx = 0; yx < AppearanceConfig::kLightGridX * AppearanceConfig::kLightGridY; ++yx) {
      h_light[z * AppearanceConfig::kLightGridX * AppearanceConfig::kLightGridY + yx] = -0.25f;
    }
  }
  GSPLAT_CUDA_CHECK(cudaMemcpy(chain.light_grids_data(), h_light.data(),
                               h_light.size() * sizeof(float), cudaMemcpyHostToDevice));
  for (int step = 0; step < 120; ++step) {
    chain.zero_grads();
    chain.step(step, 0.02f);
  }
  std::vector<float> h_light_after;
  chain.download_light_grids(h_light_after);
  for (int z = 5; z < AppearanceConfig::kLightGridZ; ++z) {
    const int idx = z * AppearanceConfig::kLightGridX * AppearanceConfig::kLightGridY + 128;
    EXPECT_NEAR(h_light_after[idx], 0.0f, 0.05f);
  }
}

TEST(PhysicalAppearanceChainTest, MidDepthHardGaugeAnchorPreventsLightDrift) {
  AppearanceConfig cfg{};
  cfg.enabled = true;
  cfg.grid_start_iter = 0;
  cfg.glare_start_iter = 0;

  PhysicalAppearanceChain chain;
  chain.init(1, 2, cfg);

  // Inject uniform negative gradient across all light_grid cells (would push EV positive without hard anchor)
  std::vector<float> h_v_light(2 * AppearanceConfig::kLightGridSize, -0.05f);
  for (int step = 0; step < 30; ++step) {
    chain.zero_grads();
    GSPLAT_CUDA_CHECK(cudaMemcpy(chain.v_light_grids_data(), h_v_light.data(),
                                 h_v_light.size() * sizeof(float), cudaMemcpyHostToDevice));
    chain.step(step, 0.05f, nullptr, -1, 0);
  }

  std::vector<float> h_light;
  chain.download_light_grids(h_light);
  constexpr int kPlane = AppearanceConfig::kLightGridX * AppearanceConfig::kLightGridY;
  double mid_sum = 0.0;
  int mid_cnt = 0;
  for (int z = AppearanceConfig::kLightGridZ / 4; z < AppearanceConfig::kLightGridZ / 2; ++z) {
    for (int p = 0; p < kPlane; ++p) {
      mid_sum += h_light[z * kPlane + p];
      ++mid_cnt;
    }
  }
  EXPECT_NEAR(float(mid_sum / double(mid_cnt)), 0.0f, 1e-5f);
}

TEST(PhysicalAppearanceChainTest, DecoupledStructuralGradStopGradOnAppearance) {
  const int W = 8, H = 8;
  const int hw = W * H;

  AppearanceConfig cfg{};
  cfg.enabled = true;
  cfg.grid_start_iter = 0;
  cfg.glare_start_iter = 0;

  PhysicalAppearanceChain chain;
  chain.init(1, 1, cfg);

  // Set non-trivial exposure_ev = +0.5 and light_grid = +0.5 EV so exp_scale = sqrt(2), gain_tot = sqrt(2)
  float exp_val = 0.5f;
  std::vector<float> h_light(AppearanceConfig::kLightGridSize, 0.5f);
  GSPLAT_CUDA_CHECK(cudaMemcpy(chain.exposure_ev_data(), &exp_val, sizeof(float), cudaMemcpyHostToDevice));
  GSPLAT_CUDA_CHECK(cudaMemcpy(chain.light_grids_data(), h_light.data(),
                               h_light.size() * sizeof(float), cudaMemcpyHostToDevice));

  std::vector<float> h_raw(3 * hw, 0.4f), h_alpha(hw, 1.0f), h_depth(hw, 2.0f);
  std::vector<float> h_v_corr(3 * hw, 0.0f), h_v_spat(3 * hw, 0.25f);
  GpuBuffer<float> d_raw, d_alpha, d_depth, d_v_corr, d_v_spat, d_v_raw;
  d_raw.upload(h_raw);
  d_alpha.upload(h_alpha);
  d_depth.upload(h_depth);
  d_v_corr.upload(h_v_corr);
  d_v_spat.upload(h_v_spat);
  d_v_raw.resize(3 * hw);

  chain.zero_grads();
  AppearanceBackwardInput bin{};
  bin.frame_idx = 0;
  bin.lens_idx = 0;
  bin.iter = 100;
  bin.width = W;
  bin.height = H;
  bin.depth_min_m = 0.25f;
  bin.depth_max_m = 64.0f;
  bin.raw_rgb = d_raw.data();
  bin.alpha = d_alpha.data();
  bin.expected_depth = d_depth.data();
  bin.v_corrected_rgb = d_v_corr.data();
  bin.v_spatially_lit_rgb = d_v_spat.data();

  AppearanceBackwardOutput bout{};
  bout.v_raw_rgb = d_v_raw.data();
  chain.backward(bin, bout);

  float g_exp = 99.0f;
  float g_col[3] = {99.0f, 99.0f, 99.0f};
  std::vector<float> g_light(AppearanceConfig::kLightGridSize, 99.0f);
  std::vector<float> g_bilat(AppearanceConfig::kBilatGridSliceSize, 99.0f);
  std::vector<float> g_glare(AppearanceConfig::kGlareGridSize, 99.0f);
  std::vector<float> g_raw;
  GSPLAT_CUDA_CHECK(cudaMemcpy(&g_exp, chain.v_exposure_ev_data(), sizeof(float), cudaMemcpyDeviceToHost));
  GSPLAT_CUDA_CHECK(cudaMemcpy(g_col, chain.v_color_offset_data(), 3 * sizeof(float), cudaMemcpyDeviceToHost));
  GSPLAT_CUDA_CHECK(cudaMemcpy(g_light.data(), chain.v_light_grids_data(), g_light.size() * sizeof(float), cudaMemcpyDeviceToHost));
  GSPLAT_CUDA_CHECK(cudaMemcpy(g_bilat.data(), chain.v_bilateral_grids_data(), g_bilat.size() * sizeof(float), cudaMemcpyDeviceToHost));
  GSPLAT_CUDA_CHECK(cudaMemcpy(g_glare.data(), chain.v_glare_grids_data(), g_glare.size() * sizeof(float), cudaMemcpyDeviceToHost));
  d_v_raw.download(g_raw);

  EXPECT_FLOAT_EQ(g_exp, 0.0f);
  for (int c = 0; c < 3; ++c) EXPECT_FLOAT_EQ(g_col[c], 0.0f);
  for (float v : g_light) EXPECT_FLOAT_EQ(v, 0.0f);
  for (float v : g_bilat) EXPECT_FLOAT_EQ(v, 0.0f);
  for (float v : g_glare) EXPECT_FLOAT_EQ(v, 0.0f);
  // v_raw = v_spat * exp2(0.5) * exp2(0.5) = 0.25 * 2 = 0.5
  EXPECT_NEAR(g_raw[0], 0.5f, 1e-4f);
}

// ============================================================================
// 3. 4-band MaskBand + octahedral normal + metric depth tests
// ============================================================================
TEST(LossesAndPriorsTest, MaskBandAndPhotometricGradients) {
  const int W = 24, H = 24;
  const int hw = W * H;

  std::vector<float> h_pred(3 * hw), h_gt(3 * hw), h_alpha(hw), h_depth(hw, 2.0f);
  std::vector<uint8_t> h_mask(hw, uint8_t(MaskBand::Solid));

  for (int y = 0; y < H; ++y) {
    for (int x = 0; x < W; ++x) {
      int idx = y * W + x;
      if (y < 4) h_mask[idx] = uint8_t(MaskBand::Ignore);
      else if (y < 8) h_mask[idx] = uint8_t(MaskBand::Sky);
      else if (y < 12) h_mask[idx] = uint8_t(MaskBand::Transition);
      else h_mask[idx] = uint8_t(MaskBand::Solid);

      h_alpha[idx] = 0.99f;
      if (y == 18 && x == 12) h_alpha[idx] = 0.40f;  // Isolated solid pinhole!

      for (int c = 0; c < 3; ++c) {
        h_pred[c * hw + idx] = 0.3f + 0.3f * std::sin(0.3f * x + 0.2f * y + c);
        h_gt[c * hw + idx] = 0.4f + 0.2f * std::cos(0.25f * x - 0.15f * y + c);
      }
    }
  }
  // Solid band interior pixel with a >= 0.98
  h_alpha[14 * W + 12] = 0.99f;
  // Transition pixel
  h_alpha[10 * W + 12] = 0.65f;

  GpuBuffer<float> d_pred, d_gt, d_alpha, d_depth, d_v_rgb, d_v_alpha, d_err;
  GpuBuffer<uint8_t> d_mask;
  d_pred.upload(h_pred);
  d_gt.upload(h_gt);
  d_alpha.upload(h_alpha);
  d_depth.upload(h_depth);
  d_mask.upload(h_mask);
  d_v_rgb.resize(3 * hw);
  d_v_alpha.resize(hw);
  d_err.resize(hw);

  PhotometricLossConfig cfg{};
  cfg.lambda_dssim = 0.22f;
  cfg.gradient_loss_weight = 1.8f;
  cfg.thin_structure_weight = 0.5f;
  cfg.solid_hole_boost = 2.0f;
  cfg.sky_opacity_weight = 0.10f;
  cfg.solid_alpha_weight = 0.05f;
  cfg.use_mask = true;
  cfg.crop_to_cropbox = false;

  PhotometricLossInput in{};
  in.iter = 200;
  in.width = W;
  in.height = H;
  in.blur_weight = 1.0f;
  in.corrected_rgb = d_pred.data();
  in.gt_rgb = d_gt.data();
  in.alpha = d_alpha.data();
  in.expected_depth = d_depth.data();
  in.mask_band = d_mask.data();

  PhotometricLossOutput out{};
  out.v_corrected_rgb = d_v_rgb.data();
  out.v_alpha = d_v_alpha.data();
  out.pixel_error_map = d_err.data();

  PhotometricLossRunner runner;
  runner.compute(cfg, in, out);

  std::vector<float> g_rgb, g_alpha, err_map;
  d_v_rgb.download(g_rgb);
  d_v_alpha.download(g_alpha);
  d_err.download(err_map);

  // Check Ignore band: zero gradient & zero error map
  EXPECT_FLOAT_EQ(g_rgb[0 * hw + (1 * W + 12)], 0.0f);
  EXPECT_FLOAT_EQ(g_alpha[1 * W + 12], 0.0f);
  EXPECT_FLOAT_EQ(err_map[1 * W + 12], 0.0f);

  // Check Sky band: positive v_alpha (penalizing opacity > 0)
  EXPECT_GT(g_alpha[6 * W + 12], 0.0f);

  // Check Transition band: zero v_alpha (no forced opacity barrier) & non-zero photometric grad
  EXPECT_FLOAT_EQ(g_alpha[10 * W + 12], 0.0f);
  EXPECT_NE(g_rgb[0 * hw + (10 * W + 12)], 0.0f);

  // Check Solid 5x5 continuous hole deficit diffusion on MRNF error map around (12, 18) vs unboosted (12, 14)
  EXPECT_GT(err_map[18 * W + 12], err_map[14 * W + 12] + 1.0f);
  EXPECT_GT(err_map[17 * W + 11], err_map[14 * W + 12] + 0.8f);

  // Central finite-difference check on photometric RGB loss (L1 + SSIM + Sobel + ColorVar)
  const float eps = 2e-3f;
  const int test_pix = 15 * W + 12;
  float orig = h_pred[test_pix];
  auto eval_photo = [&](float val) {
    GSPLAT_CUDA_CHECK(cudaMemcpy(d_pred.data() + test_pix, &val, sizeof(float), cudaMemcpyHostToDevice));
    PhotometricLossOutput tmp_out{};
    tmp_out.v_corrected_rgb = d_v_rgb.data();
    runner.compute(cfg, in, tmp_out);
    return tmp_out.total_loss;
  };
  float lp = eval_photo(orig + eps);
  float lm = eval_photo(orig - eps);
  GSPLAT_CUDA_CHECK(cudaMemcpy(d_pred.data() + test_pix, &orig, sizeof(float), cudaMemcpyHostToDevice));
  float fd_rgb = (lp - lm) / (2.0f * eps);
  EXPECT_NEAR(g_rgb[test_pix], fd_rgb, std::max(5e-5f, 2e-2f * std::abs(fd_rgb)));

  // Central finite-difference check on C1 quadratic gap hinge in Solid mask (both <0.98 and >0.98)
  const float eps_a = 1e-3f;
  for (int ap : {18 * W + 12, 14 * W + 12}) {
    float a0 = h_alpha[ap];
    auto eval_mask = [&](float aval) {
      GSPLAT_CUDA_CHECK(cudaMemcpy(d_alpha.data() + ap, &aval, sizeof(float), cudaMemcpyHostToDevice));
      PhotometricLossOutput tmp_out{};
      tmp_out.v_corrected_rgb = d_v_rgb.data();
      runner.compute(cfg, in, tmp_out);
      return tmp_out.mask_loss;
    };
    float mp = eval_mask(a0 + eps_a);
    float mm = eval_mask(a0 - eps_a);
    GSPLAT_CUDA_CHECK(cudaMemcpy(d_alpha.data() + ap, &a0, sizeof(float), cudaMemcpyHostToDevice));
    float fd_a = (mp - mm) / (2.0f * eps_a);
    EXPECT_NEAR(g_alpha[ap], fd_a, 1e-5f);
  }
}

TEST(LossesAndPriorsTest, GeometryDepthNormalAndSurfelPriors) {
  const int W = 16, H = 16;
  const int hw = W * H;
  const float d_min = 1.0f, d_max = 10.0f;

  std::vector<float> h_alpha(hw, 0.9f), h_ed(hw, 3.0f * 0.9f), h_m2(hw, 9.5f * 0.9f);
  std::vector<float> h_ncam(3 * hw);
  std::vector<uint8_t> h_mask(hw, uint8_t(MaskBand::Solid));
  std::vector<uint16_t> h_du16(hw, encode_depth_u16(4.0f, d_min, d_max));
  std::vector<uint16_t> h_noct(hw, encode_oct16_normal(0.0f, 0.0f, -1.0f));

  for (int i = 0; i < hw; ++i) {
    h_ncam[0 * hw + i] = 0.2f;
    h_ncam[1 * hw + i] = -0.3f;
    h_ncam[2 * hw + i] = -0.8f;
  }
  // Put Ignore pixel at (2, 2) and penetration pixel (d_pred > bk_lim) at (12, 12)
  h_mask[2 * W + 2] = uint8_t(MaskBand::Ignore);
  h_ed[12 * W + 12] = 6.0f * 0.7f;
  h_alpha[12 * W + 12] = 0.7f;

  GpuBuffer<float> d_alpha, d_ed, d_m2, d_ncam;
  GpuBuffer<uint8_t> d_mask;
  GpuBuffer<uint16_t> d_du16, d_noct;
  GpuBuffer<float> d_v_alpha, d_v_dc, d_v_dv, d_v_dm2, d_v_ncam;

  d_alpha.upload(h_alpha);
  d_ed.upload(h_ed);
  d_m2.upload(h_m2);
  d_ncam.upload(h_ncam);
  d_mask.upload(h_mask);
  d_du16.upload(h_du16);
  d_noct.upload(h_noct);

  d_v_alpha.resize(hw);
  d_v_dc.resize(hw);
  d_v_dv.resize(hw);
  d_v_dm2.resize(hw);
  d_v_ncam.resize(3 * hw);

  GeometryLossConfig cfg{};
  EXPECT_FLOAT_EQ(cfg.normal_error_map_weight, 0.0f);  // Off by default to avoid noisy normals splitting flat walls
  cfg.normal_error_map_weight = 0.06f;  // Explicitly enable to verify deadband & mask gating when configured
  cfg.use_depth_loss = true;
  cfg.depth_loss_weight = 2.0f;
  cfg.use_normal_loss = true;
  cfg.normal_loss_weight = 0.5f;
  cfg.depth_distortion_weight = 0.0f;  // Isolate value-only depth/normal first
  cfg.value_only_geometry_grad = true;

  GeometryLossInput in{};
  in.width = W;
  in.height = H;
  in.sup_width = W;
  in.sup_height = H;
  in.depth_min_m = d_min;
  in.depth_max_m = d_max;
  in.alpha = d_alpha.data();
  in.expected_depth = d_ed.data();
  in.depth_m2 = d_m2.data();
  in.normal_cam = d_ncam.data();
  in.mask_band = d_mask.data();
  in.depth_u16 = d_du16.data();
  in.normal_oct16 = d_noct.data();

  GeometryLossOutput out{};
  out.v_alpha = d_v_alpha.data();
  out.v_expected_depth_coupled = d_v_dc.data();
  out.v_expected_depth_value_only = d_v_dv.data();
  out.v_depth_m2 = d_v_dm2.data();
  out.v_normal_cam_value_only = d_v_ncam.data();

  d_v_alpha.zero();
  GeometryLossRunner runner;
  runner.compute(cfg, in, out);

  std::vector<float> g_va, g_dc, g_dv, g_vn;
  d_v_alpha.download(g_va);
  d_v_dc.download(g_dc);
  d_v_dv.download(g_dv);
  d_v_ncam.download(g_vn);

  // Value-only verification at interior pixel (8, 8): zero coupled & zero alpha grad from depth/normal!
  EXPECT_FLOAT_EQ(g_va[8 * W + 8], 0.0f);
  EXPECT_FLOAT_EQ(g_dc[8 * W + 8], 0.0f);
  EXPECT_NE(g_dv[8 * W + 8], 0.0f);
  EXPECT_FLOAT_EQ(g_dv[2 * W + 2], 0.0f);  // Ignore disabled

  // Central finite-difference check on value_only depth and normal_cam
  const float eps = 1e-4f;
  const int p_idx = 8 * W + 8;
  float ed0 = h_ed[p_idx];
  GSPLAT_CUDA_CHECK(cudaMemcpy(d_ed.data() + p_idx, &(ed0 += eps), sizeof(float), cudaMemcpyHostToDevice));
  d_v_alpha.zero();
  runner.compute(cfg, in, out);
  float dp = out.depth_loss;
  ed0 = h_ed[p_idx] - eps;
  GSPLAT_CUDA_CHECK(cudaMemcpy(d_ed.data() + p_idx, &ed0, sizeof(float), cudaMemcpyHostToDevice));
  d_v_alpha.zero();
  runner.compute(cfg, in, out);
  float dm = out.depth_loss;
  GSPLAT_CUDA_CHECK(cudaMemcpy(d_ed.data() + p_idx, &h_ed[p_idx], sizeof(float), cudaMemcpyHostToDevice));
  EXPECT_NEAR(g_dv[p_idx], (dp - dm) / (2.0f * eps), 5e-4f);

  float n0 = h_ncam[p_idx];
  float np_v = n0 + eps, nm_v = n0 - eps;
  GSPLAT_CUDA_CHECK(cudaMemcpy(d_ncam.data() + p_idx, &np_v, sizeof(float), cudaMemcpyHostToDevice));
  runner.compute(cfg, in, out);
  float np_l = out.normal_loss;
  GSPLAT_CUDA_CHECK(cudaMemcpy(d_ncam.data() + p_idx, &nm_v, sizeof(float), cudaMemcpyHostToDevice));
  runner.compute(cfg, in, out);
  float nm_l = out.normal_loss;
  GSPLAT_CUDA_CHECK(cudaMemcpy(d_ncam.data() + p_idx, &n0, sizeof(float), cudaMemcpyHostToDevice));
  EXPECT_NEAR(g_vn[p_idx], (np_l - nm_l) / (2.0f * eps), 1e-4f);

  // SplatRegularizer: universal solid_flat (1.5mm floor) + erank_reg needle penalty + SB full-beta chroma decay
  const int N = 3;
  std::vector<float> means = {0.10f, 0.10f, 0.0f, 0.14f, 0.10f, 0.0f, 0.06f, 0.10f, 0.0f};
  std::vector<float> quats = {1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0};
  // Splat 0: needle (erank < 2, minor < 1.5mm floor), Splat 1: thin disc (< 0.20*50mm=10mm), Splat 2: thick disc (> 10mm)
  std::vector<float> scales = {
      std::log(0.2f), std::log(0.001f), std::log(0.001f),
      std::log(0.05f), std::log(0.05f), std::log(0.002f),
      std::log(0.05f), std::log(0.05f), std::log(0.025f)};
  std::vector<float> opacs(N, 2.0f);
  std::vector<float> sh0(N * 3, 0.0f);
  std::vector<float> sb(N * 12, 0.0f);
  sb[0] = 0.8f; sb[1] = 0.0f; sb[2] = 0.0f; sb[5] = 3.5f;  // High-beta colored SB lobe!

  GpuBuffer<float> d_means_r, dq, ds, dop, dsh, dsb;
  GpuBuffer<float> vm, vq, vs, vop, vsh, vsb;
  d_means_r.upload(means); dq.upload(quats); ds.upload(scales); dop.upload(opacs); dsh.upload(sh0); dsb.upload(sb);
  vm.resize(N * 3); vm.zero();
  vq.resize(N * 4); vq.zero();
  vs.resize(N * 3); vs.zero();
  vop.resize(N); vop.zero();
  vsh.resize(N * 3); vsh.zero();
  vsb.resize(N * 12); vsb.zero();

  SplatRegularizer reg;

  SplatRegularizerConfig rcfg{};
  rcfg.scale_reg = 0.0f;
  rcfg.opacity_reg = 0.0f;
  rcfg.dc_reg = 0.0f;
  rcfg.erank_reg = 1.0f;
  rcfg.solid_flat_weight = 0.6f;
  rcfg.solid_flat_start_iter = 0;
  rcfg.solid_flat_ramp_iters = 0;
  rcfg.vis_opacity_entropy_weight = 0.0f;
  rcfg.sb_color_reg = 0.0f;
  rcfg.sb_chroma_reg = 1.0f;

  SplatRegularizerInput rin{};
  rin.iter = 500;
  rin.count = N;
  rin.cam_pos[2] = 2.0f;
  rin.means = d_means_r.data();
  rin.quats = dq.data();
  rin.log_scales = ds.data();
  rin.logit_opacities = dop.data();
  rin.sh0 = dsh.data();
  rin.sb_lobes = dsb.data();

  SplatRegularizerGradOut rout{};
  rout.v_means = vm.data();
  rout.v_quats = vq.data();
  rout.v_log_scales = vs.data();
  rout.v_logit_opacities = vop.data();
  rout.v_sh0 = vsh.data();
  rout.v_sb_lobes = vsb.data();

  reg.accumulate(rcfg, rin, rout);

  std::vector<float> h_vs, h_vsb;
  vs.download(h_vs);
  vsb.download(h_vsb);

  // Needle splat 0 has erank < 2 -> expands minor axes (negative grad on log_scale[1,2])
  EXPECT_LT(h_vs[0 * 3 + 1], 0.0f);
  // Splat 1 (< 5mm thickness floor) has zero thickness penalty on z axis
  EXPECT_NEAR(h_vs[1 * 3 + 2], 0.0f, 1e-6f);
  // Splat 2 (> 0.35 * 50mm) receives positive thickness shrinkage gradient on z axis
  EXPECT_GT(h_vs[2 * 3 + 2], 0.0f);
  // High-beta colored SB lobe still receives full-beta chroma decay
  EXPECT_GT(h_vsb[0], 0.0f);
  EXPECT_LT(h_vsb[1], 0.0f);
}

// ============================================================================
// 4. JointAdamOptimizer + MrnfController exchange & Morton reorder parity
// ============================================================================
TEST(OptimAndMrnfTest, OptimizerFeaturesAndMrnfExchangeMortonParity) {
  const int cap = 8;
  const int n_init = 6;

  // Splat 0: inside cropbox, high error, active
  // Splat 1: outside cropbox (damped LR), active
  // Splat 2: zero-grad (lazy step stays 0)
  // Splat 3: inside camera capsule (0, 0, 0.02) -> pruned by capsule envelope!
  // Splat 4: ultra-transparent dead ghost -> pruned!
  // Splat 5: old low-peak retiree (past delayed retirement) -> available for max_cap exchange!
  std::vector<float> means = {
      0.2f, 0.1f, 2.0f,
      5.0f, 0.0f, 2.0f,
      0.1f, 0.2f, 3.0f,
      0.0f, 0.0f, 0.02f,
      -0.3f, 0.1f, 2.5f,
      0.4f, -0.2f, 4.0f};
  std::vector<float> quats(cap * 4, 0.0f);
  for (int i = 0; i < cap; ++i) quats[i * 4 + 0] = 1.0f;
  std::vector<float> scales(cap * 3, std::log(0.1f));
  std::vector<float> opacs(cap, 1.0f);
  opacs[4] = -8.0f;  // sigmoid(-8) < 0.005 -> dead ghost!
  std::vector<float> sh0(cap * 3, 0.2f);
  std::vector<float> sb(cap * 12, 0.0f);
  std::vector<uint8_t> free_mask(cap, 1);
  for (int i = 0; i < n_init; ++i) free_mask[i] = 0;

  means.resize(cap * 3, 0.0f);

  GpuBuffer<float> dm, dq, ds, dop, dsh, dsb;
  GpuBuffer<uint8_t> dfree;
  dm.upload(means); dq.upload(quats); ds.upload(scales); dop.upload(opacs); dsh.upload(sh0); dsb.upload(sb);
  dfree.upload(free_mask);

  std::vector<float> h_vm(cap * 3, 0.0f), h_vs(cap * 3, 0.0f), h_vsh(cap * 3, 0.0f);
  h_vm[0 * 3 + 0] = 100.0f;  // Huge grad to test bounded ray_depth step!
  h_vm[1 * 3 + 0] = 1.0f;    // Outside cropbox
  h_vsh[0 * 3 + 0] = 0.5f;
  h_vsh[1 * 3 + 0] = 0.5f;
  std::vector<float> h_share(cap, 0.0f);
  h_share[0] = 0.25f;  // Exceeds max_screen_share = 0.08 -> shrinks scale!

  GpuBuffer<float> vm, vq, vs, vop, vsh, vsb, dshare;
  vm.upload(h_vm);
  vq.resize(cap * 4); vq.zero();
  vs.upload(h_vs);
  vop.resize(cap); vop.zero();
  vsh.upload(h_vsh);
  vsb.resize(cap * 12); vsb.zero();
  dshare.upload(h_share);

  OrientedCropBox box{};
  box.enabled = true;
  box.center[2] = 2.0f;
  box.half_extent[0] = 1.0f;
  box.half_extent[1] = 1.0f;
  box.half_extent[2] = 2.5f;

  JointAdamOptimizer opt;
  opt.init(cap, 2);

  OptimizerConfig ocfg{};
  ocfg.means_lr = 0.1f;
  ocfg.sh0_lr = 0.1f;
  ocfg.cropbox_lr_scale = 0.1f;
  ocfg.max_ray_step_frac = 0.05f;
  ocfg.max_screen_share = 0.08f;

  OptimizerStepInput oin{};
  oin.iter = 500;
  oin.max_iters = 30000;
  oin.count = n_init;
  oin.num_sb_lobes = 2;
  oin.scene_scale = 1.0f;
  oin.cropbox = box;
  oin.means = dm.data();
  oin.quats = dq.data();
  oin.log_scales = ds.data();
  oin.logit_opacities = dop.data();
  oin.sh0 = dsh.data();
  oin.sb_lobes = dsb.data();
  oin.v_means = vm.data();
  oin.v_quats = vq.data();
  oin.v_log_scales = vs.data();
  oin.v_logit_opacities = vop.data();
  oin.v_sh0 = vsh.data();
  oin.v_sb_lobes = vsb.data();
  oin.free_mask = dfree.data();
  oin.max_screen_share_accum = dshare.data();

  opt.step(ocfg, oin);

  std::vector<uint32_t> steps;
  opt.download_steps(steps, n_init);
  EXPECT_EQ(steps[0], 1u);
  EXPECT_EQ(steps[1], 1u);
  EXPECT_EQ(steps[2], 0u);  // Lazy step tracking skips zero-grad splat!

  std::vector<float> m_after, s_after, sh_after;
  dm.download(m_after);
  ds.download(s_after);
  dsh.download(sh_after);

  // Bounded ray_depth step capped displacement on splat 0
  float disp0 = std::abs(m_after[0] - means[0]);
  EXPECT_LE(disp0, 0.05f * std::sqrt(0.2f * 0.2f + 0.1f * 0.1f + 2.0f * 2.0f) + 1e-4f);
  // Cropbox LR damping: outside splat 1 moved ~10x less in sh0 than inside splat 0
  float dsh0 = std::abs(sh_after[0 * 3 + 0] - 0.2f);
  float dsh1 = std::abs(sh_after[1 * 3 + 0] - 0.2f);
  EXPECT_NEAR(dsh1, 0.1f * dsh0, 1e-3f);
  // max_screen_share hinge shrunk splat 0's scale
  EXPECT_LT(s_after[0], std::log(0.1f));

  // Now test MrnfController view-count scaling, capsule pruning, retiree exchange, & Morton reorder
  MrnfController mrnf;
  std::vector<float> cam_centers = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.1f};
  mrnf.init(4, n_init, 4000, cam_centers);
  EXPECT_NEAR(mrnf.view_scaled_half_life(), 6000.0f, 1e-3f);  // max(800, 1.5 * 4000)
  EXPECT_EQ(mrnf.delayed_retirement_iters(), 4000);            // max(500, 4000)

  // Test max_cap exchange with 4 active splats at max_cap = 4
  MrnfController mrnf_ex;
  mrnf_ex.init(4, 4, 100, cam_centers);  // half_life = 800, grace = 500
  EXPECT_NEAR(mrnf_ex.view_scaled_half_life(), 800.0f, 1e-3f);
  EXPECT_EQ(mrnf_ex.delayed_retirement_iters(), 500);

  std::vector<float> ex_means = {
      0.0f, 0.0f, 2.0f,    // 0: high error split parent
      0.5f, 0.0f, 2.0f,    // 1: high weight keeper
      -0.5f, 0.0f, 2.0f,   // 2: retiree (low peak, past delay=800)
      0.0f, 0.0f, 0.05f};  // 3: inside camera capsule -> pruned!
  std::vector<float> ex_scales(12, std::log(0.1f));
  std::vector<float> ex_quats(16, 0.0f);
  for (int i = 0; i < 4; ++i) ex_quats[i * 4 + 0] = 1.0f;
  std::vector<float> ex_opac(4, 1.0f), ex_sh0(12, 0.3f);
  std::vector<uint8_t> ex_free(4, 0);
  std::vector<float> ex_err = {1.0f, 0.001f, 0.0f, 0.0f};
  std::vector<float> ex_w = {1.0f, 1.0f, 1e-3f, 1.0f};
  std::vector<uint32_t> ex_rcnt = {5, 5, 1, 5};

  GpuBuffer<float> g_m, g_q, g_s, g_op, g_sh, g_err, g_w, g_bd;
  GpuBuffer<uint8_t> g_f;
  GpuBuffer<uint32_t> g_rc;
  g_m.upload(ex_means); g_q.upload(ex_quats); g_s.upload(ex_scales);
  g_op.upload(ex_opac); g_sh.upload(ex_sh0); g_f.upload(ex_free);
  g_err.upload(ex_err); g_w.upload(ex_w); g_rc.upload(ex_rcnt);

  MrnfModelBuffers mb{};
  mb.count = 4;
  mb.num_sb_lobes = 0;
  mb.scene_scale = 2.0f;
  mb.means = g_m.data();
  mb.quats = g_q.data();
  mb.log_scales = g_s.data();
  mb.logit_opacities = g_op.data();
  mb.sh0 = g_sh.data();
  mb.free_mask = g_f.data();
  mb.splat_error_accum = g_err.data();
  mb.splat_weight_accum = g_w.data();
  mb.rendered_count_accum = g_rc.data();

  MrnfConfig mcfg{};
  mcfg.max_cap = 4;
  mcfg.refine_every = 100;
  mcfg.camera_capsule_radius_m = 0.15f;

  GpuBuffer<int> reset_slots;
  MrnfRefineStats rstats = mrnf_ex.refine(900, mcfg, OrientedCropBox{}, mb, reset_slots);
  EXPECT_EQ(rstats.pruned_capsule, 1);  // Splat 3 inside camera capsule pruned
  EXPECT_EQ(rstats.split_created, 1);   // Splat 0 split into freed slot 3

  // Morton reorder compacts active splats & aligns optimizer state
  JointAdamOptimizer opt_ex;
  opt_ex.init(4, 0);
  GpuBuffer<int> new_to_old;
  int active = mrnf_ex.morton_reorder(mb, new_to_old);
  EXPECT_EQ(active, 4);
  EXPECT_EQ(mb.count, 4);
  opt_ex.permute_state(new_to_old.data(), active);

  std::vector<uint8_t> f_reordered;
  g_f.download(f_reordered);
  for (int i = 0; i < active; ++i) EXPECT_EQ(f_reordered[i], 0u);
}

TEST(OptimAndMrnfTest, VisibilityGatedRegularizerAndInvisibleEarlyExit) {
  // 258 splats spans 2 Adam blocks: block 0 has only splat 0 touched, block 1 is 100% untouched.
  const int N = 258;
  std::vector<float> means(N * 3, 0.1f);
  std::vector<float> quats(N * 4, 0.0f);
  for (int i = 0; i < N; ++i) quats[i * 4 + 0] = 1.0f;
  std::vector<float> scales(N * 3, std::log(0.2f));
  for (int i = 0; i < N; ++i) {
    scales[i * 3 + 1] = std::log(0.01f);
    scales[i * 3 + 2] = std::log(0.01f);
  }
  std::vector<float> opacs(N, -1.0f);  // sigmoid(-1) = 0.269 < 0.35 so opacity_reg fires on touched splat
  std::vector<float> sh0(N * 3, 2.5f);  // Out of [0,1] gamut so dc_reg hinge activates on touched splats
  std::vector<float> sb(N * 6, 0.0f);
  for (int i = 0; i < N; ++i) {
    sb[i * 6 + 0] = 1.0f;   // R amp != mean -> non-zero chroma gradient when touched
    sb[i * 6 + 1] = -2.0f;
    sb[i * 6 + 2] = -2.0f;
    sb[i * 6 + 3] = 1.0f;   // dir.z
  }
  std::vector<uint8_t> free_mask(N, 0);
  std::vector<uint8_t> touched(N, 0);
  touched[0] = 1;
  std::vector<float> share(N, 0.01f);  // Below max_screen_share

  GpuBuffer<float> dm, dq, ds, dop, dsh, dsb, dshare;
  GpuBuffer<uint8_t> dfree, dtouched;
  dm.upload(means); dq.upload(quats); ds.upload(scales); dop.upload(opacs);
  dsh.upload(sh0); dsb.upload(sb); dfree.upload(free_mask); dtouched.upload(touched);
  dshare.upload(share);

  GpuBuffer<float> vm, vq, vs, vop, vsh, vsb;
  vm.resize(N * 3); vm.zero();
  vq.resize(N * 4); vq.zero();
  vs.resize(N * 3); vs.zero();
  vop.resize(N); vop.zero();
  vsh.resize(N * 3); vsh.zero();
  vsb.resize(N * 6); vsb.zero();

  SplatRegularizer reg;

  SplatRegularizerConfig rcfg{};
  rcfg.opacity_reg = 0.05f;
  rcfg.scale_reg = 0.05f;
  rcfg.erank_reg = 0.05f;
  rcfg.dc_reg = 0.05f;
  rcfg.solid_flat_weight = 0.0f;
  rcfg.vis_opacity_entropy_weight = 0.0f;
  rcfg.sb_lobes = 1;
  rcfg.sb_start_iter = 0;
  rcfg.sb_color_reg = 0.05f;
  rcfg.sb_chroma_reg = 0.05f;
  rcfg.max_screen_share = 0.08f;

  SplatRegularizerInput rin{};
  rin.iter = 100;
  rin.count = N;
  rin.means = dm.data();
  rin.quats = dq.data();
  rin.log_scales = ds.data();
  rin.logit_opacities = dop.data();
  rin.sh0 = dsh.data();
  rin.sb_lobes = dsb.data();
  rin.free_mask = dfree.data();
  rin.frame_screen_share = dshare.data();
  rin.splat_touched = dtouched.data();

  SplatRegularizerGradOut rout{};
  rout.v_means = vm.data();
  rout.v_quats = vq.data();
  rout.v_log_scales = vs.data();
  rout.v_logit_opacities = vop.data();
  rout.v_sh0 = vsh.data();
  rout.v_sb_lobes = vsb.data();
  reg.accumulate(rcfg, rin, rout);

  std::vector<float> h_vs, h_vop, h_vsh, h_vsb;
  vs.download(h_vs);
  vop.download(h_vop);
  vsh.download(h_vsh);
  vsb.download(h_vsb);

  EXPECT_NE(h_vop[0], 0.0f);
  EXPECT_NE(h_vsh[0], 0.0f);
  EXPECT_NE(h_vs[0], 0.0f);
  EXPECT_NE(h_vsb[0], 0.0f);

  for (int i = 1; i < N; ++i) {
    EXPECT_EQ(h_vop[i], 0.0f);
    for (int d = 0; d < 3; ++d) {
      EXPECT_EQ(h_vs[i * 3 + d], 0.0f);
      EXPECT_EQ(h_vsh[i * 3 + d], 0.0f);
    }
    for (int d = 0; d < 6; ++d) {
      EXPECT_EQ(h_vsb[i * 6 + d], 0.0f);
    }
  }

  JointAdamOptimizer opt;
  opt.init(N, 1);
  OptimizerConfig ocfg{};
  ocfg.sh0_lr = 0.05f;
  ocfg.opacity_lr = 0.05f;
  ocfg.scales_lr = 0.05f;
  ocfg.sb_start_iter = 0;
  ocfg.max_screen_share = 0.08f;

  OptimizerStepInput oin{};
  oin.iter = 100;
  oin.max_iters = 1000;
  oin.count = N;
  oin.num_sb_lobes = 1;
  oin.scene_scale = 1.0f;
  oin.means = dm.data();
  oin.quats = dq.data();
  oin.log_scales = ds.data();
  oin.logit_opacities = dop.data();
  oin.sh0 = dsh.data();
  oin.sb_lobes = dsb.data();
  oin.v_means = vm.data();
  oin.v_quats = vq.data();
  oin.v_log_scales = vs.data();
  oin.v_logit_opacities = vop.data();
  oin.v_sh0 = vsh.data();
  oin.v_sb_lobes = vsb.data();
  oin.free_mask = dfree.data();
  oin.frame_screen_share = dshare.data();

  opt.step(ocfg, oin);

  std::vector<uint32_t> steps;
  opt.download_steps(steps, N);
  EXPECT_EQ(steps[0], 1u);
  for (int i = 1; i < N; ++i) {
    EXPECT_EQ(steps[i], 0u);
  }

  std::vector<float> sh_after, op_after;
  dsh.download(sh_after);
  dop.download(op_after);
  EXPECT_NE(sh_after[0], 2.5f);
  EXPECT_NE(op_after[0], -1.0f);
  for (int i = 1; i < N; ++i) {
    EXPECT_EQ(op_after[i], -1.0f);
    for (int d = 0; d < 3; ++d) EXPECT_EQ(sh_after[i * 3 + d], 2.5f);
  }
}

TEST(OptimAndMrnfTest, MortonReorderPermutesAccumulatorsAndZerosTail) {
  const int cap = 8;
  const int n_init = 4;

  MrnfController mrnf;
  mrnf.init(cap, n_init, 100, {0.0f, 0.0f, 0.0f});

  // Deliberately unsorted coordinates; slot 1 is marked free -> compacted out.
  std::vector<float> h_means = {
      1.0f, 1.0f, 1.0f,    // old 0 (high corner)
      0.5f, 0.5f, 0.5f,    // old 1 (free)
      0.2f, 0.2f, 0.2f,    // old 2 (low corner)
      0.6f, 0.6f, 0.6f};   // old 3 (mid)
  h_means.resize(cap * 3, 0.0f);
  std::vector<float> h_quats(cap * 4, 0.0f);
  for (int i = 0; i < cap; ++i) h_quats[i * 4 + 0] = 1.0f;
  std::vector<float> h_scales(cap * 3, std::log(0.1f));
  std::vector<float> h_opac(cap, 1.0f);
  std::vector<float> h_sh0(cap * 3, 0.3f);
  std::vector<uint8_t> h_free = {0, 1, 0, 0, 1, 1, 1, 1};

  // Distinct per-slot values in [0..4) and poison values in tail [4..8)
  std::vector<float> orig_err = {1.5f, 9.5f, 2.5f, 3.5f, 99.0f, 99.0f, 99.0f, 99.0f};
  std::vector<float> orig_w = {10.0f, 20.0f, 30.0f, 40.0f, 88.0f, 88.0f, 88.0f, 88.0f};
  std::vector<uint32_t> orig_rc = {11u, 22u, 33u, 44u, 66u, 66u, 66u, 66u};
  std::vector<float> orig_share = {0.01f, 0.02f, 0.03f, 0.04f, 0.55f, 0.55f, 0.55f, 0.55f};
  std::vector<float> orig_blend = {0.11f, 0.22f, 0.33f, 0.44f, 0.66f, 0.66f, 0.66f, 0.66f};

  GpuBuffer<float> dm, dq, ds, dop, dsh, d_err, d_w, d_share, d_blend;
  GpuBuffer<uint8_t> dfree;
  GpuBuffer<uint32_t> d_rc;
  dm.upload(h_means); dq.upload(h_quats); ds.upload(h_scales);
  dop.upload(h_opac); dsh.upload(h_sh0); dfree.upload(h_free);
  d_err.upload(orig_err); d_w.upload(orig_w);
  d_rc.upload(orig_rc); d_share.upload(orig_share); d_blend.upload(orig_blend);

  MrnfModelBuffers mb{};
  mb.count = n_init;
  mb.num_sb_lobes = 0;
  mb.scene_scale = 2.0f;
  mb.means = dm.data();
  mb.quats = dq.data();
  mb.log_scales = ds.data();
  mb.logit_opacities = dop.data();
  mb.sh0 = dsh.data();
  mb.free_mask = dfree.data();
  mb.splat_error_accum = d_err.data();
  mb.splat_weight_accum = d_w.data();
  mb.rendered_count_accum = d_rc.data();
  mb.max_screen_share_accum = d_share.data();
  mb.blend_peak_accum = d_blend.data();

  GpuBuffer<int> new_to_old;
  int active = mrnf.morton_reorder(mb, new_to_old);
  ASSERT_EQ(active, 3);
  EXPECT_EQ(mb.count, 3);

  std::vector<int> h_map;
  new_to_old.download(h_map);
  ASSERT_EQ(int(h_map.size()), 3);

  std::vector<float> g_err, g_w, g_share, g_blend;
  std::vector<uint32_t> g_rc;
  d_err.download(g_err); d_w.download(g_w);
  d_rc.download(g_rc); d_share.download(g_share); d_blend.download(g_blend);

  for (int i = 0; i < active; ++i) {
    int old_i = h_map[i];
    EXPECT_FLOAT_EQ(g_err[i], orig_err[old_i]);
    EXPECT_FLOAT_EQ(g_w[i], orig_w[old_i]);
    EXPECT_EQ(g_rc[i], orig_rc[old_i]);
    EXPECT_FLOAT_EQ(g_share[i], orig_share[old_i]);
    EXPECT_FLOAT_EQ(g_blend[i], orig_blend[old_i]);
  }
  for (int i = active; i < cap; ++i) {
    EXPECT_EQ(g_err[i], 0.0f);
    EXPECT_EQ(g_w[i], 0.0f);
    EXPECT_EQ(g_rc[i], 0u);
    EXPECT_EQ(g_share[i], 0.0f);
    EXPECT_EQ(g_blend[i], 0.0f);
  }
}

// ============================================================================
// 5. End-to-End Trainer + gsplat_raster + DiffuseEvaluator smoke test
// ============================================================================
TEST(TrainerEndToEndTest, PhaseAPhaseBAndDiffuseEvaluatorSmoke) {
  const int W = 64, H = 64;
  const int hw = W * H;

  TrainConfig cfg{};
  cfg.iterations = 12;
  cfg.use_skybox = true;
  cfg.use_mask = true;
  cfg.use_depth_loss = false;
  cfg.use_normal_loss = false;
  cfg.use_exposure_correction = true;
  cfg.exposure_grid_start_iter = 0;
  cfg.max_cap = 1000;
  cfg.refine_every = 5;
  cfg.morton_reorder_interval = 10;

  std::vector<float> pts = {
      -0.3f, -0.2f, 3.0f, 0.3f, -0.2f, 3.0f,
      -0.3f, 0.2f, 3.0f, 0.3f, 0.2f, 3.0f,
      0.0f, 0.0f, 2.5f, 0.1f, -0.1f, 2.8f,
      -0.1f, 0.1f, 2.8f, 0.2f, 0.2f, 3.2f};
  std::vector<uint8_t> cols(pts.size(), 180);

  GaussianModel model;
  model.init_from_points(pts, cols, 2, 0.6f);
  model.scene_scale = std::max(model.scene_scale, 2.0f);

  CameraFrameMeta cam{};
  cam.uid = 1;
  cam.camera_id = 1;
  cam.image_id = 1;
  cam.width = W;
  cam.height = H;
  cam.model_id = 1;  // Pinhole
  cam.fx = 64.0f;
  cam.fy = 64.0f;
  cam.cx = 32.0f;
  cam.cy = 32.0f;

  Trainer trainer;
  auto st = trainer.init(cfg, OrientedCropBox{}, {cam}, std::move(model), false);
  ASSERT_TRUE(st.has_value()) << st.error();
  ASSERT_NE(trainer.stream(), nullptr);

  std::vector<float> h_gt(3 * hw, 0.65f);
  std::vector<uint8_t> h_mask(hw, uint8_t(MaskBand::Solid));
  GpuBuffer<float> d_gt;
  GpuBuffer<uint8_t> d_mask;
  d_gt.upload(h_gt);
  d_mask.upload(h_mask);

  FrameBatchGpu batch{};
  batch.uid = 1;
  batch.camera_id = 1;
  batch.width = W;
  batch.height = H;
  batch.rgb_chw = d_gt.data();
  batch.mask_band = d_mask.data();

  float first_loss = 0.0f, last_loss = 0.0f;
  for (int it = 0; it < cfg.iterations; ++it) {
    auto res = trainer.step_frame(it, 0, batch, trainer.stream());
    ASSERT_TRUE(res.has_value()) << res.error();
    if (it == 0) first_loss = res->total_loss;
    last_loss = res->total_loss;
    EXPECT_TRUE(std::isfinite(res->total_loss));
  }
  EXPECT_EQ(cudaStreamSynchronize(trainer.stream()), cudaSuccess);
  EXPECT_GT(first_loss, 0.0f);
  EXPECT_TRUE(std::isfinite(last_loss));

  PhaseArena eval_arena(64ULL << 20, 8ULL << 20);
  DiffuseEvaluator eval;
  EvalViewMetrics em = eval.evaluate_view(
      cam, batch, trainer.model(), &trainer.skybox(), true, eval_arena, trainer.stream());
  EXPECT_TRUE(std::isfinite(em.psnr));
  EXPECT_TRUE(std::isfinite(em.ssim));
  EXPECT_GT(em.psnr, 0.0f);
}

TEST(TrainerEndToEndTest, ModelReadHandshakeConcurrentDuringStep) {
  const int W = 64, H = 64;
  const int hw = W * H;

  TrainConfig cfg{};
  cfg.iterations = 10;
  cfg.use_skybox = true;
  cfg.use_mask = true;
  cfg.use_depth_loss = false;
  cfg.use_normal_loss = false;
  cfg.use_exposure_correction = false;
  cfg.max_cap = 1000;
  cfg.refine_every = 4;
  cfg.morton_reorder_interval = 8;

  std::vector<float> pts = {
      -0.3f, -0.2f, 3.0f, 0.3f, -0.2f, 3.0f,
      -0.3f, 0.2f, 3.0f, 0.3f, 0.2f, 3.0f,
      0.0f, 0.0f, 2.5f, 0.1f, -0.1f, 2.8f,
      -0.1f, 0.1f, 2.8f, 0.2f, 0.2f, 3.2f};
  std::vector<uint8_t> cols(pts.size(), 180);

  GaussianModel model;
  model.init_from_points(pts, cols, 2, 0.6f);
  model.scene_scale = std::max(model.scene_scale, 2.0f);

  CameraFrameMeta cam{};
  cam.uid = 1;
  cam.camera_id = 1;
  cam.image_id = 1;
  cam.width = W;
  cam.height = H;
  cam.model_id = 1;
  cam.fx = 64.0f;
  cam.fy = 64.0f;
  cam.cx = 32.0f;
  cam.cy = 32.0f;

  Trainer trainer;
  auto st = trainer.init(cfg, OrientedCropBox{}, {cam}, std::move(model), false);
  ASSERT_TRUE(st.has_value()) << st.error();

  std::vector<float> h_gt(3 * hw, 0.6f);
  std::vector<uint8_t> h_mask(hw, uint8_t(MaskBand::Solid));
  GpuBuffer<float> d_gt;
  GpuBuffer<uint8_t> d_mask;
  d_gt.upload(h_gt);
  d_mask.upload(h_mask);

  FrameBatchGpu batch{};
  batch.uid = 1;
  batch.camera_id = 1;
  batch.width = W;
  batch.height = H;
  batch.rgb_chw = d_gt.data();
  batch.mask_band = d_mask.data();

  int least_pri = 0, greatest_pri = 0;
  GSPLAT_CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&least_pri, &greatest_pri));
  cudaStream_t viewer_stream = nullptr;
  GSPLAT_CUDA_CHECK(cudaStreamCreateWithPriority(&viewer_stream, cudaStreamNonBlocking, greatest_pri));

  PhaseArena viewer_arena(32ULL << 20, 4ULL << 20);
  GpuBuffer<float> viewer_rgb;
  viewer_rgb.resize(3 * hw, viewer_stream);

  for (int it = 0; it < cfg.iterations; ++it) {
    auto res = trainer.step_frame(it, 0, batch, trainer.stream());
    ASSERT_TRUE(res.has_value()) << res.error();
    EXPECT_TRUE(std::isfinite(res->total_loss));

    {
      std::shared_lock<std::shared_mutex> access_lk(trainer.model_access_mutex());
      trainer.begin_model_read(viewer_stream);
      raster::CameraViewPod cpod{};
      cpod.model_id = 1;
      cpod.width = W;
      cpod.height = H;
      cpod.fx = 64.0f;
      cpod.fy = 64.0f;
      cpod.cx = 32.0f;
      cpod.cy = 32.0f;
      raster::GaussianViewPod gpod{};
      gpod.count = int(trainer.model().count());
      gpod.means = trainer.model().means.data();
      gpod.quats = trainer.model().quats.data();
      gpod.log_scales = trainer.model().log_scales.data();
      gpod.logit_opacities = trainer.model().logit_opacities.data();
      gpod.sh0 = trainer.model().sh0.data();
      gpod.sb_lobes = trainer.model().sb_lobes.data();
      gpod.num_sb_lobes = trainer.model().num_sb_lobes;
      gpod.free_mask = trainer.model().free_mask.data();
      raster::RasterForwardOut rout{};
      rout.rgb = viewer_rgb.data();
      viewer_arena.reset();
      ASSERT_TRUE(raster::rasterize_forward(
          cpod, gpod, viewer_arena.as_scratch_allocator(), rout, nullptr, viewer_stream));
      trainer.end_model_read(viewer_stream);
    }
  }

  GSPLAT_CUDA_CHECK(cudaStreamSynchronize(viewer_stream));
  GSPLAT_CUDA_CHECK(cudaStreamSynchronize(trainer.stream()));

  std::vector<float> h_vrgb;
  viewer_rgb.download(h_vrgb, viewer_stream);
  GSPLAT_CUDA_CHECK(cudaStreamSynchronize(viewer_stream));
  for (float v : h_vrgb) {
    EXPECT_TRUE(std::isfinite(v));
  }

  viewer_arena.release();
  GSPLAT_CUDA_CHECK(cudaStreamDestroy(viewer_stream));

  // Verify TrainingSession lock-free queries never block when modelMutex() is locked exclusively
  app::TrainingSession session;
  std::unique_lock<std::shared_mutex> mlk(session.modelMutex());
  EXPECT_FALSE(session.hasSplats());
  EXPECT_FALSE(session.hasRenderableContent());
  EXPECT_FALSE(session.hasTrainer());
  const app::ModelSummary ms = session.modelSummary();
  EXPECT_EQ(ms.splat_count, 0);
}

// ============================================================================
// 6. P0-P3 Regression Tests
// ============================================================================
TEST(RegressionTest, AppearancePlusRasterSkyboxJointFD) {
  const int W = 16, H = 16;
  const int P = W * H;

  raster::CameraViewPod cam{};
  cam.model_id = 1;
  cam.width = W;
  cam.height = H;
  cam.fx = 24.0f;
  cam.fy = 24.0f;
  cam.cx = 8.0f;
  cam.cy = 8.0f;
  cam.near_plane = 0.05f;
  cam.far_plane = 100.0f;

  // Single centered splat -> center pixels have 0 < alpha < 1, corners have alpha == 0 (pure sky).
  std::vector<float> h_means = {0.0f, 0.0f, 3.0f};
  std::vector<float> h_quats = {1.0f, 0.0f, 0.0f, 0.0f};
  std::vector<float> h_scales = {std::log(0.25f), std::log(0.25f), std::log(0.15f)};
  std::vector<float> h_opac = {0.4f};
  std::vector<float> h_sh0 = {0.3f, -0.2f, 0.1f};
  std::vector<uint8_t> h_free = {0};

  GpuBuffer<float> dm, dq, ds, dop, dsh;
  GpuBuffer<uint8_t> dfree;
  dm.upload(h_means); dq.upload(h_quats); ds.upload(h_scales);
  dop.upload(h_opac); dsh.upload(h_sh0); dfree.upload(h_free);

  raster::GaussianViewPod gpod{};
  gpod.count = 1;
  gpod.means = dm.data();
  gpod.quats = dq.data();
  gpod.log_scales = ds.data();
  gpod.logit_opacities = dop.data();
  gpod.sh0 = dsh.data();
  gpod.free_mask = dfree.data();

  SkyboxSH sky;
  sky.init(false);
  CameraFrameMeta meta{};
  meta.width = W; meta.height = H;
  meta.fx = cam.fx; meta.fy = cam.fy; meta.cx = cam.cx; meta.cy = cam.cy;
  meta.model_id = 1;

  GpuBuffer<float> d_bg;
  d_bg.resize(3 * P);
  sky.render_camera_bg(meta, W, H, d_bg.data());

  PhysicalAppearanceChain app;
  AppearanceConfig acfg{};
  acfg.enabled = true;
  acfg.grid_start_iter = 0;
  app.init(1, 1, acfg);
  // Set non-zero frame exposure (+0.5 EV) so appearance gain is non-trivial!
  std::vector<float> h_ev = {0.5f};
  GSPLAT_CUDA_CHECK(cudaMemcpy(app.exposure_ev_data(), h_ev.data(), sizeof(float), cudaMemcpyHostToDevice));

  PhaseArena arena(16ULL << 20, 4ULL << 20);
  GpuBuffer<float> raw_rgb, alpha, depth, corr_rgb, v_corr, v_raw, v_alpha, v_bg;
  raw_rgb.resize(3 * P); alpha.resize(P); depth.resize(P);
  corr_rgb.resize(3 * P); v_corr.resize(3 * P); v_raw.resize(3 * P);
  v_alpha.resize(P); v_bg.resize(3 * P);

  auto eval_loss_and_grad = [&](bool compute_grad) -> double {
    raster::RasterForwardOut fout{};
    fout.rgb = raw_rgb.data();
    fout.alpha = alpha.data();
    fout.expected_depth = depth.data();
    fout.bg_is_image = true;
    fout.bg_rgb = d_bg.data();
    arena.reset();
    raster::RasterSavedState saved{};
    EXPECT_TRUE(raster::rasterize_forward(
        cam, gpod, arena.as_scratch_allocator(), fout, compute_grad ? &saved : nullptr, nullptr));

    AppearanceForwardInput ain{};
    ain.frame_idx = 0; ain.lens_idx = 0; ain.iter = 500;
    ain.width = W; ain.height = H;
    ain.raw_rgb = raw_rgb.data();
    ain.alpha = alpha.data();
    ain.expected_depth = depth.data();
    ain.bg_rgb = d_bg.data();
    ain.bg_is_image = true;
    AppearanceForwardOutput aout{};
    aout.corrected_rgb = corr_rgb.data();
    app.forward(ain, aout);
    GSPLAT_CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> h_c, h_vc(3 * P);
    corr_rgb.download(h_c);
    double loss = 0.0;
    for (int i = 0; i < 3 * P; ++i) {
      double diff = double(h_c[i]) - 0.75;
      loss += 0.5 * diff * diff;
      h_vc[i] = float(diff);
    }
    if (!compute_grad) return loss;

    v_corr.upload(h_vc);
    v_alpha.zero();
    v_bg.zero();
    app.zero_grads();

    AppearanceBackwardInput abin{};
    abin.frame_idx = 0; abin.lens_idx = 0; abin.iter = 500;
    abin.width = W; abin.height = H;
    abin.raw_rgb = raw_rgb.data();
    abin.alpha = alpha.data();
    abin.expected_depth = depth.data();
    abin.bg_rgb = d_bg.data();
    abin.bg_is_image = true;
    abin.v_corrected_rgb = v_corr.data();

    AppearanceBackwardOutput about{};
    about.v_raw_rgb = v_raw.data();
    about.v_alpha_accum = v_alpha.data();
    about.v_bg_rgb_accum = v_bg.data();
    app.backward(abin, about);

    raster::RasterBackwardIn rbin{};
    rbin.v_rgb = v_raw.data();
    rbin.v_alpha = v_alpha.data();
    raster::GaussianGradOut rgout{};
    rgout.v_bg_rgb = v_bg.data();
    EXPECT_TRUE(raster::rasterize_backward(
        cam, gpod, saved, arena.as_scratch_allocator(), rbin, rgout, nullptr));
    GSPLAT_CUDA_CHECK(cudaDeviceSynchronize());
    return loss;
  };

  (void)eval_loss_and_grad(true);
  std::vector<float> h_an_bg;
  v_bg.download(h_an_bg);

  // Check pure-sky corner pixel (0,0) AND semi-transparent center pixel (8,8).
  const float eps = 1e-3f;
  for (int pix_idx : {0 * P + 0, 0 * P + (8 * W + 8), 2 * P + (8 * W + 8)}) {
    float orig = 0.0f;
    GSPLAT_CUDA_CHECK(cudaMemcpy(&orig, d_bg.data() + pix_idx, sizeof(float), cudaMemcpyDeviceToHost));
    float vp = orig + eps, vm = orig - eps;
    GSPLAT_CUDA_CHECK(cudaMemcpy(d_bg.data() + pix_idx, &vp, sizeof(float), cudaMemcpyHostToDevice));
    double lp = eval_loss_and_grad(false);
    GSPLAT_CUDA_CHECK(cudaMemcpy(d_bg.data() + pix_idx, &vm, sizeof(float), cudaMemcpyHostToDevice));
    double lm = eval_loss_and_grad(false);
    GSPLAT_CUDA_CHECK(cudaMemcpy(d_bg.data() + pix_idx, &orig, sizeof(float), cudaMemcpyHostToDevice));
    double fd = (lp - lm) / (2.0 * double(eps));
    EXPECT_NE(h_an_bg[pix_idx], 0.0f);
    EXPECT_NEAR(double(h_an_bg[pix_idx]), fd, 1e-2);
  }
}

TEST(RegressionTest, ZeroMeanGaugeExcludesEvalFrames) {
  PhysicalAppearanceChain app;
  AppearanceConfig cfg{};
  cfg.enabled = true;
  cfg.grid_start_iter = 0;
  const std::vector<uint8_t> train_mask = {1, 1, 1, 0};  // Frame 3 is held-out eval!
  app.init(4, 1, cfg, nullptr, &train_mask);

  for (int step = 0; step < 50; ++step) {
    const int f = step % 3;  // Train frames only
    app.zero_grads(nullptr, f, 0);
    // Apply identically signed biased EV gradient to all train frames!
    float g_ev = 0.5f;
    float g_col[3] = {0.4f, -0.2f, 0.1f};
    GSPLAT_CUDA_CHECK(cudaMemcpy(app.v_exposure_ev_data() + f, &g_ev, sizeof(float), cudaMemcpyHostToDevice));
    GSPLAT_CUDA_CHECK(cudaMemcpy(app.v_color_offset_data() + f * 3, g_col, 3 * sizeof(float), cudaMemcpyHostToDevice));
    app.step(step, 0.05f, nullptr, f, 0);
  }
  GSPLAT_CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<float> ev, col;
  app.download_exposure_ev(ev);
  app.download_color_offset(col);
  ASSERT_EQ(ev.size(), 4u);
  ASSERT_EQ(col.size(), 12u);

  // Held-out eval frame (3) stays strictly 0; train frames maintain zero mean.
  EXPECT_FLOAT_EQ(ev[3], 0.0f);
  EXPECT_FLOAT_EQ(col[3 * 3 + 0], 0.0f);
  EXPECT_FLOAT_EQ(col[3 * 3 + 1], 0.0f);
  EXPECT_FLOAT_EQ(col[3 * 3 + 2], 0.0f);
  EXPECT_NEAR(ev[0] + ev[1] + ev[2], 0.0f, 1e-4f);
}

TEST(RegressionTest, Fp32SparseAdamDynamicRangeAndSurfelQuatVjp) {
  // 1. Dynamic range + untouched early-exit + rendered_count_accum + SB clamp & layered LR
  {
    const int N = 3;
    std::vector<float> means(N * 3, 0.0f);
    std::vector<float> quats = {1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0};
    std::vector<float> scales(N * 3, std::log(0.1f));
    std::vector<float> opacs(N, 1.0f);
    std::vector<float> sh0(N * 3, 0.5f);
    std::vector<float> sb(N * 6, 0.0f);
    sb[0] = 1.245f; sb[1] = 1.245f; sb[2] = 1.245f;  // Hits +1.25 clamp on 1 step
    sb[3] = 1.0f; sb[5] = 0.5f;
    std::vector<uint8_t> free_mask(N, 0);
    std::vector<uint8_t> touched = {1, 1, 0};

    std::vector<float> v_sh0(N * 3, 0.0f);
    v_sh0[0 * 3 + 0] = 1e-2f;    // Large grad in same block
    v_sh0[1 * 3 + 0] = 1e-10f;   // Tiny grad in same block (would vanish under quant + eps=1e-8)
    v_sh0[2 * 3 + 0] = 5.0f;     // Untouched splat -> must NOT update!
    std::vector<float> v_sb(N * 6, 0.0f);
    v_sb[0] = -10.0f; v_sb[3] = 1.0f; v_sb[5] = 1.0f;

    GpuBuffer<float> dm, dq, ds, dop, dsh, dsb, dvm, dvq, dvs, dvop, dvsh, dvsb;
    GpuBuffer<uint8_t> dfree, dtouched;
    GpuBuffer<uint32_t> drc;
    dm.upload(means); dq.upload(quats); ds.upload(scales); dop.upload(opacs);
    dsh.upload(sh0); dsb.upload(sb); dfree.upload(free_mask); dtouched.upload(touched);
    dvm.resize(N * 3); dvm.zero();
    dvq.resize(N * 4); dvq.zero();
    dvs.resize(N * 3); dvs.zero();
    dvop.resize(N); dvop.zero();
    dvsh.upload(v_sh0); dvsb.upload(v_sb);
    drc.resize(N); drc.zero();

    JointAdamOptimizer opt;
    opt.init(N, 1);
    OptimizerConfig ocfg{};
    ocfg.sh0_lr = 0.01f;
    ocfg.sb_lr = 0.01f;
    ocfg.sb_start_iter = 0;

    OptimizerStepInput oin{};
    oin.iter = 10; oin.max_iters = 1000; oin.count = N; oin.num_sb_lobes = 1;
    oin.means = dm.data(); oin.quats = dq.data(); oin.log_scales = ds.data();
    oin.logit_opacities = dop.data(); oin.sh0 = dsh.data(); oin.sb_lobes = dsb.data();
    oin.v_means = dvm.data(); oin.v_quats = dvq.data(); oin.v_log_scales = dvs.data();
    oin.v_logit_opacities = dvop.data(); oin.v_sh0 = dvsh.data(); oin.v_sb_lobes = dvsb.data();
    oin.free_mask = dfree.data();
    oin.splat_touched = dtouched.data();
    oin.rendered_count_accum = drc.data();

    opt.step(ocfg, oin);

    std::vector<float> sh_after, sb_after;
    std::vector<uint32_t> steps, rc;
    dsh.download(sh_after);
    dsb.download(sb_after);
    opt.download_steps(steps, N);
    drc.download(rc);

    EXPECT_EQ(steps[0], 1u);
    EXPECT_EQ(steps[1], 1u);
    EXPECT_EQ(steps[2], 0u);
    EXPECT_EQ(rc[0], 1u);
    EXPECT_EQ(rc[1], 1u);
    EXPECT_EQ(rc[2], 0u);

    // Tiny grad 1e-10f still produced a full LR step (~0.01) under FP32 + eps=1e-15f!
    EXPECT_LT(sh_after[1 * 3 + 0], 0.495f);
    // Untouched splat unchanged!
    EXPECT_FLOAT_EQ(sh_after[2 * 3 + 0], 0.5f);
    // SB raw_rgb clamped <= 1.25f and theta took ~5x larger step than beta would at 1x
    EXPECT_LE(sb_after[0], 1.25f);
    EXPECT_FLOAT_EQ(sb_after[0], 1.25f);
    EXPECT_NEAR(1.0f - sb_after[3], 0.05f, 1e-3f);   // 5 * 0.01
    EXPECT_NEAR(0.5f - sb_after[5], 0.02f, 1e-3f);   // 2 * 0.01
  }
}

TEST(RegressionTest, MrnfSafeCameraCapsulesAndParallelSplit) {
  const int N = 6;
  // Two cameras 10m apart -> NO tunnel linking (0,0,0) and (10,0,0)!
  const std::vector<float> cams = {0.0f, 0.0f, 0.0f, 10.0f, 0.0f, 0.0f};
  std::vector<float> means = {
      0.05f, 0.0f, 0.0f,  // 0: inside cam0 sphere -> pruned by capsule!
      5.0f, 0.0f, 0.0f,   // 1: midpoint between far cameras -> MUST NOT be pruned!
      2.0f, 0.0f, 2.0f,   // 2: regular active splat
      2.0f, 0.5f, 2.0f,   // 3: split parent
      2.0f, -0.5f, 2.0f,  // 4: retiree
      2.2f, 0.0f, 2.0f};  // 5: outside cropbox split parent

  std::vector<float> scales(N * 3, std::log(0.1f));
  std::vector<float> quats(N * 4, 0.0f);
  for (int i = 0; i < N; ++i) quats[i * 4 + 0] = 1.0f;
  std::vector<float> opac(N, 1.0f), sh0(N * 3, 0.3f);
  std::vector<uint8_t> free_mask(N, 0);
  std::vector<float> err = {0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f};
  std::vector<float> w = {1.0f, 1.0f, 2.0f, 2.0f, 1e-3f, 1.0f};
  std::vector<float> bp = {0.5f, 0.5f, 0.5f, 0.5f, 1e-4f, 0.5f};
  std::vector<uint32_t> rc(N, 5u);

  GpuBuffer<float> gm, gq, gs, gop, gsh, gerr, gw, gbp;
  GpuBuffer<uint8_t> gf;
  GpuBuffer<uint32_t> grc;
  gm.upload(means); gq.upload(quats); gs.upload(scales); gop.upload(opac); gsh.upload(sh0);
  gf.upload(free_mask); gerr.upload(err); gw.upload(w);
  gbp.upload(bp); grc.upload(rc);

  MrnfModelBuffers mb{};
  mb.count = N; mb.num_sb_lobes = 0; mb.scene_scale = 2.0f;
  mb.means = gm.data(); mb.quats = gq.data(); mb.log_scales = gs.data();
  mb.logit_opacities = gop.data(); mb.sh0 = gsh.data(); mb.free_mask = gf.data();
  mb.splat_error_accum = gerr.data(); mb.splat_weight_accum = gw.data();
  mb.blend_peak_accum = gbp.data(); mb.rendered_count_accum = grc.data();

  MrnfController mrnf;
  mrnf.init(N, N, 100, cams);

  MrnfConfig cfg{};
  cfg.max_cap = N;
  cfg.refine_every = 100;
  cfg.camera_capsule_radius_m = 0.15f;

  OrientedCropBox box{};
  box.enabled = true;
  box.center[0] = 3.0f; box.center[2] = 1.0f;
  box.half_extent[0] = 2.5f; box.half_extent[1] = 2.0f; box.half_extent[2] = 2.0f;

  GpuBuffer<int> reset_slots;

  // Splat 0 pruned by capsule, splat 1 midpoint survives, freed slot refilled by split!
  MrnfRefineStats s1 = mrnf.refine(500, cfg, box, mb, reset_slots);
  EXPECT_EQ(s1.pruned_capsule, 1);
  EXPECT_GE(s1.split_created, 1);
  std::vector<uint8_t> hf;
  gf.download(hf);
  EXPECT_EQ(hf[0], 0u);  // Refilled by split from slot 3 or 5
  EXPECT_EQ(hf[1], 0u);  // Midpoint survived!
  std::vector<int> h_resets;
  reset_slots.download(h_resets);
  for (int k = 0; k + 1 < int(h_resets.size()); k += 2) {
    EXPECT_NE(h_resets[k], h_resets[k + 1]);  // parent != target
  }
}

TEST(RegressionTest, WideAngleFisheyeCropboxSkyClosedAndCoupledFreeSpaceFD) {
  // 1. Wide-angle fisheye (>100 deg) cropbox check + !bg_is_image Sky zeroing
  {
    const int W = 64, H = 64;
    const int hw = W * H;
    raster::CameraViewPod cam{};
    cam.model_id = 5;
    cam.width = W; cam.height = H;
    cam.fx = 15.0f; cam.fy = 15.0f;
    cam.cx = 32.0f; cam.cy = 32.0f;

    // Pixel (4, 32): u = (4.5 - 32)/15 = -1.833 rad (~105 deg off-axis!).
    // Depth = 2.0m along ray -> world ~ (-1.93, 0, -0.52).
    OrientedCropBox box{};
    box.enabled = true;
    box.center[0] = -2.0f; box.center[1] = 0.0f; box.center[2] = -0.5f;
    box.half_extent[0] = 0.5f; box.half_extent[1] = 0.5f; box.half_extent[2] = 0.5f;

    std::vector<float> h_pred(3 * hw, 0.2f), h_gt(3 * hw, 0.8f);
    std::vector<float> h_alpha(hw, 0.9f), h_ed(hw, 0.9f * 2.0f);
    std::vector<uint8_t> h_mask(hw, uint8_t(MaskBand::Solid));
    h_mask[32 * W + 32] = uint8_t(MaskBand::Sky);

    GpuBuffer<float> d_pred, d_gt, d_a, d_ed, d_vrgb, d_va;
    GpuBuffer<uint8_t> d_mask;
    d_pred.upload(h_pred); d_gt.upload(h_gt);
    d_a.upload(h_alpha); d_ed.upload(h_ed); d_mask.upload(h_mask);
    d_vrgb.resize(3 * hw); d_va.resize(hw);

    PhotometricLossConfig cfg{};
    cfg.lambda_dssim = 0.0f; cfg.gradient_loss_weight = 0.0f;
    cfg.thin_structure_weight = 0.0f;
    cfg.use_mask = true; cfg.crop_to_cropbox = true; cfg.cropbox_loss_weight = 0.01f;

    PhotometricLossInput in{};
    in.width = W; in.height = H;
    in.camera = cam; in.cropbox = box;
    in.corrected_rgb = d_pred.data(); in.gt_rgb = d_gt.data();
    in.alpha = d_a.data(); in.expected_depth = d_ed.data();
    in.mask_band = d_mask.data(); in.bg_is_image = false;

    PhotometricLossOutput out{};
    out.v_corrected_rgb = d_vrgb.data();
    out.v_alpha = d_va.data();

    PhotometricLossRunner runner;
    runner.compute(cfg, in, out);
    std::vector<float> g_rgb;
    d_vrgb.download(g_rgb);

    // Wide-angle pixel (4, 32) is INSIDE cropbox -> full un-damped L1 grad (~ -1/(3*hw)),
    // while center pixel (32, 32) is Sky with !bg_is_image -> 0 grad!
    const float full_l1_grad = -1.0f / float(3 * hw);
    EXPECT_NEAR(g_rgb[32 * W + 4], full_l1_grad, 1e-6f);
    EXPECT_FLOAT_EQ(g_rgb[32 * W + 32], 0.0f);
  }
}

TEST(RegressionTest, DiffuseEvaluatorExcludesSkyAndSogSkyboxPreservation) {
  // 1. DiffuseEvaluator excludes MaskBand::Sky completely
  {
    const int W = 32, H = 32;
    const int hw = W * H;
    std::vector<float> h_pred(3 * hw, 0.5f), h_gt(3 * hw, 0.5f);
    std::vector<uint8_t> h_mask(hw, uint8_t(MaskBand::Solid));
    for (int y = 0; y < 16; ++y) {
      for (int x = 0; x < W; ++x) {
        h_mask[y * W + x] = uint8_t(MaskBand::Sky);
        for (int c = 0; c < 3; ++c) {
          h_pred[c * hw + (y * W + x)] = 0.0f;
          h_gt[c * hw + (y * W + x)] = 1.0f;
        }
      }
    }
    for (int x = 0; x < W; ++x) {
      h_mask[16 * W + x] = uint8_t(MaskBand::Transition);
    }

    GpuBuffer<float> d_pred, d_gt;
    GpuBuffer<uint8_t> d_mask;
    d_pred.upload(h_pred); d_gt.upload(h_gt); d_mask.upload(h_mask);

    DiffuseEvaluator eval;
    float psnr = 0.0f, ssim = 0.0f, l1 = 1.0f;
    eval.compute_image_metrics(W, H, d_pred.data(), d_gt.data(), d_mask.data(), true, psnr, ssim, l1);
    EXPECT_FLOAT_EQ(l1, 0.0f);
    EXPECT_GE(psnr, 99.0f);
  }

  // 2. SOG with background preserves large skybox shell scales + antialias=false (mip_filter=false)
  {
    const auto dir = std::filesystem::temp_directory_path() / "geosun_test_reg_sog";
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir, ec);

    std::vector<float> xyz, rgb_u8;
    std::vector<uint8_t> cols;
    for (int i = 0; i < 64; ++i) {
      xyz.push_back(float(i % 4) * 0.5f + 10.0f);
      xyz.push_back(float((i / 4) % 4) * 0.5f - 5.0f);
      xyz.push_back(float(i / 16) * 0.5f + 2.0f);
      cols.push_back(120); cols.push_back(160); cols.push_back(200);
    }
    GaussianModel model;
    model.init_from_points(xyz, cols, 0, 0.5f);
    SkyboxSH sky;
    sky.init(false);

    const auto sog_bg_path = dir / "reg_with_bg.sog";
    ASSERT_TRUE(write_sog_with_background(sog_bg_path, model, sky, 80.0f, 16, 32).has_value());

    // Check raw STORE archive contains "\"antialias\":false"
    std::ifstream ifs(sog_bg_path, std::ios::binary | std::ios::ate);
    ASSERT_TRUE(ifs.good());
    const size_t fsz = size_t(ifs.tellg());
    ifs.seekg(0, std::ios::beg);
    std::string raw(fsz, '\0');
    ifs.read(raw.data(), std::streamsize(fsz));
    EXPECT_NE(raw.find("\"antialias\":false"), std::string::npos);

    GaussianModel loaded;
    ASSERT_TRUE(read_sog(sog_bg_path, loaded).has_value());
    EXPECT_EQ(loaded.count(), 64u + 16u * 32u);

    std::vector<float> ls;
    loaded.log_scales.download(ls);
    float min_s = 1e9f, max_s = 0.0f;
    for (float v : ls) {
      float s = std::exp(v);
      min_s = std::min(min_s, s);
      max_s = std::max(max_s, s);
    }
    // Foreground ~ 0.5m, skybox tangent scale at r=80m ~ 0.85 * 80 * (pi/16) ~ 13.3m
    EXPECT_LT(min_s, 1.0f);
    EXPECT_GT(max_s, 10.0f);

    std::filesystem::remove_all(dir, ec);
  }
}

TEST(OptimAndMrnfTest, MrnfSplitPreservesMidAxisAndOpacity) {
  const int cap = 4;
  std::vector<float> cam_centers = {0.0f, 0.0f, 0.0f};
  MrnfController mrnf;
  mrnf.init(cap, 1, 100, cam_centers);

  std::vector<float> means(cap * 3, 0.0f);
  means[2] = 2.0f;
  // Distinct scales: k_max=0 (0.40), k_mid=1 (0.20), k_min=2 (0.02)
  std::vector<float> scales(cap * 3, 0.0f);
  scales[0] = std::log(0.40f);
  scales[1] = std::log(0.20f);
  scales[2] = std::log(0.02f);
  std::vector<float> quats(cap * 4, 0.0f);
  for (int i = 0; i < cap; ++i) quats[i * 4 + 0] = 1.0f;
  std::vector<float> opacs(cap, 0.0f);  // parent sigmoid(0) = 0.5
  std::vector<float> sh0(cap * 3, 0.3f);
  std::vector<uint8_t> free_mask(cap, 1u);
  free_mask[0] = 0u;
  std::vector<float> err(cap, 0.0f);
  err[0] = 1.0f;
  std::vector<float> w(cap, 0.0f);
  w[0] = 1.0f;
  std::vector<uint32_t> rcnt(cap, 0u);
  rcnt[0] = 10u;

  GpuBuffer<float> g_m, g_q, g_s, g_op, g_sh, g_err, g_w;
  GpuBuffer<uint8_t> g_f;
  GpuBuffer<uint32_t> g_rc;
  g_m.upload(means); g_q.upload(quats); g_s.upload(scales);
  g_op.upload(opacs); g_sh.upload(sh0); g_f.upload(free_mask);
  g_err.upload(err); g_w.upload(w); g_rc.upload(rcnt);

  MrnfModelBuffers mb{};
  mb.count = 1;
  mb.num_sb_lobes = 0;
  mb.scene_scale = 2.0f;
  mb.means = g_m.data();
  mb.quats = g_q.data();
  mb.log_scales = g_s.data();
  mb.logit_opacities = g_op.data();
  mb.sh0 = g_sh.data();
  mb.free_mask = g_f.data();
  mb.splat_error_accum = g_err.data();
  mb.splat_weight_accum = g_w.data();
  mb.rendered_count_accum = g_rc.data();

  MrnfConfig mcfg{};
  mcfg.max_cap = 4;
  mcfg.refine_every = 100;
  mcfg.opacity_decay = 0.0f;
  mcfg.scale_decay = 0.0f;

  GpuBuffer<int> reset_slots;
  MrnfRefineStats stats = mrnf.refine(200, mcfg, OrientedCropBox{}, mb, reset_slots);
  ASSERT_EQ(stats.split_created, 1);
  ASSERT_EQ(mb.count, 2);

  // Strict Rank-1 covariance-preserving split along longest axis (k_max = 1/sqrt(2)):
  //   axis 0 (longest): s_child = 0.40 / sqrt(2), |dl| = s_child -> s_child^2 + dl^2 == 0.40^2
  //   axes 1 & 2 (mid & thin normal): preserved at 1.0x with zero displacement
  //   Opacity: 1 - (1 - 0.5)^{1/sqrt(2)}
  std::vector<float> out_m, out_s, out_op;
  g_m.download(out_m);
  g_s.download(out_s);
  g_op.download(out_op);
  const float k_max = 1.0f / std::sqrt(2.0f);
  const float expected_op = 1.0f - std::pow(1.0f - 0.5f, k_max);
  for (int idx : {0, 1}) {
    EXPECT_NEAR(std::exp(out_s[idx * 3 + 0]), 0.40f * k_max, 1e-4f);
    EXPECT_NEAR(std::exp(out_s[idx * 3 + 1]), 0.20f, 1e-4f);
    EXPECT_NEAR(std::exp(out_s[idx * 3 + 2]), 0.02f, 1e-4f);
    const float got_op = 1.0f / (1.0f + std::exp(-out_op[idx]));
    EXPECT_NEAR(got_op, expected_op, 1e-4f);
  }
  // Exact 2nd-moment & unimodal center density check along split axis X:
  const float dx = 0.5f * std::abs(out_m[1 * 3 + 0] - out_m[0 * 3 + 0]);
  const float s_child_x = std::exp(out_s[0 * 3 + 0]);
  EXPECT_NEAR(s_child_x * s_child_x + dx * dx, 0.40f * 0.40f, 1e-4f);
  EXPECT_LE(dx / s_child_x, 1.0f + 1e-4f);
  EXPECT_NEAR(out_m[0 * 3 + 1], 0.0f, 1e-5f);
  EXPECT_NEAR(out_m[1 * 3 + 1], 0.0f, 1e-5f);
  EXPECT_NEAR(out_m[0 * 3 + 2], 2.0f, 1e-5f);
  EXPECT_NEAR(out_m[1 * 3 + 2], 2.0f, 1e-5f);
}

TEST(TrainerEndToEndTest, ReaderDoneRingSaturationAndViewerAdmission) {
  const int W = 32, H = 32;
  const int hw = W * H;

  TrainConfig cfg{};
  cfg.iterations = 12;
  cfg.use_skybox = true;
  cfg.use_mask = false;
  cfg.use_depth_loss = false;
  cfg.use_normal_loss = false;
  cfg.use_exposure_correction = false;
  cfg.max_cap = 1000;

  std::vector<float> pts = {0.0f, 0.0f, 2.5f, 0.2f, -0.1f, 2.8f, -0.2f, 0.2f, 3.0f};
  std::vector<uint8_t> cols(pts.size(), 160);
  GaussianModel model;
  model.init_from_points(pts, cols, 0, 0.5f);

  CameraFrameMeta cam{};
  cam.uid = 1;
  cam.camera_id = 1;
  cam.image_id = 1;
  cam.width = W;
  cam.height = H;
  cam.model_id = 1;
  cam.fx = 32.0f;
  cam.fy = 32.0f;
  cam.cx = 16.0f;
  cam.cy = 16.0f;

  Trainer trainer;
  ASSERT_TRUE(trainer.init(cfg, OrientedCropBox{}, {cam}, std::move(model), false).has_value());

  std::vector<float> h_gt(3 * hw, 0.5f);
  GpuBuffer<float> d_gt;
  d_gt.upload(h_gt);
  FrameBatchGpu batch{};
  batch.uid = 1;
  batch.camera_id = 1;
  batch.width = W;
  batch.height = H;
  batch.rgb_chw = d_gt.data();

  cudaStream_t viewer_stream = nullptr;
  ASSERT_EQ(cudaStreamCreateWithFlags(&viewer_stream, cudaStreamNonBlocking), cudaSuccess);

  // Saturate kReaderDoneRing=8 consecutively (>8 reads without an intervening step)
  for (int i = 0; i < 16; ++i) {
    std::shared_lock<std::shared_mutex> access_lk(trainer.model_access_mutex());
    trainer.begin_model_read(viewer_stream);
    trainer.end_model_read(viewer_stream);
  }

  // Concurrent ViewerAdmission prepare/acquire + model_access_mutex reads during step_frame loop
  std::atomic<bool> stop_viewer{false};
  std::thread viewer_thread([&]() {
    while (!stop_viewer.load(std::memory_order_acquire)) {
      trainer.prepare_viewer_read();
      {
        std::shared_lock<std::shared_mutex> access_lk(trainer.model_access_mutex());
        trainer.notify_viewer_acquired();
        trainer.begin_model_read(viewer_stream);
        trainer.end_model_read(viewer_stream);
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(4));
    }
  });

  for (int it = 0; it < cfg.iterations; ++it) {
    auto res = trainer.step_frame(it, 0, batch, trainer.stream());
    ASSERT_TRUE(res.has_value()) << res.error();
    EXPECT_TRUE(std::isfinite(res->total_loss));
  }
  stop_viewer.store(true, std::memory_order_release);
  viewer_thread.join();

  GSPLAT_CUDA_CHECK(cudaStreamSynchronize(trainer.stream()));
  GSPLAT_CUDA_CHECK(cudaStreamSynchronize(viewer_stream));
  GSPLAT_CUDA_CHECK(cudaStreamDestroy(viewer_stream));
}

TEST(PhysicalAppearanceChainTest, AutoLrMatchesMasterScaleAndEliminatesExposureSwing) {
  PhysicalAppearanceChain chain;
  AppearanceConfig cfg{};
  cfg.enabled = true;
  cfg.auto_lr = true;
  cfg.num_train_views = 200;
  cfg.total_iterations = 20000;
  cfg.reference_lr = 0.002f;
  cfg.grid_start_iter = 200;
  cfg.glare_start_iter = 50;
  cfg.light_smooth_weight = 0.0f;
  cfg.light_l2_weight = 0.0f;
  cfg.light_depth_smooth_weight = 0.0f;
  cfg.bilateral_smooth_weight = 0.0f;
  cfg.bilateral_zero_prior_weight = 0.0f;
  cfg.glare_tv_weight = 0.0f;

  // Frame 3 is eval (train_mask = 0); Frames 0..2 are train (train_mask = 1)
  const std::vector<uint8_t> train_mask = {1u, 1u, 1u, 0u};
  chain.init(4, 2, cfg, nullptr, &train_mask);

  // Inject +1 gradient on frame 0 exposure and spatially varying gradient within each bilateral channel slice
  const std::vector<float> h_exp_grad = {-1.0f, 1.0f, 0.0f, 0.0f};
  std::vector<float> h_bilat_f0(AppearanceConfig::kBilatGridSliceSize);
  std::vector<float> h_bilat_f1(AppearanceConfig::kBilatGridSliceSize);
  constexpr int kChannelVol =
      AppearanceConfig::kBilatGridX * AppearanceConfig::kBilatGridY * AppearanceConfig::kBilatGridZ;
  for (int i = 0; i < AppearanceConfig::kBilatGridSliceSize; ++i) {
    const bool first_half = ((i % kChannelVol) < (kChannelVol / 2));
    h_bilat_f0[size_t(i)] = first_half ? -1.0f : 1.0f;
    h_bilat_f1[size_t(i)] = first_half ? 1.0f : -1.0f;
  }

  for (int step = 0; step < 2; ++step) {
    const int fidx = (step == 0) ? 0 : 1;
    chain.zero_grads();
    GSPLAT_CUDA_CHECK(cudaMemcpy(
        chain.v_exposure_ev_data() + fidx, &h_exp_grad[fidx], sizeof(float), cudaMemcpyHostToDevice));
    GSPLAT_CUDA_CHECK(cudaMemcpy(
        chain.v_bilateral_grids_data() + size_t(fidx) * AppearanceConfig::kBilatGridSliceSize,
        (fidx == 0) ? h_bilat_f0.data() : h_bilat_f1.data(),
        AppearanceConfig::kBilatGridSliceSize * sizeof(float),
        cudaMemcpyHostToDevice));
    chain.step(250 + step, 0.002f, nullptr, fidx, 0);
  }
  GSPLAT_CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<float> h_exp, h_bilat;
  chain.download_exposure_ev(h_exp);
  chain.download_bilateral_grids(h_bilat);
  ASSERT_EQ(h_exp.size(), 4u);
  // Master auto_lr uses lr_exp ~= 0.15 * 0.5 ~= 0.075 (NOT 0.002), and zero-mean gauge holds across train frames
  EXPECT_GT(h_exp[0], 0.03f);
  EXPECT_LT(h_exp[1], -0.03f);
  EXPECT_NEAR(h_exp[0] + h_exp[1] + h_exp[2], 0.0f, 1e-5f);
  EXPECT_GT(h_bilat[0], 0.03f);
  EXPECT_LT(h_bilat[AppearanceConfig::kBilatGridSliceSize - 1], -0.03f);

  // Per-frame bilateral grid slice must stay strictly zero-mean even when auto_lr = true
  constexpr int kBilatVol =
      AppearanceConfig::kBilatGridX * AppearanceConfig::kBilatGridY * AppearanceConfig::kBilatGridZ;
  for (int ch = 0; ch < 3; ++ch) {
    double slice_sum = 0.0;
    for (int j = 0; j < kBilatVol; ++j) {
      slice_sum += h_bilat[size_t(ch * kBilatVol + j)];
    }
    EXPECT_NEAR(slice_sum / double(kBilatVol), 0.0, 1e-4);
  }

  // Unconditional mid-depth light_grid anchor prevents negative mid-depth drift too
  std::vector<float> h_lgrad(AppearanceConfig::kLightGridSize, 1.0f);  // Positive grad pushes light_ev negative
  chain.zero_grads();
  GSPLAT_CUDA_CHECK(cudaMemcpy(
      chain.v_light_grids_data(), h_lgrad.data(),
      AppearanceConfig::kLightGridSize * sizeof(float), cudaMemcpyHostToDevice));
  chain.step(252, 0.002f, nullptr, 0, 0);
  std::vector<float> h_light;
  chain.download_light_grids(h_light);
  constexpr int kPlane = AppearanceConfig::kLightGridX * AppearanceConfig::kLightGridY;
  double mid_sum = 0.0;
  for (int z = AppearanceConfig::kLightGridZ / 4; z < AppearanceConfig::kLightGridZ / 2; ++z) {
    for (int p = 0; p < kPlane; ++p) {
      mid_sum += h_light[size_t(z * kPlane + p)];
    }
  }
  EXPECT_NEAR(mid_sum / double((AppearanceConfig::kLightGridZ / 2 - AppearanceConfig::kLightGridZ / 4) * kPlane), 0.0, 1e-4);

  // Verify Charbonnier TV + chroma reg + dynamic dc_max_rgb + EvalAppearanceOverride run cleanly
  cfg.bilateral_tv_weight = 10.0f;
  cfg.bilateral_chroma_weight = 0.05f;
  PhysicalAppearanceChain charb_chain;
  charb_chain.init(4, 2, cfg, nullptr, &train_mask);
  GSPLAT_CUDA_CHECK(cudaMemcpy(
      charb_chain.v_bilateral_grids_data(), h_bilat_f0.data(),
      AppearanceConfig::kBilatGridSliceSize * sizeof(float), cudaMemcpyHostToDevice));
  charb_chain.step(260, 0.002f, nullptr, 0, 0);
  std::vector<float> h_charb;
  charb_chain.download_bilateral_grids(h_charb);
  EXPECT_TRUE(std::isfinite(h_charb[0]));

  // Verify EvalAppearanceOverride + PhotoAligned PSNR match known exposure shift
  const int W = 32, H = 32;
  const int hw = W * H;
  std::vector<float> pred(3 * hw, 0.25f), gt(3 * hw, 0.50f);
  GpuBuffer<float> d_pred, d_gt, d_corr;
  d_pred.upload(pred); d_gt.upload(gt);
  float raw_psnr = 0.0f, raw_ssim = 0.0f, raw_l1 = 0.0f, raw_bias = 0.0f, pa_psnr = 0.0f;
  DiffuseEvaluator ev;
  ev.compute_image_metrics(W, H, d_pred.data(), d_gt.data(), nullptr, false,
                           raw_psnr, raw_ssim, raw_l1, nullptr, &raw_bias, &pa_psnr);
  EXPECT_NEAR(raw_bias, -0.25f, 1e-4f);
  EXPECT_GT(pa_psnr, 50.0f);

  // Verify clamp_output=true clamps forward [0,1] and blocks out-of-range saturation gradients
  cfg.clamp_output = true;
  PhysicalAppearanceChain clamp_chain;
  clamp_chain.init(1, 1, cfg);
  std::vector<float> over_raw(3 * 4, 2.0f);
  std::vector<float> ones_a(4, 1.0f);
  std::vector<float> neg_grad(3 * 4, -1.0f);
  std::vector<float> pos_grad(3 * 4, 1.0f);
  GpuBuffer<float> d_over, d_a, d_out, d_vg, d_vraw;
  d_over.upload(over_raw);
  d_a.upload(ones_a);
  d_out.resize(3 * 4);
  d_vraw.resize(3 * 4);
  AppearanceForwardInput afi{};
  afi.width = 2; afi.height = 2; afi.raw_rgb = d_over.data(); afi.alpha = d_a.data();
  AppearanceForwardOutput afo{};
  afo.corrected_rgb = d_out.data();
  clamp_chain.forward(afi, afo);
  std::vector<float> h_clamped;
  d_out.download(h_clamped);
  EXPECT_FLOAT_EQ(h_clamped[0], 1.0f);

  // Gradient -1.0 at out_raw=2.0 >= 1.0 pushes further >1 -> blocked to 0
  d_vg.upload(neg_grad);
  AppearanceBackwardInput abi{};
  abi.width = 2; abi.height = 2; abi.raw_rgb = d_over.data(); abi.alpha = d_a.data();
  abi.v_corrected_rgb = d_vg.data();
  AppearanceBackwardOutput abo{};
  abo.v_raw_rgb = d_vraw.data();
  clamp_chain.zero_grads();
  clamp_chain.backward(abi, abo);
  std::vector<float> h_vr;
  d_vraw.download(h_vr);
  EXPECT_FLOAT_EQ(h_vr[0], 0.0f);

  // Gradient +1.0 restores below 1 -> passes through
  d_vg.upload(pos_grad);
  clamp_chain.zero_grads();
  clamp_chain.backward(abi, abo);
  d_vraw.download(h_vr);
  EXPECT_FLOAT_EQ(h_vr[0], 1.0f);
}

TEST(PhysicalAppearanceChainTest, DisabledBackwardPreservesZeroRawAndBackgroundGrads) {
  const int W = 2, H = 2;
  const int hw = W * H;

  AppearanceConfig cfg{};
  cfg.enabled = false;
  PhysicalAppearanceChain chain;
  chain.init(1, 1, cfg);

  // Pixel 0: empty hole over bright skybox bg (raw == T_bg * bg -> diff_fg == 0)
  // Pixel 1: pure black opaque splat (raw == 0, alpha == 1 -> diff_fg == 0)
  // Pixel 2: Sky mask -> must zero gradient
  // Pixel 3: Ignore mask -> must zero gradient
  std::vector<float> h_bg(3 * hw, 0.8f);
  std::vector<float> h_raw(3 * hw, 0.0f);
  for (int c = 0; c < 3; ++c) {
    h_raw[c * hw + 0] = 0.8f;  // alpha=0, raw == bg
    h_raw[c * hw + 1] = 0.0f;  // alpha=1, black splat
    h_raw[c * hw + 2] = 0.5f;
    h_raw[c * hw + 3] = 0.5f;
  }
  std::vector<float> h_alpha = {0.0f, 1.0f, 0.2f, 0.9f};
  std::vector<uint8_t> h_mask = {
      static_cast<uint8_t>(MaskBand::Solid),
      static_cast<uint8_t>(MaskBand::Transition),
      static_cast<uint8_t>(MaskBand::Sky),
      static_cast<uint8_t>(MaskBand::Ignore),
  };
  std::vector<float> h_vc(3 * hw, 0.0f), h_vs(3 * hw, 0.0f);
  for (int c = 0; c < 3; ++c) {
    for (int p = 0; p < hw; ++p) {
      h_vc[c * hw + p] = 0.25f * float(c + 1);
      h_vs[c * hw + p] = -0.10f * float(p + 1);
    }
  }

  GpuBuffer<float> d_raw, d_alpha, d_bg, d_vc, d_vs, d_vraw;
  GpuBuffer<uint8_t> d_mask;
  d_raw.upload(h_raw);
  d_alpha.upload(h_alpha);
  d_bg.upload(h_bg);
  d_vc.upload(h_vc);
  d_vs.upload(h_vs);
  d_mask.upload(h_mask);
  d_vraw.resize(3 * hw);
  d_vraw.zero();

  AppearanceBackwardInput abi{};
  abi.width = W;
  abi.height = H;
  abi.raw_rgb = d_raw.data();
  abi.alpha = d_alpha.data();
  abi.bg_rgb = d_bg.data();
  abi.bg_is_image = true;
  abi.mask_band = d_mask.data();
  abi.v_corrected_rgb = d_vc.data();
  abi.v_spatially_lit_rgb = d_vs.data();

  AppearanceBackwardOutput abo{};
  abo.v_raw_rgb = d_vraw.data();

  chain.backward(abi, abo);
  GSPLAT_CUDA_CHECK(cudaDeviceSynchronize());

  std::vector<float> h_vraw;
  d_vraw.download(h_vraw);
  for (int c = 0; c < 3; ++c) {
    // Solid (p=0, empty over bg) and Transition (p=1, black splat) MUST keep vc + vs
    EXPECT_NEAR(h_vraw[c * hw + 0], h_vc[c * hw + 0] + h_vs[c * hw + 0], 1e-6f);
    EXPECT_NEAR(h_vraw[c * hw + 1], h_vc[c * hw + 1] + h_vs[c * hw + 1], 1e-6f);
    // Sky (p=2) and Ignore (p=3) MUST be zeroed
    EXPECT_FLOAT_EQ(h_vraw[c * hw + 2], 0.0f);
    EXPECT_FLOAT_EQ(h_vraw[c * hw + 3], 0.0f);
  }
}

TEST(OptimAndMrnfTest, CosineExchangeTaperAndPlanarSurfelGate) {
  // 1) Real-scene MRNF (max_cap > 64) below cap: (0.5x max, 0.85x mid/min, 0.6*op) & skips retire_low_peak
  const int cap = 128;
  const std::vector<float> cam_centers = {0.0f, 0.0f, 0.0f};
  MrnfController mrnf;
  mrnf.init(cap, 4, 100, cam_centers);

  std::vector<float> means(cap * 3, 0.0f);
  means[2] = 2.0f;
  means[1 * 3 + 2] = 2.5f;
  std::vector<float> scales(cap * 3, std::log(0.10f));
  scales[0] = std::log(0.40f);
  scales[1] = std::log(0.20f);
  scales[2] = std::log(0.02f);
  std::vector<float> quats(cap * 4, 0.0f);
  for (int i = 0; i < cap; ++i) quats[i * 4 + 0] = 1.0f;
  std::vector<float> opacs(cap, 0.0f);  // parent 0 sigmoid(0) = 0.5
  opacs[1] = 1.0f;
  std::vector<float> sh0(cap * 3, 0.3f);
  std::vector<uint8_t> free_mask(cap, 1u);
  free_mask[0] = 0u;
  free_mask[1] = 0u;
  std::vector<float> err(cap, 0.0f);
  err[0] = 1.0f;
  std::vector<float> w(cap, 0.0f);
  w[0] = 1.0f;
  w[1] = 1e-6f;  // Low peak on splat 1 -> MUST NOT retire below cap!
  std::vector<float> bp(cap, 0.0f);
  std::vector<uint32_t> rcnt(cap, 10u);

  GpuBuffer<float> g_m, g_q, g_s, g_op, g_sh, g_err, g_w, g_bp;
  GpuBuffer<uint8_t> g_f;
  GpuBuffer<uint32_t> g_rc;
  g_m.upload(means); g_q.upload(quats); g_s.upload(scales);
  g_op.upload(opacs); g_sh.upload(sh0); g_f.upload(free_mask);
  g_err.upload(err); g_w.upload(w); g_bp.upload(bp); g_rc.upload(rcnt);

  MrnfModelBuffers mb{};
  mb.count = 2;
  mb.num_sb_lobes = 0;
  mb.scene_scale = 2.0f;
  mb.means = g_m.data();
  mb.quats = g_q.data();
  mb.log_scales = g_s.data();
  mb.logit_opacities = g_op.data();
  mb.sh0 = g_sh.data();
  mb.free_mask = g_f.data();
  mb.splat_error_accum = g_err.data();
  mb.splat_weight_accum = g_w.data();
  mb.blend_peak_accum = g_bp.data();
  mb.rendered_count_accum = g_rc.data();

  MrnfConfig mcfg{};
  mcfg.max_cap = cap;
  mcfg.refine_every = 100;
  mcfg.opacity_decay = 0.0f;
  mcfg.scale_decay = 0.0f;

  GpuBuffer<int> reset_slots;
  MrnfRefineStats stats = mrnf.refine(2000, mcfg, OrientedCropBox{}, mb, reset_slots);
  EXPECT_EQ(stats.retired_dead_zone, 0);
  EXPECT_EQ(stats.exchanged_slots, 0);
  ASSERT_EQ(stats.split_created, 1);

  // Unified strict Rank-1 split (identical below cap and at cap, zero target_cap > 64 branching!)
  std::vector<float> out_s, out_op;
  g_s.download(out_s);
  g_op.download(out_op);
  const float k_max = 1.0f / std::sqrt(2.0f);
  EXPECT_NEAR(std::exp(out_s[0]), 0.40f * k_max, 1e-4f);
  EXPECT_NEAR(std::exp(out_s[1]), 0.20f, 1e-4f);
  EXPECT_NEAR(std::exp(out_s[2]), 0.02f, 1e-4f);
  EXPECT_NEAR(1.0f / (1.0f + std::exp(-out_op[0])), 1.0f - std::pow(1.0f - 0.5f, k_max), 1e-4f);
}

TEST(LossesAndPriorsTest, SsimLuminanceContrastDecouplingAndBalancedSplit) {
  // 1) Verify SSIM-L goes to v_corrected_rgb while SSIM-CS goes to v_spatially_lit_rgb
  const int W = 24, H = 24;
  const int hw = W * H;
  std::vector<float> h_gt(3 * hw), h_pred(3 * hw);
  for (int y = 0; y < H; ++y) {
    for (int x = 0; x < W; ++x) {
      const float base = 0.25f + 0.35f * (0.5f + 0.5f * std::sin(float(x) * 0.4f) * std::cos(float(y) * 0.3f));
      for (int c = 0; c < 3; ++c) {
        h_gt[c * hw + y * W + x] = base;
        h_pred[c * hw + y * W + x] = std::min(1.0f, base + 0.15f);  // Pure brightness shift -> 0 contrast error
      }
    }
  }
  GpuBuffer<float> d_gt, d_pred, d_v_corr, d_v_spat, d_v_coupled;
  d_gt.upload(h_gt); d_pred.upload(h_pred);
  d_v_corr.resize(3 * hw); d_v_spat.resize(3 * hw); d_v_coupled.resize(3 * hw);

  PhotometricLossRunner runner;
  PhotometricLossConfig cfg{};
  cfg.lambda_dssim = 0.22f;
  cfg.gradient_loss_weight = 0.0f;
  cfg.thin_structure_weight = 0.0f;
  cfg.use_mask = false;
  cfg.crop_to_cropbox = false;

  PhotometricLossInput in{};
  in.iter = 500; in.width = W; in.height = H; in.blur_weight = 1.0f;
  in.corrected_rgb = d_pred.data(); in.gt_rgb = d_gt.data();

  PhotometricLossOutput out_dec{};
  out_dec.v_corrected_rgb = d_v_corr.data();
  out_dec.v_spatially_lit_rgb = d_v_spat.data();
  runner.compute(cfg, in, out_dec);

  PhotometricLossOutput out_coup{};
  out_coup.v_corrected_rgb = d_v_coupled.data();
  out_coup.v_spatially_lit_rgb = nullptr;
  runner.compute(cfg, in, out_coup);

  std::vector<float> h_vc, h_vs, h_vk;
  d_v_corr.download(h_vc); d_v_spat.download(h_vs); d_v_coupled.download(h_vk);

  const int cidx = (H / 2) * W + (W / 2);
  // Pure luminance shift sends SSIM-L to v_corrected_rgb (> 0 since pred > gt) and ~0 SSIM-CS to v_spatially_lit_rgb
  EXPECT_GT(h_vc[cidx], 1e-6f);
  EXPECT_NEAR(h_vs[cidx], 0.0f, 1e-6f);
  // Sum of decoupled SSIM-L + SSIM-CS + L1 equals coupled gradient everywhere
  for (int i = 0; i < 3 * hw; ++i) {
    EXPECT_NEAR(h_vc[size_t(i)] + h_vs[size_t(i)], h_vk[size_t(i)], 1e-6f);
  }

  // 2) Verify image_path-sorted test_every split balances interleaved L/R cameras
  TrainConfig tcfg{};
  tcfg.iterations = 100;
  tcfg.max_cap = 1000;
  tcfg.test_every = 8;
  tcfg.eval_all = false;
  tcfg.use_mask = false;
  tcfg.use_depth_loss = false;
  tcfg.use_normal_loss = false;

  std::vector<CameraFrameMeta> frames;
  frames.reserve(16);
  for (int k = 0; k < 8; ++k) {
    // Interleaved R (cam 2), L (cam 1) exactly like COLMAP images.bin in dual-fisheye captures
    for (int cam_id : {2, 1}) {
      CameraFrameMeta f{};
      f.uid = uint32_t(frames.size());
      f.image_id = f.uid + 1u;
      f.camera_id = cam_id;
      f.width = 16; f.height = 16; f.fx = 16.0f; f.fy = 16.0f; f.cx = 8.0f; f.cy = 8.0f;
      f.model_id = 1;
      f.R_w2c[0] = f.R_w2c[4] = f.R_w2c[8] = 1.0f;
      f.t_w2c[2] = 3.0f;
      f.image_path = std::string(cam_id == 1 ? "L/img_" : "R/img_") + (k < 10 ? "0" : "") + std::to_string(k) + ".jpg";
      frames.push_back(f);
    }
  }
  GaussianModel gm;
  std::vector<float> pts(18, 0.0f);
  std::vector<uint8_t> col(18, 128u);
  gm.init_from_points(pts, col, 0);
  Trainer trainer;
  ASSERT_TRUE(trainer.init(tcfg, OrientedCropBox{}, frames, std::move(gm), true));
  int eval_l = 0, eval_r = 0;
  for (uint32_t idx : trainer.eval_indices()) {
    if (frames[idx].camera_id == 1) ++eval_l;
    if (frames[idx].camera_id == 2) ++eval_r;
  }
  EXPECT_EQ(eval_l, 1);
  EXPECT_EQ(eval_r, 1);
}

TEST(LossesAndPriorsTest, SsimCsInjectsStructuralErrorIntoPixelErrorMap) {
  const int W = 32, H = 32;
  const int hw = W * H;
  std::vector<float> h_gt(3 * hw, 0.5f), h_pred(3 * hw, 0.5f), h_alpha(hw, 1.0f);
  std::vector<uint8_t> h_mask(hw, static_cast<uint8_t>(MaskBand::Solid));

  // Right half has high-frequency checkerboard around mean 0.5 in GT, flat 0.5 in pred -> large 1 - B/D.
  // Bottom-right quadrant is split between Sky and Ignore -> must remain 0 in pixel_error_map.
  for (int y = 0; y < H; ++y) {
    for (int x = 0; x < W; ++x) {
      const int idx = y * W + x;
      if (x >= W / 2) {
        const float delta = (((x + y) & 1) == 0) ? 0.25f : -0.25f;
        for (int c = 0; c < 3; ++c) h_gt[c * hw + idx] = 0.5f + delta;
        if (y >= H / 2) {
          h_mask[idx] = static_cast<uint8_t>(
              (x < 3 * W / 4) ? MaskBand::Sky : MaskBand::Ignore);
        }
      }
    }
  }

  GpuBuffer<float> d_gt, d_pred, d_alpha, d_vc0, d_vs0, d_err0, d_vc1, d_vs1, d_err1;
  GpuBuffer<uint8_t> d_mask;
  d_gt.upload(h_gt); d_pred.upload(h_pred); d_alpha.upload(h_alpha); d_mask.upload(h_mask);
  d_vc0.resize(3 * hw); d_vs0.resize(3 * hw); d_err0.resize(hw);
  d_vc1.resize(3 * hw); d_vs1.resize(3 * hw); d_err1.resize(hw);

  PhotometricLossRunner runner;
  PhotometricLossConfig cfg{};
  cfg.lambda_dssim = 0.22f;
  cfg.gradient_loss_weight = 0.0f;
  cfg.thin_structure_weight = 0.0f;
  cfg.use_mask = true;
  cfg.crop_to_cropbox = false;

  PhotometricLossInput in{};
  in.iter = 500; in.width = W; in.height = H; in.blur_weight = 1.0f;
  in.corrected_rgb = d_pred.data(); in.gt_rgb = d_gt.data();
  in.alpha = d_alpha.data(); in.mask_band = d_mask.data(); in.bg_is_image = false;

  cfg.ssim_cs_error_weight = 0.0f;
  PhotometricLossOutput out0{};
  out0.v_corrected_rgb = d_vc0.data();
  out0.v_spatially_lit_rgb = d_vs0.data();
  out0.pixel_error_map = d_err0.data();
  runner.compute(cfg, in, out0);

  cfg.ssim_cs_error_weight = 0.22f;
  PhotometricLossOutput out1{};
  out1.v_corrected_rgb = d_vc1.data();
  out1.v_spatially_lit_rgb = d_vs1.data();
  out1.pixel_error_map = d_err1.data();
  runner.compute(cfg, in, out1);

  std::vector<float> err0, err1, vc0, vc1;
  d_err0.download(err0); d_err1.download(err1);
  d_vc0.download(vc0); d_vc1.download(vc1);

  const int solid_tex = (H / 4) * W + (3 * W / 4);
  const int solid_flat = (H / 4) * W + (W / 4);
  const int sky_pix = (3 * H / 4) * W + (5 * W / 8);
  const int ign_pix = (3 * H / 4) * W + (7 * W / 8);

  EXPECT_GT(err1[solid_tex] - err0[solid_tex], 0.10f);
  EXPECT_NEAR(err1[solid_flat], err0[solid_flat], 1e-6f);
  EXPECT_EQ(err1[sky_pix], 0.0f);
  EXPECT_EQ(err1[ign_pix], 0.0f);
  EXPECT_FLOAT_EQ(out0.ssim_loss, out1.ssim_loss);
  for (int i = 0; i < 3 * hw; ++i) {
    EXPECT_FLOAT_EQ(vc0[size_t(i)], vc1[size_t(i)]);
  }
}

TEST(LossesAndPriorsTest, SparsePostStepDensityUpdate) {
  // Sparse O(N_vis) post-step density update: e^0.2 folding, sens/trans accumulation,
  // visibility & (1-o)^150 gated linear-sigma noise, and per-frame scratch zeroing.
  const int N = 4;
  std::vector<float> h_means = {
      0.0f, 0.0f, 2.0f,
      0.2f, 0.0f, 2.0f,
      0.4f, 0.0f, 2.0f,
      0.6f, 0.0f, 2.0f};
  GpuBuffer<float> dm;
  dm.upload(h_means);
  std::vector<float> h_quats(N * 4, 0.0f);
  for (int i = 0; i < N; ++i) h_quats[i * 4 + 0] = 1.0f;
  std::vector<float> h_scales(N * 3, std::log(0.20f));
  std::vector<float> h_opac = {-5.3f, 0.0f, -5.3f, -5.3f}; // 0,2,3: op≈0.005; 1: op=0.5 (locked!)
  std::vector<uint8_t> h_free(N, 0u);
  std::vector<uint8_t> h_touched = {1u, 1u, 0u, 1u}; // splat 2 untouched; splat 3 outside vis_gids!
  std::vector<int32_t> h_vis3 = {0, 1, 2};           // only first 3 visible

  std::vector<float> h_fshare = {0.1f, 0.1f, 0.1f, 0.1f};
  std::vector<float> h_fbw = {0.8f, 0.8f, 0.0f, 0.8f};
  std::vector<float> h_ffgw = {0.5f, 0.5f, 0.0f, 0.5f};
  std::vector<float> h_ferr = {0.16f, 0.04f, 0.0f, 0.25f};
  std::vector<float> h_fsens = {0.4f, 1.2f, 0.0f, 0.9f};
  std::vector<float> h_ftrans = {0.3f, 0.0f, 0.0f, 0.2f};

  GpuBuffer<float> dq, ds, dop, dfsh, dfbw, dffgw, dferr, dfsens, dftrans;
  GpuBuffer<float> derr_acc, dsens_acc, dtr_acc, dtr_tot_acc;
  GpuBuffer<uint32_t> derr_vc, dsens_vc;
  GpuBuffer<uint8_t> dfree, dtouch;
  GpuBuffer<int32_t> dvis3;
  dq.upload(h_quats); ds.upload(h_scales); dop.upload(h_opac);
  dfree.upload(h_free); dtouch.upload(h_touched); dvis3.upload(h_vis3);
  dfsh.upload(h_fshare); dfbw.upload(h_fbw); dffgw.upload(h_ffgw);
  dferr.upload(h_ferr); dfsens.upload(h_fsens); dftrans.upload(h_ftrans);
  derr_acc.resize(N); derr_acc.zero();
  dsens_acc.resize(N); dsens_acc.zero();
  dtr_acc.resize(N); dtr_acc.zero();
  dtr_tot_acc.resize(N); dtr_tot_acc.zero();
  derr_vc.resize(N); derr_vc.zero();
  dsens_vc.resize(N); dsens_vc.zero();

  PostStepDensityConfig pcfg{};
  pcfg.iter = 100;
  pcfg.stop_refine = 10000;
  pcfg.seed = 42u;
  pcfg.noise_gain = 0.25f;

  PostStepDensityBuffers pbuf{};
  pbuf.count = N;
  pbuf.vis_count = 3;
  pbuf.vis_gids = dvis3.data();
  pbuf.free_mask = dfree.data();
  pbuf.splat_touched = dtouch.data();
  pbuf.quats = dq.data();
  pbuf.log_scales = ds.data();
  pbuf.logit_opacities = dop.data();
  pbuf.means = dm.data();
  pbuf.frame_screen_share = dfsh.data();
  pbuf.frame_blend_weight = dfbw.data();
  pbuf.frame_fg_weight = dffgw.data();
  pbuf.frame_splat_error = dferr.data();
  pbuf.frame_marginal_sens = dfsens.data();
  pbuf.frame_transition_weight = dftrans.data();
  pbuf.splat_error_accum = derr_acc.data();
  pbuf.error_view_count_accum = derr_vc.data();
  pbuf.marginal_sens_accum = dsens_acc.data();
  pbuf.sens_view_count_accum = dsens_vc.data();
  pbuf.transition_weight_accum = dtr_acc.data();
  pbuf.transition_total_weight_accum = dtr_tot_acc.data();

  launch_post_step_density_update(pcfg, pbuf);

  std::vector<float> m_after, err_a, sens_a, tr_a, tr_tot_a, fsh_a, ferr_a, fsens_a;
  std::vector<uint32_t> err_vc, sens_vc;
  dm.download(m_after);
  derr_acc.download(err_a); dsens_acc.download(sens_a);
  dtr_acc.download(tr_a); dtr_tot_acc.download(tr_tot_a);
  derr_vc.download(err_vc); dsens_vc.download(sens_vc);
  dfsh.download(fsh_a); dferr.download(ferr_a); dfsens.download(fsens_a);

  EXPECT_NEAR(err_a[0], std::pow(0.16f, 0.2f), 1e-5f);
  EXPECT_EQ(err_vc[0], 1u);
  EXPECT_NEAR(sens_a[0], 0.4f, 1e-5f);
  EXPECT_EQ(sens_vc[0], 1u);
  EXPECT_NEAR(tr_a[0], 0.3f, 1e-5f);
  EXPECT_NEAR(tr_tot_a[0], 0.5f, 1e-5f);

  // Splat 0 (visible, op≈0.005): moved non-zero and strictly within 0.5*s_max = 0.10 per axis
  float disp0_max = std::max({std::abs(m_after[0] - h_means[0]),
                              std::abs(m_after[1] - h_means[1]),
                              std::abs(m_after[2] - h_means[2])});
  EXPECT_GT(disp0_max, 1e-6f);
  EXPECT_LE(disp0_max, 0.10f + 1e-5f);

  // Splat 1 (visible, op=0.5): locked to 0 displacement!
  for (int d = 0; d < 3; ++d) {
    EXPECT_FLOAT_EQ(m_after[1 * 3 + d], h_means[1 * 3 + d]);
  }
  // Splat 2 (untouched) & Splat 3 (not in vis_gids): zero displacement & zero accumulation!
  for (int d = 0; d < 3; ++d) {
    EXPECT_FLOAT_EQ(m_after[2 * 3 + d], h_means[2 * 3 + d]);
    EXPECT_FLOAT_EQ(m_after[3 * 3 + d], h_means[3 * 3 + d]);
  }
  EXPECT_EQ(sens_vc[2], 0u);
  EXPECT_EQ(sens_vc[3], 0u);

  // Per-frame scratch cleared for vis_gids [0..2]
  for (int i = 0; i < 3; ++i) {
    EXPECT_FLOAT_EQ(fsh_a[i], 0.0f);
    EXPECT_FLOAT_EQ(ferr_a[i], 0.0f);
    EXPECT_FLOAT_EQ(fsens_a[i], 0.0f);
  }

  // Late iteration (iter >= 0.85 * stop_refine): noise annealed to strictly 0 even for op=0.005!
  dm.upload(h_means);
  dtouch.upload(h_touched);
  pcfg.iter = 8500;
  launch_post_step_density_update(pcfg, pbuf);
  dm.download(m_after);
  for (int d = 0; d < 3; ++d) {
    EXPECT_FLOAT_EQ(m_after[0 * 3 + d], h_means[0 * 3 + d]);
  }
}

TEST(AnchoredMrnfV2Test, AtCapNoDeadlockAndExact1To1LowSensExchange) {
  // At target_cap = 200 (all 200 active, past warmup & grace):
  //   0..4   : 5 transparent dead splats -> hard-pruned
  //   5..44  : 40 low-sensitivity redundant wall splats (sens = 0.001)
  //   45..189: 145 high-sensitivity keepers (sens = 10.0)
  //   190..199: 10 high-error split parents (sens = 10.0, err = 1.0)
  // Expect: 5 dead pruned + EXACTLY 5 lowest-sensitivity splats exchanged (1-to-1 with 10 parents),
  // zero hemorrhage (active_count stays 200), zero high-sensitivity keepers touched!
  const int N = 200;
  std::vector<float> h_means(N * 3, 0.0f);
  std::vector<float> h_quats(N * 4, 0.0f);
  std::vector<float> h_scales(N * 3, std::log(0.10f));
  std::vector<float> h_opac(N, 2.0f);
  std::vector<float> h_sh0(N * 3, 0.3f);
  std::vector<uint8_t> h_free(N, 0u);
  std::vector<float> h_err(N, 0.0f);
  std::vector<uint32_t> h_err_vc(N, 0u);
  std::vector<float> h_sens(N, 10.0f);
  std::vector<uint32_t> h_sens_vc(N, 10u);
  std::vector<float> h_bp(N, 0.8f);
  std::vector<uint32_t> h_rc(N, 10u);

  for (int i = 0; i < N; ++i) {
    h_means[i * 3 + 0] = 2.0f + 0.02f * float(i);
    h_means[i * 3 + 2] = 3.0f;
    h_quats[i * 4 + 0] = 1.0f;
    if (i < 5) h_opac[i] = -8.0f;
    else if (i < 45) h_sens[i] = 0.001f + 0.0001f * float(i - 5);
    else if (i >= 190) { h_err[i] = 1.0f; h_err_vc[i] = 5u; }
  }

  GpuBuffer<float> dm, dq, ds, dop, dsh, derr, dsens, dbp;
  GpuBuffer<uint32_t> derr_vc, dsens_vc, drc;
  GpuBuffer<uint8_t> dfree;
  dm.upload(h_means); dq.upload(h_quats); ds.upload(h_scales);
  dop.upload(h_opac); dsh.upload(h_sh0); dfree.upload(h_free);
  derr.upload(h_err); derr_vc.upload(h_err_vc);
  dsens.upload(h_sens); dsens_vc.upload(h_sens_vc);
  dbp.upload(h_bp); drc.upload(h_rc);

  MrnfController mrnf;
  mrnf.init(N, N, 100, {0.0f, 0.0f, 0.0f});

  MrnfModelBuffers mb{};
  mb.count = N; mb.num_sb_lobes = 0; mb.scene_scale = 10.0f;
  mb.means = dm.data(); mb.quats = dq.data(); mb.log_scales = ds.data();
  mb.logit_opacities = dop.data(); mb.sh0 = dsh.data(); mb.free_mask = dfree.data();
  mb.splat_error_accum = derr.data(); mb.error_view_count_accum = derr_vc.data();
  mb.marginal_sens_accum = dsens.data(); mb.sens_view_count_accum = dsens_vc.data();
  mb.blend_peak_accum = dbp.data(); mb.rendered_count_accum = drc.data();

  MrnfConfig cfg{};
  cfg.max_cap = N;
  cfg.refine_every = 100;
  cfg.grow_until_iter = 27500;
  cfg.stop_refine = 28500;
  cfg.reclaim_step_cap = 0.10f; // Allow up to 20 if needed, to prove 1-to-1 caps at 5 instead!
  cfg.reclaim_max_fraction = 0.10f;
  cfg.opacity_decay = 0.0f;
  cfg.scale_decay = 0.0f;

  GpuBuffer<int> reset_slots;
  MrnfRefineStats st = mrnf.refine(2000, cfg, OrientedCropBox{}, mb, reset_slots);
  EXPECT_TRUE(st.at_cap);
  EXPECT_EQ(st.pruned_dead, 5);
  EXPECT_EQ(st.retired_dead_zone + st.exchanged_slots, 5);  // Phase 4a reach retire + Phase 4b 1:1 exchange = 5!
  EXPECT_EQ(st.split_created, 10);
  EXPECT_EQ(st.active_count, N);      // Zero hemorrhage!

  // Verify the 5 lowest-sensitivity slots (5..9) were chosen and high-sensitivity keepers (45..189) untouched!
  std::vector<int> h_resets;
  reset_slots.download(h_resets);
  std::vector<uint8_t> touched_reset(N, 0u);
  for (int s : h_resets) {
    if (s >= 0 && s < N) touched_reset[size_t(s)] = 1u;
  }
  for (int i = 5; i < 10; ++i) EXPECT_EQ(touched_reset[size_t(i)], 1u) << "low sens victim " << i;
  for (int i = 45; i < 190; ++i) EXPECT_EQ(touched_reset[size_t(i)], 0u) << "high sens keeper " << i;
}

TEST(AnchoredMrnfV2Test, SmoothCovSplitOversizeChannelAndCoplanarDisk) {
  const int cap = 8;
  // 3 active splats:
  //   0: needle (0.40, 0.04, 0.04), normal screen share
  //   1: co-planar thin surfel disk (0.40, 0.40, 0.01) at z=2.0, normal screen share
  //   2: oversized splat (0.50, 0.50, 0.02), max_screen_share = 0.24 > 0.08 -> Channel A!
  std::vector<float> h_means(cap * 3, 0.0f);
  h_means[0 * 3 + 2] = 2.0f;
  h_means[1 * 3 + 0] = 1.0f; h_means[1 * 3 + 2] = 2.0f;
  h_means[2 * 3 + 0] = -1.0f; h_means[2 * 3 + 2] = 2.0f;

  std::vector<float> h_quats(cap * 4, 0.0f);
  for (int i = 0; i < cap; ++i) h_quats[i * 4 + 0] = 1.0f;
  std::vector<float> h_scales(cap * 3, std::log(0.1f));
  h_scales[0 * 3 + 0] = std::log(0.40f); h_scales[0 * 3 + 1] = std::log(0.04f); h_scales[0 * 3 + 2] = std::log(0.04f);
  h_scales[1 * 3 + 0] = std::log(0.40f); h_scales[1 * 3 + 1] = std::log(0.40f); h_scales[1 * 3 + 2] = std::log(0.01f);
  h_scales[2 * 3 + 0] = std::log(0.50f); h_scales[2 * 3 + 1] = std::log(0.50f); h_scales[2 * 3 + 2] = std::log(0.02f);

  std::vector<float> h_opac(cap, 0.0f); // op = 0.5
  std::vector<float> h_sh0(cap * 3, 0.3f);
  std::vector<uint8_t> h_free(cap, 1u);
  h_free[0] = h_free[1] = h_free[2] = 0u;
  std::vector<float> h_err(cap, 0.0f);
  h_err[0] = 1.0f; h_err[1] = 1.0f; h_err[2] = 0.01f;
  std::vector<uint32_t> h_err_vc(cap, 0u);
  h_err_vc[0] = 5u; h_err_vc[1] = 5u; h_err_vc[2] = 5u;
  std::vector<float> h_share(cap, 0.01f);
  h_share[2] = 0.24f; // 3x max_screen_share -> k_max = clamp(0.08/0.24, 0.35, 0.7071) = 0.35!
  std::vector<uint32_t> h_rc(cap, 5u);

  GpuBuffer<float> dm, dq, ds, dop, dsh, derr, dshare;
  GpuBuffer<uint32_t> derr_vc, drc;
  GpuBuffer<uint8_t> dfree;
  dm.upload(h_means); dq.upload(h_quats); ds.upload(h_scales); dop.upload(h_opac);
  dsh.upload(h_sh0); dfree.upload(h_free); derr.upload(h_err); derr_vc.upload(h_err_vc);
  dshare.upload(h_share); drc.upload(h_rc);

  MrnfController mrnf;
  mrnf.init(cap, 3, 100, {0.0f, 0.0f, 0.0f});

  MrnfModelBuffers mb{};
  mb.count = 3; mb.num_sb_lobes = 0; mb.scene_scale = 10.0f;
  mb.means = dm.data(); mb.quats = dq.data(); mb.log_scales = ds.data();
  mb.logit_opacities = dop.data(); mb.sh0 = dsh.data(); mb.free_mask = dfree.data();
  mb.splat_error_accum = derr.data(); mb.error_view_count_accum = derr_vc.data();
  mb.max_screen_share_accum = dshare.data(); mb.rendered_count_accum = drc.data();

  MrnfConfig cfg{};
  cfg.max_cap = cap;
  cfg.max_grow_per_step = 3;
  cfg.max_screen_share = 0.08f;
  cfg.oversize_split_fraction = 0.40f; // Ensures at least 1 oversize slot in 3 splits
  cfg.opacity_decay = 0.0f;
  cfg.scale_decay = 0.0f;

  GpuBuffer<int> reset_slots;
  MrnfRefineStats st = mrnf.refine(200, cfg, OrientedCropBox{}, mb, reset_slots);
  ASSERT_EQ(st.split_oversize, 1);
  ASSERT_EQ(st.split_need, 2);
  ASSERT_EQ(st.split_created, 3);

  std::vector<float> out_m, out_s;
  dm.download(out_m); ds.download(out_s);
  const float inv_s2 = 1.0f / std::sqrt(2.0f);

  // Helper: verify unimodal center density >= exp(-0.5) & single-axis displacement for a parent/child pair.
  auto find_child_for = [&](int parent_idx, float px, float py, float pz) -> int {
    int best = -1;
    float best_d2 = 1e9f;
    for (int c = 3; c < mb.count; ++c) {
      float mx = 0.5f * (out_m[parent_idx * 3 + 0] + out_m[c * 3 + 0]) - px;
      float my = 0.5f * (out_m[parent_idx * 3 + 1] + out_m[c * 3 + 1]) - py;
      float mz = 0.5f * (out_m[parent_idx * 3 + 2] + out_m[c * 3 + 2]) - pz;
      float d2 = mx * mx + my * my + mz * mz;
      if (d2 < best_d2) { best_d2 = d2; best = c; }
    }
    return best;
  };

  // Needle (0): strict Rank-1 split along X (1/sqrt(2)), Y/Z preserved at 1.0x, exact covariance!
  const int c0 = find_child_for(0, 0.0f, 0.0f, 2.0f);
  ASSERT_GE(c0, 3);
  EXPECT_NEAR(std::exp(out_s[0 * 3 + 0]), 0.40f * inv_s2, 1e-4f);
  EXPECT_NEAR(std::exp(out_s[0 * 3 + 1]), 0.04f, 1e-4f);
  EXPECT_NEAR(std::exp(out_s[0 * 3 + 2]), 0.04f, 1e-4f);
  const float dl0 = 0.5f * std::abs(out_m[c0 * 3 + 0] - out_m[0 * 3 + 0]);
  EXPECT_NEAR(dl0 * dl0 + std::exp(out_s[0 * 3 + 0]) * std::exp(out_s[0 * 3 + 0]), 0.40f * 0.40f, 1e-4f);
  EXPECT_NEAR(out_m[c0 * 3 + 1], 0.0f, 1e-5f);

  // Flat disk (1): single-axis Rank-1 split along one tangent axis (X or Y), exact covariance,
  // zero shear, coplanar z == 2.0, and center density exp(-0.5 * (dl/s_child)^2) == exp(-0.5) ≈ 0.6065!
  const int c1 = find_child_for(1, 1.0f, 0.0f, 2.0f);
  ASSERT_GE(c1, 3);
  const float s1x = std::exp(out_s[1 * 3 + 0]);
  const float s1y = std::exp(out_s[1 * 3 + 1]);
  const float s1z = std::exp(out_s[1 * 3 + 2]);
  EXPECT_NEAR(std::min(s1x, s1y), 0.40f * inv_s2, 1e-4f);
  EXPECT_NEAR(std::max(s1x, s1y), 0.40f, 1e-4f);
  EXPECT_NEAR(s1z, 0.01f, 2e-5f);
  EXPECT_NEAR(out_m[1 * 3 + 2], 2.0f, 1e-5f);
  EXPECT_NEAR(out_m[c1 * 3 + 2], 2.0f, 1e-5f);
  const float d1x = 0.5f * std::abs(out_m[c1 * 3 + 0] - out_m[1 * 3 + 0]);
  const float d1y = 0.5f * std::abs(out_m[c1 * 3 + 1] - out_m[1 * 3 + 1]);
  const float norm_d1_sq = (d1x / s1x) * (d1x / s1x) + (d1y / s1y) * (d1y / s1y);
  EXPECT_NEAR(std::exp(-0.5f * norm_d1_sq), std::exp(-0.5f), 1e-3f);
  EXPECT_NEAR(d1x * d1x + s1x * s1x, 0.40f * 0.40f, 1e-4f);
  EXPECT_NEAR(d1y * d1y + s1y * s1y, 0.40f * 0.40f, 1e-4f);

  // Oversize splat (2): single-axis k_max floored at 0.50 with |dl| <= s_child so center density
  // stays >= exp(-0.5) (never tearing into disconnected islands!) while preserving thickness Z!
  const int c2 = find_child_for(2, -1.0f, 0.0f, 2.0f);
  ASSERT_GE(c2, 3);
  const float s2x = std::exp(out_s[2 * 3 + 0]);
  const float s2y = std::exp(out_s[2 * 3 + 1]);
  const float s2z = std::exp(out_s[2 * 3 + 2]);
  EXPECT_NEAR(std::min(s2x, s2y), 0.50f * 0.50f, 1e-4f);
  EXPECT_NEAR(std::max(s2x, s2y), 0.50f, 1e-4f);
  EXPECT_NEAR(s2z, 0.02f, 2e-4f);
  const float d2x = 0.5f * std::abs(out_m[c2 * 3 + 0] - out_m[2 * 3 + 0]);
  const float d2y = 0.5f * std::abs(out_m[c2 * 3 + 1] - out_m[2 * 3 + 1]);
  const float norm_d2_sq = (d2x / s2x) * (d2x / s2x) + (d2y / s2y) * (d2y / s2y);
  EXPECT_GE(std::exp(-0.5f * norm_d2_sq), std::exp(-0.5f) - 1e-3f);
}

TEST(AnchoredMrnfV2Test, AdaptiveD10CapsulesAndSemanticElongationTaming) {
  // 1) Adaptive d10 capsules:
  //    Segment 0 at (0,0,0)->(0,0,0.2): 12 dense wall points at x=0.05m -> d10 ≈ 0.05 < 0.06 -> capsule DISABLED!
  //    Segment 1 at (5,0,0)->(5,0,0.2): open corridor (nearest wall 1.0m away) -> r = 0.15m -> floater at 0.05m PRUNED!
  std::vector<float> h_means;
  // 12 wall points 0.05m from segment 0
  for (int i = 0; i < 12; ++i) {
    h_means.insert(h_means.end(), {0.05f, -0.02f + 0.004f * float(i), 0.05f + 0.01f * float(i)});
  }
  // 1 floater 0.05m from segment 1 (index 12)
  h_means.insert(h_means.end(), {5.05f, 0.0f, 0.10f});
  // 2 needles far from cameras (indices 13, 14): both 30:1 aspect ratio
  //   13: Solid (trans_frac = 0.0) -> clamped to <= 6.0x
  //   14: Transition wire (trans_frac = 1.0) -> clamped to <= 18.0x (> 10.0x!)
  h_means.insert(h_means.end(), {10.0f, 0.0f, 5.0f});
  h_means.insert(h_means.end(), {11.0f, 0.0f, 5.0f});
  const int N = int(h_means.size() / 3);

  std::vector<float> h_quats(N * 4, 0.0f);
  for (int i = 0; i < N; ++i) h_quats[i * 4 + 0] = 1.0f;
  std::vector<float> h_scales(N * 3, std::log(0.05f));
  for (int idx : {13, 14}) {
    h_scales[idx * 3 + 0] = std::log(0.30f); // 30:1 ratio over 0.01m
    h_scales[idx * 3 + 1] = std::log(0.01f);
    h_scales[idx * 3 + 2] = std::log(0.005f);
  }
  std::vector<float> h_opac(N, 2.0f), h_sh0(N * 3, 0.3f);
  std::vector<uint8_t> h_free(N, 0u);
  std::vector<uint32_t> h_rc(N, 10u);
  std::vector<float> h_tw(N, 0.0f), h_tfgw(N, 1.0f);
  h_tw[14] = 1.0f; // 100% Transition affinity on splat 14

  GpuBuffer<float> dm, dq, ds, dop, dsh, dtw, dtfgw;
  GpuBuffer<uint8_t> dfree;
  GpuBuffer<uint32_t> drc;
  dm.upload(h_means); dq.upload(h_quats); ds.upload(h_scales); dop.upload(h_opac);
  dsh.upload(h_sh0); dfree.upload(h_free); drc.upload(h_rc);
  dtw.upload(h_tw); dtfgw.upload(h_tfgw);

  // Two disconnected segments (>2m apart)
  std::vector<float> cams = {
      0.0f, 0.0f, 0.0f,
      0.0f, 0.0f, 0.2f,
      5.0f, 0.0f, 0.0f,
      5.0f, 0.0f, 0.2f};
  MrnfController mrnf;
  mrnf.init(N, N, 100, cams, dm.data(), 0.15f);

  MrnfModelBuffers mb{};
  mb.count = N; mb.num_sb_lobes = 0; mb.scene_scale = 20.0f;
  mb.means = dm.data(); mb.quats = dq.data(); mb.log_scales = ds.data();
  mb.logit_opacities = dop.data(); mb.sh0 = dsh.data(); mb.free_mask = dfree.data();
  mb.rendered_count_accum = drc.data();
  mb.transition_weight_accum = dtw.data();
  mb.transition_total_weight_accum = dtfgw.data();

  MrnfConfig cfg{};
  cfg.max_cap = N;
  cfg.refine_every = 100;
  cfg.camera_capsule_radius_m = 0.15f;
  cfg.solid_elongation_ratio = 6.0f;
  cfg.transition_elongation_ratio = 18.0f;
  cfg.opacity_decay = 0.0f;
  cfg.scale_decay = 0.0f;

  GpuBuffer<int> reset_slots;
  // Run multiple windows so trans_frac_ema converges near 1.0 on splat 14
  for (int w = 0; w < 6; ++w) {
    dtw.upload(h_tw);
    dtfgw.upload(h_tfgw);
    drc.upload(h_rc);
    if (w == 5) ds.upload(h_scales); // Fresh 30:1 needles to verify exact clamp ceiling!
    MrnfRefineStats st = mrnf.refine((w + 1) * 100, cfg, OrientedCropBox{}, mb, reset_slots);
    if (w == 0) {
      EXPECT_EQ(st.pruned_capsule, 1); // ONLY open-corridor floater (12) pruned; 12 near-wall points survive!
    }
    if (w == 5) {
      EXPECT_GE(st.clamped_needles, 2);
    }
  }

  std::vector<uint8_t> out_f;
  std::vector<float> out_s;
  dfree.download(out_f);
  ds.download(out_s);
  for (int i = 0; i < 12; ++i) EXPECT_EQ(out_f[size_t(i)], 0u) << "wall point " << i;
  EXPECT_EQ(out_f[12], 1u); // Open-corridor floater pruned!

  const float ratio_solid = std::exp(out_s[13 * 3 + 0] - out_s[13 * 3 + 1]);
  const float ratio_trans = std::exp(out_s[14 * 3 + 0] - out_s[14 * 3 + 1]);
  EXPECT_LE(ratio_solid, 6.01f);
  EXPECT_GT(ratio_trans, 12.0f); // Smoothly relaxed toward 18.0 for Transition wire!
  EXPECT_LE(ratio_trans, 18.01f);
}

TEST(AnchoredMrnfV2Test, LifecycleCleanupCropToRoiAndMortonFullStateParity) {
  const int cap = 8;
  // 5 splats:
  //   0: healthy keeper inside ROI
  //   1: mature ghost (op=0.02, peak=0.01, renders>=30) -> pruned at iter >= 3000
  //   2: stale unrendered -> pruned once unrendered_streak >= 2000
  //   3: healthy keeper OUTSIDE ROI -> survives CleanupOnly/FinalCleanup, removed by crop_to_roi!
  //   4: transparent dead -> pruned immediately
  std::vector<float> h_means = {
      0.1f, 0.1f, 2.0f,
      0.2f, 0.1f, 2.0f,
      0.3f, 0.1f, 2.0f,
      8.0f, 0.0f, 2.0f,
      0.4f, 0.1f, 2.0f,
      0, 0, 0, 0, 0, 0, 0, 0, 0};
  std::vector<float> h_quats(cap * 4, 0.0f);
  for (int i = 0; i < cap; ++i) h_quats[i * 4 + 0] = 1.0f;
  std::vector<float> h_scales(cap * 3, std::log(0.10f));
  std::vector<float> h_opac = {2.0f, -3.9f, 2.0f, 2.0f, -8.0f, 0.0f, 0.0f, 0.0f}; // op[1]≈0.02
  std::vector<float> h_sh0(cap * 3, 0.3f);
  std::vector<uint8_t> h_free = {0, 0, 0, 0, 0, 1, 1, 1};
  std::vector<uint32_t> h_rc = {35u, 35u, 0u, 35u, 5u, 0u, 0u, 0u};
  std::vector<float> h_bp = {0.8f, 0.01f, 0.0f, 0.8f, 0.0f, 0.0f, 0.0f, 0.0f};
  std::vector<float> h_err = {1.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f};

  GpuBuffer<float> dm, dq, ds, dop, dsh, dbp, derr;
  GpuBuffer<uint8_t> dfree;
  GpuBuffer<uint32_t> drc;
  dm.upload(h_means); dq.upload(h_quats); ds.upload(h_scales); dop.upload(h_opac);
  dsh.upload(h_sh0); dfree.upload(h_free); drc.upload(h_rc); dbp.upload(h_bp); derr.upload(h_err);

  MrnfController mrnf;
  mrnf.init(cap, 5, 100, {0.0f, 0.0f, 0.0f});

  MrnfModelBuffers mb{};
  mb.count = 5; mb.num_sb_lobes = 0; mb.scene_scale = 20.0f;
  mb.means = dm.data(); mb.quats = dq.data(); mb.log_scales = ds.data();
  mb.logit_opacities = dop.data(); mb.sh0 = dsh.data(); mb.free_mask = dfree.data();
  mb.rendered_count_accum = drc.data(); mb.blend_peak_accum = dbp.data(); mb.splat_error_accum = derr.data();

  MrnfConfig cfg{};
  cfg.max_cap = cap;
  cfg.refine_every = 2000;
  cfg.total_iterations = 30000;
  cfg.stop_refine = 28500;
  cfg.opacity_decay = 0.0f;
  cfg.scale_decay = 0.0f;

  OrientedCropBox box{};
  box.enabled = true;
  box.center[2] = 2.0f;
  box.half_extent[0] = 2.0f; box.half_extent[1] = 2.0f; box.half_extent[2] = 2.0f;

  GpuBuffer<int> reset_slots;
  // First step ages peak_blend_ & unrendered_streak; CleanupOnly must NOT split even though err > 0!
  mrnf.refine(2000, cfg, box, mb, reset_slots, nullptr, MrnfRefineMode::CleanupOnly);
  drc.upload(h_rc); dbp.upload(h_bp); derr.upload(h_err);
  MrnfRefineStats st = mrnf.refine(4000, cfg, box, mb, reset_slots, nullptr, MrnfRefineMode::CleanupOnly);
  EXPECT_EQ(st.split_created, 0);
  EXPECT_EQ(st.pruned_ghost, 1);  // splat 1 pruned once peak decayed < 0.04 & iter >= 3000
  EXPECT_EQ(st.active_count, 2);  // splat 0 and splat 3 remain!

  // Crop to ROI compacts & removes splat 3 (x=8.0 outside half_extent=2.0), leaving only splat 0!
  GpuBuffer<int> new_to_old;
  int remaining = mrnf.crop_to_roi(box, mb, new_to_old);
  EXPECT_EQ(remaining, 1);
  EXPECT_EQ(mb.count, 1);
  std::vector<float> final_m;
  dm.download(final_m);
  EXPECT_NEAR(final_m[0], 0.1f, 1e-5f);
}

TEST(TrainerTest, CheckpointV2SaveAndResumeContinuity) {
  constexpr int W = 32, H = 32;
  std::vector<float> pts;
  std::vector<uint8_t> col;
  for (int i = 0; i < 64; ++i) {
    const float a = float(i) * 0.1f;
    pts.push_back(0.4f * std::cos(a));
    pts.push_back(0.4f * std::sin(a));
    pts.push_back(0.1f * std::sin(a * 2.0f));
    col.push_back(static_cast<uint8_t>(80 + (i * 3) % 150));
    col.push_back(static_cast<uint8_t>(100 + (i * 5) % 120));
    col.push_back(static_cast<uint8_t>(120 + (i * 7) % 110));
  }

  std::vector<CameraFrameMeta> frames(2);
  for (int i = 0; i < 2; ++i) {
    auto& f = frames[i];
    f.uid = uint32_t(i);
    f.image_id = uint32_t(i + 1);
    f.camera_id = 1;
    f.width = W;
    f.height = H;
    f.fx = 28.0f;
    f.fy = 28.0f;
    f.cx = 16.0f;
    f.cy = 16.0f;
    f.model_id = 1;
    f.R_w2c[0] = f.R_w2c[4] = f.R_w2c[8] = 1.0f;
    f.t_w2c[0] = (i == 0) ? -0.2f : 0.2f;
    f.t_w2c[2] = 2.5f;
    f.image_path = "view_" + std::to_string(i) + ".jpg";
  }

  GpuBuffer<float> d_gt;
  std::vector<float> h_gt(size_t(3) * W * H, 0.55f);
  d_gt.upload(h_gt);
  FrameBatchGpu batch{};
  batch.width = W;
  batch.height = H;
  batch.rgb_chw = d_gt.data();

  TrainConfig cfg{};
  cfg.iterations = 6;
  cfg.max_cap = 1000;
  cfg.eval_all = true;
  cfg.use_mask = false;
  cfg.use_depth_loss = false;
  cfg.use_normal_loss = false;
  cfg.use_skybox = true;
  cfg.use_exposure_correction = true;
  cfg.exposure_grid_start_iter = 2;
  cfg.stop_refine = 100;
  cfg.grow_until_iter = 100;
  cfg.refine_every = 100;
  cfg.morton_reorder_interval = 100;

  // Baseline uninterrupted run for 6 steps
  GaussianModel gm_base;
  gm_base.init_from_points(pts, col, cfg.sb_lobes, 0.5f);
  Trainer base_trainer;
  {
    auto st = base_trainer.init(cfg, OrientedCropBox{}, frames, std::move(gm_base), false);
    ASSERT_TRUE(st.has_value()) << st.error();
  }
  for (int it = 0; it < 6; ++it) {
    auto r = base_trainer.step_frame(it, uint32_t(it % 2), batch);
    ASSERT_TRUE(r.has_value()) << r.error();
    EXPECT_TRUE(std::isfinite(r->total_loss));
  }
  GSPLAT_CUDA_CHECK(cudaStreamSynchronize(base_trainer.stream()));

  // Split run: 3 steps -> save v2 checkpoint -> reload & restore -> 3 remaining steps
  GaussianModel gm_a;
  gm_a.init_from_points(pts, col, cfg.sb_lobes, 0.5f);
  Trainer trainer_a;
  ASSERT_TRUE(trainer_a.init(cfg, OrientedCropBox{}, frames, std::move(gm_a), false));
  for (int it = 0; it < 3; ++it) {
    auto r = trainer_a.step_frame(it, uint32_t(it % 2), batch);
    ASSERT_TRUE(r.has_value()) << r.error();
  }
  GSPLAT_CUDA_CHECK(cudaStreamSynchronize(trainer_a.stream()));

  OptimizerStateSnapshot opt_snap;
  AppearanceStateSnapshot app_snap;
  trainer_a.export_checkpoint_states(opt_snap, app_snap, trainer_a.stream());
  EXPECT_EQ(opt_snap.splat_steps.size(), trainer_a.model().count());
  ASSERT_EQ(app_snap.lens_steps.size(), 1u);
  ASSERT_EQ(app_snap.frame_steps.size(), 2u);
  EXPECT_EQ(app_snap.lens_steps[0], 3);
  EXPECT_EQ(app_snap.frame_steps[0], 2);
  EXPECT_EQ(app_snap.frame_steps[1], 1);
  EXPECT_EQ(app_snap.bilat_steps[0], 1);
  EXPECT_EQ(app_snap.glare_steps[0], 2);

  const auto ckpt_path = std::filesystem::temp_directory_path() / "gsplat_resume_parity_test.gsckpt";
  std::error_code ec;
  std::filesystem::remove(ckpt_path, ec);
  ASSERT_TRUE(save_checkpoint(ckpt_path, 3, cfg, OrientedCropBox{},
                              trainer_a.model(), trainer_a.skybox(),
                              trainer_a.stream(), &opt_snap, &app_snap).has_value());

  auto loaded = load_checkpoint(ckpt_path);
  std::filesystem::remove(ckpt_path, ec);
  ASSERT_TRUE(loaded.has_value()) << loaded.error();
  EXPECT_TRUE(loaded->has_optimizer_state);
  EXPECT_TRUE(loaded->has_appearance_state);

  Trainer trainer_b;
  ASSERT_TRUE(trainer_b.init(cfg, loaded->cropbox, frames, std::move(loaded->model),
                             loaded->skybox.locked_closed_black));
  ASSERT_TRUE(trainer_b.restore_from_checkpoint(*loaded).has_value());
  EXPECT_EQ(trainer_b.start_iteration(), 3);

  for (int it = trainer_b.start_iteration(); it < 6; ++it) {
    auto r = trainer_b.step_frame(it, uint32_t(it % 2), batch);
    ASSERT_TRUE(r.has_value()) << r.error();
    EXPECT_TRUE(std::isfinite(r->total_loss));
  }
  GSPLAT_CUDA_CHECK(cudaStreamSynchronize(trainer_b.stream()));

  std::vector<float> base_means, resumed_means, base_sh0, resumed_sh0;
  base_trainer.model().means.download(base_means);
  trainer_b.model().means.download(resumed_means);
  base_trainer.model().sh0.download(base_sh0);
  trainer_b.model().sh0.download(resumed_sh0);
  ASSERT_EQ(base_means.size(), resumed_means.size());
  for (size_t i = 0; i < base_means.size(); ++i) {
    EXPECT_NEAR(base_means[i], resumed_means[i], 1e-4f);
  }
  for (size_t i = 0; i < base_sh0.size(); ++i) {
    EXPECT_NEAR(base_sh0[i], resumed_sh0[i], 1e-4f);
  }
}

TEST(TrainerEndToEndTest, StopRefineFinalCleanupPostEvalCropAndCheckpointGrace) {
  // Part A: Trainer::run triggers Full (iter=4), CleanupOnly+Morton (iter=stop_refine=8),
  // FinalCleanup+Morton (iter=11) preserving outside splats for evaluate(), and post-eval crop_to_roi!
  const auto root = std::filesystem::temp_directory_path() / "gsplat_test_mrnf_v2_lifecycle";
  std::error_code ec;
  std::filesystem::remove_all(root, ec);
  std::filesystem::create_directories(root, ec);

  auto write_jpeg = [](const std::filesystem::path& out_path, int w, int h,
                       uint8_t r, uint8_t g, uint8_t b) -> bool {
    std::vector<uint8_t> rgb(size_t(w) * size_t(h) * 3u);
    for (size_t p = 0; p < size_t(w) * size_t(h); ++p) {
      rgb[p * 3 + 0] = r;
      rgb[p * 3 + 1] = g;
      rgb[p * 3 + 2] = b;
    }
    tjhandle tj = tjInitCompress();
    if (!tj) return false;
    unsigned char* jpeg_buf = nullptr;
    unsigned long jpeg_size = 0;
    const int rc = tjCompress2(tj, rgb.data(), w, 0, h, TJPF_RGB,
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
  };

  constexpr int W = 32, H = 32;
  std::vector<CameraFrameMeta> frames(2);
  for (int i = 0; i < 2; ++i) {
    const auto img_p = root / ("view_" + std::to_string(i) + ".jpg");
    ASSERT_TRUE(write_jpeg(img_p, W, H, 140, 150, 160));
    auto& f = frames[i];
    f.uid = uint32_t(i);
    f.image_id = uint32_t(i + 1);
    f.camera_id = i + 1;  // Two distinct lenses to also exercise per-lens capsule breaks
    f.width = W;
    f.height = H;
    f.fx = 28.0f;
    f.fy = 28.0f;
    f.cx = 16.0f;
    f.cy = 16.0f;
    f.model_id = 1;
    f.R_w2c[0] = f.R_w2c[4] = f.R_w2c[8] = 1.0f;
    f.t_w2c[0] = (i == 0) ? -0.15f : 0.15f;
    f.t_w2c[2] = 0.0f;
    f.image_path = img_p.string();
  }

  // 6 healthy splats inside ROI, 3 healthy splats outside ROI, 1 dead transparent splat inside ROI
  std::vector<float> pts = {
      -0.2f, -0.2f, 3.0f,  0.2f, -0.2f, 3.0f,  -0.2f,  0.2f, 3.0f,
       0.2f,  0.2f, 3.0f,  0.0f,  0.0f, 2.8f,   0.1f, -0.1f, 3.2f,
       5.0f,  0.0f, 3.0f,  5.5f,  0.0f, 3.0f,   6.0f,  0.0f, 3.0f,
       0.0f,  0.1f, 3.0f};
  std::vector<uint8_t> cols(pts.size(), 150);

  GaussianModel gm;
  gm.init_from_points(pts, cols, 0, 0.8f);
  gm.scene_scale = 10.0f;
  // Make splat 9 transparent dead (op < 1/255)
  {
    std::vector<float> h_op;
    gm.logit_opacities.download(h_op);
    h_op[9] = -10.0f;
    gm.logit_opacities.upload(h_op);
  }

  OrientedCropBox box{};
  box.enabled = true;
  box.center[0] = 0.0f; box.center[1] = 0.0f; box.center[2] = 3.0f;
  box.half_extent[0] = 1.0f; box.half_extent[1] = 1.0f; box.half_extent[2] = 1.0f;

  TrainConfig cfg{};
  cfg.iterations = 12;
  cfg.refine_every = 4;
  cfg.stop_refine = 8;
  cfg.grow_until_iter = 8;
  cfg.morton_reorder_interval = 100;  // Disable periodic reorder so only stop_refine & final_iter trigger it!
  cfg.max_cap = 1000;
  cfg.crop_to_cropbox = true;
  cfg.cropbox_loss_weight = 0.0f;  // Keep outside splats genuinely outside until final post-eval crop!
  cfg.use_skybox = false;
  cfg.use_mask = false;
  cfg.use_depth_loss = false;
  cfg.use_normal_loss = false;
  cfg.use_exposure_correction = false;
  cfg.eval_all = true;
  cfg.resize_factor = 1;
  cfg.sb_lobes = 0;

  FramePrefetcher prefetcher;
  PrefetcherOptions pf_opts{};
  pf_opts.resize_factor = 1;
  pf_opts.num_workers = 1;
  pf_opts.ring_slots = 2;
  ASSERT_TRUE(prefetcher.open(frames, {}, pf_opts).has_value());

  Trainer trainer;
  ASSERT_TRUE(trainer.init(cfg, box, frames, std::move(gm), true).has_value());

  bool saw_full_4 = false;
  bool saw_cleanup_8 = false;
  bool saw_final_11 = false;
  int active_at_11 = 0;
  TrainCallbacks cbs{};
  cbs.on_step = [&](const TrainStepMetrics& m) {
    if (m.iter == 4) saw_full_4 = m.refined;
    if (m.iter == 8) saw_cleanup_8 = (m.refined && m.reordered);
    if (m.iter == 11) {
      saw_final_11 = (m.refined && m.reordered);
      active_at_11 = m.active_splats;
    }
  };

  auto run_res = trainer.run(prefetcher, cbs, 0, nullptr, /*run_final_eval=*/true);
  prefetcher.close();
  std::filesystem::remove_all(root, ec);

  ASSERT_TRUE(run_res.has_value()) << run_res.error();
  EXPECT_EQ(run_res->num_views, 2);
  EXPECT_TRUE(saw_full_4);
  EXPECT_TRUE(saw_cleanup_8);
  EXPECT_TRUE(saw_final_11);

  // After run() finishes, post-eval crop_to_roi must have removed all 3 outside splats!
  const int post_crop_count = int(trainer.model().count());
  EXPECT_GT(post_crop_count, 0);
  EXPECT_LT(post_crop_count, active_at_11);  // Outside splats survived through FinalCleanup & evaluate(), then cropped!

  std::vector<float> final_m;
  std::vector<uint8_t> final_f;
  trainer.model().means.download(final_m);
  trainer.model().free_mask.download(final_f);
  for (int i = 0; i < post_crop_count; ++i) {
    EXPECT_EQ(final_f[size_t(i)], 0u);
    EXPECT_LE(std::abs(final_m[i * 3 + 0] - box.center[0]), box.half_extent[0] + 1e-4f);
    EXPECT_LE(std::abs(final_m[i * 3 + 1] - box.center[1]), box.half_extent[1] + 1e-4f);
    EXPECT_LE(std::abs(final_m[i * 3 + 2] - box.center[2]), box.half_extent[2] + 1e-4f);
  }

  // Part B: Checkpoint resume grace protection (Review Focus #3)
  // Restoring an at-cap converged model at iter=2000 right before a refine step must NOT evict
  // converged splats as zero-sensitivity victims before sensitivity EMAs have re-populated.
  constexpr int kCap = 1000;
  std::vector<float> c_pts;
  std::vector<uint8_t> c_col(kCap * 3, 180);
  for (int i = 0; i < kCap; ++i) {
    float row = float(i / 40) - 12.0f;
    float col_i = float(i % 40) - 19.5f;
    c_pts.push_back(col_i * 0.04f);
    c_pts.push_back(row * 0.04f);
    c_pts.push_back(3.0f);
  }
  GaussianModel gm_ckpt;
  gm_ckpt.init_from_points(c_pts, c_col, 0, 0.85f);
  gm_ckpt.scene_scale = 10.0f;

  TrainConfig rcfg{};
  rcfg.iterations = 2100;
  rcfg.max_cap = kCap;
  rcfg.refine_every = 4;
  rcfg.stop_refine = 2080;
  rcfg.grow_until_iter = 2080;
  rcfg.morton_reorder_interval = 0;  // Disable periodic reorder at iter=2000 so slot indices stay 1:1
  rcfg.use_skybox = false;
  rcfg.use_mask = false;
  rcfg.use_depth_loss = false;
  rcfg.use_normal_loss = false;
  rcfg.use_exposure_correction = false;
  rcfg.sb_lobes = 0;
  // Zero LRs so any parameter change across iter=2004 refine proves an unwanted living-victim exchange!
  rcfg.means_lr = 0.0f;
  rcfg.quat_lr = 0.0f;
  rcfg.scale_lr = 0.0f;
  rcfg.opacity_lr = 0.0f;
  rcfg.sh0_lr = 0.0f;

  std::vector<float> orig_c_means;
  gm_ckpt.means.download(orig_c_means);

  // Save checkpoint at iter=2000 and restore into a fresh Trainer
  SkyboxSH dummy_sky;
  dummy_sky.init(true);
  const auto ckpt_p = std::filesystem::temp_directory_path() / "gsplat_test_mrnf_grace.gsckpt";
  std::filesystem::remove(ckpt_p, ec);
  ASSERT_TRUE(save_checkpoint(ckpt_p, 2000, rcfg, OrientedCropBox{}, gm_ckpt, dummy_sky).has_value());
  auto loaded = load_checkpoint(ckpt_p);
  std::filesystem::remove(ckpt_p, ec);
  ASSERT_TRUE(loaded.has_value()) << loaded.error();

  Trainer resumed;
  ASSERT_TRUE(resumed.init(rcfg, OrientedCropBox{}, frames, std::move(loaded->model), true).has_value());
  ASSERT_TRUE(resumed.restore_from_checkpoint(*loaded).has_value());
  EXPECT_EQ(resumed.start_iteration(), 2000);

  // Step the resumed Trainer through iter 2000..2004 (hitting at-cap refine at 2004) with contrasting GT.
  // Because restore_from_checkpoint must call mrnf_.on_checkpoint_restore(2000, kCap),
  // all 40 converged splats receive newborn grace and ZERO living victims may be evicted/split!
  GpuBuffer<float> d_gt;
  std::vector<float> h_gt(size_t(3) * W * H, 0.1f);
  d_gt.upload(h_gt);
  FrameBatchGpu fbatch{};
  fbatch.width = W; fbatch.height = H; fbatch.rgb_chw = d_gt.data();
  for (int it = 2000; it <= 2004; ++it) {
    auto sr = resumed.step_frame(it, uint32_t(it % 2), fbatch);
    ASSERT_TRUE(sr.has_value()) << sr.error();
    if (it == 2004) {
      EXPECT_TRUE(sr->refined);
      EXPECT_EQ(sr->active_splats, kCap);
    }
  }
  GSPLAT_CUDA_CHECK(cudaStreamSynchronize(resumed.stream()));
  EXPECT_EQ(resumed.model().active_count(), size_t(kCap));
  std::vector<float> after_c_means;
  resumed.model().means.download(after_c_means);
  ASSERT_EQ(after_c_means.size(), orig_c_means.size());
  for (size_t i = 0; i < orig_c_means.size(); ++i) {
    EXPECT_FLOAT_EQ(after_c_means[i], orig_c_means[i]) << "converged splat evicted/split at idx " << (i / 3);
  }
}

TEST(TrainerEndToEndTest, ZeroVisibleSplatsFrameSkipsDenseFallbackAndPreservesParams) {
  // Reproduces the exact pre-cull frame_screen_share + visible_count==0 hazard:
  // Step 0 (cam 0) renders a large splat leaving non-zero gradients in v_* buffers.
  // Step 1 (cam 1) places the camera just past the splat center (mean_c0.z = -0.4 > -r_gauss),
  // so project_count_kernel writes frame_screen_share=1.0 > 0.08 before culling to visible_count==0.
  // Trainer::step_frame must NOT fall back to dense O(N) surfel/Adam/post-step kernels!
  constexpr int W = 32, H = 32;
  std::vector<CameraFrameMeta> frames(2);
  for (int i = 0; i < 2; ++i) {
    auto& f = frames[i];
    f.uid = uint32_t(i);
    f.image_id = uint32_t(i + 1);
    f.camera_id = 1;
    f.width = W;
    f.height = H;
    f.fx = 28.0f;
    f.fy = 28.0f;
    f.cx = 16.0f;
    f.cy = 16.0f;
    f.model_id = 1;
    f.R_w2c[0] = f.R_w2c[4] = f.R_w2c[8] = 1.0f;
    f.t_w2c[2] = (i == 0) ? 0.0f : -2.4f;  // cam 0 at z=0 sees splat at z=2; cam 1 at z=2.4 has splat at z_c=-0.4
    f.image_path = "zero_vis_" + std::to_string(i) + ".jpg";
  }

  std::vector<float> pts = {0.0f, 0.0f, 2.0f};
  std::vector<uint8_t> cols = {200, 120, 80};
  GaussianModel gm;
  gm.init_from_points(pts, cols, 0, 0.8f);
  gm.scene_scale = 5.0f;
  // Make splat large enough that r_gauss ≈ 1.3m > 0.4m (triggers pre-cull share=1.0 on cam 1!)
  std::vector<float> big_ls = {std::log(0.4f), std::log(0.4f), std::log(0.4f)};
  gm.log_scales.upload(big_ls);

  TrainConfig cfg{};
  cfg.iterations = 10;
  cfg.max_cap = 1000;
  cfg.refine_every = 100;
  cfg.morton_reorder_interval = 100;
  cfg.use_skybox = false;
  cfg.use_mask = false;
  cfg.use_depth_loss = false;
  cfg.use_normal_loss = false;
  cfg.use_exposure_correction = false;
  cfg.sb_lobes = 0;

  Trainer trainer;
  ASSERT_TRUE(trainer.init(cfg, OrientedCropBox{}, frames, std::move(gm), true).has_value());

  GpuBuffer<float> d_gt;
  std::vector<float> h_gt(size_t(3) * W * H, 0.25f);
  d_gt.upload(h_gt);
  FrameBatchGpu batch{};
  batch.width = W;
  batch.height = H;
  batch.rgb_chw = d_gt.data();

  // Step 0 on cam 0 (visible): populates non-zero gradients in v_*
  auto r0 = trainer.step_frame(0, 0, batch);
  ASSERT_TRUE(r0.has_value()) << r0.error();
  GSPLAT_CUDA_CHECK(cudaStreamSynchronize(trainer.stream()));

  std::vector<float> m0, ls0, sh0_0, op0;
  trainer.model().means.download(m0);
  trainer.model().log_scales.download(ls0);
  trainer.model().sh0.download(sh0_0);
  trainer.model().logit_opacities.download(op0);

  // Step 1 on cam 1 (visible_count == 0): must leave ALL splat parameters untouched!
  auto r1 = trainer.step_frame(1, 1, batch);
  ASSERT_TRUE(r1.has_value()) << r1.error();
  GSPLAT_CUDA_CHECK(cudaStreamSynchronize(trainer.stream()));

  std::vector<float> m1, ls1, sh0_1, op1;
  trainer.model().means.download(m1);
  trainer.model().log_scales.download(ls1);
  trainer.model().sh0.download(sh0_1);
  trainer.model().logit_opacities.download(op1);

  for (size_t i = 0; i < m0.size(); ++i) EXPECT_FLOAT_EQ(m1[i], m0[i]);
  for (size_t i = 0; i < ls0.size(); ++i) EXPECT_FLOAT_EQ(ls1[i], ls0[i]);
  for (size_t i = 0; i < sh0_0.size(); ++i) EXPECT_FLOAT_EQ(sh0_1[i], sh0_0[i]);
  for (size_t i = 0; i < op0.size(); ++i) EXPECT_FLOAT_EQ(op1[i], op0[i]);
}

TEST(TrainerEndToEndTest, ConcurrentViewerInteractionPreservesTrainingThroughput) {
  const int W = 512, H = 512;
  const int hw = W * H;
  const int N = 40000;

  std::vector<float> pts(size_t(N) * 3);
  std::vector<uint8_t> cols(size_t(N) * 3, 140);
  std::mt19937 rng(42);
  std::uniform_real_distribution<float> xy(-1.8f, 1.8f);
  std::uniform_real_distribution<float> z(2.0f, 5.0f);
  for (int i = 0; i < N; ++i) {
    pts[size_t(i) * 3 + 0] = xy(rng);
    pts[size_t(i) * 3 + 1] = xy(rng);
    pts[size_t(i) * 3 + 2] = z(rng);
  }

  CameraFrameMeta cam{};
  cam.uid = 1;
  cam.camera_id = 1;
  cam.image_id = 1;
  cam.width = W;
  cam.height = H;
  cam.model_id = 1;
  cam.fx = 360.0f;
  cam.fy = 360.0f;
  cam.cx = 256.0f;
  cam.cy = 256.0f;

  TrainConfig cfg{};
  cfg.iterations = 200;
  cfg.max_cap = N + 1000;
  cfg.refine_every = 1000;
  cfg.stop_refine = 1000;
  cfg.morton_reorder_interval = 1000;
  cfg.use_skybox = false;
  cfg.use_mask = false;
  cfg.use_depth_loss = false;
  cfg.use_normal_loss = false;
  cfg.use_exposure_correction = false;
  cfg.sb_lobes = 0;

  GaussianModel gm;
  gm.init_from_points(pts, cols, 0, 0.5f);
  Trainer trainer;
  ASSERT_TRUE(trainer.init(cfg, OrientedCropBox{}, {cam}, std::move(gm), true).has_value());

  std::vector<float> h_gt(size_t(3) * hw, 0.5f);
  GpuBuffer<float> d_gt;
  d_gt.upload(h_gt);
  FrameBatchGpu batch{};
  batch.uid = 1;
  batch.camera_id = 1;
  batch.width = W;
  batch.height = H;
  batch.rgb_chw = d_gt.data();

  // Warmup
  for (int it = 0; it < 5; ++it) {
    ASSERT_TRUE(trainer.step_frame(it, 0, batch, trainer.stream()).has_value());
  }
  GSPLAT_CUDA_CHECK(cudaStreamSynchronize(trainer.stream()));

  // Baseline: 25 steps without viewer
  constexpr int kSteps = 25;
  const auto base_t0 = std::chrono::steady_clock::now();
  for (int it = 5; it < 5 + kSteps; ++it) {
    ASSERT_TRUE(trainer.step_frame(it, 0, batch, trainer.stream()).has_value());
  }
  GSPLAT_CUDA_CHECK(cudaStreamSynchronize(trainer.stream()));
  const double base_ms = std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - base_t0)
                             .count();

  // Concurrent viewer rendering from decoupled async ViewerSnapshot at ~60Hz on a high-priority stream
  trainer.request_viewer_snapshot();
  ASSERT_TRUE(trainer.step_frame(5 + kSteps, 0, batch, trainer.stream()).has_value());
  GSPLAT_CUDA_CHECK(cudaStreamSynchronize(trainer.stream()));
  ASSERT_TRUE(trainer.has_viewer_snapshot());

  int least_pri = 0;
  int greatest_pri = 0;
  cudaStream_t viewer_stream = nullptr;
  if (cudaDeviceGetStreamPriorityRange(&least_pri, &greatest_pri) == cudaSuccess &&
      least_pri != greatest_pri) {
    ASSERT_EQ(cudaStreamCreateWithPriority(&viewer_stream, cudaStreamNonBlocking, greatest_pri), cudaSuccess);
  } else {
    ASSERT_EQ(cudaStreamCreateWithFlags(&viewer_stream, cudaStreamNonBlocking), cudaSuccess);
  }
  PhaseArena viewer_arena;
  const int vW = 256, vH = 256;
  GpuBuffer<float> v_rgb;
  v_rgb.resize_discard(size_t(3) * vW * vH);

  std::atomic<bool> stop_viewer{false};
  std::atomic<int> viewer_frames{0};
  std::vector<double> viewer_lat_ms;
  std::thread viewer_thread([&]() {
    raster::CameraViewPod vcam{};
    vcam.model_id = 1;
    vcam.width = vW;
    vcam.height = vH;
    vcam.fx = 180.0f;
    vcam.fy = 180.0f;
    vcam.cx = 128.0f;
    vcam.cy = 128.0f;
    vcam.R_w2c[0] = 1.0f;
    vcam.R_w2c[4] = 1.0f;
    vcam.R_w2c[8] = 1.0f;
    vcam.near_plane = 0.05f;
    vcam.far_plane = 1e4f;

    auto next_tick = std::chrono::steady_clock::now();
    auto last_snap_req = next_tick;
    while (!stop_viewer.load(std::memory_order_acquire)) {
      const auto ft0 = std::chrono::steady_clock::now();
      if (std::chrono::duration<double>(ft0 - last_snap_req).count() >= 0.10) {
        trainer.request_viewer_snapshot();
        last_snap_req = ft0;
      }
      int slot_idx = -1;
      if (const auto* snap = trainer.acquire_viewer_snapshot(slot_idx)) {
        const auto& mdl = snap->model;
        raster::GaussianViewPod gpod{};
        gpod.count = int(mdl.count());
        gpod.means = mdl.means.data();
        gpod.quats = mdl.quats.data();
        gpod.log_scales = mdl.log_scales.data();
        gpod.logit_opacities = mdl.logit_opacities.data();
        gpod.sh0 = mdl.sh0.data();
        gpod.free_mask = mdl.free_mask.data();
        raster::RasterForwardOut rout{};
        rout.rgb = v_rgb.data();
        viewer_arena.reset();
        (void)raster::rasterize_forward(
            vcam, gpod, viewer_arena.as_scratch_allocator(), rout, nullptr, viewer_stream);
        trainer.release_viewer_snapshot(slot_idx, viewer_stream);
      }
      GSPLAT_CUDA_CHECK(cudaStreamSynchronize(viewer_stream));
      const auto ft1 = std::chrono::steady_clock::now();
      viewer_lat_ms.push_back(std::chrono::duration<double, std::milli>(ft1 - ft0).count());
      viewer_frames.fetch_add(1, std::memory_order_relaxed);
      next_tick += std::chrono::milliseconds(16);
      if (next_tick > ft1) {
        std::this_thread::sleep_until(next_tick);
      } else {
        next_tick = ft1;
      }
    }
  });

  // Let viewer spin up 2 frames before timing
  while (viewer_frames.load(std::memory_order_relaxed) < 2) {
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
  }

  const auto conc_t0 = std::chrono::steady_clock::now();
  for (int it = 6 + kSteps; it < 6 + 2 * kSteps; ++it) {
    ASSERT_TRUE(trainer.step_frame(it, 0, batch, trainer.stream()).has_value());
  }
  GSPLAT_CUDA_CHECK(cudaStreamSynchronize(trainer.stream()));
  const double conc_ms = std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - conc_t0)
                             .count();

  stop_viewer.store(true, std::memory_order_release);
  viewer_thread.join();
  trainer.release_viewer_snapshot_buffers();
  GSPLAT_CUDA_CHECK(cudaStreamDestroy(viewer_stream));

  ASSERT_FALSE(viewer_lat_ms.empty());
  std::sort(viewer_lat_ms.begin(), viewer_lat_ms.end());
  const double p95_ms = viewer_lat_ms[(viewer_lat_ms.size() * 95) / 100];
  const double slowdown = conc_ms / std::max(base_ms, 1.0);
  RecordProperty("baseline_ms", std::to_string(base_ms));
  RecordProperty("concurrent_ms", std::to_string(conc_ms));
  RecordProperty("slowdown_ratio", std::to_string(slowdown));
  RecordProperty("viewer_frames", std::to_string(viewer_frames.load()));
  RecordProperty("viewer_p95_ms", std::to_string(p95_ms));
  // Preserve BOTH fast training AND responsive 60Hz interactive viewer latency.
  EXPECT_LT(slowdown, 1.40) << "baseline_ms=" << base_ms
                            << ", concurrent_ms=" << conc_ms
                            << ", viewer_frames=" << viewer_frames.load();
  EXPECT_LT(p95_ms, 16.0) << "viewer p95 latency exceeded 60Hz frame budget: " << p95_ms << " ms";
}

TEST(TrainerEndToEndTest, ViewerSnapshotAsyncLifecycleAndDoubleBuffer) {
  const int W = 128, H = 96;
  const int hw = W * H;
  const int N = 2048;

  std::vector<float> pts(size_t(N) * 3);
  std::vector<uint8_t> cols(size_t(N) * 3, 180);
  std::mt19937 rng(7);
  std::uniform_real_distribution<float> xy(-1.0f, 1.0f);
  std::uniform_real_distribution<float> z(2.0f, 5.0f);
  for (int i = 0; i < N; ++i) {
    pts[size_t(i) * 3 + 0] = xy(rng);
    pts[size_t(i) * 3 + 1] = xy(rng);
    pts[size_t(i) * 3 + 2] = z(rng);
  }

  CameraFrameMeta cam{};
  cam.uid = 1;
  cam.camera_id = 1;
  cam.image_id = 1;
  cam.width = W;
  cam.height = H;
  cam.model_id = 1;
  cam.fx = 100.0f;
  cam.fy = 100.0f;
  cam.cx = 64.0f;
  cam.cy = 48.0f;

  TrainConfig cfg{};
  cfg.iterations = 20;
  cfg.max_cap = N + 512;
  cfg.refine_every = 100;
  cfg.stop_refine = 100;
  cfg.morton_reorder_interval = 100;
  cfg.use_skybox = true;
  cfg.use_mask = false;
  cfg.use_depth_loss = false;
  cfg.use_normal_loss = false;
  cfg.use_exposure_correction = false;
  cfg.sb_lobes = 2;

  GaussianModel gm;
  gm.init_from_points(pts, cols, 2, 0.5f);
  Trainer trainer;
  ASSERT_TRUE(trainer.init(cfg, OrientedCropBox{}, {cam}, std::move(gm), false).has_value());

  std::vector<float> h_gt(size_t(3) * hw, 0.4f);
  GpuBuffer<float> d_gt;
  d_gt.upload(h_gt);
  FrameBatchGpu batch{};
  batch.uid = 1;
  batch.camera_id = 1;
  batch.width = W;
  batch.height = H;
  batch.rgb_chw = d_gt.data();

  // Headless step without request does not allocate snapshot buffers.
  ASSERT_TRUE(trainer.step_frame(0, 0, batch, trainer.stream()).has_value());
  GSPLAT_CUDA_CHECK(cudaStreamSynchronize(trainer.stream()));
  EXPECT_FALSE(trainer.has_viewer_snapshot());
  EXPECT_EQ(trainer.viewer_snapshot_iter(), -1);

  // Request first snapshot -> published to slot 0 with diffuse-only fields + skybox.
  trainer.request_viewer_snapshot();
  ASSERT_TRUE(trainer.step_frame(1, 0, batch, trainer.stream()).has_value());
  GSPLAT_CUDA_CHECK(cudaStreamSynchronize(trainer.stream()));
  EXPECT_TRUE(trainer.has_viewer_snapshot());
  EXPECT_EQ(trainer.viewer_snapshot_iter(), 1);

  int slot0 = -1;
  const auto* snap0 = trainer.acquire_viewer_snapshot(slot0);
  ASSERT_NE(snap0, nullptr);
  EXPECT_GE(slot0, 0);
  EXPECT_EQ(snap0->iter, 1);
  EXPECT_EQ(snap0->model.count(), size_t(N));
  EXPECT_EQ(snap0->model.num_sb_lobes, 0);
  EXPECT_FALSE(snap0->skybox.locked_closed_black);

  // While viewer holds slot0, trainer publishes the next requested snapshot to the alternate slot
  // without stalling or overwriting slot0.
  trainer.request_viewer_snapshot();
  ASSERT_TRUE(trainer.step_frame(2, 0, batch, trainer.stream()).has_value());
  GSPLAT_CUDA_CHECK(cudaStreamSynchronize(trainer.stream()));
  EXPECT_EQ(snap0->iter, 1);

  cudaStream_t reader_stream = nullptr;
  ASSERT_EQ(cudaStreamCreateWithFlags(&reader_stream, cudaStreamNonBlocking), cudaSuccess);
  trainer.release_viewer_snapshot(slot0, reader_stream);

  int slot1 = -1;
  const auto* snap1 = trainer.acquire_viewer_snapshot(slot1);
  ASSERT_NE(snap1, nullptr);
  EXPECT_NE(slot1, slot0);
  EXPECT_EQ(snap1->iter, 2);
  EXPECT_EQ(snap1->model.count(), size_t(N));
  trainer.release_viewer_snapshot(slot1, reader_stream);
  GSPLAT_CUDA_CHECK(cudaStreamSynchronize(reader_stream));
  GSPLAT_CUDA_CHECK(cudaStreamDestroy(reader_stream));

  // Explicit buffer release frees snapshot VRAM cleanly.
  trainer.release_viewer_snapshot_buffers();
  EXPECT_FALSE(trainer.has_viewer_snapshot());
  EXPECT_EQ(trainer.viewer_snapshot_iter(), -1);
}

TEST(TrainerEndToEndTest, ViewerSnapshotConcurrentMrnfMortonAndBlockingRelease) {
  const int W = 96, H = 72;
  const int hw = W * H;
  const int N = 1024;

  std::vector<float> pts(size_t(N) * 3);
  std::vector<uint8_t> cols(size_t(N) * 3, 175);
  std::mt19937 rng(19);
  std::uniform_real_distribution<float> xy(-1.0f, 1.0f);
  std::uniform_real_distribution<float> z(2.0f, 5.0f);
  for (int i = 0; i < N; ++i) {
    pts[size_t(i) * 3 + 0] = xy(rng);
    pts[size_t(i) * 3 + 1] = xy(rng);
    pts[size_t(i) * 3 + 2] = z(rng);
  }

  CameraFrameMeta cam{};
  cam.uid = 1;
  cam.camera_id = 1;
  cam.image_id = 1;
  cam.width = W;
  cam.height = H;
  cam.model_id = 1;
  cam.fx = 80.0f;
  cam.fy = 80.0f;
  cam.cx = 48.0f;
  cam.cy = 36.0f;

  TrainConfig cfg{};
  cfg.iterations = 24;
  cfg.max_cap = N * 4;
  cfg.refine_every = 3;
  cfg.grow_until_iter = 18;
  cfg.stop_refine = 20;
  cfg.morton_reorder_interval = 6;
  cfg.use_skybox = true;
  cfg.use_mask = false;
  cfg.use_depth_loss = false;
  cfg.use_normal_loss = false;
  cfg.use_exposure_correction = false;
  cfg.sb_lobes = 0;

  GaussianModel gm;
  gm.init_from_points(pts, cols, 0, 0.5f);
  Trainer trainer;
  ASSERT_TRUE(trainer.init(cfg, OrientedCropBox{}, {cam}, std::move(gm), false).has_value());

  std::vector<float> h_gt(size_t(3) * hw, 0.45f);
  GpuBuffer<float> d_gt;
  d_gt.upload(h_gt);
  FrameBatchGpu batch{};
  batch.uid = 1;
  batch.camera_id = 1;
  batch.width = W;
  batch.height = H;
  batch.rgb_chw = d_gt.data();

  cudaStream_t viewer_stream = nullptr;
  ASSERT_EQ(cudaStreamCreateWithFlags(&viewer_stream, cudaStreamNonBlocking), cudaSuccess);
  GpuBuffer<float> scratch_means;
  scratch_means.reserve(size_t(cfg.max_cap) * 3);

  std::atomic<bool> stop_reader{false};
  std::atomic<int> reader_reads{0};
  std::atomic<bool> reader_bad_count{false};

  std::thread reader([&]() {
    while (!stop_reader.load(std::memory_order_acquire)) {
      int slot = -1;
      if (const auto* snap = trainer.acquire_viewer_snapshot(slot)) {
        const size_t cnt = snap->model.count();
        if (cnt == 0 || cnt > size_t(cfg.max_cap)) {
          reader_bad_count.store(true, std::memory_order_release);
        } else {
          // Async D2D read WITHOUT host sync before release to exercise read_done CUDA event tracking.
          (void)cudaMemcpyAsync(
              scratch_means.data(), snap->model.means.data(),
              cnt * 3 * sizeof(float), cudaMemcpyDeviceToDevice, viewer_stream);
          reader_reads.fetch_add(1, std::memory_order_relaxed);
        }
        trainer.release_viewer_snapshot(slot, viewer_stream);
      }
      std::this_thread::yield();
    }
  });

  for (int it = 0; it < cfg.iterations; ++it) {
    if (it % 2 == 0) {
      trainer.request_viewer_snapshot();
    }
    auto res = trainer.step_frame(it, 0, batch, trainer.stream());
    ASSERT_TRUE(res.has_value()) << res.error();
  }
  GSPLAT_CUDA_CHECK(cudaStreamSynchronize(trainer.stream()));

  stop_reader.store(true, std::memory_order_release);
  reader.join();
  GSPLAT_CUDA_CHECK(cudaStreamSynchronize(viewer_stream));
  EXPECT_FALSE(reader_bad_count.load());
  EXPECT_GT(reader_reads.load(), 0);

  // Verify release_viewer_snapshot_buffers() waits cleanly for an active reader holding a slot,
  // and that stream 0 (nullptr) release works without error.
  trainer.request_viewer_snapshot();
  ASSERT_TRUE(trainer.step_frame(cfg.iterations, 0, batch, trainer.stream()).has_value());
  GSPLAT_CUDA_CHECK(cudaStreamSynchronize(trainer.stream()));
  ASSERT_TRUE(trainer.has_viewer_snapshot());

  int held_slot = -1;
  const auto* held_snap = trainer.acquire_viewer_snapshot(held_slot);
  ASSERT_NE(held_snap, nullptr);
  std::atomic<bool> holder_released{false};
  std::thread delayed_release([&]() {
    std::this_thread::sleep_for(std::chrono::milliseconds(25));
    holder_released.store(true, std::memory_order_release);
    trainer.release_viewer_snapshot(held_slot, nullptr);  // stream 0
  });
  trainer.release_viewer_snapshot_buffers();
  EXPECT_TRUE(holder_released.load(std::memory_order_acquire));
  delayed_release.join();
  EXPECT_FALSE(trainer.has_viewer_snapshot());
  EXPECT_EQ(trainer.viewer_snapshot_iter(), -1);

  GSPLAT_CUDA_CHECK(cudaStreamDestroy(viewer_stream));
}

TEST(RegressionTest, DistortionQuotientRuleParity) {
  // Coupled distortion + mean-median gradients MUST match exact central finite differences
  // on both front wall and behind-wall ghost!
  {
    const int W = 16, H = 16;
    const int hw = W * H;
    const float d_min = 0.5f, d_max = 10.0f;

    raster::CameraViewPod cam{};
    cam.model_id = 1;
    cam.width = W; cam.height = H;
    cam.fx = 24.0f; cam.fy = 24.0f;
    cam.cx = 8.0f; cam.cy = 8.0f;
    cam.R_w2c[0] = cam.R_w2c[4] = cam.R_w2c[8] = 1.0f;
    cam.near_plane = 0.05f; cam.far_plane = 100.0f;

    // Splat 0: front wall at z=2.0m (opac ≈ 0.86), Splat 1: behind-wall ghost at z=5.0m (opac = 0.50)
    std::vector<float> h_means = {0.0f, 0.0f, 2.0f,  0.0f, 0.0f, 5.0f};
    std::vector<float> h_quats = {1, 0, 0, 0,  1, 0, 0, 0};
    std::vector<float> h_lscales = {
        std::log(2.5f), std::log(2.5f), std::log(0.05f),
        std::log(2.5f), std::log(2.5f), std::log(0.05f)};
    std::vector<float> h_lopac = {1.85f, 0.0f};
    std::vector<float> h_sh0(6, 0.3f);

    GpuBuffer<float> d_means, d_quats, d_lscales, d_lopac, d_sh0;
    d_means.upload(h_means);
    d_quats.upload(h_quats);
    d_lscales.upload(h_lscales);
    d_lopac.upload(h_lopac);
    d_sh0.upload(h_sh0);

    std::vector<uint16_t> h_du16(hw, encode_depth_u16(2.0f, d_min, d_max));
    std::vector<uint16_t> h_noct(hw, encode_oct16_normal(0.0f, 0.0f, -1.0f));
    std::vector<uint8_t> h_mask(hw, static_cast<uint8_t>(MaskBand::Solid));
    GpuBuffer<uint16_t> d_du16, d_noct;
    GpuBuffer<uint8_t> d_mask;
    d_du16.upload(h_du16);
    d_noct.upload(h_noct);
    d_mask.upload(h_mask);

    GpuBuffer<float> d_rgb, d_a, d_ed, d_med, d_m2, d_nc;
    GpuBuffer<float> d_va, d_vdc, d_vdvo, d_vmed, d_vdm2, d_vnc;
    GpuBuffer<float> d_vmeans, d_vopac;
    d_rgb.resize(3 * hw); d_a.resize(hw); d_ed.resize(hw); d_med.resize(hw); d_m2.resize(hw); d_nc.resize(3 * hw);
    d_va.resize(hw); d_vdc.resize(hw); d_vdvo.resize(hw); d_vmed.resize(hw); d_vdm2.resize(hw); d_vnc.resize(3 * hw);
    d_vmeans.resize(6); d_vopac.resize(2);

    PhaseArena arena;
    GeometryLossRunner geom_runner;

    auto run_dist_loss = [&](const std::vector<float>& lopac_vec,
                             std::vector<float>* out_vopac) -> float {
      d_lopac.upload(lopac_vec);
      raster::GaussianViewPod gpod{};
      gpod.count = 2;
      gpod.means = d_means.data();
      gpod.quats = d_quats.data();
      gpod.log_scales = d_lscales.data();
      gpod.logit_opacities = d_lopac.data();
      gpod.sh0 = d_sh0.data();

      raster::RasterForwardOut fout{};
      fout.rgb = d_rgb.data();
      fout.alpha = d_a.data();
      fout.expected_depth = d_ed.data();
      fout.median_depth = d_med.data();
      fout.depth_m2 = d_m2.data();
      fout.normal_cam = d_nc.data();

      raster::RasterSavedState saved{};
      arena.reset();
      EXPECT_TRUE(raster::rasterize_forward(cam, gpod, arena.as_scratch_allocator(), fout, &saved, nullptr));

      GeometryLossConfig gcfg{};
      gcfg.use_depth_loss = true;
      gcfg.depth_loss_weight = 0.0f;       // Isolate distortion + mean-median quotient-rule terms
      gcfg.use_normal_loss = false;
      gcfg.depth_distortion_weight = 0.25f;
      gcfg.distortion_alpha_floor = 0.50f;
      gcfg.value_only_geometry_grad = true;
      gcfg.use_mask = true;

      GeometryLossInput gin{};
      gin.iter = 100;
      gin.width = W; gin.height = H;
      gin.sup_width = W; gin.sup_height = H;
      gin.depth_min_m = d_min; gin.depth_max_m = d_max;
      gin.alpha = d_a.data();
      gin.expected_depth = d_ed.data();
      gin.median_depth = d_med.data();
      gin.depth_m2 = d_m2.data();
      gin.normal_cam = d_nc.data();
      gin.mask_band = d_mask.data();
      gin.depth_u16 = d_du16.data();
      gin.normal_oct16 = d_noct.data();

      d_va.zero();
      GeometryLossOutput gout{};
      gout.v_alpha = d_va.data();
      gout.v_expected_depth_coupled = d_vdc.data();
      gout.v_expected_depth_value_only = d_vdvo.data();
      gout.v_median_depth = d_vmed.data();
      gout.v_depth_m2 = d_vdm2.data();
      gout.v_normal_cam_value_only = d_vnc.data();
      geom_runner.compute(gcfg, gin, gout);

      if (out_vopac != nullptr) {
        raster::RasterBackwardIn bin{};
        bin.v_alpha = d_va.data();
        bin.v_expected_depth_coupled = d_vdc.data();
        bin.v_expected_depth_value_only = d_vdvo.data();
        bin.v_median_depth = d_vmed.data();
        bin.v_depth_m2 = d_vdm2.data();

        raster::GaussianGradOut bout{};
        bout.v_means = d_vmeans.data();
        bout.v_logit_opacities = d_vopac.data();
        EXPECT_TRUE(raster::rasterize_backward(cam, gpod, saved, arena.as_scratch_allocator(), bin, bout, nullptr));
        d_vopac.download(*out_vopac);
      }
      return gout.distortion_loss;
    };

    std::vector<float> analytic_vop;
    const float base_loss = run_dist_loss(h_lopac, &analytic_vop);
    ASSERT_GT(base_loss, 0.0f);

    // Central finite difference check (physical sign + stop-grad denom parity when e <= 0.80m floor;
    // at e=2.0m v1.2.4 intentionally stop-grads denom = max(e, 0.80) so distortion never pushes depth to +inf).
    const float eps = 1e-3f;
    for (int s = 0; s < 2; ++s) {
      auto lp_vec = h_lopac;
      auto lm_vec = h_lopac;
      lp_vec[s] += eps;
      lm_vec[s] -= eps;
      const float fd = (run_dist_loss(lp_vec, nullptr) - run_dist_loss(lm_vec, nullptr)) / (2.0f * eps);
      // Same sign and close magnitude (within stop-grad denom normalization delta ~15%)
      EXPECT_GT(analytic_vop[s] * fd, 0.0f) << "splat=" << s;
      EXPECT_NEAR(analytic_vop[s], fd, std::max(5e-4f, 0.20f * std::abs(fd))) << "splat=" << s;
    }
    // Physical sign check: distortion + mean-median pushes ghost opacity DOWN (>0) and front wall UP (<0)!
    EXPECT_LT(analytic_vop[0], 0.0f);
    EXPECT_GT(analytic_vop[1], 0.0f);
  }
}

TEST(RegressionTest, EvalOnlyDiffuseExportParityAndFisheyeMaxTheta) {
  // 1. C-1: raster::compute_fisheye_max_theta returns finite monotonic bound matching GPU auto-path
  {
    const float dist[4] = {-0.03f, -0.01f, 0.005f, -0.002f};
    const float mt = raster::compute_fisheye_max_theta(dist);
    EXPECT_TRUE(std::isfinite(mt));
    EXPECT_GT(mt, 1.2f);
    EXPECT_LT(mt, 3.14159265f);

    const int W = 32, H = 32;
    const int hw = W * H;
    raster::CameraViewPod cam_auto{};
    cam_auto.model_id = 5;
    cam_auto.width = W; cam_auto.height = H;
    cam_auto.fx = 12.0f; cam_auto.fy = 12.0f;
    cam_auto.cx = 16.0f; cam_auto.cy = 16.0f;
    std::memcpy(cam_auto.dist, dist, sizeof(dist));
    cam_auto.max_theta = 0.0f;

    raster::CameraViewPod cam_pre = cam_auto;
    cam_pre.max_theta = mt;

    OrientedCropBox box{};
    box.enabled = true;
    box.center[0] = 0.0f; box.center[1] = 0.0f; box.center[2] = 2.0f;
    box.half_extent[0] = 1.0f; box.half_extent[1] = 1.0f; box.half_extent[2] = 1.0f;

    std::vector<float> h_pred(3 * hw, 0.2f), h_gt(3 * hw, 0.7f);
    std::vector<float> h_a(hw, 0.9f), h_ed(hw, 0.9f * 2.0f);
    GpuBuffer<float> dp, dg, da, ded, dv1, dv2, dva;
    dp.upload(h_pred); dg.upload(h_gt); da.upload(h_a); ded.upload(h_ed);
    dv1.resize(3 * hw); dv2.resize(3 * hw); dva.resize(hw);

    PhotometricLossConfig pcfg{};
    pcfg.lambda_dssim = 0.0f; pcfg.gradient_loss_weight = 0.0f; pcfg.thin_structure_weight = 0.0f;
    pcfg.use_mask = false; pcfg.crop_to_cropbox = true; pcfg.cropbox_loss_weight = 0.05f;

    PhotometricLossInput pin{};
    pin.width = W; pin.height = H;
    pin.cropbox = box;
    pin.corrected_rgb = dp.data(); pin.gt_rgb = dg.data();
    pin.alpha = da.data(); pin.expected_depth = ded.data();

    PhotometricLossRunner runner;
    PhotometricLossOutput pout{};
    pout.v_alpha = dva.data();

    pin.camera = cam_auto; pout.v_corrected_rgb = dv1.data();
    runner.compute(pcfg, pin, pout);
    pin.camera = cam_pre; pout.v_corrected_rgb = dv2.data();
    runner.compute(pcfg, pin, pout);

    std::vector<float> g1, g2;
    dv1.download(g1); dv2.download(g2);
    for (size_t i = 0; i < g1.size(); ++i) {
      EXPECT_FLOAT_EQ(g1[i], g2[i]);
    }
  }

  // 2. E-1 + E-2: Upward-facing ceiling scene where zero-initialized sb_lobes=2 injects +0.20 white glow.
  //    Loading exported PLY/SOG with num_sb_lobes=0 (as --eval-only now does) matches DiffuseEvaluator
  //    in-memory Diffuse metrics within < 0.05 dB and has SOG meta["antialias"] == false.
  {
    const auto dir = std::filesystem::temp_directory_path() / "geosun_test_eval_parity";
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    std::filesystem::create_directories(dir, ec);

    // Ceiling patch at z = +2.0m; camera at origin looking straight UP (+Z world => view dir +Z,
    // maximizing zero-initialized SB lobe response exp(beta * (dot(v, +Z) - 1)) = 1.0!).
    std::vector<float> xyz;
    std::vector<uint8_t> rgb_u8;
    for (int iy = -2; iy <= 2; ++iy) {
      for (int ix = -2; ix <= 2; ++ix) {
        xyz.push_back(float(ix) * 0.45f);
        xyz.push_back(float(iy) * 0.45f);
        xyz.push_back(2.0f);
        rgb_u8.push_back(110);
        rgb_u8.push_back(110);
        rgb_u8.push_back(110);
      }
    }

    GaussianModel orig;
    orig.init_from_points(xyz, rgb_u8, 2, 0.98f);  // Trained model has sb_lobes = 2
    // Ensure solid opaque ceiling coverage across the entire 32x32 viewport (alpha ~ 1.0)
    std::vector<float> solid_scales(orig.count() * 3, std::log(0.85f));
    orig.log_scales.upload(solid_scales);

    const auto ply_path = dir / "ceiling.ply";
    const auto sog_path = dir / "ceiling.sog";
    ASSERT_TRUE(write_splat_ply(ply_path, orig).has_value());
    ASSERT_TRUE(write_sog(sog_path, orig).has_value());

    // Confirm SOG metadata declares antialias=false
    {
      std::ifstream ifs(sog_path, std::ios::binary | std::ios::ate);
      ASSERT_TRUE(ifs.good());
      const size_t fsz = size_t(ifs.tellg());
      ifs.seekg(0, std::ios::beg);
      std::string raw(fsz, '\0');
      ifs.read(raw.data(), std::streamsize(fsz));
      EXPECT_NE(raw.find("\"antialias\":false"), std::string::npos);
    }

    GaussianModel ply_no_sb, sog_no_sb, ply_buggy_sb;
    ASSERT_TRUE(read_splat_ply(ply_path, ply_no_sb, 0).has_value());
    ASSERT_TRUE(read_sog(sog_path, sog_no_sb, 0).has_value());
    ASSERT_TRUE(read_splat_ply(ply_path, ply_buggy_sb, 2).has_value());
    EXPECT_EQ(ply_no_sb.num_sb_lobes, 0);
    EXPECT_EQ(sog_no_sb.num_sb_lobes, 0);

    const int W = 32, H = 32;
    const int hw = W * H;
    CameraFrameMeta meta{};
    meta.model_id = 1;
    meta.width = W; meta.height = H;
    meta.fx = 24.0f; meta.fy = 24.0f;
    meta.cx = 16.0f; meta.cy = 16.0f;
    // Camera at (0,0,0) looking toward +Z (identity R_w2c, t_w2c=0) -> ray dir is +Z!
    meta.R_w2c[0] = meta.R_w2c[4] = meta.R_w2c[8] = 1.0f;

    std::vector<float> h_gt(3 * hw, 110.0f / 255.0f);
    std::vector<uint8_t> h_mask(hw, static_cast<uint8_t>(MaskBand::Solid));
    GpuBuffer<float> d_gt;
    GpuBuffer<uint8_t> d_mask;
    d_gt.upload(h_gt);
    d_mask.upload(h_mask);

    FrameBatchGpu batch{};
    batch.width = W; batch.height = H;
    batch.rgb_chw = d_gt.data();
    batch.mask_band = d_mask.data();

    PhaseArena arena;
    DiffuseEvaluator evaluator;
    const EvalViewMetrics ref_diffuse =
        evaluator.evaluate_view(meta, batch, orig, nullptr, true, arena, nullptr, nullptr, /*strip_sb=*/true);
    const EvalViewMetrics ply_eval =
        evaluator.evaluate_view(meta, batch, ply_no_sb, nullptr, true, arena, nullptr, nullptr, /*strip_sb=*/false);
    const EvalViewMetrics sog_eval =
        evaluator.evaluate_view(meta, batch, sog_no_sb, nullptr, true, arena, nullptr, nullptr, /*strip_sb=*/false);
    const EvalViewMetrics buggy_eval =
        evaluator.evaluate_view(meta, batch, ply_buggy_sb, nullptr, true, arena, nullptr, nullptr, /*strip_sb=*/false);

    EXPECT_NEAR(ply_eval.psnr, ref_diffuse.psnr, 0.02f);
    EXPECT_NEAR(sog_eval.psnr, ref_diffuse.psnr, 0.05f);
    EXPECT_NEAR(ply_eval.raw_bias, ref_diffuse.raw_bias, 1e-3f);
    // Sanity check that zero-initialized sb_lobes=2 genuinely caused strong positive brightening & PSNR drop
    EXPECT_LT(buggy_eval.psnr, ply_eval.psnr - 3.0f);
    EXPECT_GT(buggy_eval.raw_bias, ply_eval.raw_bias + 0.10f);

    std::filesystem::remove_all(dir, ec);
  }
}

TEST(RegressionTest, Wave1SlantedDepthBilinearSurfelDensePcaAndAppearanceGauge) {
  // 1. Sparse nearest-neighbor lookup (Route B): does NOT bleed across empty (0) holes when W > sup_W.
  {
    const int W = 32, H = 16;
    const int sup_W = 16, sup_H = 16;
    const int hw = W * H;
    const float d_min = 0.5f, d_max = 10.0f;

    // 3x3 valid patch centered at (sx=8, sy=8) surrounded by 0 holes:
    // center pixels (x=16,17; y=8) have valid 4-neighbors (interior), while outside holes get exact 0!
    std::vector<uint16_t> h_du16(sup_W * sup_H, 0u);
    for (int dy = -1; dy <= 1; ++dy) {
      for (int dx = -1; dx <= 1; ++dx) {
        h_du16[(8 + dy) * sup_W + (8 + dx)] = encode_depth_u16(4.0f, d_min, d_max);
      }
    }

    std::vector<float> h_a(hw, 0.95f), h_ed(hw, 0.95f * 3.0f);
    std::vector<uint8_t> h_mask(hw, static_cast<uint8_t>(MaskBand::Solid));

    GpuBuffer<float> da, ded, dva, dvdc, dvdvo;
    GpuBuffer<uint16_t> ddu;
    GpuBuffer<uint8_t> dmask;
    da.upload(h_a); ded.upload(h_ed); ddu.upload(h_du16); dmask.upload(h_mask);
    dva.resize(hw); dvdc.resize(hw); dvdvo.resize(hw);
    dva.zero();

    GeometryLossConfig cfg{};
    cfg.use_depth_loss = true;
    cfg.depth_loss_weight = 2.0f;
    cfg.use_normal_loss = false;
    cfg.depth_distortion_weight = 0.0f;
    cfg.value_only_geometry_grad = true;
    cfg.use_mask = true;

    GeometryLossInput in{};
    in.width = W; in.height = H; in.sup_width = sup_W; in.sup_height = sup_H;
    in.depth_min_m = d_min; in.depth_max_m = d_max;
    in.alpha = da.data(); in.expected_depth = ded.data();
    in.depth_u16 = ddu.data(); in.mask_band = dmask.data();

    GeometryLossOutput out{};
    out.v_alpha = dva.data();
    out.v_expected_depth_coupled = dvdc.data();
    out.v_expected_depth_value_only = dvdvo.data();

    GeometryLossRunner runner;
    runner.compute(cfg, in, out);

    std::vector<float> h_dvo;
    dvdvo.download(h_dvo);
    // Interior pixels mapping to sx=8 (x=16, 17) get non-zero depth grad; outside hole pixels (x=13, 20) get exact 0!
    EXPECT_LT(h_dvo[8 * W + 16], -5e-7f);
    EXPECT_LT(h_dvo[8 * W + 17], -5e-7f);
    EXPECT_FLOAT_EQ(h_dvo[8 * W + 13], 0.0f);
    EXPECT_FLOAT_EQ(h_dvo[8 * W + 20], 0.0f);
  }

  // 2. E-3: Dead slots (free_mask=1) are excluded from MrnfController d10 capsules.
  {
    std::vector<float> pts;
    std::vector<uint8_t> free_mask;

    // Group A (active point far from camera (10, 0, 0))
    pts.insert(pts.end(), {5.05f, 0.05f, 0.0f});
    free_mask.push_back(0u);

    // Group C (dead pruned near-camera planar patch right at camera origin (10, 0, 0) with free_mask=1)
    for (int ix = 0; ix < 5; ++ix) {
      for (int iy = 0; iy < 4; ++iy) {
        pts.insert(pts.end(), {10.02f + 0.04f * float(ix), 0.02f + 0.04f * float(iy), 0.0f});
        free_mask.push_back(1u);
      }
    }

    const int N = int(free_mask.size());
    GpuBuffer<float> d_pts;
    GpuBuffer<uint8_t> d_free;
    d_pts.upload(pts);
    d_free.upload(free_mask);

    // MrnfController d10 capsule centered at (10, 0, 0) must ignore the 20 dead floaters (r_k stays 0.15m, NOT 0!)
    MrnfController mrnf;
    mrnf.init(N, N, 10, {10.0f, 0.0f, 0.0f, 10.5f, 0.0f, 0.0f}, d_pts.data(), 0.15f, nullptr, d_free.data());
    std::vector<float> m2 = {10.02f, 0.0f, 0.0f};
    std::vector<float> q2 = {1.0f, 0.0f, 0.0f, 0.0f};
    std::vector<float> s2 = {std::log(0.05f), std::log(0.05f), std::log(0.05f)};
    std::vector<float> op2 = {1.0f};
    std::vector<float> sh2 = {0.2f, 0.2f, 0.2f};
    std::vector<uint8_t> f2 = {0u};
    GpuBuffer<float> gm, gq, gs, gop, gsh;
    GpuBuffer<uint8_t> gf;
    gm.upload(m2); gq.upload(q2); gs.upload(s2); gop.upload(op2); gsh.upload(sh2); gf.upload(f2);
    MrnfModelBuffers mb{};
    mb.count = 1; mb.scene_scale = 5.0f;
    mb.means = gm.data(); mb.quats = gq.data(); mb.log_scales = gs.data();
    mb.logit_opacities = gop.data(); mb.sh0 = gsh.data(); mb.free_mask = gf.data();
    MrnfConfig mcfg{};
    mcfg.max_cap = N; mcfg.max_grow_per_step = 0;
    GpuBuffer<int> rslots;
    MrnfRefineStats rstats = mrnf.refine(200, mcfg, OrientedCropBox{}, mb, rslots);
    EXPECT_EQ(rstats.pruned_capsule, 1);
  }

  // 3. A-1 + A-2 + N-5: Dynamic hard gauge slices follow z_ref_coord, bilat_auto_depth ignores
  //    Sky/Ignore + rendered-depth noise, and SB color decay respects the 0.25 beta-exemption floor.
  {
    AppearanceConfig cfg{};
    cfg.enabled = true;
    cfg.grid_start_iter = 0;
    cfg.glare_start_iter = 0;
    // Choose [0.25, 10.0] with d_ref=2.0 -> z_ref_coord = ln(8)/ln(40) * 7 = 3.94 -> slices [3, 4] (NOT [2, 3]!)
    cfg.d_min_light = 0.25f;
    cfg.d_max_light = 10.0f;
    cfg.d_ref_light = 2.0f;

    PhysicalAppearanceChain chain;
    chain.init(1, 1, cfg);
    std::vector<float> h_v_light(AppearanceConfig::kLightGridSize, -0.05f);
    for (int step = 0; step < 20; ++step) {
      chain.zero_grads();
      GSPLAT_CUDA_CHECK(cudaMemcpy(chain.v_light_grids_data(), h_v_light.data(),
                                   h_v_light.size() * sizeof(float), cudaMemcpyHostToDevice));
      chain.step(step, 0.05f, nullptr, -1, 0);
    }
    std::vector<float> h_light;
    chain.download_light_grids(h_light);
    constexpr int kPlane = AppearanceConfig::kLightGridX * AppearanceConfig::kLightGridY;
    double sum34 = 0.0;
    for (int z = 3; z < 5; ++z) {
      for (int p = 0; p < kPlane; ++p) sum34 += h_light[z * kPlane + p];
    }
    EXPECT_NEAR(float(sum34 / double(2 * kPlane)), 0.0f, 1e-5f);

    // N-5: SB color decay at sharp beta=6.0 must still decay meaningfully (floor 0.25 * color_decay)
    std::vector<float> h_sb = {0.5f, 0.5f, 0.5f, 0.0f, 0.0f, 6.0f};
    GpuBuffer<float> d_sb;
    d_sb.upload(h_sb);
    launch_sb_post_step_decay(1, 1, 500, 0, 0.10f, 0.0f, nullptr, 0, nullptr, nullptr, d_sb.data());
    std::vector<float> h_sb_after;
    d_sb.download(h_sb_after);
    // At rgb=0.5, sb_softplus'(0.5) ≈ 0.97; with 0.25 floor, decay >= 0.024 (old exp(-6) gave 0.00024!)
    EXPECT_LT(h_sb_after[0], 0.5f - 0.02f);
  }
}

TEST(RegressionTest, Wave2FusedSbDecayWeightFoldSkyboxWarpSkipAndArenaScratch) {
  // 1. Fused SB decay inside JointAdamOptimizer::step matches standalone launch_sb_post_step_decay bit-for-bit.
  {
    constexpr int N = 3;
    constexpr int kLobes = 2;
    constexpr int kSbDim = kLobes * 6;
    std::vector<float> h_means = {0.0f, 0.0f, 1.0f, 1.0f, 0.0f, 1.0f, 2.0f, 0.0f, 1.0f};
    std::vector<float> h_quats = {1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0};
    std::vector<float> h_scales(N * 3, -2.0f);
    std::vector<float> h_opac(N, 1.0f);
    std::vector<float> h_sh0(N * 3, 0.2f);
    // Splat 0: broad beta=0.0 + chromatic RGB, active weight>0
    // Splat 1: sharp beta=4.0 + chromatic RGB, active weight>0 (tests 0.25 exemption floor)
    // Splat 2: weight==0 -> decay skipped even though splat_touched==1
    std::vector<float> h_sb_init = {
        0.6f, 0.2f, 0.1f, 0.4f, 0.2f, 0.0f,  0.4f, 0.5f, 0.3f, 0.8f, 1.0f, 1.5f,
        0.5f, 0.1f, 0.2f, 0.3f, 0.5f, 4.0f,  0.3f, 0.3f, 0.3f, 0.6f, 0.7f, 3.0f,
        0.5f, 0.2f, 0.1f, 0.1f, 0.2f, 0.5f,  0.4f, 0.4f, 0.4f, 0.2f, 0.3f, 0.5f,
    };
    std::vector<float> h_vsb(N * kSbDim, 0.02f);
    std::vector<float> h_zero3(N * 3, 0.0f), h_zero4(N * 4, 0.0f), h_zero1(N, 0.0f);
    std::vector<uint8_t> h_free(N, 0u);
    std::vector<uint8_t> h_touched = {1u, 1u, 1u};
    std::vector<float> h_fbw = {0.75f, 0.40f, 0.0f};
    std::vector<int32_t> h_vis = {0, 1, 2};

    auto run_pair = [&](bool fused) {
      GpuBuffer<float> dm, dq, ds, dop, dsh, dsb, dvm, dvq, dvs, dvop, dvsh, dvsb, dfbw;
      GpuBuffer<uint8_t> dfree, dtouch;
      GpuBuffer<int32_t> dvis;
      dm.upload(h_means); dq.upload(h_quats); ds.upload(h_scales); dop.upload(h_opac);
      dsh.upload(h_sh0); dsb.upload(h_sb_init);
      dvm.upload(h_zero3); dvq.upload(h_zero4); dvs.upload(h_zero3);
      dvop.upload(h_zero1); dvsh.upload(h_zero3); dvsb.upload(h_vsb);
      dfbw.upload(h_fbw); dfree.upload(h_free); dtouch.upload(h_touched); dvis.upload(h_vis);

      JointAdamOptimizer opt;
      opt.init(N, kLobes);
      OptimizerConfig ocfg{};
      ocfg.sb_lr = 0.01f;
      ocfg.sb_start_iter = 0;
      ocfg.sb_min_beta = -2.0f;
      ocfg.sb_color_decay = fused ? (0.01f * 0.15f) : 0.0f;
      ocfg.sb_chroma_decay = fused ? (0.01f * 0.60f) : 0.0f;

      OptimizerStepInput oin{};
      oin.iter = 500; oin.max_iters = 10000; oin.count = N; oin.num_sb_lobes = kLobes;
      oin.means = dm.data(); oin.quats = dq.data(); oin.log_scales = ds.data();
      oin.logit_opacities = dop.data(); oin.sh0 = dsh.data(); oin.sb_lobes = dsb.data();
      oin.v_means = dvm.data(); oin.v_quats = dvq.data(); oin.v_log_scales = dvs.data();
      oin.v_logit_opacities = dvop.data(); oin.v_sh0 = dvsh.data(); oin.v_sb_lobes = dvsb.data();
      oin.free_mask = dfree.data(); oin.splat_touched = dtouch.data();
      oin.frame_blend_weight = dfbw.data();
      oin.vis_gids = dvis.data(); oin.vis_count = N;
      opt.step(ocfg, oin);
      if (!fused) {
        launch_sb_post_step_decay(
            N, kLobes, 500, 0, 0.01f * 0.15f, 0.01f * 0.60f,
            dvis.data(), N, dfree.data(), dfbw.data(), dsb.data());
      }
      std::vector<float> out;
      dsb.download(out);
      return out;
    };

    const auto sb_ref = run_pair(false);
    const auto sb_fused = run_pair(true);
    ASSERT_EQ(sb_ref.size(), sb_fused.size());
    for (size_t i = 0; i < sb_ref.size(); ++i) {
      EXPECT_NEAR(sb_fused[i], sb_ref[i], 1e-6f) << "idx=" << i;
    }
  }

  // 2. Folded splat_weight_accum in launch_post_step_density_update + zeroing frame_blend_weight
  {
    constexpr int N = 4;
    std::vector<uint8_t> h_free = {0u, 0u, 1u, 0u};
    std::vector<uint8_t> h_touched = {1u, 0u, 1u, 1u};
    std::vector<float> h_fbw = {1.25f, 2.50f, 3.00f, 0.50f};
    std::vector<float> h_wacc = {10.0f, 20.0f, 30.0f, 40.0f};
    std::vector<int32_t> h_vis = {0, 1, 2, 3};

    GpuBuffer<uint8_t> dfree, dtouch;
    GpuBuffer<float> dfbw, dwacc;
    GpuBuffer<int32_t> dvis;
    dfree.upload(h_free); dtouch.upload(h_touched); dfbw.upload(h_fbw); dwacc.upload(h_wacc); dvis.upload(h_vis);

    PostStepDensityConfig pcfg{};
    pcfg.iter = 10; pcfg.stop_refine = 100; pcfg.noise_gain = 0.0f;
    PostStepDensityBuffers pbuf{};
    pbuf.count = N; pbuf.vis_count = N; pbuf.vis_gids = dvis.data();
    pbuf.free_mask = dfree.data(); pbuf.splat_touched = dtouch.data();
    pbuf.frame_blend_weight = dfbw.data(); pbuf.splat_weight_accum = dwacc.data();
    launch_post_step_density_update(pcfg, pbuf);

    std::vector<float> out_acc, out_fbw;
    dwacc.download(out_acc);
    dfbw.download(out_fbw);
    EXPECT_NEAR(out_acc[0], 11.25f, 1e-5f);  // active & touched -> folded
    EXPECT_NEAR(out_acc[1], 20.00f, 1e-5f);  // untouched -> NOT folded
    EXPECT_NEAR(out_acc[2], 30.00f, 1e-5f);  // free -> NOT folded
    EXPECT_NEAR(out_acc[3], 40.50f, 1e-5f);  // active & touched -> folded
    for (int i = 0; i < N; ++i) {
      EXPECT_FLOAT_EQ(out_fbw[i], 0.0f);     // always cleared sparsely
    }
  }

  // 3. SkyboxSH::accumulate_grad sparse-warp early-exit: zero v_bg -> exact 0; sparse sky patch -> matches dense
  {
    constexpr int W = 32, H = 32;
    CameraFrameMeta cam{};
    cam.width = W; cam.height = H;
    cam.fx = 24.0f; cam.fy = 24.0f; cam.cx = 16.0f; cam.cy = 16.0f;
    cam.model_id = 1;

    SkyboxSH sky;
    sky.init(false);

    // 3a. All-zero v_bg_rgb must take warp early-exit and leave grad strictly zero
    std::vector<float> h_zero_bg(3 * W * H, 0.0f);
    GpuBuffer<float> d_vbg;
    d_vbg.upload(h_zero_bg);
    sky.zero_grad();
    sky.accumulate_grad(cam, W, H, d_vbg.data());
    std::vector<float> h_gzero;
    sky.grads.download(h_gzero);
    for (float v : h_gzero) {
      EXPECT_FLOAT_EQ(v, 0.0f);
    }

    // 3b. Single non-zero pixel (x=3, y=2) vs CPU analytic SH grad (deg3, c0 = 0.28209479f)
    std::vector<float> h_sparse_bg(3 * W * H, 0.0f);
    const int px = 3, py = 2, pidx = py * W + px;
    h_sparse_bg[0 * W * H + pidx] = 1.5f;
    h_sparse_bg[1 * W * H + pidx] = -0.5f;
    h_sparse_bg[2 * W * H + pidx] = 0.25f;
    d_vbg.upload(h_sparse_bg);
    sky.zero_grad();
    sky.accumulate_grad(cam, W, H, d_vbg.data());
    std::vector<float> h_gsparse;
    sky.grads.download(h_gsparse);
    // Layout is [3 * 16] (channel-major); coeff 0 has Y_00 = 0.28209479f and val > 0 -> active!
    constexpr float kY00 = 0.28209479177387814f;
    EXPECT_NEAR(h_gsparse[0 * 16 + 0], 1.5f * kY00, 1e-4f);
    EXPECT_NEAR(h_gsparse[1 * 16 + 0], -0.5f * kY00, 1e-4f);
    EXPECT_NEAR(h_gsparse[2 * 16 + 0], 0.25f * kY00, 1e-4f);
  }

  // 4. PhaseArena scratch reuse in JointAdamOptimizer::permute_state
  {
    constexpr int N = 16;
    PhaseArena arena(size_t(16) * 1024 * 1024);
    JointAdamOptimizer opt;
    opt.init(N, 1);

    // Reverse permutation [N-1, N-2, ..., 0]
    std::vector<int> h_perm(N);
    for (int i = 0; i < N; ++i) h_perm[i] = N - 1 - i;
    GpuBuffer<int> d_perm;
    d_perm.upload(h_perm);

    arena.reset();
    opt.permute_state(d_perm.data(), N, nullptr, arena.as_scratch_allocator());
    EXPECT_GT(arena.used_bytes(), 0u);
    GSPLAT_CUDA_CHECK(cudaDeviceSynchronize());
  }
}

TEST(GeomAlphaMetricsTest, AnalyticalHolesDepthAndFloaterGap) {
  constexpr int W = 16, H = 16;
  constexpr int hw = W * H;
  constexpr float d_min = 0.5f, d_max = 20.5f;

  std::vector<uint8_t> h_mask(hw, static_cast<uint8_t>(MaskBand::Solid));
  std::vector<uint16_t> h_du16(hw, 0u);
  std::vector<float> h_alpha(hw, 0.98f);
  std::vector<float> h_med(hw, 10.0f);
  std::vector<float> h_exp(hw, 0.98f * 10.0f);

  for (int y = 0; y < H; ++y) {
    const float d_gt = (y <= 10) ? 10.0f : 15.0f;
    const uint16_t q = encode_depth_u16(d_gt, d_min, d_max);
    for (int x = 0; x < W; ++x) {
      const int idx = y * W + x;
      h_du16[idx] = q;
      h_med[idx] = d_gt;
      h_exp[idx] = 0.98f * d_gt;

      if (y == 0) {
        h_mask[idx] = static_cast<uint8_t>(MaskBand::Ignore);
        h_alpha[idx] = 0.0f;
        h_med[idx] = 99.0f;
      } else if (y == 1) {
        h_mask[idx] = static_cast<uint8_t>(MaskBand::Sky);
        h_alpha[idx] = 0.0f;
        h_med[idx] = 99.0f;
      } else if (y == 2) {
        h_mask[idx] = static_cast<uint8_t>(MaskBand::Transition);
        h_alpha[idx] = 0.1f;
        h_med[idx] = 99.0f;
      } else if (y == 3 && x >= 1 && x <= 14) {
        // Hard holes: counted in hole_50 & hole_95, excluded from depth stats
        h_alpha[idx] = 0.25f;
        h_med[idx] = 0.0f;
        h_exp[idx] = 0.0f;
      } else if (y == 4 && x >= 1 && x <= 14) {
        // Clean semi-transparent surface: expected_depth = alpha * 10 -> floater gap MUST be 0
        h_alpha[idx] = 0.60f;
        h_med[idx] = 10.0f;
        h_exp[idx] = 0.60f * 10.0f;
      } else if (y == 5 && x >= 1 && x <= 14) {
        // Near floater + 0.5m depth error
        h_alpha[idx] = 0.90f;
        h_med[idx] = 10.5f;
        h_exp[idx] = 0.90f * 7.5f;
      } else if (y == 10 || y == 11) {
        // Depth-jump deadzone rows: corrupt depth must be excluded
        h_med[idx] = 99.0f;
        h_exp[idx] = 0.98f * 99.0f;
      }
    }
  }

  GpuBuffer<float> d_a, d_exp, d_med;
  GpuBuffer<uint8_t> d_mask;
  GpuBuffer<uint16_t> d_u16;
  GpuBuffer<double> d_accum;
  d_a.upload(h_alpha);
  d_exp.upload(h_exp);
  d_med.upload(h_med);
  d_mask.upload(h_mask);
  d_u16.upload(h_du16);

  const GeomAlphaMetrics gm = compute_geom_alpha_metrics(
      W, H, d_a.data(), d_exp.data(), d_med.data(), d_mask.data(), true,
      W, H, d_u16.data(), d_min, d_max, d_accum, nullptr);

  // Solid pixels: rows 3..15 -> 13 * 16 = 208
  // Hole<0.50: 14 pixels (row 3, cols 1..14)
  // Hole<0.95: 42 pixels (rows 3,4,5, cols 1..14)
  // Valid sparse depth pixels (borders no longer excluded, only depth-jump rows 10..11 and low-alpha row 3 cols 1..14):
  //   row 3 cols 0,15 (2) + rows 4..9 all 16 cols (96) + rows 12..15 all 16 cols (64) = 162
  const double expected_alpha_mean =
      (14.0 * 0.25 + 14.0 * 0.60 + 14.0 * 0.90 + (208.0 - 42.0) * 0.98) / 208.0;
  EXPECT_TRUE(gm.has_alpha);
  EXPECT_NEAR(gm.alpha_mean, static_cast<float>(expected_alpha_mean), 1e-4f);
  EXPECT_NEAR(gm.hole_ratio_50, 14.0f / 208.0f, 1e-5f);
  EXPECT_NEAR(gm.hole_ratio_95, 42.0f / 208.0f, 1e-5f);

  EXPECT_TRUE(gm.has_depth);
  EXPECT_EQ(gm.depth_valid_pixels, 162u);
  // Only row 5 (14 pixels) has depth error 0.5m (absrel 0.05) and floater gap 3.0m
  EXPECT_NEAR(gm.depth_mae_m, (14.0f * 0.5f) / 162.0f, 2e-3f);
  EXPECT_NEAR(gm.depth_absrel, (14.0f * 0.05f) / 162.0f, 2e-4f);
  EXPECT_NEAR(gm.depth_rmse_m, std::sqrt((14.0f * 0.25f) / 162.0f), 2e-3f);
  EXPECT_NEAR(gm.depth_floater_gap_m, (14.0f * 3.0f) / 162.0f, 1e-4f);

  // Sparse v4 contract: an isolated observed anchor surrounded by 0 holes MUST be scored,
  // while a pixel next to a non-zero depth jump MUST still be excluded.
  std::vector<uint16_t> h_sparse(hw, 0u);
  h_sparse[6 * W + 6] = encode_depth_u16(10.0f, d_min, d_max);   // Isolated anchor (med=10.0 -> err=0)
  h_sparse[6 * W + 10] = encode_depth_u16(10.0f, d_min, d_max);  // Jump pair left (med=10.0)
  h_sparse[6 * W + 11] = encode_depth_u16(15.0f, d_min, d_max);  // Jump pair right (10m <-> 15m -> both skipped!)
  d_u16.upload(h_sparse);
  std::vector<float> h_med_sp(hw, 10.0f);
  h_med_sp[6 * W + 6] = 10.4f;   // 0.4m error on isolated anchor
  h_med_sp[6 * W + 10] = 99.0f;  // Must be excluded by jump filter!
  h_med_sp[6 * W + 11] = 99.0f;  // Must be excluded by jump filter!
  d_med.upload(h_med_sp);
  const GeomAlphaMetrics gm_sp = compute_geom_alpha_metrics(
      W, H, d_a.data(), d_exp.data(), d_med.data(), d_mask.data(), true,
      W, H, d_u16.data(), d_min, d_max, d_accum, nullptr);
  EXPECT_TRUE(gm_sp.has_depth);
  EXPECT_EQ(gm_sp.depth_valid_pixels, 1u);
  EXPECT_NEAR(gm_sp.depth_mae_m, 0.4f, 2e-3f);
}

TEST(GeomAlphaMetricsTest, NonMatchingSupervisionResolutionAndAllMasked) {
  constexpr int W = 32, H = 16;
  constexpr int sup_W = 16, sup_H = 16;
  constexpr int hw = W * H;
  constexpr float d_min = 0.5f, d_max = 10.0f;

  auto ramp_depth = [](float x_center) { return 2.5f + 0.04f * x_center; };
  std::vector<uint16_t> h_du16(sup_W * sup_H);
  for (int sy = 0; sy < sup_H; ++sy) {
    for (int sx = 0; sx < sup_W; ++sx) {
      const float xc = (float(sx) + 0.5f) * (float(W) / float(sup_W));
      h_du16[sy * sup_W + sx] = encode_depth_u16(ramp_depth(xc), d_min, d_max);
    }
  }
  std::vector<float> h_alpha(hw, 0.80f), h_med(hw), h_exp(hw);
  for (int y = 0; y < H; ++y) {
    for (int x = 0; x < W; ++x) {
      const float d = ramp_depth(float(x) + 0.5f);
      h_med[y * W + x] = d;
      h_exp[y * W + x] = 0.80f * d;
    }
  }
  std::vector<uint8_t> h_solid(hw, static_cast<uint8_t>(MaskBand::Solid));
  std::vector<uint8_t> h_sky(hw, static_cast<uint8_t>(MaskBand::Sky));

  GpuBuffer<float> d_a, d_med, d_exp;
  GpuBuffer<uint16_t> d_u16;
  GpuBuffer<uint8_t> d_solid, d_sky;
  GpuBuffer<double> d_accum;
  d_a.upload(h_alpha);
  d_med.upload(h_med);
  d_exp.upload(h_exp);
  d_u16.upload(h_du16);
  d_solid.upload(h_solid);
  d_sky.upload(h_sky);

  // 1. Slanted plane at W != sup_W with sparse nearest-neighbor lookup: MAE == half-texel slope (0.02m)
  const GeomAlphaMetrics gm_ramp = compute_geom_alpha_metrics(
      W, H, d_a.data(), d_exp.data(), d_med.data(), d_solid.data(), true,
      sup_W, sup_H, d_u16.data(), d_min, d_max, d_accum, nullptr);
  EXPECT_TRUE(gm_ramp.has_alpha);
  EXPECT_TRUE(gm_ramp.has_depth);
  EXPECT_EQ(gm_ramp.depth_valid_pixels, uint64_t(hw));
  EXPECT_NEAR(gm_ramp.depth_mae_m, 0.02f, 2e-3f);
  EXPECT_LT(gm_ramp.depth_floater_gap_m, 1e-4f);

  // 2. All-Sky masked frame: no NaN/Inf, has_alpha = false, has_depth = false
  const GeomAlphaMetrics gm_sky = compute_geom_alpha_metrics(
      W, H, d_a.data(), d_exp.data(), d_med.data(), d_sky.data(), true,
      sup_W, sup_H, d_u16.data(), d_min, d_max, d_accum, nullptr);
  EXPECT_FALSE(gm_sky.has_alpha);
  EXPECT_FALSE(gm_sky.has_depth);
  EXPECT_EQ(gm_sky.depth_valid_pixels, 0u);
  EXPECT_FLOAT_EQ(gm_sky.alpha_mean, 0.0f);
  EXPECT_FLOAT_EQ(gm_sky.depth_mae_m, 0.0f);

  // 3. Missing depth_u16: alpha valid, depth unavailable
  const GeomAlphaMetrics gm_nodepth = compute_geom_alpha_metrics(
      W, H, d_a.data(), d_exp.data(), d_med.data(), d_solid.data(), true,
      0, 0, nullptr, 0.0f, 0.0f, d_accum, nullptr);
  EXPECT_TRUE(gm_nodepth.has_alpha);
  EXPECT_FALSE(gm_nodepth.has_depth);
  EXPECT_NEAR(gm_nodepth.alpha_mean, 0.80f, 1e-5f);
  EXPECT_NEAR(gm_nodepth.hole_ratio_95, 1.0f, 1e-5f);
  EXPECT_NEAR(gm_nodepth.hole_ratio_50, 0.0f, 1e-5f);
}

namespace {
void make_synthetic_pair_cpp(int width, int height, int variant,
                             std::vector<float>& ref, std::vector<float>& deg) {
  const size_t hw = static_cast<size_t>(width) * static_cast<size_t>(height);
  ref.assign(3 * hw, 0.0f);
  deg.assign(3 * hw, 0.0f);
  const float inv_w = 1.0f / std::max(float(width - 1), 1.0f);
  const float inv_h = 1.0f / std::max(float(height - 1), 1.0f);
  auto clamp01 = [](float v) { return std::min(std::max(v, 0.0f), 1.0f); };

  if (variant == 0) {
    for (int y = 0; y < height; ++y) {
      const float v = float(y) * inv_h;
      for (int x = 0; x < width; ++x) {
        const float u = float(x) * inv_w;
        float r = 0.5f + 0.35f * std::sin(6.2831853f * (1.5f * u + 0.5f * v)) + 0.15f * u;
        float g = 0.5f + 0.35f * std::cos(6.2831853f * (0.75f * u - 1.25f * v));
        float b = 0.2f + 0.6f * v + 0.15f * std::sin(12.5663706f * u * v);
        if (x >= width / 4 && x < width / 2 && y >= height / 4 && y < height / 2) {
          r = 0.85f; g = 0.25f; b = 0.15f;
        }
        const size_t idx = static_cast<size_t>(y) * width + x;
        ref[0 * hw + idx] = clamp01(r);
        ref[1 * hw + idx] = clamp01(g);
        ref[2 * hw + idx] = clamp01(b);
      }
    }
    for (int y = 0; y < height; ++y) {
      for (int x = 0; x < width; ++x) {
        const int sx = (x == 0) ? 0 : (x - 1);
        const size_t idx = static_cast<size_t>(y) * width + x;
        const size_t sidx = static_cast<size_t>(y) * width + sx;
        const float noise = 0.06f * std::sin(0.9f * float(x) + 1.3f * float(y)) *
                            std::cos(0.7f * float(x) - 1.1f * float(y));
        deg[0 * hw + idx] = clamp01(ref[0 * hw + sidx] * 0.95f + 0.03f + noise);
        deg[1 * hw + idx] = clamp01(ref[1 * hw + sidx] * 1.02f - 0.01f - 0.5f * noise);
        deg[2 * hw + idx] = clamp01(ref[2 * hw + sidx] + 0.02f + 0.8f * noise);
      }
    }
    return;
  }

  if (variant == 1) {
    for (int y = 0; y < height; ++y) {
      const float v = float(y) * inv_h;
      for (int x = 0; x < width; ++x) {
        const float u = float(x) * inv_w;
        const float chk = float(((x / 8) + (y / 8)) & 1);
        const float stripe = 0.5f + 0.5f * std::sin(0.35f * (float(x) + 2.0f * float(y)));
        const size_t idx = static_cast<size_t>(y) * width + x;
        ref[0 * hw + idx] = clamp01(0.15f + 0.70f * chk);
        ref[1 * hw + idx] = clamp01(0.20f + 0.60f * stripe);
        ref[2 * hw + idx] = clamp01(0.10f + 0.80f * (0.5f * u + 0.5f * (1.0f - v)));
      }
    }
    for (int c = 0; c < 3; ++c) {
      for (int y = 0; y < height; ++y) {
        for (int x = 0; x < width; ++x) {
          float acc = 0.0f;
          for (int dy = -1; dy <= 1; ++dy) {
            const int ny = std::clamp(y + dy, 0, height - 1);
            for (int dx = -1; dx <= 1; ++dx) {
              const int nx = std::clamp(x + dx, 0, width - 1);
              acc += ref[static_cast<size_t>(c) * hw + static_cast<size_t>(ny) * width + nx];
            }
          }
          const float b = acc / 9.0f;
          deg[static_cast<size_t>(c) * hw + static_cast<size_t>(y) * width + x] =
              clamp01(0.5f + 0.90f * (b - 0.5f));
        }
      }
    }
    return;
  }

  // variant == 2
  for (int y = 0; y < height; ++y) {
    const float v = float(y) * inv_h;
    const float cy = v - 0.5f;
    for (int x = 0; x < width; ++x) {
      const float u = float(x) * inv_w;
      const float cx = u - 0.5f;
      const float rad = std::sqrt(cx * cx + cy * cy);
      const float rings = 0.5f + 0.5f * std::cos(25.1327412f * rad);
      const size_t idx = static_cast<size_t>(y) * width + x;
      ref[0 * hw + idx] = clamp01(0.25f + 0.65f * rings * (1.0f - 0.4f * u));
      ref[1 * hw + idx] = clamp01(0.15f + 0.70f * (0.5f + 0.5f * std::sin(18.8495559f * u)) * (0.4f + 0.6f * v));
      ref[2 * hw + idx] = clamp01(0.80f - 0.60f * rad);
    }
  }
  for (int c = 0; c < 3; ++c) {
    for (int y = 0; y < height; ++y) {
      for (int x = 0; x < width; ++x) {
        float acc = 0.0f;
        for (int dy = -1; dy <= 1; ++dy) {
          const int ny = std::clamp(y + dy, 0, height - 1);
          for (int dx = -1; dx <= 1; ++dx) {
            const int nx = std::clamp(x + dx, 0, width - 1);
            acc += ref[static_cast<size_t>(c) * hw + static_cast<size_t>(ny) * width + nx];
          }
        }
        const float blur = acc / 9.0f;
        const float pert = 0.05f * std::sin(0.5f * float(x) * 1.1f + 0.8f * float(y));
        const size_t idx = static_cast<size_t>(c) * hw + static_cast<size_t>(y) * width + x;
        deg[idx] = clamp01(0.65f * blur + 0.35f * ref[idx] + pert);
      }
    }
  }
}
}  // namespace

TEST(FlipMetricsTest, ZeroOnIdenticalAndMonotonicUnderDegradation) {
  constexpr int W = 64, H = 64;
  std::vector<float> h_ref, h_deg1;
  make_synthetic_pair_cpp(W, H, 0, h_ref, h_deg1);
  std::vector<float> h_deg2(h_ref.size());
  for (size_t i = 0; i < h_ref.size(); ++i) {
    h_deg2[i] = std::clamp(h_ref[i] + 2.5f * (h_deg1[i] - h_ref[i]), 0.0f, 1.0f);
  }

  GpuBuffer<float> d_ref, d_deg1, d_deg2;
  d_ref.upload(h_ref);
  d_deg1.upload(h_deg1);
  d_deg2.upload(h_deg2);

  PhaseArena arena(size_t{64} << 20);
  const FlipMetrics m0 = compute_ldr_flip(W, H, d_ref.data(), d_ref.data(), nullptr, false, kDefaultFlipPpd, arena);
  EXPECT_TRUE(m0.has_flip);
  EXPECT_EQ(m0.valid_pixels, uint64_t(W * H));
  EXPECT_NEAR(m0.flip_mean, 0.0f, 1e-6f);
  EXPECT_NEAR(m0.flip_p95, 0.0f, 1e-3f);

  const FlipMetrics m1 = compute_ldr_flip(W, H, d_deg1.data(), d_ref.data(), nullptr, false, kDefaultFlipPpd, arena);
  const FlipMetrics m2 = compute_ldr_flip(W, H, d_deg2.data(), d_ref.data(), nullptr, false, kDefaultFlipPpd, arena);
  EXPECT_TRUE(m1.has_flip);
  EXPECT_TRUE(m2.has_flip);
  EXPECT_GT(m1.flip_mean, 0.01f);
  EXPECT_GT(m2.flip_mean, m1.flip_mean);
  EXPECT_GT(m2.flip_p95, m1.flip_p95);
}

TEST(FlipMetricsTest, MaskIsolationAllMaskedAndMagmaOutput) {
  constexpr int W = 64, H = 64;
  constexpr int hw = W * H;
  std::vector<float> h_ref, h_deg, h_deg_corrupt;
  make_synthetic_pair_cpp(W, H, 0, h_ref, h_deg);
  h_deg_corrupt = h_deg;

  std::vector<uint8_t> h_mask(hw, static_cast<uint8_t>(MaskBand::Solid));
  std::vector<uint8_t> h_all_ignore(hw, static_cast<uint8_t>(MaskBand::Ignore));
  for (int y = 0; y < 16; ++y) {
    for (int x = 0; x < W; ++x) {
      const int idx = y * W + x;
      h_mask[idx] = (y < 8) ? static_cast<uint8_t>(MaskBand::Ignore)
                            : static_cast<uint8_t>(MaskBand::Sky);
      h_deg_corrupt[0 * hw + idx] = 1.0f;
      h_deg_corrupt[1 * hw + idx] = 0.0f;
      h_deg_corrupt[2 * hw + idx] = 1.0f;
    }
  }

  GpuBuffer<float> d_ref, d_deg, d_deg_c;
  GpuBuffer<uint8_t> d_mask, d_all_ign;
  GpuBuffer<uchar4> d_magma;
  d_ref.upload(h_ref);
  d_deg.upload(h_deg);
  d_deg_c.upload(h_deg_corrupt);
  d_mask.upload(h_mask);
  d_all_ign.upload(h_all_ignore);
  d_magma.resize(hw);

  PhaseArena arena(size_t{64} << 20);
  const FlipMetrics m_clean = compute_ldr_flip(W, H, d_deg.data(), d_ref.data(), d_mask.data(), true, kDefaultFlipPpd, arena);
  const FlipMetrics m_corrupt = compute_ldr_flip(W, H, d_deg_c.data(), d_ref.data(), d_mask.data(), true, kDefaultFlipPpd, arena, nullptr, d_magma.data(), 2);
  EXPECT_TRUE(m_clean.has_flip);
  EXPECT_EQ(m_clean.valid_pixels, uint64_t(48 * 64));
  EXPECT_NEAR(m_corrupt.flip_mean, m_clean.flip_mean, 1e-6f);
  EXPECT_NEAR(m_corrupt.flip_p95, m_clean.flip_p95, 1e-6f);

  std::vector<uchar4> h_magma;
  d_magma.download(h_magma);
  // Excluded region with mask_show_mode=2 (Hide excluded) -> neutral dark background, alpha=255
  EXPECT_EQ(h_magma[0].w, 255u);
  EXPECT_EQ(h_magma[0].x, h_magma[0].y);
  // Valid region -> opaque Magma color
  EXPECT_EQ(h_magma[32 * W + 32].w, 255u);

  const FlipMetrics m_empty = compute_ldr_flip(W, H, d_deg.data(), d_ref.data(), d_all_ign.data(), true, kDefaultFlipPpd, arena);
  EXPECT_FALSE(m_empty.has_flip);
  EXPECT_EQ(m_empty.valid_pixels, 0u);
  EXPECT_FLOAT_EQ(m_empty.flip_mean, 0.0f);
  EXPECT_FLOAT_EQ(m_empty.flip_p95, 0.0f);
}

TEST(FlipMetricsTest, OfficialNvidiaFlipReferenceParity) {
  struct GoldenCase {
    const char* name;
    int w;
    int h;
    int variant;
    float ref_mean;
    float ref_p95;
  };
  const GoldenCase cases[] = {
      {"Pair0_128x128", 128, 128, 0, 0.138205f, 0.194661f},
      {"Pair1_192x128", 192, 128, 1, 0.304224f, 0.377984f},
      {"Pair2_131x97", 131, 97, 2, 0.119998f, 0.175999f},
  };
  PhaseArena arena(size_t{64} << 20);
  for (const auto& tc : cases) {
    std::vector<float> h_ref, h_deg;
    make_synthetic_pair_cpp(tc.w, tc.h, tc.variant, h_ref, h_deg);
    GpuBuffer<float> d_ref, d_deg;
    d_ref.upload(h_ref);
    d_deg.upload(h_deg);
    const FlipMetrics m = compute_ldr_flip(
        tc.w, tc.h, d_deg.data(), d_ref.data(), nullptr, false, kDefaultFlipPpd, arena);
    EXPECT_TRUE(m.has_flip) << tc.name;
    EXPECT_NEAR(m.flip_mean, tc.ref_mean, 1e-3f) << tc.name;
    EXPECT_NEAR(m.flip_p95, tc.ref_p95, 3e-3f) << tc.name;
  }
}

TEST(VggPerceptualTest, PreflightRejectsCorruptAndMissingFiles) {
  const auto dir = std::filesystem::temp_directory_path() / "geosun_test_vgg_preflight";
  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
  std::filesystem::create_directories(dir, ec);

  VggPerceptualEvaluator eval;
  // 1. Missing explicit override
  const auto missing_path = dir / "does_not_exist.bin";
  const PerceptualWeightResolution res_missing = resolve_perceptual_weights_path(missing_path);
  EXPECT_TRUE(res_missing.explicit_source);
  EXPECT_FALSE(res_missing.found);
  EXPECT_FALSE(eval.preflight(missing_path).has_value());

  // 2. Bad magic header
  {
    const auto bad_magic = dir / "bad_magic.bin";
    std::ofstream f(bad_magic, std::ios::binary);
    std::vector<uint8_t> buf(128, 0u);
    std::memcpy(buf.data(), "BADMAGIC", 8);
    f.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size()));
    f.close();
    const auto st = eval.preflight(bad_magic);
    EXPECT_FALSE(st.has_value());
  }

  // 3. Valid magic + version + exact expected payload size, but 1 flipped bit -> SHA-256 mismatch
  {
    const auto bad_sha = dir / "bad_sha.bin";
    const uint64_t expected_payload = VggPerceptualEvaluator::expected_payload_bytes();
    ASSERT_GT(expected_payload, 1000000u);
    std::vector<uint8_t> header(64, 0u);
    std::memcpy(header.data(), "GSPRCP01", 8);
    const uint32_t ver = 1u;
    const uint32_t flags = 1u;
    std::memcpy(header.data() + 8, &ver, 4);
    std::memcpy(header.data() + 12, &flags, 4);
    std::memcpy(header.data() + 16, &expected_payload, 8);
    // All-zero sha256 does not match all-zero payload SHA-256
    std::ofstream f(bad_sha, std::ios::binary);
    f.write(reinterpret_cast<const char*>(header.data()), 64);
    std::vector<uint8_t> zeros(65536, 0u);
    uint64_t rem = expected_payload;
    while (rem > 0) {
      const size_t chunk = static_cast<size_t>(std::min<uint64_t>(rem, zeros.size()));
      f.write(reinterpret_cast<const char*>(zeros.data()), static_cast<std::streamsize>(chunk));
      rem -= chunk;
    }
    f.close();
    const auto st = eval.preflight(bad_sha);
    ASSERT_FALSE(st.has_value());
    EXPECT_NE(st.error().find("SHA-256"), std::string::npos);
  }

  // 4. Truncated file with valid magic -> size mismatch error
  {
    const auto trunc_path = dir / "truncated.bin";
    std::vector<uint8_t> header(64, 0u);
    std::memcpy(header.data(), "GSPRCP01", 8);
    const uint32_t ver = 1u;
    const uint64_t payload_sz = 128u;
    std::memcpy(header.data() + 8, &ver, 4);
    std::memcpy(header.data() + 16, &payload_sz, 8);
    std::ofstream f(trunc_path, std::ios::binary);
    f.write(reinterpret_cast<const char*>(header.data()), 64);
    f.close();
    EXPECT_FALSE(eval.preflight(trunc_path).has_value());
  }

  std::filesystem::remove_all(dir, ec);
}

TEST(VggPerceptualTest, ParityMaskingOddSizesAndDownsample) {
  const PerceptualWeightResolution res = resolve_perceptual_weights_path();
  if (!res.found) {
    GTEST_SKIP() << "perceptual_vgg16_fp16.bin not present; skipping VGG-16 LPIPS/DISTS parity tests";
  }

  VggPerceptualEvaluator eval;
  const Status pf = eval.preflight(res.path);
  ASSERT_TRUE(pf.has_value()) << pf.error();
  EXPECT_TRUE(eval.is_preflighted());

  PhaseArena arena(size_t{256} << 20);

  // 1. Official PyTorch LPIPS (net='vgg') & DISTS_pytorch parity on 3 deterministic pairs
  struct GoldenCase {
    const char* name;
    int w;
    int h;
    int variant;
    float ref_lpips;
    float ref_dists;
  };
  const GoldenCase cases[] = {
      {"Pair0_128x128", 128, 128, 0, 0.153517f, 0.176844f},
      {"Pair1_192x128", 192, 128, 1, 0.176304f, 0.213214f},
      {"Pair2_131x97", 131, 97, 2, 0.325462f, 0.355861f},
  };
  for (const auto& tc : cases) {
    std::vector<float> h_ref, h_deg;
    make_synthetic_pair_cpp(tc.w, tc.h, tc.variant, h_ref, h_deg);
    GpuBuffer<float> d_ref, d_deg;
    d_ref.upload(h_ref);
    d_deg.upload(h_deg);

    const auto r = eval.evaluate(
        tc.w, tc.h, d_deg.data(), d_ref.data(), nullptr, false, kDefaultPerceptualMaxSide, arena);
    ASSERT_TRUE(r.has_value()) << tc.name << ": " << r.error();
    EXPECT_TRUE(r->has_perceptual) << tc.name;
    EXPECT_NEAR(r->lpips, tc.ref_lpips, 2e-3f) << tc.name;
    EXPECT_NEAR(r->dists, tc.ref_dists, 2e-3f) << tc.name;
  }

  // 2. Identical image -> ~0; monotonicity; mask isolation; all-masked -> has_perceptual=false
  {
    constexpr int W = 128, H = 128;
    constexpr int hw = W * H;
    std::vector<float> h_ref, h_deg1, h_deg2, h_deg_corrupt;
    make_synthetic_pair_cpp(W, H, 0, h_ref, h_deg1);
    h_deg2.resize(h_ref.size());
    for (size_t i = 0; i < h_ref.size(); ++i) {
      h_deg2[i] = std::clamp(h_ref[i] + 2.5f * (h_deg1[i] - h_ref[i]), 0.0f, 1.0f);
    }
    h_deg_corrupt = h_deg1;
    std::vector<uint8_t> h_mask(hw, static_cast<uint8_t>(MaskBand::Solid));
    std::vector<uint8_t> h_all_ign(hw, static_cast<uint8_t>(MaskBand::Ignore));
    for (int y = 0; y < 24; ++y) {
      for (int x = 0; x < W; ++x) {
        const int idx = y * W + x;
        h_mask[idx] = static_cast<uint8_t>(MaskBand::Ignore);
        h_deg_corrupt[0 * hw + idx] = 1.0f;
        h_deg_corrupt[1 * hw + idx] = 0.0f;
        h_deg_corrupt[2 * hw + idx] = 1.0f;
      }
    }

    GpuBuffer<float> d_ref, d_deg1, d_deg2, d_deg_c;
    GpuBuffer<uint8_t> d_mask, d_all_ign;
    d_ref.upload(h_ref);
    d_deg1.upload(h_deg1);
    d_deg2.upload(h_deg2);
    d_deg_c.upload(h_deg_corrupt);
    d_mask.upload(h_mask);
    d_all_ign.upload(h_all_ign);

    const auto r0 = eval.evaluate(W, H, d_ref.data(), d_ref.data(), nullptr, false, kDefaultPerceptualMaxSide, arena);
    ASSERT_TRUE(r0.has_value()) << r0.error();
    EXPECT_TRUE(r0->has_perceptual);
    EXPECT_LT(r0->lpips, 1e-5f);
    EXPECT_LT(r0->dists, 1e-5f);

    const auto r1 = eval.evaluate(W, H, d_deg1.data(), d_ref.data(), nullptr, false, kDefaultPerceptualMaxSide, arena);
    const auto r2 = eval.evaluate(W, H, d_deg2.data(), d_ref.data(), nullptr, false, kDefaultPerceptualMaxSide, arena);
    ASSERT_TRUE(r1.has_value() && r2.has_value());
    EXPECT_GT(r2->lpips, r1->lpips);
    EXPECT_GT(r2->dists, r1->dists);

    const auto rm_clean = eval.evaluate(W, H, d_deg1.data(), d_ref.data(), d_mask.data(), true, kDefaultPerceptualMaxSide, arena);
    const auto rm_corrupt = eval.evaluate(W, H, d_deg_c.data(), d_ref.data(), d_mask.data(), true, kDefaultPerceptualMaxSide, arena);
    ASSERT_TRUE(rm_clean.has_value() && rm_corrupt.has_value());
    EXPECT_NEAR(rm_corrupt->lpips, rm_clean->lpips, 1e-4f);
    EXPECT_NEAR(rm_corrupt->dists, rm_clean->dists, 1e-4f);

    const auto r_empty = eval.evaluate(W, H, d_deg1.data(), d_ref.data(), d_all_ign.data(), true, kDefaultPerceptualMaxSide, arena);
    ASSERT_TRUE(r_empty.has_value()) << r_empty.error();
    EXPECT_FALSE(r_empty->has_perceptual);
    EXPECT_FLOAT_EQ(r_empty->lpips, 0.0f);
    EXPECT_FLOAT_EQ(r_empty->dists, 0.0f);
  }

  // 3. Downsampling path (max(W, H) > max_side) + release_gpu() & lazy reload
  {
    eval.release_gpu();
    constexpr int W = 640, H = 480;
    std::vector<float> h_ref, h_deg;
    make_synthetic_pair_cpp(W, H, 1, h_ref, h_deg);
    GpuBuffer<float> d_ref, d_deg;
    d_ref.upload(h_ref);
    d_deg.upload(h_deg);

    const auto rd = eval.evaluate(W, H, d_deg.data(), d_ref.data(), nullptr, false, /*max_side=*/256, arena);
    ASSERT_TRUE(rd.has_value()) << rd.error();
    EXPECT_TRUE(rd->has_perceptual);
    EXPECT_GT(rd->lpips, 0.01f);
    EXPECT_LT(rd->lpips, 1.0f);
    EXPECT_GT(rd->dists, 0.01f);
    EXPECT_LT(rd->dists, 1.0f);
    eval.release_gpu();
  }
}

TEST(VggPerceptualTest, ReleaseGpuFreesDeviceWeightAllocations) {
  const PerceptualWeightResolution res = resolve_perceptual_weights_path();
  if (!res.found) {
    GTEST_SKIP() << "perceptual_vgg16_fp16.bin not present; skipping GPU weight release test";
  }

  VggPerceptualEvaluator eval;
  ASSERT_TRUE(eval.preflight(res.path).has_value());
  EXPECT_EQ(eval.gpu_weight_bytes(), 0u);

  constexpr int W = 64, H = 64;
  std::vector<float> h_ref, h_deg;
  make_synthetic_pair_cpp(W, H, 0, h_ref, h_deg);
  GpuBuffer<float> d_ref, d_deg;
  d_ref.upload(h_ref);
  d_deg.upload(h_deg);
  PhaseArena arena(size_t{128} << 20);

  const auto r1 = eval.evaluate(W, H, d_deg.data(), d_ref.data(), nullptr, false, kDefaultPerceptualMaxSide, arena);
  ASSERT_TRUE(r1.has_value()) << r1.error();
  EXPECT_TRUE(r1->has_perceptual);
  EXPECT_GT(eval.gpu_weight_bytes(), size_t{25} << 20);

  eval.release_gpu();
  EXPECT_EQ(eval.gpu_weight_bytes(), 0u);

  // Lazy reload after free must still produce identical metrics
  const auto r2 = eval.evaluate(W, H, d_deg.data(), d_ref.data(), nullptr, false, kDefaultPerceptualMaxSide, arena);
  ASSERT_TRUE(r2.has_value()) << r2.error();
  EXPECT_NEAR(r2->lpips, r1->lpips, 1e-5f);
  EXPECT_NEAR(r2->dists, r1->dists, 1e-5f);
  eval.release_gpu();
  EXPECT_EQ(eval.gpu_weight_bytes(), 0u);
}

TEST(VggPerceptualTest, TinyAndNarrowDimsBelow16SkipSafely) {
  const PerceptualWeightResolution res = resolve_perceptual_weights_path();
  if (!res.found) {
    GTEST_SKIP() << "perceptual_vgg16_fp16.bin not present; skipping tiny-dim guard test";
  }

  VggPerceptualEvaluator eval;
  ASSERT_TRUE(eval.preflight(res.path).has_value());
  PhaseArena arena(size_t{64} << 20);

  const std::pair<int, int> tiny_dims[] = {{128, 3}, {3, 128}, {8, 8}, {15, 32}, {1, 1}};
  for (const auto [w, h] : tiny_dims) {
    const size_t hw = size_t(w) * size_t(h);
    std::vector<float> h_img(3 * hw, 0.5f);
    GpuBuffer<float> d_img;
    d_img.upload(h_img);
    const auto r = eval.evaluate(w, h, d_img.data(), d_img.data(), nullptr, false, kDefaultPerceptualMaxSide, arena);
    ASSERT_TRUE(r.has_value()) << w << "x" << h << ": " << r.error();
    EXPECT_FALSE(r->has_perceptual) << w << "x" << h;
    EXPECT_FLOAT_EQ(r->lpips, 0.0f) << w << "x" << h;
    EXPECT_FLOAT_EQ(r->dists, 0.0f) << w << "x" << h;
  }
  GSPLAT_CUDA_CHECK(cudaDeviceSynchronize());
  eval.release_gpu();
}

TEST(VggPerceptualTest, Square1536DoesNotOverflowGridY) {
  const PerceptualWeightResolution res = resolve_perceptual_weights_path();
  if (!res.found) {
    GTEST_SKIP() << "perceptual_vgg16_fp16.bin not present; skipping 1536x1536 grid test";
  }

  VggPerceptualEvaluator eval;
  ASSERT_TRUE(eval.preflight(res.path).has_value());

  constexpr int W = 1536, H = 1536;
  const size_t hw = size_t(W) * size_t(H);
  std::vector<float> h_ref(3 * hw, 0.4f);
  std::vector<float> h_deg(3 * hw, 0.6f);
  GpuBuffer<float> d_ref, d_deg;
  d_ref.upload(h_ref);
  d_deg.upload(h_deg);
  PhaseArena arena(size_t{2} << 30);

  const auto r = eval.evaluate(W, H, d_deg.data(), d_ref.data(), nullptr, false, kDefaultPerceptualMaxSide, arena);
  ASSERT_TRUE(r.has_value()) << r.error();
  EXPECT_TRUE(r->has_perceptual);
  EXPECT_GT(r->lpips, 0.0f);
  EXPECT_GT(r->dists, 0.0f);
  eval.release_gpu();
}

TEST(UnifiedEvalTest, EvaluatorPopulatesAllMetricsAndDatasetHelperMatchesPpisp) {
  // Build a tiny 1-splat pinhole scene at z=2.0 with known depth & appearance exposure offset
  constexpr int W = 64, H = 64;
  constexpr int hw = W * H;
  std::vector<float> xyz = {0.0f, 0.0f, 2.0f};
  std::vector<uint8_t> rgb = {160u, 120u, 80u};
  GaussianModel model;
  model.init_from_points(xyz, rgb, 0, 0.9f);
  std::vector<float> log_scales = {std::log(2.0f), std::log(2.0f), std::log(0.05f)};
  model.log_scales.upload(log_scales);

  CameraFrameMeta meta{};
  meta.uid = 7u;
  meta.camera_id = 1;
  meta.model_id = 1;
  meta.width = W;
  meta.height = H;
  meta.fx = 48.0f;
  meta.fy = 48.0f;
  meta.cx = 32.0f;
  meta.cy = 32.0f;
  meta.R_w2c[0] = meta.R_w2c[4] = meta.R_w2c[8] = 1.0f;

  std::vector<float> h_gt(3 * hw);
  for (int i = 0; i < hw; ++i) {
    h_gt[0 * hw + i] = 160.0f / 255.0f;
    h_gt[1 * hw + i] = 120.0f / 255.0f;
    h_gt[2 * hw + i] = 80.0f / 255.0f;
  }
  std::vector<uint8_t> h_mask(hw, static_cast<uint8_t>(MaskBand::Solid));
  std::vector<uint16_t> h_du16(hw);
  for (int y = 0; y < H; ++y) {
    for (int x = 0; x < W; ++x) {
      const float dx = (float(x) + 0.5f - meta.cx) / meta.fx;
      const float dy = (float(y) + 0.5f - meta.cy) / meta.fy;
      // 3DGUT ray distance to planar splat at z = 2.0
      const float ray_dist = 2.0f * std::sqrt(1.0f + dx * dx + dy * dy);
      h_du16[y * W + x] = encode_depth_u16(ray_dist, 0.5f, 10.0f);
    }
  }

  GpuBuffer<float> d_gt;
  GpuBuffer<uint8_t> d_mask;
  GpuBuffer<uint16_t> d_du16;
  d_gt.upload(h_gt);
  d_mask.upload(h_mask);
  d_du16.upload(h_du16);

  FrameBatchGpu batch{};
  batch.uid = meta.uid;
  batch.camera_id = meta.camera_id;
  batch.width = W;
  batch.height = H;
  batch.rgb_chw = d_gt.data();
  batch.mask_band = d_mask.data();
  batch.sup_w = W;
  batch.sup_h = H;
  batch.depth_u16 = d_du16.data();
  batch.depth_min_m = 0.5f;
  batch.depth_max_m = 10.0f;

  PhaseArena arena(size_t{128} << 20);
  DiffuseEvaluator eval;

  // Preflight: corrupt/missing explicit path (including non-ANSI Unicode) fails cleanly in UTF-8;
  // default probe succeeds (with or without .bin)
  std::string warn;
  const auto missing_unicode =
      std::filesystem::temp_directory_path() / utf8_to_path("缺失权重_测试_😀.bin");
  const Status missing_st = eval.preflight_perceptual_weights(missing_unicode, false, warn);
  EXPECT_FALSE(missing_st.has_value());
  EXPECT_NE(missing_st.error().find("缺失权重_测试_😀.bin"), std::string::npos);
  ASSERT_TRUE(eval.preflight_perceptual_weights({}, false, warn).has_value());

  EvalOptions opts{};
  const EvalViewMetrics m = eval.evaluate_view(
      meta, batch, model, nullptr, true, arena, nullptr, nullptr, true, 0.25f, opts);
  EXPECT_TRUE(m.has_alpha);
  EXPECT_GT(m.alpha_mean, 0.5f);
  EXPECT_TRUE(m.has_depth);
  EXPECT_GT(m.depth_valid_pixels, 0u);
  EXPECT_LT(m.depth_mae_m, 0.2f);
  EXPECT_TRUE(m.has_flip);
  EXPECT_GE(m.flip_mean, 0.0f);
  EXPECT_LE(m.flip_mean, 1.0f);
  EXPECT_GE(m.flip_p95, m.flip_mean);
  if (eval.has_perceptual_weights()) {
    EXPECT_TRUE(m.has_perceptual);
    EXPECT_GE(m.lpips, 0.0f);
    EXPECT_GE(m.dists, 0.0f);
  }

  // Skipping geom/alpha leaves has_alpha=false, has_depth=false
  EvalOptions no_geom = opts;
  no_geom.compute_geom_alpha = false;
  const EvalViewMetrics m_ng = eval.evaluate_view(
      meta, batch, model, nullptr, true, arena, nullptr, nullptr, true, 0.25f, no_geom);
  EXPECT_FALSE(m_ng.has_alpha);
  EXPECT_FALSE(m_ng.has_depth);
  EXPECT_TRUE(m_ng.has_flip);

  // Verify PPISP neighbor interpolation helper matches expected midpoint between train frames 0 and 2
  std::vector<CameraFrameMeta> frames(3, meta);
  frames[0].uid = 0; frames[0].image_path = "cam1/0000.jpg";
  frames[1].uid = 1; frames[1].image_path = "cam1/0001.jpg";
  frames[2].uid = 2; frames[2].image_path = "cam1/0002.jpg";
  const std::vector<uint32_t> train_idx = {0u, 2u};
  const std::vector<float> exp_ev = {-0.4f, 0.0f, +0.6f};
  const std::vector<float> col_off = {
      0.10f, 0.20f, 0.30f,
      0.00f, 0.00f, 0.00f,
      0.30f, 0.00f, -0.10f,
  };
  const EvalAppearanceOverride ov = interpolate_eval_appearance_override(
      1u, frames, train_idx, exp_ev, col_off);
  EXPECT_TRUE(ov.active);
  EXPECT_NEAR(ov.exposure_ev, 0.1f, 1e-6f);
  EXPECT_NEAR(ov.color_offset[0], 0.20f, 1e-6f);
  EXPECT_NEAR(ov.color_offset[1], 0.10f, 1e-6f);
  EXPECT_NEAR(ov.color_offset[2], 0.10f, 1e-6f);

  eval.release_perceptual_gpu();
}

TEST(UnifiedEvalTest, EvalOnlyCheckpointMatchesPpispAndPreservesEvalSummaryJson) {
  const auto root = std::filesystem::temp_directory_path() / "geosun_test_eval_only_ckpt";
  std::error_code ec;
  std::filesystem::remove_all(root, ec);
  std::filesystem::create_directories(root / "sparse" / "0", ec);
  std::filesystem::create_directories(root / "images", ec);
  std::filesystem::create_directories(root / "out", ec);

  constexpr int W = 32, H = 32;
  auto write_jpg = [&](const std::filesystem::path& p, uint8_t r, uint8_t g, uint8_t b) {
    std::vector<uint8_t> rgb(size_t(W) * H * 3);
    for (size_t i = 0; i < size_t(W) * H; ++i) {
      rgb[i * 3 + 0] = r; rgb[i * 3 + 1] = g; rgb[i * 3 + 2] = b;
    }
    tjhandle tj = tjInitCompress();
    ASSERT_NE(tj, nullptr);
    unsigned char* buf = nullptr;
    unsigned long sz = 0;
    ASSERT_EQ(tjCompress2(tj, rgb.data(), W, 0, H, TJPF_RGB, &buf, &sz, TJSAMP_444, 98, 0), 0);
    std::ofstream ofs(p, std::ios::binary);
    ofs.write(reinterpret_cast<const char*>(buf), static_cast<std::streamsize>(sz));
    tjFree(buf);
    tjDestroy(tj);
  };
  write_jpg(root / "images" / "img_0.jpg", 120, 120, 120);
  write_jpg(root / "images" / "img_1.jpg", 120, 120, 120);

  auto append_le = [](std::vector<uint8_t>& buf, auto val) {
    const size_t pos = buf.size();
    buf.resize(pos + sizeof(val));
    std::memcpy(buf.data() + pos, &val, sizeof(val));
  };
  {
    std::vector<uint8_t> cams;
    append_le(cams, uint64_t{1});
    append_le(cams, uint32_t{1});
    append_le(cams, int32_t{1});  // PINHOLE
    append_le(cams, uint64_t{W});
    append_le(cams, uint64_t{H});
    for (double p : {24.0, 24.0, 16.0, 16.0}) append_le(cams, p);
    std::ofstream ofs(root / "sparse" / "0" / "cameras.bin", std::ios::binary);
    ofs.write(reinterpret_cast<const char*>(cams.data()), static_cast<std::streamsize>(cams.size()));
  }
  {
    std::vector<uint8_t> imgs;
    append_le(imgs, uint64_t{2});
    for (int i = 0; i < 2; ++i) {
      append_le(imgs, uint32_t(i + 1));
      for (double q : {1.0, 0.0, 0.0, 0.0}) append_le(imgs, q);
      for (double t : {0.0, 0.0, 0.0}) append_le(imgs, t);
      append_le(imgs, int32_t{1});
      const std::string rel = "img_" + std::to_string(i) + ".jpg";
      imgs.insert(imgs.end(), rel.begin(), rel.end());
      imgs.push_back('\0');
      append_le(imgs, uint64_t{0});
    }
    std::ofstream ofs(root / "sparse" / "0" / "images.bin", std::ios::binary);
    ofs.write(reinterpret_cast<const char*>(imgs.data()), static_cast<std::streamsize>(imgs.size()));
  }
  {
    std::ofstream ofs(root / "sparse" / "0" / "points3D.ply", std::ios::binary);
    ofs << "ply\nformat binary_little_endian 1.0\nelement vertex 1\n"
        << "property float x\nproperty float y\nproperty float z\n"
        << "property float nx\nproperty float ny\nproperty float nz\n"
        << "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n";
    uint8_t row[27]{};
    float xyz[3]{0.0f, 0.0f, 2.0f};
    std::memcpy(row, xyz, 12);
    row[24] = 60; row[25] = 60; row[26] = 60;
    ofs.write(reinterpret_cast<const char*>(row), 27);
  }
  geosun::SceneBundle sb{};
  sb.registered_images = 2;
  sb.selected_images = 2;
  sb.init_point_count = 1;
  sb.geom_point_count = 1;
  geosun::SceneBundle::CameraRecord crec{};
  crec.camera_id = 1; crec.model_id = 1; crec.image_width = W; crec.image_height = H;
  crec.params = {24.0, 24.0, 16.0, 16.0};
  sb.cameras.push_back(crec);
  for (int i = 0; i < 2; ++i) {
    geosun::SceneBundle::ImageRecord irec{};
    irec.name = "img_" + std::to_string(i) + ".jpg";
    irec.camera_id = 1;
    irec.image_id = uint32_t(i + 1);
    sb.images.push_back(irec);
  }
  geosun::WriteSceneBundle(root / "scene.dat", sb);

  // Build checkpoint with dark diffuse splat (60/255) and +1.0 EV appearance offset (brings 60->120)
  std::vector<float> xyz = {0.0f, 0.0f, 2.0f};
  std::vector<uint8_t> rgb = {60u, 60u, 60u};
  GaussianModel model;
  model.init_from_points(xyz, rgb, 0, 0.95f);
  std::vector<float> log_scales = {std::log(3.0f), std::log(3.0f), std::log(0.05f)};
  model.log_scales.upload(log_scales);
  SkyboxSH sky;
  sky.init(true);
  TrainConfig cfg{};
  cfg.use_exposure_correction = true;
  cfg.use_skybox = false;
  cfg.use_mask = false;
  cfg.resize_factor = 1;
  cfg.test_every = 2;
  OrientedCropBox box{};
  AppearanceStateSnapshot app_snap{};
  app_snap.num_frames = 2;
  app_snap.num_lenses = 1;
  app_snap.frame_steps.assign(2, 10);
  app_snap.bilat_steps.assign(2, 10);
  app_snap.lens_steps.assign(1, 10);
  app_snap.glare_steps.assign(1, 10);
  app_snap.light_grids.assign(AppearanceStateSnapshot::kLightGridSize, 0.0f);
  app_snap.m_light.assign(AppearanceStateSnapshot::kLightGridSize, 0.0f);
  app_snap.v_light.assign(AppearanceStateSnapshot::kLightGridSize, 0.0f);
  app_snap.bilateral_grids.assign(2 * AppearanceStateSnapshot::kBilatGridSliceSize, 0.0f);
  app_snap.m_bilat.assign(2 * AppearanceStateSnapshot::kBilatGridSliceSize, 0.0f);
  app_snap.v_bilat.assign(2 * AppearanceStateSnapshot::kBilatGridSliceSize, 0.0f);
  app_snap.glare_grids.assign(AppearanceStateSnapshot::kGlareGridSize, 0.0f);
  app_snap.m_glare.assign(AppearanceStateSnapshot::kGlareGridSize, 0.0f);
  app_snap.v_glare.assign(AppearanceStateSnapshot::kGlareGridSize, 0.0f);
  app_snap.exposure_ev = {1.0f, 1.0f};
  app_snap.m_exp.assign(2, 0.0f);
  app_snap.v_exp.assign(2, 0.0f);
  app_snap.color_offset.assign(6, 0.0f);
  app_snap.m_col.assign(6, 0.0f);
  app_snap.v_col.assign(6, 0.0f);

  const auto ckpt_path = root / "out" / "checkpoint.gsckpt";
  ASSERT_TRUE(save_checkpoint(ckpt_path, 100, cfg, box, model, sky, nullptr, nullptr, &app_snap).has_value());

  // Place a sentinel eval_summary.json in out/ to prove --eval-only does NOT overwrite it
  const auto train_summary_path = root / "out" / "eval_summary.json";
  {
    std::ofstream sentinel(train_summary_path, std::ios::binary);
    sentinel << R"({"sentinel": "preserve_me"})";
  }

  app::ParsedCli cli{};
  cli.mode = app::AppMode::HeadlessEvalOnly;
  cli.headless = true;
  cli.eval_only = true;
  cli.data_path = root;
  cli.output_path = root / "out";
  // Intentionally do NOT set cli.overrides.resize_factor: must be restored from ckpt->config
  EXPECT_EQ(app::run_headless_eval_only(cli, 80), 0);

  // Verify original eval_summary.json untouched
  {
    std::ifstream ifs(train_summary_path);
    const auto orig_j = nlohmann::json::parse(ifs);
    EXPECT_EQ(orig_j.value("sentinel", ""), "preserve_me");
  }
  // Verify eval_only_summary.json exists, used PPISP (+1.0 EV -> PSNR >> raw_psnr), and has new fields
  const auto eval_only_path = root / "out" / "eval_only_summary.json";
  ASSERT_TRUE(std::filesystem::is_regular_file(eval_only_path));
  {
    std::ifstream ifs(eval_only_path);
    const auto ev_j = nlohmann::json::parse(ifs);
    EXPECT_TRUE(ev_j.value("used_ppisp_eval", false));
    EXPECT_GT(ev_j.value("mean_psnr", 0.0f), ev_j.value("mean_raw_psnr", 0.0f) + 6.0f);
    EXPECT_TRUE(ev_j.contains("mean_flip"));
    EXPECT_TRUE(ev_j.contains("mean_alpha"));
    EXPECT_TRUE(ev_j.contains("per_view"));
  }

  // Second checkpoint: non-default training config (use_exposure_correction=false, eval_all=true),
  // even with non-zero exposure_ev stored in checkpoint appearance snapshot.
  // --eval-only without CLI overrides must restore ckpt->config exactly.
  {
    TrainConfig cfg_no_exp = cfg;
    cfg_no_exp.use_exposure_correction = false;
    cfg_no_exp.eval_all = true;
    const auto ckpt_no_exp = root / "out" / "checkpoint_no_exp.gsckpt";
    ASSERT_TRUE(save_checkpoint(ckpt_no_exp, 100, cfg_no_exp, box, model, sky, nullptr, nullptr, &app_snap).has_value());

    app::ParsedCli cli2{};
    cli2.mode = app::AppMode::HeadlessEvalOnly;
    cli2.headless = true;
    cli2.eval_only = true;
    cli2.data_path = root;
    cli2.checkpoint_path = ckpt_no_exp;
    cli2.output_path = root / "out_no_exp";
    EXPECT_EQ(app::run_headless_eval_only(cli2, 80), 0);

    const auto ev_no_exp_path = root / "out_no_exp" / "eval_only_summary.json";
    ASSERT_TRUE(std::filesystem::is_regular_file(ev_no_exp_path));
    std::ifstream ifs(ev_no_exp_path);
    const auto ev_j = nlohmann::json::parse(ifs);
    EXPECT_TRUE(ev_j.value("eval_all", false));
    EXPECT_FALSE(ev_j.value("used_ppisp_eval", true));
    ASSERT_TRUE(ev_j.contains("per_view"));
    EXPECT_EQ(ev_j["per_view"].size(), 2u);
    EXPECT_NEAR(ev_j.value("mean_psnr", -1.0f), ev_j.value("mean_raw_psnr", -2.0f), 1e-4f);

    // Explicit CLI override (--eval-all=false via override) must still override ckpt->config
    app::ParsedCli cli3 = cli2;
    cli3.overrides.eval_all = false;
    cli3.output_path = root / "out_override";
    EXPECT_EQ(app::run_headless_eval_only(cli3, 80), 0);
    std::ifstream ifs3(root / "out_override" / "eval_only_summary.json");
    const auto ev_j3 = nlohmann::json::parse(ifs3);
    EXPECT_FALSE(ev_j3.value("eval_all", true));
    ASSERT_TRUE(ev_j3.contains("per_view"));
    EXPECT_EQ(ev_j3["per_view"].size(), 1u);
  }

  std::filesystem::remove_all(root, ec);
}

TEST(RegressionTest, AppearanceZeroFgSkyboxDeadReluAndColClampGauge) {
  // 1) PhysicalAppearanceChain::backward must pass brightening grad (v_lit < 0) when diff_fg <= 0
  //    (zero foreground over sky or FP32 cancellation) while conserving total v_bg_rgb.
  {
    constexpr int W = 4, H = 4;
    constexpr int hw = W * H;

    AppearanceConfig cfg{};
    cfg.enabled = true;
    cfg.auto_lr = true;
    cfg.clamp_output = true;
    cfg.grid_start_iter = 1000;
    cfg.glare_start_iter = 1000;

    PhysicalAppearanceChain chain;
    chain.init(2, 1, cfg);
    // Non-trivial light gain so gain_tot != 1.0 (tests bg_factor conservation)
    std::vector<float> h_light(AppearanceConfig::kLightGridSize, 0.5f);  // gain_light = sqrt(2)
    GSPLAT_CUDA_CHECK(cudaMemcpy(chain.light_grids_data(), h_light.data(),
                                 h_light.size() * sizeof(float), cudaMemcpyHostToDevice));

    std::vector<float> h_alpha(hw, 0.5f);  // T_bg = 0.5 exact in FP32
    std::vector<float> h_depth(hw, 1.2f);
    std::vector<float> h_bg(3 * hw, 0.5f);
    std::vector<float> h_raw(3 * hw);
    for (int i = 0; i < hw; ++i) {
      for (int c = 0; c < 3; ++c) {
        // Exact zero foreground on even pixels; tiny FP32 cancellation (-1e-7) on odd pixels
        h_raw[c * hw + i] = 0.5f * 0.5f - ((i & 1) ? 1e-7f : 0.0f);
      }
    }

    GpuBuffer<float> d_raw, d_alpha, d_depth, d_bg, d_v_corr, d_v_raw, d_v_alpha, d_v_bg;
    d_raw.upload(h_raw);
    d_alpha.upload(h_alpha);
    d_depth.upload(h_depth);
    d_bg.upload(h_bg);
    d_v_raw.resize(3 * hw);
    d_v_alpha.resize(hw);
    d_v_bg.resize(3 * hw);

    // Case A: brightening gradient (v_corrected_rgb = -1.0f)
    d_v_corr.upload(std::vector<float>(3 * hw, -1.0f));
    d_v_alpha.zero();
    d_v_bg.zero();
    chain.zero_grads();

    AppearanceBackwardInput bin{};
    bin.frame_idx = 0;
    bin.lens_idx = 0;
    bin.iter = 10;
    bin.width = W;
    bin.height = H;
    bin.depth_min_m = 0.5f;
    bin.depth_max_m = 10.0f;
    bin.raw_rgb = d_raw.data();
    bin.alpha = d_alpha.data();
    bin.expected_depth = d_depth.data();
    bin.bg_rgb = d_bg.data();
    bin.bg_is_image = true;
    bin.v_corrected_rgb = d_v_corr.data();

    AppearanceBackwardOutput bout{};
    bout.v_raw_rgb = d_v_raw.data();
    bout.v_alpha_accum = d_v_alpha.data();
    bout.v_bg_rgb_accum = d_v_bg.data();
    chain.backward(bin, bout);
    GSPLAT_CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> g_raw, g_bg;
    d_v_raw.download(g_raw);
    d_v_bg.download(g_bg);
    const float expected_gain = std::exp2(0.5f);
    for (int i = 0; i < hw; ++i) {
      for (int c = 0; c < 3; ++c) {
        const int k = c * hw + i;
        EXPECT_NEAR(g_raw[k], -expected_gain, 1e-4f) << "brightening v_raw_rgb k=" << k;
        // Total v_bg_rgb = app.v_bg_rgb + T_bg * v_raw_rgb must equal v_lit_scene * T_bg = -0.5
        EXPECT_NEAR(g_bg[k] + 0.5f * g_raw[k], -0.5f, 1e-4f) << "v_bg conservation k=" << k;
      }
    }

    // Case B: darkening gradient (v_corrected_rgb = +1.0f) stays blocked at fg == 0
    d_v_corr.upload(std::vector<float>(3 * hw, +1.0f));
    d_v_alpha.zero();
    d_v_bg.zero();
    chain.zero_grads();
    chain.backward(bin, bout);
    GSPLAT_CUDA_CHECK(cudaDeviceSynchronize());
    d_v_raw.download(g_raw);
    for (float v : g_raw) {
      EXPECT_FLOAT_EQ(v, 0.0f);
    }

    // 2) Gauge projection must enforce auto_lr col_clamp = +-0.5f (not +-4.0f)
    std::vector<float> h_col = {
        +0.5f, -0.5f, -0.5f,  // cross-frame mean = 0; subtracting channel mean (-1/6) yields +0.667 without clamp
        -0.5f, +0.5f, +0.5f,
    };
    GSPLAT_CUDA_CHECK(cudaMemcpy(chain.color_offset_data(), h_col.data(),
                                 h_col.size() * sizeof(float), cudaMemcpyHostToDevice));
    chain.apply_gauge_projections(nullptr, 0, 0);
    GSPLAT_CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> col_after;
    chain.download_color_offset(col_after);
    ASSERT_EQ(col_after.size(), 6u);
    for (float cval : col_after) {
      EXPECT_GE(cval, -0.5f - 1e-6f);
      EXPECT_LE(cval, +0.5f + 1e-6f);
    }
  }

  // 3) SkyboxSH must not suffer permanent dead ReLU when val <= 0 and raw_g < 0
  {
    constexpr int W = 8, H = 8;
    constexpr int hw = W * H;
    SkyboxSH sky;
    sky.init(false);
    std::vector<float> h_coeffs(48, 0.0f);
    h_coeffs[0] = -4.0f;   // R: 0.5 + (-4.0)*0.2821 = -0.628 < 0
    h_coeffs[16] = -4.0f;  // G < 0
    h_coeffs[32] = -4.0f;  // B < 0
    sky.coeffs.upload(h_coeffs);

    CameraFrameMeta cam{};
    cam.model_id = 1;
    cam.width = W;
    cam.height = H;
    cam.fx = 8.0f;
    cam.fy = 8.0f;
    cam.cx = 4.0f;
    cam.cy = 4.0f;

    // Brightening grad (v_bg_rgb = -1.0) must flow and raise DC coeff
    GpuBuffer<float> d_vbg;
    d_vbg.upload(std::vector<float>(3 * hw, -1.0f));
    sky.zero_grad();
    sky.accumulate_grad(cam, W, H, d_vbg.data());
    sky.step_adam(0.1f);
    GSPLAT_CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> coeffs_after;
    sky.coeffs.download(coeffs_after);
    EXPECT_GT(coeffs_after[0], -4.0f + 1e-3f);
    EXPECT_GT(coeffs_after[16], -4.0f + 1e-3f);
    EXPECT_GT(coeffs_after[32], -4.0f + 1e-3f);

    // Darkening grad (v_bg_rgb = +1.0) while still <= 0 must stay blocked
    sky.coeffs.upload(h_coeffs);
    d_vbg.upload(std::vector<float>(3 * hw, +1.0f));
    sky.zero_grad();
    sky.accumulate_grad(cam, W, H, d_vbg.data());
    GSPLAT_CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<float> grads_dark;
    sky.grads.download(grads_dark);
    for (float g : grads_dark) {
      EXPECT_FLOAT_EQ(g, 0.0f);
    }
  }
}

TEST(RegressionTest, OptimizerHdrSh0HeadroomAndUntouchedHingeIsolation) {
  constexpr float kSh0C0 = 0.28209479177387814f;
  constexpr float kMaxSh0 = (8.0f - 0.5f) / kSh0C0;  // ~26.5868 (matches dc_max_rgb = 8.0)

  // 1) HDR SH0 headroom: sh0 = 12.0 (rgb ~3.88, needed for dark frames < -1.5 EV) must not be clamped to 8.0
  {
    const int N = 2;
    GpuBuffer<float> dm, dq, ds, dop, dsh, dsb;
    GpuBuffer<float> vm, vq, vs, vop, vsh, vsb;
    GpuBuffer<uint8_t> dfree, dtouched;
    dm.upload(std::vector<float>(N * 3, 0.0f));
    dq.upload(std::vector<float>{1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f});
    ds.upload(std::vector<float>(N * 3, std::log(0.1f)));
    dop.upload(std::vector<float>(N, 1.0f));
    dsh.upload(std::vector<float>{12.0f, 12.0f, 12.0f, 30.0f, 30.0f, 30.0f});
    dsb.resize(0);
    vm.upload(std::vector<float>(N * 3, 0.0f));
    vq.upload(std::vector<float>(N * 4, 0.0f));
    vs.upload(std::vector<float>(N * 3, 0.0f));
    vop.upload(std::vector<float>(N, 0.0f));
    vsh.upload(std::vector<float>{-1.0f, -1.0f, -1.0f, -1.0f, -1.0f, -1.0f});
    vsb.resize(0);
    dfree.upload(std::vector<uint8_t>{0u, 0u});
    dtouched.upload(std::vector<uint8_t>{1u, 1u});

    JointAdamOptimizer opt;
    opt.init(N, 0);
    OptimizerConfig ocfg{};
    ocfg.sh0_lr = 0.1f;

    OptimizerStepInput oin{};
    oin.iter = 10;
    oin.max_iters = 1000;
    oin.count = N;
    oin.scene_scale = 1.0f;
    oin.means = dm.data();
    oin.quats = dq.data();
    oin.log_scales = ds.data();
    oin.logit_opacities = dop.data();
    oin.sh0 = dsh.data();
    oin.v_means = vm.data();
    oin.v_quats = vq.data();
    oin.v_log_scales = vs.data();
    oin.v_logit_opacities = vop.data();
    oin.v_sh0 = vsh.data();
    oin.free_mask = dfree.data();
    oin.splat_touched = dtouched.data();
    opt.step(ocfg, oin);
    GSPLAT_CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> sh_after;
    dsh.download(sh_after);
    EXPECT_GT(sh_after[0], 12.05f);
    EXPECT_LE(sh_after[3], kMaxSh0 + 1e-4f);
    EXPECT_GT(sh_after[3], 26.0f);
  }

  // 2) Untouched splat with frame_screen_share > max_screen_share must ONLY shrink scales,
  //    without incrementing splat_steps or coasting momentum on means/sh0/quats/opac.
  {
    const int N = 1;
    GpuBuffer<float> dm, dq, ds, dop, dsh, dshare;
    GpuBuffer<float> vm, vq, vs, vop, vsh;
    GpuBuffer<uint8_t> dfree, dtouched;
    dm.upload(std::vector<float>{0.0f, 0.0f, 2.0f});
    dq.upload(std::vector<float>{1.0f, 0.0f, 0.0f, 0.0f});
    ds.upload(std::vector<float>{std::log(0.2f), std::log(0.2f), std::log(0.05f)});
    dop.upload(std::vector<float>{1.0f});
    dsh.upload(std::vector<float>{0.5f, 0.5f, 0.5f});
    vm.upload(std::vector<float>{-1.0f, 0.0f, 0.0f});
    vq.upload(std::vector<float>{0.0f, 0.0f, 0.0f, 0.0f});
    vs.upload(std::vector<float>{0.0f, 0.0f, 0.0f});
    vop.upload(std::vector<float>{-1.0f});
    vsh.upload(std::vector<float>{-1.0f, -1.0f, -1.0f});
    dfree.upload(std::vector<uint8_t>{0u});
    dtouched.upload(std::vector<uint8_t>{1u});
    dshare.upload(std::vector<float>{0.01f});

    JointAdamOptimizer opt;
    opt.init(N, 0);
    OptimizerConfig ocfg{};
    ocfg.means_lr = 0.05f;
    ocfg.sh0_lr = 0.1f;
    ocfg.opacity_lr = 0.1f;
    ocfg.scales_lr = 0.05f;
    ocfg.max_screen_share = 0.08f;

    OptimizerStepInput oin{};
    oin.iter = 10;
    oin.max_iters = 1000;
    oin.count = N;
    oin.scene_scale = 1.0f;
    oin.means = dm.data();
    oin.quats = dq.data();
    oin.log_scales = ds.data();
    oin.logit_opacities = dop.data();
    oin.sh0 = dsh.data();
    oin.v_means = vm.data();
    oin.v_quats = vq.data();
    oin.v_log_scales = vs.data();
    oin.v_logit_opacities = vop.data();
    oin.v_sh0 = vsh.data();
    oin.free_mask = dfree.data();
    oin.splat_touched = dtouched.data();
    oin.frame_screen_share = dshare.data();

    // Step 1: touched -> builds non-zero Adam momentum and sets steps[0] = 1
    opt.step(ocfg, oin);
    GSPLAT_CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> m_mid, s_mid, op_mid, sh_mid;
    dm.download(m_mid);
    ds.download(s_mid);
    dop.download(op_mid);
    dsh.download(sh_mid);

    // Step 2: occluded/masked splat (touched = 0, zero grads) exceeding max_screen_share
    dtouched.upload(std::vector<uint8_t>{0u});
    dshare.upload(std::vector<float>{0.25f});
    vm.zero();
    vq.zero();
    vs.zero();
    vop.zero();
    vsh.zero();
    oin.iter = 11;
    opt.step(ocfg, oin);
    GSPLAT_CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<uint32_t> steps;
    opt.download_steps(steps, N);
    std::vector<float> m_after, s_after, op_after, sh_after;
    dm.download(m_after);
    ds.download(s_after);
    dop.download(op_after);
    dsh.download(sh_after);

    EXPECT_EQ(steps[0], 1u);
    EXPECT_LT(s_after[0], s_mid[0]);  // major axes shrunk by screen-share hinge
    EXPECT_FLOAT_EQ(m_after[0], m_mid[0]);
    EXPECT_FLOAT_EQ(op_after[0], op_mid[0]);
    EXPECT_FLOAT_EQ(sh_after[0], sh_mid[0]);
  }
}

TEST(RegressionTest, EvalAllUsesOwnFramePpispAndPropagatesRasterFailure) {
  // 1) Training frames (e.g., --eval-all / test_every<=1) must use their own learned exposure/color
  {
    CameraFrameMeta base{};
    base.camera_id = 1;
    std::vector<CameraFrameMeta> frames(3, base);
    frames[0].uid = 0; frames[0].image_path = "cam1/0000.jpg";
    frames[1].uid = 1; frames[1].image_path = "cam1/0001.jpg";
    frames[2].uid = 2; frames[2].image_path = "cam1/0002.jpg";

    const std::vector<uint32_t> all_train = {0u, 1u, 2u};
    const std::vector<float> exp_ev = {-0.5f, +1.25f, -0.5f};
    const std::vector<float> col_off = {
        -0.1f, 0.0f, +0.1f,
        +0.3f, -0.2f, -0.1f,
        -0.1f, 0.0f, +0.1f,
    };

    const EvalAppearanceOverride ov1 = interpolate_eval_appearance_override(
        1u, frames, all_train, exp_ev, col_off);
    EXPECT_TRUE(ov1.active);
    EXPECT_NEAR(ov1.exposure_ev, +1.25f, 1e-6f);
    EXPECT_NEAR(ov1.color_offset[0], +0.3f, 1e-6f);
    EXPECT_NEAR(ov1.color_offset[1], -0.2f, 1e-6f);
    EXPECT_NEAR(ov1.color_offset[2], -0.1f, 1e-6f);

    // Single-frame dataset with eval_all must still activate its own override
    const std::vector<CameraFrameMeta> one_frame = {frames[1]};
    const EvalAppearanceOverride ov_single = interpolate_eval_appearance_override(
        0u, one_frame, {0u}, {+0.75f}, {0.1f, -0.05f, -0.05f});
    EXPECT_TRUE(ov_single.active);
    EXPECT_NEAR(ov_single.exposure_ev, +0.75f, 1e-6f);
    EXPECT_NEAR(ov_single.color_offset[0], 0.1f, 1e-6f);
  }

  // 2) evaluate_dataset_views_checked must propagate rasterize_forward failure instead of silent garbage
  {
    const auto root = std::filesystem::temp_directory_path() / "geosun_test_eval_raster_fail";
    std::error_code ec;
    std::filesystem::remove_all(root, ec);
    std::filesystem::create_directories(root, ec);

    constexpr int W = 16, H = 16;
    const auto img_path = root / "img0.jpg";
    {
      std::vector<uint8_t> rgb(size_t(W) * H * 3, 128u);
      tjhandle tj = tjInitCompress();
      ASSERT_NE(tj, nullptr);
      unsigned char* buf = nullptr;
      unsigned long sz = 0;
      ASSERT_EQ(tjCompress2(tj, rgb.data(), W, 0, H, TJPF_RGB, &buf, &sz, TJSAMP_444, 95, 0), 0);
      std::ofstream ofs(img_path, std::ios::binary);
      ofs.write(reinterpret_cast<const char*>(buf), static_cast<std::streamsize>(sz));
      tjFree(buf);
      tjDestroy(tj);
    }

    CameraFrameMeta bad_cam{};
    bad_cam.uid = 1;
    bad_cam.camera_id = 1;
    bad_cam.model_id = 99;  // Unsupported model_id -> rasterize_forward returns false
    bad_cam.width = W;
    bad_cam.height = H;
    bad_cam.fx = 16.0f;
    bad_cam.fy = 16.0f;
    bad_cam.cx = 8.0f;
    bad_cam.cy = 8.0f;
    bad_cam.image_path = path_to_utf8(img_path);

    std::vector<CameraFrameMeta> frames = {bad_cam};
    FramePrefetcher pf;
    PrefetcherOptions pf_opts{};
    pf_opts.resize_factor = 1;
    std::string pf_err;
    ASSERT_TRUE(pf.init(frames, {}, pf_opts, pf_err)) << pf_err;

    GaussianModel model;
    const std::vector<float> init_xyz = {0.0f, 0.0f, 2.0f};
    const std::vector<uint8_t> init_rgb = {128u, 128u, 128u};
    model.init_from_points(init_xyz, init_rgb, 0, 0.9f);

    DiffuseEvaluator eval;
    PhaseArena arena(size_t{32} << 20);
    EvalOptions opts{};
    opts.compute_geom_alpha = false;
    opts.compute_flip = false;
    opts.compute_perceptual = false;
    EvalSummary summary{};
    std::string eval_err;
    const bool ok = evaluate_dataset_views_checked(
        eval, pf, frames, {0u}, {0u}, model, nullptr,
        false, false, {}, {}, 0.25f, opts, arena, summary, eval_err, nullptr);
    EXPECT_FALSE(ok);
    EXPECT_FALSE(eval_err.empty());

    pf.close();
    std::filesystem::remove_all(root, ec);
  }
}

TEST(LossesAndPriorsTest, GeometryLossNormalizesByValidForegroundPixels) {
  // Compare an 8x8 all-Solid crop against a 16x16 frame whose center 8x8 is Solid and
  // outer 192 pixels are MaskBand::Ignore (simulating circular fisheye border).
  // Passing photo_loss.valid_count_dev() makes depth_loss and normal_loss invariant to Ignore borders.
  auto run_geom = [](int W, int H, int solid_w, int solid_h, bool pass_valid_count) -> std::pair<float, float> {
    const int hw = W * H;
    const float d_min = 0.5f, d_max = 10.5f;
    const uint16_t q_gt = static_cast<uint16_t>(std::lround((0.02f + 0.98f * ((4.0f - d_min) / (d_max - d_min))) * 65535.0f));
    // Octahedral encode of (0, 0, -1): px=0, py=0, pz=-1 -> folded rx=1, ry=1 -> qx=255, qy=255 -> 0xFFFF
    // Simpler: (0, 0, +1): px=0, py=0, pz=+1 -> qx = 128, qy = 128
    const uint16_t n_gt = static_cast<uint16_t>((128u << 8) | 128u);

    std::vector<uint8_t> mask(size_t(hw), static_cast<uint8_t>(MaskBand::Ignore));
    std::vector<float> rgb(size_t(3 * hw), 0.5f);
    std::vector<float> alpha(size_t(hw), 0.95f);
    std::vector<float> ed(size_t(hw), 0.95f * 4.5f);  // 4.5m vs 4.0m GT
    std::vector<float> med(size_t(hw), 4.5f);
    std::vector<float> dm2(size_t(hw), 0.95f * 4.5f * 4.5f);
    std::vector<float> ncam(size_t(3 * hw), 0.0f);
    std::vector<uint16_t> du16(size_t(hw), q_gt);
    std::vector<uint16_t> no16(size_t(hw), n_gt);

    const int ox = (W - solid_w) / 2;
    const int oy = (H - solid_h) / 2;
    for (int y = 0; y < H; ++y) {
      for (int x = 0; x < W; ++x) {
        const int idx = y * W + x;
        ncam[0 * hw + idx] = 0.6f;
        ncam[2 * hw + idx] = 0.8f;  // dot with (0,0,1) = 0.8 -> 1 - dot = 0.2
        if (x >= ox && x < ox + solid_w && y >= oy && y < oy + solid_h) {
          mask[size_t(idx)] = static_cast<uint8_t>(MaskBand::Solid);
        }
      }
    }

    GpuBuffer<uint8_t> d_mask;
    GpuBuffer<float> d_rgb, d_alpha, d_ed, d_med, d_dm2, d_ncam;
    GpuBuffer<uint16_t> d_du16, d_no16;
    GpuBuffer<float> d_vrgb, d_valpha, d_err, d_vdc, d_vdv, d_vmed, d_vdm2, d_vn;
    d_mask.upload(mask); d_rgb.upload(rgb); d_alpha.upload(alpha);
    d_ed.upload(ed); d_med.upload(med); d_dm2.upload(dm2); d_ncam.upload(ncam);
    d_du16.upload(du16); d_no16.upload(no16);
    d_vrgb.resize(size_t(3 * hw)); d_vrgb.zero();
    d_valpha.resize(size_t(hw)); d_valpha.zero();
    d_err.resize(size_t(hw)); d_err.zero();
    d_vdc.resize(size_t(hw)); d_vdv.resize(size_t(hw));
    d_vmed.resize(size_t(hw)); d_vdm2.resize(size_t(hw));
    d_vn.resize(size_t(3 * hw));

    PhotometricLossRunner photo;
    PhotometricLossConfig pcfg{};
    pcfg.use_mask = true; pcfg.crop_to_cropbox = false; pcfg.download_scalars = false;
    PhotometricLossInput pin{};
    pin.width = W; pin.height = H;
    pin.corrected_rgb = d_rgb.data(); pin.gt_rgb = d_rgb.data();
    pin.alpha = d_alpha.data(); pin.expected_depth = d_ed.data();
    pin.mask_band = d_mask.data(); pin.bg_is_image = false;
    PhotometricLossOutput pout{};
    pout.v_corrected_rgb = d_vrgb.data(); pout.v_alpha = d_valpha.data(); pout.pixel_error_map = d_err.data();
    photo.compute(pcfg, pin, pout);

    GeometryLossRunner geom;
    GeometryLossConfig gcfg{};
    gcfg.use_depth_loss = true; gcfg.depth_loss_weight = 2.0f;
    gcfg.use_normal_loss = true; gcfg.normal_loss_weight = 0.05f;
    gcfg.depth_distortion_weight = 0.0f;
    gcfg.use_mask = true; gcfg.download_scalars = true;
    GeometryLossInput gin{};
    gin.width = W; gin.height = H; gin.sup_width = W; gin.sup_height = H;
    gin.depth_min_m = d_min; gin.depth_max_m = d_max;
    gin.alpha = d_alpha.data(); gin.expected_depth = d_ed.data();
    gin.median_depth = d_med.data(); gin.depth_m2 = d_dm2.data();
    gin.normal_cam = d_ncam.data(); gin.roi_weight = photo.roi_weights_dev();
    gin.valid_count_dev = pass_valid_count ? photo.valid_count_dev() : nullptr;
    gin.mask_band = d_mask.data(); gin.depth_u16 = d_du16.data(); gin.normal_oct16 = d_no16.data();
    GeometryLossOutput gout{};
    gout.v_alpha = d_valpha.data(); gout.v_expected_depth_coupled = d_vdc.data();
    gout.v_expected_depth_value_only = d_vdv.data(); gout.v_median_depth = d_vmed.data();
    gout.v_depth_m2 = d_vdm2.data(); gout.v_normal_cam_value_only = d_vn.data();
    geom.compute(gcfg, gin, gout);
    return {gout.depth_loss, gout.normal_loss};
  };

  // Use 10x10 interior (6x6 non-deadzone interior inside 8x8 -> same interior count in both 10x10 and 16x16 with 8x8 Solid)
  // Note: boundary_deadzone checks 3x3 depth_u16 neighborhood (all valid in 16x16, edge-1 in 8x8),
  // so compare two 16x16 images with 8x8 Solid vs 16x16 Solid: both have zero boundary_deadzone on their Solid pixels!
  const auto [d_full, n_full] = run_geom(16, 16, 12, 12, true);
  const auto [d_pad, n_pad] = run_geom(16, 16, 8, 8, true);
  const auto [d_unnorm, n_unnorm] = run_geom(16, 16, 8, 8, false);
  EXPECT_GT(d_full, 1e-4f);
  EXPECT_GT(n_full, 1e-4f);
  EXPECT_NEAR(d_pad, d_full, 1e-4f);
  EXPECT_NEAR(n_pad, n_full, 1e-4f);
  // v1.2.4 metric deadband_huber always self-normalizes by sum(alpha * roi_w), so it is invariant even without valid_count_dev.
  EXPECT_NEAR(d_unnorm, d_pad, 1e-4f);
  EXPECT_LT(n_unnorm, 0.5f * n_pad);  // Normal loss still requires valid_count_dev to avoid 4x Ignore dilution.
}

TEST(AnchoredMrnfV2Test, ExchangeProtectsPrimaryLowTextureGrazingSurfaceOverBuriedRedundantSplats) {
  // At target_cap = 200 (all 200 active, past warmup & grace):
  //   0..49   : primary uniform-gray grazing floor splats (peak_blend=0.90, area=25 over 10 views => 2.5px,
  //             tiny marginal_sens=1e-4 because neighboring tiles match color & grazing T_fin~0).
  //   50..74  : buried/redundant overlapped splats (peak_blend=0.08, area=2 over 10 views => 0.2px,
  //             tiny marginal_sens=0.01).
  //   75..99  : small distant high-contrast tree/edge details (peak_blend=0.40, area=2 over 10 views => 0.2px,
  //             moderate marginal_sens=1.5 over 10 views => mean_sens=0.15; sqrt(0.15)=0.387 puts it in same
  //             [alpha*sqrt(px)] units as cov_score, protecting it over buried redundant splats!).
  //   100..189: high-detail keepers (peak_blend=0.90, area=30, sens=5.0).
  //   190..199: 10 split parents (err=1.0).
  // Expect: ALL 10 exchanged victims come from buried redundant group 50..74, ZERO from 0..49 or 75..99!
  const int N = 200;
  std::vector<float> h_means(N * 3, 0.0f);
  std::vector<float> h_quats(N * 4, 0.0f);
  std::vector<float> h_scales(N * 3, std::log(0.05f));
  std::vector<float> h_opac(N, 2.0f);
  std::vector<float> h_sh0(N * 3, 0.3f);
  std::vector<uint8_t> h_free(N, 0u);
  std::vector<float> h_err(N, 0.0f);
  std::vector<uint32_t> h_err_vc(N, 0u);
  std::vector<float> h_sens(N, 5.0f);
  std::vector<uint32_t> h_sens_vc(N, 10u);
  std::vector<float> h_w(N, 30.0f);
  std::vector<float> h_bp(N, 0.90f);
  std::vector<uint32_t> h_rc(N, 10u);

  for (int i = 0; i < N; ++i) {
    h_means[i * 3 + 0] = 2.0f + 0.02f * float(i);
    h_means[i * 3 + 2] = 3.0f;
    h_quats[i * 4 + 0] = 1.0f;
    if (i < 50) {
      h_bp[i] = 0.90f;
      h_w[i] = 25.0f;
      h_sens[i] = 1e-4f;
    } else if (i < 75) {
      h_bp[i] = 0.08f;
      h_w[i] = 2.0f;
      h_sens[i] = 0.01f;
    } else if (i < 100) {
      h_bp[i] = 0.40f;
      h_w[i] = 2.0f;
      h_sens[i] = 1.5f;
    } else if (i >= 190) {
      h_err[i] = 1.0f;
      h_err_vc[i] = 5u;
    }
  }

  GpuBuffer<float> dm, dq, ds, dop, dsh, derr, dsens, dw, dbp;
  GpuBuffer<uint32_t> derr_vc, dsens_vc, drc;
  GpuBuffer<uint8_t> dfree;
  dm.upload(h_means); dq.upload(h_quats); ds.upload(h_scales);
  dop.upload(h_opac); dsh.upload(h_sh0); dfree.upload(h_free);
  derr.upload(h_err); derr_vc.upload(h_err_vc);
  dsens.upload(h_sens); dsens_vc.upload(h_sens_vc);
  dw.upload(h_w); dbp.upload(h_bp); drc.upload(h_rc);

  MrnfController mrnf;
  mrnf.init(N, N, 260, {0.0f, 0.0f, 0.0f});

  MrnfModelBuffers mb{};
  mb.count = N; mb.num_sb_lobes = 0; mb.scene_scale = 10.0f;
  mb.means = dm.data(); mb.quats = dq.data(); mb.log_scales = ds.data();
  mb.logit_opacities = dop.data(); mb.sh0 = dsh.data(); mb.free_mask = dfree.data();
  mb.splat_error_accum = derr.data(); mb.error_view_count_accum = derr_vc.data();
  mb.marginal_sens_accum = dsens.data(); mb.sens_view_count_accum = dsens_vc.data();
  mb.splat_weight_accum = dw.data();
  mb.blend_peak_accum = dbp.data(); mb.rendered_count_accum = drc.data();

  MrnfConfig cfg{};
  cfg.max_cap = N;
  cfg.refine_every = 100;
  cfg.grow_until_iter = 27500;
  cfg.stop_refine = 28500;
  cfg.reclaim_step_cap = 0.10f;
  cfg.reclaim_max_fraction = 0.10f;
  cfg.opacity_decay = 0.0f;
  cfg.scale_decay = 0.0f;

  GpuBuffer<int> reset_slots;
  MrnfRefineStats st = mrnf.refine(2000, cfg, OrientedCropBox{}, mb, reset_slots);
  EXPECT_TRUE(st.at_cap);
  EXPECT_EQ(st.retired_dead_zone + st.exchanged_slots, 10);

  std::vector<int> h_resets;
  reset_slots.download(h_resets);
  int evicted_primary_floor = 0;
  int evicted_buried_redundant = 0;
  int evicted_fine_detail = 0;
  for (int s : h_resets) {
    if (s >= 0 && s < 50) ++evicted_primary_floor;
    if (s >= 50 && s < 75) ++evicted_buried_redundant;
    if (s >= 75 && s < 100) ++evicted_fine_detail;
  }
  EXPECT_EQ(evicted_primary_floor, 0);
  EXPECT_EQ(evicted_fine_detail, 0);
  EXPECT_EQ(evicted_buried_redundant, 10);
}

TEST(SplatRegularizerTest, SkyNullspaceShieldsAboveHorizonForegroundWithoutCropbox) {
  // Two sky-colored above-horizon splats without cropbox:
  //   splat 0: sits on an above-horizon foreground wall (frame_fg_weight == frame_blend_weight) -> shielded!
  //   splat 1: free-floating in open sky (frame_fg_weight == 0) -> penalized by sky_nullspace_reg!
  std::vector<float> h_m = {0.0f, 0.12f, 2.12f, 0.0f, 2.0f, 2.12f};
  std::vector<float> h_q = {1.0f, 0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f};
  std::vector<float> h_s(6, std::log(0.05f));
  std::vector<float> h_op = {0.0f, 0.0f};
  std::vector<float> h_sh(6, 0.0f);  // RGB = 0.5 matching neutral skybox SH0 = 0
  std::vector<float> h_fw = {500.0f, 500.0f};
  std::vector<float> h_fg = {500.0f, 0.0f};
  std::vector<float> h_sky(48, 0.0f);  // Constant 0.5 skybox color
  GpuBuffer<float> dm, dq, ds, dop, dsh, dfw, dfg, dsky, vop;
  dm.upload(h_m); dq.upload(h_q); ds.upload(h_s); dop.upload(h_op); dsh.upload(h_sh);
  dfw.upload(h_fw); dfg.upload(h_fg); dsky.upload(h_sky);
  vop.resize(2); vop.zero();

  SplatRegularizer reg;
  SplatRegularizerConfig rcfg{};
  rcfg.sky_nullspace_reg = 0.05f;
  rcfg.sky_sh_degree = 0;
  rcfg.opacity_reg = 0.0f; rcfg.scale_reg = 0.0f; rcfg.erank_reg = 0.0f; rcfg.dc_reg = 0.0f;
  rcfg.solid_flat_weight = 0.0f; rcfg.vis_opacity_entropy_weight = 0.0f; rcfg.sb_lobes = 0;
  rcfg.crop_to_cropbox = false;

  SplatRegularizerInput rin{};
  rin.iter = 2000; rin.count = 2; rin.image_pixels = 10000;
  rin.cam_pos[0] = -4.0f; rin.cam_pos[1] = 0.12f; rin.cam_pos[2] = 0.0f;
  rin.sky_up[0] = 0.0f; rin.sky_up[1] = 0.0f; rin.sky_up[2] = 1.0f;
  rin.cropbox.enabled = false;
  rin.means = dm.data(); rin.quats = dq.data(); rin.log_scales = ds.data();
  rin.logit_opacities = dop.data(); rin.sh0 = dsh.data();
  rin.frame_blend_weight = dfw.data();
  rin.frame_fg_weight = dfg.data();
  rin.sky_sh_coeffs_dev = dsky.data();

  SplatRegularizerGradOut rout{};
  rout.v_logit_opacities = vop.data();
  reg.accumulate(rcfg, rin, rout);

  std::vector<float> h_vop;
  vop.download(h_vop);
  EXPECT_FLOAT_EQ(h_vop[0], 0.0f);
  EXPECT_GT(h_vop[1], 1e-4f);
}

TEST(GpuBufferTelemetryTest, CapacityBytesTracksAllocationNotLogicalSize) {
  GpuBuffer<float> buf;
  EXPECT_EQ(buf.capacity_bytes(), 0u);
  buf.reserve(128);
  buf.resize(16);
  EXPECT_EQ(buf.bytes(), 16u * sizeof(float));
  EXPECT_EQ(buf.capacity_bytes(), 128u * sizeof(float));
  buf.clear();
  EXPECT_EQ(buf.bytes(), 0u);
  EXPECT_EQ(buf.capacity_bytes(), 128u * sizeof(float));
  buf.free();
  EXPECT_EQ(buf.capacity_bytes(), 0u);

  PinnedBuffer<uint16_t> pinned;
  EXPECT_EQ(pinned.capacity_bytes(), 0u);
  pinned.reserve(64);
  pinned.resize(8);
  EXPECT_EQ(pinned.bytes(), 8u * sizeof(uint16_t));
  EXPECT_EQ(pinned.capacity_bytes(), 64u * sizeof(uint16_t));
  pinned.free();
  EXPECT_EQ(pinned.capacity_bytes(), 0u);
}

TEST(TrainerTelemetryTest, MemoryBreakdownAndNonBlockingStepTiming) {
  constexpr int W = 32;
  constexpr int H = 32;

  CameraFrameMeta cam{};
  cam.uid = 1;
  cam.image_id = 1;
  cam.camera_id = 1;
  cam.model_id = 1;  // Pinhole
  cam.width = W;
  cam.height = H;
  cam.fx = 40.0f;
  cam.fy = 40.0f;
  cam.cx = 16.0f;
  cam.cy = 16.0f;
  cam.R_w2c[0] = 1.0f;
  cam.R_w2c[4] = 1.0f;
  cam.R_w2c[8] = 1.0f;
  cam.t_w2c[0] = 0.0f;
  cam.t_w2c[1] = 0.0f;
  cam.t_w2c[2] = 0.0f;
  cam.image_path = "frame_0000.jpg";

  std::vector<float> xyz;
  std::vector<uint8_t> rgb;
  for (int iy = 0; iy < 8; ++iy) {
    for (int ix = 0; ix < 8; ++ix) {
      xyz.push_back(-0.4f + 0.11f * float(ix));
      xyz.push_back(-0.4f + 0.11f * float(iy));
      xyz.push_back(2.5f + 0.02f * float((ix + iy) % 4));
      rgb.push_back(uint8_t(60 + ix * 20));
      rgb.push_back(uint8_t(80 + iy * 18));
      rgb.push_back(uint8_t(120));
    }
  }

  GaussianModel init_model;
  init_model.init_from_points(xyz, rgb, /*sb_lobes_per_splat=*/2, /*init_opacity=*/0.5f);

  TrainConfig cfg{};
  cfg.iterations = 15;
  cfg.max_cap = 1000;
  cfg.refine_every = 5;
  cfg.stop_refine = 15;
  cfg.grow_until_iter = 15;
  cfg.morton_reorder_interval = 10;
  cfg.use_mask = false;
  cfg.use_depth_loss = false;
  cfg.use_normal_loss = false;
  cfg.use_skybox = false;
  cfg.crop_to_cropbox = false;

  OrientedCropBox cropbox{};
  cropbox.enabled = false;

  Trainer trainer;
  auto init_st = trainer.init(cfg, cropbox, {cam}, std::move(init_model), /*locked_closed_black=*/true);
  ASSERT_TRUE(init_st.has_value()) << init_st.error();
  EXPECT_FALSE(trainer.is_roi_cropped());
  EXPECT_FALSE(trainer.has_perceptual_weights());

  GpuBuffer<float> d_rgb;
  d_rgb.upload(std::vector<float>(size_t(3 * W * H), 0.5f));
  FrameBatchGpu batch{};
  batch.uid = 1;
  batch.camera_id = 1;
  batch.width = W;
  batch.height = H;
  batch.rgb_chw = d_rgb.data();

  for (int it = 0; it < cfg.iterations; ++it) {
    auto res = trainer.step_frame(it, 0u, batch);
    ASSERT_TRUE(res.has_value()) << "iter=" << it << " err=" << res.error();
  }
  trainer.flush_pending_profile();

  const TrainerMemoryBreakdown mem = trainer.memory_breakdown();
  EXPECT_GT(mem.model_bytes, 0u);
  EXPECT_GT(mem.optimizer_bytes, 0u);
  EXPECT_GT(mem.grad_density_bytes, 0u);
  EXPECT_GT(mem.frame_app_bytes, 0u);
  EXPECT_GT(mem.splat_count, 0);
  EXPECT_GE(mem.splat_capacity, mem.splat_count);

  const StepTimingBreakdown timing = trainer.step_timing();
  EXPECT_TRUE(timing.valid);
  EXPECT_GE(timing.sample_count, 1);
  EXPECT_GT(timing.gpu_step_total_ms, 0.0f);
  EXPECT_TRUE(std::isfinite(timing.raster_fwd_ms) && timing.raster_fwd_ms >= 0.0f);
  EXPECT_TRUE(std::isfinite(timing.app_fwd_ms) && timing.app_fwd_ms >= 0.0f);
  EXPECT_TRUE(std::isfinite(timing.losses_ms) && timing.losses_ms >= 0.0f);
  EXPECT_TRUE(std::isfinite(timing.app_bwd_ms) && timing.app_bwd_ms >= 0.0f);
  EXPECT_TRUE(std::isfinite(timing.raster_bwd_ms) && timing.raster_bwd_ms >= 0.0f);
  EXPECT_TRUE(std::isfinite(timing.opt_reg_ms) && timing.opt_reg_ms >= 0.0f);
  EXPECT_GE(timing.mrnf_count, 1);
  EXPECT_TRUE(std::isfinite(timing.last_mrnf_ms) && timing.last_mrnf_ms >= 0.0f);
  EXPECT_GE(timing.morton_count, 1);
  EXPECT_TRUE(std::isfinite(timing.last_morton_ms) && timing.last_morton_ms >= 0.0f);
}

TEST(LossesAndPriorsTest, GeometryLossFeedsDeadzonedSolidDefectsIntoPixelErrorMap) {
  const int W = 16, H = 16;
  const int hw = W * H;
  const float d_min = 0.5f, d_max = 10.0f;
  const float d_gt = 1.5f;

  // Initialize every pixel to accurate depth (1.5 m) and accurate normal (0, 0, -1).
  std::vector<float> h_alpha(hw, 0.95f);
  std::vector<float> h_ed(hw, d_gt * 0.95f);
  std::vector<float> h_ncam(3 * hw, 0.0f);
  for (int i = 0; i < hw; ++i) {
    h_ncam[2 * hw + i] = -1.0f;
  }
  std::vector<float> h_roi(hw, 1.0f);
  std::vector<uint8_t> h_mask(hw, uint8_t(MaskBand::Solid));
  std::vector<uint16_t> h_du16(hw, encode_depth_u16(d_gt, d_min, d_max));
  std::vector<uint16_t> h_noct(hw, encode_oct16_normal(0.0f, 0.0f, -1.0f));

  // Pixel A (4, 4): accurate Solid interior within deadband (5 deg normal err, +1 cm depth err)
  const int pix_ok = 4 * W + 4;
  h_ed[pix_ok] = (d_gt + 0.01f) * 0.95f;
  h_ncam[0 * hw + pix_ok] = std::sin(5.0f * 3.14159265f / 180.0f);
  h_ncam[2 * hw + pix_ok] = -std::cos(5.0f * 3.14159265f / 180.0f);

  // Pixel B (4, 8): Solid interior with 60 deg normal error, accurate depth
  const int pix_bad_n = 4 * W + 8;
  h_ncam[0 * hw + pix_bad_n] = std::sin(60.0f * 3.14159265f / 180.0f);
  h_ncam[2 * hw + pix_bad_n] = -std::cos(60.0f * 3.14159265f / 180.0f);

  // Pixel C (8, 4): Solid interior with +6 cm recessed depth dent, accurate normal
  const int pix_dent = 8 * W + 4;
  h_ed[pix_dent] = (d_gt + 0.06f) * 0.95f;

  // Pixel D (8, 8): Transition pixel with 60 deg normal error + 6 cm dent
  const int pix_trans = 8 * W + 8;
  h_mask[pix_trans] = uint8_t(MaskBand::Transition);
  h_ed[pix_trans] = (d_gt + 0.06f) * 0.95f;
  h_ncam[0 * hw + pix_trans] = std::sin(60.0f * 3.14159265f / 180.0f);
  h_ncam[2 * hw + pix_trans] = -std::cos(60.0f * 3.14159265f / 180.0f);

  // Pixel E (4, 12): Ignore; Pixel F (8, 12): Sky (both with bad normal/dent)
  const int pix_ign = 4 * W + 12;
  h_mask[pix_ign] = uint8_t(MaskBand::Ignore);
  h_ed[pix_ign] = (d_gt + 0.08f) * 0.95f;
  h_ncam[0 * hw + pix_ign] = 1.0f;
  h_ncam[2 * hw + pix_ign] = 0.0f;

  const int pix_sky = 8 * W + 12;
  h_mask[pix_sky] = uint8_t(MaskBand::Sky);
  h_ed[pix_sky] = (d_gt + 0.08f) * 0.95f;
  h_ncam[0 * hw + pix_sky] = 1.0f;
  h_ncam[2 * hw + pix_sky] = 0.0f;

  // Pixel G (12, 8): Solid depth-discontinuity boundary pixel (neighbor at 12, 9 jumps to 3.5 m);
  // normal matches GT, depth has +8cm dent -> depth error skipped by sparse jump filter!
  const int pix_edge = 12 * W + 8;
  h_du16[12 * W + 9] = encode_depth_u16(3.5f, d_min, d_max);
  h_ed[pix_edge] = (d_gt + 0.08f) * 0.95f;

  // Pixel H (12, 4): LAS depth hole (depth_u16 == 0) with 60 deg normal error -> decoupled normal error MUST fire!
  const int pix_hole_bad_n = 12 * W + 4;
  h_du16[pix_hole_bad_n] = 0u;
  h_ncam[0 * hw + pix_hole_bad_n] = std::sin(60.0f * 3.14159265f / 180.0f);
  h_ncam[2 * hw + pix_hole_bad_n] = -std::cos(60.0f * 3.14159265f / 180.0f);

  GpuBuffer<float> d_alpha, d_ed, d_ncam, d_roi, d_err, d_vn;
  GpuBuffer<uint8_t> d_mask;
  GpuBuffer<uint16_t> d_du16, d_noct;
  d_alpha.upload(h_alpha);
  d_ed.upload(h_ed);
  d_ncam.upload(h_ncam);
  d_roi.upload(h_roi);
  d_mask.upload(h_mask);
  d_du16.upload(h_du16);
  d_noct.upload(h_noct);
  d_vn.resize(size_t(3 * hw));

  constexpr float kBasePhotoErr = 0.004f;
  d_err.upload(std::vector<float>(hw, kBasePhotoErr));

  GeometryLossConfig cfg{};
  EXPECT_FLOAT_EQ(cfg.normal_error_map_weight, 0.0f);  // Off by default to avoid noisy normals splitting flat walls
  cfg.normal_error_map_weight = 0.06f;  // Explicitly enable to verify deadband & mask gating when configured
  cfg.use_depth_loss = true;
  cfg.depth_loss_weight = 2.0f;
  cfg.use_normal_loss = true;
  cfg.normal_loss_weight = 0.015f;
  cfg.depth_distortion_weight = 0.0f;
  cfg.normal_start_iter = 100;
  cfg.total_iterations = 1000;
  cfg.use_mask = true;

  GeometryLossInput in{};
  in.iter = 200;
  in.width = W;
  in.height = H;
  in.sup_width = W;
  in.sup_height = H;
  in.depth_min_m = d_min;
  in.depth_max_m = d_max;
  in.alpha = d_alpha.data();
  in.expected_depth = d_ed.data();
  in.normal_cam = d_ncam.data();
  in.roi_weight = d_roi.data();
  in.mask_band = d_mask.data();
  in.depth_u16 = d_du16.data();
  in.normal_oct16 = d_noct.data();

  GeometryLossOutput out{};
  out.v_normal_cam_value_only = d_vn.data();
  out.pixel_error_map = d_err.data();

  GeometryLossRunner runner;
  runner.compute(cfg, in, out);

  std::vector<float> err_after, g_vn;
  d_err.download(err_after);
  d_vn.download(g_vn);

  // Deadband & mask gating assertions
  EXPECT_FLOAT_EQ(err_after[pix_ok], kBasePhotoErr);
  EXPECT_GT(err_after[pix_bad_n], kBasePhotoErr + 0.02f);
  EXPECT_FLOAT_EQ(err_after[pix_dent], kBasePhotoErr);  // Depth error no longer injects into MRNF error map
  EXPECT_FLOAT_EQ(err_after[pix_trans], kBasePhotoErr);
  EXPECT_FLOAT_EQ(err_after[pix_ign], kBasePhotoErr);
  EXPECT_FLOAT_EQ(err_after[pix_sky], kBasePhotoErr);
  EXPECT_FLOAT_EQ(err_after[pix_edge], kBasePhotoErr);
  EXPECT_GT(err_after[pix_hole_bad_n], kBasePhotoErr + 0.02f);

  // Transition normal gradient is attenuated by transition_normal_scale (0.15x) relative to Solid
  const float g_solid = std::abs(g_vn[0 * hw + pix_bad_n]);
  const float g_trans = std::abs(g_vn[0 * hw + pix_trans]);
  EXPECT_GT(g_solid, 1e-6f);
  EXPECT_NEAR(g_trans, cfg.transition_normal_scale * g_solid, 1e-6f);

  // Before normal_start_iter, no geometry error is added to pixel_error_map
  d_err.upload(std::vector<float>(hw, kBasePhotoErr));
  in.iter = 50;
  runner.compute(cfg, in, out);
  d_err.download(err_after);
  EXPECT_FLOAT_EQ(err_after[pix_bad_n], kBasePhotoErr);
  EXPECT_FLOAT_EQ(err_after[pix_dent], kBasePhotoErr);
}

TEST(SplatRegularizerTest, UniversalSolidFlattening) {
  constexpr int N = 6;
  std::vector<float> means = {
      0.10f, 0.10f, 1.00f,  // 0: opaque Solid bloated sphere -> shrinks ONLY s_min = axis 0
      0.20f, 0.10f, 1.00f,  // 1: opaque Solid already-flat disc (s_min=5mm <= 0.20*30mm=6mm -> 0)
      0.30f, 0.10f, 1.00f,  // 2: opaque Solid tiny <1.5mm sphere -> 0
      0.40f, 0.10f, 1.00f,  // 3: Transition foliage sphere (trans_frac=0.6 -> 0)
      0.50f, 0.10f, 1.00f,  // 4: pure Sky floater (frame_fg_weight=0 -> 0)
      0.60f, 0.10f, 1.00f   // 5: low-opacity Solid sphere (op=0.15 < 0.25 -> 0)
  };
  std::vector<float> quats(N * 4, 0.0f);
  for (int i = 0; i < N; ++i) quats[i * 4 + 0] = 1.0f;
  std::vector<float> scales = {
      std::log(0.025f), std::log(0.030f), std::log(0.032f),
      std::log(0.005f), std::log(0.030f), std::log(0.035f),
      std::log(0.0012f), std::log(0.0013f), std::log(0.0014f),
      std::log(0.025f), std::log(0.030f), std::log(0.032f),
      std::log(0.025f), std::log(0.030f), std::log(0.032f),
      std::log(0.025f), std::log(0.030f), std::log(0.032f)};
  const float lop_solid = std::log(0.90f / 0.10f);
  const float lop_low = std::log(0.15f / 0.85f);
  std::vector<float> opacs = {lop_solid, lop_solid, lop_solid, lop_solid, lop_solid, lop_low};
  std::vector<float> sh0(N * 3, 0.0f);
  std::vector<float> trans_ema = {0.0f, 0.0f, 0.0f, 0.6f, 0.0f, 0.0f};
  std::vector<float> frame_tw = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
  std::vector<float> frame_fg = {10.0f, 10.0f, 10.0f, 10.0f, 0.0f, 10.0f};

  GpuBuffer<float> dm, dq, ds, dop, dsh, dtema, dftw, dffg, vs, vq;
  dm.upload(means); dq.upload(quats); ds.upload(scales); dop.upload(opacs); dsh.upload(sh0);
  dtema.upload(trans_ema); dftw.upload(frame_tw); dffg.upload(frame_fg);
  vs.resize(N * 3); vq.resize(N * 4);

  SplatRegularizer reg;
  auto run_reg = [&](float flat_w, int start_iter, std::vector<float>& out_vs, float& out_geom_loss) {
    vs.zero();
    vq.zero();
    SplatRegularizerConfig rcfg{};
    rcfg.opacity_reg = 0.0f;
    rcfg.scale_reg = 0.0f;
    rcfg.erank_reg = 0.0f;
    rcfg.dc_reg = 0.0f;
    rcfg.sb_lobes = 0;
    rcfg.crop_to_cropbox = false;
    rcfg.vis_opacity_entropy_weight = 0.0f;
    rcfg.solid_flat_weight = flat_w;
    rcfg.solid_flat_start_iter = start_iter;
    rcfg.solid_flat_ramp_iters = 0;

    SplatRegularizerInput rin{};
    rin.iter = 500;
    rin.count = N;
    rin.image_pixels = 10000;
    rin.cam_pos[2] = 2.0f;
    rin.means = dm.data();
    rin.quats = dq.data();
    rin.log_scales = ds.data();
    rin.logit_opacities = dop.data();
    rin.sh0 = dsh.data();
    rin.trans_frac_ema = dtema.data();
    rin.frame_transition_weight = dftw.data();
    rin.frame_fg_weight = dffg.data();

    SplatRegularizerGradOut rout{};
    rout.v_log_scales = vs.data();
    rout.v_quats = vq.data();
    reg.accumulate(rcfg, rin, rout);
    vs.download(out_vs);
    out_geom_loss = rout.geom_reg_loss;
  };

  std::vector<float> vs_on, vs_early;
  float loss_on = 0.0f, loss_early = 0.0f;
  run_reg(0.6f, 0, vs_on, loss_on);
  run_reg(0.6f, 600, vs_early, loss_early);

  // Before solid_flat_start_iter (iter 500 < 600), Splat 0 receives zero flattening
  EXPECT_FLOAT_EQ(vs_early[0 * 3 + 0], 0.0f);

  // Splat 0: positive shrinkage gradient ONLY on k_min = axis 0; tangent axes 1 & 2 strictly 0!
  EXPECT_GT(vs_on[0 * 3 + 0], 1e-6f);
  EXPECT_FLOAT_EQ(vs_on[0 * 3 + 1], 0.0f);
  EXPECT_FLOAT_EQ(vs_on[0 * 3 + 2], 0.0f);

  // Central finite-difference check on Splat 0 log_scale[0]
  const float eps = 1e-3f;
  const float orig_ls0 = scales[0];
  float lp = 0.0f, lm = 0.0f;
  std::vector<float> tmp_vs;
  float p_val = orig_ls0 + eps, m_val = orig_ls0 - eps;
  GSPLAT_CUDA_CHECK(cudaMemcpy(ds.data(), &p_val, sizeof(float), cudaMemcpyHostToDevice));
  run_reg(0.6f, 0, tmp_vs, lp);
  GSPLAT_CUDA_CHECK(cudaMemcpy(ds.data(), &m_val, sizeof(float), cudaMemcpyHostToDevice));
  run_reg(0.6f, 0, tmp_vs, lm);
  GSPLAT_CUDA_CHECK(cudaMemcpy(ds.data(), &orig_ls0, sizeof(float), cudaMemcpyHostToDevice));
  const float fd = (lp - lm) / (2.0f * eps);
  EXPECT_NEAR(vs_on[0 * 3 + 0], fd, std::max(1e-6f, 2e-2f * std::abs(fd)));

  // Splats 1..5: strictly exempt (0 gradient on all 3 axes)
  for (int i = 1; i < N; ++i) {
    for (int k = 0; k < 3; ++k) {
      EXPECT_FLOAT_EQ(vs_on[i * 3 + k], 0.0f) << "splat=" << i << " axis=" << k;
    }
  }
}

TEST(SplatRegularizerTest, OneSidedVisOpacityEntropyAndSkyIsolation) {
  constexpr int N = 6;
  std::vector<float> means = {
      0.0f, 0.0f, 2.0f,   // 0: Solid opaque active (op = 0.70 >= 0.30 -> 0 entropy)
      0.2f, 0.0f, 2.0f,   // 1: Solid above pivot (op = 0.35 >= 0.30 -> 0 entropy, NO upward lock!)
      0.4f, 0.0f, 2.0f,   // 2: Solid hazy small area (op = 0.15 < 0.30, fg_w = 5.0 -> >0 downward push)
      0.6f, 0.0f, 2.0f,   // 3: Solid hazy large area (op = 0.15 < 0.30, fg_w = 50.0 -> superlinear area boost)
      0.8f, 0.0f, 2.0f,   // 4: Transition hazy (op = 0.15, fg_w = 50.0, trans = 0.8 -> g_solid = 0 -> 0)
      1.0f, 0.0f, 2.0f};  // 5: Pure Sky floater (op = 0.15, fg_w = 0.0, trans = 0 -> !fg_present -> 0)
  std::vector<float> quats(N * 4, 0.0f);
  for (int i = 0; i < N; ++i) quats[i * 4 + 0] = 1.0f;
  std::vector<float> scales(N * 3, std::log(0.05f));
  const float lop_70 = std::log(0.70f / 0.30f);
  const float lop_35 = std::log(0.35f / 0.65f);
  const float lop_15 = std::log(0.15f / 0.85f);
  std::vector<float> opacs = {lop_70, lop_35, lop_15, lop_15, lop_15, lop_15};
  std::vector<float> sh0(N * 3, 0.0f);
  std::vector<float> trans_ema = {0.0f, 0.0f, 0.0f, 0.0f, 0.8f, 0.0f};
  std::vector<float> frame_fg = {50.0f, 50.0f, 5.0f, 50.0f, 50.0f, 0.0f};

  GpuBuffer<float> dm, dq, ds, dop, dsh, dtema, dffg, vop;
  dm.upload(means); dq.upload(quats); ds.upload(scales); dop.upload(opacs);
  dsh.upload(sh0); dtema.upload(trans_ema); dffg.upload(frame_fg);
  vop.resize(N);

  SplatRegularizer reg;
  auto run_op = [&](float op_reg, float ent_w, std::vector<float>& out_vop, float& out_loss) {
    vop.zero();
    SplatRegularizerConfig rcfg{};
    rcfg.opacity_reg = op_reg;
    rcfg.vis_opacity_entropy_weight = ent_w;
    rcfg.vis_opacity_entropy_start_iter = 0;
    rcfg.vis_opacity_entropy_ramp_iters = 0;
    rcfg.solid_flat_weight = 0.0f;
    rcfg.scale_reg = 0.0f;
    rcfg.erank_reg = 0.0f;
    rcfg.dc_reg = 0.0f;
    rcfg.sb_lobes = 0;
    rcfg.crop_to_cropbox = false;

    SplatRegularizerInput rin{};
    rin.iter = 500;
    rin.count = N;
    rin.image_pixels = 10000;
    rin.means = dm.data();
    rin.quats = dq.data();
    rin.log_scales = ds.data();
    rin.logit_opacities = dop.data();
    rin.sh0 = dsh.data();
    rin.trans_frac_ema = dtema.data();
    rin.frame_fg_weight = dffg.data();

    SplatRegularizerGradOut rout{};
    rout.v_logit_opacities = vop.data();
    reg.accumulate(rcfg, rin, rout);
    vop.download(out_vop);
    out_loss = rout.geom_reg_loss;
  };

  // 1) Pure opacity_reg: Solid op=0.70 gets gentle 0.08x floor; Transition/Sky hazy splats get full penalty.
  std::vector<float> vop_reg;
  float loss_reg = 0.0f;
  run_op(0.04f, 0.0f, vop_reg, loss_reg);
  EXPECT_GT(vop_reg[0], 0.0f);
  EXPECT_GT(vop_reg[2], 1e-4f);
  EXPECT_FLOAT_EQ(vop_reg[5], vop_reg[4]);  // Pure Sky floater receives full opacity_reg!

  // 2) One-sided vis_opacity_entropy:
  //    - op = 0.70 and op = 0.35 (>= 0.30 pivot): EXACT 0.0f (zero upward lock!)
  //    - op = 0.15 small area (fg_w=5): >0 downward push
  //    - op = 0.15 large area (fg_w=50, 10x vis_w): strictly > 100x small area due to vis_area * area_boost!
  //    - Transition (g_solid=0) and pure Sky (!fg_present): EXACT 0.0f!
  std::vector<float> vop_ent;
  float loss_ent = 0.0f;
  run_op(0.0f, 0.90f, vop_ent, loss_ent);
  EXPECT_FLOAT_EQ(vop_ent[0], 0.0f);
  EXPECT_FLOAT_EQ(vop_ent[1], 0.0f);
  EXPECT_GT(vop_ent[2], 1e-6f);
  EXPECT_GT(vop_ent[3], 100.0f * vop_ent[2]);
  EXPECT_FLOAT_EQ(vop_ent[4], 0.0f);
  EXPECT_FLOAT_EQ(vop_ent[5], 0.0f);
  EXPECT_GT(loss_ent, 0.0f);
}

TEST(AnchoredMrnfV2Test, Phase5SolidReliefAndSkyIsolation) {
  // 3 active splats after Phase 5 opacity decay:
  //   0: Solid opaque (op = 0.75, tr_tot = 10, tr_w = 0) -> relief_eff = 0 -> zero opacity decay!
  //   1: Solid hazy   (op = 0.30, tr_tot = 10, tr_w = 0) -> relief_eff = 1 -> full opacity decay!
  //   2: Pure Sky floater (op = 0.75, tr_tot = 0, tr_w = 0) -> fg_present = false -> non-zero decay!
  constexpr int N = 3;
  std::vector<float> h_means = {0.0f, 0.0f, 3.0f,  0.5f, 0.0f, 3.0f,  1.0f, 0.0f, 3.0f};
  std::vector<float> h_quats = {1, 0, 0, 0,  1, 0, 0, 0,  1, 0, 0, 0};
  std::vector<float> h_scales(N * 3, std::log(0.05f));
  const float lop_75 = std::log(0.75f / 0.25f);
  const float lop_30 = std::log(0.30f / 0.70f);
  std::vector<float> h_opac = {lop_75, lop_30, lop_75};
  std::vector<float> h_sh0(N * 3, 0.3f);
  std::vector<uint8_t> h_free(N, 0u);
  std::vector<float> h_err(N, 0.0f);
  std::vector<float> h_w(N, 10.0f);
  std::vector<float> h_bp = {0.90f, 0.90f, 0.90f};  // High peak so relief_non_solid = 0.15 > 0
  std::vector<uint32_t> h_rc(N, 10u);
  std::vector<float> h_tr_w = {0.0f, 0.0f, 0.0f};
  std::vector<float> h_tr_tot = {10.0f, 10.0f, 0.0f};

  GpuBuffer<float> dm, dq, ds, dop, dsh, derr, dw, dbp, dtrw, dtrtot;
  GpuBuffer<uint8_t> dfree;
  GpuBuffer<uint32_t> drc;
  dm.upload(h_means); dq.upload(h_quats); ds.upload(h_scales);
  dop.upload(h_opac); dsh.upload(h_sh0); dfree.upload(h_free);
  derr.upload(h_err); dw.upload(h_w); dbp.upload(h_bp); drc.upload(h_rc);
  dtrw.upload(h_tr_w); dtrtot.upload(h_tr_tot);

  MrnfController mrnf;
  mrnf.init(N, N, 100, {0.0f, 0.0f, 0.0f});

  MrnfModelBuffers mb{};
  mb.count = N; mb.num_sb_lobes = 0; mb.scene_scale = 5.0f;
  mb.means = dm.data(); mb.quats = dq.data(); mb.log_scales = ds.data();
  mb.logit_opacities = dop.data(); mb.sh0 = dsh.data(); mb.free_mask = dfree.data();
  mb.splat_error_accum = derr.data(); mb.splat_weight_accum = dw.data();
  mb.blend_peak_accum = dbp.data(); mb.rendered_count_accum = drc.data();
  mb.transition_weight_accum = dtrw.data();
  mb.transition_total_weight_accum = dtrtot.data();

  MrnfConfig cfg{};
  cfg.max_cap = N;
  cfg.refine_every = 100;
  cfg.grow_until_iter = 27500;
  cfg.stop_refine = 28500;
  cfg.max_grow_per_step = 0;
  cfg.reclaim_step_cap = 0.0f;
  cfg.opacity_decay = 0.05f;
  cfg.scale_decay = 0.0f;

  GpuBuffer<int> reset_slots;
  mrnf.refine(2000, cfg, OrientedCropBox{}, mb, reset_slots);

  std::vector<float> out_op;
  dop.download(out_op);
  const float op0 = 1.0f / (1.0f + std::exp(-out_op[0]));
  const float op1 = 1.0f / (1.0f + std::exp(-out_op[1]));
  const float op2 = 1.0f / (1.0f + std::exp(-out_op[2]));

  const float t_rem = 1.0f - 2000.0f / float(cfg.total_iterations);
  // v1.2.4 uniform opacity decay: ALL regular-sized rendered splats (Solid opaque, Solid hazy, and Sky)
  // take full opacity_decay * t_rem so opaque dirty clumps cannot hide behind a Solid relief shield!
  EXPECT_NEAR(op0, 0.75f - 0.05f * t_rem, 1e-4f);
  EXPECT_NEAR(op1, 0.30f - 0.05f * t_rem, 1e-4f);
  EXPECT_NEAR(op2, 0.75f - 0.05f * t_rem, 1e-4f);
}

TEST(AnchoredMrnfV2Test, FinalCleanupUnconditionalGhostCapsulesAndPolishClip) {
  const int N = 4;
  // 0: healthy keeper far from camera (x=5)
  // 1: low-opacity ghost (op=0.02, renders=0, age=0) -> unconditionally pruned in FinalCleanup!
  // 2: mid-air floater near camera (x=0.02) -> pruned by capsule in FinalCleanup!
  // 3: oversized screen-share splat (x=6, share=0.20 > 0.08) -> clipped in PolishClip!
  std::vector<float> h_means = {
      5.0f, 0.0f, 0.0f,
      5.5f, 0.0f, 0.0f,
      0.02f, 0.0f, 0.0f,
      6.0f, 0.0f, 0.0f};
  std::vector<float> h_quats = {
      1, 0, 0, 0,  1, 0, 0, 0,  1, 0, 0, 0,  1, 0, 0, 0};
  const float ls0 = std::log(0.10f);
  std::vector<float> h_scales(N * 3, ls0);
  std::vector<float> h_opac = {2.0f, std::log(0.02f / 0.98f), 2.0f, 2.0f};
  std::vector<float> h_sh0(N * 3, 0.2f);
  std::vector<uint8_t> h_free(N, 0u);
  std::vector<float> h_share = {0.02f, 0.02f, 0.02f, 0.20f};

  GpuBuffer<float> dm, dq, ds, dop, dsh, dshare;
  GpuBuffer<uint8_t> dfree;
  dm.upload(h_means); dq.upload(h_quats); ds.upload(h_scales);
  dop.upload(h_opac); dsh.upload(h_sh0); dfree.upload(h_free); dshare.upload(h_share);

  MrnfController mrnf;
  mrnf.init(N, N, 50, {0.0f, 0.0f, 0.0f}, nullptr, 0.15f);

  MrnfModelBuffers mb{};
  mb.count = N; mb.num_sb_lobes = 0; mb.scene_scale = 20.0f;
  mb.means = dm.data(); mb.quats = dq.data(); mb.log_scales = ds.data();
  mb.logit_opacities = dop.data(); mb.sh0 = dsh.data(); mb.free_mask = dfree.data();
  mb.max_screen_share_accum = dshare.data();

  MrnfConfig cfg{};
  cfg.max_cap = N;
  cfg.max_screen_share = 0.08f;
  cfg.camera_capsule_radius_m = 0.0f;

  GpuBuffer<int> rslots;
  // 1) PolishClip shrinks splat 3's scale without pruning anything
  mrnf.refine(29000, cfg, OrientedCropBox{}, mb, rslots, nullptr, MrnfRefineMode::PolishClip);
  std::vector<float> s_after_clip;
  ds.download(s_after_clip);
  EXPECT_LT(s_after_clip[3 * 3 + 0], ls0 - 0.1f);
  EXPECT_FLOAT_EQ(s_after_clip[0 * 3 + 0], ls0);

  // 2) FinalCleanup prunes splat 1 (unconditional op<0.04) and splat 2 (capsule)
  MrnfRefineStats st = mrnf.refine(29999, cfg, OrientedCropBox{}, mb, rslots, nullptr, MrnfRefineMode::FinalCleanup);
  EXPECT_EQ(st.pruned_ghost, 1);
  EXPECT_EQ(st.pruned_capsule, 1);
  EXPECT_EQ(st.active_count, 2);
}

// ============================================================================
// Anchored-SSI GeometryLossRunner Unit Tests
// ============================================================================
TEST(AnchoredSsiDepthTest, DepthAnchorFitRecoversAffineAndRejectsOutliers) {
  // 1) Clean inverse-depth affine relation + 25% gross outliers -> recovers (a, b) within 1%
  constexpr float kTrueA = 1.15f;
  constexpr float kTrueB = -0.025f;
  std::vector<std::pair<float, float>> pairs;
  pairs.reserve(200);
  constexpr float kFloorApprox = 0.15f;
  for (int i = 0; i < 150; ++i) {
    const float zp = 1.0f + 7.0f * (float(i) / 149.0f);
    const float qp = 1.0f / (zp + kFloorApprox);
    const float qa = kTrueA * qp + kTrueB;
    const float za = (1.0f / qa) - kFloorApprox;
    pairs.emplace_back(zp, za);
  }
  for (int i = 0; i < 50; ++i) {
    const float zp = 1.2f + 5.0f * (float(i) / 49.0f);
    const float za = (i % 2 == 0) ? (zp * 3.5f) : (zp * 0.25f);
    pairs.emplace_back(zp, za);
  }
  std::vector<float> z_all;
  for (const auto& kv : pairs) z_all.push_back(kv.second);
  std::nth_element(z_all.begin(), z_all.begin() + z_all.size() / 2, z_all.end());
  const float actual_floor = std::max(0.05f, 0.05f * z_all[z_all.size() / 2]);
  pairs.clear();
  for (int i = 0; i < 150; ++i) {
    const float zp = 1.0f + 7.0f * (float(i) / 149.0f);
    const float qp = 1.0f / (zp + actual_floor);
    const float qa = kTrueA * qp + kTrueB;
    const float za = (1.0f / qa) - actual_floor;
    pairs.emplace_back(zp, za);
  }
  for (int i = 0; i < 50; ++i) {
    const float zp = 1.2f + 5.0f * (float(i) / 49.0f);
    const float za = (i % 2 == 0) ? (zp * 3.5f) : (zp * 0.25f);
    pairs.emplace_back(zp, za);
  }

  const DepthAnchor fit = fit_depth_anchor_from_samples(pairs, 64);
  EXPECT_TRUE(fit.valid);
  EXPECT_NEAR(fit.a, kTrueA, 0.01f * kTrueA);
  EXPECT_NEAR(fit.b, kTrueB, 0.005f);
  EXPECT_GT(fit.corr, 0.95f);
  EXPECT_GE(fit.samples, 140);

  // 2) Too few samples (< 64) -> safe Identity fallback (a=1, b=0, valid=false)
  std::vector<std::pair<float, float>> sparse_pairs(pairs.begin(), pairs.begin() + 40);
  const DepthAnchor fit_sparse = fit_depth_anchor_from_samples(sparse_pairs, 64);
  EXPECT_FALSE(fit_sparse.valid);
  EXPECT_FLOAT_EQ(fit_sparse.a, 1.0f);
  EXPECT_FLOAT_EQ(fit_sparse.b, 0.0f);

  // 3) Uncorrelated noise (corr < 0.80) -> safe Identity fallback
  std::vector<std::pair<float, float>> noisy_pairs;
  for (int i = 0; i < 120; ++i) {
    const float zp = 1.0f + 6.0f * float(i % 17) / 16.0f;
    const float za = 1.0f + 6.0f * float((i * 7 + 3) % 19) / 18.0f;
    noisy_pairs.emplace_back(zp, za);
  }
  const DepthAnchor fit_noisy = fit_depth_anchor_from_samples(noisy_pairs, 64);
  EXPECT_FALSE(fit_noisy.valid);
  EXPECT_FLOAT_EQ(fit_noisy.a, 1.0f);
  EXPECT_FLOAT_EQ(fit_noisy.b, 0.0f);

  // 4) Native OPENCV_FISHEYE projection + front z-buffer occlusion rejection
  CameraFrameMeta cam{};
  cam.model_id = 5;  // OPENCV_FISHEYE
  cam.width = 160;
  cam.height = 160;
  cam.fx = 60.0f;
  cam.fy = 60.0f;
  cam.cx = 80.0f;
  cam.cy = 80.0f;
  cam.dist[0] = -0.02f;

  constexpr int kSupW = 80, kSupH = 80;
  constexpr float kDMin = 0.5f, kDMax = 15.0f;
  std::vector<uint16_t> sup_depth(kSupW * kSupH, 0u);
  std::vector<uint8_t> sup_mask(kSupW * kSupH, static_cast<uint8_t>(MaskBand::Solid));
  std::vector<float> sfm_xyz;

  const float sx = float(kSupW) / float(cam.width);
  const float sy = float(kSupH) / float(cam.height);
  for (int v = 12; v < kSupH - 12; ++v) {
    for (int u = 12; u < kSupW - 12; ++u) {
      const float xn = (float(u) + 0.5f - cam.cx * sx) / (cam.fx * sx);
      const float yn = (float(v) + 0.5f - cam.cy * sy) / (cam.fy * sy);
      const float r = std::hypot(xn, yn);
      if (r > 0.9f) continue;
      // Exact inverse of OpenCV fisheye theta_d = theta * (1 + k1*theta^2)
      float theta = r;
      for (int it = 0; it < 6; ++it) {
        const float t2 = theta * theta;
        const float f = theta * (1.0f + cam.dist[0] * t2) - r;
        const float fp = 1.0f + 3.0f * cam.dist[0] * t2;
        theta -= f / fp;
      }
      const float ray_x = (r > 1e-6f) ? (xn / r * std::sin(theta)) : 0.0f;
      const float ray_y = (r > 1e-6f) ? (yn / r * std::sin(theta)) : 0.0f;
      const float ray_z = std::cos(theta);
      const float z_true = 2.0f + 0.06f * float(u - 40) + 0.04f * float(v - 40);
      const float z_prior = z_true * 1.12f;
      sup_depth[v * kSupW + u] = encode_depth_u16(z_prior, kDMin, kDMax);
      if ((u % 2 == 0) && (v % 2 == 0)) {
        sfm_xyz.insert(sfm_xyz.end(), {ray_x * z_true, ray_y * z_true, ray_z * z_true});
        // Occluded back-room point along same ray (3x farther -> must be rejected by z-buffer!)
        sfm_xyz.insert(sfm_xyz.end(), {ray_x * (z_true * 3.0f), ray_y * (z_true * 3.0f), ray_z * (z_true * 3.0f)});
      }
    }
  }
  const DepthAnchor fisheye_fit = fit_camera_depth_anchor_fisheye(
      cam, sfm_xyz, kSupW, kSupH, sup_depth.data(), sup_mask.data(), kDMin, kDMax, 64);
  EXPECT_TRUE(fisheye_fit.valid);
  EXPECT_GT(fisheye_fit.a, 1.05f);
  EXPECT_LT(fisheye_fit.a, 1.20f);
  EXPECT_GT(fisheye_fit.corr, 0.95f);
}

TEST(AnchoredSsiDepthTest, MetricDepthDeadbandHuberConstantSlopeOnLargeMounds) {
  constexpr int W = 16, H = 16;
  constexpr int hw = W * H;
  constexpr float d_min = 0.5f, d_max = 12.0f;

  // Flat 3.0 m floor so every interior pixel is strictly smooth (|dn - d| <= 3.5%)
  std::vector<uint16_t> h_du16(hw, encode_depth_u16(3.0f, d_min, d_max));
  const float u_q = float(h_du16[0]) / 65535.0f;
  const float z_floor = d_min + ((u_q - 0.02f) / 0.98f) * (d_max - d_min);

  std::vector<float> h_a(hw, 0.90f);
  std::vector<uint8_t> h_mask(hw, static_cast<uint8_t>(MaskBand::Solid));
  GpuBuffer<float> d_a, d_ed, d_va, d_vdc, d_vdv;
  GpuBuffer<uint16_t> d_du16;
  GpuBuffer<uint8_t> d_mask;
  d_a.upload(h_a); d_du16.upload(h_du16); d_mask.upload(h_mask);
  d_ed.resize(hw); d_va.resize(hw); d_vdc.resize(hw); d_vdv.resize(hw);

  GeometryLossRunner runner;
  const int p_test = 8 * W + 8;

  auto run_pert = [&](float d_pred_c, int iter, int total_iters,
                      std::vector<float>& out_vdv, std::vector<float>& out_va) -> float {
    std::vector<float> h_ed(hw, 0.90f * z_floor);
    h_ed[p_test] = h_a[p_test] * d_pred_c;
    d_ed.upload(h_ed);
    d_va.zero();

    GeometryLossConfig cfg{};
    cfg.use_depth_loss = true;
    cfg.depth_loss_weight = 1.0f;
    cfg.depth_grad_weight = 0.0f;
    cfg.use_normal_loss = false;
    cfg.normal_consistency_weight = 0.0f;
    cfg.depth_distortion_weight = 0.0f;
    cfg.total_iterations = total_iters;
    cfg.value_only_geometry_grad = true;
    cfg.use_mask = true;

    GeometryLossInput in{};
    in.iter = iter; in.width = W; in.height = H; in.sup_width = W; in.sup_height = H;
    in.depth_min_m = d_min; in.depth_max_m = d_max;
    in.alpha = d_a.data(); in.expected_depth = d_ed.data();
    in.mask_band = d_mask.data(); in.depth_u16 = d_du16.data();

    GeometryLossOutput out{};
    out.v_alpha = d_va.data();
    out.v_expected_depth_coupled = d_vdc.data();
    out.v_expected_depth_value_only = d_vdv.data();
    runner.compute(cfg, in, out);
    d_vdv.download(out_vdv);
    d_va.download(out_va);
    return out.depth_loss;
  };

  // Large floor mounds (-0.25m and -0.65m closer to camera): deadband_huber MUST keep full
  // constant L1 log-slope (dL/d(log e) = const), never redescending to 0 like Geman-McClure!
  std::vector<float> vdv_m25, va_m25, vdv_m65, va_m65, vdv_late, va_late;
  const float e_m25 = z_floor - 0.25f;
  const float e_m65 = z_floor - 0.65f;
  const float loss_m25 = run_pert(e_m25, 0, 1000, vdv_m25, va_m25);
  const float loss_m65 = run_pert(e_m65, 0, 1000, vdv_m65, va_m65);
  EXPECT_GT(loss_m25, 0.0f);
  EXPECT_GT(loss_m65, loss_m25);

  // Negative v_dv pushes splat away from camera (down onto the floor); log-space gradient |v_dv * e * alpha| is constant!
  EXPECT_LT(vdv_m25[p_test], -1e-5f);
  EXPECT_LT(vdv_m65[p_test], -1e-5f);
  const float log_g_m25 = std::abs(vdv_m25[p_test]) * e_m25 * h_a[p_test];
  const float log_g_m65 = std::abs(vdv_m65[p_test]) * e_m65 * h_a[p_test];
  EXPECT_NEAR(log_g_m65, log_g_m25, 1e-5f * log_g_m25);

  // Exact central finite-difference parity on expected_depth
  const float eps = 1e-3f;
  std::vector<float> tmp_v, tmp_a;
  const float lp = run_pert(e_m25 + eps / h_a[p_test], 0, 1000, tmp_v, tmp_a);
  const float lm = run_pert(e_m25 - eps / h_a[p_test], 0, 1000, tmp_v, tmp_a);
  EXPECT_NEAR(vdv_m25[p_test], (lp - lm) / (2.0f * eps), 1e-5f);

  for (float v : va_m25) EXPECT_FLOAT_EQ(v, 0.0f);
  for (float v : va_m65) EXPECT_FLOAT_EQ(v, 0.0f);

  // Exponential schedule decay: 1.0x at iter=0 -> 0.05x (v1.2.4 depth_late_floor) at iter=total_iterations
  const float loss_end = run_pert(e_m65, 1000, 1000, vdv_late, va_late);
  EXPECT_NEAR(loss_end, 0.05f * loss_m65, 1e-5f * std::max(loss_m65, 1e-6f));
}

TEST(AnchoredSsiDepthTest, DirectMedianDepthSupervisionGradientParity) {
  constexpr int W = 8, H = 8;
  constexpr int hw = W * H;
  constexpr float d_min = 0.5f, d_max = 10.0f;

  std::vector<uint16_t> h_du16(hw, encode_depth_u16(3.0f, d_min, d_max));
  std::vector<float> h_a(hw, 0.90f);
  std::vector<float> h_ed(hw, 0.90f * 3.0f);  // Expected depth exact -> zero expected-depth residual
  std::vector<float> h_med(hw, 3.12f);        // Median depth +12cm off -> direct median supervision fires!
  std::vector<uint8_t> h_mask(hw, static_cast<uint8_t>(MaskBand::Solid));

  GpuBuffer<uint16_t> d_du16;
  GpuBuffer<float> d_a, d_ed, d_med, d_va, d_vdc, d_vdv, d_vmed;
  GpuBuffer<uint8_t> d_mask;
  d_du16.upload(h_du16); d_a.upload(h_a); d_ed.upload(h_ed); d_mask.upload(h_mask);
  d_va.resize(hw); d_vdc.resize(hw); d_vdv.resize(hw); d_vmed.resize(hw);

  GeometryLossRunner runner;
  auto run_med = [&](const std::vector<float>& med_vec, int iter, std::vector<float>* out_vmed) -> float {
    d_med.upload(med_vec);
    d_va.zero();
    GeometryLossConfig cfg{};
    cfg.use_depth_loss = true;
    cfg.depth_loss_weight = 1.0f;
    cfg.depth_grad_weight = 0.0f;
    cfg.depth_median_weight = 0.80f;
    cfg.use_normal_loss = false;
    cfg.depth_distortion_weight = 0.0f;
    cfg.normal_start_iter = 80;
    cfg.total_iterations = 0;

    GeometryLossInput in{};
    in.iter = iter; in.width = W; in.height = H; in.sup_width = W; in.sup_height = H;
    in.depth_min_m = d_min; in.depth_max_m = d_max;
    in.alpha = d_a.data(); in.expected_depth = d_ed.data();
    in.median_depth = d_med.data(); in.mask_band = d_mask.data();
    in.depth_u16 = d_du16.data();

    GeometryLossOutput out{};
    out.v_alpha = d_va.data();
    out.v_expected_depth_coupled = d_vdc.data();
    out.v_expected_depth_value_only = d_vdv.data();
    out.v_median_depth = d_vmed.data();
    runner.compute(cfg, in, out);
    if (out_vmed) d_vmed.download(*out_vmed);
    return out.depth_loss;
  };

  // Before normal_start_iter (iter=50 < 80): direct median supervision is off
  std::vector<float> vm_early;
  const float l_early = run_med(h_med, 50, &vm_early);
  EXPECT_FLOAT_EQ(l_early, 0.0f);
  EXPECT_FLOAT_EQ(vm_early[0], 0.0f);

  // After normal_start_iter (iter=100 >= 80): exact finite-difference parity on median_depth!
  std::vector<float> vm_on;
  const float l_on = run_med(h_med, 100, &vm_on);
  ASSERT_GT(l_on, 0.0f);
  const int p = 4 * W + 4;
  EXPECT_GT(vm_on[p], 0.0f);  // med=3.12 > target=3.0 -> positive dL/d(med) pulls med down toward 3.0!
  const float eps = 1e-3f;
  auto mp = h_med, mm = h_med;
  mp[p] += eps;
  mm[p] -= eps;
  const float fd = (run_med(mp, 100, nullptr) - run_med(mm, 100, nullptr)) / (2.0f * eps);
  EXPECT_NEAR(vm_on[p], fd, std::max(1e-6f, 1e-3f * std::abs(fd)));

  // Value-only check: v_alpha must remain strictly 0!
  std::vector<float> h_va;
  d_va.download(h_va);
  for (float v : h_va) EXPECT_FLOAT_EQ(v, 0.0f);
}

TEST(AnchoredSsiDepthTest, AnchoredSsiDepthLossQuantizationDeadband) {
  constexpr int W = 16, H = 16;
  constexpr int hw = W * H;
  constexpr float d_min = 0.5f, d_max = 65.0f;

  const uint16_t q_val = encode_depth_u16(2.0f, d_min, d_max);
  const float u_q = float(q_val) / 65535.0f;
  const float z_q = d_min + ((u_q - 0.02f) / 0.98f) * (d_max - d_min);

  std::vector<uint16_t> h_du16(hw, q_val);
  std::vector<float> h_a(hw, 0.95f);
  std::vector<uint8_t> h_mask(hw, static_cast<uint8_t>(MaskBand::Solid));

  GpuBuffer<float> d_a, d_ed, d_vdv;
  GpuBuffer<uint16_t> d_du16;
  GpuBuffer<uint8_t> d_mask;
  d_a.upload(h_a); d_du16.upload(h_du16); d_mask.upload(h_mask);
  d_ed.resize(hw); d_vdv.resize(hw);

  GeometryLossRunner runner;
  auto run_delta = [&](float dz, std::vector<float>& out_vdv) -> float {
    std::vector<float> h_ed(hw, 0.95f * (z_q + dz));
    d_ed.upload(h_ed);
    GeometryLossConfig cfg{};
    cfg.use_depth_loss = true;
    cfg.depth_loss_weight = 1.0f;
    cfg.depth_grad_weight = 0.5f;
    cfg.use_normal_loss = false;
    cfg.normal_consistency_weight = 0.0f;
    cfg.depth_distortion_weight = 0.0f;
    cfg.value_only_geometry_grad = true;

    GeometryLossInput in{};
    in.width = W; in.height = H; in.sup_width = W; in.sup_height = H;
    in.depth_min_m = d_min; in.depth_max_m = d_max;
    in.alpha = d_a.data(); in.expected_depth = d_ed.data();
    in.mask_band = d_mask.data(); in.depth_u16 = d_du16.data();

    GeometryLossOutput out{};
    out.v_expected_depth_value_only = d_vdv.data();
    runner.compute(cfg, in, out);
    d_vdv.download(out_vdv);
    return out.depth_loss;
  };

  std::vector<float> vdv_in, vdv_out;
  // At 2.0m, v1.2.4 deadband = max(1.5cm / 2.0m, 0.8%) = 0.8% (~1.6cm):
  // +1.0cm shift stays strictly inside deadband (0 loss/grad), +3.5cm shift exceeds deadband!
  const float loss_in = run_delta(0.010f, vdv_in);
  EXPECT_FLOAT_EQ(loss_in, 0.0f);
  for (float v : vdv_in) EXPECT_FLOAT_EQ(v, 0.0f);

  const float loss_out = run_delta(0.035f, vdv_out);
  EXPECT_GT(loss_out, 0.0f);
  EXPECT_NE(vdv_out[8 * W + 8], 0.0f);
}

TEST(AnchoredSsiDepthTest, BuildFreeSpaceBehindMapsAndShallowSlab) {
  constexpr int W = 20, H = 20;
  constexpr int hw = W * H;
  constexpr float d_min = 0.5f, d_max = 12.0f;

  // Flat 3.0 m floor across whole image
  std::vector<uint16_t> h_du16(hw, encode_depth_u16(3.0f, d_min, d_max));
  const float u_q = float(h_du16[0]) / 65535.0f;
  const float z_floor = d_min + ((u_q - 0.02f) / 0.98f) * (d_max - d_min);

  std::vector<float> h_a(hw, 0.95f);
  std::vector<float> h_ed(hw, 0.95f * z_floor);
  std::vector<float> h_med(hw, z_floor);
  std::vector<uint8_t> h_mask(hw, static_cast<uint8_t>(MaskBand::Solid));

  // Mark special semantic/geometric test pixels:
  //   (10, 10): Solid flat confirmed floor -> shallow slab +-1.2cm / +-1.5cm when ramp_fs >= 0.5
  //   (10, 4):  Ignore pixel -> all outputs strictly 0
  //   (4, 10):  Transition pixel -> prior < 0 (-z_floor), behind_limit = -1.0f, behind_weight = 0
  //   (14, 14): See-through glass pixel (d_med = z_floor + 2.0m > med_glass_limit) -> behind_limit = -2.0f
  h_mask[4 * W + 10] = static_cast<uint8_t>(MaskBand::Ignore);
  h_mask[10 * W + 4] = static_cast<uint8_t>(MaskBand::Transition);
  h_med[14 * W + 14] = z_floor + 2.0f;

  GpuBuffer<uint16_t> d_du16;
  GpuBuffer<uint8_t> d_mask;
  GpuBuffer<float> d_a, d_ed, d_med, d_vdv;
  GpuBuffer<float> d_fs_lim, d_fs_w, d_bk_lim, d_bk_w, d_prior;
  d_du16.upload(h_du16); d_mask.upload(h_mask);
  d_a.upload(h_a); d_ed.upload(h_ed); d_med.upload(h_med);
  d_vdv.resize(hw);
  d_fs_lim.resize(hw); d_fs_w.resize(hw);
  d_bk_lim.resize(hw); d_bk_w.resize(hw); d_prior.resize(hw);

  GeometryLossRunner runner;
  GeometryLossConfig cfg{};
  cfg.use_depth_loss = true;
  cfg.depth_loss_weight = 1.0f;
  cfg.use_normal_loss = false;
  cfg.depth_distortion_weight = 0.0f;
  cfg.total_iterations = 1000;
  cfg.normal_start_iter = 80;
  cfg.free_space_weight = 0.08f;
  cfg.behind_surface_weight = 0.80f;

  GeometryLossInput in{};
  in.iter = 250;  // 25% -> ramp_fs = 1.0, enable_shallow_median = true
  in.width = W; in.height = H; in.sup_width = W; in.sup_height = H;
  in.depth_min_m = d_min; in.depth_max_m = d_max;
  in.alpha = d_a.data(); in.expected_depth = d_ed.data();
  in.median_depth = d_med.data(); in.mask_band = d_mask.data();
  in.depth_u16 = d_du16.data();

  GeometryLossOutput out{};
  out.v_expected_depth_value_only = d_vdv.data();
  out.free_space_limit = d_fs_lim.data();
  out.free_space_weight = d_fs_w.data();
  out.behind_surface_limit = d_bk_lim.data();
  out.behind_surface_weight = d_bk_w.data();
  out.prior_surface_depth = d_prior.data();
  runner.compute(cfg, in, out);

  std::vector<float> fs_lim, fs_w, bk_lim, bk_w, prior;
  d_fs_lim.download(fs_lim); d_fs_w.download(fs_w);
  d_bk_lim.download(bk_lim); d_bk_w.download(bk_w); d_prior.download(prior);

  // (10, 10) flat Solid confirmed floor: shallow slab tightens fs_lim to z_floor - max(1.5cm, 1.0%)
  // and bk_lim to z_floor + max(1.2cm, 0.8%)!
  const int p_flat = 10 * W + 10;
  const float expected_fs = z_floor - std::max(0.015f, 0.010f * z_floor);
  const float expected_bk = z_floor + std::max(0.012f, 0.008f * z_floor);
  EXPECT_NEAR(fs_lim[p_flat], expected_fs, 1e-4f);
  EXPECT_NEAR(fs_w[p_flat], 0.08f / float(hw), 1e-6f);
  EXPECT_NEAR(bk_lim[p_flat], expected_bk, 1e-4f);
  EXPECT_NEAR(bk_w[p_flat], 0.80f / float(hw), 1e-6f);
  EXPECT_NEAR(prior[p_flat], z_floor, 1e-4f);

  // Ignore pixel (10, 4): strictly 0
  const int p_ign = 4 * W + 10;
  EXPECT_FLOAT_EQ(fs_lim[p_ign], 0.0f);
  EXPECT_FLOAT_EQ(bk_lim[p_ign], 0.0f);
  EXPECT_FLOAT_EQ(prior[p_ign], 0.0f);

  // Transition pixel (4, 10): negative prior depth, bk_lim = -1.0f, bk_w = 0
  const int p_tr = 10 * W + 4;
  EXPECT_NEAR(prior[p_tr], -z_floor, 1e-4f);
  EXPECT_FLOAT_EQ(bk_lim[p_tr], -1.0f);
  EXPECT_FLOAT_EQ(bk_w[p_tr], 0.0f);

  // Glass pixel (14, 14): Channel A sentinel -2.0f
  const int p_glass = 14 * W + 14;
  EXPECT_FLOAT_EQ(bk_lim[p_glass], -2.0f);
  EXPECT_FLOAT_EQ(bk_w[p_glass], 0.0f);

  // Gross air violation (entire cross radius 5 has d_med = 1.0m vs 3.0m prior): 2.5x weight boost!
  std::fill(h_med.begin(), h_med.end(), 1.0f);
  d_med.upload(h_med);
  runner.compute(cfg, in, out);
  d_fs_lim.download(fs_lim);
  d_fs_w.download(fs_w);
  EXPECT_NEAR(fs_lim[p_flat], z_floor - std::max(0.25f, 0.15f * z_floor), 1e-4f);
  EXPECT_NEAR(fs_w[p_flat], 2.5f * 0.08f / float(hw), 1e-6f);

  // Verify behind-evidence EMA tracker: confirmed real splat (0) gets distrust==0 via front_confirm veto,
  // while persistent behind-only ghost (1) ramps distrust -> 1.0!
  GpuBuffer<float> sf, sb, sc, fe, be, oe, fc, dist;
  GpuBuffer<int32_t> vis;
  std::vector<int32_t> h_vis = {0, 1};
  vis.upload(h_vis);
  sf.resize(2); sb.resize(2); sc.resize(2);
  fe.resize(2); be.resize(2); oe.resize(2); fc.resize(2); dist.resize(2);
  fe.zero(); be.zero(); oe.zero(); fc.zero(); dist.zero();
  BehindEvidenceBuffers bb{};
  bb.step_front = sf.data(); bb.step_back = sb.data(); bb.step_confirm = sc.data();
  bb.front_ema = fe.data(); bb.back_ema = be.data(); bb.obs_ema = oe.data();
  bb.front_confirm = fc.data(); bb.distrust = dist.data();

  // First 3 steps confirm splat 0 on front surface, while splat 1 is always behind
  for (int step = 0; step < 25; ++step) {
    std::vector<float> h_sf = {step < 3 ? 0.5f : 0.0f, 0.0f};
    std::vector<float> h_sb = {step < 3 ? 0.0f : 0.5f, 0.5f};
    std::vector<float> h_sc = {step < 3 ? 0.5f : 0.0f, 0.0f};
    sf.upload(h_sf); sb.upload(h_sb); sc.upload(h_sc);
    launch_update_behind_evidence_sparse(bb, 2, vis.data(), 2, nullptr);
  }
  std::vector<float> h_dist;
  dist.download(h_dist);
  EXPECT_FLOAT_EQ(h_dist[0], 0.0f);  // Confirmed front surface vetoed!
  EXPECT_GT(h_dist[1], 0.90f);       // Persistent behind-only ghost reaches high distrust!
}

TEST(AnchoredSsiDepthTest, AnchoredSsiDepthLossGradientAlignmentPenalizesTilt) {
  constexpr int W = 16, H = 16;
  constexpr int hw = W * H;
  constexpr float d_min = 0.5f, d_max = 12.0f;

  std::vector<uint16_t> h_du16(hw);
  std::vector<float> h_z_prior(hw);
  for (int y = 0; y < H; ++y) {
    for (int x = 0; x < W; ++x) {
      const float z_raw = (x < 12) ? (2.0f + 0.07f * float(x)) : 7.0f;
      const uint16_t q = encode_depth_u16(z_raw, d_min, d_max);
      h_du16[y * W + x] = q;
      const float u = float(q) / 65535.0f;
      h_z_prior[y * W + x] = d_min + ((u - 0.02f) / 0.98f) * (d_max - d_min);
    }
  }

  std::vector<float> h_a(hw, 0.90f);
  std::vector<uint8_t> h_mask(hw, static_cast<uint8_t>(MaskBand::Solid));
  GpuBuffer<float> d_a, d_ed, d_va, d_vdv;
  GpuBuffer<uint16_t> d_du16;
  GpuBuffer<uint8_t> d_mask;
  d_a.upload(h_a); d_du16.upload(h_du16); d_mask.upload(h_mask);
  d_ed.resize(hw); d_va.resize(hw); d_vdv.resize(hw);

  GeometryLossRunner runner;
  auto run_field = [&](const std::vector<float>& z_pred, float grad_w,
                       std::vector<float>& out_vdv, std::vector<float>& out_va) -> float {
    std::vector<float> h_ed(hw);
    for (int i = 0; i < hw; ++i) h_ed[i] = h_a[i] * z_pred[i];
    d_ed.upload(h_ed);
    d_va.zero();

    GeometryLossConfig cfg{};
    cfg.use_depth_loss = true;
    cfg.depth_loss_weight = 1.0f;
    cfg.depth_grad_weight = grad_w;
    cfg.use_normal_loss = false;
    cfg.normal_consistency_weight = 0.0f;
    cfg.depth_distortion_weight = 0.0f;
    cfg.value_only_geometry_grad = true;

    GeometryLossInput in{};
    in.width = W; in.height = H; in.sup_width = W; in.sup_height = H;
    in.depth_min_m = d_min; in.depth_max_m = d_max;
    in.alpha = d_a.data(); in.expected_depth = d_ed.data();
    in.mask_band = d_mask.data(); in.depth_u16 = d_du16.data();

    GeometryLossOutput out{};
    out.v_alpha = d_va.data();
    out.v_expected_depth_value_only = d_vdv.data();
    runner.compute(cfg, in, out);
    d_vdv.download(out_vdv);
    d_va.download(out_va);
    return out.depth_loss;
  };

  // 1) Exact match on x < 12, shifted on x >= 12 (7.0m -> 5.0m):
  //    x=11 -> x=12 is a >5% depth jump, so pixel (11, 8) gets ZERO gradient across the jump!
  std::vector<float> z_jump = h_z_prior;
  for (int y = 0; y < H; ++y) {
    for (int x = 12; x < W; ++x) z_jump[y * W + x] = 5.0f;
  }
  std::vector<float> vdv_jmp, va_jmp;
  run_field(z_jump, 0.5f, vdv_jmp, va_jmp);
  EXPECT_FLOAT_EQ(vdv_jmp[8 * W + 11], 0.0f);

  // 2) Tilted plane mismatch: flat plane matches z_prior at x=6 (zero data residual),
  //    while neighbors disagree in slope -> gradient alignment adds non-zero loss & grad!
  std::vector<float> z_flat = h_z_prior;
  const float z6 = h_z_prior[8 * W + 6];
  for (int y = 0; y < H; ++y) {
    for (int x = 0; x < 12; ++x) z_flat[y * W + x] = z6;
  }
  std::vector<float> vdv_nograd, va_ng, vdv_withgrad, va_wg;
  const float loss_ng = run_field(z_flat, 0.0f, vdv_nograd, va_ng);
  const float loss_wg = run_field(z_flat, 0.5f, vdv_withgrad, va_wg);
  EXPECT_FLOAT_EQ(vdv_nograd[8 * W + 6], 0.0f);
  EXPECT_GT(loss_wg, loss_ng);
  EXPECT_NE(vdv_withgrad[8 * W + 5], vdv_nograd[8 * W + 5]);
  for (float v : va_wg) EXPECT_FLOAT_EQ(v, 0.0f);

  // 3) Central finite-difference parity check with BOTH data + 4-neighbor gradient alignment active!
  const int p_fd = 8 * W + 7;
  const float eps = 1e-4f;
  std::vector<float> z_p = z_flat, z_m = z_flat;
  z_p[p_fd] += eps / h_a[p_fd];
  z_m[p_fd] -= eps / h_a[p_fd];
  std::vector<float> tmp1, tmp2;
  const float lp = run_field(z_p, 0.5f, tmp1, tmp2);
  const float lm = run_field(z_m, 0.5f, tmp1, tmp2);
  EXPECT_NEAR(vdv_withgrad[p_fd], (lp - lm) / (2.0f * eps), 1e-4f);
}

TEST(GeometryLossRouteBTest, DecoupledNormalWorksOnZeroDepthFrameWithLateFloor) {
  constexpr int W = 16, H = 16;
  constexpr int hw = W * H;

  raster::CameraViewPod cam{};
  cam.model_id = 1;
  cam.width = W; cam.height = H;
  cam.fx = 20.0f; cam.fy = 20.0f; cam.cx = 8.0f; cam.cy = 8.0f;
  cam.R_w2c[0] = cam.R_w2c[4] = cam.R_w2c[8] = 1.0f;

  // All-zero depth frame (depth_min = depth_max = 0) + valid dense normal_oct16 tilted 25 deg (>10 deg deadband)
  std::vector<uint16_t> h_du16(hw, 0u);
  std::vector<uint16_t> h_noct(hw, encode_oct16_normal(0.42f, 0.0f, -std::sqrt(1.0f - 0.42f * 0.42f)));
  std::vector<float> h_a(hw, 0.95f), h_ed(hw, 0.95f * 3.0f);
  std::vector<float> h_ncam(3 * hw, 0.0f);
  for (int i = 0; i < hw; ++i) h_ncam[2 * hw + i] = -1.0f;  // Flat facing camera vs tilted prior
  std::vector<uint8_t> h_mask(hw, static_cast<uint8_t>(MaskBand::Solid));

  GpuBuffer<float> d_a, d_ed, d_nc, d_vdv, d_vnc;
  GpuBuffer<uint16_t> d_du16, d_noct;
  GpuBuffer<uint8_t> d_mask;
  d_a.upload(h_a); d_ed.upload(h_ed); d_nc.upload(h_ncam);
  d_du16.upload(h_du16); d_noct.upload(h_noct); d_mask.upload(h_mask);
  d_vdv.resize(hw); d_vnc.resize(3 * hw);

  GeometryLossRunner runner;
  auto run_at = [&](int iter, std::vector<float>& out_vdv, std::vector<float>& out_vnc,
                    float& d_loss, float& n_loss) {
    GeometryLossConfig cfg{};
    cfg.use_depth_loss = true;
    cfg.depth_loss_weight = 2.0f;
    cfg.use_normal_loss = true;
    cfg.normal_loss_weight = 0.015f;
    cfg.normal_consistency_weight = 0.0f;
    cfg.depth_distortion_weight = 0.0f;
    cfg.total_iterations = 1000;
    cfg.normal_start_iter = 80;
    cfg.geom_ramp_iters = 70;
    cfg.use_mask = true;

    GeometryLossInput in{};
    in.iter = iter; in.width = W; in.height = H; in.sup_width = W; in.sup_height = H;
    in.depth_min_m = 0.0f; in.depth_max_m = 0.0f;
    in.cam = cam;
    in.alpha = d_a.data(); in.expected_depth = d_ed.data(); in.normal_cam = d_nc.data();
    in.mask_band = d_mask.data(); in.depth_u16 = d_du16.data(); in.normal_oct16 = d_noct.data();

    GeometryLossOutput out{};
    out.v_expected_depth_value_only = d_vdv.data();
    out.v_normal_cam_value_only = d_vnc.data();
    runner.compute(cfg, in, out);
    d_vdv.download(out_vdv); d_vnc.download(out_vnc);
    d_loss = out.depth_loss; n_loss = out.normal_loss;
  };

  std::vector<float> vdv20, vnc20, vdv60, vnc60, vdv100, vnc100;
  float dl20 = 0.0f, nl20 = 0.0f, dl60 = 0.0f, nl60 = 0.0f, dl100 = 0.0f, nl100 = 0.0f;
  run_at(200, vdv20, vnc20, dl20, nl20);      // 20%: Layer 2a full 1.0x
  run_at(600, vdv60, vnc60, dl60, nl60);      // 60%: Layer 2a still full 1.0x
  run_at(1000, vdv100, vnc100, dl100, nl100); // 100%: Layer 2a cosine-decayed to 0.25x floor

  EXPECT_FLOAT_EQ(dl20, 0.0f);
  EXPECT_FLOAT_EQ(dl100, 0.0f);
  EXPECT_GT(nl20, 1e-6f);
  EXPECT_NEAR(nl100, 0.25f * nl20, 1e-6f);
  // Layer 2a (n_r) active at 20%, 60%, and 0.25x late floor at 100%; zero depth grad on zero-depth frame!
  EXPECT_GT(std::abs(vnc20[0 * hw + 8 * W + 8]), 1e-6f);
  EXPECT_NEAR(vnc60[0 * hw + 8 * W + 8], vnc20[0 * hw + 8 * W + 8], 1e-6f);
  EXPECT_NEAR(vnc100[0 * hw + 8 * W + 8], 0.25f * vnc20[0 * hw + 8 * W + 8], 1e-6f);
  for (float v : vdv20) EXPECT_FLOAT_EQ(v, 0.0f);
  for (float v : vnc20) EXPECT_TRUE(std::isfinite(v));
}

TEST(GeometryLossRouteBTest, NormalConsistencyFisheyeRollingShutterOracleParity) {
  // Independent float64 oracle for OpenCV Fisheye (model_id=5, non-zero dist[4]) + SO(3) RS
  constexpr int W = 17, H = 17;
  constexpr int hw = W * H;

  raster::CameraViewPod cam{};
  cam.model_id = 5;  // OpenCV Fisheye
  cam.width = W; cam.height = H;
  cam.fx = 12.0f; cam.fy = 12.0f;
  cam.cx = 8.5f; cam.cy = 8.5f;
  cam.dist[0] = -0.04f; cam.dist[1] = 0.015f; cam.dist[2] = -0.003f; cam.dist[3] = 0.0005f;
  // Non-identity world-to-camera rotation (rotation around Y by 25 deg and X by -15 deg)
  const double cy = std::cos(0.43633231), sy = std::sin(0.43633231);
  const double cx = std::cos(-0.26179939), sx = std::sin(-0.26179939);
  const double R_d[9] = {
      cy,          0.0,  sy,
      sx * sy,     cx,  -sx * cy,
     -cx * sy,     sx,   cx * cy};
  for (int k = 0; k < 9; ++k) cam.R_w2c[k] = float(R_d[k]);
  cam.t_w2c[0] = 1.2f; cam.t_w2c[1] = -0.7f; cam.t_w2c[2] = 2.5f;
  cam.has_rolling_shutter = true;
  cam.rs_readout_rows = true;
  cam.rs_rot[0] = 0.04f; cam.rs_rot[1] = -0.06f; cam.rs_rot[2] = 0.03f;
  cam.rs_trans[0] = 0.12f; cam.rs_trans[1] = -0.08f; cam.rs_trans[2] = 0.05f;

  struct Vec3d { double x, y, z; };
  auto add3 = [](Vec3d a, Vec3d b) -> Vec3d { return {a.x + b.x, a.y + b.y, a.z + b.z}; };
  auto sub3 = [](Vec3d a, Vec3d b) -> Vec3d { return {a.x - b.x, a.y - b.y, a.z - b.z}; };
  auto scale3 = [](Vec3d a, double s) -> Vec3d { return {a.x * s, a.y * s, a.z * s}; };
  auto dot3d = [](Vec3d a, Vec3d b) -> double { return a.x * b.x + a.y * b.y + a.z * b.z; };
  auto cross3d = [](Vec3d a, Vec3d b) -> Vec3d {
    return {a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
  };
  auto len3d = [&](Vec3d a) -> double { return std::sqrt(dot3d(a, a)); };
  auto mulR = [&](const float R[9], Vec3d v) -> Vec3d {
    return {R[0] * v.x + R[1] * v.y + R[2] * v.z,
            R[3] * v.x + R[4] * v.y + R[5] * v.z,
            R[6] * v.x + R[7] * v.y + R[8] * v.z};
  };
  auto mulRT = [&](const float R[9], Vec3d v) -> Vec3d {
    return {R[0] * v.x + R[3] * v.y + R[6] * v.z,
            R[1] * v.x + R[4] * v.y + R[7] * v.z,
            R[2] * v.x + R[5] * v.y + R[8] * v.z};
  };
  auto so3_exp_d = [&](Vec3d w, Vec3d v) -> Vec3d {
    const double th2 = dot3d(w, w);
    if (th2 == 0.0) return v;
    const double th = std::sqrt(th2);
    const double c = std::cos(th);
    const double s_t = std::sin(th) / th;
    const double omc_t2 = (1.0 - c) / th2;
    return add3(add3(scale3(v, c), scale3(cross3d(w, v), s_t)), scale3(w, omc_t2 * dot3d(w, v)));
  };
  auto rs_time_d = [&](int px, int py) -> double {
    if (!cam.has_rolling_shutter) return 0.0;
    const double raw = cam.rs_readout_rows
                           ? ((double(py) + 0.5 - 0.5 * double(H)) / double(H))
                           : ((double(px) + 0.5 - 0.5 * double(W)) / double(W));
    return std::clamp(raw, -0.5, 0.5);
  };
  auto gen_ray_d = [&](int px, int py) -> Vec3d {
    const double xn = (double(px) + 0.5 - double(cam.cx)) / double(cam.fx);
    const double yn = (double(py) + 0.5 - double(cam.cy)) / double(cam.fy);
    const double td = std::sqrt(xn * xn + yn * yn);
    Vec3d d_cam{};
    if (td < 1e-10) {
      const double il = 1.0 / std::sqrt(xn * xn + yn * yn + 1.0);
      d_cam = {xn * il, yn * il, il};
    } else {
      double th = std::min(td, 3.0);
      for (int it = 0; it < 20; ++it) {
        const double t2 = th * th, t4 = t2 * t2, t6 = t4 * t2, t8 = t4 * t4;
        const double f = th * (1.0 + cam.dist[0] * t2 + cam.dist[1] * t4 +
                               cam.dist[2] * t6 + cam.dist[3] * t8) - td;
        const double fp = 1.0 + 3.0 * cam.dist[0] * t2 + 5.0 * cam.dist[1] * t4 +
                          7.0 * cam.dist[2] * t6 + 9.0 * cam.dist[3] * t8;
        th -= f / fp;
      }
      d_cam = {xn * std::sin(th) / td, yn * std::sin(th) / td, std::cos(th)};
    }
    const double s = rs_time_d(px, py);
    const Vec3d rsw{cam.rs_rot[0], cam.rs_rot[1], cam.rs_rot[2]};
    return mulRT(cam.R_w2c, so3_exp_d(scale3(rsw, -s), d_cam));
  };

  // Smooth curved surface depth field d(x, y) around 3.2m
  std::vector<float> h_a(hw, 0.95f), h_ed(hw), h_med(hw), h_nc(3 * hw, 0.0f);
  std::vector<double> ed_d(hw);
  for (int y = 0; y < H; ++y) {
    for (int x = 0; x < W; ++x) {
      const double dx = double(x - 8) * 0.04;
      const double dy = double(y - 8) * 0.03;
      const double d = 3.2 + 0.15 * dx - 0.10 * dy + 0.05 * (dx * dx + dy * dy);
      h_ed[y * W + x] = float(0.95 * d);
      h_med[y * W + x] = float(d);
      ed_d[y * W + x] = double(h_ed[y * W + x]);
      h_nc[0 * hw + y * W + x] = 0.35f;
      h_nc[1 * hw + y * W + x] = -0.25f;
      h_nc[2 * hw + y * W + x] = -std::sqrt(1.0f - 0.35f * 0.35f - 0.25f * 0.25f);
    }
  }
  const Vec3d rsw_d{cam.rs_rot[0], cam.rs_rot[1], cam.rs_rot[2]};
  const Vec3d rsd_w_d = mulRT(cam.R_w2c, {cam.rs_trans[0], cam.rs_trans[1], cam.rs_trans[2]});

  // Compute exact analytical float64 nd_cam at (8, 8) for fisheye + SO(3) RS
  const double a = 0.95;
  const double d0 = ed_d[8 * W + 8] / a;
  const Vec3d dwL = gen_ray_d(6, 8), dwR = gen_ray_d(10, 8);
  const Vec3d dwU = gen_ray_d(8, 6), dwD = gen_ray_d(8, 10);
  const double s0 = rs_time_d(8, 8);
  const Vec3d pL = scale3(add3(scale3(rsd_w_d, rs_time_d(6, 8) - s0), scale3(dwL, ed_d[8 * W + 6] / a)), 1.0 / d0);
  const Vec3d pR = scale3(add3(scale3(rsd_w_d, rs_time_d(10, 8) - s0), scale3(dwR, ed_d[8 * W + 10] / a)), 1.0 / d0);
  const Vec3d pU = scale3(add3(scale3(rsd_w_d, rs_time_d(8, 6) - s0), scale3(dwU, ed_d[6 * W + 8] / a)), 1.0 / d0);
  const Vec3d pD = scale3(add3(scale3(rsd_w_d, rs_time_d(8, 10) - s0), scale3(dwD, ed_d[10 * W + 8] / a)), 1.0 / d0);
  const Vec3d nt = cross3d(sub3(pD, pU), sub3(pR, pL));
  const Vec3d nd_cam_d = so3_exp_d(scale3(rsw_d, s0), mulR(cam.R_w2c, scale3(nt, 1.0 / len3d(nt))));

  auto eval_nc_pixel_f64 = [&](Vec3d nr_raw) -> double {
    const double inv_nr = 1.0 / len3d(nr_raw);
    const Vec3d nr = scale3(nr_raw, inv_nr);
    const double u_nc = std::max(0.0, 1.0 - dot3d(nr, nd_cam_d));
    constexpr double kCc = 0.25;
    const double w_nc = 0.005 / double(hw);
    return w_nc * kCc * std::log1p(u_nc / kCc);
  };

  // Isolate pixel (8, 8) via roi_weight so total loss and grad come purely from (8, 8)
  std::vector<float> h_roi(hw, 0.0f);
  h_roi[8 * W + 8] = 1.0f;
  std::vector<uint8_t> h_mask(hw, static_cast<uint8_t>(MaskBand::Solid));

  GpuBuffer<float> d_a, d_ed, d_med, d_nc, d_roi, d_vdv, d_vnc;
  GpuBuffer<uint8_t> d_mask;
  d_a.upload(h_a); d_ed.upload(h_ed); d_med.upload(h_med); d_nc.upload(h_nc);
  d_roi.upload(h_roi); d_mask.upload(h_mask);
  d_vdv.resize(hw); d_vnc.resize(3 * hw);

  GeometryLossRunner runner;
  auto run_pass2 = [&](const std::vector<uint8_t>& mask, const std::vector<float>& alpha_vec,
                       std::vector<float>& out_vdv, std::vector<float>& out_vnc) -> float {
    d_mask.upload(mask); d_a.upload(alpha_vec);
    GeometryLossConfig cfg{};
    cfg.use_depth_loss = false;
    cfg.use_normal_loss = false;
    cfg.normal_consistency_weight = 0.005f;
    cfg.depth_distortion_weight = 0.0f;
    cfg.use_mask = true;

    GeometryLossInput in{};
    in.width = W; in.height = H; in.cam = cam;
    in.alpha = d_a.data(); in.expected_depth = d_ed.data(); in.median_depth = d_med.data();
    in.normal_cam = d_nc.data(); in.roi_weight = d_roi.data(); in.mask_band = d_mask.data();

    GeometryLossOutput out{};
    out.v_expected_depth_value_only = d_vdv.data();
    out.v_normal_cam_value_only = d_vnc.data();
    runner.compute(cfg, in, out);
    d_vdv.download(out_vdv); d_vnc.download(out_vnc);
    return out.normal_loss;
  };

  std::vector<float> vdv, vnc;
  const float loss = run_pass2(h_mask, h_a, vdv, vnc);
  const Vec3d nr0{h_nc[0 * hw + 8 * W + 8], h_nc[1 * hw + 8 * W + 8], h_nc[2 * hw + 8 * W + 8]};
  const double ref_loss = eval_nc_pixel_f64(nr0);
  EXPECT_NEAR(double(loss), ref_loss, 1e-4 * std::max(ref_loss, 1e-9));
  for (float v : vdv) EXPECT_FLOAT_EQ(v, 0.0f);  // Stop-grad on depth!

  const double eps = 1e-5;
  const double fd_x = (eval_nc_pixel_f64({nr0.x + eps, nr0.y, nr0.z}) - eval_nc_pixel_f64({nr0.x - eps, nr0.y, nr0.z})) / (2.0 * eps);
  const double fd_y = (eval_nc_pixel_f64({nr0.x, nr0.y + eps, nr0.z}) - eval_nc_pixel_f64({nr0.x, nr0.y - eps, nr0.z})) / (2.0 * eps);
  const double fd_z = (eval_nc_pixel_f64({nr0.x, nr0.y, nr0.z + eps}) - eval_nc_pixel_f64({nr0.x, nr0.y, nr0.z - eps})) / (2.0 * eps);
  EXPECT_NEAR(double(vnc[0 * hw + 8 * W + 8]), fd_x, 2e-3 * std::abs(fd_x) + 1e-9);
  EXPECT_NEAR(double(vnc[1 * hw + 8 * W + 8]), fd_y, 2e-3 * std::abs(fd_y) + 1e-9);
  EXPECT_NEAR(double(vnc[2 * hw + 8 * W + 8]), fd_z, 2e-3 * std::abs(fd_z) + 1e-9);

  // Transition band and alpha < 0.85 cleanly skip!
  auto mask_trans = h_mask;
  mask_trans[8 * W + 8] = static_cast<uint8_t>(MaskBand::Transition);
  EXPECT_FLOAT_EQ(run_pass2(mask_trans, h_a, vdv, vnc), 0.0f);

  auto a_low = h_a;
  a_low[8 * W + 8] = 0.80f;
  EXPECT_FLOAT_EQ(run_pass2(h_mask, a_low, vdv, vnc), 0.0f);
}

TEST(GeometryLossRouteBTest, IntrinsicNormalConsistencyUsesExpectedDepthStopGrad) {
  constexpr int W = 16, H = 16;
  constexpr int hw = W * H;

  raster::CameraViewPod cam{};
  cam.model_id = 1;
  cam.width = W; cam.height = H;
  cam.fx = 20.0f; cam.fy = 20.0f; cam.cx = 8.0f; cam.cy = 8.0f;
  cam.R_w2c[0] = cam.R_w2c[4] = cam.R_w2c[8] = 1.0f;

  // Flat plane at expected_depth/alpha = 3.0m (matching median_depth = 3.0m) -> n_d^exp = (0, 0, -1);
  // splat normal n_r tilted (+0.6, 0, -0.8); pixel (6, 8) has multi-layer mismatch (d_med = 2.0m) -> skipped!
  std::vector<float> h_a(hw, 0.95f), h_ed(hw, 0.95f * 3.0f), h_med(hw, 3.0f), h_nc(3 * hw, 0.0f);
  h_med[8 * W + 6] = 2.0f;  // Multi-layer mismatch -> single-surface coherence gate rejects!
  for (int i = 0; i < hw; ++i) {
    h_nc[0 * hw + i] = 0.6f;
    h_nc[2 * hw + i] = -0.8f;
  }
  std::vector<uint8_t> h_mask(hw, static_cast<uint8_t>(MaskBand::Solid));

  GpuBuffer<float> d_a, d_ed, d_med, d_nc, d_vdv, d_vmed, d_vnc;
  GpuBuffer<uint8_t> d_mask;
  d_a.upload(h_a); d_ed.upload(h_ed); d_med.upload(h_med); d_nc.upload(h_nc); d_mask.upload(h_mask);
  d_vdv.resize(hw); d_vmed.resize(hw); d_vnc.resize(3 * hw);

  GeometryLossConfig cfg{};
  cfg.use_depth_loss = false;
  cfg.use_normal_loss = false;         // External normal OFF & normal_oct16 == nullptr!
  cfg.normal_consistency_weight = 0.005f;
  cfg.depth_distortion_weight = 0.0f;
  cfg.total_iterations = 1000;
  cfg.use_mask = true;

  GeometryLossInput in{};
  in.iter = 900;  // 90% late training: intrinsic consistency stays at full 1.0x!
  in.width = W; in.height = H;
  in.cam = cam;
  in.alpha = d_a.data(); in.expected_depth = d_ed.data(); in.median_depth = d_med.data();
  in.normal_cam = d_nc.data(); in.mask_band = d_mask.data();

  GeometryLossOutput out{};
  out.v_expected_depth_value_only = d_vdv.data();
  out.v_median_depth = d_vmed.data();
  out.v_normal_cam_value_only = d_vnc.data();

  GeometryLossRunner runner;
  runner.compute(cfg, in, out);

  std::vector<float> h_vdv, h_vmed, h_vnc;
  d_vdv.download(h_vdv); d_vmed.download(h_vmed); d_vnc.download(h_vnc);

  EXPECT_GT(out.normal_loss, 1e-6f);
  // Stop-gradient on depth: ZERO gradient written to v_expected_depth_value_only or v_median_depth!
  for (float v : h_vdv) EXPECT_FLOAT_EQ(v, 0.0f);
  for (float v : h_vmed) EXPECT_FLOAT_EQ(v, 0.0f);
  // Coherent pixel (8, 8): n_r=(0.6, 0, -0.8) pushed toward n_d=(0, 0, -1)
  EXPECT_GT(h_vnc[0 * hw + 8 * W + 8], 1e-6f);
  EXPECT_GT(h_vnc[2 * hw + 8 * W + 8], 1e-6f);
  // Multi-layer mismatch pixel (6, 8) cleanly skipped!
  EXPECT_FLOAT_EQ(h_vnc[0 * hw + 8 * W + 6], 0.0f);
}

TEST(GeometryLossRouteBTest, RenderedDepthDistortionWorksInLasHolesAndScalesTransition) {
  constexpr int W = 16, H = 16;
  constexpr int hw = W * H;

  // Prior depth is smooth at x<12 (3.0m) with a sharp >3.5% discontinuity at x=12 (6.0m)
  constexpr float d_min = 0.5f, d_max = 10.0f;
  std::vector<uint16_t> h_du16(hw, encode_depth_u16(3.0f, d_min, d_max));
  for (int y = 0; y < H; ++y) {
    for (int x = 12; x < W; ++x) {
      h_du16[y * W + x] = encode_depth_u16(6.0f, d_min, d_max);
    }
  }
  std::vector<float> h_a(hw, 0.90f);
  std::vector<float> h_ed(hw, 0.90f * 3.0f);
  std::vector<float> h_med(hw, 2.7f);
  std::vector<float> h_m2(hw, 0.90f * 10.5f);  // Variance > 0
  std::vector<uint8_t> h_mask(hw, static_cast<uint8_t>(MaskBand::Solid));
  // Left columns x < 5 are Transition
  for (int y = 0; y < H; ++y) {
    for (int x = 0; x < 5; ++x) h_mask[y * W + x] = static_cast<uint8_t>(MaskBand::Transition);
  }

  GpuBuffer<float> d_a, d_ed, d_med, d_m2, d_va, d_vdc, d_vmed, d_vdm2;
  GpuBuffer<uint16_t> d_du16;
  GpuBuffer<uint8_t> d_mask;
  d_a.upload(h_a); d_ed.upload(h_ed); d_med.upload(h_med); d_m2.upload(h_m2);
  d_du16.upload(h_du16); d_mask.upload(h_mask);
  d_va.resize(hw); d_vdc.resize(hw); d_vmed.resize(hw); d_vdm2.resize(hw);

  GeometryLossRunner runner;
  auto run_dist = [&](int iter, std::vector<float>& out_vdm2) -> float {
    d_va.zero();
    GeometryLossConfig cfg{};
    cfg.use_depth_loss = false;
    cfg.use_normal_loss = false;
    cfg.normal_consistency_weight = 0.0f;
    cfg.depth_distortion_weight = 0.015f;
    cfg.total_iterations = 1000;
    cfg.geom_ramp_start_iter = 80;
    cfg.geom_ramp_iters = 70;
    cfg.use_mask = true;

    GeometryLossInput in{};
    in.iter = iter; in.width = W; in.height = H; in.sup_width = W; in.sup_height = H;
    in.depth_min_m = d_min; in.depth_max_m = d_max;
    in.alpha = d_a.data(); in.expected_depth = d_ed.data();
    in.median_depth = d_med.data(); in.depth_m2 = d_m2.data();
    in.mask_band = d_mask.data(); in.depth_u16 = d_du16.data();

    GeometryLossOutput out{};
    out.v_alpha = d_va.data();
    out.v_expected_depth_coupled = d_vdc.data();
    out.v_median_depth = d_vmed.data();
    out.v_depth_m2 = d_vdm2.data();
    runner.compute(cfg, in, out);
    d_vdm2.download(out_vdm2);
    return out.distortion_loss;
  };

  std::vector<float> vdm2_mid, vdm2_late;
  const float l_mid = run_dist(300, vdm2_mid);   // 30%: 1.0x
  const float l_late = run_dist(1000, vdm2_late); // 100%: steady 1.0x (v1.2.4)

  const int p_solid = 8 * W + 8;
  const int p_trans = 8 * W + 2;
  const int p_jump = 8 * W + 11;

  EXPECT_GT(l_mid, 1e-6f);
  EXPECT_GT(vdm2_mid[p_solid], 1e-6f);
  // Transition scaled by 0.33x relative to Solid
  EXPECT_NEAR(vdm2_mid[p_trans], 0.33f * vdm2_mid[p_solid], 1e-6f);
  // Prior depth jump pixel (x=11 next to 3m->6m step) cleanly skipped!
  EXPECT_FLOAT_EQ(vdm2_mid[p_jump], 0.0f);
  // Steady 1.0x schedule matching v1.2.4
  EXPECT_NEAR(l_late, l_mid, 1e-5f);
  EXPECT_NEAR(vdm2_late[p_solid], vdm2_mid[p_solid], 1e-6f);
}

}  // namespace
}  // namespace geosun::splat
