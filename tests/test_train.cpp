/* Copyright (c) 2026 Geosun. All rights reserved. */

#include "base/cuda_check.hpp"
#include "base/gpu_buffer.hpp"
#include "base/phase_arena.hpp"
#include "engine/appearance/physical_appearance_chain.hpp"
#include "engine/density/mrnf_controller.hpp"
#include "engine/eval/evaluator.hpp"
#include "engine/losses/geometry_losses.hpp"
#include "engine/losses/grazing_surfel_prior.hpp"
#include "engine/losses/photometric_losses.hpp"
#include "engine/optim/joint_adam_optimizer.hpp"
#include "engine/trainer.hpp"
#include "app/training_session.hpp"
#include "io/sog_io.hpp"

#include <gtest/gtest.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <numeric>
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
// 3. 4-band MaskBand + octahedral normal + metric depth/behind_surface tests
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
  GpuBuffer<float> d_v_alpha, d_v_dc, d_v_dv, d_v_dm2, d_v_ncam, d_bk;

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
  d_bk.resize(hw);

  GeometryLossConfig cfg{};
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
  out.behind_surface_limit = d_bk.data();

  d_v_alpha.zero();
  GeometryLossRunner runner;
  runner.compute(cfg, in, out);

  std::vector<float> g_va, g_dc, g_dv, g_vn, bk;
  d_v_alpha.download(g_va);
  d_v_dc.download(g_dc);
  d_v_dv.download(g_dv);
  d_v_ncam.download(g_vn);
  d_bk.download(bk);

  // Value-only verification at interior pixel (8, 8): zero coupled & zero alpha grad from depth/normal!
  EXPECT_FLOAT_EQ(g_va[8 * W + 8], 0.0f);
  EXPECT_FLOAT_EQ(g_dc[8 * W + 8], 0.0f);
  EXPECT_NE(g_dv[8 * W + 8], 0.0f);
  EXPECT_GT(bk[8 * W + 8], 4.1f);
  EXPECT_FLOAT_EQ(bk[2 * W + 2], 0.0f);  // Ignore disabled

  // Behind-surface penetration pixel (12, 12) receives negative v_alpha (front seal pushing alpha up!)
  EXPECT_LT(g_va[12 * W + 12], 0.0f);

  // Central finite-difference check on value_only depth and normal_cam
  const float eps = 1e-4f;
  const int p_idx = 8 * W + 8;
  float ed0 = h_ed[p_idx];
  GSPLAT_CUDA_CHECK(cudaMemcpy(d_ed.data() + p_idx, &(ed0 += eps), sizeof(float), cudaMemcpyHostToDevice));
  d_v_alpha.zero();
  runner.compute(cfg, in, out);
  float dp = out.depth_loss + out.free_space_loss;
  ed0 = h_ed[p_idx] - eps;
  GSPLAT_CUDA_CHECK(cudaMemcpy(d_ed.data() + p_idx, &ed0, sizeof(float), cudaMemcpyHostToDevice));
  d_v_alpha.zero();
  runner.compute(cfg, in, out);
  float dm = out.depth_loss + out.free_space_loss;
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

  // GrazingSurfelPrior: 4mm floor + erank_reg needle penalty + SB full-beta chroma decay
  const int N = 3;
  std::vector<float> means = {0, 0, 0, 0.05f, 0, 0, -0.05f, 0, 0};
  std::vector<float> quats = {1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0};
  // Splat 0: needle (erank < 2), Splat 1: thin disc (< 4mm), Splat 2: thick disc (> 4mm)
  std::vector<float> scales = {
      std::log(0.2f), std::log(0.01f), std::log(0.01f),
      std::log(0.05f), std::log(0.05f), std::log(0.002f),
      std::log(0.05f), std::log(0.05f), std::log(0.020f)};
  std::vector<float> opacs(N, 0.0f);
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

  GrazingSurfelPrior surfel;
  surfel.ensure_capacity(N);

  SplatRegularizerConfig rcfg{};
  rcfg.scale_reg = 0.0f;
  rcfg.opacity_reg = 0.0f;
  rcfg.dc_reg = 0.0f;
  rcfg.erank_reg = 1.0f;
  rcfg.grazing_weight = 1.0f;
  rcfg.sb_color_reg = 0.0f;
  rcfg.sb_chroma_reg = 1.0f;

  SplatRegularizerInput rin{};
  rin.iter = 500;
  rin.count = N;
  rin.cam_pos[2] = 2.0f;  // Front view (cos ~ 1 -> front_thick_scale = 0.35)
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

  surfel.accumulate(rcfg, rin, rout);

  std::vector<float> h_vs, h_vsb;
  vs.download(h_vs);
  vsb.download(h_vsb);

  // Needle splat 0 has erank < 2 -> expands minor axes (negative grad on log_scale[1,2])
  EXPECT_LT(h_vs[0 * 3 + 1], 0.0f);
  // Splat 1 (< 4mm thickness floor) has zero thickness penalty on z axis
  EXPECT_NEAR(h_vs[1 * 3 + 2], 0.0f, 1e-6f);
  // Splat 2 (> 4mm) receives positive thickness shrinkage gradient on z axis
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
  EXPECT_NEAR(mrnf.view_scaled_half_life(), 3000.0f, 1e-3f);  // max(800, 0.75 * 4000)
  EXPECT_EQ(mrnf.delayed_retirement_iters(), 3000);

  // Test max_cap exchange with 4 active splats at max_cap = 4
  MrnfController mrnf_ex;
  mrnf_ex.init(4, 4, 100, cam_centers);  // delay = 800
  EXPECT_NEAR(mrnf_ex.view_scaled_half_life(), 800.0f, 1e-3f);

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
  g_bd.resize(4); g_bd.zero();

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
  mb.behind_distrust_accum = g_bd.data();
  mb.rendered_count_accum = g_rc.data();

  MrnfConfig mcfg{};
  mcfg.max_cap = 4;
  mcfg.refine_every = 100;
  mcfg.split_error_thresh = 0.05f;
  mcfg.camera_capsule_radius_m = 0.15f;

  GpuBuffer<int> reset_slots, surfel_map;
  MrnfRefineStats rstats = mrnf_ex.refine(900, mcfg, OrientedCropBox{}, mb, reset_slots, surfel_map);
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
  std::vector<float> opacs(N, 1.0f);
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

  GrazingSurfelPrior surfel;
  surfel.init_from_points(dm.data(), N, N, 0.25f);

  SplatRegularizerConfig rcfg{};
  rcfg.opacity_reg = 0.05f;
  rcfg.scale_reg = 0.05f;
  rcfg.erank_reg = 0.05f;
  rcfg.dc_reg = 0.05f;
  rcfg.grazing_weight = 0.05f;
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
  surfel.accumulate(rcfg, rin, rout);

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
  EXPECT_NE(op_after[0], 1.0f);
  for (int i = 1; i < N; ++i) {
    EXPECT_EQ(op_after[i], 1.0f);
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
  std::vector<float> orig_bd = {0.1f, 0.2f, 0.3f, 0.4f, 77.0f, 77.0f, 77.0f, 77.0f};
  std::vector<uint32_t> orig_rc = {11u, 22u, 33u, 44u, 66u, 66u, 66u, 66u};
  std::vector<float> orig_share = {0.01f, 0.02f, 0.03f, 0.04f, 0.55f, 0.55f, 0.55f, 0.55f};
  std::vector<float> orig_blend = {0.11f, 0.22f, 0.33f, 0.44f, 0.66f, 0.66f, 0.66f, 0.66f};

  GpuBuffer<float> dm, dq, ds, dop, dsh, d_err, d_w, d_bd, d_share, d_blend;
  GpuBuffer<uint8_t> dfree;
  GpuBuffer<uint32_t> d_rc;
  dm.upload(h_means); dq.upload(h_quats); ds.upload(h_scales);
  dop.upload(h_opac); dsh.upload(h_sh0); dfree.upload(h_free);
  d_err.upload(orig_err); d_w.upload(orig_w); d_bd.upload(orig_bd);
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
  mb.behind_distrust_accum = d_bd.data();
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

  std::vector<float> g_err, g_w, g_bd, g_share, g_blend;
  std::vector<uint32_t> g_rc;
  d_err.download(g_err); d_w.download(g_w); d_bd.download(g_bd);
  d_rc.download(g_rc); d_share.download(g_share); d_blend.download(g_blend);

  for (int i = 0; i < active; ++i) {
    int old_i = h_map[i];
    EXPECT_FLOAT_EQ(g_err[i], orig_err[old_i]);
    EXPECT_FLOAT_EQ(g_w[i], orig_w[old_i]);
    EXPECT_FLOAT_EQ(g_bd[i], orig_bd[old_i]);
    EXPECT_EQ(g_rc[i], orig_rc[old_i]);
    EXPECT_FLOAT_EQ(g_share[i], orig_share[old_i]);
    EXPECT_FLOAT_EQ(g_blend[i], orig_blend[old_i]);
  }
  for (int i = active; i < cap; ++i) {
    EXPECT_EQ(g_err[i], 0.0f);
    EXPECT_EQ(g_w[i], 0.0f);
    EXPECT_EQ(g_bd[i], 0.0f);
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

  // 2. Large-coord local PCA (10000, 10000, 10000) + non-unit quaternion VJP finite diff
  {
    std::vector<float> pts;
    for (int y = 0; y < 8; ++y) {
      for (int x = 0; x < 8; ++x) {
        pts.push_back(10000.0f + float(x) * 0.03f);
        pts.push_back(10000.0f + float(y) * 0.03f);
        pts.push_back(10000.0f + float(x) * 0.001f);
      }
    }
    const int M = int(pts.size() / 3);
    GpuBuffer<float> d_pts;
    d_pts.upload(pts);

    GrazingSurfelPrior surfel;
    surfel.init_from_points(d_pts.data(), M, M, 0.25f);

    std::vector<uint8_t> hs;
    std::vector<float> anchors, normals;
    GpuBuffer<uint8_t> h_wrap;
    hs.resize(M); anchors.resize(M * 3); normals.resize(M * 3);
    GSPLAT_CUDA_CHECK(cudaMemcpy(hs.data(), surfel.has_surfel_data(), M, cudaMemcpyDeviceToHost));
    GSPLAT_CUDA_CHECK(cudaMemcpy(anchors.data(), surfel.surfel_anchors_data(), M * 3 * sizeof(float), cudaMemcpyDeviceToHost));
    GSPLAT_CUDA_CHECK(cudaMemcpy(normals.data(), surfel.surfel_normals_data(), M * 3 * sizeof(float), cudaMemcpyDeviceToHost));
    EXPECT_EQ(hs[27], 1u);
    EXPECT_NEAR(std::abs(normals[27 * 3 + 2]), 1.0f, 0.08f);
    EXPECT_NEAR(anchors[27 * 3 + 2], 10000.0f, 0.05f);

    // Non-unit quaternion ||q|| = 2.0 on center point 27
    std::vector<float> hq(M * 4, 0.0f), hscl(M * 3, std::log(0.05f)), hop(M, 2.0f), hsh(M * 3, 0.0f);
    for (int i = 0; i < M; ++i) {
      hq[i * 4 + 0] = 1.0f;
      hscl[i * 3 + 2] = std::log(0.01f);
    }
    hq[27 * 4 + 0] = 1.2f; hq[27 * 4 + 1] = -0.6f; hq[27 * 4 + 2] = 0.8f; hq[27 * 4 + 3] = 0.4f;

    std::vector<uint8_t> h_touch(M, 0);
    h_touch[27] = 1;
    GpuBuffer<float> dq, ds, dop, dsh, vm, vq, vs, vop, vsh;
    GpuBuffer<uint8_t> dtouch;
    dq.upload(hq); ds.upload(hscl); dop.upload(hop); dsh.upload(hsh); dtouch.upload(h_touch);
    vm.resize(M * 3); vq.resize(M * 4); vs.resize(M * 3); vop.resize(M); vsh.resize(M * 3);

    SplatRegularizerConfig rcfg{};
    rcfg.scale_reg = 0.0f; rcfg.opacity_reg = 0.0f; rcfg.erank_reg = 0.0f; rcfg.dc_reg = 0.0f;
    rcfg.grazing_weight = 10.0f;
    rcfg.crop_to_cropbox = false;

    SplatRegularizerInput rin{};
    rin.iter = 500; rin.count = M;
    rin.cam_pos[0] = 10000.0f; rin.cam_pos[1] = 10000.0f; rin.cam_pos[2] = 10002.0f;
    rin.means = d_pts.data(); rin.quats = dq.data(); rin.log_scales = ds.data();
    rin.logit_opacities = dop.data(); rin.sh0 = dsh.data(); rin.splat_touched = dtouch.data();

    SplatRegularizerGradOut rout{};
    rout.v_means = vm.data(); rout.v_quats = vq.data(); rout.v_log_scales = vs.data();
    rout.v_logit_opacities = vop.data(); rout.v_sh0 = vsh.data();

    vq.zero();
    surfel.accumulate(rcfg, rin, rout);
    std::vector<float> g_vq;
    vq.download(g_vq);

    const float eps = 1e-3f;
    for (int d = 0; d < 4; ++d) {
      float q0 = hq[27 * 4 + d];
      float qp = q0 + eps, qm = q0 - eps;
      GSPLAT_CUDA_CHECK(cudaMemcpy(dq.data() + 27 * 4 + d, &qp, sizeof(float), cudaMemcpyHostToDevice));
      surfel.accumulate(rcfg, rin, rout);
      float lp = rout.surfel_loss;
      GSPLAT_CUDA_CHECK(cudaMemcpy(dq.data() + 27 * 4 + d, &qm, sizeof(float), cudaMemcpyHostToDevice));
      surfel.accumulate(rcfg, rin, rout);
      float lm = rout.surfel_loss;
      GSPLAT_CUDA_CHECK(cudaMemcpy(dq.data() + 27 * 4 + d, &q0, sizeof(float), cudaMemcpyHostToDevice));
      float fd = (lp - lm) / (2.0f * eps);
      EXPECT_NEAR(g_vq[27 * 4 + d], fd, 5e-3f);
    }
  }
}

TEST(RegressionTest, MrnfSafeCameraCapsulesBehindGuardAndParallelSplit) {
  const int N = 6;
  // Two cameras 10m apart -> NO tunnel linking (0,0,0) and (10,0,0)!
  const std::vector<float> cams = {0.0f, 0.0f, 0.0f, 10.0f, 0.0f, 0.0f};
  std::vector<float> means = {
      0.05f, 0.0f, 0.0f,  // 0: inside cam0 sphere -> pruned by capsule!
      5.0f, 0.0f, 0.0f,   // 1: midpoint between far cameras -> MUST NOT be pruned!
      2.0f, 0.0f, 2.0f,   // 2: behind-surface ghost (bd_acc=0.8, w_acc=1.0, fc_acc=0.0)
      2.0f, 0.5f, 2.0f,   // 3: front-confirmed high bd splat (fc_acc=0.6 >= 0.5*bd_acc) -> NOT pruned!
      2.0f, -0.5f, 2.0f,  // 4: retiree
      2.2f, 0.0f, 2.0f};  // 5: outside cropbox split parent

  std::vector<float> scales(N * 3, std::log(0.1f));
  std::vector<float> quats(N * 4, 0.0f);
  for (int i = 0; i < N; ++i) quats[i * 4 + 0] = 1.0f;
  std::vector<float> opac(N, 1.0f), sh0(N * 3, 0.3f);
  std::vector<uint8_t> free_mask(N, 0);
  std::vector<float> err = {0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 1.0f};
  std::vector<float> w = {1.0f, 1.0f, 1.0f, 1.0f, 1e-3f, 1.0f};
  std::vector<float> bd = {0.0f, 0.0f, 0.8f, 0.8f, 0.0f, 0.0f};
  std::vector<float> fc = {0.0f, 0.0f, 0.0f, 0.6f, 0.0f, 0.0f};
  std::vector<float> bp = {0.5f, 0.5f, 0.5f, 0.5f, 1e-4f, 0.5f};
  std::vector<uint32_t> rc(N, 5u);

  GpuBuffer<float> gm, gq, gs, gop, gsh, gerr, gw, gbd, gfc, gbp;
  GpuBuffer<uint8_t> gf;
  GpuBuffer<uint32_t> grc;
  gm.upload(means); gq.upload(quats); gs.upload(scales); gop.upload(opac); gsh.upload(sh0);
  gf.upload(free_mask); gerr.upload(err); gw.upload(w); gbd.upload(bd); gfc.upload(fc);
  gbp.upload(bp); grc.upload(rc);

  MrnfModelBuffers mb{};
  mb.count = N; mb.num_sb_lobes = 0; mb.scene_scale = 2.0f;
  mb.means = gm.data(); mb.quats = gq.data(); mb.log_scales = gs.data();
  mb.logit_opacities = gop.data(); mb.sh0 = gsh.data(); mb.free_mask = gf.data();
  mb.splat_error_accum = gerr.data(); mb.splat_weight_accum = gw.data();
  mb.behind_distrust_accum = gbd.data(); mb.front_confirm_accum = gfc.data();
  mb.blend_peak_accum = gbp.data(); mb.rendered_count_accum = grc.data();

  MrnfController mrnf;
  mrnf.init(N, N, 100, cams);

  MrnfConfig cfg{};
  cfg.max_cap = N;
  cfg.refine_every = 100;
  cfg.behind_start_iter = 1000;
  cfg.split_error_thresh = 0.05f;
  cfg.camera_capsule_radius_m = 0.15f;

  OrientedCropBox box{};
  box.enabled = true;
  box.center[0] = 3.0f; box.center[2] = 1.0f;
  box.half_extent[0] = 2.5f; box.half_extent[1] = 2.0f; box.half_extent[2] = 2.0f;

  GpuBuffer<int> reset_slots, surfel_map;

  // Before behind_start_iter: splat 0 pruned by capsule, splat 1 midpoint survives, splat 2 & 3 survive!
  MrnfRefineStats s1 = mrnf.refine(500, cfg, box, mb, reset_slots, surfel_map);
  EXPECT_EQ(s1.pruned_capsule, 1);
  EXPECT_EQ(s1.pruned_dead_ghosts, 0);
  std::vector<uint8_t> hf;
  gf.download(hf);
  EXPECT_EQ(hf[0], 0u);  // Refilled by split from slot 3 or 5
  EXPECT_EQ(hf[1], 0u);  // Midpoint survived!

  // Re-upload parameters & accumulators and run at iter = 1200 >= behind_start_iter:
  // splat 0 pruned by capsule, splat 2 pruned as ghost, splat 3 protected!
  gm.upload(means); gs.upload(scales); gop.upload(opac);
  gf.upload(free_mask); gerr.upload(err); gw.upload(w); gbd.upload(bd); gfc.upload(fc);
  gbp.upload(bp); grc.upload(rc);
  mb.count = N;
  MrnfRefineStats s2 = mrnf.refine(1200, cfg, box, mb, reset_slots, surfel_map);
  EXPECT_EQ(s2.pruned_capsule, 1);
  EXPECT_EQ(s2.pruned_dead_ghosts, 1);  // Only splat 2!
  EXPECT_GE(s2.split_created, 2);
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

  // 2. Coupled free_space v_alpha finite difference verification
  {
    const int W = 16, H = 16;
    const int hw = W * H;
    const float d_min = 0.5f, d_max = 10.0f;
    std::vector<float> h_a(hw, 0.6f), h_ed(hw, 0.6f * 1.5f);
    std::vector<uint16_t> h_du16(hw, encode_depth_u16(5.0f, d_min, d_max));
    std::vector<uint8_t> h_mask(hw, uint8_t(MaskBand::Solid));

    GpuBuffer<float> da, ded, dva, dvdc;
    GpuBuffer<uint16_t> ddu;
    GpuBuffer<uint8_t> dmask;
    da.upload(h_a); ded.upload(h_ed); ddu.upload(h_du16); dmask.upload(h_mask);
    dva.resize(hw); dvdc.resize(hw);

    GeometryLossConfig cfg{};
    cfg.use_depth_loss = true;
    cfg.depth_loss_weight = 2.0f;
    cfg.free_space_weight = 0.5f;
    cfg.behind_surface_weight = 0.0f;
    cfg.use_normal_loss = false;
    cfg.depth_distortion_weight = 0.0f;
    cfg.value_only_geometry_grad = false;  // Coupled!

    GeometryLossInput in{};
    in.width = W; in.height = H; in.sup_width = W; in.sup_height = H;
    in.depth_min_m = d_min; in.depth_max_m = d_max;
    in.alpha = da.data(); in.expected_depth = ded.data();
    in.depth_u16 = ddu.data(); in.mask_band = dmask.data();

    GeometryLossOutput out{};
    out.v_alpha = dva.data();
    out.v_expected_depth_coupled = dvdc.data();

    dva.zero();
    GeometryLossRunner runner;
    runner.compute(cfg, in, out);
    std::vector<float> g_va;
    dva.download(g_va);

    const int p = 8 * W + 8;
    const float eps = 1e-4f;
    auto eval_geo = [&](float aval) {
      GSPLAT_CUDA_CHECK(cudaMemcpy(da.data() + p, &aval, sizeof(float), cudaMemcpyHostToDevice));
      dva.zero();
      runner.compute(cfg, in, out);
      return out.depth_loss + out.free_space_loss;
    };
    float lp = eval_geo(h_a[p] + eps);
    float lm = eval_geo(h_a[p] - eps);
    float fd = (lp - lm) / (2.0f * eps);
    EXPECT_NEAR(g_va[p], fd, 5e-4f);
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

  // 2. SOG with background preserves large skybox shell scales + antialias=true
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

    // Check raw STORE archive contains "\"antialias\":true"
    std::ifstream ifs(sog_bg_path, std::ios::binary | std::ios::ate);
    ASSERT_TRUE(ifs.good());
    const size_t fsz = size_t(ifs.tellg());
    ifs.seekg(0, std::ios::beg);
    std::string raw(fsz, '\0');
    ifs.read(raw.data(), std::streamsize(fsz));
    EXPECT_NE(raw.find("\"antialias\":true"), std::string::npos);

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

TEST(LossesAndPriorsTest, GrazingSurfelOpacityTermSign) {
  // 6 coplanar points on z = 0 forming a valid LAS surfel neighborhood so has_surfel[0] == 1
  const int N = 6;
  std::vector<float> means = {
      0.0f, 0.0f, 0.0f,
      0.05f, 0.0f, 0.0f,
      -0.05f, 0.0f, 0.0f,
      0.0f, 0.05f, 0.0f,
      0.0f, -0.05f, 0.0f,
      0.05f, 0.05f, 0.0f};
  std::vector<float> quats(N * 4, 0.0f);
  std::vector<float> scales(N * 3, 0.0f);
  for (int i = 0; i < N; ++i) {
    quats[i * 4 + 0] = 1.0f;
    scales[i * 3 + 0] = std::log(0.10f);
    scales[i * 3 + 1] = std::log(0.10f);
    scales[i * 3 + 2] = std::log(0.002f);
  }
  std::vector<float> opacs(N, -2.0f);  // sigmoid(-2) ~ 0.119 < 0.78
  std::vector<float> sh0(N * 3, 0.0f);
  std::vector<float> sb(N * 12, 0.0f);

  GpuBuffer<float> dm, dq, ds, dop, dsh, dsb;
  GpuBuffer<float> vm, vq, vs, vop, vsh, vsb;
  dm.upload(means); dq.upload(quats); ds.upload(scales); dop.upload(opacs); dsh.upload(sh0); dsb.upload(sb);
  vm.resize(N * 3); vm.zero();
  vq.resize(N * 4); vq.zero();
  vs.resize(N * 3); vs.zero();
  vop.resize(N); vop.zero();
  vsh.resize(N * 3); vsh.zero();
  vsb.resize(N * 12); vsb.zero();

  GrazingSurfelPrior surfel;
  surfel.init_from_points(dm.data(), N, N, 0.25f);

  SplatRegularizerConfig rcfg{};
  rcfg.scale_reg = 0.0f;
  rcfg.opacity_reg = 0.0f;
  rcfg.dc_reg = 0.0f;
  rcfg.erank_reg = 0.0f;
  rcfg.grazing_weight = 1.0f;
  rcfg.sb_color_reg = 0.0f;
  rcfg.sb_chroma_reg = 0.0f;

  SplatRegularizerInput rin{};
  rin.iter = 500;
  rin.count = N;
  rin.cam_pos[0] = 2.0f;
  rin.cam_pos[1] = 0.0f;
  rin.cam_pos[2] = 0.05f;
  rin.means = dm.data();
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

  surfel.accumulate(rcfg, rin, rout);

  std::vector<float> h_vop;
  vop.download(h_vop);
  // Negative grad on logit_opacities pushes opacity UP toward 0.78 during Adam descent!
  EXPECT_LT(h_vop[0], -1e-4f);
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

  GpuBuffer<float> g_m, g_q, g_s, g_op, g_sh, g_err, g_w, g_bd;
  GpuBuffer<uint8_t> g_f;
  GpuBuffer<uint32_t> g_rc;
  g_m.upload(means); g_q.upload(quats); g_s.upload(scales);
  g_op.upload(opacs); g_sh.upload(sh0); g_f.upload(free_mask);
  g_err.upload(err); g_w.upload(w); g_rc.upload(rcnt);
  g_bd.resize(cap); g_bd.zero();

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
  mb.behind_distrust_accum = g_bd.data();
  mb.rendered_count_accum = g_rc.data();

  MrnfConfig mcfg{};
  mcfg.max_cap = 4;
  mcfg.refine_every = 100;
  mcfg.split_error_thresh = 0.05f;

  GpuBuffer<int> reset_slots, surfel_map;
  MrnfRefineStats stats = mrnf.refine(200, mcfg, OrientedCropBox{}, mb, reset_slots, surfel_map);
  ASSERT_EQ(stats.split_created, 1);
  ASSERT_EQ(mb.count, 2);

  std::vector<float> out_s, out_op;
  g_s.download(out_s);
  g_op.download(out_op);
  const float expected_op = 1.0f - std::sqrt(1.0f - 0.5f);
  for (int idx : {0, 1}) {
    EXPECT_NEAR(std::exp(out_s[idx * 3 + 0]), 0.40f * 0.7f, 1e-4f);  // k_max * 0.7
    EXPECT_NEAR(std::exp(out_s[idx * 3 + 1]), 0.20f, 1e-4f);         // k_mid unchanged
    EXPECT_NEAR(std::exp(out_s[idx * 3 + 2]), 0.02f * 0.7f, 1e-4f);  // k_min * 0.7
    const float got_op = 1.0f / (1.0f + std::exp(-out_op[idx]));
    EXPECT_NEAR(got_op, expected_op, 1e-4f);
  }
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

  GpuBuffer<float> g_m, g_q, g_s, g_op, g_sh, g_err, g_w, g_bd, g_bp;
  GpuBuffer<uint8_t> g_f;
  GpuBuffer<uint32_t> g_rc;
  g_m.upload(means); g_q.upload(quats); g_s.upload(scales);
  g_op.upload(opacs); g_sh.upload(sh0); g_f.upload(free_mask);
  g_err.upload(err); g_w.upload(w); g_bp.upload(bp); g_rc.upload(rcnt);
  g_bd.resize(cap); g_bd.zero();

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
  mb.behind_distrust_accum = g_bd.data();
  mb.blend_peak_accum = g_bp.data();
  mb.rendered_count_accum = g_rc.data();

  MrnfConfig mcfg{};
  mcfg.max_cap = cap;
  mcfg.refine_every = 100;
  mcfg.split_error_thresh = 0.05f;
  mcfg.opacity_decay = 0.0f;
  mcfg.scale_decay = 0.0f;
  mcfg.means_noise_weight = 0.0f;

  GpuBuffer<int> reset_slots, surfel_map;
  MrnfRefineStats stats = mrnf.refine(2000, mcfg, OrientedCropBox{}, mb, reset_slots, surfel_map);
  EXPECT_EQ(stats.retired_low_peak, 0);
  ASSERT_EQ(stats.split_created, 1);

  std::vector<float> out_s, out_op;
  g_s.download(out_s);
  g_op.download(out_op);
  EXPECT_NEAR(std::exp(out_s[0]), 0.40f * 0.5f, 1e-4f);
  EXPECT_NEAR(std::exp(out_s[1]), 0.20f * 0.85f, 1e-4f);
  EXPECT_NEAR(std::exp(out_s[2]), 0.02f * 0.85f, 1e-4f);
  EXPECT_NEAR(1.0f / (1.0f + std::exp(-out_op[0])), 0.6f * 0.5f, 1e-4f);

  // 2) Planar Gaussian plane gate rejects splats far off the LAS surfel plane
  const int NS = 7;
  std::vector<float> sm = {
      0.0f, 0.0f, 0.0f,
      0.04f, 0.0f, 0.0f,
      -0.04f, 0.0f, 0.0f,
      0.0f, 0.04f, 0.0f,
      0.0f, -0.04f, 0.0f,
      0.04f, 0.04f, 0.0f,
      0.02f, 0.02f, 0.0f};
  std::vector<float> sq(NS * 4, 0.0f), ss(NS * 3, 0.0f), sop(NS, 0.5f), ssh(NS * 3, 0.0f);
  for (int i = 0; i < NS; ++i) {
    sq[i * 4 + 0] = 1.0f;
    ss[i * 3 + 0] = std::log(0.10f);
    ss[i * 3 + 1] = std::log(0.10f);
    ss[i * 3 + 2] = std::log(0.05f);
  }
  GpuBuffer<float> dsm, dsq, dss, dsop, dssh, dv_s;
  dsm.upload(sm); dsq.upload(sq); dss.upload(ss); dsop.upload(sop); dssh.upload(ssh);
  dv_s.resize(NS * 3); dv_s.zero();

  GrazingSurfelPrior gsp;
  gsp.init_from_points(dsm.data(), NS, NS, 0.25f);
  // Move splat 6 25 cm off its initialized z=0 surfel plane
  sm[6 * 3 + 2] = 0.25f;
  dsm.upload(sm);

  SplatRegularizerConfig rcfg{};
  rcfg.use_surfel_prior = true;
  rcfg.surfel_require_planar = true;
  rcfg.surfel_start_iter = 0;
  rcfg.surfel_ramp_iters = 0;
  rcfg.opacity_reg = 0.0f;
  rcfg.scale_reg = 0.0f;
  rcfg.erank_reg = 0.0f;
  rcfg.dc_reg = 0.0f;
  rcfg.max_screen_share_weight = 0.0f;
  rcfg.sb_lobes = 0;

  SplatRegularizerInput rin{};
  rin.iter = 500;
  rin.count = NS;
  rin.image_pixels = 1000;
  rin.cam_pos[0] = 2.0f; rin.cam_pos[2] = 0.1f;
  rin.means = dsm.data();
  rin.quats = dsq.data();
  rin.log_scales = dss.data();
  rin.logit_opacities = dsop.data();
  rin.sh0 = dssh.data();
  GpuBuffer<uint8_t> stouch;
  stouch.resize(NS);
  std::vector<uint8_t> htouch(NS, 1u);
  stouch.upload(htouch);
  rin.splat_touched = stouch.data();

  SplatRegularizerGradOut rout{};
  rout.v_log_scales = dv_s.data();
  gsp.accumulate(rcfg, rin, rout);

  std::vector<float> h_vs;
  dv_s.download(h_vs);
  // Splat 0 is on z=0 plane and has surfel gradient; Splat 6 (25 cm off) gets ~0 gradient
  EXPECT_GT(std::abs(h_vs[0 * 3 + 2]), 1e-6f);
  EXPECT_NEAR(h_vs[6 * 3 + 2], 0.0f, 1e-8f);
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

}  // namespace
}  // namespace geosun::splat
