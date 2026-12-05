/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/alloc_counter.hpp"
#include "core/tensor.hpp"
#include "mask_loss_reference.hpp"
#include "training/kernels/photometric_robust_weight.hpp"
#include "training/losses/mask_loss.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cuda_runtime.h>
#include <gtest/gtest.h>
#include <vector>

using namespace lfs::core;
using namespace lfs::training::losses;

namespace {

    Tensor u8_mask_from(const std::vector<uint8_t>& data, size_t H, size_t W) {
        auto t = Tensor::empty({H, W}, Device::CPU, DataType::UInt8);
        std::copy(data.begin(), data.end(), t.ptr<uint8_t>());
        return t.to(Device::CUDA);
    }

    Tensor f32_from(const std::vector<float>& data, size_t H, size_t W) {
        return Tensor::from_vector(data, {H, W}, Device::CUDA);
    }

    /// Use the same CUDA Tensor normalization as the pipelined loader.
    Tensor normalized_mask_from(const std::vector<uint8_t>& data, size_t H, size_t W) {
        return u8_mask_from(data, H, W).to(DataType::Float32) / 255.0f;
    }

    /// Reference: SegmentAndIgnore photometric remap (old trainer chain) + ROI compose.
    Tensor ref_photometric_sai(const Tensor& mask_u8, const Tensor& roi) {
        auto m = mask_u8;
        m = m.masked_fill(m <= 250, 0);
        m = m.masked_fill(m > 250, 255);
        return test_reference::compose_pixel_loss_weights_reference(m, roi);
    }

    /// Reference: Segment opacity penalty (old trainer chain).
    MaskOpacityPenalty ref_opacity_segment(
        const Tensor& alpha,
        const Tensor& mask,
        const Tensor& roi,
        float power,
        float scale) {
        const auto mask_f =
            (mask.dtype() == DataType::UInt8 || mask.dtype() == DataType::Bool)
                ? mask.gt(0).to(DataType::Float32)
                : mask;
        const auto bg = Tensor::full(mask_f.shape(), 1.0f, mask_f.device()) - mask_f;
        const auto pen_w = bg.pow(power);
        return test_reference::compute_mask_opacity_penalty_reference(alpha, pen_w, roi, scale);
    }

    /// Reference: SegmentAndIgnore opacity penalty (old trainer chain).
    MaskOpacityPenalty ref_opacity_sai(
        const Tensor& alpha,
        const Tensor& mask,
        const Tensor& roi,
        float power,
        float scale) {
        auto m = mask;
        m = m.masked_fill(m < 128, 255);
        m = m.masked_fill(m >= 128 && m <= 250, 0);
        m = m.masked_fill(m > 250, 255);
        const auto mask_f =
            (m.dtype() == DataType::UInt8 || m.dtype() == DataType::Bool)
                ? m.gt(0).to(DataType::Float32)
                : m;
        const auto bg = Tensor::full(mask_f.shape(), 1.0f, mask_f.device()) - mask_f;
        const auto pen_w = bg.pow(power);
        return test_reference::compute_mask_opacity_penalty_reference(alpha, pen_w, roi, scale);
    }

    /// Reference: AlphaConsistent (old trainer chain).
    MaskOpacityPenalty ref_alpha_consistent(
        const Tensor& alpha,
        const Tensor& mask,
        const Tensor& roi,
        float weight) {
        const auto mask_f =
            (mask.dtype() == DataType::UInt8 || mask.dtype() == DataType::Bool)
                ? mask.gt(0).to(DataType::Float32)
                : mask;
        auto err = (alpha - mask_f).abs();
        auto grad = (alpha - mask_f).sign();
        if (roi.is_valid()) {
            err = err * roi;
            grad = grad * roi;
        }
        return MaskOpacityPenalty{
            .loss = err.mean() * weight,
            .grad_alpha = grad * (weight / static_cast<float>(alpha.numel()))};
    }

    void expect_near_vec(const Tensor& a, const Tensor& b, float tol, const char* tag) {
        ASSERT_EQ(a.numel(), b.numel()) << tag;
        const auto ac = a.to(Device::CPU);
        const auto bc = b.to(Device::CPU);
        const float* pa = ac.ptr<float>();
        const float* pb = bc.ptr<float>();
        float max_abs = 0.f;
        for (size_t i = 0; i < a.numel(); ++i) {
            max_abs = std::max(max_abs, std::fabs(pa[i] - pb[i]));
        }
        EXPECT_LE(max_abs, tol) << tag << " max_abs=" << max_abs;
    }

} // namespace

TEST(MaskPreprocessFusionTest, SegmentAndIgnorePhotometricMatchesReference) {
    // Bands: 0 ignore-low, 100 ignore, 180 segment-BG, 255 keep
    const auto mask = u8_mask_from({0, 100, 180, 255, 200, 40, 255, 128}, 2, 4);
    const auto roi = f32_from({1.f, 0.5f, 0.25f, 0.f, 1.f, 1.f, 0.1f, 0.75f}, 2, 4);

    const auto ref = ref_photometric_sai(mask, roi);

    MaskPreprocessWorkspace ws;
    const auto fused = fuse_photometric_mask_weight(ws, mask, roi, /*segment_and_ignore=*/true);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    expect_near_vec(fused, ref, 1e-6f, "photo_sai");
}

TEST(MaskPreprocessFusionTest, SegmentAndIgnorePhotometricMatchesReferenceForNormalizedMask) {
    // Same bands as above, but handed over the way the pipelined loader does:
    // Float32 in [0,1]. Must classify identically to the raw eight-bit mask.
    const std::vector<uint8_t> bands{0, 100, 180, 255, 200, 40, 255, 128};
    const auto roi = f32_from({1.f, 0.5f, 0.25f, 0.f, 1.f, 1.f, 0.1f, 0.75f}, 2, 4);

    const auto ref = ref_photometric_sai(u8_mask_from(bands, 2, 4), roi);

    MaskPreprocessWorkspace ws;
    const auto fused = fuse_photometric_mask_weight(
        ws, normalized_mask_from(bands, 2, 4), roi, /*segment_and_ignore=*/true);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    expect_near_vec(fused, ref, 1e-6f, "photo_sai_normalized");
}

TEST(MaskPreprocessFusionTest, SegmentAndIgnoreBandLevelsMatchForBothMaskTypes) {
    // Cover all eight-bit levels, including 127/128 and 250/251 band edges.
    constexpr size_t n = 256;
    std::vector<uint8_t> bands(n);
    std::vector<float> photo_weights(n);
    std::vector<float> background_weights(n);
    for (size_t i = 0; i < n; ++i) {
        bands[i] = static_cast<uint8_t>(i);
        photo_weights[i] = i > 250 ? 1.0f : 0.0f;
        background_weights[i] = i >= 128 && i <= 250 ? 1.0f : 0.0f;
    }
    const auto expected_photo = f32_from(photo_weights, 1, n);
    const auto expected_background = f32_from(background_weights, 1, n);
    const auto alpha = Tensor::full({size_t{1}, n}, 1.0f, Device::CUDA);
    const Tensor no_roi{};

    MaskPreprocessWorkspace ws;
    for (const auto& mask : {u8_mask_from(bands, 1, n), normalized_mask_from(bands, 1, n)}) {
        const auto photo = fuse_photometric_mask_weight(ws, mask, no_roi, /*segment_and_ignore=*/true);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        expect_near_vec(photo, expected_photo, 1e-6f, "photo_levels");

        // power = 1 and scale = n make grad_alpha the per-pixel background weight.
        const auto penalty = fuse_mask_opacity_penalty(
            ws, alpha, mask, no_roi, /*power=*/1.0f, /*scale=*/static_cast<float>(n),
            /*segment_and_ignore=*/true);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        expect_near_vec(penalty.grad_alpha, expected_background, 1e-6f, "opacity_levels");
    }
}

TEST(MaskPreprocessFusionTest, SegmentOpacityPenaltyMatchesReference) {
    const auto alpha = f32_from({0.2f, 0.4f, 0.6f, 0.8f}, 2, 2);
    // UInt8 binary-ish mask (object=1, bg=0)
    const auto mask = u8_mask_from({1, 0, 1, 0}, 2, 2);
    const auto roi = f32_from({1.f, 0.5f, 0.25f, 0.f}, 2, 2);
    constexpr float power = 2.0f;
    constexpr float scale = 3.0f;

    const auto ref = ref_opacity_segment(alpha, mask, roi, power, scale);

    MaskPreprocessWorkspace ws;
    const auto fused = fuse_mask_opacity_penalty(
        ws, alpha, mask, roi, power, scale, /*segment_and_ignore=*/false);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    EXPECT_NEAR(fused.loss.item<float>(), ref.loss.item<float>(), 1e-5f);
    expect_near_vec(fused.grad_alpha, ref.grad_alpha, 1e-5f, "opacity_seg");
}

TEST(MaskPreprocessFusionTest, SegmentAndIgnoreOpacityPenaltyMatchesReference) {
    const auto alpha = f32_from({0.1f, 0.3f, 0.5f, 0.7f, 0.9f, 0.2f}, 2, 3);
    // 40 ignore, 180 segment-BG, 255 keep
    const auto mask = u8_mask_from({40, 180, 255, 128, 200, 10}, 2, 3);
    const auto roi = f32_from({1.f, 1.f, 0.5f, 0.f, 0.25f, 1.f}, 2, 3);
    constexpr float power = 2.0f;
    constexpr float scale = 1.5f;

    const auto ref = ref_opacity_sai(alpha, mask, roi, power, scale);

    MaskPreprocessWorkspace ws;
    const auto fused = fuse_mask_opacity_penalty(
        ws, alpha, mask, roi, power, scale, /*segment_and_ignore=*/true);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    EXPECT_NEAR(fused.loss.item<float>(), ref.loss.item<float>(), 1e-5f);
    expect_near_vec(fused.grad_alpha, ref.grad_alpha, 1e-5f, "opacity_sai");
}

TEST(MaskPreprocessFusionTest, SegmentAndIgnoreOpacityPenaltyMatchesReferenceForNormalizedMask) {
    const auto alpha = f32_from({0.1f, 0.3f, 0.5f, 0.7f, 0.9f, 0.2f}, 2, 3);
    const std::vector<uint8_t> bands{40, 180, 255, 128, 200, 10};
    const auto roi = f32_from({1.f, 1.f, 0.5f, 0.f, 0.25f, 1.f}, 2, 3);
    constexpr float power = 2.0f;
    constexpr float scale = 1.5f;

    const auto ref = ref_opacity_sai(alpha, u8_mask_from(bands, 2, 3), roi, power, scale);

    MaskPreprocessWorkspace ws;
    const auto fused = fuse_mask_opacity_penalty(
        ws, alpha, normalized_mask_from(bands, 2, 3), roi, power, scale,
        /*segment_and_ignore=*/true);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    EXPECT_NEAR(fused.loss.item<float>(), ref.loss.item<float>(), 1e-5f);
    expect_near_vec(fused.grad_alpha, ref.grad_alpha, 1e-5f, "opacity_sai_normalized");
}

TEST(MaskPreprocessFusionTest, SoftFloatOpacityPenaltyMatchesReference) {
    // Soft float masks: bg = 1-m, pow(bg, p) is continuous.
    const auto alpha = f32_from({0.5f, 0.5f, 0.5f, 0.5f}, 2, 2);
    const auto mask = f32_from({0.0f, 0.25f, 0.75f, 1.0f}, 2, 2);
    const Tensor roi{}; // none
    constexpr float power = 3.0f;
    constexpr float scale = 2.0f;

    const auto ref = ref_opacity_segment(alpha, mask, roi, power, scale);

    MaskPreprocessWorkspace ws;
    const auto fused = fuse_mask_opacity_penalty(
        ws, alpha, mask, roi, power, scale, /*segment_and_ignore=*/false);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    EXPECT_NEAR(fused.loss.item<float>(), ref.loss.item<float>(), 1e-5f);
    expect_near_vec(fused.grad_alpha, ref.grad_alpha, 1e-5f, "opacity_soft");
}

TEST(MaskPreprocessFusionTest, AlphaConsistentMatchesReference) {
    const auto alpha = f32_from({0.1f, 0.9f, 0.5f, 0.0f}, 2, 2);
    const auto mask = f32_from({0.0f, 1.0f, 0.25f, 0.5f}, 2, 2);
    const auto roi = f32_from({1.f, 0.5f, 0.f, 1.f}, 2, 2);
    constexpr float weight = 10.0f;

    const auto ref = ref_alpha_consistent(alpha, mask, roi, weight);

    MaskPreprocessWorkspace ws;
    const auto fused = fuse_alpha_consistent(ws, alpha, mask, roi, weight);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    EXPECT_NEAR(fused.loss.item<float>(), ref.loss.item<float>(), 1e-5f);
    expect_near_vec(fused.grad_alpha, ref.grad_alpha, 1e-5f, "alpha_cons");
}

TEST(MaskPreprocessFusionTest, SteadyStateRoiSegmentPathIsAllocationFree) {
    constexpr size_t H = 128;
    constexpr size_t W = 192;
    std::vector<uint8_t> mask_h(H * W);
    std::vector<float> alpha_h(H * W);
    std::vector<float> roi_h(H * W);
    for (size_t i = 0; i < H * W; ++i) {
        mask_h[i] = static_cast<uint8_t>((i % 3 == 0) ? 255 : ((i % 3 == 1) ? 180 : 40));
        alpha_h[i] = 0.1f + 0.001f * static_cast<float>(i % 97);
        roi_h[i] = (i % 5 == 0) ? 0.0f : 1.0f;
    }
    const auto mask = u8_mask_from(mask_h, H, W);
    const auto alpha = f32_from(alpha_h, H, W);
    const auto roi = f32_from(roi_h, H, W);

    MaskPreprocessWorkspace ws;
    // Warm: grow workspace + first launches.
    (void)fuse_photometric_mask_weight(ws, mask, roi, true);
    (void)fuse_mask_opacity_penalty(ws, alpha, mask, roi, 2.0f, 1.0f, true);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto snap = alloc_counter::snapshot();
    (void)fuse_photometric_mask_weight(ws, mask, roi, true);
    (void)fuse_mask_opacity_penalty(ws, alpha, mask, roi, 2.0f, 1.0f, true);
    (void)fuse_alpha_consistent(ws, alpha, mask, roi, 10.0f);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto delta = alloc_counter::delta_since(snap);
    EXPECT_EQ(delta, 0u)
        << "steady ROI/segment mask preprocess must be allocation-free after warm";
}

TEST(MaskPreprocessFusionTest, BinaryGt0PhotoWithRoiMatchesCompose) {
    const auto mask = u8_mask_from({0, 1, 1, 0}, 2, 2);
    const auto roi = f32_from({1.f, 0.5f, 0.25f, 0.0f}, 2, 2);
    const auto ref = test_reference::compose_pixel_loss_weights_reference(mask, roi);

    MaskPreprocessWorkspace ws;
    const auto fused = fuse_photometric_mask_weight(ws, mask, roi, /*segment_and_ignore=*/false);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    expect_near_vec(fused, ref, 1e-6f, "photo_bin_roi");
}

TEST(MaskPreprocessFusionTest, PhotometricRobustWeightProtectsFineTextAndSuppressesGlareAndShadows) {
    constexpr int H = 96;
    constexpr int W = 96;
    constexpr int N = H * W;

    std::vector<float> corr_h(3 * N, 0.25f);
    std::vector<float> gt_h(3 * N, 0.25f);

    // 2 px wide crisp white text stroke on dark background: rendered already fits crisp text (or small stroke).
    // Even if gt has a 2 px bright line at y=[42..43], x=[4..40) while rendered matches background,
    // low-frequency 8x8 + 3x3 average dilutes thin text below kOutlierTau.
    for (int y = 42; y <= 43; ++y) {
        for (int x = 4; x < 40; ++x) {
            for (int c = 0; c < 3; ++c) {
                gt_h[c * N + y * W + x] = 0.85f;
            }
        }
    }

    // Moderate +0.15 bright-underfit patch at y=[56..88), x=[56..88): below kOutlierTau=0.18, must stay >= 0.99
    // so temporarily dark patches are never self-locked.
    for (int y = 56; y < 88; ++y) {
        for (int x = 56; x < 88; ++x) {
            for (int c = 0; c < 3; ++c) {
                corr_h[c * N + y * W + x] = 0.45f;
                gt_h[c * N + y * W + x] = 0.60f;
            }
        }
    }

    // Symmetric +0.45 gross glare patch (32x32) at y=[16..48), x=[48..80)
    for (int y = 16; y < 48; ++y) {
        for (int x = 48; x < 80; ++x) {
            for (int c = 0; c < 3; ++c) {
                gt_h[c * N + y * W + x] = 0.70f;
            }
        }
    }

    // Symmetric -0.45 gross moving shadow patch (32x32) at y=[56..88), x=[8..40)
    for (int y = 56; y < 88; ++y) {
        for (int x = 8; x < 40; ++x) {
            for (int c = 0; c < 3; ++c) {
                corr_h[c * N + y * W + x] = 0.60f;
                gt_h[c * N + y * W + x] = 0.15f;
            }
        }
    }

    const auto base = Tensor::full({H, W}, 1.0f, Device::CUDA);
    const auto corr = Tensor::from_vector(corr_h, {3, H, W}, Device::CUDA);
    const auto gt = Tensor::from_vector(gt_h, {3, H, W}, Device::CUDA);

    lfs::training::kernels::PhotometricRobustWorkspace rws;
    const auto out = lfs::training::kernels::compute_photometric_robust_weight(
        base, /*frame_weight=*/1.0f, corr, gt, /*online_suppress=*/true, rws);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto loss_cpu = out.loss_weight.to(Device::CPU);
    const auto static_cpu = out.static_weight.to(Device::CPU);
    const float* p = loss_cpu.ptr<float>();
    const float* ps = static_cpu.ptr<float>();

    // Unperturbed interior pixel keeps full weight.
    EXPECT_NEAR(p[8 * W + 8], 1.0f, 1e-4f);
    EXPECT_NEAR(ps[8 * W + 8], 1.0f, 1e-4f);

    // Fine 2 px text stroke must stay high weight (>= 0.95).
    EXPECT_GE(p[42 * W + 20], 0.95f);

    // Moderate +0.15 bright-underfit patch must not be suppressed (>= 0.99).
    EXPECT_GE(p[72 * W + 72], 0.99f);

    // Symmetric +/-0.45 gross outliers must both be suppressed (< 0.30, >= 0.19) and symmetric.
    const float w_glare = p[32 * W + 64];
    const float w_shadow = p[72 * W + 24];
    EXPECT_LT(w_glare, 0.30f);
    EXPECT_GE(w_glare, 0.19f);
    EXPECT_LT(w_shadow, 0.30f);
    EXPECT_GE(w_shadow, 0.19f);
    EXPECT_NEAR(w_glare, w_shadow, 1e-3f);

    // Static weight (for densification error map) must ignore online residual suppression.
    EXPECT_GE(ps[32 * W + 64], 0.99f);
    EXPECT_GE(ps[72 * W + 24], 0.99f);

    // Blur-weight mode (online_suppress = false) applies uniform scalar frame scaling even on +/-0.45 residuals.
    const auto out_blur = lfs::training::kernels::compute_photometric_robust_weight(
        base, /*frame_weight=*/0.5f, corr, gt, /*online_suppress=*/false, rws);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);
    const auto blur_cpu = out_blur.loss_weight.to(Device::CPU);
    const float* pb = blur_cpu.ptr<float>();
    EXPECT_NEAR(pb[8 * W + 8], 0.5f, 1e-4f);
    EXPECT_NEAR(pb[32 * W + 64], 0.5f, 1e-4f);
    EXPECT_NEAR(pb[72 * W + 24], 0.5f, 1e-4f);
}

TEST(MaskPreprocessFusionTest, LogBarrierOpacityPenaltyMatchesConvexFormulaAndCapsSlope) {
    const std::vector<float> a_vals{0.0f, 0.25f, 0.5f, 0.95f, 0.99f, 1.0f};
    const std::vector<uint8_t> m_vals{40, 180, 255, 128, 200, 180};
    const auto alpha = f32_from(a_vals, 2, 3);
    const auto mask = u8_mask_from(m_vals, 2, 3);
    const Tensor no_roi{};
    constexpr float power = 2.0f;
    constexpr float scale = 1.5f;
    constexpr float kEps = 0.05f;
    constexpr float kCut = 1.0f - kEps;
    constexpr float kMaxSlope = 1.0f / kEps;

    std::vector<float> expected_grad(6, 0.0f);
    double sum_val = 0.0;
    for (size_t i = 0; i < 6; ++i) {
        const bool is_seg = (m_vals[i] >= 128 && m_vals[i] <= 250);
        if (!is_seg)
            continue;
        const float a = a_vals[i];
        const float val = a <= kCut
                              ? -std::log(1.0f - a)
                              : -std::log(kEps) + (a - kCut) * kMaxSlope;
        const float dval = a <= kCut ? (1.0f / (1.0f - a)) : kMaxSlope;
        sum_val += val;
        expected_grad[i] = dval * (scale / 6.0f);
    }
    const float expected_loss = static_cast<float>((sum_val / 6.0) * scale);

    MaskPreprocessWorkspace ws;
    const auto fused = fuse_mask_opacity_penalty(
        ws, alpha, mask, no_roi, power, scale, /*segment_and_ignore=*/true, /*log_barrier=*/true);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    EXPECT_NEAR(fused.loss.item<float>(), expected_loss, 1e-5f);
    expect_near_vec(fused.grad_alpha, f32_from(expected_grad, 2, 3), 1e-5f, "opacity_log_barrier");
}

TEST(MaskPreprocessFusionTest, PhotometricRobustWeightProtectsUnsolidHolesAndRestoresFullSuppressionWhenSolid) {
    constexpr int H = 16;
    constexpr int W = 32;
    constexpr int N = H * W;

    std::vector<float> corr_h(3 * N, 0.25f);
    std::vector<float> gt_h(3 * N, 0.70f); // +0.45 gross residual everywhere so online_suppress triggers when solid
    std::vector<float> alpha_h(N, 0.95f);

    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const int idx = y * W + x;
            alpha_h[idx] = (x < 16) ? 0.20f : 0.95f;
        }
    }

    const auto base = Tensor::full({static_cast<size_t>(H), static_cast<size_t>(W)}, 1.0f, Device::CUDA);
    const auto corr = Tensor::from_vector(corr_h, {3, static_cast<size_t>(H), static_cast<size_t>(W)}, Device::CUDA);
    const auto gt = Tensor::from_vector(gt_h, {3, static_cast<size_t>(H), static_cast<size_t>(W)}, Device::CUDA);
    const auto alpha = Tensor::from_vector(alpha_h, {1, static_cast<size_t>(H), static_cast<size_t>(W)}, Device::CUDA);

    lfs::training::kernels::PhotometricRobustWorkspace rws;
    const float expected_floor = 0.35f * ((0.85f - 0.20f) / 0.85f);

    // 1) frame_weight = 0.0f: unsolid hole (alpha=0.20) gets unsolid sidecar floor; solid surface gets 0.
    {
        const auto out = lfs::training::kernels::compute_photometric_robust_weight(
            base, /*frame_weight=*/0.0f, corr, gt, /*online_suppress=*/true, rws, nullptr, alpha);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        const auto loss_cpu = out.loss_weight.to(Device::CPU);
        const auto static_cpu = out.static_weight.to(Device::CPU);
        const float* p = loss_cpu.ptr<float>();
        const float* ps = static_cpu.ptr<float>();

        EXPECT_NEAR(ps[4 * W + 8], expected_floor, 1e-4f);
        EXPECT_NEAR(p[4 * W + 8], expected_floor, 1e-4f);
        EXPECT_NEAR(ps[4 * W + 24], 0.0f, 1e-5f);
        EXPECT_NEAR(p[4 * W + 24], 0.0f, 1e-5f);
    }

    // 2) frame_weight = 1.0f with online_suppress = true: unsolid hole skips online_suppress; solid surface suppresses (< 0.30).
    {
        const auto out = lfs::training::kernels::compute_photometric_robust_weight(
            base, /*frame_weight=*/1.0f, corr, gt, /*online_suppress=*/true, rws, nullptr, alpha);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        const auto loss_cpu = out.loss_weight.to(Device::CPU);
        const auto static_cpu = out.static_weight.to(Device::CPU);
        const float* p = loss_cpu.ptr<float>();
        const float* ps = static_cpu.ptr<float>();

        EXPECT_NEAR(ps[12 * W + 8], 1.0f, 1e-4f);
        EXPECT_NEAR(p[12 * W + 8], 1.0f, 1e-4f);
        EXPECT_NEAR(ps[12 * W + 24], 1.0f, 1e-4f);
        EXPECT_LT(p[12 * W + 24], 0.30f);
        EXPECT_GE(p[12 * W + 24], 0.19f);
    }

    // 3) frame_weight = 1.0f with online_suppress = false: solid surface stays 1.0f even with +0.45 residual.
    {
        const auto out = lfs::training::kernels::compute_photometric_robust_weight(
            base, /*frame_weight=*/1.0f, corr, gt, /*online_suppress=*/false, rws, nullptr, alpha);
        ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        const auto loss_cpu = out.loss_weight.to(Device::CPU);
        const float* p = loss_cpu.ptr<float>();
        EXPECT_NEAR(p[12 * W + 8], 1.0f, 1e-4f);
        EXPECT_NEAR(p[12 * W + 24], 1.0f, 1e-4f);
    }
}
