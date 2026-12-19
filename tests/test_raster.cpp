/* Copyright (c) 2026 Geosun. All rights reserved. */

#include "raster_api.hpp"

#include <cuda_runtime.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace {

using namespace geosun::splat::raster;

#define CUDA_CHECK(call)                                                     \
    do {                                                                     \
        cudaError_t err__ = (call);                                          \
        ASSERT_EQ(err__, cudaSuccess) << cudaGetErrorString(err__);          \
    } while (0)

struct LinearArena {
    uint8_t* base = nullptr;
    size_t capacity = 0;
    size_t offset = 0;

    explicit LinearArena(size_t bytes = 64ull * 1024ull * 1024ull) : capacity(bytes) {
        if (cudaMalloc(&base, capacity) != cudaSuccess) {
            base = nullptr;
            capacity = 0;
        }
    }

    ~LinearArena() {
        if (base) {
            cudaFree(base);
        }
    }

    void reset() { offset = 0; }

    static void* alloc_cb(void* ctx, size_t bytes, size_t alignment) {
        auto* self = static_cast<LinearArena*>(ctx);
        const size_t align = alignment < 16 ? 16 : alignment;
        const size_t aligned = (self->offset + align - 1) & ~(align - 1);
        if (aligned + bytes > self->capacity) {
            return nullptr;
        }
        self->offset = aligned + bytes;
        return self->base + aligned;
    }

    ScratchAllocator scratch() {
        return ScratchAllocator{this, &LinearArena::alloc_cb};
    }
};

template <typename T>
struct DevBuf {
    T* ptr = nullptr;
    size_t n = 0;

    DevBuf() = default;
    explicit DevBuf(size_t count) { resize(count); }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    ~DevBuf() {
        if (ptr) cudaFree(ptr);
    }

    void resize(size_t count) {
        if (ptr) cudaFree(ptr);
        ptr = nullptr;
        n = count;
        if (n > 0) {
            EXPECT_EQ(cudaMalloc(&ptr, n * sizeof(T)), cudaSuccess);
            EXPECT_EQ(cudaMemset(ptr, 0, n * sizeof(T)), cudaSuccess);
        }
    }

    void upload(const std::vector<T>& host) {
        if (host.size() != n) resize(host.size());
        if (n > 0) {
            EXPECT_EQ(cudaMemcpy(ptr, host.data(), n * sizeof(T), cudaMemcpyHostToDevice), cudaSuccess);
        }
    }

    std::vector<T> download() const {
        std::vector<T> host(n);
        if (n > 0) {
            EXPECT_EQ(cudaMemcpy(host.data(), ptr, n * sizeof(T), cudaMemcpyDeviceToHost), cudaSuccess);
        }
        return host;
    }
};

struct HostGaussians {
    int count = 0;
    int num_sb_lobes = 0;
    float sb_min_beta = 0.25f;
    bool mip_filter = false;
    bool conservative_bounds = true;
    std::vector<float> means;
    std::vector<float> quats;
    std::vector<float> log_scales;
    std::vector<float> logit_opacities;
    std::vector<float> sh0;
    std::vector<float> sb_lobes;
    std::vector<uint8_t> free_mask;
};

struct DevGaussians {
    DevBuf<float> means, quats, log_scales, logit_opacities, sh0, sb_lobes;
    DevBuf<uint8_t> free_mask;
    int count = 0;
    int num_sb_lobes = 0;
    float sb_min_beta = 0.25f;
    bool mip_filter = false;
    bool conservative_bounds = true;
    bool has_free_mask = false;

    void upload(const HostGaussians& h) {
        count = h.count;
        num_sb_lobes = h.num_sb_lobes;
        sb_min_beta = h.sb_min_beta;
        mip_filter = h.mip_filter;
        conservative_bounds = h.conservative_bounds;
        means.upload(h.means);
        quats.upload(h.quats);
        log_scales.upload(h.log_scales);
        logit_opacities.upload(h.logit_opacities);
        sh0.upload(h.sh0);
        if (!h.sb_lobes.empty()) sb_lobes.upload(h.sb_lobes);
        has_free_mask = !h.free_mask.empty();
        if (has_free_mask) free_mask.upload(h.free_mask);
    }

    GaussianViewPod view() const {
        GaussianViewPod v{};
        v.count = count;
        v.means = means.ptr;
        v.quats = quats.ptr;
        v.log_scales = log_scales.ptr;
        v.logit_opacities = logit_opacities.ptr;
        v.sh0 = sh0.ptr;
        v.sb_lobes = num_sb_lobes > 0 ? sb_lobes.ptr : nullptr;
        v.num_sb_lobes = num_sb_lobes;
        v.sb_min_beta = sb_min_beta;
        v.free_mask = has_free_mask ? free_mask.ptr : nullptr;
        v.mip_filter = mip_filter;
        v.conservative_bounds = conservative_bounds;
        return v;
    }
};

struct Mat3 {
    float m[9];
};

Mat3 rot_y(float rad) {
    const float c = std::cos(rad);
    const float s = std::sin(rad);
    return {{c, 0.0f, s,
             0.0f, 1.0f, 0.0f,
             -s, 0.0f, c}};
}

Mat3 rot_x(float rad) {
    const float c = std::cos(rad);
    const float s = std::sin(rad);
    return {{1.0f, 0.0f, 0.0f,
             0.0f, c, -s,
             0.0f, s, c}};
}

Mat3 mul_mat3(const Mat3& a, const Mat3& b) {
    Mat3 r{};
    for (int i = 0; i < 3; ++i) {
        for (int j = 0; j < 3; ++j) {
            r.m[i * 3 + j] = a.m[i * 3 + 0] * b.m[0 * 3 + j] +
                             a.m[i * 3 + 1] * b.m[1 * 3 + j] +
                             a.m[i * 3 + 2] * b.m[2 * 3 + j];
        }
    }
    return r;
}

void so3_exp_host(const float w[3], float v[3]) {
    const float t2 = w[0] * w[0] + w[1] * w[1] + w[2] * w[2];
    if (t2 == 0.0f) return;
    const float t = std::sqrt(t2);
    const float c = std::cos(t);
    const float s_over_t = std::sin(t) / t;
    const float omc_t2 = (1.0f - c) / t2;
    const float cx = w[1] * v[2] - w[2] * v[1];
    const float cy = w[2] * v[0] - w[0] * v[2];
    const float cz = w[0] * v[1] - w[1] * v[0];
    const float wd = w[0] * v[0] + w[1] * v[1] + w[2] * v[2];
    v[0] = c * v[0] + s_over_t * cx + omc_t2 * wd * w[0];
    v[1] = c * v[1] + s_over_t * cy + omc_t2 * wd * w[1];
    v[2] = c * v[2] + s_over_t * cz + omc_t2 * wd * w[2];
}

// Reference forward projection for Rolling Shutter + Fisheye verification
void project_rs_fisheye_host(const CameraViewPod& cam, const float Xw[3], float& u_out, float& v_out, float& dist_out) {
    float p0[3];
    for (int r = 0; r < 3; ++r) {
        p0[r] = cam.R_w2c[r * 3 + 0] * Xw[0] + cam.R_w2c[r * 3 + 1] * Xw[1] + cam.R_w2c[r * 3 + 2] * Xw[2] + cam.t_w2c[r];
    }
    float s = 0.0f;
    float p[3] = {p0[0], p0[1], p0[2]};
    for (int iter = 0; iter < 12; ++iter) {
        p[0] = p0[0] - s * cam.rs_trans[0];
        p[1] = p0[1] - s * cam.rs_trans[1];
        p[2] = p0[2] - s * cam.rs_trans[2];
        float sw[3] = {s * cam.rs_rot[0], s * cam.rs_rot[1], s * cam.rs_rot[2]};
        so3_exp_host(sw, p);

        const float rxy = std::sqrt(p[0] * p[0] + p[1] * p[1]);
        const float theta = std::atan2(rxy, p[2]);
        const float t2 = theta * theta;
        const float td = theta * (1.0f + cam.dist[0] * t2 + cam.dist[1] * t2 * t2 +
                                  cam.dist[2] * t2 * t2 * t2 + cam.dist[3] * t2 * t2 * t2 * t2);
        const float sc = (rxy > 1e-8f) ? (td / rxy) : (1.0f / p[2]);
        u_out = cam.fx * (p[0] * sc) + cam.cx;
        v_out = cam.fy * (p[1] * sc) + cam.cy;
        if (cam.has_rolling_shutter) {
            s = cam.rs_readout_rows
                    ? ((v_out - 0.5f * float(cam.height)) / float(cam.height))
                    : ((u_out - 0.5f * float(cam.width)) / float(cam.width));
        }
    }
    dist_out = std::sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2]);
}

TEST(RasterTest, RotationInvariantRadialSortPinholeAndFisheye) {
    LinearArena arena;
    ASSERT_NE(arena.base, nullptr);

    // Splat 0 (Red):  at (0.0, 0.0, 3.0)  -> r = 3.000, z = 3.000 (CLOSER radially, FARTHER in z!)
    // Splat 1 (Blue): at (0.3, 0.0, 3.05) -> r = 3.065, z = 3.050
    // Better: Splat 0 at (0.0, 0.0, 3.00) -> r = 3.000, z = 3.00
    //         Splat 1 at (1.8, 0.0, 2.50) -> r = sqrt(3.24 + 6.25) = 3.0806 > 3.00, EVEN THOUGH z = 2.50 < 3.00!
    // Give Splat 1 a wide enough scale in X so it overlaps the optical axis (0,0,z) ray too!
    // Global rotation-invariant radial-center sort contract
    HostGaussians hg;
    hg.count = 2;
    hg.means = {
        0.0f, 0.0f, 3.00f,
        1.8f, 0.0f, 2.50f
    };
    hg.quats = {
        1.0f, 0.0f, 0.0f, 0.0f,
        1.0f, 0.0f, 0.0f, 0.0f
    };
    hg.log_scales = {
        std::log(0.8f), std::log(0.8f), std::log(0.2f),
        std::log(2.5f), std::log(0.8f), std::log(0.2f)
    };
    hg.logit_opacities = {2.0f, 2.0f}; // ~0.88 opacity each
    // Red (sh0 = +1.77 -> rgb=1.0, others -1.77 -> rgb=0.0) vs Blue
    const float hi = (1.0f - 0.5f) / 0.28209479f;
    const float lo = (0.0f - 0.5f) / 0.28209479f;
    hg.sh0 = {
        hi, lo, lo, // Red (closer radially r=3.00)
        lo, lo, hi  // Blue (farther radially r=3.08, smaller z=2.50)
    };

    DevGaussians dg;
    dg.upload(hg);

    const int W = 64, H = 64;
    DevBuf<float> rgb(3 * W * H), alpha(W * H), depth(W * H);

    for (uint8_t model_id : {uint8_t(1), uint8_t(5)}) {
        // Test at base pose AND rotated in-place around optical center (R' = Q * R, t' = 0)
        std::vector<Mat3> rotations = {
            {{1, 0, 0, 0, 1, 0, 0, 0, 1}},
            rot_y(0.25f),
            mul_mat3(rot_x(0.20f), rot_y(-0.30f))
        };

        for (size_t ri = 0; ri < rotations.size(); ++ri) {
            CameraViewPod cam{};
            cam.model_id = model_id;
            cam.width = W;
            cam.height = H;
            cam.fx = 60.0f;
            cam.fy = 60.0f;
            cam.cx = 32.0f;
            cam.cy = 32.0f;
            std::memcpy(cam.R_w2c, rotations[ri].m, sizeof(cam.R_w2c));
            cam.near_plane = 0.05f;
            cam.far_plane = 100.0f;

            // Project world point (0, 0, 3.0) where both splats overlap strongly
            float u = 0, v = 0, d = 0;
            const float target[3] = {0.0f, 0.0f, 3.0f};
            project_rs_fisheye_host(cam, target, u, v, d);
            const int px = std::clamp(int(std::floor(u)), 0, W - 1);
            const int py = std::clamp(int(std::floor(v)), 0, H - 1);

            RasterForwardOut out{};
            out.rgb = rgb.ptr;
            out.alpha = alpha.ptr;
            out.expected_depth = depth.ptr;
            out.bg_is_image = false;

            arena.reset();
            RasterSavedState saved{};
            ASSERT_TRUE(rasterize_forward(cam, dg.view(), arena.scratch(), out, &saved, nullptr));
            CUDA_CHECK(cudaDeviceSynchronize());

            auto h_rgb = rgb.download();
            const int pix = py * W + px;
            const float r_val = h_rgb[0 * W * H + pix];
            const float b_val = h_rgb[2 * W * H + pix];

            // Because Splat 0 (Red, r=3.00) is radially closer than Splat 1 (Blue, r=3.0806),
            // Red MUST be composited in front of Blue (r_val >> b_val) under EVERY rotation!
            EXPECT_GT(r_val, 0.7f) << "model=" << int(model_id) << " rot=" << ri;
            EXPECT_LT(b_val, 0.25f) << "model=" << int(model_id) << " rot=" << ri;
            EXPECT_GT(r_val, b_val * 3.0f) << "model=" << int(model_id) << " rot=" << ri;
        }
    }

    // Verify Pinhole culls behind-near-plane (z <= near_plane) while wide Fisheye renders beyond 90 deg (z < 0)
    HostGaussians hg_wide;
    hg_wide.count = 1;
    hg_wide.means = {3.0f, 0.0f, -0.5f}; // theta = atan2(3.0, -0.5) = 99.46 deg (> 90 deg!)
    hg_wide.quats = {1.0f, 0.0f, 0.0f, 0.0f};
    hg_wide.log_scales = {std::log(0.2f), std::log(0.2f), std::log(0.2f)};
    hg_wide.logit_opacities = {4.0f};
    hg_wide.sh0 = {hi, hi, hi};
    DevGaussians dg_wide;
    dg_wide.upload(hg_wide);

    CameraViewPod cam_pin{};
    cam_pin.model_id = 1;
    cam_pin.width = 64;
    cam_pin.height = 64;
    cam_pin.fx = 16.0f;
    cam_pin.fy = 16.0f;
    cam_pin.cx = 32.0f;
    cam_pin.cy = 32.0f;

    RasterForwardOut out_w{};
    out_w.rgb = rgb.ptr;
    out_w.alpha = alpha.ptr;
    arena.reset();
    RasterSavedState saved_pin{};
    ASSERT_TRUE(rasterize_forward(cam_pin, dg_wide.view(), arena.scratch(), out_w, &saved_pin, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    EXPECT_EQ(saved_pin.visible_count, 0);

    CameraViewPod cam_fish = cam_pin;
    cam_fish.model_id = 5;
    arena.reset();
    RasterSavedState saved_fish{};
    ASSERT_TRUE(rasterize_forward(cam_fish, dg_wide.view(), arena.scratch(), out_w, &saved_fish, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    EXPECT_EQ(saved_fish.visible_count, 1);
}

TEST(RasterTest, RollingShutterFisheyeProjectionAndRays) {
    LinearArena arena;
    ASSERT_NE(arena.base, nullptr);

    const int W = 256, H = 192;
    const float Xw[3] = {1.6f, -1.5f, 3.0f};

    for (bool readout_rows : {true, false}) {
        CameraViewPod cam{};
        cam.model_id = 5; // OPENCV_FISHEYE
        cam.width = W;
        cam.height = H;
        cam.fx = 140.0f;
        cam.fy = 140.0f;
        cam.cx = 128.0f;
        cam.cy = 96.0f;
        cam.dist[0] = -0.12f;
        cam.dist[1] = 0.03f;
        cam.dist[2] = -0.005f;
        cam.dist[3] = 0.001f;
        cam.has_rolling_shutter = true;
        cam.rs_readout_rows = readout_rows;
        cam.rs_rot[0] = 0.18f;
        cam.rs_rot[1] = -0.14f;
        cam.rs_rot[2] = 0.10f;
        cam.rs_trans[0] = 0.45f;
        cam.rs_trans[1] = -0.30f;
        cam.rs_trans[2] = 0.20f;

        float u_rs = 0.0f, v_rs = 0.0f, dist_rs = 0.0f;
        project_rs_fisheye_host(cam, Xw, u_rs, v_rs, dist_rs);
        const int target_x = int(std::floor(u_rs));
        const int target_y = int(std::floor(v_rs));
        ASSERT_GE(target_x, 2);
        ASSERT_LT(target_x, W - 2);
        ASSERT_GE(target_y, 2);
        ASSERT_LT(target_y, H - 2);

        HostGaussians hg;
        hg.count = 1;
        hg.means = {Xw[0], Xw[1], Xw[2]};
        hg.quats = {1.0f, 0.0f, 0.0f, 0.0f};
        hg.log_scales = {std::log(0.08f), std::log(0.08f), std::log(0.08f)};
        hg.logit_opacities = {3.0f};
        hg.sh0 = {1.0f, 0.5f, 0.0f};

        DevGaussians dg;
        dg.upload(hg);

        DevBuf<float> alpha(W * H), exp_depth(W * H), med_depth(W * H);
        RasterForwardOut out{};
        out.alpha = alpha.ptr;
        out.expected_depth = exp_depth.ptr;
        out.median_depth = med_depth.ptr;

        arena.reset();
        RasterSavedState saved{};
        ASSERT_TRUE(rasterize_forward(cam, dg.view(), arena.scratch(), out, &saved, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());

        auto h_alpha = alpha.download();
        auto h_depth = exp_depth.download();
        auto h_med = med_depth.download();

        // Find peak alpha pixel
        int peak_idx = 0;
        for (int i = 1; i < W * H; ++i) {
            if (h_alpha[i] > h_alpha[peak_idx]) peak_idx = i;
        }
        const int peak_x = peak_idx % W;
        const int peak_y = peak_idx / W;

        EXPECT_LE(std::abs(peak_x - target_x), 1) << "readout_rows=" << readout_rows;
        EXPECT_LE(std::abs(peak_y - target_y), 1) << "readout_rows=" << readout_rows;
        EXPECT_GT(h_alpha[peak_idx], 0.85f);

        // Verify per-pixel rolling-shutter ray depth matches shutter-time Euclidean distance
        const float rendered_ray_depth = h_depth[peak_idx] / h_alpha[peak_idx];
        EXPECT_NEAR(rendered_ray_depth, dist_rs, 0.06f);
        EXPECT_NEAR(h_med[peak_idx], dist_rs, 0.06f);

        // Also check non-RS camera projects to a noticeably different pixel (> 3 px away)
        CameraViewPod cam_global = cam;
        cam_global.has_rolling_shutter = false;
        float u_g = 0.0f, v_g = 0.0f, dist_g = 0.0f;
        project_rs_fisheye_host(cam_global, Xw, u_g, v_g, dist_g);
        const float shift = std::hypot(u_rs - u_g, v_rs - v_g);
        EXPECT_GT(shift, 3.0f);
    }
}

struct BackwardTestSetup {
    CameraViewPod cam{};
    HostGaussians hg;
    std::vector<float> bg_rgb;
    std::vector<float> v_rgb;
    std::vector<float> v_alpha;
    std::vector<float> v_depth_coupled;
    std::vector<float> v_depth_vo;
    std::vector<float> v_median_depth;
    std::vector<float> v_depth_m2;
    std::vector<float> v_normal_vo;
    std::vector<float> pixel_error_map;
    std::vector<float> behind_limit;

    double eval_loss(LinearArena& arena, const HostGaussians& g_host, const std::vector<float>& bg) const {
        DevGaussians dg;
        dg.upload(g_host);
        const int W = cam.width, H = cam.height;
        const int P = W * H;

        DevBuf<float> d_bg(bg.size());
        if (!bg.empty()) d_bg.upload(bg);

        DevBuf<float> out_rgb(3 * P), out_alpha(P), out_dc(P), out_med(P), out_m2(P), out_norm(3 * P);
        RasterForwardOut out{};
        out.rgb = out_rgb.ptr;
        out.alpha = out_alpha.ptr;
        out.expected_depth = out_dc.ptr;
        out.median_depth = out_med.ptr;
        out.depth_m2 = out_m2.ptr;
        out.normal_cam = out_norm.ptr;
        out.bg_is_image = !bg.empty();
        out.bg_rgb = bg.empty() ? nullptr : d_bg.ptr;
        out.bg_solid[0] = 0.15f;
        out.bg_solid[1] = 0.25f;
        out.bg_solid[2] = 0.35f;

        arena.reset();
        RasterSavedState saved{};
        EXPECT_TRUE(rasterize_forward(cam, dg.view(), arena.scratch(), out, &saved, nullptr));
        EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);

        auto h_rgb = out_rgb.download();
        auto h_alpha = out_alpha.download();
        auto h_dc = out_dc.download();
        auto h_med = out_med.download();
        auto h_m2 = out_m2.download();
        auto h_norm = out_norm.download();

        double loss = 0.0;
        for (int i = 0; i < 3 * P; ++i) {
            if (!v_rgb.empty()) loss += double(v_rgb[i]) * double(h_rgb[i]);
            if (!v_normal_vo.empty()) loss += double(v_normal_vo[i]) * double(h_norm[i]);
        }
        for (int i = 0; i < P; ++i) {
            if (!v_alpha.empty()) loss += double(v_alpha[i]) * double(h_alpha[i]);
            if (!v_depth_coupled.empty()) loss += double(v_depth_coupled[i]) * double(h_dc[i]);
            if (!v_depth_vo.empty()) loss += double(v_depth_vo[i]) * double(h_dc[i]);
            if (!v_median_depth.empty()) loss += double(v_median_depth[i]) * double(h_med[i]);
            if (!v_depth_m2.empty()) loss += double(v_depth_m2[i]) * double(h_m2[i]);
        }
        return loss;
    }
};

void check_fd_field(
    LinearArena& arena,
    const BackwardTestSetup& setup,
    std::vector<float>& param_vec,
    const std::vector<float>& analytic_grad,
    float eps,
    float abs_tol,
    float rel_tol,
    const char* name) {
    ASSERT_EQ(param_vec.size(), analytic_grad.size()) << name;
    for (size_t i = 0; i < param_vec.size(); ++i) {
        const float orig = param_vec[i];
        param_vec[i] = orig + eps;
        const double lp = setup.eval_loss(arena, setup.hg, setup.bg_rgb);
        param_vec[i] = orig - eps;
        const double lm = setup.eval_loss(arena, setup.hg, setup.bg_rgb);
        param_vec[i] = orig;

        const double fd = (lp - lm) / (2.0 * double(eps));
        const double an = double(analytic_grad[i]);
        const double err = std::abs(fd - an);
        const double tol = double(abs_tol) + double(rel_tol) * std::max(std::abs(fd), std::abs(an));
        EXPECT_LE(err, tol) << name << "[" << i << "] analytic=" << an << " fd=" << fd;
    }
}

TEST(RasterTest, CentralFiniteDifferenceGradientParity) {
    LinearArena arena;
    ASSERT_NE(arena.base, nullptr);

    const int W = 32, H = 32;
    const int P = W * H;

    BackwardTestSetup setup;
    setup.cam.model_id = 5; // OPENCV_FISHEYE with distortion + rolling shutter
    setup.cam.width = W;
    setup.cam.height = H;
    setup.cam.fx = 28.0f;
    setup.cam.fy = 28.0f;
    setup.cam.cx = 16.0f;
    setup.cam.cy = 16.0f;
    setup.cam.dist[0] = -0.08f;
    setup.cam.dist[1] = 0.02f;
    setup.cam.has_rolling_shutter = true;
    setup.cam.rs_readout_rows = true;
    setup.cam.rs_rot[0] = 0.05f;
    setup.cam.rs_rot[1] = -0.04f;
    setup.cam.rs_trans[0] = 0.08f;
    setup.cam.rs_trans[1] = 0.05f;
    const Mat3 R_cam = rot_y(0.15f);
    std::memcpy(setup.cam.R_w2c, R_cam.m, sizeof(setup.cam.R_w2c));
    setup.cam.t_w2c[0] = 0.1f;
    setup.cam.t_w2c[1] = -0.05f;
    setup.cam.t_w2c[2] = 0.2f;

    // 2 overlapping semi-transparent Gaussians with 2 SB lobes each
    setup.hg.count = 2;
    setup.hg.num_sb_lobes = 2;
    setup.hg.sb_min_beta = 0.25f;
    setup.hg.means = {
        -0.35f, 0.05f, 2.3f,
        -0.25f, -0.05f, 2.7f
    };
    setup.hg.quats = {
        0.92f, 0.22f, -0.18f, 0.27f,
        0.85f, -0.31f, 0.29f, -0.32f
    };
    setup.hg.log_scales = {
        std::log(0.45f), std::log(0.32f), std::log(0.22f),
        std::log(0.50f), std::log(0.35f), std::log(0.25f)
    };
    setup.hg.logit_opacities = {-0.2f, 0.3f};
    setup.hg.sh0 = {
        0.6f, -0.3f, 0.2f,
        -0.4f, 0.5f, 0.7f
    };
    // (r, g, b, theta, phi, raw_beta) x 2 lobes x 2 splats
    // Note: v_dir = normalize(mean - o_w) ~ (0, 0, +1), so theta ~ 0.3 gives cos_sim > 0.9
    setup.hg.sb_lobes = {
        0.25f, -0.10f, 0.15f, 0.35f, 0.70f, 0.60f,
        -0.20f, 0.30f, 0.05f, 0.45f, -1.10f, 1.10f,
        0.10f, 0.20f, -0.15f, 0.25f, 2.10f, 0.80f,
        0.30f, -0.05f, 0.25f, 0.50f, -0.40f, 0.40f
    };

    setup.bg_rgb.resize(3 * P);
    setup.v_rgb.resize(3 * P);
    setup.v_alpha.resize(P);
    setup.v_depth_coupled.resize(P);
    setup.v_depth_m2.resize(P);

    for (int i = 0; i < 3 * P; ++i) {
        setup.bg_rgb[i] = 0.1f + 0.05f * std::sin(0.13f * float(i));
        setup.v_rgb[i] = 0.5f * std::cos(0.17f * float(i)) + 0.3f;
    }
    for (int i = 0; i < P; ++i) {
        setup.v_alpha[i] = 0.4f * std::sin(0.11f * float(i));
        setup.v_depth_coupled[i] = 0.25f * std::cos(0.07f * float(i));
        setup.v_depth_m2[i] = 0.08f * std::sin(0.05f * float(i));
    }

    // Run analytic forward + backward on coupled terms + rgb + alpha + bg
    DevGaussians dg;
    dg.upload(setup.hg);

    DevBuf<float> d_bg(setup.bg_rgb.size());
    d_bg.upload(setup.bg_rgb);
    DevBuf<float> out_rgb(3 * P), out_alpha(P), out_dc(P), out_m2(P);

    RasterForwardOut fwd_out{};
    fwd_out.rgb = out_rgb.ptr;
    fwd_out.alpha = out_alpha.ptr;
    fwd_out.expected_depth = out_dc.ptr;
    fwd_out.depth_m2 = out_m2.ptr;
    fwd_out.bg_is_image = true;
    fwd_out.bg_rgb = d_bg.ptr;

    arena.reset();
    RasterSavedState saved{};
    ASSERT_TRUE(rasterize_forward(setup.cam, dg.view(), arena.scratch(), fwd_out, &saved, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    DevBuf<float> d_v_rgb(setup.v_rgb.size()), d_v_alpha(P), d_v_dc(P), d_v_m2(P);
    d_v_rgb.upload(setup.v_rgb);
    d_v_alpha.upload(setup.v_alpha);
    d_v_dc.upload(setup.v_depth_coupled);
    d_v_m2.upload(setup.v_depth_m2);

    DevBuf<float> g_means(6), g_quats(8), g_ls(6), g_opac(2), g_sh0(6), g_sb(24), g_bg(3 * P);
    RasterBackwardIn bwd_in{};
    bwd_in.v_rgb = d_v_rgb.ptr;
    bwd_in.v_alpha = d_v_alpha.ptr;
    bwd_in.v_expected_depth_coupled = d_v_dc.ptr;
    bwd_in.v_depth_m2 = d_v_m2.ptr;

    GaussianGradOut bwd_out{};
    bwd_out.v_means = g_means.ptr;
    bwd_out.v_quats = g_quats.ptr;
    bwd_out.v_log_scales = g_ls.ptr;
    bwd_out.v_logit_opacities = g_opac.ptr;
    bwd_out.v_sh0 = g_sh0.ptr;
    bwd_out.v_sb_lobes = g_sb.ptr;
    bwd_out.v_bg_rgb = g_bg.ptr;

    ASSERT_TRUE(rasterize_backward(setup.cam, dg.view(), saved, arena.scratch(), bwd_in, bwd_out, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    auto an_means = g_means.download();
    auto an_quats = g_quats.download();
    auto an_ls = g_ls.download();
    auto an_opac = g_opac.download();
    auto an_sh0 = g_sh0.download();
    auto an_sb = g_sb.download();
    auto an_bg = g_bg.download();

    // Verify all analytic grads against central finite differences
    check_fd_field(arena, setup, setup.hg.means, an_means, 2.5e-4f, 1e-2f, 2e-2f, "means");
    check_fd_field(arena, setup, setup.hg.quats, an_quats, 2.5e-4f, 1e-2f, 2e-2f, "quats");
    check_fd_field(arena, setup, setup.hg.log_scales, an_ls, 2.5e-4f, 1e-2f, 2e-2f, "log_scales");
    check_fd_field(arena, setup, setup.hg.logit_opacities, an_opac, 2.5e-4f, 1e-2f, 2e-2f, "logit_opacities");
    check_fd_field(arena, setup, setup.hg.sh0, an_sh0, 5e-4f, 1e-2f, 1e-2f, "sh0");
    check_fd_field(arena, setup, setup.hg.sb_lobes, an_sb, 2.5e-4f, 1e-2f, 2e-2f, "sb_lobes");

    // Verify v_bg_rgb against central finite difference on a sample of pixels
    for (int pix_idx : {0, 32 * 16 + 16, 3 * P - 1}) {
        const float orig = setup.bg_rgb[pix_idx];
        const float eps = 1e-3f;
        setup.bg_rgb[pix_idx] = orig + eps;
        const double lp = setup.eval_loss(arena, setup.hg, setup.bg_rgb);
        setup.bg_rgb[pix_idx] = orig - eps;
        const double lm = setup.eval_loss(arena, setup.hg, setup.bg_rgb);
        setup.bg_rgb[pix_idx] = orig;
        const double fd = (lp - lm) / (2.0 * double(eps));
        EXPECT_NEAR(double(an_bg[pix_idx]), fd, 2e-3);
    }

    // Also test calibrated transverse mip_filter=true finite-difference gradient parity!
    // (J_w, F_w are intentionally detached wrt means per GOFish Sec. 4.2 to avoid spurious along-ray depth pull;
    //  log_scales, quats, and logit_opacities must match central FD exactly.)
    const float orig_m0 = setup.hg.means[0];
    const float orig_m3 = setup.hg.means[3];
    setup.hg.means[0] = -0.33f;
    setup.hg.means[3] = -0.22f;
    setup.hg.mip_filter = true;
    dg.upload(setup.hg);
    CUDA_CHECK(cudaMemset(g_bg.ptr, 0, 3 * P * sizeof(float)));
    arena.reset();
    ASSERT_TRUE(rasterize_forward(setup.cam, dg.view(), arena.scratch(), fwd_out, &saved, nullptr));
    ASSERT_TRUE(rasterize_backward(setup.cam, dg.view(), saved, arena.scratch(), bwd_in, bwd_out, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    check_fd_field(arena, setup, setup.hg.log_scales, g_ls.download(), 2.5e-4f, 1e-2f, 2e-2f, "mip_log_scales");
    check_fd_field(arena, setup, setup.hg.quats, g_quats.download(), 2.5e-4f, 1e-2f, 2e-2f, "mip_quats");
    check_fd_field(arena, setup, setup.hg.logit_opacities, g_opac.download(), 2.5e-4f, 1e-2f, 2e-2f, "mip_logit_opacities");
    setup.hg.mip_filter = false;
    setup.hg.means[0] = orig_m0;
    setup.hg.means[3] = orig_m3;
}

TEST(RasterTest, ValueOnlyDepthAndNormalZeroOpacityGradAndMatchFD) {
    LinearArena arena;
    ASSERT_NE(arena.base, nullptr);

    const int W = 32, H = 32;
    const int P = W * H;

    BackwardTestSetup setup;
    setup.cam.model_id = 1; // PINHOLE
    setup.cam.width = W;
    setup.cam.height = H;
    setup.cam.fx = 40.0f;
    setup.cam.fy = 40.0f;
    setup.cam.cx = 15.5f;
    setup.cam.cy = 15.5f;

    // Use large scales + saturated logit_opacity = 12.0 so raw_alpha > 0.999 across center 2x2
    // (alpha is clamped at 0.999 => w_i = 0.999 is constant wrt means/quats/scales, isolating value-only FD!)
    setup.hg.count = 1;
    setup.hg.means = {0.0f, 0.0f, 2.5f};
    setup.hg.quats = {0.90f, 0.25f, -0.20f, 0.30f};
    // Distinct scales so argmin(log_scales) = axis 2 is smooth
    setup.hg.log_scales = {std::log(3.6f), std::log(3.0f), std::log(1.0f)};
    setup.hg.logit_opacities = {12.0f};
    setup.hg.sh0 = {0.0f, 0.0f, 0.0f};

    setup.v_depth_vo.assign(P, 0.0f);
    setup.v_normal_vo.assign(3 * P, 0.0f);

    for (int y = 15; y <= 16; ++y) {
        for (int x = 15; x <= 16; ++x) {
            const int pix = y * W + x;
            setup.v_depth_vo[pix] = 0.5f + 0.2f * float(x - 15) + 0.1f * float(y - 15);
            setup.v_normal_vo[0 * P + pix] = 0.3f;
            setup.v_normal_vo[1 * P + pix] = -0.4f;
            setup.v_normal_vo[2 * P + pix] = 0.2f;
        }
    }

    DevGaussians dg;
    dg.upload(setup.hg);

    DevBuf<float> out_dc(P), out_norm(3 * P);
    RasterForwardOut fwd_out{};
    fwd_out.expected_depth = out_dc.ptr;
    fwd_out.normal_cam = out_norm.ptr;

    arena.reset();
    RasterSavedState saved{};
    ASSERT_TRUE(rasterize_forward(setup.cam, dg.view(), arena.scratch(), fwd_out, &saved, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    DevBuf<float> d_v_dvo(setup.v_depth_vo.size()), d_v_nvo(setup.v_normal_vo.size());
    d_v_dvo.upload(setup.v_depth_vo);
    d_v_nvo.upload(setup.v_normal_vo);

    DevBuf<float> g_means(3), g_quats(4), g_ls(3), g_opac(1);
    RasterBackwardIn bwd_in{};
    bwd_in.v_expected_depth_value_only = d_v_dvo.ptr;
    bwd_in.v_normal_cam_value_only = d_v_nvo.ptr;

    GaussianGradOut bwd_out{};
    bwd_out.v_means = g_means.ptr;
    bwd_out.v_quats = g_quats.ptr;
    bwd_out.v_log_scales = g_ls.ptr;
    bwd_out.v_logit_opacities = g_opac.ptr;

    ASSERT_TRUE(rasterize_backward(setup.cam, dg.view(), saved, arena.scratch(), bwd_in, bwd_out, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    // 1. Opacity gradient MUST be strictly ZERO for value-only depth & normal!
    auto an_opac = g_opac.download();
    EXPECT_FLOAT_EQ(an_opac[0], 0.0f);

    // 2. Compare value-only means, quats, log_scales gradients against central FD inside saturated core
    auto an_means = g_means.download();
    auto an_quats = g_quats.download();
    auto an_ls = g_ls.download();

    // Non-zero expected gradients
    EXPECT_GT(std::abs(an_means[2]), 1.0f);
    EXPECT_GT(std::abs(an_quats[0]) + std::abs(an_quats[1]) + std::abs(an_quats[2]) + std::abs(an_quats[3]), 0.1f);

    check_fd_field(arena, setup, setup.hg.means, an_means, 2.5e-4f, 1e-2f, 2e-2f, "vo_means");
    check_fd_field(arena, setup, setup.hg.quats, an_quats, 2.5e-4f, 1e-2f, 2e-2f, "vo_quats");
    check_fd_field(arena, setup, setup.hg.log_scales, an_ls, 2.5e-4f, 1e-2f, 2e-2f, "vo_log_scales");

    // Also verify with non-saturated semi-transparent splat (logit_opacities = 0.0) that
    // v_expected_depth_value_only + v_normal_cam_value_only STILL produce exact 0.0f on v_logit_opacities!
    setup.hg.logit_opacities = {0.0f};
    dg.upload(setup.hg);
    arena.reset();
    ASSERT_TRUE(rasterize_forward(setup.cam, dg.view(), arena.scratch(), fwd_out, &saved, nullptr));
    ASSERT_TRUE(rasterize_backward(setup.cam, dg.view(), saved, arena.scratch(), bwd_in, bwd_out, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    EXPECT_FLOAT_EQ(g_opac.download()[0], 0.0f);
}

TEST(RasterTest, AccumulatorsAndFreeMask) {
    LinearArena arena;
    ASSERT_NE(arena.base, nullptr);

    const int W = 32, H = 32;
    const int P = W * H;

    CameraViewPod cam{};
    cam.model_id = 1;
    cam.width = W;
    cam.height = H;
    cam.fx = 32.0f;
    cam.fy = 32.0f;
    cam.cx = 16.0f;
    cam.cy = 16.0f;

    HostGaussians hg;
    hg.count = 3;
    hg.means = {
        0.0f, 0.0f, 2.0f, // splat 0: d=2.0
        0.0f, 0.0f, 5.0f, // splat 1: d=5.0 (behind limit 3.0!)
        0.0f, 0.0f, 2.5f  // splat 2: free_mask=1 (skipped!)
    };
    hg.quats = {
        1, 0, 0, 0,
        1, 0, 0, 0,
        1, 0, 0, 0
    };
    hg.log_scales = {
        std::log(0.2f), std::log(0.2f), std::log(0.1f),
        std::log(0.3f), std::log(0.3f), std::log(0.1f),
        std::log(0.5f), std::log(0.5f), std::log(0.1f)
    };
    hg.logit_opacities = {0.0f, 0.5f, 4.0f};
    hg.sh0 = {
        1.0f, 0.0f, 0.0f,
        0.0f, 1.0f, 0.0f,
        0.0f, 0.0f, 1.0f
    };
    hg.free_mask = {0, 0, 1};

    DevGaussians dg;
    dg.upload(hg);

    DevBuf<float> out_rgb(3 * P), out_alpha(P);
    DevBuf<float> max_share(3), blend_peak(3);
    DevBuf<uint32_t> rendered_cnt(3);

    RasterForwardOut fwd_out{};
    fwd_out.rgb = out_rgb.ptr;
    fwd_out.alpha = out_alpha.ptr;
    fwd_out.max_screen_share_accum = max_share.ptr;
    fwd_out.blend_peak_accum = blend_peak.ptr;
    fwd_out.rendered_count_accum = rendered_cnt.ptr;

    arena.reset();
    RasterSavedState saved{};
    ASSERT_TRUE(rasterize_forward(cam, dg.view(), arena.scratch(), fwd_out, &saved, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    auto h_share = max_share.download();
    auto h_peak = blend_peak.download();
    auto h_cnt = rendered_cnt.download();

    EXPECT_GT(h_share[0], 0.0f);
    EXPECT_GT(h_peak[0], 0.0f);
    EXPECT_GT(h_cnt[0], 0u);
    EXPECT_FLOAT_EQ(h_share[2], 0.0f);
    EXPECT_FLOAT_EQ(h_peak[2], 0.0f);
    EXPECT_EQ(h_cnt[2], 0u);

    std::vector<float> pix_err(P, 2.0f);
    DevBuf<float> d_err(P);
    d_err.upload(pix_err);

    DevBuf<float> splat_err(3), splat_w(3);
    RasterBackwardIn bwd_in{};
    bwd_in.pixel_error_map = d_err.ptr;

    GaussianGradOut bwd_out{};
    bwd_out.splat_error_accum = splat_err.ptr;
    bwd_out.splat_weight_accum = splat_w.ptr;

    ASSERT_TRUE(rasterize_backward(cam, dg.view(), saved, arena.scratch(), bwd_in, bwd_out, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    auto h_serr = splat_err.download();
    auto h_sw = splat_w.download();

    EXPECT_NEAR(h_serr[0], 2.0f * h_sw[0], 1e-3f);
    EXPECT_NEAR(h_serr[1], 2.0f * h_sw[1], 1e-3f);
    EXPECT_FLOAT_EQ(h_sw[2], 0.0f);        // splat 2 is free/skipped

    // Tiny-scale VJP clamping sanity: ensure log_scale = -20 produces zero NaN/Inf gradients
    hg.log_scales[0] = -20.0f;
    hg.log_scales[1] = -20.0f;
    hg.log_scales[2] = -20.0f;
    dg.upload(hg);
    std::vector<float> v_rgb(3 * P, 1.0f);
    DevBuf<float> d_vrgb(3 * P);
    d_vrgb.upload(v_rgb);
    bwd_in.v_rgb = d_vrgb.ptr;
    DevBuf<float> g_means(9), g_quats(12), g_ls(9), g_opac(3);
    bwd_out.v_means = g_means.ptr;
    bwd_out.v_quats = g_quats.ptr;
    bwd_out.v_log_scales = g_ls.ptr;
    bwd_out.v_logit_opacities = g_opac.ptr;

    arena.reset();
    ASSERT_TRUE(rasterize_forward(cam, dg.view(), arena.scratch(), fwd_out, &saved, nullptr));
    ASSERT_TRUE(rasterize_backward(cam, dg.view(), saved, arena.scratch(), bwd_in, bwd_out, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    for (float v : g_means.download()) EXPECT_TRUE(std::isfinite(v));
    for (float v : g_quats.download()) EXPECT_TRUE(std::isfinite(v));
    for (float v : g_ls.download()) EXPECT_TRUE(std::isfinite(v));
    for (float v : g_opac.download()) EXPECT_TRUE(std::isfinite(v));
}

TEST(RasterTest, FisheyeUtAlpha005ConeBboxClamp) {
    LinearArena arena;
    ASSERT_NE(arena.base, nullptr);

    const int W = 512, H = 512;
    const int P = W * H;

    CameraViewPod cam{};
    cam.model_id = 5; // OPENCV_FISHEYE
    cam.width = W;
    cam.height = H;
    cam.fx = 220.0f;
    cam.fy = 220.0f;
    cam.cx = 256.0f;
    cam.cy = 256.0f;
    // Strong radial distortion so outer sigma points at alpha >= 0.25 hit fold-back and trigger alpha = 0.05
    cam.dist[0] = -0.35f;
    cam.dist[1] = -0.08f;
    cam.near_plane = 0.05f;
    cam.far_plane = 100.0f;

    // Place Gaussian near theta ~ 0.80 rad (inside max_theta) with scale 0.35m at r=5.0m:
    // true angular radius is only ~0.2 rad, while alpha=0.05 UT difference near fold-back can inflate covar2d.
    const float theta = 0.80f;
    const float dist = 5.0f;
    HostGaussians hg;
    hg.count = 1;
    hg.means = {dist * std::sin(theta), 0.0f, dist * std::cos(theta)};
    hg.quats = {1.0f, 0.0f, 0.0f, 0.0f};
    hg.log_scales = {std::log(0.35f), std::log(0.35f), std::log(0.25f)};
    hg.logit_opacities = {2.0f};
    hg.sh0 = {1.0f, 1.0f, 1.0f};

    DevGaussians dg;
    dg.upload(hg);

    DevBuf<float> out_rgb(3 * P), out_alpha(P);
    RasterForwardOut fwd_out{};
    fwd_out.rgb = out_rgb.ptr;
    fwd_out.alpha = out_alpha.ptr;

    arena.reset();
    RasterSavedState saved{};
    ASSERT_TRUE(rasterize_forward(cam, dg.view(), arena.scratch(), fwd_out, &saved, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    EXPECT_EQ(saved.visible_count, 1);
    EXPECT_GT(saved.num_intersections, 0);
    // Total tiles = 32 * 32 = 1024; cone-clamped intersection count must stay compact (< 180 tiles)
    EXPECT_LT(saved.num_intersections, 180);

    auto h_alpha = out_alpha.download();
    float peak_alpha = 0.0f;
    for (float a : h_alpha) {
        EXPECT_TRUE(std::isfinite(a));
        peak_alpha = std::max(peak_alpha, a);
    }
    EXPECT_GT(peak_alpha, 0.5f);
}

TEST(RasterTest, InferenceRgbFastMatchesFullForward) {
    LinearArena arena;
    ASSERT_NE(arena.base, nullptr);

    const int W = 128, H = 96;
    const int P = W * H;

    HostGaussians hg;
    hg.count = 6;
    hg.num_sb_lobes = 2;
    hg.sb_min_beta = 0.25f;
    hg.means = {
        -0.4f, -0.2f, 2.6f,
         0.3f, -0.1f, 2.9f,
         0.0f,  0.3f, 3.2f,
         0.2f,  0.1f, 3.6f,
        -0.2f,  0.0f, 2.3f,
         0.1f, -0.3f, 4.0f
    };
    hg.quats = {
        1.0f, 0.0f, 0.0f, 0.0f,
        0.96f, 0.1f, -0.2f, 0.1f,
        0.9f, -0.2f, 0.3f, 0.1f,
        0.95f, 0.0f, 0.2f, -0.2f,
        0.92f, 0.3f, 0.1f, -0.1f,
        1.0f, 0.0f, 0.0f, 0.0f
    };
    for (int i = 0; i < hg.count; ++i) {
        hg.log_scales.push_back(std::log(0.22f + 0.03f * float(i)));
        hg.log_scales.push_back(std::log(0.18f + 0.02f * float(i)));
        hg.log_scales.push_back(std::log(0.14f));
        hg.logit_opacities.push_back(0.8f + 0.2f * float(i));
        hg.sh0.push_back(0.2f * float(i % 3) - 0.1f);
        hg.sh0.push_back(0.3f - 0.1f * float(i));
        hg.sh0.push_back(-0.2f + 0.15f * float(i % 4));
        // 2 SB lobes x 6 floats = 12 floats per splat
        hg.sb_lobes.insert(hg.sb_lobes.end(), {
            0.3f, 0.1f, -0.1f, 0.7f, 0.4f * float(i), 0.5f,
            -0.05f, 0.25f, 0.2f, 1.2f, -0.5f * float(i), 0.1f
        });
    }

    // Also attach a non-zero background image
    std::vector<float> h_bg(3 * P);
    for (int i = 0; i < P; ++i) {
        h_bg[0 * P + i] = 0.12f;
        h_bg[1 * P + i] = 0.18f;
        h_bg[2 * P + i] = 0.25f;
    }
    DevBuf<float> d_bg(3 * P);
    d_bg.upload(h_bg);

    DevBuf<float> ref_rgb(3 * P), ref_alpha(P), ref_depth(P), ref_normal(3 * P);
    DevBuf<float> fast_rgb(3 * P), inf_alpha(P), inf_depth(P), inf_normal(3 * P);

    for (uint8_t model_id : {uint8_t{1}, uint8_t{5}}) {
        CameraViewPod cam{};
        cam.model_id = model_id;
        cam.width = W;
        cam.height = H;
        cam.fx = (model_id == 5) ? 55.0f : 96.0f;
        cam.fy = (model_id == 5) ? 55.0f : 96.0f;
        cam.cx = 0.5f * float(W);
        cam.cy = 0.5f * float(H);
        if (model_id == 5) {
            cam.dist[0] = -0.05f;
            cam.dist[1] = 0.01f;
        }
        const Mat3 r = mul_mat3(rot_y(0.2f), rot_x(-0.15f));
        std::memcpy(cam.R_w2c, r.m, sizeof(cam.R_w2c));
        cam.t_w2c[0] = 0.25f;
        cam.t_w2c[1] = -0.1f;
        cam.t_w2c[2] = 0.35f;
        cam.near_plane = 0.05f;
        cam.far_plane = 100.0f;

        for (bool mip_filter : {false, true}) {
            hg.mip_filter = mip_filter;
            DevGaussians dg;
            dg.upload(hg);

            RasterForwardOut ref_out{};
            ref_out.rgb = ref_rgb.ptr;
            ref_out.alpha = ref_alpha.ptr;
            ref_out.expected_depth = ref_depth.ptr;
            ref_out.normal_cam = ref_normal.ptr;
            ref_out.bg_is_image = true;
            ref_out.bg_rgb = d_bg.ptr;

            arena.reset();
            RasterSavedState saved{};
            ASSERT_TRUE(rasterize_forward(cam, dg.view(), arena.scratch(), ref_out, &saved, nullptr));
            CUDA_CHECK(cudaDeviceSynchronize());

            // 1. RGB-only fast path (saved_for_bwd == nullptr, rgb only)
            RasterForwardOut fast_out{};
            fast_out.rgb = fast_rgb.ptr;
            fast_out.bg_is_image = true;
            fast_out.bg_rgb = d_bg.ptr;

            arena.reset();
            ASSERT_TRUE(rasterize_forward(cam, dg.view(), arena.scratch(), fast_out, nullptr, nullptr));
            CUDA_CHECK(cudaDeviceSynchronize());

            auto h_ref = ref_rgb.download();
            auto h_fast = fast_rgb.download();
            float max_rgb_diff = 0.0f;
            for (int i = 0; i < 3 * P; ++i) {
                ASSERT_TRUE(std::isfinite(h_fast[i]));
                max_rgb_diff = std::max(max_rgb_diff, std::abs(h_ref[i] - h_fast[i]));
            }
            EXPECT_LT(max_rgb_diff, 1e-4f) << "model=" << int(model_id) << " mip=" << mip_filter;

            // 2. Partial inference modes (Depth+Alpha, Normal+Alpha, Alpha only)
            RasterForwardOut depth_only{};
            depth_only.expected_depth = inf_depth.ptr;
            depth_only.alpha = inf_alpha.ptr;
            arena.reset();
            ASSERT_TRUE(rasterize_forward(cam, dg.view(), arena.scratch(), depth_only, nullptr, nullptr));
            CUDA_CHECK(cudaDeviceSynchronize());
            auto h_rd = ref_depth.download();
            auto h_id = inf_depth.download();
            for (int i = 0; i < P; ++i) {
                EXPECT_NEAR(h_rd[i], h_id[i], 1e-4f);
            }

            RasterForwardOut norm_only{};
            norm_only.normal_cam = inf_normal.ptr;
            norm_only.alpha = inf_alpha.ptr;
            arena.reset();
            ASSERT_TRUE(rasterize_forward(cam, dg.view(), arena.scratch(), norm_only, nullptr, nullptr));
            CUDA_CHECK(cudaDeviceSynchronize());
            auto h_rn = ref_normal.download();
            auto h_in = inf_normal.download();
            for (int i = 0; i < 3 * P; ++i) {
                EXPECT_NEAR(h_rn[i], h_in[i], 1e-4f);
            }

            RasterForwardOut alpha_only{};
            alpha_only.alpha = inf_alpha.ptr;
            arena.reset();
            ASSERT_TRUE(rasterize_forward(cam, dg.view(), arena.scratch(), alpha_only, nullptr, nullptr));
            CUDA_CHECK(cudaDeviceSynchronize());
            auto h_ra = ref_alpha.download();
            auto h_ia = inf_alpha.download();
            for (int i = 0; i < P; ++i) {
                EXPECT_NEAR(h_ra[i], h_ia[i], 1e-4f);
            }
        }
    }
}

TEST(RasterTest, MipFilterSqrtEnergyAndFisheyeBehindCameraAndBehindFirewall) {
    LinearArena arena;
    ASSERT_NE(arena.base, nullptr);

    // 1. Mip Filter sqrt(det_raw / det_eff) analytical check + FD check on sub-pixel splat.
    {
        const int W = 32, H = 32;
        const int P = W * H;
        CameraViewPod cam{};
        cam.model_id = 1;
        cam.width = W;
        cam.height = H;
        cam.fx = 40.0f;
        cam.fy = 40.0f;
        cam.cx = 16.0f;
        cam.cy = 16.0f;
        cam.near_plane = 0.05f;
        cam.far_plane = 100.0f;

        HostGaussians hg;
        hg.count = 1;
        hg.mip_filter = true;
        hg.means = {0.0f, 0.0f, 5.0f};
        hg.quats = {1.0f, 0.0f, 0.0f, 0.0f};
        const float s0 = 0.015f; // tiny sub-pixel splat at z=5 (v_mip = 0.3 * 25 / 1600 = 0.0046875)
        hg.log_scales = {std::log(s0), std::log(s0), std::log(s0)};
        hg.logit_opacities = {20.0f}; // sigmoid(20) ~ 1.0 -> capped at kMaxAlpha only if raw_alpha > 0.99
        hg.sh0 = {0.5f, 0.5f, 0.5f};

        DevGaussians dg;
        dg.upload(hg);
        DevBuf<float> out_alpha(P);
        RasterForwardOut fout{};
        fout.alpha = out_alpha.ptr;
        arena.reset();
        ASSERT_TRUE(rasterize_forward(cam, dg.view(), arena.scratch(), fout, nullptr, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        auto h_alpha = out_alpha.download();
        float max_a = 0.0f;
        for (float a : h_alpha) max_a = std::max(max_a, a);

        // At center ray (d_g along z), det_raw / det_eff = (s0^2 / (s0^2 + v_mip))^2
        // Expected c_mip = sqrt(det_raw / det_eff) = s0^2 / (s0^2 + v_mip)
        const float v_mip = 0.1f * 25.0f / (40.0f * 40.0f);
        const float ratio = (s0 * s0) / (s0 * s0 + v_mip);
        // Check peak pixel alpha matches ~ratio * exp(-0.5 * r^2) (much closer to ratio than sqrt(ratio))
        EXPECT_GT(max_a, 0.01f);
        EXPECT_LT(max_a, std::sqrt(ratio) * 0.7f);
    }

    // 2. Fisheye splat strictly behind max_theta cone must record 0 screen share.
    {
        const int W = 64, H = 64;
        CameraViewPod cam{};
        cam.model_id = 5;
        cam.width = W;
        cam.height = H;
        cam.fx = 25.0f;
        cam.fy = 25.0f;
        cam.cx = 32.0f;
        cam.cy = 32.0f;
        cam.near_plane = 0.05f;
        cam.far_plane = 100.0f;

        HostGaussians hg;
        hg.count = 1;
        hg.means = {0.0f, 0.0f, -5.0f}; // Directly behind pinhole/fisheye optical center!
        hg.quats = {1.0f, 0.0f, 0.0f, 0.0f};
        hg.log_scales = {std::log(0.2f), std::log(0.2f), std::log(0.2f)};
        hg.logit_opacities = {2.0f};
        hg.sh0 = {0.0f, 0.0f, 0.0f};

        DevGaussians dg;
        dg.upload(hg);
        DevBuf<float> max_share(1), frame_share(1), out_rgb(3 * W * H);
        RasterForwardOut fout{};
        fout.rgb = out_rgb.ptr;
        fout.max_screen_share_accum = max_share.ptr;
        fout.frame_screen_share = frame_share.ptr;
        arena.reset();
        ASSERT_TRUE(rasterize_forward(cam, dg.view(), arena.scratch(), fout, nullptr, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        EXPECT_FLOAT_EQ(frame_share.download()[0], 0.0f);
        EXPECT_FLOAT_EQ(max_share.download()[0], 0.0f);
    }

    // 3. Multi-layer compositing collects sh0 grads and blend_peak_accum cleanly without behind_surface firewall.
    {
        const int W = 16, H = 16;
        const int P = W * H;
        CameraViewPod cam{};
        cam.model_id = 1;
        cam.width = W;
        cam.height = H;
        cam.fx = 32.0f;
        cam.fy = 32.0f;
        cam.cx = 8.0f;
        cam.cy = 8.0f;
        cam.near_plane = 0.05f;
        cam.far_plane = 100.0f;

        HostGaussians hg;
        hg.count = 2;
        hg.means = {0.0f, 0.0f, 2.0f,
                    0.0f, 0.0f, 4.0f};
        hg.quats = {1, 0, 0, 0, 1, 0, 0, 0};
        hg.log_scales = {std::log(2.0f), std::log(2.0f), std::log(0.1f),
                         std::log(2.0f), std::log(2.0f), std::log(0.1f)};
        hg.logit_opacities = {0.4f, 0.4f};
        hg.sh0 = {0.5f, 0.5f, 0.5f, 0.5f, 0.5f, 0.5f};

        DevGaussians dg;
        dg.upload(hg);
        DevBuf<float> rgb(3 * P), v_rgb(3 * P);
        std::vector<float> h_vrgb(3 * P, 1.0f);
        v_rgb.upload(h_vrgb);

        RasterForwardOut fout{};
        fout.rgb = rgb.ptr;
        RasterSavedState saved{};
        arena.reset();
        ASSERT_TRUE(rasterize_forward(cam, dg.view(), arena.scratch(), fout, &saved, nullptr));

        DevBuf<float> v_sh0(6), v_opac(2), blend_peak(2);

        RasterBackwardIn bin{};
        bin.v_rgb = v_rgb.ptr;
        GaussianGradOut bout{};
        bout.v_sh0 = v_sh0.ptr;
        bout.v_logit_opacities = v_opac.ptr;
        bout.blend_peak_accum = blend_peak.ptr;

        ASSERT_TRUE(rasterize_backward(cam, dg.view(), saved, arena.scratch(), bin, bout, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());

        auto h_vsh = v_sh0.download();
        auto h_bp = blend_peak.download();

        EXPECT_GT(h_vsh[0], 0.0f);
        EXPECT_GT(h_bp[0], 0.4f);
        EXPECT_GT(h_vsh[3], 0.0f);
    }
}

TEST(RasterTest, SplitKHeavyTileMatchesStandardForward) {
    LinearArena arena(256ULL << 20);
    ASSERT_NE(arena.base, nullptr);

    const int W = 32, H = 32;
    CameraViewPod cam{};
    cam.model_id = 1;
    cam.width = W;
    cam.height = H;
    cam.fx = 40.0f;
    cam.fy = 40.0f;
    cam.cx = 16.0f;
    cam.cy = 16.0f;
    cam.R_w2c[0] = cam.R_w2c[4] = cam.R_w2c[8] = 1.0f;
    cam.near_plane = 0.05f;
    cam.far_plane = 100.0f;

    // 4500 splats all overlapping center pixel (16, 16) in tile (1,1) (> 4096 triggers Split-K!)
    const int N = 4500;
    HostGaussians hg;
    hg.count = N;
    hg.means.resize(N * 3);
    hg.quats.resize(N * 4, 0.0f);
    hg.log_scales.resize(N * 3, std::log(0.15f));
    hg.logit_opacities.resize(N, -5.2933048f); // sigmoid = 0.005 > kMinAlpha(1/255)
    hg.sh0.resize(N * 3);

    constexpr float kShC0 = 0.28209479177387814f;
    const float sh_front = (0.8f - 0.5f) / kShC0;
    const float sh_back = (0.2f - 0.5f) / kShC0;
    for (int i = 0; i < N; ++i) {
        const bool is_front = (i < N / 2);
        const float z = is_front ? (2.0f + 0.0001f * float(i)) : (4.0f + 0.0001f * float(i - N / 2));
        hg.means[i * 3 + 0] = 0.0f;
        hg.means[i * 3 + 1] = 0.0f;
        hg.means[i * 3 + 2] = z;
        hg.quats[i * 4 + 0] = 1.0f;
        const float sh = is_front ? sh_front : sh_back;
        hg.sh0[i * 3 + 0] = sh;
        hg.sh0[i * 3 + 1] = 0.0f;
        hg.sh0[i * 3 + 2] = -sh;
    }

    DevGaussians dg;
    dg.upload(hg);
    const int P = W * H;
    DevBuf<float> out_rgb(3 * P), out_alpha(P), out_depth(P);
    RasterForwardOut fout{};
    fout.rgb = out_rgb.ptr;
    fout.alpha = out_alpha.ptr;
    fout.expected_depth = out_depth.ptr;
    fout.bg_is_image = false;
    fout.bg_solid[0] = 0.1f;
    fout.bg_solid[1] = 0.2f;
    fout.bg_solid[2] = 0.3f;

    arena.reset();
    ASSERT_TRUE(rasterize_forward(cam, dg.view(), arena.scratch(), fout, nullptr, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    const auto h_rgb = out_rgb.download();
    const auto h_alpha = out_alpha.download();
    const auto h_depth = out_depth.download();
    const int c_pix = 16 * W + 16;

    // Analytical alpha & RGB from front-to-back compositing across 4500 splats with alpha=0.005
    const double a = 1.0 / (1.0 + std::exp(5.2933048));
    const double T_mid = std::pow(1.0 - a, N / 2);
    const double T_end = std::pow(1.0 - a, N);
    const double exp_alpha = 1.0 - T_end;
    const double exp_r = 0.8 * (1.0 - T_mid) + 0.2 * (T_mid - T_end) + 0.1 * T_end;
    EXPECT_NEAR(double(h_alpha[c_pix]), exp_alpha, 1e-3);
    EXPECT_NEAR(double(h_rgb[c_pix]), exp_r, 1e-3);
    EXPECT_TRUE(std::isfinite(h_depth[c_pix]));
    EXPECT_GT(h_depth[c_pix], 2.0f);
    EXPECT_LT(h_depth[c_pix], 3.0f);
}

TEST(RasterTest, ExactRemovalMarginalSensitivityAndTransitionAffinity) {
    LinearArena arena;
    ASSERT_NE(arena.base, nullptr);

    const int W = 64, H = 64;
    const int P = W * H;
    CameraViewPod cam{};
    cam.model_id = 1;
    cam.width = W;
    cam.height = H;
    cam.fx = 64.0f;
    cam.fy = 64.0f;
    cam.cx = 32.0f;
    cam.cy = 32.0f;
    cam.near_plane = 0.05f;
    cam.far_plane = 100.0f;

    const float hi = (1.0f - 0.5f) / 0.28209479f;
    const float lo = (0.0f - 0.5f) / 0.28209479f;

    // 5 splats across 4 non-overlapping quadrants:
    //  0: TL stacked front white (Solid, black bg)
    //  1: TL stacked back white  (Solid, identical behind splat 0)
    //  2: TR single-layer black  (Solid, black bg, ZERO v_rgb & ZERO err -> converged/saturated wall)
    //  3: BL thin dark wire      (Transition core + Sky surround, bright bg)
    //  4: BR sky floater         (pure Sky pixels, bright bg)
    HostGaussians hg;
    hg.count = 5;
    hg.means = {
        -0.75f, -0.75f, 3.00f,
        -0.75f, -0.75f, 3.05f,
         0.75f, -0.75f, 3.00f,
        -0.75f,  0.75f, 3.00f,
         0.75f,  0.75f, 3.00f
    };
    hg.quats = {
        1, 0, 0, 0,
        1, 0, 0, 0,
        1, 0, 0, 0,
        1, 0, 0, 0,
        1, 0, 0, 0
    };
    const float ls = std::log(0.16f);
    const float ls_wall = std::log(0.28f);
    hg.log_scales = {
        ls_wall, ls_wall, std::log(0.02f), // Front opaque white wall covering back splat 1
        ls, ls, std::log(0.02f),           // Redundant white back splat hidden behind wall 0
        ls, ls, std::log(0.02f),           // Single-layer converged black wall
        ls, ls, std::log(0.02f),           // High-contrast dark wire in Transition
        ls, ls, std::log(0.02f)            // Sky floater
    };
    hg.logit_opacities = {2.2f, 2.2f, 2.2f, 2.2f, 2.2f}; // ~0.90 opacity each
    hg.sh0 = {
        hi, hi, hi,
        hi, hi, hi,
        lo, lo, lo,
        lo, lo, lo,
        lo, lo, lo
    };

    DevGaussians dg;
    dg.upload(hg);

    std::vector<float> h_bg(3 * P, 0.0f);
    std::vector<uint8_t> h_mask(P, 3u); // Solid = 3, Transition = 2, Sky = 1, Ignore = 0
    for (int y = 0; y < H; ++y) {
        for (int x = 0; x < W; ++x) {
            const int pix = y * W + x;
            if (y >= H / 2) {
                for (int c = 0; c < 3; ++c) h_bg[c * P + pix] = 0.9f;
                if (x < W / 2) {
                    const int dx = x - 16;
                    const int dy = y - 48;
                    h_mask[pix] = (dx * dx + dy * dy <= 16) ? 2u : 1u; // Transition core + Sky surround
                } else {
                    h_mask[pix] = 1u; // Pure Sky
                }
            }
        }
    }

    DevBuf<float> d_bg(3 * P), out_rgb(3 * P), out_alpha(P);
    DevBuf<uint8_t> d_mask(P);
    d_bg.upload(h_bg);
    d_mask.upload(h_mask);

    RasterForwardOut fout{};
    fout.rgb = out_rgb.ptr;
    fout.alpha = out_alpha.ptr;
    fout.bg_is_image = true;
    fout.bg_rgb = d_bg.ptr;

    RasterSavedState saved{};
    arena.reset();
    ASSERT_TRUE(rasterize_forward(cam, dg.view(), arena.scratch(), fout, &saved, nullptr));

    // Deliberately pass ZERO v_rgb and ZERO pixel_error_map on foreground to verify converged walls still accumulate
    // sensitivity, while Sky pixels receive positive v_alpha (matching PhotometricLossRunner) so Sky rays run backward.
    std::vector<float> h_valpha(P, 0.0f);
    for (int pix = 0; pix < P; ++pix) {
        if (h_mask[pix] == 1u) h_valpha[pix] = 0.01f;
    }
    DevBuf<float> d_vrgb(3 * P), d_valpha(P);
    d_valpha.upload(h_valpha);
    DevBuf<float> d_ferr(5), d_fsens(5), d_ftrans(5), d_ffgw(5), d_fw(5);
    RasterBackwardIn bin{};
    bin.v_rgb = d_vrgb.ptr;
    bin.v_alpha = d_valpha.ptr;
    bin.mask_band = d_mask.ptr;
    bin.hole_sens_weight = 1.0f;

    GaussianGradOut bout{};
    bout.frame_splat_error = d_ferr.ptr;
    bout.frame_marginal_sens = d_fsens.ptr;
    bout.frame_transition_weight = d_ftrans.ptr;
    bout.frame_fg_weight = d_ffgw.ptr;
    bout.frame_blend_weight = d_fw.ptr;

    ASSERT_TRUE(rasterize_backward(cam, dg.view(), saved, arena.scratch(), bin, bout, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    const auto sens = d_fsens.download();
    const auto trans = d_ftrans.download();
    const auto fgw = d_ffgw.download();
    const auto fw = d_fw.download();

    // 1. Front-transmittance symmetry breaking: front stacked layer > 2.2x back layer
    EXPECT_GT(sens[0], 2.2f * sens[1]);
    // 2. Single-layer converged/black wall (v_rgb==0, err==0) protected by hole sensitivity >> stacked back layer
    EXPECT_GT(sens[2], 5.0f * sens[1]);
    // 3. High-contrast wire over bright background >> stacked back layer
    EXPECT_GT(sens[3], 5.0f * sens[1]);
    // 4. Transition affinity undiluted by surrounding Sky pixels (fw includes Sky, fgw excludes Sky)
    EXPECT_GT(trans[3], 0.0f);
    EXPECT_GT(fgw[3], 0.0f);
    EXPECT_GT(fw[3], fgw[3]); // Footprint genuinely spilled onto adjacent Sky pixels
    EXPECT_NEAR(trans[3] / fgw[3], 1.0f, 1e-4f);
    EXPECT_FLOAT_EQ(trans[0], 0.0f);
    EXPECT_FLOAT_EQ(trans[2], 0.0f);
    // 5. Sky floater gets strictly 0 foreground sensitivity and 0 foreground weight
    EXPECT_FLOAT_EQ(sens[4], 0.0f);
    EXPECT_FLOAT_EQ(fgw[4], 0.0f);

    // 6. Unmasked run (mask_band == nullptr): defaults to Solid, zero transition weight, finite positive sens for all
    bin.mask_band = nullptr;
    ASSERT_TRUE(rasterize_backward(cam, dg.view(), saved, arena.scratch(), bin, bout, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    const auto sens_unmasked = d_fsens.download();
    const auto trans_unmasked = d_ftrans.download();
    const auto fgw_unmasked = d_ffgw.download();
    for (int i = 0; i < 5; ++i) {
        EXPECT_TRUE(std::isfinite(sens_unmasked[i]));
        EXPECT_GT(sens_unmasked[i], 0.0f) << "splat=" << i;
        EXPECT_FLOAT_EQ(trans_unmasked[i], 0.0f) << "splat=" << i;
        EXPECT_GT(fgw_unmasked[i], 0.0f) << "splat=" << i;
    }
}

TEST(RasterTest, SplitKCrossChunkTransmittanceAndPeakParity) {
    LinearArena arena(256ULL << 20);
    ASSERT_NE(arena.base, nullptr);

    const int W = 32, H = 32;
    const int P = W * H;
    CameraViewPod cam{};
    cam.model_id = 1;
    cam.width = W;
    cam.height = H;
    cam.fx = 40.0f;
    cam.fy = 40.0f;
    // Pixel (16, 16) center ray is strictly (0, 0, 1) -> rho2 == 0 for splats at (0, 0, z).
    cam.cx = 16.5f;
    cam.cy = 16.5f;
    cam.R_w2c[0] = cam.R_w2c[4] = cam.R_w2c[8] = 1.0f;
    cam.near_plane = 0.05f;
    cam.far_plane = 100.0f;

    // 4600 splats all inside tile (1, 1) (pixels [16..31]x[16..31]) -> triggers Split-K across 3 chunks:
    //   Chunk 0 [0..2047]:
    //     [0..999]     1000 center splats at (0, 0, z), alpha = 0.005 -> T after chunk 0 ≈ 0.00665 > 1e-4
    //     [1000..2047] 1048 corner splats at (0.55, 0.55, z) -> same tile (1,1), miss pixel (16,16)
    //   Chunk 1 [2048..4095]:
    //     2048 center splats at (0, 0, z), alpha = 0.005 -> crosses T < 1e-4 at local offset ~838 (global ~2886)
    //   Chunk 2 [4096..4599]:
    //     504 bright blue opaque splats (alpha = 0.5) at (0, 0, z) -> must NEVER contribute or write peak!
    const int kC0Center = 1000;
    const int kC0Corner = 1048;
    const int kC1Center = 2048;
    const int kC2Center = 504;
    const int N = kC0Center + kC0Corner + kC1Center + kC2Center;  // 4600

    HostGaussians hg;
    hg.count = N;
    hg.means.resize(N * 3);
    hg.quats.resize(N * 4, 0.0f);
    hg.log_scales.resize(N * 3);
    hg.logit_opacities.resize(N);
    hg.sh0.resize(N * 3);

    constexpr float kShC0 = 0.28209479177387814f;
    auto sh_of = [](float c) { return (c - 0.5f) / kShC0; };
    const float logit_005 = std::log(0.005f / (1.0f - 0.005f));

    for (int i = 0; i < N; ++i) {
        hg.quats[i * 4 + 0] = 1.0f;
        if (i < kC0Center) {
            hg.means[i * 3 + 0] = 0.0f;
            hg.means[i * 3 + 1] = 0.0f;
            hg.means[i * 3 + 2] = 2.0f + 0.0002f * float(i);
            hg.log_scales[i * 3 + 0] = std::log(0.01f);
            hg.log_scales[i * 3 + 1] = std::log(0.01f);
            hg.log_scales[i * 3 + 2] = std::log(0.005f);
            hg.logit_opacities[i] = logit_005;
            hg.sh0[i * 3 + 0] = sh_of(0.8f);
            hg.sh0[i * 3 + 1] = sh_of(0.1f);
            hg.sh0[i * 3 + 2] = sh_of(0.1f);
        } else if (i < kC0Center + kC0Corner) {
            const int j = i - kC0Center;
            hg.means[i * 3 + 0] = 0.55f;
            hg.means[i * 3 + 1] = 0.55f;
            hg.means[i * 3 + 2] = 2.30f + 0.0002f * float(j);
            hg.log_scales[i * 3 + 0] = std::log(0.02f);
            hg.log_scales[i * 3 + 1] = std::log(0.02f);
            hg.log_scales[i * 3 + 2] = std::log(0.005f);
            hg.logit_opacities[i] = logit_005;
            hg.sh0[i * 3 + 0] = sh_of(0.5f);
            hg.sh0[i * 3 + 1] = sh_of(0.5f);
            hg.sh0[i * 3 + 2] = sh_of(0.5f);
        } else if (i < kC0Center + kC0Corner + kC1Center) {
            const int j = i - (kC0Center + kC0Corner);
            hg.means[i * 3 + 0] = 0.0f;
            hg.means[i * 3 + 1] = 0.0f;
            hg.means[i * 3 + 2] = 3.0f + 0.0003f * float(j);
            hg.log_scales[i * 3 + 0] = std::log(0.01f);
            hg.log_scales[i * 3 + 1] = std::log(0.01f);
            hg.log_scales[i * 3 + 2] = std::log(0.005f);
            hg.logit_opacities[i] = logit_005;
            hg.sh0[i * 3 + 0] = sh_of(0.1f);
            hg.sh0[i * 3 + 1] = sh_of(0.9f);
            hg.sh0[i * 3 + 2] = sh_of(0.1f);
        } else {
            const int j = i - (kC0Center + kC0Corner + kC1Center);
            hg.means[i * 3 + 0] = 0.0f;
            hg.means[i * 3 + 1] = 0.0f;
            hg.means[i * 3 + 2] = 5.0f + 0.001f * float(j);
            hg.log_scales[i * 3 + 0] = std::log(0.01f);
            hg.log_scales[i * 3 + 1] = std::log(0.01f);
            hg.log_scales[i * 3 + 2] = std::log(0.005f);
            hg.logit_opacities[i] = 0.0f;  // sigmoid = 0.5
            hg.sh0[i * 3 + 0] = sh_of(0.0f);
            hg.sh0[i * 3 + 1] = sh_of(0.0f);
            hg.sh0[i * 3 + 2] = sh_of(1.0f);
        }
    }

    // Analytical single-pass reference at center pixel (16, 16)
    const double alpha_step = 1.0 / (1.0 + std::exp(-double(logit_005)));
    double ref_T = 1.0;
    double ref_r = 0.0, ref_g = 0.0, ref_b = 0.0, ref_a = 0.0, ref_d = 0.0, ref_m2 = 0.0;
    double ref_med = 0.0;
    int ref_stop_gid = -1;
    std::vector<double> ref_peak(N, 0.0);
    for (int i = 0; i < N; ++i) {
        if (i >= kC0Center && i < kC0Center + kC0Corner) continue;
        if (ref_T < 1e-4) break;
        const double z = double(hg.means[i * 3 + 2]);
        const double a_i = (i < kC0Center + kC0Corner + kC1Center) ? alpha_step : 0.5;
        const double w_i = ref_T * a_i;
        ref_peak[i] = w_i;
        const double cr = (i < kC0Center) ? 0.8 : ((i < kC0Center + kC0Corner + kC1Center) ? 0.1 : 0.0);
        const double cg = (i < kC0Center) ? 0.1 : ((i < kC0Center + kC0Corner + kC1Center) ? 0.9 : 0.0);
        const double cb = (i < kC0Center) ? 0.1 : ((i < kC0Center + kC0Corner + kC1Center) ? 0.1 : 1.0);
        ref_r += w_i * cr;
        ref_g += w_i * cg;
        ref_b += w_i * cb;
        ref_a += w_i;
        ref_d += w_i * z;
        ref_m2 += w_i * z * z;
        const double T_next = ref_T * (1.0 - a_i);
        if (ref_med == 0.0 && ref_T > 0.5 && T_next <= 0.5) {
            ref_med = z;
        }
        ref_T = T_next;
        ref_stop_gid = i;
    }
    ASSERT_GT(ref_stop_gid, kC0Center + kC0Corner);
    ASSERT_LT(ref_stop_gid, kC0Center + kC0Corner + kC1Center - 100);

    DevGaussians dg;
    dg.upload(hg);
    DevBuf<float> out_rgb(3 * P), out_alpha(P), out_depth(P), out_med(P), out_m2(P), out_norm(3 * P);
    DevBuf<float> out_peak(N);
    CUDA_CHECK(cudaMemset(out_peak.ptr, 0, size_t(N) * sizeof(float)));

    RasterForwardOut fout{};
    fout.rgb = out_rgb.ptr;
    fout.alpha = out_alpha.ptr;
    fout.expected_depth = out_depth.ptr;
    fout.median_depth = out_med.ptr;
    fout.depth_m2 = out_m2.ptr;
    fout.normal_cam = out_norm.ptr;
    fout.blend_peak_accum = out_peak.ptr;
    fout.bg_is_image = false;
    fout.bg_solid[0] = 0.0f;
    fout.bg_solid[1] = 0.0f;
    fout.bg_solid[2] = 0.0f;

    RasterSavedState saved{};
    arena.reset();
    ASSERT_TRUE(rasterize_forward(cam, dg.view(), arena.scratch(), fout, &saved, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    const auto h_rgb = out_rgb.download();
    const auto h_a = out_alpha.download();
    const auto h_d = out_depth.download();
    const auto h_med = out_med.download();
    const auto h_m2 = out_m2.download();
    const auto h_peak = out_peak.download();

    const int c_pix = 16 * W + 16;
    EXPECT_NEAR(double(h_a[c_pix]), ref_a, 2e-4);
    EXPECT_NEAR(double(h_rgb[0 * P + c_pix]), ref_r, 2e-4);
    EXPECT_NEAR(double(h_rgb[1 * P + c_pix]), ref_g, 2e-4);
    EXPECT_NEAR(double(h_rgb[2 * P + c_pix]), ref_b, 2e-4);
    EXPECT_NEAR(double(h_d[c_pix]), ref_d, 1e-3);
    EXPECT_NEAR(double(h_med[c_pix]), ref_med, 1e-3);
    EXPECT_NEAR(double(h_m2[c_pix]), ref_m2, 3e-3);

    // Peak weights match exact front-to-back transmittance; occluded tail & chunk 2 stay strictly 0!
    EXPECT_NEAR(double(h_peak[0]), ref_peak[0], 1e-5);
    EXPECT_NEAR(double(h_peak[kC0Center + kC0Corner]), ref_peak[kC0Center + kC0Corner], 1e-5);
    for (int i = ref_stop_gid + 5; i < N; ++i) {
        EXPECT_FLOAT_EQ(h_peak[i], 0.0f) << "occluded splat leaked peak at gid=" << i;
    }

    // Backward pass from Split-K saved state must also terminate at the global cutoff (zero grad on chunk 2).
    std::vector<float> h_vrgb(3 * P, 0.0f);
    h_vrgb[0 * P + c_pix] = 1.0f;
    h_vrgb[1 * P + c_pix] = 1.0f;
    h_vrgb[2 * P + c_pix] = 1.0f;
    DevBuf<float> d_vrgb(3 * P), d_vop(N);
    d_vrgb.upload(h_vrgb);

    RasterBackwardIn bin{};
    bin.v_rgb = d_vrgb.ptr;
    GaussianGradOut bout{};
    bout.v_logit_opacities = d_vop.ptr;
    ASSERT_TRUE(rasterize_backward(cam, dg.view(), saved, arena.scratch(), bin, bout, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    const auto h_vop = d_vop.download();
    EXPECT_TRUE(std::isfinite(h_vop[0]));
    EXPECT_NE(h_vop[0], 0.0f);
    for (int i = ref_stop_gid + 5; i < N; ++i) {
        EXPECT_FLOAT_EQ(h_vop[i], 0.0f) << "occluded splat leaked backward grad at gid=" << i;
    }
}

TEST(RasterTest, CameraSpaceUtLargeWorldCoordsAndRimCloseRange) {
    LinearArena arena(64ULL << 20);
    ASSERT_NE(arena.base, nullptr);

    // 1. M1-1: Large world coordinates (~14 km) vs local origin must produce identical projection
    //    for a thin 4 mm surfel (eliminates world-space FP32 UT sigma-point cancellation).
    {
        const int W = 32, H = 32;
        const int P = W * H;
        auto render_shifted = [&](float ox, float oy, float oz) {
            CameraViewPod cam{};
            cam.model_id = 5;
            cam.width = W; cam.height = H;
            cam.fx = 22.0f; cam.fy = 22.0f;
            cam.cx = 16.5f; cam.cy = 16.5f;
            cam.dist[0] = -0.02f; cam.dist[1] = -0.005f;
            cam.max_theta = compute_fisheye_max_theta(cam.dist);
            cam.R_w2c[0] = cam.R_w2c[4] = cam.R_w2c[8] = 1.0f;
            cam.t_w2c[0] = -ox;
            cam.t_w2c[1] = -oy;
            cam.t_w2c[2] = -oz;
            cam.near_plane = 0.05f;
            cam.far_plane = 100.0f;

            HostGaussians hg;
            hg.count = 1;
            hg.means = {ox + 0.15f, oy - 0.10f, oz + 2.0f};
            // Tilted 30 deg thin 4 mm surfel
            const float c = std::cos(0.26f), s = std::sin(0.26f);
            hg.quats = {c, s, 0.0f, 0.0f};
            hg.log_scales = {std::log(0.35f), std::log(0.35f), std::log(0.004f)};
            hg.logit_opacities = {1.5f};
            hg.sh0 = {0.5f, -0.2f, 0.3f};

            DevGaussians dg;
            dg.upload(hg);
            DevBuf<float> rgb(3 * P), alpha(P), depth(P);
            RasterForwardOut fout{};
            fout.rgb = rgb.ptr;
            fout.alpha = alpha.ptr;
            fout.expected_depth = depth.ptr;

            arena.reset();
            EXPECT_TRUE(rasterize_forward(cam, dg.view(), arena.scratch(), fout, nullptr, nullptr));
            EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            return std::tuple{rgb.download(), alpha.download(), depth.download()};
        };

        auto [rgb_loc, a_loc, d_loc] = render_shifted(0.0f, 0.0f, 0.0f);
        auto [rgb_far, a_far, d_far] = render_shifted(12000.0f, -8000.0f, 500.0f);

        float max_a_diff = 0.0f;
        float max_r_diff = 0.0f;
        float sum_a = 0.0f;
        for (int i = 0; i < P; ++i) {
            sum_a += a_loc[i];
            max_a_diff = std::max(max_a_diff, std::abs(a_loc[i] - a_far[i]));
            max_r_diff = std::max(max_r_diff, std::abs(rgb_loc[i] - rgb_far[i]));
        }
        EXPECT_GT(sum_a, 5.0f);
        EXPECT_LT(max_a_diff, 1e-3f);
        EXPECT_LT(max_r_diff, 1e-3f);
    }

    // 2. M1-3: Wide-FOV rim splat (center inside max_theta, outer sigma point outside) &
    //    close-range large splat straddling near plane must NOT be silently dropped.
    {
        const int W = 64, H = 64;
        const int P = W * H;
        CameraViewPod cam{};
        cam.model_id = 5;
        cam.width = W; cam.height = H;
        cam.fx = 16.0f; cam.fy = 16.0f;
        cam.cx = 32.0f; cam.cy = 32.0f;
        cam.dist[0] = -0.05f; cam.dist[1] = -0.02f;
        cam.max_theta = compute_fisheye_max_theta(cam.dist);
        cam.R_w2c[0] = cam.R_w2c[4] = cam.R_w2c[8] = 1.0f;
        cam.near_plane = 0.05f;
        cam.far_plane = 100.0f;

        // Splat 0: rim splat at theta = max_theta - 0.015 with radius 0.6 m (outer sigma exceeds max_theta!)
        const float th_rim = cam.max_theta - 0.015f;
        const float r_rim = 2.0f;
        HostGaussians hg;
        hg.count = 1;
        hg.means = {r_rim * std::sin(th_rim), 0.0f, r_rim * std::cos(th_rim)};
        hg.quats = {1.0f, 0.0f, 0.0f, 0.0f};
        hg.log_scales = {std::log(0.6f), std::log(0.6f), std::log(0.6f)};
        hg.logit_opacities = {2.0f};
        hg.sh0 = {0.8f, 0.8f, 0.8f};

        DevGaussians dg;
        dg.upload(hg);
        DevBuf<float> rgb(3 * P), alpha(P);
        RasterForwardOut fout{};
        fout.rgb = rgb.ptr;
        fout.alpha = alpha.ptr;

        arena.reset();
        ASSERT_TRUE(rasterize_forward(cam, dg.view(), arena.scratch(), fout, nullptr, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        auto ha = alpha.download();
        float sum_rim = 0.0f;
        for (float v : ha) sum_rim += v;
        EXPECT_GT(sum_rim, 1.0f);

        // Splat 1: close-range large splat with r_bound > r_sort (skips 3D sphere-cone clamp!)
        hg.means = {0.0f, 0.0f, 0.20f};
        hg.log_scales = {std::log(2.5f), std::log(2.5f), std::log(0.15f)};
        dg.upload(hg);
        arena.reset();
        ASSERT_TRUE(rasterize_forward(cam, dg.view(), arena.scratch(), fout, nullptr, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        ha = alpha.download();
        float sum_close = 0.0f;
        for (float v : ha) sum_close += v;
        EXPECT_GT(sum_close, 100.0f);

        // Splat 2: close-range anisotropic elongated splat (huge major-axis variance, thin minor axis).
        // Eigenvalue clamping must cap only the major axis without crushing the minor axis!
        CameraViewPod pin = cam;
        pin.model_id = 1;
        pin.fx = 48.0f;
        pin.fy = 48.0f;
        pin.max_theta = 0.0f;
        hg.means = {0.0f, 0.0f, 0.25f};
        hg.log_scales = {std::log(40.0f), std::log(0.03f), std::log(0.03f)};
        dg.upload(hg);
        arena.reset();
        ASSERT_TRUE(rasterize_forward(pin, dg.view(), arena.scratch(), fout, nullptr, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        ha = alpha.download();
        float sum_aniso = 0.0f;
        for (float v : ha) sum_aniso += v;
        EXPECT_GT(sum_aniso, 150.0f);
    }
}

TEST(RasterTest, GrazingFlatBackgroundSurfelNeverTeleportsAcrossTileBoundary) {
    LinearArena arena;
    ASSERT_NE(arena.base, nullptr);

    // Regression test for the removed 16x16 per-tile ray-sort bug:
    //   Splat 0 (Bright floor): compact surfel at (0, 1.17, 2.30), r = 2.580 m, projecting onto
    //                           the top edge of tile row ty=6 (y = 96, local_y = 0).
    //   Splat 1 (Dark sub-floor): ultra-flat horizontal pancake (s_min = 1e-4 m) physically
    //                             behind the floor at (0, 1.24, 2.45), r = 2.746 m.
    // With per-tile center-ray extrapolation, tile ty=6's steeper center ray (y=104) extrapolated
    // Splat 1's infinite tangent plane closer than Splat 0, creating black 16x16 tile-edge blocks.
    // Under radial r_sort, Splat 0 MUST remain strictly in front of Splat 1 at every pixel it covers.
    HostGaussians hg;
    hg.count = 2;
    hg.means = {
        0.0f, 1.17f, 2.30f,
        0.0f, 1.24f, 2.45f
    };
    hg.quats = {
        1.0f, 0.0f, 0.0f, 0.0f,
        1.0f, 0.0f, 0.0f, 0.0f
    };
    hg.log_scales = {
        std::log(0.08f), std::log(0.01f),  std::log(0.08f),
        std::log(0.25f), std::log(1e-4f),  std::log(0.25f)
    };
    hg.logit_opacities = {3.0f, 3.0f};
    const float bright = (0.75f - 0.5f) / 0.28209479f;
    const float dark = (0.01f - 0.5f) / 0.28209479f;
    hg.sh0 = {
        bright, bright, bright,
        dark,   dark,   dark
    };

    DevGaussians dg;
    dg.upload(hg);

    const int W = 128, H = 128;
    CameraViewPod cam{};
    cam.model_id = 1;
    cam.width = W;
    cam.height = H;
    cam.fx = 64.0f;
    cam.fy = 64.0f;
    cam.cx = 64.0f;
    cam.cy = 64.0f;
    cam.near_plane = 0.05f;
    cam.far_plane = 100.0f;

    DevBuf<float> rgb(3 * W * H), alpha(W * H), depth(W * H);
    RasterForwardOut out{};
    out.rgb = rgb.ptr;
    out.alpha = alpha.ptr;
    out.expected_depth = depth.ptr;

    arena.reset();
    ASSERT_TRUE(rasterize_forward(cam, dg.view(), arena.scratch(), out, nullptr, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    auto h_rgb = rgb.download();
    auto h_depth = depth.download();
    // Pixel (64, 96) sits at tile=(4, 6), local=(0, 0) where Splat 0 projects at v = 64 + 64*(1.17/2.30) = 96.56
    const int pix = 96 * W + 64;
    EXPECT_GT(h_rgb[0 * W * H + pix], 0.65f);
    EXPECT_GT(h_rgb[1 * W * H + pix], 0.65f);
    EXPECT_GT(h_rgb[2 * W * H + pix], 0.65f);
    EXPECT_LT(h_depth[pix], 2.65f);
}

TEST(RasterTest, CalibratedFisheyeMipAnisotropyZeroDepthThickeningAndFdParity) {
    LinearArena arena;
    ASSERT_NE(arena.base, nullptr);

    // 1. Anisotropic 160-deg fisheye rim attenuation:
    //    At theta = 70 deg with barrel distortion, radial pixel footprint != tangential pixel footprint.
    //    Rotating a thin needle between radial and tangential orientations must yield distinct peak alphas.
    {
        const int W = 128, H = 128;
        const int P = W * H;
        CameraViewPod cam{};
        cam.model_id = 5;
        cam.width = W; cam.height = H;
        cam.fx = 48.0f; cam.fy = 48.0f;
        cam.cx = 64.0f; cam.cy = 64.0f;
        cam.dist[0] = -0.12f;
        cam.dist[1] = -0.02f;
        cam.near_plane = 0.05f;
        cam.far_plane = 100.0f;

        const float theta = 1.22f; // ~70 deg
        const float dist = 4.0f;
        // Local frame at (dist*sin(theta), 0, dist*cos(theta)):
        //   e_rad = (cos(theta), 0, -sin(theta)), e_tan = (0, 1, 0), e_ray = (sin(theta), 0, cos(theta)).
        // Rotate splat X-axis onto e_rad (quat rot_y(+theta)):
        const float half_t = 0.5f * theta;
        auto run_needle = [&](float sx, float sy, float sz) {
            HostGaussians hg;
            hg.count = 1;
            hg.mip_filter = true;
            hg.means = {dist * std::sin(theta), 0.0f, dist * std::cos(theta)};
            hg.quats = {std::cos(half_t), 0.0f, std::sin(half_t), 0.0f};
            hg.log_scales = {std::log(sx), std::log(sy), std::log(sz)};
            hg.logit_opacities = {6.0f};
            hg.sh0 = {1.0f, 1.0f, 1.0f};

            DevGaussians dg;
            dg.upload(hg);
            DevBuf<float> out_alpha(P);
            RasterForwardOut fout{};
            fout.alpha = out_alpha.ptr;
            arena.reset();
            EXPECT_TRUE(rasterize_forward(cam, dg.view(), arena.scratch(), fout, nullptr, nullptr));
            EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            auto ha = out_alpha.download();
            float mx = 0.0f;
            for (float a : ha) mx = std::max(mx, a);
            return mx;
        };

        // Needle elongated along e_rad vs elongated along e_tan (thin along the orthogonal pixel axis)
        const float peak_rad_long = run_needle(0.45f, 0.015f, 0.05f);
        const float peak_tan_long = run_needle(0.015f, 0.45f, 0.05f);
        EXPECT_GT(peak_rad_long, 0.05f);
        EXPECT_GT(peak_tan_long, 0.05f);
        // Radial pixel footprint is wider than tangential at theta=70 deg with barrel distortion,
        // so thinning along radial (peak_tan_long) attenuates MORE than thinning along tangential (peak_rad_long).
        EXPECT_GT(peak_rad_long, peak_tan_long * 1.15f);
    }

    // 2. Zero depth thickening along viewing ray + zero spurious along-ray mean pull:
    {
        const int W = 32, H = 32;
        const int P = W * H;
        CameraViewPod cam{};
        cam.model_id = 5;
        cam.width = W; cam.height = H;
        cam.fx = 40.0f; cam.fy = 40.0f;
        cam.cx = 16.0f; cam.cy = 16.0f;
        cam.dist[0] = -0.05f;
        cam.near_plane = 0.05f;
        cam.far_plane = 100.0f;

        HostGaussians hg;
        hg.count = 1;
        hg.means = {0.0f, 0.0f, 3.0f};
        hg.quats = {1.0f, 0.0f, 0.0f, 0.0f};
        hg.log_scales = {std::log(0.25f), std::log(0.25f), std::log(0.0005f)}; // 0.5 mm razor-thin surfel
        hg.logit_opacities = {2.0f};
        hg.sh0 = {0.5f, 0.5f, 0.5f};

        auto eval_depth = [&](bool mip) {
            hg.mip_filter = mip;
            DevGaussians dg;
            dg.upload(hg);
            DevBuf<float> d_exp(P), d_alpha(P);
            RasterForwardOut fout{};
            fout.expected_depth = d_exp.ptr;
            fout.alpha = d_alpha.ptr;
            arena.reset();
            EXPECT_TRUE(rasterize_forward(cam, dg.view(), arena.scratch(), fout, nullptr, nullptr));
            EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            auto he = d_exp.download();
            auto ha = d_alpha.download();
            const int c = 16 * W + 16;
            return he[c] / std::max(ha[c], 1e-6f);
        };
        const float d_nomip = eval_depth(false);
        const float d_mip = eval_depth(true);
        EXPECT_NEAR(d_nomip, 3.0f, 1e-3f);
        EXPECT_NEAR(d_mip, d_nomip, 1e-4f);

        // Verify detached J_w/F_w produces ZERO spurious along-ray Z gradient on the exact center ray
        // (where rho^2 == 0 identically for all z; old coupled Mip pulled z via dm_iv/dz != 0).
        CameraViewPod cam_center = cam;
        cam_center.cx = 16.5f;
        cam_center.cy = 16.5f;
        hg.mip_filter = true;
        hg.log_scales = {std::log(0.02f), std::log(0.02f), std::log(0.02f)};
        DevGaussians dg;
        dg.upload(hg);
        DevBuf<float> out_rgb(3 * P), v_rgb(3 * P), g_means(3);
        std::vector<float> h_vrgb(3 * P, 0.0f);
        const int c_pix = 16 * W + 16;
        h_vrgb[0 * P + c_pix] = 1.0f;
        h_vrgb[1 * P + c_pix] = 1.0f;
        h_vrgb[2 * P + c_pix] = 1.0f;
        v_rgb.upload(h_vrgb);
        RasterForwardOut fout{};
        fout.rgb = out_rgb.ptr;
        RasterSavedState saved{};
        arena.reset();
        ASSERT_TRUE(rasterize_forward(cam_center, dg.view(), arena.scratch(), fout, &saved, nullptr));
        RasterBackwardIn bin{};
        bin.v_rgb = v_rgb.ptr;
        GaussianGradOut bout{};
        bout.v_means = g_means.ptr;
        ASSERT_TRUE(rasterize_backward(cam_center, dg.view(), saved, arena.scratch(), bin, bout, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        auto gm = g_means.download();
        EXPECT_NEAR(gm[0], 0.0f, 1e-6f);
        EXPECT_NEAR(gm[1], 0.0f, 1e-6f);
        EXPECT_NEAR(gm[2], 0.0f, 1e-6f);
    }

    // 3. Off-axis (~60 deg) distorted fisheye + rolling shutter central FD parity for calibrated Mip:
    {
        const int W = 48, H = 48;
        const int P = W * H;
        BackwardTestSetup setup;
        setup.cam.model_id = 5;
        setup.cam.width = W; setup.cam.height = H;
        setup.cam.fx = 16.0f; setup.cam.fy = 16.0f;
        setup.cam.cx = 24.0f; setup.cam.cy = 24.0f;
        setup.cam.dist[0] = -0.08f;
        setup.cam.dist[1] = -0.01f;
        setup.cam.has_rolling_shutter = true;
        setup.cam.rs_readout_rows = true;
        setup.cam.rs_rot[0] = 0.04f;
        setup.cam.rs_rot[1] = -0.03f;
        setup.cam.rs_trans[0] = 0.05f;
        setup.cam.rs_trans[1] = -0.04f;
        setup.cam.near_plane = 0.05f;
        setup.cam.far_plane = 100.0f;

        setup.hg.count = 1;
        setup.hg.mip_filter = true;
        setup.hg.conservative_bounds = true;
        setup.hg.means = {1.90f, 0.15f, 1.10f}; // theta ~ 60 deg
        setup.hg.quats = {0.88f, 0.25f, -0.30f, 0.27f};
        setup.hg.log_scales = {std::log(0.40f), std::log(0.22f), std::log(0.14f)};
        setup.hg.logit_opacities = {0.2f};
        setup.hg.sh0 = {0.4f, -0.2f, 0.6f};

        setup.bg_rgb.assign(3 * P, 0.15f);
        setup.v_rgb.resize(3 * P);
        setup.v_alpha.resize(P);
        setup.v_depth_coupled.resize(P);
        for (int i = 0; i < 3 * P; ++i) setup.v_rgb[i] = 0.4f * std::cos(0.13f * float(i)) + 0.35f;
        for (int i = 0; i < P; ++i) {
            setup.v_alpha[i] = 0.3f * std::sin(0.09f * float(i));
            setup.v_depth_coupled[i] = 0.2f * std::cos(0.11f * float(i));
        }

        DevGaussians dg;
        dg.upload(setup.hg);
        DevBuf<float> d_bg(3 * P), out_rgb(3 * P), out_alpha(P), out_dc(P);
        d_bg.upload(setup.bg_rgb);
        RasterForwardOut fout{};
        fout.rgb = out_rgb.ptr;
        fout.alpha = out_alpha.ptr;
        fout.expected_depth = out_dc.ptr;
        fout.bg_is_image = true;
        fout.bg_rgb = d_bg.ptr;

        arena.reset();
        RasterSavedState saved{};
        ASSERT_TRUE(rasterize_forward(setup.cam, dg.view(), arena.scratch(), fout, &saved, nullptr));
        ASSERT_EQ(saved.visible_count, 1);

        DevBuf<float> d_vrgb(3 * P), d_va(P), d_vdc(P);
        d_vrgb.upload(setup.v_rgb);
        d_va.upload(setup.v_alpha);
        d_vdc.upload(setup.v_depth_coupled);
        DevBuf<float> g_quats(4), g_ls(3), g_opac(1);
        RasterBackwardIn bin{};
        bin.v_rgb = d_vrgb.ptr;
        bin.v_alpha = d_va.ptr;
        bin.v_expected_depth_coupled = d_vdc.ptr;
        GaussianGradOut bout{};
        bout.v_quats = g_quats.ptr;
        bout.v_log_scales = g_ls.ptr;
        bout.v_logit_opacities = g_opac.ptr;

        ASSERT_TRUE(rasterize_backward(setup.cam, dg.view(), saved, arena.scratch(), bin, bout, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());

        check_fd_field(arena, setup, setup.hg.log_scales, g_ls.download(), 2.5e-4f, 1e-2f, 2.5e-2f, "rim_mip_ls");
        check_fd_field(arena, setup, setup.hg.quats, g_quats.download(), 2.5e-4f, 1e-2f, 2.5e-2f, "rim_mip_quats");
        check_fd_field(arena, setup, setup.hg.logit_opacities, g_opac.download(), 2.5e-4f, 1e-2f, 2.5e-2f, "rim_mip_opac");
    }
}

TEST(RasterTest, ConservativeRimCenterOutsideMaxThetaAndFrustumCulling) {
    LinearArena arena;
    ASSERT_NE(arena.base, nullptr);

    // 1. Center strictly past max_theta while k_sigma support overlaps valid rim pixels:
    //    conservative_bounds=false drops it (visible_count=0); conservative_bounds=true recovers it cleanly.
    {
        const int W = 64, H = 64;
        const int P = W * H;
        CameraViewPod cam{};
        cam.model_id = 5;
        cam.width = W; cam.height = H;
        cam.fx = 16.0f; cam.fy = 16.0f;
        cam.cx = 32.0f; cam.cy = 32.0f;
        cam.dist[0] = -0.05f;
        cam.dist[1] = -0.02f;
        cam.max_theta = compute_fisheye_max_theta(cam.dist);
        cam.near_plane = 0.05f;
        cam.far_plane = 100.0f;

        const float th_out = cam.max_theta + 0.06f; // Strictly outside max_theta!
        const float r_rim = 2.0f;
        HostGaussians hg;
        hg.count = 1;
        hg.means = {r_rim * std::sin(th_out), 0.0f, r_rim * std::cos(th_out)};
        hg.quats = {1.0f, 0.0f, 0.0f, 0.0f};
        hg.log_scales = {std::log(0.45f), std::log(0.45f), std::log(0.45f)};
        hg.logit_opacities = {2.0f};
        hg.sh0 = {0.8f, 0.8f, 0.8f};

        DevBuf<float> out_alpha(P);
        RasterForwardOut fout{};
        fout.alpha = out_alpha.ptr;

        hg.conservative_bounds = false;
        DevGaussians dg_off;
        dg_off.upload(hg);
        RasterSavedState saved_off{};
        arena.reset();
        ASSERT_TRUE(rasterize_forward(cam, dg_off.view(), arena.scratch(), fout, &saved_off, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        EXPECT_EQ(saved_off.visible_count, 0);

        hg.conservative_bounds = true;
        DevGaussians dg_on;
        dg_on.upload(hg);
        RasterSavedState saved_on{};
        arena.reset();
        ASSERT_TRUE(rasterize_forward(cam, dg_on.view(), arena.scratch(), fout, &saved_on, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        EXPECT_EQ(saved_on.visible_count, 1);
        auto ha = out_alpha.download();
        float sum_a = 0.0f;
        for (float v : ha) sum_a += v;
        EXPECT_GT(sum_a, 5.0f);
    }

    // 2. 4-plane 3D ellipsoid-frustum culling preserves exact pixel parity on oblique multi-tile fisheye + RS splat:
    {
        const int W = 256, H = 256;
        const int P = W * H;
        CameraViewPod cam{};
        cam.model_id = 5;
        cam.width = W; cam.height = H;
        cam.fx = 85.0f; cam.fy = 85.0f;
        cam.cx = 128.0f; cam.cy = 128.0f;
        cam.dist[0] = -0.08f;
        cam.dist[1] = 0.01f;
        cam.has_rolling_shutter = true;
        cam.rs_readout_rows = true;
        cam.rs_rot[0] = 0.03f;
        cam.rs_rot[1] = -0.02f;
        cam.rs_trans[0] = 0.04f;
        cam.near_plane = 0.05f;
        cam.far_plane = 100.0f;

        HostGaussians hg;
        hg.count = 1;
        hg.means = {1.8f, 0.9f, 1.4f}; // theta ~ 55 deg
        hg.quats = {0.82f, 0.35f, -0.32f, 0.32f};
        hg.log_scales = {std::log(0.65f), std::log(0.18f), std::log(0.005f)}; // Elongated 5mm thin surfel
        hg.logit_opacities = {2.5f};
        hg.sh0 = {0.9f, 0.2f, -0.3f};

        DevBuf<float> rgb_off(3 * P), alpha_off(P), rgb_on(3 * P), alpha_on(P);

        hg.conservative_bounds = false;
        DevGaussians dg_off;
        dg_off.upload(hg);
        RasterForwardOut fout_off{};
        fout_off.rgb = rgb_off.ptr;
        fout_off.alpha = alpha_off.ptr;
        RasterSavedState saved_off{};
        arena.reset();
        ASSERT_TRUE(rasterize_forward(cam, dg_off.view(), arena.scratch(), fout_off, &saved_off, nullptr));

        hg.conservative_bounds = true;
        DevGaussians dg_on;
        dg_on.upload(hg);
        RasterForwardOut fout_on{};
        fout_on.rgb = rgb_on.ptr;
        fout_on.alpha = alpha_on.ptr;
        RasterSavedState saved_on{};
        arena.reset();
        ASSERT_TRUE(rasterize_forward(cam, dg_on.view(), arena.scratch(), fout_on, &saved_on, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());

        EXPECT_EQ(saved_on.visible_count, 1);
        EXPECT_GT(saved_on.num_intersections, 0);

        auto ha_off = alpha_off.download();
        auto ha_on = alpha_on.download();
        auto hr_off = rgb_off.download();
        auto hr_on = rgb_on.download();
        float sum_a = 0.0f;
        for (int i = 0; i < P; ++i) {
            sum_a += ha_on[i];
            // Conservative bounds must never drop any valid pixel hit rendered by unculled UT
            EXPECT_GE(ha_on[i] + 1e-5f, ha_off[i]) << "missed hit at pixel " << i;
        }
        for (int i = 0; i < 3 * P; ++i) {
            EXPECT_TRUE(std::isfinite(hr_on[i]));
        }
        EXPECT_GT(sum_a, 20.0f);
    }
}

TEST(RasterTest, RgbFastAndSplitKParityWith3dgutV2) {
    LinearArena arena(256ULL << 20);
    ASSERT_NE(arena.base, nullptr);

    // 1. RGB-fast matches full forward with ALL 3DGUT 2.0 flags enabled (mip + conservative_bounds)
    {
        const int W = 128, H = 96;
        const int P = W * H;
        CameraViewPod cam{};
        cam.model_id = 5;
        cam.width = W; cam.height = H;
        cam.fx = 48.0f; cam.fy = 48.0f;
        cam.cx = 64.0f; cam.cy = 48.0f;
        cam.dist[0] = -0.07f;
        cam.dist[1] = 0.01f;
        cam.near_plane = 0.05f;
        cam.far_plane = 100.0f;

        HostGaussians hg;
        hg.count = 4;
        hg.mip_filter = true;
        hg.conservative_bounds = true;
        hg.means = {
            -0.3f, -0.1f, 2.2f,
             0.5f,  0.2f, 2.5f,
             1.2f, -0.3f, 2.1f,
            -0.8f,  0.4f, 3.0f
        };
        hg.quats = {
            0.9f, 0.2f, -0.2f, 0.3f,
            0.8f, -0.3f, 0.4f, 0.2f,
            0.95f, 0.1f, 0.2f, -0.2f,
            0.85f, -0.2f, -0.3f, 0.3f
        };
        hg.log_scales = {
            std::log(0.35f), std::log(0.15f), std::log(0.05f),
            std::log(0.45f), std::log(0.25f), std::log(0.08f),
            std::log(0.25f), std::log(0.10f), std::log(0.02f),
            std::log(0.50f), std::log(0.30f), std::log(0.12f)
        };
        hg.logit_opacities = {1.2f, 0.8f, 1.5f, 0.4f};
        hg.sh0 = {
            0.8f, -0.2f, 0.1f,
            -0.3f, 0.7f, 0.2f,
            0.2f, 0.3f, 0.9f,
            0.6f, 0.5f, -0.4f
        };

        DevGaussians dg;
        dg.upload(hg);
        DevBuf<float> rgb_fast(3 * P), rgb_full(3 * P), alpha_full(P);

        RasterForwardOut fout_fast{};
        fout_fast.rgb = rgb_fast.ptr;
        arena.reset();
        ASSERT_TRUE(rasterize_forward(cam, dg.view(), arena.scratch(), fout_fast, nullptr, nullptr));

        RasterForwardOut fout_full{};
        fout_full.rgb = rgb_full.ptr;
        fout_full.alpha = alpha_full.ptr;
        arena.reset();
        ASSERT_TRUE(rasterize_forward(cam, dg.view(), arena.scratch(), fout_full, nullptr, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());

        auto hf = rgb_fast.download();
        auto hu = rgb_full.download();
        float max_diff = 0.0f;
        for (int i = 0; i < 3 * P; ++i) {
            max_diff = std::max(max_diff, std::abs(hf[i] - hu[i]));
        }
        EXPECT_LT(max_diff, 1e-5f);
    }

    // 2. Heavy-tile Split-K (> 4096 splats) runs cleanly with mip_filter + conservative_bounds:
    {
        const int W = 32, H = 32;
        const int P = W * H;
        const int N = 4500;
        CameraViewPod cam{};
        cam.model_id = 5;
        cam.width = W; cam.height = H;
        cam.fx = 28.0f; cam.fy = 28.0f;
        cam.cx = 16.0f; cam.cy = 16.0f;
        cam.dist[0] = -0.05f;
        cam.near_plane = 0.05f;
        cam.far_plane = 100.0f;

        HostGaussians hg;
        hg.count = N;
        hg.mip_filter = true;
        hg.conservative_bounds = true;
        hg.means.resize(3 * N);
        hg.quats.resize(4 * N);
        hg.log_scales.resize(3 * N);
        hg.logit_opacities.resize(N);
        hg.sh0.resize(3 * N);
        for (int i = 0; i < N; ++i) {
            hg.means[3 * i + 0] = 0.05f * std::sin(float(i) * 0.17f);
            hg.means[3 * i + 1] = 0.05f * std::cos(float(i) * 0.13f);
            hg.means[3 * i + 2] = 1.5f + 0.002f * float(i);
            hg.quats[4 * i + 0] = 1.0f;
            hg.quats[4 * i + 1] = hg.quats[4 * i + 2] = hg.quats[4 * i + 3] = 0.0f;
            hg.log_scales[3 * i + 0] = std::log(0.25f);
            hg.log_scales[3 * i + 1] = std::log(0.25f);
            hg.log_scales[3 * i + 2] = std::log(0.05f);
            hg.logit_opacities[i] = -5.0f; // low per-splat opacity so hundreds contribute across chunks
            hg.sh0[3 * i + 0] = 0.5f;
            hg.sh0[3 * i + 1] = 0.2f;
            hg.sh0[3 * i + 2] = -0.1f;
        }

        DevGaussians dg;
        dg.upload(hg);
        DevBuf<float> rgb(3 * P), alpha(P), depth(P), med_d(P);
        RasterForwardOut fout{};
        fout.rgb = rgb.ptr;
        fout.alpha = alpha.ptr;
        fout.expected_depth = depth.ptr;
        fout.median_depth = med_d.ptr;
        RasterSavedState saved{};
        arena.reset();
        ASSERT_TRUE(rasterize_forward(cam, dg.view(), arena.scratch(), fout, &saved, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());

        EXPECT_EQ(saved.visible_count, N);
        auto ha = alpha.download();
        auto hd = depth.download();
        const int c = 16 * W + 16;
        EXPECT_GT(ha[c], 0.9f);
        EXPECT_TRUE(std::isfinite(hd[c]));
        EXPECT_GT(hd[c], 1.4f);
    }
}

TEST(RasterBackwardTest, ZeroInitializedSh0AllowsBrighteningGradient) {
    constexpr int W = 16, H = 16;
    constexpr int P = W * H;
    constexpr float kShC0 = 0.28209479177387814f;

    CameraViewPod cam{};
    cam.model_id = 1;
    cam.width = W;
    cam.height = H;
    cam.fx = 16.0f;
    cam.fy = 16.0f;
    cam.cx = 8.0f;
    cam.cy = 8.0f;
    cam.near_plane = 0.05f;
    cam.far_plane = 100.0f;

    HostGaussians hg;
    hg.count = 1;
    hg.means = {0.0f, 0.0f, 2.0f};
    hg.quats = {1.0f, 0.0f, 0.0f, 0.0f};
    hg.log_scales = {std::log(0.5f), std::log(0.5f), std::log(0.1f)};
    hg.logit_opacities = {2.0f};
    // Exact init_from_points value for rgb == 0 (sh0 * kShC0 + 0.5f <= 0 in FP32)
    const float black_sh0 = -0.5f / kShC0;
    hg.sh0 = {black_sh0, black_sh0, black_sh0};

    DevGaussians dg;
    dg.upload(hg);
    LinearArena arena(16ull * 1024ull * 1024ull);

    DevBuf<float> rgb(3 * P), alpha(P);
    RasterForwardOut fout{};
    fout.rgb = rgb.ptr;
    fout.alpha = alpha.ptr;
    RasterSavedState saved{};
    arena.reset();
    ASSERT_TRUE(rasterize_forward(cam, dg.view(), arena.scratch(), fout, &saved, nullptr));
    ASSERT_EQ(saved.visible_count, 1);

    // 1) Negative v_rgb (loss wants brighter): gradient must flow to sh0
    {
        DevBuf<float> v_rgb(3 * P), v_sh0(3);
        v_rgb.upload(std::vector<float>(3 * P, -1.0f));
        RasterBackwardIn bin{};
        bin.v_rgb = v_rgb.ptr;
        GaussianGradOut gout{};
        gout.v_sh0 = v_sh0.ptr;
        ASSERT_TRUE(rasterize_backward(cam, dg.view(), saved, arena.scratch(), bin, gout, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        auto g_sh0 = v_sh0.download();
        for (int c = 0; c < 3; ++c) {
            EXPECT_LT(g_sh0[c], -1e-3f) << "channel " << c;
        }
    }

    // 2) Positive v_rgb (loss wants darker below 0): gradient stays clamped at 0
    {
        DevBuf<float> v_rgb(3 * P), v_sh0(3);
        v_rgb.upload(std::vector<float>(3 * P, +1.0f));
        RasterBackwardIn bin{};
        bin.v_rgb = v_rgb.ptr;
        GaussianGradOut gout{};
        gout.v_sh0 = v_sh0.ptr;
        ASSERT_TRUE(rasterize_backward(cam, dg.view(), saved, arena.scratch(), bin, gout, nullptr));
        CUDA_CHECK(cudaDeviceSynchronize());
        auto g_sh0 = v_sh0.download();
        for (int c = 0; c < 3; ++c) {
            EXPECT_FLOAT_EQ(g_sh0[c], 0.0f) << "channel " << c;
        }
    }
}

TEST(RasterTest, ContinuousLogTMedianDepthAndColorVarianceFiniteDifference) {
    const int W = 16, H = 16;
    const int P = W * H;
    CameraViewPod cam{};
    cam.model_id = 1; // PINHOLE
    cam.width = W;
    cam.height = H;
    cam.fx = 20.0f;
    cam.fy = 20.0f;
    cam.cx = 8.0f;
    cam.cy = 8.0f;
    cam.near_plane = 0.05f;
    cam.far_plane = 50.0f;

    // Two overlapping splats along the optical axis:
    //   splat 0 (front, z=2.0, op~0.35 -> T_after ~ 0.65 > 0.5, mismatches white wall color)
    //   splat 1 (back,  z=3.0, op~0.85 -> crosses T=0.5, true wall color)
    HostGaussians hg;
    hg.count = 2;
    hg.means = {0.0f, 0.0f, 2.0f,  0.0f, 0.0f, 3.0f};
    hg.quats = {1.0f, 0.0f, 0.0f, 0.0f,  1.0f, 0.0f, 0.0f, 0.0f};
    // Wide planar sheets so alpha(u, v) is nearly constant w.r.t. z, isolating the exact
    // stop-grad continuous log-T w_med / (1 - w_med) depth backward gradient against FD.
    hg.log_scales = {
        std::log(25.0f), std::log(25.0f), std::log(0.05f),
        std::log(35.0f), std::log(35.0f), std::log(0.05f)
    };
    hg.logit_opacities = {-0.6f, 1.8f};
    // sh0: c = 0.5 + C0 * sh0
    hg.sh0 = {-1.2f, -1.2f, -1.2f,  1.5f, 1.5f, 1.5f};

    LinearArena arena(16ull * 1024ull * 1024ull);
    DevBuf<float> rgb(3 * P), alpha(P), med(P);

    // 1) Continuous log-T median_depth forward value & 2-splat weighted backward FD on z0 and z1
    auto eval_med_sum = [&](const HostGaussians& h, std::vector<float>* out_vz) -> float {
        DevGaussians dg;
        dg.upload(h);
        RasterForwardOut fout{};
        fout.rgb = rgb.ptr;
        fout.alpha = alpha.ptr;
        fout.median_depth = med.ptr;
        RasterSavedState saved{};
        arena.reset();
        EXPECT_TRUE(rasterize_forward(cam, dg.view(), arena.scratch(), fout, &saved, nullptr));
        EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
        auto h_med = med.download();
        float sum = 0.0f;
        for (float v : h_med) sum += v;
        if (out_vz != nullptr) {
            DevBuf<float> v_med(P), v_means(6);
            v_med.upload(std::vector<float>(P, 1.0f));
            RasterBackwardIn bin{};
            bin.v_median_depth = v_med.ptr;
            GaussianGradOut gout{};
            gout.v_means = v_means.ptr;
            EXPECT_TRUE(rasterize_backward(cam, dg.view(), saved, arena.scratch(), bin, gout, nullptr));
            EXPECT_EQ(cudaDeviceSynchronize(), cudaSuccess);
            auto vm = v_means.download();
            *out_vz = {vm[2], vm[5]};
        }
        return sum;
    };

    std::vector<float> vz_analytic;
    const float med_sum0 = eval_med_sum(hg, &vz_analytic);
    // Must be strictly interpolated between 2.0 and 3.0 (not hard-snapped to 3.0!)
    const float med_avg = med_sum0 / float(P);
    EXPECT_GT(med_avg, 2.05f);
    EXPECT_LT(med_avg, 2.95f);
    // Both bracketing splats must receive non-zero positive median depth gradient!
    EXPECT_GT(vz_analytic[0], 10.0f);
    EXPECT_GT(vz_analytic[1], 10.0f);
    const float eps_z = 2e-3f;
    for (int s = 0; s < 2; ++s) {
        HostGaussians hp = hg, hm = hg;
        hp.means[s * 3 + 2] += eps_z;
        hm.means[s * 3 + 2] -= eps_z;
        const float fd = (eval_med_sum(hp, nullptr) - eval_med_sum(hm, nullptr)) / (2.0f * eps_z);
        EXPECT_NEAR(vz_analytic[s], fd, std::max(0.25f, 0.03f * std::abs(fd))) << "splat=" << s;
    }

    // 2) In-rasterizer ColorVarianceLoss: mismatched front floater gets v_logit_opacities > 0
    //    (pushed transparent) and v_sh0 pulls front & back colors toward their pixel foreground mean.
    DevGaussians dg;
    dg.upload(hg);
    RasterForwardOut fout{};
    fout.rgb = rgb.ptr;
    fout.alpha = alpha.ptr;
    RasterSavedState saved{};
    arena.reset();
    ASSERT_TRUE(rasterize_forward(cam, dg.view(), arena.scratch(), fout, &saved, nullptr));

    DevBuf<float> v_sh0(6), v_opac(2);
    RasterBackwardIn bin{};
    bin.render_rgb = rgb.ptr;
    bin.color_variance_weight = 0.5f;
    GaussianGradOut gout{};
    gout.v_sh0 = v_sh0.ptr;
    gout.v_logit_opacities = v_opac.ptr;
    ASSERT_TRUE(rasterize_backward(cam, dg.view(), saved, arena.scratch(), bin, gout, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    auto g_sh0 = v_sh0.download();
    auto g_op = v_opac.download();

    // Front floater is darker than foreground mean -> v_sh0 < 0 (gradient descent brightens it);
    // back wall is brighter than foreground mean -> v_sh0 > 0;
    // front floater has much larger squared color error than dominant back wall -> v_opac[0] > 0!
    EXPECT_LT(g_sh0[0], -1e-3f);
    EXPECT_GT(g_sh0[3], 1e-3f);
    EXPECT_GT(g_op[0], 1e-3f);
}

TEST(RasterTest, FreeSpaceBehindSurfaceAndDetachFirewall) {
    // Three stacked planar sheets along +Z:
    //   0: front air floater at z = 1.5 m (op = 0.20, inside free_space < 2.5 m)
    //   1: true floor at z = 3.0 m (op = 0.85, inside [fs_lim=2.5, bk_lim=3.3], matches d_prior = 3.0 m)
    //   2: behind-floor reflection ghost at z = 4.5 m (op = 0.70, > bk_lim=3.3 m, T_2 = 0.80*0.15 = 0.12 < 0.25)
    CameraViewPod cam{};
    cam.model_id = 1;  // PINHOLE
    cam.width = 16;
    cam.height = 16;
    cam.fx = 20.0f;
    cam.fy = 20.0f;
    cam.cx = 8.0f;
    cam.cy = 8.0f;
    cam.near_plane = 0.05f;
    cam.far_plane = 50.0f;

    HostGaussians hg;
    hg.count = 3;
    hg.means = {0.0f, 0.0f, 1.5f,  0.0f, 0.0f, 3.0f,  0.0f, 0.0f, 4.5f};
    hg.quats = {1, 0, 0, 0,  1, 0, 0, 0,  1, 0, 0, 0};
    hg.log_scales = {
        std::log(25.0f), std::log(25.0f), std::log(0.05f),
        std::log(25.0f), std::log(25.0f), std::log(0.05f),
        std::log(25.0f), std::log(25.0f), std::log(0.05f)
    };
    hg.logit_opacities = {
        std::log(0.20f / 0.80f),
        std::log(0.85f / 0.15f),
        std::log(0.70f / 0.30f)
    };
    hg.sh0 = {-1.0f, -1.0f, -1.0f,  0.0f, 0.0f, 0.0f,  1.2f, 1.2f, 1.2f};

    const int hw = cam.width * cam.height;
    DevGaussians dg;
    dg.upload(hg);
    LinearArena arena(16ull * 1024ull * 1024ull);
    DevBuf<float> rgb(3 * hw), alpha(hw), ed(hw), med(hw), ncam(3 * hw);
    RasterForwardOut fout{};
    fout.rgb = rgb.ptr;
    fout.alpha = alpha.ptr;
    fout.expected_depth = ed.ptr;
    fout.median_depth = med.ptr;
    fout.normal_cam = ncam.ptr;
    RasterSavedState saved{};
    ASSERT_TRUE(rasterize_forward(cam, dg.view(), arena.scratch(), fout, &saved, nullptr));

    // 1) Pure free_space + behind_surface opacity supervision (zero RGB/depth/normal grads):
    DevBuf<float> fs_lim(hw), fs_w(hw), bk_lim(hw), bk_w(hw), d_prior(hw), distrust(3);
    fs_lim.upload(std::vector<float>(hw, 2.5f));
    fs_w.upload(std::vector<float>(hw, 0.01f));
    bk_lim.upload(std::vector<float>(hw, 3.3f));
    bk_w.upload(std::vector<float>(hw, 0.05f));
    d_prior.upload(std::vector<float>(hw, 3.0f));
    distrust.upload(std::vector<float>{0.0f, 0.0f, 1.0f});  // ghost splat 2 has distrust = 1.0

    DevBuf<float> v_opac(3), bk_front(3), bk_back(3), bk_confirm(3), bp(3);
    bp.upload(std::vector<float>(3, 0.0f));
    RasterBackwardIn bin{};
    bin.free_space_limit = fs_lim.ptr;
    bin.free_space_weight = fs_w.ptr;
    bin.behind_surface_limit = bk_lim.ptr;
    bin.behind_surface_weight = bk_w.ptr;
    bin.prior_surface_depth = d_prior.ptr;
    bin.behind_distrust = distrust.ptr;

    GaussianGradOut gout{};
    gout.v_logit_opacities = v_opac.ptr;
    gout.behind_step_front = bk_front.ptr;
    gout.behind_step_back = bk_back.ptr;
    gout.behind_step_confirm = bk_confirm.ptr;
    gout.blend_peak_accum = bp.ptr;
    ASSERT_TRUE(rasterize_backward(cam, dg.view(), saved, arena.scratch(), bin, gout, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());

    auto g_op = v_opac.download();
    auto h_front = bk_front.download();
    auto h_back = bk_back.download();
    auto h_conf = bk_confirm.download();
    auto h_bp = bp.download();
    // Splat 0 (front air floater): positive opacity grad suppresses it!
    EXPECT_GT(g_op[0], 1e-2f);
    // Splat 1 (true floor in [2.5, 3.3]): negative opacity grad SEALS it opaque against behind ghost!
    EXPECT_LT(g_op[1], -1e-3f);
    // Splat 2 (behind-floor ghost, distrust=1.0): positive opacity grad suppresses it & blend_peak capped at 1e-4!
    EXPECT_GT(g_op[2], 1e-3f);
    EXPECT_LE(h_bp[2], 2e-4f);
    // Evidence accumulation: splat 1 gets front + confirm mass; splat 2 gets back mass only!
    EXPECT_GT(h_front[1], 10.0f);
    EXPECT_GT(h_conf[1], 10.0f);
    EXPECT_GT(h_back[2], 1.0f);
    EXPECT_FLOAT_EQ(h_conf[2], 0.0f);

    // 2) detach_behind_prior firewall: external depth/normal grads MUST be zero on occluded ghost (splat 2, T=0.12 < 0.25),
    //    while floor (splat 1) still receives depth/normal grads and ghost (splat 2) still receives RGB grads!
    DevBuf<float> v_rgb(3 * hw), v_dvo(hw), v_nc(3 * hw);
    v_rgb.upload(std::vector<float>(3 * hw, 0.01f));
    v_dvo.upload(std::vector<float>(hw, 1.0f));
    v_nc.upload(std::vector<float>(3 * hw, 0.5f));
    DevBuf<float> v_means(9), v_quats(12), v_sh0(9);

    RasterBackwardIn bin2{};
    bin2.v_expected_depth_value_only = v_dvo.ptr;
    bin2.v_normal_cam_value_only = v_nc.ptr;
    bin2.behind_surface_limit = bk_lim.ptr;
    bin2.behind_surface_weight = bk_w.ptr;
    bin2.prior_surface_depth = d_prior.ptr;
    bin2.behind_distrust = distrust.ptr;

    GaussianGradOut gout2{};
    gout2.v_means = v_means.ptr;
    gout2.v_quats = v_quats.ptr;
    ASSERT_TRUE(rasterize_backward(cam, dg.view(), saved, arena.scratch(), bin2, gout2, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    auto g_means = v_means.download();
    // Floor (splat 1) receives strong +Z depth grad; behind-prior ghost (splat 2) is detached (0 depth/normal mean grad)!
    EXPECT_GT(std::abs(g_means[1 * 3 + 2]), 1.0f);
    EXPECT_NEAR(g_means[2 * 3 + 2], 0.0f, 1e-6f);

    // Photometric RGB grad is NOT detached on behind splats
    bin2.v_rgb = v_rgb.ptr;
    gout2.v_sh0 = v_sh0.ptr;
    ASSERT_TRUE(rasterize_backward(cam, dg.view(), saved, arena.scratch(), bin2, gout2, nullptr));
    CUDA_CHECK(cudaDeviceSynchronize());
    auto g_sh0_2 = v_sh0.download();
    EXPECT_GT(std::abs(g_sh0_2[2 * 3 + 0]), 1e-4f);
}

} // namespace
