/* Copyright (c) 2026 Geosun. All rights reserved. */
#pragma once

#include "raster_api.hpp"

#include <cmath>
#include <cstdint>
#include <cuda_runtime.h>

namespace geosun::splat::raster::detail {

constexpr float kShC0 = 0.28209479177387814f;
constexpr float kSbSoftplusBeta = 6.9314718f; // 10 * ln(2)
constexpr float kMinScale = 1e-6f;
constexpr float kMaxInvScale = 1e6f;
constexpr float kMinRaySq = 1e-12f;
constexpr float kMinAlpha = 1.0f / 255.0f;
constexpr float kMaxAlpha = 0.999f;
constexpr float kStopTransmittance = 1e-4f;
constexpr float kMipFilterVar = 0.1f;
constexpr float kPi = 3.14159265358979323846f;
constexpr int kMaxSbLobes = 4;

// Behind-surface / free-space supervision constants (Phase 1-v8 contract)
constexpr float kBehindDeadBlendPeak = 1.0e-4f;
constexpr float kBehindPriorOccludedMaxT = 0.25f;
constexpr float kBehindEvidenceMinT = 0.02f;
constexpr float kBehindFrontSealMinScale = 0.50f;
constexpr float kBehindPriorAbsMarginM = 0.08f;
constexpr float kBehindPriorRelMargin = 0.05f;
constexpr float kBehindFrontConfirmMinT = 0.50f;
constexpr float kBehindFrontConfirmAbsTolM = 0.05f;
constexpr float kBehindFrontConfirmRelTol = 0.03f;
constexpr float kBehindGlassSentinel = -1.5f;

struct f3 {
    float x, y, z;
};

struct m3 {
    // Row-major 3x3
    float m[9];
};

__host__ __device__ __forceinline__ f3 make_f3(float x, float y, float z) {
    return {x, y, z};
}

__host__ __device__ __forceinline__ f3 operator+(const f3& a, const f3& b) {
    return {a.x + b.x, a.y + b.y, a.z + b.z};
}

__host__ __device__ __forceinline__ f3 operator-(const f3& a, const f3& b) {
    return {a.x - b.x, a.y - b.y, a.z - b.z};
}

__host__ __device__ __forceinline__ f3 operator-(const f3& a) {
    return {-a.x, -a.y, -a.z};
}

__host__ __device__ __forceinline__ f3 operator*(float s, const f3& a) {
    return {s * a.x, s * a.y, s * a.z};
}

__host__ __device__ __forceinline__ f3 operator*(const f3& a, float s) {
    return {a.x * s, a.y * s, a.z * s};
}

__host__ __device__ __forceinline__ float dot3(const f3& a, const f3& b) {
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

__host__ __device__ __forceinline__ f3 cross3(const f3& a, const f3& b) {
    return {
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x
    };
}

__host__ __device__ __forceinline__ float len3(const f3& a) {
    return sqrtf(dot3(a, a));
}

__host__ __device__ __forceinline__ f3 mul_mat3(const float* R, const f3& v) {
    return {
        R[0] * v.x + R[1] * v.y + R[2] * v.z,
        R[3] * v.x + R[4] * v.y + R[5] * v.z,
        R[6] * v.x + R[7] * v.y + R[8] * v.z
    };
}

__host__ __device__ __forceinline__ f3 mul_mat3_t(const float* R, const f3& v) {
    return {
        R[0] * v.x + R[3] * v.y + R[6] * v.z,
        R[1] * v.x + R[4] * v.y + R[7] * v.z,
        R[2] * v.x + R[5] * v.y + R[8] * v.z
    };
}

// Rodrigues SO(3) exponential map vector action: Exp([w]_x) * v
__host__ __device__ __forceinline__ f3 so3_exp_vec(const f3& w, const f3& v) {
    const float theta2 = dot3(w, w);
    if (theta2 == 0.0f) {
        return v;
    }
    float c, s_over_t, one_m_c_over_t2;
    if (theta2 < 1e-6f) {
        c = 1.0f - 0.5f * theta2 + (1.0f / 24.0f) * theta2 * theta2;
        s_over_t = 1.0f - (1.0f / 6.0f) * theta2 + (1.0f / 120.0f) * theta2 * theta2;
        one_m_c_over_t2 = 0.5f - (1.0f / 24.0f) * theta2 + (1.0f / 720.0f) * theta2 * theta2;
    } else {
        const float theta = sqrtf(theta2);
        c = cosf(theta);
        s_over_t = sinf(theta) / theta;
        one_m_c_over_t2 = (1.0f - c) / theta2;
    }
    const f3 w_cross_v = cross3(w, v);
    const float w_dot_v = dot3(w, v);
    return c * v + s_over_t * w_cross_v + (one_m_c_over_t2 * w_dot_v) * w;
}

// Quaternion (w, x, y, z) -> local-to-world rotation matrix R_g
__device__ __forceinline__ void quat_to_rotmat(
    const float q_raw[4],
    float q_norm[4],
    float& inv_q_norm,
    m3& R) {
    const float w = q_raw[0];
    const float x = q_raw[1];
    const float y = q_raw[2];
    const float z = q_raw[3];
    const float n2 = w * w + x * x + y * y + z * z;
    inv_q_norm = rsqrtf(fmaxf(n2, 1e-24f));
    const float qw = w * inv_q_norm;
    const float qx = x * inv_q_norm;
    const float qy = y * inv_q_norm;
    const float qz = z * inv_q_norm;
    q_norm[0] = qw;
    q_norm[1] = qx;
    q_norm[2] = qy;
    q_norm[3] = qz;

    const float xx = qx * qx, yy = qy * qy, zz = qz * qz;
    const float xy = qx * qy, xz = qx * qz, yz = qy * qz;
    const float wx = qw * qx, wy = qw * qy, wz = qw * qz;

    R.m[0] = 1.0f - 2.0f * (yy + zz);
    R.m[1] = 2.0f * (xy - wz);
    R.m[2] = 2.0f * (xz + wy);

    R.m[3] = 2.0f * (xy + wz);
    R.m[4] = 1.0f - 2.0f * (xx + zz);
    R.m[5] = 2.0f * (yz - wx);

    R.m[6] = 2.0f * (xz - wy);
    R.m[7] = 2.0f * (yz + wx);
    R.m[8] = 1.0f - 2.0f * (xx + yy);
}

__device__ __forceinline__ void quat_to_rotmat_vjp(
    const float q_norm[4],
    float inv_q_norm,
    const float G[9],
    float v_q_raw[4]) {
    const float qw = q_norm[0];
    const float qx = q_norm[1];
    const float qy = q_norm[2];
    const float qz = q_norm[3];

    const float vw = 2.0f * ((G[7] - G[5]) * qx + (G[2] - G[6]) * qy + (G[3] - G[1]) * qz);
    const float vx = 2.0f * ((G[7] - G[5]) * qw + (G[1] + G[3]) * qy + (G[2] + G[6]) * qz - 2.0f * (G[4] + G[8]) * qx);
    const float vy = 2.0f * ((G[2] - G[6]) * qw + (G[1] + G[3]) * qx + (G[5] + G[7]) * qz - 2.0f * (G[0] + G[8]) * qy);
    const float vz = 2.0f * ((G[3] - G[1]) * qw + (G[2] + G[6]) * qx + (G[5] + G[7]) * qy - 2.0f * (G[0] + G[4]) * qz);

    const float dot_qv = qw * vw + qx * vx + qy * vy + qz * vz;
    v_q_raw[0] = (vw - dot_qv * qw) * inv_q_norm;
    v_q_raw[1] = (vx - dot_qv * qx) * inv_q_norm;
    v_q_raw[2] = (vy - dot_qv * qy) * inv_q_norm;
    v_q_raw[3] = (vz - dot_qv * qz) * inv_q_norm;
}

__host__ __device__ __forceinline__ float fisheye_theta_d(float theta, const float d[4]) {
    const float t2 = theta * theta;
    const float t4 = t2 * t2;
    const float t6 = t4 * t2;
    const float t8 = t4 * t4;
    return theta * (1.0f + d[0] * t2 + d[1] * t4 + d[2] * t6 + d[3] * t8);
}

__host__ __device__ __forceinline__ float fisheye_dtheta_d(float theta, const float d[4]) {
    const float t2 = theta * theta;
    const float t4 = t2 * t2;
    const float t6 = t4 * t2;
    const float t8 = t4 * t4;
    return 1.0f + 3.0f * d[0] * t2 + 5.0f * d[1] * t4 + 7.0f * d[2] * t6 + 9.0f * d[3] * t8;
}

// Compute maximum monotonic theta for OpenCV fisheye (avoids fold-back ghosts)
__host__ __device__ __forceinline__ float fisheye_max_theta(const float d[4]) {
    const float kMax = kPi - 1e-3f;
    if (d[0] == 0.0f && d[1] == 0.0f && d[2] == 0.0f && d[3] == 0.0f) {
        return kMax;
    }
    constexpr int kSteps = 32;
    float prev_t = 0.0f;
    for (int i = 1; i <= kSteps; ++i) {
        const float t = kMax * (float(i) / float(kSteps));
        if (fisheye_dtheta_d(t, d) <= 0.05f || fisheye_theta_d(t, d) <= 0.0f) {
            float lo = prev_t;
            float hi = t;
            for (int b = 0; b < 10; ++b) {
                const float mid = 0.5f * (lo + hi);
                if (fisheye_dtheta_d(mid, d) > 0.05f && fisheye_theta_d(mid, d) > 0.0f) {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            return lo;
        }
        prev_t = t;
    }
    return kMax;
}

// Project 3D camera-frame point p_c -> pixel coordinates (u, v)
__host__ __device__ __forceinline__ bool project_camera_point(
    const CameraViewPod& cam,
    const f3& p_c,
    float max_theta,
    float& u,
    float& v,
    bool clamp_to_max_theta = false) {
    if (cam.model_id == 1) {
        if (p_c.z <= 1e-5f) {
            return false;
        }
        const float inv_z = 1.0f / p_c.z;
        u = cam.fx * (p_c.x * inv_z) + cam.cx;
        v = cam.fy * (p_c.y * inv_z) + cam.cy;
        return isfinite(u) && isfinite(v);
    }
    const float rxy = sqrtf(p_c.x * p_c.x + p_c.y * p_c.y);
    const float r = sqrtf(rxy * rxy + p_c.z * p_c.z);
    if (r <= 1e-6f) {
        return false;
    }
    float theta = atan2f(rxy, p_c.z);
    if (theta > max_theta) {
        if (!clamp_to_max_theta) {
            return false;
        }
        theta = max_theta;
    }
    float xd = 0.0f;
    float yd = 0.0f;
    if (rxy > 1e-8f) {
        const float td = fisheye_theta_d(theta, cam.dist);
        if (td < 0.0f) {
            return false;
        }
        const float scale = td / rxy;
        xd = p_c.x * scale;
        yd = p_c.y * scale;
    } else {
        if (p_c.z <= 0.0f) {
            return false;
        }
        xd = p_c.x / p_c.z;
        yd = p_c.y / p_c.z;
    }
    u = cam.fx * xd + cam.cx;
    v = cam.fy * yd + cam.cy;
    return isfinite(u) && isfinite(v);
}

// Fixed-point Rolling-Shutter projection directly from reference camera-frame point p_c0 = R X_w + t
__host__ __device__ __forceinline__ bool project_cam0_point_rs(
    const CameraViewPod& cam,
    const f3& p_c0,
    float max_theta,
    float& u,
    float& v,
    float s_init = 0.0f,
    f3* out_p_final = nullptr,
    float* out_s = nullptr,
    bool clamp_to_max_theta = false) {
    if (!cam.has_rolling_shutter) {
        if (out_p_final) *out_p_final = p_c0;
        if (out_s) *out_s = 0.0f;
        return project_camera_point(cam, p_c0, max_theta, u, v, clamp_to_max_theta);
    }

    const f3 rs_w = make_f3(cam.rs_rot[0], cam.rs_rot[1], cam.rs_rot[2]);
    const f3 rs_d = make_f3(cam.rs_trans[0], cam.rs_trans[1], cam.rs_trans[2]);
    float s = fminf(fmaxf(s_init, -0.5f), 0.5f);
    for (int iter = 0; iter < 4; ++iter) {
        const f3 p_s = so3_exp_vec(s * rs_w, p_c0 - s * rs_d);
        if (!project_camera_point(cam, p_s, max_theta, u, v, clamp_to_max_theta)) {
            if (iter == 0) {
                // Rim points may rotate into FOV at one end of the readout window
                bool recovered = false;
                for (float s_try : {-0.45f, 0.45f}) {
                    const f3 p_try = so3_exp_vec(s_try * rs_w, p_c0 - s_try * rs_d);
                    if (project_camera_point(cam, p_try, max_theta, u, v, clamp_to_max_theta)) {
                        s = cam.rs_readout_rows
                                ? ((v - 0.5f * float(cam.height)) / float(cam.height))
                                : ((u - 0.5f * float(cam.width)) / float(cam.width));
                        s = fminf(fmaxf(s, -0.5f), 0.5f);
                        recovered = true;
                        break;
                    }
                }
                if (recovered) continue;
            }
            return false;
        }
        s = cam.rs_readout_rows
                ? ((v - 0.5f * float(cam.height)) / float(cam.height))
                : ((u - 0.5f * float(cam.width)) / float(cam.width));
        s = fminf(fmaxf(s, -0.5f), 0.5f);
    }
    const f3 p_final = so3_exp_vec(s * rs_w, p_c0 - s * rs_d);
    if (out_p_final) *out_p_final = p_final;
    if (out_s) *out_s = s;
    return project_camera_point(cam, p_final, max_theta, u, v, clamp_to_max_theta);
}

// Fixed-point Rolling-Shutter projection: p(s) = Exp(s[w]_x)(R X_w + t - s * d)
__host__ __device__ __forceinline__ bool project_world_point_rs(
    const CameraViewPod& cam,
    const f3& X_w,
    float max_theta,
    float& u,
    float& v,
    float s_init = 0.0f,
    f3* out_p_final = nullptr,
    float* out_s = nullptr) {
    const f3 p_c0 = mul_mat3(cam.R_w2c, X_w) + make_f3(cam.t_w2c[0], cam.t_w2c[1], cam.t_w2c[2]);
    return project_cam0_point_rs(cam, p_c0, max_theta, u, v, s_init, out_p_final, out_s, false);
}

// Unproject pixel center (x + 0.5, y + 0.5) to local shutter camera-frame unit ray
__host__ __device__ __forceinline__ f3 unproject_pixel_dir(
    const CameraViewPod& cam,
    int x,
    int y) {
    const float u = float(x) + 0.5f;
    const float v = float(y) + 0.5f;
    const float xn = (u - cam.cx) / cam.fx;
    const float yn = (v - cam.cy) / cam.fy;

    if (cam.model_id == 1) {
        const float inv_len = rsqrtf(xn * xn + yn * yn + 1.0f);
        return {xn * inv_len, yn * inv_len, inv_len};
    }

    const float theta_d = sqrtf(xn * xn + yn * yn);
    if (theta_d < 1e-8f) {
        const float inv_len = rsqrtf(xn * xn + yn * yn + 1.0f);
        return {xn * inv_len, yn * inv_len, inv_len};
    }
    const float max_theta = (cam.max_theta > 0.0f) ? cam.max_theta : fisheye_max_theta(cam.dist);
    float theta = fminf(theta_d, max_theta);
    for (int iter = 0; iter < 10; ++iter) {
        const float f = fisheye_theta_d(theta, cam.dist) - theta_d;
        const float fp = fisheye_dtheta_d(theta, cam.dist);
        if (fabsf(fp) < 1e-6f) {
            break;
        }
        theta -= f / fp;
        theta = fminf(fmaxf(theta, 0.0f), max_theta);
    }
    const float sin_t = sinf(theta);
    const float cos_t = cosf(theta);
    const float scale = sin_t / theta_d;
    return {xn * scale, yn * scale, cos_t};
}

// Generate world-space rolling-shutter ray (o_w, d_w)
__host__ __device__ __forceinline__ void generate_pixel_ray(
    const CameraViewPod& cam,
    int x,
    int y,
    f3& o_w,
    f3& d_w) {
    const f3 d_cam = unproject_pixel_dir(cam, x, y);
    const f3 t0 = make_f3(cam.t_w2c[0], cam.t_w2c[1], cam.t_w2c[2]);

    if (!cam.has_rolling_shutter) {
        o_w = mul_mat3_t(cam.R_w2c, -t0);
        d_w = mul_mat3_t(cam.R_w2c, d_cam);
        return;
    }

    const float s = cam.rs_readout_rows
                        ? ((float(y) + 0.5f - 0.5f * float(cam.height)) / float(cam.height))
                        : ((float(x) + 0.5f - 0.5f * float(cam.width)) / float(cam.width));
    const f3 rs_w = make_f3(cam.rs_rot[0], cam.rs_rot[1], cam.rs_rot[2]);
    const f3 rs_d = make_f3(cam.rs_trans[0], cam.rs_trans[1], cam.rs_trans[2]);

    o_w = mul_mat3_t(cam.R_w2c, s * rs_d - t0);
    const f3 d_cam0 = so3_exp_vec((-s) * rs_w, d_cam);
    d_w = mul_mat3_t(cam.R_w2c, d_cam0);
}

__device__ __forceinline__ float sigmoidf(float x) {
    return (x >= 0.0f) ? (1.0f / (1.0f + expf(-x))) : (expf(x) / (1.0f + expf(x)));
}

__device__ __forceinline__ float sb_softplus(float x) {
    const float z = x * kSbSoftplusBeta;
    return (z > 20.0f) ? x : (log1pf(expf(z)) / kSbSoftplusBeta);
}

__device__ __forceinline__ float sb_softplus_deriv(float x) {
    return sigmoidf(x * kSbSoftplusBeta);
}

// Compute camera-facing unit normal in OpenCV camera space (rotated into readout-line frame s)
__device__ __forceinline__ void compute_normal_cam(
    const CameraViewPod& cam,
    const m3& R_g,
    const float log_scales[3],
    const f3& mean_cam_s,
    float s_shutter,
    int& k_min,
    float& flip_sign,
    f3& n_cam) {
    k_min = 0;
    if (log_scales[1] < log_scales[0]) k_min = 1;
    if (log_scales[2] < log_scales[k_min]) k_min = 2;

    const f3 n_w = {R_g.m[0 * 3 + k_min], R_g.m[1 * 3 + k_min], R_g.m[2 * 3 + k_min]};
    f3 nc = mul_mat3(cam.R_w2c, n_w);
    if (cam.has_rolling_shutter && s_shutter != 0.0f) {
        const f3 sw = make_f3(s_shutter * cam.rs_rot[0],
                              s_shutter * cam.rs_rot[1],
                              s_shutter * cam.rs_rot[2]);
        nc = so3_exp_vec(sw, nc);
    }
    if (dot3(nc, mean_cam_s) > 0.0f) {
        flip_sign = -1.0f;
        nc = -nc;
    } else {
        flip_sign = 1.0f;
    }
    n_cam = nc;
}

__host__ __device__ __forceinline__ float free_space_mid_scale(
    float sx, float sy, float sz) {
    if (sx > sy) {
        return (sy > sz) ? sy : ((sx > sz) ? sz : sx);
    }
    return (sx > sz) ? sx : ((sy > sz) ? sz : sy);
}

__host__ __device__ __forceinline__ float free_space_effective_weight(
    float depth,
    float ray_dist,
    float fs_lim,
    float fs_weight,
    float s_mid) {
    if (!(fs_lim > 0.0f && depth > 0.0f && depth < fs_lim && fs_weight > 0.0f)) {
        return 0.0f;
    }
    if (!(s_mid > 0.0f && ray_dist > 0.0f)) {
        return fs_weight;
    }
    const float ang_mid = s_mid / ray_dist;
    const float ang_t = (ang_mid - 0.015f) * (1.0f / 0.020f);
    if (ang_t <= 0.0f) {
        return fs_weight;
    }
    const float wide_gate = (ang_t >= 1.0f) ? 1.0f : ang_t;
    const float rel_gap = (fs_lim - depth) / fs_lim;
    const float rel_t = (rel_gap - 0.12f) * (1.0f / 0.20f);
    if (rel_t <= 0.0f) {
        return fs_weight;
    }
    const float rel_gate = (rel_t >= 1.0f) ? 1.0f : rel_t;
    constexpr float kWideAirMaxBoost = 9.0f;
    return fs_weight * (1.0f + kWideAirMaxBoost * wide_gate * rel_gate);
}

__device__ __forceinline__ void atomicMaxFloat(float* addr, float val) {
    if (!(val > 0.0f) || !isfinite(val)) {
        return;
    }
    unsigned int* addr_u = reinterpret_cast<unsigned int*>(addr);
    unsigned int val_u = __float_as_uint(val);
    unsigned int old_u = *addr_u;
    while (val_u > old_u) {
        const unsigned int prev = atomicCAS(addr_u, old_u, val_u);
        if (prev == old_u) {
            break;
        }
        old_u = prev;
    }
}

} // namespace geosun::splat::raster::detail
