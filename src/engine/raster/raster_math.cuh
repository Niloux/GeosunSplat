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

__host__ __device__ __forceinline__ float fisheye_ddtheta_d(float theta, const float d[4]) {
    const float t2 = theta * theta;
    const float t4 = t2 * t2;
    const float t6 = t4 * t2;
    return theta * (6.0f * d[0] + 20.0f * d[1] * t2 + 42.0f * d[2] * t4 + 72.0f * d[3] * t6);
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

// Unproject pixel-space coordinate (u, v) to local shutter camera-frame unit ray
__host__ __device__ __forceinline__ f3 unproject_uv_dir(
    const CameraViewPod& cam,
    float u,
    float v) {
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

// Unproject pixel center (x + 0.5, y + 0.5) to local shutter camera-frame unit ray
__host__ __device__ __forceinline__ f3 unproject_pixel_dir(
    const CameraViewPod& cam,
    int x,
    int y) {
    return unproject_uv_dir(cam, float(x) + 0.5f, float(y) + 0.5f);
}

// Generate world-space rolling-shutter ray (o_w, d_w) for continuous pixel coordinate (u, v)
__host__ __device__ __forceinline__ void generate_uv_ray(
    const CameraViewPod& cam,
    float u,
    float v,
    f3& o_w,
    f3& d_w) {
    const f3 d_cam = unproject_uv_dir(cam, u, v);
    const f3 t0 = make_f3(cam.t_w2c[0], cam.t_w2c[1], cam.t_w2c[2]);

    if (!cam.has_rolling_shutter) {
        o_w = mul_mat3_t(cam.R_w2c, -t0);
        d_w = mul_mat3_t(cam.R_w2c, d_cam);
        return;
    }

    const float s_raw = cam.rs_readout_rows
                            ? ((v - 0.5f * float(cam.height)) / float(cam.height))
                            : ((u - 0.5f * float(cam.width)) / float(cam.width));
    const float s = fminf(fmaxf(s_raw, -0.5f), 0.5f);
    const f3 rs_w = make_f3(cam.rs_rot[0], cam.rs_rot[1], cam.rs_rot[2]);
    const f3 rs_d = make_f3(cam.rs_trans[0], cam.rs_trans[1], cam.rs_trans[2]);

    o_w = mul_mat3_t(cam.R_w2c, s * rs_d - t0);
    const f3 d_cam0 = so3_exp_vec((-s) * rs_w, d_cam);
    d_w = mul_mat3_t(cam.R_w2c, d_cam0);
}

// Generate world-space rolling-shutter ray (o_w, d_w) for pixel center (x + 0.5, y + 0.5)
__host__ __device__ __forceinline__ void generate_pixel_ray(
    const CameraViewPod& cam,
    int x,
    int y,
    f3& o_w,
    f3& d_w) {
    generate_uv_ray(cam, float(x) + 0.5f, float(y) + 0.5f, o_w, d_w);
}

struct Sym3d {
    double c0, c1, c2, c3, c4, c5;
};

struct Sym3f {
    float c0, c1, c2, c3, c4, c5;
};

struct MipJac {
    double a0, a1, a2;
    double b0, b1, b2;
};

// Closed-form GOFish calibrated 2D transverse Mip Jacobian and minimum-trace world filter F_w = gamma * J^+ (J^+)^T.
// Strictly rank-2 perpendicular to the viewing ray (zero depth thickening along ray).
template <bool ComputeFilter = true>
__device__ __forceinline__ bool compute_calibrated_mip_jacobian(
    const CameraViewPod& cam,
    const f3& mean_c_s,
    float s_splat,
    MipJac& Jw,
    Sym3d* Fw_out = nullptr,
    float* f_max_eig_out = nullptr) {
    const double px = double(mean_c_s.x);
    const double py = double(mean_c_s.y);
    const double pz = double(mean_c_s.z);
    const double rxy2 = px * px + py * py;
    const double rxy = sqrt(rxy2);
    const double r2 = rxy2 + pz * pz;
    const double r = sqrt(r2);
    if (!(r > 1e-6) || !isfinite(r)) {
        return false;
    }

    const bool off_axis = (rxy > 1e-6 * r);
    double ux = 1.0, uy = 0.0;
    double e1c_x, e1c_y, e1c_z;
    double e2c_x, e2c_y, e2c_z;
    if (off_axis) {
        ux = px / rxy;
        uy = py / rxy;
        const double sin_t = rxy / r;
        const double cos_t = pz / r;
        e1c_x = cos_t * ux;
        e1c_y = cos_t * uy;
        e1c_z = -sin_t;
        e2c_x = -uy;
        e2c_y = ux;
        e2c_z = 0.0;
    } else {
        const double sgn_z = (pz >= 0.0) ? 1.0 : -1.0;
        e1c_x = sgn_z;
        e1c_y = 0.0;
        e1c_z = 0.0;
        e2c_x = 0.0;
        e2c_y = 1.0;
        e2c_z = 0.0;
    }

    const double fx = double(cam.fx);
    const double fy = double(cam.fy);
    double A00, A01, A10, A11;
    if (cam.model_id == 1) {
        if (!(pz > 1e-5)) {
            return false;
        }
        const double inv_z = 1.0 / pz;
        const double inv_z2 = inv_z * inv_z;
        const double j00 = fx * inv_z;
        const double j02 = -fx * px * inv_z2;
        const double j11 = fy * inv_z;
        const double j12 = -fy * py * inv_z2;
        A00 = j00 * e1c_x + j02 * e1c_z;
        A01 = j00 * e2c_x + j02 * e2c_z;
        A10 = j11 * e1c_y + j12 * e1c_z;
        A11 = j11 * e2c_y + j12 * e2c_z;
    } else {
        const double theta = double(atan2f(float(rxy), float(pz)));
        const double max_t = (cam.max_theta > 0.0f) ? double(cam.max_theta) : double(fisheye_max_theta(cam.dist));
        const bool clamped_t = (theta > max_t);
        const double t_eval = clamped_t ? max_t : theta;
        const double t2 = t_eval * t_eval;
        const double t4 = t2 * t2;
        const double t6 = t4 * t2;
        const double t8 = t4 * t4;
        const double d0 = double(cam.dist[0]);
        const double d1 = double(cam.dist[1]);
        const double d2 = double(cam.dist[2]);
        const double d3 = double(cam.dist[3]);
        const double td = t_eval * (1.0 + d0 * t2 + d1 * t4 + d2 * t6 + d3 * t8);
        const double tdp = fmax(1.0 + 3.0 * d0 * t2 + 5.0 * d1 * t4 + 7.0 * d2 * t6 + 9.0 * d3 * t8, 0.05);
        const double k_rad = tdp / r;
        const double sin_eval = clamped_t ? double(sinf(float(max_t))) : (rxy / r);
        const double k_tan = (sin_eval > 1e-6) ? (td / (r * sin_eval)) : (1.0 / r);
        if (off_axis) {
            A00 = fx * k_rad * ux;
            A10 = fy * k_rad * uy;
            A01 = fx * k_tan * (-uy);
            A11 = fy * k_tan * ux;
        } else {
            const double sgn_z = (pz >= 0.0) ? 1.0 : -1.0;
            A00 = fx * k_rad * sgn_z;
            A10 = 0.0;
            A01 = 0.0;
            A11 = fy * k_tan;
        }
    }

    const double detA = A00 * A11 - A01 * A10;
    if (!(fabs(detA) > 1e-18) || !isfinite(detA)) {
        return false;
    }

    // Transform shutter-camera tangent basis (e1c, e2c) back to world space
    f3 e1_c0 = {float(e1c_x), float(e1c_y), float(e1c_z)};
    f3 e2_c0 = {float(e2c_x), float(e2c_y), float(e2c_z)};
    if (cam.has_rolling_shutter && s_splat != 0.0f) {
        const f3 sw_neg = make_f3(-s_splat * cam.rs_rot[0],
                                  -s_splat * cam.rs_rot[1],
                                  -s_splat * cam.rs_rot[2]);
        e1_c0 = so3_exp_vec(sw_neg, e1_c0);
        e2_c0 = so3_exp_vec(sw_neg, e2_c0);
    }
    const f3 e1_wf = mul_mat3_t(cam.R_w2c, e1_c0);
    const f3 e2_wf = mul_mat3_t(cam.R_w2c, e2_c0);
    const double e1x = double(e1_wf.x), e1y = double(e1_wf.y), e1z = double(e1_wf.z);
    const double e2x = double(e2_wf.x), e2y = double(e2_wf.y), e2z = double(e2_wf.z);

    Jw.a0 = A00 * e1x + A01 * e2x;
    Jw.a1 = A00 * e1y + A01 * e2y;
    Jw.a2 = A00 * e1z + A01 * e2z;
    Jw.b0 = A10 * e1x + A11 * e2x;
    Jw.b1 = A10 * e1y + A11 * e2y;
    Jw.b2 = A10 * e1z + A11 * e2z;

    if constexpr (ComputeFilter) {
        const double inv_detA = 1.0 / detA;
        const double B00 = A11 * inv_detA;
        const double B01 = -A01 * inv_detA;
        const double B10 = -A10 * inv_detA;
        const double B11 = A00 * inv_detA;

        const double u1x = B00 * e1x + B10 * e2x;
        const double u1y = B00 * e1y + B10 * e2y;
        const double u1z = B00 * e1z + B10 * e2z;
        const double u2x = B01 * e1x + B11 * e2x;
        const double u2y = B01 * e1y + B11 * e2y;
        const double u2z = B01 * e1z + B11 * e2z;

        const double g = double(kMipFilterVar);
        if (Fw_out != nullptr) {
            Fw_out->c0 = g * (u1x * u1x + u2x * u2x);
            Fw_out->c1 = g * (u1x * u1y + u2x * u2y);
            Fw_out->c2 = g * (u1x * u1z + u2x * u2z);
            Fw_out->c3 = g * (u1y * u1y + u2y * u2y);
            Fw_out->c4 = g * (u1y * u1z + u2y * u2z);
            Fw_out->c5 = g * (u1z * u1z + u2z * u2z);
        }

        const double bb00 = B00 * B00 + B01 * B01;
        const double bb11 = B10 * B10 + B11 * B11;
        const double bb01 = B00 * B10 + B01 * B11;
        const double ht = 0.5 * (bb00 + bb11);
        const double hd = 0.5 * (bb00 - bb11);
        const float eig = float(g * (ht + sqrt(hd * hd + bb01 * bb01)));
        if (f_max_eig_out != nullptr) {
            *f_max_eig_out = eig;
        }
        return isfinite(eig);
    }
    return true;
}

// Compute raw symmetric 3x3 world covariance Sigma_w = R_g * diag(s_raw^2) * R_g^T (6 unique entries).
__device__ __forceinline__ Sym3d compute_raw_world_cov6(
    const m3& R_g,
    const float s_raw[3]) {
    const double s0 = double(s_raw[0]) * double(s_raw[0]);
    const double s1 = double(s_raw[1]) * double(s_raw[1]);
    const double s2 = double(s_raw[2]) * double(s_raw[2]);

    const double r00 = double(R_g.m[0]), r01 = double(R_g.m[1]), r02 = double(R_g.m[2]);
    const double r10 = double(R_g.m[3]), r11 = double(R_g.m[4]), r12 = double(R_g.m[5]);
    const double r20 = double(R_g.m[6]), r21 = double(R_g.m[7]), r22 = double(R_g.m[8]);

    return Sym3d{
        s0 * r00 * r00 + s1 * r01 * r01 + s2 * r02 * r02,
        s0 * r00 * r10 + s1 * r01 * r11 + s2 * r02 * r12,
        s0 * r00 * r20 + s1 * r01 * r21 + s2 * r02 * r22,
        s0 * r10 * r10 + s1 * r11 * r11 + s2 * r12 * r12,
        s0 * r10 * r20 + s1 * r11 * r21 + s2 * r12 * r22,
        s0 * r20 * r20 + s1 * r21 * r21 + s2 * r22 * r22
    };
}

// Compute calibrated transverse Mip covariance C_w = Sigma_w + F_w and energy scalar m_iv = sqrt(det(S)/det(S + gamma*I)).
// Returns true if calibrated Mip succeeded (false => caller uses unfiltered Sigma_w with m_iv = 1.0f).
__device__ __forceinline__ bool compute_calibrated_mip_cov_and_scale(
    const CameraViewPod& cam,
    const f3& mean_c_s,
    float s_splat,
    const m3& R_g,
    const float s_raw[3],
    Sym3d& C6_out,
    float& m_iv_out,
    float& f_max_eig_out) {
    const Sym3d Sigma6 = compute_raw_world_cov6(R_g, s_raw);

    MipJac Jw{};
    Sym3d Fw{};
    float f_eig = 0.0f;
    if (!compute_calibrated_mip_jacobian<true>(cam, mean_c_s, s_splat, Jw, &Fw, &f_eig)) {
        C6_out = Sigma6;
        m_iv_out = 1.0f;
        f_max_eig_out = 0.0f;
        return false;
    }

    C6_out = Sym3d{
        Sigma6.c0 + Fw.c0,
        Sigma6.c1 + Fw.c1,
        Sigma6.c2 + Fw.c2,
        Sigma6.c3 + Fw.c3,
        Sigma6.c4 + Fw.c4,
        Sigma6.c5 + Fw.c5
    };

    // S = Jw * Sigma_w * Jw^T = sum_k s_k^2 * (Jw * r_k)(Jw * r_k)^T
    double S00 = 0.0, S01 = 0.0, S11 = 0.0;
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        const double sk = double(s_raw[k]);
        const double rx = double(R_g.m[0 * 3 + k]) * sk;
        const double ry = double(R_g.m[1 * 3 + k]) * sk;
        const double rz = double(R_g.m[2 * 3 + k]) * sk;
        const double a = Jw.a0 * rx + Jw.a1 * ry + Jw.a2 * rz;
        const double b = Jw.b0 * rx + Jw.b1 * ry + Jw.b2 * rz;
        S00 += a * a;
        S01 += a * b;
        S11 += b * b;
    }
    const double g = double(kMipFilterVar);
    const double det_S = fmax(S00 * S11 - S01 * S01, 0.0);
    const double det_Seff = det_S + g * (S00 + S11) + g * g;
    const double ratio = (det_Seff > 1e-30) ? fmin(fmax(det_S / det_Seff, 0.0), 1.0) : 1.0;
    m_iv_out = float(sqrt(ratio));
    f_max_eig_out = f_eig;
    return true;
}

// Compute lower-triangular Cholesky inverse M = L^-1 (row-major 3x3) such that M^T * M = C^-1.
__device__ __forceinline__ void chol_inv_sym3(
    const Sym3d& C,
    float& M0, float& M1, float& M2,
    float& M3, float& M4, float& M5,
    float& M6, float& M7, float& M8) {
    const double min_var = double(kMinScale) * double(kMinScale);
    const double max_inv = double(kMaxInvScale);

    const double L00 = sqrt(fmax(C.c0, min_var));
    const double invL00 = fmin(1.0 / L00, max_inv);
    const double L10 = C.c1 * invL00;
    const double L20 = C.c2 * invL00;

    const double L11 = sqrt(fmax(C.c3 - L10 * L10, min_var));
    const double invL11 = fmin(1.0 / L11, max_inv);
    const double L21 = (C.c4 - L20 * L10) * invL11;

    const double L22 = sqrt(fmax(C.c5 - L20 * L20 - L21 * L21, min_var));
    const double invL22 = fmin(1.0 / L22, max_inv);

    const double M00 = invL00;
    const double M10 = -L10 * invL00 * invL11;
    const double M11 = invL11;
    const double M20 = -(L20 * M00 + L21 * M10) * invL22;
    const double M21 = -L21 * invL11 * invL22;
    const double M22 = invL22;

    M0 = float(M00); M1 = 0.0f;       M2 = 0.0f;
    M3 = float(M10); M4 = float(M11); M5 = 0.0f;
    M6 = float(M20); M7 = float(M21); M8 = float(M22);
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
