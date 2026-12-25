#pragma once

// The camera model this tool needs, ported from spirula-studio's
// core/CameraModel.h, data/CameraMath.cpp and data/parsers/ColmapParser.cpp:
// the COLMAP -> (CameraModelType, CameraDistortionType, coefficients) mapping,
// lens distortion tiers, and ray <-> pixel projection. Camera space is CV
// (+x right, +y down, +z forward).

#include "common.h"

namespace part {

// CameraModelType.
enum CamModel { kMPinhole = 0, kMFisheye = 1, kMEquisolid = 2, kMEquirect = 3 };
// CameraDistortionType.
enum CamTier { kTierNone = 0, kTierOpenCV = 1, kTierThinPrism = 2 };

struct Camera {
    int model = kMPinhole;
    int tier = kTierNone;
    int width = 0, height = 0;
    double fx = 0, fy = 0, cx = 0, cy = 0;
    float dist[8] = {};
};

inline bool has_distortion(const Camera& c) {
    if (c.tier == kTierNone) return false;
    for (float v : c.dist)
        if (v != 0.0f) return true;
    return false;
}

inline void distort_lens(double u, double v, int tier, const float* d, double out[2]) {
    const double r2 = u * u + v * v;
    if (tier == kTierNone) {
        out[0] = u;
        out[1] = v;
        return;
    }
    if (tier == kTierOpenCV) {
        const double radial = 1 + r2 * (d[0] + r2 * d[1]);
        out[0] = u * radial + 2 * d[2] * u * v + d[3] * (r2 + 2 * u * u);
        out[1] = v * radial + 2 * d[3] * u * v + d[2] * (r2 + 2 * v * v);
        return;
    }
    const double radial = 1 + r2 * (d[0] + r2 * (d[1] + r2 * (d[2] + r2 * d[3])));
    out[0] = u * radial + 2 * d[4] * u * v + d[5] * (r2 + 2 * u * u) + d[6] * r2;
    out[1] = v * radial + 2 * d[5] * u * v + d[4] * (r2 + 2 * v * v) + d[7] * r2;
}

inline void distort_jac(double qx, double qy, int tier, const float* d, double J[4]) {
    constexpr double e = 1e-5;
    double f[2], fx[2], fy[2];
    distort_lens(qx, qy, tier, d, f);
    distort_lens(qx + e, qy, tier, d, fx);
    distort_lens(qx, qy + e, tier, d, fy);
    J[0] = (fx[0] - f[0]) / e;
    J[1] = (fx[1] - f[1]) / e;
    J[2] = (fy[0] - f[0]) / e;
    J[3] = (fy[1] - f[1]) / e;
}

inline bool undistort_lens(double u, double v, int tier, const float* d, double out[2]) {
    double qx = u, qy = v;
    for (int it = 0; it < 8; it++) {
        double f[2], J[4];
        distort_lens(qx, qy, tier, d, f);
        distort_jac(qx, qy, tier, d, J);
        const double det = J[0] * J[3] - J[2] * J[1];
        if (std::fabs(det) < 1e-12) break;
        const double rx = f[0] - u, ry = f[1] - v, inv = 1 / det;
        qx -= (J[3] * rx - J[2] * ry) * inv;
        qy -= (-J[1] * rx + J[0] * ry) * inv;
    }
    if (!std::isfinite(qx) || !std::isfinite(qy)) return false;
    double J[4], f[2];
    distort_jac(qx, qy, tier, d, J);
    const double det = J[0] * J[3] - J[2] * J[1];
    if (std::fmin(det, std::fmin(J[0], J[3])) <= 0) return false;
    distort_lens(qx, qy, tier, d, f);
    if (std::hypot(f[0] - u, f[1] - v) >= 0.01) return false;
    out[0] = qx;
    out[1] = qy;
    return true;
}

inline bool valid_distortion(double u, double v, int tier, const float* d) {
    if (tier == kTierNone) return true;
    double J[4], f[2];
    distort_jac(u, v, tier, d, J);
    const double det = J[0] * J[3] - J[2] * J[1];
    const double jd = std::fmin(det, std::fmin(J[0], J[3]));
    distort_lens(u, v, tier, d, f);
    return jd > 0.25 && jd < 4.0 && (u * f[0] + v * f[1]) >= 0.0;
}

inline void norm3(double x, double y, double z, double out[3]) {
    double l = std::sqrt(x * x + y * y + z * z);
    if (l < 1e-12) l = 1;
    out[0] = x / l;
    out[1] = y / l;
    out[2] = z / l;
}

// CV ray -> normalized image coordinates (lens applied).
inline bool project_ray(const double ray[3], const Camera& c, double out[2]) {
    constexpr double kPi = 3.14159265358979323846;
    if (c.model == kMEquirect) {
        out[0] = std::atan2(ray[0], ray[2]);
        out[1] = std::atan2(ray[1], std::hypot(ray[0], ray[2]));
        return true;
    }
    const double rz = ray[2];
    const double rxy = std::hypot(ray[0], ray[1]);
    if (c.model == kMPinhole) {
        if (rz <= 1e-12) return false;
        const double u = ray[0] / rz, v = ray[1] / rz;
        if (!valid_distortion(u, v, c.tier, c.dist)) return false;
        distort_lens(u, v, c.tier, c.dist, out);
        return true;
    }
    // Wide models are angular; theta comes straight off the ray.
    const double theta = std::atan2(rxy, rz);
    if (theta >= kPi) return false;
    const double r_ang = c.model == kMFisheye ? theta : 2.0 * std::sin(0.5 * theta);
    const double s = rxy < 1e-12 ? 0.0 : r_ang / rxy;
    const double u = ray[0] * s, v = ray[1] * s;
    if (!valid_distortion(u, v, c.tier, c.dist)) return false;
    distort_lens(u, v, c.tier, c.dist, out);
    return true;
}

// Pixel -> unit ray, false where the lens folds or the model cannot represent it.
inline bool generate_ray(double u, double v, const Camera& c, double out[3]) {
    constexpr double kPi = 3.14159265358979323846;
    if (c.model == kMEquirect) {
        if (std::fabs(u) > kPi || std::fabs(v) > kPi / 2) return false;
        const double cl = std::cos(v);
        out[0] = cl * std::sin(u);
        out[1] = std::sin(v);
        out[2] = cl * std::cos(u);
        return true;
    }
    double uu = u, vv = v;
    if (has_distortion(c)) {
        double q[2];
        if (!undistort_lens(u, v, c.tier, c.dist, q)) return false;
        uu = q[0];
        vv = q[1];
    }
    const double r = std::hypot(uu, vv);
    if (c.model == kMFisheye) {
        if (r >= kPi) return false;
        const double s = r < 1e-3 ? (1 - r * r / 6) : (std::sin(r) / r);
        norm3(uu * s, vv * s, std::cos(r), out);
        return true;
    }
    if (c.model == kMEquisolid) {
        if (r >= 2.0) return false;
        const double k = std::sqrt(std::fmax(0.0, 1 - 0.25 * r * r));
        norm3(uu * k, vv * k, 1 - 0.5 * r * r, out);
        return true;
    }
    norm3(uu, vv, 1.0, out);
    return true;
}

inline bool ray_pixel(const Camera& cam, const double ray[3], double px[2]) {
    double uv[2];
    if (!project_ray(ray, cam, uv)) return false;
    px[0] = uv[0] * cam.fx + cam.cx;
    px[1] = uv[1] * cam.fy + cam.cy;
    return std::isfinite(px[0]) && std::isfinite(px[1]);
}

inline double longitude_period(const Camera& cam) {
    return cam.model == kMEquirect && cam.fx > 0 ? 2 * 3.14159265358979323846 * cam.fx : 0;
}

inline bool full_longitude(const Camera& cam) {
    const double period = longitude_period(cam);
    return period > 0 && cam.width > 0 && std::fabs(period - cam.width) <= 1e-5 * cam.width;
}

inline bool ray_in_frame(const Camera& cam, const double ray[3], double px[2]) {
    if (!ray_pixel(cam, ray, px)) return false;
    if (full_longitude(cam)) {
        px[0] = std::fmod(px[0], cam.width);
        if (px[0] < 0) px[0] += cam.width;
    }
    const double tol = cam.model == kMEquirect ? 1.0 : 0.0;
    return px[0] >= 0.0 && px[0] <= cam.width && px[1] >= -tol && px[1] <= cam.height + tol;
}

// COLMAP model id -> spirula camera model, tier and coefficients. Models the
// parser would fit (FOV and anything unknown) keep a pinhole approximation;
// `warn` reports that (once per distinct model).
void bake_colmap_camera(int colmap_model, const double* p, int num_params, Camera& out,
                        bool* approximated = nullptr);

// COLMAP camera model ids.
enum ColmapCamModel {
    kSimplePinhole = 0,
    kPinhole = 1,
    kSimpleRadial = 2,
    kRadial = 3,
    kOpenCV = 4,
    kOpenCVFisheye = 5,
    kFullOpenCV = 6,
    kFov = 7,
    kSimpleRadialFisheye = 8,
    kRadialFisheye = 9,
    kThinPrismFisheye = 10,
};

inline int colmap_model_num_params(int model) {
    switch (model) {
        case kSimplePinhole: return 3;
        case kPinhole: return 4;
        case kSimpleRadial: return 4;
        case kRadial: return 5;
        case kOpenCV: return 8;
        case kOpenCVFisheye: return 8;
        case kFullOpenCV: return 12;
        case kFov: return 5;
        case kSimpleRadialFisheye: return 4;
        case kRadialFisheye: return 5;
        case kThinPrismFisheye: return 12;
        default: return -1;
    }
}

// Cheapest tier that still represents `d` exactly (zero-extension OpenCV ->
// ThinPrism is exact).
inline int distortion_demote(int tier, float d[8]) {
    auto zero = [](float v) { return v == 0.0f; };
    auto clear = [&] { for (int i = 0; i < 8; i++) d[i] = 0.0f; };
    if (tier == kTierThinPrism) {
        if (zero(d[2]) && zero(d[3]) && zero(d[6]) && zero(d[7])) {
            const float k1 = d[0], k2 = d[1], p1 = d[4], p2 = d[5];
            clear();
            d[0] = k1;
            d[1] = k2;
            d[2] = p1;
            d[3] = p2;
            return distortion_demote(kTierOpenCV, d);
        }
    } else if (tier == kTierOpenCV) {
        if (zero(d[0]) && zero(d[1]) && zero(d[2]) && zero(d[3])) {
            clear();
            return kTierNone;
        }
    } else {
        clear();
        return kTierNone;
    }
    return tier;
}

inline void bake_colmap_camera(int model, const double* p, int num_params, Camera& c,
                               bool* approximated) {
    c.model = kMPinhole;
    c.tier = kTierNone;
    for (int i = 0; i < 8; i++) c.dist[i] = 0.0f;
    if (approximated) *approximated = false;
    const auto F = [&](int i) { return (float)p[i]; };
    switch (model) {
        case kSimplePinhole:
            c.fx = c.fy = p[0];
            c.cx = p[1];
            c.cy = p[2];
            break;
        case kPinhole:
            c.fx = p[0];
            c.fy = p[1];
            c.cx = p[2];
            c.cy = p[3];
            break;
        case kSimpleRadial:
            c.fx = c.fy = p[0];
            c.cx = p[1];
            c.cy = p[2];
            c.tier = kTierOpenCV;
            c.dist[0] = F(3);
            break;
        case kRadial:
            c.fx = p[0];
            c.fy = p[1];
            c.cx = p[2];
            c.cy = p[3];
            c.tier = kTierOpenCV;
            c.dist[0] = F(4);
            break;
        case kOpenCV:
            c.fx = p[0];
            c.fy = p[1];
            c.cx = p[2];
            c.cy = p[3];
            c.tier = kTierOpenCV;
            c.dist[0] = F(4);
            c.dist[1] = F(5);
            c.dist[2] = F(6);
            c.dist[3] = F(7);
            break;
        case kOpenCVFisheye:
            c.fx = p[0];
            c.fy = p[1];
            c.cx = p[2];
            c.cy = p[3];
            c.model = kMFisheye;
            c.tier = kTierThinPrism;
            for (int k = 0; k < 4; k++) c.dist[k] = F(4 + k);
            break;
        case kFullOpenCV:
            c.fx = p[0];
            c.fy = p[1];
            c.cx = p[2];
            c.cy = p[3];
            if (num_params >= 12 && p[9] == 0.0 && p[10] == 0.0 && p[11] == 0.0) {
                c.tier = kTierThinPrism;
                c.dist[0] = F(4);
                c.dist[1] = F(5);
                c.dist[2] = F(8);
                c.dist[4] = F(6);
                c.dist[5] = F(7);
            } else {
                // The rational denominator has no tier; spirula fits it.
                if (approximated) *approximated = true;
            }
            break;
        case kSimpleRadialFisheye:
            c.fx = c.fy = p[0];
            c.cx = p[1];
            c.cy = p[2];
            c.model = kMFisheye;
            c.tier = kTierOpenCV;
            c.dist[0] = F(3);
            break;
        case kRadialFisheye:
            c.fx = p[0];
            c.fy = p[1];
            c.cx = p[2];
            c.cy = p[3];
            c.model = kMFisheye;
            c.tier = kTierOpenCV;
            c.dist[0] = F(4);
            break;
        case kThinPrismFisheye:
            c.fx = p[0];
            c.fy = p[1];
            c.cx = p[2];
            c.cy = p[3];
            c.model = kMFisheye;
            c.tier = kTierThinPrism;
            c.dist[0] = F(4);
            c.dist[1] = F(5);
            c.dist[2] = F(8);
            c.dist[3] = F(9);
            c.dist[4] = F(6);
            c.dist[5] = F(7);
            c.dist[6] = F(10);
            c.dist[7] = F(11);
            break;
        case kFov:
        default:
            // spirula fits these (FOV is perspective at small omega); keep the
            // pinhole approximation and let the caller warn.
            c.fx = p[0];
            c.fy = p[1];
            c.cx = p[2];
            c.cy = p[3];
            if (approximated) *approximated = true;
            break;
    }
    c.tier = distortion_demote(c.tier, c.dist);
}

// A camera record and its pose. R rows are the CV camera axes in world space.
struct CamView {
    Camera cam;
    double R[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    double t[3] = {0, 0, 0};   // camera centre
    double cos_max = -2.0;     // cone pre-test for a pinhole; -2 disables

    void finish();
};

inline void CamView::finish() {
    cos_max = -2.0;
    if (cam.model == kMPinhole && cam.fx > 0 && cam.fy > 0) {
        double r2 = 0;
        for (int c = 0; c < 4; c++) {
            const double u = ((c & 1 ? cam.width : 0) - cam.cx) / cam.fx;
            const double v = ((c & 2 ? cam.height : 0) - cam.cy) / cam.fy;
            r2 = std::max(r2, u * u + v * v);
        }
        const double r = std::sqrt(r2) * 1.15;
        cos_max = 1.0 / std::sqrt(1.0 + r * r);
    }
}

// The ray from the camera centre through `p`, in camera coordinates.
inline void world_to_camera_ray(const CamView& v, const double p[3], double ray[3]) {
    const double d[3] = {p[0] - v.t[0], p[1] - v.t[1], p[2] - v.t[2]};
    for (int r = 0; r < 3; r++)
        ray[r] = v.R[r * 3] * d[0] + v.R[r * 3 + 1] * d[1] + v.R[r * 3 + 2] * d[2];
}

// spirula's frame_sees: cone pre-test, then ray_in_frame, with depth.
inline bool frame_sees(const CamView& v, const double p[3], double* pixel = nullptr,
                       double* depth = nullptr) {
    double ray[3];
    world_to_camera_ray(v, p, ray);
    const double len = std::sqrt(ray[0] * ray[0] + ray[1] * ray[1] + ray[2] * ray[2]);
    if (!(len > 1e-12)) return false;
    if (v.cos_max > -1.5 && ray[2] / len < v.cos_max) return false;
    double px[2];
    if (depth) *depth = len;
    return ray_in_frame(v.cam, ray, pixel ? pixel : px);
}

}  // namespace part
