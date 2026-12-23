#pragma once

#include "Common.h"
#include "core/cuda_safe_format.hpp"

#include <cooperative_groups.h>
#include <cooperative_groups/reduce.h>

namespace gsplat_lfs {

    namespace cg = cooperative_groups;

    ///////////////////////////////
    // Reduce
    ///////////////////////////////

    template <uint32_t DIM, class WarpT>
    inline __device__ void warpSum(float* val, WarpT& warp) {
#pragma unroll
        for (uint32_t i = 0; i < DIM; i++) {
            val[i] = cg::reduce(warp, val[i], cg::plus<float>());
        }
    }

    template <class WarpT>
    inline __device__ void warpSum(float& val, WarpT& warp) {
        val = cg::reduce(warp, val, cg::plus<float>());
    }

    template <class WarpT>
    inline __device__ void warpSum(vec4& val, WarpT& warp) {
        val.x = cg::reduce(warp, val.x, cg::plus<float>());
        val.y = cg::reduce(warp, val.y, cg::plus<float>());
        val.z = cg::reduce(warp, val.z, cg::plus<float>());
        val.w = cg::reduce(warp, val.w, cg::plus<float>());
    }

    template <class WarpT>
    inline __device__ void warpSum(vec3& val, WarpT& warp) {
        val.x = cg::reduce(warp, val.x, cg::plus<float>());
        val.y = cg::reduce(warp, val.y, cg::plus<float>());
        val.z = cg::reduce(warp, val.z, cg::plus<float>());
    }

    template <class WarpT>
    inline __device__ void warpSum(vec2& val, WarpT& warp) {
        val.x = cg::reduce(warp, val.x, cg::plus<float>());
        val.y = cg::reduce(warp, val.y, cg::plus<float>());
    }

    template <class WarpT>
    inline __device__ void warpSum(mat4& val, WarpT& warp) {
        warpSum(val[0], warp);
        warpSum(val[1], warp);
        warpSum(val[2], warp);
        warpSum(val[3], warp);
    }

    template <class WarpT>
    inline __device__ void warpSum(mat3& val, WarpT& warp) {
        warpSum(val[0], warp);
        warpSum(val[1], warp);
        warpSum(val[2], warp);
    }

    template <class WarpT>
    inline __device__ void warpSum(mat2& val, WarpT& warp) {
        warpSum(val[0], warp);
        warpSum(val[1], warp);
    }

    template <class WarpT>
    inline __device__ void warpMax(float& val, WarpT& warp) {
        val = cg::reduce(warp, val, cg::greater<float>());
    }

    inline __device__ float activated_opacity(const float raw) {
        return 1.0f / (1.0f + expf(-raw));
    }

    inline __device__ vec3 activated_scale(const vec3 raw) {
        return vec3(expf(raw.x), expf(raw.y), expf(raw.z));
    }

    // The mip filter's low-pass: every squared scale grows by the world variance sigma2 of the camera and splat.
    inline __device__ vec3 dilated_scale(const vec3 scale, const float sigma2) {
        return glm::sqrt(scale * scale + sigma2);
    }

    inline __device__ mat3 inverse_scale_matrix(const vec3 scale) {
        // Keep expf/sqrtf + rcp separate (via fmaxf(..., 0.f)) so --use_fast_math never
        // contracts 1/expf(x) -> expf(-x) or 1/sqrtf(x) -> rsqrtf(x) inconsistently across kernels.
        return mat3(1.0f / fmaxf(scale[0], 0.f), 0.f, 0.f,
                    0.f, 1.0f / fmaxf(scale[1], 0.f), 0.f,
                    0.f, 0.f, 1.0f / fmaxf(scale[2], 0.f));
    }

    inline __device__ int32_t chw_pix(const uint32_t channel,
                                      const int32_t pix_id,
                                      const uint32_t image_height,
                                      const uint32_t image_width) {
        return static_cast<int32_t>(channel * image_height * image_width) + pix_id;
    }

    ///////////////////////////////
    // Quaternion
    ///////////////////////////////

    inline __device__ mat3 quat_to_rotmat(const vec4 quat) {
        float w = quat[0], x = quat[1], y = quat[2], z = quat[3];
        // normalize
        float inv_norm = rsqrt(x * x + y * y + z * z + w * w);
        x *= inv_norm;
        y *= inv_norm;
        z *= inv_norm;
        w *= inv_norm;
        float x2 = x * x, y2 = y * y, z2 = z * z;
        float xy = x * y, xz = x * z, yz = y * z;
        float wx = w * x, wy = w * y, wz = w * z;
        return mat3(
            (1.f - 2.f * (y2 + z2)),
            (2.f * (xy + wz)),
            (2.f * (xz - wy)), // 1st col
            (2.f * (xy - wz)),
            (1.f - 2.f * (x2 + z2)),
            (2.f * (yz + wx)), // 2nd col
            (2.f * (xz + wy)),
            (2.f * (yz - wx)),
            (1.f - 2.f * (x2 + y2)) // 3rd col
        );
    }

    inline __device__ void
    quat_to_rotmat_vjp(const vec4 quat, const mat3 v_R, vec4& v_quat) {
        float w = quat[0], x = quat[1], y = quat[2], z = quat[3];
        // normalize
        float inv_norm = rsqrt(x * x + y * y + z * z + w * w);
        x *= inv_norm;
        y *= inv_norm;
        z *= inv_norm;
        w *= inv_norm;
        vec4 v_quat_n = vec4(
            2.f * (x * (v_R[1][2] - v_R[2][1]) + y * (v_R[2][0] - v_R[0][2]) +
                   z * (v_R[0][1] - v_R[1][0])),
            2.f *
                (-2.f * x * (v_R[1][1] + v_R[2][2]) + y * (v_R[0][1] + v_R[1][0]) +
                 z * (v_R[0][2] + v_R[2][0]) + w * (v_R[1][2] - v_R[2][1])),
            2.f * (x * (v_R[0][1] + v_R[1][0]) - 2.f * y * (v_R[0][0] + v_R[2][2]) +
                   z * (v_R[1][2] + v_R[2][1]) + w * (v_R[2][0] - v_R[0][2])),
            2.f * (x * (v_R[0][2] + v_R[2][0]) + y * (v_R[1][2] + v_R[2][1]) -
                   2.f * z * (v_R[0][0] + v_R[1][1]) + w * (v_R[0][1] - v_R[1][0])));

        vec4 quat_n = vec4(w, x, y, z);
        v_quat += (v_quat_n - glm::dot(v_quat_n, quat_n) * quat_n) * inv_norm;
    }

    inline __device__ void quat_scale_to_preci_half_vjp(
        // fwd inputs
        const vec4 quat,
        const vec3 scale,
        // precompute
        const mat3 R,
        // grad outputs
        const mat3 v_M, // M is perci_half
        // grad inputs
        vec4& v_quat,
        vec3& v_scale) {
        float w = quat[0], x = quat[1], y = quat[2], z = quat[3];
        float sx = 1.0f / fmaxf(scale[0], 1e-12f);
        float sy = 1.0f / fmaxf(scale[1], 1e-12f);
        float sz = 1.0f / fmaxf(scale[2], 1e-12f);

        // M = R * S
        mat3 S = mat3(sx, 0.f, 0.f, 0.f, sy, 0.f, 0.f, 0.f, sz);
        mat3 v_R = v_M * S;

        // grad for (quat, scale) from preci
        quat_to_rotmat_vjp(quat, v_R, v_quat);

        v_scale[0] +=
            -sx * sx *
            (R[0][0] * v_M[0][0] + R[0][1] * v_M[0][1] + R[0][2] * v_M[0][2]);
        v_scale[1] +=
            -sy * sy *
            (R[1][0] * v_M[1][0] + R[1][1] * v_M[1][1] + R[1][2] * v_M[1][2]);
        v_scale[2] +=
            -sz * sz *
            (R[2][0] * v_M[2][0] + R[2][1] * v_M[2][1] + R[2][2] * v_M[2][2]);
    }

    ///////////////////////////////
    // Misc
    ///////////////////////////////

    inline __device__ void
    inverse_vjp(const mat2 Minv, const mat2 v_Minv, mat2& v_M) {
        // P = M^-1
        // df/dM = -P * df/dP * P
        v_M += -Minv * v_Minv * Minv;
    }

    inline __device__ float
    add_blur(const float eps2d, mat2& covar, float& compensation) {
        float det_orig = covar[0][0] * covar[1][1] - covar[0][1] * covar[1][0];
        covar[0][0] += eps2d;
        covar[1][1] += eps2d;
        float det_blur = covar[0][0] * covar[1][1] - covar[0][1] * covar[1][0];
        compensation = sqrt(max(0.f, det_orig / det_blur));
        return det_blur;
    }

    inline __device__ vec3 safe_normalize(vec3 v) {
        const float l = v.x * v.x + v.y * v.y + v.z * v.z;
        if (l > 0.0f && isfinite(l)) {
            return v * rsqrtf(l);
        }
        if (l > 0.0f && isfinite(v.x) && isfinite(v.y) && isfinite(v.z)) {
            // Exact power-of-two rescaling (2^-66): immune to --use_fast_math FTZ on 1/m when m > 2^126.
            constexpr float kScaleDown = 1.35525272e-20f;
            const vec3 s = v * kScaleDown;
            return s * rsqrtf(s.x * s.x + s.y * s.y + s.z * s.z);
        }
        return vec3{0.0f, 0.0f, 0.0f};
    }

    inline __device__ vec3 safe_normalize_bw(const vec3& v, const vec3& d_out) {
        const float l = v.x * v.x + v.y * v.y + v.z * v.z;
        if (l > 0.0f && isfinite(l)) {
            const float il = rsqrtf(l);
            const vec3 v_n = v * il;
            return il * (d_out - glm::dot(d_out, v_n) * v_n);
        }
        if (l > 0.0f && isfinite(v.x) && isfinite(v.y) && isfinite(v.z)) {
            constexpr float kScaleDown = 1.35525272e-20f;
            const vec3 s = v * kScaleDown;
            const float inv_s = rsqrtf(s.x * s.x + s.y * s.y + s.z * s.z);
            const vec3 v_n = s * inv_s;
            const float inv_len = inv_s * kScaleDown;
            return inv_len * (d_out - glm::dot(d_out, v_n) * v_n);
        }
        return (l == 0.0f) ? d_out : vec3{0.0f, 0.0f, 0.0f};
    }

    inline __device__ __forceinline__ vec3 safe_normalize_bw_precomp(
        const vec3& v_n, const float inv_len, const vec3& d_out) {
        return inv_len > 0.0f
                   ? inv_len * (d_out - glm::dot(d_out, v_n) * v_n)
                   : d_out;
    }

    // Evaluates ray-Gaussian log-density exponent `power` and per-pixel closest-approach depth.
    inline __device__ __forceinline__ void ray_gaussian_eval(
        const vec3 gro,
        const vec3 grd,
        const float depth_scale,
        vec3& grd_n,
        vec3& gcrod,
        float& inv_grd_len,
        float& t_hit,
        float& depth,
        float& power) {
        const float l2 = grd.x * grd.x + grd.y * grd.y + grd.z * grd.z;
        if (l2 > 0.0f && isfinite(l2)) {
            inv_grd_len = rsqrtf(l2);
            grd_n = grd * inv_grd_len;
        } else if (l2 > 0.0f && isfinite(grd.x) && isfinite(grd.y) && isfinite(grd.z)) {
            constexpr float kScaleDown = 1.35525272e-20f;
            const vec3 gs = grd * kScaleDown;
            const float inv_s = rsqrtf(gs.x * gs.x + gs.y * gs.y + gs.z * gs.z);
            grd_n = gs * inv_s;
            inv_grd_len = inv_s * kScaleDown;
        } else {
            inv_grd_len = 0.0f;
            grd_n = vec3{0.0f, 0.0f, 0.0f};
            gcrod = vec3{0.0f, 0.0f, 0.0f};
            t_hit = 0.0f;
            depth = 0.0f;
            power = (l2 == 0.0f) ? 0.0f : -INFINITY;
            return;
        }
        t_hit = -glm::dot(grd_n, gro) * inv_grd_len;
        depth = t_hit > 0.0f ? t_hit * depth_scale : 0.0f;
        gcrod = glm::cross(grd_n, gro);
        power = -0.5f * glm::dot(gcrod, gcrod);
    }

    // Evaluates only ray-Gaussian Mahalanobis squared distance and normalized direction;
    // defers t_hit/depth projection until after opacity culling.
    inline __device__ __forceinline__ void ray_gaussian_power(
        const vec3 gro,
        const vec3 grd,
        vec3& grd_n,
        vec3& gcrod,
        float& inv_grd_len,
        float& grayDist) {
        const float l2 = grd.x * grd.x + grd.y * grd.y + grd.z * grd.z;
        if (l2 > 0.0f && isfinite(l2)) {
            inv_grd_len = rsqrtf(l2);
            grd_n = grd * inv_grd_len;
        } else if (l2 > 0.0f && isfinite(grd.x) && isfinite(grd.y) && isfinite(grd.z)) {
            constexpr float kScaleDown = 1.35525272e-20f;
            const vec3 gs = grd * kScaleDown;
            const float inv_s = rsqrtf(gs.x * gs.x + gs.y * gs.y + gs.z * gs.z);
            grd_n = gs * inv_s;
            inv_grd_len = inv_s * kScaleDown;
        } else {
            inv_grd_len = 0.0f;
            grd_n = vec3{0.0f, 0.0f, 0.0f};
            gcrod = vec3{0.0f, 0.0f, 0.0f};
            grayDist = (l2 == 0.0f) ? 0.0f : INFINITY;
            return;
        }
        gcrod = glm::cross(grd_n, gro);
        grayDist = glm::dot(gcrod, gcrod);
    }

    // Accumulates gradients from per-pixel ray-Gaussian depth into local origin/direction vectors.
    inline __device__ __forceinline__ void ray_gaussian_depth_vjp(
        const vec3 gro,
        const vec3 grd_n,
        const float inv_grd_len,
        const float t_hit,
        const float depth_scale,
        const float v_depth,
        vec3& v_gro,
        vec3& v_grd) {
        if (v_depth != 0.0f && t_hit > 0.0f && inv_grd_len > 0.0f) {
            const float k = -v_depth * depth_scale * inv_grd_len;
            v_gro += k * grd_n;
            v_grd += k * (gro * inv_grd_len + (2.0f * t_hit) * grd_n);
        }
    }

    inline __device__ float3 load_float3(const float* p) {
        return *reinterpret_cast<const float3*>(p);
    }

    inline __device__ float4 load_float4(const float* p) {
        return *reinterpret_cast<const float4*>(p);
    }

    // MaxDynamicSharedMemorySize is a ceiling: set it once per kernel
    // instantiation when a launch needs more than the last recorded size.
    // Failure throws so the caller cannot silently skip rendering.
    template <typename Kernel>
    inline void set_kernel_max_dynamic_smem(Kernel kernel, const int smem, const char* what) {
        static int max_set = 0;
        if (smem <= max_set) {
            return;
        }
        const auto err = cudaFuncSetAttribute(
            kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
        geosun::splat::core::ensure_cuda_success(
            err,
            "cudaFuncSetAttribute(dynamic shared memory)",
            geosun::splat::core::detail::format_cuda_safe("{} requested_bytes={}", what, smem),
            LFS_SOURCE_SITE_CURRENT());
        max_set = smem;
    }

    // Covariance-direct ellipse band cache for x^T M^-1 x <= 1 where M = [[s_xx, s_xy], [s_xy, s_yy]].
    // Avoids determinant cancellation in inverse-covariance conics on extreme-aspect needle splats.
    struct EllipseBandCache {
        float hx = 0.f;      // sqrt(s_xx)
        float hy = 0.f;      // sqrt(s_yy)
        float ym = 0.f;      // y of rightmost point = clamp(s_xy / sqrt(s_xx), -hy, hy)
        float inv_syy = 0.f; // 1 / s_yy
        float slope = 0.f;   // s_xy / s_yy
        float w2 = 0.f;      // max(s_xx - s_xy * slope, 0)

        __device__ __forceinline__ bool init_cov(const float s_xx, const float s_xy, const float s_yy) {
            if (!(s_xx > 0.f && s_yy > 0.f && isfinite(s_xx) && isfinite(s_xy) && isfinite(s_yy))) {
                return false;
            }
            hx = sqrtf(s_xx);
            hy = sqrtf(s_yy);
            ym = fminf(fmaxf(s_xy * rsqrtf(s_xx), -hy), hy);
            inv_syy = 1.0f / s_yy;
            slope = s_xy * inv_syy;
            w2 = fmaxf(s_xx - s_xy * slope, 0.0f);
            return true;
        }
    };

    // The x-interval [lo, hi] that x^T M^-1 x <= 1 covers within the band y in [y0, y1]
    // (offsets from the ellipse centre), or false when the band misses the ellipse.
    __device__ __forceinline__ bool ellipse_band_span_cached(
        const EllipseBandCache& ec, const float y0, const float y1, float& lo, float& hi) {
        if (y1 < -ec.hy || y0 > ec.hy) {
            return false;
        }
        const float v_hi = fminf(fmaxf(fminf(fmaxf(ec.ym, y0), y1), -ec.hy), ec.hy);
        const float v_lo = fminf(fmaxf(fminf(fmaxf(-ec.ym, y0), y1), -ec.hy), ec.hy);
        hi = ec.slope * v_hi + sqrtf(fmaxf(ec.w2 * (1.0f - v_hi * v_hi * ec.inv_syy), 0.0f));
        lo = ec.slope * v_lo - sqrtf(fmaxf(ec.w2 * (1.0f - v_lo * v_lo * ec.inv_syy), 0.0f));
        return true;
    }

    __device__ __forceinline__ bool ellipse_overlaps_rect_cov(
        const EllipseBandCache& ec,
        const float x0, const float x1, const float y0, const float y1) {
        float lo = 0.f, hi = 0.f;
        if (!ellipse_band_span_cached(ec, y0, y1, lo, hi)) {
            return false;
        }
        return hi >= x0 && lo <= x1;
    }

    // Whether projected element g's footprint ellipse may touch the square of side
    // `size` at pixel (x0, y0). Forward and backward cull sub-tiles with this one test
    // so they drop the same splats.
    __device__ __forceinline__ bool footprint_overlaps_square(
        const float* __restrict__ means2d, const float* __restrict__ conics,
        const int32_t* __restrict__ /*radii*/, const int32_t g,
        const float x0, const float y0, const float size) {
        EllipseBandCache ec;
        if (!ec.init_cov(conics[g * 3], conics[g * 3 + 1], conics[g * 3 + 2])) {
            return true;
        }
        const float dx = x0 - means2d[g * 2];
        const float dy = y0 - means2d[g * 2 + 1];
        return ellipse_overlaps_rect_cov(ec, dx, dx + size, dy, dy + size);
    }

} // namespace gsplat_lfs