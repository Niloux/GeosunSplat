/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include <cooperative_groups.h>
#include <cstdint>
#include <cub/cub.cuh>
#include <cuda_runtime.h>
#include <new>
#include <stdexcept>

#include "Cameras.cuh"
#include "Common.h"
#include "Ops.h"
#include "Projection.h"
#include "Utils.cuh"

namespace gsplat_lfs {

    namespace cg = cooperative_groups;

    // Pixels per world unit along two directions perpendicular to the view ray through the splat centre, from the
    // camera model's own projection: forward differences with a step of 1e-3 of the distance. Zero if a point fails.
    template <class CameraModel, bool kRollingShutter>
    inline __device__ glm::fmat2 view_plane_jacobian(
        CameraModel const& camera_model, FastRollingShutter const& frs_params, const float margin,
        const glm::fvec3& mean, const glm::fvec3& mean_c, const glm::fmat3& R_mid,
        const glm::fvec2* precomputed_p0 = nullptr) {
        const float dist2 = glm::dot(mean_c, mean_c);
        const float inv_dist = rsqrtf(dist2);
        const float dist = dist2 * inv_dist;
        const glm::fvec3 dir = mean_c * inv_dist;
        const glm::fvec3 u_raw = glm::cross(dir, fabsf(dir.x) < 0.9f ? glm::fvec3(1.f, 0.f, 0.f) : glm::fvec3(0.f, 1.f, 0.f));
        const glm::fvec3 u_c = u_raw * rsqrtf(glm::dot(u_raw, u_raw));
        const glm::fvec3 v_c = glm::cross(dir, u_c);
        const float h = 1e-3f * dist;
        const glm::fvec3 cam_u = mean_c + h * u_c;
        const glm::fvec3 cam_v = mean_c + h * v_c;
        if constexpr (!kRollingShutter) {
            glm::fvec2 p0_pt{};
            if (precomputed_p0 != nullptr) {
                p0_pt = *precomputed_p0;
            } else {
                const auto p0 = camera_model.camera_ray_to_image_point(mean_c, margin);
                if (!p0.valid_flag)
                    return glm::fmat2(0.f);
                p0_pt = p0.imagePoint;
            }
            const auto pu = camera_model.camera_ray_to_image_point(cam_u, margin);
            const auto pv = camera_model.camera_ray_to_image_point(cam_v, margin);
            if (!pu.valid_flag || !pv.valid_flag)
                return glm::fmat2(0.f);
            const glm::fvec2 du = camera_image_diff(camera_model, pu.imagePoint, p0_pt);
            const glm::fvec2 dv = camera_image_diff(camera_model, pv.imagePoint, p0_pt);
            if (is_equirectangular_polar_jump(camera_model, du) || is_equirectangular_polar_jump(camera_model, dv))
                return glm::fmat2(0.f);
            return glm::fmat2(du / h, dv / h);
        } else {
            glm::fvec2 p0_pt{};
            if (precomputed_p0 != nullptr) {
                p0_pt = *precomputed_p0;
            } else {
                const auto p0 = camera_model.template world_point_to_image_point_shutter_pose_fast<>(
                    mean, frs_params, margin, &mean_c, 0.5f);
                if (!p0.valid_flag)
                    return glm::fmat2(0.f);
                p0_pt = p0.imagePoint;
            }
            const glm::fmat3 R_mid_t = glm::transpose(R_mid);
            glm::fvec2 dp[2];
#pragma unroll 1
            for (int k = 0; k < 2; ++k) {
                const glm::fvec3 axis_c = (k == 0) ? u_c : v_c;
                const glm::fvec3 cam_k = (k == 0) ? cam_u : cam_v;
                const auto pk = camera_model.template world_point_to_image_point_shutter_pose_fast<>(
                    mean + h * (R_mid_t * axis_c), frs_params, margin, &cam_k, 0.5f);
                if (!pk.valid_flag)
                    return glm::fmat2(0.f);
                const glm::fvec2 dk = camera_image_diff(camera_model, pk.imagePoint, p0_pt);
                if (is_equirectangular_polar_jump(camera_model, dk))
                    return glm::fmat2(0.f);
                dp[k] = dk / h;
            }
            return glm::fmat2(dp[0], dp[1]);
        }
    }

    // sqrt(N(s) / N(s')): N is the determinant of the splat's covariance marginalised perpendicular to the view
    // direction d (splat frame), so the factor keeps the splat's integrated contribution when every squared scale
    // grows by sigma2. Written without divisions so needle-thin splats stay finite.
    inline __device__ float mip_compensation(const vec3 scale, const vec4 quat, const vec3 view_dir, const float sigma2) {
        const vec3 d = glm::transpose(quat_to_rotmat(quat)) * view_dir;
        const vec3 a = scale * scale;
        const vec3 b = a + sigma2;
        const float n = d.x * d.x * a.y * a.z + d.y * d.y * a.x * a.z + d.z * d.z * a.x * a.y;
        const float n_dilated = d.x * d.x * b.y * b.z + d.y * d.y * b.x * b.z + d.z * d.z * b.x * b.y;
        return n_dilated > 0.f ? sqrtf(n / n_dilated) : 1.f;
    }

    enum class UtCameraTag {
        PERFECT_PINHOLE,
        OPENCV_PINHOLE,
        FISHEYE,
        EQUIRECTANGULAR,
        THIN_PRISM_FISHEYE
    };

    template <UtCameraTag kCamTag>
    struct UtCameraModelSelector;
    template <>
    struct UtCameraModelSelector<UtCameraTag::PERFECT_PINHOLE> {
        using Type = PerfectPinholeCameraModel;
    };
    template <>
    struct UtCameraModelSelector<UtCameraTag::OPENCV_PINHOLE> {
        using Type = OpenCVPinholeCameraModel<>;
    };
    template <>
    struct UtCameraModelSelector<UtCameraTag::FISHEYE> {
        using Type = OpenCVFisheyeCameraModel<>;
    };
    template <>
    struct UtCameraModelSelector<UtCameraTag::EQUIRECTANGULAR> {
        using Type = EquirectangularCameraModel;
    };
    template <>
    struct UtCameraModelSelector<UtCameraTag::THIN_PRISM_FISHEYE> {
        using Type = ThinPrismFisheyeCameraModel<>;
    };

    // Exact near-tip projective footprint dilation for unfiltered 3DGUT:
    // for a splat with depth-axis spread rho = extend * sigma_d / depth, the near tip
    // sits at depth * (1 - rho), dilating linear image-plane extent by 1 / (1 - rho)
    // (variance by 1 / (1 - rho)^2) relative to local UT linearization. Clamped at
    // kMaxRho = 0.65 (max 8.49x variance / 2.91x radius including 1.04x base margin)
    // to bound tile fan-out for camera-straddling splats.
    __device__ __forceinline__ float unfiltered_ut_rel_scale(const float rho) {
        constexpr float kBaseRelScale = 1.04f;
        constexpr float kMaxRho = 0.65f;
        const float r = fminf(fmaxf(rho, 0.0f), kMaxRho);
        const float inv = 1.0f / (1.0f - r);
        return kBaseRelScale * inv * inv;
    }

    // Compute conservative tight fisheye cone angle (radians) from the active tile mask radius
    // and this chunk's maximum Gaussian scale. Kept __noinline__ so its polynomial arrays and
    // trig calls never inflate projection_ut_3dgs_fused_kernel's register/stack footprint.
    template <bool kRollingShutter>
    __device__ __noinline__ float compute_fisheye_active_cone_angle(
        const float active_r_px,
        const float chunk_max_log_scale,
        const float d_min,
        const float max_ang,
        const vec2 focal_length,
        const float k1,
        const float k2,
        const float k3,
        const float k4,
        const float ut_alpha,
        const float ut_beta,
        const float ut_kappa,
        const float half_rot,
        const float trans_total,
        const float trans_err,
        const uint32_t image_width,
        const uint32_t image_height,
        const ShutterType rs_type) {
        if (!(active_r_px > 0.0f && isfinite(active_r_px) &&
              isfinite(chunk_max_log_scale) && chunk_max_log_scale < 40.0f &&
              max_ang > 0.0f && max_ang < 3.0f)) {
            return max_ang;
        }
        const float chunk_max_scale = expf(chunk_max_log_scale);
        const float min_focal = fminf(focal_length.x, focal_length.y);
        const float max_focal = fmaxf(focal_length.x, focal_length.y);
        const float ut_sf_sq = ut_alpha * ut_alpha * (3.0f + ut_kappa);
        if (!(isfinite(chunk_max_scale) && chunk_max_scale >= 0.0f &&
              min_focal > 0.0f && isfinite(max_focal) && ut_sf_sq > 1e-8f)) {
            return max_ang;
        }

        const float ut_sf = sqrtf(ut_sf_sq);
        const float d_lo = d_min - (kRollingShutter ? trans_err : 0.0f);
        const float sigma_r = ut_sf * chunk_max_scale;
        const float d_sigma_min = d_lo - sigma_r;
        if (!(d_lo > 2.0f * sigma_r + 1e-4f) ||
            (kRollingShutter && !(trans_total < 0.2f * d_sigma_min))) {
            return max_ang;
        }

        const std::array<float, 5> f_poly = {1.f, k1, k2, k3, k4};
        const std::array<float, 5> df_poly = {1.f, 3.f * k1, 5.f * k2, 7.f * k3, 9.f * k4};
        const float max_u = max_ang * max_ang;
        const float max_df =
            1.0f + max_u * (fmaxf(0.f, 3.f * k1) +
                            max_u * (fmaxf(0.f, 5.f * k2) +
                                     max_u * (fmaxf(0.f, 7.f * k3) +
                                              max_u * fmaxf(0.f, 9.f * k4))));
        const float max_norm_dist = eval_poly_odd_horner(f_poly, max_ang);
        const float sin_max = sinf(max_ang);
        if (!(isfinite(max_df) && max_df > 0.f &&
              isfinite(max_norm_dist) && max_norm_dist > 0.f && sin_max > 1e-3f)) {
            return max_ang;
        }

        const float l_sphere =
            (max_ang <= 1.5707963f)
                ? (1.5707964f * max_df)
                : fmaxf(1.5707964f * max_df, max_norm_dist / sin_max);
        const float max_d2f =
            max_ang * (6.f * fabsf(k1) +
                       max_u * (20.f * fabsf(k2) +
                                max_u * (42.f * fabsf(k3) +
                                         max_u * 72.f * fabsf(k4))));
        const float l2_sphere = max_d2f + 2.0f * l_sphere / fminf(1.0f, sin_max);
        const float max_focal_l = max_focal * l_sphere;
        const float max_focal_l2 = max_focal * (3.0f * l_sphere + l2_sphere);
        if (!(isfinite(max_focal_l) && max_focal_l > 0.f &&
              isfinite(max_focal_l2) && max_focal_l2 > 0.f)) {
            return max_ang;
        }

        const float ut_sum_w = 3.0f / ut_sf_sq;
        const float ut_sqrt_sum_w = sqrtf(ut_sum_w);
        const float ut_w_delta = fmaxf(0.f, ut_beta - ut_alpha * ut_alpha);

        const float sigma_ang = asinf(fminf(1.0f, sigma_r / d_lo));
        float d_px = max_focal_l * sigma_ang;
        const float r_ratio = chunk_max_scale / (d_lo - sigma_r);
        float mean_term = 1.5f * max_focal_l2 * r_ratio * r_ratio;

        if constexpr (kRollingShutter) {
            const bool along_x =
                (rs_type == ShutterType::ROLLING_LEFT_TO_RIGHT ||
                 rs_type == ShutterType::ROLLING_RIGHT_TO_LEFT);
            const uint32_t shutter_res = along_x ? image_width : image_height;
            if (shutter_res <= 1u) {
                return max_ang;
            }
            const float inv_shutter_res = 1.0f / static_cast<float>(shutter_res - 1u);
            // Every UT sigma point X_i^\pm lies at distance >= d_lo - sigma_r from C(t);
            // half_rot already includes rs_half_span >= 0.5, so 2 * half_rot >= frame rotation rate.
            const float ang_rate = 2.0f * half_rot + 1.01f * trans_total / d_sigma_min;
            const float L_t = max_focal_l * ang_rate * inv_shutter_res;
            if (!(L_t < 0.5f)) {
                return max_ang;
            }
            const float inv_1mL = 1.0f / (1.0f - L_t);
            d_px = (d_px + L_t) * inv_1mL;
            // Implicit differentiation of smooth fixed point p(X) = pi(X, t_smooth(p(X))):
            //   (I - J_t) p'' = pi_XX + 2 pi_Xt t' + pi_tt (t')^2
            // Both cross and pure-time 2nd derivatives are O(sigma_r^2) so ut_sf^2 cancels with 3w,
            // giving total smooth mean shift <= mean_term_static / (1 - L_t)^3, plus the discrete
            // floor()/ceil() scanline jump <= ut_sum_w * L_t / (1 - L_t).
            mean_term = mean_term * inv_1mL * inv_1mL * inv_1mL + ut_sum_w * L_t * inv_1mL;
        }

        const float cov_term = ut_sqrt_sum_w * d_px;
        // Match unfiltered_ut_rel_scale(rho_eff) conservatively: sigma_d <= chunk_max_scale,
        // eff_depth >= d_lo, extend <= 3.33, and unfiltered_ut_rel_scale is monotone in rho.
        const float chunk_rho = 3.33f * chunk_max_scale / fmaxf(d_lo, 1e-6f);
        const float max_extend_rel = 3.33f * sqrtf(unfiltered_ut_rel_scale(chunk_rho));
        const float pad_px =
            mean_term +
            max_extend_rel * sqrtf(cov_term * cov_term + ut_w_delta * mean_term * mean_term) +
            1.5f;
        const float r_cull_norm = (active_r_px + pad_px) / min_focal;
        if (!(r_cull_norm > 0.0f && r_cull_norm < max_norm_dist)) {
            return max_ang;
        }
        bool conv = false;
        const float theta_cull =
            geosun::splat::core::fisheye::eval_fisheye_inverse_bounded<8>(
                f_poly,
                df_poly,
                max_ang / max_norm_dist,
                max_ang,
                max_norm_dist,
                r_cull_norm,
                conv);
        return (conv && theta_cull > 0.0f && theta_cull < max_ang) ? theta_cull : max_ang;
    }

    template <UtCameraTag kCamTag, bool kRollingShutter, bool kRequireAllSigma, bool kCalcMip = false>
    __device__ __noinline__ bool chunk_aabb_is_culled(
        const float4 a0,
        const float4 a1,
        const glm::fmat3& R_mid,
        const glm::fvec3& cam_c,
        const float near_plane,
        const float far_plane,
        const vec2 focal_length,
        const vec2 principal_point,
        const uint32_t image_width,
        const uint32_t image_height,
        const float in_image_margin_factor,
        const float max_ang,
        const float half_rot,
        const float trans_total,
        const float trans_err,
        const float fisheye_min_cos_global,
        const float active_r_px,
        const float chunk_max_log_scale,
        const float k1,
        const float k2,
        const float k3,
        const float k4,
        const float ut_alpha,
        const float ut_beta,
        const float ut_kappa,
        const ShutterType rs_type,
        float* out_block_min_cos,
        float* out_block_min_d) {
        // Empty / all-non-finite block: every splat fails finite depth check.
        if (a0.x > a1.x || a0.y > a1.y || a0.z > a1.z) {
            return true;
        }
        const glm::fvec3 bmin(a0.x, a0.y, a0.z);
        const glm::fvec3 bmax(a1.x, a1.y, a1.z);
        const glm::fvec3 c_w = 0.5f * bmin + 0.5f * bmax;
        const glm::fvec3 h_w = 0.5f * bmax - 0.5f * bmin;
        if (!isfinite(c_w.x) || !isfinite(c_w.y) || !isfinite(c_w.z) ||
            !isfinite(h_w.x) || !isfinite(h_w.y) || !isfinite(h_w.z) ||
            h_w.x < 0.0f || h_w.y < 0.0f || h_w.z < 0.0f) {
            return false;
        }

        const glm::fvec3 d_w = c_w - cam_c;
        const glm::fvec3 c_c = R_mid * d_w;
        // GLM mat3 is column-major: R_mid[col] multiplies world axis `col`.
        const glm::fvec3 h_c_raw =
            glm::abs(R_mid[0]) * h_w.x +
            glm::abs(R_mid[1]) * h_w.y +
            glm::abs(R_mid[2]) * h_w.z;
        const float pos_mag =
            fabsf(c_c.x) + fabsf(c_c.y) + fabsf(c_c.z) +
            h_c_raw.x + h_c_raw.y + h_c_raw.z +
            fabsf(c_w.x) + fabsf(c_w.y) + fabsf(c_w.z) +
            fabsf(cam_c.x) + fabsf(cam_c.y) + fabsf(cam_c.z);
        const float eps_c = 1e-5f * fmaxf(1.0f, pos_mag);
        const glm::fvec3 h_c = h_c_raw + glm::fvec3(eps_c);
        if (!isfinite(c_c.x) || !isfinite(c_c.y) || !isfinite(c_c.z) ||
            !isfinite(h_c.x) || !isfinite(h_c.y) || !isfinite(h_c.z)) {
            return false;
        }

        constexpr bool kIsPinhole =
            (kCamTag == UtCameraTag::PERFECT_PINHOLE || kCamTag == UtCameraTag::OPENCV_PINHOLE);
        constexpr bool kIsFisheye =
            (kCamTag == UtCameraTag::FISHEYE || kCamTag == UtCameraTag::THIN_PRISM_FISHEYE);

        const float z_lo = c_c.z - h_c.z;
        const float z_hi = c_c.z + h_c.z;

        if constexpr (kIsPinhole) {
            if (z_hi < near_plane || z_lo > far_plane) {
                return true;
            }
            if constexpr (kRequireAllSigma && !kRollingShutter) {
                if (z_hi <= 0.0f) {
                    return true;
                }
            }
            if constexpr (kRequireAllSigma && !kRollingShutter && kCamTag == UtCameraTag::PERFECT_PINHOLE) {
                if (focal_length.x > 0.0f && focal_length.y > 0.0f) {
                    const float margin_x = static_cast<float>(image_width) * in_image_margin_factor;
                    const float margin_y = static_cast<float>(image_height) * in_image_margin_factor;
                    const float u_min = (-margin_x - principal_point.x) / focal_length.x;
                    const float u_max = (static_cast<float>(image_width) + margin_x - principal_point.x) / focal_length.x;
                    const float v_min = (-margin_y - principal_point.y) / focal_length.y;
                    const float v_max = (static_cast<float>(image_height) + margin_y - principal_point.y) / focal_length.y;
                    const float guard = 1e-4f * fmaxf(1.0f, z_hi);
                    if ((c_c.x - u_min * c_c.z) + (h_c.x + fabsf(u_min) * h_c.z) < -guard) {
                        return true;
                    }
                    if ((u_max * c_c.z - c_c.x) + (fabsf(u_max) * h_c.z + h_c.x) < -guard) {
                        return true;
                    }
                    if ((c_c.y - v_min * c_c.z) + (h_c.y + fabsf(v_min) * h_c.z) < -guard) {
                        return true;
                    }
                    if ((v_max * c_c.z - c_c.y) + (fabsf(v_max) * h_c.z + h_c.y) < -guard) {
                        return true;
                    }
                }
            }
            return false;
        } else {
            const float dx = fmaxf(0.0f, fabsf(c_c.x) - h_c.x);
            const float dy = fmaxf(0.0f, fabsf(c_c.y) - h_c.y);
            const float dz = fmaxf(0.0f, fabsf(c_c.z) - h_c.z);
            const float r_min = hypotf(dx, dy);
            const float d_min = hypotf(r_min, dz);
            const float fx = fabsf(c_c.x) + h_c.x;
            const float fy = fabsf(c_c.y) + h_c.y;
            const float fz = fabsf(c_c.z) + h_c.z;
            const float r_max = hypotf(fx, fy);
            const float d_max = hypotf(r_max, fz);
            if (!isfinite(d_min) || !isfinite(d_max)) {
                return false;
            }
            if (d_max < near_plane || d_min > far_plane) {
                return true;
            }

            if constexpr (kRequireAllSigma && kIsFisheye) {
                float eff_max_ang = max_ang;
                if constexpr (kCamTag == UtCameraTag::FISHEYE && !kCalcMip) {
                    if (active_r_px > 0.0f) {
                        eff_max_ang = compute_fisheye_active_cone_angle<kRollingShutter>(
                            active_r_px, chunk_max_log_scale, d_min, max_ang,
                            focal_length, k1, k2, k3, k4,
                            ut_alpha, ut_beta, ut_kappa,
                            half_rot, trans_total, trans_err,
                            image_width, image_height, rs_type);
                    }
                }
                float min_cos = fisheye_min_cos_global;
                if constexpr (kRollingShutter) {
                    if (!(d_min > trans_err)) {
                        return false;
                    }
                    const float disp_ang = asinf(fminf(1.0f, trans_err / d_min));
                    const float guard_ang = fminf(eff_max_ang + half_rot + disp_ang + 5e-3f, static_cast<float>(PI));
                    min_cos = (guard_ang >= static_cast<float>(PI) - 1e-6f) ? -2.0f : cosf(guard_ang);
                } else if (eff_max_ang < max_ang) {
                    const float guard_ang = fminf(eff_max_ang + 1e-3f, static_cast<float>(PI));
                    min_cos = (guard_ang >= static_cast<float>(PI) - 1e-6f) ? -2.0f : cosf(guard_ang);
                }
                if (out_block_min_cos != nullptr && min_cos > fisheye_min_cos_global) {
                    // Since every splat in this chunk has depth >= d_min and scale <= chunk_max_scale,
                    // min_cos is strictly conservative for every splat in the chunk!
                    *out_block_min_cos = min_cos;
                    if (out_block_min_d != nullptr) {
                        *out_block_min_d = 0.0f;
                    }
                }
                if (min_cos > -1.0f) {
                    if (z_hi < 0.0f) {
                        if (min_cos >= 0.0f) {
                            return true;
                        }
                        const float denom_hi = hypotf(r_max, z_hi);
                        if (isfinite(denom_hi) && z_hi < denom_hi * (min_cos - 1e-4f)) {
                            return true;
                        }
                    } else if (min_cos > 0.0f) {
                        const float denom_lo = hypotf(r_min, z_hi);
                        if (denom_lo > 0.0f && isfinite(denom_lo)) {
                            if (z_hi < denom_lo * (min_cos - 1e-4f)) {
                                return true;
                            }
                        } else if (denom_lo == 0.0f && z_hi <= 0.0f && near_plane > 0.0f) {
                            return true;
                        }
                    }
                }
            }
            return false;
        }
    }

    // Rolling-shutter UT paths and !kRequireAllSigma fallback paths need ~92-128 regs/thread;
    // capping them at 3 blocks/SM (80 regs/thread on 64K-reg SMs 8.0/8.6/8.9/12.0) forces heavy
    // hot-path local stack spills. Global-shutter kRequireAllSigma paths (including fisheye on
    // SM 8.6/8.9) fit in <=80 regs with zero hot-path spills, so keep 3 blocks/SM for occupancy.
    template <bool kRollingShutter, bool kRequireAllSigma>
    inline constexpr int kProjUtMinBlocksPerSm = (kRollingShutter || !kRequireAllSigma) ? 2 : 3;

    template <typename scalar_t, UtCameraTag kCamTag, bool kRollingShutter, bool kCullOnly,
              bool kCompact = false, bool kCalcMip = false, bool kRequireAllSigma = true,
              bool kUseTileMask = false>
    __global__ void __launch_bounds__(256, kProjUtMinBlocksPerSm<kRollingShutter, kRequireAllSigma>) projection_ut_3dgs_fused_kernel(
        const uint32_t C,
        const uint32_t N,
        const uint32_t count,
        const int32_t* __restrict__ vis_gids,  // [count] or nullptr for dense
        const scalar_t* __restrict__ means,     // [N, 3]
        const scalar_t* __restrict__ quats,     // [N, 4]
        const scalar_t* __restrict__ scales,    // [N, 3]
        const scalar_t* __restrict__ opacities, // [N] optional
        const scalar_t* __restrict__ viewmats0, // [C, 4, 4]
        const scalar_t* __restrict__ viewmats1, // [C, 4, 4] optional for rolling shutter
        const scalar_t* __restrict__ Ks,        // [C, 3, 3]
        const uint32_t image_width,
        const uint32_t image_height,
        const float eps2d,
        const float near_plane,
        const float far_plane,
        const float radius_clip,
        // uncented transform
        const UnscentedTransformParameters ut_params,
        const ShutterType rs_type,
        const scalar_t* __restrict__ radial_coeffs,     // [C, 6] or [C, 4] optional
        const scalar_t* __restrict__ tangential_coeffs, // [C, 2] optional
        const scalar_t* __restrict__ thin_prism_coeffs, // [C, 2] optional
        // outputs
        uint8_t* __restrict__ vis_mask,       // [count] when kCullOnly
        int32_t* __restrict__ radii,          // [C, N, 2] or [count, 2]
        scalar_t* __restrict__ means2d,       // [C, N, 2] or [count, 2]
        scalar_t* __restrict__ depths,        // [C, N] or [count]
        scalar_t* __restrict__ conics,        // [C, N, 3] or [count, 3]
        scalar_t* __restrict__ compensations, // [C, N] or [count] optional
        scalar_t* __restrict__ dilations,     // [C, N] or [count] optional: mip filter on, world variance added to s^2
        const uint32_t max_vis_cap = 0u,
        int32_t* __restrict__ vis_gids_out = nullptr,
        VisibleSplat* __restrict__ visible_splats_out = nullptr,
        uint32_t* __restrict__ d_nnz_out = nullptr,
        const float4* __restrict__ chunk_aabb = nullptr,
        uint32_t* __restrict__ d_culled_blocks_out = nullptr,
        const float precomputed_fisheye_max_angle = -1.0f,
        const uint32_t* __restrict__ tile_sub_masks = nullptr,
        const uint32_t tile_size = 0u,
        const uint32_t num_tiles_x = 0u,
        const uint32_t num_tiles_y = 0u,
        const float* __restrict__ chunk_max_log_scale = nullptr,
        const uint32_t* __restrict__ d_active_max_r_px_bits = nullptr,
        const float chunk_log_scale_offset = 0.0f
    ) {
        using CameraModelT = typename UtCameraModelSelector<kCamTag>::Type;

        const uint32_t cid = (kCompact || vis_gids != nullptr) ? 0u : blockIdx.y;
        const uint32_t out_idx = blockIdx.x * blockDim.x + threadIdx.x;

        __shared__ alignas(RollingShutterParameters) unsigned char s_rs_storage[sizeof(RollingShutterParameters)];
        __shared__ alignas(FastRollingShutter) unsigned char s_frs_storage[sizeof(FastRollingShutter)];
        __shared__ alignas(ShutterPose) unsigned char s_pose_storage[sizeof(ShutterPose)];
        __shared__ alignas(CameraModelT) unsigned char s_cam_storage[sizeof(CameraModelT)];
        __shared__ alignas(glm::fmat3) unsigned char s_R_mid_storage[sizeof(glm::fmat3)];
        __shared__ float s_tile_offset_x;
        __shared__ float s_tile_offset_y;
        __shared__ float s_fisheye_min_cos;
        __shared__ float s_rs_cull_min_d;
        __shared__ float3 s_cam_o;
        __shared__ bool s_use_global_gro;
        __shared__ bool s_block_culled;

        if (threadIdx.x == 0) {
            const float* const vm0 = viewmats0 + cid * 16;
            const float* const vm1 = (kRollingShutter && viewmats1 != nullptr) ? (viewmats1 + cid * 16) : nullptr;
            auto* const rs_ptr = new (s_rs_storage) RollingShutterParameters(vm0, vm1);
            if constexpr (kRollingShutter) {
                if (glm::dot(rs_ptr->q_start, rs_ptr->q_end) < 0.0f) {
                    rs_ptr->q_end = -rs_ptr->q_end;
                }
            }
            auto* const frs_ptr = new (s_frs_storage) FastRollingShutter();
            frs_ptr->init(*rs_ptr);
            const ShutterPose mid_pose = interpolate_shutter_pose_fast(vm1 != nullptr ? 0.5f : 0.0f, *frs_ptr);
            new (s_pose_storage) ShutterPose(mid_pose);
            const glm::fmat3 R_mid_local = glm::mat3_cast(mid_pose.q);
            new (s_R_mid_storage) glm::fmat3(R_mid_local);

            const vec2 focal_length = {Ks[cid * 9 + 0], Ks[cid * 9 + 4]};
            const vec2 principal_point = {Ks[cid * 9 + 2], Ks[cid * 9 + 5]};
            s_tile_offset_x = 0.f;
            s_tile_offset_y = 0.f;

            float max_ang = 0.0f;
            float half_rot = 0.0f;
            float trans_total = 0.0f;
            float trans_err = 0.0f;
            float k1 = 0.0f, k2 = 0.0f, k3 = 0.0f, k4 = 0.0f;
            s_rs_cull_min_d = 0.0f;
            if constexpr (kCamTag == UtCameraTag::FISHEYE || kCamTag == UtCameraTag::THIN_PRISM_FISHEYE) {
                if (radial_coeffs != nullptr) {
                    k1 = radial_coeffs[cid * 4 + 0];
                    k2 = radial_coeffs[cid * 4 + 1];
                    k3 = radial_coeffs[cid * 4 + 2];
                    k4 = radial_coeffs[cid * 4 + 3];
                }
                if (precomputed_fisheye_max_angle > 0.0f) {
                    max_ang = precomputed_fisheye_max_angle;
                } else {
                    const float max_diag_x = fmaxf(static_cast<float>(image_width) - principal_point.x, principal_point.x);
                    const float max_diag_y = fmaxf(static_cast<float>(image_height) - principal_point.y, principal_point.y);
                    const float max_r_px = sqrtf(max_diag_x * max_diag_x + max_diag_y * max_diag_y);
                    const float max_dist_r = fmaxf(max_r_px / focal_length.x, max_r_px / focal_length.y);
                    max_ang = compute_fisheye_max_angle(k1, k2, k3, k4, max_dist_r);
                }
                if constexpr (!kRollingShutter) {
                    const float guard_ang = fminf(max_ang + 1e-3f, static_cast<float>(PI));
                    s_fisheye_min_cos = (guard_ang >= static_cast<float>(PI) - 1e-6f) ? -2.0f : cosf(guard_ang);
                } else {
                    // Conservative angular bound from mid_pose to any valid shutter time t.
                    // shutter_relative_frame_time does not clamp to [0, 1], so points accepted inside the
                    // in_image_margin_factor band can reach |t - 0.5| <= 0.5 + margin * res / (res - 1).
                    const bool along_x =
                        (rs_type == ShutterType::ROLLING_LEFT_TO_RIGHT ||
                         rs_type == ShutterType::ROLLING_RIGHT_TO_LEFT);
                    const uint32_t shutter_res = along_x ? image_width : image_height;
                    const float margin_pos = fmaxf(0.0f, ut_params.in_image_margin_factor);
                    const float margin_t =
                        (shutter_res > 1u && margin_pos > 0.0f)
                            ? (margin_pos * static_cast<float>(shutter_res) /
                               static_cast<float>(shutter_res - 1u))
                            : margin_pos;
                    const float rs_half_span = 0.5f + margin_t;
                    const float cos_half = fminf(1.0f, fabsf(glm::dot(rs_ptr->q_start, rs_ptr->q_end)));
                    half_rot = 2.0f * rs_half_span * acosf(cos_half);
                    trans_total = glm::length(rs_ptr->c_end - rs_ptr->c_start);
                    trans_err = rs_half_span * trans_total + 1e-3f;
                    const float min_d = fmaxf(near_plane, 8.0f * trans_err);
                    s_rs_cull_min_d = min_d;
                    const float disp_ang = asinf(fminf(1.0f, trans_err / fmaxf(min_d, 1e-6f)));
                    const float guard_ang = fminf(max_ang + half_rot + disp_ang + 5e-3f, static_cast<float>(PI));
                    s_fisheye_min_cos = (guard_ang >= static_cast<float>(PI) - 1e-6f) ? -2.0f : cosf(guard_ang);
                }
            } else {
                s_fisheye_min_cos = -2.0f;
            }

            bool block_culled = false;
            if constexpr (kCompact) {
                if (chunk_aabb != nullptr) {
                    const float4 a0 = chunk_aabb[static_cast<size_t>(blockIdx.x) * 2u + 0u];
                    const float4 a1 = chunk_aabb[static_cast<size_t>(blockIdx.x) * 2u + 1u];
                    float active_r = 0.0f;
                    float chunk_max_ls = 100.0f;
                    if constexpr (kUseTileMask && !kCalcMip && kRequireAllSigma &&
                                  kCamTag == UtCameraTag::FISHEYE) {
                        if (d_active_max_r_px_bits != nullptr && chunk_max_log_scale != nullptr) {
                            active_r = __uint_as_float(__ldg(d_active_max_r_px_bits));
                            chunk_max_ls = chunk_max_log_scale[blockIdx.x] + chunk_log_scale_offset;
                        }
                    }
                    float block_min_cos = s_fisheye_min_cos;
                    float block_min_d = s_rs_cull_min_d;
                    block_culled = chunk_aabb_is_culled<kCamTag, kRollingShutter, kRequireAllSigma, kCalcMip>(
                        a0, a1, R_mid_local, mid_pose.c,
                        near_plane, far_plane,
                        focal_length, principal_point,
                        image_width, image_height,
                        ut_params.in_image_margin_factor,
                        max_ang, half_rot, trans_total, trans_err, s_fisheye_min_cos,
                        active_r, chunk_max_ls, k1, k2, k3, k4,
                        ut_params.alpha, ut_params.beta, ut_params.kappa, rs_type,
                        &block_min_cos, &block_min_d);
                    if (!block_culled) {
                        s_fisheye_min_cos = block_min_cos;
                        s_rs_cull_min_d = block_min_d;
                    }
                    if (block_culled && d_culled_blocks_out != nullptr) {
                        atomicAdd(d_culled_blocks_out, 1u);
                    }
                }
            }
            s_block_culled = block_culled;

            if (!block_culled) {
                if constexpr (kCamTag == UtCameraTag::PERFECT_PINHOLE) {
                    PerfectPinholeCameraModel::Parameters cm_params = {};
                    cm_params.resolution = {image_width, image_height};
                    cm_params.shutter_type = kRollingShutter ? rs_type : ShutterType::GLOBAL;
                    cm_params.principal_point = {principal_point.x, principal_point.y};
                    cm_params.focal_length = {focal_length.x, focal_length.y};
                    new (s_cam_storage) PerfectPinholeCameraModel(cm_params);
                } else if constexpr (kCamTag == UtCameraTag::OPENCV_PINHOLE) {
                    OpenCVPinholeCameraModel<>::Parameters cm_params = {};
                    cm_params.resolution = {image_width, image_height};
                    cm_params.shutter_type = kRollingShutter ? rs_type : ShutterType::GLOBAL;
                    cm_params.principal_point = {principal_point.x, principal_point.y};
                    cm_params.focal_length = {focal_length.x, focal_length.y};
                    if (radial_coeffs != nullptr) {
                        cm_params.radial_coeffs = make_array<float, 6>(radial_coeffs + cid * 6);
                    }
                    if (tangential_coeffs != nullptr) {
                        cm_params.tangential_coeffs = make_array<float, 2>(tangential_coeffs + cid * 2);
                    }
                    if (thin_prism_coeffs != nullptr) {
                        cm_params.thin_prism_coeffs = make_array<float, 4>(thin_prism_coeffs + cid * 4);
                    }
                    new (s_cam_storage) OpenCVPinholeCameraModel(cm_params);
                } else if constexpr (kCamTag == UtCameraTag::FISHEYE) {
                    OpenCVFisheyeCameraModel<>::Parameters cm_params = {};
                    cm_params.resolution = {image_width, image_height};
                    cm_params.shutter_type = kRollingShutter ? rs_type : ShutterType::GLOBAL;
                    cm_params.principal_point = {principal_point.x, principal_point.y};
                    cm_params.focal_length = {focal_length.x, focal_length.y};
                    if (radial_coeffs != nullptr) {
                        cm_params.radial_coeffs = make_array<float, 4>(radial_coeffs + cid * 4);
                    }
                    new (s_cam_storage) OpenCVFisheyeCameraModel(cm_params, 1e-6f, max_ang);
                } else if constexpr (kCamTag == UtCameraTag::EQUIRECTANGULAR) {
                    const uint32_t full_image_width = static_cast<uint32_t>(focal_length.x);
                    const uint32_t full_image_height = static_cast<uint32_t>(focal_length.y);
                    s_tile_offset_x = principal_point.x;
                    s_tile_offset_y = principal_point.y;
                    assert(full_image_width >= image_width && "full_image_width must be >= image_width");
                    assert(full_image_height >= image_height && "full_image_height must be >= image_height");
                    EquirectangularCameraModel::Parameters cm_params = {};
                    cm_params.resolution = {full_image_width, full_image_height};
                    cm_params.shutter_type = kRollingShutter ? rs_type : ShutterType::GLOBAL;
                    new (s_cam_storage) EquirectangularCameraModel(cm_params);
                } else {
                    ThinPrismFisheyeCameraModel<>::Parameters cm_params = {};
                    cm_params.resolution = {image_width, image_height};
                    cm_params.shutter_type = kRollingShutter ? rs_type : ShutterType::GLOBAL;
                    cm_params.principal_point = {principal_point.x, principal_point.y};
                    cm_params.focal_length = {focal_length.x, focal_length.y};
                    if (radial_coeffs != nullptr) {
                        cm_params.radial_coeffs = make_array<float, 4>(radial_coeffs + cid * 4);
                    }
                    if (thin_prism_coeffs != nullptr) {
                        cm_params.thin_prism_coeffs = make_array<float, 4>(thin_prism_coeffs + cid * 4);
                    }
                    new (s_cam_storage) ThinPrismFisheyeCameraModel(cm_params, 1e-6f, max_ang);
                }
                if constexpr (kCompact) {
                    if (!kRollingShutter && rs_type == ShutterType::GLOBAL && viewmats1 == nullptr) {
                        const vec3 org = mid_pose.c;
                        s_cam_o = make_float3(org.x, org.y, org.z);
                        s_use_global_gro = true;
                    } else {
                        s_cam_o = make_float3(0.f, 0.f, 0.f);
                        s_use_global_gro = false;
                    }
                }
            }
        }
        __syncthreads();

        if constexpr (kCompact) {
            if (s_block_culled) {
                return;
            }
        }

        if constexpr (!kCompact) {
            if (out_idx >= count) {
                return;
            }
        }
        const uint32_t gid = (!kCompact && vis_gids != nullptr) ? static_cast<uint32_t>(vis_gids[out_idx]) : out_idx;
        const uint32_t idx = (!kCompact && vis_gids != nullptr) ? out_idx : (cid * N + gid);
        auto write_culled = [&]() {
            if constexpr (kCompact) {
                return;
            } else if constexpr (kCullOnly) {
                vis_mask[idx] = 0u;
            } else {
                radii[idx * 2] = 0;
                radii[idx * 2 + 1] = 0;
            }
        };

        const auto& rs_params = *reinterpret_cast<const RollingShutterParameters*>(s_rs_storage);
        const auto& frs_params = *reinterpret_cast<const FastRollingShutter*>(s_frs_storage);
        const auto& shutter_pose = *reinterpret_cast<const ShutterPose*>(s_pose_storage);
        const auto& camera_model = *reinterpret_cast<const CameraModelT*>(s_cam_storage);
        const auto& R_mid = *reinterpret_cast<const glm::fmat3*>(s_R_mid_storage);

        constexpr bool kIsPinhole =
            (kCamTag == UtCameraTag::PERFECT_PINHOLE || kCamTag == UtCameraTag::OPENCV_PINHOLE);
        constexpr bool kIsFisheye =
            (kCamTag == UtCameraTag::FISHEYE || kCamTag == UtCameraTag::THIN_PRISM_FISHEYE);

        // Uninitialized by design; guaranteed written by project_one() before returning true.
        glm::fvec3 mean;
        vec3 mean_c;
        float cull_depth = 0.f;
        glm::fvec3 scale;
        glm::fquat quat;
        glm::fvec2 mean2d;
        float sigma2 = 0.f;
        float compensation = 1.f;
        float foot_xx = 0.f;
        float foot_xy = 0.f;
        float foot_yy = 0.f;
        float radius_x = 0.f;
        float radius_y = 0.f;
        float opac_act = 1.f;

        auto load_scale_and_quat = [&]() -> bool {
            const float qw = quats[gid * 4 + 0];
            const float qx = quats[gid * 4 + 1];
            const float qy = quats[gid * 4 + 2];
            const float qz = quats[gid * 4 + 3];
            // MRNF soft-deletes rows by zeroing rotation_raw; match compute_near_zero_rotation_mask (1e-8)
            // and reject non-finite quaternions before glm::normalize would map zero to identity.
            const float q_norm2 = qw * qw + qx * qx + qy * qy + qz * qz;
            if (!(q_norm2 >= 1e-8f) || !isfinite(q_norm2)) {
                return false;
            }
            const float q_inv_norm = rsqrtf(q_norm2);
            quat = glm::fquat{
                qw * q_inv_norm,
                qx * q_inv_norm,
                qy * q_inv_norm,
                qz * q_inv_norm}; // w,x,y,z quaternion
            // Direct 32-bit loads instead of glm::make_vec3 (NVCC lowers glm's memcpy to 12x LDG.E.U8).
            const size_t s_base = static_cast<size_t>(gid) * 3u;
            const glm::fvec3 scale_raw(scales[s_base + 0], scales[s_base + 1], scales[s_base + 2]);
            scale = glm::fvec3(expf(scale_raw.x), expf(scale_raw.y), expf(scale_raw.z));
            if (!isfinite(scale.x) || !isfinite(scale.y) || !isfinite(scale.z)) {
                return false;
            }
            if (!kCalcMip && !(scale.x > 0.f && scale.y > 0.f && scale.z > 0.f)) {
                return false;
            }
            return true;
        };

        auto project_one = [&]() -> bool {
            if (out_idx >= count) {
                return false;
            }
            // Mip compensation is always <= 1, so raw opacity below ALPHA_THRESHOLD (or NaN) can never survive.
            if (opacities != nullptr) {
                const float opac_raw = opacities[gid];
                // Reject raw logits strictly below kMinRawOpacityForAlphaThreshold (and NaN) before expf+rcp.
                if (!(opac_raw >= kMinRawOpacityForAlphaThreshold)) {
                    return false;
                }
                opac_act = activated_opacity(opac_raw);
                if (!(opac_act >= ALPHA_THRESHOLD) || !isfinite(opac_act)) {
                    return false;
                }
            }

            // transform Gaussian center to camera space before loading quats/scales
            const size_t m_base = static_cast<size_t>(gid) * 3u;
            mean = glm::fvec3(means[m_base + 0], means[m_base + 1], means[m_base + 2]);
            mean_c = R_mid * (mean - shutter_pose.c);
            // Enforce radial far_plane bound for all camera models so sort_depth = ||mean_c||
            // always lies in [near_plane, far_plane] and never collides in depth_order_keys_u24.
            cull_depth = glm::length(mean_c);
            if constexpr (kIsPinhole) {
                if (!(mean_c.z >= near_plane && cull_depth <= far_plane)) {
                    return false;
                }
            } else {
                if (!(cull_depth >= near_plane && cull_depth <= far_plane)) {
                    return false;
                }
            }

            typename CameraModelT::ImagePointReturn p0_proj{{0.f, 0.f}, false};
            float mean_relative_time = 0.f;
            ImageGaussianReturn image_gaussian_return{{0.f, 0.f}, glm::fmat2{0.f}, false};

            if constexpr (kRequireAllSigma) {
                if constexpr (!kRollingShutter) {
                    if constexpr (kIsPinhole) {
                        if (mean_c.z <= 0.f) {
                            return false;
                        }
                    }
                    if constexpr (kIsFisheye) {
                        if (mean_c.z < cull_depth * s_fisheye_min_cos) {
                            return false;
                        }
                    }
                    p0_proj = camera_model.camera_ray_to_image_point(mean_c, ut_params.in_image_margin_factor);
                    mean_relative_time = 0.f;
                } else {
                    if constexpr (kIsFisheye) {
                        if (cull_depth >= s_rs_cull_min_d && mean_c.z < cull_depth * s_fisheye_min_cos) {
                            return false;
                        }
                    }
                    p0_proj = camera_model.template world_point_to_image_point_shutter_pose_fast<>(
                        mean, frs_params, ut_params.in_image_margin_factor,
                        &mean_c, (viewmats1 != nullptr) ? 0.5f : 0.0f, &mean_relative_time);
                }
                if (!p0_proj.valid_flag || !load_scale_and_quat()) {
                    return false;
                }
                image_gaussian_return = world_gaussian_to_image_gaussian_unscented_transform_from_p0<CameraModelT, kRollingShutter, kRollingShutter>(
                    camera_model, rs_params, ut_params, mean, scale, quat,
                    p0_proj.imagePoint, mean_relative_time,
                    !kRollingShutter ? &R_mid : nullptr,
                    kRollingShutter ? &frs_params : nullptr);
            } else {
                if (!load_scale_and_quat()) {
                    return false;
                }
                image_gaussian_return = world_gaussian_to_image_gaussian_unscented_transform_shutter_pose(
                    camera_model, rs_params, ut_params, mean, scale, quat);
            }

            if constexpr (kCamTag == UtCameraTag::EQUIRECTANGULAR) {
                image_gaussian_return.mean.x -= s_tile_offset_x;
                image_gaussian_return.mean.y -= s_tile_offset_y;
            }

            mean2d = image_gaussian_return.mean;
            glm::fmat2 covar2d = image_gaussian_return.covariance;
            if (!image_gaussian_return.valid) {
                return false;
            }

            float extend = 3.33f;
            if constexpr (kCalcMip) {
                const glm::fmat2 J = view_plane_jacobian<CameraModelT, kRollingShutter>(
                    camera_model, frs_params, ut_params.in_image_margin_factor, mean, mean_c, R_mid,
                    kRequireAllSigma ? &p0_proj.imagePoint : nullptr);
                float blur = eps2d;
                const float det_J = J[0][0] * J[1][1] - J[1][0] * J[0][1];
                const float variance = eps2d / fabsf(det_J);
                if (isfinite(variance)) {
                    const glm::fmat2 JJt = J * glm::transpose(J);
                    const float half_trace = 0.5f * (JJt[0][0] + JJt[1][1]);
                    sigma2 = variance;
                    blur = max(eps2d, variance * (half_trace + sqrtf(max(0.f, half_trace * half_trace - det_J * det_J))));
                }

                const float det = add_blur(blur, covar2d, compensation);
                if (det <= 0.f) {
                    return false;
                }

                const vec3 view_dir = glm::transpose(R_mid) * (mean_c * rsqrtf(glm::dot(mean_c, mean_c)));
                compensation = mip_compensation(scale, vec4(quat.w, quat.x, quat.y, quat.z), view_dir, sigma2);

                if (opacities != nullptr) {
                    const float opacity = opac_act * compensation;
                    if (!(opacity >= ALPHA_THRESHOLD) || !isfinite(opacity)) {
                        return false;
                    }
                    extend = min(extend, sqrtf(2.0f * __logf(opacity / ALPHA_THRESHOLD)));
                }

                const float e2 = extend * extend;
                foot_xx = e2 * covar2d[0][0];
                foot_xy = e2 * covar2d[0][1];
                foot_yy = e2 * covar2d[1][1];
            } else {
                const float raw_xx = covar2d[0][0];
                const float raw_xy = covar2d[0][1];
                const float raw_yy = covar2d[1][1];
                if (!isfinite(raw_xx) || !isfinite(raw_xy) || !isfinite(raw_yy) ||
                    raw_xx < 0.f || raw_yy < 0.f || (raw_xx == 0.f && raw_yy == 0.f)) {
                    return false;
                }

                if (opacities != nullptr) {
                    extend = min(extend, sqrtf(2.0f * __logf(opac_act / ALPHA_THRESHOLD)));
                }

                // Unfiltered 3DGUT evaluates raw 3D rays at pixel centers without 2D blur; account for
                // perspective nonlinearity along the camera depth axis (near tip at depth * (1 - rho))
                // plus a small rounding margin instead of eps2d = 0.3f dilation.
                constexpr float kUnfilteredMarginPx = 0.08f;
                constexpr float kUnfilteredMarginVar = kUnfilteredMarginPx * kUnfilteredMarginPx;
                glm::fmat3 R_eff = R_mid;
                vec3 mean_c_eff = mean_c;
                if constexpr (kRollingShutter && kRequireAllSigma) {
                    const auto qc_p0 = interpolate_shutter_qc_fast(mean_relative_time, frs_params);
                    R_eff = glm::mat3_cast(qc_p0.q);
                    mean_c_eff = R_eff * (mean - qc_p0.c);
                }
                const float eff_depth = kIsPinhole ? mean_c_eff.z : glm::length(mean_c_eff);
                const glm::fvec3 depth_axis_w =
                    kIsPinhole
                        ? glm::fvec3(R_eff[0].z, R_eff[1].z, R_eff[2].z)
                        : (glm::transpose(R_eff) * (mean_c_eff * rsqrtf(fmaxf(glm::dot(mean_c_eff, mean_c_eff), 1e-12f))));
                const glm::fvec3 a_local = glm::conjugate(quat) * depth_axis_w;
                const float sx_d = a_local.x * scale.x;
                const float sy_d = a_local.y * scale.y;
                const float sz_d = a_local.z * scale.z;
                const float sigma_d = sqrtf(sx_d * sx_d + sy_d * sy_d + sz_d * sz_d);
                const float rho_eff = (eff_depth > 1e-6f && isfinite(eff_depth))
                                          ? (isfinite(sigma_d) ? (extend * sigma_d / eff_depth) : 1.0f)
                                          : 0.0f;
                const float e2 = extend * extend * unfiltered_ut_rel_scale(rho_eff);
                foot_xx = e2 * raw_xx + kUnfilteredMarginVar;
                foot_xy = e2 * raw_xy;
                foot_yy = e2 * raw_yy + kUnfilteredMarginVar;
            }

            const float rx = sqrtf(foot_xx);
            const float ry = sqrtf(foot_yy);
            if (!isfinite(rx) || !isfinite(ry) || !isfinite(mean2d.x) || !isfinite(mean2d.y)) {
                return false;
            }

            // 3DGUT casts rays at pixel centers (j + 0.5, i + 0.5); drop footprints hitting none.
            const int32_t px_min = max(0, static_cast<int32_t>(ceilf(mean2d.x - rx - 0.5f)));
            const int32_t px_max = min(static_cast<int32_t>(image_width) - 1,
                                       static_cast<int32_t>(floorf(mean2d.x + rx - 0.5f)));
            const int32_t py_min = max(0, static_cast<int32_t>(ceilf(mean2d.y - ry - 0.5f)));
            const int32_t py_max = min(static_cast<int32_t>(image_height) - 1,
                                       static_cast<int32_t>(floorf(mean2d.y + ry - 0.5f)));
            if (px_min > px_max || py_min > py_max) {
                return false;
            }

            radius_x = ceilf(rx);
            radius_y = ceilf(ry);
            if (radius_x <= radius_clip && radius_y <= radius_clip) {
                return false;
            }
            if constexpr (kCompact && kUseTileMask) {
                const uint32_t tx0 = min(num_tiles_x - 1u, static_cast<uint32_t>(px_min) / tile_size);
                const uint32_t tx1 = min(num_tiles_x - 1u, static_cast<uint32_t>(px_max) / tile_size);
                const uint32_t ty0 = min(num_tiles_y - 1u, static_cast<uint32_t>(py_min) / tile_size);
                const uint32_t ty1 = min(num_tiles_y - 1u, static_cast<uint32_t>(py_max) / tile_size);
                if (tx0 == tx1 && ty0 == ty1) {
                    if (__ldg(&tile_sub_masks[ty0 * num_tiles_x + tx0]) == 0u) {
                        return false;
                    }
                } else if ((tx1 - tx0) <= 1u && (ty1 - ty0) <= 1u) {
                    const uint32_t row0 = ty0 * num_tiles_x;
                    const uint32_t row1 = ty1 * num_tiles_x;
                    const uint32_t any_mask =
                        __ldg(&tile_sub_masks[row0 + tx0]) |
                        __ldg(&tile_sub_masks[row0 + tx1]) |
                        __ldg(&tile_sub_masks[row1 + tx0]) |
                        __ldg(&tile_sub_masks[row1 + tx1]);
                    if (any_mask == 0u) {
                        return false;
                    }
                }
            }
            return true;
        };

        const bool visible = project_one();

        if constexpr (kCompact) {
            const unsigned mask = __ballot_sync(0xffffffffu, visible);
            if (!visible) {
                return;
            }
            const uint32_t lane = threadIdx.x & 31u;
            const int leader = __ffs(static_cast<int>(mask)) - 1;
            uint32_t warp_base = 0u;
            if (static_cast<int>(lane) == leader) {
                warp_base = atomicAdd(d_nnz_out, static_cast<uint32_t>(__popc(mask)));
            }
            warp_base = __shfl_sync(mask, warp_base, leader);
            const uint32_t slot = warp_base + static_cast<uint32_t>(__popc(mask & ((1u << lane) - 1u)));
            if (slot >= max_vis_cap) {
                return;
            }

            vis_gids_out[slot] = static_cast<int32_t>(gid);
            radii[slot * 2] = static_cast<int32_t>(radius_x);
            radii[slot * 2 + 1] = static_cast<int32_t>(radius_y);
            means2d[slot * 2] = mean2d.x;
            means2d[slot * 2 + 1] = mean2d.y;
            depths[slot] = cull_depth;
            conics[slot * 3] = foot_xx;
            conics[slot * 3 + 1] = foot_xy;
            conics[slot * 3 + 2] = foot_yy;
            if (compensations != nullptr) {
                compensations[slot] = compensation;
            }
            if (dilations != nullptr) {
                dilations[slot] = sigma2;
            }
            if (visible_splats_out != nullptr) {
                const float opac_eff = opac_act * (kCalcMip ? compensation : 1.0f);
                const vec3 scale_eff_raw = kCalcMip ? dilated_scale(scale, sigma2) : scale;
                // Keep sqrt + rcp separate (matching bwd_splat_kernel's runtime-branched dilated_scale + 1/s)
                // so --use_fast_math does not contract 1/sqrt(s^2+sigma2) into MUFU.RSQ.
                const vec3 scale_eff = kCalcMip
                                           ? vec3(fmaxf(scale_eff_raw.x, 0.f),
                                                  fmaxf(scale_eff_raw.y, 0.f),
                                                  fmaxf(scale_eff_raw.z, 0.f))
                                           : scale_eff_raw;
                // Fresh load hits L1 and prevents --use_fast_math from CSE-merging
                // quat_to_rotmat() with load_scale_and_quat() (keeps VisibleSplat::Mt
                // bit-identical to bwd_splat_kernel and avoids 4 live regs across UT).
                const vec4 raw_quat(quats[gid * 4 + 0], quats[gid * 4 + 1],
                                    quats[gid * 4 + 2], quats[gid * 4 + 3]);
                const mat3 Mt = inverse_scale_matrix(scale_eff) * glm::transpose(quat_to_rotmat(raw_quat));
                const vec3 pos_or_gro = s_use_global_gro
                                            ? (Mt * (vec3(s_cam_o.x, s_cam_o.y, s_cam_o.z) - mean))
                                            : mean;
                const float max_gray_dist = (opac_eff >= (1.f / 255.f))
                                                ? (2.0f * __logf(255.0f * opac_eff) + 1e-3f)
                                                : -1.f;
                VisibleSplat vs;
                vs.xyz_or_gro_opac = make_float4(pos_or_gro.x, pos_or_gro.y, pos_or_gro.z, opac_eff);
                vs.mt_c0_pad = make_float4(Mt[0][0], Mt[0][1], Mt[0][2], 0.0f);
                vs.mt_c1_maxgd = make_float4(Mt[1][0], Mt[1][1], Mt[1][2], max_gray_dist);
                vs.mt_c2_pad = make_float4(Mt[2][0], Mt[2][1], Mt[2][2], 0.0f);
                visible_splats_out[slot] = vs;
            }
        } else if (!visible) {
            write_culled();
        } else if constexpr (kCullOnly) {
            vis_mask[idx] = 1u;
        } else {
            radii[idx * 2] = (int32_t)radius_x;
            radii[idx * 2 + 1] = (int32_t)radius_y;
            means2d[idx * 2] = mean2d.x;
            means2d[idx * 2 + 1] = mean2d.y;
            // Rotation-invariant radial distance to the camera center: eliminates
            // view-rotation depth-sorting popping at wide FOV and unifies Pinhole/Fisheye order.
            depths[idx] = cull_depth;
            conics[idx * 3] = foot_xx;
            conics[idx * 3 + 1] = foot_xy;
            conics[idx * 3 + 2] = foot_yy;
            if (compensations != nullptr) {
                compensations[idx] = compensation;
            }
            if (dilations != nullptr) {
                dilations[idx] = sigma2;
            }
        }
    }

    namespace {
        template <bool kCullOnly, bool kCompact = false>
        void launch_projection_ut_dispatch(
            const float* means,
            const float* quats,
            const float* scales,
            const float* opacities,
            const float* viewmats0,
            const float* viewmats1,
            const float* Ks,
            uint32_t N,
            uint32_t C,
            uint32_t count,
            const int32_t* vis_gids,
            bool calc_mip,
            uint32_t image_width,
            uint32_t image_height,
            float eps2d,
            float near_plane,
            float far_plane,
            float radius_clip,
            CameraModelType camera_model,
            const UnscentedTransformParameters& ut_params,
            ShutterType rs_type,
            const float* radial_coeffs,
            const float* tangential_coeffs,
            const float* thin_prism_coeffs,
            uint8_t* vis_mask,
            int32_t* radii,
            float* means2d,
            float* depths,
            float* conics,
            float* compensations,
            float* dilations,
            cudaStream_t stream,
            uint32_t max_vis_cap = 0u,
            int32_t* vis_gids_out = nullptr,
            VisibleSplat* visible_splats_out = nullptr,
            uint32_t* d_nnz_out = nullptr,
            const float* chunk_aabb = nullptr,
            uint32_t* d_culled_blocks_out = nullptr,
            float precomputed_fisheye_max_angle = -1.0f,
            const uint32_t* tile_sub_masks = nullptr,
            uint32_t tile_size = 0u,
            uint32_t num_tiles_x = 0u,
            uint32_t num_tiles_y = 0u,
            const float* chunk_max_log_scale = nullptr,
            const uint32_t* d_active_max_r_px_bits = nullptr,
            float chunk_log_scale_offset = 0.0f) {
            if (count == 0 || C == 0) {
                return;
            }
            if (chunk_aabb != nullptr && (reinterpret_cast<uintptr_t>(chunk_aabb) & 15u) != 0u) {
                throw std::invalid_argument("launch_projection_ut_dispatch: chunk_aabb must be 16-byte aligned");
            }
            dim3 threads(256);
            dim3 grid((count + threads.x - 1) / threads.x, C);
            const bool rolling = (rs_type != ShutterType::GLOBAL && viewmats1 != nullptr);
            const bool req_all = ut_params.require_all_sigma_points_valid;
            const bool use_tile_mask =
                kCompact && tile_sub_masks != nullptr && tile_size > 0u && num_tiles_x > 0u && num_tiles_y > 0u;
            auto launch_cam = [&]<UtCameraTag kCamTag, bool kRolling>() {
                auto launch_kernel = [&]<bool kMip, bool kReqAll, bool kTileMask>() {
                    projection_ut_3dgs_fused_kernel<
                        float, kCamTag, kRolling, kCullOnly, kCompact, kMip, kReqAll, kTileMask>
                        <<<grid, threads, 0, stream>>>(
                            C, N, count, vis_gids,
                            means, quats, scales, opacities,
                            viewmats0, viewmats1, Ks,
                            image_width, image_height,
                            eps2d, near_plane, far_plane, radius_clip,
                            ut_params, rs_type,
                            radial_coeffs, tangential_coeffs, thin_prism_coeffs,
                            vis_mask, radii, means2d, depths, conics, compensations, dilations,
                            max_vis_cap, vis_gids_out, visible_splats_out, d_nnz_out,
                            reinterpret_cast<const float4*>(chunk_aabb),
                            d_culled_blocks_out,
                            precomputed_fisheye_max_angle,
                            tile_sub_masks,
                            tile_size,
                            num_tiles_x,
                            num_tiles_y,
                            chunk_max_log_scale,
                            d_active_max_r_px_bits,
                            chunk_log_scale_offset);
                };
                auto run = [&]<bool kMip, bool kReqAll>() {
                    if constexpr (kCompact) {
                        if (use_tile_mask) {
                            launch_kernel.template operator()<kMip, kReqAll, true>();
                        } else {
                            launch_kernel.template operator()<kMip, kReqAll, false>();
                        }
                    } else {
                        launch_kernel.template operator()<kMip, kReqAll, false>();
                    }
                };
                if (!calc_mip && req_all) {
                    run.template operator()<false, true>();
                } else if (calc_mip && req_all) {
                    run.template operator()<true, true>();
                } else if (!calc_mip) {
                    run.template operator()<false, false>();
                } else {
                    run.template operator()<true, false>();
                }
                if constexpr (kCompact) {
                    LFS_CUDA_LAUNCH_CHECK(stream, "gsplat.projection_ut_3dgs_compact");
                } else if constexpr (kCullOnly) {
                    LFS_CUDA_LAUNCH_CHECK(stream, "gsplat.projection_ut_3dgs_cull");
                } else {
                    LFS_CUDA_LAUNCH_CHECK(stream, "gsplat.projection_ut_3dgs_fused");
                }
            };
            auto dispatch_cam = [&]<UtCameraTag kCamTag>() {
                if (rolling)
                    launch_cam.template operator()<kCamTag, true>();
                else
                    launch_cam.template operator()<kCamTag, false>();
            };
            if (camera_model == CameraModelType::PINHOLE) {
                if (radial_coeffs == nullptr && tangential_coeffs == nullptr && thin_prism_coeffs == nullptr)
                    dispatch_cam.template operator()<UtCameraTag::PERFECT_PINHOLE>();
                else
                    dispatch_cam.template operator()<UtCameraTag::OPENCV_PINHOLE>();
            } else if (camera_model == CameraModelType::FISHEYE) {
                dispatch_cam.template operator()<UtCameraTag::FISHEYE>();
            } else if (camera_model == CameraModelType::EQUIRECTANGULAR) {
                dispatch_cam.template operator()<UtCameraTag::EQUIRECTANGULAR>();
            } else if (camera_model == CameraModelType::THIN_PRISM_FISHEYE) {
                dispatch_cam.template operator()<UtCameraTag::THIN_PRISM_FISHEYE>();
            } else {
                assert(false);
            }
        }

        __global__ void build_chunk_aabb_kernel(
            const float* __restrict__ means,
            const uint32_t N,
            float4* __restrict__ chunk_aabb) {
            constexpr float kAabbMax = 3.402823466e+38f;
            const uint32_t gid = blockIdx.x * 256u + threadIdx.x;
            float mx = kAabbMax, my = kAabbMax, mz = kAabbMax;
            float Mx = -kAabbMax, My = -kAabbMax, Mz = -kAabbMax;
            if (gid < N) {
                const size_t base = static_cast<size_t>(gid) * 3u;
                const float px = means[base + 0];
                const float py = means[base + 1];
                const float pz = means[base + 2];
                if (isfinite(px) && isfinite(py) && isfinite(pz)) {
                    mx = Mx = px;
                    my = My = py;
                    mz = Mz = pz;
                }
            }
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                mx = fminf(mx, __shfl_xor_sync(0xffffffffu, mx, offset));
                my = fminf(my, __shfl_xor_sync(0xffffffffu, my, offset));
                mz = fminf(mz, __shfl_xor_sync(0xffffffffu, mz, offset));
                Mx = fmaxf(Mx, __shfl_xor_sync(0xffffffffu, Mx, offset));
                My = fmaxf(My, __shfl_xor_sync(0xffffffffu, My, offset));
                Mz = fmaxf(Mz, __shfl_xor_sync(0xffffffffu, Mz, offset));
            }
            __shared__ float sm[8][6];
            const uint32_t lane = threadIdx.x & 31u;
            const uint32_t warp_id = threadIdx.x >> 5u;
            if (lane == 0u) {
                sm[warp_id][0] = mx;
                sm[warp_id][1] = my;
                sm[warp_id][2] = mz;
                sm[warp_id][3] = Mx;
                sm[warp_id][4] = My;
                sm[warp_id][5] = Mz;
            }
            __syncthreads();
            if (warp_id == 0u) {
                const bool vw = lane < 8u;
                mx = vw ? sm[lane][0] : kAabbMax;
                my = vw ? sm[lane][1] : kAabbMax;
                mz = vw ? sm[lane][2] : kAabbMax;
                Mx = vw ? sm[lane][3] : -kAabbMax;
                My = vw ? sm[lane][4] : -kAabbMax;
                Mz = vw ? sm[lane][5] : -kAabbMax;
#pragma unroll
                for (int offset = 4; offset > 0; offset >>= 1) {
                    mx = fminf(mx, __shfl_xor_sync(0xffffffffu, mx, offset));
                    my = fminf(my, __shfl_xor_sync(0xffffffffu, my, offset));
                    mz = fminf(mz, __shfl_xor_sync(0xffffffffu, mz, offset));
                    Mx = fmaxf(Mx, __shfl_xor_sync(0xffffffffu, Mx, offset));
                    My = fmaxf(My, __shfl_xor_sync(0xffffffffu, My, offset));
                    Mz = fmaxf(Mz, __shfl_xor_sync(0xffffffffu, Mz, offset));
                }
                if (lane == 0u) {
                    const size_t b = static_cast<size_t>(blockIdx.x) * 2u;
                    if (mx > Mx || my > My || mz > Mz) {
                        chunk_aabb[b + 0] = make_float4(kAabbMax, kAabbMax, kAabbMax, 0.0f);
                        chunk_aabb[b + 1] = make_float4(-kAabbMax, -kAabbMax, -kAabbMax, 0.0f);
                    } else {
                        chunk_aabb[b + 0] = make_float4(mx, my, mz, 0.0f);
                        chunk_aabb[b + 1] = make_float4(Mx, My, Mz, 0.0f);
                    }
                }
            }
        }

        __global__ void scatter_gid_to_vis_kernel(
            const int32_t* __restrict__ vis_gids,
            const uint32_t nnz,
            int32_t* __restrict__ gid_to_vis) {
            const uint32_t vid = blockIdx.x * blockDim.x + threadIdx.x;
            if (vid >= nnz) {
                return;
            }
            gid_to_vis[vis_gids[vid]] = static_cast<int32_t>(vid);
        }
    } // namespace

    size_t query_vis_select_workspace_bytes(uint32_t N, cudaStream_t stream) {
        if (N == 0) {
            return 0;
        }
        size_t temp_bytes = 0;
        cub::CountingInputIterator<int32_t> counting(0);
        LFS_CUDA_CHECK_MSG(
            cub::DeviceSelect::Flagged(
                nullptr, temp_bytes, counting, static_cast<const uint8_t*>(nullptr),
                static_cast<int32_t*>(nullptr), static_cast<uint32_t*>(nullptr),
                static_cast<int64_t>(N), stream),
            "cub::DeviceSelect::Flagged workspace query");
        return temp_bytes;
    }

    void projection_ut_3dgs_cull_and_select(
        const float* means,
        const float* quats,
        const float* scales,
        const float* opacities,
        const float* viewmats0,
        const float* viewmats1,
        const float* Ks,
        uint32_t N,
        uint32_t image_width,
        uint32_t image_height,
        float eps2d,
        float near_plane,
        float far_plane,
        float radius_clip,
        bool calc_compensations,
        CameraModelType camera_model,
        const UnscentedTransformParameters& ut_params,
        ShutterType rs_type,
        const float* radial_coeffs,
        const float* tangential_coeffs,
        const float* thin_prism_coeffs,
        uint8_t* vis_mask,
        int32_t* vis_gids_out,
        uint32_t* d_nnz_out,
        void* cub_ws,
        size_t cub_ws_bytes,
        cudaStream_t stream) {
        LFS_CUDA_CHECK_MSG(
            cudaMemsetAsync(d_nnz_out, 0, sizeof(uint32_t), stream),
            "gsplat vis select zero nnz");
        if (N == 0) {
            return;
        }
        launch_projection_ut_dispatch<true>(
            means, quats, scales, opacities,
            viewmats0, viewmats1, Ks,
            N, 1u, N, nullptr, calc_compensations,
            image_width, image_height,
            eps2d, near_plane, far_plane, radius_clip,
            camera_model, ut_params, rs_type,
            radial_coeffs, tangential_coeffs, thin_prism_coeffs,
            vis_mask, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            stream);
        cub::CountingInputIterator<int32_t> counting(0);
        size_t storage_bytes = cub_ws_bytes;
        LFS_CUDA_CHECK_MSG(
            cub::DeviceSelect::Flagged(
                cub_ws, storage_bytes, counting, vis_mask,
                vis_gids_out, d_nnz_out, static_cast<int64_t>(N), stream),
            "cub::DeviceSelect::Flagged");
    }

    void launch_build_chunk_aabb(
        const float* means,
        uint32_t N,
        float* chunk_aabb,
        cudaStream_t stream) {
        if (N == 0u || means == nullptr || chunk_aabb == nullptr) {
            return;
        }
        if ((reinterpret_cast<uintptr_t>(chunk_aabb) & 15u) != 0u) {
            throw std::invalid_argument("launch_build_chunk_aabb: chunk_aabb must be 16-byte aligned");
        }
        const uint32_t blocks = (N + 255u) / 256u;
        build_chunk_aabb_kernel<<<blocks, 256, 0, stream>>>(
            means, N, reinterpret_cast<float4*>(chunk_aabb));
        LFS_CUDA_LAUNCH_CHECK(stream, "gsplat.build_chunk_aabb");
    }

    void projection_ut_3dgs_compact(
        const float* means,
        const float* quats,
        const float* scales,
        const float* opacities,
        const float* viewmats0,
        const float* viewmats1,
        const float* Ks,
        uint32_t N,
        uint32_t image_width,
        uint32_t image_height,
        float eps2d,
        float near_plane,
        float far_plane,
        float radius_clip,
        bool calc_compensations,
        CameraModelType camera_model,
        const UnscentedTransformParameters& ut_params,
        ShutterType rs_type,
        const float* radial_coeffs,
        const float* tangential_coeffs,
        const float* thin_prism_coeffs,
        uint32_t max_vis_cap,
        int32_t* vis_gids_out,
        int32_t* radii_out,
        float* means2d_out,
        float* depths_out,
        float* conics_out,
        float* compensations_out,
        float* dilations_out,
        VisibleSplat* visible_splats_out,
        uint32_t* d_nnz_out,
        cudaStream_t stream,
        const float* chunk_aabb,
        uint32_t* d_culled_blocks_out,
        float precomputed_fisheye_max_angle,
        const uint32_t* tile_sub_masks,
        uint32_t tile_size,
        uint32_t num_tiles_x,
        uint32_t num_tiles_y,
        const float* chunk_max_log_scale,
        const uint32_t* d_active_max_r_px_bits,
        float chunk_log_scale_offset) {
        if (d_culled_blocks_out == d_nnz_out + 1) {
            LFS_CUDA_CHECK_MSG(
                cudaMemsetAsync(d_nnz_out, 0, 2u * sizeof(uint32_t), stream),
                "gsplat compact projection zero nnz+culled");
        } else {
            LFS_CUDA_CHECK_MSG(
                cudaMemsetAsync(d_nnz_out, 0, sizeof(uint32_t), stream),
                "gsplat compact projection zero nnz");
            if (d_culled_blocks_out != nullptr) {
                LFS_CUDA_CHECK_MSG(
                    cudaMemsetAsync(d_culled_blocks_out, 0, sizeof(uint32_t), stream),
                    "gsplat compact projection zero culled");
            }
        }
        if (N == 0) {
            return;
        }
        launch_projection_ut_dispatch<false, true>(
            means, quats, scales, opacities,
            viewmats0, viewmats1, Ks,
            N, 1u, N, nullptr, calc_compensations,
            image_width, image_height,
            eps2d, near_plane, far_plane, radius_clip,
            camera_model, ut_params, rs_type,
            radial_coeffs, tangential_coeffs, thin_prism_coeffs,
            nullptr, radii_out, means2d_out, depths_out, conics_out,
            compensations_out, dilations_out, stream,
            max_vis_cap, vis_gids_out, visible_splats_out, d_nnz_out,
            chunk_aabb, d_culled_blocks_out, precomputed_fisheye_max_angle,
            tile_sub_masks, tile_size, num_tiles_x, num_tiles_y,
            chunk_max_log_scale, d_active_max_r_px_bits, chunk_log_scale_offset);
    }

    void launch_scatter_gid_to_vis(
        const int32_t* vis_gids,
        uint32_t nnz,
        uint32_t N,
        int32_t* gid_to_vis,
        cudaStream_t stream,
        bool skip_fill) {
        if (N == 0 || gid_to_vis == nullptr) {
            return;
        }
        if (!skip_fill) {
            LFS_CUDA_CHECK_MSG(
                cudaMemsetAsync(gid_to_vis, 0xff, static_cast<size_t>(N) * sizeof(int32_t), stream),
                "gsplat scatter_gid_to_vis fill -1");
        }
        if (nnz == 0 || vis_gids == nullptr) {
            return;
        }
        const uint32_t blocks = (nnz + 255u) / 256u;
        scatter_gid_to_vis_kernel<<<blocks, 256, 0, stream>>>(vis_gids, nnz, gid_to_vis);
        LFS_CUDA_LAUNCH_CHECK(stream, "gsplat.scatter_gid_to_vis");
    }

    void launch_projection_ut_3dgs_fused_kernel(
        // inputs
        const float* means,     // [N, 3]
        const float* quats,     // [N, 4]
        const float* scales,    // [N, 3]
        const float* opacities, // [N] optional (can be nullptr)
        const float* viewmats0, // [C, 4, 4]
        const float* viewmats1, // [C, 4, 4] optional for rolling shutter (can be nullptr)
        const float* Ks,        // [C, 3, 3]
        uint32_t N,
        uint32_t C,
        uint32_t image_width,
        uint32_t image_height,
        float eps2d,
        float near_plane,
        float far_plane,
        float radius_clip,
        CameraModelType camera_model,
        // uncented transform
        const UnscentedTransformParameters& ut_params,
        ShutterType rs_type,
        const float* radial_coeffs,     // [C, 6] or [C, 4] optional (can be nullptr)
        const float* tangential_coeffs, // [C, 2] optional (can be nullptr)
        const float* thin_prism_coeffs, // [C, 2] optional (can be nullptr)
        // outputs
        int32_t* radii,       // [C, N, 2] or [count, 2]
        float* means2d,       // [C, N, 2] or [count, 2]
        float* depths,        // [C, N] or [count]
        float* conics,        // [C, N, 3] or [count, 3]
        float* compensations, // [C, N] or [count] optional (can be nullptr)
        float* dilations,     // [C, N] or [count] optional (can be nullptr)
        cudaStream_t stream,
        uint32_t count,
        const int32_t* vis_gids,
        bool calc_compensations) {
        if (vis_gids != nullptr && C != 1u) {
            throw std::invalid_argument("launch_projection_ut_3dgs_fused_kernel: compacted vis_gids requires C == 1");
        }
        const uint32_t effective_count = (vis_gids != nullptr) ? count : N;
        const bool calc_mip = calc_compensations || (dilations != nullptr);
        launch_projection_ut_dispatch<false>(
            means, quats, scales, opacities,
            viewmats0, viewmats1, Ks,
            N, C, effective_count, vis_gids, calc_mip,
            image_width, image_height,
            eps2d, near_plane, far_plane, radius_clip,
            camera_model, ut_params, rs_type,
            radial_coeffs, tangential_coeffs, thin_prism_coeffs,
            nullptr, radii, means2d, depths, conics, compensations, dilations,
            stream);
    }

} // namespace gsplat_lfs
