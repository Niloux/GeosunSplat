// Some of the code are referenced from 3DGRUT codebase.
// https://github.com/nv-tlabs/3dgrut
#pragma once

#include <array>
#include <cmath>
#include <limits>

// cuda.h defines CUDA_VERSION which GLM needs to detect CUDA version properly
// Must be included before any GLM headers
#include <cuda.h>

// Silence warnings / errors of the form
//
// __device__ / __host__ annotation is ignored on a function("XXX") that is
// explicitly defaulted on its first declaration
//
// in GLM
#define GLM_ENABLE_EXPERIMENTAL
#pragma nv_diag_suppress = esa_on_defaulted_function_ignored
#include <glm/gtx/matrix_operation.hpp> // needs define GLM_ENABLE_EXPERIMENTAL
#include <glm/gtx/quaternion.hpp>       // glm rotate
#pragma nv_diag_default = esa_on_defaulted_function_ignored

#include "Cameras.h"
#include "core/fisheye_model.hpp"
#include "core/pinhole_distortion.hpp"

template <typename T, std::size_t N>
__device__ std::array<T, N> make_array(const T* ptr) {
    std::array<T, N> arr;
#pragma unroll
    for (std::size_t i = 0; i < N; ++i) {
        arr[i] = ptr[i];
    }
    return arr;
}

struct RollingShutterParameters {
    glm::fvec3 t_start;
    glm::fquat q_start;
    glm::fvec3 t_end;
    glm::fquat q_end;
    glm::fvec3 c_start; // World camera center at shutter start: -R_start^T t_start
    glm::fvec3 c_end;   // World camera center at shutter end:   -R_end^T t_end

    __device__
    RollingShutterParameters(const float* se3_start, const float* se3_end) {
        // input is row-major, but glm is column-major
        const glm::mat3 R_start(
            se3_start[0],
            se3_start[4],
            se3_start[8],
            se3_start[1],
            se3_start[5],
            se3_start[9],
            se3_start[2],
            se3_start[6],
            se3_start[10]);
        q_start = glm::quat_cast(R_start);
        t_start = glm::fvec3(se3_start[3], se3_start[7], se3_start[11]);
        c_start = -(glm::transpose(R_start) * t_start);

        if (se3_end == nullptr) {
            q_end = q_start;
            t_end = t_start;
            c_end = c_start;
        } else {
            const glm::mat3 R_end(
                se3_end[0],
                se3_end[4],
                se3_end[8],
                se3_end[1],
                se3_end[5],
                se3_end[9],
                se3_end[2],
                se3_end[6],
                se3_end[10]);
            q_end = glm::quat_cast(R_end);
            t_end = glm::fvec3(se3_end[3], se3_end[7], se3_end[11]);
            c_end = -(glm::transpose(R_end) * t_end);
        }
    }
};

// ---------------------------------------------------------------------------------------------

// Math helpers (polynomial evaluation / stable norms)

inline __device__ float numerically_stable_norm2(float x, float y) {
    // Computes 2-norm of a [x,y] vector in a numerically stable way
    auto const abs_x = std::fabs(x);
    auto const abs_y = std::fabs(y);
    auto const min = std::fmin(abs_x, abs_y);
    auto const max = std::fmax(abs_x, abs_y);

    if (max <= 0.f)
        return 0.f;

    auto const min_max_ratio = min / max;
    return max * std::sqrt(1.f + min_max_ratio * min_max_ratio);
}

template <size_t N_COEFFS>
inline __host__ __device__ float
eval_poly_horner(std::array<float, N_COEFFS> const& poly, float x) {
    // Evaluates a polynomial y=f(x) with
    //
    // f(x) = c_0*x^0 + c_1*x^1 + c_2*x^2 + c_3*x^3 + c_4*x^4 ...
    //
    // given by poly_coefficients c_i at points x using numerically stable
    // Horner scheme.
    //
    // The degree of the polynomial is N_COEFFS - 1

    auto y = float{0};
    for (auto cit = poly.rbegin(); cit != poly.rend(); ++cit)
        y = x * y + (*cit);
    return y;
}

template <size_t N_COEFFS>
inline __host__ __device__ float
eval_poly_odd_horner(std::array<float, N_COEFFS> const& poly_odd, float x) {
    // Evaluates an odd-only polynomial y=f(x) with
    //
    // f(x) = c_0*x^1 + c_1*x^3 + c_2*x^5 + c_3*x^7 + c_4*x^9 ...
    //
    // given by poly_coefficients c_i at points x using numerically stable
    // Horner scheme.
    //
    // The degree of the polynomial is 2*N_COEFFS - 1

    return x * eval_poly_horner(
                   poly_odd, x * x); // evaluate x^2-based "regular" polynomial after facting out
                                     // one x term
}

template <size_t N_COEFFS>
inline __host__ __device__ float
eval_poly_even_horner(std::array<float, N_COEFFS> const& poly_even, float x) {
    // Evaluates an even-only polynomial y=f(x) with
    //
    // f(x) = c_0 + c_1*x^2 + c_2*x^4 + c_3*x^6 + c_4*x^8 ...
    //
    // given by poly_coefficients c_i at points x using numerically stable
    // Horner scheme.
    //
    // The degree of the polynomial is 2*(N_COEFFS - 1)

    return eval_poly_horner(
        poly_even, x * x); // evaluate x^2-substituted "regular" polynomial
}

// Enum to represent the type of polynomial
enum class PolynomialType {
    FULL, // Represents a full polynomial with all terms
    EVEN, // Represents an even-only polynomial
    ODD   // Represents an odd-only polynomial
};

template <PolynomialType POLYNOMIAL_TYPE, size_t N_COEFFS>
struct PolynomialProxy {
    std::array<float, N_COEFFS> const& coeffs;

    // Evaluate the polynomial using Horner's method based on the polynomial
    // type
    inline __host__ __device__ float eval_horner(float x) const {
        if constexpr (POLYNOMIAL_TYPE == PolynomialType::FULL) {
            // Evaluate a full polynomial
            return eval_poly_horner(coeffs, x);
        } else if constexpr (POLYNOMIAL_TYPE == PolynomialType::EVEN) {
            // Evaluate an even-only polynomial
            return eval_poly_even_horner(coeffs, x);
        } else if constexpr (POLYNOMIAL_TYPE == PolynomialType::ODD) {
            // Evaluate an odd-only polynomial
            return eval_poly_odd_horner(coeffs, x);
        }
    }
};

template <
    size_t N_NEWTON_ITERATIONS,
    class PolyProxy,
    class DPolyProxy,
    class TInvPolyApproxProxy>
inline __host__ __device__ float eval_poly_inverse_horner_newton(
    PolyProxy const& poly,
    DPolyProxy const& dpoly,
    TInvPolyApproxProxy const& inv_poly_approx,
    float y,
    bool& converged) {
    // Evaluates the inverse x = f^{-1}(y) of a reference polynomial y=f(x)
    // (given by poly_coefficients) at points y using numerically stable Horner
    // scheme and Newton iterations starting from an approximate solution
    // \\hat{x} = \\hat{f}^{-1}(y) (given by inv_poly_approx) and the
    // polynomials derivative df/dx (given by poly_derivative_coefficients)

    static_assert(
        N_NEWTON_ITERATIONS >= 0, "Require at least a single Newton iteration");

    // approximation / starting points - also returned for zero iterations
    auto x = inv_poly_approx.eval_horner(y);

#pragma unroll
    for (auto j = 0; j < N_NEWTON_ITERATIONS; ++j) {
        auto const dfdx = dpoly.eval_horner(x);
        auto const residual = poly.eval_horner(x) - y;
        auto const dx = residual / dfdx;
        x -= dx;
        if (std::fabs(dx) < 1e-6f) {
            // Convergence check: if the change is small enough, we can stop
            converged = true;
            break;
        }
    }

    return x;
}

// ---------------------------------------------------------------------------------------------

// Camera models

/**
 * @brief Checks if a given image point is within the image bounds considering a
 * margin.
 *
 * This function determines whether a specified point in image coordinates lies
 * within the bounds of the image, taking into account a margin factor. The
 * margin is calculated as a fraction of the image resolution.
 *
 * @param image_point The point in image coordinates to check.
 * @param resolution The resolution of the image as an array where resolution[0]
 * is the width and resolution[1] is the height.
 * @param margin_factor The factor by which the margin is calculated. The margin
 * is computed as margin_factor * resolution.
 * @return true if the image point is within the image bounds considering the
 * margin, false otherwise.
 */
__forceinline__ __device__ bool image_point_in_image_bounds_margin(
    glm::vec2 const& image_point,
    std::array<uint32_t, 2> const& resolution,
    float margin_factor) {
    const float MARGIN_X = resolution[0] * margin_factor;
    const float MARGIN_Y = resolution[1] * margin_factor;
    bool valid = true;
    valid &= (-MARGIN_X) <= image_point.x &&
             image_point.x < (resolution[0] + MARGIN_X);
    valid &= (-MARGIN_Y) <= image_point.y &&
             image_point.y < (resolution[1] + MARGIN_Y);
    return valid;
}

struct WorldRay {
    glm::fvec3 ray_org;
    glm::fvec3 ray_dir;
    bool valid_flag;
    float cam_ray_z = 1.0f;
};

struct CameraRay {
    glm::fvec3 ray_dir;
    bool valid_flag;
};

struct ShutterPose {
    glm::fvec3 t;
    glm::fquat q;
    glm::fvec3 c; // World camera center: -R^T t (interpolated linearly across rolling-shutter scanlines)

    inline __device__ auto camera_world_position() const -> glm::fvec3 {
        return c;
    }

    inline __device__ auto camera_ray_to_world_ray(glm::fvec3 const& camera_ray) const -> WorldRay {
        auto const R_inv = glm::mat3_cast(glm::inverse(q));

        return {c, R_inv * camera_ray, true, camera_ray.z};
    }
};

// Exact-precision FP32 sin(x) for x in [0, pi/2] (max error < 1.2e-7, < 1 ULP).
// Smooth across scanlines and immune to --use_fast_math SFU jitter, with zero FP64 instructions.
inline __device__ float slerp_sin_f32(float x) {
    const float x2 = x * x;
    const float poly = __fmaf_rn(
        x2,
        __fmaf_rn(
            x2,
            __fmaf_rn(
                x2,
                __fmaf_rn(x2, -2.5052108e-8f, 2.7557319e-6f),
                -1.9841270e-4f),
            8.3333338e-3f),
        -1.6666667e-1f);
    return __fmaf_rn(x * x2, poly, x);
}

struct FastRollingShutter {
    glm::fvec3 t_start;
    glm::fvec3 t_end;
    glm::fvec3 c_start;
    glm::fvec3 dc;
    glm::fquat q_start;
    glm::fquat q_end; // hemisphere-aligned with q_start (dot >= 0)
    float angle;
    bool use_nlerp;

    __device__ void init(RollingShutterParameters const& rs) {
        t_start = rs.t_start;
        t_end = rs.t_end;
        c_start = rs.c_start;
        dc = rs.c_end - rs.c_start;
        q_start = rs.q_start;
        q_end = rs.q_end;
        float c = glm::dot(q_start, q_end);
        if (c < 0.0f) {
            q_end = -q_end;
            c = -c;
        }
        use_nlerp = (c > 0.9995f);
        angle = use_nlerp ? 0.0f : acosf(fminf(1.0f, c));
    }
};

// Deterministic FP32 unit-quaternion normalization using rsqrtf so NVCC does not
// inconsistently lower glm::normalize between MUFU.RSQ and MUFU.SQRT+MUFU.RCP across instantiations.
inline __device__ glm::fquat fast_normalize_quat(glm::fquat const& q) {
    const float inv = rsqrtf(q.w * q.w + q.x * q.x + q.y * q.y + q.z * q.z);
    return glm::fquat(q.w * inv, q.x * inv, q.y * inv, q.z * inv);
}

struct ShutterRotCenter {
    glm::fquat q;
    glm::fvec3 c;
};

inline __device__ auto interpolate_shutter_qc_fast(
    float relative_frame_time,
    FastRollingShutter const& frs) -> ShutterRotCenter {
    if (relative_frame_time == 0.0f) {
        return {frs.q_start, frs.c_start};
    }
    glm::fquat rotation;
    if (frs.use_nlerp) {
        rotation = fast_normalize_quat(frs.q_start + relative_frame_time * (frs.q_end - frs.q_start));
    } else {
        const float start_weight = slerp_sin_f32((1.0f - relative_frame_time) * frs.angle);
        const float end_weight = slerp_sin_f32(relative_frame_time * frs.angle);
        rotation = fast_normalize_quat(start_weight * frs.q_start + end_weight * frs.q_end);
    }
    const glm::fvec3 center = frs.c_start + relative_frame_time * frs.dc;
    return {rotation, center};
}

inline __device__ auto interpolate_shutter_pose_fast(
    float relative_frame_time,
    FastRollingShutter const& frs) -> ShutterPose {
    if (relative_frame_time == 0.0f) {
        return {frs.t_start, frs.q_start, frs.c_start};
    }
    const auto qc = interpolate_shutter_qc_fast(relative_frame_time, frs);
    // Interpolate world camera center C(t) linearly and reconstruct w2c translation t(t) = -R(t) C(t)
    // to preserve world translation invariance and match GeosunPre's SO(3) rolling-shutter model exactly.
    const glm::fvec3 translation = -glm::rotate(qc.q, qc.c);
    return {translation, qc.q, qc.c};
}

inline __device__ auto interpolate_shutter_pose(
    float relative_frame_time,
    RollingShutterParameters const& rolling_shutter_parameters) -> ShutterPose {
    auto const t_start = rolling_shutter_parameters.t_start;
    auto const q_start = rolling_shutter_parameters.q_start;
    if (relative_frame_time == 0.0f) {
        return {t_start, q_start, rolling_shutter_parameters.c_start};
    }
    auto q_end = rolling_shutter_parameters.q_end;
    float cosine = glm::dot(q_start, q_end);
    if (cosine < 0.0f) {
        q_end = -q_end;
        cosine = -cosine;
    }

    glm::fquat rotation;
    // Interpolate nearby rotations without trigonometry and normalize both paths.
    if (cosine > 0.9995f) {
        rotation = fast_normalize_quat(q_start + relative_frame_time * (q_end - q_start));
    } else {
        const float angle = acosf(fminf(1.0f, cosine));
        const float start_weight = slerp_sin_f32((1.0f - relative_frame_time) * angle);
        const float end_weight = slerp_sin_f32(relative_frame_time * angle);
        // Normalization cancels the common Slerp denominator sin(angle).
        rotation = fast_normalize_quat(start_weight * q_start + end_weight * q_end);
    }
    const glm::fvec3 center = rolling_shutter_parameters.c_start +
                              relative_frame_time * (rolling_shutter_parameters.c_end - rolling_shutter_parameters.c_start);
    const glm::fvec3 translation = -glm::rotate(rotation, center);
    return {translation, rotation, center};
}

template <class DerivedCameraModel>
struct BaseCameraModel {
    // CRTP base class for all camera model types

    struct Parameters {
        std::array<uint32_t, 2> resolution;
        ShutterType shutter_type;
    };

    // Function to compute the relative frame time for a given image point based
    // on the shutter type
    inline __device__ auto
    shutter_relative_frame_time(glm::fvec2 const& image_point) const -> float {
        auto derived = static_cast<DerivedCameraModel const*>(this);

        auto t = 0.f;
        auto const& resolution = derived->parameters.resolution;
        switch (derived->parameters.shutter_type) {
        case ShutterType::ROLLING_TOP_TO_BOTTOM:
            t = std::floor(image_point.y) / (resolution[1] - 1);
            break;

        case ShutterType::ROLLING_LEFT_TO_RIGHT:
            t = std::floor(image_point.x) / (resolution[0] - 1);
            break;

        case ShutterType::ROLLING_BOTTOM_TO_TOP:
            t = (resolution[1] - std::ceil(image_point.y)) /
                (resolution[1] - 1);
            break;

        case ShutterType::ROLLING_RIGHT_TO_LEFT:
            t = (resolution[0] - std::ceil(image_point.x)) /
                (resolution[0] - 1);
            break;
        }

        return t;
    };

    inline __device__ auto image_point_to_world_ray_shutter_pose(
        glm::fvec2 const& image_point,
        RollingShutterParameters const& rolling_shutter_parameters) const -> WorldRay {
        // Unproject ray and transform to world using shutter pose

        auto derived = static_cast<DerivedCameraModel const*>(this);

        auto const camera_ray = derived->image_point_to_camera_ray(image_point);
        // If the camera ray is invalid, return an invalid world ray
        if (!camera_ray.valid_flag) {
            return {glm::fvec3{}, glm::fvec3{}, false, 1.0f};
        }

        return interpolate_shutter_pose(
                   shutter_relative_frame_time(image_point),
                   rolling_shutter_parameters)
            .camera_ray_to_world_ray(camera_ray.ray_dir);
    };

    struct ImagePointReturn {
        glm::fvec2 imagePoint;
        bool valid_flag;
    };

    template <size_t N_ROLLING_SHUTTER_ITERATIONS = 10>
    inline __device__ auto world_point_to_image_point_shutter_pose(
        glm::fvec3 const& world_point,
        RollingShutterParameters const& rolling_shutter_parameters,
        float margin_factor,
        float* out_relative_time = nullptr,
        float init_relative_time = -1.f) const -> ImagePointReturn {
        // Perform rolling-shutter-based world point to image point projection /
        // optimization

        auto derived = static_cast<DerivedCameraModel const*>(this);

        auto const t_start = rolling_shutter_parameters.t_start;
        auto const q_start = rolling_shutter_parameters.q_start;
        auto const q_end = rolling_shutter_parameters.q_end;

        if (derived->parameters.shutter_type == ShutterType::GLOBAL) {
            auto const projection_start = derived->camera_ray_to_image_point(
                glm::rotate(q_start, world_point) + t_start, margin_factor);
            if (out_relative_time != nullptr) {
                *out_relative_time = 0.f;
            }
            return {{projection_start.imagePoint.x, projection_start.imagePoint.y}, projection_start.valid_flag};
        }

        auto image_points_rs_prev = glm::fvec2{};
        auto prev_t = 0.f;
        bool has_prev_t = false;
        uint32_t start_iter = 0;

        if (init_relative_time >= 0.f) {
            const auto pose = interpolate_shutter_pose(init_relative_time, rolling_shutter_parameters);
            auto const proj_init = derived->camera_ray_to_image_point(
                glm::rotate(pose.q, world_point - pose.c), margin_factor);
            if (proj_init.valid_flag) {
                image_points_rs_prev = proj_init.imagePoint;
                prev_t = init_relative_time;
                has_prev_t = true;
                start_iter = 1;
            }
        }

        if (start_iter == 0) {
            // Always perform transformation using start pose first; only project
            // end pose if start projection fails.
            auto const projection_start = derived->camera_ray_to_image_point(
                glm::rotate(q_start, world_point - rolling_shutter_parameters.c_start), margin_factor);
            if (projection_start.valid_flag) {
                image_points_rs_prev = projection_start.imagePoint;
            } else {
                auto const projection_end = derived->camera_ray_to_image_point(
                    glm::rotate(q_end, world_point - rolling_shutter_parameters.c_end), margin_factor);
                if (projection_end.valid_flag) {
                    image_points_rs_prev = projection_end.imagePoint;
                } else {
                    return {{projection_end.imagePoint.x, projection_end.imagePoint.y}, false};
                }
            }
        }

        // Compute the new timestamp and project again
        auto relative_frame_time = has_prev_t ? prev_t : 0.f;
        for (size_t j = start_iter; j < N_ROLLING_SHUTTER_ITERATIONS; ++j) {
            relative_frame_time =
                shutter_relative_frame_time(image_points_rs_prev);
            if (has_prev_t && fabsf(relative_frame_time - prev_t) < 1e-4f) {
                break;
            }
            prev_t = relative_frame_time;
            has_prev_t = true;

            const auto pose = interpolate_shutter_pose(relative_frame_time, rolling_shutter_parameters);
            auto const projection_rs = derived->camera_ray_to_image_point(
                glm::rotate(pose.q, world_point - pose.c), margin_factor);
            if (!projection_rs.valid_flag) {
                return {{0.f, 0.f}, false};
            }
            image_points_rs_prev = projection_rs.imagePoint;
        }
        if (out_relative_time != nullptr) {
            *out_relative_time = relative_frame_time;
        }

        return {{image_points_rs_prev.x, image_points_rs_prev.y}, true};
    }

    template <size_t N_ROLLING_SHUTTER_ITERATIONS = 10>
    inline __device__ auto world_point_to_image_point_shutter_pose_fast(
        glm::fvec3 const& world_point,
        FastRollingShutter const& frs,
        float margin_factor,
        glm::fvec3 const* precomp_cam_pt = nullptr,
        float precomp_t = -1.f,
        float* out_relative_time = nullptr) const -> ImagePointReturn {
        auto derived = static_cast<DerivedCameraModel const*>(this);
        if (derived->parameters.shutter_type == ShutterType::GLOBAL) {
            auto const projection_start = derived->camera_ray_to_image_point(
                (precomp_cam_pt != nullptr && precomp_t == 0.f)
                    ? *precomp_cam_pt
                    : glm::rotate(frs.q_start, world_point - frs.c_start),
                margin_factor);
            if (out_relative_time != nullptr) {
                *out_relative_time = 0.f;
            }
            return {{projection_start.imagePoint.x, projection_start.imagePoint.y}, projection_start.valid_flag};
        }

        glm::fvec2 image_points_rs_prev{};
        float prev_t = 0.f;
        bool has_prev_t = false;
        uint32_t start_iter = 0;

        if (precomp_cam_pt != nullptr && precomp_t >= 0.f) {
            auto const proj_init = derived->camera_ray_to_image_point(*precomp_cam_pt, margin_factor);
            if (proj_init.valid_flag) {
                image_points_rs_prev = proj_init.imagePoint;
                prev_t = precomp_t;
                has_prev_t = true;
                start_iter = 1;
            }
        }
        if (start_iter == 0) {
            auto const projection_start = derived->camera_ray_to_image_point(
                glm::rotate(frs.q_start, world_point - frs.c_start), margin_factor);
            if (projection_start.valid_flag) {
                image_points_rs_prev = projection_start.imagePoint;
            } else {
                auto const projection_end = derived->camera_ray_to_image_point(
                    glm::rotate(frs.q_end, world_point - (frs.c_start + frs.dc)), margin_factor);
                if (projection_end.valid_flag) {
                    image_points_rs_prev = projection_end.imagePoint;
                } else {
                    return {{projection_end.imagePoint.x, projection_end.imagePoint.y}, false};
                }
            }
        }

        float relative_frame_time = has_prev_t ? prev_t : 0.f;
#pragma unroll 1
        for (size_t j = start_iter; j < N_ROLLING_SHUTTER_ITERATIONS; ++j) {
            relative_frame_time = shutter_relative_frame_time(image_points_rs_prev);
            if (has_prev_t && fabsf(relative_frame_time - prev_t) < 1e-4f) {
                break;
            }
            prev_t = relative_frame_time;
            has_prev_t = true;
            const auto qc = interpolate_shutter_qc_fast(relative_frame_time, frs);
            auto const projection_rs = derived->camera_ray_to_image_point(
                glm::rotate(qc.q, world_point - qc.c), margin_factor);
            if (!projection_rs.valid_flag) {
                return {{0.f, 0.f}, false};
            }
            image_points_rs_prev = projection_rs.imagePoint;
        }
        if (out_relative_time != nullptr) {
            *out_relative_time = relative_frame_time;
        }
        return {{image_points_rs_prev.x, image_points_rs_prev.y}, true};
    }
};

struct PerfectPinholeCameraModel : BaseCameraModel<PerfectPinholeCameraModel> {
    // OpenCV-like pinhole camera model without any distortion

    using Base = BaseCameraModel<PerfectPinholeCameraModel>;

    struct Parameters : Base::Parameters {
        std::array<float, 2> principal_point;
        std::array<float, 2> focal_length;
    };

    __device__ PerfectPinholeCameraModel(Parameters const& parameters)
        : parameters(parameters) {}

    Parameters parameters;

    inline __device__ auto camera_ray_to_image_point(
        glm::fvec3 const& cam_ray, float margin_factor) const -> typename Base::ImagePointReturn {
        auto image_point = glm::fvec2{0.f, 0.f};

        // Treat all the points behind the camera plane to invalid / projecting
        // to origin
        if (cam_ray.z <= 0.f)
            return {image_point, false};

        // Project using ideal pinhole model
        image_point =
            (glm::fvec2(cam_ray.x, cam_ray.y) / cam_ray.z) *
                glm::fvec2(
                    parameters.focal_length[0], parameters.focal_length[1]) +
            glm::fvec2(
                parameters.principal_point[0], parameters.principal_point[1]);

        // Check if the image points fall within the image, set points that have
        // too large distortion or fall outside the image sensor to invalid
        auto valid = true;
        valid &= image_point_in_image_bounds_margin(
            image_point, parameters.resolution, margin_factor);

        return {image_point, valid};
    }

    inline __device__ CameraRay image_point_to_camera_ray(glm::fvec2 image_point) const {
        // Transform the image point to uv coordinate
        auto const uv =
            (image_point -
             glm::fvec2{
                 parameters.principal_point[0], parameters.principal_point[1]}) /
            glm::fvec2{parameters.focal_length[0], parameters.focal_length[1]};

        // Unproject the image point to camera ray
        auto const camera_ray = glm::fvec3{uv.x, uv.y, 1.f};

        // Make sure ray is normalized
        return {camera_ray / length(camera_ray), true};
    }
};

// Keep the rare device-side pinhole domain solver out-of-line so FP64 Rolle loops never
// bloat hot projection kernels or perturb NVCC inlining budgets.
#ifdef __CUDACC__
__device__ __noinline__ static float compute_pinhole_max_r2_device(
    float k1, float k2, float k3, float k4, float k5, float k6) {
    return geosun::splat::core::pinhole::compute_pinhole_max_r2<float>(k1, k2, k3, k4, k5, k6);
}
#endif

inline __host__ __device__ float compute_pinhole_max_r2_helper(
    float k1, float k2, float k3, float k4, float k5, float k6) {
#ifdef __CUDA_ARCH__
    return compute_pinhole_max_r2_device(k1, k2, k3, k4, k5, k6);
#else
    return geosun::splat::core::pinhole::compute_pinhole_max_r2<float>(k1, k2, k3, k4, k5, k6);
#endif
}

template <size_t N_MAX_UNDISTORTION_ITERATIONS = 15>
struct OpenCVPinholeCameraModel
    : BaseCameraModel<OpenCVPinholeCameraModel<N_MAX_UNDISTORTION_ITERATIONS>> {
    // OpenCV-compatible pinhole camera model

    using Base = BaseCameraModel<
        OpenCVPinholeCameraModel<N_MAX_UNDISTORTION_ITERATIONS>>;

    struct Parameters : Base::Parameters {
        std::array<float, 2> principal_point;
        std::array<float, 2> focal_length;
        std::array<float, 6> radial_coeffs = {0.f};
        std::array<float, 2> tangential_coeffs = {0.f};
        std::array<float, 4> thin_prism_coeffs = {0.f};
    };

    __device__ OpenCVPinholeCameraModel(
        Parameters const& parameters,
        float stop_undistortion_square_error_px2 = 1e-12)
        : parameters(parameters),
          undistortion_stop_square_error_px2(stop_undistortion_square_error_px2) {
        auto const& k = parameters.radial_coeffs;
        if (k[0] == 0.f && k[1] == 0.f && k[2] == 0.f &&
            k[3] == 0.f && k[4] == 0.f && k[5] == 0.f) {
            max_r2 = 100.f;
        } else {
            max_r2 = compute_pinhole_max_r2_helper(k[0], k[1], k[2], k[3], k[4], k[5]);
        }
    }

    Parameters parameters;
    float undistortion_stop_square_error_px2;
    float max_r2;

    struct DistortionReturn {
        float icD;
        glm::fvec2 delta;
        float r2;
        bool valid_radial;
    };

    inline __device__ bool is_radial_monotonic_at(float r2) const {
        if (!(r2 >= 0.f && r2 < max_r2) || !isfinite(r2)) {
            return false;
        }
        auto const& k = parameters.radial_coeffs;
        const float alpha = 1.f + r2 * (k[0] + r2 * (k[1] + r2 * k[2]));
        const float beta = 1.f + r2 * (k[3] + r2 * (k[4] + r2 * k[5]));
        if (!(beta > 1e-4f) || !isfinite(alpha) || !isfinite(beta)) {
            return false;
        }
        const float d = alpha / beta;
        if (!(d > 1e-3f) || !isfinite(d)) {
            return false;
        }
        const float alpha_r = k[0] + r2 * (2.f * k[1] + r2 * (3.f * k[2]));
        const float beta_r = k[3] + r2 * (2.f * k[4] + r2 * (3.f * k[5]));
        const float d_r = (alpha_r * beta - alpha * beta_r) / (beta * beta);
        const float dr_d_dr = d + 2.f * r2 * d_r;
        return (dr_d_dr > 1e-3f) && isfinite(dr_d_dr);
    }

    inline __device__ auto compute_distortion(glm::fvec2 const& uv) const -> DistortionReturn {
        // Computes the radial, tangential, and thin-prism distortion given the
        // camera ray
        auto const uv_squared = glm::fvec2(uv[0] * uv[0], uv[1] * uv[1]);
        auto const r2 = uv_squared.x + uv_squared.y;
        auto const a1 = 2.f * uv[0] * uv[1];
        auto const a2 = r2 + 2.f * uv_squared.x;
        auto const a3 = r2 + 2.f * uv_squared.y;

        auto const icD_numerator =
            1.f + r2 * (parameters.radial_coeffs[0] +
                        r2 * (parameters.radial_coeffs[1] +
                              r2 * parameters.radial_coeffs[2]));
        auto const icD_denominator =
            1.f + r2 * (parameters.radial_coeffs[3] +
                        r2 * (parameters.radial_coeffs[4] +
                              r2 * parameters.radial_coeffs[5]));
        auto const icD = icD_numerator / icD_denominator;

        auto const delta_x = parameters.tangential_coeffs[0] * a1 +
                             parameters.tangential_coeffs[1] * a2 +
                             r2 * (parameters.thin_prism_coeffs[0] +
                                   r2 * parameters.thin_prism_coeffs[1]);
        auto const delta_y = parameters.tangential_coeffs[0] * a3 +
                             parameters.tangential_coeffs[1] * a1 +
                             r2 * (parameters.thin_prism_coeffs[2] +
                                   r2 * parameters.thin_prism_coeffs[3]);

        const bool valid_radial = is_radial_monotonic_at(r2);

        return {icD, glm::fvec2{delta_x, delta_y}, r2, valid_radial};
    }

    inline __device__ auto camera_ray_to_image_point(
        glm::fvec3 const& cam_ray, float margin_factor) const -> typename Base::ImagePointReturn {
        auto image_point = glm::fvec2{0.f, 0.f};

        // Treat all the points behind the camera plane to invalid / projecting
        // to origin
        if (cam_ray.z <= 0.f)
            return {image_point, false};

        // Evalutate distortion
        auto const uv_normalized = glm::fvec2(cam_ray.x, cam_ray.y) / cam_ray.z;
        auto const distortion = compute_distortion(uv_normalized);
        auto const icD = distortion.icD;
        auto const& delta = distortion.delta;

        // Require positive denominator, positive radial scale, and strictly positive
        // radial derivative dr_d/dr > 0 so forward projection matches the monotonic domain
        // of unprojection without clipping strong physical barrel lenses at icD = 0.8.
        auto const valid_radial = distortion.valid_radial;

        // Project using ideal pinhole model (apply radial / tangential /
        // thin-prism distortions) in case radial distortion is within limits
        auto const uvND = icD * uv_normalized + delta;
        // if (valid_radial) {
        image_point =
            uvND * glm::fvec2(
                       parameters.focal_length[0], parameters.focal_length[1]) +
            glm::fvec2(
                parameters.principal_point[0], parameters.principal_point[1]);
        // } else {
        //     // If the radial distortion is out-of-limits, the computed
        //     // coordinates will be unreasonable (might even flip signs) -
        //     check
        //     // on which side of the image we overshoot, and set the
        //     coordinates
        //     // out of the image bounds accordingly. The coordinates will be
        //     // clipped to viable range and direction but the exact values
        //     cannot
        //     // be trusted / are still invalid
        //     auto const roi_clipping_radius =
        //         std::hypotf(parameters.resolution[0],
        //         parameters.resolution[1]);
        //     image_point =
        //         (roi_clipping_radius / std::sqrt(r2)) * uv_normalized +
        //         glm::fvec2(
        //             parameters.principal_point[0],
        //             parameters.principal_point[1]
        //         );
        // }

        // Check if the image points fall within the image, set points that have
        // too large distortion or fall outside the image sensor to invalid
        auto valid = valid_radial;
        valid &= image_point_in_image_bounds_margin(
            image_point, parameters.resolution, margin_factor);

        return {image_point, valid};
    }

    struct JacobianReturn {
        float fx, fy, fx_x, fx_y, fy_x, fy_y, valid_flag;
    };

    inline __device__ auto compute_residual_and_jacobian(
        float x, float y, float xd, float yd) const -> JacobianReturn {
        auto const& radial = parameters.radial_coeffs;
        auto const k1 = radial[0];
        auto const k2 = radial[1];
        auto const k3 = radial[2];
        auto const k4 = radial[3];
        auto const k5 = radial[4];
        auto const k6 = radial[5];
        auto const& tangential = parameters.tangential_coeffs;
        auto const p1 = tangential[0];
        auto const p2 = tangential[1];
        auto const& thin_prism = parameters.thin_prism_coeffs;
        auto const s1 = thin_prism[0];
        auto const s2 = thin_prism[1];
        auto const s3 = thin_prism[2];
        auto const s4 = thin_prism[3];

        // let r(x, y) = x^2 + y^2;
        //     alpha(x, y) = 1 + k1 * r(x, y) + k2 * r(x, y) ^2 + k3 * r(x,
        //     y)^3; beta(x, y) = 1 + k4 * r(x, y) + k5 * r(x, y) ^2 + k6 * r(x,
        //     y)^3; d(x, y) = alpha(x, y) / beta(x, y);
        const float r = x * x + y * y;
        if (!(r >= 0.f && r < max_r2) || !isfinite(r)) {
            return {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, false};
        }
        const float r2 = r * r;
        const float alpha = 1.0f + r * (k1 + r * (k2 + r * k3));
        const float beta = 1.0f + r * (k4 + r * (k5 + r * k6));
        if (!(beta > 1e-4f) || !isfinite(alpha) || !isfinite(beta)) {
            return {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, false};
        }
        const float d = alpha / beta; // icD

        // Reject flipped or non-monotonic radial distortion matching camera_ray_to_image_point.
        if (!(d > 1e-3f) || !isfinite(d)) {
            return {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, false};
        }

        // Compute derivative of alpha, beta over r.
        const float alpha_r = k1 + r * (2.0f * k2 + r * (3.0f * k3));
        const float beta_r = k4 + r * (2.0f * k5 + r * (3.0f * k6));

        // Compute derivative of d over [x, y]
        const float d_r = (alpha_r * beta - alpha * beta_r) / (beta * beta);
        const float dr_d_dr = d + 2.0f * r * d_r;
        if (!(dr_d_dr > 1e-3f) || !isfinite(dr_d_dr)) {
            return {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, false};
        }

        // We are looking for a solution that satisfies fx(x, y) = fy(x, y) = 0.
        float fx = d * x + 2.0f * p1 * x * y + p2 * (r + 2.0f * x * x) + s1 * r +
                   s2 * r2 - xd;
        float fy = d * y + 2.0f * p2 * x * y + p1 * (r + 2.0f * y * y) + s3 * r +
                   s4 * r2 - yd;

        const float d_x = 2.0f * x * d_r;
        const float d_y = 2.0f * y * d_r;

        // Compute derivative of fx over x and y.
        float fx_x = d + d_x * x + 2.0f * p1 * y + 6.0f * p2 * x;
        fx_x += 2.0f * x * (s1 + 2.0f * s2 * r);
        float fx_y = d_y * x + 2.0f * p1 * x + 2.0f * p2 * y;
        fx_y += 2.0f * y * (s1 + 2.0f * s2 * r);

        // Compute derivative of fy over x and y.
        float fy_x = d_x * y + 2.0f * p2 * y + 2.0f * p1 * x;
        fy_x += 2.0f * x * (s3 + 2.0f * s4 * r);
        float fy_y = d + d_y * y + 2.0f * p2 * x + 6.0f * p1 * y;
        fy_y += 2.0f * y * (s3 + 2.0f * s4 * r);

        return {fx, fy, fx_x, fx_y, fy_x, fy_y, true};
    }

    inline __device__ glm::fvec2 compute_undistortion_newton(
        glm::fvec2 const& image_point, bool& converged) const {
        // Iteratively undistorts the image point using damped backtracking Newton
        // so wide-angle barrel/pincushion corners converge monotonically without
        // overshooting into radial foldback regions.
        auto const uv_0 =
            (image_point -
             glm::fvec2{
                 parameters.principal_point[0], parameters.principal_point[1]}) /
            glm::fvec2{parameters.focal_length[0], parameters.focal_length[1]};

        const float xd = uv_0.x, yd = uv_0.y;
        float x = xd, y = yd;
        constexpr float eps = 1e-6f;
        constexpr float res2_tol = 1e-11f;
        converged = false;
        auto residual = compute_residual_and_jacobian(x, y, xd, yd);
        if (!residual.valid_flag) {
            x = 0.f;
            y = 0.f;
            residual = compute_residual_and_jacobian(x, y, xd, yd);
        }
        for (size_t iter = 0; iter < N_MAX_UNDISTORTION_ITERATIONS && residual.valid_flag; ++iter) {
            const float res2 = residual.fx * residual.fx + residual.fy * residual.fy;
            if (res2 <= res2_tol) {
                converged = true;
                break;
            }
            // det = fx_y * fy_x - fx_x * fy_y = -det(J); require orientation-preserving det(J) > eps.
            const float det = residual.fx_y * residual.fy_x - residual.fx_x * residual.fy_y;
            if (!(-det > eps) || !isfinite(det)) {
                break;
            }
            const float dx = (residual.fx * residual.fy_y - residual.fy * residual.fx_y) / det;
            const float dy = (residual.fy * residual.fx_x - residual.fx * residual.fy_x) / det;
            if (!isfinite(dx) || !isfinite(dy)) {
                break;
            }
            float step = 1.0f;
            bool accepted = false;
            for (int ls = 0; ls < 6; ++ls) {
                const float nx = x + step * dx;
                const float ny = y + step * dy;
                const auto next_res = compute_residual_and_jacobian(nx, ny, xd, yd);
                if (next_res.valid_flag) {
                    const float next_res2 = next_res.fx * next_res.fx + next_res.fy * next_res.fy;
                    if (next_res2 < res2 || next_res2 <= res2_tol) {
                        x = nx;
                        y = ny;
                        residual = next_res;
                        accepted = true;
                        break;
                    }
                }
                step *= 0.5f;
            }
            if (!accepted) {
                break;
            }
            const float next_res2 = residual.fx * residual.fx + residual.fy * residual.fy;
            if ((fabsf(step * dx) < eps && fabsf(step * dy) < eps && next_res2 < 1e-8f) ||
                next_res2 <= res2_tol) {
                converged = true;
                break;
            }
        }
        return {x, y};
    }

    inline __device__ CameraRay image_point_to_camera_ray(glm::fvec2 image_point) const {
        bool valid;
        auto uv = compute_undistortion_newton(image_point, valid);

        // Unproject the undistorted image point to camera ray
        auto const camera_ray = glm::fvec3{uv.x, uv.y, 1.f};

        // Make sure ray is normalized
        return {camera_ray / length(camera_ray), valid};
    }
};

#define PI 3.14159265358979323846f

// Delegate OpenCV fisheye turning-point and bounded inverse solvers to the shared core header.
// Keep the rare device-side fallback out-of-line so the FP64 Rolle/Newton loops never bloat
// caller kernels' instruction size or perturb NVCC inlining budgets on hot projection loops.
#ifdef __CUDACC__
__device__ __noinline__ static float compute_fisheye_max_angle_device(
    float k1_f, float k2_f, float k3_f, float k4_f, float max_distorted_radius_f) {
    return geosun::splat::core::fisheye::compute_fisheye_max_angle<float>(
        k1_f, k2_f, k3_f, k4_f, max_distorted_radius_f);
}
#endif

inline __host__ __device__ float compute_fisheye_max_angle(
    float k1_f, float k2_f, float k3_f, float k4_f, float max_distorted_radius_f) {
#ifdef __CUDA_ARCH__
    return compute_fisheye_max_angle_device(k1_f, k2_f, k3_f, k4_f, max_distorted_radius_f);
#else
    return geosun::splat::core::fisheye::compute_fisheye_max_angle<float>(
        k1_f, k2_f, k3_f, k4_f, max_distorted_radius_f);
#endif
}

template <size_t N_NEWTON_ITERATIONS>
inline __host__ __device__ float eval_fisheye_inverse_bounded(
    std::array<float, 5> const& forward_poly_odd,
    std::array<float, 5> const& dforward_poly_even,
    float init_slope,
    float max_angle,
    float max_normalized_dist,
    float target_delta,
    bool& converged) {
    return geosun::splat::core::fisheye::eval_fisheye_inverse_bounded<N_NEWTON_ITERATIONS, float>(
        forward_poly_odd, dforward_poly_even, init_slope, max_angle, max_normalized_dist, target_delta, converged);
}

template <size_t N_NEWTON_ITERATIONS = 20>
struct OpenCVFisheyeCameraModel
    : BaseCameraModel<OpenCVFisheyeCameraModel<N_NEWTON_ITERATIONS>> {
    // OpenCV-compatible fisheye camera model

    using Base = BaseCameraModel<OpenCVFisheyeCameraModel<N_NEWTON_ITERATIONS>>;

    struct Parameters : Base::Parameters {
        std::array<float, 2> principal_point;
        std::array<float, 2> focal_length;
        std::array<float, 4> radial_coeffs = {0.f};
    };

    __host__ __device__ OpenCVFisheyeCameraModel(
        Parameters const& parameters, float min_2d_norm = 1e-6f, float precomputed_max_angle = -1.f)
        : parameters(parameters),
          min_2d_norm(min_2d_norm) {
        // initialize ninth-degree odd-only forward polynomial (mapping angles
        // to normalized distances) theta + k1*theta^3 + k2*theta^5 + k3*theta^7
        // + k4*theta^9
        auto const& radial = parameters.radial_coeffs;
        auto const k1 = radial[0];
        auto const k2 = radial[1];
        auto const k3 = radial[2];
        auto const k4 = radial[3];
        forward_poly_odd = {1.f, k1, k2, k3, k4};

        // eighth-degree differential of forward polynomial 1 + 3*k1*theta^2 +
        // 5*k2*theta^4 + 7*k3*theta^6 + 9*k4*theta^8
        dforward_poly_even = {1, 3 * k1, 5 * k2, 7 * k3, 9 * k4};

        if (precomputed_max_angle > 0.f) {
            max_angle = precomputed_max_angle;
        } else {
            auto const max_diag_x =
                max(parameters.resolution[0] - parameters.principal_point[0],
                    parameters.principal_point[0]);
            auto const max_diag_y =
                max(parameters.resolution[1] - parameters.principal_point[1],
                    parameters.principal_point[1]);
            auto const max_radius_pixels =
                std::sqrt(max_diag_x * max_diag_x + max_diag_y * max_diag_y);
            auto const max_distorted_radius =
                max(max_radius_pixels / parameters.focal_length[0],
                    max_radius_pixels / parameters.focal_length[1]);

            max_angle = compute_fisheye_max_angle(k1, k2, k3, k4, max_distorted_radius);
        }
        max_normalized_dist = eval_poly_odd_horner(forward_poly_odd, max_angle);
        approx_backward_poly = {0.f, max_normalized_dist > 0.f ? (max_angle / max_normalized_dist) : 1.f};
    }

    Parameters parameters;
    float min_2d_norm;
    std::array<float, 5> forward_poly_odd;
    std::array<float, 5> dforward_poly_even;
    std::array<float, 2> approx_backward_poly;
    float max_angle;
    float max_normalized_dist;

    inline __device__ auto camera_ray_to_image_point(
        glm::fvec3 const& cam_ray, float margin_factor) const -> typename Base::ImagePointReturn {
        // A fisheye ray may lie behind the camera plane. Only the rear
        // optical axis has no unique image azimuth.
        if (cam_ray.z <= 0.f && cam_ray.x == 0.f && cam_ray.y == 0.f)
            return {{0.f, 0.f}, false};

        // Make sure norm is non-vanishing (norm vanishes for points along the
        // principal-axis)
        auto cam_ray_xy_norm = numerically_stable_norm2(cam_ray.x, cam_ray.y);
        if (cam_ray_xy_norm <= 0.f)
            cam_ray_xy_norm = std::numeric_limits<float>::epsilon();

        auto const theta_full = std::atan2(cam_ray_xy_norm, cam_ray.z);

        // Limit angles to max_angle to prevent projected points to leave valid
        // cone around max_angle. In particular for omnidirectional cameras,
        // this prevents points outside the FOV to be wrongly projected to
        // in-image-domain points because of badly constrained polynomials
        // outside the effective FOV (which is different to the image
        // boundaries).
        //
        // These FOV-clamped projections will be marked as *invalid*
        auto const theta = theta_full < max_angle ? theta_full : max_angle;

        // Evaluate forward polynomial (correspond to the radial distances to
        // the principal point in the normalized image domain (up to focal
        // length scales))
        auto const delta =
            eval_poly_odd_horner(forward_poly_odd, theta) / cam_ray_xy_norm;

        // Negative delta means the distortion makes point flipped across the
        // image center. This cannot be produced by real lenses.
        if (delta <= 0.f) {
            return {{0.f, 0.f}, false};
        }

        auto const image_point = glm::fvec2{
            parameters.focal_length[0] * delta * cam_ray.x +
                parameters.principal_point[0],
            parameters.focal_length[1] * delta * cam_ray.y +
                parameters.principal_point[1]};

        // auto point = glm::fvec2{
        //     cam_ray.x / cam_ray.z, // * parameters.focal_length[0] +
        //     parameters.principal_point[0], cam_ray.y / cam_ray.z // *
        //     parameters.focal_length[1] + parameters.principal_point[1]
        // };
        // printf("point: %f, %f; theta_full: %f, theta: %f, delta: %f,
        // max_angle: %f, image_point: %f, %f, cam_ray: %f, %f, %f\n",
        //     point.x, point.y, theta_full, theta, delta,
        //     max_angle, image_point.x, image_point.y,
        //     cam_ray.x, cam_ray.y, cam_ray.z
        // );
        // printf("parameters: %f, %f, %f, %f\n",
        //     parameters.focal_length[0], parameters.focal_length[1],
        //     parameters.principal_point[0], parameters.principal_point[1]
        // );

        auto valid = true;
        valid &= image_point_in_image_bounds_margin(
            image_point, parameters.resolution, margin_factor);
        valid &=
            theta_full < max_angle; // explicitly check for strictly smaller angles
                                    // to classify FOV-clamped points as invalid

        return {image_point, valid};
    }

    inline __device__ CameraRay image_point_to_camera_ray(glm::fvec2 image_point) const {
        // Normalize the image point coordinates
        auto const uv =
            (image_point -
             glm::fvec2{
                 parameters.principal_point[0], parameters.principal_point[1]}) /
            glm::fvec2{parameters.focal_length[0], parameters.focal_length[1]};

        // Compute the radial distance from the principal point
        auto const delta = length(uv);

        // Evaluate the inverse polynomial to find the angle theta
        bool converged = false;
        auto const theta = eval_fisheye_inverse_bounded<N_NEWTON_ITERATIONS>(
            forward_poly_odd,
            dforward_poly_even,
            approx_backward_poly[1],
            max_angle,
            max_normalized_dist,
            delta,
            converged);

        // Flipped points is not physically meaningful.
        if (theta < 0.f || theta >= max_angle || !converged) {
            return {glm::fvec3{0.f, 0.f, 1.f}, false};
        }

        // Compute the camera ray and set the ones at the image center to
        // [0,0,1]
        if (delta >= min_2d_norm) {
            // Scale the uv coordinates by the sine of the angle theta
            auto const scale_factor = std::sin(theta) / delta;
            return {
                glm::fvec3{
                    scale_factor * uv.x, scale_factor * uv.y, std::cos(theta)},
                true};
        } else {
            // For points at the image center, return a ray pointing straight
            // ahead
            return {glm::fvec3{0.f, 0.f, 1.f}, true};
        }
    }
};

struct EquirectangularCameraModel : BaseCameraModel<EquirectangularCameraModel> {

    using Base = BaseCameraModel<EquirectangularCameraModel>;

    __host__ __device__ EquirectangularCameraModel(Parameters const& parameters)
        : parameters(parameters) {}

    Parameters parameters;

    inline __device__ auto camera_ray_to_image_point(glm::fvec3 const& cam_ray, float margin_factor) const -> typename Base::ImagePointReturn {
        auto const ray_len = length(cam_ray);
        if (!(ray_len > 0.f) || !isfinite(ray_len)) {
            return {{0.f, 0.f}, false};
        }
        auto azimuth = std::atan2(cam_ray.x, cam_ray.z);
        auto sin_elev = fminf(1.0f, fmaxf(-1.0f, cam_ray.y / ray_len));
        auto elevation = std::asin(sin_elev);

        auto px = (azimuth / (2.0f * PI) + 0.5f) * parameters.resolution[0];
        auto py = (elevation / PI + 0.5f) * parameters.resolution[1];
        auto p = glm::fvec2(px, py);
        auto valid = isfinite(p.x) && isfinite(p.y);
        valid &= image_point_in_image_bounds_margin(
            p, parameters.resolution, margin_factor);

        return {p, valid};
    }

    inline __device__ CameraRay image_point_to_camera_ray(glm::fvec2 image_point) const {
        auto azimuth = 2.0 * PI * (image_point.x / static_cast<float>(parameters.resolution[0]) - 0.5);
        auto elevation = PI * (image_point.y / static_cast<float>(parameters.resolution[1]) - 0.5);

        auto dx = cos(elevation) * sin(azimuth);
        auto dy = sin(elevation);
        auto dz = cos(azimuth) * cos(elevation);
        auto ray = glm::fvec3(dx, dy, dz);
        return {ray / length(ray), true};
    }
};

// COLMAP THIN_PRISM_FISHEYE: fisheye + tangential + thin prism distortion
template <size_t N_NEWTON_ITERATIONS = 20, size_t N_UNDISTORT_ITERATIONS = 5>
struct ThinPrismFisheyeCameraModel
    : BaseCameraModel<ThinPrismFisheyeCameraModel<N_NEWTON_ITERATIONS, N_UNDISTORT_ITERATIONS>> {

    using Base = BaseCameraModel<ThinPrismFisheyeCameraModel<N_NEWTON_ITERATIONS, N_UNDISTORT_ITERATIONS>>;

    struct Parameters : Base::Parameters {
        std::array<float, 2> principal_point;
        std::array<float, 2> focal_length;
        std::array<float, 4> radial_coeffs = {0.f};     // k1, k2, k3, k4
        std::array<float, 4> thin_prism_coeffs = {0.f}; // p1, p2, sx1, sy1
    };

    __host__ __device__ ThinPrismFisheyeCameraModel(
        Parameters const& parameters, float min_2d_norm = 1e-6f, float precomputed_max_angle = -1.f)
        : parameters(parameters),
          min_2d_norm(min_2d_norm) {
        auto const& radial = parameters.radial_coeffs;
        auto const k1 = radial[0];
        auto const k2 = radial[1];
        auto const k3 = radial[2];
        auto const k4 = radial[3];
        forward_poly_odd = {1.f, k1, k2, k3, k4};
        dforward_poly_even = {1, 3 * k1, 5 * k2, 7 * k3, 9 * k4};

        if (precomputed_max_angle > 0.f) {
            max_angle = precomputed_max_angle;
        } else {
            auto const max_diag_x =
                max(parameters.resolution[0] - parameters.principal_point[0],
                    parameters.principal_point[0]);
            auto const max_diag_y =
                max(parameters.resolution[1] - parameters.principal_point[1],
                    parameters.principal_point[1]);
            auto const max_radius_pixels =
                std::sqrt(max_diag_x * max_diag_x + max_diag_y * max_diag_y);
            auto const max_distorted_radius =
                max(max_radius_pixels / parameters.focal_length[0],
                    max_radius_pixels / parameters.focal_length[1]);

            max_angle = compute_fisheye_max_angle(k1, k2, k3, k4, max_distorted_radius);
        }
        max_normalized_dist = eval_poly_odd_horner(forward_poly_odd, max_angle);
        approx_backward_poly = {0.f, max_normalized_dist > 0.f ? (max_angle / max_normalized_dist) : 1.f};
    }

    Parameters parameters;
    float min_2d_norm;
    std::array<float, 5> forward_poly_odd;
    std::array<float, 5> dforward_poly_even;
    std::array<float, 2> approx_backward_poly;
    float max_angle;
    float max_normalized_dist;

    inline __device__ auto camera_ray_to_image_point(
        glm::fvec3 const& cam_ray, float margin_factor) const -> typename Base::ImagePointReturn {
        // A fisheye ray may lie behind the camera plane. Only the rear
        // optical axis has no unique image azimuth.
        if (cam_ray.z <= 0.f && cam_ray.x == 0.f && cam_ray.y == 0.f)
            return {{0.f, 0.f}, false};

        auto cam_ray_xy_norm = numerically_stable_norm2(cam_ray.x, cam_ray.y);
        if (cam_ray_xy_norm <= 0.f)
            cam_ray_xy_norm = std::numeric_limits<float>::epsilon();

        auto const theta_full = std::atan2(cam_ray_xy_norm, cam_ray.z);
        auto const theta = theta_full < max_angle ? theta_full : max_angle;

        // Fisheye radial distortion
        auto const thetad = eval_poly_odd_horner(forward_poly_odd, theta);
        if (thetad <= 0.f)
            return {{0.f, 0.f}, false};

        // As in COLMAP, the tangential and prism terms act on the theta-scaled point, not on the
        // radially distorted one.
        auto const theta_point = glm::fvec2{cam_ray.x, cam_ray.y} * (theta / cam_ray_xy_norm);
        auto const prism = thin_prism_terms(theta_point);
        auto const radial_scale = thetad / cam_ray_xy_norm;
        auto const x_dist = radial_scale * cam_ray.x + prism.x;
        auto const y_dist = radial_scale * cam_ray.y + prism.y;

        auto const image_point = glm::fvec2{
            parameters.focal_length[0] * x_dist + parameters.principal_point[0],
            parameters.focal_length[1] * y_dist + parameters.principal_point[1]};

        auto valid = true;
        valid &= image_point_in_image_bounds_margin(
            image_point, parameters.resolution, margin_factor);
        valid &= theta_full < max_angle;

        return {image_point, valid};
    }

    inline __device__ CameraRay image_point_to_camera_ray(glm::fvec2 image_point) const {
        auto uv = (image_point - glm::fvec2{parameters.principal_point[0],
                                            parameters.principal_point[1]}) /
                  glm::fvec2{parameters.focal_length[0], parameters.focal_length[1]};

        // Fixed point on the theta-scaled point p: uv = radial(p) + prism(p).
        auto radially_distorted = uv;
        auto theta_point = glm::fvec2{0.f, 0.f};
        float theta = 0.f;
        for (size_t i = 0; i <= N_UNDISTORT_ITERATIONS; ++i) {
            if (i > 0)
                radially_distorted = uv - thin_prism_terms(theta_point);
            auto const thetad = length(radially_distorted);
            bool converged = false;
            theta = eval_fisheye_inverse_bounded<N_NEWTON_ITERATIONS>(
                forward_poly_odd,
                dforward_poly_even,
                approx_backward_poly[1],
                max_angle,
                max_normalized_dist,
                thetad,
                converged);
            if (theta < 0.f || theta >= max_angle || !converged) {
                return {glm::fvec3{0.f, 0.f, 1.f}, false};
            }
            theta_point = thetad >= min_2d_norm ? radially_distorted * (theta / thetad) : glm::fvec2{0.f, 0.f};
        }
        if (theta >= min_2d_norm) {
            auto const scale_factor = std::sin(theta) / theta;
            return {glm::fvec3{scale_factor * theta_point.x, scale_factor * theta_point.y, std::cos(theta)}, true};
        } else {
            return {glm::fvec3{0.f, 0.f, 1.f}, true};
        }
    }

    // COLMAP ThinPrismFisheyeCameraModel tangential and prism terms of a theta-scaled point.
    inline __device__ glm::fvec2 thin_prism_terms(glm::fvec2 const& point) const {
        auto const& thin_prism = parameters.thin_prism_coeffs;
        auto const p1 = thin_prism[0];
        auto const p2 = thin_prism[1];
        auto const sx1 = thin_prism[2];
        auto const sy1 = thin_prism[3];
        auto const r2 = point.x * point.x + point.y * point.y;
        return {2.f * p1 * point.x * point.y + p2 * (r2 + 2.f * point.x * point.x) + sx1 * r2,
                p1 * (r2 + 2.f * point.y * point.y) + 2.f * p2 * point.x * point.y + sy1 * r2};
    }
};

// ---------------------------------------------------------------------------------------------

// Gaussian projections

// The approximation of a transformed distribution is performed by an
// UnscentedTransform, which is based on the idea to approximate the transformed
// distribution's momements by mapping a set of sigma points, which are sampled
// according to the input distribution.
//
// In general, unscented transform are *derivative-free* and provide an
// attractive compromisse in terms of accuracy (better approximation quality
// than simple linearized distribution updates) and are faster to evaluate
// compared to more accurate estimations (like Monte Carlo simulations), as they
// provide a "guided" selection of the sample points to transform and require
// much less transformation function evaluations.

// See
//
// - "Some Relations Between Extended and Unscented Kalman Filters" - Gustafsson
// and Hendeby 2012
// - "On Unscented Kalman Filtering for State Estimation of Continuous-Time
// Nonlinear Systems" - Särkkä 2007
//
// for references

struct SigmaPoints {
    std::array<glm::fvec3, 2 * 3 + 1> points;
    std::array<float, 2 * 3 + 1> weights_mean;
    std::array<float, 2 * 3 + 1> weights_covariance;
};

inline __device__ auto world_gaussian_sigma_points(
    UnscentedTransformParameters const& unscented_transform_parameters,
    glm::fvec3 const& gaussian_world_mean,
    glm::fvec3 const& gaussian_world_scale,
    glm::fquat const& gaussian_world_rot) -> SigmaPoints {
    size_t constexpr static D = 3;
    auto const& alpha = unscented_transform_parameters.alpha;
    auto const& beta = unscented_transform_parameters.beta;
    auto const& kappa = unscented_transform_parameters.kappa;
    auto const lambda = alpha * alpha * (D + kappa) - D;

    // Compute rotation matrix R from quaternion (scaling matrix S is diag(s_i))
    glm::fmat3 R = glm::mat3_cast(gaussian_world_rot);

    // The _factored_ Gaussian covariance parametrization C = (S * R)^T * (S *
    // R) provides a closed form of it's SVD C = U * Σ * U^T with U = R^T and Σ
    // = S^T*S = diag((s_i)^2).

    // Use this closed form SVD to compute sigma points and weights from a (D +
    // lambda)-scaled covariance C (cf. "On Unscented Kalman Filtering for State
    // Estimation of Continuous-Time Nonlinear Systems" - Särkkä 2007). In
    // particular, this means that the singular values are given by σ_i = s_i
    // and the singular vectors u_i are the columns of R
    auto ret = SigmaPoints{};

    ret.points[0] = gaussian_world_mean;

#pragma unroll
    for (auto i = 0u; i < D; ++i) {
        auto const delta =
            std::sqrt(D + lambda) * gaussian_world_scale[i] * R[i];
        // "m + sqrt((n+lambda)*C)_i"
        ret.points[i + 1] = gaussian_world_mean + delta;
        // "m - sqrt((n+lambda)*C)_i"
        ret.points[i + 1 + D] = gaussian_world_mean - delta;
    }

    // Compute weights
    ret.weights_mean[0] = lambda / (D + lambda);
    ret.weights_covariance[0] =
        lambda / (D + lambda) + (1 - alpha * alpha + beta);

#pragma unroll
    for (auto i = 0u; i < 2 * D; ++i) {
        ret.weights_mean[i + 1] = 1 / (2 * (D + lambda));
        ret.weights_covariance[i + 1] = 1 / (2 * (D + lambda));
    }

    return ret;
}

template <class CameraModel>
inline __device__ glm::fvec2 camera_image_diff(
    CameraModel const& camera_model,
    glm::fvec2 const& p,
    glm::fvec2 const& p0) {
    glm::fvec2 d = p - p0;
    if constexpr (std::is_same_v<CameraModel, EquirectangularCameraModel>) {
        const float w = static_cast<float>(camera_model.parameters.resolution[0]);
        if (w > 0.f) {
            d.x -= w * rintf(d.x / w);
        }
    }
    return d;
}

template <class CameraModel>
inline __device__ glm::fvec2 wrap_camera_image_point(
    CameraModel const& camera_model,
    glm::fvec2 p) {
    if constexpr (std::is_same_v<CameraModel, EquirectangularCameraModel>) {
        const float w = static_cast<float>(camera_model.parameters.resolution[0]);
        if (w > 0.f) {
            p.x -= w * floorf(p.x / w);
            if (p.x >= w) {
                p.x = 0.f;
            }
        }
    }
    return p;
}

template <class CameraModel>
inline __device__ bool is_equirectangular_polar_jump(
    CameraModel const& camera_model,
    glm::fvec2 const& d) {
    if constexpr (std::is_same_v<CameraModel, EquirectangularCameraModel>) {
        const float w = static_cast<float>(camera_model.parameters.resolution[0]);
        return w > 0.f && fabsf(d.x) > 0.25f * w;
    } else {
        return false;
    }
}

template <class CameraModel>
inline __device__ void apply_equirectangular_polar_cap(
    CameraModel const& camera_model,
    float ref_y,
    float raw_cov_yy,
    glm::fvec2& image_mean,
    glm::fmat2& image_covariance) {
    if constexpr (std::is_same_v<CameraModel, EquirectangularCameraModel>) {
        const float w = static_cast<float>(camera_model.parameters.resolution[0]);
        if (w > 0.f) {
            // Sigma points straddling zenith/nadir span all azimuths [0, W) with a +-pi jump,
            // while elevation has a cone cusp whose UT 2nd-order delta_mean blows up as O(1/alpha).
            // Center horizontally across [0, W) and retain the alpha-invariant vertical variance.
            const float sigma_x = (0.5f * w) / 3.33f;
            image_mean.x = 0.5f * w;
            image_mean.y = ref_y;
            image_covariance[0][0] = sigma_x * sigma_x;
            image_covariance[0][1] = 0.f;
            image_covariance[1][0] = 0.f;
            image_covariance[1][1] = raw_cov_yy;
        }
    }
}

struct ImageGaussianReturn {
    glm::fvec2 mean;
    glm::fmat2 covariance;
    bool valid;
};

template <class CameraModel>
inline __device__ auto
world_gaussian_to_image_gaussian_unscented_transform_shutter_pose(
    CameraModel const& camera_model,
    RollingShutterParameters const& rolling_shutter_parameters,
    UnscentedTransformParameters const& unscented_transform_parameters,
    glm::fvec3 const& gaussian_world_mean,
    glm::fvec3 const& gaussian_world_scale,
    glm::fquat const& gaussian_world_rot) -> ImageGaussianReturn {
    // Compute sigma points for input distribution
    auto const sigma_points = world_gaussian_sigma_points(
        unscented_transform_parameters,
        gaussian_world_mean,
        gaussian_world_scale,
        gaussian_world_rot);

    // Transform sigma points / compute approximation of output distribution via
    // p_0-centered relative differences so weights_mean[0] / weights_covariance[0]
    // cannot cancel against large image coordinates.
    bool point_valid_flags[2 * 3 + 1] = {};
    uint32_t valid_count = 0u;
    auto image_points = std::array<glm::fvec2, 2 * 3 + 1>{};
    float mean_relative_time = -1.f;
#pragma unroll
    for (auto i = 0u; i < std::size(image_points); ++i) {
        // Annotate with 'template' to avoid warning #174-D: expression has no effect.
        auto const projection =
            camera_model.template world_point_to_image_point_shutter_pose<>(
                sigma_points.points[i], rolling_shutter_parameters,
                unscented_transform_parameters.in_image_margin_factor,
                i == 0u ? &mean_relative_time : nullptr,
                i == 0u ? -1.f : mean_relative_time);
        auto const& image_point = projection.imagePoint;
        auto const point_valid = projection.valid_flag;

        if (unscented_transform_parameters.require_all_sigma_points_valid) {
            if (!point_valid) {
                return {glm::fvec2{0.f}, glm::fmat2{0.f}, false};
            }
        }
        point_valid_flags[i] = point_valid;
        if (point_valid) {
            ++valid_count;
            image_points[i] = {image_point.x, image_point.y};
        }
    }

    if (valid_count == 0u) {
        return {glm::fvec2{0.f}, glm::fmat2{0.f}, false};
    }

    const float w = sigma_points.weights_mean[1];
    const float w_delta =
        unscented_transform_parameters.beta -
        unscented_transform_parameters.alpha * unscented_transform_parameters.alpha;

    glm::fvec2 image_mean{0.f};
    glm::fmat2 image_covariance{0.f};

    if (valid_count == std::size(image_points)) {
        const glm::fvec2 p0 = image_points[0];
        glm::fvec2 d[7];
        d[0] = glm::fvec2{0.f};
        bool polar_jump = false;
#pragma unroll
        for (auto i = 1u; i < std::size(image_points); ++i) {
            d[i] = camera_image_diff(camera_model, image_points[i], p0);
            polar_jump |= is_equirectangular_polar_jump(camera_model, d[i]);
        }
        const glm::fvec2 sum_pairs = (d[1] + d[4]) + (d[2] + d[5]) + (d[3] + d[6]);
        const glm::fvec2 delta_mean = w * sum_pairs;
        image_mean = wrap_camera_image_point(camera_model, p0 + delta_mean);
#pragma unroll
        for (auto i = 1u; i < std::size(image_points); ++i) {
            image_covariance += w * glm::outerProduct(d[i], d[i]);
        }
        const float raw_cov_yy = image_covariance[1][1];
        image_covariance += w_delta * glm::outerProduct(delta_mean, delta_mean);
        if (polar_jump) {
            apply_equirectangular_polar_cap(camera_model, p0.y, raw_cov_yy, image_mean, image_covariance);
        }
    } else if (point_valid_flags[0]) {
        // Partial validity with valid center: symmetrically reflect half-valid axes across p0
        // and never read invalid {0, 0} projections.
        const glm::fvec2 p0 = image_points[0];
        glm::fvec2 sum_pairs{0.f};
        uint32_t valid_axes = 0u;
        bool polar_jump = false;
#pragma unroll
        for (auto k = 0u; k < 3u; ++k) {
            const uint32_t ip = 1u + k;
            const uint32_t in = 4u + k;
            if (point_valid_flags[ip] && point_valid_flags[in]) {
                const glm::fvec2 dp = camera_image_diff(camera_model, image_points[ip], p0);
                const glm::fvec2 dn = camera_image_diff(camera_model, image_points[in], p0);
                polar_jump |= is_equirectangular_polar_jump(camera_model, dp) ||
                              is_equirectangular_polar_jump(camera_model, dn);
                sum_pairs += (dp + dn);
                image_covariance += w * (glm::outerProduct(dp, dp) + glm::outerProduct(dn, dn));
                ++valid_axes;
            } else if (point_valid_flags[ip]) {
                const glm::fvec2 dp = camera_image_diff(camera_model, image_points[ip], p0);
                polar_jump |= is_equirectangular_polar_jump(camera_model, dp);
                image_covariance += (2.f * w) * glm::outerProduct(dp, dp);
                ++valid_axes;
            } else if (point_valid_flags[in]) {
                const glm::fvec2 dn = camera_image_diff(camera_model, image_points[in], p0);
                polar_jump |= is_equirectangular_polar_jump(camera_model, dn);
                image_covariance += (2.f * w) * glm::outerProduct(dn, dn);
                ++valid_axes;
            }
        }
        if (valid_axes == 0u) {
            return {glm::fvec2{0.f}, glm::fmat2{0.f}, false};
        }
        const glm::fvec2 delta_mean = w * sum_pairs;
        image_mean = wrap_camera_image_point(camera_model, p0 + delta_mean);
        const float raw_cov_yy = image_covariance[1][1];
        image_covariance += w_delta * glm::outerProduct(delta_mean, delta_mean);
        if (polar_jump) {
            apply_equirectangular_polar_cap(camera_model, p0.y, raw_cov_yy, image_mean, image_covariance);
        }
    } else {
        // Partial validity with invalid center: require >= 2 valid sigma points so covariance
        // is well-defined; unwrap relative to the first valid point and ignore invalid entries.
        if (valid_count < 2u) {
            return {glm::fvec2{0.f}, glm::fmat2{0.f}, false};
        }
        glm::fvec2 p_ref{0.f};
        bool has_ref = false;
        glm::fvec2 rel[7];
        glm::fvec2 sum_rel{0.f};
        bool polar_jump = false;
#pragma unroll
        for (auto i = 1u; i < std::size(image_points); ++i) {
            if (!point_valid_flags[i]) {
                continue;
            }
            if (!has_ref) {
                p_ref = image_points[i];
                has_ref = true;
            }
            rel[i] = camera_image_diff(camera_model, image_points[i], p_ref);
            polar_jump |= is_equirectangular_polar_jump(camera_model, rel[i]);
            sum_rel += rel[i];
        }
        const glm::fvec2 mean_rel = sum_rel / static_cast<float>(valid_count);
        image_mean = wrap_camera_image_point(camera_model, p_ref + mean_rel);
#pragma unroll
        for (auto i = 1u; i < std::size(image_points); ++i) {
            if (!point_valid_flags[i]) {
                continue;
            }
            const glm::fvec2 di = rel[i] - mean_rel;
            image_covariance += w * glm::outerProduct(di, di);
        }
        if (polar_jump) {
            apply_equirectangular_polar_cap(
                camera_model, image_mean.y, image_covariance[1][1], image_mean, image_covariance);
        }
    }

    const float cov_xy = 0.5f * (image_covariance[0][1] + image_covariance[1][0]);
    image_covariance[0][1] = cov_xy;
    image_covariance[1][0] = cov_xy;

    return {image_mean, image_covariance, true};
}

template <class CameraModel, bool kCompileRollingShutter = true, bool kUseFastRs = false>
inline __device__ auto
world_gaussian_to_image_gaussian_unscented_transform_from_p0(
    CameraModel const& camera_model,
    RollingShutterParameters const& rolling_shutter_parameters,
    UnscentedTransformParameters const& unscented_transform_parameters,
    glm::fvec3 const& gaussian_world_mean,
    glm::fvec3 const& gaussian_world_scale,
    glm::fquat const& gaussian_world_rot,
    glm::fvec2 const& p0,
    float mean_relative_time,
    glm::fmat3 const* precomp_R_start = nullptr,
    FastRollingShutter const* precomp_frs = nullptr) -> ImageGaussianReturn {
    size_t constexpr static D = 3;
    auto const& alpha = unscented_transform_parameters.alpha;
    auto const& kappa = unscented_transform_parameters.kappa;
    auto const lambda = alpha * alpha * (D + kappa) - D;
    auto const scale_factor = std::sqrt(D + lambda);
    glm::fmat3 const R = glm::mat3_cast(gaussian_world_rot);

    const float margin = unscented_transform_parameters.in_image_margin_factor;
    glm::fmat3 R_p0;
    glm::fvec3 c0;
    [[maybe_unused]] const bool is_global =
        (!kCompileRollingShutter) ||
        (!kUseFastRs && camera_model.parameters.shutter_type == ShutterType::GLOBAL);
    if constexpr (!kCompileRollingShutter) {
        R_p0 = (precomp_R_start != nullptr) ? *precomp_R_start : glm::mat3_cast(rolling_shutter_parameters.q_start);
        c0 = R_p0 * (gaussian_world_mean - rolling_shutter_parameters.c_start);
    } else if constexpr (kUseFastRs) {
        const auto qc_p0 = interpolate_shutter_qc_fast(mean_relative_time, *precomp_frs);
        R_p0 = glm::mat3_cast(qc_p0.q);
        c0 = R_p0 * (gaussian_world_mean - qc_p0.c);
    } else if (is_global) {
        R_p0 = (precomp_R_start != nullptr) ? *precomp_R_start : glm::mat3_cast(rolling_shutter_parameters.q_start);
        c0 = R_p0 * (gaussian_world_mean - rolling_shutter_parameters.c_start);
    } else if (precomp_frs != nullptr) {
        const auto qc_p0 = interpolate_shutter_qc_fast(mean_relative_time, *precomp_frs);
        R_p0 = glm::mat3_cast(qc_p0.q);
        c0 = R_p0 * (gaussian_world_mean - qc_p0.c);
    } else {
        const ShutterPose pose_p0 = interpolate_shutter_pose(mean_relative_time, rolling_shutter_parameters);
        R_p0 = glm::mat3_cast(pose_p0.q);
        c0 = R_p0 * (gaussian_world_mean - pose_p0.c);
    }

    auto project_sigma = [&](glm::fvec3 const& world_pt, glm::fvec3 const& cam_pt_p0)
        -> typename CameraModel::ImagePointReturn {
        if constexpr (!kCompileRollingShutter) {
            return camera_model.camera_ray_to_image_point(cam_pt_p0, margin);
        } else if constexpr (kUseFastRs) {
            return camera_model.template world_point_to_image_point_shutter_pose_fast<>(
                world_pt, *precomp_frs, margin, &cam_pt_p0, mean_relative_time, nullptr);
        } else {
            if (is_global) {
                return camera_model.camera_ray_to_image_point(cam_pt_p0, margin);
            }
            if (precomp_frs != nullptr) {
                return camera_model.template world_point_to_image_point_shutter_pose_fast<>(
                    world_pt, *precomp_frs, margin, &cam_pt_p0, mean_relative_time, nullptr);
            }
            return camera_model.template world_point_to_image_point_shutter_pose<>(
                world_pt, rolling_shutter_parameters, margin, nullptr, mean_relative_time);
        }
    };

    glm::fvec2 sum_pairs{0.f, 0.f};
    float cov_xx = 0.f;
    float cov_xy = 0.f;
    float cov_yy = 0.f;
    bool polar_jump = false;

    if constexpr (!kCompileRollingShutter) {
#pragma unroll
        for (auto i = 0u; i < D; ++i) {
            auto const delta = (scale_factor * gaussian_world_scale[i]) * R[i];
            auto const dc = R_p0 * delta;

            auto const proj_pos = project_sigma(gaussian_world_mean + delta, c0 + dc);
            if (!proj_pos.valid_flag) {
                return {glm::fvec2{0.f}, glm::fmat2{0.f}, false};
            }
            const glm::fvec2 d_pos = camera_image_diff(camera_model, proj_pos.imagePoint, p0);

            auto const proj_neg = project_sigma(gaussian_world_mean - delta, c0 - dc);
            if (!proj_neg.valid_flag) {
                return {glm::fvec2{0.f}, glm::fmat2{0.f}, false};
            }
            const glm::fvec2 d_neg = camera_image_diff(camera_model, proj_neg.imagePoint, p0);

            polar_jump |= is_equirectangular_polar_jump(camera_model, d_pos) ||
                          is_equirectangular_polar_jump(camera_model, d_neg);
            sum_pairs += (d_pos + d_neg);
            cov_xx += d_pos.x * d_pos.x + d_neg.x * d_neg.x;
            cov_xy += d_pos.x * d_pos.y + d_neg.x * d_neg.y;
            cov_yy += d_pos.y * d_pos.y + d_neg.y * d_neg.y;
        }
    } else {
#pragma unroll 1
        for (auto s = 0u; s < 2u * D; ++s) {
            const uint32_t i = s >> 1;
            const float sign = (s & 1u) ? -1.0f : 1.0f;
            auto const delta = (sign * scale_factor * gaussian_world_scale[i]) * R[i];
            auto const dc = R_p0 * delta;

            auto const proj = project_sigma(gaussian_world_mean + delta, c0 + dc);
            if (!proj.valid_flag) {
                return {glm::fvec2{0.f}, glm::fmat2{0.f}, false};
            }
            const glm::fvec2 d = camera_image_diff(camera_model, proj.imagePoint, p0);
            polar_jump |= is_equirectangular_polar_jump(camera_model, d);
            sum_pairs += d;
            cov_xx += d.x * d.x;
            cov_xy += d.x * d.y;
            cov_yy += d.y * d.y;
        }
    }

    const float w = 1.f / (2.f * (D + lambda));
    const glm::fvec2 delta_mean = w * sum_pairs;
    glm::fvec2 image_mean = wrap_camera_image_point(camera_model, p0 + delta_mean);

    const float w_delta =
        unscented_transform_parameters.beta -
        unscented_transform_parameters.alpha * unscented_transform_parameters.alpha;
    const float final_xx = w * cov_xx + w_delta * delta_mean.x * delta_mean.x;
    const float final_xy = w * cov_xy + w_delta * delta_mean.x * delta_mean.y;
    const float final_yy = w * cov_yy + w_delta * delta_mean.y * delta_mean.y;
    glm::fmat2 image_covariance(final_xx, final_xy, final_xy, final_yy);
    if (polar_jump) {
        apply_equirectangular_polar_cap(camera_model, p0.y, w * cov_yy, image_mean, image_covariance);
    }

    return {image_mean, image_covariance, true};
}
