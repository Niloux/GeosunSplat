/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "training/rasterization/gsplat/Cameras.cuh"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace {

    constexpr int kReadoutLines = 1416;

    struct ReadoutMatrices {
        float values[32];
    };

    __global__ void sample_readout(ReadoutMatrices matrices, float4* samples, bool flip_quaternion_sign) {
        const int line = blockIdx.x * blockDim.x + threadIdx.x;
        if (line >= kReadoutLines) {
            return;
        }
        RollingShutterParameters shutter(matrices.values, matrices.values + 16);
        if (flip_quaternion_sign) {
            shutter.q_end = -shutter.q_end;
        }
        const float time = static_cast<float>(line) / static_cast<float>(kReadoutLines - 1);
        const auto pose = interpolate_shutter_pose(time, shutter);
        const auto center = pose.camera_world_position();
        samples[line] = make_float4(center.x, center.y, center.z, glm::length(pose.q));
    }

    void write_view(float* matrix, const glm::dquat& rotation, const glm::dvec3& translation) {
        const glm::dmat3 r = glm::mat3_cast(rotation);
        for (int row = 0; row < 3; ++row) {
            for (int col = 0; col < 3; ++col) {
                matrix[row * 4 + col] = static_cast<float>(r[col][row]);
            }
            matrix[row * 4 + 3] = static_cast<float>(translation[row]);
        }
        matrix[15] = 1.0f;
    }

    bool check_readout(double rotation_radians, bool flip_quaternion_sign, float4* samples) {
        const auto start = glm::angleAxis(1.4, glm::normalize(glm::dvec3(0.2, -0.9, 0.7)));
        const auto end = glm::angleAxis(rotation_radians, glm::normalize(glm::dvec3(-0.3, -0.4, 0.9))) * start;
        const glm::dvec3 start_center(-40.0, -66.0, 1.5);
        const glm::dvec3 end_center = start_center + glm::dvec3(0.012, -0.042, 0.008);
        const auto start_translation = -(start * start_center);
        const auto end_translation = -(end * end_center);
        ReadoutMatrices matrices{};
        write_view(matrices.values, start, start_translation);
        write_view(matrices.values + 16, end, end_translation);

        sample_readout<<<(kReadoutLines + 127) / 128, 128>>>(matrices, samples, flip_quaternion_sign);
        if (const auto error = cudaDeviceSynchronize(); error != cudaSuccess) {
            std::fprintf(stderr, "CUDA rolling shutter sample failed: %s\n", cudaGetErrorString(error));
            return false;
        }

        // Compare to the reference pose at each line with a nonzero world origin.
        // A short arc under Release fast math used to move the ray origin by millimeters.
        double max_center_error = 0.0;
        double max_norm_error = 0.0;
        for (int line = 0; line < kReadoutLines; ++line) {
            const double time = static_cast<double>(line) / (kReadoutLines - 1);
            const auto rotation = glm::normalize(glm::slerp(start, end, time));
            const auto translation = glm::mix(start_translation, end_translation, time);
            const auto reference = glm::conjugate(rotation) * -translation;
            const auto sample = samples[line];
            const double center_error = glm::length(glm::dvec3(sample.x, sample.y, sample.z) - reference);
            const double norm_error = std::abs(static_cast<double>(sample.w) - 1.0);
            if (!std::isfinite(center_error) || !std::isfinite(norm_error)) {
                std::fprintf(stderr, "Nonfinite rolling shutter pose at line %d\n", line);
                return false;
            }
            max_center_error = std::max(max_center_error, center_error);
            max_norm_error = std::max(max_norm_error, norm_error);
        }
        std::printf("Arc %.4f radians: max origin error %.6g m, max quaternion norm error %.6g\n",
                    rotation_radians, max_center_error, max_norm_error);
        return max_center_error < 0.00015 && max_norm_error < 1e-6;
    }

} // namespace

int main() {
    int devices = 0;
    if (const auto status = cudaGetDeviceCount(&devices); status != cudaSuccess || devices == 0) {
        std::printf("No CUDA device available for the rolling shutter regression\n");
        return 77;
    }
    float4* samples = nullptr;
    if (const auto status = cudaMallocManaged(&samples, kReadoutLines * sizeof(*samples)); status != cudaSuccess) {
        std::fprintf(stderr, "Failed to allocate readout samples: %s\n", cudaGetErrorString(status));
        return 1;
    }
    const bool passed = check_readout(0.01005, false, samples) &&
                        check_readout(0.01005, true, samples) &&
                        check_readout(0.16, false, samples);
    const auto free_status = cudaFree(samples);
    return passed && free_status == cudaSuccess ? 0 : 1;
}
