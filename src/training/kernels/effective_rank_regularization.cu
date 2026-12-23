/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "core/cuda_error.hpp"
#include "kernel_stream.hpp"
#include "training/kernels/effective_rank_regularization.cuh"
#include <cmath>

namespace geosun::splat::training::kernels {
    namespace {
        __device__ float effective_rank_row(const float* raw, float* grad, const bool* active,
                                            const bool* frozen, size_t n, size_t i,
                                            float inv_count, float rw, float tw, float eps) {
            if (i >= n || (active && !active[i]))
                return 0;
            const double r0 = static_cast<double>(raw[3 * i + 0]);
            const double r1 = static_cast<double>(raw[3 * i + 1]);
            const double r2 = static_cast<double>(raw[3 * i + 2]);
            if (!isfinite(r0) || !isfinite(r1) || !isfinite(r2))
                return 0;
            const double r[3] = {r0, r1, r2};
            int hi = (r1 > r0) ? 1 : 0;
            if (r2 > r[hi])
                hi = 2;
            int minimum = (r1 < r0) ? 1 : 0;
            if (r2 < r[minimum])
                minimum = 2;
            const double peak = r[hi];

            // Peak-shifted log-space evaluation preserves exact scale invariance and prevents
            // FP64 overflow for large raw log-scales and underflow for small isotropic spheres.
            double d[3] = {0.0, 0.0, 0.0};
            double q[3] = {1.0, 1.0, 1.0};
            double q_rest = 0.0;
            for (int a = 0; a < 3; ++a) {
                if (a != hi) {
                    d[a] = 2.0 * (r[a] - peak);
                    q[a] = exp(d[a]);
                    q_rest += q[a];
                }
            }
            const double inv_mass = 1.0 / (1.0 + q_rest);
            const double log_mass = log1p(q_rest);
            double p[3];
            double d_bar = 0.0;
            for (int a = 0; a < 3; ++a) {
                p[a] = (a == hi) ? inv_mass : (q[a] * inv_mass);
                if (a != hi && p[a] > 0.0) {
                    d_bar += p[a] * d[a];
                }
            }
            const double entropy = log_mass - d_bar;
            const double expm1_h = expm1(entropy);
            const double rank = 1.0 + expm1_h;
            const double argument = expm1_h + static_cast<double>(eps);
            const double needle = (argument > 0.0 && argument < 1.0) ? -log(argument) : 0.0;
            const double thin_term = (tw != 0.0f) ? (static_cast<double>(tw) * exp(r[minimum])) : 0.0;
            const float contribution = static_cast<float>((rw * needle + thin_term) * inv_count);
            if (!grad || (frozen && frozen[i]))
                return contribution;
            const double rank_factor = (argument > 0.0 && argument < 1.0) ? (-rw * rank / argument) : 0.0;
            for (int a = 0; a < 3; ++a) {
                const double dh_dlog = (p[a] > 0.0) ? (2.0 * p[a] * (d_bar - d[a])) : 0.0;
                const double thin_grad = a == minimum ? thin_term : 0.0;
                grad[3 * i + a] += static_cast<float>((rank_factor * dh_dlog + thin_grad) * inv_count);
            }
            return contribution;
        }
        __global__ void effective_rank_kernel(const float* raw, float* grad, const bool* active,
                                              const bool* frozen, float* loss, size_t n,
                                              float inv_count, float rw, float tw, float eps) {
            __shared__ float partial[256];
            const size_t i = blockIdx.x * blockDim.x + threadIdx.x;
            partial[threadIdx.x] = effective_rank_row(raw, grad, active, frozen, n, i, inv_count, rw, tw, eps);
            __syncthreads();
            for (unsigned stride = 128; stride; stride >>= 1) {
                if (threadIdx.x < stride)
                    partial[threadIdx.x] += partial[threadIdx.x + stride];
                __syncthreads();
            }
            if (threadIdx.x == 0)
                atomicAdd(loss, partial[0]);
        }
    } // namespace
    void launch_effective_rank_regularization(const float* log_scales, float* grad,
                                              const bool* active, const bool* frozen,
                                              float* loss, size_t n, size_t active_count,
                                              float rw, float tw, float eps, cudaStream_t stream) {
        stream = resolve_stream(stream);
        if (n == 0 || active_count == 0)
            return;
        effective_rank_kernel<<<(n + 255) / 256, 256, 0, stream>>>(
            log_scales, grad, active, frozen, loss, n, 1.0f / active_count, rw, tw, eps);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.popspa.effective_rank");
    }
} // namespace geosun::splat::training::kernels
