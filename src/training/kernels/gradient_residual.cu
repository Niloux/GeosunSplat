/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/assert.hpp"
#include "core/cuda_error.hpp"
#include "gradient_residual.hpp"
#include "training/core/warp_reduce.cuh"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <type_traits>

namespace geosun::splat::training::kernels {
    namespace {
        constexpr int BLOCK_SIZE = 256;
        constexpr int MAX_BLOCKS = 1024;
        constexpr int TILE_X = 32;
        constexpr int TILE_Y = 8;
        constexpr int BWD_TILE_X = 32;
        constexpr int BWD_TILE_Y = 16;
        constexpr int BWD_BLK_Y = 8;
        constexpr int WSUM_TILE_X = 32;
        constexpr int WSUM_TILE_Y = 16;

        template <typename T>
        __device__ float mask_weight(const T* mask, const int i) {
            if (!mask)
                return 1.0f;
            if constexpr (std::is_same_v<T, uint8_t>)
                return mask[i] != 0 ? 1.0f : 0.0f;
            else
                return mask[i];
        }

        template <typename T>
        __device__ float residual_luminance(const float* image, const T* target, const int n, const int i) {
            const float scale = std::is_same_v<T, uint8_t> ? 1.0f / 255.0f : 1.0f;
            return 0.2126f * (image[i] - scale * target[i]) +
                   0.7152f * (image[n + i] - scale * target[n + i]) +
                   0.0722f * (image[2 * n + i] - scale * target[2 * n + i]);
        }

        __device__ bool interior(const int x, const int y, const int height, const int width) {
            return x > 0 && x < width - 1 && y > 0 && y < height - 1;
        }

        template <typename T, typename M>
        __global__ void __launch_bounds__(BLOCK_SIZE) gradient_residual_forward(
            const float* __restrict__ image, const T* __restrict__ target, const M* __restrict__ mask,
            float* __restrict__ partial, const int height, const int width, const float epsilon) {
            __shared__ float residual[TILE_Y + 2][TILE_X + 2];
            __shared__ uint8_t valid_m[TILE_Y + 2][TILE_X + 2];
            __shared__ float center_m[TILE_Y][TILE_X];

            const int n = height * width;
            const int tiles_x = (width + TILE_X - 1) / TILE_X;
            const int tiles_y = (height + TILE_Y - 1) / TILE_Y;
            const int total_tiles = tiles_x * tiles_y;
            const int tid = static_cast<int>(threadIdx.x);
            const int lx = tid & (TILE_X - 1);
            const int ly = tid >> 5;
            const float eps_sq = epsilon * epsilon;
            const float two_eps = 2.0f * epsilon;

            float loss_sum = 0.0f;
            float weight_sum = 0.0f;
            for (int tile_id = static_cast<int>(blockIdx.x); tile_id < total_tiles; tile_id += static_cast<int>(gridDim.x)) {
                const int ty = tile_id / tiles_x;
                const int tx = tile_id - ty * tiles_x;
                const int x0 = tx * TILE_X;
                const int y0 = ty * TILE_Y;

                for (int k = tid; k < (TILE_Y + 2) * (TILE_X + 2); k += BLOCK_SIZE) {
                    const int sy = k / (TILE_X + 2);
                    const int sx = k - sy * (TILE_X + 2);
                    const int x = x0 + sx - 1;
                    const int y = y0 + sy - 1;
                    const bool inside = x >= 0 && x < width && y >= 0 && y < height;
                    if (inside) {
                        const int idx = y * width + x;
                        const float mw = mask_weight(mask, idx);
                        residual[sy][sx] = residual_luminance(image, target, n, idx);
                        valid_m[sy][sx] = (mw > 0.0f) ? 1u : 0u;
                        if (sx >= 1 && sx <= TILE_X && sy >= 1 && sy <= TILE_Y) {
                            center_m[sy - 1][sx - 1] = mw;
                        }
                    } else {
                        residual[sy][sx] = 0.0f;
                        valid_m[sy][sx] = 0u;
                        if (sx >= 1 && sx <= TILE_X && sy >= 1 && sy <= TILE_Y) {
                            center_m[sy - 1][sx - 1] = 0.0f;
                        }
                    }
                }
                __syncthreads();

                const int x = x0 + lx;
                const int y = y0 + ly;
                if (interior(x, y, height, width)) {
                    const uint8_t ok =
                        valid_m[ly][lx] & valid_m[ly][lx + 1] & valid_m[ly][lx + 2] &
                        valid_m[ly + 1][lx] & valid_m[ly + 1][lx + 1] & valid_m[ly + 1][lx + 2] &
                        valid_m[ly + 2][lx] & valid_m[ly + 2][lx + 1] & valid_m[ly + 2][lx + 2];
                    if (ok != 0u) {
                        const float r00 = residual[ly][lx];
                        const float r01 = residual[ly][lx + 1];
                        const float r02 = residual[ly][lx + 2];
                        const float r10 = residual[ly + 1][lx];
                        const float r12 = residual[ly + 1][lx + 2];
                        const float r20 = residual[ly + 2][lx];
                        const float r21 = residual[ly + 2][lx + 1];
                        const float r22 = residual[ly + 2][lx + 2];
                        const float gx = 0.125f * ((r02 - r00) + 2.0f * (r12 - r10) + (r22 - r20));
                        const float gy = 0.125f * ((r20 - r00) + 2.0f * (r21 - r01) + (r22 - r02));
                        const float m = center_m[ly][lx];
                        loss_sum += m * (sqrtf(gx * gx + eps_sq) + sqrtf(gy * gy + eps_sq) - two_eps);
                        weight_sum += m;
                    }
                }
                __syncthreads();
            }
            loss_sum = geosun::splat::core::warp_ops::block_reduce_sum(loss_sum);
            __syncthreads();
            weight_sum = geosun::splat::core::warp_ops::block_reduce_sum(weight_sum);
            if (tid == 0) {
                partial[blockIdx.x] = loss_sum;
                partial[MAX_BLOCKS + blockIdx.x] = weight_sum;
            }
        }

        __global__ void gradient_residual_reduce(const float* partial, float* totals, float* loss,
                                                 const int blocks, const float weight) {
            float loss_sum = 0.0f, weight_sum = 0.0f;
            for (int i = threadIdx.x; i < blocks; i += blockDim.x) {
                loss_sum += partial[i];
                weight_sum += partial[MAX_BLOCKS + i];
            }
            loss_sum = geosun::splat::core::warp_ops::block_reduce_sum(loss_sum);
            __syncthreads();
            weight_sum = geosun::splat::core::warp_ops::block_reduce_sum(weight_sum);
            if (threadIdx.x == 0) {
                totals[0] = weight_sum > 0.0f ? weight / (2.0f * weight_sum) : 0.0f;
                totals[1] = weight_sum;
                loss[0] = loss_sum * totals[0];
            }
        }

        template <typename M>
        __global__ void __launch_bounds__(BLOCK_SIZE) gradient_residual_weight_sum(
            const M* __restrict__ mask,
            float* __restrict__ partial,
            const int height,
            const int width) {
            __shared__ uint8_t valid_m[WSUM_TILE_Y + 2][WSUM_TILE_X + 2];
            __shared__ float center_m[WSUM_TILE_Y][WSUM_TILE_X];

            const int tiles_x = (width + WSUM_TILE_X - 1) / WSUM_TILE_X;
            const int tiles_y = (height + WSUM_TILE_Y - 1) / WSUM_TILE_Y;
            const int total_tiles = tiles_x * tiles_y;
            const int tid = static_cast<int>(threadIdx.x);
            const int lx = tid & (WSUM_TILE_X - 1);
            const int ly_base = tid >> 5; // 0..7

            float weight_sum = 0.0f;
            for (int tile_id = static_cast<int>(blockIdx.x); tile_id < total_tiles; tile_id += static_cast<int>(gridDim.x)) {
                const int ty = tile_id / tiles_x;
                const int tx = tile_id - ty * tiles_x;
                const int x0 = tx * WSUM_TILE_X;
                const int y0 = ty * WSUM_TILE_Y;

                for (int sy = ly_base; sy < WSUM_TILE_Y + 2; sy += 8) {
                    const int y = y0 + sy - 1;
                    const bool y_ok = (y >= 0 && y < height);
                    const int x_a = x0 + lx - 1;
                    const bool ok_a = y_ok && (x_a >= 0 && x_a < width);
                    const float mw_a = ok_a ? mask_weight(mask, y * width + x_a) : 0.0f;
                    valid_m[sy][lx] = (mw_a > 0.0f) ? 1u : 0u;
                    if (lx >= 1 && sy >= 1 && sy <= WSUM_TILE_Y) {
                        center_m[sy - 1][lx - 1] = mw_a;
                    }
                    if (lx < 2) {
                        const int sx_b = WSUM_TILE_X + lx;
                        const int x_b = x0 + sx_b - 1;
                        const bool ok_b = y_ok && (x_b >= 0 && x_b < width);
                        const float mw_b = ok_b ? mask_weight(mask, y * width + x_b) : 0.0f;
                        valid_m[sy][sx_b] = (mw_b > 0.0f) ? 1u : 0u;
                        if (sx_b <= WSUM_TILE_X && sy >= 1 && sy <= WSUM_TILE_Y) {
                            center_m[sy - 1][sx_b - 1] = mw_b;
                        }
                    }
                }
                __syncthreads();

                const int x = x0 + lx;
                if (x > 0 && x < width - 1) {
#pragma unroll
                    for (int r = 0; r < 2; ++r) {
                        const int ly = ly_base + r * 8;
                        const int y = y0 + ly;
                        if (y > 0 && y < height - 1) {
                            const uint8_t ok =
                                valid_m[ly][lx] & valid_m[ly][lx + 1] & valid_m[ly][lx + 2] &
                                valid_m[ly + 1][lx] & valid_m[ly + 1][lx + 1] & valid_m[ly + 1][lx + 2] &
                                valid_m[ly + 2][lx] & valid_m[ly + 2][lx + 1] & valid_m[ly + 2][lx + 2];
                            if (ok != 0u) {
                                weight_sum += center_m[ly][lx];
                            }
                        }
                    }
                }
                __syncthreads();
            }
            weight_sum = geosun::splat::core::warp_ops::block_reduce_sum(weight_sum);
            if (tid == 0) {
                partial[blockIdx.x] = weight_sum;
            }
        }

        __global__ void gradient_residual_weight_reduce(
            const float* __restrict__ partial,
            float* __restrict__ totals,
            float* __restrict__ loss,
            const int blocks,
            const float weight) {
            float weight_sum = 0.0f;
            for (int i = threadIdx.x; i < blocks; i += blockDim.x) {
                weight_sum += partial[i];
            }
            weight_sum = geosun::splat::core::warp_ops::block_reduce_sum(weight_sum);
            if (threadIdx.x == 0) {
                totals[0] = weight_sum > 0.0f ? weight / (2.0f * weight_sum) : 0.0f;
                totals[1] = weight_sum;
                loss[0] = 0.0f;
            }
        }

        __global__ void gradient_residual_unmasked_totals(
            float* __restrict__ totals,
            float* __restrict__ loss,
            const float weight_sum,
            const float weight) {
            if (threadIdx.x == 0) {
                totals[0] = weight_sum > 0.0f ? weight / (2.0f * weight_sum) : 0.0f;
                totals[1] = weight_sum;
                loss[0] = 0.0f;
            }
        }

        // Recomputes the forward coefficients of the 32x16 tile and its one-pixel ring from a two-pixel
        // residual halo (1D 256-thread block so warp_ops::block_reduce_sum reduces all 8 warps),
        // writes adjoint gradient, and accumulates forward loss inline reusing rsqrtf.
        template <typename T, typename M>
        __global__ void __launch_bounds__(BLOCK_SIZE, 6) gradient_residual_backward(
            const float* __restrict__ image, const T* __restrict__ target, const M* __restrict__ mask,
            const float* __restrict__ totals, float* __restrict__ gradient, float* __restrict__ loss_out,
            const int height, const int width, const float epsilon) {
            const float scale = totals[0];
            if (scale == 0.0f) {
                return;
            }
            __shared__ float residual[BWD_TILE_Y + 4][BWD_TILE_X + 4];
            __shared__ float weight[BWD_TILE_Y + 4][BWD_TILE_X + 4];
            __shared__ float coefficient_x[BWD_TILE_Y + 2][BWD_TILE_X + 2];
            __shared__ float coefficient_y[BWD_TILE_Y + 2][BWD_TILE_X + 2];
            const int n = height * width;
            const int x0 = static_cast<int>(blockIdx.x) * BWD_TILE_X;
            const int y0 = static_cast<int>(blockIdx.y) * BWD_TILE_Y;
            const int tid = static_cast<int>(threadIdx.x);
            const int tx = tid & (BWD_TILE_X - 1); // 0..31
            const int ty = tid >> 5;               // 0..7
            const float eps_sq = epsilon * epsilon;
            const float two_eps = 2.0f * epsilon;

            for (int ly = ty; ly < BWD_TILE_Y + 4; ly += BWD_BLK_Y) {
                const int y = y0 + ly - 2;
                const bool y_ok = (y >= 0 && y < height);
                const int row_base = y * width;
                {
                    const int x = x0 + tx - 2;
                    const bool inside = y_ok && (x >= 0 && x < width);
                    residual[ly][tx] = inside ? residual_luminance(image, target, n, row_base + x) : 0.0f;
                    weight[ly][tx] = inside ? mask_weight(mask, row_base + x) : 0.0f;
                }
                if (tx < 4) {
                    const int lx = BWD_TILE_X + tx;
                    const int x = x0 + lx - 2;
                    const bool inside = y_ok && (x >= 0 && x < width);
                    residual[ly][lx] = inside ? residual_luminance(image, target, n, row_base + x) : 0.0f;
                    weight[ly][lx] = inside ? mask_weight(mask, row_base + x) : 0.0f;
                }
            }
            __syncthreads();

            float local_loss = 0.0f;
            auto eval_coeff = [&](const int ly, const int lx) {
                const int gx_img = x0 + lx - 1;
                const int gy_img = y0 + ly - 1;
                float cx = 0.0f, cy = 0.0f;
                if (interior(gx_img, gy_img, height, width)) {
                    const bool ok =
                        (weight[ly][lx] > 0.0f) && (weight[ly][lx + 1] > 0.0f) && (weight[ly][lx + 2] > 0.0f) &&
                        (weight[ly + 1][lx] > 0.0f) && (weight[ly + 1][lx + 1] > 0.0f) && (weight[ly + 1][lx + 2] > 0.0f) &&
                        (weight[ly + 2][lx] > 0.0f) && (weight[ly + 2][lx + 1] > 0.0f) && (weight[ly + 2][lx + 2] > 0.0f);
                    if (ok) {
                        const float r00 = residual[ly][lx];
                        const float r01 = residual[ly][lx + 1];
                        const float r02 = residual[ly][lx + 2];
                        const float r10 = residual[ly + 1][lx];
                        const float r12 = residual[ly + 1][lx + 2];
                        const float r20 = residual[ly + 2][lx];
                        const float r21 = residual[ly + 2][lx + 1];
                        const float r22 = residual[ly + 2][lx + 2];
                        const float gx = 0.125f * ((r02 - r00) + 2.0f * (r12 - r10) + (r22 - r20));
                        const float gy = 0.125f * ((r20 - r00) + 2.0f * (r21 - r01) + (r22 - r02));
                        const float m = weight[ly + 1][lx + 1];
                        const float gx2_e = gx * gx + eps_sq;
                        const float gy2_e = gy * gy + eps_sq;
                        const float inv_gx = rsqrtf(gx2_e);
                        const float inv_gy = rsqrtf(gy2_e);
                        cx = m * gx * inv_gx;
                        cy = m * gy * inv_gy;
                        if (loss_out != nullptr &&
                            lx >= 1 && lx <= BWD_TILE_X &&
                            ly >= 1 && ly <= BWD_TILE_Y) {
                            local_loss += m * (gx2_e * inv_gx + gy2_e * inv_gy - two_eps);
                        }
                    }
                }
                coefficient_x[ly][lx] = cx;
                coefficient_y[ly][lx] = cy;
            };

            for (int ly = ty; ly < BWD_TILE_Y + 2; ly += BWD_BLK_Y) {
                eval_coeff(ly, tx);
                if (tx < 2) {
                    eval_coeff(ly, BWD_TILE_X + tx);
                }
            }
            __syncthreads();

            const int x = x0 + tx;
            if (x < width) {
                const int lx = tx + 1;
#pragma unroll
                for (int r = 0; r < (BWD_TILE_Y / BWD_BLK_Y); ++r) {
                    const int y_loc = ty + r * BWD_BLK_Y;
                    const int y = y0 + y_loc;
                    if (y < height) {
                        const int i = y * width + x;
                        const int ly = y_loc + 1;
                        const float value = 0.125f * (
                            (coefficient_x[ly - 1][lx - 1] - coefficient_x[ly - 1][lx + 1]) +
                            2.0f * (coefficient_x[ly][lx - 1] - coefficient_x[ly][lx + 1]) +
                            (coefficient_x[ly + 1][lx - 1] - coefficient_x[ly + 1][lx + 1]) +
                            (coefficient_y[ly - 1][lx - 1] - coefficient_y[ly + 1][lx - 1]) +
                            2.0f * (coefficient_y[ly - 1][lx] - coefficient_y[ly + 1][lx]) +
                            (coefficient_y[ly - 1][lx + 1] - coefficient_y[ly + 1][lx + 1])) * scale;
                        gradient[i] += 0.2126f * value;
                        gradient[n + i] += 0.7152f * value;
                        gradient[2 * n + i] += 0.0722f * value;
                    }
                }
            }

            if (loss_out != nullptr) {
                const float block_loss = geosun::splat::core::warp_ops::block_reduce_sum(local_loss);
                if (tid == 0 && block_loss != 0.0f) {
                    atomicAdd(loss_out, block_loss * scale);
                }
            }
        }
    } // namespace

    void GradientResidualWorkspace::ensure_allocated() {
        using namespace geosun::splat::core;
        if (partial.is_valid())
            return;
        partial = Tensor::empty({2 * MAX_BLOCKS}, Device::CUDA);
        totals = Tensor::empty({2}, Device::CUDA);
        loss = Tensor::empty({1}, Device::CUDA);
    }

    // The loss, and its gradient added to `gradient` when one is given.
    static geosun::splat::core::Tensor run_gradient_residual(
        const geosun::splat::core::Tensor& image, const geosun::splat::core::Tensor& target,
        const geosun::splat::core::Tensor& pixel_weight, geosun::splat::core::Tensor* gradient,
        const float weight, GradientResidualWorkspace& workspace) {
        using namespace geosun::splat::core;
        if (weight == 0.0f)
            return {};
        LFS_ASSERT(image.device() == Device::CUDA && image.dtype() == DataType::Float32);
        LFS_ASSERT(image.ndim() == 3 && image.shape()[0] == 3 && image.is_contiguous());
        LFS_ASSERT(target.shape() == image.shape() && target.device() == Device::CUDA && target.is_contiguous());
        LFS_ASSERT(target.dtype() == DataType::Float32 || target.dtype() == DataType::UInt8);
        if (gradient) {
            LFS_ASSERT(gradient->shape() == image.shape() && gradient->device() == Device::CUDA);
            LFS_ASSERT(gradient->dtype() == DataType::Float32 && gradient->is_contiguous());
        }
        LFS_ASSERT(std::isfinite(weight) && weight > 0.0f && weight <= 8.0f);
        const int height = static_cast<int>(image.shape()[1]), width = static_cast<int>(image.shape()[2]);
        LFS_ASSERT(height > 0 && width > 0);
        if (pixel_weight.is_valid()) {
            LFS_ASSERT((pixel_weight.shape() == TensorShape{static_cast<size_t>(height), static_cast<size_t>(width)}));
            LFS_ASSERT(pixel_weight.device() == Device::CUDA && pixel_weight.is_contiguous());
            LFS_ASSERT(pixel_weight.dtype() == DataType::Float32 || pixel_weight.dtype() == DataType::UInt8 ||
                       pixel_weight.dtype() == DataType::Bool);
        }
        workspace.ensure_allocated();
        const auto stream = image.stream();
        workspace.partial.set_stream(stream);
        workspace.totals.set_stream(stream);
        workspace.loss.set_stream(stream);
        if (gradient)
            gradient->set_stream(stream);
        const dim3 fwd_tiles((width + TILE_X - 1) / TILE_X, (height + TILE_Y - 1) / TILE_Y);
        const int fwd_blocks = std::min(static_cast<int>(fwd_tiles.x * fwd_tiles.y), MAX_BLOCKS);
        const dim3 bwd_tiles((width + BWD_TILE_X - 1) / BWD_TILE_X, (height + BWD_TILE_Y - 1) / BWD_TILE_Y);
        auto launch = [&]<typename T, typename M>(const T* target_ptr, const M* mask) {
            if (!gradient) {
                gradient_residual_forward<<<fwd_blocks, BLOCK_SIZE, 0, stream>>>(
                    image.ptr<float>(), target_ptr, mask, workspace.partial.ptr<float>(), height, width, GRADIENT_LOSS_EPSILON);
                LFS_CUDA_LAUNCH_CHECK(stream, "training.gradient_residual.forward");
                gradient_residual_reduce<<<1, BLOCK_SIZE, 0, stream>>>(
                    workspace.partial.ptr<float>(), workspace.totals.ptr<float>(), workspace.loss.ptr<float>(), fwd_blocks, weight);
                LFS_CUDA_LAUNCH_CHECK(stream, "training.gradient_residual.reduce");
                return;
            }
            if (mask == nullptr) {
                const float w_sum = (height > 2 && width > 2)
                                        ? static_cast<float>(static_cast<int64_t>(height - 2) * (width - 2))
                                        : 0.0f;
                gradient_residual_unmasked_totals<<<1, 1, 0, stream>>>(
                    workspace.totals.ptr<float>(), workspace.loss.ptr<float>(), w_sum, weight);
                LFS_CUDA_LAUNCH_CHECK(stream, "training.gradient_residual.unmasked_totals");
            } else {
                const int wsum_tiles_x = (width + WSUM_TILE_X - 1) / WSUM_TILE_X;
                const int wsum_tiles_y = (height + WSUM_TILE_Y - 1) / WSUM_TILE_Y;
                const int wsum_blocks = std::min(wsum_tiles_x * wsum_tiles_y, MAX_BLOCKS);
                gradient_residual_weight_sum<<<wsum_blocks, BLOCK_SIZE, 0, stream>>>(
                    mask, workspace.partial.ptr<float>(), height, width);
                LFS_CUDA_LAUNCH_CHECK(stream, "training.gradient_residual.weight_sum");
                gradient_residual_weight_reduce<<<1, BLOCK_SIZE, 0, stream>>>(
                    workspace.partial.ptr<float>(), workspace.totals.ptr<float>(), workspace.loss.ptr<float>(), wsum_blocks, weight);
                LFS_CUDA_LAUNCH_CHECK(stream, "training.gradient_residual.weight_reduce");
            }
            gradient_residual_backward<<<bwd_tiles, BLOCK_SIZE, 0, stream>>>(
                image.ptr<float>(), target_ptr, mask, workspace.totals.ptr<float>(), gradient->ptr<float>(),
                workspace.loss.ptr<float>(), height, width, GRADIENT_LOSS_EPSILON);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.gradient_residual.backward");
        };
        auto launch_masked = [&]<typename T>(const T* target_ptr) {
            if (pixel_weight.is_valid() && pixel_weight.dtype() != DataType::Float32)
                launch(target_ptr, pixel_weight.ptr<uint8_t>());
            else
                launch(target_ptr, pixel_weight.is_valid() ? pixel_weight.ptr<float>() : static_cast<const float*>(nullptr));
        };
        if (target.dtype() == DataType::UInt8)
            launch_masked(target.ptr<uint8_t>());
        else
            launch_masked(target.ptr<float>());
        return workspace.loss;
    }

    geosun::splat::core::Tensor gradient_residual_loss_gradient(
        const geosun::splat::core::Tensor& image, const geosun::splat::core::Tensor& target,
        const geosun::splat::core::Tensor& pixel_weight, geosun::splat::core::Tensor& gradient,
        const float weight, GradientResidualWorkspace& workspace) {
        return run_gradient_residual(image, target, pixel_weight, &gradient, weight, workspace);
    }

    geosun::splat::core::Tensor gradient_residual_loss(
        const geosun::splat::core::Tensor& image, const geosun::splat::core::Tensor& target,
        const geosun::splat::core::Tensor& pixel_weight, const float weight, GradientResidualWorkspace& workspace) {
        return run_gradient_residual(image, target, pixel_weight, nullptr, weight, workspace);
    }
} // namespace geosun::splat::training::kernels
