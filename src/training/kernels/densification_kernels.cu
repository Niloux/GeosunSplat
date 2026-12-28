// densification_kernels.cu
/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/assert.hpp"
#include "core/cuda_error.hpp"
#include "densification_kernels.hpp"
#include "training/cuda_scratch.hpp"
#include "training/screen_share.cuh"
#include <algorithm>
#include <cub/cub.cuh>
#include <exception>
#include <limits>
#include <memory>
#include <vector>

#include "kernel_stream.hpp"

namespace geosun::splat::training::kernels {

    // ============================================================================
    // Helper functions
    // ============================================================================

    __device__ inline float sigmoid(float x) {
        return 1.0f / (1.0f + expf(-x));
    }

    __device__ inline float inverse_sigmoid(float y) {
        // logit(y) = log(y / (1-y))
        // Clamp to avoid infinities
        y = fmaxf(1e-7f, fminf(1.0f - 1e-7f, y));
        return logf(y / (1.0f - y));
    }

    /**
     * @brief Convert quaternion to rotation matrix
     *
     * Quaternion format: [w, x, y, z]
     * Output: 3x3 rotation matrix stored row-major in R[9]
     */
    __device__ inline void quat_to_rotmat(const float* q, float* R) {
        float w = q[0], x = q[1], y = q[2], z = q[3];
        const float inverse_norm = fminf(rsqrtf(w * w + x * x + y * y + z * z), 1e12f);
        w *= inverse_norm;
        x *= inverse_norm;
        y *= inverse_norm;
        z *= inverse_norm;

        // R = [[1-2(y²+z²), 2(xy-wz), 2(xz+wy)],
        //      [2(xy+wz), 1-2(x²+z²), 2(yz-wx)],
        //      [2(xz-wy), 2(yz+wx), 1-2(x²+y²)]]

        R[0] = 1.0f - 2.0f * (y * y + z * z); // r00
        R[1] = 2.0f * (x * y - w * z);        // r01
        R[2] = 2.0f * (x * z + w * y);        // r02

        R[3] = 2.0f * (x * y + w * z);        // r10
        R[4] = 1.0f - 2.0f * (x * x + z * z); // r11
        R[5] = 2.0f * (y * z - w * x);        // r12

        R[6] = 2.0f * (x * z - w * y);        // r20
        R[7] = 2.0f * (y * z + w * x);        // r21
        R[8] = 1.0f - 2.0f * (x * x + y * y); // r22
    }

    // ============================================================================
    // Duplicate Gaussians Kernels (Split into two to avoid warp divergence)
    // ============================================================================

    // ============================================================================
    // Launch functions
    // ============================================================================

    // ============================================================================
    // In-place Long-Axis-Split Kernel
    // ============================================================================

    // Helper function to get the maximum value index in an array of size 3
    __device__ uint3 get_max_value_index(const float* arr) {

        float v0 = arr[0], v1 = arr[1], v2 = arr[2];
        float max_value = fmaxf(v0, fmaxf(v1, v2));

        if (max_value == v0) {
            return make_uint3(0, 1, 2);
        }
        if (max_value == v1) {
            return make_uint3(1, 0, 2);
        }
        return make_uint3(2, 0, 1);
    }

    __global__ void long_axis_split_gaussians_inplace_kernel(
        float* __restrict__ positions,        // [N, 3] - modified in-place
        float* __restrict__ rotations,        // [N, 4] - unchanged
        float* __restrict__ scales,           // [N, 3] - modified in-place
        const float* __restrict__ sh0,        // [N, 3] - read only
        const float* __restrict__ shN,        // [N, shN_dim] - read only
        float* __restrict__ opacities,        // [N, 1] - modified in-place
        float* __restrict__ second_positions, // [num_split, 3]
        float* __restrict__ second_rotations, // [num_split, 4]
        float* __restrict__ second_scales,    // [num_split, 3]
        float* __restrict__ second_sh0,       // [num_split, 3]
        float* __restrict__ second_shN,       // [num_split, shN_dim]
        float* __restrict__ second_opacities, // [num_split, 1]
        const int64_t* __restrict__ split_indices,
        int num_split,
        int shN_dim,
        float conserve_axis_scale,
        float* __restrict__ max_screen_share) {
        int split_idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (split_idx >= num_split)
            return;

        int src_idx = split_indices[split_idx];

        // Load original data
        float pos[3], quat[4], scale[3], opacity;
        pos[0] = positions[src_idx * 3 + 0];
        pos[1] = positions[src_idx * 3 + 1];
        pos[2] = positions[src_idx * 3 + 2];

        quat[0] = rotations[src_idx * 4 + 0];
        quat[1] = rotations[src_idx * 4 + 1];
        quat[2] = rotations[src_idx * 4 + 2];
        quat[3] = rotations[src_idx * 4 + 3];

        scale[0] = scales[src_idx * 3 + 0];
        scale[1] = scales[src_idx * 3 + 1];
        scale[2] = scales[src_idx * 3 + 2];

        opacity = opacities[src_idx];

        // Convert quaternion to rotation matrix
        float R[9];
        quat_to_rotmat(quat, R);

        // Identify greater axis (stored at 'x')
        uint3 scale_idxs = get_max_value_index(scale);
        unsigned int longest_idx = scale_idxs.x;
        float offset_magnitude = expf(scale[longest_idx]) * 0.5f;

        // New scale and opacity of both children.
        float new_scale[3];
        float new_opacity;
        float new_s_max;
        constexpr float kSplitSurfelDecayLogRatio = -3.2188758f; // log(0.04f), 25:1 surfel floor
        constexpr float kSplitSurfelHardLogRatio = -3.6888795f;  // log(0.025f), 40:1 max aspect floor
        const unsigned int smallest_idx = scale[scale_idxs.y] <= scale[scale_idxs.z] ? scale_idxs.y : scale_idxs.z;
        const unsigned int middle_idx = smallest_idx == scale_idxs.y ? scale_idxs.z : scale_idxs.y;
        if (conserve_axis_scale > 0.0f) {
            // Longest and smallest axis x f, the middle one kept. Each child 1 - sqrt(1 - o), so the two composite
            // back to the parent's opacity o. In logits, with s = sqrt(1 - o): child = o / (1 + s) and
            // 1 - child = s, so logit(child) = log o - log1p(s) - log s, where log o = -softplus(-x) and
            // log s = -softplus(x) / 2 (stable at both ends).
            const float log_f = logf(conserve_axis_scale);
            new_scale[longest_idx] = scale[longest_idx] + log_f;
            new_scale[middle_idx] = scale[middle_idx];
            new_s_max = fmaxf(new_scale[longest_idx], new_scale[middle_idx]);
            const float shrink_floor = fminf(scale[smallest_idx], new_s_max + kSplitSurfelDecayLogRatio);
            new_scale[smallest_idx] = fmaxf(
                fmaxf(scale[smallest_idx] + log_f, shrink_floor),
                new_s_max + kSplitSurfelHardLogRatio);
            const float softplus_x = fmaxf(opacity, 0.0f) + log1pf(expf(-fabsf(opacity)));
            const float softplus_neg_x = fmaxf(-opacity, 0.0f) + log1pf(expf(-fabsf(opacity)));
            const float log_s = -0.5f * softplus_x;
            new_opacity = -softplus_neg_x - log1pf(expf(log_s)) - log_s;
        } else {
            const float log_cross = logf(LONG_AXIS_SPLIT_CROSS_AXIS_SCALE);
            new_scale[longest_idx] = scale[longest_idx] + logf(0.5f);
            new_scale[middle_idx] = scale[middle_idx] + log_cross;
            new_s_max = fmaxf(new_scale[longest_idx], new_scale[middle_idx]);
            const float shrink_floor = fminf(scale[smallest_idx], new_s_max + kSplitSurfelDecayLogRatio);
            new_scale[smallest_idx] = fmaxf(
                fmaxf(scale[smallest_idx] + log_cross, shrink_floor),
                new_s_max + kSplitSurfelHardLogRatio);
            new_opacity = inverse_sigmoid(sigmoid(opacity) * LONG_AXIS_SPLIT_OPACITY_SCALE);
        }

        // Compute offset for first split (copy 0)
        // Directly in global coordinates
        float global_offset[3];
        global_offset[0] = R[longest_idx] * offset_magnitude;
        global_offset[1] = R[longest_idx + 3] * offset_magnitude;
        global_offset[2] = R[longest_idx + 6] * offset_magnitude;

        // Write first split result back to original position (in-place)
        positions[src_idx * 3 + 0] = pos[0] + global_offset[0];
        positions[src_idx * 3 + 1] = pos[1] + global_offset[1];
        positions[src_idx * 3 + 2] = pos[2] + global_offset[2];

        scales[src_idx * 3 + 0] = new_scale[0];
        scales[src_idx * 3 + 1] = new_scale[1];
        scales[src_idx * 3 + 2] = new_scale[2];

        opacities[src_idx] = new_opacity;

        if (max_screen_share != nullptr) {
            const float old_share = max_screen_share[src_idx];
            if (old_share > 0.0f) {
                const float synced_share = geosun::splat::training::screen_share_after_log_scale_change(
                    old_share, scale[longest_idx], new_s_max);
                if (synced_share != old_share) {
                    max_screen_share[src_idx] = synced_share;
                }
            }
        }

        // Write second split result to output arrays
        second_positions[split_idx * 3 + 0] = pos[0] - global_offset[0];
        second_positions[split_idx * 3 + 1] = pos[1] - global_offset[1];
        second_positions[split_idx * 3 + 2] = pos[2] - global_offset[2];

        second_rotations[split_idx * 4 + 0] = quat[0];
        second_rotations[split_idx * 4 + 1] = quat[1];
        second_rotations[split_idx * 4 + 2] = quat[2];
        second_rotations[split_idx * 4 + 3] = quat[3];

        second_scales[split_idx * 3 + 0] = new_scale[0];
        second_scales[split_idx * 3 + 1] = new_scale[1];
        second_scales[split_idx * 3 + 2] = new_scale[2];

        // Copy SH coefficients
        second_sh0[split_idx * 3 + 0] = sh0[src_idx * 3 + 0];
        second_sh0[split_idx * 3 + 1] = sh0[src_idx * 3 + 1];
        second_sh0[split_idx * 3 + 2] = sh0[src_idx * 3 + 2];

        for (int i = 0; i < shN_dim; ++i) {
            second_shN[split_idx * shN_dim + i] = shN[src_idx * shN_dim + i];
        }

        second_opacities[split_idx] = new_opacity;
    }

    void launch_long_axis_split_gaussians_inplace(
        float* positions,
        float* rotations,
        float* scales,
        const float* sh0,
        const float* shN,
        float* opacities,
        float* second_positions,
        float* second_rotations,
        float* second_scales,
        float* second_sh0,
        float* second_shN,
        float* second_opacities,
        const int64_t* split_indices,
        int num_split,
        int shN_dim,
        cudaStream_t stream,
        float conserve_axis_scale,
        float* max_screen_share) {
        stream = resolve_stream(stream);
        if (num_split == 0)
            return;

        const int block_size = 256;
        const int num_blocks = (num_split + block_size - 1) / block_size;

        long_axis_split_gaussians_inplace_kernel<<<num_blocks, block_size, 0, stream>>>(
            positions, rotations, scales, sh0, shN, opacities,
            second_positions, second_rotations, second_scales,
            second_sh0, second_shN, second_opacities,
            split_indices, num_split, shN_dim, conserve_axis_scale, max_screen_share);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.densify.long_axis_split_inplace");
    }

    // Adam scale rows a launch zeroes, passed by value: no device table, no H2D copy.
    // Longer lists are zeroed in further launches of this many rows each.
    constexpr int kAdamScaleTableSize = 16;
    struct AdamScalePtrTable {
        float* ptrs[kAdamScaleTableSize];
    };

    namespace {
        // Rows [first, first + count) of the host list, count <= kAdamScaleTableSize.
        AdamScalePtrTable adam_scale_table(float* const* ptrs, const int first, const int count) {
            AdamScalePtrTable table{};
            for (int a = 0; a < count; ++a) {
                table.ptrs[a] = ptrs[first + a];
            }
            return table;
        }
    } // namespace

    __global__ void zero_adam_scales_kernel(
        const int64_t* __restrict__ indices,
        size_t n_indices,
        const AdamScalePtrTable adam_scales,
        int n_adam_scales,
        size_t N) {

        const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (i >= n_indices)
            return;
        const int64_t t = indices[i];
        if (t < 0 || static_cast<size_t>(t) >= N)
            return;
        const size_t dst = static_cast<size_t>(t);
        // Fixed trip count: constant indices read the table from the parameter bank.
#pragma unroll
        for (int a = 0; a < kAdamScaleTableSize; ++a) {
            float* scales = adam_scales.ptrs[a];
            if (a < n_adam_scales && scales != nullptr) {
                scales[dst] = 0.0f;
            }
        }
    }

    namespace {
        // Zeroes Adam scale rows [first, n_adam_scales) at the indices, one launch per table.
        void zero_adam_scales_from(const int64_t* indices, const size_t n_indices, float* const* adam_scale_ptrs,
                                   const int first, const int n_adam_scales, const size_t N, cudaStream_t stream) {
            const int block = 256;
            const int grid = static_cast<int>((n_indices + block - 1) / block);
            for (int begin = first; begin < n_adam_scales; begin += kAdamScaleTableSize) {
                const int count = std::min(kAdamScaleTableSize, n_adam_scales - begin);
                zero_adam_scales_kernel<<<grid, block, 0, stream>>>(
                    indices, n_indices, adam_scale_table(adam_scale_ptrs, begin, count), count, N);
                LFS_CUDA_LAUNCH_CHECK(stream, "training.densify.zero_adam_scales");
            }
        }
    } // namespace

    __global__ void fill_free_slots_fused_kernel(
        const int64_t* __restrict__ target_indices,
        size_t n_fill,
        const float* __restrict__ src_means,
        const float* __restrict__ src_rotations,
        const float* __restrict__ src_scales,
        const float* __restrict__ src_sh0,
        const float* __restrict__ src_opacities,
        float* __restrict__ dst_means,
        float* __restrict__ dst_rotations,
        float* __restrict__ dst_scales,
        float* __restrict__ dst_sh0,
        float* __restrict__ dst_opacities,
        int opacity_dim,
        const AdamScalePtrTable adam_scales,
        int n_adam_scales,
        bool* __restrict__ free_mask,
        size_t N) {

        const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (i >= n_fill)
            return;

        const int64_t t = target_indices[i];
        if (t < 0 || static_cast<size_t>(t) >= N)
            return;
        const size_t dst = static_cast<size_t>(t);

        dst_means[dst * 3 + 0] = src_means[i * 3 + 0];
        dst_means[dst * 3 + 1] = src_means[i * 3 + 1];
        dst_means[dst * 3 + 2] = src_means[i * 3 + 2];

        dst_rotations[dst * 4 + 0] = src_rotations[i * 4 + 0];
        dst_rotations[dst * 4 + 1] = src_rotations[i * 4 + 1];
        dst_rotations[dst * 4 + 2] = src_rotations[i * 4 + 2];
        dst_rotations[dst * 4 + 3] = src_rotations[i * 4 + 3];

        dst_scales[dst * 3 + 0] = src_scales[i * 3 + 0];
        dst_scales[dst * 3 + 1] = src_scales[i * 3 + 1];
        dst_scales[dst * 3 + 2] = src_scales[i * 3 + 2];

        // sh0 is 3 floats/row whether layout is [N,3] or [N,1,3]
        dst_sh0[dst * 3 + 0] = src_sh0[i * 3 + 0];
        dst_sh0[dst * 3 + 1] = src_sh0[i * 3 + 1];
        dst_sh0[dst * 3 + 2] = src_sh0[i * 3 + 2];

        if (opacity_dim == 1) {
            dst_opacities[dst] = src_opacities[i]; // [N,1] still one float per row when col=1
        } else {
            dst_opacities[dst] = src_opacities[i];
        }

        // Fixed trip count: constant indices read the table from the parameter bank.
#pragma unroll
        for (int a = 0; a < kAdamScaleTableSize; ++a) {
            float* scales = adam_scales.ptrs[a];
            if (a < n_adam_scales && scales != nullptr) {
                scales[dst] = 0.0f;
            }
        }

        if (free_mask != nullptr) {
            free_mask[dst] = false;
        }
    }

    void launch_fill_free_slots_fused(
        const int64_t* target_indices,
        size_t n_fill,
        const float* src_means,
        const float* src_rotations,
        const float* src_scales,
        const float* src_sh0,
        const float* src_opacities,
        float* dst_means,
        float* dst_rotations,
        float* dst_scales,
        float* dst_sh0,
        float* dst_opacities,
        int opacity_dim,
        float* const* adam_scale_ptrs,
        int n_adam_scales,
        bool* free_mask,
        size_t N,
        cudaStream_t stream) {

        stream = resolve_stream(stream);
        if (n_fill == 0)
            return;

        const int n_scales = adam_scale_ptrs != nullptr ? std::max(n_adam_scales, 0) : 0;
        const int n_table = std::min(n_scales, kAdamScaleTableSize);
        const int block = 256;
        const int grid = static_cast<int>((n_fill + block - 1) / block);
        fill_free_slots_fused_kernel<<<grid, block, 0, stream>>>(
            target_indices, n_fill,
            src_means, src_rotations, src_scales, src_sh0, src_opacities,
            dst_means, dst_rotations, dst_scales, dst_sh0, dst_opacities,
            opacity_dim, adam_scale_table(adam_scale_ptrs, 0, n_table), n_table, free_mask, N);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.densify.fill_free_slots_fused");
        zero_adam_scales_from(target_indices, n_fill, adam_scale_ptrs, n_table, n_scales, N, stream);
    }

    void launch_zero_adam_scales_at_indices(
        const int64_t* indices,
        size_t n_indices,
        float* const* adam_scale_ptrs,
        int n_adam_scales,
        size_t N,
        cudaStream_t stream) {

        stream = resolve_stream(stream);
        if (n_indices == 0 || n_adam_scales <= 0)
            return;
        zero_adam_scales_from(indices, n_indices, adam_scale_ptrs, 0, n_adam_scales, N, stream);
    }

    __global__ void packed_refine_counts_kernel(
        const bool* __restrict__ bool0,
        size_t n_bool0,
        const bool* __restrict__ bool1,
        size_t n_bool1,
        const float* __restrict__ float0,
        size_t n_float0,
        const float* __restrict__ float1,
        size_t n_float1,
        int64_t* __restrict__ out_counts4) {

        // Grid-stride count of the four arrays; each block adds its partial sums
        // into the zeroed outputs (integer sums, so the order does not matter).
        typedef cub::BlockReduce<int64_t, 256> BlockReduce;
        __shared__ typename BlockReduce::TempStorage temp;

        const size_t start = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
        int64_t local0 = 0, local1 = 0, local2 = 0, local3 = 0;

        if (bool0 != nullptr) {
            for (size_t i = start; i < n_bool0; i += stride)
                local0 += bool0[i] ? 1 : 0;
        }
        if (bool1 != nullptr) {
            for (size_t i = start; i < n_bool1; i += stride)
                local1 += bool1[i] ? 1 : 0;
        }
        if (float0 != nullptr) {
            for (size_t i = start; i < n_float0; i += stride)
                local2 += (float0[i] > 0.0f) ? 1 : 0;
        }
        if (float1 != nullptr) {
            for (size_t i = start; i < n_float1; i += stride)
                local3 += (float1[i] > 0.0f) ? 1 : 0;
        }

        int64_t sums[4];
        sums[0] = BlockReduce(temp).Sum(local0);
        __syncthreads();
        sums[1] = BlockReduce(temp).Sum(local1);
        __syncthreads();
        sums[2] = BlockReduce(temp).Sum(local2);
        __syncthreads();
        sums[3] = BlockReduce(temp).Sum(local3);

        if (threadIdx.x == 0) {
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                if (sums[k] != 0)
                    atomicAdd(reinterpret_cast<unsigned long long*>(out_counts4 + k),
                              static_cast<unsigned long long>(sums[k]));
            }
        }
    }

    void launch_packed_refine_counts(
        const bool* bool0,
        size_t n_bool0,
        const bool* bool1,
        size_t n_bool1,
        const float* float0,
        size_t n_float0,
        const float* float1,
        size_t n_float1,
        int64_t* out_counts4,
        cudaStream_t stream) {

        stream = resolve_stream(stream);
        LFS_CUDA_CHECK_MSG(cudaMemsetAsync(out_counts4, 0, 4 * sizeof(int64_t), stream),
                           "packed refine counts reset");
        size_t max_n = 0;
        if (bool0 != nullptr)
            max_n = std::max(max_n, n_bool0);
        if (bool1 != nullptr)
            max_n = std::max(max_n, n_bool1);
        if (float0 != nullptr)
            max_n = std::max(max_n, n_float0);
        if (float1 != nullptr)
            max_n = std::max(max_n, n_float1);
        constexpr size_t kBlock = 256;
        constexpr size_t kItemsPerThread = 16;
        const size_t wanted = (max_n + kBlock * kItemsPerThread - 1) / (kBlock * kItemsPerThread);
        const int blocks = static_cast<int>(std::clamp<size_t>(wanted, 1, 256));
        packed_refine_counts_kernel<<<blocks, kBlock, 0, stream>>>(
            bool0, n_bool0, bool1, n_bool1,
            float0, n_float0, float1, n_float1,
            out_counts4);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.densify.packed_refine_counts");
    }

    __global__ void zero_nan_kernel(float* data, size_t n) {
        const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (i < n && isnan(data[i]))
            data[i] = 0.0f;
    }

    // Exact order statistic without sorting: three radix passes (11/11/10 bits)
    // over the float keys, each building a histogram of one digit among the
    // values that share the digits already fixed. Keys use the same bit
    // transform as cub::DeviceRadixSort on floats, so the selected element is
    // the one sorted[k] would return, including NaN and signed-zero ordering.
    namespace radix_select {
        constexpr int kBins = 2048;
        constexpr int kThreads = 256;
        __host__ __device__ constexpr int digit_shift(const int pass) { return pass == 0 ? 21 : (pass == 1 ? 10 : 0); }
        __host__ __device__ constexpr int digit_bits(const int pass) { return pass == 2 ? 10 : 11; }

        struct State {
            unsigned int total;
            unsigned int rank;
            unsigned int prefix;
            float value;
        };

        __device__ __forceinline__ unsigned int ordered_key(const float v) {
            const unsigned int bits = __float_as_uint(v);
            return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
        }

        __device__ __forceinline__ float key_value(const unsigned int key) {
            return __uint_as_float((key & 0x80000000u) ? (key & 0x7fffffffu) : ~key);
        }

        template <bool kPositiveOnly, int kPass, bool kIndexed = false>
        __global__ void histogram_kernel(const float* __restrict__ values,
                                         const uint32_t* __restrict__ indices,
                                         const size_t n,
                                         State* __restrict__ state,
                                         unsigned int* __restrict__ hist) {
            __shared__ unsigned int shared_hist[kBins];
            for (int b = threadIdx.x; b < kBins; b += blockDim.x) {
                shared_hist[b] = 0u;
            }
            __syncthreads();

            constexpr int shift = digit_shift(kPass);
            constexpr unsigned int digit_mask = (1u << digit_bits(kPass)) - 1u;
            constexpr int fixed_shift = shift + digit_bits(kPass);
            const unsigned int fixed = kPass == 0 ? 0u : state->prefix >> fixed_shift;
            unsigned int counted = 0u;
            const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
            for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
                const float v = kIndexed ? values[indices[i]] : values[i];
                if (kPositiveOnly && !(v > 0.0f)) {
                    continue;
                }
                const unsigned int key = ordered_key(v);
                if constexpr (kPass > 0) {
                    if ((key >> fixed_shift) != fixed) {
                        continue;
                    }
                }
                ++counted;
                atomicAdd(&shared_hist[(key >> shift) & digit_mask], 1u);
            }
            if constexpr (kPass == 0 && kPositiveOnly) {
                for (int offset = 16; offset > 0; offset >>= 1) {
                    counted += __shfl_down_sync(0xffffffffu, counted, offset);
                }
                if ((threadIdx.x & 31) == 0 && counted != 0u) {
                    atomicAdd(&state->total, counted);
                }
            }
            __syncthreads();
            for (int b = threadIdx.x; b < kBins; b += blockDim.x) {
                if (shared_hist[b] != 0u) {
                    atomicAdd(&hist[b], shared_hist[b]);
                }
            }
        }

        // Scan contiguous groups of bins in parallel. Integer prefix sums keep
        // the exact rank/tie ordering without any input-sized scratch storage.
        template <int kPass>
        __global__ void pick_kernel(const bool positive_only,
                                    const size_t n,
                                    State* __restrict__ state,
                                    unsigned int* __restrict__ hist) {
            constexpr int bins = 1 << digit_bits(kPass);
            constexpr int items = bins / kThreads;
            using Scan = cub::BlockScan<unsigned int, kThreads>;
            __shared__ typename Scan::TempStorage scan_storage;
            // Publish an immutable snapshot: the winning thread writes the
            // global state for the next pass, never the rank being scanned.
            __shared__ unsigned int rank, prefix;
            if (threadIdx.x == 0) {
                if constexpr (kPass == 0) {
                    if (!positive_only) {
                        state->total = static_cast<unsigned int>(n);
                    }
                    rank = state->total / 2u;
                    prefix = 0u;
                } else {
                    rank = state->rank;
                    prefix = state->prefix;
                }
            }
            __syncthreads();
            unsigned int counts[items], below[items];
#pragma unroll
            for (int i = 0; i < items; ++i) {
                counts[i] = hist[threadIdx.x * items + i];
            }
            Scan(scan_storage).ExclusiveSum(counts, below);
            // All histogram loads and state reads must finish before either
            // buffer is overwritten by the selected lane.
            __syncthreads();
            for (int b = threadIdx.x; b < kBins; b += kThreads) {
                hist[b] = 0u;
            }
#pragma unroll
            for (int i = 0; i < items; ++i) {
                if (rank >= below[i] && rank - below[i] < counts[i]) {
                    const unsigned int digit = threadIdx.x * items + i;
                    const unsigned int selected = prefix | (digit << digit_shift(kPass));
                    state->prefix = selected;
                    state->rank = rank - below[i];
                    if constexpr (kPass == 2) {
                        state->value = key_value(selected);
                    }
                }
            }
            if constexpr (kPass == 2) {
                if (threadIdx.x == 0 && state->total == 0u) {
                    state->value = 0.0f;
                }
            }
        }

        template <bool kPositiveOnly, bool kIndexed = false>
        void run(const float* values, const size_t n, State* state, unsigned int* hist, cudaStream_t stream,
                 const uint32_t* indices = nullptr) {
            const int blocks = static_cast<int>(std::clamp<size_t>(
                (n + static_cast<size_t>(kThreads) * 16 - 1) / (static_cast<size_t>(kThreads) * 16), 1, 512));
            histogram_kernel<kPositiveOnly, 0, kIndexed><<<blocks, kThreads, 0, stream>>>(values, indices, n, state, hist);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.radix_select.histogram0");
            pick_kernel<0><<<1, kThreads, 0, stream>>>(kPositiveOnly, n, state, hist);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.radix_select.pick0");
            histogram_kernel<kPositiveOnly, 1, kIndexed><<<blocks, kThreads, 0, stream>>>(values, indices, n, state, hist);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.radix_select.histogram1");
            pick_kernel<1><<<1, kThreads, 0, stream>>>(kPositiveOnly, n, state, hist);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.radix_select.pick1");
            histogram_kernel<kPositiveOnly, 2, kIndexed><<<blocks, kThreads, 0, stream>>>(values, indices, n, state, hist);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.radix_select.histogram2");
            pick_kernel<2><<<1, kThreads, 0, stream>>>(kPositiveOnly, n, state, hist);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.radix_select.pick2");
        }

        constexpr std::size_t kWorkspaceBytes = sizeof(State) + sizeof(unsigned int) * kBins;

        // The state and histogram of one thread on one device, kept for the thread's
        // lifetime. Every pick pass clears the bins it read, so after a whole run the
        // histogram is zero again and the next run only clears the state.
        struct ThreadWorkspace {
            State* state = nullptr;
            unsigned int* hist = nullptr;
            cudaEvent_t done = nullptr;    // recorded after the last run's last reader
            cudaStream_t stream = nullptr; // stream of the last run
            bool used = false;

            ThreadWorkspace() = default;
            ThreadWorkspace(const ThreadWorkspace&) = delete;
            ThreadWorkspace& operator=(const ThreadWorkspace&) = delete;
            ~ThreadWorkspace() {
                // Thread exit or process teardown: the runtime may already be gone,
                // so failures are dropped and cleared instead of raised.
                if (state != nullptr) {
                    (void)cudaFree(state);
                }
                if (done != nullptr) {
                    (void)cudaEventDestroy(done);
                }
                (void)cudaGetLastError();
            }
        };

        ThreadWorkspace& thread_workspace(cudaStream_t stream) {
            thread_local std::vector<std::unique_ptr<ThreadWorkspace>> per_device;
            int device = 0;
            LFS_CUDA_CHECK_MSG(cudaGetDevice(&device), "radix select workspace device");
            if (per_device.size() <= static_cast<std::size_t>(device)) {
                per_device.resize(static_cast<std::size_t>(device) + 1);
            }
            auto& slot = per_device[static_cast<std::size_t>(device)];
            if (!slot) {
                auto created = std::make_unique<ThreadWorkspace>();
                LFS_CUDA_CHECK_MSG(cudaEventCreateWithFlags(&created->done, cudaEventDisableTiming),
                                   "radix select workspace event");
                void* memory = nullptr;
                LFS_CUDA_CHECK_MSG(cudaMalloc(&memory, kWorkspaceBytes), "radix select workspace");
                created->state = static_cast<State*>(memory);
                created->hist = reinterpret_cast<unsigned int*>(static_cast<char*>(memory) + sizeof(State));
                LFS_CUDA_CHECK_MSG(cudaMemsetAsync(memory, 0, kWorkspaceBytes, stream),
                                   "radix select workspace clear");
                slot = std::move(created);
            }
            return *slot;
        }

        // One run's use of the thread's workspace. A run on another stream than the
        // last waits for the last one's readers. The scope must cover every launch
        // that reads the state; an exception inside it leaves the histogram cleared.
        // A run captured into a graph owns a stream-ordered workspace instead: its
        // replays must not share the thread's, and its events stay in the graph.
        class Workspace {
        public:
            State* state = nullptr;
            unsigned int* hist = nullptr;

            explicit Workspace(cudaStream_t stream)
                : stream_(stream),
                  exceptions_(std::uncaught_exceptions()) {
                if (capturing(stream)) {
                    captured_ = cuda_scratch::DeviceBuffer(kWorkspaceBytes, stream, "training.radix_select.workspace");
                    LFS_CUDA_CHECK_MSG(cudaMemsetAsync(captured_.get(), 0, kWorkspaceBytes, stream),
                                       "radix select workspace clear");
                    state = captured_.as<State>();
                    hist = reinterpret_cast<unsigned int*>(captured_.as<char>() + sizeof(State));
                    return;
                }
                slot_ = &thread_workspace(stream);
                if (slot_->used && slot_->stream != stream) {
                    LFS_CUDA_CHECK_MSG(cudaStreamWaitEvent(stream, slot_->done, 0), "radix select workspace handoff");
                }
                LFS_CUDA_CHECK_MSG(cudaMemsetAsync(slot_->state, 0, sizeof(State), stream),
                                   "radix select state clear");
                state = slot_->state;
                hist = slot_->hist;
            }
            Workspace(const Workspace&) = delete;
            Workspace& operator=(const Workspace&) = delete;
            ~Workspace() {
                if (slot_ == nullptr) {
                    return;
                }
                // A run cut short may leave counted bins behind.
                if (std::uncaught_exceptions() > exceptions_) {
                    (void)cudaMemsetAsync(slot_->hist, 0, sizeof(unsigned int) * kBins, stream_);
                }
                if (cudaEventRecord(slot_->done, stream_) == cudaSuccess) {
                    slot_->stream = stream_;
                    slot_->used = true;
                    return;
                }
                // Without the event the next run cannot order itself after this one.
                (void)cudaGetLastError();
                (void)cudaStreamSynchronize(stream_);
                (void)cudaGetLastError();
                slot_->used = false;
            }

        private:
            // A failed query takes the stream-ordered path, which is always safe.
            [[nodiscard]] static bool capturing(cudaStream_t stream) {
                cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
                if (cudaStreamIsCapturing(stream, &status) != cudaSuccess) {
                    (void)cudaGetLastError();
                    return true;
                }
                return status != cudaStreamCaptureStatusNone;
            }

            ThreadWorkspace* slot_ = nullptr;
            cuda_scratch::DeviceBuffer captured_;
            cudaStream_t stream_;
            int exceptions_;
        };
    } // namespace radix_select

    __global__ void div_by_positive_median_or_zero_kernel(
        float* data, size_t n, const radix_select::State* median) {
        const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (i >= n)
            return;
        if (median->total == 0u) {
            data[i] = 0.0f;
            return;
        }
        data[i] /= fmaxf(median->value, 1e-9f);
    }

    float launch_select_median(const float* values, const size_t n, cudaStream_t stream) {
        stream = resolve_stream(stream);
        if (n == 0 || values == nullptr) {
            return 0.0f;
        }
        LFS_ASSERT_MSG(n <= static_cast<size_t>(std::numeric_limits<unsigned int>::max()),
                       "median selection input exceeds the 32-bit count limit");
        radix_select::Workspace workspace(stream);
        radix_select::run<false>(values, n, workspace.state, workspace.hist, stream);
        radix_select::State result{};
        LFS_CUDA_CHECK_MSG(
            cudaMemcpyAsync(&result, workspace.state, sizeof(result), cudaMemcpyDeviceToHost, stream),
            "median selection readback");
        LFS_CUDA_CHECK_MSG(cudaStreamSynchronize(stream), "median selection sync");
        return result.value;
    }

    float launch_select_positive_median(const float* values, const size_t n, cudaStream_t stream) {
        stream = resolve_stream(stream);
        if (n == 0 || values == nullptr) {
            return 0.0f;
        }
        LFS_ASSERT_MSG(n <= static_cast<size_t>(std::numeric_limits<unsigned int>::max()),
                       "positive-median input exceeds the 32-bit count limit");
        radix_select::Workspace workspace(stream);
        radix_select::run<true>(values, n, workspace.state, workspace.hist, stream);
        radix_select::State result{};
        LFS_CUDA_CHECK_MSG(
            cudaMemcpyAsync(&result, workspace.state, sizeof(result), cudaMemcpyDeviceToHost, stream),
            "positive median readback");
        LFS_CUDA_CHECK_MSG(cudaStreamSynchronize(stream), "positive median sync");
        return result.total == 0u ? 0.0f : result.value;
    }

    void launch_normalize_by_positive_median(float* data, size_t n, cudaStream_t stream) {
        stream = resolve_stream(stream);
        if (n == 0 || data == nullptr)
            return;
        LFS_ASSERT_MSG(n <= static_cast<size_t>(std::numeric_limits<unsigned int>::max()),
                       "positive-median input exceeds the 32-bit count limit");

        const int block = 256;
        const int grid = static_cast<int>((n + block - 1) / block);
        zero_nan_kernel<<<grid, block, 0, stream>>>(data, n);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.densify.zero_nan");

        radix_select::Workspace workspace(stream);
        radix_select::run<true>(data, n, workspace.state, workspace.hist, stream);
        div_by_positive_median_or_zero_kernel<<<grid, block, 0, stream>>>(data, n, workspace.state);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.densify.div_by_median");
    }

    __global__ void accum_div_by_positive_median_sparse_kernel(
        const float* __restrict__ compact_scores,
        const int32_t* __restrict__ vis_gids,
        const size_t nnz,
        const radix_select::State* __restrict__ median,
        float* __restrict__ score_sum,
        const size_t n_total,
        const float* __restrict__ compact_weights) {
        const size_t vid = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (vid >= nnz || median->total == 0u) {
            return;
        }
        const float raw = compact_scores[vid];
        if (!(raw > 0.0f) || !isfinite(raw)) {
            return;
        }
        const int32_t g = vis_gids[vid];
        if (g < 0 || static_cast<size_t>(g) >= n_total) {
            return;
        }
        const float norm = raw / fmaxf(median->value, 1e-9f);
        const float w = (compact_weights != nullptr) ? compact_weights[vid] : 1.0f;
        const float contrib = norm * w;
        if (contrib > 0.0f && isfinite(contrib)) {
            score_sum[g] += contrib;
        }
    }

    void launch_accumulate_normalized_by_positive_median_sparse(
        const float* compact_scores,
        const int32_t* vis_gids,
        const size_t nnz,
        float* score_sum,
        const size_t n_total,
        cudaStream_t stream,
        const float* compact_weights) {
        stream = resolve_stream(stream);
        if (nnz == 0 || n_total == 0 || compact_scores == nullptr || vis_gids == nullptr || score_sum == nullptr) {
            return;
        }
        LFS_ASSERT_MSG(nnz <= static_cast<size_t>(std::numeric_limits<unsigned int>::max()),
                       "sparse positive-median input exceeds the 32-bit count limit");
        radix_select::Workspace workspace(stream);
        radix_select::run<true>(compact_scores, nnz, workspace.state, workspace.hist, stream);
        constexpr int block = 256;
        const int grid = static_cast<int>((nnz + block - 1) / block);
        accum_div_by_positive_median_sparse_kernel<<<grid, block, 0, stream>>>(
            compact_scores, vis_gids, nnz, workspace.state, score_sum, n_total, compact_weights);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.densify.accum_div_by_median_sparse");
    }

    namespace {
        __global__ void accumulate_projected_screen_share_kernel(
            const int32_t* __restrict__ radii, const float* __restrict__ means2d,
            float* shares, size_t n, uint32_t width, uint32_t height,
            const int32_t* __restrict__ vis_gids) {
            const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= n || radii[2 * i] <= 0 || radii[2 * i + 1] <= 0)
                return;
            const size_t dst = vis_gids != nullptr ? static_cast<size_t>(vis_gids[i]) : i;
            const float x = means2d[2 * i], y = means2d[2 * i + 1];
            const float rx = radii[2 * i], ry = radii[2 * i + 1];
            const float dx = fmaxf(0.f, fminf(float(width), x + rx) - fmaxf(0.f, x - rx));
            const float dy = fmaxf(0.f, fminf(float(height), y + ry) - fmaxf(0.f, y - ry));
            const float share = (dx / float(width)) * (dy / float(height));
            // One writer per splat, once per frame on the training stream.
            // Retain the maximum across views until the strategy resets it.
            shares[dst] = fmaxf(shares[dst], share);
        }
    } // namespace

    void launch_accumulate_projected_screen_share(
        const int32_t* radii, const float* means2d,
        float* shares, size_t n, uint32_t width, uint32_t height, cudaStream_t stream,
        const int32_t* vis_gids) {
        if (n == 0 || width == 0 || height == 0)
            return;
        accumulate_projected_screen_share_kernel<<<(n + 255) / 256, 256, 0, stream>>>(
            radii, means2d, shares, n, width, height, vis_gids);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.densify.accumulate_projected_screen_share");
    }

    namespace {
        __global__ void accumulate_angular_screen_share_kernel(
            const int32_t* __restrict__ radii,
            const float* __restrict__ means,
            const float* __restrict__ log_scales,
            const float* __restrict__ quats,
            const float* __restrict__ raw_opacities,
            const float* __restrict__ cam_pos,
            float* shares,
            size_t n,
            const int32_t* __restrict__ vis_gids,
            const size_t shares_limit) {
            const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= n || radii[2 * i] <= 0 || radii[2 * i + 1] <= 0)
                return;
            const size_t dst = vis_gids != nullptr ? static_cast<size_t>(vis_gids[i]) : i;
            if (shares_limit > 0u && dst >= shares_limit)
                return;
            const float share = geosun::splat::training::gaussian_screen_share(
                means[dst * 3 + 0], means[dst * 3 + 1], means[dst * 3 + 2],
                cam_pos[0], cam_pos[1], cam_pos[2],
                log_scales[dst * 3 + 0], log_scales[dst * 3 + 1], log_scales[dst * 3 + 2],
                quats[dst * 4 + 0], quats[dst * 4 + 1], quats[dst * 4 + 2], quats[dst * 4 + 3],
                raw_opacities[dst]);
            shares[dst] = fmaxf(shares[dst], share);
        }
    } // namespace

    void launch_accumulate_angular_screen_share(
        const int32_t* radii,
        const float* means,
        const float* log_scales,
        const float* quats,
        const float* raw_opacities,
        const float* cam_pos,
        float* shares,
        size_t n,
        cudaStream_t stream,
        const int32_t* vis_gids,
        const size_t shares_limit) {
        if (n == 0 || radii == nullptr || means == nullptr || log_scales == nullptr ||
            quats == nullptr || raw_opacities == nullptr || cam_pos == nullptr || shares == nullptr)
            return;
        accumulate_angular_screen_share_kernel<<<(n + 255) / 256, 256, 0, stream>>>(
            radii, means, log_scales, quats, raw_opacities, cam_pos, shares, n, vis_gids, shares_limit);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.densify.accumulate_angular_screen_share");
    }

    namespace {
        __global__ void build_chunk_max_log_scale_kernel(
            const float* __restrict__ log_scales,
            const size_t n,
            float* __restrict__ chunk_max_log_scale) {
            constexpr float kNegMax = -3.402823466e+38f;
            const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            float smax = kNegMax;
            if (idx < n) {
                const float s0 = log_scales[idx * 3 + 0];
                const float s1 = log_scales[idx * 3 + 1];
                const float s2 = log_scales[idx * 3 + 2];
                if (!isnan(s0)) smax = fmaxf(smax, s0);
                if (!isnan(s1)) smax = fmaxf(smax, s1);
                if (!isnan(s2)) smax = fmaxf(smax, s2);
            }
#pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                smax = fmaxf(smax, __shfl_xor_sync(0xffffffffu, smax, offset));
            }
            __shared__ float sm_max[8];
            const int lane = static_cast<int>(threadIdx.x) & 31;
            const int warp_id = static_cast<int>(threadIdx.x) >> 5;
            if (lane == 0) {
                sm_max[warp_id] = smax;
            }
            __syncthreads();
            if (warp_id == 0) {
                smax = (lane < 8) ? sm_max[lane] : kNegMax;
#pragma unroll
                for (int offset = 4; offset > 0; offset >>= 1) {
                    smax = fmaxf(smax, __shfl_xor_sync(0xffffffffu, smax, offset));
                }
                if (lane == 0) {
                    chunk_max_log_scale[blockIdx.x] = smax;
                }
            }
        }

        __global__ void accumulate_culled_front_screen_share_kernel(
            const float* __restrict__ means,
            const float* __restrict__ log_scales,
            const float* __restrict__ raw_opacities,
            const float* __restrict__ quats,
            const float* __restrict__ viewmat,
            const float* __restrict__ cam_pos,
            const bool is_fisheye_or_wide,
            const float tan_half_fov_x,
            const float tan_half_fov_y,
            const float limit,
            float* __restrict__ shares,
            const size_t n,
            int32_t* __restrict__ gid_to_vis_clear,
            uint8_t* __restrict__ ss_active_block,
            const float* __restrict__ chunk_aabb,
            const float* __restrict__ chunk_max_log_scale,
            const bool clear_gid_to_vis) {
            constexpr float kMaxExtend = 3.33f;
            const float k_ratio = (2.0f * limit) / (1.0f + limit * limit);
            if (chunk_aabb != nullptr && chunk_max_log_scale != nullptr) {
                const float4 bmin = reinterpret_cast<const float4*>(chunk_aabb)[static_cast<size_t>(blockIdx.x) * 2u + 0u];
                const float4 bmax = reinterpret_cast<const float4*>(chunk_aabb)[static_cast<size_t>(blockIdx.x) * 2u + 1u];
                const float smax = chunk_max_log_scale[blockIdx.x];
                if (bmin.x > bmax.x || bmin.y > bmax.y || bmin.z > bmax.z || smax <= -3.0e38f) {
                    return;
                }
                const float r_hi_blk = expf(smax) * kMaxExtend;
                if (isfinite(r_hi_blk)) {
                    const float cx = cam_pos[0];
                    const float cy = cam_pos[1];
                    const float cz = cam_pos[2];
                    const float dx = fmaxf(0.0f, fmaxf(bmin.x - cx, cx - bmax.x));
                    const float dy = fmaxf(0.0f, fmaxf(bmin.y - cy, cy - bmax.y));
                    const float dz = fmaxf(0.0f, fmaxf(bmin.z - cz, cz - bmax.z));
                    const float d2_min = dx * dx + dy * dy + dz * dz;
                    const float r_safe = r_hi_blk * (1.0f + 1e-4f);
                    const float d2_safe = d2_min * (1.0f - 1e-4f);
                    if (isfinite(d2_safe) && isfinite(r_safe * r_safe) &&
                        !(r_safe * r_safe > (k_ratio * k_ratio) * d2_safe)) {
                        return;
                    }
                }
            }

            const size_t dst = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (dst >= n)
                return;

            const bool is_vis = (gid_to_vis_clear != nullptr && gid_to_vis_clear[dst] >= 0);
            if (clear_gid_to_vis && is_vis) {
                gid_to_vis_clear[dst] = -1;
            }

            const float mx = means[dst * 3 + 0];
            const float my = means[dst * 3 + 1];
            const float mz = means[dst * 3 + 2];

            if (!is_vis) {
                const float zc = viewmat[8] * mx + viewmat[9] * my + viewmat[10] * mz + viewmat[11];
                if (!(zc > 0.01f))
                    return;

                if (!is_fisheye_or_wide) {
                    const float xc = viewmat[0] * mx + viewmat[1] * my + viewmat[2] * mz + viewmat[3];
                    const float yc = viewmat[4] * mx + viewmat[5] * my + viewmat[6] * mz + viewmat[7];
                    if (fabsf(xc) > zc * tan_half_fov_x * 1.15f ||
                        fabsf(yc) > zc * tan_half_fov_y * 1.15f)
                        return;
                }
            }

            const float cx = cam_pos[0];
            const float cy = cam_pos[1];
            const float cz = cam_pos[2];
            const float dx = mx - cx;
            const float dy = my - cy;
            const float dz = mz - cz;
            const float d2 = dx * dx + dy * dy + dz * dz;

            const float sx = log_scales[dst * 3 + 0];
            const float sy = log_scales[dst * 3 + 1];
            const float sz = log_scales[dst * 3 + 2];
            const float max_log = fmaxf(sx, fmaxf(sy, sz));

            const float r_hi = expf(max_log) * kMaxExtend;
            if (!(r_hi * r_hi > (k_ratio * k_ratio) * d2))
                return;

            if (shares[dst] >= 1.0f)
                return;

            float q0 = 1.0f;
            float q1 = 0.0f;
            float q2 = 0.0f;
            float q3 = 0.0f;
            if (quats != nullptr) {
                q0 = quats[dst * 4 + 0];
                q1 = quats[dst * 4 + 1];
                q2 = quats[dst * 4 + 2];
                q3 = quats[dst * 4 + 3];
                const float qn2 = q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3;
                if (!(qn2 >= 1e-8f) || !isfinite(qn2))
                    return;
            }

            const float raw_op = raw_opacities[dst];
            if (1.0f / (1.0f + expf(-raw_op)) < (1.0f / 255.0f))
                return;

            const float share = geosun::splat::training::gaussian_screen_share(
                mx, my, mz, cx, cy, cz, sx, sy, sz, q0, q1, q2, q3, raw_op);
            if (share > limit) {
                shares[dst] = fmaxf(shares[dst], share);
                if (ss_active_block != nullptr) {
                    ss_active_block[dst >> 5] = 1u;
                }
            }
        }
    } // namespace

    void launch_build_chunk_max_log_scale(
        const float* log_scales,
        const size_t n,
        float* chunk_max_log_scale,
        cudaStream_t stream) {
        if (n == 0 || log_scales == nullptr || chunk_max_log_scale == nullptr)
            return;
        stream = geosun::splat::resolve_stream(stream);
        constexpr int kBlock = 256;
        const int blocks = static_cast<int>((n + kBlock - 1) / kBlock);
        build_chunk_max_log_scale_kernel<<<blocks, kBlock, 0, stream>>>(
            log_scales, n, chunk_max_log_scale);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.densify.build_chunk_max_log_scale");
    }

    void launch_accumulate_culled_front_screen_share(
        const float* means,
        const float* log_scales,
        const float* raw_opacities,
        const float* quats,
        const float* viewmat,
        const float* cam_pos,
        const bool is_fisheye_or_wide,
        const float tan_half_fov_x,
        const float tan_half_fov_y,
        const float limit,
        float* shares,
        const size_t n,
        cudaStream_t stream,
        int32_t* gid_to_vis_clear,
        uint8_t* ss_active_block,
        const float* chunk_aabb,
        const float* chunk_max_log_scale,
        const bool clear_gid_to_vis) {
        if (n == 0 || !(limit > 0.0f) || !(limit < 1.0f) ||
            means == nullptr || log_scales == nullptr || raw_opacities == nullptr ||
            viewmat == nullptr || cam_pos == nullptr || shares == nullptr)
            return;
        const bool use_chunk_cull = (chunk_aabb != nullptr && chunk_max_log_scale != nullptr);
        LFS_ASSERT_MSG(!(use_chunk_cull && clear_gid_to_vis && gid_to_vis_clear != nullptr),
                       "launch_accumulate_culled_front_screen_share: chunk culling requires sparse gid_to_vis clear (clear_gid_to_vis=false)");
        LFS_ASSERT_MSG(!use_chunk_cull || (reinterpret_cast<uintptr_t>(chunk_aabb) & 15u) == 0u,
                       "launch_accumulate_culled_front_screen_share: chunk_aabb must be 16-byte aligned");
        stream = geosun::splat::resolve_stream(stream);
        constexpr int kBlock = 256;
        const int blocks = static_cast<int>((n + kBlock - 1) / kBlock);
        accumulate_culled_front_screen_share_kernel<<<blocks, kBlock, 0, stream>>>(
            means, log_scales, raw_opacities, quats, viewmat, cam_pos,
            is_fisheye_or_wide, tan_half_fov_x, tan_half_fov_y, limit, shares, n,
            gid_to_vis_clear, ss_active_block,
            use_chunk_cull ? chunk_aabb : nullptr,
            use_chunk_cull ? chunk_max_log_scale : nullptr,
            clear_gid_to_vis);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.densify.accumulate_culled_front_screen_share");
    }

    namespace {
        __global__ void clip_log_scale_by_screen_share_kernel(
            float* __restrict__ log_scales,
            const float* __restrict__ max_share,
            const float limit,
            const size_t n) {
            const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= n)
                return;
            const float share = max_share[i];
            if (!(share > limit))
                return;
            const float s0 = log_scales[i * 3 + 0];
            const float s1 = log_scales[i * 3 + 1];
            const float s2 = log_scales[i * 3 + 2];
            const float max_log = fmaxf(s0, fmaxf(s1, s2));
            const float cap_log = geosun::splat::training::screen_share_clip_target_log_scale(
                max_log, share, limit);
            if (!(cap_log < max_log))
                return;
            if (s0 > cap_log)
                log_scales[i * 3 + 0] = cap_log;
            if (s1 > cap_log)
                log_scales[i * 3 + 1] = cap_log;
            if (s2 > cap_log)
                log_scales[i * 3 + 2] = cap_log;
        }
    } // namespace

    void launch_clip_log_scale_by_screen_share(
        float* log_scales,
        const float* max_share,
        float limit,
        size_t n,
        cudaStream_t stream) {
        LFS_ASSERT_MSG(log_scales != nullptr && max_share != nullptr,
                       "screen-share clip requires log_scales and max_share");
        if (n == 0 || !(limit > 0.0f) || !(limit < 1.0f))
            return;
        stream = geosun::splat::resolve_stream(stream);
        constexpr int kBlock = 256;
        const int blocks = static_cast<int>((n + kBlock - 1) / kBlock);
        clip_log_scale_by_screen_share_kernel<<<blocks, kBlock, 0, stream>>>(
            log_scales, max_share, limit, n);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.densify.clip_screen_share");
    }

    namespace {
        __global__ void decay_screen_share_after_clip_kernel(
            float* __restrict__ max_share,
            const float limit,
            const size_t n) {
            const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= n)
                return;
            const float s = max_share[i];
            max_share[i] = (s > 2.0f * limit) ? (0.5f * s) : 0.0f;
        }
    } // namespace

    void launch_decay_screen_share_after_clip(
        float* max_share,
        const float limit,
        const size_t n,
        cudaStream_t stream) {
        if (n == 0 || max_share == nullptr)
            return;
        stream = geosun::splat::resolve_stream(stream);
        const float safe_limit = (limit > 0.0f && limit < 1.0f) ? limit : 1.0f;
        constexpr int kBlock = 256;
        const int blocks = static_cast<int>((n + kBlock - 1) / kBlock);
        decay_screen_share_after_clip_kernel<<<blocks, kBlock, 0, stream>>>(
            max_share, safe_limit, n);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.densify.decay_screen_share");
    }

    namespace {
        __global__ void mask_grad_open_unit_interval_inplace_kernel(
            const float* __restrict__ val,
            float* __restrict__ grad,
            const size_t n) {
            const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
            for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
                const float v = val[i];
                if (!(v > 0.0f && v < 1.0f)) {
                    grad[i] = 0.0f;
                }
            }
        }

        __global__ void mask_grad_lt_one_inplace_kernel(
            const float* __restrict__ val,
            float* __restrict__ grad,
            const size_t n) {
            const size_t stride = static_cast<size_t>(gridDim.x) * blockDim.x;
            for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < n; i += stride) {
                if (!(val[i] < 1.0f)) {
                    grad[i] = 0.0f;
                }
            }
        }

        __global__ void zero_rows_at_indices_kernel(
            const int32_t* __restrict__ indices,
            const uint32_t count,
            float* __restrict__ p0,
            float* __restrict__ p1,
            float* __restrict__ p2,
            float* __restrict__ p3,
            int32_t* __restrict__ gid_to_vis,
            const int32_t gid_fill_val,
            uint8_t* __restrict__ u8_buf,
            const uint32_t row_limit) {
            const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= count)
                return;
            const int32_t idx = indices[i];
            if (idx < 0)
                return;
            if (gid_to_vis)
                gid_to_vis[idx] = gid_fill_val;
            if (row_limit > 0u && static_cast<uint32_t>(idx) >= row_limit)
                return;
            if (p0)
                p0[idx] = 0.0f;
            if (p1)
                p1[idx] = 0.0f;
            if (p2)
                p2[idx] = 0.0f;
            if (p3)
                p3[idx] = 0.0f;
            if (u8_buf)
                u8_buf[idx] = 0u;
        }

        __global__ void clamp_seam_band_log_scales_kernel(
            const float* __restrict__ means,
            float* __restrict__ log_scales,
            const size_t n,
            const float cmin_x, const float cmin_y, const float cmin_z,
            const float cmax_x, const float cmax_y, const float cmax_z,
            const float band_w,
            const float max_log_scale,
            const bool guard_z,
            const uint8_t neighbor_face_mask) {
            const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= n)
                return;
            const float mx = means[3 * i + 0];
            const float my = means[3 * i + 1];
            const float mz = means[3 * i + 2];
            if (mx < cmin_x - band_w || mx > cmax_x + band_w ||
                my < cmin_y - band_w || my > cmax_y + band_w) {
                return;
            }
            if (guard_z && (mz < cmin_z - band_w || mz > cmax_z + band_w)) {
                return;
            }
            float d_face = INFINITY;
            if (neighbor_face_mask & 1u) d_face = fminf(d_face, fabsf(mx - cmin_x));
            if (neighbor_face_mask & 2u) d_face = fminf(d_face, fabsf(mx - cmax_x));
            if (neighbor_face_mask & 4u) d_face = fminf(d_face, fabsf(my - cmin_y));
            if (neighbor_face_mask & 8u) d_face = fminf(d_face, fabsf(my - cmax_y));
            if (guard_z) {
                if (neighbor_face_mask & 16u) d_face = fminf(d_face, fabsf(mz - cmin_z));
                if (neighbor_face_mask & 32u) d_face = fminf(d_face, fabsf(mz - cmax_z));
            }
            if (d_face > band_w) {
                return;
            }
            float* const s = log_scales + 3 * i;
            if (s[0] > max_log_scale) s[0] = max_log_scale;
            if (s[1] > max_log_scale) s[1] = max_log_scale;
            if (s[2] > max_log_scale) s[2] = max_log_scale;
        }
    } // namespace

    void launch_mask_grad_open_unit_interval_inplace(
        const float* val,
        float* grad,
        const size_t n,
        cudaStream_t stream) {
        if (n == 0 || val == nullptr || grad == nullptr)
            return;
        stream = geosun::splat::resolve_stream(stream);
        constexpr int kBlock = 256;
        const size_t wanted = (n + kBlock - 1) / kBlock;
        const int blocks = static_cast<int>(std::clamp<size_t>(wanted, 1u, 65535u));
        mask_grad_open_unit_interval_inplace_kernel<<<blocks, kBlock, 0, stream>>>(val, grad, n);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.loss.mask_grad_open_unit_interval_inplace");
    }

    void launch_mask_grad_lt_one_inplace(
        const float* val,
        float* grad,
        const size_t n,
        cudaStream_t stream) {
        if (n == 0 || val == nullptr || grad == nullptr)
            return;
        stream = geosun::splat::resolve_stream(stream);
        constexpr int kBlock = 256;
        const size_t wanted = (n + kBlock - 1) / kBlock;
        const int blocks = static_cast<int>(std::clamp<size_t>(wanted, 1u, 65535u));
        mask_grad_lt_one_inplace_kernel<<<blocks, kBlock, 0, stream>>>(val, grad, n);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.loss.mask_grad_lt_one_inplace");
    }

    void launch_zero_rows_at_indices(
        const int32_t* indices,
        const uint32_t count,
        float* p0,
        float* p1,
        float* p2,
        float* p3,
        int32_t* gid_to_vis,
        const int32_t gid_fill_val,
        cudaStream_t stream,
        uint8_t* u8_buf,
        const uint32_t row_limit) {
        if (count == 0u || indices == nullptr)
            return;
        if (!p0 && !p1 && !p2 && !p3 && !gid_to_vis && !u8_buf)
            return;
        stream = geosun::splat::resolve_stream(stream);
        constexpr uint32_t kBlock = 256u;
        const uint32_t blocks = (count + kBlock - 1u) / kBlock;
        zero_rows_at_indices_kernel<<<blocks, kBlock, 0, stream>>>(
            indices, count, p0, p1, p2, p3, gid_to_vis, gid_fill_val, u8_buf, row_limit);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.densify.zero_rows_at_indices");
    }

    void launch_clamp_seam_band_log_scales(
        const float* means,
        float* log_scales,
        const size_t n,
        const SeamScaleGuardConfig& cfg,
        cudaStream_t stream) {
        const uint8_t effective_mask =
            static_cast<uint8_t>(cfg.neighbor_face_mask & (cfg.guard_z_faces ? 0x3Fu : 0x0Fu));
        if (!cfg.enabled || n == 0u || !(cfg.band_width_m > 0.0f) ||
            effective_mask == 0u || means == nullptr || log_scales == nullptr) {
            return;
        }
        stream = geosun::splat::resolve_stream(stream);
        constexpr int kBlock = 256;
        const int blocks = static_cast<int>((n + kBlock - 1) / kBlock);
        clamp_seam_band_log_scales_kernel<<<blocks, kBlock, 0, stream>>>(
            means, log_scales, n,
            cfg.core_min[0], cfg.core_min[1], cfg.core_min[2],
            cfg.core_max[0], cfg.core_max[1], cfg.core_max[2],
            cfg.band_width_m, cfg.max_log_scale, cfg.guard_z_faces, effective_mask);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.densify.clamp_seam_band_log_scales");
    }

} // namespace geosun::splat::training::kernels
