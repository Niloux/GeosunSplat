/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/assert.hpp"
#include "core/cuda_error.hpp"
#include "grad_alpha.hpp"
#include <cmath>
#include <cstdint>
#include <type_traits>

#include "kernel_stream.hpp"

namespace geosun::splat::training::kernels {

    namespace {
        constexpr int kThreadsPerBlock = 256;

        [[nodiscard]] inline unsigned int num_blocks_1d(const int total) {
            return static_cast<unsigned int>((total + kThreadsPerBlock - 1) / kThreadsPerBlock);
        }

        [[nodiscard]] inline unsigned int num_blocks_1d(const int64_t total) {
            return static_cast<unsigned int>((total + kThreadsPerBlock - 1) / kThreadsPerBlock);
        }

        template <bool kUseImage, bool kSubtract>
        __global__ void fused_background_compose_kernel(
            const float* __restrict__ image,
            const float* __restrict__ alpha,
            const float* __restrict__ background,
            float* __restrict__ output,
            int H, int W) {
            const int idx = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
            const int total = H * W;
            if (idx >= total)
                return;

            const int HW = total;
            const float alpha_complement = 1.0f - alpha[idx];
            const float sign = kSubtract ? -1.0f : 1.0f;

            if constexpr (kUseImage) {
                output[0 * HW + idx] = image[0 * HW + idx] + sign * alpha_complement * background[0 * HW + idx];
                output[1 * HW + idx] = image[1 * HW + idx] + sign * alpha_complement * background[1 * HW + idx];
                output[2 * HW + idx] = image[2 * HW + idx] + sign * alpha_complement * background[2 * HW + idx];
            } else {
                output[0 * HW + idx] = image[0 * HW + idx] + sign * alpha_complement * background[0];
                output[1 * HW + idx] = image[1 * HW + idx] + sign * alpha_complement * background[1];
                output[2 * HW + idx] = image[2 * HW + idx] + sign * alpha_complement * background[2];
            }
        }
    } // namespace

    __global__ void fused_grad_alpha_chw_kernel(
        const float* __restrict__ grad_image, // [3, H, W]
        const float* __restrict__ bg_color,   // [3]
        float* __restrict__ grad_alpha,       // [H, W]
        int H, int W) {
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        int total = H * W;

        if (idx >= total)
            return;

        int HW = H * W;
        float sum = grad_image[0 * HW + idx] * bg_color[0] +
                    grad_image[1 * HW + idx] * bg_color[1] +
                    grad_image[2 * HW + idx] * bg_color[2];

        grad_alpha[idx] = -sum;
    }

    __global__ void fused_grad_alpha_hwc_kernel(
        const float* __restrict__ grad_image, // [H, W, 3]
        const float* __restrict__ bg_color,   // [3]
        float* __restrict__ grad_alpha,       // [H, W]
        int H, int W) {
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        int total = H * W;

        if (idx >= total)
            return;

        int base = idx * 3;
        float r = grad_image[base + 0];
        float g = grad_image[base + 1];
        float b = grad_image[base + 2];

        float sum = r * bg_color[0] + g * bg_color[1] + b * bg_color[2];

        grad_alpha[idx] = -sum;
    }

    __global__ void fused_grad_alpha_hwc_vectorized_kernel(
        const float* __restrict__ grad_image,    // [H, W, 3]
        const float3* __restrict__ bg_color_vec, // [1] as float3
        float* __restrict__ grad_alpha,          // [H, W]
        int H, int W) {
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        int total = H * W;

        if (idx >= total)
            return;

        const float3* grad_vec = reinterpret_cast<const float3*>(grad_image);
        float3 grad_rgb = grad_vec[idx];
        float3 bg_rgb = bg_color_vec[0];

        float sum = grad_rgb.x * bg_rgb.x + grad_rgb.y * bg_rgb.y + grad_rgb.z * bg_rgb.z;

        grad_alpha[idx] = -sum;
    }

    void launch_fused_grad_alpha(
        const float* grad_image,
        const float* bg_color,
        float* grad_alpha,
        int H, int W,
        bool is_chw_layout,
        cudaStream_t stream) {
        stream = resolve_stream(stream);
        const int total = H * W;
        const unsigned int blocks = num_blocks_1d(total);

        if (is_chw_layout) {
            fused_grad_alpha_chw_kernel<<<blocks, kThreadsPerBlock, 0, stream>>>(
                grad_image, bg_color, grad_alpha, H, W);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.grad_alpha.fused_chw");
        } else {
            bool is_aligned = (reinterpret_cast<uintptr_t>(grad_image) % 16 == 0) &&
                              (reinterpret_cast<uintptr_t>(bg_color) % 16 == 0);

            if (is_aligned) {
                fused_grad_alpha_hwc_vectorized_kernel<<<blocks, kThreadsPerBlock, 0, stream>>>(
                    grad_image,
                    reinterpret_cast<const float3*>(bg_color),
                    grad_alpha,
                    H, W);
                LFS_CUDA_LAUNCH_CHECK(stream, "training.grad_alpha.fused_hwc_vec");
            } else {
                fused_grad_alpha_hwc_kernel<<<blocks, kThreadsPerBlock, 0, stream>>>(
                    grad_image, bg_color, grad_alpha, H, W);
                LFS_CUDA_LAUNCH_CHECK(stream, "training.grad_alpha.fused_hwc");
            }
        }
    }

    __global__ void fused_grad_alpha_with_image_kernel(
        const float* __restrict__ grad_image,
        const float* __restrict__ bg_image,
        float* __restrict__ grad_alpha,
        int H, int W) {
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        int total = H * W;

        if (idx >= total)
            return;

        int HW = H * W;

        float sum = 0.0f;
        for (int c = 0; c < 3; ++c) {
            sum += grad_image[c * HW + idx] * bg_image[c * HW + idx];
        }
        grad_alpha[idx] = -sum;
    }

    void launch_fused_grad_alpha_with_image(
        const float* grad_image,
        const float* bg_image,
        float* grad_alpha,
        int H, int W,
        cudaStream_t stream) {
        stream = resolve_stream(stream);
        const int total = H * W;
        const unsigned int blocks = num_blocks_1d(total);

        fused_grad_alpha_with_image_kernel<<<blocks, kThreadsPerBlock, 0, stream>>>(
            grad_image, bg_image, grad_alpha, H, W);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.grad_alpha.fused_with_image");
    }

    void launch_fused_background_blend(
        const float* image,
        const float* alpha,
        const float* bg_color,
        float* output,
        int H, int W,
        cudaStream_t stream) {
        stream = resolve_stream(stream);
        const int total = H * W;
        const unsigned int blocks = num_blocks_1d(total);
        fused_background_compose_kernel<false, false><<<blocks, kThreadsPerBlock, 0, stream>>>(
            image, alpha, bg_color, output, H, W);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.grad_alpha.bg_blend");
    }

    void launch_fused_background_blend_with_image(
        const float* image,
        const float* alpha,
        const float* bg_image,
        float* output,
        int H, int W,
        cudaStream_t stream) {
        stream = resolve_stream(stream);
        const int total = H * W;
        const unsigned int blocks = num_blocks_1d(total);
        fused_background_compose_kernel<true, false><<<blocks, kThreadsPerBlock, 0, stream>>>(
            image, alpha, bg_image, output, H, W);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.grad_alpha.bg_blend_image");
    }

    void launch_fused_background_unblend(
        float* image,
        const float* alpha,
        const float* bg_color,
        int H, int W,
        cudaStream_t stream) {
        stream = resolve_stream(stream);
        const int total = H * W;
        const unsigned int blocks = num_blocks_1d(total);
        fused_background_compose_kernel<false, true><<<blocks, kThreadsPerBlock, 0, stream>>>(
            image, alpha, bg_color, image, H, W);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.grad_alpha.bg_unblend");
    }

    void launch_fused_background_unblend_with_image(
        float* image,
        const float* alpha,
        const float* bg_image,
        int H, int W,
        cudaStream_t stream) {
        stream = resolve_stream(stream);
        const int total = H * W;
        const unsigned int blocks = num_blocks_1d(total);
        fused_background_compose_kernel<true, true><<<blocks, kThreadsPerBlock, 0, stream>>>(
            image, alpha, bg_image, image, H, W);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.grad_alpha.bg_unblend_image");
    }

    // ==================== Gradient Accumulation ====================
    // Simple element-wise addition: dst += src
    __global__ void grad_accumulate_kernel(
        float* __restrict__ dst,
        const float* __restrict__ src,
        int64_t n_elements) {
        int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (idx >= n_elements)
            return;

        dst[idx] += src[idx];
    }

    void launch_grad_accumulate(
        float* dst,
        const float* src,
        int64_t n_elements,
        cudaStream_t stream) {
        stream = resolve_stream(stream);
        const unsigned int blocks = num_blocks_1d(n_elements);
        grad_accumulate_kernel<<<blocks, kThreadsPerBlock, 0, stream>>>(
            dst, src, n_elements);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.grad_alpha.grad_accumulate");
    }

    // ==================== Gradient Norm Accumulate ====================
    // Computes ||grad_means[i]||_2 and adds to densification_info[i]
    __global__ void grad_norm_accumulate_kernel(
        float* __restrict__ densification_info, // [N]
        const float* __restrict__ grad_means,   // [N, 3]
        int64_t N) {
        int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (idx >= N)
            return;

        // Load gradient components
        int64_t base = idx * 3;
        float gx = grad_means[base + 0];
        float gy = grad_means[base + 1];
        float gz = grad_means[base + 2];

        // Compute L2 norm
        float norm = sqrtf(gx * gx + gy * gy + gz * gz);

        // Add to densification info
        densification_info[idx] += norm;
    }

    void launch_grad_norm_accumulate(
        float* densification_info,
        const float* grad_means,
        int64_t N,
        cudaStream_t stream) {
        stream = resolve_stream(stream);
        const unsigned int blocks = num_blocks_1d(N);
        grad_norm_accumulate_kernel<<<blocks, kThreadsPerBlock, 0, stream>>>(
            densification_info, grad_means, N);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.grad_alpha.grad_norm_accumulate");
    }

    // ==================== Bilinear Resize for CHW Tensors ====================
    // Resizes [C, H, W] float32 tensors using bilinear interpolation
    __global__ void bilinear_resize_chw_kernel(
        const float* __restrict__ src, // [C, src_H, src_W]
        float* __restrict__ dst,       // [C, dst_H, dst_W]
        int C,
        int src_H, int src_W,
        int dst_H, int dst_W) {
        int idx = blockIdx.x * blockDim.x + threadIdx.x;
        int total = dst_H * dst_W;

        if (idx >= total)
            return;

        int dst_y = idx / dst_W;
        int dst_x = idx % dst_W;

        // Compute source coordinates with half-pixel offset for proper alignment
        float src_y = (dst_y + 0.5f) * (float(src_H) / float(dst_H)) - 0.5f;
        float src_x = (dst_x + 0.5f) * (float(src_W) / float(dst_W)) - 0.5f;

        // Clamp to valid range
        src_y = fmaxf(0.0f, fminf(src_y, float(src_H - 1)));
        src_x = fmaxf(0.0f, fminf(src_x, float(src_W - 1)));

        // Get integer coordinates and interpolation weights
        int y0 = int(src_y);
        int x0 = int(src_x);
        int y1 = min(y0 + 1, src_H - 1);
        int x1 = min(x0 + 1, src_W - 1);

        float wy = src_y - float(y0);
        float wx = src_x - float(x0);

        // Precompute weights
        float w00 = (1.0f - wy) * (1.0f - wx);
        float w01 = (1.0f - wy) * wx;
        float w10 = wy * (1.0f - wx);
        float w11 = wy * wx;

        int src_HW = src_H * src_W;
        int dst_HW = dst_H * dst_W;

        // Bilinear interpolation for each channel
        for (int c = 0; c < C; ++c) {
            const float* src_c = src + c * src_HW;
            float val = w00 * src_c[y0 * src_W + x0] +
                        w01 * src_c[y0 * src_W + x1] +
                        w10 * src_c[y1 * src_W + x0] +
                        w11 * src_c[y1 * src_W + x1];
            dst[c * dst_HW + idx] = val;
        }
    }

    void launch_bilinear_resize_chw(
        const float* src,
        float* dst,
        int C,
        int src_H, int src_W,
        int dst_H, int dst_W,
        cudaStream_t stream) {
        stream = resolve_stream(stream);
        const int total = dst_H * dst_W;
        const unsigned int blocks = num_blocks_1d(total);
        bilinear_resize_chw_kernel<<<blocks, kThreadsPerBlock, 0, stream>>>(
            src, dst, C, src_H, src_W, dst_H, dst_W);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.grad_alpha.bilinear_resize_chw");
    }

    __device__ __forceinline__ uint32_t pcg_hash(uint32_t v) {
        uint32_t state = v * 747796405u + 2891336453u;
        uint32_t word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
        return (word >> 22u) ^ word;
    }

    __device__ __forceinline__ float uint_to_float(uint32_t v) {
        return static_cast<float>(v) * (1.0f / 4294967296.0f);
    }

    __global__ void random_background_kernel(
        float* __restrict__ output,
        const int HW,
        const uint32_t seed,
        const float power) {
        const int idx = blockIdx.x * blockDim.x + threadIdx.x;

        if (idx >= HW)
            return;

        const uint32_t base = seed ^ static_cast<uint32_t>(idx);
        float r = uint_to_float(pcg_hash(base));
        float g = uint_to_float(pcg_hash(base + 0x9E3779B9u));
        float b = uint_to_float(pcg_hash(base + 0x6C8E9CF9u));
        if (power != 1.0f) {
            r = powf(fmaxf(r, 1.0e-6f), power);
            g = powf(fmaxf(g, 1.0e-6f), power);
            b = powf(fmaxf(b, 1.0e-6f), power);
        }
        output[idx] = r;
        output[HW + idx] = g;
        output[2 * HW + idx] = b;
    }

    void launch_random_background(
        float* output,
        const int H, const int W,
        const uint64_t seed,
        cudaStream_t stream,
        const float power) {
        stream = resolve_stream(stream);
        const int HW = H * W;
        const unsigned int blocks = num_blocks_1d(HW);
        random_background_kernel<<<blocks, kThreadsPerBlock, 0, stream>>>(
            output, HW, static_cast<uint32_t>(seed), power);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.grad_alpha.random_background");
    }

    template <typename TargetT>
    __global__ void apply_saturation_mask_kernel(
        const float* __restrict__ rendered,
        const TargetT* __restrict__ target,
        const float* __restrict__ existing_weight,
        float* __restrict__ out_weight,
        const int HW,
        const float threshold) {
        const int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= HW)
            return;

        const float base_w = existing_weight ? existing_weight[idx] : 1.0f;
        if (!(base_w > 0.0f)) {
            out_weight[idx] = 0.0f;
            return;
        }

        float tr, tg, tb;
        if constexpr (std::is_same_v<TargetT, uint8_t>) {
            constexpr float kInv255 = 1.0f / 255.0f;
            tr = static_cast<float>(target[idx]) * kInv255;
            tg = static_cast<float>(target[HW + idx]) * kInv255;
            tb = static_cast<float>(target[2 * HW + idx]) * kInv255;
        } else {
            tr = target[idx];
            tg = target[HW + idx];
            tb = target[2 * HW + idx];
        }

        // Require all 3 channels >= threshold on BOTH target and prediction so warm sunlit white
        // walls, colored lamps, converging emitters, and yellow-tinted renders keep full gradient.
        const float gt_min = fminf(tr, fminf(tg, tb));
        const float pred_min = fminf(rendered[idx], fminf(rendered[HW + idx], rendered[2 * HW + idx]));
        const bool both_saturated = (gt_min >= threshold) && (pred_min >= threshold);
        out_weight[idx] = both_saturated ? 0.0f : base_w;
    }

    void launch_apply_saturation_mask(
        const float* rendered,
        const float* target,
        const float* existing_weight,
        float* out_weight,
        const int H, const int W,
        const float threshold,
        cudaStream_t stream) {
        stream = resolve_stream(stream);
        const int HW = H * W;
        if (HW <= 0)
            return;
        const unsigned int blocks = num_blocks_1d(HW);
        apply_saturation_mask_kernel<float><<<blocks, kThreadsPerBlock, 0, stream>>>(
            rendered, target, existing_weight, out_weight, HW, threshold);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.grad_alpha.apply_saturation_mask");
    }

    void launch_apply_saturation_mask_u8(
        const float* rendered,
        const uint8_t* target,
        const float* existing_weight,
        float* out_weight,
        const int H, const int W,
        const float threshold,
        cudaStream_t stream) {
        stream = resolve_stream(stream);
        const int HW = H * W;
        if (HW <= 0)
            return;
        const unsigned int blocks = num_blocks_1d(HW);
        apply_saturation_mask_kernel<uint8_t><<<blocks, kThreadsPerBlock, 0, stream>>>(
            rendered, target, existing_weight, out_weight, HW, threshold);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.grad_alpha.apply_saturation_mask_u8");
    }

    template <typename TargetT, typename StructT>
    __global__ void apply_saturation_and_structure_kernel(
        const float* __restrict__ rendered,
        const TargetT* __restrict__ target,
        const float* __restrict__ existing_weight,
        const StructT* __restrict__ structure,
        float* __restrict__ out_sat_weight,
        float* __restrict__ out_struct_weight,
        const int H, const int W,
        const float threshold,
        const float structure_gain,
        const bool valid_padding) {
        const int HW = H * W;
        const int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= HW)
            return;

        const float base_w = existing_weight ? existing_weight[idx] : 1.0f;
        float sat_w = 0.0f;
        if (base_w > 0.0f) {
            float tr, tg, tb;
            if constexpr (std::is_same_v<TargetT, uint8_t>) {
                constexpr float kInv255 = 1.0f / 255.0f;
                tr = static_cast<float>(target[idx]) * kInv255;
                tg = static_cast<float>(target[HW + idx]) * kInv255;
                tb = static_cast<float>(target[2 * HW + idx]) * kInv255;
            } else {
                tr = target[idx];
                tg = target[HW + idx];
                tb = target[2 * HW + idx];
            }
            const float gt_min = fminf(tr, fminf(tg, tb));
            const float pred_min = fminf(rendered[idx], fminf(rendered[HW + idx], rendered[2 * HW + idx]));
            const bool both_saturated = (gt_min >= threshold) && (pred_min >= threshold);
            sat_w = both_saturated ? 0.0f : base_w;
        }
        out_sat_weight[idx] = sat_w;

        if (!(sat_w > 0.0f)) {
            out_struct_weight[idx] = 0.0f;
            return;
        }

        bool inside = true;
        if (valid_padding && H > 10 && W > 10) {
            const int x = idx % W;
            const int y = idx / W;
            inside = (x >= 5 && x < W - 5 && y >= 5 && y < H - 5);
        }
        constexpr float kStructureCap = 4.0f;
        constexpr float kStructureU8Scale = kStructureCap / 255.0f;
        float s_val;
        if constexpr (std::is_same_v<StructT, uint8_t>) {
            s_val = static_cast<float>(structure[idx]) * kStructureU8Scale;
        } else {
            s_val = fminf(fmaxf(structure[idx], 0.0f), kStructureCap);
        }
        out_struct_weight[idx] = inside ? sat_w * (1.0f + structure_gain * s_val) : 0.0f;
    }

    void launch_apply_saturation_and_structure_weight(
        const float* rendered,
        const float* target,
        const float* existing_weight,
        const void* structure,
        const bool structure_is_u8,
        float* out_sat_weight,
        float* out_struct_weight,
        const int H, const int W,
        const float threshold,
        const float structure_gain,
        const bool valid_padding,
        cudaStream_t stream) {
        stream = resolve_stream(stream);
        const int HW = H * W;
        if (HW <= 0)
            return;
        LFS_ASSERT_MSG(rendered != nullptr && target != nullptr && structure != nullptr &&
                           out_sat_weight != nullptr && out_struct_weight != nullptr,
                       "launch_apply_saturation_and_structure_weight: required buffers must not be null");
        LFS_ASSERT_MSG(std::isfinite(structure_gain) && structure_gain >= 0.0f && structure_gain <= 4.0f,
                       "launch_apply_saturation_and_structure_weight: structure_gain must be finite and in [0, 4]");
        const unsigned int blocks = num_blocks_1d(HW);
        if (structure_is_u8) {
            apply_saturation_and_structure_kernel<float, uint8_t><<<blocks, kThreadsPerBlock, 0, stream>>>(
                rendered, target, existing_weight, static_cast<const uint8_t*>(structure),
                out_sat_weight, out_struct_weight, H, W, threshold, structure_gain, valid_padding);
        } else {
            apply_saturation_and_structure_kernel<float, float><<<blocks, kThreadsPerBlock, 0, stream>>>(
                rendered, target, existing_weight, static_cast<const float*>(structure),
                out_sat_weight, out_struct_weight, H, W, threshold, structure_gain, valid_padding);
        }
        LFS_CUDA_LAUNCH_CHECK(stream, "training.grad_alpha.apply_saturation_and_structure");
    }

    void launch_apply_saturation_and_structure_weight_u8(
        const float* rendered,
        const uint8_t* target,
        const float* existing_weight,
        const void* structure,
        const bool structure_is_u8,
        float* out_sat_weight,
        float* out_struct_weight,
        const int H, const int W,
        const float threshold,
        const float structure_gain,
        const bool valid_padding,
        cudaStream_t stream) {
        stream = resolve_stream(stream);
        const int HW = H * W;
        if (HW <= 0)
            return;
        LFS_ASSERT_MSG(rendered != nullptr && target != nullptr && structure != nullptr &&
                           out_sat_weight != nullptr && out_struct_weight != nullptr,
                       "launch_apply_saturation_and_structure_weight_u8: required buffers must not be null");
        LFS_ASSERT_MSG(std::isfinite(structure_gain) && structure_gain >= 0.0f && structure_gain <= 4.0f,
                       "launch_apply_saturation_and_structure_weight_u8: structure_gain must be finite and in [0, 4]");
        const unsigned int blocks = num_blocks_1d(HW);
        if (structure_is_u8) {
            apply_saturation_and_structure_kernel<uint8_t, uint8_t><<<blocks, kThreadsPerBlock, 0, stream>>>(
                rendered, target, existing_weight, static_cast<const uint8_t*>(structure),
                out_sat_weight, out_struct_weight, H, W, threshold, structure_gain, valid_padding);
        } else {
            apply_saturation_and_structure_kernel<uint8_t, float><<<blocks, kThreadsPerBlock, 0, stream>>>(
                rendered, target, existing_weight, static_cast<const float*>(structure),
                out_sat_weight, out_struct_weight, H, W, threshold, structure_gain, valid_padding);
        }
        LFS_CUDA_LAUNCH_CHECK(stream, "training.grad_alpha.apply_saturation_and_structure_u8");
    }

    __global__ void gather_loss_scalars_kernel(const LossScalarGatherArgs args, float* __restrict__ dst) {
        const int i = static_cast<int>(threadIdx.x);
        if (i < args.count) {
            const float* const p = args.ptrs[i];
            dst[i] = (p != nullptr) ? *p : args.defaults[i];
        }
    }

    void launch_gather_loss_scalars(
        const LossScalarGatherArgs& args,
        float* dst_device,
        cudaStream_t stream) {
        if (args.count <= 0 || dst_device == nullptr)
            return;
        stream = resolve_stream(stream);
        gather_loss_scalars_kernel<<<1, 32, 0, stream>>>(args, dst_device);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.grad_alpha.gather_loss_scalars");
    }

    __global__ void add_two_buffers_vec4_kernel(
        const float4* __restrict__ a,
        const float4* __restrict__ b,
        float4* __restrict__ dst,
        const int64_t n4) {
        const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (idx >= n4)
            return;
        const float4 va = a[idx];
        const float4 vb = b[idx];
        dst[idx] = make_float4(va.x + vb.x, va.y + vb.y, va.z + vb.z, va.w + vb.w);
    }

    __global__ void add_two_buffers_kernel(
        const float* __restrict__ a,
        const float* __restrict__ b,
        float* __restrict__ dst,
        const int64_t n) {
        const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (idx >= n)
            return;
        dst[idx] = a[idx] + b[idx];
    }

    void launch_add_two_buffers(
        const float* a,
        const float* b,
        float* dst,
        const int64_t n_elements,
        cudaStream_t stream) {
        if (n_elements <= 0)
            return;
        stream = resolve_stream(stream);
        const bool aligned16 =
            ((reinterpret_cast<uintptr_t>(a) | reinterpret_cast<uintptr_t>(b) |
              reinterpret_cast<uintptr_t>(dst)) & 15u) == 0u;
        if (aligned16 && (n_elements & 3) == 0) {
            const int64_t n4 = n_elements >> 2;
            add_two_buffers_vec4_kernel<<<num_blocks_1d(n4), kThreadsPerBlock, 0, stream>>>(
                reinterpret_cast<const float4*>(a),
                reinterpret_cast<const float4*>(b),
                reinterpret_cast<float4*>(dst),
                n4);
        } else {
            add_two_buffers_kernel<<<num_blocks_1d(n_elements), kThreadsPerBlock, 0, stream>>>(
                a, b, dst, n_elements);
        }
        LFS_CUDA_LAUNCH_CHECK(stream, "training.grad_alpha.add_two_buffers");
    }

} // namespace geosun::splat::training::kernels
