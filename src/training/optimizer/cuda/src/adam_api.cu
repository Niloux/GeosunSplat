/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "adam_api.h"
#include "adam_kernels.cuh"
#include "optimizer_config.h"
#include "utils.h"

#include <algorithm>
#include <cstddef>
#include <stdexcept>

namespace fast_lfs::optimizer {

    void adam_step_joint_contiguous_raw(
        float* param,
        std::uint8_t* packed,
        float* bounds,
        const float* param_grad,
        const bool* crop_damping_mask,
        const int crop_damping_mask_size,
        const float cropbox_lr_scale,
        const int n_prims,
        const int n_attr,
        const int bits,
        const float lr,
        const float beta1,
        const float beta2,
        const float eps,
        const float bias_correction1_rcp,
        const float bias_correction2_sqrt_rcp,
        cudaStream_t stream,
        float* screen_share_max,
        const int screen_share_n,
        const float screen_share_limit,
        const float screen_share_penalty,
        const std::uint32_t sr_seed,
        const bool sb_comp_lr,
        const int grad_n_prims) {
        LFS_VALIDATE_CUDA_DEVICE_POINTER(param, "param");
        LFS_VALIDATE_CUDA_DEVICE_POINTER(packed, "joint_packed");
        LFS_VALIDATE_CUDA_DEVICE_POINTER(bounds, "joint_bounds");
        LFS_VALIDATE_CUDA_DEVICE_POINTER(param_grad, "param_grad");
        if (screen_share_max != nullptr) {
            LFS_VALIDATE_CUDA_DEVICE_POINTER(screen_share_max, "screen_share_max");
        }
        if (n_prims <= 0 || n_attr <= 0) {
            throw std::runtime_error("adam_step_joint_contiguous: n_prims and n_attr must be positive");
        }
        if (n_attr > 48) {
            throw std::runtime_error("adam_step_joint_contiguous: n_attr exceeds max supported 48");
        }
        constexpr int kCtaThreads = 256;
        static_assert(kCtaThreads == 8 * geosun::splat::training::joint_adam::kBlockSizeDevice);
        const int n_blocks = (n_prims + kCtaThreads - 1) / kCtaThreads;
        auto launch_contiguous = [&]<int BITS, int MAX_ATTR>() {
            kernels::adam::adam_step_joint_contiguous_cu<float, BITS, MAX_ATTR><<<n_blocks, kCtaThreads, 0, stream>>>(
                param, packed, bounds, param_grad,
                crop_damping_mask, crop_damping_mask_size, cropbox_lr_scale,
                n_prims, n_attr, lr, beta1, beta2, eps,
                bias_correction1_rcp, bias_correction2_sqrt_rcp,
                screen_share_max, screen_share_n, screen_share_limit, screen_share_penalty,
                sr_seed, sb_comp_lr, grad_n_prims);
        };
        if (bits == 16) {
            if (n_attr <= 16)
                launch_contiguous.template operator()<16, 16>();
            else
                launch_contiguous.template operator()<16, 48>();
        } else if (bits == 8) {
            if (n_attr <= 16)
                launch_contiguous.template operator()<8, 16>();
            else
                launch_contiguous.template operator()<8, 48>();
        } else {
            throw std::runtime_error("adam_step_joint_contiguous: bits must be 8 or 16");
        }
        LFS_CUDA_LAUNCH_CHECK(stream, "adam_step_joint_contiguous_raw");
    }

    void adam_step_joint_contiguous_fp16_raw(
        __half* param,
        std::uint8_t* packed,
        float* bounds,
        const float* param_grad,
        const bool* crop_damping_mask,
        const int crop_damping_mask_size,
        const float cropbox_lr_scale,
        const int n_prims,
        const int n_attr,
        const int bits,
        const float lr,
        const float beta1,
        const float beta2,
        const float eps,
        const float bias_correction1_rcp,
        const float bias_correction2_sqrt_rcp,
        cudaStream_t stream,
        const std::uint32_t sr_seed,
        const bool sb_comp_lr,
        const int grad_n_prims) {
        LFS_VALIDATE_CUDA_DEVICE_POINTER(param, "param");
        LFS_VALIDATE_CUDA_DEVICE_POINTER(packed, "joint_packed");
        LFS_VALIDATE_CUDA_DEVICE_POINTER(bounds, "joint_bounds");
        LFS_VALIDATE_CUDA_DEVICE_POINTER(param_grad, "param_grad");
        if (n_prims <= 0 || n_attr <= 0) {
            throw std::runtime_error("adam_step_joint_contiguous_fp16: n_prims and n_attr must be positive");
        }
        if (n_attr > 48) {
            throw std::runtime_error("adam_step_joint_contiguous_fp16: n_attr exceeds max supported 48");
        }
        constexpr int kCtaThreads = 256;
        static_assert(kCtaThreads == 8 * geosun::splat::training::joint_adam::kBlockSizeDevice);
        const int n_blocks = (n_prims + kCtaThreads - 1) / kCtaThreads;
        auto launch_contiguous = [&]<int BITS, int MAX_ATTR>() {
            kernels::adam::adam_step_joint_contiguous_cu<__half, BITS, MAX_ATTR><<<n_blocks, kCtaThreads, 0, stream>>>(
                param, packed, bounds, param_grad,
                crop_damping_mask, crop_damping_mask_size, cropbox_lr_scale,
                n_prims, n_attr, lr, beta1, beta2, eps,
                bias_correction1_rcp, bias_correction2_sqrt_rcp,
                nullptr, 0, 0.0f, 0.0f,
                sr_seed, sb_comp_lr, grad_n_prims);
        };
        if (bits == 16) {
            if (n_attr <= 16)
                launch_contiguous.template operator()<16, 16>();
            else
                launch_contiguous.template operator()<16, 48>();
        } else if (bits == 8) {
            if (n_attr <= 16)
                launch_contiguous.template operator()<8, 16>();
            else
                launch_contiguous.template operator()<8, 48>();
        } else {
            throw std::runtime_error("adam_step_joint_contiguous_fp16: bits must be 8 or 16");
        }
        LFS_CUDA_LAUNCH_CHECK(stream, "adam_step_joint_contiguous_fp16_raw");
    }

    void adam_step_joint_contiguous_batched(
        const JointContiguousBatchEntry* host_entries,
        const int n_entries,
        const bool* crop_damping_mask,
        const int crop_damping_mask_size,
        const float cropbox_lr_scale,
        const float beta1,
        const float beta2,
        const float eps,
        cudaStream_t stream,
        const float* mean_step_scale_raw,
        const int mean_step_scale_n,
        const float mean_step_median_extent,
        const bool* mean_step_far_mask,
        const int mean_step_far_mask_n,
        float* screen_share_max,
        const int screen_share_n,
        float screen_share_limit,
        const float screen_share_penalty,
        const GutRegularizationArgs& gut_reg,
        const bool flush_only) {
        if (n_entries <= 0) {
            return;
        }
        if (n_entries > kernels::adam::kMaxContiguousBatch) {
            throw std::runtime_error("adam_step_joint_contiguous_batched: too many entries");
        }
        int max_prims = 0;
        bool mean_step_enabled = false;
        for (int i = 0; i < n_entries; ++i) {
            if (!host_entries[i].param || !host_entries[i].packed ||
                !host_entries[i].bounds || (!flush_only && !host_entries[i].grad)) {
                throw std::runtime_error("adam_step_joint_contiguous_batched: null entry");
            }
            if (flush_only && !host_entries[i].lazy_step) {
                throw std::runtime_error("adam_step_joint_contiguous_batched: null lazy_step on flush");
            }
            if (host_entries[i].lazy_step != nullptr) {
                LFS_VALIDATE_CUDA_DEVICE_POINTER(host_entries[i].lazy_step, "lazy_step");
            }
            if (host_entries[i].sh0_oob_block != nullptr) {
                LFS_VALIDATE_CUDA_DEVICE_POINTER(host_entries[i].sh0_oob_block, "sh0_oob_block");
            }
            if (host_entries[i].grad_index_map != nullptr) {
                LFS_VALIDATE_CUDA_DEVICE_POINTER(host_entries[i].grad_index_map, "grad_index_map");
            }
            if (host_entries[i].ss_active_block != nullptr) {
                LFS_VALIDATE_CUDA_DEVICE_POINTER(host_entries[i].ss_active_block, "ss_active_block");
            }
            if (host_entries[i].chunk_aabb != nullptr) {
                LFS_VALIDATE_CUDA_DEVICE_POINTER(host_entries[i].chunk_aabb, "chunk_aabb");
                if ((reinterpret_cast<uintptr_t>(host_entries[i].chunk_aabb) & 15u) != 0u) {
                    throw std::runtime_error("adam_step_joint_contiguous_batched: chunk_aabb must be 16-byte aligned");
                }
            }
            if (host_entries[i].chunk_max_log_scale != nullptr) {
                LFS_VALIDATE_CUDA_DEVICE_POINTER(host_entries[i].chunk_max_log_scale, "chunk_max_log_scale");
            }
            if (host_entries[i].n_prims <= 0 || host_entries[i].n_attr <= 0 || host_entries[i].n_attr > 4) {
                throw std::runtime_error("adam_step_joint_contiguous_batched: n_prims/n_attr (n_attr must be 1..4)");
            }
            max_prims = std::max(max_prims, host_entries[i].n_prims);
            mean_step_enabled = mean_step_enabled || host_entries[i].apply_mean_step != 0;
        }
        if (mean_step_scale_raw != nullptr) {
            LFS_VALIDATE_CUDA_DEVICE_POINTER(mean_step_scale_raw, "mean_step_scale_raw");
        }
        if (mean_step_far_mask != nullptr) {
            LFS_VALIDATE_CUDA_DEVICE_POINTER(mean_step_far_mask, "mean_step_far_mask");
        }
        if (screen_share_max != nullptr) {
            LFS_VALIDATE_CUDA_DEVICE_POINTER(screen_share_max, "screen_share_max");
        }
        if (gut_reg.blend_peak != nullptr) {
            LFS_VALIDATE_CUDA_DEVICE_POINTER(gut_reg.blend_peak, "gut_reg.blend_peak");
        }
        if (gut_reg.active_block_bp != nullptr) {
            LFS_VALIDATE_CUDA_DEVICE_POINTER(gut_reg.active_block_bp, "gut_reg.active_block_bp");
        }
        if (gut_reg.scale_loss_out != nullptr) {
            LFS_VALIDATE_CUDA_DEVICE_POINTER(gut_reg.scale_loss_out, "gut_reg.scale_loss_out");
        }
        if (gut_reg.erank_loss_out != nullptr) {
            LFS_VALIDATE_CUDA_DEVICE_POINTER(gut_reg.erank_loss_out, "gut_reg.erank_loss_out");
        }
        if (gut_reg.dc_loss_out != nullptr) {
            LFS_VALIDATE_CUDA_DEVICE_POINTER(gut_reg.dc_loss_out, "gut_reg.dc_loss_out");
        }
        if (gut_reg.opacity_loss_out != nullptr) {
            LFS_VALIDATE_CUDA_DEVICE_POINTER(gut_reg.opacity_loss_out, "gut_reg.opacity_loss_out");
        }
        kernels::adam::JointContiguousBatch batch{};
        std::copy_n(host_entries, n_entries, batch.entries);
        // 4 warps (128 splats) per CTA: maximizes SM occupancy for 72-reg batched Adam
        // (28 warps/SM on SM 8.9 vs 24 at 32/256) while avoiding 3M-CTA launch overhead.
        constexpr int kCtaThreads = 128;
        static_assert(kCtaThreads == 4 * geosun::splat::training::joint_adam::kBlockSizeDevice);
        const int n_blocks = (max_prims + kCtaThreads - 1) / kCtaThreads;
        const dim3 grid(n_blocks, n_entries);
        auto launch = [&]<bool MEAN_STEP_ENABLED>() {
            kernels::adam::adam_step_joint_contiguous_batched_cu<16, MEAN_STEP_ENABLED>
                <<<grid, kCtaThreads, 0, stream>>>(
                    batch,
                    crop_damping_mask, crop_damping_mask_size, cropbox_lr_scale,
                    beta1, beta2, eps,
                    mean_step_scale_raw, mean_step_scale_n, mean_step_median_extent,
                    mean_step_far_mask, mean_step_far_mask_n,
                    screen_share_max, screen_share_n, screen_share_limit, screen_share_penalty,
                    gut_reg, flush_only);
            LFS_CUDA_LAUNCH_CHECK(stream, "adam_step_joint_contiguous_batched");
        };
        if (mean_step_enabled)
            launch.template operator()<true>();
        else
            launch.template operator()<false>();
    }

    void ray_depth_propose(const RayDepthStepArgs& args, cudaStream_t stream) {
        if (args.n <= 0)
            return;
        LFS_VALIDATE_CUDA_DEVICE_POINTER(args.state, "ray_depth_state");
        LFS_VALIDATE_CUDA_DEVICE_POINTER(args.means_grad, "means_grad");
        LFS_VALIDATE_CUDA_DEVICE_POINTER(args.camera, "ray_depth_camera");
        LFS_VALIDATE_CUDA_DEVICE_POINTER(args.proposals, "ray_depth_proposals");
        if (args.active_block_bp != nullptr) {
            LFS_VALIDATE_CUDA_DEVICE_POINTER(args.active_block_bp, "ray_depth_active_block_bp");
        }
        if (args.means_grad_index_map != nullptr) {
            LFS_VALIDATE_CUDA_DEVICE_POINTER(args.means_grad_index_map, "ray_depth_means_grad_index_map");
        }
        constexpr int kCtaThreads = 256;
        static_assert(kCtaThreads == 8 * geosun::splat::training::joint_adam::kBlockSizeDevice);
        kernels::adam::ray_depth_propose_cu<<<(args.n + kCtaThreads - 1) / kCtaThreads, kCtaThreads, 0, stream>>>(args);
        LFS_CUDA_LAUNCH_CHECK(stream, "ray_depth_propose");
    }

    void ray_depth_commit(const RayDepthStepArgs& args, cudaStream_t stream) {
        if (args.n <= 0)
            return;
        if (args.active_block_bp != nullptr) {
            LFS_VALIDATE_CUDA_DEVICE_POINTER(args.active_block_bp, "ray_depth_active_block_bp");
        }
        if (args.chunk_aabb != nullptr) {
            LFS_VALIDATE_CUDA_DEVICE_POINTER(args.chunk_aabb, "ray_depth_chunk_aabb");
            if ((reinterpret_cast<uintptr_t>(args.chunk_aabb) & 15u) != 0u) {
                throw std::runtime_error("ray_depth_commit: chunk_aabb must be 16-byte aligned");
            }
        }
        if (args.chunk_max_log_scale != nullptr) {
            LFS_VALIDATE_CUDA_DEVICE_POINTER(args.chunk_max_log_scale, "ray_depth_chunk_max_log_scale");
        }
        constexpr int kCtaThreads = 256;
        static_assert(kCtaThreads == 8 * geosun::splat::training::joint_adam::kBlockSizeDevice);
        kernels::adam::ray_depth_commit_cu<<<(args.n + kCtaThreads - 1) / kCtaThreads, kCtaThreads, 0, stream>>>(args);
        LFS_CUDA_LAUNCH_CHECK(stream, "ray_depth_commit");
    }

    void joint_encode_zero_rows_at_indices(
        std::uint8_t* packed,
        float* bounds,
        const int64_t* indices_device,
        const int n_indices,
        const int n_attr,
        const int bits,
        const int n_prims,
        cudaStream_t stream) {
        LFS_VALIDATE_CUDA_DEVICE_POINTER(packed, "packed");
        LFS_VALIDATE_CUDA_DEVICE_POINTER(bounds, "bounds");
        LFS_VALIDATE_CUDA_DEVICE_POINTER(indices_device, "indices_device");
        if (n_indices <= 0)
            return;
        if (n_attr <= 0)
            throw std::runtime_error("n_attr must be positive");
        if (n_prims <= 0)
            throw std::runtime_error("joint_encode_zero_rows: n_prims must be positive");
        if (bits != 8 && bits != 16)
            throw std::runtime_error("joint_encode_zero_rows: bits must be 8 or 16");

        constexpr int kBS = geosun::splat::training::joint_adam::kBlockSizeDevice;
        constexpr int kCtaThreads = 256;
        static_assert(kCtaThreads == 8 * kBS);
        const int n_warps = (n_prims + kBS - 1) / kBS;
        const int n_ctas = (n_prims + kCtaThreads - 1) / kCtaThreads;
        const std::size_t touched_bytes =
            (static_cast<std::size_t>(n_warps) + 3u) & ~static_cast<std::size_t>(3u);
        std::uint8_t* flags = nullptr;
        std::uint8_t* block_touched = nullptr;
        LFS_CUDA_CHECK(cudaMallocAsync(&flags, static_cast<std::size_t>(n_prims), stream));
        LFS_CUDA_CHECK(cudaMallocAsync(&block_touched, touched_bytes, stream));
        LFS_CUDA_CHECK(cudaMemsetAsync(flags, 0, static_cast<std::size_t>(n_prims), stream));
        LFS_CUDA_CHECK(cudaMemsetAsync(block_touched, 0, touched_bytes, stream));

        const dim3 mark_grid(div_round_up(n_indices, config::block_size_adam_step));
        const dim3 mark_block(config::block_size_adam_step);
        kernels::adam::joint_encode_zero_mark_cu<<<mark_grid, mark_block, 0, stream>>>(
            flags, block_touched, indices_device, n_indices, n_prims);
        LFS_CUDA_LAUNCH_CHECK(stream, "joint_encode_zero_mark");

        if (bits == 16) {
            kernels::adam::joint_encode_zero_rows_cu<16><<<n_ctas, kCtaThreads, 0, stream>>>(
                packed, bounds, flags, block_touched, n_attr, n_prims);
        } else {
            kernels::adam::joint_encode_zero_rows_cu<8><<<n_ctas, kCtaThreads, 0, stream>>>(
                packed, bounds, flags, block_touched, n_attr, n_prims);
        }
        LFS_CUDA_LAUNCH_CHECK(stream, "joint_encode_zero_rows_at_indices");
        LFS_CUDA_CHECK(cudaFreeAsync(flags, stream));
        LFS_CUDA_CHECK(cudaFreeAsync(block_touched, stream));
    }

    void joint_encode_zero_rows_range(
        std::uint8_t* packed,
        float* bounds,
        const int start_prim,
        const int end_prim,
        const int n_attr,
        const int bits,
        const int n_prims,
        cudaStream_t stream) {
        LFS_VALIDATE_CUDA_DEVICE_POINTER(packed, "packed");
        LFS_VALIDATE_CUDA_DEVICE_POINTER(bounds, "bounds");
        if (end_prim <= start_prim)
            return;
        if (n_attr <= 0)
            throw std::runtime_error("n_attr must be positive");
        if (n_prims <= 0)
            throw std::runtime_error("joint_encode_zero_rows_range: n_prims must be positive");
        if (bits != 8 && bits != 16)
            throw std::runtime_error("joint_encode_zero_rows_range: bits must be 8 or 16");
        constexpr int kBS = geosun::splat::training::joint_adam::kBlockSizeDevice;
        constexpr int kCtaThreads = 256;
        static_assert(kCtaThreads == 8 * kBS);
        const int b_start = start_prim / kBS;
        const int b_end = (end_prim + kBS - 1) / kBS;
        const int n_blocks = b_end - b_start;
        if (n_blocks <= 0)
            return;
        const int n_ctas = (n_blocks + 7) / 8;
        if (bits == 16) {
            kernels::adam::joint_encode_zero_rows_range_cu<16><<<n_ctas, kCtaThreads, 0, stream>>>(
                packed, bounds, start_prim, end_prim, n_attr, n_prims, b_start, n_blocks);
        } else {
            kernels::adam::joint_encode_zero_rows_range_cu<8><<<n_ctas, kCtaThreads, 0, stream>>>(
                packed, bounds, start_prim, end_prim, n_attr, n_prims, b_start, n_blocks);
        }
        LFS_CUDA_LAUNCH_CHECK(stream, "joint_encode_zero_rows_range");
    }

    namespace {
        __global__ void fill_u16_at_indices_cu(
            std::uint16_t* __restrict__ data,
            const int64_t* __restrict__ indices,
            const int n_indices,
            const int n_prims,
            const std::uint16_t value) {
            const int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= n_indices)
                return;
            const int64_t row = indices[i];
            if (row >= 0 && row < static_cast<int64_t>(n_prims))
                data[row] = value;
        }

        __global__ void fill_u16_range_cu(
            std::uint16_t* __restrict__ data,
            const int start,
            const int count,
            const std::uint16_t value) {
            const int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i < count)
                data[start + i] = value;
        }
    } // namespace

    void fill_u16_at_indices(
        std::uint16_t* data,
        const int64_t* indices_device,
        const int n_indices,
        const int n_prims,
        const std::uint16_t value,
        cudaStream_t stream) {
        if (!data || !indices_device || n_indices <= 0 || n_prims <= 0)
            return;
        const dim3 grid(div_round_up(n_indices, config::block_size_adam_step));
        const dim3 block(config::block_size_adam_step);
        fill_u16_at_indices_cu<<<grid, block, 0, stream>>>(data, indices_device, n_indices, n_prims, value);
        LFS_CUDA_LAUNCH_CHECK(stream, "fill_u16_at_indices");
    }

    void fill_u16_range(
        std::uint16_t* data,
        const int start,
        const int count,
        const std::uint16_t value,
        cudaStream_t stream) {
        if (!data || count <= 0 || start < 0)
            return;
        if (value == 0u) {
            LFS_CUDA_CHECK(cudaMemsetAsync(
                data + start, 0, static_cast<size_t>(count) * sizeof(std::uint16_t), stream));
            return;
        }
        const dim3 grid(div_round_up(count, config::block_size_adam_step));
        const dim3 block(config::block_size_adam_step);
        fill_u16_range_cu<<<grid, block, 0, stream>>>(data, start, count, value);
        LFS_CUDA_LAUNCH_CHECK(stream, "fill_u16_range");
    }

    void joint_transcode_gathered_rows_at_indices(
        std::uint8_t* packed,
        float* bounds,
        const int64_t* indices_device,
        const int n_new,
        const int old_N,
        const int n_attr,
        const int bits,
        cudaStream_t stream) {
        LFS_VALIDATE_CUDA_DEVICE_POINTER(packed, "packed");
        LFS_VALIDATE_CUDA_DEVICE_POINTER(bounds, "bounds");
        LFS_VALIDATE_CUDA_DEVICE_POINTER(indices_device, "indices_device");
        if (n_new <= 0)
            return;
        if (n_attr <= 0)
            throw std::runtime_error("n_attr must be positive");
        if (bits != 16 && bits != 8)
            throw std::runtime_error("joint_transcode_gathered_rows: bits must be 8 or 16");

        constexpr int kBS = geosun::splat::training::joint_adam::kBlockSizeDevice;
        constexpr int kCtaThreads = 256;
        static_assert(kCtaThreads == 8 * kBS);
        const int first_bidx = old_N / kBS;
        const int last_bidx = (old_N + n_new - 1) / kBS;
        const bool has_partial_tail = (old_N % kBS) != 0;
        const dim3 block(kCtaThreads);

        auto launch_range = [&](const int start_bidx, const int num_blocks) {
            if (num_blocks <= 0)
                return;
            const dim3 grid(static_cast<unsigned int>((num_blocks + 7) / 8));
            if (bits == 16) {
                kernels::adam::joint_transcode_gathered_rows_cu<16><<<grid, block, 0, stream>>>(
                    packed, bounds, indices_device, n_new, old_N, n_attr, start_bidx, num_blocks);
            } else {
                kernels::adam::joint_transcode_gathered_rows_cu<8><<<grid, block, 0, stream>>>(
                    packed, bounds, indices_device, n_new, old_N, n_attr, start_bidx, num_blocks);
            }
            LFS_CUDA_LAUNCH_CHECK(stream, "joint_transcode_gathered_rows_at_indices");
        };

        // Pass 1: strictly new blocks (bidx > first_bidx when tail is partial) never alias any
        // source block (src < old_N => src/kBS <= first_bidx), so bounds reads are race-free.
        const int new_start_bidx = has_partial_tail ? (first_bidx + 1) : first_bidx;
        launch_range(new_start_bidx, last_bidx - new_start_bidx + 1);
        // Pass 2: update the single partially-filled tail block after Pass 1 has finished reading it.
        if (has_partial_tail) {
            launch_range(first_bidx, 1);
        }
    }

} // namespace fast_lfs::optimizer
