/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/cuda_error.hpp"
#include "training/core/memory_ops.cuh"
#include "training/kernels/bilateral_grid.cuh"
#include "ppisp_math.cuh"
#include <cassert>
#include <cuda_runtime.h>

#include "kernel_stream.hpp"

namespace geosun::splat::training::kernels {

    using namespace geosun::splat::core;

    constexpr int BLOCK_SIZE = 256;

    // HWC layout forward kernel
    __device__ __forceinline__ float load_grid_offset(const float* __restrict__ shared_offset, int ci) {
        return shared_offset ? shared_offset[ci] : 0.0f;
    }

    __global__ void bilateral_grid_slice_forward_kernel(
        const float* __restrict__ grid,
        const float* rgb,
        float* output,
        const int L, const int H, const int W,
        const int h, const int w,
        const float* __restrict__ shared_offset) {

        const int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= h * w)
            return;

        const int hi = idx / w;
        const int wi = idx % w;
        const int rgb_idx = idx * 3;

        const RGB color = load_rgb_cs(&rgb[rgb_idx]);
        const float sr = isfinite(color.r) ? color.r : 0.5f;
        const float sg = isfinite(color.g) ? color.g : 0.5f;
        const float sb = isfinite(color.b) ? color.b : 0.5f;
        float dr = 0.0f, dg = 0.0f, db = 0.0f;

        const float x = w > 1 ? static_cast<float>(wi) / (w - 1) * (W - 1) : 0.0f;
        const float y = h > 1 ? static_cast<float>(hi) / (h - 1) * (H - 1) : 0.0f;
        const float guidance = fminf(1.0f, fmaxf(0.0f, kC2G_r * sr + kC2G_g * sg + kC2G_b * sb));
        const float z = guidance * (L - 1);

        const int x0 = floorf(x), y0 = floorf(y);
        int z0 = floorf(z);
        const int x1 = min(x0 + 1, W - 1);
        const int y1 = min(y0 + 1, H - 1);
        int z1 = z0 + 1;
        z0 = min(max(z0, 0), L - 1);
        z1 = min(max(z1, 0), L - 1);

        const float fx = x - x0, fy = y - y0, fz = z - z0;

#pragma unroll
        for (int ci = 0; ci < 12; ++ci) {
            const int base = ci * L * H * W;
            const float v000 = load_ro(&grid[base + (z0 * H + y0) * W + x0]);
            const float v001 = load_ro(&grid[base + (z0 * H + y0) * W + x1]);
            const float v010 = load_ro(&grid[base + (z0 * H + y1) * W + x0]);
            const float v011 = load_ro(&grid[base + (z0 * H + y1) * W + x1]);
            const float v100 = load_ro(&grid[base + (z1 * H + y0) * W + x0]);
            const float v101 = load_ro(&grid[base + (z1 * H + y0) * W + x1]);
            const float v110 = load_ro(&grid[base + (z1 * H + y1) * W + x0]);
            const float v111 = load_ro(&grid[base + (z1 * H + y1) * W + x1]);

            const float c00 = v000 * (1 - fx) + v001 * fx;
            const float c01 = v010 * (1 - fx) + v011 * fx;
            const float c10 = v100 * (1 - fx) + v101 * fx;
            const float c11 = v110 * (1 - fx) + v111 * fx;
            const float c0 = c00 * (1 - fy) + c01 * fy;
            const float c1 = c10 * (1 - fy) + c11 * fy;
            const float val = c0 * (1 - fz) + c1 * fz + load_grid_offset(shared_offset, ci);

            const int si = ci % 4, di = ci / 4;
            (di == 0 ? dr : di == 1 ? dg
                                    : db) += val *
                                             (si == 0 ? sr : si == 1 ? sg
                                                         : si == 2   ? sb
                                                                     : 1.0f);
        }

        output[rgb_idx + 0] = isfinite(dr) ? dr : 0.5f;
        output[rgb_idx + 1] = isfinite(dg) ? dg : 0.5f;
        output[rgb_idx + 2] = isfinite(db) ? db : 0.5f;
    }

    void launch_bilateral_grid_slice_forward(
        const float* grid, const float* rgb, float* output,
        int L, int H, int W, int h, int w,
        const float* shared_offset,
        cudaStream_t stream) {
        assert(L > 0 && H > 0 && W > 0 && h > 0 && w > 0);
        stream = resolve_stream(stream);

        const int blocks = (h * w + BLOCK_SIZE - 1) / BLOCK_SIZE;
        bilateral_grid_slice_forward_kernel<<<blocks, BLOCK_SIZE, 0, stream>>>(
            grid, rgb, output, L, H, W, h, w, shared_offset);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.bilateral.slice_forward");
    }

    // CHW layout forward kernel
    __global__ void bilateral_grid_slice_forward_chw_kernel(
        const float* __restrict__ grid,
        const float* rgb,
        float* output,
        const int L, const int H, const int W,
        const int h, const int w,
        const float* __restrict__ shared_offset) {

        const int idx = blockIdx.x * blockDim.x + threadIdx.x;
        const int hw = h * w;
        if (idx >= hw)
            return;

        const int hi = idx / w;
        const int wi = idx % w;

        const float sr = isfinite(rgb[0 * hw + idx]) ? rgb[0 * hw + idx] : 0.5f;
        const float sg = isfinite(rgb[1 * hw + idx]) ? rgb[1 * hw + idx] : 0.5f;
        const float sb = isfinite(rgb[2 * hw + idx]) ? rgb[2 * hw + idx] : 0.5f;
        float dr = 0.0f, dg = 0.0f, db = 0.0f;

        const float x = w > 1 ? static_cast<float>(wi) / (w - 1) * (W - 1) : 0.0f;
        const float y = h > 1 ? static_cast<float>(hi) / (h - 1) * (H - 1) : 0.0f;
        const float guidance = fminf(1.0f, fmaxf(0.0f, kC2G_r * sr + kC2G_g * sg + kC2G_b * sb));
        const float z = guidance * (L - 1);

        const int x0 = floorf(x), y0 = floorf(y);
        int z0 = floorf(z);
        const int x1 = min(x0 + 1, W - 1);
        const int y1 = min(y0 + 1, H - 1);
        int z1 = z0 + 1;
        z0 = min(max(z0, 0), L - 1);
        z1 = min(max(z1, 0), L - 1);

        const float fx = x - x0, fy = y - y0, fz = z - z0;

#pragma unroll
        for (int ci = 0; ci < 12; ++ci) {
            const int base = ci * L * H * W;
            const float v000 = load_ro(&grid[base + (z0 * H + y0) * W + x0]);
            const float v001 = load_ro(&grid[base + (z0 * H + y0) * W + x1]);
            const float v010 = load_ro(&grid[base + (z0 * H + y1) * W + x0]);
            const float v011 = load_ro(&grid[base + (z0 * H + y1) * W + x1]);
            const float v100 = load_ro(&grid[base + (z1 * H + y0) * W + x0]);
            const float v101 = load_ro(&grid[base + (z1 * H + y0) * W + x1]);
            const float v110 = load_ro(&grid[base + (z1 * H + y1) * W + x0]);
            const float v111 = load_ro(&grid[base + (z1 * H + y1) * W + x1]);

            const float c00 = v000 * (1 - fx) + v001 * fx;
            const float c01 = v010 * (1 - fx) + v011 * fx;
            const float c10 = v100 * (1 - fx) + v101 * fx;
            const float c11 = v110 * (1 - fx) + v111 * fx;
            const float c0 = c00 * (1 - fy) + c01 * fy;
            const float c1 = c10 * (1 - fy) + c11 * fy;
            const float val = c0 * (1 - fz) + c1 * fz + load_grid_offset(shared_offset, ci);

            const int si = ci % 4, di = ci / 4;
            (di == 0 ? dr : di == 1 ? dg
                                    : db) += val *
                                             (si == 0 ? sr : si == 1 ? sg
                                                         : si == 2   ? sb
                                                                     : 1.0f);
        }

        output[0 * hw + idx] = isfinite(dr) ? dr : 0.5f;
        output[1 * hw + idx] = isfinite(dg) ? dg : 0.5f;
        output[2 * hw + idx] = isfinite(db) ? db : 0.5f;
    }

    void launch_bilateral_grid_slice_forward_chw(
        const float* grid, const float* rgb, float* output,
        int L, int H, int W, int h, int w,
        const float* shared_offset,
        cudaStream_t stream) {
        assert(L > 0 && H > 0 && W > 0 && h > 0 && w > 0);
        stream = resolve_stream(stream);

        const int blocks = (h * w + BLOCK_SIZE - 1) / BLOCK_SIZE;
        bilateral_grid_slice_forward_chw_kernel<<<blocks, BLOCK_SIZE, 0, stream>>>(
            grid, rgb, output, L, H, W, h, w, shared_offset);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.bilateral.slice_forward_chw");
    }

    __device__ __forceinline__ void sample_exposure_chroma_grid(
        const float* __restrict__ grid,
        const int L, const int H, const int W,
        const int x0, const int y0, const int z0,
        const int x1, const int y1, const int z1,
        const float fx, const float fy, const float fz,
        const float* __restrict__ shared_offset,
        float* __restrict__ sampled) {
#pragma unroll
        for (int ci = 0; ci < 9; ++ci) {
            const int base = ci * L * H * W;
            const float v000 = load_ro(&grid[base + (z0 * H + y0) * W + x0]);
            const float v001 = load_ro(&grid[base + (z0 * H + y0) * W + x1]);
            const float v010 = load_ro(&grid[base + (z0 * H + y1) * W + x0]);
            const float v011 = load_ro(&grid[base + (z0 * H + y1) * W + x1]);
            const float v100 = load_ro(&grid[base + (z1 * H + y0) * W + x0]);
            const float v101 = load_ro(&grid[base + (z1 * H + y0) * W + x1]);
            const float v110 = load_ro(&grid[base + (z1 * H + y1) * W + x0]);
            const float v111 = load_ro(&grid[base + (z1 * H + y1) * W + x1]);

            const float c00 = v000 * (1 - fx) + v001 * fx;
            const float c01 = v010 * (1 - fx) + v011 * fx;
            const float c10 = v100 * (1 - fx) + v101 * fx;
            const float c11 = v110 * (1 - fx) + v111 * fx;
            const float c0 = c00 * (1 - fy) + c01 * fy;
            const float c1 = c10 * (1 - fy) + c11 * fy;
            sampled[ci] = c0 * (1 - fz) + c1 * fz + load_grid_offset(shared_offset, ci);
        }
    }

    __device__ __forceinline__ void apply_sampled_exposure_chroma(
        const float sr, const float sg, const float sb,
        const float* __restrict__ sampled,
        float& dr, float& dg, float& db) {
        ColorPPISPParams params;
        params.b = make_float2(sampled[1], sampled[2]);
        params.r = make_float2(sampled[3], sampled[4]);
        params.g = make_float2(sampled[5], sampled[6]);
        params.n = make_float2(sampled[7], sampled[8]);

        const float3 rgb_in = make_float3(sr, sg, sb);
        float3 rgb_exp;
        float3 rgb_out;
        ppisp_apply_exposure(rgb_in, sampled[0], rgb_exp);
        ppisp_apply_color_correction(rgb_exp, &params, rgb_out);
        dr = rgb_out.x;
        dg = rgb_out.y;
        db = rgb_out.z;
    }

    __global__ void bilateral_grid_slice_forward_exposure_chroma_kernel(
        const float* __restrict__ grid,
        const float* rgb,
        float* output,
        const int L, const int H, const int W,
        const int h, const int w,
        const float* __restrict__ shared_offset,
        const float* __restrict__ guidance_map) {

        const int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= h * w)
            return;

        const int hi = idx / w;
        const int wi = idx % w;
        const int rgb_idx = idx * 3;

        const RGB color = load_rgb_cs(&rgb[rgb_idx]);
        const float sr = isfinite(color.r) ? color.r : 0.5f;
        const float sg = isfinite(color.g) ? color.g : 0.5f;
        const float sb = isfinite(color.b) ? color.b : 0.5f;

        const float x = w > 1 ? static_cast<float>(wi) / (w - 1) * (W - 1) : 0.0f;
        const float y = h > 1 ? static_cast<float>(hi) / (h - 1) * (H - 1) : 0.0f;
        float guidance;
        if (guidance_map) {
            const float g = guidance_map[idx];
            guidance = isfinite(g) ? fminf(1.0f, fmaxf(0.0f, g)) : 0.5f;
        } else {
            guidance = fminf(1.0f, fmaxf(0.0f, kC2G_r * sr + kC2G_g * sg + kC2G_b * sb));
        }
        const float z = guidance * (L - 1);

        const int x0 = floorf(x), y0 = floorf(y);
        int z0 = floorf(z);
        const int x1 = min(x0 + 1, W - 1);
        const int y1 = min(y0 + 1, H - 1);
        int z1 = z0 + 1;
        z0 = min(max(z0, 0), L - 1);
        z1 = min(max(z1, 0), L - 1);

        const float fx = x - x0, fy = y - y0, fz = z - z0;

        float sampled[9];
        sample_exposure_chroma_grid(grid, L, H, W, x0, y0, z0, x1, y1, z1, fx, fy, fz, shared_offset, sampled);

        float dr, dg, db;
        apply_sampled_exposure_chroma(sr, sg, sb, sampled, dr, dg, db);

        output[rgb_idx + 0] = isfinite(dr) ? dr : 0.5f;
        output[rgb_idx + 1] = isfinite(dg) ? dg : 0.5f;
        output[rgb_idx + 2] = isfinite(db) ? db : 0.5f;
    }

    void launch_bilateral_grid_slice_forward_exposure_chroma(
        const float* grid, const float* rgb, float* output,
        int L, int H, int W, int h, int w,
        const float* shared_offset,
        const float* guidance_map,
        cudaStream_t stream) {
        assert(L > 0 && H > 0 && W > 0 && h > 0 && w > 0);
        stream = resolve_stream(stream);

        const int blocks = (h * w + BLOCK_SIZE - 1) / BLOCK_SIZE;
        bilateral_grid_slice_forward_exposure_chroma_kernel<<<blocks, BLOCK_SIZE, 0, stream>>>(
            grid, rgb, output, L, H, W, h, w, shared_offset, guidance_map);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.bilateral.slice_forward_exposure_chroma");
    }

    __global__ void bilateral_grid_slice_forward_exposure_chroma_chw_kernel(
        const float* __restrict__ grid,
        const float* rgb,
        float* output,
        const int L, const int H, const int W,
        const int h, const int w,
        const float* __restrict__ shared_offset,
        const float* __restrict__ guidance_map) {

        const int idx = blockIdx.x * blockDim.x + threadIdx.x;
        const int hw = h * w;
        if (idx >= hw)
            return;

        const int hi = idx / w;
        const int wi = idx % w;

        const float sr = isfinite(rgb[0 * hw + idx]) ? rgb[0 * hw + idx] : 0.5f;
        const float sg = isfinite(rgb[1 * hw + idx]) ? rgb[1 * hw + idx] : 0.5f;
        const float sb = isfinite(rgb[2 * hw + idx]) ? rgb[2 * hw + idx] : 0.5f;

        const float x = w > 1 ? static_cast<float>(wi) / (w - 1) * (W - 1) : 0.0f;
        const float y = h > 1 ? static_cast<float>(hi) / (h - 1) * (H - 1) : 0.0f;
        float guidance;
        if (guidance_map) {
            const float g = guidance_map[idx];
            guidance = isfinite(g) ? fminf(1.0f, fmaxf(0.0f, g)) : 0.5f;
        } else {
            guidance = fminf(1.0f, fmaxf(0.0f, kC2G_r * sr + kC2G_g * sg + kC2G_b * sb));
        }
        const float z = guidance * (L - 1);

        const int x0 = floorf(x), y0 = floorf(y);
        int z0 = floorf(z);
        const int x1 = min(x0 + 1, W - 1);
        const int y1 = min(y0 + 1, H - 1);
        int z1 = z0 + 1;
        z0 = min(max(z0, 0), L - 1);
        z1 = min(max(z1, 0), L - 1);

        const float fx = x - x0, fy = y - y0, fz = z - z0;

        float sampled[9];
        sample_exposure_chroma_grid(grid, L, H, W, x0, y0, z0, x1, y1, z1, fx, fy, fz, shared_offset, sampled);

        float dr, dg, db;
        apply_sampled_exposure_chroma(sr, sg, sb, sampled, dr, dg, db);

        output[0 * hw + idx] = isfinite(dr) ? dr : 0.5f;
        output[1 * hw + idx] = isfinite(dg) ? dg : 0.5f;
        output[2 * hw + idx] = isfinite(db) ? db : 0.5f;
    }

    void launch_bilateral_grid_slice_forward_exposure_chroma_chw(
        const float* grid, const float* rgb, float* output,
        int L, int H, int W, int h, int w,
        const float* shared_offset,
        const float* guidance_map,
        cudaStream_t stream) {
        assert(L > 0 && H > 0 && W > 0 && h > 0 && w > 0);
        stream = resolve_stream(stream);

        const int blocks = (h * w + BLOCK_SIZE - 1) / BLOCK_SIZE;
        bilateral_grid_slice_forward_exposure_chroma_chw_kernel<<<blocks, BLOCK_SIZE, 0, stream>>>(
            grid, rgb, output, L, H, W, h, w, shared_offset, guidance_map);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.bilateral.slice_forward_exposure_chroma_chw");
    }

    __device__ __forceinline__ bool resolve_depth_guidance_sample(
        const int idx,
        const float* __restrict__ target_depth,
        const float* __restrict__ rendered_depth,
        const float* __restrict__ rendered_alpha,
        const float anchor_scale,
        const float anchor_shift,
        const bool use_target_depth,
        float& depth_out) {
        if (use_target_depth && target_depth) {
            const float t = target_depth[idx];
            if (t >= 0.02f && isfinite(t)) {
                const float dt = anchor_scale * t + anchor_shift;
                if (dt > 1.0e-3f && isfinite(dt)) {
                    depth_out = dt;
                    return true;
                }
            }
        }
        if (rendered_depth && rendered_alpha) {
            const float a = rendered_alpha[idx];
            const float dr = rendered_depth[idx];
            if (a > 0.1f && dr > 0.0f && isfinite(a) && isfinite(dr)) {
                const float rd = dr / a;
                if (rd > 1.0e-3f && isfinite(rd)) {
                    depth_out = rd;
                    return true;
                }
            }
        }
        return false;
    }

    __global__ void build_metric_depth_guidance_kernel(
        const float* __restrict__ target_depth,
        const float* __restrict__ rendered_depth,
        const float* __restrict__ rendered_alpha,
        float* __restrict__ guidance_out,
        const int hw,
        const float anchor_scale,
        const float anchor_shift,
        const float log_lo,
        const float inv_log_span,
        const float fallback_depth) {
        const int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= hw)
            return;
        float d = fallback_depth;
        resolve_depth_guidance_sample(
            idx, target_depth, rendered_depth, rendered_alpha,
            anchor_scale, anchor_shift, target_depth != nullptr, d);
        d = fmaxf(d, 0.05f);
        const float norm = (logf(d) - log_lo) * inv_log_span;
        guidance_out[idx] = isfinite(norm) ? fminf(1.0f, fmaxf(0.0f, norm)) : 0.5f;
    }

    __global__ void auto_depth_stats_stage1_kernel(
        const float* __restrict__ rendered_depth,
        const float* __restrict__ rendered_alpha,
        const float* __restrict__ target_depth,
        const float anchor_scale,
        const float anchor_shift,
        const bool use_target_depth,
        float* __restrict__ reduce_buf,
        const int hw) {
        __shared__ double s_cnt[BLOCK_SIZE];
        __shared__ double s_sum[BLOCK_SIZE];
        __shared__ double s_sq[BLOCK_SIZE];

        double local_cnt = 0.0;
        double local_sum = 0.0;
        double local_sq = 0.0;
        const int stride = gridDim.x * blockDim.x;
        for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < hw; idx += stride) {
            float d = 0.0f;
            if (resolve_depth_guidance_sample(
                    idx, target_depth, rendered_depth, rendered_alpha,
                    anchor_scale, anchor_shift, use_target_depth, d)) {
                const double ld = static_cast<double>(logf(fmaxf(d, 0.05f)));
                local_cnt += 1.0;
                local_sum += ld;
                local_sq += ld * ld;
            }
        }
        s_cnt[threadIdx.x] = local_cnt;
        s_sum[threadIdx.x] = local_sum;
        s_sq[threadIdx.x] = local_sq;
        __syncthreads();

        for (int offset = BLOCK_SIZE >> 1; offset > 0; offset >>= 1) {
            if (threadIdx.x < offset) {
                s_cnt[threadIdx.x] += s_cnt[threadIdx.x + offset];
                s_sum[threadIdx.x] += s_sum[threadIdx.x + offset];
                s_sq[threadIdx.x] += s_sq[threadIdx.x + offset];
            }
            __syncthreads();
        }
        if (threadIdx.x == 0) {
            reduce_buf[blockIdx.x * 3 + 0] = static_cast<float>(s_cnt[0]);
            reduce_buf[blockIdx.x * 3 + 1] = static_cast<float>(s_sum[0]);
            reduce_buf[blockIdx.x * 3 + 2] = static_cast<float>(s_sq[0]);
        }
    }

    __global__ void auto_depth_stats_stage2_kernel(
        const float* __restrict__ reduce_buf,
        const int num_blocks,
        float* __restrict__ bounds_buf) {
        __shared__ double s_cnt[BLOCK_SIZE];
        __shared__ double s_sum[BLOCK_SIZE];
        __shared__ double s_sq[BLOCK_SIZE];

        double cnt = 0.0, sum = 0.0, sq = 0.0;
        for (int i = threadIdx.x; i < num_blocks; i += blockDim.x) {
            cnt += static_cast<double>(reduce_buf[i * 3 + 0]);
            sum += static_cast<double>(reduce_buf[i * 3 + 1]);
            sq += static_cast<double>(reduce_buf[i * 3 + 2]);
        }
        s_cnt[threadIdx.x] = cnt;
        s_sum[threadIdx.x] = sum;
        s_sq[threadIdx.x] = sq;
        __syncthreads();

        for (int offset = BLOCK_SIZE >> 1; offset > 0; offset >>= 1) {
            if (threadIdx.x < offset) {
                s_cnt[threadIdx.x] += s_cnt[threadIdx.x + offset];
                s_sum[threadIdx.x] += s_sum[threadIdx.x + offset];
                s_sq[threadIdx.x] += s_sq[threadIdx.x + offset];
            }
            __syncthreads();
        }
        if (threadIdx.x == 0) {
            if (s_cnt[0] >= 16.0) {
                const double mean = s_sum[0] / s_cnt[0];
                const double var = fmax(0.0, s_sq[0] / s_cnt[0] - mean * mean);
                const double std_dev = sqrt(var);
                const float lo = static_cast<float>(mean - 2.0 * std_dev);
                const float hi = fmaxf(lo + 0.25f, static_cast<float>(mean + 2.0 * std_dev));
                bounds_buf[0] = lo;
                bounds_buf[1] = hi;
            } else {
                bounds_buf[0] = logf(0.5f);
                bounds_buf[1] = logf(20.0f);
            }
        }
    }

    __global__ void build_auto_depth_guidance_kernel(
        const float* __restrict__ rendered_depth,
        const float* __restrict__ rendered_alpha,
        const float* __restrict__ target_depth,
        const float anchor_scale,
        const float anchor_shift,
        const bool use_target_depth,
        const float* __restrict__ bounds_buf,
        float* __restrict__ guidance_out,
        const int hw) {
        const int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= hw)
            return;
        float d = 0.0f;
        if (!resolve_depth_guidance_sample(
                idx, target_depth, rendered_depth, rendered_alpha,
                anchor_scale, anchor_shift, use_target_depth, d)) {
            guidance_out[idx] = 1.0f;
            return;
        }
        const float lo = bounds_buf[0];
        const float inv_span = 1.0f / fmaxf(bounds_buf[1] - lo, 0.25f);
        const float norm = (logf(fmaxf(d, 0.05f)) - lo) * inv_span;
        guidance_out[idx] = isfinite(norm) ? fminf(1.0f, fmaxf(0.0f, norm)) : 1.0f;
    }

    void launch_build_metric_depth_guidance(
        const float* target_depth,
        const float* rendered_depth,
        const float* rendered_alpha,
        float* guidance_out,
        const int h,
        const int w,
        const float anchor_scale,
        const float anchor_shift,
        const float log_lo,
        const float log_hi,
        const float fallback_depth,
        cudaStream_t stream) {
        assert(h > 0 && w > 0);
        stream = resolve_stream(stream);
        const int hw = h * w;
        const int blocks = (hw + BLOCK_SIZE - 1) / BLOCK_SIZE;
        const float inv_log_span = 1.0f / fmaxf(log_hi - log_lo, 0.25f);
        build_metric_depth_guidance_kernel<<<blocks, BLOCK_SIZE, 0, stream>>>(
            target_depth, rendered_depth, rendered_alpha, guidance_out,
            hw, anchor_scale, anchor_shift, log_lo, inv_log_span, fallback_depth);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.bilateral.build_metric_depth_guidance");
    }

    void launch_build_auto_depth_guidance(
        const float* rendered_depth,
        const float* rendered_alpha,
        const float* target_depth,
        const float anchor_scale,
        const float anchor_shift,
        const bool use_target_depth,
        float* guidance_out,
        float* reduce_buf,
        float* bounds_buf,
        const int h,
        const int w,
        cudaStream_t stream) {
        assert(h > 0 && w > 0);
        stream = resolve_stream(stream);
        const int hw = h * w;
        const int stat_blocks = min(kAutoDepthGuidanceReduceBlocks, max(1, (hw + BLOCK_SIZE - 1) / BLOCK_SIZE));
        auto_depth_stats_stage1_kernel<<<stat_blocks, BLOCK_SIZE, 0, stream>>>(
            rendered_depth, rendered_alpha, target_depth,
            anchor_scale, anchor_shift, use_target_depth, reduce_buf, hw);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.bilateral.auto_depth_stats_stage1");

        auto_depth_stats_stage2_kernel<<<1, BLOCK_SIZE, 0, stream>>>(
            reduce_buf, stat_blocks, bounds_buf);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.bilateral.auto_depth_stats_stage2");

        const int pix_blocks = (hw + BLOCK_SIZE - 1) / BLOCK_SIZE;
        build_auto_depth_guidance_kernel<<<pix_blocks, BLOCK_SIZE, 0, stream>>>(
            rendered_depth, rendered_alpha, target_depth,
            anchor_scale, anchor_shift, use_target_depth, bounds_buf, guidance_out, hw);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.bilateral.build_auto_depth_guidance");
    }

} // namespace geosun::splat::training::kernels
