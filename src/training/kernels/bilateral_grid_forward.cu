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

    __device__ __forceinline__ void sample_exposure_chroma_grid(
        const float* __restrict__ grid,
        const int L, const int H, const int W,
        const int x0, const int y0, const int z0,
        const int x1, const int y1, const int z1,
        const float fx, const float fy, const float fz,
        const float* __restrict__ shared_offset,
        float* __restrict__ sampled) {
        const float omx = 1.0f - fx;
        const float omy = 1.0f - fy;
        const float omz = 1.0f - fz;
        const float w00 = omx * omy;
        const float w01 = fx * omy;
        const float w10 = omx * fy;
        const float w11 = fx * fy;
        const float w000 = w00 * omz, w001 = w01 * omz, w010 = w10 * omz, w011 = w11 * omz;
        const float w100 = w00 * fz,  w101 = w01 * fz,  w110 = w10 * fz,  w111 = w11 * fz;
        const int stride = L * H * W;
        const int i000 = (z0 * H + y0) * W + x0;
        const int i001 = (z0 * H + y0) * W + x1;
        const int i010 = (z0 * H + y1) * W + x0;
        const int i011 = (z0 * H + y1) * W + x1;
        const int i100 = (z1 * H + y0) * W + x0;
        const int i101 = (z1 * H + y0) * W + x1;
        const int i110 = (z1 * H + y1) * W + x0;
        const int i111 = (z1 * H + y1) * W + x1;
#pragma unroll
        for (int ci = 0; ci < 9; ++ci) {
            const float* const g = grid + ci * stride;
            const float acc =
                w000 * load_ro(&g[i000]) + w001 * load_ro(&g[i001]) +
                w010 * load_ro(&g[i010]) + w011 * load_ro(&g[i011]) +
                w100 * load_ro(&g[i100]) + w101 * load_ro(&g[i101]) +
                w110 * load_ro(&g[i110]) + w111 * load_ro(&g[i111]);
            sampled[ci] = acc + load_grid_offset(shared_offset, ci);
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
        __shared__ float s_off[9];
        if (threadIdx.x < 9) {
            s_off[threadIdx.x] = shared_offset ? shared_offset[threadIdx.x] : 0.0f;
        }
        __syncthreads();

        const int idx = blockIdx.x * blockDim.x + threadIdx.x;
        const int hw = h * w;
        if (idx >= hw)
            return;

        const int hi = idx / w;
        const int wi = idx % w;

        const float sr0 = rgb[0 * hw + idx];
        const float sg0 = rgb[1 * hw + idx];
        const float sb0 = rgb[2 * hw + idx];
        const float sr = isfinite(sr0) ? sr0 : 0.5f;
        const float sg = isfinite(sg0) ? sg0 : 0.5f;
        const float sb = isfinite(sb0) ? sb0 : 0.5f;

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
        sample_exposure_chroma_grid(grid, L, H, W, x0, y0, z0, x1, y1, z1, fx, fy, fz, s_off, sampled);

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

    __global__ void __launch_bounds__(BLOCK_SIZE, 4) bilateral_grid_slice_forward_exposure_chroma_chw_pair_kernel(
        const float* __restrict__ grid1,
        const float* __restrict__ shared_offset1,
        const float* __restrict__ guidance_map1,
        const float* __restrict__ grid2,
        const float* __restrict__ shared_offset2,
        const float* __restrict__ guidance_map2,
        const float* __restrict__ rgb,
        float* __restrict__ output,
        const int L, const int H, const int W,
        const int h, const int w,
        const float* __restrict__ glare_grid,
        const int glare_H,
        const int glare_W) {
        __shared__ float s_off1[9];
        __shared__ float s_off2[9];
        if (threadIdx.x < 9) {
            s_off1[threadIdx.x] = shared_offset1 ? shared_offset1[threadIdx.x] : 0.0f;
            s_off2[threadIdx.x] = shared_offset2 ? shared_offset2[threadIdx.x] : 0.0f;
        }
        __syncthreads();

        const int idx = blockIdx.x * blockDim.x + threadIdx.x;
        const int hw = h * w;
        if (idx >= hw)
            return;

        const int hi = idx / w;
        const int wi = idx % w;

        const float sr0 = rgb[0 * hw + idx];
        const float sg0 = rgb[1 * hw + idx];
        const float sb0 = rgb[2 * hw + idx];
        const float sr = isfinite(sr0) ? sr0 : 0.5f;
        const float sg = isfinite(sg0) ? sg0 : 0.5f;
        const float sb = isfinite(sb0) ? sb0 : 0.5f;

        const float x = w > 1 ? static_cast<float>(wi) / (w - 1) * (W - 1) : 0.0f;
        const float y = h > 1 ? static_cast<float>(hi) / (h - 1) * (H - 1) : 0.0f;
        const int x0 = floorf(x), y0 = floorf(y);
        const int x1 = min(x0 + 1, W - 1);
        const int y1 = min(y0 + 1, H - 1);
        const float fx = x - x0, fy = y - y0;

        float g1;
        if (guidance_map1) {
            const float g = guidance_map1[idx];
            g1 = isfinite(g) ? fminf(1.0f, fmaxf(0.0f, g)) : 0.5f;
        } else {
            g1 = fminf(1.0f, fmaxf(0.0f, kC2G_r * sr + kC2G_g * sg + kC2G_b * sb));
        }
        const float z1f = g1 * (L - 1);
        int z10 = floorf(z1f);
        int z11 = z10 + 1;
        z10 = min(max(z10, 0), L - 1);
        z11 = min(max(z11, 0), L - 1);
        const float fz1 = z1f - z10;

        float sampled[9];
        sample_exposure_chroma_grid(grid1, L, H, W, x0, y0, z10, x1, y1, z11, fx, fy, fz1, s_off1, sampled);
        float m1r, m1g, m1b;
        apply_sampled_exposure_chroma(sr, sg, sb, sampled, m1r, m1g, m1b);
        m1r = isfinite(m1r) ? m1r : 0.5f;
        m1g = isfinite(m1g) ? m1g : 0.5f;
        m1b = isfinite(m1b) ? m1b : 0.5f;

        float g2;
        if (guidance_map2) {
            const float g = guidance_map2[idx];
            g2 = isfinite(g) ? fminf(1.0f, fmaxf(0.0f, g)) : 0.5f;
        } else {
            g2 = fminf(1.0f, fmaxf(0.0f, kC2G_r * m1r + kC2G_g * m1g + kC2G_b * m1b));
        }
        const float z2f = g2 * (L - 1);
        int z20 = floorf(z2f);
        int z21 = z20 + 1;
        z20 = min(max(z20, 0), L - 1);
        z21 = min(max(z21, 0), L - 1);
        const float fz2 = z2f - z20;

        sample_exposure_chroma_grid(grid2, L, H, W, x0, y0, z20, x1, y1, z21, fx, fy, fz2, s_off2, sampled);
        float out_r, out_g, out_b;
        apply_sampled_exposure_chroma(m1r, m1g, m1b, sampled, out_r, out_g, out_b);

        float r_fin = isfinite(out_r) ? out_r : 0.5f;
        float g_fin = isfinite(out_g) ? out_g : 0.5f;
        float b_fin = isfinite(out_b) ? out_b : 0.5f;
        if (glare_grid != nullptr) {
            const float gx = (w > 1 && glare_W > 1)
                                 ? (static_cast<float>(wi) * static_cast<float>(glare_W - 1) / static_cast<float>(w - 1))
                                 : 0.0f;
            const float gy = (h > 1 && glare_H > 1)
                                 ? (static_cast<float>(hi) * static_cast<float>(glare_H - 1) / static_cast<float>(h - 1))
                                 : 0.0f;
            const int gx0 = min(max(static_cast<int>(floorf(gx)), 0), glare_W - 1);
            const int gy0 = min(max(static_cast<int>(floorf(gy)), 0), glare_H - 1);
            const int gx1 = min(gx0 + 1, glare_W - 1);
            const int gy1 = min(gy0 + 1, glare_H - 1);
            const float gfx = gx - static_cast<float>(gx0);
            const float gfy = gy - static_cast<float>(gy0);
            const float om_gfx = 1.0f - gfx;
            const float om_gfy = 1.0f - gfy;
            const int plane = glare_H * glare_W;
            const int i00 = gy0 * glare_W + gx0;
            const int i01 = gy0 * glare_W + gx1;
            const int i10 = gy1 * glare_W + gx0;
            const int i11 = gy1 * glare_W + gx1;
            const float* const g0 = glare_grid + 0 * plane;
            const float* const g1 = glare_grid + 1 * plane;
            const float* const g2 = glare_grid + 2 * plane;
            const float gl0 = (load_ro(&g0[i00]) * om_gfx + load_ro(&g0[i01]) * gfx) * om_gfy +
                              (load_ro(&g0[i10]) * om_gfx + load_ro(&g0[i11]) * gfx) * gfy;
            const float gl1 = (load_ro(&g1[i00]) * om_gfx + load_ro(&g1[i01]) * gfx) * om_gfy +
                              (load_ro(&g1[i10]) * om_gfx + load_ro(&g1[i11]) * gfx) * gfy;
            const float gl2 = (load_ro(&g2[i00]) * om_gfx + load_ro(&g2[i01]) * gfx) * om_gfy +
                              (load_ro(&g2[i10]) * om_gfx + load_ro(&g2[i11]) * gfx) * gfy;
            r_fin += fmaxf(0.0f, gl0);
            g_fin += fmaxf(0.0f, gl1);
            b_fin += fmaxf(0.0f, gl2);
        }
        output[0 * hw + idx] = r_fin;
        output[1 * hw + idx] = g_fin;
        output[2 * hw + idx] = b_fin;
    }

    void launch_bilateral_grid_slice_forward_exposure_chroma_chw_pair(
        const float* grid1, const float* shared_offset1, const float* guidance_map1,
        const float* grid2, const float* shared_offset2, const float* guidance_map2,
        const float* rgb, float* output,
        int L, int H, int W, int h, int w,
        cudaStream_t stream,
        const float* glare_grid,
        int glare_H,
        int glare_W) {
        assert(L > 0 && H > 0 && W > 0 && h > 0 && w > 0);
        stream = resolve_stream(stream);

        const int blocks = (h * w + BLOCK_SIZE - 1) / BLOCK_SIZE;
        bilateral_grid_slice_forward_exposure_chroma_chw_pair_kernel<<<blocks, BLOCK_SIZE, 0, stream>>>(
            grid1, shared_offset1, guidance_map1,
            grid2, shared_offset2, guidance_map2,
            rgb, output, L, H, W, h, w,
            glare_grid, glare_H, glare_W);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.bilateral.slice_forward_exposure_chroma_chw_pair");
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

    __device__ __forceinline__ float normalize_metric_depth_log(
        const float log_depth,
        const float log_lo,
        const float inv_log_span) {
        // Explicit rounding barriers prevent -use_fast_math from reassociating differently
        // between single-output and dual-output kernels.
        const float norm = __fmul_rn(__fsub_rn(log_depth, log_lo), inv_log_span);
        return isfinite(norm) ? fminf(1.0f, fmaxf(0.0f, norm)) : 0.5f;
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
        guidance_out[idx] = normalize_metric_depth_log(logf(d), log_lo, inv_log_span);
    }

    __global__ void build_metric_depth_guidance_dual_kernel(
        const float* __restrict__ target_depth,
        const float* __restrict__ rendered_depth,
        const float* __restrict__ rendered_alpha,
        float* __restrict__ guidance_out_a,
        float* __restrict__ guidance_out_b,
        const int hw,
        const float anchor_scale,
        const float anchor_shift,
        const float log_lo_a,
        const float inv_log_span_a,
        const float fallback_a,
        const float log_lo_b,
        const float inv_log_span_b,
        const float fallback_b) {
        const int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= hw)
            return;
        float resolved = 0.0f;
        const bool has_sample = resolve_depth_guidance_sample(
            idx, target_depth, rendered_depth, rendered_alpha,
            anchor_scale, anchor_shift, target_depth != nullptr, resolved);
        const float log_resolved = has_sample ? logf(fmaxf(resolved, 0.05f)) : 0.0f;
        if (guidance_out_a) {
            const float ld = has_sample ? log_resolved : logf(fmaxf(fallback_a, 0.05f));
            guidance_out_a[idx] = normalize_metric_depth_log(ld, log_lo_a, inv_log_span_a);
        }
        if (guidance_out_b) {
            const float ld = has_sample ? log_resolved : logf(fmaxf(fallback_b, 0.05f));
            guidance_out_b[idx] = normalize_metric_depth_log(ld, log_lo_b, inv_log_span_b);
        }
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

    void launch_build_metric_depth_guidance_dual(
        const float* target_depth,
        const float* rendered_depth,
        const float* rendered_alpha,
        float* guidance_out_a,
        float* guidance_out_b,
        const int h,
        const int w,
        const float anchor_scale,
        const float anchor_shift,
        const float log_lo_a,
        const float log_hi_a,
        const float fallback_a,
        const float log_lo_b,
        const float log_hi_b,
        const float fallback_b,
        cudaStream_t stream) {
        assert(h > 0 && w > 0);
        if (!guidance_out_a && !guidance_out_b)
            return;
        stream = resolve_stream(stream);
        const int hw = h * w;
        const int blocks = (hw + BLOCK_SIZE - 1) / BLOCK_SIZE;
        const float inv_log_span_a = 1.0f / fmaxf(log_hi_a - log_lo_a, 0.25f);
        const float inv_log_span_b = 1.0f / fmaxf(log_hi_b - log_lo_b, 0.25f);
        build_metric_depth_guidance_dual_kernel<<<blocks, BLOCK_SIZE, 0, stream>>>(
            target_depth, rendered_depth, rendered_alpha, guidance_out_a, guidance_out_b,
            hw, anchor_scale, anchor_shift,
            log_lo_a, inv_log_span_a, fallback_a,
            log_lo_b, inv_log_span_b, fallback_b);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.bilateral.build_metric_depth_guidance_dual");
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
