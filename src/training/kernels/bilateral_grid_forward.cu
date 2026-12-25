/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/assert.hpp"
#include "core/cuda_error.hpp"
#include "training/core/memory_ops.cuh"
#include "training/kernels/bilateral_grid.cuh"
#include "training/kernels/mask_preprocess.hpp"
#include "ppisp_math.cuh"
#include <cassert>
#include <cuda_runtime.h>

#include "kernel_stream.hpp"

namespace geosun::splat::training::kernels {

    using namespace geosun::splat::core;

    constexpr int BLOCK_SIZE = 256;

    // Heteroscedastic Wiener radiometric observability weight:
    // At g_eff >= 1.0 (EV >= 0), weight = 1.0 (zero bright-wall starvation).
    // Below g_cut = 0.08 (-3.64 EV, <4.3 bits in 8-bit JPEG), weight = 0.0 (blocks Adam 1/g noise amplification).
    constexpr float kObsGainCutoff = 0.08f;
    constexpr float kInvObsGainSpan = 1.0f / (1.0f - kObsGainCutoff);
    constexpr float kObsWienerTauSq = 0.25f * 0.25f;

    __device__ __forceinline__ float compute_radiometric_obs_weight(const float total_ev) {
        const float g_eff = exp2f(fminf(total_ev, 0.0f));
        const float u = fminf(1.0f, fmaxf(0.0f, (g_eff - kObsGainCutoff) * kInvObsGainSpan));
        const float u2 = u * u;
        return u2 * (1.0f + kObsWienerTauSq) / (u2 + kObsWienerTauSq);
    }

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
        const float* __restrict__ guidance_map,
        const float* __restrict__ gate_ptr,
        const float* __restrict__ ppisp_ev_ptr,
        float* obs_weight_out,
        const float* prev_ev_hw,
        float* ev_out_hw) {
        __shared__ float s_off[9];
        __shared__ float s_gate;
        __shared__ float s_ppisp_ev;
        if (threadIdx.x < 9) {
            s_off[threadIdx.x] = shared_offset ? shared_offset[threadIdx.x] : 0.0f;
        }
        if (threadIdx.x == 0) {
            const float g = gate_ptr ? *gate_ptr : 1.0f;
            s_gate = isfinite(g) ? fminf(1.0f, fmaxf(0.0f, g)) : 1.0f;
            const float pev = ppisp_ev_ptr ? *ppisp_ev_ptr : 0.0f;
            s_ppisp_ev = ppisp_exposure_value(pev);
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
        if (gate_ptr != nullptr) {
#pragma unroll
            for (int ci = 0; ci < 9; ++ci) {
                sampled[ci] *= s_gate;
            }
        }

        const float eff_ev = ppisp_exposure_value(sampled[0]);
        if (obs_weight_out != nullptr) {
            const float prev_ev = (prev_ev_hw != nullptr && isfinite(prev_ev_hw[idx])) ? prev_ev_hw[idx] : 0.0f;
            const float total_ev = eff_ev + prev_ev + s_ppisp_ev;
            obs_weight_out[idx] = compute_radiometric_obs_weight(total_ev);
        }
        if (ev_out_hw != nullptr) {
            ev_out_hw[idx] = eff_ev;
        }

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
        cudaStream_t stream,
        const float* gate_ptr,
        const float* ppisp_ev_ptr,
        float* obs_weight_out,
        const float* prev_ev_hw,
        float* ev_out_hw) {
        assert(L > 0 && H > 0 && W > 0 && h > 0 && w > 0);
        stream = resolve_stream(stream);

        const int blocks = (h * w + BLOCK_SIZE - 1) / BLOCK_SIZE;
        bilateral_grid_slice_forward_exposure_chroma_chw_kernel<<<blocks, BLOCK_SIZE, 0, stream>>>(
            grid, rgb, output, L, H, W, h, w, shared_offset, guidance_map,
            gate_ptr, ppisp_ev_ptr, obs_weight_out, prev_ev_hw, ev_out_hw);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.bilateral.slice_forward_exposure_chroma_chw");
    }

    template <bool kHasBg>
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
        const int glare_W,
        const float* __restrict__ gate1_ptr,
        const float* __restrict__ ppisp_ev_ptr,
        float* __restrict__ obs_weight_out,
        const float* __restrict__ bg_chw,
        const float* __restrict__ alpha_hw,
        float* __restrict__ fg_out_chw) {
        __shared__ float s_off1[9];
        __shared__ float s_off2[9];
        __shared__ float s_gate1;
        __shared__ float s_ppisp_ev;
        if (threadIdx.x < 9) {
            s_off1[threadIdx.x] = shared_offset1 ? shared_offset1[threadIdx.x] : 0.0f;
            s_off2[threadIdx.x] = shared_offset2 ? shared_offset2[threadIdx.x] : 0.0f;
        }
        if (threadIdx.x == 0) {
            const float g = gate1_ptr ? *gate1_ptr : 1.0f;
            s_gate1 = isfinite(g) ? fminf(1.0f, fmaxf(0.0f, g)) : 1.0f;
            const float pev = ppisp_ev_ptr ? *ppisp_ev_ptr : 0.0f;
            s_ppisp_ev = ppisp_exposure_value(pev);
        }
        __syncthreads();

        const int idx = blockIdx.x * blockDim.x + threadIdx.x;
        const int hw = h * w;
        if (idx >= hw)
            return;

        const int hi = idx / w;
        const int wi = idx % w;

        float sr0 = rgb[0 * hw + idx];
        float sg0 = rgb[1 * hw + idx];
        float sb0 = rgb[2 * hw + idx];
        float bg_contrib_r = 0.0f;
        float bg_contrib_g = 0.0f;
        float bg_contrib_b = 0.0f;
        if constexpr (kHasBg) {
            const float bg_w = fmaxf(0.0f, 1.0f - alpha_hw[idx]);
            bg_contrib_r = bg_w * bg_chw[0 * hw + idx];
            bg_contrib_g = bg_w * bg_chw[1 * hw + idx];
            bg_contrib_b = bg_w * bg_chw[2 * hw + idx];
            if (fg_out_chw != nullptr) {
                sr0 = fmaxf(0.0f, sr0 - bg_contrib_r);
                sg0 = fmaxf(0.0f, sg0 - bg_contrib_g);
                sb0 = fmaxf(0.0f, sb0 - bg_contrib_b);
                fg_out_chw[0 * hw + idx] = sr0;
                fg_out_chw[1 * hw + idx] = sg0;
                fg_out_chw[2 * hw + idx] = sb0;
            }
        }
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
        if (gate1_ptr != nullptr) {
#pragma unroll
            for (int ci = 0; ci < 9; ++ci) {
                sampled[ci] *= s_gate1;
            }
        }
        const float ev1 = ppisp_exposure_value(sampled[0]);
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
        if (obs_weight_out != nullptr) {
            const float total_ev = ev1 + ppisp_exposure_value(sampled[0]) + s_ppisp_ev;
            obs_weight_out[idx] = compute_radiometric_obs_weight(total_ev);
        }
        float out_r, out_g, out_b;
        apply_sampled_exposure_chroma(m1r, m1g, m1b, sampled, out_r, out_g, out_b);

        float r_fin = isfinite(out_r) ? out_r : 0.5f;
        float g_fin = isfinite(out_g) ? out_g : 0.5f;
        float b_fin = isfinite(out_b) ? out_b : 0.5f;
        if constexpr (kHasBg) {
            r_fin += bg_contrib_r;
            g_fin += bg_contrib_g;
            b_fin += bg_contrib_b;
        }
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
        int glare_W,
        const float* gate1_ptr,
        const float* ppisp_ev_ptr,
        float* obs_weight_out,
        const float* bg_chw,
        const float* alpha_hw,
        float* fg_out_chw) {
        LFS_ASSERT_MSG(L > 0 && H > 0 && W > 0 && h > 0 && w > 0,
                       "launch_bilateral_grid_slice_forward_exposure_chroma_chw_pair: dimensions must be positive");
        LFS_ASSERT_MSG((bg_chw == nullptr) == (alpha_hw == nullptr),
                       "launch_bilateral_grid_slice_forward_exposure_chroma_chw_pair: bg_chw and alpha_hw must be paired");
        LFS_ASSERT_MSG(fg_out_chw == nullptr || (bg_chw != nullptr && alpha_hw != nullptr),
                       "launch_bilateral_grid_slice_forward_exposure_chroma_chw_pair: fg_out_chw requires bg_chw and alpha_hw");
        stream = resolve_stream(stream);

        const int blocks = (h * w + BLOCK_SIZE - 1) / BLOCK_SIZE;
        if (bg_chw != nullptr && alpha_hw != nullptr) {
            bilateral_grid_slice_forward_exposure_chroma_chw_pair_kernel<true><<<blocks, BLOCK_SIZE, 0, stream>>>(
                grid1, shared_offset1, guidance_map1,
                grid2, shared_offset2, guidance_map2,
                rgb, output, L, H, W, h, w,
                glare_grid, glare_H, glare_W,
                gate1_ptr, ppisp_ev_ptr, obs_weight_out,
                bg_chw, alpha_hw, fg_out_chw);
        } else {
            bilateral_grid_slice_forward_exposure_chroma_chw_pair_kernel<false><<<blocks, BLOCK_SIZE, 0, stream>>>(
                grid1, shared_offset1, guidance_map1,
                grid2, shared_offset2, guidance_map2,
                rgb, output, L, H, W, h, w,
                glare_grid, glare_H, glare_W,
                gate1_ptr, ppisp_ev_ptr, obs_weight_out,
                nullptr, nullptr, nullptr);
        }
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

    __global__ void fill_obs_weight_from_ppisp_ev_kernel(
        const float* __restrict__ ppisp_ev_ptr,
        float* __restrict__ obs_weight_out,
        const int hw) {
        __shared__ float s_weight;
        if (threadIdx.x == 0) {
            const float pev = ppisp_ev_ptr ? ppisp_exposure_value(*ppisp_ev_ptr) : 0.0f;
            s_weight = compute_radiometric_obs_weight(pev);
        }
        __syncthreads();
        const int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx < hw) {
            obs_weight_out[idx] = s_weight;
        }
    }

    void launch_fill_obs_weight_from_ppisp_ev(
        const float* ppisp_ev_ptr,
        float* obs_weight_out,
        const int h, const int w,
        cudaStream_t stream) {
        assert(h > 0 && w > 0 && obs_weight_out != nullptr);
        stream = resolve_stream(stream);
        const int hw = h * w;
        const int blocks = (hw + BLOCK_SIZE - 1) / BLOCK_SIZE;
        fill_obs_weight_from_ppisp_ev_kernel<<<blocks, BLOCK_SIZE, 0, stream>>>(
            ppisp_ev_ptr, obs_weight_out, hw);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.bilateral.fill_obs_weight_from_ppisp_ev");
    }

    __global__ void apply_obs_weight_chw_inplace_kernel(
        float* __restrict__ grad_chw,
        const float* __restrict__ obs_weight_hw,
        const int hw) {
        const int idx = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx >= hw)
            return;
        const float w = obs_weight_hw[idx];
        if (w == 1.0f)
            return;
        grad_chw[0 * hw + idx] *= w;
        grad_chw[1 * hw + idx] *= w;
        grad_chw[2 * hw + idx] *= w;
    }

    void launch_apply_obs_weight_chw_inplace(
        float* grad_chw,
        const float* obs_weight_hw,
        const int h, const int w,
        cudaStream_t stream) {
        assert(h > 0 && w > 0 && grad_chw != nullptr && obs_weight_hw != nullptr);
        stream = resolve_stream(stream);
        const int hw = h * w;
        const int blocks = (hw + BLOCK_SIZE - 1) / BLOCK_SIZE;
        apply_obs_weight_chw_inplace_kernel<<<blocks, BLOCK_SIZE, 0, stream>>>(
            grad_chw, obs_weight_hw, hw);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.bilateral.apply_obs_weight_chw_inplace");
    }

    __global__ void bilateral_grid_init_exposure_accum_kernel(
        float* __restrict__ scratch_3lhw,
        const float* __restrict__ input_rgb_chw,
        const float* __restrict__ target_f32_chw,
        const unsigned char* __restrict__ target_u8_chw,
        const float* __restrict__ guidance_hw,
        const float* __restrict__ alpha_hw,
        const float* __restrict__ mask_f32_hw,
        const unsigned char* __restrict__ mask_u8_hw,
        const bool mask_segment_and_ignore,
        const bool mask_ignore,
        const float* __restrict__ ppisp_ev_ptr,
        const float* __restrict__ bg_rgb_chw,
        const int L, const int H, const int W,
        const int h, const int w) {
        __shared__ float s_ppisp_gain;
        if (threadIdx.x == 0) {
            const float pev = ppisp_ev_ptr ? ppisp_exposure_value(*ppisp_ev_ptr) : 0.0f;
            s_ppisp_gain = exp2f(pev);
        }
        __syncthreads();

        const int idx = blockIdx.x * blockDim.x + threadIdx.x;
        const int hw = h * w;
        if (idx >= hw)
            return;

        if (mask_segment_and_ignore) {
            if (mask_f32_hw != nullptr) {
                if (!(mask_f32_hw[idx] > kMaskKeepMin))
                    return;
            } else if (mask_u8_hw != nullptr) {
                if (!(static_cast<float>(mask_u8_hw[idx]) > static_cast<float>(kMaskKeepByteMin)))
                    return;
            }
        } else if (mask_ignore) {
            if (mask_f32_hw != nullptr) {
                if (!(mask_f32_hw[idx] > 0.5f))
                    return;
            } else if (mask_u8_hw != nullptr) {
                if (mask_u8_hw[idx] == 0u)
                    return;
            }
        }

        float alpha = 1.0f;
        if (alpha_hw != nullptr) {
            alpha = alpha_hw[idx];
            if (!isfinite(alpha) || alpha < 0.80f)
                return;
            alpha = fminf(1.0f, alpha);
        }

        const float ir = input_rgb_chw[0 * hw + idx];
        const float ig = input_rgb_chw[1 * hw + idx];
        const float ib = input_rgb_chw[2 * hw + idx];
        if (!isfinite(ir) || !isfinite(ig) || !isfinite(ib))
            return;
        const float y_in = fmaxf(0.0f, (0.2126f * ir + 0.7152f * ig + 0.0722f * ib) * s_ppisp_gain);

        float tr = 0.0f, tg = 0.0f, tb = 0.0f;
        if (target_f32_chw != nullptr) {
            tr = target_f32_chw[0 * hw + idx];
            tg = target_f32_chw[1 * hw + idx];
            tb = target_f32_chw[2 * hw + idx];
        } else if (target_u8_chw != nullptr) {
            constexpr float kInv255 = 1.0f / 255.0f;
            tr = static_cast<float>(target_u8_chw[0 * hw + idx]) * kInv255;
            tg = static_cast<float>(target_u8_chw[1 * hw + idx]) * kInv255;
            tb = static_cast<float>(target_u8_chw[2 * hw + idx]) * kInv255;
        } else {
            return;
        }
        if (!isfinite(tr) || !isfinite(tg) || !isfinite(tb))
            return;
        const float y_gt_obs = fmaxf(0.0f, 0.2126f * tr + 0.7152f * tg + 0.0722f * tb);
        float y_gt = y_gt_obs;
        if (bg_rgb_chw != nullptr && alpha < 1.0f) {
            const float br = bg_rgb_chw[0 * hw + idx];
            const float bg = bg_rgb_chw[1 * hw + idx];
            const float bb = bg_rgb_chw[2 * hw + idx];
            if (isfinite(br) && isfinite(bg) && isfinite(bb)) {
                const float y_bg = fmaxf(0.0f, (0.2126f * br + 0.7152f * bg + 0.0722f * bb) * s_ppisp_gain);
                y_gt = fmaxf(0.0f, y_gt - (1.0f - alpha) * y_bg);
            }
        }

        constexpr float kEps = 0.005f;
        const float pix_ev = fminf(fmaxf(log2f((y_gt + kEps) / (y_in + kEps)), -6.0f), 5.0f);

        const int hi = idx / w;
        const int wi = idx % w;
        const float x = w > 1 ? static_cast<float>(wi) / (w - 1) * (W - 1) : 0.0f;
        const float y = h > 1 ? static_cast<float>(hi) / (h - 1) * (H - 1) : 0.0f;
        float guidance;
        if (guidance_hw != nullptr) {
            const float g = guidance_hw[idx];
            guidance = isfinite(g) ? fminf(1.0f, fmaxf(0.0f, g)) : 0.5f;
        } else {
            guidance = fminf(1.0f, fmaxf(0.0f, kC2G_r * ir + kC2G_g * ig + kC2G_b * ib));
        }
        const float z = guidance * (L - 1);

        const int x0 = static_cast<int>(floorf(x));
        const int y0 = static_cast<int>(floorf(y));
        const int z_fl = static_cast<int>(floorf(z));
        const int x1 = min(x0 + 1, W - 1);
        const int y1 = min(y0 + 1, H - 1);
        const int z0 = min(max(z_fl, 0), L - 1);
        const int z1 = min(max(z_fl + 1, 0), L - 1);
        const float fx = x - x0, fy = y - y0, fz = z - z0;
        const float omx = 1.0f - fx, omy = 1.0f - fy, omz = 1.0f - fz;

        const float ws[8] = {
            omx * omy * omz * alpha, fx * omy * omz * alpha,
            omx * fy * omz * alpha,  fx * fy * omz * alpha,
            omx * omy * fz * alpha,  fx * omy * fz * alpha,
            omx * fy * fz * alpha,   fx * fy * fz * alpha};
        const int cidx[8] = {
            (z0 * H + y0) * W + x0, (z0 * H + y0) * W + x1,
            (z0 * H + y1) * W + x0, (z0 * H + y1) * W + x1,
            (z1 * H + y0) * W + x0, (z1 * H + y0) * W + x1,
            (z1 * H + y1) * W + x0, (z1 * H + y1) * W + x1};

        const int stride = L * H * W;
        float* const sum_w = scratch_3lhw + 0 * stride;
        float* const sum_ev = scratch_3lhw + 1 * stride;
        float* const sum_gt_obs = scratch_3lhw + 2 * stride;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float wk = ws[k];
            if (wk > 0.0f) {
                const int ci = cidx[k];
                atomicAdd(&sum_w[ci], wk);
                atomicAdd(&sum_ev[ci], wk * pix_ev);
                atomicAdd(&sum_gt_obs[ci], wk * y_gt_obs);
            }
        }
    }

    __global__ void bilateral_grid_init_exposure_finalize_kernel(
        float* __restrict__ grid_ch0,
        const float* __restrict__ scratch_3lhw,
        const int stride) {
        const int ci = blockIdx.x * blockDim.x + threadIdx.x;
        if (ci >= stride)
            return;
        const float w = scratch_3lhw[0 * stride + ci];
        if (!(w > 1.0f) || !isfinite(w))
            return;
        const float mean_ev = scratch_3lhw[1 * stride + ci] / w;
        const float mean_gt_obs = scratch_3lhw[2 * stride + ci] / w;
        constexpr float kSupportHalf = 16.0f;
        const float conf = w / (w + kSupportHalf);
        // On right-censored clipped highlights (mean_gt_obs > 0.85) with positive lift, ramp
        // damping from 0.85 -> 1.10 so dark textures inside bright sunlit openings are not
        // undershot on Visit 1; keep conservative 0.85 damping on midtones and dark tunnels.
        float damp = 0.85f;
        if (mean_ev > 0.0f && mean_gt_obs > 0.85f) {
            const float clip_t = fminf(1.0f, (mean_gt_obs - 0.85f) / 0.12f);
            damp = 0.85f + 0.25f * clip_t;
        }
        const float ev = damp * conf * mean_ev;
        if (isfinite(ev)) {
            grid_ch0[ci] = fminf(fmaxf(ev, -3.5f), 3.0f);
        }
    }

    void launch_bilateral_grid_init_exposure_from_luminance(
        float* grid_ch0,
        float* scratch_3lhw,
        const float* input_rgb_chw,
        const float* target_f32_chw,
        const unsigned char* target_u8_chw,
        const float* guidance_hw,
        const float* alpha_hw,
        const float* mask_f32_hw,
        const unsigned char* mask_u8_hw,
        const bool mask_segment_and_ignore,
        const bool mask_ignore,
        const float* ppisp_ev_ptr,
        const int L, const int H, const int W,
        const int h, const int w,
        cudaStream_t stream,
        const float* bg_rgb_chw) {
        assert(L > 0 && H > 0 && W > 0 && h > 0 && w > 0);
        assert(grid_ch0 != nullptr && scratch_3lhw != nullptr && input_rgb_chw != nullptr);
        stream = resolve_stream(stream);
        const int stride = L * H * W;
        LFS_CUDA_CHECK(cudaMemsetAsync(scratch_3lhw, 0, static_cast<size_t>(3 * stride) * sizeof(float), stream));
        const int hw = h * w;
        const int pix_blocks = (hw + BLOCK_SIZE - 1) / BLOCK_SIZE;
        bilateral_grid_init_exposure_accum_kernel<<<pix_blocks, BLOCK_SIZE, 0, stream>>>(
            scratch_3lhw, input_rgb_chw, target_f32_chw, target_u8_chw, guidance_hw, alpha_hw,
            mask_f32_hw, mask_u8_hw, mask_segment_and_ignore, mask_ignore, ppisp_ev_ptr, bg_rgb_chw,
            L, H, W, h, w);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.bilateral.init_exposure_accum");
        const int cell_blocks = (stride + BLOCK_SIZE - 1) / BLOCK_SIZE;
        bilateral_grid_init_exposure_finalize_kernel<<<cell_blocks, BLOCK_SIZE, 0, stream>>>(
            grid_ch0, scratch_3lhw, stride);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.bilateral.init_exposure_finalize");
    }

    __global__ void bilateral_grid_gate_adam_step_kernel(
        float* __restrict__ gate_slot,
        float* __restrict__ exp_avg_slot,
        float* __restrict__ exp_avg_sq_slot,
        float* __restrict__ grad_scalar,
        const float lr, const float beta1, const float beta2,
        const float bias_corr1_rcp, const float bias_corr2_sqrt_rcp, const float eps) {
        if (threadIdx.x != 0 || blockIdx.x != 0)
            return;
        const float g_raw = *grad_scalar;
        *grad_scalar = 0.0f;
        const float g = isfinite(g_raw) ? g_raw : 0.0f;
        float m = beta1 * (*exp_avg_slot) + (1.0f - beta1) * g;
        float v = beta2 * (*exp_avg_sq_slot) + (1.0f - beta2) * g * g;
        *exp_avg_slot = m;
        *exp_avg_sq_slot = v;
        const float m_hat = m * bias_corr1_rcp;
        const float v_hat = v * bias_corr2_sqrt_rcp * bias_corr2_sqrt_rcp;
        const float next = (*gate_slot) - lr * m_hat / (sqrtf(v_hat) + eps);
        *gate_slot = isfinite(next) ? fminf(1.0f, fmaxf(0.0f, next)) : 0.5f;
    }

    void launch_bilateral_grid_gate_adam_step(
        float* gate_slot,
        float* exp_avg_slot,
        float* exp_avg_sq_slot,
        float* grad_scalar,
        const float lr, const float beta1, const float beta2,
        const float bias_corr1_rcp, const float bias_corr2_sqrt_rcp, const float eps,
        cudaStream_t stream) {
        assert(gate_slot != nullptr && exp_avg_slot != nullptr &&
               exp_avg_sq_slot != nullptr && grad_scalar != nullptr);
        stream = resolve_stream(stream);
        bilateral_grid_gate_adam_step_kernel<<<1, 1, 0, stream>>>(
            gate_slot, exp_avg_slot, exp_avg_sq_slot, grad_scalar,
            lr, beta1, beta2, bias_corr1_rcp, bias_corr2_sqrt_rcp, eps);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.bilateral.gate_adam_step");
    }

} // namespace geosun::splat::training::kernels
