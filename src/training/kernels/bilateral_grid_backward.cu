/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/assert.hpp"
#include "core/cuda_error.hpp"
#include "training/core/memory_ops.cuh"
#include "training/joint_adam_codec.cuh"
#include "training/kernels/bilateral_grid.cuh"
#include "training/kernels/mask_preprocess.hpp"
#include "ppisp_math_bwd.cuh"
#include <algorithm>
#include <cassert>
#include <cfloat>
#include <cstdint>
#include <cuda_runtime.h>

#include "kernel_stream.hpp"

namespace geosun::splat::training::kernels {

    using namespace geosun::splat::core;

    constexpr int BLOCK_SIZE = 256;

    // HWC layout backward kernel
    __device__ __forceinline__ float load_grid_offset(const float* __restrict__ shared_offset, int ci) {
        return shared_offset ? shared_offset[ci] : 0.0f;
    }

    __device__ __forceinline__ void sample_exposure_chroma_grid_bwd(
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

    constexpr float kUnpremulAlphaFloor = 1.0e-3f;

    template <bool kLinearLight = false>
    __device__ __forceinline__ void apply_sampled_exposure_chroma_bwd(
        const float sr, const float sg, const float sb,
        const float* __restrict__ sampled,
        float& dr, float& dg, float& db) {
        ColorPPISPParams params;
        params.b = make_float2(sampled[1], sampled[2]);
        params.r = make_float2(sampled[3], sampled[4]);
        params.g = make_float2(sampled[5], sampled[6]);
        params.n = make_float2(sampled[7], sampled[8]);
        float3 rgb_in = make_float3(sr, sg, sb);
        if constexpr (kLinearLight) {
            rgb_in = ppisp_srgb_to_linear(rgb_in);
        }
        float3 rgb_exp;
        float3 rgb_out;
        ppisp_apply_exposure(rgb_in, sampled[0], rgb_exp);
        ppisp_apply_color_correction(rgb_exp, &params, rgb_out);
        if constexpr (kLinearLight) {
            rgb_out = ppisp_linear_to_srgb(rgb_out);
        }
        dr = isfinite(rgb_out.x) ? rgb_out.x : 0.5f;
        dg = isfinite(rgb_out.y) ? rgb_out.y : 0.5f;
        db = isfinite(rgb_out.z) ? rgb_out.z : 0.5f;
    }

    template <bool kDualAux = false, bool kLinearLight = false>
    __device__ __forceinline__ void exposure_chroma_param_vjp_ex(
        const float sr, const float sg, const float sb,
        const float* __restrict__ sampled,
        const float dr_in, const float dg_in, const float db_in,
        const float ar_in, const float ag_in, const float ab_in,
        float3& grad_rgb_in,
        float3& aux_rgb_in,
        float* __restrict__ dL_dsampled,
        float3* psi_out = nullptr) {
        const bool main_nz = (dr_in != 0.0f || dg_in != 0.0f || db_in != 0.0f);
        const bool aux_nz = kDualAux && (ar_in != 0.0f || ag_in != 0.0f || ab_in != 0.0f);
        if (!main_nz && !aux_nz) {
            grad_rgb_in = make_float3(0.0f, 0.0f, 0.0f);
            if constexpr (kDualAux) {
                aux_rgb_in = make_float3(0.0f, 0.0f, 0.0f);
            }
            if (psi_out != nullptr) {
                *psi_out = make_float3(0.0f, 0.0f, 0.0f);
            }
#pragma unroll
            for (int ci = 0; ci < 9; ++ci)
                dL_dsampled[ci] = 0.0f;
            return;
        }

        ColorPPISPParams params;
        params.b = make_float2(sampled[1], sampled[2]);
        params.r = make_float2(sampled[3], sampled[4]);
        params.g = make_float2(sampled[5], sampled[6]);
        params.n = make_float2(sampled[7], sampled[8]);

        float3 rgb_in = make_float3(sr, sg, sb);
        float3 d_in_srgb = make_float3(1.0f, 1.0f, 1.0f);
        if constexpr (kLinearLight) {
            d_in_srgb = make_float3(
                ppisp_srgb_to_linear_deriv(sr),
                ppisp_srgb_to_linear_deriv(sg),
                ppisp_srgb_to_linear_deriv(sb));
            rgb_in = ppisp_srgb_to_linear(rgb_in);
        }
        const float exposure_factor = exp2f(ppisp_exposure_value(sampled[0]));
        const float3 rgb_exp = rgb_in * exposure_factor;

        const PPISPHomographyCache hcache = ppisp_compute_homography_cached(&params);
        const float3x3& H = hcache.H;
        const float3 rgb_pos = make_float3(fmaxf(rgb_exp.x, 0.0f), fmaxf(rgb_exp.y, 0.0f), fmaxf(rgb_exp.z, 0.0f));
        const float intensity = rgb_pos.x + rgb_pos.y + rgb_pos.z;
        const float3 rgi_in = make_float3(rgb_pos.x, rgb_pos.y, intensity);
        const float3 rgi_out = H * rgi_in;
        const float z_floor = 1.0e-4f * fabsf(intensity) + 1.0e-8f;
        const float z_safe = fmaxf(rgi_out.z, z_floor);
        const float norm_factor = __fdividef(intensity, z_safe);
        const bool z_above_floor = (rgi_out.z > z_floor);
        const float out_x = rgi_out.x * norm_factor;
        const float out_y = rgi_out.y * norm_factor;
        const float out_z = intensity - out_x - out_y;

        float dr = dr_in;
        float dg = dg_in;
        float db = db_in;
        float ar = ar_in;
        float ag = ag_in;
        float ab = ab_in;
        if constexpr (kLinearLight) {
            const float d_out_x = ppisp_linear_to_srgb_deriv(out_x);
            const float d_out_y = ppisp_linear_to_srgb_deriv(out_y);
            const float d_out_z = ppisp_linear_to_srgb_deriv(out_z);
            dr *= d_out_x;
            dg *= d_out_y;
            db *= d_out_z;
            if constexpr (kDualAux) {
                ar *= d_out_x;
                ag *= d_out_y;
                ab *= d_out_z;
            }
            if (psi_out != nullptr) {
                *psi_out = ppisp_linear_to_srgb(make_float3(out_x, out_y, out_z));
            }
        } else if (psi_out != nullptr) {
            *psi_out = make_float3(out_x, out_y, out_z);
        }

        // Main gradient: rgb VJP + grid parameter VJP
        if (main_nz) {
            const float gx = dr - db;
            const float gy = dg - db;
            float3 grad_rgi_out;
            grad_rgi_out.x = gx * norm_factor;
            grad_rgi_out.y = gy * norm_factor;
            const float grad_norm_factor = gx * rgi_out.x + gy * rgi_out.y;
            float grad_intensity = db;
            if (z_above_floor) {
                grad_rgi_out.z = -grad_norm_factor * norm_factor / z_safe;
                grad_intensity += __fdividef(grad_norm_factor, z_safe);
            } else {
                grad_rgi_out.z = 0.0f;
                grad_intensity += grad_norm_factor * __fdividef(1.0e-8f, z_safe * z_safe);
            }

            float3x3 grad_H;
            float3 grad_rgi_in;
            ppisp_mul_bwd(H, rgi_in, grad_rgi_out, grad_H, grad_rgi_in);

            float3 grad_rgb_exp;
            grad_rgb_exp.x = (rgb_exp.x < 0.0f) ? 0.0f : (grad_rgi_in.x + grad_rgi_in.z + grad_intensity);
            grad_rgb_exp.y = (rgb_exp.y < 0.0f) ? 0.0f : (grad_rgi_in.y + grad_rgi_in.z + grad_intensity);
            grad_rgb_exp.z = (rgb_exp.z < 0.0f) ? 0.0f : (grad_rgi_in.z + grad_intensity);

            ColorPPISPParams grad_color{{0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}, {0.0f, 0.0f}};
            ppisp_compute_homography_bwd_cached(hcache, grad_H, &grad_color);

            const bool exposure_has_grad = isfinite(sampled[0]) &&
                                           sampled[0] > PPISP_MIN_EXPOSURE_EV &&
                                           sampled[0] < PPISP_MAX_EXPOSURE_EV;
            float grad_ev = exposure_has_grad ? (ppisp_dot(grad_rgb_exp, rgb_exp) * 0.69314718f) : 0.0f;
            if (!isfinite(grad_ev))
                grad_ev = 0.0f;
            grad_rgb_in = grad_rgb_exp * exposure_factor;
            if constexpr (kLinearLight) {
                grad_rgb_in = make_float3(
                    grad_rgb_in.x * d_in_srgb.x,
                    grad_rgb_in.y * d_in_srgb.y,
                    grad_rgb_in.z * d_in_srgb.z);
            }

            dL_dsampled[0] = grad_ev;
            dL_dsampled[1] = grad_color.b.x;
            dL_dsampled[2] = grad_color.b.y;
            dL_dsampled[3] = grad_color.r.x;
            dL_dsampled[4] = grad_color.r.y;
            dL_dsampled[5] = grad_color.g.x;
            dL_dsampled[6] = grad_color.g.y;
            dL_dsampled[7] = grad_color.n.x;
            dL_dsampled[8] = grad_color.n.y;
        } else {
            grad_rgb_in = make_float3(0.0f, 0.0f, 0.0f);
#pragma unroll
            for (int ci = 0; ci < 9; ++ci)
                dL_dsampled[ci] = 0.0f;
        }

        if constexpr (kDualAux) {
            if (!aux_nz) {
                aux_rgb_in = make_float3(0.0f, 0.0f, 0.0f);
            } else {
                const float agx = ar - ab;
                const float agy = ag - ab;
                float3 agrad_rgi_out;
                agrad_rgi_out.x = agx * norm_factor;
                agrad_rgi_out.y = agy * norm_factor;
                const float agrad_norm = agx * rgi_out.x + agy * rgi_out.y;
                float agrad_int = ab;
                if (z_above_floor) {
                    agrad_rgi_out.z = -agrad_norm * norm_factor / z_safe;
                    agrad_int += __fdividef(agrad_norm, z_safe);
                } else {
                    agrad_rgi_out.z = 0.0f;
                    agrad_int += agrad_norm * __fdividef(1.0e-8f, z_safe * z_safe);
                }
                const float3 agrad_rgi_in = ppisp_transpose(H) * agrad_rgi_out;
                float3 agrad_exp;
                agrad_exp.x = (rgb_exp.x < 0.0f) ? 0.0f : (agrad_rgi_in.x + agrad_rgi_in.z + agrad_int);
                agrad_exp.y = (rgb_exp.y < 0.0f) ? 0.0f : (agrad_rgi_in.y + agrad_rgi_in.z + agrad_int);
                agrad_exp.z = (rgb_exp.z < 0.0f) ? 0.0f : (agrad_rgi_in.z + agrad_int);
                aux_rgb_in = agrad_exp * exposure_factor;
                if constexpr (kLinearLight) {
                    aux_rgb_in = make_float3(
                        aux_rgb_in.x * d_in_srgb.x,
                        aux_rgb_in.y * d_in_srgb.y,
                        aux_rgb_in.z * d_in_srgb.z);
                }
            }
        }
    }

    template <bool kLinearLight = false>
    __device__ __forceinline__ void exposure_chroma_param_vjp(
        const float sr, const float sg, const float sb,
        const float* __restrict__ sampled,
        const float dr, const float dg, const float db,
        float3& grad_rgb_in,
        float* __restrict__ dL_dsampled,
        float3* psi_out = nullptr) {
        float3 unused_aux;
        exposure_chroma_param_vjp_ex<false, kLinearLight>(
            sr, sg, sb, sampled, dr, dg, db, 0.0f, 0.0f, 0.0f, grad_rgb_in, unused_aux, dL_dsampled, psi_out);
    }

    // grad_rgb kernels: 16x16 threads, one pixel each.
    constexpr int kBwdThreads = 16;

    __device__ __forceinline__ void fill_trilinear_corners(
        int cx[8], int cy[8], int cz[8],
        const int x0, const int x1, const int y0, const int y1, const int z0, const int z1) {
        cx[0] = x0;
        cx[1] = x1;
        cx[2] = x0;
        cx[3] = x1;
        cx[4] = x0;
        cx[5] = x1;
        cx[6] = x0;
        cx[7] = x1;
        cy[0] = y0;
        cy[1] = y0;
        cy[2] = y1;
        cy[3] = y1;
        cy[4] = y0;
        cy[5] = y0;
        cy[6] = y1;
        cy[7] = y1;
        cz[0] = z0;
        cz[1] = z0;
        cz[2] = z0;
        cz[3] = z0;
        cz[4] = z1;
        cz[5] = z1;
        cz[6] = z1;
        cz[7] = z1;
    }

    // Grid gradient for the exposure-chroma (9 coefficients) kernel.
    //
    // A block covers kGradTileX x kGradTileY pixels, one warp per pixel row, 32 pixels at a time. Each lane computes
    // dL/dcoefficient for its pixel and stages it in shared memory with fx, fz and the cell key (x0, z0); y0 and fy
    // are the same for the whole row. Then the lanes swap roles: lane 2 * ci + zc owns coefficient ci at z corner zc
    // and walks the 32 staged pixels in order, summing the weighted gradient for both x corners in registers while
    // the key stays the same. When it changes, and at the end of the row, every owner adds its two sums, split by
    // (1 - fy) and fy, to the block histogram: four atomics per lane, on addresses no other lane of the warp touches.
    // The block histogram goes to global memory once at the end.
    //
    // Scattering every pixel's 8 corners x C coefficients from each lane instead serialised: on a large image every
    // lane of a warp sits in the same grid cell, and a shared float atomicAdd is a compare-and-swap loop, so each of
    // those 8 * C atomics retried up to 32 times on a single address.
    constexpr int kGradWarps = 4;
    constexpr int kGradSegments = 4;
    constexpr int kGradTileX = 32 * kGradSegments;
    constexpr int kGradTileY = kGradWarps;
    // Odd stride: owners of different coefficients read the staged pixel from different banks.
    constexpr int kGradStageStride = 33;
    // Larger footprints (small images under a fine grid) add straight to global memory.
    constexpr size_t kGradMaxHistBytes = 16 * 1024;

    __host__ __device__ __forceinline__ float grid_coord(const int i, const int n, const int N) {
        return n > 1 ? static_cast<float>(i) / (n - 1) * (N - 1) : 0.0f;
    }

    struct GridGradPixel {
        float sr, sg, sb;
        float dr, dg, db;
        float ar, ag, ab;
        int pixel_idx;
        int x0, x1, y0, y1, z0, z1;
        float fx, fy, fz;
    };

    // hist == nullptr: add to grad_grid directly. Histogram layout is (y, x, z, coefficient), coefficient fastest,
    // so the 2 * C owners of one flush hit 2 * C consecutive words.
    struct GridGradTarget {
        float* hist;
        int xmin, ymin, width;
    };

    template <int C>
    __device__ __forceinline__ void add_grid_grad(
        float* __restrict__ grad_grid, const GridGradTarget& target,
        const int L, const int H, const int W,
        const int ci, const int zi, const int yi, const int xi, const float value) {
        if (target.hist)
            atomicAdd(target.hist + ((((yi - target.ymin) * target.width + (xi - target.xmin)) * L + zi) * C + ci), value);
        else
            atomicAdd(grad_grid + ((ci * L + zi) * H + yi) * W + xi, value);
    }

    template <int C>
    __device__ __forceinline__ void flush_grid_grad_run(
        float* __restrict__ grad_grid, const GridGradTarget& target,
        const int L, const int H, const int W,
        const int key, const int ci, const int zc,
        const int y0, const int y1, const float fy,
        const float acc0, const float acc1) {
        const int x0 = key >> 16;
        const int x1 = min(x0 + 1, W - 1);
        const int zi = min((key & 0xFFFF) + zc, L - 1);
        add_grid_grad<C>(grad_grid, target, L, H, W, ci, zi, y0, x0, acc0 * (1 - fy));
        add_grid_grad<C>(grad_grid, target, L, H, W, ci, zi, y0, x1, acc1 * (1 - fy));
        add_grid_grad<C>(grad_grid, target, L, H, W, ci, zi, y1, x0, acc0 * fy);
        add_grid_grad<C>(grad_grid, target, L, H, W, ci, zi, y1, x1, acc1 * fy);
    }

    // coeff_grad(const GridGradPixel&, float (&dL)[C], float3& grad_rgb_in, float3& aux_rgb_in)
    template <int C, bool kCHW, bool kWriteRgb = false, bool kDualAux = false, bool kAddAuxToMain = false,
              typename CoeffGrad>
    __device__ __forceinline__ void accumulate_slice_grid_grad(
        const float* __restrict__ rgb,
        const float* grad_output,
        float* grad_rgb,
        float* aux_grad_io,
        const float* __restrict__ guidance_map,
        float* __restrict__ grad_grid,
        const int L, const int H, const int W,
        const int h, const int w,
        const int fx_cap, const int fy_cap,
        CoeffGrad coeff_grad) {
        static_assert(2 * C <= 32, "one owner lane per coefficient and z corner");
        extern __shared__ float hist[];
        __shared__ float stage[kGradWarps][(C + 2) * kGradStageStride];
        __shared__ int stage_key[kGradWarps][32];

        const int lane = threadIdx.x & 31;
        const int warp = threadIdx.x >> 5;
        const int px0 = blockIdx.x * kGradTileX;
        const int py0 = blockIdx.y * kGradTileY;
        const int px1 = min(px0 + kGradTileX, w);
        const int py1 = min(py0 + kGradTileY, h);

        // Cells the tile touches; coordinates grow with the pixel index, so the end pixels bound them.
        const int xmin = static_cast<int>(floorf(grid_coord(px0, w, W)));
        const int ymin = static_cast<int>(floorf(grid_coord(py0, h, H)));
        const int xmax = min(static_cast<int>(floorf(grid_coord(px1 - 1, w, W))) + 1, W - 1);
        const int ymax = min(static_cast<int>(floorf(grid_coord(py1 - 1, h, H))) + 1, H - 1);
        const int tile_fx = xmax - xmin + 1;
        const int tile_fy = ymax - ymin + 1;
        const bool use_hist = fx_cap > 0 && fy_cap > 0 && tile_fx <= fx_cap && tile_fy <= fy_cap;
        const int nslots = use_hist ? C * L * tile_fx * tile_fy : 0;
        for (int i = threadIdx.x; i < nslots; i += blockDim.x)
            hist[i] = 0.0f;
        __syncthreads();

        const GridGradTarget target{use_hist ? hist : nullptr, xmin, ymin, tile_fx};
        const bool owner = lane < 2 * C;
        const int ci = lane >> 1;
        const int zc = lane & 1;
        float* const st = stage[warp];
        int* const sk = stage_key[warp];
        const int hw = h * w;

        const int hi = py0 + warp;
        if (hi < h) {
            const float y = grid_coord(hi, h, H);
            const int y0 = floorf(y);
            const int y1 = min(y0 + 1, H - 1);
            const float fy = y - y0;

            int run_key = -1;
            float acc0 = 0.0f, acc1 = 0.0f;
            const auto switch_run = [&](const int key) {
                if (owner && run_key >= 0)
                    flush_grid_grad_run<C>(grad_grid, target, L, H, W, run_key, ci, zc, y0, y1, fy, acc0, acc1);
                acc0 = 0.0f;
                acc1 = 0.0f;
                run_key = key;
            };
            const auto add_pixel = [&](const int p) {
                const float fx = st[C * kGradStageStride + p];
                const float fz = st[(C + 1) * kGradStageStride + p];
                const float t = (zc ? fz : 1 - fz) * st[ci * kGradStageStride + p];
                acc0 += (1 - fx) * t;
                acc1 += fx * t;
            };
            for (int seg = px0; seg < px1; seg += 32) {
                const int wi = seg + lane;
                int key = -1;
                if (wi < px1) {
                    const int pixel_idx = hi * w + wi;
                    GridGradPixel s;
                    s.pixel_idx = pixel_idx;
                    s.ar = 0.0f;
                    s.ag = 0.0f;
                    s.ab = 0.0f;
                    if constexpr (kCHW) {
                        s.sr = rgb[0 * hw + pixel_idx];
                        s.sg = rgb[1 * hw + pixel_idx];
                        s.sb = rgb[2 * hw + pixel_idx];
                        s.dr = grad_output[0 * hw + pixel_idx];
                        s.dg = grad_output[1 * hw + pixel_idx];
                        s.db = grad_output[2 * hw + pixel_idx];
                        if constexpr (kDualAux) {
                            const float ar = aux_grad_io[0 * hw + pixel_idx];
                            const float ag = aux_grad_io[1 * hw + pixel_idx];
                            const float ab = aux_grad_io[2 * hw + pixel_idx];
                            s.ar = isfinite(ar) ? ar : 0.0f;
                            s.ag = isfinite(ag) ? ag : 0.0f;
                            s.ab = isfinite(ab) ? ab : 0.0f;
                        }
                    } else {
                        const RGB rgb_val = load_rgb_cs(&rgb[pixel_idx * 3]);
                        s.sr = rgb_val.r;
                        s.sg = rgb_val.g;
                        s.sb = rgb_val.b;
                        const RGB grad = load_rgb_cs(&grad_output[pixel_idx * 3]);
                        s.dr = grad.r;
                        s.dg = grad.g;
                        s.db = grad.b;
                    }
                    s.sr = isfinite(s.sr) ? s.sr : 0.5f;
                    s.sg = isfinite(s.sg) ? s.sg : 0.5f;
                    s.sb = isfinite(s.sb) ? s.sb : 0.5f;
                    s.dr = isfinite(s.dr) ? s.dr : 0.0f;
                    s.dg = isfinite(s.dg) ? s.dg : 0.0f;
                    s.db = isfinite(s.db) ? s.db : 0.0f;

                    const float x = grid_coord(wi, w, W);
                    float guidance;
                    if (guidance_map) {
                        const float g = guidance_map[pixel_idx];
                        guidance = isfinite(g) ? fminf(1.0f, fmaxf(0.0f, g)) : 0.5f;
                    } else {
                        guidance = fminf(1.0f, fmaxf(0.0f, kC2G_r * s.sr + kC2G_g * s.sg + kC2G_b * s.sb));
                    }
                    const float z = guidance * (L - 1);
                    s.x0 = floorf(x);
                    s.x1 = min(s.x0 + 1, W - 1);
                    s.y0 = y0;
                    s.y1 = y1;
                    const int zf = floorf(z);
                    s.z0 = min(max(zf, 0), L - 1);
                    s.z1 = min(max(zf + 1, 0), L - 1);
                    s.fx = x - s.x0;
                    s.fy = fy;
                    s.fz = z - s.z0;

                    float dL[C];
                    float3 grad_rgb_in = make_float3(0.0f, 0.0f, 0.0f);
                    float3 aux_rgb_in = make_float3(0.0f, 0.0f, 0.0f);
                    coeff_grad(s, dL, grad_rgb_in, aux_rgb_in);
                    if constexpr (kWriteRgb) {
                        if constexpr (kCHW) {
                            if constexpr (kDualAux && kAddAuxToMain) {
                                grad_rgb[0 * hw + pixel_idx] = grad_rgb_in.x + aux_rgb_in.x;
                                grad_rgb[1 * hw + pixel_idx] = grad_rgb_in.y + aux_rgb_in.y;
                                grad_rgb[2 * hw + pixel_idx] = grad_rgb_in.z + aux_rgb_in.z;
                            } else {
                                grad_rgb[0 * hw + pixel_idx] = grad_rgb_in.x;
                                grad_rgb[1 * hw + pixel_idx] = grad_rgb_in.y;
                                grad_rgb[2 * hw + pixel_idx] = grad_rgb_in.z;
                                if constexpr (kDualAux) {
                                    aux_grad_io[0 * hw + pixel_idx] = aux_rgb_in.x;
                                    aux_grad_io[1 * hw + pixel_idx] = aux_rgb_in.y;
                                    aux_grad_io[2 * hw + pixel_idx] = aux_rgb_in.z;
                                }
                            }
                        } else {
                            grad_rgb[pixel_idx * 3 + 0] = grad_rgb_in.x;
                            grad_rgb[pixel_idx * 3 + 1] = grad_rgb_in.y;
                            grad_rgb[pixel_idx * 3 + 2] = grad_rgb_in.z;
                        }
                    }
#pragma unroll
                    for (int c = 0; c < C; ++c)
                        st[c * kGradStageStride + lane] = dL[c];
                    st[C * kGradStageStride + lane] = s.fx;
                    st[(C + 1) * kGradStageStride + lane] = s.fz;
                    key = (s.x0 << 16) | s.z0;
                    sk[lane] = key;
                }
                __syncwarp();

                // Whole segment in one cell (the usual case on large images): no key checks per pixel.
                const int first = __shfl_sync(0xffffffffu, key, 0);
                if (__all_sync(0xffffffffu, key == first)) {
                    if (first != run_key)
                        switch_run(first);
                    if (owner) {
#pragma unroll
                        for (int p = 0; p < 32; ++p)
                            add_pixel(p);
                    }
                } else {
                    const int count = min(32, px1 - seg);
                    for (int p = 0; p < count; ++p) {
                        if (sk[p] != run_key)
                            switch_run(sk[p]);
                        if (owner)
                            add_pixel(p);
                    }
                }
                __syncwarp();
            }
            switch_run(-1);
        }
        __syncthreads();

        for (int i = threadIdx.x; i < nslots; i += blockDim.x) {
            const float v = hist[i];
            if (v == 0.0f)
                continue;
            int rest = i;
            const int c = rest % C;
            rest /= C;
            const int zi = rest % L;
            rest /= L;
            const int lx = rest % tile_fx;
            const int ly = rest / tile_fx;
            atomicAdd(grad_grid + ((c * L + zi) * H + ymin + ly) * W + xmin + lx, v);
        }
    }

    template <bool kLinearLight = false>
    __device__ __forceinline__ float3 exposure_chroma_rgb_vjp_only(
        const float sr, const float sg, const float sb,
        const float sampled[9],
        const float dr_in, const float dg_in, const float db_in,
        float3* psi_out = nullptr) {
        if (dr_in == 0.0f && dg_in == 0.0f && db_in == 0.0f) {
            if (psi_out != nullptr) {
                *psi_out = make_float3(0.0f, 0.0f, 0.0f);
            }
            return make_float3(0.0f, 0.0f, 0.0f);
        }
        ColorPPISPParams params;
        params.b = make_float2(sampled[1], sampled[2]);
        params.r = make_float2(sampled[3], sampled[4]);
        params.g = make_float2(sampled[5], sampled[6]);
        params.n = make_float2(sampled[7], sampled[8]);
        float3 rgb_in = make_float3(sr, sg, sb);
        float3 d_in_srgb = make_float3(1.0f, 1.0f, 1.0f);
        if constexpr (kLinearLight) {
            d_in_srgb = make_float3(
                ppisp_srgb_to_linear_deriv(sr),
                ppisp_srgb_to_linear_deriv(sg),
                ppisp_srgb_to_linear_deriv(sb));
            rgb_in = ppisp_srgb_to_linear(rgb_in);
        }
        const float exposure_factor = exp2f(ppisp_exposure_value(sampled[0]));
        const float3 rgb_exp = rgb_in * exposure_factor;
        const float3x3 H_mat = ppisp_compute_homography(&params);
        const float3 rgb_pos = make_float3(
            fmaxf(rgb_exp.x, 0.0f), fmaxf(rgb_exp.y, 0.0f), fmaxf(rgb_exp.z, 0.0f));
        const float intensity = rgb_pos.x + rgb_pos.y + rgb_pos.z;
        const float3 rgi_in = make_float3(rgb_pos.x, rgb_pos.y, intensity);
        const float3 rgi_out = H_mat * rgi_in;
        const float z_floor = 1.0e-4f * fabsf(intensity) + 1.0e-8f;
        const float z_safe = fmaxf(rgi_out.z, z_floor);
        const float norm_factor = __fdividef(intensity, z_safe);
        const float out_x = rgi_out.x * norm_factor;
        const float out_y = rgi_out.y * norm_factor;
        const float out_z = intensity - out_x - out_y;
        float dr = dr_in;
        float dg = dg_in;
        float db = db_in;
        if constexpr (kLinearLight) {
            dr *= ppisp_linear_to_srgb_deriv(out_x);
            dg *= ppisp_linear_to_srgb_deriv(out_y);
            db *= ppisp_linear_to_srgb_deriv(out_z);
            if (psi_out != nullptr) {
                *psi_out = ppisp_linear_to_srgb(make_float3(out_x, out_y, out_z));
            }
        } else if (psi_out != nullptr) {
            *psi_out = make_float3(out_x, out_y, out_z);
        }
        const float gx = dr - db;
        const float gy = dg - db;
        float3 grad_rgi_out;
        grad_rgi_out.x = gx * norm_factor;
        grad_rgi_out.y = gy * norm_factor;
        const float grad_norm_factor = gx * rgi_out.x + gy * rgi_out.y;
        float grad_intensity = db;
        if (rgi_out.z > z_floor) {
            grad_rgi_out.z = -grad_norm_factor * norm_factor / z_safe;
            grad_intensity += __fdividef(grad_norm_factor, z_safe);
        } else {
            grad_rgi_out.z = 0.0f;
            grad_intensity += grad_norm_factor * __fdividef(1.0e-8f, z_safe * z_safe);
        }
        const float3 grad_rgi_in = ppisp_transpose(H_mat) * grad_rgi_out;
        float3 grad_in = make_float3(
            (rgb_exp.x < 0.0f) ? 0.0f : (grad_rgi_in.x + grad_rgi_in.z + grad_intensity) * exposure_factor,
            (rgb_exp.y < 0.0f) ? 0.0f : (grad_rgi_in.y + grad_rgi_in.z + grad_intensity) * exposure_factor,
            (rgb_exp.z < 0.0f) ? 0.0f : (grad_rgi_in.z + grad_intensity) * exposure_factor);
        if constexpr (kLinearLight) {
            grad_in = make_float3(
                grad_in.x * d_in_srgb.x,
                grad_in.y * d_in_srgb.y,
                grad_in.z * d_in_srgb.z);
        }
        return grad_in;
    }

    // Standalone rgbgrad kernel: used when guidance_map == nullptr (gz_grad chain)
    // or for rgb-only backward without grid gradient accumulation.
    template <bool kCHW, bool kHasGuidance, bool kLinearLight = false>
    __global__ void bilateral_grid_slice_backward_exposure_chroma_rgbgrad_kernel(
        const float* __restrict__ grid,
        const float* __restrict__ rgb,
        const float* grad_output,
        float* grad_rgb,
        const int L, const int H, const int W,
        const int h, const int w,
        const float* __restrict__ shared_offset,
        const float* __restrict__ guidance_map,
        const float* __restrict__ gate_ptr,
        const float* __restrict__ alpha_hw = nullptr,
        float* __restrict__ grad_alpha_unpremul_hw = nullptr,
        const float* __restrict__ obs_weight_hw = nullptr) {
        __shared__ float s_off[9];
        __shared__ float s_gate;
        const int tid = threadIdx.y * blockDim.x + threadIdx.x;
        if (tid < 9) {
            s_off[tid] = shared_offset ? shared_offset[tid] : 0.0f;
        }
        if (tid == 0) {
            const float g = gate_ptr ? *gate_ptr : 1.0f;
            s_gate = isfinite(g) ? fminf(1.0f, fmaxf(0.0f, g)) : 1.0f;
        }
        __syncthreads();

        const int wi = blockIdx.x * blockDim.x + threadIdx.x;
        const int hi = blockIdx.y * blockDim.y + threadIdx.y;
        if (wi >= w || hi >= h)
            return;
        const int hw = h * w;
        const int pixel_idx = hi * w + wi;
        float sr, sg, sb, dr, dg, db;
        if constexpr (kCHW) {
            sr = rgb[0 * hw + pixel_idx];
            sg = rgb[1 * hw + pixel_idx];
            sb = rgb[2 * hw + pixel_idx];
            dr = grad_output[0 * hw + pixel_idx];
            dg = grad_output[1 * hw + pixel_idx];
            db = grad_output[2 * hw + pixel_idx];
        } else {
            const int rgb_offset = pixel_idx * 3;
            const RGB rgb_val = load_rgb_cs(&rgb[rgb_offset]);
            sr = rgb_val.r;
            sg = rgb_val.g;
            sb = rgb_val.b;
            const RGB grad = load_rgb_cs(&grad_output[rgb_offset]);
            dr = grad.r;
            dg = grad.g;
            db = grad.b;
        }
        const float sr_raw = isfinite(sr) ? sr : 0.5f;
        const float sg_raw = isfinite(sg) ? sg : 0.5f;
        const float sb_raw = isfinite(sb) ? sb : 0.5f;
        dr = isfinite(dr) ? dr : 0.0f;
        dg = isfinite(dg) ? dg : 0.0f;
        db = isfinite(db) ? db : 0.0f;
        float c0_r = sr_raw;
        float c0_g = sg_raw;
        float c0_b = sb_raw;
        float a_eff = 1.0f;
        bool a_active = false;
        if constexpr (kCHW) {
            if (alpha_hw != nullptr) {
                const float a_raw = alpha_hw[pixel_idx];
                const float a_fin = isfinite(a_raw) ? a_raw : 1.0f;
                a_active = (a_fin > kUnpremulAlphaFloor);
                a_eff = a_active ? a_fin : kUnpremulAlphaFloor;
                const float inv_a = 1.0f / a_eff;
                c0_r *= inv_a;
                c0_g *= inv_a;
                c0_b *= inv_a;
            }
        }

        const float x = w > 1 ? static_cast<float>(wi) / (w - 1) * (W - 1) : 0.0f;
        const float y = h > 1 ? static_cast<float>(hi) / (h - 1) * (H - 1) : 0.0f;
        float g_raw = 0.5f;
        float guidance;
        if constexpr (kHasGuidance) {
            const float g = guidance_map[pixel_idx];
            guidance = isfinite(g) ? fminf(1.0f, fmaxf(0.0f, g)) : 0.5f;
        } else {
            g_raw = kC2G_r * sr_raw + kC2G_g * sg_raw + kC2G_b * sb_raw;
            guidance = fminf(1.0f, fmaxf(0.0f, g_raw));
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
        sample_exposure_chroma_grid_bwd(
            grid, L, H, W, x0, y0, z0, x1, y1, z1, fx, fy, fz, s_off, sampled);
        if (gate_ptr != nullptr) {
#pragma unroll
            for (int ci = 0; ci < 9; ++ci) {
                sampled[ci] *= s_gate;
            }
        }

        float vr, vg, vb;
        float3 psi_out = make_float3(0.0f, 0.0f, 0.0f);
        const bool want_unpremul_alpha = kCHW && (grad_alpha_unpremul_hw != nullptr) && a_active;
        if constexpr (kHasGuidance) {
            // Detached guidance: skip ppisp_compute_homography_bwd completely!
            const float3 grad_rgb_in = exposure_chroma_rgb_vjp_only<kLinearLight>(
                c0_r, c0_g, c0_b, sampled, dr, dg, db, want_unpremul_alpha ? &psi_out : nullptr);
            vr = grad_rgb_in.x;
            vg = grad_rgb_in.y;
            vb = grad_rgb_in.z;
            if constexpr (kCHW) {
                if (want_unpremul_alpha) {
                    const float corr_u = (psi_out.x * dr + psi_out.y * dg + psi_out.z * db) -
                                         (c0_r * vr + c0_g * vg + c0_b * vb);
                    const float w_obs = (obs_weight_hw != nullptr) ? obs_weight_hw[pixel_idx] : 1.0f;
                    if (isfinite(corr_u)) {
                        grad_alpha_unpremul_hw[pixel_idx] += w_obs * corr_u;
                    }
                }
            }
        } else {
            float dL[9];
            float3 grad_rgb_in;
            exposure_chroma_param_vjp<kLinearLight>(
                c0_r, c0_g, c0_b, sampled, dr, dg, db, grad_rgb_in, dL,
                want_unpremul_alpha ? &psi_out : nullptr);
            vr = grad_rgb_in.x;
            vg = grad_rgb_in.y;
            vb = grad_rgb_in.z;
            if constexpr (kCHW) {
                if (alpha_hw != nullptr) {
#pragma unroll
                    for (int ci = 0; ci < 9; ++ci)
                        dL[ci] *= a_eff;
                }
                if (want_unpremul_alpha) {
                    const float corr_u = (psi_out.x * dr + psi_out.y * dg + psi_out.z * db) -
                                         (c0_r * vr + c0_g * vg + c0_b * vb);
                    const float w_obs = (obs_weight_hw != nullptr) ? obs_weight_hw[pixel_idx] : 1.0f;
                    if (isfinite(corr_u)) {
                        grad_alpha_unpremul_hw[pixel_idx] += w_obs * corr_u;
                    }
                }
            }

            int pcx[8], pcy[8], pcz[8];
            fill_trilinear_corners(pcx, pcy, pcz, x0, x1, y0, y1, z0, z1);
            const float dwdz[8] = {
                -(1 - fx) * (1 - fy), -fx * (1 - fy),
                -(1 - fx) * fy, -fx * fy,
                (1 - fx) * (1 - fy), fx * (1 - fy),
                (1 - fx) * fy, fx * fy};

            float gz_grad = 0.0f;
            const float gate_scale = gate_ptr ? s_gate : 1.0f;
#pragma unroll
            for (int ci = 0; ci < 9; ++ci) {
                const float dci = dL[ci] * gate_scale;
#pragma unroll
                for (int corner = 0; corner < 8; ++corner) {
                    const int grid_idx = (ci * L + pcz[corner]) * H * W + pcy[corner] * W + pcx[corner];
                    const float v = load_ro(&grid[grid_idx]);
                    gz_grad += dwdz[corner] * (L - 1) * v * dci;
                }
            }

            gz_grad *= static_cast<float>(g_raw > 0.0f && g_raw < 1.0f && z0 < z1);
            vr += kC2G_r * gz_grad;
            vg += kC2G_g * gz_grad;
            vb += kC2G_b * gz_grad;
        }

        if constexpr (kCHW) {
            grad_rgb[0 * hw + pixel_idx] = vr;
            grad_rgb[1 * hw + pixel_idx] = vg;
            grad_rgb[2 * hw + pixel_idx] = vb;
        } else {
            const int rgb_offset = pixel_idx * 3;
            grad_rgb[rgb_offset + 0] = vr;
            grad_rgb[rgb_offset + 1] = vg;
            grad_rgb[rgb_offset + 2] = vb;
        }
    }

    template <bool kCHW, bool kWriteRgb = false, bool kDualAux = false, bool kAddAuxToMain = false,
              bool kLinearLight = false>
    __global__ void __launch_bounds__(kGradWarps * 32, 4) bilateral_grid_slice_exposure_chroma_gridgrad_kernel(
        const float* __restrict__ grid,
        const float* __restrict__ rgb,
        const float* grad_output,
        float* grad_rgb,
        float* aux_grad_io,
        const float* __restrict__ guidance_map,
        float* __restrict__ grad_grid,
        const int L, const int H, const int W,
        const int h, const int w,
        const float* __restrict__ shared_offset,
        const int fx_cap, const int fy_cap,
        const float* __restrict__ gate_ptr,
        float* __restrict__ grad_gate_out,
        const float* __restrict__ alpha_hw = nullptr,
        float* __restrict__ grad_alpha_unpremul_hw = nullptr,
        const float* __restrict__ obs_weight_hw = nullptr) {
        __shared__ float s_off[9];
        __shared__ float s_gate;
        __shared__ float s_gate_warp[kGradWarps];
        if (threadIdx.x < 9) {
            s_off[threadIdx.x] = shared_offset ? shared_offset[threadIdx.x] : 0.0f;
        }
        if (threadIdx.x == 0) {
            const float g = gate_ptr ? *gate_ptr : 1.0f;
            s_gate = isfinite(g) ? fminf(1.0f, fmaxf(0.0f, g)) : 1.0f;
        }
        __syncthreads();
        const float* const off_ptr = s_off;
        const float gate = s_gate;
        float local_gate_grad = 0.0f;
        accumulate_slice_grid_grad<9, kCHW, kWriteRgb, kDualAux, kAddAuxToMain>(
            rgb, grad_output, grad_rgb, aux_grad_io, guidance_map, grad_grid, L, H, W, h, w,
            fx_cap, fy_cap,
            [&](const GridGradPixel& s, float(&dL)[9], float3& grad_rgb_in, float3& aux_rgb_in) {
                float raw_sampled[9];
                sample_exposure_chroma_grid_bwd(
                    grid, L, H, W, s.x0, s.y0, s.z0, s.x1, s.y1, s.z1, s.fx, s.fy, s.fz, off_ptr, raw_sampled);
                float eff_sampled[9];
                if (gate_ptr != nullptr) {
#pragma unroll
                    for (int ci = 0; ci < 9; ++ci)
                        eff_sampled[ci] = raw_sampled[ci] * gate;
                } else {
#pragma unroll
                    for (int ci = 0; ci < 9; ++ci)
                        eff_sampled[ci] = raw_sampled[ci];
                }
                float c0_r = s.sr;
                float c0_g = s.sg;
                float c0_b = s.sb;
                float a_eff = 1.0f;
                bool a_active = false;
                if constexpr (kCHW) {
                    if (alpha_hw != nullptr) {
                        const float a_raw = alpha_hw[s.pixel_idx];
                        const float a_fin = isfinite(a_raw) ? a_raw : 1.0f;
                        a_active = (a_fin > kUnpremulAlphaFloor);
                        a_eff = a_active ? a_fin : kUnpremulAlphaFloor;
                        const float inv_a = 1.0f / a_eff;
                        c0_r *= inv_a;
                        c0_g *= inv_a;
                        c0_b *= inv_a;
                    }
                }
                float3 psi_out = make_float3(0.0f, 0.0f, 0.0f);
                const bool want_unpremul_alpha = kCHW && (grad_alpha_unpremul_hw != nullptr) && a_active;
                exposure_chroma_param_vjp_ex<kDualAux, kLinearLight>(
                    c0_r, c0_g, c0_b, eff_sampled, s.dr, s.dg, s.db, s.ar, s.ag, s.ab,
                    grad_rgb_in, aux_rgb_in, dL, want_unpremul_alpha ? &psi_out : nullptr);
                if constexpr (kCHW) {
                    if (alpha_hw != nullptr) {
#pragma unroll
                        for (int ci = 0; ci < 9; ++ci)
                            dL[ci] *= a_eff;
                        if (want_unpremul_alpha) {
                            const float sc_r = kDualAux ? (s.dr + s.ar) : s.dr;
                            const float sc_g = kDualAux ? (s.dg + s.ag) : s.dg;
                            const float sc_b = kDualAux ? (s.db + s.ab) : s.db;
                            const float fg_r = kDualAux ? (grad_rgb_in.x + aux_rgb_in.x) : grad_rgb_in.x;
                            const float fg_g = kDualAux ? (grad_rgb_in.y + aux_rgb_in.y) : grad_rgb_in.y;
                            const float fg_b = kDualAux ? (grad_rgb_in.z + aux_rgb_in.z) : grad_rgb_in.z;
                            const float corr_u = (psi_out.x * sc_r + psi_out.y * sc_g + psi_out.z * sc_b) -
                                                 (c0_r * fg_r + c0_g * fg_g + c0_b * fg_b);
                            const float w_obs = (obs_weight_hw != nullptr) ? obs_weight_hw[s.pixel_idx] : 1.0f;
                            if (isfinite(corr_u)) {
                                grad_alpha_unpremul_hw[s.pixel_idx] += w_obs * corr_u;
                            }
                        }
                    }
                }
                if (grad_gate_out != nullptr) {
                    float dot_g = 0.0f;
#pragma unroll
                    for (int ci = 0; ci < 9; ++ci)
                        dot_g += dL[ci] * raw_sampled[ci];
                    if (isfinite(dot_g))
                        local_gate_grad += dot_g;
                }
                if (gate_ptr != nullptr) {
#pragma unroll
                    for (int ci = 0; ci < 9; ++ci)
                        dL[ci] *= gate;
                }
            });
        if (grad_gate_out != nullptr) {
            const int lane = threadIdx.x & 31;
            const int warp = threadIdx.x >> 5;
#pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                local_gate_grad += __shfl_down_sync(0xffffffffu, local_gate_grad, off);
            if (lane == 0)
                s_gate_warp[warp] = local_gate_grad;
            __syncthreads();
            if (threadIdx.x == 0) {
                float total = 0.0f;
#pragma unroll
                for (int wp = 0; wp < kGradWarps; ++wp)
                    total += s_gate_warp[wp];
                if (total != 0.0f && isfinite(total))
                    atomicAdd(grad_gate_out, total);
            }
        }
    }

    struct GridGradLaunch {
        dim3 blocks;
        int fx_cap;
        int fy_cap;
        size_t smem;
    };

    // Upper bound of the grid cells along one axis under a tile of `tile` pixels, the +1 corner included.
    static int grid_grad_footprint_bound(const int tile, const int n, const int N) {
        if (n <= 1)
            return std::min(N, 2);
        const double span = static_cast<double>(tile - 1) * (N - 1) / (n - 1);
        return std::min(N, static_cast<int>(span) + 3);
    }

    static GridGradLaunch grid_grad_launch(const int C, const int L, const int H, const int W, const int h, const int w) {
        GridGradLaunch launch{
            dim3((w + kGradTileX - 1) / kGradTileX, (h + kGradTileY - 1) / kGradTileY),
            grid_grad_footprint_bound(kGradTileX, w, W),
            grid_grad_footprint_bound(kGradTileY, h, H),
            0};
        const size_t bytes = sizeof(float) * C * L * launch.fx_cap * launch.fy_cap;
        if (bytes > kGradMaxHistBytes) {
            launch.fx_cap = 0;
            launch.fy_cap = 0;
        } else {
            launch.smem = bytes;
        }
        return launch;
    }

    void launch_bilateral_grid_slice_backward_exposure_chroma(
        const float* grid, const float* rgb, const float* grad_output,
        float* grad_grid, float* grad_rgb,
        int L, int H, int W, int h, int w,
        const float* shared_offset,
        const float* guidance_map,
        cudaStream_t stream,
        bool linear_light) {
        assert(L > 0 && H > 0 && W > 0 && h > 0 && w > 0);
        stream = resolve_stream(stream);
        const GridGradLaunch gg = grid_grad_launch(9, L, H, W, h, w);
        auto run = [&]<bool kLin>() {
            if (guidance_map != nullptr) {
                bilateral_grid_slice_exposure_chroma_gridgrad_kernel<false, true, false, false, kLin>
                    <<<gg.blocks, kGradWarps * 32, gg.smem, stream>>>(
                        grid, rgb, grad_output, grad_rgb, nullptr, guidance_map, grad_grid,
                        L, H, W, h, w, shared_offset, gg.fx_cap, gg.fy_cap, nullptr, nullptr);
                LFS_CUDA_LAUNCH_CHECK(stream, "training.bilateral.slice_backward_exposure_chroma_fused");
                return;
            }
            const dim3 block(kBwdThreads, kBwdThreads);
            const dim3 pix_grid((w + kBwdThreads - 1) / kBwdThreads, (h + kBwdThreads - 1) / kBwdThreads);
            bilateral_grid_slice_exposure_chroma_gridgrad_kernel<false, false, false, false, kLin>
                <<<gg.blocks, kGradWarps * 32, gg.smem, stream>>>(
                    grid, rgb, grad_output, nullptr, nullptr, guidance_map, grad_grid,
                    L, H, W, h, w, shared_offset, gg.fx_cap, gg.fy_cap, nullptr, nullptr);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.bilateral.slice_backward_exposure_chroma");
            bilateral_grid_slice_backward_exposure_chroma_rgbgrad_kernel<false, false, kLin>
                <<<pix_grid, block, 0, stream>>>(
                    grid, rgb, grad_output, grad_rgb, L, H, W, h, w, shared_offset, guidance_map, nullptr);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.bilateral.slice_backward_exposure_chroma_rgbgrad");
        };
        if (linear_light) {
            run.template operator()<true>();
        } else {
            run.template operator()<false>();
        }
    }

    void launch_bilateral_grid_slice_backward_exposure_chroma_rgb_only(
        const float* grid, const float* rgb, const float* grad_output,
        float* grad_rgb,
        int L, int H, int W, int h, int w,
        const float* shared_offset,
        const float* guidance_map,
        cudaStream_t stream,
        bool linear_light) {
        assert(L > 0 && H > 0 && W > 0 && h > 0 && w > 0);
        stream = resolve_stream(stream);
        const dim3 block(kBwdThreads, kBwdThreads);
        const dim3 pix_grid((w + kBwdThreads - 1) / kBwdThreads, (h + kBwdThreads - 1) / kBwdThreads);
        auto run = [&]<bool kLin>() {
            if (guidance_map != nullptr) {
                bilateral_grid_slice_backward_exposure_chroma_rgbgrad_kernel<false, true, kLin>
                    <<<pix_grid, block, 0, stream>>>(
                        grid, rgb, grad_output, grad_rgb, L, H, W, h, w, shared_offset, guidance_map, nullptr);
            } else {
                bilateral_grid_slice_backward_exposure_chroma_rgbgrad_kernel<false, false, kLin>
                    <<<pix_grid, block, 0, stream>>>(
                        grid, rgb, grad_output, grad_rgb, L, H, W, h, w, shared_offset, guidance_map, nullptr);
            }
        };
        if (linear_light) {
            run.template operator()<true>();
        } else {
            run.template operator()<false>();
        }
        LFS_CUDA_LAUNCH_CHECK(stream, "training.bilateral.slice_backward_exposure_chroma_rgb_only");
    }

    void launch_bilateral_grid_slice_backward_exposure_chroma_chw(
        const float* grid, const float* rgb, const float* grad_output,
        float* grad_grid, float* grad_rgb,
        int L, int H, int W, int h, int w,
        const float* shared_offset,
        const float* guidance_map,
        cudaStream_t stream,
        const float* gate_ptr,
        float* grad_gate_out,
        bool linear_light,
        const float* alpha_hw,
        float* grad_alpha_unpremul_hw,
        const float* obs_weight_hw) {
        assert(L > 0 && H > 0 && W > 0 && h > 0 && w > 0);
        stream = resolve_stream(stream);
        const GridGradLaunch gg = grid_grad_launch(9, L, H, W, h, w);
        auto run = [&]<bool kLin>() {
            if (guidance_map != nullptr) {
                bilateral_grid_slice_exposure_chroma_gridgrad_kernel<true, true, false, false, kLin>
                    <<<gg.blocks, kGradWarps * 32, gg.smem, stream>>>(
                        grid, rgb, grad_output, grad_rgb, nullptr, guidance_map, grad_grid,
                        L, H, W, h, w, shared_offset, gg.fx_cap, gg.fy_cap, gate_ptr, grad_gate_out,
                        alpha_hw, grad_alpha_unpremul_hw, obs_weight_hw);
                LFS_CUDA_LAUNCH_CHECK(stream, "training.bilateral.slice_backward_exposure_chroma_chw_fused");
                return;
            }
            const dim3 block(kBwdThreads, kBwdThreads);
            const dim3 pix_grid((w + kBwdThreads - 1) / kBwdThreads, (h + kBwdThreads - 1) / kBwdThreads);
            bilateral_grid_slice_exposure_chroma_gridgrad_kernel<true, false, false, false, kLin>
                <<<gg.blocks, kGradWarps * 32, gg.smem, stream>>>(
                    grid, rgb, grad_output, nullptr, nullptr, guidance_map, grad_grid,
                    L, H, W, h, w, shared_offset, gg.fx_cap, gg.fy_cap, gate_ptr, grad_gate_out,
                    alpha_hw, nullptr, nullptr);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.bilateral.slice_backward_exposure_chroma_chw");
            bilateral_grid_slice_backward_exposure_chroma_rgbgrad_kernel<true, false, kLin>
                <<<pix_grid, block, 0, stream>>>(
                    grid, rgb, grad_output, grad_rgb, L, H, W, h, w, shared_offset, guidance_map, gate_ptr,
                    alpha_hw, grad_alpha_unpremul_hw, obs_weight_hw);
            LFS_CUDA_LAUNCH_CHECK(stream, "training.bilateral.slice_backward_exposure_chroma_rgbgrad_chw");
        };
        if (linear_light) {
            run.template operator()<true>();
        } else {
            run.template operator()<false>();
        }
    }

    void launch_bilateral_grid_slice_backward_exposure_chroma_chw_rgb_only(
        const float* grid, const float* rgb, const float* grad_output,
        float* grad_rgb,
        int L, int H, int W, int h, int w,
        const float* shared_offset,
        const float* guidance_map,
        cudaStream_t stream,
        const float* gate_ptr,
        bool linear_light,
        const float* alpha_hw,
        float* grad_alpha_unpremul_hw,
        const float* obs_weight_hw) {
        assert(L > 0 && H > 0 && W > 0 && h > 0 && w > 0);
        stream = resolve_stream(stream);
        const dim3 block(kBwdThreads, kBwdThreads);
        const dim3 pix_grid((w + kBwdThreads - 1) / kBwdThreads, (h + kBwdThreads - 1) / kBwdThreads);
        auto run = [&]<bool kLin>() {
            if (guidance_map != nullptr) {
                bilateral_grid_slice_backward_exposure_chroma_rgbgrad_kernel<true, true, kLin>
                    <<<pix_grid, block, 0, stream>>>(
                        grid, rgb, grad_output, grad_rgb, L, H, W, h, w, shared_offset, guidance_map, gate_ptr,
                        alpha_hw, grad_alpha_unpremul_hw, obs_weight_hw);
            } else {
                bilateral_grid_slice_backward_exposure_chroma_rgbgrad_kernel<true, false, kLin>
                    <<<pix_grid, block, 0, stream>>>(
                        grid, rgb, grad_output, grad_rgb, L, H, W, h, w, shared_offset, guidance_map, gate_ptr,
                        alpha_hw, grad_alpha_unpremul_hw, obs_weight_hw);
            }
        };
        if (linear_light) {
            run.template operator()<true>();
        } else {
            run.template operator()<false>();
        }
        LFS_CUDA_LAUNCH_CHECK(stream, "training.bilateral.slice_backward_exposure_chroma_rgb_only_chw");
    }

    void launch_bilateral_grid_slice_backward_exposure_chroma_chw_dual(
        const float* grid, const float* rgb, const float* grad_output,
        float* grad_grid, float* grad_rgb,
        float* aux_grad_io, const bool add_aux_to_main,
        int L, int H, int W, int h, int w,
        const float* shared_offset,
        const float* guidance_map,
        cudaStream_t stream,
        const float* gate_ptr,
        float* grad_gate_out,
        bool linear_light,
        const float* alpha_hw,
        float* grad_alpha_unpremul_hw,
        const float* obs_weight_hw) {
        assert(L > 0 && H > 0 && W > 0 && h > 0 && w > 0 && guidance_map != nullptr);
        stream = resolve_stream(stream);
        const GridGradLaunch gg = grid_grad_launch(9, L, H, W, h, w);
        auto run = [&]<bool kLin>() {
            if (add_aux_to_main) {
                bilateral_grid_slice_exposure_chroma_gridgrad_kernel<true, true, true, true, kLin>
                    <<<gg.blocks, kGradWarps * 32, gg.smem, stream>>>(
                        grid, rgb, grad_output, grad_rgb, aux_grad_io, guidance_map, grad_grid,
                        L, H, W, h, w, shared_offset, gg.fx_cap, gg.fy_cap, gate_ptr, grad_gate_out,
                        alpha_hw, grad_alpha_unpremul_hw, obs_weight_hw);
            } else {
                bilateral_grid_slice_exposure_chroma_gridgrad_kernel<true, true, true, false, kLin>
                    <<<gg.blocks, kGradWarps * 32, gg.smem, stream>>>(
                        grid, rgb, grad_output, grad_rgb, aux_grad_io, guidance_map, grad_grid,
                        L, H, W, h, w, shared_offset, gg.fx_cap, gg.fy_cap, gate_ptr, grad_gate_out,
                        alpha_hw, grad_alpha_unpremul_hw, obs_weight_hw);
            }
        };
        if (linear_light) {
            run.template operator()<true>();
        } else {
            run.template operator()<false>();
        }
        LFS_CUDA_LAUNCH_CHECK(stream, "training.bilateral.slice_backward_exposure_chroma_chw_dual");
    }

    template <bool kDualAux, bool kBgSeparate, bool kLinearLight = false>
    __global__ void __launch_bounds__(kGradWarps * 32, 4) bilateral_grid_slice_exposure_chroma_gridgrad_pair_kernel(
        const float* __restrict__ grid1,
        const float* __restrict__ shared_offset1,
        const float* __restrict__ guidance_map1,
        float* __restrict__ grad_grid1,
        const float* __restrict__ grid2,
        const float* __restrict__ shared_offset2,
        const float* __restrict__ guidance_map2,
        float* __restrict__ grad_grid2,
        const float* __restrict__ rgb,
        const float* grad_output,
        float* grad_rgb,
        const float* __restrict__ aux_grad_in,
        const int L, const int H, const int W,
        const int h, const int w,
        const int fx_cap, const int fy_cap,
        const float* __restrict__ gate1_ptr,
        float* __restrict__ grad_gate1_out,
        const float* __restrict__ bg_chw,
        const float* __restrict__ obs_weight_hw,
        float* __restrict__ grad_alpha_hw,
        const bool scale_grad_fg_by_obs,
        const float* __restrict__ alpha_hw = nullptr) {
        constexpr int C = 9;
        extern __shared__ float hist_both[];
        __shared__ float stage[kGradWarps][(C + 2) * kGradStageStride];
        __shared__ int stage_key[kGradWarps][32];
        __shared__ float s_off1[9];
        __shared__ float s_off2[9];
        __shared__ float s_gate1;
        __shared__ float s_gate1_warp[kGradWarps];
        if (threadIdx.x < 9) {
            s_off1[threadIdx.x] = shared_offset1 ? shared_offset1[threadIdx.x] : 0.0f;
            s_off2[threadIdx.x] = shared_offset2 ? shared_offset2[threadIdx.x] : 0.0f;
        }
        if (threadIdx.x == 0) {
            const float g = gate1_ptr ? *gate1_ptr : 1.0f;
            s_gate1 = isfinite(g) ? fminf(1.0f, fmaxf(0.0f, g)) : 1.0f;
        }

        const int lane = threadIdx.x & 31;
        const int warp = threadIdx.x >> 5;
        const int px0 = blockIdx.x * kGradTileX;
        const int py0 = blockIdx.y * kGradTileY;
        const int px1 = min(px0 + kGradTileX, w);
        const int py1 = min(py0 + kGradTileY, h);

        const int xmin = static_cast<int>(floorf(grid_coord(px0, w, W)));
        const int ymin = static_cast<int>(floorf(grid_coord(py0, h, H)));
        const int xmax = min(static_cast<int>(floorf(grid_coord(px1 - 1, w, W))) + 1, W - 1);
        const int ymax = min(static_cast<int>(floorf(grid_coord(py1 - 1, h, H))) + 1, H - 1);
        const int tile_fx = xmax - xmin + 1;
        const int tile_fy = ymax - ymin + 1;
        const bool use_hist = fx_cap > 0 && fy_cap > 0 && tile_fx <= fx_cap && tile_fy <= fy_cap;
        const int nslots = use_hist ? C * L * tile_fx * tile_fy : 0;
        for (int i = threadIdx.x; i < 2 * nslots; i += blockDim.x) {
            hist_both[i] = 0.0f;
        }
        __syncthreads();

        const GridGradTarget target1{use_hist ? hist_both : nullptr, xmin, ymin, tile_fx};
        const GridGradTarget target2{use_hist ? (hist_both + nslots) : nullptr, xmin, ymin, tile_fx};
        const bool owner = lane < 2 * C;
        const int ci = lane >> 1;
        const int zc = lane & 1;
        float* const st = stage[warp];
        int* const sk = stage_key[warp];
        const int hw = h * w;

        float local_gate1_grad = 0.0f;
        const float gate1 = s_gate1;
        const int hi = py0 + warp;
        if (hi < h) {
            const float y = grid_coord(hi, h, H);
            const int y0 = floorf(y);
            const int y1 = min(y0 + 1, H - 1);
            const float fy = y - y0;

            int run_key1 = -1, run_key2 = -1;
            float acc1_0 = 0.0f, acc1_1 = 0.0f;
            float acc2_0 = 0.0f, acc2_1 = 0.0f;
            const auto switch_run = [&](float* ggrid, const GridGradTarget& tgt,
                                        int& rkey, float& a0, float& a1, const int key) {
                if (owner && rkey >= 0) {
                    flush_grid_grad_run<C>(ggrid, tgt, L, H, W, rkey, ci, zc, y0, y1, fy, a0, a1);
                }
                a0 = 0.0f;
                a1 = 0.0f;
                rkey = key;
            };
            const auto flush_stage = [&](float* ggrid, const GridGradTarget& tgt,
                                         int& rkey, float& a0, float& a1, const int key, const int count) {
                const int first = __shfl_sync(0xffffffffu, key, 0);
                if (__all_sync(0xffffffffu, key == first) && count == 32) {
                    if (first != rkey)
                        switch_run(ggrid, tgt, rkey, a0, a1, first);
                    if (owner) {
#pragma unroll
                        for (int p = 0; p < 32; ++p) {
                            const float fx_p = st[C * kGradStageStride + p];
                            const float fz_p = st[(C + 1) * kGradStageStride + p];
                            const float t = (zc ? fz_p : 1.0f - fz_p) * st[ci * kGradStageStride + p];
                            a0 += (1.0f - fx_p) * t;
                            a1 += fx_p * t;
                        }
                    }
                } else {
                    for (int p = 0; p < count; ++p) {
                        if (sk[p] != rkey)
                            switch_run(ggrid, tgt, rkey, a0, a1, sk[p]);
                        if (owner) {
                            const float fx_p = st[C * kGradStageStride + p];
                            const float fz_p = st[(C + 1) * kGradStageStride + p];
                            const float t = (zc ? fz_p : 1.0f - fz_p) * st[ci * kGradStageStride + p];
                            a0 += (1.0f - fx_p) * t;
                            a1 += fx_p * t;
                        }
                    }
                }
            };

            for (int seg = px0; seg < px1; seg += 32) {
                const int wi = seg + lane;
                const int seg_count = min(32, px1 - seg);
                int key1 = -1, key2 = -1;
                float fx = 0.0f, fz1 = 0.0f, fz2 = 0.0f;
                float dL2[9];
#pragma unroll
                for (int c = 0; c < 9; ++c)
                    dL2[c] = 0.0f;

                if (wi < px1) {
                    const int pixel_idx = hi * w + wi;
                    const float r0 = rgb[0 * hw + pixel_idx];
                    const float g0 = rgb[1 * hw + pixel_idx];
                    const float b0 = rgb[2 * hw + pixel_idx];
                    const float sr_raw = isfinite(r0) ? r0 : 0.5f;
                    const float sg_raw = isfinite(g0) ? g0 : 0.5f;
                    const float sb_raw = isfinite(b0) ? b0 : 0.5f;
                    float a_eff = 1.0f;
                    bool a_active = false;
                    float sr0 = sr_raw;
                    float sg0 = sg_raw;
                    float sb0 = sb_raw;
                    if (alpha_hw != nullptr) {
                        const float a_raw = alpha_hw[pixel_idx];
                        const float a_fin = isfinite(a_raw) ? a_raw : 1.0f;
                        a_active = (a_fin > kUnpremulAlphaFloor);
                        a_eff = a_active ? a_fin : kUnpremulAlphaFloor;
                        const float inv_a = 1.0f / a_eff;
                        sr0 *= inv_a;
                        sg0 *= inv_a;
                        sb0 *= inv_a;
                    }

                    float dr2 = grad_output[0 * hw + pixel_idx];
                    float dg2 = grad_output[1 * hw + pixel_idx];
                    float db2 = grad_output[2 * hw + pixel_idx];
                    dr2 = isfinite(dr2) ? dr2 : 0.0f;
                    dg2 = isfinite(dg2) ? dg2 : 0.0f;
                    db2 = isfinite(db2) ? db2 : 0.0f;

                    float ar2 = 0.0f, ag2 = 0.0f, ab2 = 0.0f;
                    if constexpr (kDualAux) {
                        const float a_r = aux_grad_in[0 * hw + pixel_idx];
                        const float a_g = aux_grad_in[1 * hw + pixel_idx];
                        const float a_b = aux_grad_in[2 * hw + pixel_idx];
                        ar2 = isfinite(a_r) ? a_r : 0.0f;
                        ag2 = isfinite(a_g) ? a_g : 0.0f;
                        ab2 = isfinite(a_b) ? a_b : 0.0f;
                    }

                    const bool want_unpremul_alpha = (grad_alpha_hw != nullptr) && a_active;
                    float sc_r = 0.0f, sc_g = 0.0f, sc_b = 0.0f;
                    if (kBgSeparate || want_unpremul_alpha) {
                        sc_r = kDualAux ? (dr2 + ar2) : dr2;
                        sc_g = kDualAux ? (dg2 + ag2) : dg2;
                        sc_b = kDualAux ? (db2 + ab2) : db2;
                    }

                    const float x = grid_coord(wi, w, W);
                    const int x0 = floorf(x);
                    const int x1 = min(x0 + 1, W - 1);
                    fx = x - x0;

                    const float g1_raw = guidance_map1[pixel_idx];
                    const float g1 = isfinite(g1_raw) ? fminf(1.0f, fmaxf(0.0f, g1_raw)) : 0.5f;
                    const float z1f = g1 * (L - 1);
                    const int z1_fl = floorf(z1f);
                    const int z10 = min(max(z1_fl, 0), L - 1);
                    const int z11 = min(max(z1_fl + 1, 0), L - 1);
                    fz1 = z1f - z10;

                    float raw_sampled1[9];
                    sample_exposure_chroma_grid_bwd(
                        grid1, L, H, W, x0, y0, z10, x1, y1, z11, fx, fy, fz1, s_off1, raw_sampled1);
                    float sampled1[9];
                    if (gate1_ptr != nullptr) {
#pragma unroll
                        for (int ci_k = 0; ci_k < 9; ++ci_k)
                            sampled1[ci_k] = raw_sampled1[ci_k] * gate1;
                    } else {
#pragma unroll
                        for (int ci_k = 0; ci_k < 9; ++ci_k)
                            sampled1[ci_k] = raw_sampled1[ci_k];
                    }
                    float m1r, m1g, m1b;
                    apply_sampled_exposure_chroma_bwd<kLinearLight>(sr0, sg0, sb0, sampled1, m1r, m1g, m1b);

                    const float g2_raw = guidance_map2[pixel_idx];
                    const float g2 = isfinite(g2_raw) ? fminf(1.0f, fmaxf(0.0f, g2_raw)) : 0.5f;
                    const float z2f = g2 * (L - 1);
                    const int z2_fl = floorf(z2f);
                    const int z20 = min(max(z2_fl, 0), L - 1);
                    const int z21 = min(max(z2_fl + 1, 0), L - 1);
                    fz2 = z2f - z20;

                    float sampled2[9];
                    sample_exposure_chroma_grid_bwd(
                        grid2, L, H, W, x0, y0, z20, x1, y1, z21, fx, fy, fz2, s_off2, sampled2);
                    float3 dr1 = make_float3(0.0f, 0.0f, 0.0f);
                    float3 ar1 = make_float3(0.0f, 0.0f, 0.0f);
                    float3 psi2 = make_float3(0.0f, 0.0f, 0.0f);
                    exposure_chroma_param_vjp_ex<kDualAux, kLinearLight>(
                        m1r, m1g, m1b, sampled2, dr2, dg2, db2, ar2, ag2, ab2,
                        dr1, ar1, dL2, want_unpremul_alpha ? &psi2 : nullptr);

                    float dL1[9];
                    float3 dr0 = make_float3(0.0f, 0.0f, 0.0f);
                    float3 ar0 = make_float3(0.0f, 0.0f, 0.0f);
                    exposure_chroma_param_vjp_ex<kDualAux, kLinearLight>(
                        sr0, sg0, sb0, sampled1,
                        dr1.x, dr1.y, dr1.z, ar1.x, ar1.y, ar1.z,
                        dr0, ar0, dL1);
                    if (alpha_hw != nullptr) {
#pragma unroll
                        for (int c = 0; c < C; ++c) {
                            dL1[c] *= a_eff;
                            dL2[c] *= a_eff;
                        }
                    }
                    if (grad_gate1_out != nullptr) {
                        float dot_g = 0.0f;
#pragma unroll
                        for (int c = 0; c < C; ++c)
                            dot_g += dL1[c] * raw_sampled1[c];
                        if (isfinite(dot_g))
                            local_gate1_grad += dot_g;
                    }
                    if (gate1_ptr != nullptr) {
#pragma unroll
                        for (int c = 0; c < C; ++c)
                            dL1[c] *= gate1;
                    }
                    float fg_r = dr0.x;
                    float fg_g = dr0.y;
                    float fg_b = dr0.z;
                    if constexpr (kDualAux) {
                        fg_r += ar0.x;
                        fg_g += ar0.y;
                        fg_b += ar0.z;
                    }
                    if (kBgSeparate || want_unpremul_alpha) {
                        float total_corr = 0.0f;
                        if constexpr (kBgSeparate) {
                            total_corr += (fg_r - sc_r) * bg_chw[0 * hw + pixel_idx] +
                                          (fg_g - sc_g) * bg_chw[1 * hw + pixel_idx] +
                                          (fg_b - sc_b) * bg_chw[2 * hw + pixel_idx];
                        }
                        if (want_unpremul_alpha) {
                            const float corr_u = (psi2.x * sc_r + psi2.y * sc_g + psi2.z * sc_b) -
                                                 (sr0 * fg_r + sg0 * fg_g + sb0 * fg_b);
                            if (isfinite(corr_u)) {
                                total_corr += corr_u;
                            }
                        }
                        const float w_obs = (obs_weight_hw != nullptr) ? obs_weight_hw[pixel_idx] : 1.0f;
                        grad_alpha_hw[pixel_idx] += w_obs * total_corr;
                        if constexpr (kBgSeparate) {
                            if (scale_grad_fg_by_obs && obs_weight_hw != nullptr) {
                                fg_r *= w_obs;
                                fg_g *= w_obs;
                                fg_b *= w_obs;
                            }
                        }
                    }
                    grad_rgb[0 * hw + pixel_idx] = fg_r;
                    grad_rgb[1 * hw + pixel_idx] = fg_g;
                    grad_rgb[2 * hw + pixel_idx] = fg_b;

#pragma unroll
                    for (int c = 0; c < C; ++c)
                        st[c * kGradStageStride + lane] = dL1[c];
                    st[C * kGradStageStride + lane] = fx;
                    st[(C + 1) * kGradStageStride + lane] = fz1;
                    key1 = (x0 << 16) | z10;
                    key2 = (x0 << 16) | z20;
                    sk[lane] = key1;
                }
                __syncwarp();
                flush_stage(grad_grid1, target1, run_key1, acc1_0, acc1_1, key1, seg_count);
                __syncwarp();

                if (wi < px1) {
#pragma unroll
                    for (int c = 0; c < C; ++c)
                        st[c * kGradStageStride + lane] = dL2[c];
                    st[C * kGradStageStride + lane] = fx;
                    st[(C + 1) * kGradStageStride + lane] = fz2;
                    sk[lane] = key2;
                }
                __syncwarp();
                flush_stage(grad_grid2, target2, run_key2, acc2_0, acc2_1, key2, seg_count);
                __syncwarp();
            }
            switch_run(grad_grid1, target1, run_key1, acc1_0, acc1_1, -1);
            switch_run(grad_grid2, target2, run_key2, acc2_0, acc2_1, -1);
        }
        __syncthreads();

        for (int i = threadIdx.x; i < nslots; i += blockDim.x) {
            const float v1 = hist_both[i];
            const float v2 = hist_both[nslots + i];
            if (v1 == 0.0f && v2 == 0.0f)
                continue;
            int rest = i;
            const int c = rest % C;
            rest /= C;
            const int zi = rest % L;
            rest /= L;
            const int lx = rest % tile_fx;
            const int ly = rest / tile_fx;
            const int gidx = ((c * L + zi) * H + ymin + ly) * W + xmin + lx;
            if (v1 != 0.0f)
                atomicAdd(grad_grid1 + gidx, v1);
            if (v2 != 0.0f)
                atomicAdd(grad_grid2 + gidx, v2);
        }

        if (grad_gate1_out != nullptr) {
#pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                local_gate1_grad += __shfl_down_sync(0xffffffffu, local_gate1_grad, off);
            if (lane == 0)
                s_gate1_warp[warp] = local_gate1_grad;
            __syncthreads();
            if (threadIdx.x == 0) {
                float total = 0.0f;
#pragma unroll
                for (int wp = 0; wp < kGradWarps; ++wp)
                    total += s_gate1_warp[wp];
                if (total != 0.0f && isfinite(total))
                    atomicAdd(grad_gate1_out, total);
            }
        }
    }

    void launch_bilateral_grid_slice_backward_exposure_chroma_chw_pair(
        const float* grid1, const float* shared_offset1, const float* guidance_map1, float* grad_grid1,
        const float* grid2, const float* shared_offset2, const float* guidance_map2, float* grad_grid2,
        const float* rgb, const float* grad_output, float* grad_rgb,
        const float* aux_grad_in,
        int L, int H, int W, int h, int w,
        cudaStream_t stream,
        const float* gate1_ptr,
        float* grad_gate1_out,
        const float* bg_chw,
        const float* obs_weight_hw,
        float* grad_alpha_hw,
        bool scale_grad_fg_by_obs,
        bool linear_light,
        const float* alpha_hw) {
        LFS_ASSERT_MSG(L > 0 && H > 0 && W > 0 && h > 0 && w > 0 && guidance_map1 != nullptr && guidance_map2 != nullptr,
                       "launch_bilateral_grid_slice_backward_exposure_chroma_chw_pair: invalid dimensions or guidance");
        LFS_ASSERT_MSG(bg_chw == nullptr || grad_alpha_hw != nullptr,
                       "launch_bilateral_grid_slice_backward_exposure_chroma_chw_pair: bg_chw requires grad_alpha_hw");
        LFS_ASSERT_MSG(!scale_grad_fg_by_obs || (bg_chw != nullptr && grad_alpha_hw != nullptr && obs_weight_hw != nullptr),
                       "launch_bilateral_grid_slice_backward_exposure_chroma_chw_pair: scale_grad_fg_by_obs requires bg_chw, grad_alpha_hw, and obs_weight_hw");
        stream = resolve_stream(stream);
        GridGradLaunch gg = grid_grad_launch(9, L, H, W, h, w);
        if (gg.smem * 2u > kGradMaxHistBytes) {
            gg.fx_cap = 0;
            gg.fy_cap = 0;
            gg.smem = 0;
        } else {
            gg.smem *= 2u;
        }
        const bool bg_sep = (bg_chw != nullptr && grad_alpha_hw != nullptr);
        const bool dual = (aux_grad_in != nullptr);
        auto dispatch = [&]<bool kDual, bool kBg, bool kLin>() {
            bilateral_grid_slice_exposure_chroma_gridgrad_pair_kernel<kDual, kBg, kLin>
                <<<gg.blocks, kGradWarps * 32, gg.smem, stream>>>(
                    grid1, shared_offset1, guidance_map1, grad_grid1,
                    grid2, shared_offset2, guidance_map2, grad_grid2,
                    rgb, grad_output, grad_rgb, kDual ? aux_grad_in : nullptr,
                    L, H, W, h, w, gg.fx_cap, gg.fy_cap, gate1_ptr, grad_gate1_out,
                    kBg ? bg_chw : nullptr,
                    obs_weight_hw,
                    grad_alpha_hw,
                    kBg ? scale_grad_fg_by_obs : false,
                    alpha_hw);
        };
        auto dispatch_lin = [&]<bool kLin>() {
            if (dual && bg_sep) {
                dispatch.template operator()<true, true, kLin>();
            } else if (dual) {
                dispatch.template operator()<true, false, kLin>();
            } else if (bg_sep) {
                dispatch.template operator()<false, true, kLin>();
            } else {
                dispatch.template operator()<false, false, kLin>();
            }
        };
        if (linear_light) {
            dispatch_lin.template operator()<true>();
        } else {
            dispatch_lin.template operator()<false>();
        }
        LFS_CUDA_LAUNCH_CHECK(stream, "training.bilateral.slice_backward_exposure_chroma_chw_pair");
    }

    template <bool kDualAux, bool kBgSeparate, bool kLinearLight = false>
    __global__ void bilateral_grid_slice_backward_exposure_chroma_chw_pair_rgb_only_kernel(
        const float* __restrict__ grid1,
        const float* __restrict__ shared_offset1,
        const float* __restrict__ guidance_map1,
        const float* __restrict__ grid2,
        const float* __restrict__ shared_offset2,
        const float* __restrict__ guidance_map2,
        const float* __restrict__ rgb,
        const float* grad_output,
        float* grad_rgb,
        const float* __restrict__ aux_grad_in,
        const int L, const int H, const int W,
        const int h, const int w,
        const float* __restrict__ gate1_ptr,
        const float* __restrict__ bg_chw,
        const float* __restrict__ obs_weight_hw,
        float* __restrict__ grad_alpha_hw,
        const bool scale_grad_fg_by_obs,
        const float* __restrict__ alpha_hw = nullptr) {
        __shared__ float s_off1[9];
        __shared__ float s_off2[9];
        __shared__ float s_gate1;
        const int tid = threadIdx.y * blockDim.x + threadIdx.x;
        if (tid < 9) {
            s_off1[tid] = shared_offset1 ? shared_offset1[tid] : 0.0f;
            s_off2[tid] = shared_offset2 ? shared_offset2[tid] : 0.0f;
        }
        if (tid == 0) {
            const float g = gate1_ptr ? *gate1_ptr : 1.0f;
            s_gate1 = isfinite(g) ? fminf(1.0f, fmaxf(0.0f, g)) : 1.0f;
        }
        __syncthreads();

        const int wi = blockIdx.x * blockDim.x + threadIdx.x;
        const int hi = blockIdx.y * blockDim.y + threadIdx.y;
        if (wi >= w || hi >= h)
            return;

        const int hw = h * w;
        const int pixel_idx = hi * w + wi;
        const float r0 = rgb[0 * hw + pixel_idx];
        const float g0 = rgb[1 * hw + pixel_idx];
        const float b0 = rgb[2 * hw + pixel_idx];
        const float sr_raw = isfinite(r0) ? r0 : 0.5f;
        const float sg_raw = isfinite(g0) ? g0 : 0.5f;
        const float sb_raw = isfinite(b0) ? b0 : 0.5f;
        bool a_active = false;
        float sr0 = sr_raw;
        float sg0 = sg_raw;
        float sb0 = sb_raw;
        if (alpha_hw != nullptr) {
            const float a_raw = alpha_hw[pixel_idx];
            const float a_fin = isfinite(a_raw) ? a_raw : 1.0f;
            a_active = (a_fin > kUnpremulAlphaFloor);
            const float a_eff = a_active ? a_fin : kUnpremulAlphaFloor;
            const float inv_a = 1.0f / a_eff;
            sr0 *= inv_a;
            sg0 *= inv_a;
            sb0 *= inv_a;
        }

        float tot_r = grad_output[0 * hw + pixel_idx];
        float tot_g = grad_output[1 * hw + pixel_idx];
        float tot_b = grad_output[2 * hw + pixel_idx];
        tot_r = isfinite(tot_r) ? tot_r : 0.0f;
        tot_g = isfinite(tot_g) ? tot_g : 0.0f;
        tot_b = isfinite(tot_b) ? tot_b : 0.0f;
        if constexpr (kDualAux) {
            const float ar = aux_grad_in[0 * hw + pixel_idx];
            const float ag = aux_grad_in[1 * hw + pixel_idx];
            const float ab = aux_grad_in[2 * hw + pixel_idx];
            tot_r += isfinite(ar) ? ar : 0.0f;
            tot_g += isfinite(ag) ? ag : 0.0f;
            tot_b += isfinite(ab) ? ab : 0.0f;
        }

        const float x = grid_coord(wi, w, W);
        const float y = grid_coord(hi, h, H);
        const int x0 = floorf(x);
        const int y0 = floorf(y);
        const int x1 = min(x0 + 1, W - 1);
        const int y1 = min(y0 + 1, H - 1);
        const float fx = x - x0;
        const float fy = y - y0;

        const float g1_raw = guidance_map1[pixel_idx];
        const float g1 = isfinite(g1_raw) ? fminf(1.0f, fmaxf(0.0f, g1_raw)) : 0.5f;
        const float z1f = g1 * (L - 1);
        const int z1_fl = floorf(z1f);
        const int z10 = min(max(z1_fl, 0), L - 1);
        const int z11 = min(max(z1_fl + 1, 0), L - 1);
        const float fz1 = z1f - z10;

        float sampled1[9];
        sample_exposure_chroma_grid_bwd(
            grid1, L, H, W, x0, y0, z10, x1, y1, z11, fx, fy, fz1, s_off1, sampled1);
        if (gate1_ptr != nullptr) {
            const float gate1 = s_gate1;
#pragma unroll
            for (int ci = 0; ci < 9; ++ci)
                sampled1[ci] *= gate1;
        }

        float m1r, m1g, m1b;
        apply_sampled_exposure_chroma_bwd<kLinearLight>(sr0, sg0, sb0, sampled1, m1r, m1g, m1b);

        const float g2_raw = guidance_map2[pixel_idx];
        const float g2 = isfinite(g2_raw) ? fminf(1.0f, fmaxf(0.0f, g2_raw)) : 0.5f;
        const float z2f = g2 * (L - 1);
        const int z2_fl = floorf(z2f);
        const int z20 = min(max(z2_fl, 0), L - 1);
        const int z21 = min(max(z2_fl + 1, 0), L - 1);
        const float fz2 = z2f - z20;

        float sampled2[9];
        sample_exposure_chroma_grid_bwd(
            grid2, L, H, W, x0, y0, z20, x1, y1, z21, fx, fy, fz2, s_off2, sampled2);

        const bool want_unpremul_alpha = (grad_alpha_hw != nullptr) && a_active;
        float3 psi2 = make_float3(0.0f, 0.0f, 0.0f);
        const float3 grad_m1 = exposure_chroma_rgb_vjp_only<kLinearLight>(
            m1r, m1g, m1b, sampled2, tot_r, tot_g, tot_b, want_unpremul_alpha ? &psi2 : nullptr);
        const float3 grad_r0 = exposure_chroma_rgb_vjp_only<kLinearLight>(
            sr0, sg0, sb0, sampled1, grad_m1.x, grad_m1.y, grad_m1.z);

        float fg_r = grad_r0.x;
        float fg_g = grad_r0.y;
        float fg_b = grad_r0.z;
        if (kBgSeparate || want_unpremul_alpha) {
            float total_corr = 0.0f;
            if constexpr (kBgSeparate) {
                total_corr += (fg_r - tot_r) * bg_chw[0 * hw + pixel_idx] +
                              (fg_g - tot_g) * bg_chw[1 * hw + pixel_idx] +
                              (fg_b - tot_b) * bg_chw[2 * hw + pixel_idx];
            }
            if (want_unpremul_alpha) {
                const float corr_u = (psi2.x * tot_r + psi2.y * tot_g + psi2.z * tot_b) -
                                     (sr0 * fg_r + sg0 * fg_g + sb0 * fg_b);
                if (isfinite(corr_u)) {
                    total_corr += corr_u;
                }
            }
            const float w_obs = (obs_weight_hw != nullptr) ? obs_weight_hw[pixel_idx] : 1.0f;
            grad_alpha_hw[pixel_idx] += w_obs * total_corr;
            if constexpr (kBgSeparate) {
                if (scale_grad_fg_by_obs && obs_weight_hw != nullptr) {
                    fg_r *= w_obs;
                    fg_g *= w_obs;
                    fg_b *= w_obs;
                }
            }
        }
        grad_rgb[0 * hw + pixel_idx] = fg_r;
        grad_rgb[1 * hw + pixel_idx] = fg_g;
        grad_rgb[2 * hw + pixel_idx] = fg_b;
    }

    void launch_bilateral_grid_slice_backward_exposure_chroma_chw_pair_rgb_only(
        const float* grid1, const float* shared_offset1, const float* guidance_map1,
        const float* grid2, const float* shared_offset2, const float* guidance_map2,
        const float* rgb, const float* grad_output, float* grad_rgb,
        const float* aux_grad_in,
        int L, int H, int W, int h, int w,
        cudaStream_t stream,
        const float* gate1_ptr,
        const float* bg_chw,
        const float* obs_weight_hw,
        float* grad_alpha_hw,
        bool scale_grad_fg_by_obs,
        bool linear_light,
        const float* alpha_hw) {
        LFS_ASSERT_MSG(L > 0 && H > 0 && W > 0 && h > 0 && w > 0 && guidance_map1 != nullptr && guidance_map2 != nullptr,
                       "launch_bilateral_grid_slice_backward_exposure_chroma_chw_pair_rgb_only: invalid dimensions or guidance");
        LFS_ASSERT_MSG(bg_chw == nullptr || grad_alpha_hw != nullptr,
                       "launch_bilateral_grid_slice_backward_exposure_chroma_chw_pair_rgb_only: bg_chw requires grad_alpha_hw");
        LFS_ASSERT_MSG(!scale_grad_fg_by_obs || (bg_chw != nullptr && grad_alpha_hw != nullptr && obs_weight_hw != nullptr),
                       "launch_bilateral_grid_slice_backward_exposure_chroma_chw_pair_rgb_only: scale_grad_fg_by_obs requires bg_chw, grad_alpha_hw, and obs_weight_hw");
        stream = resolve_stream(stream);
        const dim3 block(kBwdThreads, kBwdThreads);
        const dim3 pix_grid((w + kBwdThreads - 1) / kBwdThreads, (h + kBwdThreads - 1) / kBwdThreads);
        const bool bg_sep = (bg_chw != nullptr && grad_alpha_hw != nullptr);
        const bool dual = (aux_grad_in != nullptr);
        auto dispatch = [&]<bool kDual, bool kBg, bool kLin>() {
            bilateral_grid_slice_backward_exposure_chroma_chw_pair_rgb_only_kernel<kDual, kBg, kLin>
                <<<pix_grid, block, 0, stream>>>(
                    grid1, shared_offset1, guidance_map1,
                    grid2, shared_offset2, guidance_map2,
                    rgb, grad_output, grad_rgb, kDual ? aux_grad_in : nullptr,
                    L, H, W, h, w, gate1_ptr,
                    kBg ? bg_chw : nullptr,
                    obs_weight_hw,
                    grad_alpha_hw,
                    kBg ? scale_grad_fg_by_obs : false,
                    alpha_hw);
        };
        auto dispatch_lin = [&]<bool kLin>() {
            if (dual && bg_sep) {
                dispatch.template operator()<true, true, kLin>();
            } else if (dual) {
                dispatch.template operator()<true, false, kLin>();
            } else if (bg_sep) {
                dispatch.template operator()<false, true, kLin>();
            } else {
                dispatch.template operator()<false, false, kLin>();
            }
        };
        if (linear_light) {
            dispatch_lin.template operator()<true>();
        } else {
            dispatch_lin.template operator()<false>();
        }
        LFS_CUDA_LAUNCH_CHECK(stream, "training.bilateral.slice_backward_exposure_chroma_chw_pair_rgb_only");
    }

    __global__ void bilateral_grid_adam_joint8_update_kernel(
        float* __restrict__ grid,
        uint8_t* __restrict__ packed_moments,
        float* __restrict__ moment_bounds,
        float* __restrict__ grad_grid,
        const int num_elements,
        const float lr,
        const float beta1,
        const float beta2,
        const float bias_corr1_rcp,
        const float bias_corr2_sqrt_rcp,
        const float eps,
        const float prev_m_scale,
        const float prev_v_scale,
        const uint32_t sr_seed,
        const bool zero_grad_after) {
        using Codec8 = joint_adam::DeviceCodec<8>;
        constexpr int kWarp = joint_adam::kBlockSizeDevice;
        static_assert(kWarp == 32 && BLOCK_SIZE % kWarp == 0,
                      "bilateral_grid_adam_joint8_update_kernel assumes 32-lane warp blocks");

        const int tid = blockIdx.x * blockDim.x + threadIdx.x;
        const int block_idx = tid >> 5;
        const int lane = tid & 31;
        const int n_blocks = (num_elements - 1) / kWarp + 1;
        if (block_idx >= n_blocks) {
            return;
        }

        const int idx = block_idx * kWarp + lane;
        const bool active = (idx < num_elements);
        const float4 mm = reinterpret_cast<const float4*>(moment_bounds)[block_idx];
        const auto ds = Codec8::make_decode_scale(mm);

        float u_new = 0.0f;
        float ls_new = 0.0f;
        if (active) {
            const float g = grad_grid[idx];
            if (zero_grad_after && g != 0.0f) {
                grad_grid[idx] = 0.0f;
            }
            const float2 mv = Codec8::decode_g1g2_scaled(packed_moments, static_cast<int64_t>(idx), ds);
            float m = mv.x * prev_m_scale;
            float v = mv.y * prev_v_scale;
            m = beta1 * m + (1.0f - beta1) * g;
            v = beta2 * v + (1.0f - beta2) * g * g;

            const float sqrt_v = (v > 0.0f) ? sqrtf(v) : 0.0f;
            const float m_hat = m * bias_corr1_rcp;
            const float v_hat_sqrt = sqrt_v * bias_corr2_sqrt_rcp;
            grid[idx] -= lr * m_hat / (v_hat_sqrt + eps);

            const float2 us = Codec8::g1g2_to_us_with_sqrt(m, sqrt_v);
            u_new = us.x;
            ls_new = us.y;
        }

        // Exclude non-finite lanes (and exact zero lanes when Codec8 reserves s_q=0) from
        // warp bounds so inactive zeros never widen nonzero [smin, smax] / [umin, umax].
        const bool nonzero_s = !Codec8::kReserveZeroCode || (ls_new > 0.0f);
        const bool valid_u = active && isfinite(u_new) && nonzero_s;
        const bool valid_s = active && isfinite(ls_new) && nonzero_s;
        float umin = valid_u ? u_new : FLT_MAX;
        float umax = valid_u ? u_new : -FLT_MAX;
        float smin = valid_s ? ls_new : FLT_MAX;
        float smax = valid_s ? ls_new : -FLT_MAX;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            umin = fminf(umin, __shfl_xor_sync(0xffffffffu, umin, off));
            umax = fmaxf(umax, __shfl_xor_sync(0xffffffffu, umax, off));
            smin = fminf(smin, __shfl_xor_sync(0xffffffffu, smin, off));
            smax = fmaxf(smax, __shfl_xor_sync(0xffffffffu, smax, off));
        }

        if (!(umin <= umax) || !isfinite(umin) || !isfinite(umax) || !isfinite(umax - umin)) {
            umin = 0.0f;
            umax = 0.0f;
        }
        if (!(smin <= smax) || !isfinite(smin) || !isfinite(smax) || !isfinite(smax - smin)) {
            smin = 0.0f;
            smax = 0.0f;
        }

        if (lane == 0) {
            reinterpret_cast<float4*>(moment_bounds)[block_idx] = make_float4(umin, umax, smin, smax);
        }
        if (active) {
            const float u_safe = (active && isfinite(u_new)) ? u_new : umin;
            const float ls_safe = (active && isfinite(ls_new)) ? ls_new : 0.0f;
            const float q_inv_u = Codec8::kQMax / fmaxf(umax - umin, joint_adam::kEpsDevice);
            const float q_inv_s = Codec8::kSQMax / fmaxf(smax - smin, joint_adam::kEpsDevice);
            Codec8::encode_us_sr_scaled(
                packed_moments, static_cast<int64_t>(idx),
                u_safe, ls_safe, umin, smin, q_inv_u, q_inv_s, sr_seed);
        }
    }

    void launch_bilateral_grid_adam_joint8_update(
        float* grid,
        uint8_t* packed_moments,
        float* moment_bounds,
        float* grad_grid,
        int num_elements,
        float lr,
        float beta1,
        float beta2,
        float bias_corr1_rcp,
        float bias_corr2_sqrt_rcp,
        float eps,
        float prev_m_scale,
        float prev_v_scale,
        uint32_t sr_seed,
        cudaStream_t stream,
        bool zero_grad_after) {
        if (num_elements <= 0) {
            return;
        }
        stream = resolve_stream(stream);
        constexpr int kWarp = joint_adam::kBlockSizeDevice;
        static_assert(kWarp == 32 && BLOCK_SIZE % kWarp == 0,
                      "launch_bilateral_grid_adam_joint8_update assumes 32-lane warp blocks");
        constexpr int kWarpsPerBlock = BLOCK_SIZE / kWarp;
        const int n_blocks = (num_elements - 1) / kWarp + 1;
        const int grid_blocks = (n_blocks - 1) / kWarpsPerBlock + 1;
        bilateral_grid_adam_joint8_update_kernel<<<grid_blocks, BLOCK_SIZE, 0, stream>>>(
            grid, packed_moments, moment_bounds, grad_grid, num_elements,
            lr, beta1, beta2, bias_corr1_rcp, bias_corr2_sqrt_rcp, eps,
            prev_m_scale, prev_v_scale, sr_seed, zero_grad_after);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.bilateral.adam_joint8_update");
    }

    __global__ void bilateral_grid_project_mean_kernel(
        float* __restrict__ grids,
        const float* __restrict__ mean,
        const float* __restrict__ identity,
        const int N, const int C, const int spatial, const int per_image) {

        const int idx = blockIdx.x * blockDim.x + threadIdx.x;
        const int total = N * C * spatial;
        if (idx >= total)
            return;

        int tmp = idx;
        tmp /= spatial;
        const int ci = tmp % C;
        tmp /= C;
        const int ni = tmp;
        const float m = per_image ? mean[ni * C + ci] : mean[ci];
        grids[idx] += identity[ci] - m;
    }

    void launch_bilateral_grid_project_mean(
        float* grids, const float* mean, const float* identity,
        int N, int C, int L, int H, int W, int per_image,
        cudaStream_t stream) {
        assert(N > 0 && C > 0 && L > 0 && H > 0 && W > 0);
        stream = resolve_stream(stream);
        const int spatial = L * H * W;
        const int total = N * C * spatial;
        const int blocks = (total + BLOCK_SIZE - 1) / BLOCK_SIZE;
        bilateral_grid_project_mean_kernel<<<blocks, BLOCK_SIZE, 0, stream>>>(
            grids, mean, identity, N, C, spatial, per_image);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.bilateral.project_mean");
    }

    __global__ void bilateral_grid_update_shared_offset_kernel(
        float* __restrict__ channel_sum,
        float* __restrict__ shared_offset,
        const float* __restrict__ identity,
        const float* __restrict__ mean_old,
        const float* __restrict__ mean_new,
        const int C, const float spatial, const float inv_n_spatial) {
        const int c = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
        if (c >= C)
            return;
        channel_sum[c] += (mean_new[c] - mean_old[c]) * spatial;
        shared_offset[c] = identity[c] - channel_sum[c] * inv_n_spatial;
    }

    __global__ void bilateral_grid_anchor_band_mean_kernel(
        float* __restrict__ grid,
        const float* __restrict__ identity,
        const int L, const int HW, const int z_lo, const int z_hi) {
        const int ci = static_cast<int>(blockIdx.x);
        const int tid = static_cast<int>(threadIdx.x);
        float* const chan = grid + static_cast<size_t>(ci) * static_cast<size_t>(L) * static_cast<size_t>(HW);
        const int band_start = z_lo * HW;
        const int band_count = (z_hi - z_lo) * HW;

        float sum = 0.0f;
        for (int i = tid; i < band_count; i += BLOCK_SIZE) {
            sum += chan[band_start + i];
        }
        __shared__ float warp_sums[BLOCK_SIZE / 32];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            sum += __shfl_down_sync(0xffffffffu, sum, off);
        }
        if ((tid & 31) == 0) {
            warp_sums[tid >> 5] = sum;
        }
        __syncthreads();
        __shared__ float s_shift;
        if (tid < 32) {
            float v = (tid < (BLOCK_SIZE / 32)) ? warp_sums[tid] : 0.0f;
#pragma unroll
            for (int off = (BLOCK_SIZE / 64); off > 0; off >>= 1) {
                v += __shfl_down_sync(0xffffffffu, v, off);
            }
            if (tid == 0) {
                const float mean = band_count > 0 ? (v / static_cast<float>(band_count)) : 0.0f;
                s_shift = identity[ci] - mean;
            }
        }
        __syncthreads();
        const float shift = s_shift;
        const int spatial = L * HW;
        for (int i = tid; i < spatial; i += BLOCK_SIZE) {
            chan[i] += shift;
        }
    }

    void launch_bilateral_grid_anchor_band_mean(
        float* grid, const float* identity,
        int C, int L, int H, int W, int z_lo, int z_hi,
        cudaStream_t stream) {
        assert(C > 0 && L > 0 && H > 0 && W > 0 && z_lo >= 0 && z_hi > z_lo && z_hi <= L);
        stream = resolve_stream(stream);
        bilateral_grid_anchor_band_mean_kernel<<<C, BLOCK_SIZE, 0, stream>>>(
            grid, identity, L, H * W, z_lo, z_hi);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.bilateral.anchor_band_mean");
    }

    template <bool kPrevLinearLight>
    __global__ void bilateral_grid_accumulate_cell_support_kernel(
        float* __restrict__ support_lhw,
        const float* __restrict__ rgb_chw,
        const float* __restrict__ guidance_hw,
        const float* __restrict__ alpha_hw,
        const float* __restrict__ grad_output_chw,
        const float* __restrict__ mask_f32_hw,
        const unsigned char* __restrict__ mask_u8_hw,
        const bool mask_segment_and_ignore,
        const bool mask_ignore,
        const float* __restrict__ prev_grid,
        const float* __restrict__ prev_shared_offset,
        const float* __restrict__ prev_guidance_hw,
        const float* __restrict__ prev_gate_ptr,
        const int L, const int H, const int W,
        const int h, const int w,
        const int step, const int sw, const int sh) {
        const int s_idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
        if (s_idx >= sw * sh)
            return;
        const int sy = s_idx / sw;
        const int sx = s_idx % sw;
        const int hi = min(sy * step + (step >> 1), h - 1);
        const int wi = min(sx * step + (step >> 1), w - 1);
        const int idx = hi * w + wi;
        const int hw = h * w;

        // Exclude masked-out / unsupervised pixels (0 Ignore, 128 Sky, 176 Exterior, corner wedges)
        // so zero_dc_per_image P^T never injects drift gradients into masked-out grid cells.
        if (grad_output_chw != nullptr) {
            const float gr = grad_output_chw[0 * hw + idx];
            const float gg = grad_output_chw[1 * hw + idx];
            const float gb = grad_output_chw[2 * hw + idx];
            if ((gr == 0.0f && gg == 0.0f && gb == 0.0f) ||
                !isfinite(gr) || !isfinite(gg) || !isfinite(gb)) {
                return;
            }
        }
        if (mask_f32_hw != nullptr || mask_u8_hw != nullptr) {
            if (mask_segment_and_ignore) {
                const bool keep = mask_f32_hw != nullptr
                                      ? (isfinite(mask_f32_hw[idx]) && mask_f32_hw[idx] > kMaskInBoxKeepMin)
                                      : (mask_u8_hw[idx] > kMaskInBoxKeepByteMin);
                if (!keep)
                    return;
            } else if (mask_ignore) {
                const bool keep = mask_f32_hw != nullptr
                                      ? (isfinite(mask_f32_hw[idx]) && mask_f32_hw[idx] > 0.5f)
                                      : (mask_u8_hw[idx] > 127u);
                if (!keep)
                    return;
            }
        }

        float alpha = 1.0f;
        if (alpha_hw != nullptr) {
            alpha = alpha_hw[idx];
            if (!isfinite(alpha) || alpha < 0.10f)
                return;
            alpha = fminf(1.0f, alpha);
        }

        const float ir = rgb_chw[0 * hw + idx];
        const float ig = rgb_chw[1 * hw + idx];
        const float ib = rgb_chw[2 * hw + idx];
        if (!isfinite(ir) || !isfinite(ig) || !isfinite(ib))
            return;

        const float inv_a = (alpha_hw != nullptr) ? (1.0f / fmaxf(alpha, kUnpremulAlphaFloor)) : 1.0f;
        float sr = fminf(1.5f, fmaxf(0.0f, ir * inv_a));
        float sg = fminf(1.5f, fmaxf(0.0f, ig * inv_a));
        float sb = fminf(1.5f, fmaxf(0.0f, ib * inv_a));

        const float x = (w > 1) ? (static_cast<float>(wi) / static_cast<float>(w - 1) * static_cast<float>(W - 1)) : 0.0f;
        const float y = (h > 1) ? (static_cast<float>(hi) / static_cast<float>(h - 1) * static_cast<float>(H - 1)) : 0.0f;
        const int x0 = static_cast<int>(floorf(x));
        const int y0 = static_cast<int>(floorf(y));
        const int x1 = min(x0 + 1, W - 1);
        const int y1 = min(y0 + 1, H - 1);
        const float fx = x - static_cast<float>(x0);
        const float fy = y - static_cast<float>(y0);

        if (prev_grid != nullptr) {
            float g1 = 0.5f;
            if (prev_guidance_hw != nullptr) {
                const float gv = prev_guidance_hw[idx];
                g1 = isfinite(gv) ? fminf(1.0f, fmaxf(0.0f, gv)) : 0.5f;
            } else {
                g1 = fminf(1.0f, fmaxf(0.0f, 0.299f * ir + 0.587f * ig + 0.114f * ib));
            }
            const float z1f = g1 * static_cast<float>(L - 1);
            const int z1_fl = static_cast<int>(floorf(z1f));
            const int z10 = min(max(z1_fl, 0), L - 1);
            const int z11 = min(max(z1_fl + 1, 0), L - 1);
            const float fz1 = z1f - static_cast<float>(z10);
            float sampled1[9];
            sample_exposure_chroma_grid_bwd(
                prev_grid, L, H, W, x0, y0, z10, x1, y1, z11, fx, fy, fz1,
                prev_shared_offset, sampled1);
            if (prev_gate_ptr != nullptr) {
                const float graw = *prev_gate_ptr;
                const float gate = isfinite(graw) ? fminf(1.0f, fmaxf(0.0f, graw)) : 1.0f;
#pragma unroll
                for (int ci = 0; ci < 9; ++ci)
                    sampled1[ci] *= gate;
            }
            float m1r = 0.0f, m1g = 0.0f, m1b = 0.0f;
            apply_sampled_exposure_chroma_bwd<kPrevLinearLight>(sr, sg, sb, sampled1, m1r, m1g, m1b);
            sr = fminf(1.5f, fmaxf(0.0f, m1r));
            sg = fminf(1.5f, fmaxf(0.0f, m1g));
            sb = fminf(1.5f, fmaxf(0.0f, m1b));
        }

        const float y_fg = 0.2126f * sr + 0.7152f * sg + 0.0722f * sb;
        // Gauss-Newton sRGB L2 sensitivity weight ||d(PPISP)/d(ev)||_2^2 ~ alpha^2 * (min(Y_srgb, 0.5)^2 + eps^2):
        // orthogonalizes BilateralGrid against PPISP frame exposure/color on well-lit foreground
        // surfaces while keeping tiny-radiance dark tunnel mouths (~0.01) decoupled from wall DC
        // and preventing a small bleached/glare patch from dominating the zero-DC pivot.
        const float y_w = fminf(y_fg, 0.50f);
        const float omega = (alpha * alpha) * (y_w * y_w + 0.03f * 0.03f);
        if (!(omega > 0.0f))
            return;

        float guidance = 0.5f;
        if (guidance_hw != nullptr) {
            const float g = guidance_hw[idx];
            guidance = isfinite(g) ? fminf(1.0f, fmaxf(0.0f, g)) : 0.5f;
        } else {
            guidance = fminf(1.0f, fmaxf(0.0f, (0.299f * sr + 0.587f * sg + 0.114f * sb) * alpha));
        }
        const float z = guidance * static_cast<float>(L - 1);

        const int z_fl = static_cast<int>(floorf(z));
        const int z0 = min(max(z_fl, 0), L - 1);
        const int z1 = min(max(z_fl + 1, 0), L - 1);
        const float fz = z - static_cast<float>(z0);
        const float omx = 1.0f - fx;
        const float omy = 1.0f - fy;
        const float omz = 1.0f - fz;

        const float ws[8] = {
            omx * omy * omz * omega, fx * omy * omz * omega,
            omx * fy * omz * omega,  fx * fy * omz * omega,
            omx * omy * fz * omega,  fx * omy * fz * omega,
            omx * fy * fz * omega,   fx * fy * fz * omega};
        const int cidx[8] = {
            (z0 * H + y0) * W + x0, (z0 * H + y0) * W + x1,
            (z0 * H + y1) * W + x0, (z0 * H + y1) * W + x1,
            (z1 * H + y0) * W + x0, (z1 * H + y0) * W + x1,
            (z1 * H + y1) * W + x0, (z1 * H + y1) * W + x1};
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float wk = ws[k];
            if (wk > 0.0f) {
                atomicAdd(&support_lhw[cidx[k]], wk);
            }
        }
    }

    template <bool kIsGrad>
    __global__ void bilateral_grid_project_support_zero_dc_kernel(
        float* __restrict__ buf,
        const float* __restrict__ support_lhw,
        const float* __restrict__ identity,
        const int spatial,
        const float* __restrict__ ref_grid,
        const bool linear_light_ch0) {
        const int ci = static_cast<int>(blockIdx.x);
        const int tid = static_cast<int>(threadIdx.x);
        float* const chan = buf + static_cast<size_t>(ci) * static_cast<size_t>(spatial);

        float local_max = 0.0f;
        for (int i = tid; i < spatial; i += BLOCK_SIZE) {
            const float a = support_lhw[i];
            if (isfinite(a) && a > local_max)
                local_max = a;
        }
        __shared__ float warp_red[BLOCK_SIZE / 32];
        __shared__ float warp_den[BLOCK_SIZE / 32];
        __shared__ float s_max_a;
        __shared__ float s_coeff;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            local_max = fmaxf(local_max, __shfl_down_sync(0xffffffffu, local_max, off));
        }
        if ((tid & 31) == 0) {
            warp_red[tid >> 5] = local_max;
        }
        __syncthreads();
        if (tid < 32) {
            float v = (tid < (BLOCK_SIZE / 32)) ? warp_red[tid] : 0.0f;
#pragma unroll
            for (int off = (BLOCK_SIZE / 64); off > 0; off >>= 1) {
                v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, off));
            }
            if (tid == 0) {
                s_max_a = v;
            }
        }
        __syncthreads();
        const float max_a = s_max_a;
        if (!(max_a > 1.0e-10f))
            return;

        const float tau = 0.02f * max_a;
        const bool use_unit_srgb_gain = linear_light_ch0 && (ci == 0);
        constexpr float kInvSrgbGamma = 1.0f / 2.2f;

        if constexpr (!kIsGrad) {
            if (use_unit_srgb_gain) {
                // Unit support-weighted effective sRGB gain manifold for linear-light ch0:
                //   sum_{a_i > 0} a_i * (2^{(g_i - delta * chi_i) / 2.2} - 1) = 0.
                // Start from the closed-form chi == 1 solution delta_0 = 2.2 * log2(sum(a_i * 2^{g_i/2.2}) / sum(a_i))
                // so large negative EVs (-3.5..-4.0 EV) converge to machine precision within 3 Newton steps.
                constexpr float kSlopeScale = 0.6931471805599453f * kInvSrgbGamma;
                float sum_ag = 0.0f;
                float sum_a = 0.0f;
                for (int i = tid; i < spatial; i += BLOCK_SIZE) {
                    const float a_raw = support_lhw[i];
                    if (isfinite(a_raw) && a_raw > 0.0f) {
                        const float g_raw = chan[i];
                        const float g = isfinite(g_raw) ? fminf(fmaxf(g_raw, -10.0f), 10.0f) : 0.0f;
                        sum_ag += a_raw * exp2f(g * kInvSrgbGamma);
                        sum_a += a_raw;
                    }
                }
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    sum_ag += __shfl_down_sync(0xffffffffu, sum_ag, off);
                    sum_a += __shfl_down_sync(0xffffffffu, sum_a, off);
                }
                if ((tid & 31) == 0) {
                    warp_red[tid >> 5] = sum_ag;
                    warp_den[tid >> 5] = sum_a;
                }
                __syncthreads();
                if (tid < 32) {
                    float vag = (tid < (BLOCK_SIZE / 32)) ? warp_red[tid] : 0.0f;
                    float va = (tid < (BLOCK_SIZE / 32)) ? warp_den[tid] : 0.0f;
#pragma unroll
                    for (int off = (BLOCK_SIZE / 64); off > 0; off >>= 1) {
                        vag += __shfl_down_sync(0xffffffffu, vag, off);
                        va += __shfl_down_sync(0xffffffffu, va, off);
                    }
                    if (tid == 0) {
                        const float ratio = (va > 1.0e-12f && vag > 1.0e-12f && isfinite(vag) && isfinite(va))
                                                ? (vag / va)
                                                : 1.0f;
                        s_coeff = fminf(fmaxf(2.2f * log2f(ratio), -10.0f), 10.0f);
                    }
                }
                __syncthreads();
                float delta = s_coeff;
#pragma unroll
                for (int it = 0; it < 3; ++it) {
                    float f_val = 0.0f;
                    float df_neg = 0.0f;
                    for (int i = tid; i < spatial; i += BLOCK_SIZE) {
                        const float a_raw = support_lhw[i];
                        if (isfinite(a_raw) && a_raw > 0.0f) {
                            const float chi = a_raw / (a_raw + tau);
                            const float g_raw = chan[i];
                            const float g = isfinite(g_raw) ? g_raw : 0.0f;
                            const float g_shifted = fminf(fmaxf(g - delta * chi, -10.0f), 10.0f);
                            const float gain = exp2f(g_shifted * kInvSrgbGamma);
                            f_val += a_raw * (gain - 1.0f);
                            df_neg += (kSlopeScale * a_raw * chi) * gain;
                        }
                    }
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        f_val += __shfl_down_sync(0xffffffffu, f_val, off);
                        df_neg += __shfl_down_sync(0xffffffffu, df_neg, off);
                    }
                    if ((tid & 31) == 0) {
                        warp_red[tid >> 5] = f_val;
                        warp_den[tid >> 5] = df_neg;
                    }
                    __syncthreads();
                    if (tid < 32) {
                        float vf = (tid < (BLOCK_SIZE / 32)) ? warp_red[tid] : 0.0f;
                        float vd = (tid < (BLOCK_SIZE / 32)) ? warp_den[tid] : 0.0f;
#pragma unroll
                        for (int off = (BLOCK_SIZE / 64); off > 0; off >>= 1) {
                            vf += __shfl_down_sync(0xffffffffu, vf, off);
                            vd += __shfl_down_sync(0xffffffffu, vd, off);
                        }
                        if (tid == 0) {
                            const float step_d = (vd > 1.0e-12f && isfinite(vf) && isfinite(vd)) ? (vf / vd) : 0.0f;
                            s_coeff = fminf(fmaxf(delta + step_d, -10.0f), 10.0f);
                        }
                    }
                    __syncthreads();
                    delta = s_coeff;
                }
                if (delta == 0.0f)
                    return;
                for (int i = tid; i < spatial; i += BLOCK_SIZE) {
                    const float a_raw = support_lhw[i];
                    if (isfinite(a_raw) && a_raw > 0.0f) {
                        const float chi = a_raw / (a_raw + tau);
                        chan[i] -= delta * chi;
                    }
                }
                return;
            }
        }

        const float id_val = (!kIsGrad && identity != nullptr) ? identity[ci] : 0.0f;
        float num = 0.0f;
        float den = 0.0f;
        for (int i = tid; i < spatial; i += BLOCK_SIZE) {
            const float a_raw = support_lhw[i];
            const float a = (isfinite(a_raw) && a_raw > 0.0f) ? a_raw : 0.0f;
            if (a > 0.0f) {
                const float chi = a / (a + tau);
                float a_eff = a;
                if constexpr (kIsGrad) {
                    if (use_unit_srgb_gain && ref_grid != nullptr) {
                        const float g_ref = ref_grid[i];
                        const float g_clamped = isfinite(g_ref) ? fminf(fmaxf(g_ref, -8.0f), 8.0f) : 0.0f;
                        a_eff = a * exp2f(g_clamped * kInvSrgbGamma);
                    }
                }
                const float val = chan[i];
                if (isfinite(val)) {
                    if constexpr (kIsGrad) {
                        // Adjoint P^T: u <- u - ((chi^T u) / (a_eff^T chi)) * a_eff (zero write when a == 0).
                        num += chi * val;
                    } else {
                        // Projector P: g <- g - ((a^T (g - id)) / (a^T chi)) * chi (zero write when chi == 0).
                        num += a_eff * (val - id_val);
                    }
                    den += a_eff * chi;
                }
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            num += __shfl_down_sync(0xffffffffu, num, off);
            den += __shfl_down_sync(0xffffffffu, den, off);
        }
        if ((tid & 31) == 0) {
            warp_red[tid >> 5] = num;
            warp_den[tid >> 5] = den;
        }
        __syncthreads();
        if (tid < 32) {
            float vn = (tid < (BLOCK_SIZE / 32)) ? warp_red[tid] : 0.0f;
            float vd = (tid < (BLOCK_SIZE / 32)) ? warp_den[tid] : 0.0f;
#pragma unroll
            for (int off = (BLOCK_SIZE / 64); off > 0; off >>= 1) {
                vn += __shfl_down_sync(0xffffffffu, vn, off);
                vd += __shfl_down_sync(0xffffffffu, vd, off);
            }
            if (tid == 0) {
                s_coeff = (vd > 1.0e-12f && isfinite(vn) && isfinite(vd)) ? (vn / vd) : 0.0f;
            }
        }
        __syncthreads();
        const float coeff = s_coeff;
        if (coeff == 0.0f)
            return;
        for (int i = tid; i < spatial; i += BLOCK_SIZE) {
            const float a_raw = support_lhw[i];
            if (isfinite(a_raw) && a_raw > 0.0f) {
                if constexpr (kIsGrad) {
                    float a_eff = a_raw;
                    if (use_unit_srgb_gain && ref_grid != nullptr) {
                        const float g_ref = ref_grid[i];
                        const float g_clamped = isfinite(g_ref) ? fminf(fmaxf(g_ref, -8.0f), 8.0f) : 0.0f;
                        a_eff = a_raw * exp2f(g_clamped * kInvSrgbGamma);
                    }
                    chan[i] -= coeff * a_eff;
                } else {
                    const float chi = a_raw / (a_raw + tau);
                    chan[i] -= coeff * chi;
                }
            }
        }
    }

    void launch_bilateral_grid_accumulate_cell_support(
        float* support_lhw,
        const float* rgb_chw,
        const float* guidance_hw,
        const float* alpha_hw,
        const int L, const int H, const int W,
        const int h, const int w,
        cudaStream_t stream,
        const float* grad_output_chw,
        const float* mask_f32_hw,
        const unsigned char* mask_u8_hw,
        const bool mask_segment_and_ignore,
        const bool mask_ignore,
        const float* prev_grid,
        const float* prev_shared_offset,
        const float* prev_guidance_hw,
        const float* prev_gate_ptr,
        const bool prev_linear_light) {
        assert(support_lhw != nullptr && rgb_chw != nullptr);
        assert(L > 0 && H > 0 && W > 0 && h > 0 && w > 0);
        stream = resolve_stream(stream);
        const int spatial = L * H * W;
        LFS_CUDA_CHECK(cudaMemsetAsync(support_lhw, 0, static_cast<size_t>(spatial) * sizeof(float), stream));
        const int step = std::clamp(std::min(h, w) / 256, 1, 4);
        const int sw = (w + step - 1) / step;
        const int sh = (h + step - 1) / step;
        const int total = sw * sh;
        const int blocks = (total + BLOCK_SIZE - 1) / BLOCK_SIZE;
        if (prev_linear_light) {
            bilateral_grid_accumulate_cell_support_kernel<true><<<blocks, BLOCK_SIZE, 0, stream>>>(
                support_lhw, rgb_chw, guidance_hw, alpha_hw, grad_output_chw,
                mask_f32_hw, mask_u8_hw, mask_segment_and_ignore, mask_ignore,
                prev_grid, prev_shared_offset, prev_guidance_hw, prev_gate_ptr,
                L, H, W, h, w, step, sw, sh);
        } else {
            bilateral_grid_accumulate_cell_support_kernel<false><<<blocks, BLOCK_SIZE, 0, stream>>>(
                support_lhw, rgb_chw, guidance_hw, alpha_hw, grad_output_chw,
                mask_f32_hw, mask_u8_hw, mask_segment_and_ignore, mask_ignore,
                prev_grid, prev_shared_offset, prev_guidance_hw, prev_gate_ptr,
                L, H, W, h, w, step, sw, sh);
        }
        LFS_CUDA_LAUNCH_CHECK(stream, "training.bilateral.accumulate_cell_support");
    }

    void launch_bilateral_grid_project_support_zero_dc_grad(
        float* grad_grid,
        const float* support_lhw,
        const int C, const int L, const int H, const int W,
        cudaStream_t stream,
        const float* ref_grid,
        const bool linear_light_ch0) {
        assert(grad_grid != nullptr && support_lhw != nullptr);
        assert(C > 0 && L > 0 && H > 0 && W > 0);
        stream = resolve_stream(stream);
        bilateral_grid_project_support_zero_dc_kernel<true><<<C, BLOCK_SIZE, 0, stream>>>(
            grad_grid, support_lhw, nullptr, L * H * W, ref_grid, linear_light_ch0);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.bilateral.project_support_zero_dc_grad");
    }

    void launch_bilateral_grid_project_support_zero_dc(
        float* grid,
        const float* support_lhw,
        const float* identity,
        const int C, const int L, const int H, const int W,
        cudaStream_t stream,
        const bool linear_light_ch0) {
        assert(grid != nullptr && support_lhw != nullptr);
        assert(C > 0 && L > 0 && H > 0 && W > 0);
        stream = resolve_stream(stream);
        bilateral_grid_project_support_zero_dc_kernel<false><<<C, BLOCK_SIZE, 0, stream>>>(
            grid, support_lhw, identity, L * H * W, nullptr, linear_light_ch0);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.bilateral.project_support_zero_dc");
    }

    void launch_bilateral_grid_update_shared_offset(
        float* channel_sum, float* shared_offset,
        const float* identity, const float* mean_old, const float* mean_new,
        int C, float spatial, float inv_n_spatial,
        cudaStream_t stream) {
        assert(C > 0);
        stream = resolve_stream(stream);
        const int blocks = (C + BLOCK_SIZE - 1) / BLOCK_SIZE;
        bilateral_grid_update_shared_offset_kernel<<<blocks, BLOCK_SIZE, 0, stream>>>(
            channel_sum, shared_offset, identity, mean_old, mean_new, C, spatial, inv_n_spatial);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.bilateral.update_shared_offset");
    }

} // namespace geosun::splat::training::kernels
