/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "background_sh.hpp"

#include "background_sh_math.hpp"
#include "core/assert.hpp"
#include "core/cuda_error.hpp"
#include "kernel_stream.hpp"
#include "lfs/core/warp_reduce.cuh"
#include "mask_preprocess.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iterator>

namespace lfs::training::kernels {
    namespace {

        namespace sky = lfs::training::background_sh;

        constexpr int kThreads = 256;
        constexpr int kWarps = kThreads / 32;
        constexpr int kMaxForwardBlocks = 65535;
        // Enough blocks to fill the GPU while each adds its sums once per coefficient.
        constexpr int kMaxBackwardBlocks = 512;

        __device__ __forceinline__ float kept_share(const BackgroundShMask& mask, const size_t idx) {
            if (mask.mask_f32 != nullptr) {
                const float value = mask.mask_f32[idx];
                if (mask.segment_and_ignore)
                    return value > kMaskKeepMin ? 1.0f : 0.0f;
                return fminf(fmaxf(value, 0.0f), 1.0f);
            }
            if (mask.mask_u8 != nullptr) {
                const uint8_t value = mask.mask_u8[idx];
                return (mask.segment_and_ignore ? value > 250 : value != 0) ? 1.0f : 0.0f;
            }
            return 0.0f;
        }

        enum class SegmentIgnoreBand : uint8_t {
            Ignore = 0,
            Sky = 1,
            Keep = 2,
        };

        __device__ __forceinline__ SegmentIgnoreBand classify_segment_and_ignore(
            const BackgroundShMask& mask, const size_t idx) {
            if (mask.mask_u8 != nullptr) {
                const uint8_t value = mask.mask_u8[idx];
                if (value > 250)
                    return SegmentIgnoreBand::Keep;
                if (value >= 128)
                    return SegmentIgnoreBand::Sky;
                return SegmentIgnoreBand::Ignore;
            }
            if (mask.mask_f32 != nullptr) {
                const float value = mask.mask_f32[idx];
                if (value > kMaskKeepMin)
                    return SegmentIgnoreBand::Keep;
                if (value >= kMaskSegmentMin)
                    return SegmentIgnoreBand::Sky;
                return SegmentIgnoreBand::Ignore;
            }
            return SegmentIgnoreBand::Ignore;
        }

        __device__ __forceinline__ bool is_sky_pixel(const BackgroundShMask& mask, const size_t idx) {
            if (mask.segment_and_ignore)
                return classify_segment_and_ignore(mask, idx) == SegmentIgnoreBand::Sky;
            return kept_share(mask, idx) < 0.5f;
        }

        __device__ __forceinline__ bool has_nearby_sky(
            const BackgroundShMask& mask,
            const int width,
            const int height,
            const size_t idx,
            const int radius) {
            if (radius <= 0 || width <= 0 || height <= 0)
                return false;
            const int x = static_cast<int>(idx % static_cast<size_t>(width));
            const int y = static_cast<int>(idx / static_cast<size_t>(width));
            const int y0 = max(0, y - radius);
            const int y1 = min(height - 1, y + radius);
            const int x0 = max(0, x - radius);
            const int x1 = min(width - 1, x + radius);
            const int r2 = radius * radius;
            const size_t w = static_cast<size_t>(width);
            for (int ny = y0; ny <= y1; ++ny) {
                const int dy = ny - y;
                const size_t row = static_cast<size_t>(ny) * w;
                for (int nx = x0; nx <= x1; ++nx) {
                    const int dx = nx - x;
                    if (dx * dx + dy * dy <= r2 && is_sky_pixel(mask, row + static_cast<size_t>(nx)))
                        return true;
                }
            }
            return false;
        }

        // Unit world direction of the ray through pixel idx.
        // Returns false when distorted unprojection failed to converge (out-of-FOV corner).
        __device__ __forceinline__ bool pixel_unit_world_dir(const BackgroundShCamera& camera, const float* w2c,
                                                             const size_t idx, float* unit_world_dir) {
            const size_t w = static_cast<size_t>(camera.width);
            const int x = static_cast<int>(idx % w);
            const int y = static_cast<int>(idx / w);
            float cam[3];
            sky::CameraDistortion<float> dist{};
            if (camera.has_distortion) {
                dist.has_distortion = true;
                for (int i = 0; i < 6; ++i)
                    dist.radial[i] = camera.radial[i];
                for (int i = 0; i < 4; ++i)
                    dist.tangential[i] = camera.tangential[i];
            }
            bool ray_valid = true;
            sky::camera_ray<float>(camera.model, x, y, camera.width, camera.height,
                                   camera.fx, camera.fy, camera.cx, camera.cy, dist, cam, &ray_valid);
            if (camera.has_rolling_shutter) {
                const float extent = static_cast<float>(camera.rolling_shutter_rows ? camera.height : camera.width);
                const float coord = static_cast<float>(camera.rolling_shutter_rows ? y : x);
                const float s = (coord + 0.5f) / fmaxf(extent, 1.0f) - 0.5f;
                sky::apply_rolling_shutter_ray<float>(camera.rolling_shutter_rot, s, cam);
            }
            float world[3];
            sky::world_direction<float>(w2c, cam, world);
            const float inv = rsqrtf(fmaxf(world[0] * world[0] + world[1] * world[1] + world[2] * world[2], 1e-20f));
            unit_world_dir[0] = world[0] * inv;
            unit_world_dir[1] = world[1] * inv;
            unit_world_dir[2] = world[2] * inv;
            return ray_valid;
        }

        // Unit world direction of the ray through pixel idx and the basis there.
        // Returns false when distorted unprojection failed to converge (out-of-FOV corner).
        template <int Degree>
        __device__ __forceinline__ bool pixel_basis_and_dir(const BackgroundShCamera& camera, const float* w2c,
                                                            const size_t idx, float* basis, float* unit_world_dir) {
            const bool ray_valid = pixel_unit_world_dir(camera, w2c, idx, unit_world_dir);
            sky::eval_basis<Degree, float>(unit_world_dir[0], unit_world_dir[1], unit_world_dir[2], basis);
            return ray_valid;
        }

        struct CubemapBilinearSample {
            int i00, i10, i01, i11;
            float w00, w10, w01, w11;
        };

        __device__ __forceinline__ CubemapBilinearSample cubemap_bilinear_sample(
            const float* dir, const int res) {
            int face = 0;
            float u = 0.0f;
            float v = 0.0f;
            lfs::core::cubemap_dir_to_face_uv(dir[0], dir[1], dir[2], face, u, v);
            const float r_f = static_cast<float>(res);
            const float fx = u * r_f - 0.5f;
            const float fy = v * r_f - 0.5f;
            const int ix = static_cast<int>(floorf(fx));
            const int iy = static_cast<int>(floorf(fy));
            const float wx = fx - static_cast<float>(ix);
            const float wy = fy - static_cast<float>(iy);
            return {
                .i00 = lfs::core::cubemap_face_texel_to_linear_base(face, ix, iy, res),
                .i10 = lfs::core::cubemap_face_texel_to_linear_base(face, ix + 1, iy, res),
                .i01 = lfs::core::cubemap_face_texel_to_linear_base(face, ix, iy + 1, res),
                .i11 = lfs::core::cubemap_face_texel_to_linear_base(face, ix + 1, iy + 1, res),
                .w00 = (1.0f - wx) * (1.0f - wy),
                .w10 = wx * (1.0f - wy),
                .w01 = (1.0f - wx) * wy,
                .w11 = wx * wy,
            };
        }

        __device__ __forceinline__ float eval_cubemap_sample_channel(
            const float* cubemap, const CubemapBilinearSample& s, const int c) {
            return s.w00 * cubemap[s.i00 + c] + s.w10 * cubemap[s.i10 + c] +
                   s.w01 * cubemap[s.i01 + c] + s.w11 * cubemap[s.i11 + c];
        }

        __device__ __forceinline__ void scatter_cubemap_grad_channel(
            float* grad_cubemap, const CubemapBilinearSample& s, const int c, const float g) {
            if (g == 0.0f)
                return;
            atomicAdd(&grad_cubemap[s.i00 + c], g * s.w00);
            atomicAdd(&grad_cubemap[s.i10 + c], g * s.w10);
            atomicAdd(&grad_cubemap[s.i01 + c], g * s.w01);
            atomicAdd(&grad_cubemap[s.i11 + c], g * s.w11);
        }

        __device__ __forceinline__ bool is_sky_core(
            const BackgroundShMask& mask,
            const int width,
            const int height,
            const size_t idx,
            const int erode_radius) {
            if (!is_sky_pixel(mask, idx))
                return false;
            if (erode_radius <= 0)
                return true;
            const int x = static_cast<int>(idx % static_cast<size_t>(width));
            const int y = static_cast<int>(idx / static_cast<size_t>(width));
            if (x < erode_radius || x >= width - erode_radius ||
                y < erode_radius || y >= height - erode_radius)
                return false;
            const size_t w = static_cast<size_t>(width);
            const auto is_sky_at = [&](const int px, const int py) {
                return is_sky_pixel(mask, static_cast<size_t>(py) * w + static_cast<size_t>(px));
            };
            if (!is_sky_at(x - erode_radius, y) || !is_sky_at(x + erode_radius, y) ||
                !is_sky_at(x, y - erode_radius) || !is_sky_at(x, y + erode_radius) ||
                !is_sky_at(x - 1, y - 1) || !is_sky_at(x + 1, y - 1) ||
                !is_sky_at(x - 1, y + 1) || !is_sky_at(x + 1, y + 1)) {
                return false;
            }
            if (erode_radius > 1) {
                if (!is_sky_at(x - 1, y) || !is_sky_at(x + 1, y) ||
                    !is_sky_at(x, y - 1) || !is_sky_at(x, y + 1)) {
                    return false;
                }
            }
            return true;
        }

        __device__ __forceinline__ int cubemap_neighbor_texel_base(
            const int face, const int x, const int y, const int dx, const int dy, const int res) {
            return lfs::core::cubemap_face_texel_to_linear_base(face, x + dx, y + dy, res);
        }

        template <int Degree>
        __device__ __forceinline__ float sky_channel(const float* coeffs, const float* basis, const int channel) {
            constexpr int K = sky::num_coeffs(Degree);
            float raw = sky::kColorOffset;
#pragma unroll
            for (int k = 0; k < K; ++k)
                raw = fmaf(coeffs[3 * k + channel], basis[k], raw);
            return raw;
        }

        template <int Degree>
        __global__ void __launch_bounds__(kThreads) background_sh_forward_kernel(
            const float* __restrict__ coeffs,
            const BackgroundShCamera camera,
            const BackgroundShMask mask,
            const float* __restrict__ kept_background,
            float* __restrict__ out,
            const float* __restrict__ cubemap,
            const int cubemap_res) {
            constexpr int K = sky::num_coeffs(Degree);
            __shared__ float shared_coeffs[3 * K];
            __shared__ float shared_w2c[12];
            for (int i = threadIdx.x; i < 3 * K; i += blockDim.x)
                shared_coeffs[i] = coeffs[i];
            for (int i = threadIdx.x; i < 12; i += blockDim.x)
                shared_w2c[i] = camera.world_to_camera[i];
            __syncthreads();

            const bool use_cube = (cubemap != nullptr && cubemap_res > 0);
            const size_t n = static_cast<size_t>(camera.width) * static_cast<size_t>(camera.height);
            const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
            for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < n; idx += stride) {
                float kept = kept_share(mask, idx);
                if (kept > 0.0f && mask.sky_boundary_radius > 0 &&
                    has_nearby_sky(mask, camera.width, camera.height, idx, mask.sky_boundary_radius)) {
                    kept = 0.0f;
                }
                float color[3] = {0.0f, 0.0f, 0.0f};
                if (kept < 1.0f) {
                    float basis[K];
                    float world_dir[3];
                    pixel_basis_and_dir<Degree>(camera, shared_w2c, idx, basis, world_dir);
                    CubemapBilinearSample cube_sample{};
                    if (use_cube)
                        cube_sample = cubemap_bilinear_sample(world_dir, cubemap_res);
#pragma unroll
                    for (int c = 0; c < 3; ++c) {
                        float raw = sky_channel<Degree>(shared_coeffs, basis, c);
                        if (use_cube)
                            raw += eval_cubemap_sample_channel(cubemap, cube_sample, c);
                        color[c] = fmaxf(raw, 0.0f);
                    }
                }
#pragma unroll
                for (int c = 0; c < 3; ++c) {
                    const size_t at = static_cast<size_t>(c) * n + idx;
                    out[at] = kept > 0.0f ? kept * kept_background[at] + (1.0f - kept) * color[c] : color[c];
                }
            }
        }

        __device__ __forceinline__ bool sky_support_allows_dir(
            const uint8_t* __restrict__ sky_support,
            const float* __restrict__ sky_e1,
            const float* __restrict__ sky_e2,
            const float* __restrict__ world_dir,
            const float el_sin) {
            if (sky_support == nullptr)
                return true;
            constexpr float kPiF = 3.14159265358979323846f;
            const float el = asinf(fminf(fmaxf(el_sin, -1.0f), 1.0f));
            const float az = atan2f(
                world_dir[0] * sky_e2[0] + world_dir[1] * sky_e2[1] + world_dir[2] * sky_e2[2],
                world_dir[0] * sky_e1[0] + world_dir[1] * sky_e1[1] + world_dir[2] * sky_e1[2]);
            const int iel = min(max(static_cast<int>(floorf(
                                        (el + 0.5f * kPiF) * (1.0f / kPiF) *
                                        static_cast<float>(kBackgroundShSkySupportElBins))),
                                    0),
                                kBackgroundShSkySupportElBins - 1);
            const int iaz = min(max(static_cast<int>(floorf(
                                        (az + kPiF) * (0.5f / kPiF) *
                                        static_cast<float>(kBackgroundShSkySupportAzBins))),
                                    0),
                                kBackgroundShSkySupportAzBins - 1);
            return sky_support[iel * kBackgroundShSkySupportAzBins + iaz] != 0u;
        }

        __device__ __forceinline__ bool has_smooth_foreground_depth(
            const BackgroundShSkyGate& sky_gate,
            const int x,
            const int y,
            const int width,
            const int height) {
            if (sky_gate.depth_prior == nullptr || sky_gate.depth_width <= 0 || sky_gate.depth_height <= 0 ||
                width <= 0 || height <= 0) {
                return false;
            }
            const int dw = sky_gate.depth_width;
            const int dh = sky_gate.depth_height;
            const int dx = min(dw - 1, max(0, (x * dw) / width));
            const int dy = min(dh - 1, max(0, (y * dh) / height));
            const float t =
                sky_gate.depth_prior[static_cast<size_t>(dy) * static_cast<size_t>(dw) + static_cast<size_t>(dx)];
            if (!isfinite(t) || t < sky_gate.depth_min_valid)
                return false;
            const bool metric = sky_gate.depth_scale > 0.0f;
            const float d_c = metric ? (sky_gate.depth_scale * t + sky_gate.depth_shift) : t;
            if (!isfinite(d_c) || (metric && d_c < 0.05f))
                return false;
            const float max_diff = 0.15f * fmaxf(d_c, metric ? 0.25f : 0.05f);
            const int nx[4] = {max(dx - 1, 0), min(dx + 1, dw - 1), dx, dx};
            const int ny[4] = {dy, dy, max(dy - 1, 0), min(dy + 1, dh - 1)};
            int smooth_neighbors = 0;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float tn = sky_gate.depth_prior[static_cast<size_t>(ny[k]) * static_cast<size_t>(dw) +
                                                      static_cast<size_t>(nx[k])];
                if (!isfinite(tn) || tn < sky_gate.depth_min_valid)
                    continue;
                const float d_n = metric ? (sky_gate.depth_scale * tn + sky_gate.depth_shift) : tn;
                if (!isfinite(d_n) || (metric && d_n < 0.05f))
                    continue;
                if (fabsf(d_n - d_c) <= max_diff)
                    ++smooth_neighbors;
            }
            return smooth_neighbors >= 3;
        }

        __device__ __forceinline__ bool has_nearby_ignore_not_sky(
            const BackgroundShMask& mask,
            const int width,
            const int height,
            const int x,
            const int y) {
            if (!mask.segment_and_ignore || width <= 0 || height <= 0)
                return false;
            const int r = max(mask.sky_boundary_radius, 4);
            const int y0 = max(0, y - r);
            const int y1 = min(height - 1, y + r);
            const int x0 = max(0, x - r);
            const int x1 = min(width - 1, x + r);
            const int r2 = r * r;
            const size_t w = static_cast<size_t>(width);
            bool found_ignore = false;
            for (int ny = y0; ny <= y1; ++ny) {
                const int dy = ny - y;
                const size_t row = static_cast<size_t>(ny) * w;
                for (int nx = x0; nx <= x1; ++nx) {
                    const int dx = nx - x;
                    if (dx * dx + dy * dy > r2)
                        continue;
                    const auto band = classify_segment_and_ignore(mask, row + static_cast<size_t>(nx));
                    if (band == SegmentIgnoreBand::Sky)
                        return false;
                    if (band == SegmentIgnoreBand::Ignore)
                        found_ignore = true;
                }
            }
            return found_ignore;
        }

        __device__ __forceinline__ bool is_near_sky_tile(
            const BackgroundShSkyGate& sky_gate, const int x, const int y) {
            if (sky_gate.sky_tile_mask == nullptr || sky_gate.sky_tile_size <= 0 ||
                sky_gate.sky_tile_width <= 0 || sky_gate.sky_tile_height <= 0) {
                return false;
            }
            const int tx = min(max(x / sky_gate.sky_tile_size, 0), sky_gate.sky_tile_width - 1);
            const int ty = min(max(y / sky_gate.sky_tile_size, 0), sky_gate.sky_tile_height - 1);
            const int y0 = max(0, ty - 1);
            const int y1 = min(sky_gate.sky_tile_height - 1, ty + 1);
            const int x0 = max(0, tx - 1);
            const int x1 = min(sky_gate.sky_tile_width - 1, tx + 1);
            for (int ny = y0; ny <= y1; ++ny) {
                const size_t row = static_cast<size_t>(ny) * static_cast<size_t>(sky_gate.sky_tile_width);
                for (int nx = x0; nx <= x1; ++nx) {
                    if (sky_gate.sky_tile_mask[row + static_cast<size_t>(nx)] != 0u)
                        return true;
                }
            }
            return false;
        }

        __device__ __forceinline__ bool has_planar_foreground_normal(
            const BackgroundShSkyGate& sky_gate,
            const int x,
            const int y,
            const int width,
            const int height) {
            if (sky_gate.normal_prior == nullptr || sky_gate.normal_width <= 0 ||
                sky_gate.normal_height <= 0 || width <= 0 || height <= 0) {
                return false;
            }
            const int nw = sky_gate.normal_width;
            const int nh = sky_gate.normal_height;
            const size_t plane = static_cast<size_t>(nw) * static_cast<size_t>(nh);
            const int nx = min(nw - 1, max(0, (x * nw) / width));
            const int ny = min(nh - 1, max(0, (y * nh) / height));
            const size_t c_idx = static_cast<size_t>(ny) * static_cast<size_t>(nw) + static_cast<size_t>(nx);
            const float cx = sky_gate.normal_prior[0 * plane + c_idx];
            const float cy = sky_gate.normal_prior[1 * plane + c_idx];
            const float cz = sky_gate.normal_prior[2 * plane + c_idx];
            if (!isfinite(cx) || !isfinite(cy) || !isfinite(cz))
                return false;
            const float c_len2 = cx * cx + cy * cy + cz * cz;
            if (c_len2 < 0.25f)
                return false;
            const float c_inv = rsqrtf(c_len2);
            const float ux = cx * c_inv;
            const float uy = cy * c_inv;
            const float uz = cz * c_inv;

            const int step = min(nw, nh) >= 128 ? 2 : 1;
            const int ox[4] = {max(nx - step, 0), min(nx + step, nw - 1), nx, nx};
            const int oy[4] = {ny, ny, max(ny - step, 0), min(ny + step, nh - 1)};
            float dot_sum = 0.0f;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const size_t n_idx = static_cast<size_t>(oy[k]) * static_cast<size_t>(nw) + static_cast<size_t>(ox[k]);
                const float vx = sky_gate.normal_prior[0 * plane + n_idx];
                const float vy = sky_gate.normal_prior[1 * plane + n_idx];
                const float vz = sky_gate.normal_prior[2 * plane + n_idx];
                if (!isfinite(vx) || !isfinite(vy) || !isfinite(vz))
                    return false;
                const float len2 = vx * vx + vy * vy + vz * vz;
                if (len2 < 0.25f)
                    return false;
                const float inv = rsqrtf(len2);
                dot_sum += (ux * vx + uy * vy + uz * vz) * inv;
            }
            return (dot_sum * 0.25f) >= 0.97f;
        }

        __device__ __forceinline__ bool has_dark_surround(
            const BackgroundShSkyGate& sky_gate,
            const int x,
            const int y,
            const int width,
            const int height) {
            if ((sky_gate.target_image_f32 == nullptr && sky_gate.target_image_u8 == nullptr) ||
                width <= 0 || height <= 0) {
                return false;
            }
            const size_t n = static_cast<size_t>(width) * static_cast<size_t>(height);
            const int min_dim = min(width, height);
            const int radii[2] = {max(2, min_dim / 256), max(4, min_dim / 128)};
            constexpr int kOffX[8] = {-1, 1, 0, 0, -1, 1, -1, 1};
            constexpr int kOffY[8] = {0, 0, -1, 1, -1, -1, 1, 1};
            constexpr float kInv255 = 1.0f / 255.0f;
            for (int ri = 0; ri < 2; ++ri) {
                const int r = radii[ri];
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const int sx = min(max(x + kOffX[k] * r, 0), width - 1);
                    const int sy = min(max(y + kOffY[k] * r, 0), height - 1);
                    const size_t idx = static_cast<size_t>(sy) * static_cast<size_t>(width) + static_cast<size_t>(sx);
                    float r_v, g_v, b_v;
                    if (sky_gate.target_image_f32 != nullptr) {
                        r_v = sky_gate.target_image_f32[0 * n + idx];
                        g_v = sky_gate.target_image_f32[1 * n + idx];
                        b_v = sky_gate.target_image_f32[2 * n + idx];
                    } else {
                        r_v = static_cast<float>(sky_gate.target_image_u8[0 * n + idx]) * kInv255;
                        g_v = static_cast<float>(sky_gate.target_image_u8[1 * n + idx]) * kInv255;
                        b_v = static_cast<float>(sky_gate.target_image_u8[2 * n + idx]) * kInv255;
                    }
                    const float luma = 0.299f * r_v + 0.587f * g_v + 0.114f * b_v;
                    if (luma < 0.45f)
                        return true;
                }
            }
            return false;
        }

        __global__ void __launch_bounds__(kThreads) build_sky_tile_mask_kernel(
            const BackgroundShMask mask,
            const int width,
            const int height,
            const int tile_size,
            const int tile_width,
            uint8_t* __restrict__ tile_mask_out) {
            const size_t n = static_cast<size_t>(width) * static_cast<size_t>(height);
            const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
            for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < n; idx += stride) {
                if (!is_sky_pixel(mask, idx))
                    continue;
                const int x = static_cast<int>(idx % static_cast<size_t>(width));
                const int y = static_cast<int>(idx / static_cast<size_t>(width));
                const int tx = x / tile_size;
                const int ty = y / tile_size;
                tile_mask_out[static_cast<size_t>(ty) * static_cast<size_t>(tile_width) + static_cast<size_t>(tx)] = 1u;
            }
        }

        __global__ void __launch_bounds__(kThreads) background_sh_apply_kept_mask_kernel(
            const BackgroundShCamera camera,
            const BackgroundShMask mask,
            const float* __restrict__ kept_background,
            const BackgroundShSkyGate sky_gate,
            float* __restrict__ sky_bg_inout) {
            __shared__ float shared_w2c[12];
            for (int i = threadIdx.x; i < 12; i += blockDim.x)
                shared_w2c[i] = camera.world_to_camera[i];
            __syncthreads();

            const size_t n = static_cast<size_t>(camera.width) * static_cast<size_t>(camera.height);
            const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
            const bool has_target = (sky_gate.target_image_f32 != nullptr || sky_gate.target_image_u8 != nullptr);
            const bool gate_active = sky_gate.rms_threshold > 0.0f && has_target;
            const float thresh_sq = sky_gate.rms_threshold * sky_gate.rms_threshold;

            for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < n; idx += stride) {
                float kept = kept_share(mask, idx);
                bool is_sky_like = false;
                if (kept > 0.0f) {
                    if (gate_active) {
                        float world_dir[3];
                        const bool ray_valid = pixel_unit_world_dir(camera, shared_w2c, idx, world_dir);
                        const float el = world_dir[0] * sky_gate.sky_up[0] +
                                         world_dir[1] * sky_gate.sky_up[1] +
                                         world_dir[2] * sky_gate.sky_up[2];
                        if (ray_valid && el > sky_gate.min_elevation_sin &&
                            sky_support_allows_dir(sky_gate.sky_support, sky_gate.sky_e1, sky_gate.sky_e2,
                                                   world_dir, el)) {
                            const int x = static_cast<int>(idx % static_cast<size_t>(camera.width));
                            const int y = static_cast<int>(idx / static_cast<size_t>(camera.width));
                            const bool smooth_depth =
                                has_smooth_foreground_depth(sky_gate, x, y, camera.width, camera.height);
                            bool depth_veto = false;
                            if (smooth_depth) {
                                const bool near_sky = is_near_sky_tile(sky_gate, x, y);
                                const bool near_dark = has_dark_surround(sky_gate, x, y, camera.width, camera.height);
                                const bool has_normal =
                                    sky_gate.normal_prior != nullptr &&
                                    sky_gate.normal_width > 0 && sky_gate.normal_height > 0;
                                const bool planar = has_normal
                                                        ? has_planar_foreground_normal(
                                                              sky_gate, x, y, camera.width, camera.height)
                                                        : false;
                                depth_veto = near_sky
                                                 ? (has_normal && planar && !near_dark)
                                                 : (has_normal ? (planar || !near_dark) : !near_dark);
                            } else {
                                depth_veto = mask.segment_and_ignore && sky_gate.depth_prior != nullptr &&
                                             has_nearby_ignore_not_sky(mask, camera.width, camera.height, x, y);
                            }
                            if (!depth_veto) {
                                const float* sky_src =
                                    sky_gate.expected_sky_photo != nullptr ? sky_gate.expected_sky_photo : sky_bg_inout;
                                const float sr = fminf(fmaxf(sky_src[0 * n + idx], 0.0f), 1.0f);
                                const float sg = fminf(fmaxf(sky_src[1 * n + idx], 0.0f), 1.0f);
                                const float sb = fminf(fmaxf(sky_src[2 * n + idx], 0.0f), 1.0f);
                                if (sr * sr + sg * sg + sb * sb > 0.02f) {
                                    float gr, gg, gb;
                                    if (sky_gate.target_image_f32 != nullptr) {
                                        gr = sky_gate.target_image_f32[0 * n + idx];
                                        gg = sky_gate.target_image_f32[1 * n + idx];
                                        gb = sky_gate.target_image_f32[2 * n + idx];
                                    } else {
                                        constexpr float kInv255 = 1.0f / 255.0f;
                                        gr = static_cast<float>(sky_gate.target_image_u8[0 * n + idx]) * kInv255;
                                        gg = static_cast<float>(sky_gate.target_image_u8[1 * n + idx]) * kInv255;
                                        gb = static_cast<float>(sky_gate.target_image_u8[2 * n + idx]) * kInv255;
                                    }
                                    const float dr = gr - sr;
                                    const float dg = gg - sg;
                                    const float db = gb - sb;
                                    const float rms2 = (dr * dr + dg * dg + db * db) * (1.0f / 3.0f);
                                    if (rms2 <= thresh_sq) {
                                        is_sky_like = true;
                                    } else if (el > 0.05f) {
                                        const float sky_min = fminf(sr, fminf(sg, sb));
                                        const float sky_max = fmaxf(sr, fmaxf(sg, sb));
                                        const float gt_min = fminf(gr, fminf(gg, gb));
                                        const float gt_max = fmaxf(gr, fmaxf(gg, gb));
                                        if (sky_min >= 0.55f && (sky_max - sky_min) <= 0.18f &&
                                            gt_min >= fmaxf(0.82f, sky_min) && (gt_max - gt_min) <= 0.14f) {
                                            is_sky_like = true;
                                        }
                                    }
                                }
                            }
                        }
                    }
                    if (is_sky_like ||
                        (mask.sky_boundary_radius > 0 &&
                         has_nearby_sky(mask, camera.width, camera.height, idx, mask.sky_boundary_radius))) {
                        kept = 0.0f;
                    }
                }
                if (sky_gate.sky_like_kept_out != nullptr) {
                    sky_gate.sky_like_kept_out[idx] = is_sky_like ? 1u : 0u;
                }
                if (kept > 0.0f) {
#pragma unroll
                    for (int c = 0; c < 3; ++c) {
                        const size_t at = static_cast<size_t>(c) * n + idx;
                        sky_bg_inout[at] = kept * kept_background[at] + (1.0f - kept) * sky_bg_inout[at];
                    }
                }
            }
        }

        template <int Degree>
        __global__ void __launch_bounds__(kThreads) background_sh_backward_kernel(
            const float* __restrict__ coeffs,
            const BackgroundShCamera camera,
            const BackgroundShMask mask,
            const float* __restrict__ grad_image,
            const float* __restrict__ alpha,
            float* __restrict__ grad_coeffs,
            const bool allow_negative_recovery,
            const float* __restrict__ cubemap,
            float* __restrict__ grad_cubemap,
            const int cubemap_res) {
            constexpr int K = sky::num_coeffs(Degree);
            constexpr int V = 3 * K;
            __shared__ float shared_coeffs[V];
            __shared__ float shared_w2c[12];
            __shared__ float partial[kWarps][V];
            for (int i = threadIdx.x; i < V; i += blockDim.x)
                shared_coeffs[i] = coeffs[i];
            for (int i = threadIdx.x; i < 12; i += blockDim.x)
                shared_w2c[i] = camera.world_to_camera[i];
            __syncthreads();

            float acc[V];
#pragma unroll
            for (int i = 0; i < V; ++i)
                acc[i] = 0.0f;

            const bool use_cube = (cubemap != nullptr && cubemap_res > 0);
            const bool write_cube = (use_cube && grad_cubemap != nullptr);
            const size_t n = static_cast<size_t>(camera.width) * static_cast<size_t>(camera.height);
            const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
            for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < n; idx += stride) {
                const float open_share = 1.0f - kept_share(mask, idx);
                if (!(open_share > 0.0f))
                    continue;
                // Derivative of image = colour + (1 - alpha) * max(raw, 0), with optional upward recovery for open sky.
                const float photo_w = fmaxf(1.0f - alpha[idx], 0.0f) * open_share;
                if (!(photo_w > 0.0f))
                    continue;
                float photo_g[3];
#pragma unroll
                for (int c = 0; c < 3; ++c)
                    photo_g[c] = photo_w * grad_image[static_cast<size_t>(c) * n + idx];
                if (photo_g[0] == 0.0f && photo_g[1] == 0.0f && photo_g[2] == 0.0f)
                    continue;
                float basis[K];
                float world_dir[3];
                if (!pixel_basis_and_dir<Degree>(camera, shared_w2c, idx, basis, world_dir))
                    continue;
                CubemapBilinearSample cube_sample{};
                if (use_cube)
                    cube_sample = cubemap_bilinear_sample(world_dir, cubemap_res);
                float g[3];
#pragma unroll
                for (int c = 0; c < 3; ++c) {
                    float raw_c = sky_channel<Degree>(shared_coeffs, basis, c);
                    if (use_cube)
                        raw_c += eval_cubemap_sample_channel(cubemap, cube_sample, c);
                    g[c] = (raw_c > 0.0f || (allow_negative_recovery && photo_g[c] < 0.0f)) ? photo_g[c] : 0.0f;
                    if (write_cube)
                        scatter_cubemap_grad_channel(grad_cubemap, cube_sample, c, g[c]);
                }
#pragma unroll
                for (int k = 0; k < K; ++k) {
#pragma unroll
                    for (int c = 0; c < 3; ++c)
                        acc[3 * k + c] = fmaf(g[c], basis[k], acc[3 * k + c]);
                }
            }

            const int lane = static_cast<int>(threadIdx.x) & 31;
            const int warp = static_cast<int>(threadIdx.x) >> 5;
#pragma unroll
            for (int i = 0; i < V; ++i) {
                const float sum = lfs::core::warp_ops::warp_reduce_sum(acc[i]);
                if (lane == 0)
                    partial[warp][i] = sum;
            }
            __syncthreads();
            for (int i = threadIdx.x; i < V; i += blockDim.x) {
                float sum = 0.0f;
#pragma unroll
                for (int w = 0; w < kWarps; ++w)
                    sum += partial[w][i];
                atomicAdd(&grad_coeffs[i], sum);
            }
        }

        template <int Degree>
        __global__ void __launch_bounds__(kThreads) background_sh_backward_segment_and_ignore_kernel(
            const float* __restrict__ coeffs,
            const BackgroundShCamera camera,
            const BackgroundShMask mask,
            const float* __restrict__ gt_image_f32,
            const uint8_t* __restrict__ gt_image_u8,
            float* __restrict__ grad_coeffs,
            const float sky_photo_weight,
            const bool allow_negative_recovery,
            const float* __restrict__ cubemap,
            float* __restrict__ grad_cubemap,
            const int cubemap_res,
            const int erode_radius,
            int* __restrict__ sky_obs_count) {
            constexpr int K = sky::num_coeffs(Degree);
            constexpr int V = 3 * K;
            __shared__ float shared_coeffs[V];
            __shared__ float shared_w2c[12];
            __shared__ float partial[kWarps][V];
            __shared__ int partial_sky_px[kWarps];
            for (int i = threadIdx.x; i < V; i += blockDim.x)
                shared_coeffs[i] = coeffs[i];
            for (int i = threadIdx.x; i < 12; i += blockDim.x)
                shared_w2c[i] = camera.world_to_camera[i];
            __syncthreads();

            float acc[V];
#pragma unroll
            for (int i = 0; i < V; ++i)
                acc[i] = 0.0f;

            const bool use_cube = (cubemap != nullptr && cubemap_res > 0);
            const bool write_cube = (use_cube && grad_cubemap != nullptr);
            const size_t n = static_cast<size_t>(camera.width) * static_cast<size_t>(camera.height);
            const size_t stride = static_cast<size_t>(blockDim.x) * static_cast<size_t>(gridDim.x);
            const float sky_scale = sky_photo_weight / (3.0f * static_cast<float>(n));
            int thread_sky_px = 0;
            for (size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; idx < n; idx += stride) {
                if (!is_sky_core(mask, camera.width, camera.height, idx, erode_radius))
                    continue;
                float basis[K];
                float world_dir[3];
                if (!pixel_basis_and_dir<Degree>(camera, shared_w2c, idx, basis, world_dir))
                    continue;
                ++thread_sky_px;
                if (!(sky_photo_weight > 0.0f) || (gt_image_f32 == nullptr && gt_image_u8 == nullptr))
                    continue;
                CubemapBilinearSample cube_sample{};
                if (use_cube)
                    cube_sample = cubemap_bilinear_sample(world_dir, cubemap_res);
                float g[3];
#pragma unroll
                for (int c = 0; c < 3; ++c) {
                    const size_t at = static_cast<size_t>(c) * n + idx;
                    float raw_c = sky_channel<Degree>(shared_coeffs, basis, c);
                    if (use_cube)
                        raw_c += eval_cubemap_sample_channel(cubemap, cube_sample, c);
                    const float pred_c = fmaxf(raw_c, 0.0f);
                    const float target_c = gt_image_f32 != nullptr
                                               ? gt_image_f32[at]
                                               : static_cast<float>(gt_image_u8[at]) * (1.0f / 255.0f);
                    const float diff = pred_c - target_c;
                    const float huber = fabsf(diff) <= 0.05f ? (diff * 20.0f) : (diff > 0.0f ? 1.0f : -1.0f);
                    const float photo_g = huber * sky_scale;
                    g[c] = (raw_c > 0.0f || (allow_negative_recovery && photo_g < 0.0f)) ? photo_g : 0.0f;
                    if (write_cube)
                        scatter_cubemap_grad_channel(grad_cubemap, cube_sample, c, g[c]);
                }
#pragma unroll
                for (int k = 0; k < K; ++k) {
#pragma unroll
                    for (int c = 0; c < 3; ++c)
                        acc[3 * k + c] = fmaf(g[c], basis[k], acc[3 * k + c]);
                }
            }

            const int lane = static_cast<int>(threadIdx.x) & 31;
            const int warp = static_cast<int>(threadIdx.x) >> 5;
            const int warp_sky_px = lfs::core::warp_ops::warp_reduce_sum(thread_sky_px);
            if (lane == 0)
                partial_sky_px[warp] = warp_sky_px;
#pragma unroll
            for (int i = 0; i < V; ++i) {
                const float sum = lfs::core::warp_ops::warp_reduce_sum(acc[i]);
                if (lane == 0)
                    partial[warp][i] = sum;
            }
            __syncthreads();
            if (threadIdx.x == 0 && sky_obs_count != nullptr) {
                int block_sky_px = 0;
#pragma unroll
                for (int w = 0; w < kWarps; ++w)
                    block_sky_px += partial_sky_px[w];
                if (block_sky_px > 0)
                    atomicAdd(sky_obs_count, block_sky_px);
            }
            for (int i = threadIdx.x; i < V; i += blockDim.x) {
                float sum = 0.0f;
#pragma unroll
                for (int w = 0; w < kWarps; ++w)
                    sum += partial[w][i];
                atomicAdd(&grad_coeffs[i], sum);
            }
        }

        __global__ void __launch_bounds__(64) background_sh_adam_kernel(
            float* __restrict__ state,
            float* __restrict__ grad,
            const float* __restrict__ c_init,
            const float* __restrict__ y_sphere,
            const int num_coeffs,
            const BackgroundShAdam adam,
            const int* __restrict__ active_count) {
            if (active_count != nullptr && *active_count == 0)
                return;
            const int n = 3 * num_coeffs;
            const int i = static_cast<int>(threadIdx.x);
            __shared__ float s_param[3 * sky::kMaxCoeffs];
            if (i < n)
                s_param[i] = state[i];
            __syncthreads();
            if (i >= n)
                return;

            const int k = i / 3;
            const int c = i - 3 * k;
            const float c_val = s_param[i];
            float g = grad[i];
            if (active_count != nullptr && adam.sky_obs_total_pixels > 0.0f) {
                const float sky_frac = fmaxf(static_cast<float>(*active_count) / adam.sky_obs_total_pixels, 0.05f);
                g /= sky_frac;
            }

            if (adam.lambda_anc > 0.0f) {
                const float anchor = c_init != nullptr ? c_init[i] : 0.0f;
                g = fmaf(adam.lambda_anc, c_val - anchor, g);
            }
            if (adam.lambda_lap > 0.0f && k > 0) {
                // Dirichlet spherical energy weight l(l + 1): 2 (l=1), 6 (l=2), 12 (l=3).
                const float ell = k < 4 ? 2.0f : (k < 9 ? 6.0f : 12.0f);
                g = fmaf(adam.lambda_lap * ell, c_val, g);
            }
            if ((adam.lambda_floor > 0.0f || adam.lambda_lower_soft > 0.0f) && y_sphere != nullptr) {
                constexpr float kInvFloorSamples = 1.0f / static_cast<float>(kBackgroundShFloorSamples);
                constexpr float kInvLowerCapCount = 1.0f / static_cast<float>(kBackgroundShLowerCapCount);
                float floor_sum = 0.0f;
                float lower_sum = 0.0f;
                for (int m = 0; m < kBackgroundShFloorSamples; ++m) {
                    const float* const ym = y_sphere + m * num_coeffs;
                    float raw = sky::kColorOffset;
                    for (int j = 0; j < num_coeffs; ++j)
                        raw = fmaf(s_param[3 * j + c], ym[j], raw);
                    if (adam.lambda_floor > 0.0f) {
                        const float deficit = adam.floor_min - raw;
                        if (deficit > 0.0f)
                            floor_sum = fmaf(-deficit, ym[k], floor_sum);
                    }
                    if (adam.lambda_lower_soft > 0.0f && m < kBackgroundShLowerCapEnd) {
                        lower_sum = fmaf(raw - adam.lower_target, ym[k], lower_sum);
                    }
                }
                if (adam.lambda_floor > 0.0f)
                    g = fmaf(adam.lambda_floor * kInvFloorSamples, floor_sum, g);
                if (adam.lambda_lower_soft > 0.0f)
                    g = fmaf(adam.lambda_lower_soft * kInvLowerCapCount, lower_sum, g);
            }

            float* const exp_avg = state + n;
            float* const exp_avg_sq = state + 2 * n;
            const float m = adam.beta1 * exp_avg[i] + (1.0f - adam.beta1) * g;
            const float v = adam.beta2 * exp_avg_sq[i] + (1.0f - adam.beta2) * g * g;
            exp_avg[i] = m;
            exp_avg_sq[i] = v;
            const float lr = k == 0 ? adam.lr_dc : adam.lr_rest;
            state[i] = c_val - lr * (m * adam.bias_correction1_rcp) /
                                   (sqrtf(v) * adam.bias_correction2_sqrt_rcp + adam.eps);
            grad[i] = 0.0f;
        }

        __global__ void __launch_bounds__(kThreads) background_cubemap_add_reg_grad_kernel(
            const float* __restrict__ state,
            float* __restrict__ grad,
            const int res,
            const BackgroundCubemapAdam adam,
            const int* __restrict__ active_count) {
            if (active_count != nullptr && *active_count == 0)
                return;
            const int rr = res * res;
            const int elems = 6 * rr * 3;
            const int i = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= elems)
                return;

            const int texel = i / 3;
            const int c = i - texel * 3;
            const int face = texel / rr;
            const int rem = texel - face * rr;
            const int y = rem / res;
            const int x = rem - y * res;

            const float val = state[i];
            const float inv_elems = 1.0f / static_cast<float>(elems);
            float g = grad[i];
            if (active_count != nullptr && adam.sky_obs_total_pixels > 0.0f) {
                const float sky_frac = fmaxf(static_cast<float>(*active_count) / adam.sky_obs_total_pixels, 0.05f);
                g /= sky_frac;
            }
            if (adam.lambda_l2 > 0.0f) {
                g = fmaf(adam.lambda_l2 * inv_elems, val, g);
            }
            if (adam.lambda_lap > 0.0f) {
                const float n0 = state[cubemap_neighbor_texel_base(face, x, y, -1, 0, res) + c];
                const float n1 = state[cubemap_neighbor_texel_base(face, x, y,  1, 0, res) + c];
                const float n2 = state[cubemap_neighbor_texel_base(face, x, y,  0, -1, res) + c];
                const float n3 = state[cubemap_neighbor_texel_base(face, x, y,  0,  1, res) + c];
                const float lap = val - 0.25f * (n0 + n1 + n2 + n3);
                g = fmaf(adam.lambda_lap * inv_elems, lap, g);
            }
            grad[i] = g;
        }

        __global__ void __launch_bounds__(kThreads) background_cubemap_adam_step_kernel(
            float* __restrict__ state,
            float* __restrict__ grad,
            const int elems,
            const BackgroundCubemapAdam adam,
            const int* __restrict__ active_count) {
            if (active_count != nullptr && *active_count == 0)
                return;
            const int i = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= elems)
                return;

            const float g = grad[i];
            float* const exp_avg = state + elems;
            float* const exp_avg_sq = state + 2 * elems;
            const float m = adam.beta1 * exp_avg[i] + (1.0f - adam.beta1) * g;
            const float v = adam.beta2 * exp_avg_sq[i] + (1.0f - adam.beta2) * g * g;
            exp_avg[i] = m;
            exp_avg_sq[i] = v;
            const float updated = state[i] - adam.lr * (m * adam.bias_correction1_rcp) /
                                                 (sqrtf(v) * adam.bias_correction2_sqrt_rcp + adam.eps);
            state[i] = fminf(fmaxf(updated, adam.min_val), adam.max_val);
            grad[i] = 0.0f;
        }

        void check_inputs(const float* coeffs, const int degree, const BackgroundShCamera& camera) {
            LFS_ASSERT_MSG(coeffs != nullptr, "sky coefficients must not be null");
            LFS_ASSERT_MSG(degree >= 0 && degree <= sky::kMaxDegree, "sky degree must be within 0..3");
            LFS_ASSERT_MSG(camera.world_to_camera != nullptr, "sky world-to-camera pointer must not be null");
            LFS_ASSERT_MSG(camera.width > 0 && camera.height > 0, "sky render dimensions must be positive");
            const bool needs_focal = camera.model != sky::kModelOrtho && camera.model != sky::kModelEquirectangular;
            LFS_ASSERT_MSG(!needs_focal || (std::isfinite(camera.fx) && camera.fx > 0.0f &&
                                            std::isfinite(camera.fy) && camera.fy > 0.0f &&
                                            std::isfinite(camera.cx) && std::isfinite(camera.cy)),
                           "sky camera intrinsics must be finite with positive focal lengths");
        }

        [[nodiscard]] int blocks_for(const BackgroundShCamera& camera, const int cap) {
            const size_t pixels = static_cast<size_t>(camera.width) * camera.height;
            return static_cast<int>(std::min<size_t>((pixels + kThreads - 1) / kThreads, static_cast<size_t>(cap)));
        }

        using ForwardKernel = void (*)(const float*, BackgroundShCamera, BackgroundShMask, const float*, float*,
                                       const float*, int);
        using BackwardKernel = void (*)(const float*, BackgroundShCamera, BackgroundShMask, const float*, const float*,
                                        float*, bool, const float*, float*, int);
        using BackwardSegmentAndIgnoreKernel = void (*)(const float*, BackgroundShCamera, BackgroundShMask,
                                                        const float*, const uint8_t*, float*, float, bool,
                                                        const float*, float*, int, int, int*);

        constexpr ForwardKernel kForwardKernels[] = {
            background_sh_forward_kernel<0>, background_sh_forward_kernel<1>, background_sh_forward_kernel<2>,
            background_sh_forward_kernel<3>};
        constexpr BackwardKernel kBackwardKernels[] = {
            background_sh_backward_kernel<0>, background_sh_backward_kernel<1>, background_sh_backward_kernel<2>,
            background_sh_backward_kernel<3>};
        constexpr BackwardSegmentAndIgnoreKernel kBackwardSegmentAndIgnoreKernels[] = {
            background_sh_backward_segment_and_ignore_kernel<0>,
            background_sh_backward_segment_and_ignore_kernel<1>,
            background_sh_backward_segment_and_ignore_kernel<2>,
            background_sh_backward_segment_and_ignore_kernel<3>};
        static_assert(sizeof(kForwardKernels) / sizeof(kForwardKernels[0]) == sky::kMaxDegree + 1);
        static_assert(sizeof(kBackwardKernels) / sizeof(kBackwardKernels[0]) == sky::kMaxDegree + 1);
        static_assert(sizeof(kBackwardSegmentAndIgnoreKernels) / sizeof(kBackwardSegmentAndIgnoreKernels[0]) ==
                      sky::kMaxDegree + 1);

    } // namespace

    void launch_background_sh_forward(
        const float* coeffs,
        const int degree,
        const BackgroundShCamera& camera,
        const BackgroundShMask& mask,
        const float* kept_background,
        float* out,
        cudaStream_t stream,
        const float* cubemap,
        const int cubemap_res) {
        check_inputs(coeffs, degree, camera);
        LFS_ASSERT_MSG(out != nullptr, "sky output must not be null");
        LFS_ASSERT_MSG((mask.mask_f32 == nullptr && mask.mask_u8 == nullptr) || kept_background != nullptr,
                       "a masked sky needs the background of its kept pixels");
        stream = resolve_stream(stream);
        const int blocks = blocks_for(camera, kMaxForwardBlocks);
        kForwardKernels[degree]<<<blocks, kThreads, 0, stream>>>(
            coeffs, camera, mask, kept_background, out, cubemap, cubemap_res);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.background_sh.forward");
    }

    void launch_build_sky_tile_mask(
        const BackgroundShMask& mask,
        const int width,
        const int height,
        const int tile_size,
        uint8_t* tile_mask_out,
        cudaStream_t stream) {
        LFS_ASSERT_MSG(width > 0 && height > 0, "sky tile mask dimensions must be positive");
        LFS_ASSERT_MSG(tile_size > 0, "sky tile size must be positive");
        LFS_ASSERT_MSG(tile_mask_out != nullptr, "sky tile mask output must not be null");
        stream = resolve_stream(stream);
        const int tile_w = (width + tile_size - 1) / tile_size;
        const int tile_h = (height + tile_size - 1) / tile_size;
        cudaMemsetAsync(tile_mask_out, 0, static_cast<size_t>(tile_w) * static_cast<size_t>(tile_h), stream);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.background_sh.clear_sky_tile_mask");
        if (mask.mask_f32 == nullptr && mask.mask_u8 == nullptr)
            return;
        const size_t pixels = static_cast<size_t>(width) * static_cast<size_t>(height);
        const int blocks = static_cast<int>(std::min<size_t>(
            (pixels + kThreads - 1) / kThreads, static_cast<size_t>(kMaxForwardBlocks)));
        build_sky_tile_mask_kernel<<<blocks, kThreads, 0, stream>>>(
            mask, width, height, tile_size, tile_w, tile_mask_out);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.background_sh.build_sky_tile_mask");
    }

    void launch_background_sh_apply_kept_mask(
        const BackgroundShCamera& camera,
        const BackgroundShMask& mask,
        const float* kept_background,
        const BackgroundShSkyGate& sky_gate,
        float* sky_bg_inout,
        cudaStream_t stream) {
        LFS_ASSERT_MSG(camera.world_to_camera != nullptr, "sky world-to-camera pointer must not be null");
        LFS_ASSERT_MSG(camera.width > 0 && camera.height > 0, "sky render dimensions must be positive");
        LFS_ASSERT_MSG(sky_bg_inout != nullptr, "sky output buffer must not be null");
        LFS_ASSERT_MSG((mask.mask_f32 == nullptr && mask.mask_u8 == nullptr) || kept_background != nullptr,
                       "a masked sky needs the background of its kept pixels");
        stream = resolve_stream(stream);
        const int blocks = blocks_for(camera, kMaxForwardBlocks);
        background_sh_apply_kept_mask_kernel<<<blocks, kThreads, 0, stream>>>(
            camera, mask, kept_background, sky_gate, sky_bg_inout);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.background_sh.apply_kept_mask");
    }

    void launch_background_sh_backward(
        const float* coeffs,
        const int degree,
        const BackgroundShCamera& camera,
        const BackgroundShMask& mask,
        const float* grad_image,
        const float* alpha,
        float* grad_coeffs,
        const bool allow_negative_recovery,
        cudaStream_t stream,
        const float* cubemap,
        float* grad_cubemap,
        const int cubemap_res) {
        check_inputs(coeffs, degree, camera);
        LFS_ASSERT_MSG(grad_image != nullptr && alpha != nullptr, "sky backward needs the image gradient and alpha");
        LFS_ASSERT_MSG(grad_coeffs != nullptr, "sky coefficient gradient must not be null");
        stream = resolve_stream(stream);
        const int blocks = blocks_for(camera, kMaxBackwardBlocks);
        kBackwardKernels[degree]<<<blocks, kThreads, 0, stream>>>(
            coeffs, camera, mask, grad_image, alpha, grad_coeffs, allow_negative_recovery,
            cubemap, grad_cubemap, cubemap_res);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.background_sh.backward");
    }

    void launch_background_sh_backward_segment_and_ignore(
        const float* coeffs,
        const int degree,
        const BackgroundShCamera& camera,
        const BackgroundShMask& mask,
        const float* gt_image_f32,
        const uint8_t* gt_image_u8,
        float* grad_coeffs,
        const float sky_photo_weight,
        const bool allow_negative_recovery,
        cudaStream_t stream,
        const float* cubemap,
        float* grad_cubemap,
        const int cubemap_res,
        const int erode_radius,
        int* sky_obs_count) {
        check_inputs(coeffs, degree, camera);
        LFS_ASSERT_MSG(mask.mask_f32 != nullptr || mask.mask_u8 != nullptr,
                       "SegmentAndIgnore sky backward needs a mask");
        LFS_ASSERT_MSG(gt_image_f32 != nullptr || gt_image_u8 != nullptr,
                       "SegmentAndIgnore sky backward needs a ground-truth target image");
        LFS_ASSERT_MSG(grad_coeffs != nullptr, "sky coefficient gradient must not be null");
        stream = resolve_stream(stream);
        const int blocks = blocks_for(camera, kMaxBackwardBlocks);
        kBackwardSegmentAndIgnoreKernels[degree]<<<blocks, kThreads, 0, stream>>>(
            coeffs, camera, mask, gt_image_f32, gt_image_u8, grad_coeffs,
            sky_photo_weight, allow_negative_recovery,
            cubemap, grad_cubemap, cubemap_res, erode_radius, sky_obs_count);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.background_sh.backward_segment_and_ignore");
    }

    void launch_background_sh_adam(
        float* state,
        float* grad,
        const float* c_init,
        const float* y_sphere,
        const int num_coeffs,
        const BackgroundShAdam& adam,
        cudaStream_t stream,
        const int* active_count) {
        LFS_ASSERT_MSG(state != nullptr && grad != nullptr, "sky Adam state and gradient must not be null");
        LFS_ASSERT_MSG(num_coeffs > 0 && num_coeffs <= sky::kMaxCoeffs, "sky coefficient count must be within 1..16");
        stream = resolve_stream(stream);
        background_sh_adam_kernel<<<1, 64, 0, stream>>>(
            state, grad, c_init, y_sphere, num_coeffs, adam, active_count);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.background_sh.adam");
    }

    void launch_background_cubemap_adam(
        float* state,
        float* grad,
        const int res,
        const BackgroundCubemapAdam& adam,
        cudaStream_t stream,
        const int* active_count) {
        LFS_ASSERT_MSG(state != nullptr && grad != nullptr, "sky cubemap Adam state and gradient must not be null");
        LFS_ASSERT_MSG(res > 0 && res <= 256, "sky cubemap resolution must be within 1..256");
        stream = resolve_stream(stream);
        const int elems = 6 * res * res * 3;
        const int blocks = (elems + kThreads - 1) / kThreads;
        background_cubemap_add_reg_grad_kernel<<<blocks, kThreads, 0, stream>>>(
            state, grad, res, adam, active_count);
        background_cubemap_adam_step_kernel<<<blocks, kThreads, 0, stream>>>(
            state, grad, elems, adam, active_count);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.background_sh.cubemap_adam");
    }

} // namespace lfs::training::kernels
