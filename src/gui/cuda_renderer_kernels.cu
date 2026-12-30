/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include <cuda_runtime.h>
#include <cstdint>

namespace geosun::splat::gui::cuda_kernels {

    namespace {
        __device__ __forceinline__ uint8_t to_u8(const float v) {
            const float c = fminf(fmaxf(v, 0.0f), 1.0f);
            return static_cast<uint8_t>(lrintf(c * 255.0f));
        }

        // Smooth polynomial Turbo colormap (Anton Mikhailov).
        __device__ __forceinline__ float3 turbo_colormap(float x) {
            x = fminf(fmaxf(x, 0.0f), 1.0f);
            const float x2 = x * x;
            const float x3 = x2 * x;
            const float x4 = x2 * x2;
            const float x5 = x4 * x;
            const float r = 0.13572138f + 4.61539260f * x - 42.66032258f * x2 +
                            132.13108234f * x3 - 152.94239396f * x4 + 59.28637943f * x5;
            const float g = 0.09140261f + 2.19418839f * x + 4.84296658f * x2 -
                            14.18503333f * x3 + 4.27729857f * x4 + 2.82956604f * x5;
            const float b = 0.10667330f + 12.64194608f * x - 60.58204836f * x2 +
                            110.36276771f * x3 - 89.90310912f * x4 + 27.34824973f * x5;
            return make_float3(fminf(fmaxf(r, 0.0f), 1.0f),
                               fminf(fmaxf(g, 0.0f), 1.0f),
                               fminf(fmaxf(b, 0.0f), 1.0f));
        }

        __global__ void rgb_chw_to_rgba8_kernel(
            const float* __restrict__ rgb_chw,
            uchar4* __restrict__ out_rgba,
            const int width,
            const int height) {
            const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            const int hw = width * height;
            if (idx >= hw)
                return;
            const float r = rgb_chw[idx];
            const float g = rgb_chw[hw + idx];
            const float b = rgb_chw[2 * hw + idx];
            out_rgba[idx] = make_uchar4(to_u8(r), to_u8(g), to_u8(b), 255);
        }

        __global__ void rgb_hwc_to_rgba8_kernel(
            const float* __restrict__ rgb_hwc,
            uchar4* __restrict__ out_rgba,
            const int width,
            const int height) {
            const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            const int hw = width * height;
            if (idx >= hw)
                return;
            const int base = idx * 3;
            out_rgba[idx] = make_uchar4(
                to_u8(rgb_hwc[base]),
                to_u8(rgb_hwc[base + 1]),
                to_u8(rgb_hwc[base + 2]),
                255);
        }

        // 5-band semantic mask thresholds matching training::kernels::mask_preprocess.hpp:
        //   0 (Ignore) < 127.5/255 <= 128 (Sky) <= 160.5/255 < 176 (Exterior) <= 184.5/255 < 192 (Transition) <= 224.5/255 < 255 (Solid)
        constexpr float kGuiMaskSegmentMin = 127.5f / 255.0f;
        constexpr float kGuiMaskKeepMin = 160.5f / 255.0f;
        constexpr float kGuiMaskInBoxKeepMin = 184.5f / 255.0f;
        constexpr float kGuiMaskSolidMin = 224.5f / 255.0f;

        __device__ __forceinline__ bool apply_mask_overlay_rgb(
            float& r, float& g, float& b,
            const float* __restrict__ mask_hw,
            const int idx,
            const int mask_show_mode,
            const bool three_band) {
            if (mask_hw && mask_show_mode != 1) {
                const float m = mask_hw[idx];
                const bool is_exterior = three_band && (m > kGuiMaskKeepMin && m <= kGuiMaskInBoxKeepMin);
                const bool ignored = three_band ? (m < kGuiMaskSegmentMin || is_exterior) : (m < 0.5f);
                if (ignored) {
                    if (mask_show_mode == 2) {
                        return true;
                    }
                    // Dim ignored (0) and exterior (176) regions cleanly without harsh tinting.
                    r = r * 0.28f + (is_exterior ? 0.06f : 0.08f);
                    g = g * 0.25f + (is_exterior ? 0.04f : 0.0f);
                    b *= 0.25f;
                } else if (three_band && m <= kGuiMaskKeepMin && mask_show_mode == 0) {
                    // Subtle sky-blue hint on 128 Sky; keep 192/255 in-box foreground untinted.
                    r *= 0.92f;
                    g *= 0.96f;
                    b = fminf(1.0f, b * 0.95f + 0.05f);
                }
            }
            return false;
        }

        __global__ void depth_to_turbo_rgba8_kernel(
            const float* __restrict__ depth_hw,
            const float* __restrict__ alpha_hw,
            const float* __restrict__ mask_hw,
            uchar4* __restrict__ out_rgba,
            const int width,
            const int height,
            const float near_d,
            const float inv_range,
            const int mask_show_mode,
            const bool three_band) {
            const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            const int hw = width * height;
            if (idx >= hw)
                return;

            const float bg_r = 17.0f / 255.0f;
            const float bg_g = 18.0f / 255.0f;
            const float bg_b = 20.0f / 255.0f;
            const float a = alpha_hw ? fminf(fmaxf(alpha_hw[idx], 0.0f), 1.0f) : 1.0f;
            float r = bg_r;
            float g = bg_g;
            float b = bg_b;
            const float d = depth_hw[idx];
            if (a > 1e-4f && isfinite(d) && d > 1e-6f) {
                const float t = (d - near_d) * inv_range;
                const float3 col = turbo_colormap(t);
                r = col.x * a + bg_r * (1.0f - a);
                g = col.y * a + bg_g * (1.0f - a);
                b = col.z * a + bg_b * (1.0f - a);
            }
            if (apply_mask_overlay_rgb(r, g, b, mask_hw, idx, mask_show_mode, three_band)) {
                out_rgba[idx] = make_uchar4(17, 18, 20, 255);
                return;
            }
            out_rgba[idx] = make_uchar4(to_u8(r), to_u8(g), to_u8(b), 255);
        }

        __global__ void normal_chw_to_rgba8_kernel(
            const float* __restrict__ normal_chw,
            const float* __restrict__ alpha_hw,
            const float* __restrict__ mask_hw,
            uchar4* __restrict__ out_rgba,
            const int width,
            const int height,
            const int mask_show_mode,
            const bool three_band) {
            const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            const int hw = width * height;
            if (idx >= hw)
                return;

            const float bg_r = 17.0f / 255.0f;
            const float bg_g = 18.0f / 255.0f;
            const float bg_b = 20.0f / 255.0f;
            const float a = alpha_hw ? fminf(fmaxf(alpha_hw[idx], 0.0f), 1.0f) : 1.0f;
            float r = bg_r;
            float g = bg_g;
            float b = bg_b;
            if (a > 1e-4f) {
                float nx = normal_chw[idx];
                float ny = normal_chw[hw + idx];
                float nz = normal_chw[2 * hw + idx];
                const float len = sqrtf(nx * nx + ny * ny + nz * nz);
                if (len > 1e-4f) {
                    const float inv_l = 1.0f / len;
                    nx *= inv_l;
                    ny *= inv_l;
                    nz *= inv_l;
                    r = (nx * 0.5f + 0.5f) * a + bg_r * (1.0f - a);
                    g = (-ny * 0.5f + 0.5f) * a + bg_g * (1.0f - a);
                    b = (-nz * 0.5f + 0.5f) * a + bg_b * (1.0f - a);
                }
            }
            if (apply_mask_overlay_rgb(r, g, b, mask_hw, idx, mask_show_mode, three_band)) {
                out_rgba[idx] = make_uchar4(17, 18, 20, 255);
                return;
            }
            out_rgba[idx] = make_uchar4(to_u8(r), to_u8(g), to_u8(b), 255);
        }

        __global__ void alpha_to_rgba8_kernel(
            const float* __restrict__ alpha_hw,
            uchar4* __restrict__ out_rgba,
            const int width,
            const int height) {
            const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            const int hw = width * height;
            if (idx >= hw)
                return;
            const uint8_t v = to_u8(alpha_hw[idx]);
            out_rgba[idx] = make_uchar4(v, v, v, 255);
        }

        __global__ void clear_pc_zbuffer_kernel(
            unsigned long long* __restrict__ zcol,
            const int hw,
            const uint32_t bg_rgba_packed) {
            const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (idx >= hw)
                return;
            constexpr unsigned long long kMaxDepth = 0x7F7FFFFFULL;
            zcol[idx] = (kMaxDepth << 32) | static_cast<unsigned long long>(bg_rgba_packed);
        }

        struct CamProj {
            float r[9];
            float t[3];
            float fx, fy, cx, cy;
            int w, h;
            int radius;
            int proj_mode;
        };

        __host__ __forceinline__ CamProj make_cam_proj(
            const float* r_w2c,
            const float* t_w2c,
            const float fx,
            const float fy,
            const float cx,
            const float cy,
            const int width,
            const int height,
            const int point_radius,
            const int proj_mode) {
            CamProj cam{};
            for (int i = 0; i < 9; ++i)
                cam.r[i] = r_w2c[i];
            for (int i = 0; i < 3; ++i)
                cam.t[i] = t_w2c[i];
            cam.fx = fx;
            cam.fy = fy;
            cam.cx = cx;
            cam.cy = cy;
            cam.w = width;
            cam.h = height;
            cam.radius = point_radius < 0 ? 0 : (point_radius > 3 ? 3 : point_radius);
            cam.proj_mode = proj_mode;
            return cam;
        }

        __device__ __forceinline__ void splat_projected_point(
            const float x,
            const float y,
            const float z,
            const uint32_t r,
            const uint32_t g,
            const uint32_t b,
            const CamProj& cam,
            unsigned long long* __restrict__ zcol) {
            const float xc = cam.r[0] * x + cam.r[1] * y + cam.r[2] * z + cam.t[0];
            const float yc = cam.r[3] * x + cam.r[4] * y + cam.r[5] * z + cam.t[1];
            const float zc = cam.r[6] * x + cam.r[7] * y + cam.r[8] * z + cam.t[2];
            if (!isfinite(xc) || !isfinite(yc) || !isfinite(zc))
                return;

            int px = 0;
            int py = 0;
            float depth = zc;
            if (cam.proj_mode == 1) {
                const float dist = sqrtf(xc * xc + yc * yc + zc * zc);
                if (!(dist > 0.05f))
                    return;
                const float r_xy = hypotf(xc, yc);
                const float theta = atan2f(r_xy, zc);
                if (!(theta < 3.13f))
                    return;
                const float scale = (r_xy > 1e-6f) ? (theta / r_xy) : 0.0f;
                px = static_cast<int>(lrintf(cam.fx * scale * xc + cam.cx));
                py = static_cast<int>(lrintf(cam.cy + cam.fy * scale * yc));
                depth = dist;
            } else if (cam.proj_mode == 2) {
                const float dist = sqrtf(xc * xc + yc * yc + zc * zc);
                if (!(dist > 0.05f))
                    return;
                constexpr float kInvTwoPi = 0.15915494309189534f;
                constexpr float kInvPi = 0.31830988618379067f;
                const float az = atan2f(xc, zc);
                const float el = asinf(fminf(fmaxf(yc / dist, -1.0f), 1.0f));
                px = static_cast<int>(lrintf((az * kInvTwoPi + 0.5f) * static_cast<float>(cam.w)));
                py = static_cast<int>(lrintf((el * kInvPi + 0.5f) * static_cast<float>(cam.h)));
                depth = dist;
            } else {
                if (!(zc > 0.05f))
                    return;
                const float inv_z = 1.0f / zc;
                px = static_cast<int>(lrintf(cam.fx * xc * inv_z + cam.cx));
                py = static_cast<int>(lrintf(cam.cy + cam.fy * yc * inv_z));
            }
            if (px < -cam.radius || px >= cam.w + cam.radius ||
                py < -cam.radius || py >= cam.h + cam.radius)
                return;

            const uint32_t packed_col = r | (g << 8) | (b << 16) | (255u << 24);
            const unsigned long long key =
                (static_cast<unsigned long long>(__float_as_uint(depth)) << 32) |
                static_cast<unsigned long long>(packed_col);

            for (int dy = -cam.radius; dy <= cam.radius; ++dy) {
                const int yy = py + dy;
                if (yy < 0 || yy >= cam.h)
                    continue;
                for (int dx = -cam.radius; dx <= cam.radius; ++dx) {
                    const int xx = px + dx;
                    if (xx < 0 || xx >= cam.w)
                        continue;
                    atomicMin(&zcol[yy * cam.w + xx], key);
                }
            }
        }

        __global__ void splat_point_cloud_kernel(
            const float* __restrict__ means,
            const void* __restrict__ colors,
            const bool colors_u8,
            const int n_points,
            const CamProj cam,
            unsigned long long* __restrict__ zcol) {
            const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (idx >= n_points)
                return;

            uint32_t r = 210, g = 215, b = 225;
            if (colors) {
                if (colors_u8) {
                    const auto* c8 = static_cast<const uint8_t*>(colors);
                    r = c8[idx * 3 + 0];
                    g = c8[idx * 3 + 1];
                    b = c8[idx * 3 + 2];
                } else {
                    const auto* cf = static_cast<const float*>(colors);
                    r = to_u8(cf[idx * 3 + 0]);
                    g = to_u8(cf[idx * 3 + 1]);
                    b = to_u8(cf[idx * 3 + 2]);
                }
            }
            splat_projected_point(
                means[idx * 3 + 0], means[idx * 3 + 1], means[idx * 3 + 2],
                r, g, b, cam, zcol);
        }

        __global__ void splat_gaussian_centers_kernel(
            const float* __restrict__ means,
            const float* __restrict__ sh0_rgb,
            const float* __restrict__ opacity_raw,
            const uint8_t* __restrict__ deleted_mask,
            const int n_points,
            const CamProj cam,
            unsigned long long* __restrict__ zcol) {
            const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (idx >= n_points)
                return;
            if (deleted_mask && deleted_mask[idx] != 0)
                return;
            if (opacity_raw) {
                const float opac = 1.0f / (1.0f + __expf(-opacity_raw[idx]));
                if (!(opac >= (1.0f / 255.0f)))
                    return;
            }

            uint32_t r = 210, g = 215, b = 225;
            if (sh0_rgb) {
                constexpr float kShC0 = 0.28209479177387814f;
                r = to_u8(sh0_rgb[idx * 3 + 0] * kShC0 + 0.5f);
                g = to_u8(sh0_rgb[idx * 3 + 1] * kShC0 + 0.5f);
                b = to_u8(sh0_rgb[idx * 3 + 2] * kShC0 + 0.5f);
            }
            splat_projected_point(
                means[idx * 3 + 0], means[idx * 3 + 1], means[idx * 3 + 2],
                r, g, b, cam, zcol);
        }

        __global__ void resolve_pc_zbuffer_kernel(
            const unsigned long long* __restrict__ zcol,
            uchar4* __restrict__ out_rgba,
            const int hw) {
            const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (idx >= hw)
                return;
            const uint32_t c = static_cast<uint32_t>(zcol[idx] & 0xFFFFFFFFULL);
            out_rgba[idx] = make_uchar4(
                static_cast<uint8_t>(c & 0xFFu),
                static_cast<uint8_t>((c >> 8) & 0xFFu),
                static_cast<uint8_t>((c >> 16) & 0xFFu),
                255);
        }

        __global__ void error_heatmap_rgba8_kernel(
            const float* __restrict__ render_chw,
            const float* __restrict__ gt_chw,
            const float* __restrict__ mask_hw,
            uchar4* __restrict__ out_rgba,
            const int hw,
            const float gain,
            const int mask_show_mode,
            const bool three_band) {
            const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (idx >= hw)
                return;
            const float dr = fabsf(render_chw[idx] - gt_chw[idx]);
            const float dg = fabsf(render_chw[hw + idx] - gt_chw[hw + idx]);
            const float db = fabsf(render_chw[2 * hw + idx] - gt_chw[2 * hw + idx]);
            const float mae = ((dr + dg + db) * (1.0f / 3.0f)) * gain;
            const float3 col = turbo_colormap(mae);
            float r = col.x;
            float g = col.y;
            float b = col.z;
            if (apply_mask_overlay_rgb(r, g, b, mask_hw, idx, mask_show_mode, three_band)) {
                out_rgba[idx] = make_uchar4(17, 18, 20, 255);
                return;
            }
            out_rgba[idx] = make_uchar4(to_u8(r), to_u8(g), to_u8(b), 255);
        }

        __global__ void mask_overlay_rgba8_kernel(
            const float* __restrict__ mask_hw,
            const float* __restrict__ gt_chw,
            uchar4* __restrict__ out_rgba,
            const int hw,
            const bool three_band) {
            const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (idx >= hw)
                return;
            const float m = mask_hw[idx];
            float r = gt_chw ? gt_chw[idx] : m;
            float g = gt_chw ? gt_chw[hw + idx] : m;
            float b = gt_chw ? gt_chw[2 * hw + idx] : m;

            if (three_band) {
                if (m < kGuiMaskSegmentMin) {
                    // 0 Ignore band -> red tint
                    r = r * 0.45f + 0.55f;
                    g = g * 0.45f + 0.12f;
                    b = b * 0.45f + 0.12f;
                } else if (m <= kGuiMaskKeepMin) {
                    // 128 Sky band -> sky-blue tint
                    r = r * 0.45f + 0.12f;
                    g = g * 0.45f + 0.38f;
                    b = b * 0.45f + 0.55f;
                } else if (m <= kGuiMaskInBoxKeepMin) {
                    // 176 Exterior Transition band -> amber tint
                    r = r * 0.45f + 0.52f;
                    g = g * 0.45f + 0.36f;
                    b = b * 0.45f + 0.10f;
                } else if (m <= kGuiMaskSolidMin) {
                    // 192 In-Box Transition band -> subtle teal tint
                    r = r * 0.72f + 0.06f;
                    g = g * 0.72f + 0.22f;
                    b = b * 0.72f + 0.20f;
                }
            } else if (m < 0.5f) {
                // Masked out -> red tint
                r = r * 0.45f + 0.55f;
                g = g * 0.45f + 0.12f;
                b = b * 0.45f + 0.12f;
            }
            out_rgba[idx] = make_uchar4(to_u8(r), to_u8(g), to_u8(b), 255);
        }

        __global__ void rgb_masked_to_rgba8_kernel(
            const float* __restrict__ rgb_chw,
            const float* __restrict__ mask_hw,
            uchar4* __restrict__ out_rgba,
            const int hw,
            const int mask_show_mode,
            const bool three_band) {
            const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (idx >= hw)
                return;
            float r = rgb_chw[idx];
            float g = rgb_chw[hw + idx];
            float b = rgb_chw[2 * hw + idx];
            if (apply_mask_overlay_rgb(r, g, b, mask_hw, idx, mask_show_mode, three_band)) {
                out_rgba[idx] = make_uchar4(17, 18, 20, 255);
                return;
            }
            out_rgba[idx] = make_uchar4(to_u8(r), to_u8(g), to_u8(b), 255);
        }

        __global__ void u8_chw_masked_to_rgba8_kernel(
            const uint8_t* __restrict__ rgb_chw,
            const float* __restrict__ mask_hw,
            uchar4* __restrict__ out_rgba,
            const int hw,
            const int mask_show_mode,
            const bool three_band) {
            const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (idx >= hw)
                return;
            constexpr float kInv255 = 1.0f / 255.0f;
            float r = static_cast<float>(rgb_chw[idx]) * kInv255;
            float g = static_cast<float>(rgb_chw[hw + idx]) * kInv255;
            float b = static_cast<float>(rgb_chw[2 * hw + idx]) * kInv255;
            if (apply_mask_overlay_rgb(r, g, b, mask_hw, idx, mask_show_mode, three_band)) {
                out_rgba[idx] = make_uchar4(17, 18, 20, 255);
                return;
            }
            out_rgba[idx] = make_uchar4(to_u8(r), to_u8(g), to_u8(b), 255);
        }
    } // namespace

    void launch_rgb_chw_to_rgba8(
        const float* rgb_chw, uchar4* out_rgba, int width, int height, cudaStream_t stream) {
        const int hw = width * height;
        if (hw <= 0)
            return;
        constexpr int kBlock = 256;
        rgb_chw_to_rgba8_kernel<<<(hw + kBlock - 1) / kBlock, kBlock, 0, stream>>>(
            rgb_chw, out_rgba, width, height);
    }

    void launch_rgb_hwc_to_rgba8(
        const float* rgb_hwc, uchar4* out_rgba, int width, int height, cudaStream_t stream) {
        const int hw = width * height;
        if (hw <= 0)
            return;
        constexpr int kBlock = 256;
        rgb_hwc_to_rgba8_kernel<<<(hw + kBlock - 1) / kBlock, kBlock, 0, stream>>>(
            rgb_hwc, out_rgba, width, height);
    }

    void launch_depth_to_turbo_rgba8(
        const float* depth_hw, const float* alpha_hw, const float* mask_hw, uchar4* out_rgba,
        int width, int height, float near_d, float far_d, int mask_show_mode, bool three_band, cudaStream_t stream) {
        const int hw = width * height;
        if (hw <= 0)
            return;
        const float inv_range = 1.0f / fmaxf(far_d - near_d, 1e-5f);
        constexpr int kBlock = 256;
        depth_to_turbo_rgba8_kernel<<<(hw + kBlock - 1) / kBlock, kBlock, 0, stream>>>(
            depth_hw, alpha_hw, mask_hw, out_rgba, width, height, near_d, inv_range, mask_show_mode, three_band);
    }

    void launch_normal_chw_to_rgba8(
        const float* normal_chw, const float* alpha_hw, const float* mask_hw, uchar4* out_rgba,
        int width, int height, int mask_show_mode, bool three_band, cudaStream_t stream) {
        const int hw = width * height;
        if (hw <= 0)
            return;
        constexpr int kBlock = 256;
        normal_chw_to_rgba8_kernel<<<(hw + kBlock - 1) / kBlock, kBlock, 0, stream>>>(
            normal_chw, alpha_hw, mask_hw, out_rgba, width, height, mask_show_mode, three_band);
    }

    void launch_alpha_to_rgba8(
        const float* alpha_hw, uchar4* out_rgba, int width, int height, cudaStream_t stream) {
        const int hw = width * height;
        if (hw <= 0)
            return;
        constexpr int kBlock = 256;
        alpha_to_rgba8_kernel<<<(hw + kBlock - 1) / kBlock, kBlock, 0, stream>>>(
            alpha_hw, out_rgba, width, height);
    }

    void launch_point_cloud_splat(
        const float* means_xyz,
        const void* colors,
        bool colors_u8,
        int n_points,
        const float* r_w2c,
        const float* t_w2c,
        float fx,
        float fy,
        float cx,
        float cy,
        int width,
        int height,
        int point_radius,
        int proj_mode,
        uint32_t bg_rgba_packed,
        unsigned long long* zbuffer_scratch,
        uchar4* out_rgba,
        cudaStream_t stream) {
        const int hw = width * height;
        if (hw <= 0 || !zbuffer_scratch || !out_rgba)
            return;

        constexpr int kBlock = 256;
        clear_pc_zbuffer_kernel<<<(hw + kBlock - 1) / kBlock, kBlock, 0, stream>>>(
            zbuffer_scratch, hw, bg_rgba_packed);

        if (means_xyz && n_points > 0) {
            const CamProj cam = make_cam_proj(r_w2c, t_w2c, fx, fy, cx, cy, width, height, point_radius, proj_mode);
            splat_point_cloud_kernel<<<(n_points + kBlock - 1) / kBlock, kBlock, 0, stream>>>(
                means_xyz, colors, colors_u8, n_points, cam, zbuffer_scratch);
        }

        resolve_pc_zbuffer_kernel<<<(hw + kBlock - 1) / kBlock, kBlock, 0, stream>>>(
            zbuffer_scratch, out_rgba, hw);
    }

    void launch_gaussian_point_cloud_splat(
        const float* means_xyz,
        const float* sh0_rgb,
        const float* opacity_raw,
        const uint8_t* deleted_mask,
        int n_points,
        const float* r_w2c,
        const float* t_w2c,
        float fx,
        float fy,
        float cx,
        float cy,
        int width,
        int height,
        int point_radius,
        int proj_mode,
        uint32_t bg_rgba_packed,
        unsigned long long* zbuffer_scratch,
        uchar4* out_rgba,
        cudaStream_t stream) {
        const int hw = width * height;
        if (hw <= 0 || !zbuffer_scratch || !out_rgba)
            return;

        constexpr int kBlock = 256;
        clear_pc_zbuffer_kernel<<<(hw + kBlock - 1) / kBlock, kBlock, 0, stream>>>(
            zbuffer_scratch, hw, bg_rgba_packed);

        if (means_xyz && n_points > 0) {
            const CamProj cam = make_cam_proj(r_w2c, t_w2c, fx, fy, cx, cy, width, height, point_radius, proj_mode);
            splat_gaussian_centers_kernel<<<(n_points + kBlock - 1) / kBlock, kBlock, 0, stream>>>(
                means_xyz, sh0_rgb, opacity_raw, deleted_mask, n_points, cam, zbuffer_scratch);
        }

        resolve_pc_zbuffer_kernel<<<(hw + kBlock - 1) / kBlock, kBlock, 0, stream>>>(
            zbuffer_scratch, out_rgba, hw);
    }

    void launch_error_heatmap_rgba8(
        const float* render_chw, const float* gt_chw, const float* mask_hw, uchar4* out_rgba,
        int width, int height, float gain, int mask_show_mode, bool three_band, cudaStream_t stream) {
        const int hw = width * height;
        if (hw <= 0 || !render_chw || !gt_chw || !out_rgba)
            return;
        constexpr int kBlock = 256;
        error_heatmap_rgba8_kernel<<<(hw + kBlock - 1) / kBlock, kBlock, 0, stream>>>(
            render_chw, gt_chw, mask_hw, out_rgba, hw, gain, mask_show_mode, three_band);
    }

    void launch_mask_to_rgba8(
        const float* mask_hw, const float* gt_chw, uchar4* out_rgba,
        int width, int height, bool three_band, cudaStream_t stream) {
        const int hw = width * height;
        if (hw <= 0 || !mask_hw || !out_rgba)
            return;
        constexpr int kBlock = 256;
        mask_overlay_rgba8_kernel<<<(hw + kBlock - 1) / kBlock, kBlock, 0, stream>>>(
            mask_hw, gt_chw, out_rgba, hw, three_band);
    }

    void launch_rgb_masked_to_rgba8(
        const float* rgb_chw, const float* mask_hw, uchar4* out_rgba,
        int width, int height, int mask_show_mode, bool three_band, cudaStream_t stream) {
        const int hw = width * height;
        if (hw <= 0 || !rgb_chw || !out_rgba)
            return;
        constexpr int kBlock = 256;
        rgb_masked_to_rgba8_kernel<<<(hw + kBlock - 1) / kBlock, kBlock, 0, stream>>>(
            rgb_chw, mask_hw, out_rgba, hw, mask_show_mode, three_band);
    }

    void launch_u8_chw_masked_to_rgba8(
        const uint8_t* rgb_chw, const float* mask_hw, uchar4* out_rgba,
        int width, int height, int mask_show_mode, bool three_band, cudaStream_t stream) {
        const int hw = width * height;
        if (hw <= 0 || !rgb_chw || !out_rgba)
            return;
        constexpr int kBlock = 256;
        u8_chw_masked_to_rgba8_kernel<<<(hw + kBlock - 1) / kBlock, kBlock, 0, stream>>>(
            rgb_chw, mask_hw, out_rgba, hw, mask_show_mode, three_band);
    }

} // namespace geosun::splat::gui::cuda_kernels
