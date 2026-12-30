// SPDX-License-Identifier: GPL-3.0-or-later
#include "../components/calibration_correction.hpp"
#include "core/cuda_error.hpp"
#include "core/memory_pressure.hpp"
#include "kernel_stream.hpp"
#include "training/kernels/ssim.cuh"
#include "mask_preprocess.hpp"
#include "normal_loss.hpp"
#include <algorithm>
#include <cuda_fp16.h>

namespace geosun::splat::training {
    using namespace core;
    namespace {
        using Tile = CalibrationCorrection::Tile;
        constexpr int threads = 128, chunk = 512;
        constexpr int partial_size = 4 * 5 + 1; // Four corner systems and an exact residual-presence bit.
        constexpr float epsilon = .03f;
        // One solver for training and the scoring alignment; only the share of each step they take differs.
        struct Solver {
            float smoothness, prior, damping, max_pixels;
            float reach = 0; // Largest displacement as a share of the image's short side; zero is unlimited.
        };
        // A photo the scene cannot explain (occluded, defocused) must not drift without limit.
        constexpr Solver constants{.05f, .01f, .1f, 1.5f, .05f};

        struct Location {
            int cell;
            float u, v, x, y;
            __device__ float weight(int k) const {
                return (k & 1 ? u : 1 - u) * (k & 2 ? v : 1 - v);
            }
        };
        __device__ Location locate(const Tile t, int x, int y, const float2* row) {
            const int side = t.side, cells = side - 1;
            // An exact cell boundary must agree with the integer partition used by the reduction.
            const float gx = __fdiv_rn((x + .5f) * cells, float(t.width));
            const float gy = __fdiv_rn((y + .5f) * cells, float(t.height));
            const int i = min(int(gx), cells - 1), j = min(int(gy), cells - 1);
            Location p{i + j * side, gx - i, gy - j, float(x), float(y)};
            float dx = 0, dy = 0;
            for (int k = 0; k < 4; ++k) {
                const auto d = row[p.cell + (k & 1) + (k >> 1) * side];
                dx += p.weight(k) * d.x;
                dy += p.weight(k) * d.y;
            }
            p.x += dx * t.sx;
            p.y += dy * t.sy;
            return p;
        }
        // A panorama continues across its left and right edge; rows, and the columns of other images, end there.
        __device__ int column(Tile t, int x) {
            return t.wrap ? (x % t.width + t.width) % t.width : min(max(x, 0), t.width - 1);
        }
        __device__ int line(Tile t, int y) {
            return min(max(y, 0), t.height - 1);
        }
        // The pixel left of and above a sample inside the photograph and the fractions towards the next ones.
        struct Source {
            int x, y;
            float u, v;
        };
        __device__ bool source(Location p, Tile t, Source& s) {
            if (!(p.y >= 0 && p.y <= t.height - 1))
                return false;
            float x = p.x;
            if (t.wrap) {
                if (!isfinite(x))
                    return false;
                x -= floorf(x / t.width) * t.width;
                if (x >= t.width)
                    x -= t.width;
            } else if (!(x >= 0 && x <= t.width - 1)) {
                return false;
            }
            s = {int(x), int(p.y), 0, 0};
            s.u = x - s.x;
            s.v = p.y - s.y;
            return true;
        }
        constexpr int kMaxSmemRowPoints = 256;

        __device__ __forceinline__ const float2* load_row_to_smem(
            const float2* __restrict__ row,
            float2* __restrict__ s_row,
            const int side) {
            const int points = side * side;
            if (points <= kMaxSmemRowPoints) {
                for (int i = static_cast<int>(threadIdx.x); i < points; i += static_cast<int>(blockDim.x)) {
                    s_row[i] = row[i];
                }
                __syncthreads();
                return s_row;
            }
            return row;
        }

        __device__ __forceinline__ void cubic_weights(const float f, float (&w)[4]) {
            const float f2 = f * f;
            const float f3 = f2 * f;
            w[0] = 0.5f * (-f + 2.0f * f2 - f3);
            w[1] = 1.0f + 0.5f * (-5.0f * f2 + 3.0f * f3);
            w[2] = 0.5f * (f + 4.0f * f2 - 3.0f * f3);
            w[3] = 0.5f * (-f2 + f3);
        }

        __device__ __forceinline__ float dot4(const float (&w)[4],
                                              const float a, const float b, const float c, const float d) {
            return __fmaf_rn(w[0], a, __fmaf_rn(w[1], b, __fmaf_rn(w[2], c, w[3] * d)));
        }

        __device__ float cubic(float a, float b, float c, float d, float f) {
            return b + .5f * f * ((c - a) + f * ((2 * a - 5 * b + 4 * c - d) + f * (3 * (b - c) + d - a)));
        }
        struct Maps {
            const void* mask;
            void* out_mask;
            bool mask_float;
            bool mask_segment_and_ignore = false;
            const void* structure;
            bool structure_u8 = false;
            float* out_structure;
            const void* edge;
            bool edge_fp16 = false;
            float* out_edge;
            const float *alpha, *background, *stable_background;
            bool background_image;
            float* stable;
        };
        template <typename T>
        __device__ __forceinline__ float decode_map_tap(const T v) {
            if constexpr (std::is_same_v<T, __half>)
                return __half2float(v);
            else if constexpr (std::is_same_v<T, uint8_t>)
                return static_cast<float>(v) * (4.0f / 255.0f);
            else
                return v;
        }
        template <typename T>
        __device__ float linear(const T* src, Tile t, Source s) {
            const int x1 = column(t, s.x + 1), y1 = line(t, s.y + 1);
            const float top = (1 - s.u) * decode_map_tap(src[s.y * t.width + s.x]) +
                              s.u * decode_map_tap(src[s.y * t.width + x1]);
            const float bottom = (1 - s.u) * decode_map_tap(src[y1 * t.width + s.x]) +
                                 s.u * decode_map_tap(src[y1 * t.width + x1]);
            return (1 - s.v) * top + s.v * bottom;
        }
        // Catmull-Rom through the 4 x 4 taps, clamped to the range of the 2 x 2 cell around the sample: past a hard
        // edge the spline overshoots to values that no render can match.
        template <class Read>
        __device__ __forceinline__ float sample_cubic(Source s, Tile t, Read read) {
            if (s.u == 0 && s.v == 0)
                return read(s.y * t.width + s.x);
            const int x0 = column(t, s.x - 1);
            const int x1 = column(t, s.x);
            const int x2 = column(t, s.x + 1);
            const int x3 = column(t, s.x + 2);
            float lines[4];
            float low = 0.0f;
            float high = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int row = line(t, s.y + j - 1) * t.width;
                const float t0 = read(row + x0);
                const float t1 = read(row + x1);
                const float t2 = read(row + x2);
                const float t3 = read(row + x3);
                if (j == 1) {
                    low = fminf(t1, t2);
                    high = fmaxf(t1, t2);
                } else if (j == 2) {
                    low = fminf(low, fminf(t1, t2));
                    high = fmaxf(high, fmaxf(t1, t2));
                }
                lines[j] = cubic(t0, t1, t2, t3, s.u);
            }
            const float value = cubic(lines[0], lines[1], lines[2], lines[3], s.v);
            return fminf(fmaxf(value, low), high);
        }
        __device__ __forceinline__ bool mask_at_valid(const Maps& maps, int i) {
            if (!maps.mask)
                return true;
            return maps.mask_float ? static_cast<const float*>(maps.mask)[i] > 0.f
                                   : static_cast<const uint8_t*>(maps.mask)[i] > 0;
        }
        __device__ __forceinline__ int mask_band(const Maps& maps, int i) {
            if (!maps.mask)
                return 3;
            const float v = maps.mask_float
                                ? static_cast<const float*>(maps.mask)[i]
                                : static_cast<float>(static_cast<const uint8_t*>(maps.mask)[i]) * (1.f / 255.f);
            if (v > kernels::kMaskInBoxKeepMin)
                return 3;
            if (v > kernels::kMaskKeepMin)
                return 2;
            if (v >= kernels::kMaskSegmentMin)
                return 1;
            return 0;
        }
        template <class Read, class Valid>
        __device__ __forceinline__ float sample_cubic_masked(Source s, Tile t, Read read, Valid is_valid, float fallback) {
            if (s.u == 0 && s.v == 0) {
                const int idx = s.y * t.width + s.x;
                return is_valid(idx) ? read(idx) : fallback;
            }
            const int x0 = column(t, s.x - 1);
            const int x1 = column(t, s.x);
            const int x2 = column(t, s.x + 1);
            const int x3 = column(t, s.x + 2);
            float lines[4];
            float low = 0.0f;
            float high = 0.0f;
            float bilin_sum = 0.0f;
            float bilin_w = 0.0f;
            float valid_sum = 0.0f;
            int valid_count = 0;
            bool all_valid = true;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int row = line(t, s.y + j - 1) * t.width;
                const int xs[4] = {x0, x1, x2, x3};
                float taps[4];
                bool valids[4];
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const int idx = row + xs[k];
                    valids[k] = is_valid(idx);
                    taps[k] = valids[k] ? read(idx) : 0.0f;
                    all_valid &= valids[k];
                    if (valids[k]) {
                        valid_sum += taps[k];
                        ++valid_count;
                    }
                }
                if (j == 1 || j == 2) {
                    const float wy = (j == 1) ? (1.0f - s.v) : s.v;
                    if (valids[1]) {
                        const float w = (1.0f - s.u) * wy;
                        bilin_sum += w * taps[1];
                        bilin_w += w;
                    }
                    if (valids[2]) {
                        const float w = s.u * wy;
                        bilin_sum += w * taps[2];
                        bilin_w += w;
                    }
                }
                if (j == 1) {
                    low = fminf(taps[1], taps[2]);
                    high = fmaxf(taps[1], taps[2]);
                } else if (j == 2) {
                    low = fminf(low, fminf(taps[1], taps[2]));
                    high = fmaxf(high, fmaxf(taps[1], taps[2]));
                }
                lines[j] = cubic(taps[0], taps[1], taps[2], taps[3], s.u);
            }
            if (all_valid) {
                const float value = cubic(lines[0], lines[1], lines[2], lines[3], s.v);
                return fminf(fmaxf(value, low), high);
            }
            if (bilin_w > 0.0f)
                return bilin_sum / bilin_w;
            if (valid_count > 0)
                return valid_sum / static_cast<float>(valid_count);
            return fallback;
        }
        template <class Pixel, bool HasMask, bool HasAlpha>
        __global__ __launch_bounds__(256, (HasAlpha || (HasMask && sizeof(Pixel) > 1)) ? 2 : 4) void sample(Tile t, const Pixel* __restrict__ src,
                                                         const float* __restrict__ render,
                                                         const float2* __restrict__ row,
                                                         float* __restrict__ output, Maps maps) {
            __shared__ float2 s_row[kMaxSmemRowPoints];
            const float2* const row_ptr = load_row_to_smem(row, s_row, t.side);

            const int n = t.w * t.h, a = blockIdx.x * blockDim.x + threadIdx.x;
            if (a >= n)
                return;
            const int ay = a / t.w;
            const int ax = a - ay * t.w;
            const auto p = locate(t, ax + t.x, ay + t.y, row_ptr);
            Source s{};
            const bool valid = source(p, t, s);
            const int pixels = t.width * t.height, dest = (ay + t.y) * t.width + ax + t.x;

            int q = 0;
            int target_band = 2;
            if constexpr (HasMask) {
                // Edge-clamp the warped mask instead of zeroing OOB pixels, so segmented foregrounds
                // touching the frame border are not carved by mask opacity penalties.
                const int qy = line(t, static_cast<int>(floorf(p.y + .5f)));
                const int qx = column(t, static_cast<int>(floorf(p.x + .5f)));
                q = qy * t.width + qx;
                if (maps.mask_segment_and_ignore)
                    target_band = mask_band(maps, q);
            }
            const auto tap_valid = [&](const int i) -> bool {
                if constexpr (!HasMask) {
                    return true;
                } else {
                    if (!maps.mask_segment_and_ignore)
                        return mask_at_valid(maps, i);
                    return target_band > 0 && mask_band(maps, i) == target_band;
                }
            };

            constexpr float scale = sizeof(Pixel) == 1 ? (1.f / 255.f) : 1.f;
            const bool exact_tap = valid && (s.u == 0.0f && s.v == 0.0f);
            int xs[4] = {0, 0, 0, 0};
            int rows[4] = {0, 0, 0, 0};
            float wx[4] = {0.0f, 1.0f, 0.0f, 0.0f};
            float wy[4] = {0.0f, 1.0f, 0.0f, 0.0f};
            uint32_t valid_bits = 0xffffu;
            float bilin_w = 0.0f;
            int valid_count = 16;
            bool exact_valid = true;

            if (valid) {
                if (exact_tap) {
                    if constexpr (HasMask) {
                        exact_valid = tap_valid(s.y * t.width + s.x);
                    }
                } else {
                    xs[0] = column(t, s.x - 1);
                    xs[1] = column(t, s.x);
                    xs[2] = column(t, s.x + 1);
                    xs[3] = column(t, s.x + 2);
                    rows[0] = line(t, s.y - 1) * t.width;
                    rows[1] = line(t, s.y) * t.width;
                    rows[2] = line(t, s.y + 1) * t.width;
                    rows[3] = line(t, s.y + 2) * t.width;
                    cubic_weights(s.u, wx);
                    cubic_weights(s.v, wy);
                    if constexpr (HasMask) {
                        valid_bits = 0u;
                        valid_count = 0;
                        bilin_w = 0.0f;
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const float bwy = (j == 1) ? (1.0f - s.v) : s.v;
#pragma unroll
                            for (int k = 0; k < 4; ++k) {
                                if (tap_valid(rows[j] + xs[k])) {
                                    valid_bits |= (1u << (j * 4 + k));
                                    ++valid_count;
                                    if ((j == 1 || j == 2) && (k == 1 || k == 2)) {
                                        bilin_w += ((k == 1) ? (1.0f - s.u) : s.u) * bwy;
                                    }
                                }
                            }
                        }
                    }
                }
            }

            const bool all_valid = !HasMask || (valid_bits == 0xffffu);

            auto eval_channel = [&](const Pixel* __restrict__ plane, const float bg, const bool use_bg,
                                    const int c) -> float {
                auto read_tap = [&](const int idx) -> float {
                    const float px = static_cast<float>(plane[idx]) * scale;
                    if constexpr (HasAlpha) {
                        if (use_bg) {
                            const float al = fminf(fmaxf(maps.alpha[idx], 0.f), 1.f);
                            return __fmaf_rn(px - bg, al, bg);
                        }
                    }
                    return px;
                };

                if (!valid) {
                    return render[c * n + a];
                }
                if (exact_tap) {
                    if constexpr (HasMask) {
                        if (!exact_valid)
                            return render[c * n + a];
                    }
                    return read_tap(s.y * t.width + s.x);
                }
                if (all_valid) {
                    float lines[4];
                    float low = 0.0f, high = 0.0f;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int r = rows[j];
                        const float t0 = read_tap(r + xs[0]);
                        const float t1 = read_tap(r + xs[1]);
                        const float t2 = read_tap(r + xs[2]);
                        const float t3 = read_tap(r + xs[3]);
                        if (j == 1) {
                            low = fminf(t1, t2);
                            high = fmaxf(t1, t2);
                        } else if (j == 2) {
                            low = fminf(low, fminf(t1, t2));
                            high = fmaxf(high, fmaxf(t1, t2));
                        }
                        lines[j] = dot4(wx, t0, t1, t2, t3);
                    }
                    const float val = dot4(wy, lines[0], lines[1], lines[2], lines[3]);
                    return fminf(fmaxf(val, low), high);
                }
                // Masked boundary fallback: bilin over 2x2 valid inner taps, else mean of 4x4 valid taps, else render.
                if (bilin_w > 0.0f) {
                    float sum = 0.0f;
                    const float w11 = (1.0f - s.u) * (1.0f - s.v);
                    const float w12 = s.u * (1.0f - s.v);
                    const float w21 = (1.0f - s.u) * s.v;
                    const float w22 = s.u * s.v;
                    if (valid_bits & (1u << (1 * 4 + 1))) sum += w11 * read_tap(rows[1] + xs[1]);
                    if (valid_bits & (1u << (1 * 4 + 2))) sum += w12 * read_tap(rows[1] + xs[2]);
                    if (valid_bits & (1u << (2 * 4 + 1))) sum += w21 * read_tap(rows[2] + xs[1]);
                    if (valid_bits & (1u << (2 * 4 + 2))) sum += w22 * read_tap(rows[2] + xs[2]);
                    return sum / bilin_w;
                }
                if (valid_count > 0) {
                    float sum = 0.0f;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int r = rows[j];
#pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            if (valid_bits & (1u << (j * 4 + k))) {
                                sum += read_tap(r + xs[k]);
                            }
                        }
                    }
                    return sum / static_cast<float>(valid_count);
                }
                return render[c * n + a];
            };

#pragma unroll
            for (int c = 0; c < 3; ++c) {
                const Pixel* const plane = src + c * pixels;
                float value;
                if constexpr (HasAlpha) {
                    const float bg = maps.background_image ? maps.background[c * pixels + dest] : maps.background[c];
                    value = eval_channel(plane, bg, true, c);
                    if (maps.stable) {
                        maps.stable[c * pixels + dest] = valid ? eval_channel(plane, maps.stable_background[c], true, c) : value;
                    }
                } else {
                    value = eval_channel(plane, 0.0f, false, c);
                }
                output[c * n + a] = value;
            }

            if constexpr (HasMask) {
                if (maps.mask_float)
                    static_cast<float*>(maps.out_mask)[a] = static_cast<const float*>(maps.mask)[q];
                else
                    static_cast<uint8_t*>(maps.out_mask)[a] = static_cast<const uint8_t*>(maps.mask)[q];
            }
            if (maps.structure)
                maps.out_structure[a] = valid ? (maps.structure_u8 ? linear(static_cast<const uint8_t*>(maps.structure), t, s)
                                                                   : linear(static_cast<const float*>(maps.structure), t, s))
                                              : 0;
            if (maps.edge)
                maps.out_edge[a] = valid ? (maps.edge_fp16 ? linear(static_cast<const __half*>(maps.edge), t, s)
                                                           : linear(static_cast<const float*>(maps.edge), t, s))
                                         : 0;
        }

        __global__ void preview_sample_kernel(
            Tile t, const float* src, const float2* row, float* output,
            const float* mask, float* out_mask, bool mask_segment_and_ignore) {
            const int n = t.width * t.height, a = blockIdx.x * blockDim.x + threadIdx.x;
            if (a >= n)
                return;
            const auto p = locate(t, a % t.width, a / t.width, row);
            Source s{};
            const bool valid = source(p, t, s);
            int q = 0;
            int target_band = 3;
            if (mask) {
                const int qy = line(t, static_cast<int>(floorf(p.y + .5f)));
                const int qx = column(t, static_cast<int>(floorf(p.x + .5f)));
                q = qy * t.width + qx;
                if (mask_segment_and_ignore) {
                    const float v = mask[q];
                    target_band = (v > kernels::kMaskInBoxKeepMin) ? 3
                                  : ((v > kernels::kMaskKeepMin) ? 2
                                     : ((v >= kernels::kMaskSegmentMin) ? 1 : 0));
                } else {
                    target_band = (mask[q] > 0.f) ? 1 : 0;
                }
            }
            const auto tap_valid = [&](int i) {
                if (!mask)
                    return true;
                if (mask_segment_and_ignore) {
                    const float v = mask[i];
                    const int b = (v > kernels::kMaskInBoxKeepMin) ? 3
                                  : ((v > kernels::kMaskKeepMin) ? 2
                                     : ((v >= kernels::kMaskSegmentMin) ? 1 : 0));
                    return b == target_band;
                }
                return (mask[i] > 0.f) == (target_band != 0);
            };
            for (int c = 0; c < 3; ++c) {
                const float* plane = src + c * n;
                float value = 0.0f;
                if (valid) {
                    const auto tap = [&](int i) { return plane[i]; };
                    if (mask)
                        value = sample_cubic_masked(s, t, tap, tap_valid, tap(s.y * t.width + s.x));
                    else
                        value = sample_cubic(s, t, tap);
                }
                output[c * n + a] = value;
            }
            if (mask && out_mask) {
                out_mask[a] = mask[q];
            }
        }

        __global__ void clear_outside_tile(Tile t, const float2* __restrict__ row, float* __restrict__ grad) {
            __shared__ float2 s_row[kMaxSmemRowPoints];
            const float2* const row_ptr = load_row_to_smem(row, s_row, t.side);
            const int n = t.w * t.h, a = blockIdx.x * blockDim.x + threadIdx.x;
            if (a >= n)
                return;
            const int ay = a / t.w;
            const int ax = a - ay * t.w;
            Source s{};
            if (source(locate(t, ax + t.x, ay + t.y, row_ptr), t, s))
                return;
            grad[0 * n + a] = 0.0f;
            grad[1 * n + a] = 0.0f;
            grad[2 * n + a] = 0.0f;
        }

        // The prior's own grid is a tile covering the whole photograph at the prior's resolution.
        template <int Channels>
        __global__ void follow_prior(Tile t, const float2* __restrict__ row,
                                     const float* __restrict__ src, float* __restrict__ output) {
            __shared__ float2 s_row[kMaxSmemRowPoints];
            const float2* const row_ptr = load_row_to_smem(row, s_row, t.side);

            const int n = t.w * t.h, a = blockIdx.x * blockDim.x + threadIdx.x;
            if (a >= n)
                return;
            const int ay = a / t.w;
            const int ax = a - ay * t.w;
            Source s{};
            const bool inside = source(locate(t, ax, ay, row_ptr), t, s);
            constexpr float kMinPriorNormSq = kernels::kNormalLossMinPriorNorm * kernels::kNormalLossMinPriorNorm;
            if (inside && s.u == 0.0f && s.v == 0.0f) {
                const int src_i = s.y * t.w + s.x;
                if constexpr (Channels == 1) {
                    const float v = src[src_i];
                    output[a] = (isfinite(v) && v > 0.0f) ? v : 0.0f;
                } else {
                    const float t0 = src[0 * n + src_i];
                    const float t1 = src[1 * n + src_i];
                    const float t2 = src[2 * n + src_i];
                    const float len_sq = t0 * t0 + t1 * t1 + t2 * t2;
                    if (isfinite(t0) && isfinite(t1) && isfinite(t2) && len_sq >= kMinPriorNormSq) {
                        const float norm = rsqrtf(len_sq);
                        output[0 * n + a] = t0 * norm;
                        output[1 * n + a] = t1 * norm;
                        output[2 * n + a] = t2 * norm;
                    } else {
                        output[0 * n + a] = 0.0f;
                        output[1 * n + a] = 0.0f;
                        output[2 * n + a] = 0.0f;
                    }
                }
                return;
            }
            float sum[Channels];
#pragma unroll
            for (int c = 0; c < Channels; ++c)
                sum[c] = 0.0f;
            float total = 0.0f;
            if (inside) {
                const int x0 = column(t, s.x);
                const int x1 = column(t, s.x + 1);
                const int y0 = line(t, s.y) * t.w;
                const int y1 = line(t, s.y + 1) * t.w;
                const float ws[4] = {(1.0f - s.u) * (1.0f - s.v), s.u * (1.0f - s.v),
                                     (1.0f - s.u) * s.v, s.u * s.v};
                const int idxs[4] = {y0 + x0, y0 + x1, y1 + x0, y1 + x1};
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float w = ws[k];
                    if (!(w > 0.0f))
                        continue;
                    const int i = idxs[k];
                    if constexpr (Channels == 1) {
                        const float v = src[i];
                        if (isfinite(v) && v > 0.0f) {
                            sum[0] += w * v;
                            total += w;
                        }
                    } else {
                        const float t0 = src[0 * n + i];
                        const float t1 = src[1 * n + i];
                        const float t2 = src[2 * n + i];
                        const float len_sq = t0 * t0 + t1 * t1 + t2 * t2;
                        if (isfinite(t0) && isfinite(t1) && isfinite(t2) && len_sq >= kMinPriorNormSq) {
                            sum[0] += w * t0;
                            sum[1] += w * t1;
                            sum[2] += w * t2;
                            total += w;
                        }
                    }
                }
            }
            if constexpr (Channels == 1) {
                output[a] = total > 0.0f ? (sum[0] / total) : 0.0f;
            } else {
                const float inv_t = total > 0.0f ? (1.0f / total) : 0.0f;
                const float s0 = sum[0] * inv_t;
                const float s1 = sum[1] * inv_t;
                const float s2 = sum[2] * inv_t;
                const float len_sq = s0 * s0 + s1 * s1 + s2 * s2;
                const float norm = len_sq > 0.0f ? rsqrtf(len_sq) : 1.0f;
                output[0 * n + a] = s0 * norm;
                output[1 * n + a] = s1 * norm;
                output[2 * n + a] = s2 * norm;
            }
        }

        // Each block owns four corners of a single cell. Only the update gathers across cells.
        __global__ void accumulate_tile(Tile t, const float2* __restrict__ row, const float* __restrict__ image,
                                        const float* __restrict__ rendered,
                                        const float* __restrict__ grad, const float* __restrict__ raw_grad,
                                        const void* __restrict__ weight, bool float_weight, float values,
                                        const float* __restrict__ values_device, int margin,
                                        float* __restrict__ partials, int chunks, bool first) {
            __shared__ float2 s_row[kMaxSmemRowPoints];
            const float2* const row_ptr = load_row_to_smem(row, s_row, t.side);

            const float normalization = values_device ? *values_device : values;
            const float neg_eps_norm = -epsilon * normalization;
            const int plane_stride = t.w * t.h;
            const int cells = t.side - 1;
            const int cell = blockIdx.y, col = cell % cells, r = cell / cells;
            const int x0 = (2 * col * t.width + cells - 1) / (2 * cells), x1 = (2 * (col + 1) * t.width + cells - 1) / (2 * cells);
            const int y0 = (2 * r * t.height + cells - 1) / (2 * cells), y1 = (2 * (r + 1) * t.height + cells - 1) / (2 * cells);
            // The loss's valid padding leaves the pixels this close to the tile's edge without a term of their own.
            const int mx = t.w > 2 * margin ? margin : 0, my = t.h > 2 * margin ? margin : 0;
            // A tile spanning a panorama's full width continues across the seam for the central differences.
            const bool seam = t.wrap && t.w == t.width;
            float sums[4][5]{};
            bool differs = false;
            const int cell_w = x1 - x0;
            const int cell_n = cell_w * (y1 - y0);
            for (int j = threadIdx.x; j < chunk; j += threads) {
                const int idx = chunk * blockIdx.x + j;
                if (idx >= cell_n)
                    break;
                const int cy = idx / cell_w;
                const int cx = idx - cy * cell_w;
                const int x = x0 + cx, y = y0 + cy;
                const int xx = x - t.x, yy = y - t.y;
                if (xx < 0 || yy < 0 || xx >= t.w || yy >= t.h)
                    continue;
                const int a = yy * t.w + xx;
                const auto p = locate(t, x, y, row_ptr);
                Source s{};
                if (!source(p, t, s))
                    continue;
                if ((!seam && (xx == 0 || xx == t.w - 1)) || yy == 0 || yy == t.h - 1)
                    continue;
                const int left = xx == 0 ? t.w - 1 : -1, right = xx == t.w - 1 ? 1 - t.w : 1;
                float w = 1;
                if (weight) {
                    const auto read_w = [&](int idx_w) {
                        return float_weight ? static_cast<const float*>(weight)[idx_w]
                                            : float(static_cast<const uint8_t*>(weight)[idx_w] > 0);
                    };
                    w = read_w(a);
                    if (!(w > 0) || !(read_w(a + left) > 0) || !(read_w(a + right) > 0) ||
                        !(read_w(a - t.w) > 0) || !(read_w(a + t.w) > 0))
                        continue;
                }
                float q[5]{}, ss = 0;
#pragma unroll
                for (int c = 0; c < 3; ++c) {
                    const int i = c * plane_stride + a;
                    const float dx = .5f * t.sx * (image[i + right] - image[i + left]);
                    const float dy = .5f * t.sy * (image[i + t.w] - image[i - t.w]);
                    const float residual = image[i] - rendered[i];
                    ss += residual * residual;
                    const float g = grad ? neg_eps_norm * (grad[i] + (raw_grad ? raw_grad[i] : 0.0f)) : residual;
                    q[0] += dx * g;
                    q[1] += dy * g;
                    q[2] += dx * dx;
                    q[3] += dx * dy;
                    q[4] += dy * dy;
                }
                if (!isfinite(ss))
                    continue;
                const float rho = epsilon * rsqrtf(ss / 3 + epsilon * epsilon);
                // Weighted least squares: a loss gradient already carries the pixel's weight, the curvature needs it too.
                const bool counted = xx >= mx && yy >= my && xx < t.w - mx && yy < t.h - my;
                const float curvature = counted ? rho * w : 0.f;
                for (int f = 2; f < 5; ++f)
                    q[f] *= curvature;
                if (!grad)
                    for (int f = 0; f < 2; ++f)
                        q[f] *= rho * w;
                if (!(isfinite(q[0]) && isfinite(q[1]) && isfinite(q[2]) && isfinite(q[3]) && isfinite(q[4])))
                    continue;
                differs |= ss > 0;
                for (int k = 0; k < 4; ++k)
                    for (int f = 0; f < 5; ++f)
                        sums[k][f] += p.weight(k) * q[f];
            }
            __shared__ float warps[threads / 32][20];
            for (int k = 0; k < 4; ++k)
                for (int f = 0; f < 5; ++f) {
                    float v = sums[k][f];
                    for (int offset = 16; offset; offset /= 2)
                        v += __shfl_down_sync(0xffffffff, v, offset);
                    if (threadIdx.x % 32 == 0)
                        warps[threadIdx.x / 32][k * 5 + f] = v;
                }
            const bool any_difference = __syncthreads_or(differs);
            auto* block = partials + (cell * chunks + blockIdx.x) * partial_size;
            if (threadIdx.x == 20)
                block[20] = float(any_difference || (!first && block[20]));
            if (threadIdx.x < 20) {
                float sum = 0;
                for (int w = 0; w < threads / 32; ++w)
                    sum += warps[w][threadIdx.x];
                float& dst = block[threadIdx.x];
                dst = first ? sum : dst + sum;
            }
        }
        __global__ void update_row(float2* row, const float* partials, int chunks, Tile t, Solver solver, float step) {
            const int side = t.side, cells = side - 1, points = side * side, num_cells = cells * cells;
            extern __shared__ float smem[];
            float* cell_sums = smem;
            // Align float2* to 8 bytes after num_cells * 20 floats (20 is even, so already 8-byte aligned).
            float2* old = reinterpret_cast<float2*>(cell_sums + num_cells * 20);
            float* trace = reinterpret_cast<float*>(old + points);

            const int tid = static_cast<int>(threadIdx.x);
            const int group = tid >> 2;
            const int sub = tid & 3;
            const int n_groups = static_cast<int>(blockDim.x) >> 2;
            bool any_diff = false;
            for (int cell = group; cell < num_cells; cell += n_groups) {
                float acc[20]{};
                for (int j = sub; j < chunks; j += 4) {
                    const float* block = partials + (cell * chunks + j) * partial_size;
                    any_diff |= (block[20] != 0.0f);
#pragma unroll
                    for (int f = 0; f < 20; ++f) {
                        acc[f] += block[f];
                    }
                }
#pragma unroll
                for (int f = 0; f < 20; ++f) {
                    acc[f] += __shfl_xor_sync(0xffffffffu, acc[f], 1);
                    acc[f] += __shfl_xor_sync(0xffffffffu, acc[f], 2);
                }
                if (sub == 0) {
                    float* dst = cell_sums + cell * 20;
#pragma unroll
                    for (int f = 0; f < 20; ++f) {
                        dst[f] = acc[f];
                    }
                }
            }
            const bool block_differs = (__syncthreads_or(any_diff) != 0);

            float q[5]{};
            const int i = tid, x = i % side, y = i / side;
            if (i < points) {
                for (int k = 0; k < 4; ++k) {
                    int cx = x - (k & 1);
                    const int cy = y - (k >> 1);
                    // A panorama's first and last control column are one longitude: both gather the cells on either side.
                    if (t.wrap && cx < 0)
                        cx = cells - 1;
                    if (t.wrap && cx == cells)
                        cx = 0;
                    if (cx < 0 || cx >= cells || cy < 0 || cy >= cells)
                        continue;
                    const float* cs = cell_sums + (cy * cells + cx) * 20 + k * 5;
#pragma unroll
                    for (int f = 0; f < 5; ++f) {
                        q[f] += cs[f];
                    }
                }
                if (!block_differs) {
                    // Equal images can leave roundoff in a windowed loss derivative.
                    q[0] = q[1] = 0.0f;
                }
                old[i] = row[i];
                trace[i] = q[2] + q[4];
            }
            __syncthreads();
            if (i >= points)
                return;
            float mean = 0;
            for (int j = 0; j < points; ++j)
                mean += trace[j];
            mean /= 2 * points;
            if (!(mean > 0 && isfinite(mean)))
                return;
            float2 lap{};
            int degree = 0;
            // A panorama's seam column has the column across the seam as its outer neighbour.
            const int seam = t.wrap ? cells - 1 : 0;
            const int offsets[4] = {x > 0 ? -1 : seam, x < cells ? 1 : -seam, y > 0 ? -side : 0, y < cells ? side : 0};
            for (int offset : offsets)
                if (offset) {
                    lap.x += old[i].x - old[i + offset].x;
                    lap.y += old[i].y - old[i + offset].y;
                    ++degree;
                }
            const float diagonal = mean * (2 * degree * solver.smoothness + solver.prior + solver.damping);
            const float a = q[2] + diagonal, b = q[3], c = q[4] + diagonal, det = a * c - b * b;
            const float gx = q[0] + mean * (solver.smoothness * lap.x + solver.prior * old[i].x);
            const float gy = q[1] + mean * (solver.smoothness * lap.y + solver.prior * old[i].y);
            if (!(det > 0))
                return;
            const float dx = (c * gx - b * gy) / det, dy = (a * gy - b * gx) / det;
            const float length = hypotf(dx * t.sx, dy * t.sy);
            if (isfinite(length)) {
                const float scale = step * (length > solver.max_pixels ? solver.max_pixels / length : 1.f);
                float2 moved = make_float2(old[i].x - scale * dx, old[i].y - scale * dy);
                const float reach = hypotf(moved.x * t.sx, moved.y * t.sy), limit = solver.reach * min(t.width, t.height);
                if (limit > 0 && reach > limit)
                    moved = make_float2(moved.x * (limit / reach), moved.y * (limit / reach));
                row[i] = moved;
            }
        }
        void reserve(Tensor& buffer, TensorShape shape, DataType dtype = DataType::Float32) {
            if (!buffer.is_valid() || buffer.shape() != shape || buffer.dtype() != dtype)
                buffer = Tensor::empty(shape, Device::CUDA, dtype);
            if (buffer.stream() != getCurrentCUDAStream())
                buffer.set_stream(getCurrentCUDAStream());
        }
        int chunks_for(Tile t) {
            const int cells = t.side - 1;
            return (((t.width + cells - 1) / cells) * ((t.height + cells - 1) / cells) + chunk - 1) / chunk;
        }
    } // namespace

    Tensor CalibrationCorrection::warp(int slot, float fx, float fy, int x, int y, const Tensor& photo, const Tensor& render,
                                       Tensor& mask, Tensor& structure, Tensor& edge, bool first_tile, const Composite* composite,
                                       bool wrap, bool segment_and_ignore) {
        return sample_image(slot, fx * .001f, fy * .001f, x, y, photo, render, mask, structure, edge, first_tile, composite, wrap, segment_and_ignore);
    }

    Tensor CalibrationCorrection::sample_image(int slot, float sx, float sy, int x, int y, const Tensor& photo, const Tensor& render,
                                               Tensor& mask, Tensor& structure, Tensor& edge, bool first_tile,
                                               const Composite* composite, bool wrap, bool segment_and_ignore) {
        const auto stream = getCurrentCUDAStream();
        const int side = field_.shape()[1], points = side * side;
        const auto w = render.shape()[2], h = render.shape()[1];
        tile_ = {int(photo.shape()[2]), int(photo.shape()[1]), x, y, int(w), int(h), side, sx, sy, wrap};
        slot_ = slot;
        first_tile_ = first_tile;
        LFS_ASSERT(slot >= 0 && size_t(slot) < field_.shape()[0] && x >= 0 && y >= 0 &&
                   x + w <= photo.shape()[2] && y + h <= photo.shape()[1] && photo.is_contiguous() && render.is_contiguous());
        if (field_.stream() != stream)
            field_.set_stream(stream);
        photo.sync_to_stream(stream);
        render.sync_to_stream(stream);
        reserve(image_, {3, h, w});
        Maps maps{};
        if (composite) {
            LFS_ASSERT(composite->alpha->is_contiguous() && composite->alpha->numel() * 3 == photo.numel() &&
                       (composite->background->numel() == 3 || composite->background->numel() == photo.numel()));
            composite->alpha->sync_to_stream(stream);
            composite->background->sync_to_stream(stream);
            maps.alpha = composite->alpha->ptr<float>();
            maps.background = composite->background->ptr<float>();
            maps.background_image = composite->background->numel() != 3;
            if (composite->stable) {
                composite->stable_background->sync_to_stream(stream);
                if (composite->stable->stream() != stream)
                    composite->stable->set_stream(stream);
                maps.stable_background = composite->stable_background->ptr<float>();
                maps.stable = composite->stable->ptr<float>();
            }
        }
        if (mask.is_valid()) {
            mask.sync_to_stream(stream);
            reserve(mask_, {h, w}, mask.dtype());
            maps.mask = mask.data_ptr();
            maps.out_mask = mask_.data_ptr();
            maps.mask_float = mask.dtype() == DataType::Float32;
            maps.mask_segment_and_ignore = segment_and_ignore;
        }
        if (structure.is_valid()) {
            LFS_ASSERT(structure.dtype() == DataType::Float32 || structure.dtype() == DataType::UInt8);
            structure.sync_to_stream(stream);
            reserve(structure_, {h, w});
            maps.structure = structure.data_ptr();
            maps.structure_u8 = structure.dtype() == DataType::UInt8;
            maps.out_structure = structure_.ptr<float>();
        }
        if (edge.is_valid()) {
            LFS_ASSERT(edge.dtype() == DataType::Float32 || edge.dtype() == DataType::Float16);
            edge.sync_to_stream(stream);
            reserve(edge_, {h, w});
            maps.edge = edge.data_ptr();
            maps.edge_fp16 = edge.dtype() == DataType::Float16;
            maps.out_edge = edge_.ptr<float>();
        }
        const float2* row = reinterpret_cast<const float2*>(field_.ptr<float>()) + slot * points;
        auto launch = [&](auto src) {
            using Pixel = std::remove_cv_t<std::remove_pointer_t<decltype(src)>>;
            const int blocks = static_cast<int>((w * h + 255) / 256);
            const bool has_mask = (maps.mask != nullptr);
            const bool has_alpha = (maps.alpha != nullptr);
            if (!has_mask && !has_alpha) {
                sample<Pixel, false, false><<<blocks, 256, 0, stream>>>(tile_, src, render.ptr<float>(), row, image_.ptr<float>(), maps);
            } else if (has_mask && !has_alpha) {
                sample<Pixel, true, false><<<blocks, 256, 0, stream>>>(tile_, src, render.ptr<float>(), row, image_.ptr<float>(), maps);
            } else if (!has_mask && has_alpha) {
                sample<Pixel, false, true><<<blocks, 256, 0, stream>>>(tile_, src, render.ptr<float>(), row, image_.ptr<float>(), maps);
            } else {
                sample<Pixel, true, true><<<blocks, 256, 0, stream>>>(tile_, src, render.ptr<float>(), row, image_.ptr<float>(), maps);
            }
            LFS_CUDA_LAUNCH_CHECK(stream, "training.calibration.sample");
        };
        if (photo.dtype() == DataType::UInt8)
            launch(photo.ptr<uint8_t>());
        else
            launch(photo.ptr<float>());
        if (maps.mask)
            mask = mask_;
        if (maps.structure)
            structure = structure_;
        if (maps.edge)
            edge = edge_;
        return image_;
    }

    void CalibrationCorrection::accumulate(const Tensor& render, const Tensor& gradient, const Tensor& weight, float values,
                                           int margin, const kernels::DecoupledRawGradient* raw,
                                           const Tensor* values_device,
                                           const std::function<char*(size_t)>& scratch) {
        const auto stream = getCurrentCUDAStream();
        const int side = tile_.side, cells = side - 1, points = side * side;
        const int chunks = chunks_for(tile_);
        const Tensor* full = &gradient;
        const float* raw_grad_ptr = nullptr;
        Tensor scratch_sum;
        if (raw && gradient.is_valid()) {
            if (raw->precomputed.is_valid()) {
                LFS_ASSERT(raw->precomputed.is_contiguous() &&
                           raw->precomputed.dtype() == DataType::Float32 &&
                           raw->precomputed.numel() == gradient.numel());
                raw_grad_ptr = raw->precomputed.ptr<float>();
            } else {
                // The target enters both parts of the decoupled loss, so its gradient is their sum.
                Tensor* sum = &gradient_;
                if (scratch) {
                    const size_t bytes = gradient.numel() * sizeof(float);
                    char* const memory = scratch(bytes);
                    if (!memory)
                        throw MemoryAllocationError(AllocationFailure{
                            .requested_bytes = bytes,
                            .label = "training.loss_step_scratch",
                            .operation = "calibration.gradient"});
                    scratch_sum = Tensor::from_blob(memory, gradient.shape(), Device::CUDA, DataType::Float32, stream);
                    sum = &scratch_sum;
                } else {
                    reserve(gradient_, gradient.shape());
                }
                sum->copy_from(gradient);
                kernels::accumulate_decoupled_raw_gradient(*raw, *sum);
                full = sum;
            }
        }
        reserve(partials_, {size_t(cells * cells), size_t(chunks), partial_size});
        const float2* row = reinterpret_cast<const float2*>(field_.ptr<float>()) + slot_ * points;
        const float* normalization = nullptr;
        if (values <= 0.0f && values_device && values_device->is_valid()) {
            values_device->sync_to_stream(stream);
            normalization = values_device->ptr<float>();
        }
        accumulate_tile<<<dim3(chunks, cells * cells), threads, 0, stream>>>(tile_, row, image_.ptr<float>(), render.ptr<float>(),
                                                                             full->is_valid() ? full->ptr<float>() : nullptr, raw_grad_ptr,
                                                                             weight.is_valid() ? weight.data_ptr() : nullptr, weight.is_valid() && weight.dtype() == DataType::Float32,
                                                                             values, normalization, margin, partials_.ptr<float>(), chunks, first_tile_);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.calibration.accumulate");
    }

    void CalibrationCorrection::clear_outside(Tensor& gradient) const {
        const auto stream = getCurrentCUDAStream();
        const int points = tile_.side * tile_.side, n = tile_.w * tile_.h;
        LFS_ASSERT(gradient.is_contiguous() && gradient.dtype() == DataType::Float32 && gradient.numel() == size_t(3 * n));
        gradient.sync_to_stream(stream);
        const float2* row = reinterpret_cast<const float2*>(field_.ptr<float>()) + slot_ * points;
        clear_outside_tile<<<(n + 255) / 256, 256, 0, stream>>>(tile_, row, gradient.ptr<float>());
        LFS_CUDA_LAUNCH_CHECK(stream, "training.calibration.clear_outside");
    }

    Tensor CalibrationCorrection::follow(const Tensor& prior, bool normal) const {
        const auto stream = getCurrentCUDAStream();
        const int channels = normal ? 3 : 1, points = tile_.side * tile_.side;
        const auto& shape = prior.shape();
        LFS_ASSERT(prior.device() == Device::CUDA && prior.dtype() == DataType::Float32 && prior.is_contiguous() &&
                   shape.rank() >= 2 && prior.numel() == size_t(channels) * shape[shape.rank() - 1] * shape[shape.rank() - 2]);
        const int w = int(shape[shape.rank() - 1]), h = int(shape[shape.rank() - 2]);
        // The field is read at the prior's own pixel centres, its displacement scaled to the prior's pixels.
        const Tile t{w, h, 0, 0, w, h, tile_.side, tile_.sx * w / tile_.width, tile_.sy * h / tile_.height, tile_.wrap};
        prior.sync_to_stream(stream);
        auto output = Tensor::empty(shape, Device::CUDA);
        output.set_stream(stream);
        const float2* row = reinterpret_cast<const float2*>(field_.ptr<float>()) + slot_ * points;
        if (channels == 1) {
            follow_prior<1><<<(w * h + 255) / 256, 256, 0, stream>>>(t, row, prior.ptr<float>(), output.ptr<float>());
        } else {
            follow_prior<3><<<(w * h + 255) / 256, 256, 0, stream>>>(t, row, prior.ptr<float>(), output.ptr<float>());
        }
        LFS_CUDA_LAUNCH_CHECK(stream, "training.calibration.follow_prior");
        return output;
    }

    void CalibrationCorrection::update() {
        const auto stream = getCurrentCUDAStream();
        const int points = tile_.side * tile_.side;
        const int cells = tile_.side - 1;
        const int num_cells = cells * cells;
        const int threads = std::max(256, ((points + 31) / 32) * 32);
        const size_t smem_bytes = static_cast<size_t>(num_cells * 20 + 3 * points) * sizeof(float);
        auto row = reinterpret_cast<float2*>(field_.ptr<float>()) + slot_ * points;
        update_row<<<1, threads, smem_bytes, stream>>>(row, partials_.ptr<float>(), chunks_for(tile_), tile_, constants,
                                                       step_);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.calibration.update");
    }

    CalibrationCorrection::PreviewWarpResult CalibrationCorrection::preview_warp(
        const int slot,
        const float fx,
        const float fy,
        const Tensor& photo,
        const Tensor& mask,
        const Tensor& depth,
        const Tensor& normal,
        const bool wrap,
        const bool segment_and_ignore,
        const cudaStream_t stream) const {
        PreviewWarpResult out;
        if (!field_.is_valid() || field_.ndim() < 3 ||
            slot < 0 || static_cast<size_t>(slot) >= field_.shape()[0] ||
            !photo.is_valid() ||
            photo.ndim() != 3 || photo.shape()[0] != 3 ||
            photo.device() != Device::CUDA) {
            return out;
        }

        CUDAStreamGuard guard(stream);
        const int side = static_cast<int>(field_.shape()[1]);
        const int points = side * side;
        const int w = static_cast<int>(photo.shape()[2]);
        const int h = static_cast<int>(photo.shape()[1]);
        if (side <= 1 || w <= 0 || h <= 0)
            return out;

        const Tile t{w, h, 0, 0, w, h, side, fx * 0.001f, fy * 0.001f, wrap};
        const float2* row = reinterpret_cast<const float2*>(field_.ptr<float>()) + static_cast<size_t>(slot) * points;

        Tensor photo_c = (photo.dtype() == DataType::Float32 && photo.is_contiguous())
                             ? photo
                             : photo.to(DataType::Float32).contiguous();
        photo_c.sync_to_stream(stream);

        out.image = Tensor::empty({size_t{3}, static_cast<size_t>(h), static_cast<size_t>(w)},
                                  Device::CUDA, DataType::Float32);
        if (out.image.stream() != stream)
            out.image.set_stream(stream);

        Tensor mask_c;
        const float* mask_ptr = nullptr;
        float* out_mask_ptr = nullptr;
        if (mask.is_valid() && mask.device() == Device::CUDA && mask.ndim() >= 2 &&
            static_cast<int>(mask.shape()[0]) == h && static_cast<int>(mask.shape()[1]) == w) {
            mask_c = (mask.dtype() == DataType::Float32 && mask.is_contiguous())
                         ? mask
                         : mask.to(DataType::Float32).contiguous();
            mask_c.sync_to_stream(stream);
            out.mask = Tensor::empty({static_cast<size_t>(h), static_cast<size_t>(w)},
                                     Device::CUDA, DataType::Float32);
            if (out.mask.stream() != stream)
                out.mask.set_stream(stream);
            mask_ptr = mask_c.ptr<float>();
            out_mask_ptr = out.mask.ptr<float>();
        }

        preview_sample_kernel<<<(w * h + 255) / 256, 256, 0, stream>>>(
            t, photo_c.ptr<float>(), row, out.image.ptr<float>(), mask_ptr, out_mask_ptr, segment_and_ignore);
        LFS_CUDA_LAUNCH_CHECK(stream, "training.calibration.preview_sample");

        if (depth.is_valid() && depth.device() == Device::CUDA && depth.ndim() == 2 &&
            static_cast<int>(depth.shape()[0]) == h && static_cast<int>(depth.shape()[1]) == w) {
            Tensor depth_c = (depth.dtype() == DataType::Float32 && depth.is_contiguous())
                                 ? depth
                                 : depth.to(DataType::Float32).contiguous();
            depth_c.sync_to_stream(stream);
            out.depth = Tensor::empty({static_cast<size_t>(h), static_cast<size_t>(w)},
                                      Device::CUDA, DataType::Float32);
            if (out.depth.stream() != stream)
                out.depth.set_stream(stream);
            follow_prior<1><<<(w * h + 255) / 256, 256, 0, stream>>>(
                t, row, depth_c.ptr<float>(), out.depth.ptr<float>());
            LFS_CUDA_LAUNCH_CHECK(stream, "training.calibration.preview_depth");
        }

        if (normal.is_valid() && normal.device() == Device::CUDA && normal.ndim() == 3 &&
            normal.shape()[0] == 3 &&
            static_cast<int>(normal.shape()[1]) == h && static_cast<int>(normal.shape()[2]) == w) {
            Tensor normal_c = (normal.dtype() == DataType::Float32 && normal.is_contiguous())
                                  ? normal
                                  : normal.to(DataType::Float32).contiguous();
            normal_c.sync_to_stream(stream);
            out.normal = Tensor::empty({size_t{3}, static_cast<size_t>(h), static_cast<size_t>(w)},
                                       Device::CUDA, DataType::Float32);
            if (out.normal.stream() != stream)
                out.normal.set_stream(stream);
            follow_prior<3><<<(w * h + 255) / 256, 256, 0, stream>>>(
                t, row, normal_c.ptr<float>(), out.normal.ptr<float>());
            LFS_CUDA_LAUNCH_CHECK(stream, "training.calibration.preview_normal");
        }

        return out;
    }
} // namespace geosun::splat::training
