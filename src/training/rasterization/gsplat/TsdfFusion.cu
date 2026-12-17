/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */
#include "TsdfFusion.h"
#include "Cameras.cuh"
#include "ViewProject.h"
#include "core/cuda_error.hpp"

namespace gsplat_lfs {
    namespace {
        constexpr uint32_t kThreads = 256;
        constexpr uint32_t kVerticesPerThread = 64;
        // Keep a view that sees a vertex at all from dropping to nothing, and depth noise on a
        // very close view from taking over.
        constexpr float kColorMinDistance = 0.5f;
        // How far past a surface a depth may lie and still be taken for it, as a multiple of the
        // depth band. A depth in front is an occluder and says nothing about the surface; a depth
        // behind is the mesh and the splats disagreeing about where the surface is, and the photo
        // still holds its color. The multiple keeps a hole in the splats from taking the background.
        constexpr float kBehindTolerance = 2.f;

        __global__ void color_kernel(const float* vertices, const uint32_t vertex_count, const TsdfView view, const float* depth,
                                     const float* photo, const float tolerance, float* color_sum, float* color_weight) {
            const uint32_t first = (blockIdx.x * blockDim.x + threadIdx.x) * kVerticesPerThread;
            if (first >= vertex_count)
                return;
            const uint32_t pixels = view.width * view.height;
            const RollingShutterParameters readout = readout_of(view);
            const float* m = view.viewmat;
            // Center = -R^T t. The middle of the readout is close enough for a weight.
            const glm::fvec3 center(-(m[0] * m[3] + m[4] * m[7] + m[8] * m[11]), -(m[1] * m[3] + m[5] * m[7] + m[9] * m[11]),
                                    -(m[2] * m[3] + m[6] * m[7] + m[10] * m[11]));
            with_model(view, [&](const auto& model) {
                for (uint32_t v = first; v < min(first + kVerticesPerThread, vertex_count); ++v) {
                    const glm::fvec3 point(vertices[3 * v], vertices[3 * v + 1], vertices[3 * v + 2]);
                    const Pixel pixel = project(model, view, readout, point);
                    if (!pixel.valid)
                        continue;
                    const uint32_t at = pixel.y * view.width + pixel.x;
                    const float measured = depth[at];
                    if (!(measured > 0.f) || !(fabsf(measured - pixel.range) < tolerance))
                        continue;
                    const float w = 1.f / fmaxf(glm::length(center - point), kColorMinDistance);
                    for (uint32_t c = 0; c < 3; ++c)
                        color_sum[3 * v + c] += w * photo[c * pixels + at];
                    color_weight[v] += w;
                }
            });
        }

        // Averages valid pixels of each channel along one axis, weighted by a triangle of the given radius.
        __global__ void blur_pass_kernel(const float* source, const float* source_weight, const uint32_t width, const uint32_t height,
                                         const int radius, const bool along_x, float* target, float* target_weight) {
            const uint32_t pixels = width * height;
            const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i >= pixels)
                return;
            const int x = static_cast<int>(i % width), y = static_cast<int>(i / width);
            float sum[3] = {0.f, 0.f, 0.f}, total = 0.f;
            for (int k = -radius; k <= radius; ++k) {
                const int sx = along_x ? x + k : x, sy = along_x ? y : y + k;
                if (sx < 0 || sy < 0 || sx >= static_cast<int>(width) || sy >= static_cast<int>(height))
                    continue;
                const uint32_t at = static_cast<uint32_t>(sy) * width + static_cast<uint32_t>(sx);
                const float w = static_cast<float>(radius + 1 - abs(k)) * source_weight[at];
                total += w;
                for (uint32_t c = 0; c < 3; ++c)
                    sum[c] += w * source[c * pixels + at];
            }
            for (uint32_t c = 0; c < 3; ++c)
                target[c * pixels + i] = total > 0.f ? sum[c] / total : 0.f;
            target_weight[i] = total > 0.f ? total / static_cast<float>((radius + 1) * (radius + 1)) : 0.f;
        }

        __global__ void valid_pixels_kernel(const float* depth, const uint32_t pixels, float* weight) {
            const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i < pixels)
                weight[i] = depth[i] > 0.f ? 1.f : 0.f;
        }

        // The bilinear sample of an image [3, H, W] around pixel at.
        __device__ __forceinline__ void sample_bilinear(const float* image, const uint32_t pixels, const uint32_t at, const uint32_t width, const float fx, const float fy, float* value) {
            for (uint32_t c = 0; c < 3; ++c) {
                const float* p = image + c * pixels + at;
                value[c] = (1.f - fy) * ((1.f - fx) * p[0] + fx * p[1]) + fy * ((1.f - fx) * p[width] + fx * p[width + 1]);
            }
        }

        __global__ void face_score_kernel(const float* vertices, const int32_t* faces, const uint32_t face_count, const TsdfView view, const float* depth,
                                          const float* tolerances, float* score, const int min_points, uint8_t* visible) {
            const uint32_t first = (blockIdx.x * blockDim.x + threadIdx.x) * kVerticesPerThread;
            if (first >= face_count)
                return;
            const RollingShutterParameters readout = readout_of(view);
            const float* m = view.viewmat;
            const glm::fvec3 center(-(m[0] * m[3] + m[4] * m[7] + m[8] * m[11]), -(m[1] * m[3] + m[5] * m[7] + m[9] * m[11]),
                                    -(m[2] * m[3] + m[6] * m[7] + m[10] * m[11]));
            with_model(view, [&](const auto& model) {
                for (uint32_t f = first; f < min(first + kVerticesPerThread, face_count); ++f) {
                    const auto vertex = [&](const int c) {
                        const int32_t v = faces[3 * static_cast<uint64_t>(f) + c];
                        return glm::fvec3(vertices[3 * v], vertices[3 * v + 1], vertices[3 * v + 2]);
                    };
                    const glm::fvec3 a = vertex(0), b = vertex(1), c = vertex(2);
                    const glm::fvec3 cross = glm::cross(b - a, c - a);
                    const glm::fvec3 middle = (a + b + c) / 3.f;
                    const glm::fvec3 to_camera = center - middle;
                    const float distance = glm::length(to_camera), area = glm::length(cross);
                    const float cosine = area > 0.f && distance > 0.f ? glm::dot(cross, to_camera) / (area * distance) : 0.f;
                    float result = 0.f;
                    // The seven points are projected for the score and for the coverage test alike: the second only
                    // asks that one of them lies on the depth map, the first that most do and that the face fronts it.
                    const glm::fvec3 points[7] = {a, b, c, .5f * (a + b), .5f * (b + c), .5f * (c + a), middle};
                    int seen = 0;
                    for (const auto& point : points) {
                        const Pixel pixel = project(model, view, readout, point);
                        if (!pixel.valid)
                            continue;
                        const float measured = depth[pixel.y * view.width + pixel.x];
                        seen += measured > 0.f && fabsf(measured - pixel.range) < tolerances[f];
                    }
                    if (visible)
                        visible[f] = seen >= min_points ? 1 : 0;
                    if (cosine > 0.f && 2 * seen >= 7) {
                        const float share = static_cast<float>(seen) / 7.f;
                        const float d = fmaxf(distance, kColorMinDistance);
                        const float square = cosine * cosine;
                        result = share * share * square * square * square / (d * d);
                    }
                    score[f] = result;
                }
            });
        }

        __global__ void texture_kernel(const float* texels, const uint32_t count, const TsdfView view, const int32_t view_label, const int32_t* labels, const float* depth, const float* photo,
                                       const float* low_photo, const float* tolerances, const uint32_t* mask, const bool own_pixel, const bool cross_view_color,
                                       float* low_sum, float* low_weight, float* high, float* best_weight) {
            const uint32_t first = (blockIdx.x * blockDim.x + threadIdx.x) * kVerticesPerThread;
            if (first >= count)
                return;
            const uint32_t width = view.width, pixels = view.width * view.height;
            const RollingShutterParameters readout = readout_of(view);
            const float* m = view.viewmat;
            const glm::fvec3 center(-(m[0] * m[3] + m[4] * m[7] + m[8] * m[11]), -(m[1] * m[3] + m[5] * m[7] + m[9] * m[11]),
                                    -(m[2] * m[3] + m[6] * m[7] + m[10] * m[11]));
            with_model(view, [&](const auto& model) {
                for (uint32_t t = first; t < min(first + kVerticesPerThread, count); ++t) {
                    const glm::fvec3 point(texels[3 * t], texels[3 * t + 1], texels[3 * t + 2]);
                    const Pixel pixel = project(model, view, readout, point);
                    if (!pixel.valid)
                        continue;
                    const float sx = pixel.u - .5f, sy = pixel.v - .5f;
                    const float fx0 = floorf(sx), fy0 = floorf(sy);
                    if (fx0 < 0.f || fy0 < 0.f || fx0 + 1.f >= static_cast<float>(view.width) || fy0 + 1.f >= static_cast<float>(view.height))
                        continue;
                    const uint32_t at = static_cast<uint32_t>(fy0) * width + static_cast<uint32_t>(fx0);
                    // A texel next to an occluding edge has no clean color in this view. Only a depth in front of
                    // the surface hides it; one behind is the mesh and the splats disagreeing about the surface,
                    // which the photo still colors correctly. Refusing those used to blank almost half the texels,
                    // which then took a blend of the other views and lost the sharpness of lettering.
                    const bool chosen = labels[t] == view_label;
                    bool clean = true;
                    for (int k = 0; k < 4; ++k) {
                        const uint32_t corner = at + uint32_t(k >> 1) * width + uint32_t(k & 1);
                        // A masked pixel has no depth either, but the photo there holds the object the mask took
                        // out, so it must not color the surface even for the view that owns the texel. The bits
                        // mark the pixels that are kept, as mesh_apply_mask reads them.
                        if (mask != nullptr && ((mask[corner >> 5] >> (corner & 31)) & 1u) == 0u) {
                            clean = false;
                            break;
                        }
                        const float measured = depth[corner];
                        if (!own_pixel) {
                            // The original sampler: every corner of the four must lie on the surface, in front or
                            // behind, which blanked most thin lettering.
                            clean = clean && measured > 0.f && fabsf(measured - pixel.range) < tolerances[t];
                            continue;
                        }
                        // A hole in the splats is not an occluder. The face-level score already vouched that the
                        // view that owns this texel sees the face, and demanding a depth at every corner of it
                        // blanked most thin lettering, which the blend then washed out. The other views have no
                        // such voucher and keep the strict test, so their detail is not taken from a hole.
                        if (chosen) {
                            // The face's own view was vouched for by the face-level score, seven points of which had
                            // to lie on the surface. A 5 mm texel is finer than the depth map can resolve, so letting
                            // the four corners veto it turned most of the lettering into the blurred blend of the
                            // other views. The patch path copies these pixels without asking the depth at all.
                            continue;
                        }
                        if (measured <= 0.f) {
                            clean = false;
                            continue;
                        }
                        clean = clean && measured >= pixel.range - tolerances[t] &&
                                measured <= pixel.range + kBehindTolerance * tolerances[t];
                    }
                    if (!clean)
                        continue;
                    const float w = 1.f / fmaxf(glm::length(center - point), kColorMinDistance);
                    // The view chosen for the face owns this texel: take its pixel whole. A texel here is usually
                    // finer than one photo pixel, and bilinear then blends the four pixels around it, which is exactly
                    // what washes lettering out; the patch path copies the pixel and stays sharp.
                    float color[3], low[3];
                    if (own_pixel && chosen) {
                        const uint32_t nx = min(static_cast<uint32_t>(max(sx + .5f, 0.f)), width - 1);
                        const uint32_t ny = min(static_cast<uint32_t>(max(sy + .5f, 0.f)), view.height - 1);
                        const uint64_t nearest = static_cast<uint64_t>(ny) * width + nx;
                        for (uint32_t c = 0; c < 3; ++c)
                            color[c] = photo[c * static_cast<uint64_t>(pixels) + nearest];
                    } else {
                        sample_bilinear(photo, pixels, at, width, sx - fx0, sy - fy0, color);
                    }
                    sample_bilinear(low_photo, pixels, at, width, sx - fx0, sy - fy0, low);
                    for (uint32_t c = 0; c < 3; ++c)
                        low_sum[3 * static_cast<uint64_t>(t) + c] += w * low[c];
                    low_weight[t] += w;
                    // The chosen view keeps its whole color, and another view only its detail, over the levels of all.
                    // Composing across views keeps only its detail as well, so that its low frequencies, where photos
                    // disagree, come from the mean of all rather than from one face's photo.
                    const float rank = chosen ? INFINITY : w;
                    if (rank > best_weight[t]) {
                        best_weight[t] = rank;
                        for (uint32_t c = 0; c < 3; ++c)
                            high[3 * static_cast<uint64_t>(t) + c] = chosen && !cross_view_color ? color[c] : color[c] - low[c];
                    }
                }
            });
        }

        [[nodiscard]] uint32_t launch_blocks(const uint64_t count) {
            return static_cast<uint32_t>((count + kThreads - 1) / kThreads);
        }
    } // namespace

    void mesh_color_accumulate(const float* vertices, const uint32_t vertex_count, const TsdfView& view, const float* depth, const float* photo,
                               const float tolerance, float* color_sum, float* color_weight, cudaStream_t stream) {
        const uint64_t threads = (static_cast<uint64_t>(vertex_count) + kVerticesPerThread - 1) / kVerticesPerThread;
        color_kernel<<<launch_blocks(threads), kThreads, 0, stream>>>(vertices, vertex_count, view, depth, photo, tolerance, color_sum, color_weight);
        LFS_CUDA_LAUNCH_CHECK(stream, "mesh.color");
    }

    namespace {
        __global__ void pack_mask_kernel(const float* mask, const uint32_t pixels, uint32_t* bits) {
            const uint32_t word = blockIdx.x * blockDim.x + threadIdx.x;
            if (uint64_t{word} * 32 >= pixels)
                return;
            uint32_t value = 0;
            for (uint32_t b = 0; b < 32; ++b) {
                const uint64_t p = uint64_t{word} * 32 + b;
                if (p < pixels && mask[p] != 0.f)
                    value |= 1u << b;
            }
            bits[word] = value;
        }

        __global__ void apply_mask_kernel(float* depth, const uint32_t pixels, const uint32_t* bits) {
            const uint32_t p = blockIdx.x * blockDim.x + threadIdx.x;
            if (p >= pixels)
                return;
            depth[p] *= (bits[p >> 5] >> (p & 31)) & 1u ? 1.f : 0.f;
        }
    } // namespace

    void mesh_pack_mask(const float* mask, const uint32_t pixels, uint32_t* bits, cudaStream_t stream) {
        const uint64_t words = (uint64_t{pixels} + 31) / 32;
        pack_mask_kernel<<<launch_blocks(words), kThreads, 0, stream>>>(mask, pixels, bits);
        LFS_CUDA_LAUNCH_CHECK(stream, "mesh.pack_mask");
    }

    void mesh_apply_mask(float* depth, const uint32_t pixels, const uint32_t* bits, cudaStream_t stream) {
        apply_mask_kernel<<<launch_blocks(pixels), kThreads, 0, stream>>>(depth, pixels, bits);
        LFS_CUDA_LAUNCH_CHECK(stream, "mesh.apply_mask");
    }

    void mesh_photo_low_pass(const float* photo, const float* depth, const uint32_t width, const uint32_t height, const int radius,
                             float* scratch, float* weights, float* low, cudaStream_t stream) {
        const uint64_t pixels = uint64_t{width} * height;
        valid_pixels_kernel<<<launch_blocks(pixels), kThreads, 0, stream>>>(depth, static_cast<uint32_t>(pixels), weights);
        LFS_CUDA_LAUNCH_CHECK(stream, "mesh.valid_pixels");
        blur_pass_kernel<<<launch_blocks(pixels), kThreads, 0, stream>>>(photo, weights, width, height, radius, true, scratch, weights + pixels);
        LFS_CUDA_LAUNCH_CHECK(stream, "mesh.blur_x");
        blur_pass_kernel<<<launch_blocks(pixels), kThreads, 0, stream>>>(scratch, weights + pixels, width, height, radius, false, low, weights);
        LFS_CUDA_LAUNCH_CHECK(stream, "mesh.blur_y");
    }

    void mesh_face_view_score(const float* vertices, const int32_t* faces, const uint32_t face_count, const TsdfView& view, const float* depth,
                              const float* tolerances, float* score, const int min_points, uint8_t* visible, cudaStream_t stream) {
        const uint64_t threads = (static_cast<uint64_t>(face_count) + kVerticesPerThread - 1) / kVerticesPerThread;
        face_score_kernel<<<launch_blocks(threads), kThreads, 0, stream>>>(vertices, faces, face_count, view, depth, tolerances, score, min_points, visible);
        LFS_CUDA_LAUNCH_CHECK(stream, "mesh.face_score");
    }

    void mesh_texture_accumulate(const float* texels, const uint32_t count, const TsdfView& view, const int32_t view_label, const int32_t* labels, const float* depth, const float* photo,
                                 const float* low_photo, const float* tolerances, const uint32_t* mask, const bool own_pixel, const bool cross_view_color, float* low_sum,
                                 float* low_weight, float* high, float* best_weight, cudaStream_t stream) {
        const uint64_t threads = (static_cast<uint64_t>(count) + kVerticesPerThread - 1) / kVerticesPerThread;
        texture_kernel<<<launch_blocks(threads), kThreads, 0, stream>>>(texels, count, view, view_label, labels, depth, photo, low_photo, tolerances, mask, own_pixel, cross_view_color, low_sum, low_weight, high, best_weight);
        LFS_CUDA_LAUNCH_CHECK(stream, "mesh.texture");
    }

} // namespace gsplat_lfs
