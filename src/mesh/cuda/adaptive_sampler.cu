/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "mesh/cuda/adaptive_sampler.hpp"

#include "core/cuda/morton.cuh"
#include "core/cuda_error.hpp"
#include "training/kernels/mask_preprocess.hpp"

#include <cub/device/device_radix_sort.cuh>

#include <algorithm>
#include <array>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace geosun::splat::mesh::cuda {

    namespace {

        constexpr int kBlockSize = 256;
        constexpr int kLbvhStackDepth = 128;
        constexpr float kLbvhCutoffQ = 16.0f;

        inline uint32_t div_up_u32(const uint64_t n, const uint32_t block) {
            return static_cast<uint32_t>((n + block - 1u) / block);
        }

        struct DeviceBuffer {
            void* ptr = nullptr;
            cudaStream_t stream_ = nullptr;
            explicit DeviceBuffer() = default;
            explicit DeviceBuffer(const size_t bytes, const cudaStream_t stream = nullptr)
                : stream_(stream) {
                if (bytes > 0) {
                    const cudaError_t err = cudaMalloc(&ptr, bytes);
                    if (err != cudaSuccess) {
                        char msg[256];
                        std::snprintf(
                            msg, sizeof(msg),
                            "CUDA allocation failed (%zu bytes): %s",
                            bytes, cudaGetErrorString(err));
                        throw std::runtime_error(msg);
                    }
                }
            }
            ~DeviceBuffer() {
                if (ptr != nullptr) {
                    if (std::uncaught_exceptions() > 0) {
                        (void)cudaStreamSynchronize(stream_);
                    }
                    (void)cudaFree(ptr);
                    ptr = nullptr;
                }
            }
            void set_stream(const cudaStream_t s) noexcept { stream_ = s; }
            DeviceBuffer(DeviceBuffer&& other) noexcept : ptr(other.ptr), stream_(other.stream_) {
                other.ptr = nullptr;
                other.stream_ = nullptr;
            }
            DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
                if (this != &other) {
                    if (ptr != nullptr) {
                        if (std::uncaught_exceptions() > 0) {
                            (void)cudaStreamSynchronize(stream_);
                        }
                        (void)cudaFree(ptr);
                    }
                    ptr = other.ptr;
                    stream_ = other.stream_;
                    other.ptr = nullptr;
                    other.stream_ = nullptr;
                }
                return *this;
            }
            DeviceBuffer(const DeviceBuffer&) = delete;
            DeviceBuffer& operator=(const DeviceBuffer&) = delete;
            template <typename T>
            T* as() const noexcept { return static_cast<T*>(ptr); }
        };

        __global__ void classify_mask_kernel(
            const float* __restrict__ src,
            std::uint8_t* __restrict__ dst,
            const std::uint64_t count,
            const bool segment_and_ignore,
            const bool invert,
            const float threshold) {
            const std::uint64_t i =
                static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= count) {
                return;
            }
            float v = src[i];
            if (!segment_and_ignore && invert) {
                v = 1.0f - v;
            }
            if (segment_and_ignore) {
                if (v > training::kernels::kMaskKeepMin) {
                    dst[i] = static_cast<std::uint8_t>(MaskPixelClass::Keep);
                } else if (v >= training::kernels::kMaskSegmentMin) {
                    dst[i] = static_cast<std::uint8_t>(MaskPixelClass::Sky);
                } else {
                    dst[i] = static_cast<std::uint8_t>(MaskPixelClass::Ignore);
                }
            } else {
                dst[i] = (v > threshold)
                             ? static_cast<std::uint8_t>(MaskPixelClass::Keep)
                             : static_cast<std::uint8_t>(MaskPixelClass::Ignore);
            }
        }

        __global__ void adaptive_sample_view_kernel(
            const float* __restrict__ sample_points,
            const std::uint64_t num_samples,
            const MeshCameraView view,
            const float* __restrict__ band_chw,
            const std::uint8_t* __restrict__ mask_hw,
            const AdaptiveSampleParams params,
            float* __restrict__ carve,
            float* __restrict__ weight,
            float* __restrict__ vote,
            float* __restrict__ solid,
            float* __restrict__ closest,
            std::uint16_t* __restrict__ view_count) {
            const std::uint64_t i =
                static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= num_samples) {
                return;
            }
            const std::size_t base = static_cast<std::size_t>(i) * 3u;
            const glm::fvec3 world(
                sample_points[base + 0u],
                sample_points[base + 1u],
                sample_points[base + 2u]);
            const ProjectedPixel proj = project_world_point(view, world);
            if (!proj.valid || !(proj.range > 1e-6f) || !(proj.nu > 0.0f) || !isfinite(proj.nu)) {
                return;
            }

            const float z = proj.range;
            const float u = proj.u - 0.5f;
            const float v = proj.v - 0.5f;
            const int x0 = static_cast<int>(floorf(u));
            const int y0 = static_cast<int>(floorf(v));
            const float fx = u - static_cast<float>(x0);
            const float fy = v - static_cast<float>(y0);

            const std::size_t w = static_cast<std::size_t>(view.width);
            const std::size_t h = static_cast<std::size_t>(view.height);
            const std::size_t plane = w * h;
            const float iso = fminf(fmaxf(params.iso_level, 1e-4f), 1.0f - 1e-4f);
            const float l_iso = sqrtf(-logf(1.0f - iso));

            float wsum = 0.0f;
            float o_acc = 0.0f;
            float b_acc = 0.0f;
            float o_max = 0.0f;

            const int xs[2] = {x0, x0 + 1};
            const int ys[2] = {y0, y0 + 1};
            const float wx[2] = {1.0f - fx, fx};
            const float wy[2] = {1.0f - fy, fy};

#pragma unroll
            for (int dy = 0; dy < 2; ++dy) {
                const int cy = ys[dy];
                if (cy < 0 || cy >= view.height) {
                    continue;
                }
#pragma unroll
                for (int dx = 0; dx < 2; ++dx) {
                    const int cx = xs[dx];
                    if (cx < 0 || cx >= view.width) {
                        continue;
                    }
                    const float wt = wx[dx] * wy[dy];
                    if (!(wt > 0.0f)) {
                        continue;
                    }
                    const std::size_t pix = static_cast<std::size_t>(cy) * w + static_cast<std::size_t>(cx);
                    const MaskPixelClass mcls = mask_hw != nullptr
                                                    ? static_cast<MaskPixelClass>(mask_hw[pix])
                                                    : MaskPixelClass::Keep;
                    if (mcls == MaskPixelClass::Ignore) {
                        continue;
                    }
                    if (mcls == MaskPixelClass::Sky) {
                        // Known empty sky ray: participates in wsum to carve sky floaters.
                        wsum += wt;
                        b_acc += wt * (-z);
                        continue;
                    }
                    const float m0 = band_chw[pix];
                    if (!(m0 > 0.0f)) {
                        // Uncovered Keep pixel (no splat hit): abstain rather than falsely carving
                        // thin structures or fisheye borders.
                        continue;
                    }
                    wsum += wt;
                    const float c0 = band_chw[plane + pix];
                    const float c1 = band_chw[2u * plane + pix];
                    const float et = fmaxf(c0 + c1 * z, 0.0f);
                    const float ot = fminf(m0, 1.0f - expf(-(et * et)));
                    float bt = -z;
                    if (m0 >= iso && c1 > 0.0f) {
                        bt = fminf(fmaxf((c0 + c1 * z - l_iso) / c1, -z), z);
                    }
                    o_acc += wt * ot;
                    b_acc += wt * bt;
                    o_max = fmaxf(o_max, ot);
                }
            }

            if (!(wsum > 0.0f)) {
                return;
            }

            const float o = o_acc / wsum;
            const float b = b_acc / wsum;
            const float nu = proj.nu;
            const float band_thick = fmaxf(params.band_pixels / nu, 1e-6f);
            const float d = fminf(fmaxf(b / band_thick - 1.0f, 0.0f), 1.0f);
            const float w_sample = nu * (1.0f + (params.deep_weight - 1.0f) * d);
            const float clean = fmaxf(params.clean_threshold, 1e-6f);

            carve[i] = fmaxf(carve[i], nu * fmaxf(1.0f - o_max / clean, 0.0f));
            vote[i] += w_sample * o;
            weight[i] += w_sample;
            if (o >= iso) {
                solid[i] = fmaxf(solid[i], nu * (1.0f - d));
            }
            const float local_closest = fminf(1.0f - b / band_thick, 1.0f);
            const std::uint16_t prev_cnt = view_count[i];
            closest[i] = (prev_cnt == 0u) ? local_closest : fmaxf(closest[i], local_closest);
            view_count[i] = (prev_cnt < 0xFFFFu) ? static_cast<std::uint16_t>(prev_cnt + 1u) : 0xFFFFu;
        }

        // ---- Centered Karras LBVH ----

        __device__ __forceinline__ std::uint32_t float_to_ordered_uint(const float f) {
            const std::uint32_t u = __float_as_uint(f);
            return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
        }

        __device__ __forceinline__ float ordered_uint_to_float(const std::uint32_t u) {
            return __uint_as_float((u & 0x80000000u) ? (u & 0x7FFFFFFFu) : ~u);
        }

        __device__ __forceinline__ void atomic_min_float(std::uint32_t* addr, const float val) {
            atomicMin(addr, float_to_ordered_uint(val));
        }

        __device__ __forceinline__ void atomic_max_float(std::uint32_t* addr, const float val) {
            atomicMax(addr, float_to_ordered_uint(val));
        }

        __device__ __forceinline__ glm::fmat3 quat_to_mat3_safe(const float* q_ptr) {
            const float w = q_ptr[0];
            const float x = q_ptr[1];
            const float y = q_ptr[2];
            const float z = q_ptr[3];
            const float n2 = w * w + x * x + y * y + z * z;
            const float inv_n = (n2 > 1e-16f) ? rsqrtf(n2) : 0.0f;
            const float qw = w * inv_n;
            const float qx = x * inv_n;
            const float qy = y * inv_n;
            const float qz = z * inv_n;
            const float xx = qx * qx;
            const float yy = qy * qy;
            const float zz = qz * qz;
            const float xy = qx * qy;
            const float xz = qx * qz;
            const float yz = qy * qz;
            const float wx = qw * qx;
            const float wy = qw * qy;
            const float wz = qw * qz;
            // Column-major glm::fmat3 matching R * v.
            return glm::fmat3(
                1.0f - 2.0f * (yy + zz), 2.0f * (xy + wz), 2.0f * (xz - wy),
                2.0f * (xy - wz), 1.0f - 2.0f * (xx + zz), 2.0f * (yz + wx),
                2.0f * (xz + wy), 2.0f * (yz - wx), 1.0f - 2.0f * (xx + yy));
        }

        __device__ __forceinline__ float eval_leaf_splat_alpha(
            const glm::fvec3& p,
            const float* __restrict__ leaf_means,
            const float* __restrict__ leaf_scales,
            const float* __restrict__ leaf_quats,
            const float* __restrict__ leaf_opacities,
            const float* __restrict__ leaf_cutoff_q,
            const std::size_t leaf) {
            const float alpha0 = leaf_opacities[leaf];
            if (!(alpha0 > 0.0f) || !isfinite(alpha0)) {
                return 0.0f;
            }
            const float sx = leaf_scales[leaf * 3u + 0u];
            const float sy = leaf_scales[leaf * 3u + 1u];
            const float sz = leaf_scales[leaf * 3u + 2u];
            if (!(sx > 1e-8f && sy > 1e-8f && sz > 1e-8f)) {
                return 0.0f;
            }
            const glm::fvec3 d(
                p.x - leaf_means[leaf * 3u + 0u],
                p.y - leaf_means[leaf * 3u + 1u],
                p.z - leaf_means[leaf * 3u + 2u]);
            const glm::fmat3 R = quat_to_mat3_safe(leaf_quats + leaf * 4u);
            const glm::fvec3 local = glm::transpose(R) * d;
            const float qx = local.x / sx;
            const float qy = local.y / sy;
            const float qz = local.z / sz;
            const float q = qx * qx + qy * qy + qz * qz;
            const float q_cut = leaf_cutoff_q[leaf];
            if (q > q_cut || !isfinite(q)) {
                return 0.0f;
            }
            return fminf(fmaxf(alpha0 * expf(-0.5f * q), 0.0f), 1.0f);
        }

        __global__ void sum_centroids_kernel(
            const float* __restrict__ means,
            const std::size_t n,
            double* __restrict__ sum_xyz) {
            const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            double lx = 0.0;
            double ly = 0.0;
            double lz = 0.0;
            if (i < n) {
                lx = static_cast<double>(means[i * 3u + 0u]);
                ly = static_cast<double>(means[i * 3u + 1u]);
                lz = static_cast<double>(means[i * 3u + 2u]);
            }
            __shared__ double sx[kBlockSize];
            __shared__ double sy[kBlockSize];
            __shared__ double sz[kBlockSize];
            sx[threadIdx.x] = lx;
            sy[threadIdx.x] = ly;
            sz[threadIdx.x] = lz;
            __syncthreads();
            for (unsigned int s = kBlockSize >> 1u; s > 0u; s >>= 1u) {
                if (threadIdx.x < s) {
                    sx[threadIdx.x] += sx[threadIdx.x + s];
                    sy[threadIdx.x] += sy[threadIdx.x + s];
                    sz[threadIdx.x] += sz[threadIdx.x + s];
                }
                __syncthreads();
            }
            if (threadIdx.x == 0u) {
                atomicAdd(&sum_xyz[0], sx[0]);
                atomicAdd(&sum_xyz[1], sy[0]);
                atomicAdd(&sum_xyz[2], sz[0]);
            }
        }

        __global__ void centered_bounds_kernel(
            const float* __restrict__ means,
            const std::size_t n,
            const double* __restrict__ sum_xyz,
            std::uint32_t* __restrict__ bounds_ordered) {
            const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= n) {
                return;
            }
            const double inv_n = 1.0 / static_cast<double>(n);
            const float cx = static_cast<float>(static_cast<double>(means[i * 3u + 0u]) - sum_xyz[0] * inv_n);
            const float cy = static_cast<float>(static_cast<double>(means[i * 3u + 1u]) - sum_xyz[1] * inv_n);
            const float cz = static_cast<float>(static_cast<double>(means[i * 3u + 2u]) - sum_xyz[2] * inv_n);
            atomic_min_float(&bounds_ordered[0], cx);
            atomic_min_float(&bounds_ordered[1], cy);
            atomic_min_float(&bounds_ordered[2], cz);
            atomic_max_float(&bounds_ordered[3], cx);
            atomic_max_float(&bounds_ordered[4], cy);
            atomic_max_float(&bounds_ordered[5], cz);
        }

        __global__ void compute_morton_keys_kernel(
            const float* __restrict__ means,
            const std::size_t n,
            const double* __restrict__ sum_xyz,
            const std::uint32_t* __restrict__ bounds_ordered,
            std::uint64_t* __restrict__ keys,
            std::uint32_t* __restrict__ indices) {
            const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= n) {
                return;
            }
            const double inv_n = 1.0 / static_cast<double>(n);
            const float minx = ordered_uint_to_float(bounds_ordered[0]);
            const float miny = ordered_uint_to_float(bounds_ordered[1]);
            const float minz = ordered_uint_to_float(bounds_ordered[2]);
            const float maxx = ordered_uint_to_float(bounds_ordered[3]);
            const float maxy = ordered_uint_to_float(bounds_ordered[4]);
            const float maxz = ordered_uint_to_float(bounds_ordered[5]);
            const float cx = static_cast<float>(static_cast<double>(means[i * 3u + 0u]) - sum_xyz[0] * inv_n);
            const float cy = static_cast<float>(static_cast<double>(means[i * 3u + 1u]) - sum_xyz[1] * inv_n);
            const float cz = static_cast<float>(static_cast<double>(means[i * 3u + 2u]) - sum_xyz[2] * inv_n);
            const std::uint32_t mx = core::morton_coordinate(cx, minx, core::morton_multiplier(maxx - minx));
            const std::uint32_t my = core::morton_coordinate(cy, miny, core::morton_multiplier(maxy - miny));
            const std::uint32_t mz = core::morton_coordinate(cz, minz, core::morton_multiplier(maxz - minz));
            keys[i] = core::morton_encode(mx, my, mz);
            indices[i] = static_cast<std::uint32_t>(i);
        }

        __global__ void build_sorted_leaves_and_aabbs_kernel(
            const float* __restrict__ means,
            const float* __restrict__ scales,
            const float* __restrict__ quats,
            const float* __restrict__ opacities,
            const float* __restrict__ cutoff_q_in,
            const std::uint32_t* __restrict__ sorted_indices,
            const std::size_t n,
            float* __restrict__ leaf_means,
            float* __restrict__ leaf_scales,
            float* __restrict__ leaf_quats,
            float* __restrict__ leaf_opacities,
            float* __restrict__ leaf_cutoff_q,
            float3* __restrict__ leaf_min,
            float3* __restrict__ leaf_max) {
            const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= n) {
                return;
            }
            const std::size_t g = (sorted_indices != nullptr)
                                      ? static_cast<std::size_t>(sorted_indices[i])
                                      : i;
            const float mx = means[g * 3u + 0u];
            const float my = means[g * 3u + 1u];
            const float mz = means[g * 3u + 2u];
            const float sx = fmaxf(scales[g * 3u + 0u], 0.0f);
            const float sy = fmaxf(scales[g * 3u + 1u], 0.0f);
            const float sz = fmaxf(scales[g * 3u + 2u], 0.0f);
            const float qw = quats[g * 4u + 0u];
            const float qx = quats[g * 4u + 1u];
            const float qy = quats[g * 4u + 2u];
            const float qz = quats[g * 4u + 3u];
            const float op = opacities[g];
            const float q_cut = (cutoff_q_in != nullptr)
                                    ? fminf(fmaxf(cutoff_q_in[g], 0.0f), kLbvhCutoffQ)
                                    : kLbvhCutoffQ;

            leaf_means[i * 3u + 0u] = mx;
            leaf_means[i * 3u + 1u] = my;
            leaf_means[i * 3u + 2u] = mz;
            leaf_scales[i * 3u + 0u] = sx;
            leaf_scales[i * 3u + 1u] = sy;
            leaf_scales[i * 3u + 2u] = sz;
            leaf_quats[i * 4u + 0u] = qw;
            leaf_quats[i * 4u + 1u] = qx;
            leaf_quats[i * 4u + 2u] = qy;
            leaf_quats[i * 4u + 3u] = qz;
            leaf_opacities[i] = op;
            leaf_cutoff_q[i] = q_cut;

            // Match eval_leaf_splat_alpha's per-splat q_cut exactly so leaf AABBs stay tight
            // while never pruning contributing tails.
            const float k = (op > 0.0f && isfinite(op)) ? sqrtf(q_cut) : 0.0f;
            const glm::fmat3 R = quat_to_mat3_safe(leaf_quats + i * 4u);
            const float ex = k * sqrtf(
                                     (R[0][0] * sx) * (R[0][0] * sx) +
                                     (R[1][0] * sy) * (R[1][0] * sy) +
                                     (R[2][0] * sz) * (R[2][0] * sz));
            const float ey = k * sqrtf(
                                     (R[0][1] * sx) * (R[0][1] * sx) +
                                     (R[1][1] * sy) * (R[1][1] * sy) +
                                     (R[2][1] * sz) * (R[2][1] * sz));
            const float ez = k * sqrtf(
                                     (R[0][2] * sx) * (R[0][2] * sx) +
                                     (R[1][2] * sy) * (R[1][2] * sy) +
                                     (R[2][2] * sz) * (R[2][2] * sz));
            leaf_min[i] = make_float3(mx - ex, my - ey, mz - ez);
            leaf_max[i] = make_float3(mx + ex, my + ey, mz + ez);
        }

        __device__ __forceinline__ int karras_clz_delta(
            const std::uint64_t* __restrict__ codes,
            const int n,
            const int i,
            const int j) {
            if (j < 0 || j >= n) {
                return -1;
            }
            const std::uint64_t ci = codes[i];
            const std::uint64_t cj = codes[j];
            if (ci != cj) {
                return __clzll(ci ^ cj);
            }
            return 64 + __clz(static_cast<unsigned int>(i ^ j));
        }

        // High bit marks a leaf child index.
        constexpr std::uint32_t kLeafBit = 0x80000000u;

        __global__ void build_karras_topology_kernel(
            const std::uint64_t* __restrict__ sorted_keys,
            const int n,
            std::uint32_t* __restrict__ child_left,
            std::uint32_t* __restrict__ child_right,
            std::int32_t* __restrict__ internal_parent,
            std::int32_t* __restrict__ leaf_parent) {
            const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (idx >= n - 1) {
                return;
            }
            if (idx == 0) {
                internal_parent[0] = -1;
            }
            const int d = (karras_clz_delta(sorted_keys, n, idx, idx + 1) -
                           karras_clz_delta(sorted_keys, n, idx, idx - 1)) >= 0
                              ? 1
                              : -1;
            const int delta_min = karras_clz_delta(sorted_keys, n, idx, idx - d);
            int l_max = 2;
            while (karras_clz_delta(sorted_keys, n, idx, idx + l_max * d) > delta_min) {
                l_max <<= 1;
            }
            int l = 0;
            for (int t = l_max >> 1; t >= 1; t >>= 1) {
                if (karras_clz_delta(sorted_keys, n, idx, idx + (l + t) * d) > delta_min) {
                    l += t;
                }
            }
            const int j = idx + l * d;
            const int first = min(idx, j);
            const int last = max(idx, j);
            const int delta_node = karras_clz_delta(sorted_keys, n, first, last);
            int split = first;
            int step = last - first;
            do {
                step = (step + 1) >> 1;
                const int new_split = split + step;
                if (new_split < last && karras_clz_delta(sorted_keys, n, first, new_split) > delta_node) {
                    split = new_split;
                }
            } while (step > 1);

            if (split == first) {
                child_left[idx] = static_cast<std::uint32_t>(split) | kLeafBit;
                leaf_parent[split] = idx;
            } else {
                child_left[idx] = static_cast<std::uint32_t>(split);
                internal_parent[split] = idx;
            }
            if (split + 1 == last) {
                child_right[idx] = static_cast<std::uint32_t>(split + 1) | kLeafBit;
                leaf_parent[split + 1] = idx;
            } else {
                child_right[idx] = static_cast<std::uint32_t>(split + 1);
                internal_parent[split + 1] = idx;
            }
        }

        __device__ __forceinline__ float3 load_float3_cg(const float3* ptr) {
            return make_float3(__ldcg(&ptr->x), __ldcg(&ptr->y), __ldcg(&ptr->z));
        }

        __global__ void refit_lbvh_aabbs_kernel(
            const int n,
            const std::uint32_t* __restrict__ child_left,
            const std::uint32_t* __restrict__ child_right,
            const std::int32_t* __restrict__ internal_parent,
            const std::int32_t* __restrict__ leaf_parent,
            const float3* __restrict__ leaf_min,
            const float3* __restrict__ leaf_max,
            float3* __restrict__ node_min,
            float3* __restrict__ node_max,
            int* __restrict__ visit_count) {
            const int leaf = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
            if (leaf >= n) {
                return;
            }
            int p = leaf_parent[leaf];
            while (p >= 0) {
                if (atomicAdd(&visit_count[p], 1) == 0) {
                    return;
                }
                const std::uint32_t l = child_left[p];
                const std::uint32_t r = child_right[p];
                const float3 lmin = (l & kLeafBit) ? leaf_min[l & ~kLeafBit] : load_float3_cg(&node_min[l]);
                const float3 lmax = (l & kLeafBit) ? leaf_max[l & ~kLeafBit] : load_float3_cg(&node_max[l]);
                const float3 rmin = (r & kLeafBit) ? leaf_min[r & ~kLeafBit] : load_float3_cg(&node_min[r]);
                const float3 rmax = (r & kLeafBit) ? leaf_max[r & ~kLeafBit] : load_float3_cg(&node_max[r]);
                node_min[p] = make_float3(fminf(lmin.x, rmin.x), fminf(lmin.y, rmin.y), fminf(lmin.z, rmin.z));
                node_max[p] = make_float3(fmaxf(lmax.x, rmax.x), fmaxf(lmax.y, rmax.y), fmaxf(lmax.z, rmax.z));
                __threadfence();
                p = internal_parent[p];
            }
        }

        __device__ __forceinline__ bool point_in_aabb(
            const glm::fvec3& p,
            const float3 bmin,
            const float3 bmax) {
            return p.x >= bmin.x && p.x <= bmax.x &&
                   p.y >= bmin.y && p.y <= bmax.y &&
                   p.z >= bmin.z && p.z <= bmax.z;
        }

        __global__ void eval_single_splat_kernel(
            const float* __restrict__ leaf_means,
            const float* __restrict__ leaf_scales,
            const float* __restrict__ leaf_quats,
            const float* __restrict__ leaf_opacities,
            const float* __restrict__ leaf_cutoff_q,
            const float* __restrict__ query_points,
            const std::size_t num_queries,
            float* __restrict__ out_occ) {
            const std::size_t qi = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (qi >= num_queries) {
                return;
            }
            const glm::fvec3 p(
                query_points[qi * 3u + 0u],
                query_points[qi * 3u + 1u],
                query_points[qi * 3u + 2u]);
            out_occ[qi] = eval_leaf_splat_alpha(
                p, leaf_means, leaf_scales, leaf_quats, leaf_opacities, leaf_cutoff_q, 0u);
        }

        __global__ void eval_static_lbvh_kernel(
            const float* __restrict__ leaf_means,
            const float* __restrict__ leaf_scales,
            const float* __restrict__ leaf_quats,
            const float* __restrict__ leaf_opacities,
            const float* __restrict__ leaf_cutoff_q,
            const std::uint32_t* __restrict__ child_left,
            const std::uint32_t* __restrict__ child_right,
            const float3* __restrict__ leaf_min,
            const float3* __restrict__ leaf_max,
            const float3* __restrict__ node_min,
            const float3* __restrict__ node_max,
            const float* __restrict__ query_points,
            const std::size_t num_queries,
            float* __restrict__ out_occ,
            unsigned int* __restrict__ overflow_flag) {
            const std::size_t qi = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (qi >= num_queries) {
                return;
            }
            const glm::fvec3 p(
                query_points[qi * 3u + 0u],
                query_points[qi * 3u + 1u],
                query_points[qi * 3u + 2u]);
            if (!point_in_aabb(p, node_min[0], node_max[0])) {
                out_occ[qi] = 0.0f;
                return;
            }

            std::int32_t stack[kLbvhStackDepth];
            int sp = 0;
            stack[sp++] = 0;
            float T = 1.0f;

            while (sp > 0) {
                const std::int32_t node = stack[--sp];
                const std::uint32_t children[2] = {child_left[node], child_right[node]};
#pragma unroll
                for (int c = 0; c < 2; ++c) {
                    const std::uint32_t ch = children[c];
                    if (ch & kLeafBit) {
                        const std::uint32_t leaf = ch & ~kLeafBit;
                        if (point_in_aabb(p, leaf_min[leaf], leaf_max[leaf])) {
                            const float a = eval_leaf_splat_alpha(
                                p, leaf_means, leaf_scales, leaf_quats, leaf_opacities, leaf_cutoff_q,
                                static_cast<std::size_t>(leaf));
                            T *= (1.0f - a);
                        }
                    } else if (point_in_aabb(p, node_min[ch], node_max[ch])) {
                        if (sp >= kLbvhStackDepth) {
                            atomicAdd(overflow_flag, 1u);
                            out_occ[qi] = 1.0f - T;
                            return;
                        }
                        stack[sp++] = static_cast<std::int32_t>(ch);
                    }
                }
                if (T <= 1e-4f) {
                    break;
                }
            }
            out_occ[qi] = 1.0f - T;
        }

        __global__ void filter_splats_mask_kernel(
            const float* __restrict__ means,
            const float* __restrict__ log_scales,
            const float* __restrict__ quats,
            const float* __restrict__ opacity_logits,
            const bool* __restrict__ deleted_mask,
            const std::size_t num_splats,
            const bool has_cropbox,
            const glm::mat4 world_to_box,
            const glm::vec3 box_half_extents,
            const float max_range,
            const float* __restrict__ cam_centers_xyz,
            const std::size_t num_cameras,
            std::uint8_t* __restrict__ out_keep) {
            const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= num_splats) {
                return;
            }
            if (deleted_mask != nullptr && deleted_mask[i]) {
                out_keep[i] = 0u;
                return;
            }

            const float mx = means[i * 3u + 0u];
            const float my = means[i * 3u + 1u];
            const float mz = means[i * 3u + 2u];
            const float sx = log_scales[i * 3u + 0u];
            const float sy = log_scales[i * 3u + 1u];
            const float sz = log_scales[i * 3u + 2u];
            const float qw = quats[i * 4u + 0u];
            const float qx = quats[i * 4u + 1u];
            const float qy = quats[i * 4u + 2u];
            const float qz = quats[i * 4u + 3u];
            const float op_logit = opacity_logits[i];

            if (!isfinite(mx) || !isfinite(my) || !isfinite(mz) ||
                !isfinite(sx) || !isfinite(sy) || !isfinite(sz) ||
                !isfinite(qw) || !isfinite(qx) || !isfinite(qy) || !isfinite(qz) ||
                !isfinite(op_logit)) {
                out_keep[i] = 0u;
                return;
            }
            if (!isfinite(expf(sx)) || !isfinite(expf(sy)) || !isfinite(expf(sz))) {
                out_keep[i] = 0u;
                return;
            }
            if (!(qw * qw + qx * qx + qy * qy + qz * qz > 1e-16f)) {
                out_keep[i] = 0u;
                return;
            }
            const float opacity = 1.0f / (1.0f + expf(-op_logit));
            constexpr float kMinOpacity = 1.0f / 255.0f;
            if (!(opacity > kMinOpacity)) {
                out_keep[i] = 0u;
                return;
            }

            if (has_cropbox) {
                const glm::vec4 local = world_to_box * glm::vec4(mx, my, mz, 1.0f);
                if (fabsf(local.x) > box_half_extents.x ||
                    fabsf(local.y) > box_half_extents.y ||
                    fabsf(local.z) > box_half_extents.z) {
                    out_keep[i] = 0u;
                    return;
                }
            }

            if (max_range > 0.0f && num_cameras > 0u && cam_centers_xyz != nullptr) {
                const float max_r2 = max_range * max_range;
                bool within = false;
                for (std::size_t c = 0; c < num_cameras; ++c) {
                    const float dx = mx - cam_centers_xyz[c * 3u + 0u];
                    const float dy = my - cam_centers_xyz[c * 3u + 1u];
                    const float dz = mz - cam_centers_xyz[c * 3u + 2u];
                    if (dx * dx + dy * dy + dz * dz <= max_r2) {
                        within = true;
                        break;
                    }
                }
                if (!within) {
                    out_keep[i] = 0u;
                    return;
                }
            }

            out_keep[i] = 1u;
        }

        __global__ void project_world_points_kernel(
            const MeshCameraView view,
            const glm::fvec3* __restrict__ world_pts,
            const std::size_t n,
            ProjectedPixel* __restrict__ out) {
            const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= n) {
                return;
            }
            out[i] = project_world_point(view, world_pts[i]);
        }

        __global__ void unproject_world_rays_kernel(
            const MeshCameraView view,
            const glm::fvec2* __restrict__ pixels,
            const std::size_t n,
            UnprojectedRay* __restrict__ out) {
            const std::size_t i = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
            if (i >= n) {
                return;
            }
            out[i] = unproject_pixel_ray(view, pixels[i].x, pixels[i].y);
        }

    } // namespace

    void launch_classify_mask_gpu(
        const float* src_f32,
        std::uint8_t* dst_u8,
        const std::uint64_t count,
        const bool segment_and_ignore,
        const bool invert,
        const float threshold,
        const cudaStream_t stream) {
        if (count == 0u) {
            return;
        }
        const bool effective_invert = !segment_and_ignore && invert;
        classify_mask_kernel<<<div_up_u32(count, kBlockSize), kBlockSize, 0, stream>>>(
            src_f32, dst_u8, count, segment_and_ignore, effective_invert, threshold);
        LFS_CUDA_LAUNCH_CHECK(stream, "classify_mask_kernel");
    }

    void adaptive_sample_view(
        const float* sample_points,
        const std::uint64_t num_samples,
        const MeshCameraView& view,
        const float* band_chw,
        const std::uint8_t* mask_hw,
        const AdaptiveSampleParams& params,
        float* carve,
        float* weight,
        float* vote,
        float* solid,
        float* closest,
        std::uint16_t* view_count,
        const cudaStream_t stream) {
        if (num_samples == 0u || view.width <= 0 || view.height <= 0) {
            return;
        }
        adaptive_sample_view_kernel<<<div_up_u32(num_samples, kBlockSize), kBlockSize, 0, stream>>>(
            sample_points, num_samples, view, band_chw, mask_hw, params,
            carve, weight, vote, solid, closest, view_count);
        LFS_CUDA_LAUNCH_CHECK(stream, "adaptive_sample_view_kernel");
    }

    struct StaticSplatLbvh::Impl {
        std::size_t num_splats = 0u;
        cudaStream_t stream_ = nullptr;
        DeviceBuffer leaf_means;
        DeviceBuffer leaf_scales;
        DeviceBuffer leaf_quats;
        DeviceBuffer leaf_opacities;
        DeviceBuffer leaf_cutoff_q;
        DeviceBuffer leaf_min;
        DeviceBuffer leaf_max;
        DeviceBuffer node_min;
        DeviceBuffer node_max;
        DeviceBuffer child_left;
        DeviceBuffer child_right;
        DeviceBuffer overflow_flag;

        void set_stream(const cudaStream_t s) noexcept {
            stream_ = s;
            leaf_means.set_stream(s);
            leaf_scales.set_stream(s);
            leaf_quats.set_stream(s);
            leaf_opacities.set_stream(s);
            leaf_cutoff_q.set_stream(s);
            leaf_min.set_stream(s);
            leaf_max.set_stream(s);
            node_min.set_stream(s);
            node_max.set_stream(s);
            child_left.set_stream(s);
            child_right.set_stream(s);
            overflow_flag.set_stream(s);
        }
    };

    StaticSplatLbvh::~StaticSplatLbvh() {
        reset();
    }

    StaticSplatLbvh::StaticSplatLbvh(StaticSplatLbvh&& other) noexcept
        : impl_(other.impl_) {
        other.impl_ = nullptr;
    }

    StaticSplatLbvh& StaticSplatLbvh::operator=(StaticSplatLbvh&& other) noexcept {
        if (this != &other) {
            reset();
            impl_ = other.impl_;
            other.impl_ = nullptr;
        }
        return *this;
    }

    void StaticSplatLbvh::reset() noexcept {
        delete impl_;
        impl_ = nullptr;
    }

    std::size_t StaticSplatLbvh::size() const noexcept {
        return impl_ != nullptr ? impl_->num_splats : 0u;
    }

    bool StaticSplatLbvh::build(
        const float* splat_means,
        const float* splat_scales,
        const float* splat_quats,
        const float* splat_opacities,
        const float* splat_cutoff_q,
        const std::size_t num_splats,
        std::string* error_out,
        const cudaStream_t stream) {
        auto fail = [&](std::string msg) {
            reset();
            if (error_out != nullptr) {
                *error_out = std::move(msg);
            }
            return false;
        };
        reset();
        if (num_splats == 0u) {
            return true;
        }
        if (num_splats > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
            return fail("LBVH splat count exceeds 32-bit node index limit");
        }

        const int n = static_cast<int>(num_splats);
        try {
            auto next = std::make_unique<Impl>();
            next->num_splats = num_splats;
            next->stream_ = stream;
            next->leaf_means = DeviceBuffer(num_splats * 3u * sizeof(float), stream);
            next->leaf_scales = DeviceBuffer(num_splats * 3u * sizeof(float), stream);
            next->leaf_quats = DeviceBuffer(num_splats * 4u * sizeof(float), stream);
            next->leaf_opacities = DeviceBuffer(num_splats * sizeof(float), stream);
            next->leaf_cutoff_q = DeviceBuffer(num_splats * sizeof(float), stream);
            next->leaf_min = DeviceBuffer(num_splats * sizeof(float3), stream);
            next->leaf_max = DeviceBuffer(num_splats * sizeof(float3), stream);
            next->overflow_flag = DeviceBuffer(sizeof(unsigned int), stream);

            if (num_splats == 1u) {
                build_sorted_leaves_and_aabbs_kernel<<<1, 1, 0, stream>>>(
                    splat_means, splat_scales, splat_quats, splat_opacities, splat_cutoff_q,
                    nullptr, 1u,
                    next->leaf_means.as<float>(),
                    next->leaf_scales.as<float>(),
                    next->leaf_quats.as<float>(),
                    next->leaf_opacities.as<float>(),
                    next->leaf_cutoff_q.as<float>(),
                    next->leaf_min.as<float3>(),
                    next->leaf_max.as<float3>());
                LFS_CUDA_LAUNCH_CHECK(stream, "build_sorted_leaves_and_aabbs_kernel");
                if (const cudaError_t err = cudaStreamSynchronize(stream); err != cudaSuccess) {
                    return fail(std::string("LBVH single-splat sync failed: ") + cudaGetErrorString(err));
                }
                impl_ = next.release();
                return true;
            }

            DeviceBuffer sum_xyz(3 * sizeof(double), stream);
            DeviceBuffer bounds_ord(6 * sizeof(std::uint32_t), stream);
            DeviceBuffer keys_in(num_splats * sizeof(std::uint64_t), stream);
            DeviceBuffer keys_sorted(num_splats * sizeof(std::uint64_t), stream);
            DeviceBuffer idx_in(num_splats * sizeof(std::uint32_t), stream);
            DeviceBuffer idx_sorted(num_splats * sizeof(std::uint32_t), stream);

            const std::uint32_t init_bounds[6] = {
                0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu,
                0u, 0u, 0u,
            };
            if (const cudaError_t err = cudaMemsetAsync(sum_xyz.ptr, 0, 3 * sizeof(double), stream);
                err != cudaSuccess) {
                return fail(std::string("cudaMemsetAsync(sum_xyz) failed: ") + cudaGetErrorString(err));
            }
            if (const cudaError_t err = cudaMemcpyAsync(bounds_ord.ptr, init_bounds, sizeof(init_bounds), cudaMemcpyHostToDevice, stream);
                err != cudaSuccess) {
                return fail(std::string("cudaMemcpyAsync(init_bounds) failed: ") + cudaGetErrorString(err));
            }

            sum_centroids_kernel<<<div_up_u32(num_splats, kBlockSize), kBlockSize, 0, stream>>>(
                splat_means, num_splats, sum_xyz.as<double>());
            LFS_CUDA_LAUNCH_CHECK(stream, "sum_centroids_kernel");

            centered_bounds_kernel<<<div_up_u32(num_splats, kBlockSize), kBlockSize, 0, stream>>>(
                splat_means, num_splats, sum_xyz.as<double>(), bounds_ord.as<std::uint32_t>());
            LFS_CUDA_LAUNCH_CHECK(stream, "centered_bounds_kernel");

            compute_morton_keys_kernel<<<div_up_u32(num_splats, kBlockSize), kBlockSize, 0, stream>>>(
                splat_means, num_splats, sum_xyz.as<double>(), bounds_ord.as<std::uint32_t>(),
                keys_in.as<std::uint64_t>(), idx_in.as<std::uint32_t>());
            LFS_CUDA_LAUNCH_CHECK(stream, "compute_morton_keys_kernel");

            size_t sort_temp_bytes = 0;
            const cudaError_t sort_q = cub::DeviceRadixSort::SortPairs(
                nullptr, sort_temp_bytes,
                keys_in.as<std::uint64_t>(), keys_sorted.as<std::uint64_t>(),
                idx_in.as<std::uint32_t>(), idx_sorted.as<std::uint32_t>(),
                n, 0, 63, stream);
            if (sort_q != cudaSuccess) {
                return fail(std::string("CUB radix sort query failed: ") + cudaGetErrorString(sort_q));
            }
            DeviceBuffer sort_temp(sort_temp_bytes, stream);
            const cudaError_t sort_e = cub::DeviceRadixSort::SortPairs(
                sort_temp.ptr, sort_temp_bytes,
                keys_in.as<std::uint64_t>(), keys_sorted.as<std::uint64_t>(),
                idx_in.as<std::uint32_t>(), idx_sorted.as<std::uint32_t>(),
                n, 0, 63, stream);
            if (sort_e != cudaSuccess) {
                return fail(std::string("CUB radix sort failed: ") + cudaGetErrorString(sort_e));
            }
            LFS_CUDA_LAUNCH_CHECK(stream, "cub_sort_morton_pairs");

            const std::size_t n_internal = num_splats - 1u;
            next->node_min = DeviceBuffer(n_internal * sizeof(float3), stream);
            next->node_max = DeviceBuffer(n_internal * sizeof(float3), stream);
            next->child_left = DeviceBuffer(n_internal * sizeof(std::uint32_t), stream);
            next->child_right = DeviceBuffer(n_internal * sizeof(std::uint32_t), stream);
            DeviceBuffer internal_parent(n_internal * sizeof(std::int32_t), stream);
            DeviceBuffer leaf_parent(num_splats * sizeof(std::int32_t), stream);
            DeviceBuffer visit_count(n_internal * sizeof(int), stream);

            build_sorted_leaves_and_aabbs_kernel<<<div_up_u32(num_splats, kBlockSize), kBlockSize, 0, stream>>>(
                splat_means, splat_scales, splat_quats, splat_opacities, splat_cutoff_q,
                idx_sorted.as<std::uint32_t>(), num_splats,
                next->leaf_means.as<float>(),
                next->leaf_scales.as<float>(),
                next->leaf_quats.as<float>(),
                next->leaf_opacities.as<float>(),
                next->leaf_cutoff_q.as<float>(),
                next->leaf_min.as<float3>(),
                next->leaf_max.as<float3>());
            LFS_CUDA_LAUNCH_CHECK(stream, "build_sorted_leaves_and_aabbs_kernel");

            build_karras_topology_kernel<<<div_up_u32(n_internal, kBlockSize), kBlockSize, 0, stream>>>(
                keys_sorted.as<std::uint64_t>(), n,
                next->child_left.as<std::uint32_t>(), next->child_right.as<std::uint32_t>(),
                internal_parent.as<std::int32_t>(), leaf_parent.as<std::int32_t>());
            LFS_CUDA_LAUNCH_CHECK(stream, "build_karras_topology_kernel");

            if (const cudaError_t err = cudaMemsetAsync(visit_count.ptr, 0, n_internal * sizeof(int), stream);
                err != cudaSuccess) {
                return fail(std::string("cudaMemsetAsync(visit_count) failed: ") + cudaGetErrorString(err));
            }

            refit_lbvh_aabbs_kernel<<<div_up_u32(num_splats, kBlockSize), kBlockSize, 0, stream>>>(
                n,
                next->child_left.as<std::uint32_t>(), next->child_right.as<std::uint32_t>(),
                internal_parent.as<std::int32_t>(), leaf_parent.as<std::int32_t>(),
                next->leaf_min.as<float3>(), next->leaf_max.as<float3>(),
                next->node_min.as<float3>(), next->node_max.as<float3>(),
                visit_count.as<int>());
            LFS_CUDA_LAUNCH_CHECK(stream, "refit_lbvh_aabbs_kernel");

            if (const cudaError_t sync_err = cudaStreamSynchronize(stream); sync_err != cudaSuccess) {
                return fail(std::string("LBVH build sync failed: ") + cudaGetErrorString(sync_err));
            }
            impl_ = next.release();
            return true;
        } catch (const std::exception& e) {
            return fail(e.what());
        }
    }

    bool StaticSplatLbvh::eval(
        const float* query_points,
        const std::size_t num_queries,
        float* out_static_occupancy,
        std::string* error_out,
        const cudaStream_t stream) const {
        auto fail = [&](std::string msg) {
            if (error_out != nullptr) {
                *error_out = std::move(msg);
            }
            return false;
        };
        if (num_queries == 0u) {
            return true;
        }
        if (impl_ == nullptr || impl_->num_splats == 0u) {
            const cudaError_t err = cudaMemsetAsync(
                out_static_occupancy, 0, num_queries * sizeof(float), stream);
            if (err != cudaSuccess) {
                return fail(std::string("cudaMemsetAsync failed: ") + cudaGetErrorString(err));
            }
            return true;
        }
        impl_->set_stream(stream);
        if (impl_->num_splats == 1u) {
            eval_single_splat_kernel<<<div_up_u32(num_queries, kBlockSize), kBlockSize, 0, stream>>>(
                impl_->leaf_means.as<float>(),
                impl_->leaf_scales.as<float>(),
                impl_->leaf_quats.as<float>(),
                impl_->leaf_opacities.as<float>(),
                impl_->leaf_cutoff_q.as<float>(),
                query_points, num_queries, out_static_occupancy);
            LFS_CUDA_LAUNCH_CHECK(stream, "eval_single_splat_kernel");
            return true;
        }

        if (const cudaError_t err = cudaMemsetAsync(
                impl_->overflow_flag.ptr, 0, sizeof(unsigned int), stream);
            err != cudaSuccess) {
            return fail(std::string("cudaMemsetAsync(overflow_flag) failed: ") + cudaGetErrorString(err));
        }

        eval_static_lbvh_kernel<<<div_up_u32(num_queries, kBlockSize), kBlockSize, 0, stream>>>(
            impl_->leaf_means.as<float>(),
            impl_->leaf_scales.as<float>(),
            impl_->leaf_quats.as<float>(),
            impl_->leaf_opacities.as<float>(),
            impl_->leaf_cutoff_q.as<float>(),
            impl_->child_left.as<std::uint32_t>(),
            impl_->child_right.as<std::uint32_t>(),
            impl_->leaf_min.as<float3>(),
            impl_->leaf_max.as<float3>(),
            impl_->node_min.as<float3>(),
            impl_->node_max.as<float3>(),
            query_points, num_queries, out_static_occupancy,
            impl_->overflow_flag.as<unsigned int>());
        LFS_CUDA_LAUNCH_CHECK(stream, "eval_static_lbvh_kernel");

        unsigned int overflow_host = 0u;
        const cudaError_t copy_err = cudaMemcpyAsync(
            &overflow_host, impl_->overflow_flag.ptr, sizeof(unsigned int), cudaMemcpyDeviceToHost, stream);
        const cudaError_t sync_err = cudaStreamSynchronize(stream);
        if (copy_err != cudaSuccess || sync_err != cudaSuccess) {
            char msg[256];
            std::snprintf(
                msg, sizeof(msg),
                "LBVH completion failed: copy=%s, sync=%s",
                cudaGetErrorString(copy_err), cudaGetErrorString(sync_err));
            return fail(msg);
        }
        if (overflow_host != 0u) {
            char msg[256];
            std::snprintf(
                msg, sizeof(msg),
                "LBVH traversal stack overflow (depth %d exceeded by %u queries)",
                kLbvhStackDepth, overflow_host);
            return fail(msg);
        }
        return true;
    }

    bool adaptive_eval_static_lbvh_impl(
        const float* splat_means,
        const float* splat_scales,
        const float* splat_quats,
        const float* splat_opacities,
        const std::size_t num_splats,
        const float* query_points,
        const std::size_t num_queries,
        float* out_static_occupancy,
        std::string* error_out,
        const cudaStream_t stream) {
        if (num_queries == 0u) {
            return true;
        }
        StaticSplatLbvh lbvh;
        if (!lbvh.build(
                splat_means, splat_scales, splat_quats, splat_opacities,
                nullptr, num_splats, error_out, stream)) {
            return false;
        }
        return lbvh.eval(query_points, num_queries, out_static_occupancy, error_out, stream);
    }

    void filter_splats_mask_gpu(
        const float* means,
        const float* log_scales,
        const float* quats,
        const float* opacity_logits,
        const bool* deleted_mask,
        const std::size_t num_splats,
        const bool has_cropbox,
        const glm::mat4& world_to_box,
        const glm::vec3& box_half_extents,
        const float max_range,
        const float* cam_centers_xyz,
        const std::size_t num_cameras,
        std::uint8_t* out_keep,
        const cudaStream_t stream) {
        if (num_splats == 0u) {
            return;
        }
        filter_splats_mask_kernel<<<div_up_u32(num_splats, kBlockSize), kBlockSize, 0, stream>>>(
            means, log_scales, quats, opacity_logits, deleted_mask, num_splats,
            has_cropbox, world_to_box, box_half_extents, max_range,
            cam_centers_xyz, num_cameras, out_keep);
        LFS_CUDA_LAUNCH_CHECK(stream, "filter_splats_mask_kernel");
    }

    std::vector<ProjectedPixel> project_world_points_for_test(
        const MeshCameraView& view,
        const std::vector<glm::fvec3>& world_points) {
        const size_t n = world_points.size();
        std::vector<ProjectedPixel> out(n);
        if (n == 0u) {
            return out;
        }
        DeviceBuffer d_in(n * sizeof(glm::fvec3));
        DeviceBuffer d_out(n * sizeof(ProjectedPixel));
        const cudaError_t up_err = cudaMemcpy(
            d_in.ptr, world_points.data(), n * sizeof(glm::fvec3), cudaMemcpyHostToDevice);
        if (up_err != cudaSuccess) {
            throw std::runtime_error(cudaGetErrorString(up_err));
        }
        project_world_points_kernel<<<div_up_u32(n, kBlockSize), kBlockSize, 0, nullptr>>>(
            view, d_in.as<glm::fvec3>(), n, d_out.as<ProjectedPixel>());
        LFS_CUDA_LAUNCH_CHECK(nullptr, "project_world_points_kernel");
        const cudaError_t sync_err = cudaDeviceSynchronize();
        if (sync_err != cudaSuccess) {
            throw std::runtime_error(cudaGetErrorString(sync_err));
        }
        const cudaError_t dn_err = cudaMemcpy(
            out.data(), d_out.ptr, n * sizeof(ProjectedPixel), cudaMemcpyDeviceToHost);
        if (dn_err != cudaSuccess) {
            throw std::runtime_error(cudaGetErrorString(dn_err));
        }
        return out;
    }

    std::vector<UnprojectedRay> unproject_world_rays_for_test(
        const MeshCameraView& view,
        const std::vector<glm::fvec2>& pixel_coords) {
        const size_t n = pixel_coords.size();
        std::vector<UnprojectedRay> out(n);
        if (n == 0u) {
            return out;
        }
        DeviceBuffer d_in(n * sizeof(glm::fvec2));
        DeviceBuffer d_out(n * sizeof(UnprojectedRay));
        const cudaError_t up_err = cudaMemcpy(
            d_in.ptr, pixel_coords.data(), n * sizeof(glm::fvec2), cudaMemcpyHostToDevice);
        if (up_err != cudaSuccess) {
            throw std::runtime_error(cudaGetErrorString(up_err));
        }
        unproject_world_rays_kernel<<<div_up_u32(n, kBlockSize), kBlockSize, 0, nullptr>>>(
            view, d_in.as<glm::fvec2>(), n, d_out.as<UnprojectedRay>());
        LFS_CUDA_LAUNCH_CHECK(nullptr, "unproject_world_rays_kernel");
        const cudaError_t sync_err = cudaDeviceSynchronize();
        if (sync_err != cudaSuccess) {
            throw std::runtime_error(cudaGetErrorString(sync_err));
        }
        const cudaError_t dn_err = cudaMemcpy(
            out.data(), d_out.ptr, n * sizeof(UnprojectedRay), cudaMemcpyDeviceToHost);
        if (dn_err != cudaSuccess) {
            throw std::runtime_error(cudaGetErrorString(dn_err));
        }
        return out;
    }

} // namespace geosun::splat::mesh::cuda
