/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "components/grazing_surfel_prior.hpp"
#include "core/logger.hpp"
#include "core/tensor/internal/cuda_stream_context.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <glm/glm.hpp>
#include <limits>
#include <tbb/blocked_range.h>
#include <tbb/parallel_for.h>
#include <unordered_map>
#include <vector>

namespace geosun::splat::training {
    namespace {

        using core::DataType;
        using core::Device;
        using core::Tensor;

        struct VoxelAccum {
            double p0x = 0.0;
            double p0y = 0.0;
            double p0z = 0.0;
            double sx = 0.0;
            double sy = 0.0;
            double sz = 0.0;
            double sxx = 0.0;
            double sxy = 0.0;
            double sxz = 0.0;
            double syy = 0.0;
            double syz = 0.0;
            double szz = 0.0;
            int32_t count = 0;
        };

        // 3x3 symmetric Jacobi eigensolver; outputs sorted eigenvalues (l0 <= l1 <= l2) and columns in V.
        void jacobi_eigen_3x3(
            double A[3][3],
            std::array<double, 3>& evals,
            double V[3][3]) noexcept {
            for (int r = 0; r < 3; ++r) {
                for (int c = 0; c < 3; ++c) {
                    V[r][c] = (r == c) ? 1.0 : 0.0;
                }
            }

            constexpr int kMaxIter = 48;
            for (int iter = 0; iter < kMaxIter; ++iter) {
                int p = 0;
                int q = 1;
                double max_off = std::abs(A[0][1]);
                if (std::abs(A[0][2]) > max_off) {
                    max_off = std::abs(A[0][2]);
                    p = 0;
                    q = 2;
                }
                if (std::abs(A[1][2]) > max_off) {
                    max_off = std::abs(A[1][2]);
                    p = 1;
                    q = 2;
                }
                if (max_off < 1.0e-15) {
                    break;
                }

                const double app = A[p][p];
                const double aqq = A[q][q];
                const double apq = A[p][q];
                const double tau = (aqq - app) / (2.0 * apq);
                const double t = (tau >= 0.0)
                                     ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                                     : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
                const double c = 1.0 / std::sqrt(1.0 + t * t);
                const double s = t * c;

                A[p][p] = app - t * apq;
                A[q][q] = aqq + t * apq;
                A[p][q] = 0.0;
                A[q][p] = 0.0;

                const int r = 3 - p - q;
                const double arp = A[r][p];
                const double arq = A[r][q];
                A[r][p] = c * arp - s * arq;
                A[p][r] = A[r][p];
                A[r][q] = s * arp + c * arq;
                A[q][r] = A[r][q];

                for (int i = 0; i < 3; ++i) {
                    const double vip = V[i][p];
                    const double viq = V[i][q];
                    V[i][p] = c * vip - s * viq;
                    V[i][q] = s * vip + c * viq;
                }
            }

            std::array<int, 3> order = {0, 1, 2};
            std::array<double, 3> raw_evals = {
                std::max(0.0, A[0][0]),
                std::max(0.0, A[1][1]),
                std::max(0.0, A[2][2]),
            };
            std::ranges::sort(order, [&](const int a, const int b) {
                return raw_evals[a] < raw_evals[b];
            });

            double V_sorted[3][3]{};
            for (int col = 0; col < 3; ++col) {
                const int src = order[col];
                evals[col] = raw_evals[src];
                for (int row = 0; row < 3; ++row) {
                    V_sorted[row][col] = V[row][src];
                }
            }
            for (int row = 0; row < 3; ++row) {
                for (int col = 0; col < 3; ++col) {
                    V[row][col] = V_sorted[row][col];
                }
            }
        }

        struct PrecompCapsule {
            double minx = 0.0;
            double miny = 0.0;
            double minz = 0.0;
            double maxx = 0.0;
            double maxy = 0.0;
            double maxz = 0.0;
            double ax = 0.0;
            double ay = 0.0;
            double az = 0.0;
            double dx = 0.0;
            double dy = 0.0;
            double dz = 0.0;
            double inv_len2 = 0.0;
            double r2 = 0.0;
        };

        void merge_voxel_accum(VoxelAccum& dst, const VoxelAccum& other) noexcept {
            const double dx = other.p0x - dst.p0x;
            const double dy = other.p0y - dst.p0y;
            const double dz = other.p0z - dst.p0z;
            const double nb = static_cast<double>(other.count);

            dst.sxx += other.sxx + 2.0 * other.sx * dx + nb * dx * dx;
            dst.syy += other.syy + 2.0 * other.sy * dy + nb * dy * dy;
            dst.szz += other.szz + 2.0 * other.sz * dz + nb * dz * dz;
            dst.sxy += other.sxy + other.sx * dy + other.sy * dx + nb * dx * dy;
            dst.sxz += other.sxz + other.sx * dz + other.sz * dx + nb * dx * dz;
            dst.syz += other.syz + other.sy * dz + other.sz * dy + nb * dy * dz;

            dst.sx += other.sx + nb * dx;
            dst.sy += other.sy + nb * dy;
            dst.sz += other.sz + nb * dz;
            dst.count += other.count;
        }

        [[nodiscard]] bool inside_any_capsule_pruned(
            const double px,
            const double py,
            const double pz,
            const std::vector<PrecompCapsule>& caps) noexcept {
            for (const auto& cap : caps) {
                if (px < cap.minx || px > cap.maxx ||
                    py < cap.miny || py > cap.maxy ||
                    pz < cap.minz || pz > cap.maxz) {
                    continue;
                }
                const double apx = px - cap.ax;
                const double apy = py - cap.ay;
                const double apz = pz - cap.az;
                double t = 0.0;
                if (cap.inv_len2 > 0.0) {
                    t = std::clamp((apx * cap.dx + apy * cap.dy + apz * cap.dz) * cap.inv_len2, 0.0, 1.0);
                }
                const double rx = apx - t * cap.dx;
                const double ry = apy - t * cap.dy;
                const double rz = apz - t * cap.dz;
                if (rx * rx + ry * ry + rz * rz <= cap.r2) {
                    return true;
                }
            }
            return false;
        }

        [[nodiscard]] cudaStream_t resolve_op_stream(const cudaStream_t stream) {
            return stream ? stream : core::getCurrentCUDAStream();
        }

    } // namespace

    bool GrazingSurfelPrior::build_from_initial_points(
        const core::Tensor& means_gpu,
        const std::optional<TrainingCropBoxGeometry>& cropbox,
        const core::Tensor& free_space_capsules_gpu,
        const float voxel_size) {
        const auto start_tp = std::chrono::steady_clock::now();
        reset();

        if (!(voxel_size > 0.0f) || !std::isfinite(voxel_size)) {
            return false;
        }
        if (!means_gpu.is_valid() || means_gpu.ndim() != 2 ||
            means_gpu.shape()[0] == 0 || means_gpu.shape()[1] < 3) {
            return false;
        }

        Tensor means_cpu = means_gpu.to(Device::CPU).contiguous();
        if (means_cpu.dtype() != DataType::Float32) {
            means_cpu = means_cpu.to(DataType::Float32).contiguous();
        }
        const size_t num_pts = means_cpu.shape()[0];
        const size_t pts_stride = means_cpu.shape()[1];
        const float* const pts = means_cpu.ptr<float>();

        Tensor caps_cpu;
        const float* caps_ptr = nullptr;
        size_t num_caps = 0;
        size_t cap_stride = 0;
        if (free_space_capsules_gpu.is_valid() &&
            free_space_capsules_gpu.ndim() == 2 &&
            free_space_capsules_gpu.shape()[0] > 0 &&
            free_space_capsules_gpu.shape()[1] >= 8) {
            caps_cpu = free_space_capsules_gpu.to(Device::CPU).contiguous();
            if (caps_cpu.dtype() != DataType::Float32) {
                caps_cpu = caps_cpu.to(DataType::Float32).contiguous();
            }
            caps_ptr = caps_cpu.ptr<float>();
            num_caps = caps_cpu.shape()[0];
            cap_stride = caps_cpu.shape()[1];
        }

        std::vector<PrecompCapsule> precomp_caps;
        double gminx = std::numeric_limits<double>::infinity();
        double gminy = std::numeric_limits<double>::infinity();
        double gminz = std::numeric_limits<double>::infinity();
        double gmaxx = -std::numeric_limits<double>::infinity();
        double gmaxy = -std::numeric_limits<double>::infinity();
        double gmaxz = -std::numeric_limits<double>::infinity();
        if (caps_ptr != nullptr) {
            precomp_caps.reserve(num_caps);
            for (size_t k = 0; k < num_caps; ++k) {
                const float* const c = caps_ptr + k * cap_stride;
                const double ax = c[0];
                const double ay = c[1];
                const double az = c[2];
                const double r_sq = c[3];
                const double bx = c[4];
                const double by = c[5];
                const double bz = c[6];
                if (!std::isfinite(ax) || !std::isfinite(ay) || !std::isfinite(az) ||
                    !std::isfinite(bx) || !std::isfinite(by) || !std::isfinite(bz) ||
                    !std::isfinite(r_sq) || r_sq < 0.0) {
                    continue;
                }
                const double dx = bx - ax;
                const double dy = by - ay;
                const double dz = bz - az;
                const double ab_len_sq = dx * dx + dy * dy + dz * dz;
                const double r_pad = std::sqrt(r_sq) + 1.0e-9;

                PrecompCapsule pc{};
                pc.minx = std::min(ax, bx) - r_pad;
                pc.miny = std::min(ay, by) - r_pad;
                pc.minz = std::min(az, bz) - r_pad;
                pc.maxx = std::max(ax, bx) + r_pad;
                pc.maxy = std::max(ay, by) + r_pad;
                pc.maxz = std::max(az, bz) + r_pad;
                pc.ax = ax;
                pc.ay = ay;
                pc.az = az;
                pc.dx = dx;
                pc.dy = dy;
                pc.dz = dz;
                pc.inv_len2 = (ab_len_sq > 1.0e-12) ? (1.0 / ab_len_sq) : 0.0;
                pc.r2 = r_sq;
                precomp_caps.push_back(pc);

                gminx = std::min(gminx, pc.minx);
                gminy = std::min(gminy, pc.miny);
                gminz = std::min(gminz, pc.minz);
                gmaxx = std::max(gmaxx, pc.maxx);
                gmaxy = std::max(gmaxy, pc.maxy);
                gmaxz = std::max(gmaxz, pc.maxz);
            }
        }
        const bool has_caps = !precomp_caps.empty();
        const bool has_cropbox = cropbox.has_value();
        const TrainingCropBoxGeometry* const crop_ptr = has_cropbox ? &(*cropbox) : nullptr;

        const double inv_v = 1.0 / static_cast<double>(voxel_size);
        const size_t chunk_size = std::max<size_t>(8192, (num_pts + 63) / 64);
        const size_t num_chunks = (num_pts + chunk_size - 1) / chunk_size;
        std::vector<std::unordered_map<uint64_t, VoxelAccum>> chunk_voxels(num_chunks);

        tbb::parallel_for(
            tbb::blocked_range<size_t>(0, num_chunks, 1),
            [&](const tbb::blocked_range<size_t>& chunk_range) {
                for (size_t c = chunk_range.begin(); c != chunk_range.end(); ++c) {
                    const size_t begin_i = c * chunk_size;
                    const size_t end_i = std::min(num_pts, begin_i + chunk_size);
                    auto& local_voxels = chunk_voxels[c];
                    local_voxels.reserve(std::min<size_t>((end_i - begin_i) / 4 + 16, 32768));

                    for (size_t i = begin_i; i < end_i; ++i) {
                        const float fx = pts[i * pts_stride + 0];
                        const float fy = pts[i * pts_stride + 1];
                        const float fz = pts[i * pts_stride + 2];
                        if (!std::isfinite(fx) || !std::isfinite(fy) || !std::isfinite(fz)) {
                            continue;
                        }

                        if (crop_ptr != nullptr) {
                            const glm::vec3 local_pt =
                                glm::vec3(crop_ptr->model_to_cropbox * glm::vec4(fx, fy, fz, 1.0f));
                            bool inside = training_crop_region_contains(*crop_ptr, local_pt);
                            if (crop_ptr->inverse) {
                                inside = !inside;
                            }
                            if (!inside) {
                                continue;
                            }
                        }

                        const double px = static_cast<double>(fx);
                        const double py = static_cast<double>(fy);
                        const double pz = static_cast<double>(fz);
                        if (has_caps &&
                            px >= gminx && px <= gmaxx &&
                            py >= gminy && py <= gmaxy &&
                            pz >= gminz && pz <= gmaxz &&
                            inside_any_capsule_pruned(px, py, pz, precomp_caps)) {
                            continue;
                        }

                        const int64_t ix = static_cast<int64_t>(std::floor(px * inv_v));
                        const int64_t iy = static_cast<int64_t>(std::floor(py * inv_v));
                        const int64_t iz = static_cast<int64_t>(std::floor(pz * inv_v));
                        const uint64_t key = kernels::pack_surfel_voxel_key(ix, iy, iz);
                        if (key == kernels::kEmptySurfelKey) {
                            continue;
                        }

                        auto [it, inserted] = local_voxels.try_emplace(key);
                        VoxelAccum& acc = it->second;
                        if (inserted) {
                            acc.p0x = px;
                            acc.p0y = py;
                            acc.p0z = pz;
                        }
                        const double dx = px - acc.p0x;
                        const double dy = py - acc.p0y;
                        const double dz = pz - acc.p0z;
                        acc.sx += dx;
                        acc.sy += dy;
                        acc.sz += dz;
                        acc.sxx += dx * dx;
                        acc.sxy += dx * dy;
                        acc.sxz += dx * dz;
                        acc.syy += dy * dy;
                        acc.syz += dy * dz;
                        acc.szz += dz * dz;
                        ++acc.count;
                    }
                }
            });

        std::unordered_map<uint64_t, VoxelAccum> merged_voxels;
        size_t max_local_size = 0;
        for (const auto& local_map : chunk_voxels) {
            max_local_size = std::max(max_local_size, local_map.size());
        }
        merged_voxels.reserve(std::min<size_t>(max_local_size * 2 + 64, num_pts / 4 + 64));
        for (size_t c = 0; c < num_chunks; ++c) {
            for (const auto& [key, acc] : chunk_voxels[c]) {
                auto [it, inserted] = merged_voxels.try_emplace(key, acc);
                if (!inserted) {
                    merge_voxel_accum(it->second, acc);
                }
            }
        }

        std::vector<std::pair<uint64_t, VoxelAccum>> candidates;
        candidates.reserve(merged_voxels.size());
        for (const auto& [key, acc] : merged_voxels) {
            if (acc.count >= 5) {
                candidates.emplace_back(key, acc);
            }
        }
        std::sort(candidates.begin(), candidates.end(),
                  [](const auto& a, const auto& b) { return a.first < b.first; });

        struct SurfelEvalResult {
            float cx = 0.0f;
            float cy = 0.0f;
            float cz = 0.0f;
            float nx = 0.0f;
            float ny = 0.0f;
            float nz = 0.0f;
            int32_t count = 0;
            uint8_t valid = 0;
        };

        std::vector<SurfelEvalResult> eval_results(candidates.size());
        tbb::parallel_for(
            tbb::blocked_range<size_t>(0, candidates.size(), 1024),
            [&](const tbb::blocked_range<size_t>& range) {
                for (size_t idx = range.begin(); idx != range.end(); ++idx) {
                    const VoxelAccum& acc = candidates[idx].second;
                    const double inv_n = 1.0 / static_cast<double>(acc.count);
                    const double mx = acc.sx * inv_n;
                    const double my = acc.sy * inv_n;
                    const double mz = acc.sz * inv_n;

                    double cov[3][3] = {
                        {acc.sxx * inv_n - mx * mx, acc.sxy * inv_n - mx * my, acc.sxz * inv_n - mx * mz},
                        {acc.sxy * inv_n - mx * my, acc.syy * inv_n - my * my, acc.syz * inv_n - my * mz},
                        {acc.sxz * inv_n - mx * mz, acc.syz * inv_n - my * mz, acc.szz * inv_n - mz * mz},
                    };

                    std::array<double, 3> evals{};
                    double V[3][3]{};
                    jacobi_eigen_3x3(cov, evals, V);

                    const double l0 = evals[0];
                    const double l1 = evals[1];
                    const double l2 = evals[2];
                    if (!(l1 > 1.0e-8) || !(l2 > 1.0e-8)) {
                        continue;
                    }
                    if ((l0 / l1) >= 0.04 || (l1 / l2) <= 0.25 || std::sqrt(l1) < 0.015) {
                        continue;
                    }

                    double nx = V[0][0];
                    double ny = V[1][0];
                    double nz = V[2][0];
                    const double n_len = std::sqrt(nx * nx + ny * ny + nz * nz);
                    if (!(n_len > 1.0e-12) || !std::isfinite(n_len)) {
                        continue;
                    }
                    nx /= n_len;
                    ny /= n_len;
                    nz /= n_len;

                    // Canonicalize normal sign deterministically using largest-magnitude axis.
                    double dom = nx;
                    if (std::abs(ny) > std::abs(dom)) {
                        dom = ny;
                    }
                    if (std::abs(nz) > std::abs(dom)) {
                        dom = nz;
                    }
                    if (dom < 0.0) {
                        nx = -nx;
                        ny = -ny;
                        nz = -nz;
                    }

                    SurfelEvalResult& out = eval_results[idx];
                    out.cx = static_cast<float>(acc.p0x + mx);
                    out.cy = static_cast<float>(acc.p0y + my);
                    out.cz = static_cast<float>(acc.p0z + mz);
                    out.nx = static_cast<float>(nx);
                    out.ny = static_cast<float>(ny);
                    out.nz = static_cast<float>(nz);
                    out.count = acc.count;
                    out.valid = 1;
                }
            });

        // Require at least one coplanar 26-neighbor surfel so stray floating LiDAR noise
        // clusters and isolated small 3D object parts never hallucinate extended grazing planes.
        size_t valid_count = 0;
        for (const auto& r : eval_results) {
            valid_count += (r.valid != 0);
        }

        std::vector<uint8_t> has_coplanar_neighbor(candidates.size(), 0);
        if (valid_count >= 2) {
            size_t cand_table_size = 16;
            while (cand_table_size < valid_count * 2) {
                cand_table_size <<= 1;
            }
            const uint32_t cand_mask = static_cast<uint32_t>(cand_table_size - 1);
            std::vector<uint64_t> cand_keys(cand_table_size, kernels::kEmptySurfelKey);
            std::vector<int32_t> cand_vals(cand_table_size, -1);
            for (size_t idx = 0; idx < candidates.size(); ++idx) {
                if (eval_results[idx].valid == 0) {
                    continue;
                }
                const uint64_t key = candidates[idx].first;
                uint32_t slot = kernels::hash_surfel_key(key) & cand_mask;
                while (cand_vals[slot] >= 0) {
                    slot = (slot + 1u) & cand_mask;
                }
                cand_keys[slot] = key;
                cand_vals[slot] = static_cast<int32_t>(idx);
            }

            constexpr float kMinCoplanarDot = 0.90f;
            const float max_plane_gap = 0.24f * voxel_size;
            tbb::parallel_for(
                tbb::blocked_range<size_t>(0, candidates.size(), 1024),
                [&](const tbb::blocked_range<size_t>& range) {
                    for (size_t idx = range.begin(); idx != range.end(); ++idx) {
                        const SurfelEvalResult& r = eval_results[idx];
                        if (r.valid == 0) {
                            continue;
                        }
                        int64_t ix = 0, iy = 0, iz = 0;
                        kernels::unpack_surfel_voxel_key(candidates[idx].first, ix, iy, iz);
                        bool supported = false;
                        for (int dz = -1; dz <= 1 && !supported; ++dz) {
                            for (int dy = -1; dy <= 1 && !supported; ++dy) {
                                for (int dx = -1; dx <= 1 && !supported; ++dx) {
                                    if (dx == 0 && dy == 0 && dz == 0) {
                                        continue;
                                    }
                                    const uint64_t nk =
                                        kernels::pack_surfel_voxel_key(ix + dx, iy + dy, iz + dz);
                                    if (nk == kernels::kEmptySurfelKey) {
                                        continue;
                                    }
                                    uint32_t slot = kernels::hash_surfel_key(nk) & cand_mask;
                                    while (cand_vals[slot] >= 0) {
                                        if (cand_keys[slot] == nk) {
                                            const SurfelEvalResult& nb = eval_results[cand_vals[slot]];
                                            const float ndot = std::abs(
                                                r.nx * nb.nx + r.ny * nb.ny + r.nz * nb.nz);
                                            if (ndot >= kMinCoplanarDot) {
                                                const float dvx = nb.cx - r.cx;
                                                const float dvy = nb.cy - r.cy;
                                                const float dvz = nb.cz - r.cz;
                                                const float gap_a = std::abs(
                                                    dvx * r.nx + dvy * r.ny + dvz * r.nz);
                                                const float gap_b = std::abs(
                                                    dvx * nb.nx + dvy * nb.ny + dvz * nb.nz);
                                                if (gap_a <= max_plane_gap && gap_b <= max_plane_gap) {
                                                    supported = true;
                                                }
                                            }
                                            break;
                                        }
                                        slot = (slot + 1u) & cand_mask;
                                    }
                                }
                            }
                        }
                        has_coplanar_neighbor[idx] = supported ? 1u : 0u;
                    }
                });
        }

        std::vector<uint64_t> accepted_keys;
        std::vector<float> centroids_h;
        std::vector<float> normals_h;
        std::vector<int32_t> counts_h;
        accepted_keys.reserve(valid_count);
        centroids_h.reserve(valid_count * 3);
        normals_h.reserve(valid_count * 3);
        counts_h.reserve(valid_count);

        for (size_t idx = 0; idx < candidates.size(); ++idx) {
            const SurfelEvalResult& r = eval_results[idx];
            if (r.valid == 0 || has_coplanar_neighbor[idx] == 0) {
                continue;
            }
            accepted_keys.push_back(candidates[idx].first);
            centroids_h.push_back(r.cx);
            centroids_h.push_back(r.cy);
            centroids_h.push_back(r.cz);
            normals_h.push_back(r.nx);
            normals_h.push_back(r.ny);
            normals_h.push_back(r.nz);
            counts_h.push_back(r.count);
        }

        if (accepted_keys.empty()) {
            LOG_INFO("GrazingSurfelPrior: 0 planar surfels built from {} points (voxel={:.2f}m)",
                     num_pts, voxel_size);
            return false;
        }

        const size_t M = accepted_keys.size();
        size_t table_size = 16;
        while (table_size < M * 2) {
            table_size <<= 1;
        }
        const uint32_t mask = static_cast<uint32_t>(table_size - 1);

        std::vector<uint64_t> keys_table(table_size, kernels::kEmptySurfelKey);
        std::vector<int32_t> vals_table(table_size, -1);

        for (size_t s = 0; s < M; ++s) {
            const uint64_t key = accepted_keys[s];
            uint32_t slot = kernels::hash_surfel_key(key) & mask;
            while (vals_table[slot] >= 0) {
                slot = (slot + 1u) & mask;
            }
            keys_table[slot] = key;
            vals_table[slot] = static_cast<int32_t>(s);
        }

        num_surfels_ = M;
        table_mask_ = mask;
        voxel_size_ = voxel_size;

        table_keys_ = Tensor::empty({table_size}, Device::CUDA, DataType::Int64);
        if (cudaMemcpy(table_keys_.ptr<int64_t>(), keys_table.data(),
                       table_size * sizeof(uint64_t), cudaMemcpyHostToDevice) != cudaSuccess) {
            reset();
            return false;
        }
        table_vals_ = Tensor::from_vector(vals_table, {table_size}, Device::CUDA);
        centroids_ = Tensor::from_vector(centroids_h, {M, 3}, Device::CUDA);
        normals_ = Tensor::from_vector(normals_h, {M, 3}, Device::CUDA);
        las_counts_ = Tensor::from_vector(counts_h, {M}, Device::CUDA);
        live_counts_ = las_counts_.clone();
        fov_hits_ = Tensor::from_vector(std::vector<int32_t>(M, 0), {M}, Device::CUDA);
        free_rejects_ = Tensor::from_vector(std::vector<int32_t>(M, 0), {M}, Device::CUDA);
        max_cos_inc_ = Tensor::from_vector(std::vector<float>(M, 0.0f), {M}, Device::CUDA);

        const double ms = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - start_tp)
                              .count();
        LOG_INFO("GrazingSurfelPrior: built {} planar surfels from {} points (voxel={:.2f}m) in {:.1f} ms",
                 M, num_pts, voxel_size, ms);
        return true;
    }

    void GrazingSurfelPrior::update_observability(
        const kernels::SurfelCameraObsParams& cam,
        const cudaStream_t stream) {
        if (!is_ready()) {
            return;
        }
        const cudaStream_t op_stream = resolve_op_stream(stream);
        centroids_.sync_to_stream(op_stream);
        normals_.sync_to_stream(op_stream);
        fov_hits_.sync_to_stream(op_stream);
        free_rejects_.sync_to_stream(op_stream);
        max_cos_inc_.sync_to_stream(op_stream);

        kernels::launch_update_surfel_observability(
            num_surfels_,
            centroids_.ptr<float>(),
            normals_.ptr<float>(),
            cam,
            fov_hits_.ptr<int32_t>(),
            free_rejects_.ptr<int32_t>(),
            max_cos_inc_.ptr<float>(),
            op_stream);

        fov_hits_.set_stream(op_stream);
        free_rejects_.set_stream(op_stream);
        max_cos_inc_.set_stream(op_stream);
    }

    void GrazingSurfelPrior::refresh_live_counts(
        const core::SplatData& model,
        const cudaStream_t stream) {
        if (!is_ready()) {
            return;
        }
        const size_t n = model.size();
        const cudaStream_t op_stream = resolve_op_stream(stream);

        live_counts_.sync_to_stream(op_stream);
        live_counts_.zero_();
        if (n == 0) {
            live_counts_.set_stream(op_stream);
            return;
        }

        const auto& means = model.means();
        const auto& opacity_raw = model.opacity_raw();
        if (!means.is_valid() || means.device() != Device::CUDA ||
            !opacity_raw.is_valid() || opacity_raw.device() != Device::CUDA) {
            return;
        }

        table_keys_.sync_to_stream(op_stream);
        table_vals_.sync_to_stream(op_stream);
        centroids_.sync_to_stream(op_stream);
        normals_.sync_to_stream(op_stream);
        means.sync_to_stream(op_stream);
        opacity_raw.sync_to_stream(op_stream);

        const bool* deleted_ptr = nullptr;
        if (model.has_deleted_mask() &&
            model.deleted().is_valid() &&
            model.deleted().device() == Device::CUDA &&
            model.deleted().dtype() == DataType::Bool &&
            model.deleted().numel() == n) {
            model.deleted().sync_to_stream(op_stream);
            deleted_ptr = model.deleted().ptr<bool>();
        }

        kernels::launch_count_surfel_splats(
            num_surfels_,
            reinterpret_cast<const uint64_t*>(table_keys_.ptr<int64_t>()),
            table_vals_.ptr<int32_t>(),
            table_mask_,
            voxel_size_,
            centroids_.ptr<float>(),
            normals_.ptr<float>(),
            n,
            means.ptr<float>(),
            opacity_raw.ptr<float>(),
            deleted_ptr,
            live_counts_.ptr<int32_t>(),
            op_stream);

        live_counts_.set_stream(op_stream);
    }

    void GrazingSurfelPrior::apply_regularization(
        const core::SplatData& model,
        const core::Tensor* const blend_peak,
        const core::Tensor* const vis_gids,
        core::Tensor* const means_grad,
        core::Tensor* const quats_grad,
        core::Tensor* const scales_grad,
        core::Tensor* const opacity_grad,
        const float inv_pixels,
        const float ramp,
        const cudaStream_t stream) const {
        if (!is_ready() || !(inv_pixels > 0.0f) || !(ramp > 0.0f)) {
            return;
        }
        const size_t n = model.size();
        if (n == 0) {
            return;
        }

        const auto& means = model.means();
        const auto& quats = model.rotation_raw();
        const auto& log_scales = model.scaling_raw();
        const auto& opacity_raw = model.opacity_raw();
        if (!means.is_valid() || means.device() != Device::CUDA ||
            !quats.is_valid() || quats.device() != Device::CUDA ||
            !log_scales.is_valid() || log_scales.device() != Device::CUDA ||
            !opacity_raw.is_valid() || opacity_raw.device() != Device::CUDA) {
            return;
        }

        const cudaStream_t op_stream = resolve_op_stream(stream);
        table_keys_.sync_to_stream(op_stream);
        table_vals_.sync_to_stream(op_stream);
        centroids_.sync_to_stream(op_stream);
        normals_.sync_to_stream(op_stream);
        las_counts_.sync_to_stream(op_stream);
        live_counts_.sync_to_stream(op_stream);
        fov_hits_.sync_to_stream(op_stream);
        free_rejects_.sync_to_stream(op_stream);
        max_cos_inc_.sync_to_stream(op_stream);

        means.sync_to_stream(op_stream);
        quats.sync_to_stream(op_stream);
        log_scales.sync_to_stream(op_stream);
        opacity_raw.sync_to_stream(op_stream);

        kernels::GrazingSurfelRegParams params{};
        params.table_keys = reinterpret_cast<const uint64_t*>(table_keys_.ptr<int64_t>());
        params.table_vals = table_vals_.ptr<int32_t>();
        params.table_mask = table_mask_;
        params.voxel_size = voxel_size_;
        params.centroids = centroids_.ptr<float>();
        params.normals = normals_.ptr<float>();
        params.las_counts = las_counts_.ptr<int32_t>();
        params.live_counts = live_counts_.ptr<int32_t>();
        params.fov_hits = fov_hits_.ptr<int32_t>();
        params.free_rejects = free_rejects_.is_valid() ? free_rejects_.ptr<int32_t>() : nullptr;
        params.max_cos_inc = max_cos_inc_.ptr<float>();

        params.means = means.ptr<float>();
        params.quats = quats.ptr<float>();
        params.log_scales = log_scales.ptr<float>();
        params.opacity_raw = opacity_raw.ptr<float>();
        params.num_splats = n;
        params.inv_pixels = inv_pixels;
        params.ramp = ramp;

        if (blend_peak && blend_peak->is_valid() && blend_peak->device() == Device::CUDA &&
            blend_peak->dtype() == DataType::Float32 && blend_peak->numel() == n) {
            blend_peak->sync_to_stream(op_stream);
            params.blend_peak = blend_peak->ptr<float>();
        }

        if (model.has_deleted_mask() &&
            model.deleted().is_valid() &&
            model.deleted().device() == Device::CUDA &&
            model.deleted().dtype() == DataType::Bool &&
            model.deleted().numel() == n) {
            model.deleted().sync_to_stream(op_stream);
            params.deleted_mask = model.deleted().ptr<bool>();
        }

        if (vis_gids && vis_gids->is_valid()) {
            if (vis_gids->numel() == 0) {
                return;
            }
            if (vis_gids->device() == Device::CUDA && vis_gids->dtype() == DataType::Int32) {
                vis_gids->sync_to_stream(op_stream);
                params.vis_gids = vis_gids->ptr<int32_t>();
                params.work_n = vis_gids->numel();
            }
        }

        auto bind_grad = [&](Tensor* const grad, float*& dst) {
            if (grad && grad->is_valid() && grad->device() == Device::CUDA &&
                grad->dtype() == DataType::Float32 && grad->numel() > 0) {
                grad->sync_to_stream(op_stream);
                dst = grad->ptr<float>();
            }
        };
        bind_grad(means_grad, params.means_grad);
        bind_grad(quats_grad, params.quats_grad);
        bind_grad(scales_grad, params.scales_grad);
        bind_grad(opacity_grad, params.opacity_grad);

        kernels::launch_apply_grazing_surfel_regularization(params, op_stream);

        if (params.means_grad)
            means_grad->set_stream(op_stream);
        if (params.quats_grad)
            quats_grad->set_stream(op_stream);
        if (params.scales_grad)
            scales_grad->set_stream(op_stream);
        if (params.opacity_grad)
            opacity_grad->set_stream(op_stream);
    }

    GrazingSurfelStats GrazingSurfelPrior::observability_stats(const cudaStream_t stream) const {
        GrazingSurfelStats stats{};
        stats.total_surfels = num_surfels_;
        if (!is_ready()) {
            return stats;
        }
        if (stream) {
            fov_hits_.sync_to_stream(stream);
            free_rejects_.sync_to_stream(stream);
            max_cos_inc_.sync_to_stream(stream);
        }
        const auto hits = fov_hits_.to_vector_int();
        const auto rejects = free_rejects_.is_valid()
                                 ? free_rejects_.to_vector_int()
                                 : std::vector<int32_t>(hits.size(), 0);
        const auto cos_inc = max_cos_inc_.to_vector();
        const size_t count = std::min({hits.size(), rejects.size(), cos_inc.size()});
        for (size_t i = 0; i < count; ++i) {
            if (hits[i] > 0) {
                ++stats.observed_surfels;
                const float w_trust =
                    kernels::compute_surfel_trust_weight(hits[i], rejects[i]);
                if (w_trust < 0.1f) {
                    ++stats.rejected_surfels;
                    continue;
                }
                if (cos_inc[i] < 0.35f) {
                    ++stats.grazing_surfels;
                }
                if (cos_inc[i] < 0.15f) {
                    ++stats.strong_grazing_surfels;
                }
            } else if (rejects[i] > 0) {
                ++stats.rejected_surfels;
            }
        }
        return stats;
    }

    void GrazingSurfelPrior::reset() {
        num_surfels_ = 0;
        table_mask_ = 0;
        voxel_size_ = 0.25f;
        table_keys_ = {};
        table_vals_ = {};
        centroids_ = {};
        normals_ = {};
        las_counts_ = {};
        live_counts_ = {};
        fov_hits_ = {};
        free_rejects_ = {};
        max_cos_inc_ = {};
    }

} // namespace geosun::splat::training
