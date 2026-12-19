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

        [[nodiscard]] bool inside_any_capsule(
            const double px,
            const double py,
            const double pz,
            const float* const caps,
            const size_t num_caps,
            const size_t cap_stride) noexcept {
            for (size_t k = 0; k < num_caps; ++k) {
                const float* const c = caps + k * cap_stride;
                const double ax = c[0];
                const double ay = c[1];
                const double az = c[2];
                const double r_sq = c[3];
                const double bx = c[4];
                const double by = c[5];
                const double bz = c[6];

                const double abx = bx - ax;
                const double aby = by - ay;
                const double abz = bz - az;
                const double apx = px - ax;
                const double apy = py - ay;
                const double apz = pz - az;
                const double ab_len_sq = abx * abx + aby * aby + abz * abz;
                double t = 0.0;
                if (ab_len_sq > 1.0e-12) {
                    t = std::clamp((apx * abx + apy * aby + apz * abz) / ab_len_sq, 0.0, 1.0);
                }
                const double dx = apx - t * abx;
                const double dy = apy - t * aby;
                const double dz = apz - t * abz;
                if (dx * dx + dy * dy + dz * dz <= r_sq) {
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

        const double inv_v = 1.0 / static_cast<double>(voxel_size);
        std::unordered_map<uint64_t, VoxelAccum> voxels;
        voxels.reserve(std::min<size_t>(num_pts / 8 + 1, 262144));

        for (size_t i = 0; i < num_pts; ++i) {
            const float fx = pts[i * pts_stride + 0];
            const float fy = pts[i * pts_stride + 1];
            const float fz = pts[i * pts_stride + 2];
            if (!std::isfinite(fx) || !std::isfinite(fy) || !std::isfinite(fz)) {
                continue;
            }

            if (cropbox.has_value()) {
                const glm::vec3 local_pt =
                    glm::vec3(cropbox->model_to_cropbox * glm::vec4(fx, fy, fz, 1.0f));
                bool inside = training_crop_region_contains(*cropbox, local_pt);
                if (cropbox->inverse) {
                    inside = !inside;
                }
                if (!inside) {
                    continue;
                }
            }

            const double px = static_cast<double>(fx);
            const double py = static_cast<double>(fy);
            const double pz = static_cast<double>(fz);
            if (caps_ptr != nullptr && inside_any_capsule(px, py, pz, caps_ptr, num_caps, cap_stride)) {
                continue;
            }

            const int64_t ix = static_cast<int64_t>(std::floor(px * inv_v));
            const int64_t iy = static_cast<int64_t>(std::floor(py * inv_v));
            const int64_t iz = static_cast<int64_t>(std::floor(pz * inv_v));
            const uint64_t key = kernels::pack_surfel_voxel_key(ix, iy, iz);
            if (key == kernels::kEmptySurfelKey) {
                continue;
            }

            auto [it, inserted] = voxels.try_emplace(key);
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

        std::vector<uint64_t> accepted_keys;
        std::vector<float> centroids_h;
        std::vector<float> normals_h;
        std::vector<int32_t> counts_h;

        for (const auto& [key, acc] : voxels) {
            if (acc.count < 5) {
                continue;
            }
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

            accepted_keys.push_back(key);
            centroids_h.push_back(static_cast<float>(acc.p0x + mx));
            centroids_h.push_back(static_cast<float>(acc.p0y + my));
            centroids_h.push_back(static_cast<float>(acc.p0z + mz));
            normals_h.push_back(static_cast<float>(nx));
            normals_h.push_back(static_cast<float>(ny));
            normals_h.push_back(static_cast<float>(nz));
            counts_h.push_back(acc.count);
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
        const core::Tensor* const frozen_mask,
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

        if (frozen_mask && frozen_mask->is_valid() && frozen_mask->device() == Device::CUDA &&
            frozen_mask->dtype() == DataType::Bool && frozen_mask->numel() > 0) {
            frozen_mask->sync_to_stream(op_stream);
            params.frozen_mask = frozen_mask->ptr<bool>();
            params.frozen_n = frozen_mask->numel();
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
