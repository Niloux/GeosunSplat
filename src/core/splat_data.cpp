/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/splat_data.hpp"
#include "core/cuda/initial_scales.hpp"
#include "core/cuda_error.hpp"
#include "core/logger.hpp"
#include "core/parameters.hpp"
#include "core/pinned_memory_allocator.hpp"
#include "core/point_cloud.hpp"
#include "core/tensor/internal/cuda_stream_context.hpp"
#include "core/tensor/internal/memory_pool.hpp"
#include "core/tensor/internal/tensor_serialization.hpp"
#include "core/tensor_serialization_sink.hpp"
#include "nanoflann.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cuda_runtime.h>
#include <exception>
#include <expected>
#include <format>
#include <ios>
#include <limits>
#include <numbers>
#include <random>
#include <stdexcept>
#include <tbb/blocked_range.h>
#include <tbb/parallel_for.h>
#include <vector>

#ifdef __linux__
#include <sys/mman.h>
#endif

namespace {
    constexpr int MAX_SUPPORTED_SH_DEGREE = 3;
    constexpr size_t SH_CHANNELS = 3;

    // Point cloud adaptor for nanoflann
    struct PointCloudAdaptor {
        const float* points;
        size_t num_points;

        PointCloudAdaptor(const float* pts, size_t n)
            : points(pts),
              num_points(n) {}

        inline size_t kdtree_get_point_count() const { return num_points; }

        inline float kdtree_get_pt(const size_t idx, const size_t dim) const {
            return points[idx * 3 + dim];
        }

        template <class BBOX>
        bool kdtree_get_bbox(BBOX& /* bb */) const { return false; }
    };

    using KDTree = nanoflann::KDTreeSingleIndexAdaptor<
        nanoflann::L2_Simple_Adaptor<float, PointCloudAdaptor>,
        PointCloudAdaptor,
        3>;

    /**
     * @brief Compute mean distance to 3 nearest neighbors for each point
     */
    geosun::splat::core::Tensor compute_mean_neighbor_distances(const geosun::splat::core::Tensor& points) {
        auto cpu_points = points.cpu();
        const int num_points = cpu_points.size(0);

        if (cpu_points.ndim() != 2 || cpu_points.size(1) != 3) {
            LOG_ERROR("Input points must have shape [N, 3], got {}", cpu_points.shape().str());
            return geosun::splat::core::Tensor();
        }

        if (cpu_points.dtype() != geosun::splat::core::DataType::Float32) {
            LOG_ERROR("Input points must be float32");
            return geosun::splat::core::Tensor();
        }

        if (num_points <= 1) {
            return geosun::splat::core::Tensor::full({static_cast<size_t>(num_points)}, 0.01f, points.device());
        }

        const float* data = cpu_points.ptr<float>();

        PointCloudAdaptor cloud(data, num_points);
        KDTree index(3, cloud, nanoflann::KDTreeSingleIndexAdaptorParams(10));

        auto result = geosun::splat::core::Tensor::zeros({static_cast<size_t>(num_points)}, geosun::splat::core::Device::CPU);
        float* result_data = result.ptr<float>();

#pragma omp parallel for if (num_points > 1000)
        for (int i = 0; i < num_points; i++) {
            const float query_pt[3] = {
                data[i * 3 + 0],
                data[i * 3 + 1],
                data[i * 3 + 2]};

            const size_t num_results = std::min(4, num_points);
            std::vector<size_t> ret_indices(num_results);
            std::vector<float> out_dists_sqr(num_results);

            nanoflann::KNNResultSet<float> resultSet(num_results);
            resultSet.init(&ret_indices[0], &out_dists_sqr[0]);
            index.findNeighbors(resultSet, &query_pt[0], nanoflann::SearchParameters(10));

            float sum_dist = 0.0f;
            int valid_neighbors = 0;

            for (size_t j = 0; j < num_results && valid_neighbors < 3; j++) {
                if (out_dists_sqr[j] > 1e-8f) {
                    sum_dist += std::sqrt(out_dists_sqr[j]);
                    valid_neighbors++;
                }
            }

            result_data[i] = (valid_neighbors > 0) ? (sum_dist / valid_neighbors) : 0.01f;
        }

        return result.to(points.device());
    }

    geosun::splat::core::Tensor allocate_param_tensor(const geosun::splat::core::TensorShape& shape,
                                            size_t capacity,
                                            std::string_view name,
                                            geosun::splat::core::DataType dtype = geosun::splat::core::DataType::Float32) {
        using namespace geosun::splat::core;
        const size_t rows = shape.rank() > 0 ? shape[0] : 0;
        const size_t alloc_capacity = std::max(capacity, rows);
        Tensor tensor = Tensor::zeros_direct(shape, alloc_capacity, Device::CUDA, dtype);
        tensor.set_name(std::string{name});
        return tensor;
    }

    [[nodiscard]] geosun::splat::core::Tensor normalize_canonical_shN(
        geosun::splat::core::Tensor src,
        const size_t n,
        const uint32_t layout_coeffs_rest,
        const geosun::splat::core::Device device,
        const size_t capacity = 0) {
        using namespace geosun::splat::core;
        if (layout_coeffs_rest == 0u) {
            return Tensor{};
        }
        const size_t cap = std::max(capacity, n);
        const TensorShape target_shape({n, static_cast<size_t>(layout_coeffs_rest), SH_CHANNELS});
        auto make_zeros = [&]() {
            return device == Device::CUDA
                       ? Tensor::zeros_direct(target_shape, cap, device, DataType::Float32)
                       : Tensor::zeros(target_shape, device, DataType::Float32);
        };
        if (!src.is_valid() || src.numel() == 0) {
            Tensor out = make_zeros();
            out.set_name("splat.shN");
            return out;
        }
        if (src.dtype() != DataType::Float32) {
            throw std::invalid_argument(std::format(
                "SplatData shN must be Float32 canonical [N, K_rest, 3], got dtype {}",
                dtype_name(src.dtype())));
        }
        if (src.device() != device) {
            src = src.to(device);
        }
        if (src.ndim() == 2 && src.size(0) == n && src.size(1) % SH_CHANNELS == 0) {
            src = src.contiguous().reshape(
                {static_cast<int>(n), static_cast<int>(src.size(1) / SH_CHANNELS), static_cast<int>(SH_CHANNELS)});
        }
        if (src.ndim() == 3 && src.size(0) == n && src.size(2) == SH_CHANNELS) {
            const size_t src_k = src.size(1);
            if (src_k == static_cast<size_t>(layout_coeffs_rest)) {
                if (!src.is_contiguous()) {
                    src = src.contiguous();
                }
                src.set_name("splat.shN");
                return src;
            }
            Tensor out = make_zeros();
            const size_t copy_k = std::min(src_k, static_cast<size_t>(layout_coeffs_rest));
            if (n > 0 && copy_k > 0) {
                out.slice(1, 0, static_cast<int>(copy_k))
                    .copy_from(src.slice(1, 0, static_cast<int>(copy_k)).contiguous());
            }
            out.set_name("splat.shN");
            return out;
        }
        throw std::invalid_argument(std::format(
            "SplatData shN must be canonical [N={}, K_rest, 3], got shape {}",
            n, src.shape().str()));
    }

} // anonymous namespace

namespace geosun::splat::core {

    // ========== CONSTRUCTOR & DESTRUCTOR ==========

    SplatData::SplatData(int sh_degree,
                         Tensor means_,
                         Tensor sh0_,
                         Tensor shN_,
                         Tensor scaling_,
                         Tensor rotation_,
                         Tensor opacity_,
                         float scene_scale_)
        : _max_sh_degree(sh_degree),
          _active_sh_degree(sh_degree), // Set to max degree when loading; training will override this
          _scene_scale(scene_scale_),
          _means(std::move(means_)),
          _sh0(std::move(sh0_)),
          _scaling(std::move(scaling_)),
          _rotation(std::move(rotation_)),
          _opacity(std::move(opacity_)) {
        _means.set_name("splat.positions");
        _sh0.set_name("splat.sh0");
        _scaling.set_name("splat.scaling");
        _rotation.set_name("splat.rotation");
        _opacity.set_name("splat.opacity");
        const size_t n = _means.is_valid() ? static_cast<size_t>(_means.shape()[0]) : 0;
        const size_t capacity = _means.is_valid() ? std::max<size_t>(_means.capacity(), n) : n;
        const uint32_t layout_coeffs_rest =
            static_cast<uint32_t>(sh_rest_coefficients_for_degree(_max_sh_degree));
        const Device device = _means.is_valid() ? _means.device() : Device::CUDA;
        _shN = normalize_canonical_shN(std::move(shN_), n, layout_coeffs_rest, device, capacity);
    }

    SplatData::~SplatData() = default;

    SplatData::DensificationRows SplatData::densification_rows(const size_t n) {
        auto& info = _densification_info;
        if (!info.is_valid() || info.numel() == 0 || info.dtype() != DataType::Float32 || n == 0)
            return {};
        if (info.ndim() == 2 && info.shape()[0] >= 2 && info.shape()[1] >= n)
            return {info.ptr<float>(), info.ptr<float>() + info.shape()[1]};
        if (info.ndim() == 1 && info.shape()[0] >= n)
            return {nullptr, info.ptr<float>()};
        return {};
    }

    template <typename CopyTensor>
    SplatData SplatData::copy_with(const CopyTensor& copy_tensor) const {
        // Tensor copies carry neither the name nor the row capacity.
        const auto copied = [&](const Tensor& src, const char* name) {
            if (!src.is_valid())
                return Tensor{};
            Tensor t = copy_tensor(src);
            t.set_name(name);
            return t;
        };

        SplatData copy;
        copy._max_sh_degree = _max_sh_degree;
        copy._active_sh_degree = _active_sh_degree;
        copy._scene_scale = _scene_scale;
        copy._means = copied(_means, "splat.positions");
        copy._sh0 = copied(_sh0, "splat.sh0");
        copy._shN = copied(_shN, "splat.shN");
        copy._scaling = copied(_scaling, "splat.scaling");
        copy._rotation = copied(_rotation, "splat.rotation");
        copy._opacity = copied(_opacity, "splat.opacity");
        copy._sb_params = copied(_sb_params, "splat.sb_params");
        copy._sb_lobes = _sb_lobes;
        copy._active_trainable_count = _active_trainable_count;
        copy._densification_info = copied(_densification_info, "splat.densification_info");
        copy._max_screen_share = copied(_max_screen_share, "splat.max_screen_share");
        copy._deleted = copied(_deleted, "splat.deleted_mask");
        copy._deleted_count.store(_deleted_count.load(std::memory_order_relaxed),
                                  std::memory_order_relaxed);
        return copy;
    }

    SplatData SplatData::clone() const {
        return copy_with([](const Tensor& src) { return src.clone(); });
    }

    SplatData SplatData::to(const Device device) const {
        return copy_with([device](const Tensor& src) { return src.device() == device ? src.clone() : src.to(device); });
    }

    SplatData SplatData::clone_async(const cudaStream_t stream) const {
        const auto clone_tensor = [stream](const Tensor& source) {
            if (!source.is_valid()) {
                return Tensor{};
            }
            const Tensor contiguous = source.contiguous();
            if (contiguous.device() != Device::CUDA || stream == nullptr) {
                return contiguous.clone();
            }
            Tensor result = Tensor::empty(
                contiguous.shape(), Device::CUDA, contiguous.dtype());
            contiguous.sync_to_stream(stream);
            result.set_stream(stream);
            if (contiguous.bytes() != 0) {
                LFS_CUDA_CHECK(cudaMemcpyAsync(
                    result.data_ptr(), contiguous.data_ptr(),
                    contiguous.bytes(), cudaMemcpyDeviceToDevice, stream));
            }
            result.record_stream(stream);
            return result;
        };

        SplatData copy;
        copy._max_sh_degree = _max_sh_degree;
        copy._active_sh_degree = _active_sh_degree;
        copy._scene_scale = _scene_scale;
        copy._means = clone_tensor(_means);
        copy._sh0 = clone_tensor(_sh0);
        copy._shN = clone_tensor(_shN);
        copy._scaling = clone_tensor(_scaling);
        copy._rotation = clone_tensor(_rotation);
        copy._opacity = clone_tensor(_opacity);
        copy._sb_params = clone_tensor(_sb_params);
        copy._sb_lobes = _sb_lobes;
        copy._active_trainable_count = _active_trainable_count;
        copy._densification_info = clone_tensor(_densification_info);
        copy._max_screen_share = clone_tensor(_max_screen_share);
        copy._deleted = clone_tensor(_deleted);
        copy._deleted_count.store(
            _deleted_count.load(std::memory_order_relaxed),
            std::memory_order_relaxed);
        copy._deleted_mask_version.store(
            _deleted_mask_version.load(std::memory_order_relaxed),
            std::memory_order_relaxed);
        return copy;
    }

    // ========== MOVE SEMANTICS ==========

    SplatData::SplatData(SplatData&& other) noexcept
        : _active_sh_degree(other._active_sh_degree),
          _max_sh_degree(other._max_sh_degree),
          _scene_scale(other._scene_scale),
          _means(std::move(other._means)),
          _sh0(std::move(other._sh0)),
          _shN(std::move(other._shN)),
          _scaling(std::move(other._scaling)),
          _rotation(std::move(other._rotation)),
          _opacity(std::move(other._opacity)),
          _sb_params(std::move(other._sb_params)),
          _sb_lobes(other._sb_lobes),
          _active_trainable_count(other._active_trainable_count),
          _densification_info(std::move(other._densification_info)),
          _max_screen_share(std::move(other._max_screen_share)),
          _deleted(std::move(other._deleted)),
          _deleted_count(other._deleted_count.load(std::memory_order_relaxed)),
          _deleted_mask_version(other._deleted_mask_version.load(std::memory_order_relaxed)),
          _capacity_ensure(std::move(other._capacity_ensure)),
          _param_layout_generation(other._param_layout_generation),
          lod_tree(std::move(other.lod_tree)) {
        {
            std::scoped_lock lock(other._chunk_aabb_mutex);
            _chunk_aabb = std::move(other._chunk_aabb);
            _chunk_aabb_n = other._chunk_aabb_n;
            _chunk_aabb_valid = other._chunk_aabb_valid;
            other._chunk_aabb_n = 0;
            other._chunk_aabb_valid = false;
            _chunk_max_log_scale = std::move(other._chunk_max_log_scale);
            _chunk_max_log_scale_n = other._chunk_max_log_scale_n;
            _chunk_max_log_scale_valid = other._chunk_max_log_scale_valid;
            other._chunk_max_log_scale_n = 0;
            other._chunk_max_log_scale_valid = false;
        }
        // Reset the moved-from object
        other._active_sh_degree = 0;
        other._max_sh_degree = 0;
        other._scene_scale = 0.0f;
        other._sb_lobes = 0;
        other._active_trainable_count = 0;
        other._deleted_count.store(0, std::memory_order_relaxed);
        other._deleted_mask_version.store(0, std::memory_order_relaxed);
        other._param_layout_generation = 0;
    }

    SplatData& SplatData::operator=(SplatData&& other) noexcept {
        if (this != &other) {
            // Move scalar members
            _active_sh_degree = other._active_sh_degree;
            _max_sh_degree = other._max_sh_degree;
            _scene_scale = other._scene_scale;

            // Move tensors
            _means = std::move(other._means);
            _sh0 = std::move(other._sh0);
            _shN = std::move(other._shN);
            _scaling = std::move(other._scaling);
            _rotation = std::move(other._rotation);
            _opacity = std::move(other._opacity);
            _sb_params = std::move(other._sb_params);
            _sb_lobes = other._sb_lobes;
            other._sb_lobes = 0;
            _active_trainable_count = other._active_trainable_count;
            other._active_trainable_count = 0;
            _densification_info = std::move(other._densification_info);
            _max_screen_share = std::move(other._max_screen_share);
            _deleted = std::move(other._deleted);

            // Move LOD tree
            lod_tree = std::move(other.lod_tree);
            _deleted_count.store(other._deleted_count.load(std::memory_order_relaxed),
                                 std::memory_order_relaxed);
            _deleted_mask_version.store(other._deleted_mask_version.load(std::memory_order_relaxed),
                                        std::memory_order_relaxed);
            _capacity_ensure = std::move(other._capacity_ensure);
            _param_layout_generation = other._param_layout_generation;
            {
                std::scoped_lock lock(_chunk_aabb_mutex, other._chunk_aabb_mutex);
                _chunk_aabb = std::move(other._chunk_aabb);
                _chunk_aabb_n = other._chunk_aabb_n;
                _chunk_aabb_valid = other._chunk_aabb_valid;
                other._chunk_aabb_n = 0;
                other._chunk_aabb_valid = false;
                _chunk_max_log_scale = std::move(other._chunk_max_log_scale);
                _chunk_max_log_scale_n = other._chunk_max_log_scale_n;
                _chunk_max_log_scale_valid = other._chunk_max_log_scale_valid;
                other._chunk_max_log_scale_n = 0;
                other._chunk_max_log_scale_valid = false;
            }
            other._deleted_count.store(0, std::memory_order_relaxed);
            other._deleted_mask_version.store(0, std::memory_order_relaxed);
            other._param_layout_generation = 0;
        }
        return *this;
    }

    void SplatData::append_frozen_tail(const SplatData& proxy_sh0) {
        if (has_frozen_tail()) {
            strip_frozen_tail();
        }
        const size_t n_proxy = static_cast<size_t>(proxy_sh0.size());
        if (n_proxy == 0u) {
            return;
        }
        if (_max_sh_degree > 0 || (_shN.is_valid() && _shN.numel() > 0)) {
            throw std::invalid_argument(
                "SplatData::append_frozen_tail requires an SH0-only model (_max_sh_degree == 0 and empty shN)");
        }
        const size_t n_active = static_cast<size_t>(size());
        if (n_active == 0u || !_means.is_valid()) {
            throw std::invalid_argument("SplatData::append_frozen_tail requires non-empty active splats");
        }
        if (!proxy_sh0._means.is_valid() || !proxy_sh0._sh0.is_valid() ||
            !proxy_sh0._scaling.is_valid() || !proxy_sh0._rotation.is_valid() ||
            !proxy_sh0._opacity.is_valid()) {
            throw std::invalid_argument("SplatData::append_frozen_tail: proxy_sh0 has invalid attribute tensors");
        }

        const Device dst_dev = _means.device();
        auto normalize_src = [dst_dev, n_proxy](const Tensor& src, const Tensor& dst_ref) -> Tensor {
            Tensor t = src.device() == dst_dev ? src : src.to(dst_dev);
            if (t.dtype() != dst_ref.dtype()) {
                t = t.to(dst_ref.dtype());
            }
            if (!t.is_contiguous()) {
                t = t.contiguous();
            }
            if (dst_ref.ndim() == 3 && t.ndim() == 2 && t.shape()[0] == n_proxy && t.shape()[1] == 3u) {
                t = t.unsqueeze(1).contiguous();
            } else if (dst_ref.ndim() == 2 && t.ndim() == 3 && t.shape()[0] == n_proxy &&
                       t.shape()[1] == 1u && t.shape()[2] == 3u) {
                t = t.squeeze(1).contiguous();
            } else if (dst_ref.ndim() == 2 && dst_ref.shape()[1] == 1u && t.ndim() == 1 &&
                       t.shape()[0] == n_proxy) {
                t = t.unsqueeze(-1).contiguous();
            } else if (dst_ref.ndim() == 1 && t.ndim() == 2 && t.shape()[0] == n_proxy &&
                       t.shape()[1] == 1u) {
                t = t.squeeze(-1).contiguous();
            }
            if (t.ndim() != dst_ref.ndim() || t.shape()[0] != n_proxy) {
                throw std::invalid_argument(std::format(
                    "SplatData::append_frozen_tail: proxy tensor shape {} incompatible with {}",
                    t.shape().str(), dst_ref.shape().str()));
            }
            for (size_t d = 1; d < dst_ref.ndim(); ++d) {
                if (t.shape()[d] != dst_ref.shape()[d]) {
                    throw std::invalid_argument(std::format(
                        "SplatData::append_frozen_tail: proxy tensor shape {} incompatible with {}",
                        t.shape().str(), dst_ref.shape().str()));
                }
            }
            return t;
        };

        FrozenTailSnapshot tail;
        tail.means = normalize_src(proxy_sh0._means, _means);
        tail.sh0 = normalize_src(proxy_sh0._sh0, _sh0);
        tail.scaling = normalize_src(proxy_sh0._scaling, _scaling);
        tail.rotation = normalize_src(proxy_sh0._rotation, _rotation);
        tail.opacity = normalize_src(proxy_sh0._opacity, _opacity);
        tail.count = n_proxy;
        reattach_frozen_tail(std::move(tail));
    }

    SplatData::FrozenTailSnapshot SplatData::detach_frozen_tail() {
        FrozenTailSnapshot snap;
        if (!has_frozen_tail()) {
            return snap;
        }
        const size_t n_active = _active_trainable_count;
        const size_t n_total = static_cast<size_t>(size());
        const size_t n_tail = n_total - n_active;

        snap.means = _means.slice(0, n_active, n_total).contiguous().clone();
        snap.sh0 = _sh0.slice(0, n_active, n_total).contiguous().clone();
        snap.scaling = _scaling.slice(0, n_active, n_total).contiguous().clone();
        snap.rotation = _rotation.slice(0, n_active, n_total).contiguous().clone();
        snap.opacity = _opacity.slice(0, n_active, n_total).contiguous().clone();
        snap.count = n_tail;

        _means.truncate_rows(n_active);
        _sh0.truncate_rows(n_active);
        _scaling.truncate_rows(n_active);
        _rotation.truncate_rows(n_active);
        _opacity.truncate_rows(n_active);
        if (_deleted.is_valid() && _deleted.ndim() == 1 && _deleted.numel() == n_total) {
            _deleted.truncate_rows(n_active);
            notify_deleted_mask_changed();
        }
        _active_trainable_count = 0u;
        invalidate_chunk_aabb();
        invalidate_chunk_max_log_scale();
        return snap;
    }

    void SplatData::reattach_frozen_tail(FrozenTailSnapshot&& tail) {
        if (tail.empty()) {
            return;
        }
        if (_max_sh_degree > 0 || (_shN.is_valid() && _shN.numel() > 0)) {
            throw std::invalid_argument(
                "SplatData::reattach_frozen_tail requires an SH0-only model (_max_sh_degree == 0 and empty shN)");
        }
        if (has_frozen_tail()) {
            strip_frozen_tail();
        }
        const size_t n_active = static_cast<size_t>(size());
        const size_t n_tail = tail.count;
        const size_t n_total = n_active + n_tail;
        if (n_active == 0u || !_means.is_valid()) {
            throw std::invalid_argument("SplatData::reattach_frozen_tail requires non-empty active splats");
        }
        const cudaStream_t stream = getCurrentCUDAStream();

        auto append_rows = [n_active, n_tail, n_total, stream](Tensor& dst, const Tensor& src_in, const char* name) {
            Tensor src = src_in.device() == dst.device() ? src_in : src_in.to(dst.device());
            if (!src.is_contiguous()) {
                src = src.contiguous();
            }
            if (dst.capacity() >= n_total && !dst.is_external_storage()) {
                dst.sync_to_stream(stream);
                src.sync_to_stream(stream);
                dst.append_zeros(n_tail);
                dst.slice(0, n_active, n_total).copy_from(src);
                dst.set_stream(stream);
                return;
            }
            if (dst.device() == Device::CUDA && !dst.is_external_storage()) {
                auto dims = dst.shape().dims();
                dims[0] = n_total;
                const size_t new_cap = std::max(dst.capacity(), n_total);
                Tensor grown = Tensor::zeros_direct(TensorShape(dims), new_cap, Device::CUDA, dst.dtype());
                grown.set_stream(stream);
                dst.sync_to_stream(stream);
                src.sync_to_stream(stream);
                if (n_active > 0u) {
                    grown.slice(0, 0, n_active).copy_from(dst);
                }
                grown.slice(0, n_active, n_total).copy_from(src);
                grown.set_name(name);
                dst = std::move(grown);
                return;
            }
            Tensor cat = Tensor::cat({dst, src}, 0);
            cat.set_name(name);
            dst = std::move(cat);
        };

        append_rows(_means, tail.means, "splat.positions");
        append_rows(_sh0, tail.sh0, "splat.sh0");
        append_rows(_scaling, tail.scaling, "splat.scaling");
        append_rows(_rotation, tail.rotation, "splat.rotation");
        append_rows(_opacity, tail.opacity, "splat.opacity");

        if (_deleted.is_valid() && _deleted.ndim() == 1 && _deleted.numel() == n_active) {
            if (_deleted.capacity() >= n_total && !_deleted.is_external_storage()) {
                _deleted.append_zeros(n_tail);
            } else if (_deleted.device() == Device::CUDA && !_deleted.is_external_storage()) {
                const size_t new_cap = std::max(_deleted.capacity(), n_total);
                Tensor grown = Tensor::zeros_direct(TensorShape({n_total}), new_cap, Device::CUDA, _deleted.dtype());
                grown.set_stream(stream);
                _deleted.sync_to_stream(stream);
                if (n_active > 0u) {
                    grown.slice(0, 0, n_active).copy_from(_deleted);
                }
                grown.set_name("splat.deleted_mask");
                _deleted = std::move(grown);
            } else {
                Tensor pad = Tensor::zeros({n_tail}, _deleted.device(), _deleted.dtype());
                _deleted = Tensor::cat({_deleted, pad}, 0);
                _deleted.set_name("splat.deleted_mask");
            }
            notify_deleted_mask_changed();
        }

        _active_trainable_count = n_active;
        note_param_layout_changed();
        tail = {};
    }

    void SplatData::strip_frozen_tail() {
        if (!has_frozen_tail()) {
            return;
        }
        const size_t n_active = _active_trainable_count;
        const size_t n_total = static_cast<size_t>(size());
        _means.truncate_rows(n_active);
        _sh0.truncate_rows(n_active);
        _scaling.truncate_rows(n_active);
        _rotation.truncate_rows(n_active);
        _opacity.truncate_rows(n_active);
        if (_deleted.is_valid() && _deleted.ndim() == 1 && _deleted.numel() == n_total) {
            _deleted.truncate_rows(n_active);
            notify_deleted_mask_changed();
        }
        _active_trainable_count = 0u;
        invalidate_chunk_aabb();
        invalidate_chunk_max_log_scale();
    }

    // ========== COMPUTED GETTERS ==========

    Tensor SplatData::get_means() const {
        return _means;
    }

    Tensor SplatData::get_opacity() const {
        return _opacity.sigmoid().squeeze(-1);
    }

    Tensor SplatData::get_rotation() const {
        // Normalize quaternions along the last dimension
        // _rotation is [N, 4], we want to normalize each quaternion
        // norm = sqrt(sum(x^2)) along dim=1, keepdim=true to get [N, 1]

        auto squared = _rotation.square();
        auto sum_squared = squared.sum({1}, true);    // [N, 1]
        auto norm = sum_squared.sqrt();               // [N, 1]
        return _rotation.div(norm.clamp_min(1e-12f)); // Avoid division by zero
    }

    Tensor SplatData::get_scaling() const {
        return _scaling.exp();
    }

    Tensor SplatData::get_shs() const {
        // _sh0 is [N, 1, 3]; _shN is the swizzled flat buffer. Deswizzle on demand
        // and concatenate to produce [N, K_total, 3].
        const size_t active_rest = active_sh_coeffs_rest();
        if (active_rest == 0) {
            return _sh0;
        }
        auto shN = shN_canonical();
        if (shN.ndim() == 3 && shN.size(1) > active_rest) {
            shN = shN.slice(1, 0, static_cast<int>(active_rest)).contiguous();
        }
        if (shN.device() != _sh0.device()) {
            shN = shN.to(_sh0.device());
        }
        return _sh0.cat(shN, 1);
    }

    float* SplatData::ensure_chunk_aabb(const std::size_t n, const cudaStream_t stream) {
        if (n == 0) {
            invalidate_chunk_aabb();
            return nullptr;
        }
        const std::size_t need_blocks = (n + kChunkAabbBlockSize - 1u) / kChunkAabbBlockSize;
        std::scoped_lock lock(_chunk_aabb_mutex);
        _chunk_aabb_valid = false;
        _chunk_aabb_n = 0;
        if (!_chunk_aabb.is_valid() || _chunk_aabb.device() != Device::CUDA ||
            _chunk_aabb.dtype() != DataType::Float32 || !_chunk_aabb.is_contiguous() ||
            _chunk_aabb.numel() < need_blocks * 8u) {
            const std::size_t existing_blocks = _chunk_aabb.is_valid() ? (_chunk_aabb.numel() / 8u) : 0u;
            const std::size_t cap_blocks = std::max<std::size_t>(need_blocks, (existing_blocks * 5u) / 4u);
            _chunk_aabb = Tensor::empty({cap_blocks, 8u}, Device::CUDA, DataType::Float32);
            _chunk_aabb.set_name("splat.chunk_aabb");
        }
        _chunk_aabb.sync_to_stream(stream);
        _chunk_aabb.set_stream(stream);
        return _chunk_aabb.ptr<float>();
    }

    float* SplatData::ensure_chunk_max_log_scale(const std::size_t n, const cudaStream_t stream) {
        if (n == 0) {
            invalidate_chunk_max_log_scale();
            return nullptr;
        }
        const std::size_t need_blocks = (n + kChunkAabbBlockSize - 1u) / kChunkAabbBlockSize;
        std::scoped_lock lock(_chunk_aabb_mutex);
        _chunk_max_log_scale_valid = false;
        _chunk_max_log_scale_n = 0;
        if (!_chunk_max_log_scale.is_valid() || _chunk_max_log_scale.device() != Device::CUDA ||
            _chunk_max_log_scale.dtype() != DataType::Float32 || !_chunk_max_log_scale.is_contiguous() ||
            _chunk_max_log_scale.numel() < need_blocks) {
            const std::size_t existing_blocks = _chunk_max_log_scale.is_valid() ? _chunk_max_log_scale.numel() : 0u;
            const std::size_t cap_blocks = std::max<std::size_t>(need_blocks, (existing_blocks * 5u) / 4u);
            _chunk_max_log_scale = Tensor::empty({cap_blocks}, Device::CUDA, DataType::Float32);
            _chunk_max_log_scale.set_name("splat.chunk_max_log_scale");
        }
        _chunk_max_log_scale.sync_to_stream(stream);
        _chunk_max_log_scale.set_stream(stream);
        return _chunk_max_log_scale.ptr<float>();
    }

    void SplatData::detach_from_streams() {
        std::scoped_lock chunk_lock(_chunk_aabb_mutex);
        Tensor* const tensors[] = {
            &_means,
            &_sh0,
            &_shN,
            &_scaling,
            &_rotation,
            &_opacity,
            &_sb_params,
            &_deleted,
            &_densification_info,
            &_max_screen_share,
            &_chunk_aabb,
            &_chunk_max_log_scale,
        };
        for (Tensor* tensor : tensors) {
            if (!tensor->is_valid() || tensor->device() != Device::CUDA) {
                continue;
            }
            if (const cudaStream_t stream = tensor->stream()) {
                const cudaError_t sync_status = cudaStreamSynchronize(stream);
                if (sync_status != cudaSuccess) {
                    LOG_WARN("CUDA stream sync in detach_from_streams failed: {}",
                             cudaGetErrorString(sync_status));
                    (void)cudaGetLastError();
                }
            }
            tensor->set_stream(nullptr);
        }
    }

    Tensor SplatData::shN_canonical() const {
        const size_t n = static_cast<size_t>(size());
        const size_t k = max_sh_coeffs_rest();
        const Device dst_device = _shN.is_valid() ? _shN.device() : (_means.is_valid() ? _means.device() : Device::CUDA);
        if (n == 0 || k == 0 || !_shN.is_valid() || _shN.numel() == 0) {
            return Tensor::zeros({n, k, SH_CHANNELS}, dst_device);
        }
        if (_shN.ndim() == 3 && _shN.size(1) == k && _shN.size(2) == SH_CHANNELS) {
            return _shN.clone().contiguous();
        }
        return normalize_canonical_shN(_shN, n, static_cast<uint32_t>(k), dst_device).clone();
    }

    Tensor SplatData::clone_shN_storage() const {
        if (!_shN.is_valid()) {
            return {};
        }
        Tensor cloned = _shN.clone();
        if (cloned.capacity() < _shN.capacity()) {
            cloned.reserve(_shN.capacity());
        }
        return cloned;
    }

    Tensor SplatData::shN_canonical_cpu() const {
        const size_t n = static_cast<size_t>(size());
        const size_t k = max_sh_coeffs_rest();
        if (n == 0 || k == 0 || !_shN.is_valid() || _shN.numel() == 0) {
            Tensor out = Tensor::empty_pageable_host({n, k, SH_CHANNELS}, DataType::Float32);
            out.zero_();
            return out;
        }
        Tensor host = _shN.device() == Device::CPU ? _shN.contiguous().clone() : _shN.to_pageable_host().contiguous();
        if (host.ndim() == 3 && host.size(1) != k) {
            return normalize_canonical_shN(std::move(host), n, static_cast<uint32_t>(k), Device::CPU);
        }
        return host;
    }

    Tensor SplatData::shN_canonical_cpu_rows(const Tensor& row_indices) const {
        return shN_canonical_cpu_rows(row_indices, get_max_sh_degree());
    }

    Tensor SplatData::shN_canonical_cpu_rows(const Tensor& row_indices, const int degree) const {
        if (!row_indices.is_valid() || row_indices.device() != Device::CPU || row_indices.ndim() != 1 ||
            (row_indices.dtype() != DataType::Int32 && row_indices.dtype() != DataType::Int64)) {
            throw std::invalid_argument("SH rows must be a rank-1 CPU integer tensor");
        }
        if (degree < 0 || degree > get_max_sh_degree() || degree > MAX_SUPPORTED_SH_DEGREE) {
            throw std::invalid_argument("SH degree is outside the model's supported range");
        }
        const auto indices = row_indices.to(DataType::Int64).contiguous().clone();
        const auto* rows = indices.ptr<int64_t>();
        const size_t selected = indices.numel();
        const size_t n = size();
        for (size_t i = 0; i < selected; ++i) {
            if (rows[i] < 0 || static_cast<uint64_t>(rows[i]) >= n)
                throw std::out_of_range("SH row index is outside the model");
        }
        const auto k = sh_rest_coefficients_for_degree(degree);
        if (selected == 0 || k == 0)
            return Tensor::empty_pageable_host({selected, k, SH_CHANNELS}, DataType::Float32);

        const auto layout = static_cast<uint32_t>(max_sh_coeffs_rest());
        if (!_shN.is_valid() || !_shN.is_contiguous() || _shN.dtype() != DataType::Float32 ||
            _shN.ndim() != 3 || _shN.size(0) < n || _shN.size(1) < k || _shN.size(2) != SH_CHANNELS) {
            throw std::invalid_argument("SH rows require complete canonical float32 [N, K_rest, 3] storage");
        }
        if (_shN.device() == Device::CUDA) {
            const auto stream = prepare_inputs_for_stream({&_shN});
            const CUDAStreamGuard guard(stream);
            const auto device_rows = indices.to(Device::CUDA, stream);
            device_rows.sync_to_stream(stream);
            Tensor gathered = _shN.index_select(0, device_rows);
            if (k < layout) {
                gathered = gathered.slice(1, 0, static_cast<int>(k));
            }
            return gathered.contiguous().to_pageable_host(stream);
        }
        auto out = Tensor::empty_pageable_host({selected, k, SH_CHANNELS}, DataType::Float32);
        auto* dst = out.ptr<float>();
        const auto* src = _shN.ptr<float>();
        const size_t src_row_floats = static_cast<size_t>(_shN.size(1)) * SH_CHANNELS;
        const size_t copy_floats = static_cast<size_t>(k) * SH_CHANNELS;
        tbb::parallel_for(tbb::blocked_range<size_t>(0, selected), [&](const tbb::blocked_range<size_t>& range) {
            for (size_t i = range.begin(); i != range.end(); ++i) {
                const auto row = static_cast<size_t>(rows[i]);
                std::memcpy(dst + i * copy_floats, src + row * src_row_floats, copy_floats * sizeof(float));
            }
        });
        return out;
    }

    Tensor SplatData::shN_canonical_cpu_gpu_decoded() const {
        return shN_canonical_cpu();
    }

    Tensor SplatData::shN_ply_rest_cpu() const {
        const size_t n = static_cast<size_t>(size());
        const size_t k = max_sh_coeffs_rest();
        if (n == 0 || k == 0) {
            auto out = Tensor::empty_pageable_host({n, k * SH_CHANNELS}, DataType::Float32);
            out.zero_();
            return out;
        }
        if (!_shN.is_valid() || _shN.numel() == 0) {
            Tensor out = Tensor::empty_pageable_host({n, k * SH_CHANNELS}, DataType::Float32);
            prefault_pageable_host_memory(out.data_ptr(), out.bytes());
            out.zero_();
            return out;
        }

        const Tensor shN_cpu = _shN.device() == Device::CPU ? _shN.contiguous() : _shN.to_pageable_host().contiguous();
        Tensor out = Tensor::empty_pageable_host({n, k * SH_CHANNELS}, DataType::Float32);
        prefault_pageable_host_memory(out.data_ptr(), out.bytes());
        auto* const dst = out.ptr<float>();
        const float* const src = shN_cpu.ptr<float>();
        const size_t src_row_floats = static_cast<size_t>(k) * SH_CHANNELS;
        tbb::parallel_for(
            tbb::blocked_range<size_t>(0, n),
            [&](const tbb::blocked_range<size_t>& range) {
                for (size_t p = range.begin(); p != range.end(); ++p) {
                    const float* const src_row = src + p * src_row_floats;
                    float* const dst_row = dst + p * src_row_floats;
                    for (size_t c = 0; c < SH_CHANNELS; ++c) {
                        for (size_t coeff = 0; coeff < k; ++coeff) {
                            dst_row[c * k + coeff] = src_row[coeff * SH_CHANNELS + c];
                        }
                    }
                }
            });
        return out;
    }

    void SplatData::shN_set_from_canonical(const Tensor& canonical, size_t capacity) {
        const size_t n = static_cast<size_t>(size());
        const size_t cap = std::max<size_t>(capacity, n);
        const uint32_t layout_rest = static_cast<uint32_t>(max_sh_coeffs_rest());
        const Device device = _means.is_valid() ? _means.device() : Device::CUDA;
        _shN = normalize_canonical_shN(canonical, n, layout_rest, device, cap);
    }

    size_t SplatData::active_sh_coeffs_rest() const {
        return sh_rest_coefficients_for_degree(_active_sh_degree);
    }

    size_t SplatData::max_sh_coeffs_rest() const {
        return sh_rest_coefficients_for_degree(_max_sh_degree);
    }

    // ========== UTILITY METHODS ==========

    void SplatData::increment_sh_degree() {
        if (_active_sh_degree < _max_sh_degree) {
            set_active_sh_degree(_active_sh_degree + 1);
        }
    }

    void SplatData::set_active_sh_degree(int sh_degree) {
        _active_sh_degree = std::clamp(sh_degree, 0, _max_sh_degree);
    }

    void SplatData::set_max_sh_degree(int sh_degree) {
        const int target_degree = std::clamp(sh_degree, 0, MAX_SUPPORTED_SH_DEGREE);
        _max_sh_degree = target_degree;
        if (_active_sh_degree > _max_sh_degree) {
            _active_sh_degree = _max_sh_degree;
        }
        const size_t n = static_cast<size_t>(size());
        const size_t cap = _means.is_valid() ? std::max<size_t>(_means.capacity(), n) : n;
        const auto layout_rest = static_cast<uint32_t>(max_sh_coeffs_rest());
        const Device device = _means.is_valid() ? _means.device() : Device::CUDA;
        if (layout_rest == 0u) {
            _shN = Tensor{};
            return;
        }
        _shN = normalize_canonical_shN(std::move(_shN), n, layout_rest, device, cap);
    }

    bool SplatData::set_sh_degree(const int sh_degree) {
        assert(_means.is_valid());

        const int target_degree = std::clamp(sh_degree, 0, MAX_SUPPORTED_SH_DEGREE);
        bool changed = _max_sh_degree != target_degree || _active_sh_degree != target_degree;

        set_max_sh_degree(target_degree);
        _active_sh_degree = target_degree;
        return changed;
    }

    void SplatData::reserve_capacity(const size_t capacity) {
        // zeros_direct / cuda.direct tensors reject Tensor::reserve when growth would
        // reallocate — rebuild with zeros_direct + D2D copy instead (checkpoint resume
        const auto grow_direct = [](Tensor& t, const size_t cap_rows) {
            if (!t.is_valid() || cap_rows == 0)
                return;
            if (t.capacity() >= cap_rows)
                return;
            if (t.external_storage_kind().empty()) {
                t.reserve(cap_rows);
                return;
            }
            // cuda.direct rebuilds with zeros_direct + D2D copy (checkpoint resume).
            auto grown = Tensor::zeros_direct(t.shape(), cap_rows, t.device(), t.dtype());
            if (t.numel() > 0 && t.data_ptr() && grown.data_ptr()) {
                const size_t elem_bytes = dtype_size(t.dtype());
                if (elem_bytes > 0) {
                    // Copy on the grown buffer's home stream once it has waited for
                    // the writers of the old one.
                    const cudaStream_t stream = prepare_inputs_for_stream({&t}, grown.stream());
                    cudaMemcpyAsync(grown.data_ptr(), t.data_ptr(),
                                    t.numel() * elem_bytes, cudaMemcpyDeviceToDevice, stream);
                }
            }
            if (!t.name().empty())
                grown.set_name(t.name());
            t = std::move(grown);
        };

        if (_means.is_valid())
            grow_direct(_means, capacity);
        if (_sh0.is_valid())
            grow_direct(_sh0, capacity);
        if (_shN.is_valid() && _shN.numel() > 0) {
            grow_direct(_shN, capacity);
        }
        if (_scaling.is_valid())
            grow_direct(_scaling, capacity);
        if (_rotation.is_valid())
            grow_direct(_rotation, capacity);
        if (_opacity.is_valid())
            grow_direct(_opacity, capacity);
        if (_sb_params.is_valid())
            grow_direct(_sb_params, capacity);
    }

    void SplatData::set_sb_params(Tensor sb_params, const int sb_lobes) {
        if (sb_lobes <= 0 || !sb_params.is_valid()) {
            clear_spherical_beta();
            return;
        }
        if (sb_lobes > MAX_SB_LOBES || sb_params.ndim() != 2 ||
            sb_params.shape()[1] != static_cast<size_t>(sb_lobes) * SB_PARAMS_PER_LOBE ||
            (sb_params.dtype() != DataType::Float16 && sb_params.dtype() != DataType::Float32)) {
            throw std::invalid_argument(std::format(
                "Spherical Beta parameters must be float16/float32 [N, {}], got {} {}",
                static_cast<size_t>(sb_lobes) * SB_PARAMS_PER_LOBE,
                dtype_name(sb_params.dtype()), sb_params.shape().str()));
        }
        if (_means.is_valid() &&
            sb_params.shape()[0] != size() &&
            sb_params.shape()[0] != active_trainable_count()) {
            throw std::invalid_argument(std::format(
                "Spherical Beta row count ({}) does not match splat count ({} total, {} active)",
                sb_params.shape()[0], size(), active_trainable_count()));
        }
        Tensor cuda_sb = sb_params.device() == Device::CUDA ? std::move(sb_params) : sb_params.cuda();
        if (cuda_sb.dtype() != DataType::Float16) {
            cuda_sb = cuda_sb.to(DataType::Float16);
        }
        if (!cuda_sb.is_contiguous()) {
            cuda_sb = cuda_sb.contiguous();
        }
        _sb_params = std::move(cuda_sb);
        _sb_params.set_name("splat.sb_params");
        _sb_lobes = sb_lobes;
    }

    void SplatData::clear_spherical_beta() {
        _sb_params = Tensor{};
        _sb_lobes = 0;
    }

    void SplatData::reserve_spherical_beta(const size_t capacity) {
        if (!has_spherical_beta() || _sb_params.capacity() >= capacity)
            return;
        auto grown = Tensor::zeros_direct(_sb_params.shape(), capacity, _sb_params.device(), _sb_params.dtype());
        if (_sb_params.numel() > 0 && _sb_params.data_ptr() && grown.data_ptr()) {
            const cudaStream_t stream = prepare_inputs_for_stream({&_sb_params}, grown.stream());
            LFS_CUDA_CHECK(cudaMemcpyAsync(
                grown.data_ptr(), _sb_params.data_ptr(),
                _sb_params.bytes(), cudaMemcpyDeviceToDevice, stream));
            LFS_CUDA_CHECK(cudaStreamSynchronize(stream));
        }
        grown.set_name("splat.sb_params");
        _sb_params = std::move(grown);
    }

    void SplatData::init_spherical_beta(const int sb_lobes, const float min_beta) {
        if (sb_lobes <= 0) {
            clear_spherical_beta();
            return;
        }
        if (sb_lobes > MAX_SB_LOBES) {
            throw std::invalid_argument(std::format(
                "Spherical Beta supports at most {} lobes (got {})", MAX_SB_LOBES, sb_lobes));
        }
        const size_t n = _means.is_valid() ? active_trainable_count() : 0u;
        const size_t cols = static_cast<size_t>(sb_lobes) * SB_PARAMS_PER_LOBE;
        const size_t capacity = _means.is_valid() ? std::max<size_t>(_means.capacity(), n) : n;
        Tensor device = Tensor::zeros_direct(
            {n, cols}, std::max<size_t>(capacity, 1), Device::CUDA, DataType::Float16);
        if (n > 0) {
            Tensor init_fp16 = make_spherical_beta_rows(n, sb_lobes, 0xB17AB17Au, min_beta)
                                   .cuda()
                                   .to(DataType::Float16);
            device.copy_from(init_fp16);
        }
        device.set_name("splat.sb_params");
        _sb_params = std::move(device);
        _sb_lobes = sb_lobes;
    }

    Tensor SplatData::make_spherical_beta_rows(const size_t n, const int sb_lobes, const uint32_t seed,
                                             const float min_beta) {
        const size_t cols = static_cast<size_t>(std::max(sb_lobes, 0)) * SB_PARAMS_PER_LOBE;
        // Per lobe [r, g, b, theta, phi, beta]: dim rgb (-0.25 -> softplus ~0.0233),
        // symmetric sphere-uniform directions rotated per splat, and beta clamped to [max(0, min_beta), 4].
        Tensor host = Tensor::zeros({n, cols}, Device::CPU);
        if (n > 0 && cols > 0) {
            float* const p = host.ptr<float>();
            std::mt19937 rng(seed);
            std::uniform_real_distribution<float> u01(0.0f, 1.0f);
            constexpr float kPi = std::numbers::pi_v<float>;
            constexpr float kTwoPi = 2.0f * kPi;
            const float init_beta = std::clamp(std::max(0.0f, min_beta), -4.0f, 4.0f);

            std::vector<std::array<float, 3>> base_dirs(static_cast<size_t>(sb_lobes));
            if (sb_lobes == 1) {
                base_dirs[0] = {0.0f, 0.0f, 1.0f};
            } else if (sb_lobes == 2) {
                base_dirs[0] = {0.0f, 0.0f, 1.0f};
                base_dirs[1] = {0.0f, 0.0f, -1.0f};
            } else if (sb_lobes == 3) {
                const float h = std::sqrt(3.0f) * 0.5f;
                base_dirs[0] = {1.0f, 0.0f, 0.0f};
                base_dirs[1] = {-0.5f, h, 0.0f};
                base_dirs[2] = {-0.5f, -h, 0.0f};
            } else if (sb_lobes == 4) {
                const float inv_s3 = 1.0f / std::sqrt(3.0f);
                base_dirs[0] = {inv_s3, inv_s3, inv_s3};
                base_dirs[1] = {inv_s3, -inv_s3, -inv_s3};
                base_dirs[2] = {-inv_s3, inv_s3, -inv_s3};
                base_dirs[3] = {-inv_s3, -inv_s3, inv_s3};
            } else {
                const float golden = kPi * (3.0f - std::sqrt(5.0f));
                for (int l = 0; l < sb_lobes; ++l) {
                    const float z = 1.0f - 2.0f * (static_cast<float>(l) + 0.5f) / static_cast<float>(sb_lobes);
                    const float r = std::sqrt(std::max(0.0f, 1.0f - z * z));
                    const float a = golden * static_cast<float>(l);
                    base_dirs[static_cast<size_t>(l)] = {r * std::cos(a), r * std::sin(a), z};
                }
            }

            for (size_t s = 0; s < n; ++s) {
                // Shoemake's uniform random quaternion on SO(3)
                const float u1 = u01(rng);
                const float u2 = u01(rng);
                const float u3 = u01(rng);
                const float s1 = std::sqrt(std::max(0.0f, 1.0f - u1));
                const float s2 = std::sqrt(std::max(0.0f, u1));
                const float t1 = kTwoPi * u2;
                const float t2 = kTwoPi * u3;
                const float qx = s1 * std::sin(t1);
                const float qy = s1 * std::cos(t1);
                const float qz = s2 * std::sin(t2);
                const float qw = s2 * std::cos(t2);

                const float r00 = 1.0f - 2.0f * (qy * qy + qz * qz);
                const float r01 = 2.0f * (qx * qy - qw * qz);
                const float r02 = 2.0f * (qx * qz + qw * qy);
                const float r10 = 2.0f * (qx * qy + qw * qz);
                const float r11 = 1.0f - 2.0f * (qx * qx + qz * qz);
                const float r12 = 2.0f * (qy * qz - qw * qx);
                const float r20 = 2.0f * (qx * qz - qw * qy);
                const float r21 = 2.0f * (qy * qz + qw * qx);
                const float r22 = 1.0f - 2.0f * (qx * qx + qy * qy);

                for (int l = 0; l < sb_lobes; ++l) {
                    const auto& b = base_dirs[static_cast<size_t>(l)];
                    float dx = r00 * b[0] + r01 * b[1] + r02 * b[2];
                    float dy = r10 * b[0] + r11 * b[1] + r12 * b[2];
                    float dz = r20 * b[0] + r21 * b[1] + r22 * b[2];
                    const float norm = std::sqrt(dx * dx + dy * dy + dz * dz);
                    if (norm > 0.0f) {
                        const float inv_norm = 1.0f / norm;
                        dx *= inv_norm;
                        dy *= inv_norm;
                        dz *= inv_norm;
                    }
                    float* const lobe = p + (s * static_cast<size_t>(sb_lobes) + static_cast<size_t>(l)) * SB_PARAMS_PER_LOBE;
                    lobe[0] = -0.25f;
                    lobe[1] = -0.25f;
                    lobe[2] = -0.25f;
                    lobe[3] = std::acos(std::clamp(dz, -1.0f, 1.0f));
                    float phi = std::atan2(dy, dx);
                    if (phi < 0.0f) {
                        phi += kTwoPi;
                    }
                    lobe[4] = phi;
                    lobe[5] = init_beta;
                }
            }
        }
        return host.cuda();
    }

    // ========== SOFT DELETION ==========

    unsigned long SplatData::visible_count() const {
        if (!_deleted.is_valid()) {
            return size();
        }
        return size() - static_cast<unsigned long>(_deleted.count_nonzero());
    }

    void SplatData::refresh_deleted_count() {
        // count_nonzero() reduces + syncs, so this must run on the thread that owns the
        // mask (the trainer), never the render thread. Re-deriving from the live mask
        // each call keeps the cache correct regardless of which path mutated _deleted.
        _deleted_count.store(
            _deleted.is_valid() ? _deleted.count_nonzero() : 0,
            std::memory_order_relaxed);
    }

    Tensor SplatData::soft_delete(const Tensor& mask) {
        if (!_means.is_valid() || _means.size(0) == 0) {
            LOG_WARN("soft_delete: invalid or empty SplatData");
            return Tensor();
        }

        const size_t n = size();
        if (mask.size(0) != n) {
            LOG_ERROR("soft_delete: mask size {} != SplatData size {}", mask.size(0), n);
            return Tensor();
        }

        if (!_deleted.is_valid()) {
            _deleted = Tensor::zeros({n}, _means.device(), DataType::Bool);
            _deleted.set_name("splat.deleted_mask");
        }

        const Tensor newly_deleted = mask && _deleted.logical_not();
        const Tensor updated = _deleted || mask;
        _deleted.copy_from(updated);
        _deleted_mask_version.fetch_add(1, std::memory_order_relaxed);
        return newly_deleted;
    }

    void SplatData::undelete(const Tensor& mask) {
        if (!_deleted.is_valid()) {
            return;
        }

        const size_t n = size();
        if (mask.size(0) != n) {
            LOG_ERROR("undelete: mask size {} != SplatData size {}", mask.size(0), n);
            return;
        }

        const Tensor updated = _deleted && mask.logical_not();
        _deleted.copy_from(updated);
        _deleted_mask_version.fetch_add(1, std::memory_order_relaxed);
    }

    void SplatData::clear_deleted() {
        const bool had_deleted = _deleted.is_valid();
        if (_deleted.is_valid()) {
            _deleted = Tensor();
        }
        _deleted_count.store(0, std::memory_order_relaxed);
        if (had_deleted) {
            _deleted_mask_version.fetch_add(1, std::memory_order_relaxed);
        }
    }

    bool SplatData::deleted_mask_matches_size() const {
        if (!_deleted.is_valid()) {
            return false;
        }
        const size_t n = size();
        return _deleted.dtype() == DataType::Bool &&
               _deleted.device() == Device::CUDA &&
               _deleted.is_contiguous() &&
               _deleted.ndim() == 1 &&
               static_cast<size_t>(_deleted.numel()) == n;
    }

    void SplatData::notify_deleted_mask_changed() {
        _deleted_mask_version.fetch_add(1, std::memory_order_relaxed);
    }

    void SplatData::reconcile_deleted_mask() {
        if (!_deleted.is_valid()) {
            _deleted_count.store(0, std::memory_order_relaxed);
            return;
        }
        if (deleted_mask_matches_size()) {
            return;
        }

        const size_t n = size();
        if (n == 0 || !_means.is_valid()) {
            clear_deleted();
            return;
        }

        // Rebuild to the live N. Preserve a prefix of previous truth values when
        // re-sync on the next densify step if needed. has_deleted_mask()=false
        // is also legal, but preserving prefix avoids a one-frame flash of
        Tensor fresh = Tensor::zeros({n}, _means.device(), DataType::Bool);
        fresh.set_name("splat.deleted_mask");
        const size_t old_n = static_cast<size_t>(_deleted.numel());
        if (old_n > 0 && _deleted.device() == Device::CUDA) {
            Tensor src = _deleted;
            if (src.dtype() != DataType::Bool) {
                src = src.to(DataType::Bool);
            }
            if (!src.is_contiguous()) {
                src = src.contiguous();
            }
            const size_t copy_n = std::min(old_n, n);
            if (copy_n > 0 && src.device() == Device::CUDA) {
                auto src_prefix = src.ndim() == 1 ? src.slice(0, 0, copy_n) : src;
                auto dst_prefix = fresh.slice(0, 0, copy_n);
                dst_prefix.copy_from(src_prefix.contiguous());
            }
        }
        _deleted = std::move(fresh);
        _deleted_mask_version.fetch_add(1, std::memory_order_relaxed);
        // Count is trainer-owned; best-effort refresh when called from the
        // writer thread. Render-thread callers only need the size contract.
        refresh_deleted_count();
    }

    size_t SplatData::apply_deleted() {
        if (!_deleted.is_valid() || !_means.is_valid()) {
            return 0;
        }

        ScopedFrozenTailDetach frozen_tail_guard(this);
        const size_t old_size = size();

        // Validate mask dimensions match data
        if (_deleted.size(0) != old_size) {
            LOG_ERROR("apply_deleted: mask size {} != data size {}, aborting",
                      _deleted.size(0), old_size);
            clear_deleted();
            return 0;
        }

        // Validate mask is boolean type
        if (_deleted.dtype() != DataType::Bool) {
            LOG_ERROR("apply_deleted: mask is not Bool type, aborting");
            clear_deleted();
            return 0;
        }

        // Validate all required tensors have matching sizes
        if (_sh0.size(0) != old_size || _scaling.size(0) != old_size ||
            _rotation.size(0) != old_size || _opacity.size(0) != old_size) {
            LOG_ERROR("apply_deleted: tensor size mismatch, aborting");
            clear_deleted();
            return 0;
        }

        // Use exact 64-bit count_nonzero() rather than FP32 sum_scalar(), which loses
        // odd-integer precision above 2^24 (16,777,216) splats.
        const size_t deleted_cnt = _deleted.count_nonzero();

        // Nothing to delete
        if (deleted_cnt == 0) {
            clear_deleted();
            return 0;
        }

        // Would delete everything
        if (deleted_cnt >= old_size) {
            LOG_WARN("apply_deleted: would remove all gaussians, aborting");
            return 0;
        }

        const size_t new_size = old_size - deleted_cnt;
        const auto keep_mask = _deleted.logical_not();

        LOG_DEBUG("apply_deleted: filtering {} -> {} gaussians", old_size, new_size);

        // Int32 indices of kept primitives, computed once and reused for the param
        // gathers and the shN block-aware gather. nonzero() returns [num_kept, 1].
        Tensor kept_indices = keep_mask.nonzero();
        const auto kept_numel = static_cast<int>(kept_indices.numel());
        if (kept_indices.ndim() > 1)
            kept_indices = kept_indices.reshape({kept_numel});
        kept_indices = kept_indices.to(DataType::Int32);

        Tensor saved_means = _means;
        Tensor saved_sh0 = _sh0;
        Tensor saved_scaling = _scaling;
        Tensor saved_rotation = _rotation;
        Tensor saved_opacity = _opacity;
        Tensor saved_sb_params = _sb_params;
        const int saved_sb_lobes = _sb_lobes;
        Tensor saved_shN = _shN;
        Tensor saved_deleted = _deleted;
        Tensor saved_densify = _densification_info;
        Tensor saved_max_share = _max_screen_share;

        auto restore = [&]() {
            _means = saved_means;
            _sh0 = saved_sh0;
            _scaling = saved_scaling;
            _rotation = saved_rotation;
            _opacity = saved_opacity;
            _sb_params = saved_sb_params;
            _sb_lobes = saved_sb_lobes;
            _shN = saved_shN;
            _deleted = saved_deleted;
            _densification_info = saved_densify;
            _max_screen_share = saved_max_share;
        };

        try {
            // Gather params and shN into pooled tensors first so a throw during gather
            // leaves existing handles intact.
            const auto gather_rows = [&](const Tensor& src) {
                return src.index_select(0, kept_indices).contiguous();
            };
            Tensor gathered_means = gather_rows(_means);
            Tensor gathered_sh0 = gather_rows(_sh0);
            Tensor gathered_scaling = gather_rows(_scaling);
            Tensor gathered_rotation = gather_rows(_rotation);
            Tensor gathered_opacity = gather_rows(_opacity);
            Tensor gathered_sb_params;
            if (has_spherical_beta()) {
                gathered_sb_params = gather_rows(_sb_params);
                gathered_sb_params.set_name("splat.sb_params");
            }

            if (gathered_means.size(0) != new_size || gathered_sh0.size(0) != new_size ||
                gathered_scaling.size(0) != new_size || gathered_rotation.size(0) != new_size ||
                gathered_opacity.size(0) != new_size) {
                LOG_ERROR("apply_deleted: post-filter size mismatch - means:{} sh0:{} scaling:{} rotation:{} opacity:{} expected:{}",
                          gathered_means.size(0), gathered_sh0.size(0), gathered_scaling.size(0),
                          gathered_rotation.size(0), gathered_opacity.size(0), new_size);
                return 0;
            }

            Tensor gathered_shN;
            const auto layout_rest = static_cast<uint32_t>(max_sh_coeffs_rest());
            if (_shN.is_valid() && _shN.numel() > 0 && layout_rest > 0) {
                gathered_shN = gather_rows(_shN);
                gathered_shN.set_name("splat.shN");
            }

            gathered_means.set_name("SplatData.means");
            gathered_sh0.set_name("SplatData.sh0");
            gathered_scaling.set_name("SplatData.scaling");
            gathered_rotation.set_name("SplatData.rotation");
            gathered_opacity.set_name("SplatData.opacity");

            _means = std::move(gathered_means);
            _sh0 = std::move(gathered_sh0);
            _scaling = std::move(gathered_scaling);
            _rotation = std::move(gathered_rotation);
            _opacity = std::move(gathered_opacity);
            if (gathered_sb_params.is_valid()) {
                _sb_params = std::move(gathered_sb_params);
            } else {
                clear_spherical_beta();
            }

            if (gathered_shN.is_valid()) {
                _shN = std::move(gathered_shN);
            } else {
                _shN = Tensor{};
            }

            _densification_info = Tensor();
            _max_screen_share = Tensor();
            clear_deleted();
            invalidate_chunk_aabb();

            const size_t removed = old_size - new_size;
            LOG_INFO("apply_deleted: removed {} gaussians ({} -> {})", removed, old_size, new_size);
            return removed;
        } catch (const std::exception& e) {
            restore();
            LOG_ERROR("apply_deleted: aborted ({}); model restored", e.what());
            return 0;
        }
    }

    // ========== SERIALIZATION ==========

    namespace {
        constexpr uint32_t SPLAT_DATA_MAGIC = 0x4C465350; // "LFSP"
        // v4: legacy 1-byte frozen-ranges flag (always written as 0; nonzero rejected on load).
        // v5: Spherical Beta lobes (written only when present, so models without lobes keep the v4 byte layout).
        constexpr uint32_t SPLAT_DATA_VERSION = 5;
        constexpr uint32_t SPLAT_DATA_VERSION_NO_SPHERICAL_BETA = 4;
        constexpr uint32_t SPLAT_DATA_MIN_VERSION_FROZEN_RANGES = 4;
        constexpr uint32_t SPLAT_DATA_MIN_VERSION_SPHERICAL_BETA = 5;
    } // namespace

    void SplatData::serialize(std::ostream& os) const {
        if (has_frozen_tail()) {
            throw std::runtime_error(
                "SplatData::serialize: cannot serialize model while frozen proxy tail is attached; "
                "detach or strip frozen tail first");
        }
        const bool write_spherical_beta = has_spherical_beta();
        const uint32_t version =
            write_spherical_beta ? SPLAT_DATA_VERSION : SPLAT_DATA_VERSION_NO_SPHERICAL_BETA;
        os.write(reinterpret_cast<const char*>(&SPLAT_DATA_MAGIC), sizeof(SPLAT_DATA_MAGIC));
        os.write(reinterpret_cast<const char*>(&version), sizeof(version));
        os.write(reinterpret_cast<const char*>(&_active_sh_degree), sizeof(_active_sh_degree));
        os.write(reinterpret_cast<const char*>(&_max_sh_degree), sizeof(_max_sh_degree));
        os.write(reinterpret_cast<const char*>(&_scene_scale), sizeof(_scene_scale));

        os << _means << _sh0 << _scaling << _rotation << _opacity;

        if (_max_sh_degree > 0) {
            if (!_shN.is_valid()) {
                throw std::runtime_error("shN tensor must be valid when max_sh_degree > 0");
            }
            if (current_tensor_serialization_sink()) {
                const auto primitives = static_cast<std::size_t>(size());
                const auto coefficients = static_cast<std::uint32_t>(max_sh_coeffs_rest());
                serialize_tensor_with_descriptor(
                    os, _shN,
                    TensorSerializationDescriptor{
                        .serialized_shape = TensorShape{primitives, coefficients, SH_CHANNELS},
                        .dtype = DataType::Float32,
                        .serialized_device = Device::CPU,
                        .encoding = TensorPayloadEncoding::NativeContiguous,
                        .sh_primitives = primitives,
                        .sh_coefficients_rest = coefficients,
                    });
            } else {
                Tensor shN_canon = shN_canonical_cpu();
                os << shN_canon;
            }
        }

        const uint8_t has_deleted = _deleted.is_valid() ? 1 : 0;
        os.write(reinterpret_cast<const char*>(&has_deleted), sizeof(has_deleted));
        if (has_deleted)
            os << _deleted;

        const uint8_t has_densification = _densification_info.is_valid() ? 1 : 0;
        os.write(reinterpret_cast<const char*>(&has_densification), sizeof(has_densification));
        if (has_densification)
            os << _densification_info;

        const uint8_t has_frozen_ranges = 0;
        os.write(reinterpret_cast<const char*>(&has_frozen_ranges), sizeof(has_frozen_ranges));

        if (write_spherical_beta) {
            const int32_t sb_lobes = _sb_lobes;
            os.write(reinterpret_cast<const char*>(&sb_lobes), sizeof(sb_lobes));
            os << _sb_params;
        }

        LOG_DEBUG("Serialized SplatData: {} Gaussians, SH {}/{}", size(), _active_sh_degree, _max_sh_degree);
    }

    void SplatData::deserialize(std::istream& is) {
        const auto deserialize_started =
            std::chrono::steady_clock::now();
        uint32_t magic = 0, version = 0;
        serialization_detail::read_exact(is, &magic, sizeof(magic), "SplatData magic");
        serialization_detail::read_exact(is, &version, sizeof(version), "SplatData version");

        if (magic != SPLAT_DATA_MAGIC) {
            throw std::runtime_error("Invalid SplatData: wrong magic");
        }
        if (version < 3 || version > SPLAT_DATA_VERSION) {
            throw std::runtime_error("Unsupported SplatData version: " + std::to_string(version));
        }

        int32_t active_sh = 0, max_sh = 0;
        float scene_scale = 0.0f;
        serialization_detail::read_exact(is, &active_sh, sizeof(active_sh), "SplatData active SH degree");
        serialization_detail::read_exact(is, &max_sh, sizeof(max_sh), "SplatData maximum SH degree");
        serialization_detail::read_exact(is, &scene_scale, sizeof(scene_scale), "SplatData scene scale");

        if (max_sh < 0 || max_sh > MAX_SUPPORTED_SH_DEGREE || active_sh < 0 || active_sh > max_sh) {
            throw std::runtime_error("Invalid SplatData: unsupported SH degree range");
        }
        if (!std::isfinite(scene_scale) || scene_scale <= 0.0f) {
            throw std::runtime_error("Invalid SplatData: scene scale must be finite and positive");
        }

        const auto header_finished = std::chrono::steady_clock::now();
        const cudaStream_t upload_stream = getCurrentCUDAStream();

        Tensor means, sh0, scaling, rotation, opacity;
        Tensor shN_canon;
        serialization_detail::TensorLoadTiming tensor_load_timing;
        {
            serialization_detail::TensorLoadTimingScope tensor_load_scope(
                tensor_load_timing);
            const auto load_device = [&](Tensor& tensor) {
                serialization_detail::read_serialized_tensor_device_from_span_or_host(
                    is, tensor, upload_stream);
            };
            load_device(means);
            load_device(sh0);
            load_device(scaling);
            load_device(rotation);
            load_device(opacity);
            if (max_sh > 0) {
                load_device(shN_canon);
            }
        }

        const auto flags_started = std::chrono::steady_clock::now();
        uint8_t has_deleted = 0;
        serialization_detail::read_exact(is, &has_deleted, sizeof(has_deleted), "SplatData deleted flag");
        if (has_deleted > 1)
            throw std::runtime_error("Invalid SplatData: deleted flag must be boolean");
        Tensor deleted;
        if (has_deleted)
            is >> deleted;

        uint8_t has_densification = 0;
        serialization_detail::read_exact(
            is, &has_densification, sizeof(has_densification), "SplatData densification flag");
        if (has_densification > 1)
            throw std::runtime_error("Invalid SplatData: densification flag must be boolean");
        Tensor densification;
        if (has_densification)
            is >> densification;

        if (version >= SPLAT_DATA_MIN_VERSION_FROZEN_RANGES) {
            uint8_t has_frozen_ranges = 0;
            serialization_detail::read_exact(
                is, &has_frozen_ranges, sizeof(has_frozen_ranges), "SplatData frozen-ranges flag");
            if (has_frozen_ranges > 1)
                throw std::runtime_error("Invalid SplatData: frozen-ranges flag must be boolean");
            if (has_frozen_ranges != 0)
                throw std::runtime_error(
                    "Unsupported SplatData: legacy frozen ranges are no longer supported");
        }

        int32_t sb_lobes = 0;
        Tensor sb_params;
        if (version >= SPLAT_DATA_MIN_VERSION_SPHERICAL_BETA) {
            serialization_detail::read_exact(is, &sb_lobes, sizeof(sb_lobes), "SplatData Spherical Beta lobes");
            if (sb_lobes < 0 || sb_lobes > MAX_SB_LOBES)
                throw std::runtime_error("Invalid SplatData: Spherical Beta lobe count is out of range");
            if (sb_lobes > 0)
                serialization_detail::read_serialized_tensor_device_from_span_or_host(
                    is, sb_params, upload_stream);
        }

        const auto require_shape = [](const Tensor& value,
                                      const DataType dtype,
                                      const std::vector<size_t>& shape,
                                      const std::string_view name) {
            if (!value.is_valid() || value.dtype() != dtype || value.shape().dims() != shape) {
                throw std::runtime_error(std::format(
                    "Invalid SplatData: {} must have dtype {} and shape {}",
                    name,
                    dtype_name(dtype),
                    TensorShape(shape).str()));
            }
        };

        if (!means.is_valid() || means.dtype() != DataType::Float32 || means.ndim() != 2 || means.size(1) != 3) {
            throw std::runtime_error("Invalid SplatData: means must be float32 [N,3]");
        }
        const size_t n = means.size(0);
        if (n > static_cast<size_t>(std::numeric_limits<int>::max()))
            throw std::runtime_error("Invalid SplatData: Gaussian count exceeds supported range");
        require_shape(sh0, DataType::Float32, {n, 1, 3}, "sh0");
        require_shape(scaling, DataType::Float32, {n, 3}, "scaling");
        require_shape(rotation, DataType::Float32, {n, 4}, "rotation");
        require_shape(opacity, DataType::Float32, {n, 1}, "opacity");
        if (max_sh > 0) {
            require_shape(
                shN_canon,
                DataType::Float32,
                {n, static_cast<size_t>(sh_rest_coefficients_for_degree(max_sh)), SH_CHANNELS},
                "shN");
        }
        if (has_deleted &&
            (!deleted.is_valid() || !is_bool_like(deleted.dtype()) ||
             deleted.ndim() != 1 || deleted.size(0) != n)) {
            throw std::runtime_error("Invalid SplatData: deleted mask must be bool/uint8 [N]");
        }
        if (has_densification) {
            const bool valid_shape = densification.is_valid() && densification.dtype() == DataType::Float32 &&
                                     ((densification.ndim() == 1 && densification.numel() == 0) ||
                                      (densification.ndim() == 1 && densification.size(0) == n) ||
                                      (densification.ndim() == 2 && densification.size(0) >= 2 &&
                                       densification.size(1) == n));
            if (!valid_shape)
                throw std::runtime_error("Invalid SplatData: densification state has incompatible schema");
        }
        if (sb_lobes > 0) {
            const std::vector<size_t> expected_sb_shape = {
                n, static_cast<size_t>(sb_lobes * SB_PARAMS_PER_LOBE)};
            if (!sb_params.is_valid() ||
                (sb_params.dtype() != DataType::Float16 && sb_params.dtype() != DataType::Float32) ||
                sb_params.shape().dims() != expected_sb_shape) {
                throw std::runtime_error(std::format(
                    "Invalid SplatData: sb_params must have dtype float16 or float32 and shape {}",
                    TensorShape(expected_sb_shape).str()));
            }
        }
        const auto gpu_upload_started =
            std::chrono::steady_clock::now();

        std::vector<Tensor> upload_keep_alive;
        upload_keep_alive.reserve(8);

        const auto copy_param = [&](Tensor source, std::string_view name) {
            if (source.device() == Device::CUDA) {
                Tensor source_cuda = std::move(source);
                if (!source_cuda.is_contiguous()) {
                    source_cuda = source_cuda.contiguous();
                }
                source_cuda.set_name(std::string{name});
                return source_cuda;
            }
            upload_keep_alive.push_back(std::move(source));
            Tensor& host = upload_keep_alive.back();
            if (!host.is_contiguous()) {
                host = host.contiguous();
            }
            Tensor source_cuda = host.to(Device::CUDA, upload_stream);
            if (!source_cuda.is_contiguous()) {
                source_cuda = source_cuda.contiguous();
            }
            source_cuda.set_name(std::string{name});
            return source_cuda;
        };

        Tensor loaded_means = copy_param(std::move(means), "SplatData.means");
        Tensor loaded_sh0 = copy_param(std::move(sh0), "SplatData.sh0");
        Tensor loaded_scaling = copy_param(std::move(scaling), "SplatData.scaling");
        Tensor loaded_rotation = copy_param(std::move(rotation), "SplatData.rotation");
        Tensor loaded_opacity = copy_param(std::move(opacity), "SplatData.opacity");
        Tensor loaded_sb_params;
        if (sb_lobes > 0) {
            loaded_sb_params = copy_param(std::move(sb_params), "SplatData.sb_params");
        }

        Tensor loaded_shN;
        if (max_sh > 0 && shN_canon.is_valid() && shN_canon.numel() > 0) {
            loaded_shN = copy_param(std::move(shN_canon), "SplatData.shN");
        }

        Tensor loaded_deleted;
        size_t loaded_deleted_count = 0;
        if (has_deleted) {
            Tensor deleted_host = deleted.device() == Device::CPU ? deleted : deleted.cpu();
            if (!deleted_host.is_contiguous()) {
                deleted_host = deleted_host.contiguous();
            }
            if (deleted_host.numel() > 0) {
                const auto* const bytes =
                    static_cast<const unsigned char*>(deleted_host.data_ptr());
                for (size_t i = 0, count = deleted_host.numel(); i < count; ++i) {
                    loaded_deleted_count += bytes[i] != 0;
                }
            }
            if (loaded_deleted_count > 0) {
                upload_keep_alive.push_back(deleted_host.to(DataType::Bool));
                loaded_deleted = upload_keep_alive.back().to(Device::CUDA, upload_stream);
                if (!loaded_deleted.is_contiguous()) {
                    loaded_deleted = loaded_deleted.contiguous();
                }
            }
        }

        Tensor loaded_densification;
        if (has_densification && densification.numel() > 0) {
            loaded_densification = densification.to(Device::CUDA, upload_stream);
        }

        LFS_CUDA_CHECK_MSG_STREAM(
            cudaStreamSynchronize(upload_stream),
            upload_stream,
            "while completing SplatData GPU upload");

        // Convert legacy Float32 Spherical Beta checkpoints to Float16 after the async
        // upload stream completes so there is no cross-stream read hazard.
        if (sb_lobes > 0 && loaded_sb_params.is_valid() && loaded_sb_params.dtype() != DataType::Float16) {
            loaded_sb_params = loaded_sb_params.to(DataType::Float16);
            if (!loaded_sb_params.is_contiguous()) {
                loaded_sb_params = loaded_sb_params.contiguous();
            }
            loaded_sb_params.set_name("SplatData.sb_params");
        }

        const auto gpu_upload_finished =
            std::chrono::steady_clock::now();

        // Commit only after the complete serialized model has been read,
        // schema-checked, allocated, and uploaded successfully.
        _means = std::move(loaded_means);
        _sh0 = std::move(loaded_sh0);
        _scaling = std::move(loaded_scaling);
        _rotation = std::move(loaded_rotation);
        _opacity = std::move(loaded_opacity);
        _shN = std::move(loaded_shN);
        _sb_params = std::move(loaded_sb_params);
        _sb_lobes = sb_lobes;
        _deleted = std::move(loaded_deleted);
        _deleted_count.store(loaded_deleted_count, std::memory_order_relaxed);
        _densification_info = std::move(loaded_densification);
        _max_sh_degree = max_sh;
        _active_sh_degree = active_sh;
        _scene_scale = scene_scale;
        invalidate_chunk_aabb();

        const auto milliseconds =
            [](const auto begin, const auto end) {
                return std::chrono::duration<double, std::milli>(
                           end - begin)
                    .count();
            };
        LOG_DEBUG(
            "Splat deserialize stages: gaussians={} header={:.3f} ms tensor_alloc={:.3f} ms tensor_read={:.3f} ms flags={:.3f} ms gpu_upload={:.3f} ms total={:.3f} ms",
            n,
            milliseconds(deserialize_started, header_finished),
            tensor_load_timing.alloc_ms,
            tensor_load_timing.read_ms,
            milliseconds(flags_started, gpu_upload_started),
            milliseconds(gpu_upload_started, gpu_upload_finished),
            milliseconds(deserialize_started, gpu_upload_finished));

        LOG_DEBUG("Deserialized SplatData: {} Gaussians, SH {}/{}", size(), active_sh, max_sh);
    }

    void SplatData::skip_serialized(std::istream& is) {
        const auto skip_started = std::chrono::steady_clock::now();
        uint32_t magic = 0, version = 0;
        serialization_detail::read_exact(is, &magic, sizeof(magic), "SplatData magic");
        serialization_detail::read_exact(is, &version, sizeof(version), "SplatData version");

        if (magic != SPLAT_DATA_MAGIC) {
            throw std::runtime_error("Invalid SplatData: wrong magic");
        }
        if (version < 3 || version > SPLAT_DATA_VERSION) {
            throw std::runtime_error("Unsupported SplatData version: " + std::to_string(version));
        }

        int32_t active_sh = 0, max_sh = 0;
        float scene_scale = 0.0f;
        serialization_detail::read_exact(is, &active_sh, sizeof(active_sh), "SplatData active SH degree");
        serialization_detail::read_exact(is, &max_sh, sizeof(max_sh), "SplatData maximum SH degree");
        serialization_detail::read_exact(is, &scene_scale, sizeof(scene_scale), "SplatData scene scale");

        if (max_sh < 0 || max_sh > MAX_SUPPORTED_SH_DEGREE || active_sh < 0 || active_sh > max_sh) {
            throw std::runtime_error("Invalid SplatData: unsupported SH degree range");
        }
        if (!std::isfinite(scene_scale) || scene_scale <= 0.0f) {
            throw std::runtime_error("Invalid SplatData: scene scale must be finite and positive");
        }

        serialization_detail::skip_serialized_tensor(is); // means
        serialization_detail::skip_serialized_tensor(is); // sh0
        serialization_detail::skip_serialized_tensor(is); // scaling
        serialization_detail::skip_serialized_tensor(is); // rotation
        serialization_detail::skip_serialized_tensor(is); // opacity
        if (max_sh > 0) {
            serialization_detail::skip_serialized_tensor(is); // shN
        }

        uint8_t has_deleted = 0;
        serialization_detail::read_exact(is, &has_deleted, sizeof(has_deleted), "SplatData deleted flag");
        if (has_deleted > 1)
            throw std::runtime_error("Invalid SplatData: deleted flag must be boolean");
        if (has_deleted)
            serialization_detail::skip_serialized_tensor(is);

        uint8_t has_densification = 0;
        serialization_detail::read_exact(
            is, &has_densification, sizeof(has_densification), "SplatData densification flag");
        if (has_densification > 1)
            throw std::runtime_error("Invalid SplatData: densification flag must be boolean");
        if (has_densification)
            serialization_detail::skip_serialized_tensor(is);

        if (version >= SPLAT_DATA_MIN_VERSION_FROZEN_RANGES) {
            uint8_t has_frozen_ranges = 0;
            serialization_detail::read_exact(
                is, &has_frozen_ranges, sizeof(has_frozen_ranges), "SplatData frozen-ranges flag");
            if (has_frozen_ranges > 1)
                throw std::runtime_error("Invalid SplatData: frozen-ranges flag must be boolean");
            if (has_frozen_ranges != 0)
                throw std::runtime_error(
                    "Unsupported SplatData: legacy frozen ranges are no longer supported");
        }
        if (version >= SPLAT_DATA_MIN_VERSION_SPHERICAL_BETA) {
            int32_t sb_lobes = 0;
            serialization_detail::read_exact(
                is, &sb_lobes, sizeof(sb_lobes), "SplatData Spherical Beta lobes");
            if (sb_lobes < 0 || sb_lobes > MAX_SB_LOBES)
                throw std::runtime_error("Invalid SplatData: Spherical Beta lobe count is out of range");
            if (sb_lobes > 0)
                serialization_detail::skip_serialized_tensor(is);
        }

        const auto skip_ms = std::chrono::duration<double, std::milli>(
                                 std::chrono::steady_clock::now() - skip_started)
                                 .count();
        LOG_DEBUG(
            "Splat skip-serialized stages: sh={}/{} total={:.3f} ms",
            active_sh,
            max_sh,
            skip_ms);
    }

    geosun::splat::Result<std::unique_ptr<SplatData>> SplatData::from_raw_tensors(
        const int active_sh_degree, const int max_sh_degree,
        const float scene_scale, Tensor means, Tensor sh0, Tensor shN_canonical,
        Tensor scaling, Tensor rotation, Tensor opacity, Tensor deleted,
        Tensor densification) {
        try {
            if (max_sh_degree < 0 || max_sh_degree > MAX_SUPPORTED_SH_DEGREE ||
                active_sh_degree < 0 || active_sh_degree > max_sh_degree ||
                !std::isfinite(scene_scale) || scene_scale <= 0.0f) {
                return geosun::splat::make_error(geosun::splat::ErrorInit{
                    .code = geosun::splat::ErrorCode::DataLoss,
                    .domain = geosun::splat::ErrorDomain::IO,
                    .detail = "invalid raw SPLT metadata",
                    .detection = LFS_SOURCE_SITE_CURRENT(),
                });
            }
            if (!means.is_valid() || means.device() != Device::CPU ||
                means.dtype() != DataType::Float32 || means.ndim() != 2 ||
                means.size(1) != 3) {
                return geosun::splat::make_error(geosun::splat::ErrorInit{
                    .code = geosun::splat::ErrorCode::DataLoss,
                    .domain = geosun::splat::ErrorDomain::IO,
                    .detail = "raw SPLT means shape is invalid",
                    .detection = LFS_SOURCE_SITE_CURRENT(),
                });
            }
            const auto n = static_cast<std::size_t>(means.size(0));
            const auto require = [&](const Tensor& value, const DataType dtype,
                                     const std::vector<std::size_t>& shape) {
                return value.is_valid() && value.device() == Device::CPU &&
                       value.dtype() == dtype && value.shape().dims() == shape;
            };
            if (!require(sh0, DataType::Float32, {n, 1, 3}) ||
                !require(scaling, DataType::Float32, {n, 3}) ||
                !require(rotation, DataType::Float32, {n, 4}) ||
                !require(opacity, DataType::Float32, {n, 1}) ||
                !require(shN_canonical, DataType::Float32,
                         {n, static_cast<std::size_t>(sh_rest_coefficients_for_degree(max_sh_degree)),
                          SH_CHANNELS})) {
                return geosun::splat::make_error(geosun::splat::ErrorInit{
                    .code = geosun::splat::ErrorCode::DataLoss,
                    .domain = geosun::splat::ErrorDomain::IO,
                    .detail = "raw SPLT tensor manifest does not match tensor shapes",
                    .detection = LFS_SOURCE_SITE_CURRENT(),
                });
            }
            const auto is_bool_like = [](const DataType dtype) {
                return dtype == DataType::Bool || dtype == DataType::UInt8;
            };
            if (deleted.is_valid() &&
                (!is_bool_like(deleted.dtype()) || deleted.ndim() != 1 ||
                 static_cast<std::size_t>(deleted.numel()) != n)) {
                return geosun::splat::make_error(geosun::splat::ErrorInit{
                    .code = geosun::splat::ErrorCode::DataLoss,
                    .domain = geosun::splat::ErrorDomain::IO,
                    .detail = "raw SPLT deleted mask must be bool/uint8 [N]",
                    .detection = LFS_SOURCE_SITE_CURRENT(),
                });
            }
            if (densification.is_valid()) {
                const bool valid_shape =
                    densification.dtype() == DataType::Float32 &&
                    ((densification.ndim() == 1 &&
                      (densification.numel() == 0 ||
                       static_cast<std::size_t>(densification.numel()) == n)) ||
                     (densification.ndim() == 2 &&
                      densification.size(0) >= 2 &&
                      static_cast<std::size_t>(densification.size(1)) == n));
                if (!valid_shape) {
                    return geosun::splat::make_error(geosun::splat::ErrorInit{
                        .code = geosun::splat::ErrorCode::DataLoss,
                        .domain = geosun::splat::ErrorDomain::IO,
                        .detail = "raw SPLT densification state has incompatible schema",
                        .detection = LFS_SOURCE_SITE_CURRENT(),
                    });
                }
            }
            auto result = std::make_unique<SplatData>();
            const auto copy_param = [&](Tensor source, const std::string_view name) {
                Tensor source_cuda = std::move(source).cuda();
                source_cuda.set_name(std::string(name));
                return source_cuda;
            };
            result->_means = copy_param(std::move(means), "SplatData.means");
            result->_sh0 = copy_param(std::move(sh0), "SplatData.sh0");
            result->_scaling = copy_param(std::move(scaling), "SplatData.scaling");
            result->_rotation = copy_param(std::move(rotation), "SplatData.rotation");
            result->_opacity = copy_param(std::move(opacity), "SplatData.opacity");
            result->_max_sh_degree = max_sh_degree;
            result->_active_sh_degree = active_sh_degree;
            result->_scene_scale = scene_scale;
            if (max_sh_degree > 0 && shN_canonical.numel() > 0) {
                result->_shN = copy_param(std::move(shN_canonical), "SplatData.shN");
            }
            if (deleted.is_valid()) {
                auto deleted_bool = std::move(deleted).to(DataType::Bool);
                result->_deleted_count.store(
                    deleted_bool.count_nonzero(), std::memory_order_relaxed);
                result->_deleted = std::move(deleted_bool).cuda();
            }
            if (densification.is_valid() && densification.numel() > 0)
                result->_densification_info = std::move(densification).cuda();
            return result;
        } catch (const std::exception& error) {
            return geosun::splat::make_error(geosun::splat::ErrorInit{
                .code = geosun::splat::ErrorCode::DataLoss,
                .domain = geosun::splat::ErrorDomain::IO,
                .detail = std::format("raw SPLT hydration failed: {}", error.what()),
                .detection = LFS_SOURCE_SITE_CURRENT(),
            });
        }
    }

    // ========== FREE FUNCTION: FACTORY ==========

    std::expected<SplatData, std::string> init_model_from_pointcloud(
        const param::TrainingParameters& params,
        Tensor scene_center,
        const PointCloud& pcd,
        int capacity) {

        try {
            LOG_DEBUG("=== init_model_from_pointcloud starting ===");
            LOG_DEBUG("  capacity={}, sh_degree=0", capacity);
            LOG_DEBUG("  scene_center: is_valid={}, device={}, shape={}",
                      scene_center.is_valid(),
                      scene_center.device() == Device::CUDA ? "CUDA" : "CPU",
                      scene_center.shape().str());
            LOG_DEBUG("  pcd.means: is_valid={}, device={}, shape={}, numel={}",
                      pcd.means.is_valid(),
                      pcd.means.device() == Device::CUDA ? "CUDA" : "CPU",
                      pcd.means.shape().str(), pcd.means.numel());
            LOG_DEBUG("  pcd.colors: is_valid={}, device={}, shape={}, numel={}",
                      pcd.colors.is_valid(),
                      pcd.colors.device() == Device::CUDA ? "CUDA" : "CPU",
                      pcd.colors.shape().str(), pcd.colors.numel());

            // Load positions and colors from the point cloud
            Tensor positions, colors;
            {
                LOG_DEBUG("  Using point cloud initialization");
                if (!pcd.means.is_valid() || !pcd.colors.is_valid()) {
                    LOG_ERROR("Point cloud has invalid means or colors: means.is_valid()={}, colors.is_valid()={}",
                              pcd.means.is_valid(), pcd.colors.is_valid());
                    return std::unexpected("Point cloud has invalid means or colors");
                }

                LOG_DEBUG("  Converting pcd.means to CUDA...");
                positions = pcd.means.cuda();
                LOG_DEBUG("  positions after .cuda(): is_valid={}, device={}, ptr={}, shape={}, numel={}",
                          positions.is_valid(),
                          positions.device() == Device::CUDA ? "CUDA" : "CPU",
                          static_cast<void*>(positions.ptr<float>()),
                          positions.shape().str(), positions.numel());

                // Normalize colors from uint8 [0,255] to float32 [0,1]. When
                // the caller already provided floats (e.g. in-memory plugins
                // pushing scenes via PyScene::add_point_cloud), assume the
                // values are already in [0,1] and skip the /255 step — that
                // unconditional divide would otherwise crush them to near-zero.
                LOG_DEBUG("  Converting pcd.colors (dtype={}) to float32...",
                          pcd.colors.dtype() == DataType::UInt8 ? "UInt8" : "Float32");
                if (pcd.colors.dtype() == DataType::UInt8) {
                    colors = pcd.colors.to(DataType::Float32).div(255.0f).cuda();
                } else {
                    colors = pcd.colors.to(DataType::Float32).cuda();
                }
                LOG_DEBUG("  colors after conversion: is_valid={}, device={}, shape={}, numel={}",
                          colors.is_valid(),
                          colors.device() == Device::CUDA ? "CUDA" : "CPU",
                          colors.shape().str(), colors.numel());
            }

            auto scene_center_device = scene_center.to(positions.device());
            const Tensor dists = positions.sub(scene_center_device).norm(2.0f, {1}, false);

            // Get median distance for scene scale
            auto sorted_dists = dists.sort(0, false);
            const float scene_scale = sorted_dists.first[dists.size(0) / 2].item();

            // RGB to SH conversion (DC component)
            static constexpr float kInvSH = 0.28209479177387814f;
            auto rgb_to_sh = [](const Tensor& rgb) {
                return rgb.sub(0.5f).div(kInvSH);
            };

            const size_t num_points = positions.size(0);
            const int64_t feature_shape = 1; // Training is locked to SH0

            // Create final tensors first to avoid pool allocations
            Tensor means_, scaling_, rotation_, opacity_, sh0_, shN_;

            if (capacity > 0 && capacity < num_points) {
                LOG_DEBUG("capacity {} was lower than num_points {}.  Matching capacity to points. ", capacity, num_points);
                capacity = num_points;
            }

            if (capacity > 0) {
                LOG_DEBUG("Creating resident tensors with capacity={}", capacity);

                means_ = allocate_param_tensor(TensorShape({num_points, 3}),
                                               static_cast<size_t>(capacity),
                                               "SplatData.means");
                LOG_DEBUG("  means_ allocated: is_valid={}, ptr={}, shape={}, numel={}",
                          means_.is_valid(), static_cast<void*>(means_.ptr<float>()),
                          means_.shape().str(), means_.numel());

                scaling_ = allocate_param_tensor(TensorShape({num_points, 3}),
                                                 static_cast<size_t>(capacity),
                                                 "SplatData.scaling");
                LOG_DEBUG("  scaling_ allocated: is_valid={}, ptr={}, shape={}, numel={}",
                          scaling_.is_valid(), static_cast<void*>(scaling_.ptr<float>()),
                          scaling_.shape().str(), scaling_.numel());

                rotation_ = allocate_param_tensor(TensorShape({num_points, 4}),
                                                  static_cast<size_t>(capacity),
                                                  "SplatData.rotation");
                LOG_DEBUG("  rotation_ allocated: is_valid={}, ptr={}, shape={}, numel={}",
                          rotation_.is_valid(), static_cast<void*>(rotation_.ptr<float>()),
                          rotation_.shape().str(), rotation_.numel());

                opacity_ = allocate_param_tensor(TensorShape({num_points, 1}),
                                                 static_cast<size_t>(capacity),
                                                 "SplatData.opacity");
                LOG_DEBUG("  opacity_ allocated: is_valid={}, ptr={}, shape={}, numel={}",
                          opacity_.is_valid(), static_cast<void*>(opacity_.ptr<float>()),
                          opacity_.shape().str(), opacity_.numel());

                sh0_ = allocate_param_tensor(TensorShape({num_points, 1, 3}),
                                             static_cast<size_t>(capacity),
                                             "SplatData.sh0");
                LOG_DEBUG("  sh0_ allocated: is_valid={}, ptr={}, shape={}, numel={}",
                          sh0_.is_valid(), static_cast<void*>(sh0_.ptr<float>()),
                          sh0_.shape().str(), sh0_.numel());

                LOG_DEBUG("  shN_ allocated: empty (SH0)");

                LOG_DEBUG("Computing and filling values...");
            }

            if (capacity > 0) {
                // Fill the preallocated parameters in place so the pool sees no full-size temporaries.
                means_.copy_from(positions);

                if (geosun::splat::core::param::is_mrnf_strategy(params.optimization.strategy)) {
                    if (num_points >= 3)
                        cuda::mrnf_knn_log_scales(means_, scaling_);
                    else
                        scaling_.zero_();
                } else {
                    auto nn_dist = compute_mean_neighbor_distances(means_).clamp_min(1e-7f);
                    std::vector<int> scale_expand_shape = {static_cast<int>(num_points), 3};
                    scaling_.copy_from(nn_dist
                                           .mul(params.optimization.init_scaling)
                                           .log()
                                           .unsqueeze(-1)
                                           .expand(std::span<const int>(scale_expand_shape))
                                           .contiguous());
                }

                rotation_.zero_();
                rotation_.slice(1, 0, 1).fill_(1.0f);

                const float init_opacity = std::clamp(params.optimization.init_opacity, 1e-7f, 1.0f - 1e-7f);
                opacity_.fill_(std::log(init_opacity / (1.0f - init_opacity)));

                sh0_.copy_from(colors.unsqueeze(1));
                sh0_.sub_(0.5f).div_(kInvSH);
            } else {
                // No capacity specified - use pool
                Tensor means_temp = positions.cuda();

                Tensor scaling_temp;
                if (geosun::splat::core::param::is_mrnf_strategy(params.optimization.strategy)) {
                    scaling_temp = Tensor::zeros({num_points, 3}, Device::CUDA);
                    if (num_points >= 3)
                        cuda::mrnf_knn_log_scales(means_temp, scaling_temp);
                } else {
                    auto nn_dist = compute_mean_neighbor_distances(means_temp).clamp_min(1e-7f);
                    std::vector<int> scale_expand_shape = {static_cast<int>(num_points), 3};
                    scaling_temp = nn_dist
                                       .mul(params.optimization.init_scaling)
                                       .log()
                                       .unsqueeze(-1)
                                       .expand(std::span<const int>(scale_expand_shape))
                                       .cuda();
                }

                auto ones_col = Tensor::ones({num_points, 1}, Device::CUDA);
                auto zeros_cols = Tensor::zeros({num_points, 3}, Device::CUDA);
                auto rotation_temp = ones_col.cat(zeros_cols, 1);

                auto opacity_temp = Tensor::full({num_points, 1}, params.optimization.init_opacity, Device::CUDA).logit();

                auto colors_device = colors.cuda();
                auto fused_color = rgb_to_sh(colors_device);

                auto shs = Tensor::zeros({fused_color.size(0), static_cast<size_t>(feature_shape), 3}, Device::CUDA);
                auto shs_cpu_tmp = shs.cpu();
                auto fused_cpu_tmp = fused_color.cpu();

                auto shs_acc = shs_cpu_tmp.accessor<float, 3>();
                auto fused_acc = fused_cpu_tmp.accessor<float, 2>();

                for (size_t i = 0; i < fused_color.size(0); ++i) {
                    for (size_t c = 0; c < 3; ++c) {
                        shs_acc(i, 0, c) = fused_acc(i, c);
                    }
                }

                shs = shs_cpu_tmp.cuda();
                auto sh0_temp = shs.slice(1, 0, 1).contiguous();
                Tensor shN_temp;
                if (feature_shape > 1) {
                    shN_temp = shs.slice(1, 1, feature_shape).contiguous();
                } else {
                    // sh-degree 0: create empty shN tensor [N, 0, 3]
                    shN_temp = Tensor::zeros({shs.size(0), 0, 3}, Device::CUDA);
                }

                means_ = means_temp;
                scaling_ = scaling_temp;
                rotation_ = rotation_temp;
                opacity_ = opacity_temp;
                sh0_ = sh0_temp;
                shN_ = shN_temp;
            }

            LOG_INFO("Scene scale: {}", scene_scale);

            auto result = SplatData(
                0,
                std::move(means_),
                std::move(sh0_),
                std::move(shN_),
                std::move(scaling_),
                std::move(rotation_),
                std::move(opacity_),
                scene_scale);
            if (params.optimization.sb_lobes > 0) {
                result.init_spherical_beta(params.optimization.sb_lobes, params.optimization.sb_min_beta);
            }

            // One-shot pool trim after dataset SfM points finish loading into SplatData.
            // Not on the per-tensor path.
            Tensor::trim_memory_pool();

            return result;

        } catch (const std::exception& e) {
            return std::unexpected(
                std::format("Failed to initialize SplatData: {}", e.what()));
        }
    }

} // namespace geosun::splat::core
