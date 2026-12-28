/* SPDX-FileCopyrightText: 2026 Geosun
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#ifndef NOMINMAX
#define NOMINMAX
#endif

#include "camera_veiling_glare.hpp"
#include "config_serialization.hpp"
#include "core/logger.hpp"
#include "core/tensor/internal/cuda_stream_context.hpp"
#include "core/tensor/internal/tensor_serialization.hpp"
#include "training/kernels/camera_veiling_glare.cuh"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <istream>
#include <limits>
#include <ostream>
#include <stdexcept>
#include <utility>
#include <vector>

namespace geosun::splat::training {

    namespace {
        constexpr uint32_t kGlareCheckpointMagic = 0x4C465647; // "LFVG"
        constexpr uint32_t kGlareCheckpointMinVersion = 1;
        constexpr uint32_t kGlareCheckpointVersion = 1;
        constexpr uint32_t kGlareConfigSchemaVersion = 1;
        constexpr uint32_t kGlareConfigSchemaV1Bytes = 72;

        void serialize_glare_config(std::ostream& os, const CameraVeilingGlare::Config& cfg) {
            using config_serialization_detail::write_little_endian;
            // Schema v1 is append-only (72 bytes: 3x int32 + 5x double + 5x float).
            write_little_endian(os, kGlareConfigSchemaVersion, "camera-veiling-glare config schema");
            write_little_endian(os, kGlareConfigSchemaV1Bytes, "camera-veiling-glare config size");
            write_little_endian(os, static_cast<int32_t>(cfg.height), "camera-veiling-glare config height");
            write_little_endian(os, static_cast<int32_t>(cfg.width), "camera-veiling-glare config width");
            write_little_endian(os, static_cast<int32_t>(cfg.warmup_steps), "camera-veiling-glare config warmup_steps");
            write_little_endian(os, cfg.lr, "camera-veiling-glare config lr");
            write_little_endian(os, cfg.beta1, "camera-veiling-glare config beta1");
            write_little_endian(os, cfg.beta2, "camera-veiling-glare config beta2");
            write_little_endian(os, cfg.eps, "camera-veiling-glare config eps");
            write_little_endian(os, cfg.final_lr_factor, "camera-veiling-glare config final_lr_factor");
            write_little_endian(os, cfg.l1_weight, "camera-veiling-glare config l1_weight");
            write_little_endian(os, cfg.sparsity_tau, "camera-veiling-glare config sparsity_tau");
            write_little_endian(os, cfg.tv_weight, "camera-veiling-glare config tv_weight");
            write_little_endian(os, cfg.tv_eps, "camera-veiling-glare config tv_eps");
            write_little_endian(os, cfg.max_val, "camera-veiling-glare config max_val");
        }

        [[nodiscard]] CameraVeilingGlare::Config deserialize_glare_config(std::istream& is) {
            using config_serialization_detail::read_little_endian;
            const uint32_t schema_version =
                read_little_endian<uint32_t>(is, "camera-veiling-glare config schema");
            const uint32_t payload_bytes =
                read_little_endian<uint32_t>(is, "camera-veiling-glare config size");
            if (schema_version == 0) {
                config_serialization_detail::throw_config_data_loss(
                    "camera-veiling-glare config schema", "version must be positive");
            }
            if (payload_bytes < kGlareConfigSchemaV1Bytes ||
                payload_bytes > config_serialization_detail::MAX_CONFIG_PAYLOAD_BYTES) {
                config_serialization_detail::throw_config_data_loss(
                    "camera-veiling-glare config size", "payload size is out of bounds");
            }
            CameraVeilingGlare::Config cfg{};
            cfg.height = static_cast<int>(
                read_little_endian<int32_t>(is, "camera-veiling-glare config height"));
            cfg.width = static_cast<int>(
                read_little_endian<int32_t>(is, "camera-veiling-glare config width"));
            cfg.warmup_steps = static_cast<int>(
                read_little_endian<int32_t>(is, "camera-veiling-glare config warmup_steps"));
            cfg.lr = read_little_endian<double>(is, "camera-veiling-glare config lr");
            cfg.beta1 = read_little_endian<double>(is, "camera-veiling-glare config beta1");
            cfg.beta2 = read_little_endian<double>(is, "camera-veiling-glare config beta2");
            cfg.eps = read_little_endian<double>(is, "camera-veiling-glare config eps");
            cfg.final_lr_factor = read_little_endian<double>(is, "camera-veiling-glare config final_lr_factor");
            cfg.l1_weight = read_little_endian<float>(is, "camera-veiling-glare config l1_weight");
            cfg.sparsity_tau = read_little_endian<float>(is, "camera-veiling-glare config sparsity_tau");
            cfg.tv_weight = read_little_endian<float>(is, "camera-veiling-glare config tv_weight");
            cfg.tv_eps = read_little_endian<float>(is, "camera-veiling-glare config tv_eps");
            cfg.max_val = read_little_endian<float>(is, "camera-veiling-glare config max_val");
            config_serialization_detail::skip_bytes(
                is, payload_bytes - kGlareConfigSchemaV1Bytes, "camera-veiling-glare config");
            return cfg;
        }
    } // namespace

    CameraVeilingGlare::CameraVeilingGlare(const int num_cameras, const int total_steps, Config config)
        : num_cameras_(num_cameras),
          total_steps_(std::max(1, total_steps)),
          slice_elems_(3 * config.height * config.width),
          config_(config),
          cam_steps_(static_cast<size_t>(std::max(0, num_cameras)), 0) {
        assert(num_cameras > 0 && config_.height > 0 && config_.width > 0);
        const geosun::splat::core::TensorShape shape{
            static_cast<size_t>(num_cameras_),
            size_t{3},
            static_cast<size_t>(config_.height),
            static_cast<size_t>(config_.width)};
        grid_ = geosun::splat::core::Tensor::zeros(shape, geosun::splat::core::Device::CUDA, geosun::splat::core::DataType::Float32);
        grad_ = geosun::splat::core::Tensor::zeros(shape, geosun::splat::core::Device::CUDA, geosun::splat::core::DataType::Float32);
        exp_avg_ = geosun::splat::core::Tensor::zeros(shape, geosun::splat::core::Device::CUDA, geosun::splat::core::DataType::Float32);
        exp_avg_sq_ = geosun::splat::core::Tensor::zeros(shape, geosun::splat::core::Device::CUDA, geosun::splat::core::DataType::Float32);
        reg_loss_buf_ = geosun::splat::core::Tensor::zeros({1}, geosun::splat::core::Device::CUDA, geosun::splat::core::DataType::Float32);
    }

    std::unique_ptr<CameraVeilingGlare> CameraVeilingGlare::create_frozen(
        geosun::splat::core::Tensor grid_cpu_f32) {
        if (!grid_cpu_f32.is_valid() ||
            grid_cpu_f32.device() != geosun::splat::core::Device::CPU ||
            grid_cpu_f32.dtype() != geosun::splat::core::DataType::Float32 ||
            grid_cpu_f32.ndim() != 4) {
            throw std::invalid_argument(
                "CameraVeilingGlare::create_frozen: grid_cpu_f32 must be a 4D CPU Float32 tensor [N, 3, H, W]");
        }
        const auto& shape = grid_cpu_f32.shape();
        if (shape[0] == 0 || shape[0] > 65536u ||
            shape[1] != 3u ||
            shape[2] == 0 || shape[2] > 4096u ||
            shape[3] == 0 || shape[3] > 4096u) {
            throw std::invalid_argument("CameraVeilingGlare::create_frozen: invalid grid dimensions");
        }
        const uint64_t total_elems = uint64_t{3} * static_cast<uint64_t>(shape[0]) *
                                     static_cast<uint64_t>(shape[2]) * static_cast<uint64_t>(shape[3]);
        if (total_elems > geosun::splat::core::MAX_SERIALIZED_TENSOR_BYTES / sizeof(float) ||
            total_elems > static_cast<uint64_t>(std::numeric_limits<int>::max())) {
            throw std::invalid_argument("CameraVeilingGlare::create_frozen: tensor size out of bounds");
        }
        auto glare = std::make_unique<CameraVeilingGlare>();
        glare->frozen_ = true;
        glare->num_cameras_ = static_cast<int>(shape[0]);
        glare->total_steps_ = 1;
        glare->config_.height = static_cast<int>(shape[2]);
        glare->config_.width = static_cast<int>(shape[3]);
        glare->slice_elems_ = 3 * glare->config_.height * glare->config_.width;
        glare->grid_ = (grid_cpu_f32.is_contiguous() ? grid_cpu_f32 : grid_cpu_f32.contiguous()).cuda();
        return glare;
    }

    void CameraVeilingGlare::apply_to(const geosun::splat::core::Tensor& rgb_chw,
                                      geosun::splat::core::Tensor& out_chw,
                                      const int cam_slot) const {
        assert(rgb_chw.is_valid() && rgb_chw.ndim() == 3 && rgb_chw.shape()[0] == 3);
        const auto rgb_cont = rgb_chw.is_contiguous() ? rgb_chw : rgb_chw.contiguous();
        if (!out_chw.is_valid() ||
            out_chw.device() != geosun::splat::core::Device::CUDA ||
            out_chw.dtype() != geosun::splat::core::DataType::Float32 ||
            out_chw.shape() != rgb_cont.shape() ||
            !out_chw.is_contiguous()) {
            out_chw = geosun::splat::core::Tensor::empty(
                rgb_cont.shape(), geosun::splat::core::Device::CUDA, geosun::splat::core::DataType::Float32);
        }
        const cudaStream_t cur = geosun::splat::core::getCurrentCUDAStream();
        const cudaStream_t stream = cur ? cur : rgb_cont.stream();
        rgb_cont.sync_to_stream(stream);
        out_chw.sync_to_stream(stream);
        if (cam_slot < 0 || cam_slot >= num_cameras_) {
            if (out_chw.data_ptr() != rgb_cont.data_ptr()) {
                LFS_CUDA_CHECK(cudaMemcpyAsync(
                    out_chw.data_ptr(), rgb_cont.data_ptr(), rgb_cont.bytes(),
                    cudaMemcpyDeviceToDevice, stream));
            }
            out_chw.set_stream(stream);
            return;
        }
        const int h = static_cast<int>(rgb_cont.shape()[1]);
        const int w = static_cast<int>(rgb_cont.shape()[2]);
        const float* grid_ptr = grid_.ptr<float>() + static_cast<size_t>(cam_slot) * slice_elems_;
        kernels::launch_veiling_glare_forward_to_chw(
            grid_ptr, rgb_cont.ptr<float>(), out_chw.ptr<float>(), config_.height, config_.width, h, w, stream);
        out_chw.set_stream(stream);
    }

    void CameraVeilingGlare::apply_in_place(geosun::splat::core::Tensor& rgb_chw, const int cam_slot) const {
        if (cam_slot < 0 || cam_slot >= num_cameras_)
            return;
        assert(rgb_chw.is_valid() && rgb_chw.ndim() == 3 && rgb_chw.shape()[0] == 3);
        const int h = static_cast<int>(rgb_chw.shape()[1]);
        const int w = static_cast<int>(rgb_chw.shape()[2]);
        const cudaStream_t stream = rgb_chw.stream();
        const float* grid_ptr = grid_.ptr<float>() + static_cast<size_t>(cam_slot) * slice_elems_;
        kernels::launch_veiling_glare_forward_chw(
            grid_ptr, rgb_chw.ptr<float>(), config_.height, config_.width, h, w, stream);
    }

    void CameraVeilingGlare::subtract_in_place(geosun::splat::core::Tensor& rgb_chw, const int cam_slot) const {
        if (cam_slot < 0 || cam_slot >= num_cameras_)
            return;
        assert(rgb_chw.is_valid() && rgb_chw.ndim() == 3 && rgb_chw.shape()[0] == 3 &&
               rgb_chw.is_contiguous() &&
               rgb_chw.device() == geosun::splat::core::Device::CUDA &&
               rgb_chw.dtype() == geosun::splat::core::DataType::Float32);
        const int h = static_cast<int>(rgb_chw.shape()[1]);
        const int w = static_cast<int>(rgb_chw.shape()[2]);
        const cudaStream_t cur = geosun::splat::core::getCurrentCUDAStream();
        const cudaStream_t stream = cur ? cur : rgb_chw.stream();
        rgb_chw.sync_to_stream(stream);
        grid_.sync_to_stream(stream);
        const float* grid_ptr = grid_.ptr<float>() + static_cast<size_t>(cam_slot) * slice_elems_;
        kernels::launch_veiling_glare_subtract_chw(
            grid_ptr, rgb_chw.ptr<float>(), config_.height, config_.width, h, w, stream);
        rgb_chw.set_stream(stream);
    }

    void CameraVeilingGlare::backward(const geosun::splat::core::Tensor& grad_rgb_chw, const int cam_slot) {
        if (frozen_) {
            throw std::logic_error("CameraVeilingGlare::backward: cannot accumulate gradients on frozen glare field");
        }
        if (cam_slot < 0 || cam_slot >= num_cameras_)
            return;
        assert(grad_rgb_chw.is_valid() && grad_rgb_chw.ndim() == 3 && grad_rgb_chw.shape()[0] == 3);
        const int h = static_cast<int>(grad_rgb_chw.shape()[1]);
        const int w = static_cast<int>(grad_rgb_chw.shape()[2]);
        const cudaStream_t stream = grad_rgb_chw.stream();
        float* grad_ptr = grad_.ptr<float>() + static_cast<size_t>(cam_slot) * slice_elems_;
        kernels::launch_veiling_glare_backward_chw(
            grad_rgb_chw.ptr<float>(), grad_ptr, config_.height, config_.width, h, w, stream);
    }

    geosun::splat::core::Tensor CameraVeilingGlare::step_camera(const int cam_slot) {
        if (frozen_) {
            throw std::logic_error("CameraVeilingGlare::step_camera: cannot mutate frozen glare field");
        }
        if (cam_slot < 0 || cam_slot >= num_cameras_)
            return geosun::splat::core::Tensor::zeros({1}, geosun::splat::core::Device::CUDA, geosun::splat::core::DataType::Float32);

        const cudaStream_t stream = geosun::splat::core::getCurrentCUDAStream();
        const size_t offset = static_cast<size_t>(cam_slot) * slice_elems_;
        float* grid_ptr = grid_.ptr<float>() + offset;
        float* grad_ptr = grad_.ptr<float>() + offset;
        float* m_ptr = exp_avg_.ptr<float>() + offset;
        float* v_ptr = exp_avg_sq_.ptr<float>() + offset;
        reg_loss_buf_.set_stream(stream);

        kernels::launch_veiling_glare_reg_forward_backward(
            grid_ptr,
            grad_ptr,
            reg_loss_buf_.ptr<float>(),
            config_.height,
            config_.width,
            config_.l1_weight,
            config_.sparsity_tau,
            config_.tv_weight,
            config_.tv_eps,
            stream);

        const int step = ++cam_steps_[static_cast<size_t>(cam_slot)];
        const int steps_per_cam = std::max(1, total_steps_ / std::max(1, num_cameras_));
        const int warmup = std::min(config_.warmup_steps, std::max(0, steps_per_cam / 5));
        float lr_now = static_cast<float>(config_.lr);
        if (warmup > 0 && step <= warmup) {
            lr_now = static_cast<float>(
                config_.lr * (static_cast<double>(step) / static_cast<double>(warmup)));
        } else {
            const int decay_steps = std::max(1, steps_per_cam - warmup);
            const double progress = std::clamp(
                static_cast<double>(step - warmup - 1) / static_cast<double>(decay_steps), 0.0, 1.0);
            lr_now = static_cast<float>(config_.lr * std::pow(config_.final_lr_factor, progress));
        }
        const float bc1_inv = 1.0f / static_cast<float>(1.0 - std::pow(config_.beta1, static_cast<double>(step)));
        const float bc2_inv = 1.0f / static_cast<float>(1.0 - std::pow(config_.beta2, static_cast<double>(step)));

        kernels::launch_veiling_glare_adam_step(
            grid_ptr,
            grad_ptr,
            m_ptr,
            v_ptr,
            slice_elems_,
            lr_now,
            static_cast<float>(config_.beta1),
            static_cast<float>(config_.beta2),
            static_cast<float>(config_.eps),
            bc1_inv,
            bc2_inv,
            config_.max_val,
            stream);

        return reg_loss_buf_;
    }

    void CameraVeilingGlare::zero_grad() {
        if (frozen_) {
            return;
        }
        if (grad_.is_valid())
            grad_.zero_();
    }

    void CameraVeilingGlare::log_eval_diagnostics() const {
        if (!grid_.is_valid() || num_cameras_ <= 0)
            return;
        const auto cpu = grid_.cpu().contiguous();
        const float* ptr = cpu.ptr<float>();
        const int plane = config_.height * config_.width;

        std::vector<float> all_vals;
        all_vals.reserve(static_cast<size_t>(num_cameras_) * slice_elems_);
        double all_sum = 0.0;
        size_t all_active = 0;

        for (int cam = 0; cam < num_cameras_; ++cam) {
            const float* cam_ptr = ptr + static_cast<size_t>(cam) * slice_elems_;
            double cam_sum = 0.0;
            size_t cam_active = 0;
            float cam_max = 0.0f;
            float chan_max[3] = {0.0f, 0.0f, 0.0f};
            for (int c = 0; c < 3; ++c) {
                for (int p = 0; p < plane; ++p) {
                    const float v = cam_ptr[c * plane + p];
                    all_vals.push_back(v);
                    cam_sum += static_cast<double>(v);
                    all_sum += static_cast<double>(v);
                    if (v > 1.0e-3f) {
                        ++cam_active;
                        ++all_active;
                    }
                    cam_max = std::max(cam_max, v);
                    chan_max[c] = std::max(chan_max[c], v);
                }
            }
            const double cam_frac = 100.0 * static_cast<double>(cam_active) / static_cast<double>(slice_elems_);
            const double cam_mean = cam_sum / static_cast<double>(slice_elems_);
            LOG_INFO("CameraVeilingGlare slot {}: active={:.1f}% (>1e-3), mean={:.4f}, max={:.4f} (RGB max=({:.3f},{:.3f},{:.3f}))",
                     cam, cam_frac, cam_mean, cam_max, chan_max[0], chan_max[1], chan_max[2]);
        }

        if (!all_vals.empty()) {
            std::sort(all_vals.begin(), all_vals.end());
            const size_t n = all_vals.size();
            const float p95 = all_vals[static_cast<size_t>(0.95 * static_cast<double>(n - 1))];
            const float mx = all_vals.back();
            const double frac = 100.0 * static_cast<double>(all_active) / static_cast<double>(n);
            const double mean = all_sum / static_cast<double>(n);
            LOG_INFO("CameraVeilingGlare summary (n={}): active={:.1f}%, mean={:.4f}, p95={:.4f}, max={:.4f}",
                     n, frac, mean, p95, mx);
        }
    }

    void CameraVeilingGlare::serialize(std::ostream& os) const {
        if (frozen_) {
            throw std::logic_error("CameraVeilingGlare::serialize: frozen glare field has no checkpoint optimizer state");
        }
        using config_serialization_detail::write_little_endian;
        write_little_endian(os, kGlareCheckpointMagic, "camera-veiling-glare magic");
        write_little_endian(os, kGlareCheckpointVersion, "camera-veiling-glare version");
        write_little_endian(os, static_cast<int32_t>(num_cameras_), "camera-veiling-glare num_cameras");
        write_little_endian(os, static_cast<int32_t>(total_steps_), "camera-veiling-glare total_steps");
        serialize_glare_config(os, config_);

        assert(cam_steps_.size() == static_cast<size_t>(num_cameras_));
        for (int cam = 0; cam < num_cameras_; ++cam) {
            write_little_endian(
                os, static_cast<int32_t>(cam_steps_[static_cast<size_t>(cam)]), "camera-veiling-glare cam_step");
        }
        os << grid_.cpu() << exp_avg_.cpu() << exp_avg_sq_.cpu();
    }

    void CameraVeilingGlare::deserialize(std::istream& is) {
        if (frozen_) {
            throw std::logic_error("CameraVeilingGlare::deserialize: cannot overwrite frozen glare field");
        }
        using config_serialization_detail::read_little_endian;
        const uint32_t magic = read_little_endian<uint32_t>(is, "camera-veiling-glare magic");
        const uint32_t version = read_little_endian<uint32_t>(is, "camera-veiling-glare version");
        if (magic != kGlareCheckpointMagic) {
            throw std::runtime_error("Invalid CameraVeilingGlare checkpoint");
        }
        if (version < kGlareCheckpointMinVersion || version > kGlareCheckpointVersion) {
            config_serialization_detail::throw_unsupported_component_version(
                "CameraVeilingGlare", version, kGlareCheckpointMinVersion, kGlareCheckpointVersion);
        }

        const int num_cameras = static_cast<int>(
            read_little_endian<int32_t>(is, "camera-veiling-glare num_cameras"));
        const int total_steps = static_cast<int>(
            read_little_endian<int32_t>(is, "camera-veiling-glare total_steps"));
        const Config cfg = deserialize_glare_config(is);

        if (num_cameras <= 0 || num_cameras > 65536 || total_steps <= 0 ||
            cfg.height <= 0 || cfg.height > 4096 || cfg.width <= 0 || cfg.width > 4096 ||
            cfg.warmup_steps < 0 ||
            !std::isfinite(cfg.lr) || cfg.lr < 0.0 ||
            !std::isfinite(cfg.beta1) || cfg.beta1 < 0.0 || cfg.beta1 >= 1.0 ||
            !std::isfinite(cfg.beta2) || cfg.beta2 < 0.0 || cfg.beta2 >= 1.0 ||
            !std::isfinite(cfg.eps) || cfg.eps <= 0.0 ||
            !std::isfinite(cfg.final_lr_factor) || cfg.final_lr_factor <= 0.0 ||
            !std::isfinite(cfg.l1_weight) || cfg.l1_weight < 0.0f ||
            !std::isfinite(cfg.sparsity_tau) || cfg.sparsity_tau <= 0.0f ||
            !std::isfinite(cfg.tv_weight) || cfg.tv_weight < 0.0f ||
            !std::isfinite(cfg.tv_eps) || cfg.tv_eps <= 0.0f ||
            !std::isfinite(cfg.max_val) || cfg.max_val <= 0.0f) {
            throw std::runtime_error("Invalid CameraVeilingGlare checkpoint state");
        }

        std::vector<int> cam_steps(static_cast<size_t>(num_cameras), 0);
        for (int cam = 0; cam < num_cameras; ++cam) {
            const int s = static_cast<int>(
                read_little_endian<int32_t>(is, "camera-veiling-glare cam_step"));
            if (s < 0) {
                throw std::runtime_error("Invalid CameraVeilingGlare checkpoint cam_step");
            }
            cam_steps[static_cast<size_t>(cam)] = s;
        }

        const uint64_t total_elems = uint64_t{3} * static_cast<uint64_t>(num_cameras) *
                                     static_cast<uint64_t>(cfg.height) * static_cast<uint64_t>(cfg.width);
        if (total_elems > geosun::splat::core::MAX_SERIALIZED_TENSOR_BYTES / sizeof(float) ||
            total_elems > static_cast<uint64_t>(std::numeric_limits<int>::max())) {
            throw std::runtime_error("Invalid CameraVeilingGlare checkpoint: tensor size out of bounds");
        }

        geosun::splat::core::Tensor grid, exp_avg, exp_avg_sq;
        is >> grid >> exp_avg >> exp_avg_sq;

        const geosun::splat::core::TensorShape expected_shape{
            static_cast<size_t>(num_cameras),
            size_t{3},
            static_cast<size_t>(cfg.height),
            static_cast<size_t>(cfg.width)};
        if (grid.dtype() != geosun::splat::core::DataType::Float32 || grid.shape() != expected_shape ||
            exp_avg.dtype() != geosun::splat::core::DataType::Float32 || exp_avg.shape() != expected_shape ||
            exp_avg_sq.dtype() != geosun::splat::core::DataType::Float32 || exp_avg_sq.shape() != expected_shape) {
            throw std::runtime_error("Invalid CameraVeilingGlare checkpoint tensor schema");
        }

        auto grid_cuda = grid.cuda();
        auto exp_avg_cuda = exp_avg.cuda();
        auto exp_avg_sq_cuda = exp_avg_sq.cuda();
        auto grad_cuda = geosun::splat::core::Tensor::zeros(
            expected_shape, geosun::splat::core::Device::CUDA, geosun::splat::core::DataType::Float32);
        auto reg_loss_cuda = geosun::splat::core::Tensor::zeros(
            {1}, geosun::splat::core::Device::CUDA, geosun::splat::core::DataType::Float32);

        num_cameras_ = num_cameras;
        total_steps_ = total_steps;
        slice_elems_ = 3 * cfg.height * cfg.width;
        config_ = cfg;
        grid_ = std::move(grid_cuda);
        grad_ = std::move(grad_cuda);
        exp_avg_ = std::move(exp_avg_cuda);
        exp_avg_sq_ = std::move(exp_avg_sq_cuda);
        reg_loss_buf_ = std::move(reg_loss_cuda);
        cam_steps_ = std::move(cam_steps);
    }

    geosun::splat::core::Tensor& CameraVeilingGlare::grad() {
        if (frozen_) {
            throw std::logic_error("CameraVeilingGlare::grad: frozen glare field has no mutable gradient buffer");
        }
        return grad_;
    }

    void CameraVeilingGlare::adopt_checkpoint_state(CameraVeilingGlare& loaded) {
        if (frozen_ || loaded.frozen_) {
            throw std::logic_error(
                "CameraVeilingGlare::adopt_checkpoint_state: cannot adopt into or from frozen glare field");
        }
        std::swap(num_cameras_, loaded.num_cameras_);
        std::swap(total_steps_, loaded.total_steps_);
        std::swap(slice_elems_, loaded.slice_elems_);
        std::swap(config_, loaded.config_);
        std::swap(grid_, loaded.grid_);
        std::swap(grad_, loaded.grad_);
        std::swap(exp_avg_, loaded.exp_avg_);
        std::swap(exp_avg_sq_, loaded.exp_avg_sq_);
        std::swap(reg_loss_buf_, loaded.reg_loss_buf_);
        std::swap(cam_steps_, loaded.cam_steps_);
    }

    void CameraVeilingGlare::reset() {
        if (frozen_) {
            throw std::logic_error("CameraVeilingGlare::reset: cannot reset frozen glare field");
        }
        if (grid_.is_valid())
            grid_.zero_();
        if (grad_.is_valid())
            grad_.zero_();
        if (exp_avg_.is_valid())
            exp_avg_.zero_();
        if (exp_avg_sq_.is_valid())
            exp_avg_sq_.zero_();
        if (reg_loss_buf_.is_valid())
            reg_loss_buf_.zero_();
        std::fill(cam_steps_.begin(), cam_steps_.end(), 0);
    }

} // namespace geosun::splat::training
