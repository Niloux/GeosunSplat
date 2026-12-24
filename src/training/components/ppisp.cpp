/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "ppisp.hpp"
#include "config_serialization.hpp"
#include "core/cuda_error.hpp"
#include "core/logger.hpp"
#include "core/tensor/internal/cuda_stream_context.hpp"
#include "core/tensor/internal/tensor_serialization.hpp"
#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <format>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>

namespace geosun::splat::training {

    namespace {
        constexpr uint32_t CHECKPOINT_MAGIC = 0x4C465050; // "LFPP"
        constexpr uint32_t CHECKPOINT_MIN_VERSION = 5;
        constexpr uint32_t CHECKPOINT_VERSION = 5;
        constexpr uint32_t CONFIG_SCHEMA_VERSION = 6;
        constexpr uint32_t CONFIG_SCHEMA_V1_BYTES = 76;
        constexpr uint32_t CONFIG_SCHEMA_V2_BYTES = 80;
        constexpr uint32_t CONFIG_SCHEMA_V3_BYTES = 92;
        constexpr uint32_t CONFIG_SCHEMA_V4_BYTES = 96;
        constexpr uint32_t CONFIG_SCHEMA_V5_BYTES = 100;
        constexpr uint32_t CONFIG_SCHEMA_V6_BYTES = 104;

        void serialize_config(std::ostream& os, const PPISP::Config& config) {
            using config_serialization_detail::write_little_endian;

            // Schema v1 is append-only. Bump the schema version and append fields;
            // payload size lets older readers skip the suffix and retain defaults.
            write_little_endian(os, CONFIG_SCHEMA_VERSION, "PPISP config schema");
            write_little_endian(os, CONFIG_SCHEMA_V6_BYTES, "PPISP config size");
            write_little_endian(os, config.lr, "PPISP config lr");
            write_little_endian(os, config.beta1, "PPISP config beta1");
            write_little_endian(os, config.beta2, "PPISP config beta2");
            write_little_endian(os, config.eps, "PPISP config eps");
            write_little_endian(os, static_cast<int32_t>(config.warmup_steps), "PPISP config warmup_steps");
            write_little_endian(os, config.warmup_start_factor, "PPISP config warmup_start_factor");
            write_little_endian(os, config.final_lr_factor, "PPISP config final_lr_factor");
            write_little_endian(os, config.exposure_mean, "PPISP config exposure_mean");
            write_little_endian(os, config.vig_center, "PPISP config vig_center");
            write_little_endian(os, config.vig_channel, "PPISP config vig_channel");
            write_little_endian(os, config.vig_non_pos, "PPISP config vig_non_pos");
            write_little_endian(os, config.color_mean, "PPISP config color_mean");
            write_little_endian(os, config.crf_channel, "PPISP config crf_channel");
            // Reserved legacy slot formerly holding train_crf (removed).
            write_little_endian(os, int32_t{0}, "PPISP config reserved_train_crf");
            write_little_endian(os, config.vig_alpha_l2, "PPISP config vig_alpha_l2");
            write_little_endian(os, 0.0f, "PPISP config reserved");
            write_little_endian(os, config.color_l2, "PPISP config color_l2");
            // Reserved legacy slots formerly holding train_vignetting and use_adagrad (removed).
            write_little_endian(os, int32_t{0}, "PPISP config reserved_train_vignetting");
            write_little_endian(os, int32_t{0}, "PPISP config reserved_use_adagrad");
            write_little_endian(os, static_cast<int32_t>(config.direct_frame_lr ? 1 : 0),
                                "PPISP config direct_frame_lr");
        }

        [[nodiscard]] PPISP::Config deserialize_config(std::istream& is) {
            using config_serialization_detail::read_little_endian;

            const uint32_t schema_version = read_little_endian<uint32_t>(is, "PPISP config schema");
            const uint32_t payload_bytes = read_little_endian<uint32_t>(is, "PPISP config size");
            if (schema_version == 0) {
                config_serialization_detail::throw_config_data_loss(
                    "PPISP config schema", "version must be positive");
            }
            if (payload_bytes < CONFIG_SCHEMA_V1_BYTES ||
                payload_bytes > config_serialization_detail::MAX_CONFIG_PAYLOAD_BYTES) {
                config_serialization_detail::throw_config_data_loss(
                    "PPISP config size", "payload size is out of bounds");
            }

            PPISP::Config config{};
            config.lr = read_little_endian<double>(is, "PPISP config lr");
            config.beta1 = read_little_endian<double>(is, "PPISP config beta1");
            config.beta2 = read_little_endian<double>(is, "PPISP config beta2");
            config.eps = read_little_endian<double>(is, "PPISP config eps");
            config.warmup_steps = read_little_endian<int32_t>(is, "PPISP config warmup_steps");
            config.warmup_start_factor =
                read_little_endian<double>(is, "PPISP config warmup_start_factor");
            config.final_lr_factor = read_little_endian<double>(is, "PPISP config final_lr_factor");
            config.exposure_mean = read_little_endian<float>(is, "PPISP config exposure_mean");
            config.vig_center = read_little_endian<float>(is, "PPISP config vig_center");
            config.vig_channel = read_little_endian<float>(is, "PPISP config vig_channel");
            config.vig_non_pos = read_little_endian<float>(is, "PPISP config vig_non_pos");
            config.color_mean = read_little_endian<float>(is, "PPISP config color_mean");
            config.crf_channel = read_little_endian<float>(is, "PPISP config crf_channel");
            uint32_t consumed = CONFIG_SCHEMA_V1_BYTES;
            if (payload_bytes >= CONFIG_SCHEMA_V2_BYTES) {
                const int32_t train_crf = read_little_endian<int32_t>(is, "PPISP config train_crf");
                if (train_crf != 0) {
                    config_serialization_detail::throw_config_data_loss(
                        "PPISP config train_crf", "trainable CRF PPISP checkpoints are no longer supported");
                }
                consumed = CONFIG_SCHEMA_V2_BYTES;
            }
            if (payload_bytes >= CONFIG_SCHEMA_V3_BYTES) {
                config.vig_alpha_l2 = read_little_endian<float>(is, "PPISP config vig_alpha_l2");
                (void)read_little_endian<float>(is, "PPISP config reserved");
                config.color_l2 = read_little_endian<float>(is, "PPISP config color_l2");
                consumed = CONFIG_SCHEMA_V3_BYTES;
            }
            if (payload_bytes >= CONFIG_SCHEMA_V4_BYTES) {
                const int32_t train_vignetting =
                    read_little_endian<int32_t>(is, "PPISP config train_vignetting");
                if (train_vignetting != 0) {
                    config_serialization_detail::throw_config_data_loss(
                        "PPISP config train_vignetting",
                        "trainable vignetting PPISP checkpoints are no longer supported");
                }
                consumed = CONFIG_SCHEMA_V4_BYTES;
            }
            if (payload_bytes >= CONFIG_SCHEMA_V5_BYTES) {
                const int32_t use_adagrad =
                    read_little_endian<int32_t>(is, "PPISP config use_adagrad");
                if (use_adagrad != 0) {
                    config_serialization_detail::throw_config_data_loss(
                        "PPISP config use_adagrad", "AdaGrad PPISP checkpoints are no longer supported");
                }
                consumed = CONFIG_SCHEMA_V5_BYTES;
            }
            if (payload_bytes >= CONFIG_SCHEMA_V6_BYTES) {
                const int32_t direct_frame_lr =
                    read_little_endian<int32_t>(is, "PPISP config direct_frame_lr");
                config.direct_frame_lr = direct_frame_lr != 0;
                consumed = CONFIG_SCHEMA_V6_BYTES;
            }
            config_serialization_detail::skip_bytes(
                is, payload_bytes - consumed, "PPISP config");
            return config;
        }

        void serialize_int_map(std::ostream& os, const std::unordered_map<int, int>& m) {
            const auto size = static_cast<uint32_t>(m.size());
            os.write(reinterpret_cast<const char*>(&size), sizeof(size));
            for (const auto& [k, v] : m) {
                os.write(reinterpret_cast<const char*>(&k), sizeof(k));
                os.write(reinterpret_cast<const char*>(&v), sizeof(v));
            }
        }

        std::unordered_map<int, int> deserialize_int_map(
            std::istream& is,
            const uint32_t max_size,
            const std::string_view name) {
            uint32_t size = 0;
            geosun::splat::core::serialization_detail::read_exact(is, &size, sizeof(size), name);
            if (size > max_size)
                throw std::runtime_error("Invalid PPISP checkpoint: map exceeds entry budget");
            std::unordered_map<int, int> result;
            result.reserve(size);
            for (uint32_t i = 0; i < size; ++i) {
                int key = 0, value = 0;
                geosun::splat::core::serialization_detail::read_exact(is, &key, sizeof(key), name);
                geosun::splat::core::serialization_detail::read_exact(is, &value, sizeof(value), name);
                if (!result.emplace(key, value).second)
                    throw std::runtime_error("Invalid PPISP checkpoint: duplicate map key");
            }
            return result;
        }
    } // namespace

    PPISP::PPISP(int total_iterations, Config config)
        : config_(config),
          current_lr_(config.warmup_steps > 0
                          ? config.lr * config.warmup_start_factor
                          : config.lr),
          initial_lr_(config.lr),
          total_iterations_(total_iterations) {
    }

    void PPISP::register_frame(int uid, int camera_id) {
        assert(!finalized_ && "Cannot register frames after finalize()");
        assert(!is_known_frame(uid) && "Duplicate frame UID");

        if (!is_known_camera(camera_id)) {
            camera_id_to_idx_[camera_id] = static_cast<int>(camera_id_to_idx_.size());
        }
        uid_to_frame_idx_[uid] = static_cast<int>(uid_to_frame_idx_.size());
        uid_to_camera_id_[uid] = camera_id;
    }

    void PPISP::finalize() {
        assert(!finalized_ && "Already finalized");
        assert(!uid_to_frame_idx_.empty() && "No frames registered");
        assert(!camera_id_to_idx_.empty() && "No cameras registered");

        num_cameras_ = static_cast<int>(camera_id_to_idx_.size());
        num_frames_ = static_cast<int>(uid_to_frame_idx_.size());

        allocate_tensors();
        finalized_ = true;

        LOG_DEBUG("PPISP: {} cameras, {} frames, lr={:.2e}", num_cameras_, num_frames_, config_.lr);
    }

    bool PPISP::is_known_frame(int uid) const { return uid_to_frame_idx_.find(uid) != uid_to_frame_idx_.end(); }

    bool PPISP::rename_frames(const std::unordered_map<int, int>& renamed) {
        std::unordered_map<int, int> frames, cameras;
        for (const auto& [uid, frame] : uid_to_frame_idx_) {
            const auto it = renamed.find(uid);
            const int id = it == renamed.end() ? uid : it->second;
            if (!frames.emplace(id, frame).second)
                return false;
            cameras.emplace(id, uid_to_camera_id_.at(uid));
        }
        uid_to_frame_idx_ = std::move(frames);
        uid_to_camera_id_ = std::move(cameras);
        return true;
    }

    bool PPISP::is_known_camera(int camera_id) const {
        return camera_id_to_idx_.find(camera_id) != camera_id_to_idx_.end();
    }

    int PPISP::camera_for_frame(int uid) const {
        auto it = uid_to_camera_id_.find(uid);
        assert(it != uid_to_camera_id_.end() && "Unknown frame UID");
        return it->second;
    }

    int PPISP::camera_index(int camera_id) const { return translate_camera(camera_id); }

    int PPISP::translate_camera(int camera_id) const {
        auto it = camera_id_to_idx_.find(camera_id);
        assert(it != camera_id_to_idx_.end() && "Unknown camera_id");
        return it->second;
    }

    int PPISP::translate_frame(int uid) const {
        auto it = uid_to_frame_idx_.find(uid);
        assert(it != uid_to_frame_idx_.end() && "Unknown frame UID");
        return it->second;
    }

    void PPISP::allocate_tensors() {
        assert(num_cameras_ > 0 && "num_cameras must be positive");
        assert(num_frames_ > 0 && "num_frames must be positive");

        // Allocate exposure params [num_frames]
        exposure_params_ = geosun::splat::core::Tensor::zeros({static_cast<size_t>(num_frames_)}, geosun::splat::core::Device::CUDA);
        exposure_exp_avg_ = geosun::splat::core::Tensor::zeros({static_cast<size_t>(num_frames_)}, geosun::splat::core::Device::CUDA);
        exposure_exp_avg_sq_ = geosun::splat::core::Tensor::zeros({static_cast<size_t>(num_frames_)}, geosun::splat::core::Device::CUDA);
        exposure_grad_ = geosun::splat::core::Tensor::zeros({static_cast<size_t>(num_frames_)}, geosun::splat::core::Device::CUDA);

        // Allocate vignetting params [num_cameras * 3 * 5]
        size_t vig_size = static_cast<size_t>(num_cameras_) * 3 * 5;
        vignetting_params_ = geosun::splat::core::Tensor::zeros({vig_size}, geosun::splat::core::Device::CUDA);
        vignetting_exp_avg_ = geosun::splat::core::Tensor::zeros({vig_size}, geosun::splat::core::Device::CUDA);
        vignetting_exp_avg_sq_ = geosun::splat::core::Tensor::zeros({vig_size}, geosun::splat::core::Device::CUDA);
        vignetting_grad_ = geosun::splat::core::Tensor::zeros({vig_size}, geosun::splat::core::Device::CUDA);

        // Allocate color params [num_frames * 8]
        size_t color_size = static_cast<size_t>(num_frames_) * 8;
        color_params_ = geosun::splat::core::Tensor::zeros({color_size}, geosun::splat::core::Device::CUDA);
        color_exp_avg_ = geosun::splat::core::Tensor::zeros({color_size}, geosun::splat::core::Device::CUDA);
        color_exp_avg_sq_ = geosun::splat::core::Tensor::zeros({color_size}, geosun::splat::core::Device::CUDA);
        color_grad_ = geosun::splat::core::Tensor::zeros({color_size}, geosun::splat::core::Device::CUDA);

        // Allocate CRF params [num_cameras * 3 * 4]
        size_t crf_size = static_cast<size_t>(num_cameras_) * 3 * 4;
        crf_params_ = geosun::splat::core::Tensor::zeros({crf_size}, geosun::splat::core::Device::CUDA);
        crf_exp_avg_ = geosun::splat::core::Tensor::zeros({crf_size}, geosun::splat::core::Device::CUDA);
        crf_exp_avg_sq_ = geosun::splat::core::Tensor::zeros({crf_size}, geosun::splat::core::Device::CUDA);
        crf_grad_ = geosun::splat::core::Tensor::zeros({crf_size}, geosun::splat::core::Device::CUDA);

        override_exposure_ = geosun::splat::core::Tensor::zeros({1}, geosun::splat::core::Device::CUDA);
        override_color_ = geosun::splat::core::Tensor::zeros({8}, geosun::splat::core::Device::CUDA);
        vig_reg_loss_ = geosun::splat::core::Tensor::zeros({1}, geosun::splat::core::Device::CUDA);

        // Scratch buffers for backward_with_controller_params
        ctrl_bwd_exposure_ = geosun::splat::core::Tensor::zeros({1}, geosun::splat::core::Device::CUDA);
        ctrl_bwd_color_ = geosun::splat::core::Tensor::zeros({8}, geosun::splat::core::Device::CUDA);
        ctrl_bwd_vignetting_ = geosun::splat::core::Tensor::zeros({vig_size}, geosun::splat::core::Device::CUDA);
        ctrl_bwd_output_ = geosun::splat::core::Tensor::empty({9}, geosun::splat::core::Device::CUDA);

        kernels::launch_ppisp_init_identity(exposure_params_.ptr<float>(), vignetting_params_.ptr<float>(),
                                            color_params_.ptr<float>(), crf_params_.ptr<float>(), num_cameras_,
                                            num_frames_, geosun::splat::core::getCurrentCUDAStream());
        frame_steps_.assign(static_cast<size_t>(num_frames_), 0);

        init_color_pinv_block_diag();
    }

    void PPISP::init_color_pinv_block_diag() {
        // ZCA pinv block-diagonal matrix for color mean regularization
        // 8x8 block-diagonal: [Blue 2x2, Red 2x2, Green 2x2, Neutral 2x2]
        // From Python: _COLOR_PINV_BLOCK_DIAG
        // clang-format off
        color_pinv_block_diag_ = geosun::splat::core::Tensor::from_vector({
            // Blue block
            0.0480542f, -0.0043631f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
            -0.0043631f, 0.0481283f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f,
            // Red block
            0.0f, 0.0f, 0.0580570f, -0.0179872f, 0.0f, 0.0f, 0.0f, 0.0f,
            0.0f, 0.0f, -0.0179872f, 0.0431061f, 0.0f, 0.0f, 0.0f, 0.0f,
            // Green block
            0.0f, 0.0f, 0.0f, 0.0f, 0.0433336f, -0.0180537f, 0.0f, 0.0f,
            0.0f, 0.0f, 0.0f, 0.0f, -0.0180537f, 0.0580500f, 0.0f, 0.0f,
            // Neutral block
            0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0128369f, -0.0034654f,
            0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, -0.0034654f, 0.0128158f,
        }, {8, 8}, geosun::splat::core::Device::CUDA);
        // clang-format on
    }

    geosun::splat::core::Tensor PPISP::apply_forward(const geosun::splat::core::Tensor& rgb, int camera_idx, int frame_idx,
                                           const float* exposure, const float* color, int num_frames,
                                           const PPISPRegion& region, bool clamp_without_crf) {
        const auto& shape = rgb.shape();
        assert(shape.rank() == 3 && shape[0] == 3 && "Expected CHW layout with 3 channels");

        const int h = static_cast<int>(shape[1]);
        const int w = static_cast<int>(shape[2]);
        const int full_h = region.full_height > 0 ? region.full_height : h;
        assert(region.y_offset >= 0 && region.y_offset + h <= full_h && "PPISP region out of bounds");

        auto output = geosun::splat::core::Tensor::empty({3, shape[1], shape[2]}, geosun::splat::core::Device::CUDA);

        kernels::launch_ppisp_forward_chw_region(exposure, vignetting_params_.ptr<float>(), color,
                                                 crf_params_.ptr<float>(), rgb.ptr<float>(), output.ptr<float>(), h, w,
                                                 region.y_offset, full_h, num_cameras_, num_frames, camera_idx,
                                                 frame_idx, geosun::splat::core::getCurrentCUDAStream(), false,
                                                 clamp_without_crf);

        return output;
    }

    geosun::splat::core::Tensor PPISP::apply(const geosun::splat::core::Tensor& rgb, int camera_id, int uid, const PPISPRegion& region,
                                   bool clamp_without_crf) {
        assert(finalized_ && "Must call finalize() before apply()");
        const int camera_idx = translate_camera(camera_id);
        const int frame_idx = translate_frame(uid);
        return apply_forward(rgb, camera_idx, frame_idx, exposure_params_.ptr<float>(), color_params_.ptr<float>(),
                             num_frames_, region, clamp_without_crf);
    }

    void PPISP::apply_to(const geosun::splat::core::Tensor& rgb, geosun::splat::core::Tensor& output,
                         int camera_id, int uid, const PPISPRegion& region, bool clamp_without_crf) {
        if (!finalized_) {
            throw std::logic_error("PPISP::apply_to: must call finalize() first");
        }
        if (!rgb.is_valid() || rgb.device() != geosun::splat::core::Device::CUDA ||
            rgb.dtype() != geosun::splat::core::DataType::Float32 ||
            rgb.shape().rank() != 3 || rgb.shape()[0] != 3) {
            throw std::invalid_argument("PPISP::apply_to: expected CUDA Float32 [3, H, W] input");
        }
        const auto& shape = rgb.shape();
        const int h = static_cast<int>(shape[1]);
        const int w = static_cast<int>(shape[2]);
        const int full_h = region.full_height > 0 ? region.full_height : h;
        if (h <= 0 || w <= 0 || region.y_offset < 0 || region.y_offset + h > full_h) {
            throw std::invalid_argument("PPISP::apply_to: invalid image dimensions or PPISP region bounds");
        }
        const auto rgb_contig = rgb.is_contiguous() ? rgb : rgb.contiguous();
        const geosun::splat::core::TensorShape out_shape{3, shape[1], shape[2]};
        if (!output.is_valid() ||
            output.device() != geosun::splat::core::Device::CUDA ||
            output.dtype() != geosun::splat::core::DataType::Float32 ||
            output.shape() != out_shape ||
            !output.is_contiguous()) {
            output = geosun::splat::core::Tensor::empty(
                out_shape, geosun::splat::core::Device::CUDA, geosun::splat::core::DataType::Float32);
        }
        if (output.data_ptr() == rgb_contig.data_ptr()) {
            throw std::invalid_argument("PPISP::apply_to: output must not alias rgb");
        }
        const cudaStream_t stream = geosun::splat::core::getCurrentCUDAStream();
        rgb_contig.sync_to_stream(stream);
        output.sync_to_stream(stream);
        const int camera_idx = translate_camera(camera_id);
        const int frame_idx = translate_frame(uid);
        kernels::launch_ppisp_forward_chw_region(
            exposure_params_.ptr<float>(), vignetting_params_.ptr<float>(),
            color_params_.ptr<float>(), crf_params_.ptr<float>(),
            rgb_contig.ptr<float>(), output.ptr<float>(),
            h, w, region.y_offset, full_h, num_cameras_, num_frames_,
            camera_idx, frame_idx, stream, false, clamp_without_crf);
        output.set_stream(stream);
    }

    void PPISP::invert_to(const geosun::splat::core::Tensor& photo, geosun::splat::core::Tensor& output,
                          const int camera_id, const int uid, const cudaStream_t stream,
                          const geosun::splat::core::Tensor& sky_mask) const {
        if (!finalized_) {
            throw std::logic_error("PPISP::invert_to: must call finalize() first");
        }
        if (!photo.is_valid() || photo.device() != geosun::splat::core::Device::CUDA ||
            photo.shape().rank() != 3 || photo.shape()[0] != 3 ||
            (photo.dtype() != geosun::splat::core::DataType::Float32 &&
             photo.dtype() != geosun::splat::core::DataType::UInt8)) {
            throw std::invalid_argument("PPISP::invert_to: expected CUDA Float32 or UInt8 [3, H, W] photo");
        }
        const auto& shape = photo.shape();
        if (shape[1] == 0 || shape[2] == 0) {
            throw std::invalid_argument("PPISP::invert_to: photo height and width must be positive");
        }
        const auto photo_contig = photo.is_contiguous() ? photo : photo.contiguous();
        const geosun::splat::core::TensorShape out_shape{3, shape[1], shape[2]};
        if (!output.is_valid() ||
            output.device() != geosun::splat::core::Device::CUDA ||
            output.dtype() != geosun::splat::core::DataType::Float32 ||
            output.shape() != out_shape ||
            !output.is_contiguous()) {
            output = geosun::splat::core::Tensor::empty(
                out_shape, geosun::splat::core::Device::CUDA, geosun::splat::core::DataType::Float32);
        }
        if (output.data_ptr() == photo_contig.data_ptr()) {
            throw std::invalid_argument("PPISP::invert_to: output must not alias photo");
        }
        const cudaStream_t cur_stream = geosun::splat::core::getCurrentCUDAStream();
        const cudaStream_t eff_stream = stream ? stream : cur_stream;
        if (eff_stream != cur_stream) {
            geosun::splat::core::waitForCUDAStream(eff_stream, cur_stream);
        }
        geosun::splat::core::Tensor mask_contig;
        const uint8_t* sky_mask_u8 = nullptr;
        const float* sky_mask_f32 = nullptr;
        if (sky_mask.is_valid() && sky_mask.numel() > 0) {
            if (sky_mask.device() != geosun::splat::core::Device::CUDA) {
                throw std::invalid_argument("PPISP::invert_to: sky_mask must be a CUDA tensor");
            }
            auto m2d = (sky_mask.ndim() == 3 && sky_mask.shape()[0] == 1) ? sky_mask.squeeze(0) : sky_mask;
            if (m2d.ndim() != 2 || m2d.shape()[0] != shape[1] || m2d.shape()[1] != shape[2]) {
                throw std::invalid_argument("PPISP::invert_to: sky_mask shape must be [H, W] or [1, H, W] matching photo");
            }
            mask_contig = m2d.is_contiguous() ? m2d : m2d.contiguous();
            mask_contig.sync_to_stream(eff_stream);
            if (mask_contig.dtype() == geosun::splat::core::DataType::UInt8) {
                sky_mask_u8 = mask_contig.ptr<uint8_t>();
            } else if (mask_contig.dtype() == geosun::splat::core::DataType::Float32) {
                sky_mask_f32 = mask_contig.ptr<float>();
            } else {
                throw std::invalid_argument("PPISP::invert_to: sky_mask dtype must be UInt8 or Float32");
            }
        }
        photo_contig.sync_to_stream(eff_stream);
        output.sync_to_stream(eff_stream);
        if (photo_contig.dtype() == geosun::splat::core::DataType::UInt8) {
            kernels::launch_ppisp_inverse_chw_u8(
                exposure_params_.ptr<float>(), vignetting_params_.ptr<float>(), color_params_.ptr<float>(),
                photo_contig.ptr<uint8_t>(), output.ptr<float>(), static_cast<int>(shape[1]),
                static_cast<int>(shape[2]), translate_camera(camera_id), translate_frame(uid), eff_stream,
                sky_mask_u8, sky_mask_f32);
        } else {
            kernels::launch_ppisp_inverse_chw(
                exposure_params_.ptr<float>(), vignetting_params_.ptr<float>(), color_params_.ptr<float>(),
                photo_contig.ptr<float>(), output.ptr<float>(), static_cast<int>(shape[1]),
                static_cast<int>(shape[2]), translate_camera(camera_id), translate_frame(uid), eff_stream,
                sky_mask_u8, sky_mask_f32);
        }
        output.set_stream(eff_stream);
    }

    geosun::splat::core::Tensor PPISP::invert(const geosun::splat::core::Tensor& photo, const int camera_id, const int uid, const cudaStream_t stream) const {
        geosun::splat::core::Tensor output;
        invert_to(photo, output, camera_id, uid, stream);
        return output;
    }

    geosun::splat::core::Tensor PPISP::apply_interpolated_frames(const geosun::splat::core::Tensor& rgb, int camera_id,
                                                       int left_uid, int right_uid, float fraction) {
        return apply_interpolated_frames(rgb, camera_id, left_uid, right_uid, fraction, 0.0f);
    }

    std::vector<std::pair<int, float>> PPISP::frame_exposures_by_uid() const {
        const auto values = exposure_params_.cpu().contiguous().to_vector();
        std::vector<std::pair<int, float>> result;
        result.reserve(uid_to_frame_idx_.size());
        for (const auto& [uid, index] : uid_to_frame_idx_)
            result.emplace_back(uid, values.at(index));
        std::sort(result.begin(), result.end());
        return result;
    }

    geosun::splat::core::Tensor PPISP::apply_interpolated_frames(const geosun::splat::core::Tensor& rgb, int camera_id,
                                                       int left_uid, int right_uid, float fraction, float exposure_delta) {
        assert(finalized_ && fraction >= 0.0f && fraction <= 1.0f);
        assert(exposure_params_.shape().rank() == 1 && exposure_params_.shape()[0] == static_cast<size_t>(num_frames_));
        assert(color_params_.shape().rank() == 1 && color_params_.shape()[0] == static_cast<size_t>(num_frames_ * 8));
        assert(is_known_frame(left_uid) && is_known_frame(right_uid) && is_known_camera(camera_id));
        assert(rgb.ndim() == 3 && rgb.shape()[0] == 3 && rgb.is_contiguous());
        assert(rgb.device() == geosun::splat::core::Device::CUDA && rgb.dtype() == geosun::splat::core::DataType::Float32);
        if (left_uid == right_uid && exposure_delta == 0.0f)
            return apply(rgb, camera_id, left_uid);
        const int left = translate_frame(left_uid);
        const int right = translate_frame(right_uid);
        auto exposure = exposure_params_.slice(0, left, left + 1) * (1.0f - fraction) +
                        exposure_params_.slice(0, right, right + 1) * fraction;
        if (exposure_delta != 0.0f && std::isfinite(exposure_delta)) {
            exposure = exposure.add(exposure_delta).clamp(-16.0f, 16.0f); // PPISP_MIN/MAX_EXPOSURE_EV
        }
        auto color = color_params_.slice(0, left * 8, left * 8 + 8) * (1.0f - fraction) +
                     color_params_.slice(0, right * 8, right * 8 + 8) * fraction;
        return apply_forward(rgb, translate_camera(camera_id), 0, exposure.ptr<float>(), color.ptr<float>(), 1, {});
    }

    namespace {
        bool has_crf_override(const PPISPRenderOverrides& ov) {
            return ov.crf_toe != 0.0f || ov.crf_shoulder != 0.0f ||
                   (std::isfinite(ov.gamma_multiplier) && ov.gamma_multiplier != 1.0f) ||
                   ov.gamma_red != 0.0f || ov.gamma_green != 0.0f || ov.gamma_blue != 0.0f;
        }

        void apply_crf_overrides_host(float* crf_ptr, const int camera_idx, const PPISPRenderOverrides& ov) {
            constexpr float kMinGamma = 0.1f;
            constexpr float kMaxShapeRaw = 32.0f; // Matches PPISP_MAX_SHAPE_RAW in ppisp_math.cuh
            const float gamma_offsets[3] = {ov.gamma_red, ov.gamma_green, ov.gamma_blue};
            const bool scale_gamma = std::isfinite(ov.gamma_multiplier) && ov.gamma_multiplier != 1.0f;
            const float safe_mult = std::isfinite(ov.gamma_multiplier) ? std::max(ov.gamma_multiplier, 1e-4f) : 1.0f;
            for (int ch = 0; ch < 3; ++ch) {
                const size_t base = static_cast<size_t>(camera_idx) * 12 + static_cast<size_t>(ch) * 4;
                crf_ptr[base + 0] += ov.crf_toe;
                crf_ptr[base + 1] += ov.crf_shoulder;
                float raw_gamma = crf_ptr[base + 2];
                if (scale_gamma) {
                    const float finite_raw = std::isfinite(raw_gamma) ? std::min(raw_gamma, kMaxShapeRaw) : 0.0f;
                    const float softplus = std::max(finite_raw, 0.0f) + std::log1p(std::exp(-std::abs(finite_raw)));
                    const float target_pos = std::clamp((kMinGamma + softplus) * safe_mult - kMinGamma, 1e-5f, kMaxShapeRaw);
                    raw_gamma = (target_pos > 20.0f) ? target_pos : std::log(std::expm1(target_pos));
                }
                crf_ptr[base + 2] = raw_gamma + gamma_offsets[ch];
            }
        }
    } // namespace

    geosun::splat::core::Tensor PPISP::apply_with_exposure(const geosun::splat::core::Tensor& rgb, int camera_id, float exposure_ev,
                                                 const PPISPRegion& region) {
        assert(finalized_ && "Must call finalize() before apply_with_exposure()");
        const int camera_idx = translate_camera(camera_id);
        const float clamped = std::clamp(exposure_ev, -16.0f, 16.0f); // PPISP_MIN/MAX_EXPOSURE_EV
        override_exposure_.fill_(clamped);
        override_color_.zero_();
        return apply_forward(rgb, camera_idx, 0, override_exposure_.ptr<float>(), override_color_.ptr<float>(), 1,
                             region);
    }

    geosun::splat::core::Tensor PPISP::apply_with_exposure_and_overrides(const geosun::splat::core::Tensor& rgb, int camera_id,
                                                               float exposure_ev,
                                                               const PPISPRenderOverrides& ov,
                                                               const PPISPRegion& region) {
        assert(finalized_ && "Must call finalize() before apply_with_exposure_and_overrides()");
        const int camera_idx = translate_camera(camera_id);

        const auto& shape = rgb.shape();
        assert(shape.rank() == 3 && shape[0] == 3 && "Expected CHW layout with 3 channels");

        const int h = static_cast<int>(shape[1]);
        const int w = static_cast<int>(shape[2]);
        const int full_h = region.full_height > 0 ? region.full_height : h;
        assert(region.y_offset >= 0 && region.y_offset + h <= full_h && "PPISP region out of bounds");

        auto output = geosun::splat::core::Tensor::empty({3, shape[1], shape[2]}, geosun::splat::core::Device::CUDA);

        const float clamped = std::clamp(exposure_ev + ov.exposure_offset, -16.0f, 16.0f);
        override_exposure_.fill_(clamped);

        constexpr float COLOR_SCALE = 12.0f;
        constexpr float WB_SCALE = 24.0f;
        std::vector<float> color(8, 0.0f);
        color[0] = ov.color_blue_x * COLOR_SCALE;
        color[1] = ov.color_blue_y * COLOR_SCALE;
        color[2] = ov.color_red_x * COLOR_SCALE;
        color[3] = ov.color_red_y * COLOR_SCALE;
        color[4] = ov.color_green_x * COLOR_SCALE;
        color[5] = ov.color_green_y * COLOR_SCALE;
        color[6] = ov.wb_temperature * WB_SCALE;
        color[7] = ov.wb_tint * WB_SCALE;
        LFS_CUDA_CHECK(cudaMemcpy(override_color_.ptr<float>(), color.data(), 8 * sizeof(float),
                                  cudaMemcpyHostToDevice));

        auto vignetting_modified = vignetting_params_.clone();
        {
            auto vig_cpu = vignetting_modified.cpu();
            float* vig_ptr = vig_cpu.ptr<float>();
            const float mult = ov.vignette_enabled ? ov.vignette_strength : 0.0f;
            for (int ch = 0; ch < 3; ++ch) {
                const size_t base = static_cast<size_t>(camera_idx) * 15 + static_cast<size_t>(ch) * 5;
                vig_ptr[base + 2] *= mult;
                vig_ptr[base + 3] *= mult;
                vig_ptr[base + 4] *= mult;
            }
            const size_t copy_offset = static_cast<size_t>(camera_idx) * 15;
            LFS_CUDA_CHECK(cudaMemcpy(
                vignetting_modified.ptr<float>() + copy_offset, vig_ptr + copy_offset, 15 * sizeof(float),
                cudaMemcpyHostToDevice));
        }

        auto crf_modified = crf_params_.clone();
        {
            auto crf_cpu = crf_modified.cpu();
            float* crf_ptr = crf_cpu.ptr<float>();
            apply_crf_overrides_host(crf_ptr, camera_idx, ov);
            const size_t copy_offset = static_cast<size_t>(camera_idx) * 12;
            LFS_CUDA_CHECK(cudaMemcpy(
                crf_modified.ptr<float>() + copy_offset, crf_ptr + copy_offset, 12 * sizeof(float),
                cudaMemcpyHostToDevice));
        }

        const bool apply_crf = has_crf_override(ov);
        kernels::launch_ppisp_forward_chw_region(override_exposure_.ptr<float>(), vignetting_modified.ptr<float>(),
                                                 override_color_.ptr<float>(), crf_modified.ptr<float>(),
                                                 rgb.ptr<float>(), output.ptr<float>(), h, w, region.y_offset, full_h,
                                                 num_cameras_, 1, camera_idx, 0, geosun::splat::core::getCurrentCUDAStream(),
                                                 apply_crf);
        return output;
    }

    geosun::splat::core::Tensor PPISP::apply_with_controller_params(const geosun::splat::core::Tensor& rgb,
                                                          const geosun::splat::core::Tensor& controller_params,
                                                          int camera_idx,
                                                          const PPISPRegion& region) {
        assert(controller_params.shape().rank() == 2 && "Expected [1,9]");
        assert(controller_params.shape()[0] == 1 && controller_params.shape()[1] == 9);
        assert(camera_idx >= 0 && camera_idx < num_cameras_ && "camera_idx out of range");

        const auto& shape = rgb.shape();
        assert(shape.rank() == 3 && shape[0] == 3 && "Expected CHW layout with 3 channels");

        const int h = static_cast<int>(shape[1]);
        const int w = static_cast<int>(shape[2]);
        const int full_h = region.full_height > 0 ? region.full_height : h;
        assert(region.y_offset >= 0 && region.y_offset + h <= full_h && "PPISP region out of bounds");

        // Extract exposure (index 0) and color params (indices 1-8) from controller output
        auto exposure_temp = controller_params.slice(1, 0, 1).reshape({1});
        auto color_temp = controller_params.slice(1, 1, 9).reshape({8});

        auto output = geosun::splat::core::Tensor::empty({3, shape[1], shape[2]}, geosun::splat::core::Device::CUDA);

        // Use controller-predicted exposure and color, but existing vignetting and CRF from camera
        kernels::launch_ppisp_forward_chw_region(exposure_temp.ptr<float>(), vignetting_params_.ptr<float>(),
                                                 color_temp.ptr<float>(), crf_params_.ptr<float>(), rgb.ptr<float>(),
                                                 output.ptr<float>(), h, w, region.y_offset, full_h, num_cameras_, 1,
                                                 camera_idx, 0, geosun::splat::core::getCurrentCUDAStream(), false);

        return output;
    }

    geosun::splat::core::Tensor PPISP::apply_with_controller_params_and_overrides(const geosun::splat::core::Tensor& rgb,
                                                                        const geosun::splat::core::Tensor& controller_params,
                                                                        int camera_idx,
                                                                        const PPISPRenderOverrides& ov,
                                                                        const PPISPRegion& region) {
        assert(controller_params.shape().rank() == 2 && "Expected [1,9]");
        assert(controller_params.shape()[0] == 1 && controller_params.shape()[1] == 9);
        assert(camera_idx >= 0 && camera_idx < num_cameras_ && "camera_idx out of range");

        const auto& shape = rgb.shape();
        assert(shape.rank() == 3 && shape[0] == 3 && "Expected CHW layout with 3 channels");

        const int h = static_cast<int>(shape[1]);
        const int w = static_cast<int>(shape[2]);
        const int full_h = region.full_height > 0 ? region.full_height : h;
        assert(region.y_offset >= 0 && region.y_offset + h <= full_h && "PPISP region out of bounds");

        auto output = geosun::splat::core::Tensor::empty({3, shape[1], shape[2]}, geosun::splat::core::Device::CUDA);

        // Extract and modify exposure from controller output
        auto exposure_temp = controller_params.slice(1, 0, 1).reshape({1}).clone();
        if (ov.exposure_offset != 0.0f) {
            auto exp_cpu = exposure_temp.cpu();
            exp_cpu.ptr<float>()[0] += ov.exposure_offset;
            LFS_CUDA_CHECK(cudaMemcpy(
                exposure_temp.ptr<float>(), exp_cpu.ptr<float>(), sizeof(float), cudaMemcpyHostToDevice));
        }

        // Color params [b.x, b.y, r.x, r.y, g.x, g.y, n.x, n.y] - latent space, scaled for ZCA transform
        constexpr float COLOR_SCALE = 12.0f;
        constexpr float WB_SCALE = 24.0f;
        auto color_temp = controller_params.slice(1, 1, 9).reshape({8}).clone();
        {
            auto color_cpu = color_temp.cpu();
            float* p = color_cpu.ptr<float>();
            p[0] += ov.color_blue_x * COLOR_SCALE;
            p[1] += ov.color_blue_y * COLOR_SCALE;
            p[2] += ov.color_red_x * COLOR_SCALE;
            p[3] += ov.color_red_y * COLOR_SCALE;
            p[4] += ov.color_green_x * COLOR_SCALE;
            p[5] += ov.color_green_y * COLOR_SCALE;
            p[6] += ov.wb_temperature * WB_SCALE;
            p[7] += ov.wb_tint * WB_SCALE;
            LFS_CUDA_CHECK(cudaMemcpy(
                color_temp.ptr<float>(), p, 8 * sizeof(float), cudaMemcpyHostToDevice));
        }

        // Vignetting: multiply alpha coefficients by strength (or zero if disabled)
        auto vignetting_modified = vignetting_params_.clone();
        {
            auto vig_cpu = vignetting_modified.cpu();
            float* vig_ptr = vig_cpu.ptr<float>();
            const float mult = ov.vignette_enabled ? ov.vignette_strength : 0.0f;
            for (int ch = 0; ch < 3; ++ch) {
                const size_t base = static_cast<size_t>(camera_idx) * 15 + static_cast<size_t>(ch) * 5;
                vig_ptr[base + 2] *= mult;
                vig_ptr[base + 3] *= mult;
                vig_ptr[base + 4] *= mult;
            }
            const size_t copy_offset = static_cast<size_t>(camera_idx) * 15;
            LFS_CUDA_CHECK(cudaMemcpy(
                vignetting_modified.ptr<float>() + copy_offset, vig_ptr + copy_offset, 15 * sizeof(float),
                cudaMemcpyHostToDevice));
        }

        // CRF params [toe, shoulder, gamma, center] per channel
        auto crf_modified = crf_params_.clone();
        {
            auto crf_cpu = crf_modified.cpu();
            float* crf_ptr = crf_cpu.ptr<float>();
            apply_crf_overrides_host(crf_ptr, camera_idx, ov);
            const size_t copy_offset = static_cast<size_t>(camera_idx) * 12;
            LFS_CUDA_CHECK(cudaMemcpy(
                crf_modified.ptr<float>() + copy_offset, crf_ptr + copy_offset, 12 * sizeof(float),
                cudaMemcpyHostToDevice));
        }

        const bool apply_crf = has_crf_override(ov);
        kernels::launch_ppisp_forward_chw_region(exposure_temp.ptr<float>(), vignetting_modified.ptr<float>(),
                                                 color_temp.ptr<float>(), crf_modified.ptr<float>(), rgb.ptr<float>(),
                                                 output.ptr<float>(), h, w, region.y_offset, full_h, num_cameras_, 1,
                                                 camera_idx, 0, geosun::splat::core::getCurrentCUDAStream(), apply_crf);

        return output;
    }

    geosun::splat::core::Tensor PPISP::apply_with_overrides(const geosun::splat::core::Tensor& rgb, int camera_id, int uid,
                                                  const PPISPRenderOverrides& ov, const PPISPRegion& region) {
        assert(finalized_ && "Must call finalize() before apply_with_overrides()");
        const int camera_idx = translate_camera(camera_id);
        const int frame_idx = translate_frame(uid);

        const auto& shape = rgb.shape();
        assert(shape.rank() == 3 && shape[0] == 3 && "Expected CHW layout with 3 channels");

        const int h = static_cast<int>(shape[1]);
        const int w = static_cast<int>(shape[2]);
        const int full_h = region.full_height > 0 ? region.full_height : h;
        assert(region.y_offset >= 0 && region.y_offset + h <= full_h && "PPISP region out of bounds");

        auto output = geosun::splat::core::Tensor::empty({3, shape[1], shape[2]}, geosun::splat::core::Device::CUDA);

        // Exposure: add offset to learned value
        auto exposure_modified = exposure_params_.clone();
        if (ov.exposure_offset != 0.0f) {
            auto exp_cpu = exposure_modified.slice(0, frame_idx, frame_idx + 1).cpu();
            exp_cpu.ptr<float>()[0] += ov.exposure_offset;
            LFS_CUDA_CHECK(cudaMemcpy(
                exposure_modified.ptr<float>() + frame_idx, exp_cpu.ptr<float>(), sizeof(float),
                cudaMemcpyHostToDevice));
        }

        // Vignetting: multiply alpha coefficients by strength (or zero if disabled)
        auto vignetting_modified = vignetting_params_.clone();
        {
            auto vig_cpu = vignetting_modified.cpu();
            float* vig_ptr = vig_cpu.ptr<float>();
            const float mult = ov.vignette_enabled ? ov.vignette_strength : 0.0f;
            for (int ch = 0; ch < 3; ++ch) {
                const size_t base = static_cast<size_t>(camera_idx) * 15 + static_cast<size_t>(ch) * 5;
                vig_ptr[base + 2] *= mult;
                vig_ptr[base + 3] *= mult;
                vig_ptr[base + 4] *= mult;
            }
            const size_t copy_offset = static_cast<size_t>(camera_idx) * 15;
            LFS_CUDA_CHECK(cudaMemcpy(
                vignetting_modified.ptr<float>() + copy_offset, vig_ptr + copy_offset, 15 * sizeof(float),
                cudaMemcpyHostToDevice));
        }

        // Color params [b.x, b.y, r.x, r.y, g.x, g.y, n.x, n.y] - latent space, scaled for ZCA transform
        constexpr float COLOR_SCALE = 12.0f;
        constexpr float WB_SCALE = 24.0f;
        auto color_modified = color_params_.clone();
        {
            auto color_cpu = color_modified.cpu();
            float* p = color_cpu.ptr<float>();
            const size_t base = static_cast<size_t>(frame_idx) * 8;
            p[base + 0] += ov.color_blue_x * COLOR_SCALE;
            p[base + 1] += ov.color_blue_y * COLOR_SCALE;
            p[base + 2] += ov.color_red_x * COLOR_SCALE;
            p[base + 3] += ov.color_red_y * COLOR_SCALE;
            p[base + 4] += ov.color_green_x * COLOR_SCALE;
            p[base + 5] += ov.color_green_y * COLOR_SCALE;
            p[base + 6] += ov.wb_temperature * WB_SCALE;
            p[base + 7] += ov.wb_tint * WB_SCALE;
            LFS_CUDA_CHECK(cudaMemcpy(
                color_modified.ptr<float>() + base, p + base, 8 * sizeof(float), cudaMemcpyHostToDevice));
        }

        // CRF params [toe, shoulder, gamma, center] per channel
        auto crf_modified = crf_params_.clone();
        {
            auto crf_cpu = crf_modified.cpu();
            float* crf_ptr = crf_cpu.ptr<float>();
            apply_crf_overrides_host(crf_ptr, camera_idx, ov);
            const size_t copy_offset = static_cast<size_t>(camera_idx) * 12;
            LFS_CUDA_CHECK(cudaMemcpy(
                crf_modified.ptr<float>() + copy_offset, crf_ptr + copy_offset, 12 * sizeof(float),
                cudaMemcpyHostToDevice));
        }

        const cudaStream_t stream = geosun::splat::core::getCurrentCUDAStream();
        const bool apply_crf = has_crf_override(ov);
        kernels::launch_ppisp_forward_chw_region(exposure_modified.ptr<float>(), vignetting_modified.ptr<float>(),
                                                 color_modified.ptr<float>(), crf_modified.ptr<float>(),
                                                 rgb.ptr<float>(), output.ptr<float>(), h, w, region.y_offset, full_h,
                                                 num_cameras_, num_frames_, camera_idx, frame_idx, stream, apply_crf);

        return output;
    }

    geosun::splat::core::Tensor PPISP::backward(const geosun::splat::core::Tensor& rgb, const geosun::splat::core::Tensor& grad_output, int camera_id,
                                      int uid, bool clamp_without_crf) {
        assert(finalized_ && "Must call finalize() before backward()");
        const int camera_idx = translate_camera(camera_id);
        const int frame_idx = translate_frame(uid);

        const auto& shape = rgb.shape();
        assert(shape.rank() == 3 && shape[0] == 3 && "Expected CHW layout with 3 channels");

        const int h = static_cast<int>(shape[1]);
        const int w = static_cast<int>(shape[2]);

        auto grad_rgb = geosun::splat::core::Tensor::empty({3, shape[1], shape[2]}, geosun::splat::core::Device::CUDA);

        kernels::launch_ppisp_backward_chw(
            exposure_params_.ptr<float>(), vignetting_params_.ptr<float>(), color_params_.ptr<float>(),
            rgb.ptr<float>(), grad_output.ptr<float>(), exposure_grad_.ptr<float>(),
            vignetting_grad_.ptr<float>(), color_grad_.ptr<float>(), grad_rgb.ptr<float>(), h,
            w, num_cameras_, num_frames_, camera_idx, frame_idx, geosun::splat::core::getCurrentCUDAStream(),
            clamp_without_crf);

        return grad_rgb;
    }

    void PPISP::backward_in_place(const geosun::splat::core::Tensor& rgb, geosun::splat::core::Tensor& grad, int camera_id, int uid,
                                  bool clamp_without_crf, bool accum_vignetting) {
        assert(finalized_ && "Must call finalize() before backward_in_place()");
        LFS_ASSERT(grad.is_contiguous() && grad.shape() == rgb.shape());
        const int camera_idx = translate_camera(camera_id);
        const int frame_idx = translate_frame(uid);

        const auto& shape = rgb.shape();
        assert(shape.rank() == 3 && shape[0] == 3 && "Expected CHW layout with 3 channels");

        kernels::launch_ppisp_backward_chw(
            exposure_params_.ptr<float>(), vignetting_params_.ptr<float>(), color_params_.ptr<float>(),
            rgb.ptr<float>(), grad.ptr<float>(), exposure_grad_.ptr<float>(),
            accum_vignetting ? vignetting_grad_.ptr<float>() : nullptr, color_grad_.ptr<float>(), grad.ptr<float>(),
            static_cast<int>(shape[1]), static_cast<int>(shape[2]), num_cameras_, num_frames_, camera_idx, frame_idx,
            geosun::splat::core::getCurrentCUDAStream(), clamp_without_crf);
    }

    void PPISP::backward_rgb_only_in_place(const geosun::splat::core::Tensor& rgb, geosun::splat::core::Tensor& grad, int camera_id, int uid,
                                           bool clamp_without_crf) {
        assert(finalized_ && "Must call finalize() before backward_rgb_only_in_place()");
        LFS_ASSERT(grad.is_contiguous() && grad.shape() == rgb.shape());
        const int camera_idx = translate_camera(camera_id);
        const int frame_idx = translate_frame(uid);

        const auto& shape = rgb.shape();
        assert(shape.rank() == 3 && shape[0] == 3 && "Expected CHW layout with 3 channels");

        kernels::launch_ppisp_backward_chw(
            exposure_params_.ptr<float>(), vignetting_params_.ptr<float>(), color_params_.ptr<float>(),
            rgb.ptr<float>(), grad.ptr<float>(), nullptr, nullptr, nullptr,
            grad.ptr<float>(), static_cast<int>(shape[1]), static_cast<int>(shape[2]), num_cameras_, num_frames_,
            camera_idx, frame_idx, geosun::splat::core::getCurrentCUDAStream(), clamp_without_crf);
    }

    void PPISP::backward_dual_in_place(const geosun::splat::core::Tensor& rgb,
                                       geosun::splat::core::Tensor& main_grad,
                                       geosun::splat::core::Tensor& aux_grad,
                                       int camera_id, int uid,
                                       bool clamp_main, bool clamp_aux,
                                       bool accum_vignetting,
                                       bool mask_aux_lt_one) {
        assert(finalized_ && "Must call finalize() before backward_dual_in_place()");
        LFS_ASSERT(main_grad.is_contiguous() && aux_grad.is_contiguous() &&
                   main_grad.shape() == rgb.shape() && aux_grad.shape() == rgb.shape());
        const int camera_idx = translate_camera(camera_id);
        const int frame_idx = translate_frame(uid);

        const auto& shape = rgb.shape();
        assert(shape.rank() == 3 && shape[0] == 3 && "Expected CHW layout with 3 channels");

        kernels::launch_ppisp_backward_dual_chw(
            exposure_params_.ptr<float>(), vignetting_params_.ptr<float>(), color_params_.ptr<float>(),
            rgb.ptr<float>(), main_grad.ptr<float>(), exposure_grad_.ptr<float>(),
            accum_vignetting ? vignetting_grad_.ptr<float>() : nullptr, color_grad_.ptr<float>(),
            main_grad.ptr<float>(), aux_grad.ptr<float>(),
            static_cast<int>(shape[1]), static_cast<int>(shape[2]), num_cameras_, num_frames_,
            camera_idx, frame_idx, geosun::splat::core::getCurrentCUDAStream(),
            clamp_main, clamp_aux, mask_aux_lt_one);
    }

    geosun::splat::core::Tensor PPISP::backward_with_controller_params(const geosun::splat::core::Tensor& rgb,
                                                             const geosun::splat::core::Tensor& grad_output,
                                                             const geosun::splat::core::Tensor& controller_params,
                                                             int camera_idx) {
        assert(finalized_ && "Must call finalize() before backward_with_controller_params()");
        assert(controller_params.shape().rank() == 2 && "Expected [1,9]");
        assert(controller_params.shape()[0] == 1 && controller_params.shape()[1] == 9);
        assert(camera_idx >= 0 && camera_idx < num_cameras_ && "camera_idx out of range");

        const auto& shape = rgb.shape();
        assert(shape.rank() == 3 && shape[0] == 3 && "Expected CHW layout with 3 channels");

        const size_t h = shape[1];
        const size_t w = shape[2];

        // Lazy-resize rgb scratch buffer if image dimensions changed
        if (h != ctrl_bwd_rgb_h_ || w != ctrl_bwd_rgb_w_) {
            ctrl_bwd_rgb_ = geosun::splat::core::Tensor::empty({3, h, w}, geosun::splat::core::Device::CUDA);
            ctrl_bwd_rgb_h_ = h;
            ctrl_bwd_rgb_w_ = w;
        }

        auto exposure_temp = controller_params.slice(1, 0, 1).reshape({1});
        auto color_temp = controller_params.slice(1, 1, 9).reshape({8});

        // Zero preallocated gradient scratch buffers
        const cudaStream_t stream = geosun::splat::core::getCurrentCUDAStream();
        LFS_CUDA_CHECK(cudaMemsetAsync(ctrl_bwd_exposure_.ptr<float>(), 0, sizeof(float), stream));
        LFS_CUDA_CHECK(cudaMemsetAsync(ctrl_bwd_color_.ptr<float>(), 0, 8 * sizeof(float), stream));
        LFS_CUDA_CHECK(cudaMemsetAsync(
            ctrl_bwd_vignetting_.ptr<float>(), 0, ctrl_bwd_vignetting_.numel() * sizeof(float), stream));

        kernels::launch_ppisp_backward_chw(exposure_temp.ptr<float>(), vignetting_params_.ptr<float>(),
                                           color_temp.ptr<float>(), rgb.ptr<float>(),
                                           grad_output.ptr<float>(), ctrl_bwd_exposure_.ptr<float>(),
                                           ctrl_bwd_vignetting_.ptr<float>(), ctrl_bwd_color_.ptr<float>(),
                                           ctrl_bwd_rgb_.ptr<float>(),
                                           static_cast<int>(h), static_cast<int>(w), num_cameras_, 1, camera_idx, 0,
                                           stream);

        // Assemble [exposure(1), color(8)] -> [9] via D2D copy into preallocated output
        LFS_CUDA_CHECK(cudaMemcpyAsync(
            ctrl_bwd_output_.ptr<float>(), ctrl_bwd_exposure_.ptr<float>(), sizeof(float),
            cudaMemcpyDeviceToDevice, stream));
        LFS_CUDA_CHECK(cudaMemcpyAsync(
            ctrl_bwd_output_.ptr<float>() + 1, ctrl_bwd_color_.ptr<float>(), 8 * sizeof(float),
            cudaMemcpyDeviceToDevice, stream));

        return ctrl_bwd_output_.reshape({1, 9});
    }

    namespace {
        // Smooth L1 loss (Huber loss): 0.5*x^2/beta if |x| < beta, else |x| - 0.5*beta
        inline float smooth_l1(float x, float beta) {
            const float abs_x = std::abs(x);
            if (abs_x < beta) {
                return 0.5f * x * x / beta;
            }
            return abs_x - 0.5f * beta;
        }

        // Gradient of smooth L1: x/beta if |x| < beta, else sign(x)
        inline float smooth_l1_grad(float x, float beta) {
            const float abs_x = std::abs(x);
            if (abs_x < beta) {
                return x / beta;
            }
            return (x > 0.0f) ? 1.0f : -1.0f;
        }

    } // namespace

    geosun::splat::core::Tensor PPISP::reg_loss_gpu() {
        const bool skip_mean = config_.exposure_mean <= 0.0f && config_.color_mean <= 0.0f;
        if (skip_mean) {
            const cudaStream_t stream = geosun::splat::core::getCurrentCUDAStream();
            LFS_CUDA_CHECK(cudaMemsetAsync(
                vig_reg_loss_.ptr<float>(), 0, sizeof(float), stream));
            if (config_.color_l2 > 0.0f) {
                kernels::launch_ppisp_frame_reg(
                    color_params_.ptr<float>(), nullptr,
                    vig_reg_loss_.ptr<float>(), num_frames_,
                    config_.color_l2, stream);
            }
            return vig_reg_loss_;
        }

        // Compute regularization on CPU (small params, avoid kernel overhead)
        // Transfer to CPU, compute, return GPU scalar for gradient flow
        auto exposure_cpu = exposure_params_.cpu();
        auto color_cpu = color_params_.cpu();

        const float* exp_ptr = exposure_cpu.ptr<float>();
        const float* color_ptr = color_cpu.ptr<float>();

        float total_loss = 0.0f;

        // 1. Exposure mean regularization: smooth_l1(mean(exposure), beta=0.1)
        if (config_.exposure_mean > 0.0f) {
            float exp_sum = 0.0f;
            for (int i = 0; i < num_frames_; ++i) {
                exp_sum += exp_ptr[i];
            }
            const float exp_mean = exp_sum / static_cast<float>(num_frames_);
            total_loss += config_.exposure_mean * smooth_l1(exp_mean, 0.1f);
        }

        // 2. Color mean regularization: smooth_l1(mean(color @ pinv, dim=0), beta=0.005)
        if (config_.color_mean > 0.0f) {
            auto pinv_cpu = color_pinv_block_diag_.cpu();
            const float* pinv_ptr = pinv_cpu.ptr<float>();

            float color_mean_offsets[8] = {0.0f};
            for (int f = 0; f < num_frames_; ++f) {
                for (int j = 0; j < 8; ++j) {
                    float dot = 0.0f;
                    for (int k = 0; k < 8; ++k) {
                        dot += color_ptr[f * 8 + k] * pinv_ptr[k * 8 + j];
                    }
                    color_mean_offsets[j] += dot;
                }
            }
            for (int j = 0; j < 8; ++j) {
                color_mean_offsets[j] /= static_cast<float>(num_frames_);
            }

            float color_loss = 0.0f;
            for (int j = 0; j < 8; ++j) {
                color_loss += smooth_l1(color_mean_offsets[j], 0.005f);
            }
            total_loss += config_.color_mean * color_loss / 8.0f;
        }

        // 3. Per-frame ZCA color latent L2
        if (config_.color_l2 > 0.0f && num_frames_ > 0) {
            const int total = num_frames_ * 8;
            float color_sq_sum = 0.0f;
            for (int i = 0; i < total; ++i) {
                color_sq_sum += color_ptr[i] * color_ptr[i];
            }
            total_loss += config_.color_l2 * color_sq_sum / static_cast<float>(total);
        }

        return geosun::splat::core::Tensor::full({1}, total_loss, geosun::splat::core::Device::CUDA);
    }

    void PPISP::reg_backward(const int active_uid) {
        const int active_frame_idx =
            (active_uid >= 0 && is_known_frame(active_uid)) ? translate_frame(active_uid) : -1;
        const bool skip_mean = config_.exposure_mean <= 0.0f && config_.color_mean <= 0.0f;
        if (skip_mean) {
            const cudaStream_t stream = geosun::splat::core::getCurrentCUDAStream();
            if (config_.color_l2 > 0.0f) {
                kernels::launch_ppisp_frame_reg(
                    color_params_.ptr<float>(), color_grad_.ptr<float>(),
                    nullptr, num_frames_,
                    config_.color_l2, stream, active_frame_idx);
            }
            return;
        }

        // Compute regularization gradients on CPU (matching reg_loss_gpu)
        auto exposure_cpu = exposure_params_.cpu();
        auto color_cpu = color_params_.cpu();

        const float* exp_ptr = exposure_cpu.ptr<float>();
        const float* color_ptr = color_cpu.ptr<float>();

        std::vector<float> exp_grad(num_frames_, 0.0f);
        std::vector<float> color_grad(num_frames_ * 8, 0.0f);

        // 1. Exposure mean gradient
        if (config_.exposure_mean > 0.0f) {
            float exp_sum = 0.0f;
            for (int i = 0; i < num_frames_; ++i) {
                exp_sum += exp_ptr[i];
            }
            const float exp_mean = exp_sum / static_cast<float>(num_frames_);
            const float grad_mean = smooth_l1_grad(exp_mean, 0.1f);
            const float grad_per_elem = config_.exposure_mean * grad_mean / static_cast<float>(num_frames_);
            for (int i = 0; i < num_frames_; ++i) {
                exp_grad[i] += grad_per_elem;
            }
        }

        // 2. Color mean gradient
        if (config_.color_mean > 0.0f) {
            auto pinv_cpu = color_pinv_block_diag_.cpu();
            const float* pinv_ptr = pinv_cpu.ptr<float>();

            float color_mean_offsets[8] = {0.0f};
            for (int f = 0; f < num_frames_; ++f) {
                for (int j = 0; j < 8; ++j) {
                    float dot = 0.0f;
                    for (int k = 0; k < 8; ++k) {
                        dot += color_ptr[f * 8 + k] * pinv_ptr[k * 8 + j];
                    }
                    color_mean_offsets[j] += dot;
                }
            }
            for (int j = 0; j < 8; ++j) {
                color_mean_offsets[j] /= static_cast<float>(num_frames_);
            }

            float grad_offsets[8];
            for (int j = 0; j < 8; ++j) {
                grad_offsets[j] = config_.color_mean * smooth_l1_grad(color_mean_offsets[j], 0.005f) / 8.0f;
            }

            for (int f = 0; f < num_frames_; ++f) {
                for (int k = 0; k < 8; ++k) {
                    float grad = 0.0f;
                    for (int j = 0; j < 8; ++j) {
                        grad += grad_offsets[j] * pinv_ptr[k * 8 + j];
                    }
                    color_grad[f * 8 + k] += grad / static_cast<float>(num_frames_);
                }
            }
        }

        // 3. Per-frame ZCA color latent L2 gradient
        if (config_.color_l2 > 0.0f && num_frames_ > 0) {
            if (active_frame_idx >= 0) {
                if (active_frame_idx < num_frames_) {
                    const float g_scale = 2.0f * config_.color_l2 / 8.0f;
                    for (int c = 0; c < 8; ++c) {
                        const size_t idx = static_cast<size_t>(active_frame_idx) * 8 + static_cast<size_t>(c);
                        color_grad[idx] += g_scale * color_ptr[idx];
                    }
                }
            } else {
                const int total = num_frames_ * 8;
                const float g_scale = 2.0f * config_.color_l2 / static_cast<float>(total);
                for (int i = 0; i < total; ++i) {
                    color_grad[static_cast<size_t>(i)] += g_scale * color_ptr[i];
                }
            }
        }

        auto exp_grad_tensor = geosun::splat::core::Tensor::from_vector(exp_grad, {static_cast<size_t>(num_frames_)},
                                                              geosun::splat::core::Device::CUDA);
        auto color_grad_tensor = geosun::splat::core::Tensor::from_vector(color_grad, {color_grad.size()},
                                                                geosun::splat::core::Device::CUDA);

        exposure_grad_ = exposure_grad_.add(exp_grad_tensor);
        color_grad_ = color_grad_.add(color_grad_tensor);
    }

    void PPISP::optimizer_step(const int active_uid, const bool zero_grad_after) {
        float bc1_rcp, bc2_sqrt_rcp;
        compute_bias_corrections(bc1_rcp, bc2_sqrt_rcp);

        const float lr = static_cast<float>(current_lr_);
        const float beta1 = static_cast<float>(config_.beta1);
        const float beta2 = static_cast<float>(config_.beta2);
        const float eps = static_cast<float>(config_.eps);

        const cudaStream_t stream = geosun::splat::core::getCurrentCUDAStream();
        if (active_uid >= 0 && is_known_frame(active_uid)) {
            const int frame_idx = translate_frame(active_uid);
            if (frame_steps_.size() != static_cast<size_t>(num_frames_)) {
                frame_steps_.assign(static_cast<size_t>(num_frames_), 0);
            }
            const int64_t fstep = frame_steps_[static_cast<size_t>(frame_idx)]++;
            const float f_bc1_rcp = static_cast<float>(1.0 / (1.0 - std::pow(config_.beta1, fstep + 1)));
            const float f_bc2_sqrt_rcp = static_cast<float>(1.0 / std::sqrt(1.0 - std::pow(config_.beta2, fstep + 1)));
            const double frame_lr_scale = std::clamp(static_cast<double>(num_frames_) / 50.0, 1.0, 10.0);
            const float frame_lr = config_.direct_frame_lr
                                       ? static_cast<float>(current_lr_)
                                       : static_cast<float>(std::min(0.02, current_lr_ * frame_lr_scale));
            const size_t color_off = static_cast<size_t>(frame_idx) * 8;
            float* const exp_g = exposure_grad_.ptr<float>() + frame_idx;
            float* const col_g = color_grad_.ptr<float>() + color_off;
            kernels::launch_ppisp_adam_update_batched(
                {exposure_params_.ptr<float>() + frame_idx, exposure_exp_avg_.ptr<float>() + frame_idx,
                 exposure_exp_avg_sq_.ptr<float>() + frame_idx, exp_g, 1, zero_grad_after ? exp_g : nullptr},
                {},
                {color_params_.ptr<float>() + color_off, color_exp_avg_.ptr<float>() + color_off,
                 color_exp_avg_sq_.ptr<float>() + color_off, col_g, 8, zero_grad_after ? col_g : nullptr},
                {}, lr, beta1, beta2, bc1_rcp, bc2_sqrt_rcp, eps, stream,
                frame_lr, f_bc1_rcp, f_bc2_sqrt_rcp);
            return;
        }
        float* const exp_g = exposure_grad_.ptr<float>();
        float* const col_g = color_grad_.ptr<float>();
        kernels::launch_ppisp_adam_update_batched(
            {exposure_params_.ptr<float>(), exposure_exp_avg_.ptr<float>(), exposure_exp_avg_sq_.ptr<float>(),
             exp_g, static_cast<int>(exposure_params_.numel()), zero_grad_after ? exp_g : nullptr},
            {},
            {color_params_.ptr<float>(), color_exp_avg_.ptr<float>(), color_exp_avg_sq_.ptr<float>(),
             col_g, static_cast<int>(color_params_.numel()), zero_grad_after ? col_g : nullptr},
            {}, lr, beta1, beta2, bc1_rcp, bc2_sqrt_rcp, eps, stream);
    }

    void PPISP::zero_grad() {
        const cudaStream_t stream = geosun::splat::core::getCurrentCUDAStream();
        LFS_CUDA_CHECK(cudaMemsetAsync(
            exposure_grad_.ptr<float>(), 0, exposure_grad_.numel() * sizeof(float), stream));
        LFS_CUDA_CHECK(cudaMemsetAsync(
            vignetting_grad_.ptr<float>(), 0, vignetting_grad_.numel() * sizeof(float), stream));
        LFS_CUDA_CHECK(cudaMemsetAsync(
            color_grad_.ptr<float>(), 0, color_grad_.numel() * sizeof(float), stream));
        LFS_CUDA_CHECK(cudaMemsetAsync(
            crf_grad_.ptr<float>(), 0, crf_grad_.numel() * sizeof(float), stream));
    }

    void PPISP::scheduler_step() {
        ++step_;

        if (config_.warmup_steps > 0 && step_ <= config_.warmup_steps) {
            const double progress = static_cast<double>(step_) / config_.warmup_steps;
            const double scale = config_.warmup_start_factor + (1.0 - config_.warmup_start_factor) * progress;
            current_lr_ = initial_lr_ * scale;
        } else {
            const int decay_steps = std::max(1, total_iterations_ - config_.warmup_steps);
            const double gamma = std::pow(config_.final_lr_factor, 1.0 / decay_steps);
            current_lr_ = initial_lr_ * std::pow(gamma, std::max<int64_t>(0, step_ - config_.warmup_steps));
        }
    }

    void PPISP::project_mean() {
        assert(finalized_);
        assert(exposure_params_.is_valid());
        assert(color_params_.is_valid());
        assert(exposure_params_.ndim() == 1);
        assert(static_cast<int>(exposure_params_.shape()[0]) == num_frames_);
        assert(color_params_.numel() == static_cast<size_t>(num_frames_) * 8);
        if (num_frames_ <= 0)
            return;

        kernels::launch_ppisp_project_mean(
            exposure_params_.ptr<float>(), color_params_.ptr<float>(), num_frames_,
            geosun::splat::core::getCurrentCUDAStream());
    }

    float PPISP::mean_exposure_ev() const {
        assert(finalized_);
        if (num_frames_ <= 0)
            return 0.0f;
        auto exposure_cpu = exposure_params_.cpu();
        const float* exp_ptr = exposure_cpu.ptr<float>();
        float exp_sum = 0.0f;
        for (int i = 0; i < num_frames_; ++i) {
            exp_sum += exp_ptr[i];
        }
        return exp_sum / static_cast<float>(num_frames_);
    }

    float PPISP::color_latent_rms() const {
        assert(finalized_);
        if (!color_params_.is_valid() || num_frames_ <= 0)
            return 0.0f;
        auto color_cpu = color_params_.cpu();
        const float* ptr = color_cpu.ptr<float>();
        const int total = num_frames_ * 8;
        double sq_sum = 0.0;
        for (int i = 0; i < total; ++i) {
            const float c = std::isfinite(ptr[i]) ? ptr[i] : 0.0f;
            sq_sum += static_cast<double>(c) * static_cast<double>(c);
        }
        return static_cast<float>(std::sqrt(sq_sum / static_cast<double>(total)));
    }

    float PPISP::max_abs_color_offset_mean() const {
        assert(finalized_);
        if (num_frames_ <= 0)
            return 0.0f;
        auto color_cpu = color_params_.cpu();
        auto pinv_cpu = color_pinv_block_diag_.cpu();
        const float* color_ptr = color_cpu.ptr<float>();
        const float* pinv_ptr = pinv_cpu.ptr<float>();
        float color_mean_offsets[8] = {0.0f};
        for (int f = 0; f < num_frames_; ++f) {
            for (int j = 0; j < 8; ++j) {
                float dot = 0.0f;
                for (int k = 0; k < 8; ++k) {
                    dot += color_ptr[f * 8 + k] * pinv_ptr[k * 8 + j];
                }
                color_mean_offsets[j] += dot;
            }
        }
        float max_abs = 0.0f;
        for (int j = 0; j < 8; ++j) {
            color_mean_offsets[j] /= static_cast<float>(num_frames_);
            max_abs = std::max(max_abs, std::abs(color_mean_offsets[j]));
        }
        return max_abs;
    }

    void PPISP::log_eval_diagnostics() const {
        if (!finalized_)
            return;
        LOG_INFO("PPISP drift: mean_exposure_ev={:.6f} max_abs_color_offset_mean={:.6f} "
                 "color_rms={:.4f}",
                 mean_exposure_ev(), max_abs_color_offset_mean(), color_latent_rms());

        auto vig_cpu = vignetting_params_.cpu();
        auto crf_cpu = crf_params_.cpu();
        const float* vig_ptr = vig_cpu.ptr<float>();
        const float* crf_ptr = crf_cpu.ptr<float>();
        auto bounded_positive = [](float raw, float min_value) {
            const float value = std::min(32.0f, std::isfinite(raw) ? raw : 0.0f);
            return min_value + std::max(value, 0.0f) + std::log(1.0f + std::exp(-std::fabs(value)));
        };
        auto decode_center = [](float raw) {
            const float x = std::isfinite(raw) ? raw : 0.0f;
            const float sig = (x >= 0.0f)
                                  ? 1.0f / (1.0f + std::exp(-x))
                                  : std::exp(x) / (1.0f + std::exp(x));
            constexpr float eps = 1.0e-4f;
            return std::min(1.0f - eps, std::max(eps, sig));
        };
        const auto camera_ids = ordered_camera_ids();
        for (int cam = 0; cam < num_cameras_; ++cam) {
            const int camera_id = camera_ids[static_cast<size_t>(cam)];
            std::string vig_str;
            std::string crf_str;
            for (int ch = 0; ch < 3; ++ch) {
                const size_t vbase = static_cast<size_t>(cam) * 15 + static_cast<size_t>(ch) * 5;
                const size_t cbase = static_cast<size_t>(cam) * 12 + static_cast<size_t>(ch) * 4;
                vig_str += std::format(" ch{}:(cx={:.4f},cy={:.4f},a0={:.4f},a1={:.4f},a2={:.4f})",
                                       ch, vig_ptr[vbase + 0], vig_ptr[vbase + 1],
                                       vig_ptr[vbase + 2], vig_ptr[vbase + 3], vig_ptr[vbase + 4]);
                crf_str += std::format(" ch{}:(toe={:.4f},shoulder={:.4f},gamma={:.4f},center={:.4f})",
                                       ch,
                                       bounded_positive(crf_ptr[cbase + 0], 0.3f),
                                       bounded_positive(crf_ptr[cbase + 1], 0.3f),
                                       bounded_positive(crf_ptr[cbase + 2], 0.1f),
                                       decode_center(crf_ptr[cbase + 3]));
            }
            LOG_INFO("PPISP camera {} vignetting{} CRF{}", camera_id, vig_str, crf_str);
        }
    }

    std::vector<int> PPISP::ordered_camera_ids() const {
        assert(finalized_ && "Must call finalize() before ordered_camera_ids()");
        std::vector<int> ordered(static_cast<size_t>(num_cameras_));
        for (const auto& [camera_id, idx] : camera_id_to_idx_) {
            assert(idx >= 0 && idx < num_cameras_ && "Invalid camera index");
            ordered[static_cast<size_t>(idx)] = camera_id;
        }
        return ordered;
    }

    int PPISP::majority_camera_id() const {
        assert(finalized_ && !camera_id_to_idx_.empty());
        std::unordered_map<int, int> counts;
        counts.reserve(camera_id_to_idx_.size());
        for (const auto& [uid, camera_id] : uid_to_camera_id_) {
            (void)uid;
            ++counts[camera_id];
        }
        int best_id = camera_id_to_idx_.begin()->first;
        int best_count = -1;
        for (const auto& [camera_id, count] : counts) {
            if (count > best_count || (count == best_count && camera_id < best_id)) {
                best_count = count;
                best_id = camera_id;
            }
        }
        return best_id;
    }

    std::expected<void, std::string> PPISP::copy_inference_weights_from(
        const PPISP& source,
        const std::vector<int>& source_frame_indices,
        const std::vector<int>& source_camera_indices) {

        if (!finalized_) {
            return std::unexpected("Target PPISP must be finalized before importing inference weights");
        }
        if (!source.isFinalized()) {
            return std::unexpected("Source PPISP must be finalized before importing inference weights");
        }
        if (static_cast<int>(source_frame_indices.size()) != num_frames_) {
            return std::unexpected("Frame mapping size does not match target PPISP frame count");
        }
        if (static_cast<int>(source_camera_indices.size()) != num_cameras_) {
            return std::unexpected("Camera mapping size does not match target PPISP camera count");
        }

        auto validate_index_range = [](const std::vector<int>& indices, const int upper_bound, const char* label)
            -> std::expected<void, std::string> {
            for (size_t i = 0; i < indices.size(); ++i) {
                if (indices[i] < 0 || indices[i] >= upper_bound) {
                    return std::unexpected(std::string(label) + " mapping contains out-of-range index at position " +
                                           std::to_string(i));
                }
            }
            return {};
        };

        if (auto result = validate_index_range(source_frame_indices, source.num_frames_, "Frame"); !result) {
            return result;
        }
        if (auto result = validate_index_range(source_camera_indices, source.num_cameras_, "Camera"); !result) {
            return result;
        }

        const auto frame_indices = geosun::splat::core::Tensor::from_vector(
                                       source_frame_indices,
                                       {source_frame_indices.size()},
                                       geosun::splat::core::Device::CUDA)
                                       .to(geosun::splat::core::DataType::Int32);
        const auto camera_indices = geosun::splat::core::Tensor::from_vector(
                                        source_camera_indices,
                                        {source_camera_indices.size()},
                                        geosun::splat::core::Device::CUDA)
                                        .to(geosun::splat::core::DataType::Int32);

        exposure_params_ = source.exposure_params_.index_select(0, frame_indices).contiguous();
        color_params_ = source.color_params_.reshape({source.num_frames_, 8})
                            .index_select(0, frame_indices)
                            .reshape({num_frames_ * 8})
                            .contiguous();

        constexpr int VIGNETTING_PARAM_COUNT = 15;
        constexpr int CRF_PARAM_COUNT = 12;

        vignetting_params_ = source.vignetting_params_.reshape({source.num_cameras_, VIGNETTING_PARAM_COUNT})
                                 .index_select(0, camera_indices)
                                 .reshape({num_cameras_ * VIGNETTING_PARAM_COUNT})
                                 .contiguous();
        crf_params_ = source.crf_params_.reshape({source.num_cameras_, CRF_PARAM_COUNT})
                          .index_select(0, camera_indices)
                          .reshape({num_cameras_ * CRF_PARAM_COUNT})
                          .contiguous();

        exposure_exp_avg_.zero_();
        exposure_exp_avg_sq_.zero_();
        exposure_grad_.zero_();
        vignetting_exp_avg_.zero_();
        vignetting_exp_avg_sq_.zero_();
        vignetting_grad_.zero_();
        color_exp_avg_.zero_();
        color_exp_avg_sq_.zero_();
        color_grad_.zero_();
        crf_exp_avg_.zero_();
        crf_exp_avg_sq_.zero_();
        crf_grad_.zero_();
        step_ = 0;
        frame_steps_.assign(static_cast<size_t>(num_frames_), 0);
        current_lr_ = config_.warmup_steps > 0
                          ? initial_lr_ * config_.warmup_start_factor
                          : initial_lr_;

        return {};
    }

    void PPISP::serialize(std::ostream& os) const {
        os.write(reinterpret_cast<const char*>(&CHECKPOINT_MAGIC), sizeof(CHECKPOINT_MAGIC));
        os.write(reinterpret_cast<const char*>(&CHECKPOINT_VERSION), sizeof(CHECKPOINT_VERSION));

        os.write(reinterpret_cast<const char*>(&num_cameras_), sizeof(num_cameras_));
        os.write(reinterpret_cast<const char*>(&num_frames_), sizeof(num_frames_));
        serialize_config(os, config_);
        os.write(reinterpret_cast<const char*>(&step_), sizeof(step_));
        os.write(reinterpret_cast<const char*>(&current_lr_), sizeof(current_lr_));
        os.write(reinterpret_cast<const char*>(&initial_lr_), sizeof(initial_lr_));
        os.write(reinterpret_cast<const char*>(&total_iterations_), sizeof(total_iterations_));

        os << exposure_params_ << exposure_exp_avg_ << exposure_exp_avg_sq_;
        os << vignetting_params_ << vignetting_exp_avg_ << vignetting_exp_avg_sq_;
        os << color_params_ << color_exp_avg_ << color_exp_avg_sq_;
        os << crf_params_ << crf_exp_avg_ << crf_exp_avg_sq_;

        serialize_int_map(os, camera_id_to_idx_);
        serialize_int_map(os, uid_to_frame_idx_);
        serialize_int_map(os, uid_to_camera_id_);
    }

    void PPISP::deserialize(std::istream& is) {
        uint32_t magic = 0, version = 0;
        geosun::splat::core::serialization_detail::read_exact(is, &magic, sizeof(magic), "PPISP magic");
        geosun::splat::core::serialization_detail::read_exact(is, &version, sizeof(version), "PPISP version");

        if (magic != CHECKPOINT_MAGIC) {
            throw std::runtime_error("Invalid PPISP checkpoint");
        }
        if (version < CHECKPOINT_MIN_VERSION || version > CHECKPOINT_VERSION) {
            config_serialization_detail::throw_unsupported_component_version(
                "PPISP", version, CHECKPOINT_MIN_VERSION, CHECKPOINT_VERSION);
        }

        int num_cameras = 0;
        int num_frames = 0;
        Config config{};
        int64_t step = 0;
        double current_lr = 0.0;
        double initial_lr = 0.0;
        int total_iterations = 0;
        geosun::splat::core::serialization_detail::read_exact(is, &num_cameras, sizeof(num_cameras), "PPISP camera count");
        geosun::splat::core::serialization_detail::read_exact(is, &num_frames, sizeof(num_frames), "PPISP frame count");
        config = deserialize_config(is);
        geosun::splat::core::serialization_detail::read_exact(is, &step, sizeof(step), "PPISP step");
        geosun::splat::core::serialization_detail::read_exact(is, &current_lr, sizeof(current_lr), "PPISP learning rate");
        geosun::splat::core::serialization_detail::read_exact(is, &initial_lr, sizeof(initial_lr), "PPISP initial learning rate");
        geosun::splat::core::serialization_detail::read_exact(is, &total_iterations, sizeof(total_iterations), "PPISP iteration count");
        const std::array regularization_weights{
            config.exposure_mean,
            config.vig_center,
            config.vig_channel,
            config.vig_non_pos,
            config.color_mean,
            config.crf_channel,
            config.vig_alpha_l2,
            config.color_l2,
        };
        if (num_cameras <= 0 || num_frames <= 0 || num_cameras > 10'000'000 || num_frames > 10'000'000 ||
            step < 0 || total_iterations <= 0 ||
            !std::isfinite(current_lr) || current_lr < 0.0 ||
            !std::isfinite(initial_lr) || initial_lr < 0.0 ||
            !std::isfinite(config.lr) || config.lr < 0.0 ||
            !std::isfinite(config.beta1) || config.beta1 < 0.0 || config.beta1 >= 1.0 ||
            !std::isfinite(config.beta2) || config.beta2 < 0.0 || config.beta2 >= 1.0 ||
            !std::isfinite(config.eps) || config.eps <= 0.0 || config.warmup_steps < 0 ||
            !std::isfinite(config.warmup_start_factor) || config.warmup_start_factor < 0.0 ||
            !std::isfinite(config.final_lr_factor) || config.final_lr_factor <= 0.0 ||
            std::ranges::any_of(regularization_weights, [](const float weight) { return !std::isfinite(weight) || weight < 0.0f; })) {
            throw std::runtime_error("Invalid PPISP checkpoint state");
        }

        const size_t exposure_size = static_cast<size_t>(num_frames);
        const size_t vig_size = static_cast<size_t>(num_cameras) * 3 * 5;
        const size_t color_size = static_cast<size_t>(num_frames) * 8;
        const size_t crf_size = static_cast<size_t>(num_cameras) * 3 * 4;
        geosun::splat::core::Tensor exposure_params, exposure_exp_avg, exposure_exp_avg_sq;
        geosun::splat::core::Tensor vignetting_params, vignetting_exp_avg, vignetting_exp_avg_sq;
        geosun::splat::core::Tensor color_params, color_exp_avg, color_exp_avg_sq;
        geosun::splat::core::Tensor crf_params, crf_exp_avg, crf_exp_avg_sq;
        is >> exposure_params >> exposure_exp_avg >> exposure_exp_avg_sq;
        is >> vignetting_params >> vignetting_exp_avg >> vignetting_exp_avg_sq;
        is >> color_params >> color_exp_avg >> color_exp_avg_sq;
        is >> crf_params >> crf_exp_avg >> crf_exp_avg_sq;

        const auto require_vector = [](const geosun::splat::core::Tensor& tensor,
                                       const size_t size,
                                       const std::string_view name) {
            if (!tensor.is_valid() || tensor.dtype() != geosun::splat::core::DataType::Float32 ||
                tensor.ndim() != 1 || tensor.numel() != size) {
                throw std::runtime_error("Invalid PPISP checkpoint tensor: " + std::string(name));
            }
        };
        require_vector(exposure_params, exposure_size, "exposure params");
        require_vector(exposure_exp_avg, exposure_size, "exposure exp_avg");
        require_vector(exposure_exp_avg_sq, exposure_size, "exposure exp_avg_sq");
        require_vector(vignetting_params, vig_size, "vignetting params");
        require_vector(vignetting_exp_avg, vig_size, "vignetting exp_avg");
        require_vector(vignetting_exp_avg_sq, vig_size, "vignetting exp_avg_sq");
        require_vector(color_params, color_size, "color params");
        require_vector(color_exp_avg, color_size, "color exp_avg");
        require_vector(color_exp_avg_sq, color_size, "color exp_avg_sq");
        require_vector(crf_params, crf_size, "crf params");
        require_vector(crf_exp_avg, crf_size, "crf exp_avg");
        require_vector(crf_exp_avg_sq, crf_size, "crf exp_avg_sq");

        const auto require_finite = [](geosun::splat::core::Tensor& tensor, const std::string_view name) {
            try {
                tensor.assert_finite();
            } catch (const geosun::splat::core::TensorError&) {
                throw std::runtime_error("Invalid PPISP checkpoint tensor values: " + std::string(name));
            }
        };
        require_finite(exposure_params, "exposure params");
        require_finite(exposure_exp_avg, "exposure exp_avg");
        require_finite(exposure_exp_avg_sq, "exposure exp_avg_sq");
        require_finite(vignetting_params, "vignetting params");
        require_finite(vignetting_exp_avg, "vignetting exp_avg");
        require_finite(vignetting_exp_avg_sq, "vignetting exp_avg_sq");
        require_finite(color_params, "color params");
        require_finite(color_exp_avg, "color exp_avg");
        require_finite(color_exp_avg_sq, "color exp_avg_sq");
        require_finite(crf_params, "crf params");
        require_finite(crf_exp_avg, "crf exp_avg");
        require_finite(crf_exp_avg_sq, "crf exp_avg_sq");

        auto camera_id_to_idx = deserialize_int_map(is, static_cast<uint32_t>(num_cameras), "PPISP camera map");
        auto uid_to_frame_idx = deserialize_int_map(is, static_cast<uint32_t>(num_frames), "PPISP frame map");
        auto uid_to_camera_id = deserialize_int_map(is, static_cast<uint32_t>(num_frames), "PPISP frame-camera map");
        if (camera_id_to_idx.size() != static_cast<size_t>(num_cameras) ||
            uid_to_frame_idx.size() != static_cast<size_t>(num_frames) ||
            uid_to_camera_id.size() != static_cast<size_t>(num_frames)) {
            throw std::runtime_error("Invalid PPISP checkpoint map cardinality");
        }
        std::vector<bool> seen_cameras(static_cast<size_t>(num_cameras));
        for (const auto& [_, index] : camera_id_to_idx) {
            if (index < 0 || index >= num_cameras || seen_cameras[static_cast<size_t>(index)])
                throw std::runtime_error("Invalid PPISP checkpoint camera map");
            seen_cameras[static_cast<size_t>(index)] = true;
        }
        std::vector<bool> seen_frames(static_cast<size_t>(num_frames));
        for (const auto& [uid, index] : uid_to_frame_idx) {
            if (index < 0 || index >= num_frames || seen_frames[static_cast<size_t>(index)] ||
                !uid_to_camera_id.contains(uid) || !camera_id_to_idx.contains(uid_to_camera_id.at(uid))) {
                throw std::runtime_error("Invalid PPISP checkpoint frame map");
            }
            seen_frames[static_cast<size_t>(index)] = true;
        }

        exposure_params = exposure_params.cuda();
        exposure_exp_avg = exposure_exp_avg.cuda();
        exposure_exp_avg_sq = exposure_exp_avg_sq.cuda();
        vignetting_params = vignetting_params.cuda();
        vignetting_exp_avg = vignetting_exp_avg.cuda();
        vignetting_exp_avg_sq = vignetting_exp_avg_sq.cuda();
        color_params = color_params.cuda();
        color_exp_avg = color_exp_avg.cuda();
        color_exp_avg_sq = color_exp_avg_sq.cuda();
        crf_params = crf_params.cuda();
        crf_exp_avg = crf_exp_avg.cuda();
        crf_exp_avg_sq = crf_exp_avg_sq.cuda();

        auto exposure_grad = geosun::splat::core::Tensor::zeros({exposure_size}, geosun::splat::core::Device::CUDA);
        auto vignetting_grad = geosun::splat::core::Tensor::zeros({vig_size}, geosun::splat::core::Device::CUDA);
        auto color_grad = geosun::splat::core::Tensor::zeros({color_size}, geosun::splat::core::Device::CUDA);
        auto crf_grad = geosun::splat::core::Tensor::zeros({crf_size}, geosun::splat::core::Device::CUDA);
        auto ctrl_bwd_exposure = geosun::splat::core::Tensor::zeros({1}, geosun::splat::core::Device::CUDA);
        auto ctrl_bwd_color = geosun::splat::core::Tensor::zeros({8}, geosun::splat::core::Device::CUDA);
        auto ctrl_bwd_vignetting = geosun::splat::core::Tensor::zeros({vig_size}, geosun::splat::core::Device::CUDA);
        auto ctrl_bwd_output = geosun::splat::core::Tensor::empty({9}, geosun::splat::core::Device::CUDA);
        auto vig_reg_loss = geosun::splat::core::Tensor::zeros({1}, geosun::splat::core::Device::CUDA);
        auto override_exposure = geosun::splat::core::Tensor::zeros({1}, geosun::splat::core::Device::CUDA);
        auto override_color = geosun::splat::core::Tensor::zeros({8}, geosun::splat::core::Device::CUDA);

        num_cameras_ = num_cameras;
        num_frames_ = num_frames;
        config_ = config;
        step_ = step;
        current_lr_ = current_lr;
        initial_lr_ = initial_lr;
        total_iterations_ = total_iterations;
        exposure_params_ = std::move(exposure_params);
        exposure_exp_avg_ = std::move(exposure_exp_avg);
        exposure_exp_avg_sq_ = std::move(exposure_exp_avg_sq);
        vignetting_params_ = std::move(vignetting_params);
        vignetting_exp_avg_ = std::move(vignetting_exp_avg);
        vignetting_exp_avg_sq_ = std::move(vignetting_exp_avg_sq);
        color_params_ = std::move(color_params);
        color_exp_avg_ = std::move(color_exp_avg);
        color_exp_avg_sq_ = std::move(color_exp_avg_sq);
        crf_params_ = std::move(crf_params);
        crf_exp_avg_ = std::move(crf_exp_avg);
        crf_exp_avg_sq_ = std::move(crf_exp_avg_sq);
        camera_id_to_idx_ = std::move(camera_id_to_idx);
        uid_to_frame_idx_ = std::move(uid_to_frame_idx);
        uid_to_camera_id_ = std::move(uid_to_camera_id);
        exposure_grad_ = std::move(exposure_grad);
        vignetting_grad_ = std::move(vignetting_grad);
        color_grad_ = std::move(color_grad);
        crf_grad_ = std::move(crf_grad);
        ctrl_bwd_exposure_ = std::move(ctrl_bwd_exposure);
        ctrl_bwd_color_ = std::move(ctrl_bwd_color);
        ctrl_bwd_vignetting_ = std::move(ctrl_bwd_vignetting);
        ctrl_bwd_output_ = std::move(ctrl_bwd_output);
        vig_reg_loss_ = std::move(vig_reg_loss);
        override_exposure_ = std::move(override_exposure);
        override_color_ = std::move(override_color);
        ctrl_bwd_rgb_h_ = 0;
        ctrl_bwd_rgb_w_ = 0;

        init_color_pinv_block_diag();
        frame_steps_.assign(static_cast<size_t>(num_frames), std::max<int64_t>(0, step / std::max(1, num_frames)));
        finalized_ = true;
    }

    void PPISP::adopt_checkpoint_state(PPISP& loaded) noexcept {
        std::swap(exposure_params_, loaded.exposure_params_);
        std::swap(exposure_exp_avg_, loaded.exposure_exp_avg_);
        std::swap(exposure_exp_avg_sq_, loaded.exposure_exp_avg_sq_);
        std::swap(exposure_grad_, loaded.exposure_grad_);
        std::swap(vignetting_params_, loaded.vignetting_params_);
        std::swap(vignetting_exp_avg_, loaded.vignetting_exp_avg_);
        std::swap(vignetting_exp_avg_sq_, loaded.vignetting_exp_avg_sq_);
        std::swap(vignetting_grad_, loaded.vignetting_grad_);
        std::swap(color_params_, loaded.color_params_);
        std::swap(color_exp_avg_, loaded.color_exp_avg_);
        std::swap(color_exp_avg_sq_, loaded.color_exp_avg_sq_);
        std::swap(color_grad_, loaded.color_grad_);
        std::swap(crf_params_, loaded.crf_params_);
        std::swap(crf_exp_avg_, loaded.crf_exp_avg_);
        std::swap(crf_exp_avg_sq_, loaded.crf_exp_avg_sq_);
        std::swap(crf_grad_, loaded.crf_grad_);
        std::swap(ctrl_bwd_exposure_, loaded.ctrl_bwd_exposure_);
        std::swap(ctrl_bwd_color_, loaded.ctrl_bwd_color_);
        std::swap(ctrl_bwd_vignetting_, loaded.ctrl_bwd_vignetting_);
        std::swap(ctrl_bwd_rgb_, loaded.ctrl_bwd_rgb_);
        std::swap(ctrl_bwd_output_, loaded.ctrl_bwd_output_);
        std::swap(ctrl_bwd_rgb_h_, loaded.ctrl_bwd_rgb_h_);
        std::swap(ctrl_bwd_rgb_w_, loaded.ctrl_bwd_rgb_w_);
        std::swap(vig_reg_loss_, loaded.vig_reg_loss_);
        std::swap(override_exposure_, loaded.override_exposure_);
        std::swap(override_color_, loaded.override_color_);
        std::swap(config_, loaded.config_);
        std::swap(step_, loaded.step_);
        std::swap(current_lr_, loaded.current_lr_);
        std::swap(initial_lr_, loaded.initial_lr_);
        std::swap(total_iterations_, loaded.total_iterations_);
        std::swap(num_cameras_, loaded.num_cameras_);
        std::swap(num_frames_, loaded.num_frames_);
        camera_id_to_idx_.swap(loaded.camera_id_to_idx_);
        uid_to_frame_idx_.swap(loaded.uid_to_frame_idx_);
        uid_to_camera_id_.swap(loaded.uid_to_camera_id_);
        std::swap(finalized_, loaded.finalized_);
        std::swap(frame_steps_, loaded.frame_steps_);
    }

    void PPISP::serialize_inference(std::ostream& os) const {
        constexpr uint32_t INFERENCE_MAGIC = 0x4C465049; // "LFPI" - PPISP Inference
        constexpr uint32_t INFERENCE_VERSION = 1;

        os.write(reinterpret_cast<const char*>(&INFERENCE_MAGIC), sizeof(INFERENCE_MAGIC));
        os.write(reinterpret_cast<const char*>(&INFERENCE_VERSION), sizeof(INFERENCE_VERSION));

        os.write(reinterpret_cast<const char*>(&num_cameras_), sizeof(num_cameras_));
        os.write(reinterpret_cast<const char*>(&num_frames_), sizeof(num_frames_));

        os << exposure_params_;
        os << vignetting_params_;
        os << color_params_;
        os << crf_params_;
    }

    void PPISP::deserialize_inference(std::istream& is) {
        constexpr uint32_t INFERENCE_MAGIC = 0x4C465049;
        constexpr uint32_t INFERENCE_VERSION = 1;

        uint32_t magic, version;
        is.read(reinterpret_cast<char*>(&magic), sizeof(magic));
        is.read(reinterpret_cast<char*>(&version), sizeof(version));

        if (magic != INFERENCE_MAGIC) {
            throw std::runtime_error("Invalid PPISP inference file");
        }
        if (version != INFERENCE_VERSION) {
            throw std::runtime_error("Unsupported PPISP inference version");
        }

        is.read(reinterpret_cast<char*>(&num_cameras_), sizeof(num_cameras_));
        is.read(reinterpret_cast<char*>(&num_frames_), sizeof(num_frames_));

        is >> exposure_params_;
        is >> vignetting_params_;
        is >> color_params_;
        is >> crf_params_;

        exposure_params_ = exposure_params_.cuda();
        vignetting_params_ = vignetting_params_.cuda();
        color_params_ = color_params_.cuda();
        crf_params_ = crf_params_.cuda();

        camera_id_to_idx_.clear();
        uid_to_frame_idx_.clear();
        uid_to_camera_id_.clear();
        for (int i = 0; i < num_cameras_; ++i) {
            camera_id_to_idx_[i] = i;
        }
        for (int i = 0; i < num_frames_; ++i) {
            uid_to_frame_idx_[i] = i;
            uid_to_camera_id_[i] = 0;
        }
        init_color_pinv_block_diag();
        if (!vig_reg_loss_.is_valid()) {
            vig_reg_loss_ = geosun::splat::core::Tensor::zeros({1}, geosun::splat::core::Device::CUDA);
        }
        if (!override_exposure_.is_valid()) {
            override_exposure_ = geosun::splat::core::Tensor::zeros({1}, geosun::splat::core::Device::CUDA);
        }
        if (!override_color_.is_valid()) {
            override_color_ = geosun::splat::core::Tensor::zeros({8}, geosun::splat::core::Device::CUDA);
        }
        finalized_ = true;
    }

} // namespace geosun::splat::training
