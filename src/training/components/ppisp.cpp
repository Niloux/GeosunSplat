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
        constexpr uint32_t CHECKPOINT_VERSION = 7;
        constexpr uint32_t CONFIG_SCHEMA_VERSION = 8;
        constexpr uint32_t CONFIG_SCHEMA_BYTES = 76;

        void serialize_config(std::ostream& os, const PPISP::Config& config) {
            using config_serialization_detail::write_little_endian;

            write_little_endian(os, CONFIG_SCHEMA_VERSION, "PPISP config schema");
            write_little_endian(os, CONFIG_SCHEMA_BYTES, "PPISP config size");
            write_little_endian(os, config.lr, "PPISP config lr");
            write_little_endian(os, config.beta1, "PPISP config beta1");
            write_little_endian(os, config.beta2, "PPISP config beta2");
            write_little_endian(os, config.eps, "PPISP config eps");
            write_little_endian(os, static_cast<int32_t>(config.warmup_steps), "PPISP config warmup_steps");
            write_little_endian(os, config.warmup_start_factor, "PPISP config warmup_start_factor");
            write_little_endian(os, config.final_lr_factor, "PPISP config final_lr_factor");
            write_little_endian(os, config.exposure_mean, "PPISP config exposure_mean");
            write_little_endian(os, config.color_mean, "PPISP config color_mean");
            write_little_endian(os, config.color_l2, "PPISP config color_l2");
            write_little_endian(os, config.exposure_prior_reg, "PPISP config exposure_prior_reg");
            write_little_endian(os, config.exposure_bleach_reg, "PPISP config exposure_bleach_reg");
            const int32_t flags = (config.direct_frame_lr ? 1 : 0) | (config.linear_light ? 2 : 0);
            write_little_endian(os, flags, "PPISP config direct_frame_lr");
        }

        [[nodiscard]] PPISP::Config deserialize_config(std::istream& is) {
            using config_serialization_detail::read_little_endian;

            const uint32_t schema_version = read_little_endian<uint32_t>(is, "PPISP config schema");
            const uint32_t payload_bytes = read_little_endian<uint32_t>(is, "PPISP config size");
            if (schema_version != CONFIG_SCHEMA_VERSION) {
                config_serialization_detail::throw_config_data_loss(
                    "PPISP config schema", "unsupported schema version");
            }
            if (payload_bytes != CONFIG_SCHEMA_BYTES) {
                config_serialization_detail::throw_config_data_loss(
                    "PPISP config size", "unexpected payload size");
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
            config.color_mean = read_little_endian<float>(is, "PPISP config color_mean");
            config.color_l2 = read_little_endian<float>(is, "PPISP config color_l2");
            config.exposure_prior_reg = read_little_endian<float>(is, "PPISP config exposure_prior_reg");
            config.exposure_bleach_reg = read_little_endian<float>(is, "PPISP config exposure_bleach_reg");
            const int32_t flags =
                read_little_endian<int32_t>(is, "PPISP config direct_frame_lr");
            config.direct_frame_lr = (flags & 1) != 0;
            config.linear_light = (flags & 2) != 0;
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
        exposure_prior_ = {};
        exposure_prior_mask_ = {};
        valid_exposure_prior_count_ = 0;

        // Allocate vignetting params [num_cameras * 3 * 5]
        size_t vig_size = static_cast<size_t>(num_cameras_) * 3 * 5;
        vignetting_params_ = geosun::splat::core::Tensor::zeros({vig_size}, geosun::splat::core::Device::CUDA);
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

        vig_reg_loss_ = geosun::splat::core::Tensor::zeros({1}, geosun::splat::core::Device::CUDA);

        kernels::launch_ppisp_init_identity(exposure_params_.ptr<float>(), vignetting_params_.ptr<float>(),
                                            color_params_.ptr<float>(), crf_params_.ptr<float>(), num_cameras_,
                                            num_frames_, geosun::splat::core::getCurrentCUDAStream());
        frame_steps_.assign(static_cast<size_t>(num_frames_), 0);
        exposure_initialized_.assign(static_cast<size_t>(num_frames_), 0);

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

        const cudaStream_t stream = geosun::splat::core::getCurrentCUDAStream();
        rgb.sync_to_stream(stream);
        auto output = geosun::splat::core::Tensor::empty({3, shape[1], shape[2]}, geosun::splat::core::Device::CUDA);
        output.set_stream(stream);

        kernels::launch_ppisp_forward_chw_region(exposure, vignetting_params_.ptr<float>(), color,
                                                 crf_params_.ptr<float>(), rgb.ptr<float>(), output.ptr<float>(), h, w,
                                                 region.y_offset, full_h, num_cameras_, num_frames, camera_idx,
                                                 frame_idx, stream, false, clamp_without_crf, config_.linear_light);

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
            camera_idx, frame_idx, stream, false, clamp_without_crf, config_.linear_light);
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
                sky_mask_u8, sky_mask_f32, config_.linear_light);
        } else {
            kernels::launch_ppisp_inverse_chw(
                exposure_params_.ptr<float>(), vignetting_params_.ptr<float>(), color_params_.ptr<float>(),
                photo_contig.ptr<float>(), output.ptr<float>(), static_cast<int>(shape[1]),
                static_cast<int>(shape[2]), translate_camera(camera_id), translate_frame(uid), eff_stream,
                sky_mask_u8, sky_mask_f32, config_.linear_light);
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
        const cudaStream_t stream = geosun::splat::core::getCurrentCUDAStream();
        auto exposure = geosun::splat::core::Tensor::empty({1}, geosun::splat::core::Device::CUDA);
        exposure.set_stream(stream);
        LFS_CUDA_CHECK(geosun::splat::core::memcpy_ordered(
            exposure.ptr<float>(), &clamped, sizeof(float), cudaMemcpyHostToDevice, stream));
        auto color = geosun::splat::core::Tensor::empty({8}, geosun::splat::core::Device::CUDA);
        color.set_stream(stream);
        LFS_CUDA_CHECK(cudaMemsetAsync(color.ptr<float>(), 0, 8 * sizeof(float), stream));
        return apply_forward(rgb, camera_idx, 0, exposure.ptr<float>(), color.ptr<float>(), 1, region);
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

        const cudaStream_t stream = geosun::splat::core::getCurrentCUDAStream();
        rgb.sync_to_stream(stream);
        auto output = geosun::splat::core::Tensor::empty({3, shape[1], shape[2]}, geosun::splat::core::Device::CUDA);
        output.set_stream(stream);

        const float clamped = std::clamp(exposure_ev + ov.exposure_offset, -16.0f, 16.0f);
        auto exposure = geosun::splat::core::Tensor::empty({1}, geosun::splat::core::Device::CUDA);
        exposure.set_stream(stream);
        LFS_CUDA_CHECK(geosun::splat::core::memcpy_ordered(
            exposure.ptr<float>(), &clamped, sizeof(float), cudaMemcpyHostToDevice, stream));

        constexpr float COLOR_SCALE = 12.0f;
        constexpr float WB_SCALE = 24.0f;
        const std::array<float, 8> color_host = {
            ov.color_blue_x * COLOR_SCALE,
            ov.color_blue_y * COLOR_SCALE,
            ov.color_red_x * COLOR_SCALE,
            ov.color_red_y * COLOR_SCALE,
            ov.color_green_x * COLOR_SCALE,
            ov.color_green_y * COLOR_SCALE,
            ov.wb_temperature * WB_SCALE,
            ov.wb_tint * WB_SCALE,
        };
        auto color = geosun::splat::core::Tensor::empty({8}, geosun::splat::core::Device::CUDA);
        color.set_stream(stream);
        LFS_CUDA_CHECK(geosun::splat::core::memcpy_ordered(
            color.ptr<float>(), color_host.data(), 8 * sizeof(float), cudaMemcpyHostToDevice, stream));

        auto vignetting_modified = vignetting_params_.clone();
        vignetting_modified.sync_to_stream(stream);
        vignetting_modified.set_stream(stream);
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
            LFS_CUDA_CHECK(geosun::splat::core::memcpy_ordered(
                vignetting_modified.ptr<float>() + copy_offset, vig_ptr + copy_offset, 15 * sizeof(float),
                cudaMemcpyHostToDevice, stream));
        }

        auto crf_modified = crf_params_.clone();
        crf_modified.sync_to_stream(stream);
        crf_modified.set_stream(stream);
        {
            auto crf_cpu = crf_modified.cpu();
            float* crf_ptr = crf_cpu.ptr<float>();
            apply_crf_overrides_host(crf_ptr, camera_idx, ov);
            const size_t copy_offset = static_cast<size_t>(camera_idx) * 12;
            LFS_CUDA_CHECK(geosun::splat::core::memcpy_ordered(
                crf_modified.ptr<float>() + copy_offset, crf_ptr + copy_offset, 12 * sizeof(float),
                cudaMemcpyHostToDevice, stream));
        }

        const bool apply_crf = has_crf_override(ov);
        kernels::launch_ppisp_forward_chw_region(exposure.ptr<float>(), vignetting_modified.ptr<float>(),
                                                 color.ptr<float>(), crf_modified.ptr<float>(),
                                                 rgb.ptr<float>(), output.ptr<float>(), h, w, region.y_offset, full_h,
                                                 num_cameras_, 1, camera_idx, 0, stream, apply_crf, true,
                                                 config_.linear_light);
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

        const cudaStream_t stream = geosun::splat::core::getCurrentCUDAStream();
        rgb.sync_to_stream(stream);
        auto output = geosun::splat::core::Tensor::empty({3, shape[1], shape[2]}, geosun::splat::core::Device::CUDA);
        output.set_stream(stream);

        // Exposure: add offset to learned value
        auto exposure_modified = exposure_params_.clone();
        exposure_modified.sync_to_stream(stream);
        exposure_modified.set_stream(stream);
        if (ov.exposure_offset != 0.0f) {
            auto exp_cpu = exposure_modified.slice(0, frame_idx, frame_idx + 1).cpu();
            exp_cpu.ptr<float>()[0] += ov.exposure_offset;
            LFS_CUDA_CHECK(geosun::splat::core::memcpy_ordered(
                exposure_modified.ptr<float>() + frame_idx, exp_cpu.ptr<float>(), sizeof(float),
                cudaMemcpyHostToDevice, stream));
        }

        // Vignetting: multiply alpha coefficients by strength (or zero if disabled)
        auto vignetting_modified = vignetting_params_.clone();
        vignetting_modified.sync_to_stream(stream);
        vignetting_modified.set_stream(stream);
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
            LFS_CUDA_CHECK(geosun::splat::core::memcpy_ordered(
                vignetting_modified.ptr<float>() + copy_offset, vig_ptr + copy_offset, 15 * sizeof(float),
                cudaMemcpyHostToDevice, stream));
        }

        // Color params [b.x, b.y, r.x, r.y, g.x, g.y, n.x, n.y] - latent space, scaled for ZCA transform
        constexpr float COLOR_SCALE = 12.0f;
        constexpr float WB_SCALE = 24.0f;
        auto color_modified = color_params_.clone();
        color_modified.sync_to_stream(stream);
        color_modified.set_stream(stream);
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
            LFS_CUDA_CHECK(geosun::splat::core::memcpy_ordered(
                color_modified.ptr<float>() + base, p + base, 8 * sizeof(float), cudaMemcpyHostToDevice, stream));
        }

        // CRF params [toe, shoulder, gamma, center] per channel
        auto crf_modified = crf_params_.clone();
        crf_modified.sync_to_stream(stream);
        crf_modified.set_stream(stream);
        {
            auto crf_cpu = crf_modified.cpu();
            float* crf_ptr = crf_cpu.ptr<float>();
            apply_crf_overrides_host(crf_ptr, camera_idx, ov);
            const size_t copy_offset = static_cast<size_t>(camera_idx) * 12;
            LFS_CUDA_CHECK(geosun::splat::core::memcpy_ordered(
                crf_modified.ptr<float>() + copy_offset, crf_ptr + copy_offset, 12 * sizeof(float),
                cudaMemcpyHostToDevice, stream));
        }

        const bool apply_crf = has_crf_override(ov);
        kernels::launch_ppisp_forward_chw_region(exposure_modified.ptr<float>(), vignetting_modified.ptr<float>(),
                                                 color_modified.ptr<float>(), crf_modified.ptr<float>(),
                                                 rgb.ptr<float>(), output.ptr<float>(), h, w, region.y_offset, full_h,
                                                 num_cameras_, num_frames_, camera_idx, frame_idx, stream, apply_crf,
                                                 true, config_.linear_light);

        return output;
    }

    namespace {
        [[nodiscard]] const float* prepare_ppisp_fg_alpha(
            const geosun::splat::core::Tensor& fg_alpha,
            const int h,
            const int w,
            const cudaStream_t stream,
            geosun::splat::core::Tensor& contig_out) {
            if (!fg_alpha.is_valid() || fg_alpha.numel() == 0 ||
                fg_alpha.device() != geosun::splat::core::Device::CUDA ||
                fg_alpha.dtype() != geosun::splat::core::DataType::Float32) {
                return nullptr;
            }
            geosun::splat::core::Tensor a2d =
                (fg_alpha.ndim() == 3 && fg_alpha.shape()[0] == 1) ? fg_alpha.squeeze(0) : fg_alpha;
            if (a2d.ndim() != 2 ||
                static_cast<int>(a2d.shape()[0]) != h ||
                static_cast<int>(a2d.shape()[1]) != w) {
                return nullptr;
            }
            contig_out = a2d.is_contiguous() ? a2d : a2d.contiguous();
            contig_out.sync_to_stream(stream);
            contig_out.set_stream(stream);
            return contig_out.ptr<float>();
        }
    } // namespace

    geosun::splat::core::Tensor PPISP::backward(const geosun::splat::core::Tensor& rgb, const geosun::splat::core::Tensor& grad_output, int camera_id,
                                      int uid, bool clamp_without_crf,
                                      const geosun::splat::core::Tensor& fg_alpha,
                                      int full_num_pixels) {
        assert(finalized_ && "Must call finalize() before backward()");
        const int camera_idx = translate_camera(camera_id);
        const int frame_idx = translate_frame(uid);

        const auto& shape = rgb.shape();
        assert(shape.rank() == 3 && shape[0] == 3 && "Expected CHW layout with 3 channels");

        const int h = static_cast<int>(shape[1]);
        const int w = static_cast<int>(shape[2]);
        const cudaStream_t stream = geosun::splat::core::getCurrentCUDAStream();
        geosun::splat::core::Tensor fg_alpha_contig;
        const float* fg_alpha_ptr = prepare_ppisp_fg_alpha(fg_alpha, h, w, stream, fg_alpha_contig);

        auto grad_rgb = geosun::splat::core::Tensor::empty({3, shape[1], shape[2]}, geosun::splat::core::Device::CUDA);

        kernels::launch_ppisp_backward_chw(
            exposure_params_.ptr<float>(), vignetting_params_.ptr<float>(), color_params_.ptr<float>(),
            rgb.ptr<float>(), grad_output.ptr<float>(), exposure_grad_.ptr<float>(),
            vignetting_grad_.ptr<float>(), color_grad_.ptr<float>(), grad_rgb.ptr<float>(), h,
            w, num_cameras_, num_frames_, camera_idx, frame_idx, stream,
            clamp_without_crf, config_.linear_light, config_.exposure_bleach_reg,
            fg_alpha_ptr, full_num_pixels);

        return grad_rgb;
    }

    void PPISP::backward_in_place(const geosun::splat::core::Tensor& rgb, geosun::splat::core::Tensor& grad, int camera_id, int uid,
                                  bool clamp_without_crf, bool accum_vignetting,
                                  const geosun::splat::core::Tensor& fg_alpha,
                                  int full_num_pixels) {
        assert(finalized_ && "Must call finalize() before backward_in_place()");
        LFS_ASSERT(grad.is_contiguous() && grad.shape() == rgb.shape());
        const int camera_idx = translate_camera(camera_id);
        const int frame_idx = translate_frame(uid);

        const auto& shape = rgb.shape();
        assert(shape.rank() == 3 && shape[0] == 3 && "Expected CHW layout with 3 channels");
        const int h = static_cast<int>(shape[1]);
        const int w = static_cast<int>(shape[2]);
        const cudaStream_t stream = geosun::splat::core::getCurrentCUDAStream();
        geosun::splat::core::Tensor fg_alpha_contig;
        const float* fg_alpha_ptr = prepare_ppisp_fg_alpha(fg_alpha, h, w, stream, fg_alpha_contig);

        kernels::launch_ppisp_backward_chw(
            exposure_params_.ptr<float>(), vignetting_params_.ptr<float>(), color_params_.ptr<float>(),
            rgb.ptr<float>(), grad.ptr<float>(), exposure_grad_.ptr<float>(),
            accum_vignetting ? vignetting_grad_.ptr<float>() : nullptr, color_grad_.ptr<float>(), grad.ptr<float>(),
            h, w, num_cameras_, num_frames_, camera_idx, frame_idx,
            stream, clamp_without_crf, config_.linear_light,
            config_.exposure_bleach_reg, fg_alpha_ptr, full_num_pixels);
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
            camera_idx, frame_idx, geosun::splat::core::getCurrentCUDAStream(), clamp_without_crf, config_.linear_light);
    }

    void PPISP::backward_dual_in_place(const geosun::splat::core::Tensor& rgb,
                                       geosun::splat::core::Tensor& main_grad,
                                       geosun::splat::core::Tensor& aux_grad,
                                       int camera_id, int uid,
                                       bool clamp_main, bool clamp_aux,
                                       bool accum_vignetting,
                                       bool mask_aux_lt_one,
                                       const geosun::splat::core::Tensor& fg_alpha,
                                       int full_num_pixels) {
        assert(finalized_ && "Must call finalize() before backward_dual_in_place()");
        LFS_ASSERT(main_grad.is_contiguous() && aux_grad.is_contiguous() &&
                   main_grad.shape() == rgb.shape() && aux_grad.shape() == rgb.shape());
        const int camera_idx = translate_camera(camera_id);
        const int frame_idx = translate_frame(uid);

        const auto& shape = rgb.shape();
        assert(shape.rank() == 3 && shape[0] == 3 && "Expected CHW layout with 3 channels");
        const int h = static_cast<int>(shape[1]);
        const int w = static_cast<int>(shape[2]);
        const cudaStream_t stream = geosun::splat::core::getCurrentCUDAStream();
        geosun::splat::core::Tensor fg_alpha_contig;
        const float* fg_alpha_ptr = prepare_ppisp_fg_alpha(fg_alpha, h, w, stream, fg_alpha_contig);

        kernels::launch_ppisp_backward_dual_chw(
            exposure_params_.ptr<float>(), vignetting_params_.ptr<float>(), color_params_.ptr<float>(),
            rgb.ptr<float>(), main_grad.ptr<float>(), exposure_grad_.ptr<float>(),
            accum_vignetting ? vignetting_grad_.ptr<float>() : nullptr, color_grad_.ptr<float>(),
            main_grad.ptr<float>(), aux_grad.ptr<float>(),
            h, w, num_cameras_, num_frames_,
            camera_idx, frame_idx, stream,
            clamp_main, clamp_aux, mask_aux_lt_one, config_.linear_light,
            config_.exposure_bleach_reg, fg_alpha_ptr, full_num_pixels);
    }

    void PPISP::set_exposure_priors(const std::unordered_map<int, float>& uid_to_prior_ev) {
        if (!finalized_ || num_frames_ <= 0) {
            throw std::logic_error("PPISP::set_exposure_priors: must call finalize() first");
        }
        std::vector<float> priors(static_cast<size_t>(num_frames_), 0.0f);
        std::vector<float> masks(static_cast<size_t>(num_frames_), 0.0f);
        auto cur_exp = exposure_params_.cpu().contiguous().to_vector();
        if (exposure_initialized_.size() != static_cast<size_t>(num_frames_)) {
            exposure_initialized_.assign(static_cast<size_t>(num_frames_), 0);
        }
        int valid_count = 0;
        for (const auto& [uid, raw_ev] : uid_to_prior_ev) {
            if (!std::isfinite(raw_ev))
                continue;
            const auto it = uid_to_frame_idx_.find(uid);
            if (it == uid_to_frame_idx_.end())
                continue;
            const int frame_idx = it->second;
            if (frame_idx < 0 || frame_idx >= num_frames_)
                continue;
            const float clamped = std::clamp(raw_ev, -16.0f, 16.0f);
            priors[static_cast<size_t>(frame_idx)] = clamped;
            masks[static_cast<size_t>(frame_idx)] = 1.0f;
            cur_exp[static_cast<size_t>(frame_idx)] = clamped;
            exposure_initialized_[static_cast<size_t>(frame_idx)] = 1;
            ++valid_count;
        }
        if (valid_count <= 0) {
            exposure_prior_ = {};
            exposure_prior_mask_ = {};
            valid_exposure_prior_count_ = 0;
            return;
        }
        const cudaStream_t stream = geosun::splat::core::getCurrentCUDAStream();
        exposure_params_.sync_to_stream(stream);
        LFS_CUDA_CHECK(geosun::splat::core::memcpy_ordered(
            exposure_params_.ptr<float>(), cur_exp.data(),
            cur_exp.size() * sizeof(float), cudaMemcpyHostToDevice, stream));
        exposure_params_.set_stream(stream);
        exposure_prior_ = geosun::splat::core::Tensor::from_vector(
            priors, {static_cast<size_t>(num_frames_)}, geosun::splat::core::Device::CUDA);
        exposure_prior_mask_ = geosun::splat::core::Tensor::from_vector(
            masks, {static_cast<size_t>(num_frames_)}, geosun::splat::core::Device::CUDA);
        exposure_prior_.sync_to_stream(stream);
        exposure_prior_mask_.sync_to_stream(stream);
        valid_exposure_prior_count_ = valid_count;
    }

    void PPISP::initialize_frame_exposure_from_luminance(
        const int uid,
        const geosun::splat::core::Tensor& input_rgb_chw,
        const geosun::splat::core::Tensor& target_rgb_chw,
        const geosun::splat::core::Tensor& alpha_hw,
        const geosun::splat::core::Tensor& mask_hw,
        const bool mask_segment_and_ignore,
        const bool mask_ignore) {
        if (!finalized_ || !is_known_frame(uid))
            return;
        if (!input_rgb_chw.is_valid() || input_rgb_chw.ndim() != 3 ||
            input_rgb_chw.shape()[0] != 3 ||
            input_rgb_chw.device() != geosun::splat::core::Device::CUDA ||
            input_rgb_chw.dtype() != geosun::splat::core::DataType::Float32) {
            return;
        }
        const int h = static_cast<int>(input_rgb_chw.shape()[1]);
        const int w = static_cast<int>(input_rgb_chw.shape()[2]);
        if (h <= 0 || w <= 0 ||
            !target_rgb_chw.is_valid() || target_rgb_chw.ndim() != 3 ||
            target_rgb_chw.shape()[0] != 3 ||
            static_cast<int>(target_rgb_chw.shape()[1]) != h ||
            static_cast<int>(target_rgb_chw.shape()[2]) != w ||
            target_rgb_chw.device() != geosun::splat::core::Device::CUDA) {
            return;
        }

        const auto in_cont = input_rgb_chw.is_contiguous() ? input_rgb_chw : input_rgb_chw.contiguous();
        const auto tgt_cont = target_rgb_chw.is_contiguous() ? target_rgb_chw : target_rgb_chw.contiguous();
        const float* tgt_f32 =
            (tgt_cont.dtype() == geosun::splat::core::DataType::Float32) ? tgt_cont.ptr<float>() : nullptr;
        const unsigned char* tgt_u8 =
            (tgt_cont.dtype() == geosun::splat::core::DataType::UInt8) ? tgt_cont.ptr<unsigned char>() : nullptr;
        if (!tgt_f32 && !tgt_u8)
            return;

        geosun::splat::core::Tensor alpha_cont;
        const float* alpha_ptr = nullptr;
        if (alpha_hw.is_valid() && alpha_hw.numel() > 0 &&
            alpha_hw.device() == geosun::splat::core::Device::CUDA &&
            alpha_hw.dtype() == geosun::splat::core::DataType::Float32) {
            geosun::splat::core::Tensor a2d =
                (alpha_hw.ndim() == 3 && alpha_hw.shape()[0] == 1) ? alpha_hw.squeeze(0) : alpha_hw;
            if (a2d.ndim() == 2 &&
                static_cast<int>(a2d.shape()[0]) == h &&
                static_cast<int>(a2d.shape()[1]) == w) {
                alpha_cont = a2d.is_contiguous() ? a2d : a2d.contiguous();
                alpha_ptr = alpha_cont.ptr<float>();
            }
        }

        geosun::splat::core::Tensor mask_cont;
        const float* mask_f32 = nullptr;
        const unsigned char* mask_u8 = nullptr;
        if ((mask_segment_and_ignore || mask_ignore) && mask_hw.is_valid() && mask_hw.numel() > 0 &&
            mask_hw.device() == geosun::splat::core::Device::CUDA) {
            geosun::splat::core::Tensor m2d =
                (mask_hw.ndim() == 3 && mask_hw.shape()[0] == 1) ? mask_hw.squeeze(0) : mask_hw;
            if (m2d.ndim() == 2 &&
                static_cast<int>(m2d.shape()[0]) == h &&
                static_cast<int>(m2d.shape()[1]) == w) {
                mask_cont = m2d.is_contiguous() ? m2d : m2d.contiguous();
                if (mask_cont.dtype() == geosun::splat::core::DataType::Float32) {
                    mask_f32 = mask_cont.ptr<float>();
                } else if (mask_cont.dtype() == geosun::splat::core::DataType::UInt8 ||
                           mask_cont.dtype() == geosun::splat::core::DataType::Bool) {
                    mask_u8 = mask_cont.ptr<unsigned char>();
                }
            }
        }

        const cudaStream_t stream = geosun::splat::core::getCurrentCUDAStream();
        if (!init_scratch_.is_valid() || init_scratch_.numel() != 3) {
            init_scratch_ = geosun::splat::core::Tensor::empty(
                {3}, geosun::splat::core::Device::CUDA, geosun::splat::core::DataType::Float32);
        }
        init_scratch_.sync_to_stream(stream);
        exposure_params_.sync_to_stream(stream);
        in_cont.sync_to_stream(stream);
        tgt_cont.sync_to_stream(stream);
        if (alpha_cont.is_valid())
            alpha_cont.sync_to_stream(stream);
        if (mask_cont.is_valid())
            mask_cont.sync_to_stream(stream);

        const int frame_idx = translate_frame(uid);
        kernels::launch_ppisp_init_frame_exposure_from_luminance(
            exposure_params_.ptr<float>() + frame_idx,
            init_scratch_.ptr<float>(),
            in_cont.ptr<float>(), tgt_f32, tgt_u8,
            alpha_ptr, mask_f32, mask_u8,
            mask_segment_and_ignore, mask_ignore,
            h, w, stream, config_.linear_light);
        init_scratch_.set_stream(stream);
        exposure_params_.set_stream(stream);
        if (exposure_initialized_.size() != static_cast<size_t>(num_frames_)) {
            exposure_initialized_.assign(static_cast<size_t>(num_frames_), 0);
        }
        exposure_initialized_[static_cast<size_t>(frame_idx)] = 1;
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

        constexpr float kExpPriorDelta = 0.25f;

        inline float exposure_prior_reg_loss(const float diff, const float w_prior) {
            return w_prior * (std::sqrt(diff * diff + kExpPriorDelta * kExpPriorDelta) - kExpPriorDelta);
        }

        inline float exposure_prior_reg_grad(const float diff, const float w_prior) {
            return w_prior * (diff / std::sqrt(diff * diff + kExpPriorDelta * kExpPriorDelta));
        }

    } // namespace

    geosun::splat::core::Tensor PPISP::reg_loss_gpu() {
        const bool use_prior_reg =
            config_.exposure_prior_reg > 0.0f &&
            valid_exposure_prior_count_ > 0 &&
            exposure_prior_.is_valid() && exposure_prior_mask_.is_valid() &&
            static_cast<int>(exposure_prior_.numel()) == num_frames_ &&
            static_cast<int>(exposure_prior_mask_.numel()) == num_frames_;
        const bool skip_mean = config_.exposure_mean <= 0.0f && config_.color_mean <= 0.0f;
        if (skip_mean) {
            const cudaStream_t stream = geosun::splat::core::getCurrentCUDAStream();
            LFS_CUDA_CHECK(cudaMemsetAsync(
                vig_reg_loss_.ptr<float>(), 0, sizeof(float), stream));
            if (config_.color_l2 > 0.0f || use_prior_reg) {
                if (use_prior_reg) {
                    exposure_prior_.sync_to_stream(stream);
                    exposure_prior_mask_.sync_to_stream(stream);
                }
                kernels::launch_ppisp_frame_reg(
                    exposure_params_.ptr<float>(), nullptr,
                    color_params_.ptr<float>(), nullptr,
                    vig_reg_loss_.ptr<float>(), num_frames_,
                    config_.color_l2, stream, -1,
                    use_prior_reg ? config_.exposure_prior_reg : 0.0f,
                    use_prior_reg ? exposure_prior_.ptr<float>() : nullptr,
                    use_prior_reg ? exposure_prior_mask_.ptr<float>() : nullptr);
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

        // 3. Per-frame prior-centered Charbonnier residual anchor (valid-prior frames only)
        if (use_prior_reg && num_frames_ > 0) {
            auto prior_cpu = exposure_prior_.cpu();
            auto mask_cpu = exposure_prior_mask_.cpu();
            const float* prior_ptr = prior_cpu.ptr<float>();
            const float* mask_ptr = mask_cpu.ptr<float>();
            float prior_reg_sum = 0.0f;
            for (int f = 0; f < num_frames_; ++f) {
                if (mask_ptr[f] > 0.5f && std::isfinite(prior_ptr[f])) {
                    const float e = std::isfinite(exp_ptr[f]) ? exp_ptr[f] : 0.0f;
                    prior_reg_sum += exposure_prior_reg_loss(e - prior_ptr[f], config_.exposure_prior_reg);
                }
            }
            total_loss += prior_reg_sum / static_cast<float>(num_frames_);
        }

        // 4. Per-frame ZCA color latent L2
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
        const bool use_prior_reg =
            config_.exposure_prior_reg > 0.0f &&
            valid_exposure_prior_count_ > 0 &&
            exposure_prior_.is_valid() && exposure_prior_mask_.is_valid() &&
            static_cast<int>(exposure_prior_.numel()) == num_frames_ &&
            static_cast<int>(exposure_prior_mask_.numel()) == num_frames_;
        const bool skip_mean = config_.exposure_mean <= 0.0f && config_.color_mean <= 0.0f;
        if (skip_mean) {
            const cudaStream_t stream = geosun::splat::core::getCurrentCUDAStream();
            if (config_.color_l2 > 0.0f || use_prior_reg) {
                if (use_prior_reg) {
                    exposure_prior_.sync_to_stream(stream);
                    exposure_prior_mask_.sync_to_stream(stream);
                }
                kernels::launch_ppisp_frame_reg(
                    exposure_params_.ptr<float>(), exposure_grad_.ptr<float>(),
                    color_params_.ptr<float>(), color_grad_.ptr<float>(),
                    nullptr, num_frames_,
                    config_.color_l2, stream, active_frame_idx,
                    use_prior_reg ? config_.exposure_prior_reg : 0.0f,
                    use_prior_reg ? exposure_prior_.ptr<float>() : nullptr,
                    use_prior_reg ? exposure_prior_mask_.ptr<float>() : nullptr);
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

        // 3. Per-frame prior-centered Charbonnier residual anchor gradient
        if (use_prior_reg && num_frames_ > 0) {
            auto prior_cpu = exposure_prior_.cpu();
            auto mask_cpu = exposure_prior_mask_.cpu();
            const float* prior_ptr = prior_cpu.ptr<float>();
            const float* mask_ptr = mask_cpu.ptr<float>();
            if (active_frame_idx >= 0) {
                if (active_frame_idx < num_frames_ &&
                    mask_ptr[active_frame_idx] > 0.5f &&
                    std::isfinite(prior_ptr[active_frame_idx])) {
                    const float e = std::isfinite(exp_ptr[active_frame_idx]) ? exp_ptr[active_frame_idx] : 0.0f;
                    exp_grad[static_cast<size_t>(active_frame_idx)] +=
                        exposure_prior_reg_grad(e - prior_ptr[active_frame_idx], config_.exposure_prior_reg);
                }
            } else {
                const float inv_frames = 1.0f / static_cast<float>(num_frames_);
                for (int f = 0; f < num_frames_; ++f) {
                    if (mask_ptr[f] > 0.5f && std::isfinite(prior_ptr[f])) {
                        const float e = std::isfinite(exp_ptr[f]) ? exp_ptr[f] : 0.0f;
                        exp_grad[static_cast<size_t>(f)] +=
                            exposure_prior_reg_grad(e - prior_ptr[f], config_.exposure_prior_reg) * inv_frames;
                    }
                }
            }
        }

        // 4. Per-frame ZCA color latent L2 gradient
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
            if (exposure_initialized_.size() != static_cast<size_t>(num_frames_)) {
                exposure_initialized_.assign(static_cast<size_t>(num_frames_), 0);
            }
            exposure_initialized_[static_cast<size_t>(frame_idx)] = 1;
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
        exposure_initialized_.assign(static_cast<size_t>(num_frames_), 1);
    }

    void PPISP::zero_grad() {
        const cudaStream_t stream = geosun::splat::core::getCurrentCUDAStream();
        LFS_CUDA_CHECK(cudaMemsetAsync(
            exposure_grad_.ptr<float>(), 0, exposure_grad_.numel() * sizeof(float), stream));
        LFS_CUDA_CHECK(cudaMemsetAsync(
            vignetting_grad_.ptr<float>(), 0, vignetting_grad_.numel() * sizeof(float), stream));
        LFS_CUDA_CHECK(cudaMemsetAsync(
            color_grad_.ptr<float>(), 0, color_grad_.numel() * sizeof(float), stream));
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

        const bool use_prior =
            valid_exposure_prior_count_ > 0 &&
            exposure_prior_.is_valid() && exposure_prior_mask_.is_valid() &&
            static_cast<int>(exposure_prior_.numel()) == num_frames_ &&
            static_cast<int>(exposure_prior_mask_.numel()) == num_frames_;
        const cudaStream_t stream = geosun::splat::core::getCurrentCUDAStream();
        exposure_params_.sync_to_stream(stream);
        color_params_.sync_to_stream(stream);
        if (use_prior) {
            exposure_prior_.sync_to_stream(stream);
            exposure_prior_mask_.sync_to_stream(stream);
        }
        kernels::launch_ppisp_project_mean(
            exposure_params_.ptr<float>(), color_params_.ptr<float>(), num_frames_,
            stream,
            use_prior ? exposure_prior_.ptr<float>() : nullptr,
            use_prior ? exposure_prior_mask_.ptr<float>() : nullptr);
        exposure_params_.set_stream(stream);
        color_params_.set_stream(stream);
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

    float PPISP::mean_exposure_drift_vs_prior() const {
        assert(finalized_);
        if (num_frames_ <= 0 || valid_exposure_prior_count_ <= 0 ||
            !exposure_prior_.is_valid() || !exposure_prior_mask_.is_valid()) {
            return 0.0f;
        }
        auto exposure_cpu = exposure_params_.cpu();
        auto prior_cpu = exposure_prior_.cpu();
        auto mask_cpu = exposure_prior_mask_.cpu();
        const float* exp_ptr = exposure_cpu.ptr<float>();
        const float* prior_ptr = prior_cpu.ptr<float>();
        const float* mask_ptr = mask_cpu.ptr<float>();
        double sum = 0.0;
        int cnt = 0;
        for (int i = 0; i < num_frames_; ++i) {
            if (mask_ptr[i] > 0.5f && std::isfinite(exp_ptr[i]) && std::isfinite(prior_ptr[i])) {
                sum += static_cast<double>(exp_ptr[i]) - static_cast<double>(prior_ptr[i]);
                ++cnt;
            }
        }
        return cnt > 0 ? static_cast<float>(sum / static_cast<double>(cnt)) : 0.0f;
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
        if (valid_exposure_prior_count_ > 0) {
            LOG_INFO("PPISP drift: mean_exposure_ev={:.6f} mean_drift_vs_prior={:.6f} (priors={}/{}) "
                     "max_abs_color_offset_mean={:.6f} color_rms={:.4f}",
                     mean_exposure_ev(), mean_exposure_drift_vs_prior(),
                     valid_exposure_prior_count_, num_frames_,
                     max_abs_color_offset_mean(), color_latent_rms());
        } else {
            LOG_INFO("PPISP drift: mean_exposure_ev={:.6f} max_abs_color_offset_mean={:.6f} "
                     "color_rms={:.4f}",
                     mean_exposure_ev(), max_abs_color_offset_mean(), color_latent_rms());
        }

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
        if (source.valid_exposure_prior_count_ > 0 &&
            source.exposure_prior_.is_valid() && source.exposure_prior_mask_.is_valid()) {
            exposure_prior_ = source.exposure_prior_.index_select(0, frame_indices).contiguous();
            exposure_prior_mask_ = source.exposure_prior_mask_.index_select(0, frame_indices).contiguous();
            const auto mask_cpu = exposure_prior_mask_.cpu().contiguous().to_vector();
            int valid_cnt = 0;
            for (const float m : mask_cpu) {
                if (m > 0.5f)
                    ++valid_cnt;
            }
            valid_exposure_prior_count_ = valid_cnt;
            if (valid_exposure_prior_count_ == 0) {
                exposure_prior_ = {};
                exposure_prior_mask_ = {};
            }
        } else {
            exposure_prior_ = {};
            exposure_prior_mask_ = {};
            valid_exposure_prior_count_ = 0;
        }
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
        vignetting_grad_.zero_();
        color_exp_avg_.zero_();
        color_exp_avg_sq_.zero_();
        color_grad_.zero_();
        config_.linear_light = source.config_.linear_light;
        step_ = 0;
        frame_steps_.assign(static_cast<size_t>(num_frames_), 0);
        exposure_initialized_.assign(static_cast<size_t>(num_frames_), 1);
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
        os << vignetting_params_;
        os << color_params_ << color_exp_avg_ << color_exp_avg_sq_;
        os << crf_params_;

        serialize_int_map(os, camera_id_to_idx_);
        serialize_int_map(os, uid_to_frame_idx_);
        serialize_int_map(os, uid_to_camera_id_);

        const uint8_t has_priors =
            (valid_exposure_prior_count_ > 0 && exposure_prior_.is_valid() && exposure_prior_mask_.is_valid())
                ? uint8_t{1}
                : uint8_t{0};
        os.write(reinterpret_cast<const char*>(&has_priors), sizeof(has_priors));
        if (has_priors != 0u) {
            os << exposure_prior_ << exposure_prior_mask_;
        }
    }

    void PPISP::deserialize(std::istream& is) {
        uint32_t magic = 0, version = 0;
        geosun::splat::core::serialization_detail::read_exact(is, &magic, sizeof(magic), "PPISP magic");
        geosun::splat::core::serialization_detail::read_exact(is, &version, sizeof(version), "PPISP version");

        if (magic != CHECKPOINT_MAGIC) {
            throw std::runtime_error("Invalid PPISP checkpoint");
        }
        if (version != CHECKPOINT_VERSION) {
            config_serialization_detail::throw_unsupported_component_version(
                "PPISP", version, CHECKPOINT_VERSION, CHECKPOINT_VERSION);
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
            config.color_mean,
            config.color_l2,
            config.exposure_prior_reg,
            config.exposure_bleach_reg,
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
        geosun::splat::core::Tensor vignetting_params;
        geosun::splat::core::Tensor color_params, color_exp_avg, color_exp_avg_sq;
        geosun::splat::core::Tensor crf_params;
        is >> exposure_params >> exposure_exp_avg >> exposure_exp_avg_sq;
        is >> vignetting_params;
        is >> color_params >> color_exp_avg >> color_exp_avg_sq;
        is >> crf_params;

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
        require_vector(color_params, color_size, "color params");
        require_vector(color_exp_avg, color_size, "color exp_avg");
        require_vector(color_exp_avg_sq, color_size, "color exp_avg_sq");
        require_vector(crf_params, crf_size, "crf params");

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
        require_finite(color_params, "color params");
        require_finite(color_exp_avg, "color exp_avg");
        require_finite(color_exp_avg_sq, "color exp_avg_sq");
        require_finite(crf_params, "crf params");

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

        uint8_t has_priors = 0u;
        geosun::splat::core::serialization_detail::read_exact(
            is, &has_priors, sizeof(has_priors), "PPISP has_exposure_priors");
        if (has_priors > 1u) {
            throw std::runtime_error("Invalid PPISP checkpoint has_exposure_priors flag");
        }
        geosun::splat::core::Tensor exposure_prior;
        geosun::splat::core::Tensor exposure_prior_mask;
        int valid_prior_count = 0;
        std::vector<uint8_t> loaded_prior_init(static_cast<size_t>(num_frames), 0u);
        if (has_priors != 0u) {
            is >> exposure_prior >> exposure_prior_mask;
            require_vector(exposure_prior, exposure_size, "exposure prior");
            require_vector(exposure_prior_mask, exposure_size, "exposure prior mask");
            require_finite(exposure_prior, "exposure prior");
            require_finite(exposure_prior_mask, "exposure prior mask");
            const auto prior_vals = exposure_prior.cpu().contiguous().to_vector();
            const auto mask_vals = exposure_prior_mask.cpu().contiguous().to_vector();
            for (int i = 0; i < num_frames; ++i) {
                const float pv = prior_vals[static_cast<size_t>(i)];
                const float mv = mask_vals[static_cast<size_t>(i)];
                if (std::abs(pv) > 16.0f) {
                    throw std::runtime_error("Invalid PPISP checkpoint exposure prior out of range");
                }
                if (mv < 0.0f || mv > 1.0f) {
                    throw std::runtime_error("Invalid PPISP checkpoint exposure prior mask value");
                }
                if (mv > 0.5f) {
                    ++valid_prior_count;
                    loaded_prior_init[static_cast<size_t>(i)] = 1u;
                }
            }
            exposure_prior = exposure_prior.cuda();
            exposure_prior_mask = exposure_prior_mask.cuda();
        }

        exposure_params = exposure_params.cuda();
        exposure_exp_avg = exposure_exp_avg.cuda();
        exposure_exp_avg_sq = exposure_exp_avg_sq.cuda();
        vignetting_params = vignetting_params.cuda();
        color_params = color_params.cuda();
        color_exp_avg = color_exp_avg.cuda();
        color_exp_avg_sq = color_exp_avg_sq.cuda();
        crf_params = crf_params.cuda();

        auto exposure_grad = geosun::splat::core::Tensor::zeros({exposure_size}, geosun::splat::core::Device::CUDA);
        auto vignetting_grad = geosun::splat::core::Tensor::zeros({vig_size}, geosun::splat::core::Device::CUDA);
        auto color_grad = geosun::splat::core::Tensor::zeros({color_size}, geosun::splat::core::Device::CUDA);
        auto vig_reg_loss = geosun::splat::core::Tensor::zeros({1}, geosun::splat::core::Device::CUDA);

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
        exposure_prior_ = valid_prior_count > 0 ? std::move(exposure_prior) : geosun::splat::core::Tensor{};
        exposure_prior_mask_ = valid_prior_count > 0 ? std::move(exposure_prior_mask) : geosun::splat::core::Tensor{};
        valid_exposure_prior_count_ = valid_prior_count;
        vignetting_params_ = std::move(vignetting_params);
        color_params_ = std::move(color_params);
        color_exp_avg_ = std::move(color_exp_avg);
        color_exp_avg_sq_ = std::move(color_exp_avg_sq);
        crf_params_ = std::move(crf_params);
        camera_id_to_idx_ = std::move(camera_id_to_idx);
        uid_to_frame_idx_ = std::move(uid_to_frame_idx);
        uid_to_camera_id_ = std::move(uid_to_camera_id);
        exposure_grad_ = std::move(exposure_grad);
        vignetting_grad_ = std::move(vignetting_grad);
        color_grad_ = std::move(color_grad);
        vig_reg_loss_ = std::move(vig_reg_loss);

        init_color_pinv_block_diag();
        frame_steps_.assign(static_cast<size_t>(num_frames), std::max<int64_t>(0, step / std::max(1, num_frames)));
        if (step > 0) {
            exposure_initialized_.assign(static_cast<size_t>(num_frames), uint8_t{1});
        } else {
            exposure_initialized_ = std::move(loaded_prior_init);
        }
        finalized_ = true;
    }

    void PPISP::adopt_checkpoint_state(PPISP& loaded) noexcept {
        std::swap(exposure_params_, loaded.exposure_params_);
        std::swap(exposure_exp_avg_, loaded.exposure_exp_avg_);
        std::swap(exposure_exp_avg_sq_, loaded.exposure_exp_avg_sq_);
        std::swap(exposure_grad_, loaded.exposure_grad_);
        std::swap(exposure_prior_, loaded.exposure_prior_);
        std::swap(exposure_prior_mask_, loaded.exposure_prior_mask_);
        std::swap(valid_exposure_prior_count_, loaded.valid_exposure_prior_count_);
        std::swap(vignetting_params_, loaded.vignetting_params_);
        std::swap(vignetting_grad_, loaded.vignetting_grad_);
        std::swap(color_params_, loaded.color_params_);
        std::swap(color_exp_avg_, loaded.color_exp_avg_);
        std::swap(color_exp_avg_sq_, loaded.color_exp_avg_sq_);
        std::swap(color_grad_, loaded.color_grad_);
        std::swap(crf_params_, loaded.crf_params_);
        std::swap(vig_reg_loss_, loaded.vig_reg_loss_);
        std::swap(init_scratch_, loaded.init_scratch_);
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
        std::swap(exposure_initialized_, loaded.exposure_initialized_);
    }

    void PPISP::serialize_inference(std::ostream& os) const {
        constexpr uint32_t INFERENCE_MAGIC = 0x4C465049; // "LFPI" - PPISP Inference
        constexpr uint32_t INFERENCE_VERSION = 2;

        os.write(reinterpret_cast<const char*>(&INFERENCE_MAGIC), sizeof(INFERENCE_MAGIC));
        os.write(reinterpret_cast<const char*>(&INFERENCE_VERSION), sizeof(INFERENCE_VERSION));

        os.write(reinterpret_cast<const char*>(&num_cameras_), sizeof(num_cameras_));
        os.write(reinterpret_cast<const char*>(&num_frames_), sizeof(num_frames_));
        const uint32_t mode_flags = config_.linear_light ? 1u : 0u;
        os.write(reinterpret_cast<const char*>(&mode_flags), sizeof(mode_flags));

        os << exposure_params_;
        os << vignetting_params_;
        os << color_params_;
        os << crf_params_;
    }

    void PPISP::deserialize_inference(std::istream& is) {
        constexpr uint32_t INFERENCE_MAGIC = 0x4C465049;
        constexpr uint32_t INFERENCE_VERSION_MIN = 1;
        constexpr uint32_t INFERENCE_VERSION_MAX = 2;

        uint32_t magic, version;
        is.read(reinterpret_cast<char*>(&magic), sizeof(magic));
        is.read(reinterpret_cast<char*>(&version), sizeof(version));

        if (magic != INFERENCE_MAGIC) {
            throw std::runtime_error("Invalid PPISP inference file");
        }
        if (version < INFERENCE_VERSION_MIN || version > INFERENCE_VERSION_MAX) {
            throw std::runtime_error("Unsupported PPISP inference version");
        }

        is.read(reinterpret_cast<char*>(&num_cameras_), sizeof(num_cameras_));
        is.read(reinterpret_cast<char*>(&num_frames_), sizeof(num_frames_));
        uint32_t mode_flags = 0u;
        if (version >= 2) {
            is.read(reinterpret_cast<char*>(&mode_flags), sizeof(mode_flags));
        }
        config_.linear_light = ((mode_flags & 1u) != 0u);

        is >> exposure_params_;
        is >> vignetting_params_;
        is >> color_params_;
        is >> crf_params_;

        exposure_params_ = exposure_params_.cuda();
        exposure_prior_ = {};
        exposure_prior_mask_ = {};
        valid_exposure_prior_count_ = 0;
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
        finalized_ = true;
    }

} // namespace geosun::splat::training
