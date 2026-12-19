/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "checkpoint.hpp"
#include "components/background_sh.hpp"
#include "components/bilateral_grid.hpp"
#include "components/calibration_correction.hpp"
#include "components/camera_veiling_glare.hpp"
#include "components/ppisp.hpp"
#include "core/cuda_error.hpp"
#include "core/logger.hpp"
#include "core/native_fs.hpp"
#include "core/parameters.hpp"
#include "core/path_utils.hpp"
#include "core/splat_data.hpp"
#include "core/tensor/internal/tensor_serialization.hpp"
#include "optimizer/adam_optimizer.hpp"
#include "strategies/istrategy.hpp"
#include "strategies/mrnf.hpp"
#include "training_setup.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <nlohmann/json.hpp>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string_view>
#include <type_traits>
#include <utility>

namespace geosun::splat::training {

    namespace {
        [[nodiscard]] geosun::splat::core::SplatTensorAllocator make_checkpoint_tensor_allocator(
            geosun::splat::core::SplatTensorAllocator allocator,
            const std::size_t target_row_capacity) {
            if (!allocator) {
                return {};
            }
            return [allocator = std::move(allocator), target_row_capacity](
                       geosun::splat::core::TensorShape shape,
                       std::size_t capacity,
                       geosun::splat::core::DataType dtype,
                       std::string_view name) mutable -> geosun::splat::core::Tensor {
                if (target_row_capacity > capacity && name != "SplatData.shN") {
                    capacity = target_row_capacity;
                }
                return allocator(std::move(shape), capacity, dtype, name);
            };
        }

        [[nodiscard]] geosun::splat::Error checkpoint_stream_error(
            const geosun::splat::ErrorCode code,
            std::string detail,
            const geosun::splat::core::SourceSite source) {
            return geosun::splat::make_error(geosun::splat::ErrorInit{
                .code = code,
                .domain = geosun::splat::ErrorDomain::Training,
                .user_message =
                    "The training checkpoint could not be serialized.",
                .detail = std::move(detail),
                .detection = source,
            });
        }
    } // namespace

    using geosun::splat::core::CheckpointFlags;
    using geosun::splat::core::CheckpointHeader;
    using geosun::splat::core::has_flag;

    namespace {
        // The calibration correction field follows the parameter JSON: this tag, the byte length of the
        // tensor, then the tensor. Readers locate the JSON by its header offset and require the state to
        // end there, so builds without the field never read these bytes and load the file unchanged.
        constexpr uint32_t CALIBRATION_CORRECTION_TAG = 0x4C464343; // "LFCC"
        // The sky background follows the calibration correction field in the same framing: tag, byte length, state.
        constexpr uint32_t SKYBOX_BACKGROUND_TAG = 0x4C465342; // "LFSB"
        // Strategy state newer than its section follows in the same framing (IStrategy::has_trailing_state).
        constexpr uint32_t STRATEGY_STATE_TAG = 0x4C465347; // "LFSG"
        // Per-physical-camera lighting and veiling-glare fields follow in the same trailing framing.
        constexpr uint32_t CAMERA_LIGHT_GRID_TAG = 0x4C46434C;    // "LFCL"
        constexpr uint32_t CAMERA_VEILING_GLARE_TAG = 0x4C465647; // "LFVG"

        // Writes tag, byte length and what `write` streams; readers skip blocks they do not know by the length.
        template <typename Write>
        void write_trailing_block(std::ostream& destination, const uint32_t tag, Write&& write) {
            destination.write(reinterpret_cast<const char*>(&tag), sizeof(tag));
            const auto length_pos = destination.tellp();
            uint64_t bytes = 0;
            destination.write(reinterpret_cast<const char*>(&bytes), sizeof(bytes));
            write(destination);
            const auto block_end = destination.tellp();
            bytes = static_cast<uint64_t>(block_end - length_pos) - sizeof(bytes);
            destination.seekp(length_pos);
            destination.write(reinterpret_cast<const char*>(&bytes), sizeof(bytes));
            destination.seekp(block_end);
        }

        // Walks the blocks after the parameter JSON. On true, `file` is positioned after the tag of `wanted`.
        bool seek_trailing_block(std::istream& file, const CheckpointHeader& header, const uint64_t file_size,
                                 const uint32_t wanted) {
            if (header.params_json_size == 0)
                return false;
            uint64_t at = header.params_json_offset + header.params_json_size;
            constexpr uint64_t frame = sizeof(uint32_t) + sizeof(uint64_t);
            while (at <= file_size && file_size - at >= sizeof(uint32_t)) {
                uint32_t tag = 0;
                file.clear();
                file.seekg(static_cast<std::streamoff>(at));
                file.read(reinterpret_cast<char*>(&tag), sizeof(tag));
                if (!file)
                    return false;
                if (tag == wanted)
                    return true;
                uint64_t bytes = 0;
                if (file_size - at < frame || !file.read(reinterpret_cast<char*>(&bytes), sizeof(bytes)) ||
                    bytes > file_size - at - frame)
                    return false;
                at += frame + bytes;
            }
            return false;
        }

        // On true, `file` is positioned after the tag.
        bool seek_calibration_correction_block(std::istream& file, const CheckpointHeader& header,
                                               const uint64_t file_size) {
            uint32_t tag = 0;
            const uint64_t start = header.params_json_offset + header.params_json_size;
            if (header.params_json_size == 0 || file_size - start < sizeof(tag))
                return false;
            file.clear();
            file.seekg(static_cast<std::streamoff>(start));
            file.read(reinterpret_cast<char*>(&tag), sizeof(tag));
            return file && tag == CALIBRATION_CORRECTION_TAG;
        }

        geosun::splat::core::Tensor read_calibration_correction_block(std::istream& file, const uint64_t file_size) {
            uint64_t bytes = 0;
            geosun::splat::core::serialization_detail::read_exact(file, &bytes, sizeof(bytes), "calibration correction length");
            const auto start = file.tellg();
            if (start == std::streampos(-1) || bytes > file_size - static_cast<uint64_t>(std::streamoff(start)))
                throw std::runtime_error("block is cut short");
            std::string payload(bytes, '\0');
            geosun::splat::core::serialization_detail::read_exact(file, payload.data(), bytes, "calibration correction");
            std::istringstream block(payload, std::ios::binary);
            geosun::splat::core::Tensor field;
            block >> field;
            if (block.tellg() != std::streampos(static_cast<std::streamoff>(bytes)))
                throw std::runtime_error("block length does not match its tensor");
            return field;
        }

        // The strategy reads from the block alone; bytes it does not know (a later version's fields) are left over.
        void read_strategy_state_block(std::istream& file, const uint64_t file_size, IStrategy& strategy) {
            uint64_t bytes = 0;
            geosun::splat::core::serialization_detail::read_exact(file, &bytes, sizeof(bytes), "strategy state length");
            const auto start = file.tellg();
            if (start == std::streampos(-1) || bytes > file_size - static_cast<uint64_t>(std::streamoff(start)))
                throw std::runtime_error("block is cut short");
            std::string payload(bytes, '\0');
            geosun::splat::core::serialization_detail::read_exact(file, payload.data(), bytes, "strategy state");
            std::istringstream block(std::move(payload), std::ios::binary);
            strategy.deserialize_trailing_state(block);
        }

        BackgroundSH::DecodedRecord read_skybox_record_block(std::istream& file, const uint64_t file_size) {
            constexpr uint64_t kMaxSkyboxBlockBytes = 8ULL * 1024 * 1024;
            uint64_t bytes = 0;
            geosun::splat::core::serialization_detail::read_exact(file, &bytes, sizeof(bytes), "sky background length");
            const auto start = file.tellg();
            if (start == std::streampos(-1) || bytes > kMaxSkyboxBlockBytes ||
                bytes > file_size - static_cast<uint64_t>(std::streamoff(start)))
                throw std::runtime_error("sky background block length is out of bounds");
            std::string payload(static_cast<size_t>(bytes), '\0');
            geosun::splat::core::serialization_detail::read_exact(file, payload.data(), bytes, "sky background");
            std::istringstream block(payload, std::ios::binary);
            auto record = BackgroundSH::deserialize_record(block);
            if (block.tellg() != std::streampos(static_cast<std::streamoff>(bytes)))
                throw std::runtime_error("block length does not match its state");
            return record;
        }

        BackgroundSH::State read_skybox_block(std::istream& file, const uint64_t file_size) {
            return BackgroundSH::state_from_record(read_skybox_record_block(file, file_size));
        }

        geosun::splat::core::SkyboxSHSnapshot read_skybox_snapshot_block(std::istream& file, const uint64_t file_size) {
            const auto record = read_skybox_record_block(file, file_size);
            const auto k = static_cast<size_t>((record.degree + 1) * (record.degree + 1));
            const float* const src = record.values_cpu.ptr<float>();
            geosun::splat::core::SkyboxSHSnapshot snapshot{};
            snapshot.degree = record.degree;
            snapshot.revision = static_cast<std::uint64_t>(record.step) + 1;
            std::copy_n(src, 3 * k, snapshot.coeffs.begin());
            snapshot.up_axis = record.up_axis;
            if (record.cubemap_res > 0 && record.cubemap_values_cpu.is_valid()) {
                const auto r = static_cast<size_t>(record.cubemap_res);
                const size_t cube_elems = size_t{6} * r * r * 3;
                if (record.cubemap_values_cpu.numel() >= cube_elems) {
                    const float* const cube_src = record.cubemap_values_cpu.ptr<float>();
                    snapshot.cubemap_res = record.cubemap_res;
                    snapshot.cubemap_residual.assign(cube_src, cube_src + cube_elems);
                }
            }
            return snapshot;
        }

        template <typename Component, typename MakeEmpty>
        std::unique_ptr<Component> read_trailing_component_block(
            std::istream& file,
            const uint64_t file_size,
            const std::string_view label,
            MakeEmpty&& make_empty) {
            constexpr uint64_t kMaxAppearanceBlockBytes = 128ULL * 1024 * 1024;
            uint64_t bytes = 0;
            geosun::splat::core::serialization_detail::read_exact(file, &bytes, sizeof(bytes), label);
            const auto start = file.tellg();
            if (start == std::streampos(-1) || bytes > kMaxAppearanceBlockBytes ||
                bytes > file_size - static_cast<uint64_t>(std::streamoff(start))) {
                throw std::runtime_error("block length is out of bounds");
            }
            std::string payload(static_cast<size_t>(bytes), '\0');
            geosun::splat::core::serialization_detail::read_exact(file, payload.data(), bytes, label);
            std::istringstream block(std::move(payload), std::ios::binary);
            auto parsed = make_empty();
            parsed->deserialize(block);
            if (block.tellg() != std::streampos(static_cast<std::streamoff>(bytes))) {
                throw std::runtime_error("block length does not match its state");
            }
            return parsed;
        }
    } // namespace

    bool checkpoint_has_calibration_correction(std::istream& source, const uint64_t source_bytes,
                                               const CheckpointHeader& header) {
        return has_flag(header.flags, CheckpointFlags::HAS_CALIBRATION_CORRECTION) ||
               seek_calibration_correction_block(source, header, source_bytes);
    }

    bool checkpoint_has_skybox(std::istream& source, const uint64_t source_bytes,
                               const CheckpointHeader& header) {
        return seek_trailing_block(source, header, source_bytes, SKYBOX_BACKGROUND_TAG);
    }

    std::optional<geosun::splat::core::SkyboxSHSnapshot> load_checkpoint_skybox(
        std::istream& source,
        const std::uint64_t source_bytes,
        const CheckpointHeader& header) {
        if (!seek_trailing_block(source, header, source_bytes, SKYBOX_BACKGROUND_TAG))
            return std::nullopt;
        try {
            return read_skybox_snapshot_block(source, source_bytes);
        } catch (const std::exception& error) {
            LOG_WARN("Sky background checkpoint block is damaged ({}); ignoring skybox snapshot", error.what());
            return std::nullopt;
        }
    }

    namespace {
        // This cursor visits existing checkpoint sections without materializing the
        // Gaussian model or its optimizer. The ordinary resume reader is unchanged.
        template <typename T>
        T appearance_read(std::istream& source) {
            T value{};
            geosun::splat::core::serialization_detail::read_exact(source, &value, sizeof(value), "appearance checkpoint cursor");
            return value;
        }

        void appearance_skip(std::istream& source, const uint64_t bytes) {
            geosun::splat::core::serialization_detail::require_remaining_bytes(source, bytes, "appearance checkpoint cursor");
            source.seekg(static_cast<std::streamoff>(bytes), std::ios::cur);
            if (!source)
                throw std::runtime_error("Cannot seek in appearance checkpoint");
        }

        void appearance_skip_name(std::istream& source) {
            const auto bytes = appearance_read<uint32_t>(source);
            if (bytes > geosun::splat::core::MAX_CHECKPOINT_STRATEGY_NAME_BYTES)
                throw std::runtime_error("Appearance checkpoint name is too long");
            appearance_skip(source, bytes);
        }

        void appearance_skip_optimizer(std::istream& source) {
            if (appearance_read<uint32_t>(source) != 0x4C464144)
                throw std::runtime_error("Invalid appearance checkpoint optimizer");
            const auto version = appearance_read<uint32_t>(source);
            if (version < 1 || version > 3)
                throw std::runtime_error("Unsupported appearance checkpoint optimizer version");
            appearance_skip(source, sizeof(float) * 2 + sizeof(double) * 3 + sizeof(size_t));
            const auto lr_count = appearance_read<uint32_t>(source);
            if (lr_count > AdamOptimizer::all_param_types().size())
                throw std::runtime_error("Invalid appearance checkpoint learning-rate count");
            for (uint32_t i = 0; i < lr_count; ++i) {
                appearance_skip_name(source);
                appearance_skip(source, sizeof(double));
            }
            const auto states = appearance_read<uint32_t>(source);
            if (states > AdamOptimizer::all_param_types().size())
                throw std::runtime_error("Invalid appearance checkpoint optimizer state count");
            for (uint32_t i = 0; i < states; ++i) {
                appearance_skip_name(source);
                appearance_skip(source, sizeof(int64_t) + sizeof(size_t) * 2);
                const auto bits = version >= 3 ? appearance_read<int32_t>(source) : 0;
                if (bits != 0 && bits != 8 && bits != 16)
                    throw std::runtime_error("Invalid appearance checkpoint moment codec");
                const int tensors = version == 1 || bits != 0 ? 2 : 4;
                for (int j = 0; j < tensors; ++j)
                    geosun::splat::core::serialization_detail::skip_serialized_tensor(source);
            }
        }

        void appearance_skip_strategy(std::istream& source, const std::string_view strategy) {
            const auto magic = appearance_read<uint32_t>(source);
            const auto version = appearance_read<uint32_t>(source);
            if (!(strategy == "mrnf" && magic == 0x4C464252 && version >= 1 && version <= 4))
                throw std::runtime_error("Unsupported appearance checkpoint strategy");
            if (appearance_read<uint8_t>(source))
                appearance_skip_optimizer(source);
            if (appearance_read<uint8_t>(source)) {
                if (appearance_read<uint32_t>(source) != 0x4C465345 || appearance_read<uint32_t>(source) != 1)
                    throw std::runtime_error("Unsupported appearance checkpoint scheduler");
                appearance_skip(source, sizeof(double));
                const auto count = appearance_read<uint32_t>(source);
                if (count > AdamOptimizer::all_param_types().size())
                    throw std::runtime_error("Invalid appearance checkpoint scheduler parameter count");
                appearance_skip(source, count);
            }
            if (version >= 2) {
                if (appearance_read<uint8_t>(source))
                    geosun::splat::core::serialization_detail::skip_serialized_tensor(source);
            }
            if (version >= 3)
                appearance_skip(source, sizeof(double) * 2);
            if (version >= 4) {
                appearance_skip(source, sizeof(int32_t));
                if (appearance_read<uint8_t>(source)) {
                    geosun::splat::core::serialization_detail::skip_serialized_tensor(source);
                    geosun::splat::core::serialization_detail::skip_serialized_tensor(source);
                }
            }
        }

        void appearance_skip_grid(std::istream& source) {
            if (appearance_read<uint32_t>(source) != 0x4C464247)
                throw std::runtime_error("Invalid appearance checkpoint grid");
            const auto version = appearance_read<uint32_t>(source);
            if (version < 1 || version > 3)
                throw std::runtime_error("Unsupported appearance checkpoint grid version");
            const auto images = appearance_read<int>(source);
            if (images <= 0)
                throw std::runtime_error("Invalid appearance checkpoint grid image count");
            appearance_skip(source, sizeof(int) * 3);
            if (version == 1) {
                struct LegacyConfig {
                    double lr, beta1, beta2, eps;
                    int warmup_steps;
                    double warmup_start_factor, final_lr_factor;
                };
                appearance_skip(source, sizeof(LegacyConfig));
            } else {
                (void)appearance_read<uint32_t>(source);
                const auto bytes = appearance_read<uint32_t>(source);
                appearance_skip(source, bytes);
            }
            appearance_skip(source, sizeof(int64_t) + sizeof(double) * 2 + sizeof(int));
            for (int i = 0; i < 3; ++i)
                geosun::splat::core::serialization_detail::skip_serialized_tensor(source);
            if (version >= 3)
                appearance_skip(source, uint64_t{static_cast<uint32_t>(images)} * sizeof(int64_t));
        }
    } // namespace

    geosun::splat::Result<CheckpointAppearance> load_checkpoint_appearance(
        std::istream& source, const uint64_t source_bytes) {
        const auto failure = [](std::string detail) {
            return geosun::splat::make_error(geosun::splat::ErrorInit{
                .code = geosun::splat::ErrorCode::DataLoss,
                .domain = geosun::splat::ErrorDomain::Training,
                .user_message = "Could not restore appearance correction.",
                .detail = std::move(detail),
                .detection = LFS_SOURCE_SITE_CURRENT(),
            });
        };
        try {
            auto header = geosun::splat::core::load_checkpoint_header(source, source_bytes);
            if (!header)
                return failure(header.error());
            CheckpointAppearance result;
            if (!has_flag(header->flags, CheckpointFlags::HAS_PPISP))
                return result;
            source.seekg(sizeof(CheckpointHeader));
            const auto name_bytes = appearance_read<uint32_t>(source);
            if (name_bytes == 0 || name_bytes > geosun::splat::core::MAX_CHECKPOINT_STRATEGY_NAME_BYTES)
                return failure("Invalid appearance checkpoint strategy name");
            std::string strategy(name_bytes, '\0');
            geosun::splat::core::serialization_detail::read_exact(source, strategy.data(), name_bytes, "appearance strategy name");
            geosun::splat::core::SplatData::skip_serialized(source);
            appearance_skip_strategy(source, strategy);
            if (has_flag(header->flags, CheckpointFlags::HAS_BILATERAL_GRID))
                appearance_skip_grid(source);
            result.ppisp = std::make_unique<PPISP>(1);
            result.ppisp->deserialize(source);
            // Publish the restored tensors to the viewport thread only after upload.
            LFS_CUDA_CHECK(cudaDeviceSynchronize());
            return result;
        } catch (const std::exception& error) {
            return geosun::splat::make_error(geosun::splat::ErrorInit{
                .code = geosun::splat::ErrorCode::DataLoss,
                .domain = geosun::splat::ErrorDomain::Training,
                .user_message = "Could not restore appearance correction.",
                .detail = error.what(),
                .detection = LFS_SOURCE_SITE_CURRENT(),
            });
        }
    }

    geosun::splat::Result<CheckpointStreamResult>
    serialize_checkpoint(
        std::ostream& destination,
        const int iteration,
        const IStrategy& strategy,
        const geosun::splat::core::param::TrainingParameters& params,
        const BilateralGrid* bilateral_grid,
        const PPISP* ppisp,
        const CalibrationCorrection* calibration_correction,
        const BackgroundSH* skybox,
        const BilateralGrid* camera_light_grid,
        const CameraVeilingGlare* camera_veiling_glare) {
        try {
            if (iteration < 0) {
                return checkpoint_stream_error(
                    geosun::splat::ErrorCode::InvalidArgument,
                    "Cannot serialize checkpoint: iteration is negative",
                    LFS_SOURCE_SITE_CURRENT());
            }
            if (!params.add_splat_paths.empty() &&
                !params.add_splat_freeze.empty() &&
                params.add_splat_paths.size() !=
                    params.add_splat_freeze.size()) {
                return checkpoint_stream_error(
                    geosun::splat::ErrorCode::InvalidArgument,
                    "Cannot serialize checkpoint: add_splat_freeze count "
                    "does not match add_splat_paths",
                    LFS_SOURCE_SITE_CURRENT());
            }

            const auto& model = strategy.get_model();
            if (model.size() <= 0 ||
                static_cast<std::uint64_t>(model.size()) >
                    geosun::splat::core::MAX_CHECKPOINT_GAUSSIANS) {
                return checkpoint_stream_error(
                    geosun::splat::ErrorCode::InvalidArgument,
                    "Cannot serialize checkpoint: Gaussian count is out of bounds",
                    LFS_SOURCE_SITE_CURRENT());
            }
            CheckpointHeader header{};
            header.iteration = iteration;
            header.num_gaussians =
                static_cast<std::uint32_t>(model.size());
            header.sh_degree = model.get_max_sh_degree();
            header.flags = CheckpointFlags::NONE;
            if (bilateral_grid)
                header.flags =
                    header.flags |
                    CheckpointFlags::HAS_BILATERAL_GRID;
            if (ppisp)
                header.flags =
                    header.flags | CheckpointFlags::HAS_PPISP;

            const auto header_pos = destination.tellp();
            header.version = geosun::splat::core::CHECKPOINT_VERSION_FIELDWISE_CONFIGS;
            if (header_pos == std::streampos(-1)) {
                return checkpoint_stream_error(
                    geosun::splat::ErrorCode::FailedPrecondition,
                    "Cannot serialize checkpoint: destination is not seekable",
                    LFS_SOURCE_SITE_CURRENT());
            }
            destination.write(
                reinterpret_cast<const char*>(&header),
                sizeof(header));

            const char* const strategy_type =
                strategy.strategy_type();
            const auto type_bytes = std::strlen(strategy_type);
            if (type_bytes == 0 ||
                type_bytes >
                    geosun::splat::core::MAX_CHECKPOINT_STRATEGY_NAME_BYTES) {
                return checkpoint_stream_error(
                    geosun::splat::ErrorCode::InvalidArgument,
                    "Cannot serialize checkpoint: strategy name is out of bounds",
                    LFS_SOURCE_SITE_CURRENT());
            }
            const auto type_len =
                static_cast<std::uint32_t>(type_bytes);
            destination.write(
                reinterpret_cast<const char*>(&type_len),
                sizeof(type_len));
            destination.write(strategy_type, type_len);

            model.serialize(destination);
            strategy.serialize(destination);

            if (bilateral_grid) {
                bilateral_grid->serialize(destination);
                LOG_DEBUG(
                    "Bilateral grid state staged (step={}, lr={:.2e})",
                    bilateral_grid->get_step(),
                    bilateral_grid->get_lr());
            }
            if (ppisp) {
                ppisp->serialize(destination);
                LOG_DEBUG(
                    "PPISP state staged (step={}, lr={:.2e})",
                    ppisp->get_step(), ppisp->get_lr());
            }
            const auto params_pos = destination.tellp();
            if (params_pos == std::streampos(-1)) {
                return checkpoint_stream_error(
                    geosun::splat::ErrorCode::DataLoss,
                    "Cannot serialize checkpoint: cannot locate parameter JSON",
                    LFS_SOURCE_SITE_CURRENT());
            }
            nlohmann::json params_json;
            params_json["optimization"] =
                params.optimization.to_json();
            params_json["dataset"] = params.dataset.to_json();
            if (params.depth_anchor_seed_v1)
                params_json["depth_anchor_seed_v1"] = *params.depth_anchor_seed_v1;
            if (params.init_path) {
                params_json["init_path"] = *params.init_path;
            }
            if (params.cropbox) {
                params_json["cropbox"] = *params.cropbox;
                if (params.cropbox_rotation) {
                    params_json["cropbox_rotation"] = *params.cropbox_rotation;
                }
            }
            if (params.exclude_frozen_add_splats_from_export) {
                params_json["exclude_frozen_add_splats_from_export"] =
                    true;
            }
            if (params.freeze_lr_scale != 0.0f) {
                params_json["freeze_lr_scale"] =
                    params.freeze_lr_scale;
            }
            if (!params.disabled_camera_uids.empty()) {
                params_json["disabled_camera_uids"] =
                    params.disabled_camera_uids;
            }
            const auto paths_to_utf8 =
                [](const std::vector<std::filesystem::path>& paths) {
                    auto array = nlohmann::json::array();
                    for (const auto& path : paths) {
                        array.push_back(
                            geosun::splat::core::path_to_utf8(path));
                    }
                    return array;
                };
            if (!params.view_paths.empty()) {
                params_json["view_paths"] =
                    paths_to_utf8(params.view_paths);
            }
            if (!params.add_splat_paths.empty()) {
                params_json["add_splat_paths"] =
                    paths_to_utf8(params.add_splat_paths);
            }
            if (!params.add_splat_freeze.empty()) {
                params_json["add_splat_freeze"] =
                    params.add_splat_freeze;
            }

            const std::string params_text = params_json.dump();
            destination.write(
                params_text.data(),
                static_cast<std::streamsize>(params_text.size()));
            const auto json_end = destination.tellp();
            if (params.optimization.calibration_correction && calibration_correction) {
                write_trailing_block(destination, CALIBRATION_CORRECTION_TAG,
                                     [&](std::ostream& os) { os << calibration_correction->field(); });
            }
            if (skybox && (params.optimization.bg_mode == geosun::splat::core::param::BackgroundMode::Skybox ||
                           skybox->step_count() > 0)) {
                write_trailing_block(destination, SKYBOX_BACKGROUND_TAG,
                                     [&](std::ostream& os) { skybox->serialize(os); });
            }
            if (strategy.has_trailing_state()) {
                write_trailing_block(destination, STRATEGY_STATE_TAG,
                                     [&](std::ostream& os) { strategy.serialize_trailing_state(os); });
            }
            if (camera_light_grid) {
                write_trailing_block(destination, CAMERA_LIGHT_GRID_TAG,
                                     [&](std::ostream& os) { camera_light_grid->serialize(os); });
            }
            if (camera_veiling_glare) {
                write_trailing_block(destination, CAMERA_VEILING_GLARE_TAG,
                                     [&](std::ostream& os) { camera_veiling_glare->serialize(os); });
            }
            const auto end_pos = destination.tellp();
            if (!destination ||
                json_end == std::streampos(-1) ||
                end_pos == std::streampos(-1) ||
                json_end < params_pos ||
                end_pos < json_end) {
                return checkpoint_stream_error(
                    geosun::splat::ErrorCode::DataLoss,
                    "Cannot serialize checkpoint: destination write failed",
                    LFS_SOURCE_SITE_CURRENT());
            }

            header.params_json_offset =
                static_cast<std::uint64_t>(
                    static_cast<std::streamoff>(params_pos));
            header.params_json_size =
                static_cast<std::uint64_t>(json_end - params_pos);
            destination.seekp(header_pos);
            destination.write(
                reinterpret_cast<const char*>(&header),
                sizeof(header));
            destination.seekp(end_pos);
            if (!destination) {
                return checkpoint_stream_error(
                    geosun::splat::ErrorCode::DataLoss,
                    "Cannot serialize checkpoint: header finalization failed",
                    LFS_SOURCE_SITE_CURRENT());
            }

            return CheckpointStreamResult{
                .header = header,
                .bytes = static_cast<std::uint64_t>(
                    static_cast<std::streamoff>(end_pos)),
            };
        } catch (const std::exception& error) {
            // LFS-CENSUS-OK(empty-catch): normalize the exception into a typed checkpoint error.
            const bool layout_changed =
                std::string_view(error.what()).find("layout changed") !=
                std::string_view::npos;
            return checkpoint_stream_error(
                layout_changed
                    ? geosun::splat::ErrorCode::FailedPrecondition
                    : geosun::splat::ErrorCode::Internal,
                std::string("Serialize checkpoint failed: ") +
                    error.what(),
                LFS_SOURCE_SITE_CURRENT());
        }
    }

    std::expected<int, std::string> load_checkpoint(
        const std::filesystem::path& path,
        IStrategy& strategy,
        geosun::splat::core::param::TrainingParameters& params,
        BilateralGrid* bilateral_grid,
        PPISP* ppisp,
        geosun::splat::core::SplatTensorAllocator tensor_allocator,
        CalibrationCorrection* calibration_correction,
        BackgroundSH* skybox,
        BilateralGrid* camera_light_grid,
        CameraVeilingGlare* camera_veiling_glare) {
        std::ifstream file;
        if (!geosun::splat::core::open_file_for_read(
                path, std::ios::binary, file)) {
            return std::unexpected(
                "Failed to open: " +
                geosun::splat::core::path_to_utf8(path));
        }

        std::error_code size_error;
        const auto file_size =
            geosun::splat::core::native_fs::file_size(path, size_error);
        if (size_error) {
            return std::unexpected(
                "Failed to inspect checkpoint size: " +
                size_error.message());
        }
        return load_checkpoint(
            file, file_size, strategy, params, bilateral_grid,
            ppisp,
            std::move(tensor_allocator),
            geosun::splat::core::path_to_utf8(path), nullptr,
            calibration_correction, skybox,
            camera_light_grid, camera_veiling_glare);
    }

    CheckpointLoadResult load_checkpoint(
        std::istream& file,
        const std::uint64_t file_size,
        IStrategy& strategy,
        geosun::splat::core::param::TrainingParameters& params,
        BilateralGrid* bilateral_grid,
        PPISP* ppisp,
        geosun::splat::core::SplatTensorAllocator tensor_allocator,
        const std::string_view source_name,
        geosun::splat::core::SplatData* preloaded_model,
        CalibrationCorrection* calibration_correction,
        BackgroundSH* skybox,
        BilateralGrid* camera_light_grid,
        CameraVeilingGlare* camera_veiling_glare) {
        try {
            const auto load_started = std::chrono::steady_clock::now();
            const auto milliseconds = [](const auto begin, const auto end) {
                return std::chrono::duration<double, std::milli>(end - begin).count();
            };
            CheckpointHeader header{};
            file.read(reinterpret_cast<char*>(&header), sizeof(header));
            if (!file)
                return std::unexpected("Invalid checkpoint: truncated header");
            if (auto validation = geosun::splat::core::validate_checkpoint_header(header, file_size); !validation)
                return std::unexpected(validation.error());
            if (header.sh_degree > 0) {
                return std::unexpected(
                    std::format("Unsupported checkpoint: SH degree {} is not supported for training resume (SH0 only)",
                                header.sh_degree));
            }

            // Verify strategy compatibility
            uint32_t type_len = 0;
            file.read(reinterpret_cast<char*>(&type_len), sizeof(type_len));
            if (!file)
                return std::unexpected("Invalid checkpoint: truncated strategy name length");
            if (type_len == 0 || type_len > geosun::splat::core::MAX_CHECKPOINT_STRATEGY_NAME_BYTES)
                return std::unexpected("Invalid checkpoint: strategy name length is out of bounds");
            const auto type_offset = file.tellg();
            if (type_offset == std::streampos(-1) ||
                (header.params_json_size > 0 &&
                 (static_cast<uint64_t>(static_cast<std::streamoff>(type_offset)) > header.params_json_offset ||
                  type_len > header.params_json_offset -
                                 static_cast<uint64_t>(static_cast<std::streamoff>(type_offset))))) {
                return std::unexpected("Invalid checkpoint: strategy name overlaps parameter JSON");
            }
            std::string saved_type(type_len, '\0');
            file.read(saved_type.data(), type_len);
            if (!file)
                return std::unexpected("Invalid checkpoint: truncated strategy name");

            if (saved_type != strategy.strategy_type()) {
                return std::unexpected("Strategy mismatch: '" + saved_type +
                                       "' vs '" + strategy.strategy_type() + "'");
            }

            // Load params from checkpoint up front so strategy internals can be synced before deserialization.
            const auto strategy_state_pos = file.tellg();
            auto loaded_params = params;
            auto saved_optimization = loaded_params.optimization;
            if (header.params_json_size > 0) {
                file.seekg(static_cast<std::streamoff>(header.params_json_offset));
                std::string params_str(header.params_json_size, '\0');
                file.read(params_str.data(), static_cast<std::streamsize>(header.params_json_size));
                if (!file)
                    return std::unexpected("Invalid checkpoint: truncated parameter JSON");

                const auto cli_data_path =
                    loaded_params.dataset.data_path;
                const auto cli_output_path =
                    loaded_params.dataset.output_path;
                const auto cli_output_name =
                    loaded_params.dataset.output_name;
                const auto runtime_headless =
                    loaded_params.optimization.headless;
                const auto runtime_auto_train =
                    loaded_params.optimization.auto_train;
                const auto runtime_config_file =
                    loaded_params.optimization.config_file;
                const auto cli_iterations_set =
                    loaded_params.cli_iterations_set;
                const auto cli_iterations =
                    loaded_params.optimization.iterations;
                const auto cli_bg_color_set =
                    loaded_params.cli_bg_color_set;
                const auto cli_bg_color =
                    loaded_params.optimization.bg_color;

                loaded_params = geosun::splat::core::parse_checkpoint_params_json(params_str, std::move(loaded_params));
                saved_optimization = loaded_params.optimization;

                if (!cli_data_path.empty())
                    loaded_params.dataset.data_path = cli_data_path;
                if (!cli_output_path.empty())
                    loaded_params.dataset.output_path = cli_output_path;
                if (!cli_output_name.empty())
                    loaded_params.dataset.output_name = cli_output_name;
                loaded_params.optimization.headless =
                    runtime_headless;
                loaded_params.optimization.auto_train =
                    runtime_auto_train;
                loaded_params.optimization.config_file =
                    runtime_config_file;
                if (cli_iterations_set)
                    loaded_params.optimization.iterations =
                        cli_iterations;
                loaded_params.cli_iterations_set =
                    cli_iterations_set;
                if (cli_bg_color_set)
                    loaded_params.optimization.bg_color =
                        cli_bg_color;
                loaded_params.cli_bg_color_set =
                    cli_bg_color_set;
                geosun::splat::core::param::apply_explicit_training_overrides(
                    loaded_params, loaded_params.overrides);
            } else {
                loaded_params.depth_anchor_seed_v1.reset();
            }
            if (loaded_params.optimization.max_cap < 0)
                return std::unexpected("Invalid checkpoint parameters: max_cap must be nonnegative");
            if (static_cast<uint64_t>(loaded_params.optimization.max_cap) >
                geosun::splat::core::MAX_CHECKPOINT_GAUSSIANS) {
                return std::unexpected("Invalid checkpoint parameters: max_cap exceeds checkpoint limit");
            }
            if (const auto parameter_error = loaded_params.optimization.validate(); !parameter_error.empty())
                return std::unexpected("Invalid checkpoint parameters: " + parameter_error);
            if (const auto parameter_error = loaded_params.dataset.validate(); !parameter_error.empty())
                return std::unexpected("Invalid checkpoint dataset parameters: " + parameter_error);
            if (!(loaded_params.freeze_lr_scale >= 0.0f && loaded_params.freeze_lr_scale <= 1.0f)) {
                return std::unexpected("Invalid checkpoint parameters: freeze_lr_scale must be within [0, 1]");
            }
            file.clear();
            file.seekg(strategy_state_pos);
            if (!file)
                throw std::runtime_error("Invalid checkpoint: cannot seek to model state");

            // Parse into an isolated state graph. Nothing reachable from the live
            // trainer is changed until every model, strategy, and component field
            // has passed its byte budget and logical schema checks.
            const size_t target_capacity =
                loaded_params.optimization.max_cap > 0
                    ? std::max<std::size_t>(static_cast<std::size_t>(loaded_params.optimization.max_cap),
                                            static_cast<std::size_t>(header.num_gaussians))
                    : 0;
            const auto splat_started = std::chrono::steady_clock::now();
            geosun::splat::core::SplatData loaded_model;
            bool reused_preloaded_model = false;
            if (preloaded_model) {
                if (static_cast<uint64_t>(preloaded_model->size()) != header.num_gaussians)
                    throw std::runtime_error("Invalid checkpoint: preloaded model count does not match header");
                if (preloaded_model->get_max_sh_degree() != header.sh_degree)
                    throw std::runtime_error("Invalid checkpoint: preloaded model SH degree does not match header");
                geosun::splat::core::SplatData::skip_serialized(file);
                loaded_model = std::move(*preloaded_model);
                reused_preloaded_model = true;
                // A preloaded model is a plain copy of the scene's, and the commit below swaps it into the scene
                // while the viewer may draw; the viewer renders only tensors in the caller's storage.
                if (auto migrated = migrateTrainingModelToAllocator(loaded_params, loaded_model, tensor_allocator);
                    !migrated) {
                    throw std::runtime_error(migrated.error());
                }
            } else {
                loaded_model.deserialize(
                    file,
                    make_checkpoint_tensor_allocator(std::move(tensor_allocator), target_capacity));
            }
            if (static_cast<uint64_t>(loaded_model.size()) != header.num_gaussians)
                throw std::runtime_error("Invalid checkpoint: model count does not match header");
            if (loaded_model.get_max_sh_degree() != header.sh_degree)
                throw std::runtime_error("Invalid checkpoint: model SH degree does not match header");
            const auto splat_finished = std::chrono::steady_clock::now();

            auto loaded_strategy = std::make_unique<MRNF>(loaded_model);
            // Dataset-derived state belongs to the candidate too: MRNF builds
            // its camera hull and far-field mask during initialization. Adopting
            // a candidate without cameras would disable those protections.
            loaded_strategy->set_training_dataset(strategy.get_training_dataset());
            // The saved strategy state fits the cap it was saved under; the trainer cuts the rows over a lower one once loaded.
            auto strategy_params = loaded_params.optimization;
            if (strategy_params.max_cap > 0 &&
                (saved_optimization.max_cap == 0 || saved_optimization.max_cap > strategy_params.max_cap))
                strategy_params.max_cap = saved_optimization.max_cap;
            auto* checkpoint_adopter = dynamic_cast<ICheckpointStateAdopter*>(&strategy);
            if (checkpoint_adopter && checkpoint_adopter->has_checkpoint_runtime_state())
                loaded_strategy->initialize(strategy_params);
            else
                loaded_strategy->set_optimization_params(strategy_params);
            const auto strategy_initialized_at = std::chrono::steady_clock::now();
            loaded_strategy->deserialize(file);
            const auto strategy_deserialized_at = std::chrono::steady_clock::now();
            if (!checkpoint_adopter || !checkpoint_adopter->can_adopt_checkpoint_state(*loaded_strategy)) {
                throw std::runtime_error(
                    "Strategy does not support transactional checkpoint state adoption");
            }
            // Cold load (model-only, no optimizer constructed) is valid: the regression
            // allocator path and early resume scaffolding never call initialize(). Do not
            // dereference get_optimizer() unless the loaded strategy actually owns one.
            if (auto* loaded_adopter = dynamic_cast<ICheckpointStateAdopter*>(loaded_strategy.get());
                loaded_adopter && loaded_adopter->has_checkpoint_runtime_state()) {
                loaded_strategy->get_optimizer().set_frozen_lr_scale(loaded_params.freeze_lr_scale);
            }

            std::unique_ptr<BilateralGrid> loaded_bilateral_grid;
            std::unique_ptr<PPISP> loaded_ppisp;

            // Bilateral grid (if present in checkpoint)
            if (has_flag(header.flags, CheckpointFlags::HAS_BILATERAL_GRID)) {
                auto parsed = std::make_unique<BilateralGrid>(1, 1, 1, 1, 1);
                parsed->deserialize(file);
                if (bilateral_grid)
                    loaded_bilateral_grid = std::move(parsed);
                else
                    LOG_WARN("Checkpoint has bilateral grid but none provided - skipping data");
            } else if (bilateral_grid) {
                LOG_WARN("Bilateral grid requested but not in checkpoint - using fresh state");
            }

            // PPISP (if present in checkpoint)
            if (has_flag(header.flags, CheckpointFlags::HAS_PPISP)) {
                auto parsed = std::make_unique<PPISP>(1);
                parsed->deserialize(file);
                if (ppisp)
                    loaded_ppisp = std::move(parsed);
                else
                    LOG_WARN("Checkpoint has PPISP but none provided - skipping data");
            } else if (ppisp) {
                LOG_WARN("PPISP requested but not in checkpoint - using fresh state");
            }

            // Files with the flag carry the field as a bare tensor in front of the parameter JSON.
            core::Tensor loaded_correction;
            if (has_flag(header.flags, CheckpointFlags::HAS_CALIBRATION_CORRECTION)) {
                if (calibration_correction)
                    file >> loaded_correction;
                else
                    core::serialization_detail::skip_serialized_tensor(file);
            }

            // Reserve capacity for densification after the checkpoint params are resolved.
            if (header.params_json_size > 0) {
                const auto serialized_state_end = file.tellg();
                if (serialized_state_end == std::streampos(-1) ||
                    static_cast<uint64_t>(static_cast<std::streamoff>(serialized_state_end)) !=
                        header.params_json_offset) {
                    throw std::runtime_error("Invalid checkpoint: serialized state does not end at parameter JSON");
                }
            } else if (!file) {
                throw std::runtime_error("Invalid checkpoint: truncated serialized state");
            }

            // The field only continues a fit, so a damaged block costs the field and nothing else.
            if (calibration_correction && !has_flag(header.flags, CheckpointFlags::HAS_CALIBRATION_CORRECTION) &&
                seek_calibration_correction_block(file, header, file_size)) {
                try {
                    loaded_correction = read_calibration_correction_block(file, file_size);
                } catch (const std::exception& error) {
                    LOG_WARN("Calibration correction checkpoint block is damaged ({}); starting from zero", error.what());
                    loaded_correction = {};
                }
            }
            if (calibration_correction && loaded_correction.is_valid() &&
                (loaded_correction.shape() != calibration_correction->field().shape() ||
                 loaded_correction.dtype() != core::DataType::Float32)) {
                LOG_WARN("Calibration correction checkpoint grid or camera count differs; starting from zero");
                loaded_correction = {};
            }
            if (loaded_correction.is_valid())
                loaded_correction = loaded_correction.cuda();

            // The sky only continues a fit as well: a damaged block restarts it from grey.
            std::optional<BackgroundSH::State> loaded_skybox;
            if (skybox && seek_trailing_block(file, header, file_size, SKYBOX_BACKGROUND_TAG)) {
                try {
                    loaded_skybox = read_skybox_block(file, file_size);
                } catch (const std::exception& error) {
                    LOG_WARN("Sky background checkpoint block is damaged ({}); starting from a grey sky", error.what());
                    loaded_skybox.reset();
                }
            }

            // Strategy state newer than its section also only continues a fit: a damaged block restarts it.
            if (seek_trailing_block(file, header, file_size, STRATEGY_STATE_TAG)) {
                try {
                    read_strategy_state_block(file, file_size, *loaded_strategy);
                } catch (const std::exception& error) {
                    LOG_WARN("Strategy checkpoint block is damaged ({}); that state starts over", error.what());
                }
            }

            std::unique_ptr<BilateralGrid> loaded_camera_light_grid;
            bool restored_camera_light_grid = false;
            if (camera_light_grid) {
                if (seek_trailing_block(file, header, file_size, CAMERA_LIGHT_GRID_TAG)) {
                    try {
                        auto parsed = read_trailing_component_block<BilateralGrid>(
                            file, file_size, "camera light grid",
                            []() { return std::make_unique<BilateralGrid>(1, 1, 1, 1, 1); });
                        if (parsed->num_images() == camera_light_grid->num_images() &&
                            parsed->parameterization() == camera_light_grid->parameterization()) {
                            loaded_camera_light_grid = std::move(parsed);
                            restored_camera_light_grid = true;
                        } else {
                            LOG_WARN("CameraLightGrid checkpoint camera count or parameterization differs; starting from identity");
                        }
                    } catch (const std::exception& error) {
                        LOG_WARN("CameraLightGrid checkpoint block is damaged ({}); starting from identity", error.what());
                    }
                }
                if (!loaded_camera_light_grid) {
                    loaded_camera_light_grid = std::make_unique<BilateralGrid>(
                        camera_light_grid->num_images(),
                        camera_light_grid->grid_width(),
                        camera_light_grid->grid_height(),
                        camera_light_grid->grid_guidance(),
                        std::max(1, static_cast<int>(loaded_params.optimization.iterations)),
                        camera_light_grid->get_config(),
                        camera_light_grid->parameterization());
                }
            }

            std::unique_ptr<CameraVeilingGlare> loaded_camera_veiling_glare;
            if (camera_veiling_glare &&
                seek_trailing_block(file, header, file_size, CAMERA_VEILING_GLARE_TAG)) {
                try {
                    auto parsed = read_trailing_component_block<CameraVeilingGlare>(
                        file, file_size, "camera veiling glare",
                        []() { return std::make_unique<CameraVeilingGlare>(); });
                    if (parsed->num_cameras() == camera_veiling_glare->num_cameras()) {
                        loaded_camera_veiling_glare = std::move(parsed);
                    } else {
                        LOG_WARN("CameraVeilingGlare checkpoint camera count differs ({} vs {}); starting from zero",
                                 parsed->num_cameras(), camera_veiling_glare->num_cameras());
                    }
                } catch (const std::exception& error) {
                    LOG_WARN("CameraVeilingGlare checkpoint block is damaged ({}); starting from zero", error.what());
                }
            }

            const size_t max_cap = static_cast<size_t>(loaded_params.optimization.max_cap);
            if (max_cap > loaded_model.size()) {
                LOG_DEBUG("Reserving capacity: {} (current: {})", max_cap, loaded_model.size());
                loaded_model.reserve_capacity(max_cap);
                loaded_strategy->reserve_optimizer_capacity(max_cap);
            }

            if (bilateral_grid && loaded_bilateral_grid &&
                bilateral_grid->parameterization() != loaded_bilateral_grid->parameterization()) {
                throw std::runtime_error(
                    std::string("BilateralGrid parameterization mismatch: checkpoint is ") +
                    bilateral_grid_parameterization_name(loaded_bilateral_grid->parameterization()) +
                    ", current is " +
                    bilateral_grid_parameterization_name(bilateral_grid->parameterization()));
            }

            static_assert(std::is_nothrow_swappable_v<geosun::splat::core::param::TrainingParameters>);
            static_assert(std::is_nothrow_move_assignable_v<geosun::splat::core::SplatData>);

            // All remaining operations transfer already-owned storage and cannot
            // allocate. The live state therefore changes as one commit boundary.
            std::swap(params, loaded_params);
            strategy.get_model() = std::move(loaded_model);
            checkpoint_adopter->adopt_checkpoint_state(*loaded_strategy);
            if (loaded_bilateral_grid) {
                bilateral_grid->adopt_checkpoint_state(*loaded_bilateral_grid);
                LOG_INFO("Bilateral grid restored (step={}, lr={:.2e})",
                         bilateral_grid->get_step(), bilateral_grid->get_lr());
            }
            if (loaded_ppisp) {
                ppisp->adopt_checkpoint_state(*loaded_ppisp);
                LOG_INFO("PPISP restored (step={}, lr={:.2e})", ppisp->get_step(), ppisp->get_lr());
            }
            if (calibration_correction) {
                if (loaded_correction.is_valid())
                    calibration_correction->field() = std::move(loaded_correction);
                else
                    calibration_correction->field().zero_();
            }
            if (skybox) {
                if (loaded_skybox) {
                    skybox->adopt(std::move(*loaded_skybox));
                    LOG_INFO("Sky background restored (degree {}, step {})", skybox->degree(), skybox->step_count());
                } else {
                    skybox->reset();
                }
            }
            if (camera_light_grid && loaded_camera_light_grid) {
                camera_light_grid->adopt_checkpoint_state(*loaded_camera_light_grid);
                if (restored_camera_light_grid) {
                    LOG_INFO("CameraLightGrid restored (step={}, lr={:.2e})",
                             camera_light_grid->get_step(), camera_light_grid->get_lr());
                } else {
                    LOG_INFO("CameraLightGrid reset to identity (not present in checkpoint)");
                }
            }
            if (camera_veiling_glare) {
                if (loaded_camera_veiling_glare) {
                    camera_veiling_glare->adopt_checkpoint_state(*loaded_camera_veiling_glare);
                    LOG_INFO("CameraVeilingGlare restored ({} cameras)", camera_veiling_glare->num_cameras());
                } else {
                    camera_veiling_glare->reset();
                    LOG_INFO("CameraVeilingGlare reset to zero (not present in checkpoint)");
                }
            }

            LOG_INFO("Checkpoint loaded: {} ({} Gaussians, iter {})",
                     source_name, header.num_gaussians, header.iteration);
            LOG_DEBUG(
                "Checkpoint load stages: source={} gaussians={} model_reuse={} splat={:.3f} ms strategy_init={:.3f} ms strategy_deserialize={:.3f} ms commit={:.3f} ms total={:.3f} ms",
                source_name,
                header.num_gaussians,
                reused_preloaded_model ? "yes" : "no",
                milliseconds(splat_started, splat_finished),
                milliseconds(splat_finished, strategy_initialized_at),
                milliseconds(strategy_initialized_at, strategy_deserialized_at),
                milliseconds(strategy_deserialized_at, std::chrono::steady_clock::now()),
                milliseconds(load_started, std::chrono::steady_clock::now()));
            return header.iteration;

        } catch (const std::exception& e) {
            return std::unexpected(std::string("Load checkpoint failed: ") + e.what());
        } catch (...) {
            return std::unexpected("Load checkpoint failed: unknown exception");
        }
    }

} // namespace geosun::splat::training
