/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

/**
 * @file checkpoint.hpp
 * @brief Embedded checkpoint serialization and legacy .resume import
 *
 * Format types and read-only functions live in core/checkpoint_format.hpp.
 * This header provides embedded serialization and import-only loading that
 * depend on training types (IStrategy, BilateralGrid, PPISP).
 */

#include "core/checkpoint_format.hpp"
#include "core/error.hpp"
#include "core/parameters.hpp"
#include "core/skybox_sh_snapshot.hpp"
#include <cstdint>
#include <expected>
#include <filesystem>
#include <iosfwd>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

namespace geosun::splat::training {

    class IStrategy;
    class BilateralGrid;
    class CameraVeilingGlare;
    class PPISP;
    class CalibrationCorrection;
    class BackgroundSH;

    struct CheckpointAppearance {
        std::unique_ptr<PPISP> ppisp;
    };

    // Read appearance from an existing CKPT stream without restoring the model,
    // optimizer or live trainer. No checkpoint bytes are changed.
    [[nodiscard]] geosun::splat::Result<CheckpointAppearance> load_checkpoint_appearance(
        std::istream& source, std::uint64_t source_bytes);

    struct CheckpointStreamResult {
        geosun::splat::core::CheckpointHeader header;
        std::uint64_t bytes = 0;
    };

    // Serialize the exact LFKP stream to a seekable destination (.resume checkpoint).
    [[nodiscard]] geosun::splat::Result<CheckpointStreamResult>
    serialize_checkpoint(
        std::ostream& destination,
        int iteration,
        const IStrategy& strategy,
        const geosun::splat::core::param::TrainingParameters& params,
        const BilateralGrid* bilateral_grid,
        const PPISP* ppisp,
        const CalibrationCorrection* calibration_correction = nullptr,
        const BackgroundSH* skybox = nullptr,
        const BilateralGrid* camera_light_grid = nullptr,
        const CameraVeilingGlare* camera_veiling_glare = nullptr);

    /// True when the checkpoint carries a calibration correction field. Moves the read position of `source`.
    [[nodiscard]] bool checkpoint_has_calibration_correction(
        std::istream& source, std::uint64_t source_bytes, const geosun::splat::core::CheckpointHeader& header);

    /// True when the checkpoint carries a learned skybox trailing block. Moves the read position of `source`.
    [[nodiscard]] bool checkpoint_has_skybox(
        std::istream& source, std::uint64_t source_bytes, const geosun::splat::core::CheckpointHeader& header);

    /// Reads the learned skybox coefficients from a checkpoint stream without loading the model or optimizer.
    /// Returns std::nullopt when the checkpoint has no skybox block or the block is damaged.
    [[nodiscard]] std::optional<geosun::splat::core::SkyboxSHSnapshot> load_checkpoint_skybox(
        std::istream& source, std::uint64_t source_bytes, const geosun::splat::core::CheckpointHeader& header);

    /// Import a standalone legacy checkpoint.
    std::expected<int, std::string> load_checkpoint(
        const std::filesystem::path& path,
        IStrategy& strategy,
        geosun::splat::core::param::TrainingParameters& params,
        BilateralGrid* bilateral_grid,
        PPISP* ppisp,
        geosun::splat::core::SplatTensorAllocator tensor_allocator = {},
        CalibrationCorrection* calibration_correction = nullptr,
        BackgroundSH* skybox = nullptr,
        BilateralGrid* camera_light_grid = nullptr,
        CameraVeilingGlare* camera_veiling_glare = nullptr);
    using CheckpointLoadResult = decltype(load_checkpoint(
        std::filesystem::path{},
        std::declval<IStrategy&>(),
        std::declval<
            geosun::splat::core::param::TrainingParameters&>(),
        nullptr, nullptr));

    /// Load a complete checkpoint from a bounded, seekable CKPT stream.
    /// When `preloaded_model` is non-null it must already match the CKPT splat
    /// (count, SH degree). The loader seeks past the serialized model instead of
    /// decoding it a second time and moves `preloaded_model` into the isolated
    /// load graph so training tensors stay identical to a cold deserialize.
    /// A checkpoint without a calibration correction, or with a damaged one, leaves `calibration_correction` at
    /// its zero field. Likewise a checkpoint without a sky background, or with a damaged one, resets `skybox` to
    /// its grey start.
    CheckpointLoadResult load_checkpoint(
        std::istream& source,
        std::uint64_t source_bytes,
        IStrategy& strategy,
        geosun::splat::core::param::TrainingParameters& params,
        BilateralGrid* bilateral_grid,
        PPISP* ppisp,
        geosun::splat::core::SplatTensorAllocator tensor_allocator = {},
        std::string_view source_name = "embedded CKPT",
        geosun::splat::core::SplatData* preloaded_model = nullptr,
        CalibrationCorrection* calibration_correction = nullptr,
        BackgroundSH* skybox = nullptr,
        BilateralGrid* camera_light_grid = nullptr,
        CameraVeilingGlare* camera_veiling_glare = nullptr);

} // namespace geosun::splat::training
