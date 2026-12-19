/* SPDX-FileCopyrightText: 2026 Geosun
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/export.hpp"

#include <filesystem>
#include <optional>
#include <string_view>

namespace geosun::splat::core {

    /**
     * Configure process-wide log destination overrides resolved from CLI options.
     * Priority for log directory resolution:
     * 1. Explicit `--log-file` parent directory
     * 2. `GSPLAT_LOG_DIR` environment variable
     * 3. `<output_dir>/logs` when `-o/--output-path` is specified
     * 4. `<exe_dir>/logs`
     *
     * Returns std::nullopt when no candidate directory can be created/written.
     */
    LFS_LOGGER_API void configure_runtime_log_paths(
        const std::filesystem::path& explicit_log_file,
        const std::filesystem::path& output_dir);

    /** Reset configured runtime log path overrides (intended for tests). */
    LFS_LOGGER_API void reset_runtime_log_paths() noexcept;

    /**
     * Resolve the writable log directory according to the priority rules above.
     * Passing a non-empty `output_dir` overrides the configured output directory
     * for this lookup only.
     */
    [[nodiscard]] LFS_LOGGER_API std::optional<std::filesystem::path>
    resolve_log_directory(const std::filesystem::path& output_dir = {});

    /** Resolve the active writable log directory using configured overrides. */
    [[nodiscard]] LFS_LOGGER_API std::optional<std::filesystem::path>
    runtime_log_directory();

    /** Resolve the active log file path (`--log-file` or `<log_dir>/<log_filename>`). */
    [[nodiscard]] LFS_LOGGER_API std::optional<std::filesystem::path>
    runtime_log_file();

    /** Atomically replace `destination` with `contents`, returning false on failure. */
    [[nodiscard]] LFS_LOGGER_API bool
    write_text_file_atomically(const std::filesystem::path& destination,
                               std::string_view contents) noexcept;

} // namespace geosun::splat::core
