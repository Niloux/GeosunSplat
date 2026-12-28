/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/native_fs.hpp"

#include <atomic>
#include <chrono>
#include <expected>
#include <filesystem>
#include <format>
#include <string>
#include <system_error>

#ifndef _WIN32
#include <unistd.h>
#endif

namespace geosun::splat::io {

    enum class AtomicOutputTempName {
        AppendSuffix,
        PreserveExtension
    };

    inline std::filesystem::path make_atomic_temp_output_path_for_suffix(
        const std::filesystem::path& output_path,
        const std::string& suffix,
        AtomicOutputTempName name_style = AtomicOutputTempName::AppendSuffix) {
        std::filesystem::path temporary;
        if (name_style == AtomicOutputTempName::PreserveExtension && output_path.has_extension()) {
            auto temp_name = output_path.stem();
            temp_name += suffix;
            temp_name += output_path.extension();
            temporary = output_path.parent_path() / temp_name;
        } else {
            temporary = output_path;
            temporary += suffix;
        }

        if (temporary.filename().native().size() <= 255)
            return temporary;

#ifdef _WIN32
        const auto process_id = GetCurrentProcessId();
#else
        const auto process_id = ::getpid();
#endif
        auto short_name = std::filesystem::path(std::format(".lfs.{}", process_id));
        short_name += suffix;
        if (name_style == AtomicOutputTempName::PreserveExtension && output_path.has_extension())
            short_name += output_path.extension();
        return output_path.parent_path() / short_name;
    }

    inline std::filesystem::path make_atomic_temp_output_path(
        const std::filesystem::path& output_path,
        AtomicOutputTempName name_style = AtomicOutputTempName::AppendSuffix) {
        static std::atomic_uint64_t counter{0};

        const auto ticks = std::chrono::steady_clock::now().time_since_epoch().count();
#ifdef _WIN32
        const auto process_id = GetCurrentProcessId();
#else
        const auto process_id = ::getpid();
#endif
        const auto unique_suffix =
            std::format(".{}.{}.{}.tmp", ticks, process_id, counter.fetch_add(1, std::memory_order_relaxed));

        return make_atomic_temp_output_path_for_suffix(output_path, unique_suffix, name_style);
    }

    inline std::filesystem::path make_atomic_staging_path(
        const std::filesystem::path& output_path,
        const std::string& tag = ".pending") {
        static std::atomic_uint64_t seq{0};
        const auto ticks = std::chrono::steady_clock::now().time_since_epoch().count();
#ifdef _WIN32
        const auto pid = GetCurrentProcessId();
#else
        const auto pid = ::getpid();
#endif
        const std::string suffix = std::format(".{}.{}.{}{}", ticks, pid, seq.fetch_add(1, std::memory_order_relaxed), tag);
        return make_atomic_temp_output_path_for_suffix(output_path, suffix, AtomicOutputTempName::AppendSuffix);
    }

    inline void remove_file_if_exists(const std::filesystem::path& path) noexcept {
        if (path.empty()) {
            return;
        }
        std::error_code ec;
        core::native_fs::remove(path, ec);
    }

    [[nodiscard]] inline std::expected<void, std::string> publish_atomic_file(
        const std::filesystem::path& staged_path,
        const std::filesystem::path& final_path) {
#ifdef _WIN32
        const auto native_staged = core::native_fs::native_path(staged_path);
        const auto native_final = core::native_fs::native_path(final_path);
        for (int attempt = 0; attempt < 40; ++attempt) {
            if (MoveFileExW(native_staged.c_str(), native_final.c_str(),
                            MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
                return {};
            }
            const DWORD err = GetLastError();
            if (err != ERROR_ACCESS_DENIED && err != ERROR_SHARING_VIOLATION &&
                err != ERROR_LOCK_VIOLATION) {
                return std::unexpected(std::format("Atomic publish failed (Win32 error {})", static_cast<unsigned long>(err)));
            }
            Sleep(50);
        }
        return std::unexpected("Atomic publish timed out retrying MoveFileExW");
#else
        std::error_code ec;
        core::native_fs::rename(staged_path, final_path, ec);
        if (ec) {
            core::native_fs::remove(final_path, ec);
            ec.clear();
            core::native_fs::rename(staged_path, final_path, ec);
            if (ec) {
                return std::unexpected(std::format("Atomic publish failed: {}", ec.message()));
            }
        }
        return {};
#endif
    }

} // namespace geosun::splat::io
