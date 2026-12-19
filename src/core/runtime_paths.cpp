/* SPDX-FileCopyrightText: 2026 Geosun
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/runtime_paths.hpp"

#include "core/environment.hpp"
#include "core/executable_path.hpp"
#include "core/native_fs.hpp"
#include "core/path_utils.hpp"
#include "product_identity.hpp"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <format>
#include <fstream>
#include <mutex>
#include <system_error>

#ifdef _WIN32
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <unistd.h>
#endif

namespace geosun::splat::core {

    namespace {

        std::mutex g_runtime_paths_mutex;
        std::filesystem::path g_explicit_log_file;
        std::filesystem::path g_output_dir;
        std::atomic<std::uint64_t> g_temp_sequence{0};
        std::mutex g_atomic_write_mutex;

        [[nodiscard]] std::uint64_t current_process_id() noexcept {
#ifdef _WIN32
            return static_cast<std::uint64_t>(::GetCurrentProcessId());
#else
            return static_cast<std::uint64_t>(::getpid());
#endif
        }

        [[nodiscard]] bool is_writable_directory(const std::filesystem::path& dir) noexcept {
            if (dir.empty())
                return false;
            try {
                std::error_code ec;
                native_fs::create_directories(dir, ec);
                if (ec || !native_fs::is_directory(dir, ec) || ec)
                    return false;

                const auto ticks = std::chrono::steady_clock::now().time_since_epoch().count();
                const auto seq = g_temp_sequence.fetch_add(1, std::memory_order_relaxed);
                const auto probe = dir / std::format(".gsplat_write_probe_{}_{}_{}",
                                                     current_process_id(), ticks, seq);
#ifdef _WIN32
                const HANDLE h = CreateFileW(
                    native_fs::native_path(probe).c_str(),
                    GENERIC_WRITE,
                    FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                    nullptr,
                    CREATE_ALWAYS,
                    FILE_ATTRIBUTE_TEMPORARY | FILE_FLAG_DELETE_ON_CLOSE,
                    nullptr);
                if (h == INVALID_HANDLE_VALUE)
                    return false;
                CloseHandle(h);
                return true;
#else
                const int fd = ::open(probe.c_str(), O_CREAT | O_EXCL | O_WRONLY, 0600);
                if (fd < 0)
                    return false;
                ::close(fd);
                native_fs::remove(probe, ec);
                return true;
#endif
            } catch (...) {
                return false;
            }
        }

        [[nodiscard]] std::filesystem::path resolve_explicit_parent(const std::filesystem::path& file_path) {
            auto parent = file_path.parent_path();
            if (!parent.empty())
                return parent;
            std::error_code ec;
            return native_fs::current_path(ec);
        }

    } // namespace

    void configure_runtime_log_paths(
        const std::filesystem::path& explicit_log_file,
        const std::filesystem::path& output_dir) {
        const std::lock_guard lock(g_runtime_paths_mutex);
        g_explicit_log_file = explicit_log_file;
        g_output_dir = output_dir;
    }

    void reset_runtime_log_paths() noexcept {
        const std::lock_guard lock(g_runtime_paths_mutex);
        g_explicit_log_file.clear();
        g_output_dir.clear();
    }

    std::optional<std::filesystem::path>
    resolve_log_directory(const std::filesystem::path& output_dir) {
        std::filesystem::path explicit_log;
        std::filesystem::path configured_output;
        {
            const std::lock_guard lock(g_runtime_paths_mutex);
            explicit_log = g_explicit_log_file;
            configured_output = g_output_dir;
        }

        if (!explicit_log.empty()) {
            const auto candidate = resolve_explicit_parent(explicit_log);
            if (is_writable_directory(candidate))
                return candidate;
        }

        if (const auto env_dir = environment::value("GSPLAT_LOG_DIR");
            env_dir && !env_dir->empty()) {
            const auto candidate = utf8_to_path(*env_dir);
            if (is_writable_directory(candidate))
                return candidate;
        }

        const auto& effective_output = output_dir.empty() ? configured_output : output_dir;
        if (!effective_output.empty()) {
            const auto candidate = effective_output / "logs";
            if (is_writable_directory(candidate))
                return candidate;
        }

        try {
            const auto exe_dir = getExecutableDir();
            if (!exe_dir.empty()) {
                const auto candidate = exe_dir / "logs";
                if (is_writable_directory(candidate))
                    return candidate;
            }
        } catch (...) {
        }

        return std::nullopt;
    }

    std::optional<std::filesystem::path> runtime_log_directory() {
        return resolve_log_directory();
    }

    std::optional<std::filesystem::path> runtime_log_file() {
        std::filesystem::path explicit_log;
        {
            const std::lock_guard lock(g_runtime_paths_mutex);
            explicit_log = g_explicit_log_file;
        }

        if (!explicit_log.empty()) {
            if (is_writable_directory(resolve_explicit_parent(explicit_log)))
                return explicit_log;
        }

        if (const auto dir = runtime_log_directory())
            return *dir / GSPLAT_LOG_FILENAME;

        return std::nullopt;
    }

    bool write_text_file_atomically(
        const std::filesystem::path& destination,
        const std::string_view contents) noexcept {
        try {
            const std::lock_guard write_lock(g_atomic_write_mutex);
            std::error_code error;
            auto directory = destination.parent_path();
            if (directory.empty()) {
                directory = native_fs::current_path(error);
                if (error)
                    return false;
            }
            native_fs::create_directories(directory, error);
            if (error)
                return false;

            const auto ticks = std::chrono::steady_clock::now().time_since_epoch().count();
            const auto sequence = g_temp_sequence.fetch_add(1, std::memory_order_relaxed);
            const auto temporary = directory /
                                   std::format("{}.tmp-{}-{}-{}", path_to_utf8(destination.filename()),
                                               current_process_id(), ticks, sequence);
            {
                std::ofstream file(native_fs::native_path(temporary), std::ios::binary | std::ios::trunc);
                if (!file)
                    return false;
                file.write(contents.data(), static_cast<std::streamsize>(contents.size()));
                file.close();
                if (!file) {
                    native_fs::remove(temporary, error);
                    return false;
                }
            }

#ifdef _WIN32
            if (!MoveFileExW(
                    native_fs::native_path(temporary).c_str(),
                    native_fs::native_path(destination).c_str(),
                    MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
                native_fs::remove(temporary, error);
                return false;
            }
#else
            const int temporary_fd = ::open(temporary.c_str(), O_RDONLY);
            if (temporary_fd < 0 || ::fsync(temporary_fd) != 0) {
                if (temporary_fd >= 0)
                    ::close(temporary_fd);
                native_fs::remove(temporary, error);
                return false;
            }
            ::close(temporary_fd);

            native_fs::rename(temporary, destination, error);
            if (error) {
                native_fs::remove(temporary, error);
                return false;
            }

            const int directory_fd = ::open(directory.c_str(), O_RDONLY | O_DIRECTORY);
            if (directory_fd >= 0) {
                (void)::fsync(directory_fd);
                ::close(directory_fd);
            }
#endif
            return true;
        } catch (...) {
            return false;
        }
    }

} // namespace geosun::splat::core
