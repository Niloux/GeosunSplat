/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/native_fs.hpp"
#include "core/path_utils.hpp"
#include <filesystem>
#include <stdexcept>
#include <string>
#include <system_error>

#ifdef _WIN32
#include <windows.h>
#else
#include <limits.h>
#include <unistd.h>
#endif

namespace lfs::core {

#ifdef _WIN32
    inline constexpr DWORD MAX_PATH_EXTENDED = 32768;
#endif

    inline std::filesystem::path getExecutablePath() {
#ifdef _WIN32
        std::wstring path(MAX_PATH, L'\0');
        DWORD size = GetModuleFileNameW(nullptr, path.data(), static_cast<DWORD>(path.size()));

        while (size == path.size() && GetLastError() == ERROR_INSUFFICIENT_BUFFER) {
            if (path.size() >= MAX_PATH_EXTENDED) {
                throw std::runtime_error("Executable path exceeds maximum length");
            }
            path.resize(path.size() * 2);
            size = GetModuleFileNameW(nullptr, path.data(), static_cast<DWORD>(path.size()));
        }

        if (size == 0) {
            throw std::runtime_error("GetModuleFileNameW failed");
        }

        path.resize(size);
        return lfs::core::native_fs::display_path(std::filesystem::path(path));
#else
        char path[PATH_MAX];
        const ssize_t count = readlink("/proc/self/exe", path, PATH_MAX - 1);
        if (count > 0 && count < PATH_MAX - 1) {
            path[count] = '\0';
            return std::filesystem::path(path);
        }
        throw std::runtime_error("readlink(/proc/self/exe) failed");
#endif
    }

    inline std::filesystem::path getExecutableDir() {
        return getExecutablePath().parent_path();
    }

    // Installed Windows portable packages keep the application at the root and
    // its runtime in bin/. Development and other install layouts are unchanged.
    inline std::filesystem::path getRuntimeDir(const std::filesystem::path& exe_dir = getExecutableDir()) {
#ifdef _WIN32
        if (const auto runtime = exe_dir / "bin";
            lfs::core::native_fs::is_regular_file(runtime / "bin.manifest")) {
            return runtime;
        }
#endif
        return exe_dir;
    }

    // Resource lookup: production (bin/../share/GeosunSplat) or dev (build/resources)
    inline std::filesystem::path getResourceBaseDir() {
        static const std::filesystem::path resource_base = [] {
            const auto exe_dir = getRuntimeDir();

            // Production: exe in bin/, resources in ../share/GeosunSplat/
            if (const auto prod = exe_dir.parent_path() / "share" / "GeosunSplat";
                lfs::core::native_fs::exists(prod)) {
                return prod;
            }

            // Development: resources/ alongside executable
            if (const auto dev = exe_dir / "resources"; lfs::core::native_fs::exists(dev)) {
                return dev;
            }

            return exe_dir;
        }();
        return resource_base;
    }

    inline std::filesystem::path getAssetsDir() { return getResourceBaseDir() / "assets"; }
    inline std::filesystem::path getIconsDir() { return getAssetsDir() / "icon"; }
    inline std::filesystem::path getFontsDir() { return getAssetsDir() / "fonts"; }
    inline std::filesystem::path getThemesDir() { return getAssetsDir() / "themes"; }
    inline std::filesystem::path getLocalesDir() { return getResourceBaseDir() / "locales"; }
    inline std::filesystem::path getViewerResourcesDir() { return getResourceBaseDir() / "viewer"; }

    // Library path lookup: production (bin/../lib) or build directory
    inline std::filesystem::path getLibDir() {
        const auto exe_dir = getRuntimeDir();

        // Production: exe in bin/, libs in ../lib/
        if (const auto prod = exe_dir.parent_path() / "lib";
            lfs::core::native_fs::exists(prod)) {
            return prod;
        }

        // Development: check for extensions relative to build dir
        if (const auto dev = exe_dir / "lib"; lfs::core::native_fs::exists(dev)) {
            return dev;
        }

        return exe_dir;
    }

    // nvImageCodec extensions directory
    inline std::filesystem::path getExtensionsDir() {
        const auto exe_dir = getRuntimeDir();

        // Distribution: exe in bin/, extensions in ../extensions/ (sibling directories)
        if (const auto ext = exe_dir.parent_path() / "extensions"; lfs::core::native_fs::exists(ext)) {
            return ext;
        }

        // Standard location: lib/extensions/
        const auto lib_dir = getLibDir();
        if (const auto ext = lib_dir / "extensions"; lfs::core::native_fs::exists(ext)) {
            return ext;
        }

        // Fallback: extensions/ in exe directory (development)
        if (const auto ext = exe_dir / "extensions"; lfs::core::native_fs::exists(ext)) {
            return ext;
        }

        return {};
    }

} // namespace lfs::core
