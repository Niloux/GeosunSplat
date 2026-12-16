/* Copyright (c) 2026 Geosun. All rights reserved. */
#pragma once

#include "base/result.hpp"

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>

namespace geosun::splat {

std::string path_to_utf8(const std::filesystem::path& p);
std::filesystem::path utf8_to_path(std::string_view utf8);
std::wstring utf8_to_wstring(std::string_view utf8);
std::string wstring_to_utf8(std::wstring_view wide);

std::filesystem::path executable_dir();
std::optional<std::string> env_value(const char* name);

// Resolves runtime log file path using priority:
//   1. explicit_log_file
//   2. GSPLAT_LOG_DIR / filename
//   3. output_dir / "logs" / filename
//   4. executable_dir() / "logs" / filename (empty if not writable or filename empty)
std::filesystem::path resolve_log_file_path(const std::filesystem::path& explicit_log_file,
                                            const std::filesystem::path& output_dir,
                                            std::string_view default_filename);

// Writes tightly-packed RGBA8 buffer to a PNG file via libpng.
Status save_rgba8_png(const std::filesystem::path& path,
                      const uint8_t* rgba,
                      int width,
                      int height);

}  // namespace geosun::splat
