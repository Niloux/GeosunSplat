/* Copyright (c) 2026 Geosun. All rights reserved. */

#include "base/platform.hpp"

#include <png.h>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <unistd.h>
#endif

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <vector>

namespace geosun::splat {

std::string path_to_utf8(const std::filesystem::path& p) {
  const auto u8 = p.u8string();
  return std::string(reinterpret_cast<const char*>(u8.data()), u8.size());
}

std::filesystem::path utf8_to_path(std::string_view utf8) {
  return std::filesystem::path(
      std::u8string(reinterpret_cast<const char8_t*>(utf8.data()), utf8.size()));
}

std::wstring utf8_to_wstring(std::string_view utf8) {
  if (utf8.empty()) return {};
#ifdef _WIN32
  const int n = MultiByteToWideChar(
      CP_UTF8, 0, utf8.data(), static_cast<int>(utf8.size()), nullptr, 0);
  if (n <= 0) return {};
  std::wstring out(static_cast<size_t>(n), L'\0');
  MultiByteToWideChar(
      CP_UTF8, 0, utf8.data(), static_cast<int>(utf8.size()), out.data(), n);
  return out;
#else
  return std::wstring(utf8.begin(), utf8.end());
#endif
}

std::string wstring_to_utf8(std::wstring_view wide) {
  if (wide.empty()) return {};
#ifdef _WIN32
  const int n = WideCharToMultiByte(
      CP_UTF8, 0, wide.data(), static_cast<int>(wide.size()), nullptr, 0, nullptr, nullptr);
  if (n <= 0) return {};
  std::string out(static_cast<size_t>(n), '\0');
  WideCharToMultiByte(
      CP_UTF8, 0, wide.data(), static_cast<int>(wide.size()), out.data(), n, nullptr, nullptr);
  return out;
#else
  return std::string(wide.begin(), wide.end());
#endif
}

std::filesystem::path executable_dir() {
#ifdef _WIN32
  std::vector<wchar_t> buf(32768, L'\0');
  const DWORD len = GetModuleFileNameW(nullptr, buf.data(), static_cast<DWORD>(buf.size()));
  if (len == 0 || len >= buf.size()) return {};
  return std::filesystem::path(std::wstring_view(buf.data(), len)).parent_path();
#else
  std::error_code ec;
  auto exe = std::filesystem::read_symlink("/proc/self/exe", ec);
  if (ec) return {};
  return exe.parent_path();
#endif
}

std::optional<std::string> env_value(const char* name) {
  if (!name || !*name) return std::nullopt;
#ifdef _WIN32
  const std::wstring wname = utf8_to_wstring(name);
  const DWORD need = GetEnvironmentVariableW(wname.c_str(), nullptr, 0);
  if (need == 0) return std::nullopt;
  std::wstring val(need, L'\0');
  const DWORD got = GetEnvironmentVariableW(wname.c_str(), val.data(), need);
  if (got == 0) return std::nullopt;
  val.resize(got);
  return wstring_to_utf8(val);
#else
  const char* v = std::getenv(name);
  if (!v) return std::nullopt;
  return std::string(v);
#endif
}

namespace {

bool is_dir_writable(const std::filesystem::path& dir) {
  if (dir.empty()) return false;
  std::error_code ec;
  std::filesystem::create_directories(dir, ec);
  if (ec) return false;
  const auto probe = dir / ".gsplat_write_probe";
  std::ofstream ofs(probe, std::ios::binary | std::ios::trunc);
  if (!ofs) return false;
  ofs.close();
  std::filesystem::remove(probe, ec);
  return true;
}

}  // namespace

std::filesystem::path resolve_log_file_path(const std::filesystem::path& explicit_log_file,
                                            const std::filesystem::path& output_dir,
                                            std::string_view default_filename) {
  if (!explicit_log_file.empty()) {
    return explicit_log_file;
  }
  if (default_filename.empty()) {
    return {};
  }
  const std::filesystem::path fname = utf8_to_path(default_filename);
  if (const auto env_dir = env_value("GSPLAT_LOG_DIR"); env_dir && !env_dir->empty()) {
    const auto dir = utf8_to_path(*env_dir);
    if (is_dir_writable(dir)) return dir / fname;
  }
  if (!output_dir.empty()) {
    const auto dir = output_dir / "logs";
    if (is_dir_writable(dir)) return dir / fname;
  }
  if (const auto exe = executable_dir(); !exe.empty()) {
    const auto dir = exe / "logs";
    if (is_dir_writable(dir)) return dir / fname;
  }
  if (const auto local_app_data = env_value("LOCALAPPDATA");
      local_app_data && !local_app_data->empty()) {
    const auto dir = utf8_to_path(*local_app_data) / "GeosunSplat" / "logs";
    if (is_dir_writable(dir)) return dir / fname;
  }
  return {};
}

namespace {

#ifdef _MSC_VER
#pragma warning(push)
#pragma warning(disable : 4611)
#endif
bool write_png_c(FILE* fp,
                 const uint8_t* const* row_ptrs,
                 int width,
                 int height) {
  png_structp png_ptr = png_create_write_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
  if (!png_ptr) return false;
  png_infop info_ptr = png_create_info_struct(png_ptr);
  if (!info_ptr) {
    png_destroy_write_struct(&png_ptr, nullptr);
    return false;
  }
  if (setjmp(png_jmpbuf(png_ptr))) {
    png_destroy_write_struct(&png_ptr, &info_ptr);
    return false;
  }
  png_init_io(png_ptr, fp);
  png_set_IHDR(png_ptr, info_ptr,
               static_cast<png_uint_32>(width), static_cast<png_uint_32>(height),
               8, PNG_COLOR_TYPE_RGBA, PNG_INTERLACE_NONE,
               PNG_COMPRESSION_TYPE_DEFAULT, PNG_FILTER_TYPE_DEFAULT);
  png_write_info(png_ptr, info_ptr);
  png_write_image(png_ptr, const_cast<png_bytepp>(row_ptrs));
  png_write_end(png_ptr, nullptr);
  png_destroy_write_struct(&png_ptr, &info_ptr);
  return true;
}
#ifdef _MSC_VER
#pragma warning(pop)
#endif

}  // namespace

Status save_rgba8_png(const std::filesystem::path& path,
                      const uint8_t* rgba,
                      int width,
                      int height) {
  if (path.empty() || !rgba || width <= 0 || height <= 0) {
    return make_error("Invalid PNG screenshot parameters");
  }
  std::error_code ec;
  if (path.has_parent_path()) {
    std::filesystem::create_directories(path.parent_path(), ec);
  }

  FILE* fp = nullptr;
#ifdef _WIN32
  if (_wfopen_s(&fp, path.c_str(), L"wb") != 0) fp = nullptr;
#else
  fp = std::fopen(path.c_str(), "wb");
#endif
  if (!fp) {
    return make_error("Failed to open PNG output file: " + path_to_utf8(path));
  }

  std::vector<const uint8_t*> rows(static_cast<size_t>(height));
  for (int y = 0; y < height; ++y) {
    rows[static_cast<size_t>(y)] = rgba + static_cast<size_t>(y) * static_cast<size_t>(width) * 4u;
  }

  const bool ok = write_png_c(fp, rows.data(), width, height);
  std::fclose(fp);
  if (!ok) {
    return make_error("libpng write error for: " + path_to_utf8(path));
  }
  return {};
}

}  // namespace geosun::splat
