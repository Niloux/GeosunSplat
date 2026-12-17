/* Copyright (c) 2026 Geosun. All rights reserved. */
#pragma once

#include <cstdint>
#include <filesystem>
#include <format>
#include <string>
#include <string_view>
#include <vector>

namespace geosun::splat::log {

enum class Level : uint8_t {
  Trace = 0,
  Debug = 1,
  Info = 2,
  Warn = 3,
  Error = 4,
  Critical = 5,
  Off = 6,
};

struct Entry {
  Level level = Level::Info;
  std::string text;
};

void init(Level level = Level::Info,
          const std::filesystem::path& log_file = {},
          bool delivery_mode = false);
bool set_log_file(const std::filesystem::path& log_file,
                  bool truncate = true,
                  std::string* error_out = nullptr);
void close_log_file();
void set_level(Level level) noexcept;
Level level() noexcept;
void set_delivery_mode(bool enabled) noexcept;
bool is_delivery_mode() noexcept;
void flush();
void shutdown();

void write(Level lvl, std::string_view message);
void write_delivery(std::string_view message);

uint64_t generation() noexcept;
std::vector<Entry> snapshot();
std::vector<Entry> fetch_since(uint64_t& cursor, bool& out_reset);
void clear_history();

template <typename... Args>
inline void trace(std::format_string<Args...> fmt, Args&&... args) {
  if (level() <= Level::Trace) {
    write(Level::Trace, std::format(fmt, std::forward<Args>(args)...));
  }
}

template <typename... Args>
inline void debug(std::format_string<Args...> fmt, Args&&... args) {
  if (level() <= Level::Debug) {
    write(Level::Debug, std::format(fmt, std::forward<Args>(args)...));
  }
}

template <typename... Args>
inline void info(std::format_string<Args...> fmt, Args&&... args) {
  if (level() <= Level::Info) {
    write(Level::Info, std::format(fmt, std::forward<Args>(args)...));
  }
}

template <typename... Args>
inline void warn(std::format_string<Args...> fmt, Args&&... args) {
  if (level() <= Level::Warn) {
    write(Level::Warn, std::format(fmt, std::forward<Args>(args)...));
  }
}

template <typename... Args>
inline void error(std::format_string<Args...> fmt, Args&&... args) {
  if (level() <= Level::Error) {
    write(Level::Error, std::format(fmt, std::forward<Args>(args)...));
  }
}

template <typename... Args>
inline void critical(std::format_string<Args...> fmt, Args&&... args) {
  if (level() <= Level::Critical) {
    write(Level::Critical, std::format(fmt, std::forward<Args>(args)...));
  }
}

template <typename... Args>
inline void delivery(std::format_string<Args...> fmt, Args&&... args) {
  write_delivery(std::format(fmt, std::forward<Args>(args)...));
}

}  // namespace geosun::splat::log
