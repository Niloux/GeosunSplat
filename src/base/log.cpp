/* Copyright (c) 2026 Geosun. All rights reserved. */

#include "base/log.hpp"
#include "base/platform.hpp"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <ctime>
#include <deque>
#include <fstream>
#include <mutex>

namespace geosun::splat::log {

namespace {

constexpr size_t kMaxHistory = 2000;

struct SeqEntry {
  uint64_t seq = 0;
  Entry entry;
};

struct LogState {
  std::mutex mutex;
  std::atomic<Level> min_level{Level::Info};
  std::atomic<bool> delivery_mode{false};
  std::atomic<uint64_t> gen{0};
  std::ofstream file;
  std::deque<SeqEntry> history;
  uint64_t next_seq = 1;
  uint64_t reset_seq = 0;
};

LogState& state() {
  static LogState s;
  return s;
}

const char* level_tag(Level lvl) noexcept {
  switch (lvl) {
    case Level::Trace: return "TRACE";
    case Level::Debug: return "DEBUG";
    case Level::Info: return "INFO";
    case Level::Warn: return "WARN";
    case Level::Error: return "ERROR";
    case Level::Critical: return "CRIT";
    case Level::Off: return "OFF";
  }
  return "INFO";
}

std::string format_timestamp_prefix() {
  using namespace std::chrono;
  const auto now = system_clock::now();
  const auto tt = system_clock::to_time_t(now);
  const auto ms = duration_cast<milliseconds>(now.time_since_epoch()).count() % 1000;
  std::tm tm_now{};
#ifdef _WIN32
  localtime_s(&tm_now, &tt);
#else
  localtime_r(&tt, &tm_now);
#endif
  char buf[32]{};
  std::snprintf(buf, sizeof(buf), "%02d:%02d:%02d.%03lld",
                tm_now.tm_hour, tm_now.tm_min, tm_now.tm_sec,
                static_cast<long long>(ms));
  return std::string(buf);
}

void write_internal(Level lvl, std::string_view message, bool force_console) {
  auto& st = state();
  const std::string line = "[" + format_timestamp_prefix() + "] [" + level_tag(lvl) + "] " +
                           std::string(message);

  std::lock_guard<std::mutex> lock(st.mutex);
  if (st.history.size() >= kMaxHistory) {
    st.history.pop_front();
  }
  st.history.push_back(SeqEntry{st.next_seq++, Entry{lvl, line}});
  st.gen.fetch_add(1, std::memory_order_release);

  const bool delivery = st.delivery_mode.load(std::memory_order_relaxed);
  if (!delivery || force_console || lvl >= Level::Warn) {
    FILE* out = (lvl >= Level::Warn) ? stderr : stdout;
    std::fwrite(line.data(), 1, line.size(), out);
    std::fputc('\n', out);
    std::fflush(out);
    if (st.file.is_open()) {
      st.file.write(line.data(), static_cast<std::streamsize>(line.size()));
      st.file.put('\n');
      if (lvl >= Level::Info) {
        st.file.flush();
      }
    }
  }
}

}  // namespace

void init(Level lvl, const std::filesystem::path& log_file, bool delivery_mode) {
  auto& st = state();
  std::lock_guard<std::mutex> lock(st.mutex);
  st.min_level.store(lvl, std::memory_order_release);
  st.delivery_mode.store(delivery_mode, std::memory_order_release);
  if (st.file.is_open()) {
    st.file.flush();
    st.file.close();
  }
  if (!log_file.empty()) {
    std::error_code ec;
    if (log_file.has_parent_path()) {
      std::filesystem::create_directories(log_file.parent_path(), ec);
    }
    st.file.open(log_file, std::ios::app | std::ios::binary);
  }
}

bool set_log_file(const std::filesystem::path& log_file, bool truncate, std::string* error_out) {
  auto& st = state();
  std::lock_guard<std::mutex> lock(st.mutex);
  if (st.file.is_open()) {
    st.file.flush();
    st.file.close();
  }
  if (log_file.empty()) {
    return true;
  }
  std::error_code ec;
  if (log_file.has_parent_path()) {
    std::filesystem::create_directories(log_file.parent_path(), ec);
    if (ec) {
      if (error_out) {
        *error_out = "Failed to create log directory: " + path_to_utf8(log_file.parent_path());
      }
      return false;
    }
  }
  const auto mode = std::ios::binary | (truncate ? std::ios::trunc : std::ios::app);
  st.file.open(log_file, mode);
  if (!st.file.is_open()) {
    if (error_out) {
      *error_out = "Failed to open log file: " + path_to_utf8(log_file);
    }
    return false;
  }
  return true;
}

void close_log_file() {
  auto& st = state();
  std::lock_guard<std::mutex> lock(st.mutex);
  if (st.file.is_open()) {
    st.file.flush();
    st.file.close();
  }
}

void set_level(Level lvl) noexcept {
  state().min_level.store(lvl, std::memory_order_release);
}

Level level() noexcept {
  return state().min_level.load(std::memory_order_acquire);
}

void set_delivery_mode(bool enabled) noexcept {
  state().delivery_mode.store(enabled, std::memory_order_release);
}

bool is_delivery_mode() noexcept {
  return state().delivery_mode.load(std::memory_order_acquire);
}

void flush() {
  auto& st = state();
  std::lock_guard<std::mutex> lock(st.mutex);
  std::fflush(stdout);
  std::fflush(stderr);
  if (st.file.is_open()) {
    st.file.flush();
  }
}

void shutdown() {
  auto& st = state();
  std::lock_guard<std::mutex> lock(st.mutex);
  std::fflush(stdout);
  std::fflush(stderr);
  if (st.file.is_open()) {
    st.file.flush();
    st.file.close();
  }
}

void write(Level lvl, std::string_view message) {
  if (lvl < state().min_level.load(std::memory_order_acquire)) {
    return;
  }
  if (state().delivery_mode.load(std::memory_order_acquire) && lvl < Level::Warn) {
    return;
  }
  write_internal(lvl, message, false);
}

void write_delivery(std::string_view message) {
  write_internal(Level::Info, message, true);
}

uint64_t generation() noexcept {
  return state().gen.load(std::memory_order_acquire);
}

std::vector<Entry> snapshot() {
  auto& st = state();
  std::lock_guard<std::mutex> lock(st.mutex);
  std::vector<Entry> out;
  out.reserve(st.history.size());
  for (const auto& item : st.history) {
    out.push_back(item.entry);
  }
  return out;
}

std::vector<Entry> fetch_since(uint64_t& cursor, bool& out_reset) {
  auto& st = state();
  std::lock_guard<std::mutex> lock(st.mutex);
  out_reset = (cursor < st.reset_seq) ||
              (!st.history.empty() && cursor + 1 < st.history.front().seq);
  if (out_reset) {
    cursor = st.reset_seq;
  }
  std::vector<Entry> out;
  for (const auto& item : st.history) {
    if (item.seq > cursor) {
      out.push_back(item.entry);
      cursor = item.seq;
    }
  }
  return out;
}

void clear_history() {
  auto& st = state();
  std::lock_guard<std::mutex> lock(st.mutex);
  st.history.clear();
  st.reset_seq = st.next_seq++;
  st.gen.fetch_add(1, std::memory_order_release);
}

}  // namespace geosun::splat::log
