#pragma once

// Shared basics: little-endian binary helpers, file IO, and a small parallel
// for. Every algorithm in this tool mirrors spirula-studio's scene partition
// (src/data/ScenePartition.cpp), so the helpers stay deliberately plain.

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace part {

namespace fs = std::filesystem;

// The dataset may live under a non-ASCII path (Chinese user names, project
// folders). All strings crossing this library are UTF-8, so convert explicitly
// instead of letting std::filesystem interpret bytes with the ANSI code page.
inline fs::path u8p(std::string_view text) {
    return fs::path(std::u8string(
        reinterpret_cast<const char8_t*>(text.data()), text.size()));
}

inline std::string u8s(const fs::path& path) {
    const std::u8string text = path.u8string();
    return std::string(reinterpret_cast<const char*>(text.data()), text.size());
}

inline std::string read_file(const std::string& path) {
    std::ifstream f(u8p(path), std::ios::binary);
    if (!f) throw std::runtime_error("cannot read " + path);
    std::string bytes((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    return bytes;
}

inline void write_file(const std::string& path, const std::string& bytes) {
    std::error_code ec;
    const fs::path p = u8p(path);
    if (!p.parent_path().empty()) fs::create_directories(p.parent_path(), ec);
    std::ofstream f(p, std::ios::binary);
    if (!f) throw std::runtime_error("cannot write " + path);
    f.write(bytes.data(), (std::streamsize)bytes.size());
}

template <typename T>
inline void put(std::string& out, const T& v) {
    out.append(reinterpret_cast<const char*>(&v), sizeof v);
}

// Bounds-checked little-endian reader over a byte buffer.
class Reader {
public:
    Reader(const char* data, size_t size) : _data(data), _size(size) {}
    bool ok() const { return _ok; }
    size_t at() const { return _at; }
    size_t left() const { return _ok ? _size - _at : 0; }

    template <typename T>
    bool get(T& v) {
        if (!_ok || _at + sizeof(T) > _size) { _ok = false; return false; }
        std::memcpy(&v, _data + _at, sizeof v);
        _at += sizeof v;
        return true;
    }
    bool skip(size_t n) {
        if (!_ok || _at + n > _size) { _ok = false; return false; }
        _at += n;
        return true;
    }
    // NUL-terminated string.
    bool str(std::string& out) {
        if (!_ok) return false;
        const char* begin = _data + _at;
        const char* end = _data + _size;
        const char* p = begin;
        while (p < end && *p) p++;
        if (p >= end) { _ok = false; return false; }
        out.assign(begin, (size_t)(p - begin));
        _at = (size_t)(p - _data) + 1;
        return true;
    }

private:
    const char* _data;
    size_t _size;
    size_t _at = 0;
    bool _ok = true;
};

// Runs body(i) over [0,n) across hardware threads.
inline void parallel_for(int64_t n, const std::function<void(int64_t)>& body) {
    if (n <= 0) return;
    const unsigned hw = std::max(1u, std::thread::hardware_concurrency());
    const int64_t workers = std::min<int64_t>((int64_t)hw, n);
    if (workers <= 1) {
        for (int64_t i = 0; i < n; i++) body(i);
        return;
    }
    std::atomic<int64_t> next{0};
    auto run = [&] {
        for (;;) {
            const int64_t i = next.fetch_add(1, std::memory_order_relaxed);
            if (i >= n) return;
            body(i);
        }
    };
    std::vector<std::thread> threads;
    threads.reserve((size_t)workers - 1);
    for (int64_t t = 1; t < workers; t++) threads.emplace_back(run);
    run();
    for (auto& t : threads) t.join();
}

struct Vec3 {
    double x = 0, y = 0, z = 0;
    double operator[](int i) const { return i == 0 ? x : (i == 1 ? y : z); }
    double& operator[](int i) { return i == 0 ? x : (i == 1 ? y : z); }
};

}  // namespace part
