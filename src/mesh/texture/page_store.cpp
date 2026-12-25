/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "mesh/texture/page_store.hpp"

#include "core/native_fs.hpp"
#include "core/path_utils.hpp"

#include <turbojpeg.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <format>
#include <limits>
#include <random>
#include <system_error>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <cerrno>
#include <cstdlib>
#include <unistd.h>
#endif

namespace geosun::splat::mesh {

    namespace {

        constexpr std::size_t kMaxIoChunkBytes = 64u * 1024u * 1024u;
        constexpr int kMaxCreateAttempts = 16;

        [[nodiscard]] std::uint64_t current_pid() noexcept {
#ifdef _WIN32
            return static_cast<std::uint64_t>(GetCurrentProcessId());
#else
            return static_cast<std::uint64_t>(getpid());
#endif
        }

        [[nodiscard]] std::uint64_t random_nonce() {
            thread_local std::mt19937_64 rng{[] {
                std::random_device rd;
                const std::uint64_t s1 = static_cast<std::uint64_t>(rd());
                const std::uint64_t s2 = static_cast<std::uint64_t>(
                    std::chrono::high_resolution_clock::now().time_since_epoch().count());
                return s1 ^ (s2 + 0x9E3779B97F4A7C15ULL + (s1 << 6u) + (s1 >> 2u));
            }()};
            return rng();
        }

        [[nodiscard]] std::expected<void, std::string> check_disk_space(
            const std::filesystem::path& scratch_dir,
            const std::uint64_t estimated_bytes) {
            std::error_code ec;
            const auto info = core::native_fs::space(scratch_dir, ec);
            if (ec) {
                return std::unexpected(std::format(
                    "Failed to query disk space for '{}': {}",
                    core::path_to_utf8(scratch_dir), ec.message()));
            }
            if (info.available == static_cast<std::uintmax_t>(-1)) {
                return std::unexpected(std::format(
                    "Disk space query returned unknown available capacity for '{}'",
                    core::path_to_utf8(scratch_dir)));
            }

            // Exact integer computation of ceil(2.2 * estimated_bytes) = 2*n + ceil(n/5).
            constexpr std::uint64_t kMaxU64 = std::numeric_limits<std::uint64_t>::max();
            const std::uint64_t fifth_ceil =
                (estimated_bytes / 5u) + ((estimated_bytes % 5u != 0u) ? 1u : 0u);
            const bool overflow =
                estimated_bytes > (kMaxU64 / 2u) ||
                fifth_ceil > (kMaxU64 - estimated_bytes * 2u);
            const std::uint64_t required_bytes =
                overflow ? kMaxU64 : (estimated_bytes * 2u + fifth_ceil);

            if (overflow || info.available < required_bytes) {
                const std::string req_text = overflow
                                                 ? "overflow (> UINT64_MAX)"
                                                 : std::format("{} bytes", required_bytes);
                return std::unexpected(std::format(
                    "Insufficient disk space in '{}': need {} (2.2x estimated {} bytes), "
                    "but only {} bytes are available",
                    core::path_to_utf8(scratch_dir),
                    req_text,
                    estimated_bytes,
                    static_cast<std::uint64_t>(info.available)));
            }
            return {};
        }

        [[nodiscard]] int to_tj_subsampling(const JpegSubsampling subsampling) noexcept {
            switch (subsampling) {
            case JpegSubsampling::Yuv420:
                return TJSAMP_420;
            case JpegSubsampling::Yuv422:
                return TJSAMP_422;
            case JpegSubsampling::Yuv444:
                return TJSAMP_444;
            }
            return TJSAMP_420;
        }

        struct TjBufferGuard {
            unsigned char* ptr = nullptr;
            TjBufferGuard() = default;
            ~TjBufferGuard() {
                if (ptr != nullptr) {
                    tjFree(ptr);
                }
            }
            TjBufferGuard(const TjBufferGuard&) = delete;
            TjBufferGuard& operator=(const TjBufferGuard&) = delete;
        };

        [[nodiscard]] std::expected<std::vector<std::uint8_t>, std::string> encode_rgb_jpeg(
            const std::uint8_t* rgb,
            const int width,
            const int height,
            const int quality,
            const JpegSubsampling subsampling) {
            if (rgb == nullptr) {
                return std::unexpected("RGB input pointer is null");
            }
            if (width <= 0 || height <= 0) {
                return std::unexpected(std::format(
                    "Invalid JPEG dimensions {}x{}", width, height));
            }
            if (width > std::numeric_limits<int>::max() / 3) {
                return std::unexpected(std::format(
                    "JPEG row pitch overflows int for width {}", width));
            }
            constexpr std::uint64_t kMaxPixels = 1ULL << 28u;
            if (static_cast<std::uint64_t>(width) * static_cast<std::uint64_t>(height) > kMaxPixels) {
                return std::unexpected(std::format(
                    "JPEG dimensions {}x{} exceed supported pixel limit", width, height));
            }

            thread_local struct TjCompressHolder {
                tjhandle handle = nullptr;
                ~TjCompressHolder() {
                    if (handle != nullptr) {
                        tjDestroy(handle);
                    }
                }
            } holder;

            if (holder.handle == nullptr) {
                holder.handle = tjInitCompress();
                if (holder.handle == nullptr) {
                    return std::unexpected(std::format(
                        "libjpeg-turbo tjInitCompress failed: {}", tjGetErrorStr()));
                }
            }

            TjBufferGuard jpeg_buf;
            unsigned long jpeg_size = 0;
            const int clamped_quality = std::clamp(quality, 1, 100);
            const int rc = tjCompress2(
                holder.handle,
                rgb,
                width,
                width * 3,
                height,
                TJPF_RGB,
                &jpeg_buf.ptr,
                &jpeg_size,
                to_tj_subsampling(subsampling),
                clamped_quality,
                TJFLAG_ACCURATEDCT);
            if (rc != 0 || jpeg_buf.ptr == nullptr || jpeg_size == 0) {
                return std::unexpected(std::format(
                    "libjpeg-turbo tjCompress2 failed: {}", tjGetErrorStr2(holder.handle)));
            }

            std::vector<std::uint8_t> out(jpeg_size);
            std::memcpy(out.data(), jpeg_buf.ptr, jpeg_size);
            return out;
        }

#ifdef _WIN32
        [[nodiscard]] std::expected<void, std::string> seek_win32(
            HANDLE handle,
            const std::uint64_t offset) {
            if (offset > static_cast<std::uint64_t>(std::numeric_limits<LONGLONG>::max())) {
                return std::unexpected("PageStore offset exceeds signed 64-bit file limit");
            }
            LARGE_INTEGER target{};
            target.QuadPart = static_cast<LONGLONG>(offset);
            if (!SetFilePointerEx(handle, target, nullptr, FILE_BEGIN)) {
                const DWORD err = GetLastError();
                return std::unexpected(std::format(
                    "PageStore SetFilePointerEx({}) failed ({}): {}",
                    offset, err, std::system_category().message(static_cast<int>(err))));
            }
            return {};
        }

        [[nodiscard]] std::expected<void, std::string> write_all_win32(
            HANDLE handle,
            const std::uint64_t offset,
            std::span<const std::uint8_t> bytes) {
            if (auto seek_ok = seek_win32(handle, offset); !seek_ok) {
                return seek_ok;
            }
            std::size_t done = 0;
            while (done < bytes.size()) {
                const std::size_t remaining = bytes.size() - done;
                const DWORD chunk = static_cast<DWORD>(std::min(remaining, kMaxIoChunkBytes));
                DWORD written = 0;
                if (!WriteFile(handle, bytes.data() + done, chunk, &written, nullptr)) {
                    const DWORD err = GetLastError();
                    return std::unexpected(std::format(
                        "PageStore WriteFile failed at offset {} ({}): {}",
                        offset + done, err, std::system_category().message(static_cast<int>(err))));
                }
                if (written == 0) {
                    return std::unexpected(std::format(
                        "PageStore WriteFile made zero progress at offset {}", offset + done));
                }
                done += static_cast<std::size_t>(written);
            }
            return {};
        }

        [[nodiscard]] std::expected<void, std::string> read_all_win32(
            HANDLE handle,
            const std::uint64_t offset,
            std::span<std::uint8_t> bytes) {
            if (auto seek_ok = seek_win32(handle, offset); !seek_ok) {
                return seek_ok;
            }
            std::size_t done = 0;
            while (done < bytes.size()) {
                const std::size_t remaining = bytes.size() - done;
                const DWORD chunk = static_cast<DWORD>(std::min(remaining, kMaxIoChunkBytes));
                DWORD read = 0;
                if (!ReadFile(handle, bytes.data() + done, chunk, &read, nullptr)) {
                    const DWORD err = GetLastError();
                    return std::unexpected(std::format(
                        "PageStore ReadFile failed at offset {} ({}): {}",
                        offset + done, err, std::system_category().message(static_cast<int>(err))));
                }
                if (read == 0) {
                    return std::unexpected(std::format(
                        "PageStore ReadFile hit unexpected EOF at offset {} ({}/{} bytes)",
                        offset + done, done, bytes.size()));
                }
                done += static_cast<std::size_t>(read);
            }
            return {};
        }
#else
        [[nodiscard]] std::expected<void, std::string> write_all_posix(
            const int fd,
            const std::uint64_t offset,
            std::span<const std::uint8_t> bytes) {
            std::size_t done = 0;
            while (done < bytes.size()) {
                const std::uint64_t cur = offset + done;
                if (cur > static_cast<std::uint64_t>(std::numeric_limits<off_t>::max())) {
                    return std::unexpected("PageStore offset exceeds off_t limit");
                }
                const std::size_t chunk = std::min(bytes.size() - done, kMaxIoChunkBytes);
                const ssize_t n = pwrite(fd, bytes.data() + done, chunk, static_cast<off_t>(cur));
                if (n < 0) {
                    if (errno == EINTR) {
                        continue;
                    }
                    return std::unexpected(std::format(
                        "PageStore pwrite failed at offset {} ({}): {}",
                        cur, errno, std::generic_category().message(errno)));
                }
                if (n == 0) {
                    return std::unexpected(std::format(
                        "PageStore pwrite made zero progress at offset {}", cur));
                }
                done += static_cast<std::size_t>(n);
            }
            return {};
        }

        [[nodiscard]] std::expected<void, std::string> read_all_posix(
            const int fd,
            const std::uint64_t offset,
            std::span<std::uint8_t> bytes) {
            std::size_t done = 0;
            while (done < bytes.size()) {
                const std::uint64_t cur = offset + done;
                if (cur > static_cast<std::uint64_t>(std::numeric_limits<off_t>::max())) {
                    return std::unexpected("PageStore offset exceeds off_t limit");
                }
                const std::size_t chunk = std::min(bytes.size() - done, kMaxIoChunkBytes);
                const ssize_t n = pread(fd, bytes.data() + done, chunk, static_cast<off_t>(cur));
                if (n < 0) {
                    if (errno == EINTR) {
                        continue;
                    }
                    return std::unexpected(std::format(
                        "PageStore pread failed at offset {} ({}): {}",
                        cur, errno, std::generic_category().message(errno)));
                }
                if (n == 0) {
                    return std::unexpected(std::format(
                        "PageStore pread hit unexpected EOF at offset {} ({}/{} bytes)",
                        cur, done, bytes.size()));
                }
                done += static_cast<std::size_t>(n);
            }
            return {};
        }
#endif

    } // namespace

    std::expected<std::unique_ptr<PageStore>, std::string> PageStore::create(
        const std::filesystem::path& scratch_dir,
        const std::size_t page_count,
        const std::uint64_t estimated_bytes) {
        if (scratch_dir.empty()) {
            return std::unexpected("PageStore scratch directory is empty");
        }

        std::error_code ec;
        if (!core::native_fs::exists(scratch_dir, ec)) {
            if (ec) {
                return std::unexpected(std::format(
                    "Failed to inspect PageStore scratch directory '{}': {}",
                    core::path_to_utf8(scratch_dir), ec.message()));
            }
            core::native_fs::create_directories(scratch_dir, ec);
            if (ec) {
                return std::unexpected(std::format(
                    "Failed to create PageStore scratch directory '{}': {}",
                    core::path_to_utf8(scratch_dir), ec.message()));
            }
        } else if (!core::native_fs::is_directory(scratch_dir, ec) || ec) {
            return std::unexpected(std::format(
                "PageStore scratch path '{}' is not a directory{}",
                core::path_to_utf8(scratch_dir),
                ec ? (": " + ec.message()) : std::string{}));
        }

        if (auto space_ok = check_disk_space(scratch_dir, estimated_bytes); !space_ok) {
            return std::unexpected(space_ok.error());
        }

        const std::uint64_t pid = current_pid();
        const std::uint64_t ts = static_cast<std::uint64_t>(
            std::chrono::system_clock::now().time_since_epoch().count());

#ifdef _WIN32
        DWORD last_err = ERROR_FILE_EXISTS;
        for (int attempt = 0; attempt < kMaxCreateAttempts; ++attempt) {
            const std::uint64_t nonce = random_nonce();
            const std::string filename = std::format(
                "geosunsplat-mesh-pages-{}-{}-{:016x}.bin", pid, ts, nonce);
            const std::filesystem::path file_path = scratch_dir / core::utf8_to_path(filename);
            const std::filesystem::path native_file = core::native_fs::native_path(file_path);

            HANDLE handle = CreateFileW(
                native_file.c_str(),
                GENERIC_READ | GENERIC_WRITE,
                FILE_SHARE_READ,
                nullptr,
                CREATE_NEW,
                FILE_ATTRIBUTE_TEMPORARY | FILE_FLAG_DELETE_ON_CLOSE,
                nullptr);
            if (handle != INVALID_HANDLE_VALUE) {
                return std::unique_ptr<PageStore>(new PageStore(handle, file_path, page_count));
            }
            last_err = GetLastError();
            if (last_err != ERROR_FILE_EXISTS) {
                break;
            }
        }
        return std::unexpected(std::format(
            "Failed to create DELETE_ON_CLOSE PageStore file in '{}' ({}): {}",
            core::path_to_utf8(scratch_dir),
            last_err,
            std::system_category().message(static_cast<int>(last_err))));
#else
        const std::string tmpl_name = std::format(
            "geosunsplat-mesh-pages-{}-{}-XXXXXX", pid, ts);
        std::string tmpl_path = core::path_to_utf8(scratch_dir / tmpl_name);
        const int fd = mkstemp(tmpl_path.data());
        if (fd < 0) {
            const int err = errno;
            return std::unexpected(std::format(
                "Failed to create temporary PageStore file in '{}' ({}): {}",
                core::path_to_utf8(scratch_dir),
                err,
                std::generic_category().message(err)));
        }
        if (unlink(tmpl_path.c_str()) != 0) {
            const int err = errno;
            close(fd);
            return std::unexpected(std::format(
                "Failed to unlink temporary PageStore file '{}' ({}): {}",
                tmpl_path,
                err,
                std::generic_category().message(err)));
        }
        return std::unique_ptr<PageStore>(
            new PageStore(fd, std::filesystem::path{}, page_count));
#endif
    }

    PageStore::PageStore(
        NativeHandle handle,
        std::filesystem::path scratch_path,
        const std::size_t page_count)
        : handle_(handle),
          scratch_path_(std::move(scratch_path)),
          page_count_(page_count),
          offsets_(page_count, 0u),
          sizes_(page_count, 0u),
          written_(page_count, 0u) {}

    PageStore::~PageStore() noexcept {
        release();
    }

    bool PageStore::is_open_unlocked() const noexcept {
#ifdef _WIN32
        return handle_ != kInvalidHandle && handle_ != INVALID_HANDLE_VALUE;
#else
        return handle_ >= 0;
#endif
    }

    void PageStore::release_unlocked() noexcept {
        if (is_open_unlocked()) {
#ifdef _WIN32
            CloseHandle(static_cast<HANDLE>(handle_));
#else
            close(handle_);
#endif
            handle_ = kInvalidHandle;
        }
        scratch_path_.clear();
        page_count_ = 0;
        total_bytes_ = 0;
        offsets_.clear();
        sizes_.clear();
        written_.clear();
    }

    std::expected<void, std::string> PageStore::write_jpeg(
        const std::size_t page,
        const std::span<const std::uint8_t> jpeg) {
        if (jpeg.empty()) {
            return std::unexpected(std::format(
                "Cannot write empty JPEG payload for page {}", page));
        }

        std::lock_guard lock(mutex_);
        if (!is_open_unlocked()) {
            return std::unexpected("PageStore has been released");
        }
        if (page >= page_count_) {
            return std::unexpected(std::format(
                "PageStore write index {} out of range (page_count={})", page, page_count_));
        }
        constexpr std::uint64_t kMaxOffset =
            static_cast<std::uint64_t>(std::numeric_limits<std::int64_t>::max());
        if (static_cast<std::uint64_t>(jpeg.size()) > (kMaxOffset - total_bytes_)) {
            return std::unexpected(std::format(
                "PageStore write would exceed 64-bit signed file size limit (total_bytes={}, jpeg_size={})",
                total_bytes_, jpeg.size()));
        }

        const std::uint64_t offset = total_bytes_;
#ifdef _WIN32
        auto io_res = write_all_win32(static_cast<HANDLE>(handle_), offset, jpeg);
#else
        auto io_res = write_all_posix(handle_, offset, jpeg);
#endif
        if (!io_res) {
            return io_res;
        }

        offsets_[page] = offset;
        sizes_[page] = jpeg.size();
        written_[page] = 1u;
        total_bytes_ += static_cast<std::uint64_t>(jpeg.size());
        return {};
    }

    std::expected<void, std::string> PageStore::write_rgb_encode_jpeg(
        const std::size_t page,
        const std::uint8_t* rgb,
        const int width,
        const int height,
        const int quality,
        const JpegSubsampling subsampling) {
        {
            std::lock_guard lock(mutex_);
            if (!is_open_unlocked()) {
                return std::unexpected("PageStore has been released");
            }
            if (page >= page_count_) {
                return std::unexpected(std::format(
                    "PageStore write index {} out of range (page_count={})", page, page_count_));
            }
        }

        auto encoded = encode_rgb_jpeg(rgb, width, height, quality, subsampling);
        if (!encoded) {
            return std::unexpected(encoded.error());
        }
        return write_jpeg(page, *encoded);
    }

    std::expected<std::vector<std::uint8_t>, std::string> PageStore::read_jpeg(
        const std::size_t page) const {
        std::lock_guard lock(mutex_);
        if (!is_open_unlocked()) {
            return std::unexpected("PageStore has been released");
        }
        if (page >= page_count_) {
            return std::unexpected(std::format(
                "PageStore read index {} out of range (page_count={})", page, page_count_));
        }
        if (written_[page] == 0u) {
            return std::unexpected(std::format(
                "PageStore page {} has not been written", page));
        }

        std::vector<std::uint8_t> out(sizes_[page]);
#ifdef _WIN32
        auto io_res = read_all_win32(static_cast<HANDLE>(handle_), offsets_[page], out);
#else
        auto io_res = read_all_posix(handle_, offsets_[page], out);
#endif
        if (!io_res) {
            return std::unexpected(io_res.error());
        }
        return out;
    }

    std::size_t PageStore::page_count() const noexcept {
        std::lock_guard lock(mutex_);
        return page_count_;
    }

    std::uint64_t PageStore::total_bytes() const noexcept {
        std::lock_guard lock(mutex_);
        return total_bytes_;
    }

    bool PageStore::is_open() const noexcept {
        std::lock_guard lock(mutex_);
        return is_open_unlocked();
    }

    std::filesystem::path PageStore::scratch_path() const {
        std::lock_guard lock(mutex_);
        return scratch_path_;
    }

    void PageStore::release() noexcept {
        std::lock_guard lock(mutex_);
        release_unlocked();
    }

} // namespace geosun::splat::mesh
