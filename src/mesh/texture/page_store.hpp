/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <memory>
#include <mutex>
#include <span>
#include <string>
#include <vector>

namespace geosun::splat::mesh {

    enum class JpegSubsampling : std::uint8_t {
        Yuv420,
        Yuv422,
        Yuv444,
    };

    // Disk-backed, thread-safe JPEG texture page store with zero-leak OS lifetime semantics.
    // On Windows the backing file is opened with FILE_ATTRIBUTE_TEMPORARY | FILE_FLAG_DELETE_ON_CLOSE;
    // on POSIX it uses mkstemp followed by immediate unlink.
    class PageStore {
    public:
        static constexpr double kDiskSpaceSafetyMultiplier = 2.2;

        static std::expected<std::unique_ptr<PageStore>, std::string> create(
            const std::filesystem::path& scratch_dir,
            std::size_t page_count,
            std::uint64_t estimated_bytes);

        ~PageStore() noexcept;

        PageStore(const PageStore&) = delete;
        PageStore& operator=(const PageStore&) = delete;
        PageStore(PageStore&&) = delete;
        PageStore& operator=(PageStore&&) = delete;

        // Appends pre-encoded JPEG bytes for `page`. Re-writing a page updates its index entry.
        [[nodiscard]] std::expected<void, std::string> write_jpeg(
            std::size_t page,
            std::span<const std::uint8_t> jpeg);

        // Encodes tightly packed RGB8 pixels with libjpeg-turbo outside the file lock, then appends.
        [[nodiscard]] std::expected<void, std::string> write_rgb_encode_jpeg(
            std::size_t page,
            const std::uint8_t* rgb,
            int width,
            int height,
            int quality = 95,
            JpegSubsampling subsampling = JpegSubsampling::Yuv420);

        [[nodiscard]] std::expected<std::vector<std::uint8_t>, std::string> read_jpeg(
            std::size_t page) const;

        [[nodiscard]] std::size_t page_count() const noexcept;
        [[nodiscard]] std::uint64_t total_bytes() const noexcept;
        [[nodiscard]] bool is_open() const noexcept;
        [[nodiscard]] std::filesystem::path scratch_path() const;

        // Closes the OS handle (deleting the backing file immediately) and clears metadata.
        void release() noexcept;

    private:
#ifdef _WIN32
        using NativeHandle = void*;
        static constexpr NativeHandle kInvalidHandle = nullptr;
#else
        using NativeHandle = int;
        static constexpr NativeHandle kInvalidHandle = -1;
#endif

        PageStore(
            NativeHandle handle,
            std::filesystem::path scratch_path,
            std::size_t page_count);

        [[nodiscard]] bool is_open_unlocked() const noexcept;
        void release_unlocked() noexcept;

        mutable std::mutex mutex_;
        NativeHandle handle_ = kInvalidHandle;
        std::filesystem::path scratch_path_;
        std::size_t page_count_ = 0;
        std::uint64_t total_bytes_ = 0;
        std::vector<std::uint64_t> offsets_;
        std::vector<std::size_t> sizes_;
        std::vector<std::uint8_t> written_;
    };

} // namespace geosun::splat::mesh
