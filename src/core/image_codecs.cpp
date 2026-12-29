/* SPDX-FileCopyrightText: 2025 LichtFeld Studio Authors
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "image_codecs.hpp"
#include "core/native_fs.hpp"
#include "core/path_utils.hpp"
#include "core/supervision_map.hpp"

#include <jpeglib.h>
#include <png.h>
#include <zlib.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cctype>
#include <csetjmp>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <thread>
#include <vector>

namespace geosun::splat::core::image_codecs {

    namespace {

        constexpr std::array<std::uint8_t, 8> kPngSignature{0x89, 'P', 'N', 'G', 0x0d, 0x0a, 0x1a, 0x0a};

        std::string lower_extension(const std::filesystem::path& path) {
            auto extension = geosun::splat::core::path_to_utf8(path.extension());
            std::transform(extension.begin(), extension.end(), extension.begin(),
                           [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
            return extension;
        }

        bool read_file(const std::filesystem::path& path, std::vector<std::uint8_t>& data, std::string& error) {
            std::ifstream file(native_fs::native_path(path), std::ios::binary | std::ios::ate);
            if (!file) {
                error = "Could not open file " + path_to_utf8(path);
                return false;
            }
            const auto end = file.tellg();
            if (end < 0) {
                error = "Could not determine file size for " + path_to_utf8(path);
                return false;
            }
            const auto size = static_cast<std::size_t>(end);
            file.seekg(0);
            data.resize(size);
            if (size != 0 && !file.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(size))) {
                error = "Could not read file " + path_to_utf8(path);
                return false;
            }
            return true;
        }

        bool read_prefix(const std::filesystem::path& path, std::vector<std::uint8_t>& data, std::string& error,
                         const std::size_t limit = 32) {
            std::ifstream file(native_fs::native_path(path), std::ios::binary);
            if (!file) {
                error = "Could not open file " + path_to_utf8(path);
                return false;
            }
            data.resize(limit);
            file.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(data.size()));
            data.resize(static_cast<std::size_t>(file.gcount()));
            if (file.bad()) {
                error = "Could not read file " + path_to_utf8(path);
                return false;
            }
            return true;
        }

        bool is_png(const std::vector<std::uint8_t>& data) {
            return data.size() >= kPngSignature.size() &&
                   std::equal(kPngSignature.begin(), kPngSignature.end(), data.begin());
        }

        bool is_jpeg(const std::vector<std::uint8_t>& data) {
            return data.size() >= 2 && data[0] == 0xff && data[1] == 0xd8;
        }

        void set_error(std::string& error, const char* prefix, const char* detail) {
            error = prefix;
            if (detail && *detail) {
                error += ": ";
                error += detail;
            }
        }

        std::FILE* open_binary_file(const std::filesystem::path& path) {
            return open_file(path, "rb");
        }

        std::FILE* open_output_file(const std::filesystem::path& path) {
            return open_file(path, "wb");
        }

        void* allocate_target(DecodeTarget& target, const std::size_t bytes, std::string& error) {
            if (target.data)
                return target.data;
            target.data = target.allocate ? target.allocate(bytes, target.user) : std::malloc(bytes);
            if (!target.data)
                error = "Could not allocate image buffer";
            return target.data;
        }

        Probe probe_from_gsmk_header(const GsmkHeader& hdr) {
            return {static_cast<int>(hdr.width), static_cast<int>(hdr.height), 1, SampleType::UInt8};
        }

        bool decode_gsmk_memory(const std::uint8_t* data, const std::size_t size,
                                Image& result, std::string& error) {
            GsmkHeader hdr{};
            std::vector<std::uint8_t> mask_u8;
            if (!decode_gsmk_mask_u8(data, size, mask_u8, hdr, error)) {
                return false;
            }
            result.width = static_cast<int>(hdr.width);
            result.height = static_cast<int>(hdr.height);
            result.channels = 1;
            result.sample_type = SampleType::UInt8;
            result.data = std::move(mask_u8);
            return true;
        }

        bool decode_gsmk_memory_to_buffer(const std::uint8_t* data, const std::size_t size,
                                          DecodeTarget& target, Probe& result, std::string& error) {
            if ((target.channels != 1 && target.channels != 3) ||
                (target.sample_type != SampleType::UInt8 && target.sample_type != SampleType::UInt16)) {
                error = "GSMK mask layout requires conversion";
                return false;
            }
            GsmkHeader hdr{};
            std::vector<std::uint8_t> mask_u8;
            if (!decode_gsmk_mask_u8(data, size, mask_u8, hdr, error)) {
                return false;
            }
            const std::size_t pixels = static_cast<std::size_t>(hdr.width) * static_cast<std::size_t>(hdr.height);
            if (target.sample_type == SampleType::UInt8) {
                const std::size_t bytes = pixels * static_cast<std::size_t>(target.channels);
                if (!allocate_target(target, bytes, error)) {
                    return false;
                }
                auto* dst = static_cast<std::uint8_t*>(target.data);
                if (target.channels == 1) {
                    std::memcpy(dst, mask_u8.data(), bytes);
                } else {
                    for (std::size_t i = 0; i < pixels; ++i) {
                        const std::uint8_t v = mask_u8[i];
                        dst[i * 3u + 0u] = v;
                        dst[i * 3u + 1u] = v;
                        dst[i * 3u + 2u] = v;
                    }
                }
            } else {
                const std::size_t bytes = pixels * static_cast<std::size_t>(target.channels) * sizeof(std::uint16_t);
                if (!allocate_target(target, bytes, error)) {
                    return false;
                }
                auto* dst = static_cast<std::uint16_t*>(target.data);
                if (target.channels == 1) {
                    for (std::size_t i = 0; i < pixels; ++i) {
                        dst[i] = static_cast<std::uint16_t>(static_cast<std::uint16_t>(mask_u8[i]) * 257u);
                    }
                } else {
                    for (std::size_t i = 0; i < pixels; ++i) {
                        const std::uint16_t v = static_cast<std::uint16_t>(static_cast<std::uint16_t>(mask_u8[i]) * 257u);
                        dst[i * 3u + 0u] = v;
                        dst[i * 3u + 1u] = v;
                        dst[i * 3u + 2u] = v;
                    }
                }
            }
            result = {static_cast<int>(hdr.width), static_cast<int>(hdr.height), target.channels, target.sample_type};
            return true;
        }

        Probe probe_from_supervision_header(const SupervisionMapHeader& hdr) {
            if (hdr.format == SupervisionMapFormat::DepthU16) {
                return {static_cast<int>(hdr.width), static_cast<int>(hdr.height), 1, SampleType::UInt16};
            }
            return {static_cast<int>(hdr.width), static_cast<int>(hdr.height), 3, SampleType::Float32};
        }

        bool decode_supervision_memory(const std::uint8_t* data, const std::size_t size,
                                       Image& result, std::string& error) {
            SupervisionMapHeader hdr{};
            if (!parse_supervision_map_header(data, size, hdr, error)) {
                return false;
            }
            const std::size_t pixels = static_cast<std::size_t>(hdr.width) * static_cast<std::size_t>(hdr.height);
            if (hdr.format == SupervisionMapFormat::DepthU16) {
                std::vector<std::uint16_t> depth_u16;
                if (!decode_supervision_depth_u16(data, size, depth_u16, hdr, error)) {
                    return false;
                }
                result.width = static_cast<int>(hdr.width);
                result.height = static_cast<int>(hdr.height);
                result.channels = 1;
                result.sample_type = SampleType::UInt16;
                result.data.resize(pixels * sizeof(std::uint16_t));
                std::memcpy(result.data.data(), depth_u16.data(), result.data.size());
                return true;
            }
            std::vector<std::uint8_t> uv_planar;
            if (!decode_supervision_normal_oct16_planar(data, size, uv_planar, hdr, error)) {
                return false;
            }
            result.width = static_cast<int>(hdr.width);
            result.height = static_cast<int>(hdr.height);
            result.channels = 3;
            result.sample_type = SampleType::Float32;
            result.data.resize(pixels * 3u * sizeof(float));
            decode_normal_oct16_planar_to_rgb_float(
                uv_planar.data(), pixels, reinterpret_cast<float*>(result.data.data()));
            return true;
        }

        bool decode_supervision_memory_to_buffer(const std::uint8_t* data, const std::size_t size,
                                                 DecodeTarget& target, Probe& result, std::string& error) {
            SupervisionMapHeader hdr{};
            if (!parse_supervision_map_header(data, size, hdr, error)) {
                return false;
            }
            const std::size_t pixels = static_cast<std::size_t>(hdr.width) * static_cast<std::size_t>(hdr.height);
            if (hdr.format == SupervisionMapFormat::DepthU16) {
                if (target.channels != 1 ||
                    (target.sample_type != SampleType::UInt16 && target.sample_type != SampleType::Float32)) {
                    error = "Supervision depth layout requires conversion";
                    return false;
                }
                std::vector<std::uint16_t> depth_u16;
                if (!decode_supervision_depth_u16(data, size, depth_u16, hdr, error)) {
                    return false;
                }
                if (target.sample_type == SampleType::UInt16) {
                    const std::size_t bytes = pixels * sizeof(std::uint16_t);
                    if (!allocate_target(target, bytes, error)) {
                        return false;
                    }
                    std::memcpy(target.data, depth_u16.data(), bytes);
                } else {
                    const std::size_t bytes = pixels * sizeof(float);
                    if (!allocate_target(target, bytes, error)) {
                        return false;
                    }
                    auto* dst = static_cast<float*>(target.data);
                    constexpr float kScale = 1.0f / 65535.0f;
                    for (std::size_t i = 0; i < pixels; ++i) {
                        dst[i] = static_cast<float>(depth_u16[i]) * kScale;
                    }
                }
                result = {static_cast<int>(hdr.width), static_cast<int>(hdr.height), 1, target.sample_type};
                return true;
            }
            if (target.channels != 3 || target.sample_type != SampleType::Float32) {
                error = "Supervision normal layout requires conversion";
                return false;
            }
            std::vector<std::uint8_t> uv_planar;
            if (!decode_supervision_normal_oct16_planar(data, size, uv_planar, hdr, error)) {
                return false;
            }
            const std::size_t bytes = pixels * 3u * sizeof(float);
            if (!allocate_target(target, bytes, error)) {
                return false;
            }
            decode_normal_oct16_planar_to_rgb_float(
                uv_planar.data(), pixels, static_cast<float*>(target.data));
            result = {static_cast<int>(hdr.width), static_cast<int>(hdr.height), 3, SampleType::Float32};
            return true;
        }

        struct PngReadContext {
            const std::uint8_t* data = nullptr;
            std::size_t size = 0;
            std::size_t offset = 0;
        };

        void png_read_callback(png_structp png, png_bytep output, const png_size_t size) {
            auto* context = static_cast<PngReadContext*>(png_get_io_ptr(png));
            if (size > context->size - context->offset)
                png_error(png, "read failed");
            std::memcpy(output, context->data + context->offset, size);
            context->offset += size;
        }

        bool read_png_pixels(png_structp png, png_infop info, png_bytepp rows) {
            // Catch libpng errors in a frame with no C++ owners. Jumping to the
            // header reader's guard would bypass the caller's row-vector destructor.
            if (setjmp(png_jmpbuf(png)))
                return false;
            png_read_image(png, rows);
            png_read_end(png, info);
            return true;
        }

        bool write_png_pixels(png_structp png, png_infop info, png_bytepp rows) {
            // Keep the caller's row buffer alive when libpng reports an I/O error.
            if (setjmp(png_jmpbuf(png)))
                return false;
            png_write_image(png, rows);
            png_write_end(png, info);
            return true;
        }

        bool configure_png_target(png_structp png, png_infop info, DecodeTarget& target,
                                  Probe& result, std::string& error) {
            png_uint_32 width = 0;
            png_uint_32 height = 0;
            int bit_depth = 0;
            int color_type = 0;
            png_get_IHDR(png, info, &width, &height, &bit_depth, &color_type, nullptr, nullptr, nullptr);
            const bool gray_alpha = color_type == PNG_COLOR_TYPE_GRAY_ALPHA ||
                                    (png_get_valid(png, info, PNG_INFO_tRNS) && color_type == PNG_COLOR_TYPE_GRAY);
            if (width == 0 || height == 0 || target.channels != 3 ||
                target.sample_type != SampleType::UInt8 || bit_depth == 16 || gray_alpha) {
                error = "PNG layout requires conversion";
                return false;
            }
            if (color_type == PNG_COLOR_TYPE_PALETTE)
                png_set_palette_to_rgb(png);
            if (color_type == PNG_COLOR_TYPE_GRAY && bit_depth < 8)
                png_set_expand_gray_1_2_4_to_8(png);
            if (color_type == PNG_COLOR_TYPE_GRAY || color_type == PNG_COLOR_TYPE_GRAY_ALPHA)
                png_set_gray_to_rgb(png);
            if (color_type == PNG_COLOR_TYPE_GRAY_ALPHA || color_type == PNG_COLOR_TYPE_RGBA)
                png_set_strip_alpha(png);
            png_read_update_info(png, info);
            const int output_channels = png_get_channels(png, info);
            const int output_bit_depth = png_get_bit_depth(png, info);
            if (output_channels != target.channels || output_bit_depth != 8) {
                error = "PNG target layout mismatch";
                return false;
            }
            const auto output_row_bytes = static_cast<std::size_t>(width) * target.channels;
            if (!allocate_target(target, output_row_bytes * height, error))
                return false;
            result = {static_cast<int>(width), static_cast<int>(height), target.channels, target.sample_type};
            std::vector<png_bytep> rows(height);
            for (png_uint_32 y = 0; y < height; ++y)
                rows[y] = static_cast<png_bytep>(target.data) + static_cast<std::size_t>(y) * output_row_bytes;
            if (!read_png_pixels(png, info, rows.data())) {
                error = "PNG decode failed";
                return false;
            }
            return true;
        }

        bool decode_png_file_to_buffer(const std::filesystem::path& path, DecodeTarget& target,
                                       Probe& result, std::string& error) {
            auto* file = open_binary_file(path);
            if (!file) {
                error = "Could not open file " + path_to_utf8(path);
                return false;
            }
            png_structp png = png_create_read_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
            png_infop info = png ? png_create_info_struct(png) : nullptr;
            if (!png || !info) {
                png_destroy_read_struct(&png, &info, nullptr);
                std::fclose(file);
                error = "Could not allocate PNG decoder";
                return false;
            }
            if (setjmp(png_jmpbuf(png))) {
                png_destroy_read_struct(&png, &info, nullptr);
                std::fclose(file);
                error = "PNG decode failed";
                return false;
            }
            png_init_io(png, file);
            png_read_info(png, info);
            const bool success = configure_png_target(png, info, target, result, error);
            png_destroy_read_struct(&png, &info, nullptr);
            std::fclose(file);
            return success;
        }

        bool decode_png_memory_to_buffer(const std::uint8_t* data, const std::size_t size,
                                         DecodeTarget& target, Probe& result, std::string& error) {
            png_structp png = png_create_read_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
            png_infop info = png ? png_create_info_struct(png) : nullptr;
            if (!png || !info) {
                png_destroy_read_struct(&png, &info, nullptr);
                error = "Could not allocate PNG decoder";
                return false;
            }
            if (setjmp(png_jmpbuf(png))) {
                png_destroy_read_struct(&png, &info, nullptr);
                error = "PNG decode failed";
                return false;
            }
            PngReadContext input{data, size, 0};
            png_set_read_fn(png, &input, png_read_callback);
            png_read_info(png, info);
            const bool success = configure_png_target(png, info, target, result, error);
            png_destroy_read_struct(&png, &info, nullptr);
            return success;
        }

        bool decode_png(const std::vector<std::uint8_t>& file_data, Image& result, std::string& error) {
            if (!is_png(file_data)) {
                error = "Invalid PNG signature";
                return false;
            }
            png_structp png = png_create_read_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
            png_infop info = png ? png_create_info_struct(png) : nullptr;
            if (!png || !info) {
                png_destroy_read_struct(&png, &info, nullptr);
                error = "Could not allocate PNG decoder";
                return false;
            }
            if (setjmp(png_jmpbuf(png))) {
                png_destroy_read_struct(&png, &info, nullptr);
                error = "PNG decode failed";
                return false;
            }

            PngReadContext input{file_data.data(), file_data.size(), 0};
            png_set_read_fn(png, &input, png_read_callback);
            png_read_info(png, info);
            png_uint_32 width = 0;
            png_uint_32 height = 0;
            int bit_depth = 0;
            int color_type = 0;
            png_get_IHDR(png, info, &width, &height, &bit_depth, &color_type, nullptr, nullptr, nullptr);
            if (color_type == PNG_COLOR_TYPE_PALETTE)
                png_set_palette_to_rgb(png);
            if (png_get_valid(png, info, PNG_INFO_tRNS))
                png_set_tRNS_to_alpha(png);
            if (color_type == PNG_COLOR_TYPE_GRAY && bit_depth < 8)
                png_set_expand_gray_1_2_4_to_8(png);
            png_read_update_info(png, info);
            const int channels = png_get_channels(png, info);
            bit_depth = png_get_bit_depth(png, info);
            if (width == 0 || height == 0 || channels < 1 || channels > 4 || (bit_depth != 8 && bit_depth != 16)) {
                png_destroy_read_struct(&png, &info, nullptr);
                error = "Unsupported PNG layout";
                return false;
            }
            if constexpr (std::endian::native == std::endian::little) {
                if (bit_depth == 16)
                    png_set_swap(png);
            }
            const std::size_t bytes_per_sample = static_cast<std::size_t>(bit_depth / 8);
            const std::size_t row_bytes = static_cast<std::size_t>(width) * channels * bytes_per_sample;
            result.width = static_cast<int>(width);
            result.height = static_cast<int>(height);
            result.channels = channels;
            result.sample_type = bit_depth == 16 ? SampleType::UInt16 : SampleType::UInt8;
            result.data.resize(row_bytes * height);
            std::vector<png_bytep> rows(height);
            for (png_uint_32 y = 0; y < height; ++y)
                rows[y] = result.data.data() + static_cast<std::size_t>(y) * row_bytes;
            const bool success = read_png_pixels(png, info, rows.data());
            png_destroy_read_struct(&png, &info, nullptr);
            if (!success)
                error = "PNG decode failed";
            return success;
        }

        struct JpegError {
            jpeg_error_mgr base;
            jmp_buf jump;
            char message[JMSG_LENGTH_MAX]{};
        };

        void jpeg_error_exit(j_common_ptr common) {
            auto* error = reinterpret_cast<JpegError*>(common->err);
            (*common->err->format_message)(common, error->message);
            longjmp(error->jump, 1);
        }

        bool decode_jpeg_bytes(const std::uint8_t* bytes, std::size_t size, Image& result, std::string& error) {
            jpeg_decompress_struct cinfo{};
            JpegError jerror;
            cinfo.err = jpeg_std_error(&jerror.base);
            jerror.base.error_exit = jpeg_error_exit;
            if (setjmp(jerror.jump)) {
                jpeg_destroy_decompress(&cinfo);
                set_error(error, "JPEG decode failed", jerror.message);
                return false;
            }
            jpeg_create_decompress(&cinfo);
            jpeg_mem_src(&cinfo, const_cast<unsigned char*>(bytes), size);
            jpeg_read_header(&cinfo, TRUE);
            jpeg_start_decompress(&cinfo);
            result.width = static_cast<int>(cinfo.output_width);
            result.height = static_cast<int>(cinfo.output_height);
            result.channels = cinfo.output_components;
            result.sample_type = SampleType::UInt8;
            result.data.resize(static_cast<std::size_t>(result.width) * result.height * result.channels);
            while (cinfo.output_scanline < cinfo.output_height) {
                auto* row = result.data.data() + static_cast<std::size_t>(cinfo.output_scanline) * result.width * result.channels;
                JSAMPROW rows[] = {row};
                jpeg_read_scanlines(&cinfo, rows, 1);
            }
            jpeg_finish_decompress(&cinfo);
            jpeg_destroy_decompress(&cinfo);
            return true;
        }

        bool decode_jpeg_source(jpeg_decompress_struct& cinfo, DecodeTarget& target,
                                Probe& result, std::string& error) {
            jpeg_read_header(&cinfo, TRUE);
            if (target.sample_type != SampleType::UInt8 || (target.channels != 1 && target.channels != 3)) {
                error = "Unsupported JPEG target layout";
                return false;
            }
            cinfo.out_color_space = target.channels == 1 ? JCS_GRAYSCALE : JCS_RGB;
            if (target.max_width > 0) {
                cinfo.scale_num = 1;
                cinfo.scale_denom = jpeg_scale_denominator(std::max(cinfo.image_width, cinfo.image_height),
                                                           static_cast<unsigned>(target.max_width));
            }
            jpeg_start_decompress(&cinfo);
            if (cinfo.output_components != target.channels) {
                error = "JPEG target channel mismatch";
                return false;
            }
            const auto width = static_cast<int>(cinfo.output_width);
            const auto height = static_cast<int>(cinfo.output_height);
            const auto row_bytes = static_cast<std::size_t>(width) * target.channels;
            if (!allocate_target(target, row_bytes * height, error))
                return false;
            result = {width, height, target.channels, SampleType::UInt8};
            while (cinfo.output_scanline < cinfo.output_height) {
                auto* row = static_cast<JSAMPLE*>(target.data) + static_cast<std::size_t>(cinfo.output_scanline) * row_bytes;
                JSAMPROW rows[] = {row};
                jpeg_read_scanlines(&cinfo, rows, 1);
            }
            jpeg_finish_decompress(&cinfo);
            return true;
        }

        bool decode_jpeg_file_to_buffer(const std::filesystem::path& path, DecodeTarget& target,
                                        Probe& result, std::string& error) {
            auto* file = open_binary_file(path);
            if (!file) {
                error = "Could not open file " + path_to_utf8(path);
                return false;
            }
            jpeg_decompress_struct cinfo{};
            JpegError jerror;
            cinfo.err = jpeg_std_error(&jerror.base);
            jerror.base.error_exit = jpeg_error_exit;
            if (setjmp(jerror.jump)) {
                jpeg_destroy_decompress(&cinfo);
                std::fclose(file);
                set_error(error, "JPEG decode failed", jerror.message);
                return false;
            }
            jpeg_create_decompress(&cinfo);
            jpeg_stdio_src(&cinfo, file);
            const bool success = decode_jpeg_source(cinfo, target, result, error);
            jpeg_destroy_decompress(&cinfo);
            std::fclose(file);
            return success;
        }

        bool decode_jpeg_memory_to_buffer(const std::uint8_t* data, const std::size_t size,
                                          DecodeTarget& target, Probe& result, std::string& error) {
            jpeg_decompress_struct cinfo{};
            JpegError jerror;
            cinfo.err = jpeg_std_error(&jerror.base);
            jerror.base.error_exit = jpeg_error_exit;
            if (setjmp(jerror.jump)) {
                jpeg_destroy_decompress(&cinfo);
                set_error(error, "JPEG decode failed", jerror.message);
                return false;
            }
            jpeg_create_decompress(&cinfo);
            jpeg_mem_src(&cinfo, const_cast<unsigned char*>(data), size);
            const bool success = decode_jpeg_source(cinfo, target, result, error);
            jpeg_destroy_decompress(&cinfo);
            return success;
        }

        bool probe_jpeg_file(const std::filesystem::path& path, Probe& result, std::string& error) {
            auto* file = open_binary_file(path);
            if (!file) {
                error = "Could not open file " + path_to_utf8(path);
                return false;
            }
            jpeg_decompress_struct cinfo{};
            JpegError jerror;
            cinfo.err = jpeg_std_error(&jerror.base);
            jerror.base.error_exit = jpeg_error_exit;
            if (setjmp(jerror.jump)) {
                jpeg_destroy_decompress(&cinfo);
                std::fclose(file);
                set_error(error, "JPEG header probe failed", jerror.message);
                return false;
            }
            jpeg_create_decompress(&cinfo);
            jpeg_stdio_src(&cinfo, file);
            jpeg_read_header(&cinfo, TRUE);
            result = {static_cast<int>(cinfo.image_width), static_cast<int>(cinfo.image_height),
                      cinfo.num_components == 1 ? 1 : 3, SampleType::UInt8};
            jpeg_destroy_decompress(&cinfo);
            std::fclose(file);
            return true;
        }

        bool probe_jpeg_bytes(const std::uint8_t* bytes, std::size_t size, Probe& result, std::string& error) {
            jpeg_decompress_struct cinfo{};
            JpegError jerror;
            cinfo.err = jpeg_std_error(&jerror.base);
            jerror.base.error_exit = jpeg_error_exit;
            if (setjmp(jerror.jump)) {
                jpeg_destroy_decompress(&cinfo);
                set_error(error, "JPEG header probe failed", jerror.message);
                return false;
            }
            jpeg_create_decompress(&cinfo);
            jpeg_mem_src(&cinfo, const_cast<unsigned char*>(bytes), size);
            jpeg_read_header(&cinfo, TRUE);
            result = {static_cast<int>(cinfo.image_width), static_cast<int>(cinfo.image_height),
                      cinfo.num_components == 1 ? 1 : 3, SampleType::UInt8};
            jpeg_destroy_decompress(&cinfo);
            return true;
        }

        bool probe_png_file(const std::filesystem::path& path, Probe& result, std::string& error) {
            auto* file = open_binary_file(path);
            if (!file) {
                error = "Could not open file " + path_to_utf8(path);
                return false;
            }
            png_structp png = png_create_read_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
            png_infop info = png ? png_create_info_struct(png) : nullptr;
            if (!png || !info) {
                png_destroy_read_struct(&png, &info, nullptr);
                std::fclose(file);
                error = "Could not allocate PNG decoder";
                return false;
            }
            if (setjmp(png_jmpbuf(png))) {
                png_destroy_read_struct(&png, &info, nullptr);
                std::fclose(file);
                error = "PNG header probe failed";
                return false;
            }
            png_init_io(png, file);
            png_read_info(png, info);
            png_uint_32 width = 0;
            png_uint_32 height = 0;
            int bit_depth = 0;
            int color_type = 0;
            png_get_IHDR(png, info, &width, &height, &bit_depth, &color_type, nullptr, nullptr, nullptr);
            const int channels = color_type == PNG_COLOR_TYPE_GRAY ? 1 : color_type == PNG_COLOR_TYPE_GRAY_ALPHA                                ? 2
                                                                     : color_type == PNG_COLOR_TYPE_PALETTE || color_type == PNG_COLOR_TYPE_RGB ? 3
                                                                                                                                                : 4;
            result = {static_cast<int>(width), static_cast<int>(height), channels,
                      bit_depth == 16 ? SampleType::UInt16 : SampleType::UInt8};
            png_destroy_read_struct(&png, &info, nullptr);
            std::fclose(file);
            return true;
        }

    } // namespace

    bool decode_to_buffer(const std::filesystem::path& path, DecodeTarget& target,
                          Probe& result, std::string& error) {
        const auto extension = lower_extension(path);
        if (extension == ".jpg" || extension == ".jpeg")
            return decode_jpeg_file_to_buffer(path, target, result, error);
        if (extension == ".png")
            return decode_png_file_to_buffer(path, target, result, error);
        if (extension == ".gsd" || extension == ".gsn") {
            std::vector<std::uint8_t> data;
            if (!read_file(path, data, error))
                return false;
            return decode_supervision_memory_to_buffer(data.data(), data.size(), target, result, error);
        }
        if (extension == ".gsmk") {
            std::vector<std::uint8_t> data;
            if (!read_file(path, data, error))
                return false;
            return decode_gsmk_memory_to_buffer(data.data(), data.size(), target, result, error);
        }
        error = "Unsupported image extension: " + path_to_utf8(path);
        return false;
    }

    bool decode_memory_to_buffer(const std::uint8_t* data, const std::size_t size,
                                 DecodeTarget& target, Probe& result, std::string& error) {
        if (!data || size == 0) {
            error = "Empty image buffer";
            return false;
        }
        if (size >= 2 && data[0] == 0xff && data[1] == 0xd8)
            return decode_jpeg_memory_to_buffer(data, size, target, result, error);
        if (size >= kPngSignature.size() && std::equal(kPngSignature.begin(), kPngSignature.end(), data))
            return decode_png_memory_to_buffer(data, size, target, result, error);
        if (is_supervision_map({data, size}))
            return decode_supervision_memory_to_buffer(data, size, target, result, error);
        if (is_gsmk_mask({data, size}))
            return decode_gsmk_memory_to_buffer(data, size, target, result, error);
        error = "Unsupported image buffer format";
        return false;
    }

    bool probe_bounded_header(const std::filesystem::path& path, std::string& error) {
        constexpr std::size_t kReadLimit = 4096;
        std::vector<std::uint8_t> header;
        if (!read_prefix(path, header, error, kReadLimit))
            return false;

        if (is_supervision_map(header)) {
            SupervisionMapHeader sup_hdr{};
            return parse_supervision_map_header(header.data(), header.size(), sup_hdr, error);
        }
        if (is_gsmk_mask(header)) {
            GsmkHeader gsmk_hdr{};
            return probe_gsmk_mask(path, gsmk_hdr, error);
        }
        if (is_png(header)) {
            if (header.size() >= 26 && std::memcmp(header.data() + 12, "IHDR", 4) == 0 &&
                std::any_of(header.begin() + 16, header.begin() + 20, [](auto byte) { return byte != 0; }) &&
                std::any_of(header.begin() + 20, header.begin() + 24, [](auto byte) { return byte != 0; }))
                return true;
            error = "Invalid PNG header";
            return false;
        }
        if (is_jpeg(header)) {
            Probe probe{};
            std::string jpeg_error;
            if (probe_jpeg_bytes(header.data(), header.size(), probe, jpeg_error) &&
                probe.width > 0 && probe.height > 0)
                return true;
            // Large metadata can put the dimensions beyond the prefix. Keep this advisory
            // check inconclusive so a valid image remains accepted for the later loader.
            if (header.size() == kReadLimit)
                return true;
        }
        error = "Unrecognized or incomplete image header";
        return false;
    }

    bool probe(const std::filesystem::path& path, Probe& result, std::string& error) {
        const auto extension = lower_extension(path);
        if (extension == ".jpg" || extension == ".jpeg")
            return probe_jpeg_file(path, result, error);
        if (extension == ".png")
            return probe_png_file(path, result, error);
        if (extension == ".gsd" || extension == ".gsn") {
            SupervisionMapHeader sup_hdr{};
            if (!probe_supervision_map(path, sup_hdr, error))
                return false;
            result = probe_from_supervision_header(sup_hdr);
            return true;
        }
        if (extension == ".gsmk") {
            GsmkHeader gsmk_hdr{};
            if (!probe_gsmk_mask(path, gsmk_hdr, error))
                return false;
            result = probe_from_gsmk_header(gsmk_hdr);
            return true;
        }

        std::vector<std::uint8_t> data;
        if (!read_file(path, data, error))
            return false;
        if (is_supervision_map(data)) {
            SupervisionMapHeader sup_hdr{};
            if (!parse_supervision_map_header(data.data(), data.size(), sup_hdr, error))
                return false;
            result = probe_from_supervision_header(sup_hdr);
            return true;
        }
        if (is_gsmk_mask(data)) {
            if (data.size() < kGsmkHeaderBytes + 4u || ((data.size() - kGsmkHeaderBytes) % 4u) != 0u) {
                error = "Corrupt GSMK mask payload size";
                return false;
            }
            GsmkHeader gsmk_hdr{};
            if (!parse_gsmk_header(data.data(), data.size(), gsmk_hdr, error))
                return false;
            result = probe_from_gsmk_header(gsmk_hdr);
            return true;
        }
        if (is_png(data)) {
            if (data.size() < 26 || std::memcmp(data.data() + 12, "IHDR", 4) != 0) {
                error = "Invalid PNG header";
                return false;
            }
            const auto read_be32 = [&data](std::size_t offset) {
                return (static_cast<std::uint32_t>(data[offset]) << 24) |
                       (static_cast<std::uint32_t>(data[offset + 1]) << 16) |
                       (static_cast<std::uint32_t>(data[offset + 2]) << 8) |
                       static_cast<std::uint32_t>(data[offset + 3]);
            };
            result.width = static_cast<int>(read_be32(16));
            result.height = static_cast<int>(read_be32(20));
            const int bit_depth = data[24];
            const int color_type = data[25];
            result.channels = color_type == 0 ? 1 : color_type == 2 ? 3
                                                : color_type == 3   ? 3
                                                : color_type == 4   ? 2
                                                                    : 4;
            result.sample_type = bit_depth == 16 ? SampleType::UInt16 : SampleType::UInt8;
            return true;
        }
        if (is_jpeg(data)) {
            return probe_jpeg_bytes(data.data(), data.size(), result, error);
        }
        error = "Unsupported image format: " + path_to_utf8(path);
        return false;
    }

    bool decode(const std::filesystem::path& path, Image& result, std::string& error) {
        std::vector<std::uint8_t> data;
        if (!read_file(path, data, error))
            return false;
        if (is_supervision_map(data))
            return decode_supervision_memory(data.data(), data.size(), result, error);
        if (is_gsmk_mask(data))
            return decode_gsmk_memory(data.data(), data.size(), result, error);
        if (is_jpeg(data))
            return decode_jpeg_bytes(data.data(), data.size(), result, error);
        if (is_png(data))
            return decode_png(data, result, error);
        error = "Unsupported image format: " + path_to_utf8(path);
        return false;
    }

    bool decode_memory(const std::uint8_t* data, const size_t size, Image& result, std::string& error) {
        if (!data || size == 0) {
            error = "Empty image buffer";
            return false;
        }
        if (is_supervision_map({data, size}))
            return decode_supervision_memory(data, size, result, error);
        if (is_gsmk_mask({data, size}))
            return decode_gsmk_memory(data, size, result, error);
        if (size >= 2 && data[0] == 0xff && data[1] == 0xd8)
            return decode_jpeg_bytes(data, size, result, error);
        if (size >= kPngSignature.size() && std::equal(kPngSignature.begin(), kPngSignature.end(), data)) {
            std::vector<std::uint8_t> image_data(data, data + size);
            return decode_png(image_data, result, error);
        }
        error = "Unsupported image buffer format";
        return false;
    }

    bool decode_jpeg_memory(const std::uint8_t* data, const size_t size, Image& result, std::string& error) {
        if (!data || size == 0) {
            error = "Empty JPEG buffer";
            return false;
        }
        return decode_jpeg_bytes(data, size, result, error);
    }

    namespace {
        struct JpegEncodeState {
            jpeg_compress_struct codec{};
            JpegError error{};
            std::FILE* file = nullptr;
            bool created = false;
            ~JpegEncodeState() {
                if (created)
                    jpeg_destroy_compress(&codec);
                if (file)
                    std::fclose(file);
            }
        };

        // The jump stays inside a scalar-only frame; ownership lives in the caller.
        bool encode_jpeg(JpegEncodeState* state, const std::uint8_t* data,
                         int width, int height, int channels, int quality,
                         const char* comment, std::size_t comment_size, bool full_chroma) {
            state->codec.err = jpeg_std_error(&state->error.base);
            state->error.base.error_exit = jpeg_error_exit;
            if (setjmp(state->error.jump)) {
                return false;
            }
            state->created = true;
            jpeg_create_compress(&state->codec);
            jpeg_stdio_dest(&state->codec, state->file);
            state->codec.image_width = width;
            state->codec.image_height = height;
            state->codec.input_components = channels;
            state->codec.in_color_space = channels == 1 ? JCS_GRAYSCALE : JCS_RGB;
            jpeg_set_defaults(&state->codec);
            if (full_chroma && channels == 3) {
                state->codec.comp_info[0].h_samp_factor = 1;
                state->codec.comp_info[0].v_samp_factor = 1;
            }
            jpeg_set_quality(&state->codec, std::clamp(quality, 1, 100), TRUE);
            jpeg_start_compress(&state->codec, TRUE);
            if (comment_size != 0) {
                jpeg_write_marker(&state->codec, JPEG_COM, reinterpret_cast<const JOCTET*>(comment),
                                  static_cast<unsigned int>(std::min<std::size_t>(comment_size, 65533)));
            }
            while (state->codec.next_scanline < state->codec.image_height) {
                JSAMPROW row = const_cast<JSAMPROW>(data + static_cast<std::size_t>(state->codec.next_scanline) * static_cast<std::size_t>(width) * static_cast<std::size_t>(channels));
                jpeg_write_scanlines(&state->codec, &row, 1);
            }
            jpeg_finish_compress(&state->codec);
            return true;
        }
    } // namespace

    bool write_jpeg(const std::filesystem::path& path, const std::uint8_t* data,
                    const int width, const int height, const int channels, const int quality,
                    const std::optional<std::string>& comment, std::string& error) {
        return write_jpeg(path, data, width, height, channels, quality, comment, error, false);
    }

    bool write_jpeg(const std::filesystem::path& path, const std::uint8_t* data,
                    const int width, const int height, const int channels, const int quality,
                    const std::optional<std::string>& comment, std::string& error, const bool full_chroma) {
        if (!data || width <= 0 || height <= 0 || width > JPEG_MAX_DIMENSION || height > JPEG_MAX_DIMENSION ||
            (channels != 1 && channels != 3)) {
            error = "Unsupported JPEG layout";
            return false;
        }
        auto state = std::make_unique<JpegEncodeState>();
        state->file = open_output_file(path);
        if (!state->file) {
            error = "Could not open JPEG output " + path_to_utf8(path);
            return false;
        }
        if (!encode_jpeg(state.get(), data, width, height, channels, quality,
                         comment ? comment->data() : nullptr, comment ? comment->size() : 0, full_chroma)) {
            set_error(error, "JPEG encode failed", state->error.message);
            return false;
        }
        const bool success = std::fclose(state->file) == 0;
        state->file = nullptr;
        if (!success)
            error = "Could not write JPEG output " + path_to_utf8(path);
        return success;
    }

    namespace {
        // Large 8-bit images: filter and deflate horizontal stripes on all cores. Each stripe ends
        // on a byte-aligned sync flush, so the stripes concatenate into one zlib stream (as pigz does).
        constexpr std::size_t kParallelPngMinPixels = std::size_t{1} << 20;

        void append_u32(std::vector<std::uint8_t>& out, const std::uint32_t value) {
            out.push_back(static_cast<std::uint8_t>(value >> 24));
            out.push_back(static_cast<std::uint8_t>(value >> 16));
            out.push_back(static_cast<std::uint8_t>(value >> 8));
            out.push_back(static_cast<std::uint8_t>(value));
        }

        bool write_png_chunk(std::FILE* file, const char* type, const std::uint8_t* data, const std::size_t size) {
            std::vector<std::uint8_t> header;
            append_u32(header, static_cast<std::uint32_t>(size));
            header.insert(header.end(), type, type + 4);
            uLong crc = crc32(0L, reinterpret_cast<const Bytef*>(type), 4);
            if (size > 0)
                crc = crc32_z(crc, data, size);
            std::vector<std::uint8_t> trailer;
            append_u32(trailer, static_cast<std::uint32_t>(crc));
            return std::fwrite(header.data(), 1, header.size(), file) == header.size() &&
                   (size == 0 || std::fwrite(data, 1, size, file) == size) &&
                   std::fwrite(trailer.data(), 1, trailer.size(), file) == trailer.size();
        }

        std::uint8_t paeth_predictor(const int a, const int b, const int c) {
            const int p = a + b - c;
            const int pa = std::abs(p - a);
            const int pb = std::abs(p - b);
            const int pc = std::abs(p - c);
            if (pa <= pb && pa <= pc)
                return static_cast<std::uint8_t>(a);
            return static_cast<std::uint8_t>(pb <= pc ? b : c);
        }

        // libpng's default choice: the filter whose residuals have the smallest absolute sum.
        void filter_png_row(const std::uint8_t* row, const std::uint8_t* prev, const std::size_t row_bytes,
                            const std::size_t bpp, std::uint8_t* out,
                            std::array<std::vector<std::uint8_t>, 5>& candidates) {
            std::array<std::uint64_t, 5> sums{};
            for (std::size_t i = 0; i < row_bytes; ++i) {
                const int x = row[i];
                const int a = i >= bpp ? row[i - bpp] : 0;
                const int b = prev ? prev[i] : 0;
                const int c = prev && i >= bpp ? prev[i - bpp] : 0;
                const std::array<std::uint8_t, 5> residual = {
                    static_cast<std::uint8_t>(x),
                    static_cast<std::uint8_t>(x - a),
                    static_cast<std::uint8_t>(x - b),
                    static_cast<std::uint8_t>(x - ((a + b) >> 1)),
                    static_cast<std::uint8_t>(x - paeth_predictor(a, b, c)),
                };
                for (std::size_t f = 0; f < residual.size(); ++f) {
                    candidates[f][i] = residual[f];
                    sums[f] += static_cast<std::uint64_t>(std::abs(static_cast<int>(static_cast<std::int8_t>(residual[f]))));
                }
            }
            const auto best = static_cast<std::size_t>(std::min_element(sums.begin(), sums.end()) - sums.begin());
            out[0] = static_cast<std::uint8_t>(best);
            std::memcpy(out + 1, candidates[best].data(), row_bytes);
        }

        struct PngStripe {
            std::vector<std::uint8_t> deflated;
            uLong adler = 1;
            std::size_t filtered_bytes = 0;
            bool ok = false;
        };

        void encode_png_stripe(const std::uint8_t* pixels, const int width, const int channels, const int y_begin,
                               const int y_end, const bool last, const int level, PngStripe& stripe) {
            const auto row_bytes = static_cast<std::size_t>(width) * static_cast<std::size_t>(channels);
            const auto rows = static_cast<std::size_t>(y_end - y_begin);
            std::vector<std::uint8_t> filtered(rows * (row_bytes + 1));
            std::array<std::vector<std::uint8_t>, 5> candidates;
            for (auto& candidate : candidates)
                candidate.resize(row_bytes);
            for (int y = y_begin; y < y_end; ++y) {
                const auto* row = pixels + static_cast<std::size_t>(y) * row_bytes;
                const auto* prev = y > 0 ? row - row_bytes : nullptr;
                filter_png_row(row, prev, row_bytes, static_cast<std::size_t>(channels),
                               filtered.data() + static_cast<std::size_t>(y - y_begin) * (row_bytes + 1), candidates);
            }

            z_stream stream{};
            if (deflateInit2(&stream, level, Z_DEFLATED, -15, 8, Z_DEFAULT_STRATEGY) != Z_OK)
                return;
            stripe.deflated.resize(deflateBound(&stream, static_cast<uLong>(filtered.size())) + 64);
            stream.next_in = filtered.data();
            stream.avail_in = static_cast<uInt>(filtered.size());
            stream.next_out = stripe.deflated.data();
            stream.avail_out = static_cast<uInt>(stripe.deflated.size());
            const int status = deflate(&stream, last ? Z_FINISH : Z_SYNC_FLUSH);
            const bool done = last ? status == Z_STREAM_END : (status == Z_OK && stream.avail_in == 0);
            stripe.deflated.resize(stream.total_out);
            deflateEnd(&stream);
            stripe.adler = adler32_z(1L, filtered.data(), filtered.size());
            stripe.filtered_bytes = filtered.size();
            stripe.ok = done;
        }

        bool write_png_parallel(const std::filesystem::path& path, const std::uint8_t* pixels, const int width,
                                const int height, const int channels, const int compression_level,
                                const std::optional<std::string>& comment, std::string& error) {
            const auto row_bytes = static_cast<std::size_t>(width) * static_cast<std::size_t>(channels);
            const unsigned threads = std::max(1u, std::thread::hardware_concurrency());
            // About 8 MiB of pixels per stripe keeps every core busy without hurting the ratio.
            const int stripe_rows = std::max(16, static_cast<int>((std::size_t{8} << 20) / std::max<std::size_t>(row_bytes, 1)));
            const int stripe_count = (height + stripe_rows - 1) / stripe_rows;
            const int level = std::clamp(compression_level, 0, 9);

            std::vector<PngStripe> stripes(static_cast<std::size_t>(stripe_count));
            std::atomic<int> next{0};
            const auto worker = [&] {
                for (int s = next.fetch_add(1); s < stripe_count; s = next.fetch_add(1)) {
                    const int y_begin = s * stripe_rows;
                    const int y_end = std::min(height, y_begin + stripe_rows);
                    encode_png_stripe(pixels, width, channels, y_begin, y_end, s == stripe_count - 1, level,
                                      stripes[static_cast<std::size_t>(s)]);
                }
            };
            std::vector<std::thread> pool;
            const unsigned pool_size = std::min<unsigned>(threads, static_cast<unsigned>(stripe_count));
            pool.reserve(pool_size);
            for (unsigned t = 1; t < pool_size; ++t)
                pool.emplace_back(worker);
            worker();
            for (auto& thread : pool)
                thread.join();
            if (std::any_of(stripes.begin(), stripes.end(), [](const PngStripe& stripe) { return !stripe.ok; })) {
                error = "PNG deflate failed";
                return false;
            }

            uLong adler = stripes.front().adler;
            for (std::size_t s = 1; s < stripes.size(); ++s)
                adler = adler32_combine(adler, stripes[s].adler, static_cast<z_off_t>(stripes[s].filtered_bytes));

            std::FILE* file = open_output_file(path);
            if (!file) {
                error = "Could not open PNG output " + path_to_utf8(path);
                return false;
            }
            static constexpr std::array<std::uint8_t, 8> signature = {0x89, 'P', 'N', 'G', '\r', '\n', 0x1A, '\n'};
            std::vector<std::uint8_t> ihdr;
            append_u32(ihdr, static_cast<std::uint32_t>(width));
            append_u32(ihdr, static_cast<std::uint32_t>(height));
            const std::uint8_t color_type = channels == 1 ? 0 : channels == 2 ? 4
                                                            : channels == 3   ? 2
                                                                              : 6;
            ihdr.insert(ihdr.end(), {8, color_type, 0, 0, 0});
            bool ok = std::fwrite(signature.data(), 1, signature.size(), file) == signature.size() &&
                      write_png_chunk(file, "IHDR", ihdr.data(), ihdr.size());
            if (ok && comment && !comment->empty()) {
                std::vector<std::uint8_t> text = {'C', 'o', 'm', 'm', 'e', 'n', 't', 0};
                text.insert(text.end(), comment->begin(), comment->end());
                ok = write_png_chunk(file, "tEXt", text.data(), text.size());
            }
            const std::uint8_t level_bits = level < 2 ? 0 : level < 6 ? 1
                                                        : level == 6  ? 2
                                                                      : 3;
            std::uint8_t zlib_header[2] = {0x78, static_cast<std::uint8_t>(level_bits << 6)};
            zlib_header[1] = static_cast<std::uint8_t>(zlib_header[1] + (31 - (zlib_header[0] * 256 + zlib_header[1]) % 31));
            ok = ok && write_png_chunk(file, "IDAT", zlib_header, sizeof(zlib_header));
            for (const auto& stripe : stripes) {
                if (!ok)
                    break;
                ok = write_png_chunk(file, "IDAT", stripe.deflated.data(), stripe.deflated.size());
            }
            std::vector<std::uint8_t> checksum;
            append_u32(checksum, static_cast<std::uint32_t>(adler));
            ok = ok && write_png_chunk(file, "IDAT", checksum.data(), checksum.size()) &&
                 write_png_chunk(file, "IEND", nullptr, 0);
            const bool closed = std::fclose(file) == 0;
            if (!ok || !closed)
                error = "Could not write PNG output " + path_to_utf8(path);
            return ok && closed;
        }
    } // namespace

    std::vector<std::byte> encode_png(std::span<const std::uint8_t> pixels,
                                      const int width, const int height, const int channels) {
        if (width <= 0 || height <= 0 || channels < 1 || channels > 4 ||
            std::uint64_t(width) * height * channels != pixels.size())
            return {};
        png_image image{};
        const std::unique_ptr<png_image, decltype(&png_image_free)> guard(&image, png_image_free);
        image.version = PNG_IMAGE_VERSION;
        image.width = width;
        image.height = height;
        constexpr png_uint_32 formats[]{PNG_FORMAT_GRAY, PNG_FORMAT_GA, PNG_FORMAT_RGB, PNG_FORMAT_RGBA};
        image.format = formats[channels - 1];
        image.flags = PNG_IMAGE_FLAG_FAST;
        png_alloc_size_t size = 0;
        if (!png_image_write_to_memory(&image, nullptr, &size, 0, pixels.data(), 0, nullptr)) {
            return {};
        }
        std::vector<std::byte> encoded(size);
        const bool written = png_image_write_to_memory(&image, encoded.data(), &size, 0, pixels.data(), 0, nullptr) != 0;
        if (!written)
            return {};
        encoded.resize(size);
        return encoded;
    }

    bool write_png(const std::filesystem::path& path, const void* data,
                   const int width, const int height, const int channels, const int bit_depth,
                   const int compression_level, const std::optional<std::string>& comment,
                   std::string& error) {
        if (!data || width <= 0 || height <= 0 || channels < 1 || channels > 4 || (bit_depth != 8 && bit_depth != 16)) {
            error = "Unsupported PNG layout";
            return false;
        }
        if (bit_depth == 8 && static_cast<std::size_t>(width) * static_cast<std::size_t>(height) >= kParallelPngMinPixels) {
            return write_png_parallel(path, static_cast<const std::uint8_t*>(data), width, height, channels,
                                      compression_level, comment, error);
        }
        png_structp png = png_create_write_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
        png_infop info = png ? png_create_info_struct(png) : nullptr;
        if (!png || !info) {
            png_destroy_write_struct(&png, &info);
            error = "Could not allocate PNG encoder";
            return false;
        }
        std::FILE* file = open_output_file(path);
        if (!file) {
            png_destroy_write_struct(&png, &info);
            error = "Could not open PNG output " + path_to_utf8(path);
            return false;
        }
        if (setjmp(png_jmpbuf(png))) {
            std::fclose(file);
            png_destroy_write_struct(&png, &info);
            error = "PNG encode failed";
            return false;
        }
        png_init_io(png, file);
        const int color_type = channels == 1 ? PNG_COLOR_TYPE_GRAY : channels == 2 ? PNG_COLOR_TYPE_GRAY_ALPHA
                                                                 : channels == 3   ? PNG_COLOR_TYPE_RGB
                                                                                   : PNG_COLOR_TYPE_RGBA;
        png_set_IHDR(png, info, width, height, bit_depth, color_type, PNG_INTERLACE_NONE,
                     PNG_COMPRESSION_TYPE_DEFAULT, PNG_FILTER_TYPE_DEFAULT);
        png_set_compression_level(png, std::clamp(compression_level, 0, 9));
        png_set_compression_strategy(png, Z_DEFAULT_STRATEGY);
        png_text text{};
        if (comment && !comment->empty()) {
            text.compression = PNG_TEXT_COMPRESSION_NONE;
            text.key = const_cast<png_charp>("Comment");
            text.text = const_cast<png_charp>(comment->c_str());
            png_set_text(png, info, &text, 1);
        }
        png_write_info(png, info);
        if constexpr (std::endian::native == std::endian::little) {
            if (bit_depth == 16)
                png_set_swap(png);
        }
        const auto row_bytes = static_cast<std::size_t>(width) * channels * (bit_depth / 8);
        std::vector<png_bytep> rows(height);
        auto* bytes = static_cast<png_bytep>(const_cast<void*>(data));
        for (int y = 0; y < height; ++y)
            rows[y] = bytes + static_cast<std::size_t>(y) * row_bytes;
        const bool encoded = write_png_pixels(png, info, rows.data());
        png_destroy_write_struct(&png, &info);
        const bool closed = std::fclose(file) == 0;
        if (!encoded)
            error = "PNG encode failed";
        else if (!closed)
            error = "Could not write PNG output " + path_to_utf8(path);
        return encoded && closed;
    }

} // namespace geosun::splat::core::image_codecs
