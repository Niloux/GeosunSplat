/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#pragma once

#include "core/tensor.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

struct CUstream_st;
using cudaStream_t = CUstream_st*;

namespace geosun::splat::io {
    struct MaskedImageFill;

    enum class DecodeFormat {
        RGB,        // 3-channel RGB [C,H,W]
        Grayscale,  // 1-channel grayscale [H,W]
        Mask,       // Grayscale with correctly rounded byte mask normalization
        MaskNearest // Grayscale mask downscaled with nearest-neighbor to preserve discrete labels
    };

    enum class RgbLayout {
        HWC, // interleaved [H, W, 3]
        CHW  // planar [3, H, W]
    };

    // Callback used by the low-level CUDA/nvJPEG decoder to allocate destination
    // device memory from the caller's pool/tensor allocator.
    using DeviceU8AllocFn = uint8_t* (*)(void* user, size_t bytes, cudaStream_t stream);

    // Optional async host-to-device upload callback (e.g. PipelinedImageLoader's pinned ring).
    // Contract: the callback must finish reading `src` synchronously before returning (e.g. via
    // memcpy into a stream-tracked pinned staging slot), as callers may immediately free `src`
    // without synchronizing `stream`.
    using HostToDeviceUploadFn = geosun::splat::core::Tensor (*)(
        void* user,
        const void* src,
        size_t nbytes,
        const geosun::splat::core::TensorShape& shape,
        geosun::splat::core::DataType dtype,
        cudaStream_t stream);

    struct RawJpegDecodeResult {
        int width = 0;
        int height = 0;
        bool is_planar = false;
        bool used_nvjpeg = false;
    };

    // Native CUDA::nvjpeg + libjpeg-turbo CPU fallback JPEG decoder.
    // Preserves v1.2.4's exact GPU Lanczos / nearest resize and mask normalization pipeline.
    class NvJpegDecoder {
    public:
        struct Options {
            int device_id = -1;
            size_t decoder_pool_size = 1;
            bool enable_fallback = true;
            bool create_eagerly = false;
        };

        struct DecodeContext {
            void* nvjpeg_handle = nullptr;
            void* nvjpeg_gpu_decoder = nullptr;
            void* nvjpeg_gpu_state = nullptr;
            void* nvjpeg_hybrid_decoder = nullptr;
            void* nvjpeg_hybrid_state = nullptr;
            void* nvjpeg_pinned_buf = nullptr;
            void* nvjpeg_device_buf = nullptr;
            void* nvjpeg_stream = nullptr;
            void* nvjpeg_params = nullptr;
            bool nvjpeg_initialized = false;
            void* tj_handle = nullptr;
            void* ready_event = nullptr;
            bool event_pending = false;
            std::vector<uint8_t> host_buf;

            DecodeContext() = default;
            DecodeContext(const DecodeContext&) = delete;
            DecodeContext& operator=(const DecodeContext&) = delete;
        };

        explicit NvJpegDecoder(const Options& options = {});
        ~NvJpegDecoder();

        NvJpegDecoder(const NvJpegDecoder&) = delete;
        NvJpegDecoder& operator=(const NvJpegDecoder&) = delete;

        [[nodiscard]] static size_t live_count();
        [[nodiscard]] static bool is_available();
        [[nodiscard]] static std::string_view jpeg_decoder();

        // Low-level GPU decode implemented in nvjpeg_decoder.cu.
        // Uses an internal pooled DecodeContext owned by this decoder (zero leaks).
        // Allocates destination device memory through `alloc(alloc_user, bytes, stream)`.
        bool decode_jpeg_raw(std::span<const uint8_t> jpeg_bytes,
                             bool grayscale,
                             bool prefer_planar_rgb,
                             DeviceU8AllocFn alloc,
                             void* alloc_user,
                             RawJpegDecodeResult& out_info,
                             std::string& out_error,
                             cudaStream_t stream = nullptr);

        // High-level tensor decode helpers preserving v1.2.4 resize & mask math.
        geosun::splat::core::Tensor load_image_gpu(
            const std::filesystem::path& path,
            int resize_factor = 1,
            int max_width = 0,
            void* cuda_stream = nullptr,
            DecodeFormat format = DecodeFormat::RGB,
            bool output_uint8 = false,
            const MaskedImageFill* masked_fill = nullptr);

        geosun::splat::core::Tensor load_image_from_memory_gpu(
            const std::vector<uint8_t>& jpeg_data,
            int resize_factor = 1,
            int max_width = 0,
            void* cuda_stream = nullptr,
            DecodeFormat format = DecodeFormat::RGB,
            bool output_uint8 = false,
            const MaskedImageFill* masked_fill = nullptr);

        std::vector<geosun::splat::core::Tensor> decode_jpeg_batch_from_spans(
            const std::vector<std::pair<const uint8_t*, size_t>>& jpeg_spans,
            void* cuda_stream = nullptr,
            bool output_uint8 = false,
            bool synchronize = true,
            std::vector<geosun::splat::core::Tensor*>* reusable_hwc = nullptr,
            std::vector<geosun::splat::core::Tensor*>* reusable_outputs = nullptr);

        [[nodiscard]] uint64_t nvjpeg_decode_count() const noexcept;
        [[nodiscard]] uint64_t fallback_decode_count() const noexcept;

    private:
        struct Impl;
        std::unique_ptr<Impl> impl_;
    };

    // Derived disk-cache JPEG encoder backed by libjpeg-turbo (4:4:4 sampling).
    [[nodiscard]] std::vector<uint8_t> encode_rgb_to_jpeg(
        const geosun::splat::core::Tensor& image,
        int quality = 95,
        void* cuda_stream = nullptr);

    // Lossless zlib-compressed raw typed sidecar cache (replaces JPEG2000).
    // Preserves uint8, uint16 (stored in Float16 tensor containers), and float32 samples bit-for-bit.
    [[nodiscard]] bool is_lossless_sidecar_cache(std::span<const uint8_t> bytes) noexcept;
    [[nodiscard]] bool is_lossless_sidecar_cache(const std::vector<uint8_t>& bytes) noexcept;

    [[nodiscard]] std::vector<uint8_t> encode_rgb_to_lossless_sidecar(
        const geosun::splat::core::Tensor& image,
        RgbLayout layout,
        void* cuda_stream = nullptr);

    [[nodiscard]] std::vector<uint8_t> encode_grayscale_to_lossless_sidecar(
        const geosun::splat::core::Tensor& image,
        void* cuda_stream = nullptr,
        bool eight_bit = false);

    // Decodes lossless sidecar verbatim into its stored sample type:
    //   UInt8  -> DataType::UInt8
    //   UInt16 -> DataType::Float16 (raw uint16_t container)
    //   Float32 -> DataType::Float32
    // When `upload_fn` is provided, host bytes are staged asynchronously through it without
    // forcing a blocking cudaStreamSynchronize.
    [[nodiscard]] geosun::splat::core::Tensor decode_lossless_sidecar_raw_to_gpu(
        std::span<const uint8_t> bytes,
        void* cuda_stream = nullptr,
        HostToDeviceUploadFn upload_fn = nullptr,
        void* upload_user = nullptr);

    // Drop-in replacement for decode_jpeg2k_16bit_from_memory_gpu:
    // Decodes UInt16 sidecars into normalized Float32 [0,1] (using normalize_mask_u16
    // when exact_mask is true), UInt8 into UInt8 when allow_uint8 is true (else Float32),
    // and Float32 verbatim. RGB returns interleaved [H,W,3]; grayscale returns [H,W].
    [[nodiscard]] geosun::splat::core::Tensor decode_lossless_sidecar_to_gpu(
        std::span<const uint8_t> bytes,
        void* cuda_stream = nullptr,
        bool synchronize = true,
        bool allow_uint8 = false,
        bool exact_mask = false,
        HostToDeviceUploadFn upload_fn = nullptr,
        void* upload_user = nullptr);

} // namespace geosun::splat::io
