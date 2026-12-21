/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "io/nvjpeg_decoder.hpp"
#include "core/cuda/lanczos_resize/lanczos_resize.hpp"
#include "core/cuda/mask_normalization.hpp"
#include "core/path_utils.hpp"
#include "core/tensor.hpp"
#include "core/tensor/internal/cuda_stream_context.hpp"
#include "cuda/image_format_kernels.cuh"
#include "cuda/masked_image_fill.hpp"

#include <cuda_runtime.h>
#include <turbojpeg.h>
#include <zlib.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace geosun::splat::io {

    namespace {

        constexpr int LANCZOS_KERNEL_SIZE = 2;

        // Lossless sidecar binary format header (32 bytes, little-endian):
        //   [0..7]   magic: "LFZSIDE\x01"
        //   [8]      sample_type: 1=UInt8, 2=UInt16, 3=Float32
        //   [9]      ndim: 1..3
        //   [10]     layout: 0=raw/gray, 1=HWC, 2=CHW
        //   [11]     reserved (0)
        //   [12..23] uint32_t dims[3]
        //   [24..31] uint64_t raw_size (uncompressed payload bytes)
        constexpr std::array<uint8_t, 8> kSidecarMagic{'L', 'F', 'Z', 'S', 'I', 'D', 'E', 1};
        constexpr size_t kSidecarHeaderBytes = 32;

        enum class SidecarSampleType : uint8_t {
            UInt8 = 1,
            UInt16 = 2,
            Float32 = 3
        };

        size_t sidecar_sample_bytes(const SidecarSampleType type) {
            switch (type) {
            case SidecarSampleType::UInt8: return 1;
            case SidecarSampleType::UInt16: return 2;
            case SidecarSampleType::Float32: return 4;
            default: throw std::runtime_error("Unsupported lossless sidecar sample type");
            }
        }

        geosun::splat::core::DataType sidecar_raw_dtype(const SidecarSampleType type) {
            switch (type) {
            case SidecarSampleType::UInt8: return geosun::splat::core::DataType::UInt8;
            // Float16 is the 2-byte container used across GeosunSplat for raw uint16 samples.
            case SidecarSampleType::UInt16: return geosun::splat::core::DataType::Float16;
            case SidecarSampleType::Float32: return geosun::splat::core::DataType::Float32;
            default: throw std::runtime_error("Unsupported lossless sidecar sample type");
            }
        }

        std::vector<uint8_t> read_file_bytes(const std::filesystem::path& path) {
            std::ifstream file;
            if (!geosun::splat::core::open_file_for_read(path, std::ios::binary | std::ios::ate, file)) {
                throw std::runtime_error("Failed to open image file: " + geosun::splat::core::path_to_utf8(path));
            }
            const auto file_size = file.tellg();
            if (file_size <= 0) {
                throw std::runtime_error("Empty or unreadable image file: " + geosun::splat::core::path_to_utf8(path));
            }
            file.seekg(0, std::ios::beg);
            std::vector<uint8_t> buffer(static_cast<size_t>(file_size));
            if (!file.read(reinterpret_cast<char*>(buffer.data()), file_size)) {
                throw std::runtime_error("Failed to read image file: " + geosun::splat::core::path_to_utf8(path));
            }
            return buffer;
        }

        std::pair<int, int> compute_v124_target_dims(const int src_width,
                                                     const int src_height,
                                                     const int resize_factor,
                                                     const int max_width) {
            int target_width = src_width;
            int target_height = src_height;
            if (resize_factor > 1) {
                target_width = std::max(1, target_width / resize_factor);
                target_height = std::max(1, target_height / resize_factor);
            }
            if (max_width > 0 && (target_width > max_width || target_height > max_width)) {
                if (target_width > target_height) {
                    target_height = std::max(1, max_width * target_height / target_width);
                    target_width = max_width;
                } else {
                    target_width = std::max(1, max_width * target_width / target_height);
                    target_height = max_width;
                }
            }
            return {target_width, target_height};
        }

        struct TensorAllocContext {
            geosun::splat::core::Tensor* target = nullptr;
            bool grayscale = false;
            int expected_width = 0;
            int expected_height = 0;
        };

        uint8_t* alloc_u8_tensor_buffer(void* const user, const size_t bytes, const cudaStream_t stream) {
            auto* ctx = static_cast<TensorAllocContext*>(user);
            if (!ctx || !ctx->target || bytes == 0) {
                return nullptr;
            }
            const geosun::splat::core::CUDAStreamGuard guard(stream);
            const size_t channels = ctx->grayscale ? 1 : 3;
            const size_t pixels = bytes / channels;
            const geosun::splat::core::TensorShape shape =
                (ctx->expected_width > 0 && ctx->expected_height > 0)
                    ? (ctx->grayscale
                           ? geosun::splat::core::TensorShape({static_cast<size_t>(ctx->expected_height),
                                                     static_cast<size_t>(ctx->expected_width)})
                           : geosun::splat::core::TensorShape({static_cast<size_t>(ctx->expected_height),
                                                     static_cast<size_t>(ctx->expected_width), 3}))
                    : geosun::splat::core::TensorShape({pixels, channels});

            if (ctx->target->is_valid() &&
                ctx->target->device() == geosun::splat::core::Device::CUDA &&
                ctx->target->dtype() == geosun::splat::core::DataType::UInt8 &&
                ctx->target->is_contiguous() &&
                ctx->target->bytes() == bytes) {
                ctx->target->set_stream(stream);
                return ctx->target->ptr<uint8_t>();
            }
            *ctx->target = geosun::splat::core::Tensor::empty(shape, geosun::splat::core::Device::CUDA, geosun::splat::core::DataType::UInt8);
            ctx->target->set_stream(stream);
            return ctx->target->ptr<uint8_t>();
        }

        bool peek_jpeg_dimensions(const std::span<const uint8_t> jpeg_bytes, int& width, int& height) {
            thread_local struct TjHandle {
                tjhandle handle = tjInitDecompress();
                ~TjHandle() {
                    if (handle) {
                        tjDestroy(handle);
                    }
                }
            } holder;
            if (!holder.handle) {
                return false;
            }
            int subsamp = 0;
            int colorspace = 0;
            return tjDecompressHeader3(
                       holder.handle, jpeg_bytes.data(), static_cast<unsigned long>(jpeg_bytes.size()),
                       &width, &height, &subsamp, &colorspace) == 0 &&
                   width > 0 && height > 0;
        }

        void sync_stream_if_needed(const cudaStream_t stream, const bool synchronize) {
            if (!synchronize) {
                return;
            }
            const cudaError_t err = cudaStreamSynchronize(stream);
            if (err != cudaSuccess) {
                throw std::runtime_error(std::string("CUDA stream sync failed: ") + cudaGetErrorString(err));
            }
        }

        std::vector<uint8_t> compress_sidecar_bytes(const SidecarSampleType sample_type,
                                                    const std::span<const uint32_t> dims,
                                                    const uint8_t layout,
                                                    const uint8_t* const raw_data,
                                                    const size_t raw_size) {
            if (dims.empty() || dims.size() > 3 || raw_size == 0 || !raw_data) {
                throw std::runtime_error("Invalid lossless sidecar encode parameters");
            }
            if (raw_size > static_cast<size_t>(std::numeric_limits<uLong>::max())) {
                throw std::runtime_error("Lossless sidecar payload exceeds zlib uLong limit");
            }
            uLongf bound = compressBound(static_cast<uLong>(raw_size));
            std::vector<uint8_t> out(kSidecarHeaderBytes + static_cast<size_t>(bound), 0);

            std::memcpy(out.data(), kSidecarMagic.data(), kSidecarMagic.size());
            out[8] = static_cast<uint8_t>(sample_type);
            out[9] = static_cast<uint8_t>(dims.size());
            out[10] = layout;
            out[11] = 0;
            for (size_t d = 0; d < dims.size(); ++d) {
                std::memcpy(out.data() + 12 + 4 * d, &dims[d], sizeof(uint32_t));
            }
            const uint64_t raw_size_u64 = static_cast<uint64_t>(raw_size);
            std::memcpy(out.data() + 24, &raw_size_u64, sizeof(raw_size_u64));

            const int zrc = compress2(
                out.data() + kSidecarHeaderBytes,
                &bound,
                raw_data,
                static_cast<uLong>(raw_size),
                Z_BEST_SPEED);
            if (zrc != Z_OK) {
                throw std::runtime_error("zlib compress2 failed with code " + std::to_string(zrc));
            }
            out.resize(kSidecarHeaderBytes + static_cast<size_t>(bound));
            return out;
        }

    } // namespace

    geosun::splat::core::Tensor NvJpegDecoder::load_image_gpu(const std::filesystem::path& path,
                                                    const int resize_factor,
                                                    const int max_width,
                                                    void* const cuda_stream,
                                                    const DecodeFormat format,
                                                    const bool output_uint8,
                                                    const MaskedImageFill* const masked_fill) {
        const auto bytes = read_file_bytes(path);
        return load_image_from_memory_gpu(
            bytes, resize_factor, max_width, cuda_stream, format, output_uint8, masked_fill);
    }

    geosun::splat::core::Tensor NvJpegDecoder::load_image_from_memory_gpu(
        const std::vector<uint8_t>& jpeg_data,
        const int resize_factor,
        const int max_width,
        void* const cuda_stream,
        const DecodeFormat format,
        const bool output_uint8,
        const MaskedImageFill* const masked_fill) {
        using namespace geosun::splat::core;
        if (jpeg_data.empty()) {
            throw std::runtime_error("Empty JPEG data");
        }
        const auto stream = static_cast<cudaStream_t>(cuda_stream);
        const CUDAStreamGuard stream_guard(stream);
        const bool is_grayscale = (format != DecodeFormat::RGB);

        // Pre-probe dimensions so the tensor is allocated directly at its exact final shape.
        int probed_w = 0;
        int probed_h = 0;
        (void)peek_jpeg_dimensions(jpeg_data, probed_w, probed_h);

        Tensor decoded_aux;
        TensorAllocContext alloc_ctx{
            .target = &decoded_aux,
            .grayscale = is_grayscale,
            .expected_width = probed_w,
            .expected_height = probed_h};

        RawJpegDecodeResult info;
        std::string err;
        const bool ok = decode_jpeg_raw(
            jpeg_data, is_grayscale, /*prefer_planar_rgb=*/false,
            &alloc_u8_tensor_buffer, &alloc_ctx, info, err, stream);
        if (!ok) {
            throw std::runtime_error("JPEG decode failed: " + err);
        }

        const int src_width = info.width;
        const int src_height = info.height;
        const TensorShape expected_shape =
            is_grayscale
                ? TensorShape({static_cast<size_t>(src_height), static_cast<size_t>(src_width)})
                : TensorShape({static_cast<size_t>(src_height), static_cast<size_t>(src_width), 3});
        if (decoded_aux.shape() != expected_shape) {
            decoded_aux = decoded_aux.reshape(expected_shape);
        }

        if (masked_fill) {
            fill_masked_image(decoded_aux, *masked_fill, stream);
        }

        const auto [target_width, target_height] =
            compute_v124_target_dims(src_width, src_height, resize_factor, max_width);
        const bool needs_resize = (target_width != src_width || target_height != src_height);

        Tensor output_tensor;
        if (needs_resize) {
            if (is_grayscale) {
                if (format == DecodeFormat::MaskNearest) {
                    output_tensor = resize_mask_nearest(decoded_aux, target_height, target_width, stream);
                } else {
                    output_tensor = lanczos_resize_grayscale(
                        decoded_aux, target_height, target_width,
                        LANCZOS_KERNEL_SIZE, stream, format == DecodeFormat::Mask);
                }
            } else {
                output_tensor = lanczos_resize(
                    decoded_aux, target_height, target_width, LANCZOS_KERNEL_SIZE, stream);
                if (output_uint8) {
                    auto u8_out = Tensor::empty(output_tensor.shape(), Device::CUDA, DataType::UInt8);
                    u8_out.set_stream(stream);
                    cuda::launch_float32_chw_to_uint8_chw(
                        output_tensor.ptr<float>(),
                        u8_out.ptr<uint8_t>(),
                        output_tensor.shape()[1],
                        output_tensor.shape()[2],
                        output_tensor.shape()[0],
                        stream);
                    output_tensor = std::move(u8_out);
                }
            }
        } else if (is_grayscale) {
            const size_t H = static_cast<size_t>(src_height);
            const size_t W = static_cast<size_t>(src_width);
            if (format == DecodeFormat::Mask || format == DecodeFormat::MaskNearest) {
                output_tensor = geosun::splat::core::cuda::normalize_mask_bytes(decoded_aux).reshape(TensorShape({H, W}));
            } else {
                output_tensor = Tensor::empty(TensorShape({H, W}), Device::CUDA, DataType::Float32);
                output_tensor.set_stream(stream);
                cuda::launch_uint8_hw_to_float32_hw(
                    decoded_aux.ptr<uint8_t>(), output_tensor.ptr<float>(), H, W, stream);
            }
        } else {
            const size_t H = static_cast<size_t>(src_height);
            const size_t W = static_cast<size_t>(src_width);
            if (output_uint8) {
                output_tensor = Tensor::empty(TensorShape({3, H, W}), Device::CUDA, DataType::UInt8);
                output_tensor.set_stream(stream);
                cuda::launch_uint8_hwc_to_uint8_chw(
                    decoded_aux.ptr<uint8_t>(), output_tensor.ptr<uint8_t>(), H, W, 3, stream);
            } else {
                output_tensor = Tensor::empty(TensorShape({3, H, W}), Device::CUDA, DataType::Float32);
                output_tensor.set_stream(stream);
                cuda::launch_uint8_hwc_to_float32_chw(
                    decoded_aux.ptr<uint8_t>(), output_tensor.ptr<float>(), H, W, 3, stream);
            }
        }

        sync_stream_if_needed(stream, true);
        output_tensor.set_stream(stream);
        return output_tensor;
    }

    std::vector<geosun::splat::core::Tensor> NvJpegDecoder::decode_jpeg_batch_from_spans(
        const std::vector<std::pair<const uint8_t*, size_t>>& jpeg_spans,
        void* const cuda_stream,
        const bool output_uint8,
        const bool synchronize,
        std::vector<geosun::splat::core::Tensor*>* const reusable_hwc,
        std::vector<geosun::splat::core::Tensor*>* const reusable_outputs) {
        using namespace geosun::splat::core;
        if (jpeg_spans.empty()) {
            return {};
        }
        const auto stream = static_cast<cudaStream_t>(cuda_stream);
        const CUDAStreamGuard stream_guard(stream);

        std::vector<Tensor> outputs;
        outputs.reserve(jpeg_spans.size());

        for (size_t i = 0; i < jpeg_spans.size(); ++i) {
            const auto [ptr, size] = jpeg_spans[i];
            if (!ptr || size == 0) {
                throw std::runtime_error("Empty JPEG batch input");
            }
            const std::span<const uint8_t> span(ptr, size);
            int probed_w = 0;
            int probed_h = 0;
            (void)peek_jpeg_dimensions(span, probed_w, probed_h);

            Tensor local_stage;
            Tensor* stage_ptr = &local_stage;
            if (output_uint8 && reusable_outputs && i < reusable_outputs->size() && (*reusable_outputs)[i]) {
                stage_ptr = (*reusable_outputs)[i];
            } else if (!output_uint8 && reusable_hwc && i < reusable_hwc->size() && (*reusable_hwc)[i]) {
                stage_ptr = (*reusable_hwc)[i];
            }

            TensorAllocContext alloc_ctx{
                .target = stage_ptr,
                .grayscale = false,
                .expected_width = probed_w,
                .expected_height = probed_h};

            RawJpegDecodeResult info;
            std::string err;
            const bool ok = decode_jpeg_raw(
                span, /*grayscale=*/false, /*prefer_planar_rgb=*/output_uint8,
                &alloc_u8_tensor_buffer, &alloc_ctx, info, err, stream);
            if (!ok) {
                throw std::runtime_error("JPEG batch decode failed: " + err);
            }

            const size_t H = static_cast<size_t>(info.height);
            const size_t W = static_cast<size_t>(info.width);
            const TensorShape chw_shape({3, H, W});
            const TensorShape hwc_shape({H, W, 3});

            if (output_uint8) {
                if (info.is_planar) {
                    // Return a distinct view handle so consumer set_stream(training_stream_)
                    // does not mutate the ring slot's own decode_stream_ metadata; cross-stream
                    // reuse ordering is enforced by DecodedFrameRing's per-slot CUDA event.
                    outputs.push_back(stage_ptr->reshape(chw_shape));
                } else {
                    const Tensor hwc = stage_ptr->shape() == hwc_shape ? *stage_ptr : stage_ptr->reshape(hwc_shape);
                    Tensor chw = Tensor::empty(chw_shape, Device::CUDA, DataType::UInt8);
                    chw.set_stream(stream);
                    cuda::launch_uint8_hwc_to_uint8_chw(
                        hwc.ptr<uint8_t>(), chw.ptr<uint8_t>(), H, W, 3, stream);
                    outputs.push_back(std::move(chw));
                }
            } else {
                Tensor out;
                if (reusable_outputs && i < reusable_outputs->size() && (*reusable_outputs)[i] &&
                    (*reusable_outputs)[i]->is_valid() &&
                    (*reusable_outputs)[i]->shape() == chw_shape &&
                    (*reusable_outputs)[i]->device() == Device::CUDA &&
                    (*reusable_outputs)[i]->dtype() == DataType::Float32) {
                    out = *(*reusable_outputs)[i];
                } else {
                    out = Tensor::empty(chw_shape, Device::CUDA, DataType::Float32);
                    if (reusable_outputs && i < reusable_outputs->size() && (*reusable_outputs)[i]) {
                        *(*reusable_outputs)[i] = out;
                    }
                }
                out.set_stream(stream);
                if (info.is_planar) {
                    cuda::launch_uint8_chw_to_float32_chw(
                        stage_ptr->ptr<uint8_t>(), out.ptr<float>(), 3 * H * W, stream);
                } else {
                    cuda::launch_uint8_hwc_to_float32_chw(
                        stage_ptr->ptr<uint8_t>(), out.ptr<float>(), H, W, 3, stream);
                }
                outputs.push_back(out.reshape(chw_shape));
            }
        }

        sync_stream_if_needed(stream, synchronize);
        return outputs;
    }

    std::vector<uint8_t> encode_rgb_to_jpeg(const geosun::splat::core::Tensor& image,
                                            const int quality,
                                            void* const cuda_stream) {
        using namespace geosun::splat::core;
        if (!image.is_valid() || image.ndim() != 3) {
            throw std::runtime_error("encode_rgb_to_jpeg expects a valid 3D tensor");
        }
        const auto stream = static_cast<cudaStream_t>(cuda_stream);
        const CUDAStreamGuard stream_guard(stream);
        image.sync_to_stream(stream);

        const auto& shape = image.shape();
        const bool is_hwc = (shape[2] == 3);
        const bool is_chw = !is_hwc && (shape[0] == 3);
        if (!is_hwc && !is_chw) {
            throw std::runtime_error("encode_rgb_to_jpeg expects 3-channel HWC or CHW tensor");
        }

        const int height = static_cast<int>(is_chw ? shape[1] : shape[0]);
        const int width = static_cast<int>(is_chw ? shape[2] : shape[1]);

        Tensor hwc_u8;
        if (is_chw) {
            auto permuted = image.permute({1, 2, 0}).contiguous();
            hwc_u8 = (permuted.dtype() == DataType::Float32)
                         ? (permuted * 255.0f).clamp(0.0f, 255.0f).to(DataType::UInt8)
                         : permuted.to(DataType::UInt8);
        } else {
            hwc_u8 = (image.dtype() == DataType::Float32)
                         ? (image * 255.0f).clamp(0.0f, 255.0f).to(DataType::UInt8)
                         : image.to(DataType::UInt8);
        }
        const Tensor cpu_u8 = hwc_u8.contiguous().cpu();

        tjhandle tj = tjInitCompress();
        if (!tj) {
            throw std::runtime_error("tjInitCompress failed");
        }
        unsigned char* jpeg_buf = nullptr;
        unsigned long jpeg_size = 0;
        const int clamped_quality = std::clamp(quality, 1, 100);
        const int rc = tjCompress2(
            tj,
            cpu_u8.ptr<uint8_t>(),
            width,
            width * 3,
            height,
            TJPF_RGB,
            &jpeg_buf,
            &jpeg_size,
            TJSAMP_444,
            clamped_quality,
            TJFLAG_ACCURATEDCT);
        if (rc != 0 || !jpeg_buf) {
            const std::string err = tjGetErrorStr2(tj);
            if (jpeg_buf) {
                tjFree(jpeg_buf);
            }
            tjDestroy(tj);
            throw std::runtime_error("libjpeg-turbo tjCompress2 failed: " + err);
        }
        std::vector<uint8_t> out(jpeg_buf, jpeg_buf + jpeg_size);
        tjFree(jpeg_buf);
        tjDestroy(tj);
        return out;
    }

    bool is_lossless_sidecar_cache(const std::span<const uint8_t> bytes) noexcept {
        return bytes.size() >= kSidecarHeaderBytes &&
               std::memcmp(bytes.data(), kSidecarMagic.data(), kSidecarMagic.size()) == 0;
    }

    bool is_lossless_sidecar_cache(const std::vector<uint8_t>& bytes) noexcept {
        return is_lossless_sidecar_cache(std::span<const uint8_t>(bytes.data(), bytes.size()));
    }

    std::vector<uint8_t> encode_rgb_to_lossless_sidecar(const geosun::splat::core::Tensor& image,
                                                        const RgbLayout layout,
                                                        void* const cuda_stream) {
        using namespace geosun::splat::core;
        if (!image.is_valid() || image.ndim() != 3) {
            throw std::runtime_error("encode_rgb_to_lossless_sidecar expects a 3D tensor");
        }
        const bool is_chw = (layout == RgbLayout::CHW);
        if ((is_chw && image.shape()[0] != 3) || (!is_chw && image.shape()[2] != 3)) {
            throw std::runtime_error("encode_rgb_to_lossless_sidecar expects 3 RGB channels in the stated layout");
        }

        const auto stream = static_cast<cudaStream_t>(cuda_stream);
        const CUDAStreamGuard guard(stream);
        image.sync_to_stream(stream);

        Tensor hwc = is_chw ? image.permute({1, 2, 0}).contiguous() : image.contiguous();
        const size_t height = hwc.shape()[0];
        const size_t width = hwc.shape()[1];
        const std::array<uint32_t, 3> dims{
            static_cast<uint32_t>(height), static_cast<uint32_t>(width), 3u};

        Tensor u16_cpu;
        if (hwc.dtype() == DataType::Float16) {
            u16_cpu = hwc.cpu();
        } else if (hwc.dtype() == DataType::Float32) {
            auto gpu_u16 = Tensor::empty(hwc.shape(), Device::CUDA, DataType::Float16);
            gpu_u16.set_stream(stream);
            if (hwc.device() != Device::CUDA) {
                hwc = hwc.to(Device::CUDA, stream);
            }
            cuda::launch_float32_hwc_to_uint16_hwc(
                hwc.ptr<float>(),
                reinterpret_cast<uint16_t*>(gpu_u16.data_ptr()),
                height, width, 3, stream);
            sync_stream_if_needed(stream, true);
            u16_cpu = gpu_u16.cpu();
        } else {
            throw std::runtime_error("encode_rgb_to_lossless_sidecar expects Float32 or uint16 (Float16 container)");
        }

        return compress_sidecar_bytes(
            SidecarSampleType::UInt16,
            dims,
            /*layout=*/1,
            static_cast<const uint8_t*>(u16_cpu.data_ptr()),
            u16_cpu.bytes());
    }

    std::vector<uint8_t> encode_grayscale_to_lossless_sidecar(const geosun::splat::core::Tensor& image,
                                                              void* const cuda_stream,
                                                              const bool eight_bit) {
        using namespace geosun::splat::core;
        if (!image.is_valid() || image.ndim() != 2) {
            throw std::runtime_error("encode_grayscale_to_lossless_sidecar expects a 2D [H,W] tensor");
        }
        const auto stream = static_cast<cudaStream_t>(cuda_stream);
        const CUDAStreamGuard guard(stream);
        image.sync_to_stream(stream);

        const size_t height = image.shape()[0];
        const size_t width = image.shape()[1];
        const std::array<uint32_t, 2> dims{
            static_cast<uint32_t>(height), static_cast<uint32_t>(width)};

        if (eight_bit) {
            Tensor u8_cpu;
            if (image.dtype() == DataType::UInt8) {
                u8_cpu = image.contiguous().cpu();
            } else if (image.dtype() == DataType::Float32) {
                Tensor src = image.device() == Device::CUDA ? image.contiguous() : image.to(Device::CUDA, stream);
                auto gpu_u8 = Tensor::empty(image.shape(), Device::CUDA, DataType::UInt8);
                gpu_u8.set_stream(stream);
                cuda::launch_float32_chw_to_uint8_chw(
                    src.ptr<float>(), gpu_u8.ptr<uint8_t>(), height, width, 1, stream);
                sync_stream_if_needed(stream, true);
                u8_cpu = gpu_u8.cpu();
            } else {
                throw std::runtime_error("8-bit grayscale sidecar expects UInt8 or Float32 tensor");
            }
            return compress_sidecar_bytes(
                SidecarSampleType::UInt8,
                dims,
                /*layout=*/0,
                static_cast<const uint8_t*>(u8_cpu.data_ptr()),
                u8_cpu.bytes());
        }

        Tensor u16_cpu;
        if (image.dtype() == DataType::Float16) {
            u16_cpu = image.contiguous().cpu();
        } else if (image.dtype() == DataType::Float32) {
            Tensor src = image.device() == Device::CUDA ? image.contiguous() : image.to(Device::CUDA, stream);
            auto gpu_u16 = Tensor::empty(image.shape(), Device::CUDA, DataType::Float16);
            gpu_u16.set_stream(stream);
            cuda::launch_float32_hwc_to_uint16_hwc(
                src.ptr<float>(),
                reinterpret_cast<uint16_t*>(gpu_u16.data_ptr()),
                height, width, 1, stream);
            sync_stream_if_needed(stream, true);
            u16_cpu = gpu_u16.cpu();
        } else {
            throw std::runtime_error("16-bit grayscale sidecar expects Float32 or uint16 (Float16 container)");
        }
        return compress_sidecar_bytes(
            SidecarSampleType::UInt16,
            dims,
            /*layout=*/0,
            static_cast<const uint8_t*>(u16_cpu.data_ptr()),
            u16_cpu.bytes());
    }

    geosun::splat::core::Tensor decode_lossless_sidecar_raw_to_gpu(const std::span<const uint8_t> bytes,
                                                         void* const cuda_stream) {
        using namespace geosun::splat::core;
        if (!is_lossless_sidecar_cache(bytes)) {
            throw std::runtime_error("Invalid lossless sidecar header magic");
        }
        const auto sample_type = static_cast<SidecarSampleType>(bytes[8]);
        const size_t sample_bytes = sidecar_sample_bytes(sample_type);
        const size_t ndim = bytes[9];
        if (ndim < 1 || ndim > 3) {
            throw std::runtime_error("Invalid lossless sidecar rank");
        }

        std::vector<size_t> dims(ndim);
        uint64_t elements = 1;
        for (size_t d = 0; d < ndim; ++d) {
            uint32_t dim = 0;
            std::memcpy(&dim, bytes.data() + 12 + 4 * d, sizeof(uint32_t));
            if (dim == 0) {
                throw std::runtime_error("Invalid zero dimension in lossless sidecar");
            }
            if (elements > std::numeric_limits<uint64_t>::max() / dim) {
                throw std::runtime_error("Dimension overflow in lossless sidecar");
            }
            dims[d] = dim;
            elements *= dim;
        }
        uint64_t raw_size = 0;
        std::memcpy(&raw_size, bytes.data() + 24, sizeof(raw_size));
        if (elements > std::numeric_limits<uint64_t>::max() / sample_bytes ||
            raw_size != elements * sample_bytes) {
            throw std::runtime_error("Lossless sidecar payload size mismatch");
        }
        if (raw_size > static_cast<uint64_t>(std::numeric_limits<uLongf>::max())) {
            throw std::runtime_error("Lossless sidecar payload exceeds zlib limit");
        }

        auto cpu = Tensor::empty(TensorShape(dims), Device::CPU, sidecar_raw_dtype(sample_type));
        uLongf dest_len = static_cast<uLongf>(raw_size);
        const int zrc = uncompress(
            static_cast<Bytef*>(cpu.data_ptr()),
            &dest_len,
            bytes.data() + kSidecarHeaderBytes,
            static_cast<uLong>(bytes.size() - kSidecarHeaderBytes));
        if (zrc != Z_OK || dest_len != static_cast<uLongf>(raw_size)) {
            throw std::runtime_error("zlib uncompress failed with code " + std::to_string(zrc));
        }

        const auto stream = static_cast<cudaStream_t>(cuda_stream);
        const CUDAStreamGuard guard(stream);
        auto gpu = cpu.to(Device::CUDA, stream);
        sync_stream_if_needed(stream, true);
        gpu.set_stream(stream);
        return gpu;
    }

    geosun::splat::core::Tensor decode_lossless_sidecar_to_gpu(const std::span<const uint8_t> bytes,
                                                     void* const cuda_stream,
                                                     const bool synchronize,
                                                     const bool allow_uint8,
                                                     const bool exact_mask) {
        using namespace geosun::splat::core;
        const auto stream = static_cast<cudaStream_t>(cuda_stream);
        const CUDAStreamGuard guard(stream);
        auto raw = decode_lossless_sidecar_raw_to_gpu(bytes, cuda_stream);
        const size_t height = raw.shape()[0];
        const size_t width = raw.ndim() >= 2 ? raw.shape()[1] : 1;
        const size_t channels = raw.ndim() == 3 ? raw.shape()[2] : 1;

        Tensor out;
        if (raw.dtype() == DataType::UInt8) {
            if (allow_uint8) {
                out = std::move(raw);
            } else if (exact_mask && channels == 1) {
                out = geosun::splat::core::cuda::normalize_mask_bytes(raw).reshape(raw.shape());
            } else if (channels == 1) {
                out = Tensor::empty(raw.shape(), Device::CUDA, DataType::Float32);
                out.set_stream(stream);
                cuda::launch_uint8_hw_to_float32_hw(raw.ptr<uint8_t>(), out.ptr<float>(), height, width, stream);
            } else {
                out = raw.to(DataType::Float32).div(255.0f);
            }
        } else if (raw.dtype() == DataType::Float16) {
            out = Tensor::empty(raw.shape(), Device::CUDA, DataType::Float32);
            out.set_stream(stream);
            if (exact_mask && channels == 1) {
                geosun::splat::core::cuda::normalize_mask_u16(
                    reinterpret_cast<const uint16_t*>(raw.data_ptr()),
                    out.ptr<float>(),
                    height * width,
                    stream);
            } else {
                cuda::launch_uint16_hwc_to_float32_hwc(
                    reinterpret_cast<const uint16_t*>(raw.data_ptr()),
                    out.ptr<float>(),
                    height, width, channels, stream, exact_mask);
            }
        } else {
            out = std::move(raw);
        }

        sync_stream_if_needed(stream, synchronize);
        out.set_stream(stream);
        return out;
    }

} // namespace geosun::splat::io
