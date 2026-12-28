/* SPDX-FileCopyrightText: 2026 Geosun
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/cuda/lanczos_resize/lanczos_resize.hpp"
#include "core/image_codecs.hpp"
#include "core/image_io.hpp"
#include "core/tensor.hpp"
#include "core/tensor/internal/cuda_stream_context.hpp"
#include "core/tensor/internal/memory_pool.hpp"
#include "io/nvjpeg_decoder.hpp"
#include "io/pipelined_image_loader.hpp"
#include "training/dataset.hpp"

#include <cuda_runtime.h>
#include <gtest/gtest.h>
#include <turbojpeg.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <thread>
#include <vector>

namespace {

    std::vector<uint8_t> make_test_rgb_image(const int width, const int height) {
        std::vector<uint8_t> rgb(static_cast<size_t>(width) * height * 3);
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                const bool checker = ((x / 16) + (y / 16)) % 2 == 0;
                const uint8_t r = static_cast<uint8_t>((x * 255) / std::max(1, width - 1));
                const uint8_t g = static_cast<uint8_t>((y * 255) / std::max(1, height - 1));
                const uint8_t b = checker ? 220u : 35u;
                const size_t idx = (static_cast<size_t>(y) * width + x) * 3;
                rgb[idx + 0] = r;
                rgb[idx + 1] = g;
                rgb[idx + 2] = b;
            }
        }
        return rgb;
    }

    std::vector<uint8_t> compress_jpeg_turbo(const std::vector<uint8_t>& rgb,
                                             const int width,
                                             const int height,
                                             const int quality) {
        tjhandle handle = tjInitCompress();
        EXPECT_NE(handle, nullptr);
        unsigned char* jpeg_buf = nullptr;
        unsigned long jpeg_size = 0;
        const int rc = tjCompress2(
            handle, rgb.data(), width, width * 3, height, TJPF_RGB,
            &jpeg_buf, &jpeg_size, TJSAMP_444, quality, TJFLAG_ACCURATEDCT);
        EXPECT_EQ(rc, 0) << (handle ? tjGetErrorStr2(handle) : "null handle");
        std::vector<uint8_t> out(jpeg_buf, jpeg_buf + jpeg_size);
        tjFree(jpeg_buf);
        tjDestroy(handle);
        return out;
    }

    std::vector<uint8_t> decompress_jpeg_turbo(const std::vector<uint8_t>& jpeg,
                                               int& out_width,
                                               int& out_height) {
        tjhandle handle = tjInitDecompress();
        EXPECT_NE(handle, nullptr);
        int subsamp = 0;
        int colorspace = 0;
        const int rc_hdr = tjDecompressHeader3(
            handle, jpeg.data(), static_cast<unsigned long>(jpeg.size()),
            &out_width, &out_height, &subsamp, &colorspace);
        EXPECT_EQ(rc_hdr, 0) << (handle ? tjGetErrorStr2(handle) : "null handle");
        std::vector<uint8_t> rgb(static_cast<size_t>(out_width) * out_height * 3);
        const int rc = tjDecompress2(
            handle, jpeg.data(), static_cast<unsigned long>(jpeg.size()),
            rgb.data(), out_width, out_width * 3, out_height, TJPF_RGB, TJFLAG_ACCURATEDCT);
        EXPECT_EQ(rc, 0) << (handle ? tjGetErrorStr2(handle) : "null handle");
        tjDestroy(handle);
        return rgb;
    }

} // namespace

TEST(NvJpegIo, NvJpegDecodeMatchesLibjpegTurboParity) {
    using namespace geosun::splat::core;
    constexpr int kWidth = 640;
    constexpr int kHeight = 480;

    const auto src_rgb = make_test_rgb_image(kWidth, kHeight);
    const auto jpeg = compress_jpeg_turbo(src_rgb, kWidth, kHeight, 95);
    ASSERT_GT(jpeg.size(), 100u);

    int ref_w = 0;
    int ref_h = 0;
    const auto ref_rgb = decompress_jpeg_turbo(jpeg, ref_w, ref_h);
    ASSERT_EQ(ref_w, kWidth);
    ASSERT_EQ(ref_h, kHeight);

    geosun::splat::io::NvJpegDecoder decoder;

    // 1. Full-resolution float32 CHW [0, 1] parity against libjpeg-turbo CPU reference.
    {
        auto decoded = decoder.load_image_from_memory_gpu(
            jpeg, /*resize_factor=*/1, /*max_width=*/0,
            /*cuda_stream=*/nullptr, geosun::splat::io::DecodeFormat::RGB, /*output_uint8=*/false);
        ASSERT_TRUE(decoded.is_valid());
        ASSERT_EQ(decoded.device(), Device::CUDA);
        ASSERT_EQ(decoded.dtype(), DataType::Float32);
        ASSERT_EQ(decoded.ndim(), 3u);
        ASSERT_EQ(decoded.shape()[0], 3u);
        ASSERT_EQ(decoded.shape()[1], static_cast<size_t>(kHeight));
        ASSERT_EQ(decoded.shape()[2], static_cast<size_t>(kWidth));

        const auto cpu = decoded.cpu().contiguous();
        const float* data = cpu.ptr<float>();
        const size_t plane = static_cast<size_t>(kWidth) * kHeight;
        float max_abs_diff = 0.0f;
        double sum_abs_diff = 0.0;
        size_t over_2_lsb_count = 0;
        for (int y = 0; y < kHeight; ++y) {
            for (int x = 0; x < kWidth; ++x) {
                const size_t px = static_cast<size_t>(y) * kWidth + x;
                for (int c = 0; c < 3; ++c) {
                    const float ref_v = static_cast<float>(ref_rgb[px * 3 + c]) / 255.0f;
                    const float got_v = data[static_cast<size_t>(c) * plane + px];
                    const float diff = std::fabs(got_v - ref_v);
                    max_abs_diff = std::max(max_abs_diff, diff);
                    sum_abs_diff += static_cast<double>(diff);
                    if (diff > 2.0f / 255.0f + 1e-6f) {
                        ++over_2_lsb_count;
                    }
                }
            }
        }
        const double total_samples = static_cast<double>(plane) * 3.0;
        const double mean_abs_diff = sum_abs_diff / total_samples;
        const double over_2_lsb_frac = static_cast<double>(over_2_lsb_count) / total_samples;
        // NVJPEG_BACKEND_GPU_HYBRID uses a GPU IDCT/YCbCr kernel whose rounding against
        // libjpeg-turbo TJFLAG_ACCURATEDCT has ~0.51 LSB MAE and up to +/-4 LSB on isolated
        // high-contrast edges (<0.1% of samples >2 LSB), well within JPEG conformance.
        EXPECT_LE(mean_abs_diff, 1.0 / 255.0)
            << "mean_abs_diff=" << mean_abs_diff << " over_2_lsb_frac=" << over_2_lsb_frac;
        EXPECT_LT(over_2_lsb_frac, 0.01)
            << "over_2_lsb_count=" << over_2_lsb_count << " total=" << total_samples;
        EXPECT_LE(max_abs_diff, 4.0f / 255.0f)
            << "max_abs_diff=" << max_abs_diff << " mean_abs_diff=" << mean_abs_diff;
    }

    // 2. Half-resolution (resize_factor = 2) parity against Lanczos resize of libjpeg-turbo reference.
    {
        auto decoded = decoder.load_image_from_memory_gpu(
            jpeg, /*resize_factor=*/2, /*max_width=*/0,
            /*cuda_stream=*/nullptr, geosun::splat::io::DecodeFormat::RGB, /*output_uint8=*/false);
        ASSERT_TRUE(decoded.is_valid());
        ASSERT_EQ(decoded.shape()[0], 3u);
        ASSERT_EQ(decoded.shape()[1], static_cast<size_t>(kHeight / 2));
        ASSERT_EQ(decoded.shape()[2], static_cast<size_t>(kWidth / 2));

        auto ref_cpu = Tensor::from_blob(
            const_cast<uint8_t*>(ref_rgb.data()),
            TensorShape({static_cast<size_t>(kHeight), static_cast<size_t>(kWidth), 3}),
            Device::CPU, DataType::UInt8);
        auto ref_gpu = ref_cpu.to(Device::CUDA);
        auto ref_resized = lanczos_resize(ref_gpu, kHeight / 2, kWidth / 2, /*kernel_size=*/2);
        ASSERT_TRUE(ref_resized.is_valid());

        const auto got_cpu = decoded.cpu().contiguous();
        const auto ref_resized_cpu = ref_resized.cpu().contiguous();
        const float* got_ptr = got_cpu.ptr<float>();
        const float* ref_ptr = ref_resized_cpu.ptr<float>();
        float max_abs_diff = 0.0f;
        for (size_t i = 0; i < got_cpu.numel(); ++i) {
            max_abs_diff = std::max(max_abs_diff, std::fabs(got_ptr[i] - ref_ptr[i]));
        }
        EXPECT_LE(max_abs_diff, 2.0f / 255.0f) << "resized max_abs_diff=" << max_abs_diff;
    }

    if (geosun::splat::io::NvJpegDecoder::is_available()) {
        EXPECT_EQ(decoder.nvjpeg_decode_count(), 2u);
        EXPECT_EQ(decoder.fallback_decode_count(), 0u);
    }

    // 3. Re-encode through libjpeg-turbo derived-cache helper produces valid JPEG.
    {
        auto decoded_u8 = decoder.load_image_from_memory_gpu(
            jpeg, 1, 0, nullptr, geosun::splat::io::DecodeFormat::RGB, /*output_uint8=*/true);
        const auto reencoded = geosun::splat::io::encode_rgb_to_jpeg(decoded_u8, 95, nullptr);
        ASSERT_GT(reencoded.size(), 100u);
        EXPECT_EQ(reencoded[0], 0xFFu);
        EXPECT_EQ(reencoded[1], 0xD8u);
    }

    if (geosun::splat::io::NvJpegDecoder::is_available()) {
        EXPECT_EQ(decoder.nvjpeg_decode_count(), 3u);
        EXPECT_EQ(decoder.fallback_decode_count(), 0u);
    }
}

TEST(NvJpegIo, ConcurrentNonBlockingStreamsAreRaceFree) {
    using namespace geosun::splat::core;
    constexpr int kWidth = 640;
    constexpr int kHeight = 480;
    constexpr int kIterations = 24;

    // Two strongly contrasting images so any cross-stream state corruption produces large pixel errors.
    const auto rgb_a = make_test_rgb_image(kWidth, kHeight);
    std::vector<uint8_t> rgb_b(rgb_a.size());
    for (int y = 0; y < kHeight; ++y) {
        for (int x = 0; x < kWidth; ++x) {
            const bool stripe = (x / 8) % 2 == 0;
            const size_t idx = (static_cast<size_t>(y) * kWidth + x) * 3;
            rgb_b[idx + 0] = stripe ? 245u : 15u;
            rgb_b[idx + 1] = static_cast<uint8_t>(255u - rgb_a[idx + 1]);
            rgb_b[idx + 2] = static_cast<uint8_t>(255u - rgb_a[idx + 0]);
        }
    }

    const auto jpeg_a = compress_jpeg_turbo(rgb_a, kWidth, kHeight, 95);
    const auto jpeg_b = compress_jpeg_turbo(rgb_b, kWidth, kHeight, 95);
    int wa = 0, ha = 0, wb = 0, hb = 0;
    const auto ref_a = decompress_jpeg_turbo(jpeg_a, wa, ha);
    const auto ref_b = decompress_jpeg_turbo(jpeg_b, wb, hb);
    ASSERT_EQ(wa, kWidth);
    ASSERT_EQ(ha, kHeight);
    ASSERT_EQ(wb, kWidth);
    ASSERT_EQ(hb, kHeight);

    cudaStream_t stream_a = nullptr;
    cudaStream_t stream_b = nullptr;
    ASSERT_EQ(cudaStreamCreateWithFlags(&stream_a, cudaStreamNonBlocking), cudaSuccess);
    ASSERT_EQ(cudaStreamCreateWithFlags(&stream_b, cudaStreamNonBlocking), cudaSuccess);

    geosun::splat::io::NvJpegDecoder decoder;
    std::atomic<bool> failed{false};
    std::atomic<float> worst_diff{0.0f};
    std::atomic<float> worst_mean{0.0f};

    auto check_batch = [&](const std::vector<uint8_t>& jpeg,
                           const std::vector<uint8_t>& ref,
                           const cudaStream_t stream) {
        const std::vector<std::pair<const uint8_t*, size_t>> spans{
            {jpeg.data(), jpeg.size()},
            {jpeg.data(), jpeg.size()}};
        for (int iter = 0; iter < kIterations; ++iter) {
            auto batch = decoder.decode_jpeg_batch_from_spans(
                spans, stream, /*output_uint8=*/false, /*synchronize=*/false);
            if (batch.size() != 2 || cudaStreamSynchronize(stream) != cudaSuccess) {
                failed.store(true);
                return;
            }
            for (const auto& tensor : batch) {
                const auto cpu = tensor.cpu().contiguous();
                const float* data = cpu.ptr<float>();
                const size_t plane = static_cast<size_t>(kWidth) * kHeight;
                float local_max = 0.0f;
                double local_sum = 0.0;
                for (int px = 0; px < kWidth * kHeight; ++px) {
                    for (int c = 0; c < 3; ++c) {
                        const float expected = static_cast<float>(ref[static_cast<size_t>(px) * 3 + c]) / 255.0f;
                        const float got = data[static_cast<size_t>(c) * plane + px];
                        const float diff = std::fabs(got - expected);
                        local_max = std::max(local_max, diff);
                        local_sum += static_cast<double>(diff);
                    }
                }
                const float local_mean = static_cast<float>(local_sum / (static_cast<double>(plane) * 3.0));
                float prev = worst_diff.load();
                while (local_max > prev && !worst_diff.compare_exchange_weak(prev, local_max)) {
                }
                float prev_mean = worst_mean.load();
                while (local_mean > prev_mean && !worst_mean.compare_exchange_weak(prev_mean, local_mean)) {
                }
                if (local_max > 4.0f / 255.0f || local_mean > 1.0f / 255.0f) {
                    failed.store(true);
                    return;
                }
            }
        }
    };

    std::thread t_a(check_batch, std::cref(jpeg_a), std::cref(ref_a), stream_a);
    std::thread t_b(check_batch, std::cref(jpeg_b), std::cref(ref_b), stream_b);
    t_a.join();
    t_b.join();

    EXPECT_EQ(cudaStreamDestroy(stream_a), cudaSuccess);
    EXPECT_EQ(cudaStreamDestroy(stream_b), cudaSuccess);
    EXPECT_FALSE(failed.load()) << "Cross-stream decode mismatch, worst_diff=" << worst_diff.load()
                                << " worst_mean=" << worst_mean.load();
    EXPECT_LE(worst_mean.load(), 1.0f / 255.0f);
    EXPECT_LE(worst_diff.load(), 4.0f / 255.0f);
    if (geosun::splat::io::NvJpegDecoder::is_available()) {
        EXPECT_EQ(decoder.nvjpeg_decode_count(), static_cast<uint64_t>(kIterations * 4));
        EXPECT_EQ(decoder.fallback_decode_count(), 0u);
    }
}

TEST(NvJpegIo, Sidecar16BitCacheRoundtripIsBitExact) {
    using namespace geosun::splat::core;
    constexpr size_t kHeight = 64;
    constexpr size_t kWidth = 64;
    constexpr size_t kPixels = kHeight * kWidth;

    // 1. 16-bit depth tensor with sentinels (0, 1311, 32768, 65535) + full-range ramp.
    {
        std::vector<uint16_t> depth_src(kPixels);
        constexpr std::array<uint16_t, 4> kSentinels{0u, 1311u, 32768u, 65535u};
        for (size_t i = 0; i < kSentinels.size(); ++i) {
            depth_src[i] = kSentinels[i];
        }
        for (size_t i = kSentinels.size(); i < kPixels; ++i) {
            depth_src[i] = static_cast<uint16_t>((i * 65535u) / (kPixels - 1));
        }

        // Raw UInt16 container (Float16 storage used across GeosunSplat).
        auto depth_cpu = Tensor::from_blob(
            depth_src.data(), TensorShape({kHeight, kWidth}), Device::CPU, DataType::Float16);
        auto depth_gpu = depth_cpu.to(Device::CUDA);

        const auto encoded = geosun::splat::io::encode_grayscale_to_lossless_sidecar(
            depth_gpu, /*cuda_stream=*/nullptr, /*eight_bit=*/false);
        ASSERT_FALSE(encoded.empty());
        ASSERT_TRUE(geosun::splat::io::is_lossless_sidecar_cache(encoded));

        const auto decoded_raw = geosun::splat::io::decode_lossless_sidecar_raw_to_gpu(encoded, nullptr);
        ASSERT_TRUE(decoded_raw.is_valid());
        ASSERT_EQ(decoded_raw.dtype(), DataType::Float16);
        ASSERT_EQ(decoded_raw.shape(), TensorShape({kHeight, kWidth}));
        const auto decoded_raw_cpu = decoded_raw.cpu().contiguous();
        const auto* got_u16 = static_cast<const uint16_t*>(decoded_raw_cpu.data_ptr());
        uint16_t max_u16_diff = 0;
        for (size_t i = 0; i < kPixels; ++i) {
            const uint16_t diff = got_u16[i] > depth_src[i]
                                      ? static_cast<uint16_t>(got_u16[i] - depth_src[i])
                                      : static_cast<uint16_t>(depth_src[i] - got_u16[i]);
            max_u16_diff = std::max(max_u16_diff, diff);
        }
        EXPECT_EQ(max_u16_diff, 0u);

        // Also check Float32 normalized roundtrip (float -> uint16 sidecar -> float -> uint16).
        std::vector<float> depth_f32(kPixels);
        for (size_t i = 0; i < kPixels; ++i) {
            depth_f32[i] = static_cast<float>(depth_src[i]) / 65535.0f;
        }
        auto f32_gpu = Tensor::from_blob(
                           depth_f32.data(), TensorShape({kHeight, kWidth}), Device::CPU, DataType::Float32)
                           .to(Device::CUDA);
        const auto encoded_f32 = geosun::splat::io::encode_grayscale_to_lossless_sidecar(
            f32_gpu, /*cuda_stream=*/nullptr, /*eight_bit=*/false);
        const auto decoded_f32 = geosun::splat::io::decode_lossless_sidecar_to_gpu(
            encoded_f32, /*cuda_stream=*/nullptr, /*synchronize=*/true, /*allow_uint8=*/false, /*exact_mask=*/false);
        ASSERT_EQ(decoded_f32.dtype(), DataType::Float32);
        const auto decoded_f32_cpu = decoded_f32.cpu().contiguous();
        const float* got_f32 = decoded_f32_cpu.ptr<float>();
        for (size_t i = 0; i < kPixels; ++i) {
            const uint16_t recovered = static_cast<uint16_t>(std::llround(std::clamp(got_f32[i], 0.0f, 1.0f) * 65535.0f));
            EXPECT_EQ(recovered, depth_src[i]) << "Mismatch at pixel " << i;
        }
    }

    // 2. 8-bit 4-band mask tensor ({0, 128, 192, 255}) bit-exact roundtrip.
    {
        constexpr std::array<uint8_t, 4> kBands{0u, 128u, 192u, 255u};
        std::vector<uint8_t> mask_src(kPixels);
        for (size_t i = 0; i < kPixels; ++i) {
            mask_src[i] = kBands[i % kBands.size()];
        }
        auto mask_gpu = Tensor::from_blob(
                            mask_src.data(), TensorShape({kHeight, kWidth}), Device::CPU, DataType::UInt8)
                            .to(Device::CUDA);
        const auto encoded = geosun::splat::io::encode_grayscale_to_lossless_sidecar(
            mask_gpu, /*cuda_stream=*/nullptr, /*eight_bit=*/true);
        ASSERT_FALSE(encoded.empty());
        ASSERT_TRUE(geosun::splat::io::is_lossless_sidecar_cache(encoded));

        const auto decoded = geosun::splat::io::decode_lossless_sidecar_to_gpu(
            encoded, /*cuda_stream=*/nullptr, /*synchronize=*/true, /*allow_uint8=*/true, /*exact_mask=*/true);
        ASSERT_TRUE(decoded.is_valid());
        ASSERT_EQ(decoded.dtype(), DataType::UInt8);
        ASSERT_EQ(decoded.shape(), TensorShape({kHeight, kWidth}));
        const auto decoded_cpu = decoded.cpu().contiguous();
        const uint8_t* got = decoded_cpu.ptr<uint8_t>();
        uint8_t max_diff = 0;
        for (size_t i = 0; i < kPixels; ++i) {
            const uint8_t diff = got[i] > mask_src[i]
                                     ? static_cast<uint8_t>(got[i] - mask_src[i])
                                     : static_cast<uint8_t>(mask_src[i] - got[i]);
            max_diff = std::max(max_diff, diff);
        }
        EXPECT_EQ(max_diff, 0u);
    }
}

TEST(NvJpegIoTest, Uint16GrayscalePngDepthDecodeExact) {
    namespace fs = std::filesystem;
    using namespace geosun::splat::core;

    constexpr int kWidth = 16;
    constexpr int kHeight = 16;
    constexpr size_t kPixels = static_cast<size_t>(kWidth) * kHeight;

    std::vector<uint16_t> src(kPixels);
    constexpr std::array<uint16_t, 4> kSentinels{0u, 1311u, 32768u, 65535u};
    for (size_t i = 0; i < kSentinels.size(); ++i) {
        src[i] = kSentinels[i];
    }
    for (size_t i = kSentinels.size(); i < kPixels; ++i) {
        src[i] = static_cast<uint16_t>((i * 65535u) / (kPixels - 1));
    }

    const fs::path temp_dir = fs::temp_directory_path() / "geosunsplat_u16_png_depth_test";
    std::error_code ec;
    fs::create_directories(temp_dir, ec);
    ASSERT_FALSE(ec);
    const fs::path png_path = temp_dir / "depth.png";
    struct Cleanup {
        fs::path dir;
        ~Cleanup() {
            std::error_code cleanup_ec;
            fs::remove_all(dir, cleanup_ec);
        }
    } cleanup{temp_dir};

    std::string write_error;
    ASSERT_TRUE(image_codecs::write_png(png_path, src.data(), kWidth, kHeight,
                                        /*channels=*/1, /*bit_depth=*/16,
                                        /*compression_level=*/0, std::nullopt, write_error))
        << write_error;

    image_codecs::Probe probe{};
    std::string probe_error;
    ASSERT_TRUE(image_codecs::probe(png_path, probe, probe_error)) << probe_error;
    EXPECT_EQ(probe.width, kWidth);
    EXPECT_EQ(probe.height, kHeight);
    EXPECT_EQ(probe.channels, 1);
    EXPECT_EQ(probe.sample_type, image_codecs::SampleType::UInt16);

    image_codecs::Image decoded{};
    std::string decode_error;
    ASSERT_TRUE(image_codecs::decode(png_path, decoded, decode_error)) << decode_error;
    ASSERT_EQ(decoded.width, kWidth);
    ASSERT_EQ(decoded.height, kHeight);
    ASSERT_EQ(decoded.channels, 1);
    ASSERT_EQ(decoded.sample_type, image_codecs::SampleType::UInt16);
    ASSERT_EQ(decoded.data.size(), kPixels * sizeof(uint16_t));

    std::vector<uint16_t> got(kPixels);
    std::memcpy(got.data(), decoded.data.data(), kPixels * sizeof(uint16_t));
    for (size_t i = 0; i < kPixels; ++i) {
        EXPECT_EQ(got[i], src[i]) << "Mismatch at pixel " << i;
    }

    auto [gray_f32, gw, gh] = load_image_gray_high_bitdepth(png_path);
    ASSERT_NE(gray_f32, nullptr);
    ASSERT_EQ(gw, kWidth);
    ASSERT_EQ(gh, kHeight);
    for (size_t i = 0; i < kPixels; ++i) {
        const uint16_t recovered = static_cast<uint16_t>(
            std::llround(std::clamp(gray_f32[i], 0.0f, 1.0f) * 65535.0f));
        EXPECT_EQ(recovered, src[i]) << "Float depth mismatch at pixel " << i;
    }
    free_image_float(gray_f32);
}

namespace geosun::splat::io {
    struct PipelinedImageLoaderCacheTestAccess {
        static size_t max_cache_bytes(const PipelinedImageLoader& loader) {
            return loader.config_.max_cache_bytes;
        }
        static void put(PipelinedImageLoader& loader,
                        const std::string& key,
                        std::shared_ptr<std::vector<uint8_t>> data) {
            loader.put_in_jpeg_cache(key, std::move(data));
        }
        static bool put_raw(PipelinedImageLoader& loader,
                            const std::string& key,
                            std::shared_ptr<std::vector<uint8_t>> data,
                            const size_t raw_bytes) {
            if (!loader.reserve_raw_cache(raw_bytes)) {
                return false;
            }
            loader.put_in_jpeg_cache(key, std::move(data), raw_bytes);
            return true;
        }
        static size_t raw_cache_bytes(const PipelinedImageLoader& loader) {
            return loader.raw_cache_bytes_.load(std::memory_order_relaxed);
        }
        static std::shared_ptr<std::vector<uint8_t>> get(PipelinedImageLoader& loader,
                                                         const std::string& key) {
            return loader.get_from_jpeg_cache(key);
        }
        static size_t cached_bytes_exact(const PipelinedImageLoader& loader) {
            std::lock_guard<std::mutex> lock(loader.jpeg_cache_mutex_);
            size_t sum = 0;
            for (const auto& [k, entry] : loader.jpeg_cache_) {
                (void)k;
                sum += entry.size_bytes;
            }
            return sum;
        }
        static size_t spilled_bytes_exact(const PipelinedImageLoader& loader) {
            std::lock_guard<std::mutex> lock(loader.jpeg_cache_mutex_);
            size_t sum = 0;
            for (const auto& [k, entry] : loader.spill_cache_) {
                (void)k;
                sum += entry.size_bytes;
            }
            return sum;
        }
        static void relieve_pressure_at(PipelinedImageLoader& loader,
                                        const std::int64_t now_ns,
                                        const size_t total_phys,
                                        const size_t available_phys) {
            loader.relieve_host_memory_pressure_with_snapshot(now_ns, total_phys, available_phys);
        }
        static bool verify_lru_invariants(const PipelinedImageLoader& loader) {
            std::lock_guard<std::mutex> lock(loader.jpeg_cache_mutex_);
            if (loader.jpeg_lru_list_.size() != loader.jpeg_cache_.size())
                return false;
            for (const auto& [key, entry] : loader.jpeg_cache_) {
                if (entry.lru_it == loader.jpeg_lru_list_.end() || *entry.lru_it != key)
                    return false;
            }
            return loader.in_flight_spills_.empty() && loader.in_flight_spill_bytes_ == 0 &&
                   loader.active_spill_writers_ == 0 && loader.spill_file_refs_.empty();
        }
        static size_t live_ram_bytes(const PipelinedImageLoader& loader) {
            std::lock_guard<std::mutex> lock(loader.jpeg_cache_mutex_);
            return loader.jpeg_cache_bytes_.load(std::memory_order_relaxed) +
                   loader.in_flight_spill_bytes_;
        }
        static size_t in_flight_spill_bytes(const PipelinedImageLoader& loader) {
            std::lock_guard<std::mutex> lock(loader.jpeg_cache_mutex_);
            return loader.in_flight_spill_bytes_;
        }
        static void inject_in_flight_spill(PipelinedImageLoader& loader,
                                           const std::string& key,
                                           std::shared_ptr<std::vector<uint8_t>> data) {
            std::lock_guard<std::mutex> lock(loader.jpeg_cache_mutex_);
            const size_t size = data->size();
            const std::uint64_t token = ++loader.spill_token_sequence_;
            loader.in_flight_spills_.emplace(
                key, PipelinedImageLoader::InFlightSpill{std::move(data), token, size});
            loader.in_flight_spill_bytes_ += size;
        }
        static void clear_in_flight_spill(PipelinedImageLoader& loader, const std::string& key) {
            std::lock_guard<std::mutex> lock(loader.jpeg_cache_mutex_);
            if (const auto it = loader.in_flight_spills_.find(key);
                it != loader.in_flight_spills_.end()) {
                loader.in_flight_spill_bytes_ -= it->second.size_bytes;
                loader.in_flight_spills_.erase(it);
            }
        }
        static std::optional<std::filesystem::path> spill_path_for(
            const PipelinedImageLoader& loader,
            const std::string& key) {
            std::lock_guard<std::mutex> lock(loader.jpeg_cache_mutex_);
            if (const auto it = loader.spill_cache_.find(key); it != loader.spill_cache_.end())
                return it->second.path;
            return std::nullopt;
        }
        static size_t pinned_upload_allocated(const PipelinedImageLoader& loader) {
            std::lock_guard<std::mutex> lock(loader.pinned_upload_mutex_);
            return loader.pinned_upload_allocated_;
        }
    };
} // namespace geosun::splat::io

namespace {
    std::shared_ptr<std::vector<uint8_t>> make_tagged_payload(const uint32_t key_id,
                                                              const uint32_t version,
                                                              const size_t size_bytes) {
        auto buf = std::make_shared<std::vector<uint8_t>>(size_bytes);
        if (size_bytes >= 8) {
            std::memcpy(buf->data(), &key_id, sizeof(key_id));
            std::memcpy(buf->data() + 4, &version, sizeof(version));
        }
        for (size_t i = 8; i < size_bytes; ++i) {
            (*buf)[i] = static_cast<uint8_t>((key_id * 31u + version * 17u + i) & 0xFFu);
        }
        return buf;
    }

    bool verify_tagged_payload(const std::vector<uint8_t>& buf,
                               const uint32_t key_id,
                               const size_t expected_size,
                               const uint32_t* exact_version = nullptr) {
        if (buf.size() != expected_size || expected_size < 8)
            return false;
        uint32_t got_key = 0;
        uint32_t got_ver = 0;
        std::memcpy(&got_key, buf.data(), sizeof(got_key));
        std::memcpy(&got_ver, buf.data() + 4, sizeof(got_ver));
        if (got_key != key_id)
            return false;
        if (exact_version && got_ver != *exact_version)
            return false;
        for (size_t i = 8; i < expected_size; ++i) {
            const uint8_t expected = static_cast<uint8_t>((key_id * 31u + got_ver * 17u + i) & 0xFFu);
            if (buf[i] != expected)
                return false;
        }
        return true;
    }
} // namespace

TEST(NvJpegIoTest, UnlockedSpillConcurrentLookupAndRecoveryRepromotion) {
    using geosun::splat::io::PipelinedImageLoader;
    using geosun::splat::io::PipelinedImageLoaderCacheTestAccess;
    using geosun::splat::io::PipelinedLoaderConfig;
    using geosun::splat::io::get_available_physical_memory;
    using geosun::splat::io::get_total_physical_memory;

    const size_t total_phys = get_total_physical_memory();
    ASSERT_GT(total_phys, 0u);

    // 1. Default auto max_cache_bytes: <=40 GiB systems cap at min(6 GiB, 25% RAM) to avoid WDDM
    //    pagefile pressure; >40 GiB systems use 55% RAM.
    {
        PipelinedLoaderConfig default_cfg;
        default_cfg.use_gpu_jpeg_decode = false;
        default_cfg.io_threads = 0;
        default_cfg.cold_process_threads = 0;
        default_cfg.max_cache_bytes = 0;
        PipelinedImageLoader loader(default_cfg);
        const size_t cap = PipelinedImageLoaderCacheTestAccess::max_cache_bytes(loader);
        constexpr size_t kLowRamThresholdBytes = 40ull * 1024ull * 1024ull * 1024ull;
        constexpr size_t kLowRamImageCacheCapBytes = 6ull * 1024ull * 1024ull * 1024ull;
        if (total_phys <= kLowRamThresholdBytes) {
            const size_t expected = std::min(
                kLowRamImageCacheCapBytes,
                static_cast<size_t>(static_cast<double>(total_phys) * 0.25));
            EXPECT_EQ(cap, expected)
                << "cap=" << cap << " expected=" << expected << " total_phys=" << total_phys;
        } else {
            EXPECT_LE(cap, static_cast<size_t>(static_cast<double>(total_phys) * 0.56))
                << "cap=" << cap << " total_phys=" << total_phys;
            EXPECT_GE(cap, static_cast<size_t>(static_cast<double>(total_phys) * 0.54))
                << "cap=" << cap << " total_phys=" << total_phys;
        }
    }

    constexpr size_t kBudgetBytes = 256u * 1024u;
    constexpr size_t kEntryBytes = 16u * 1024u;
    constexpr uint32_t kNumKeys = 24u; // 384 KiB > 256 KiB budget -> forces spilling

    PipelinedLoaderConfig cfg;
    cfg.use_gpu_jpeg_decode = false;
    cfg.io_threads = 0;
    cfg.cold_process_threads = 0;
    cfg.max_cache_bytes = kBudgetBytes;
    cfg.min_spill_free_bytes = 0;
    PipelinedImageLoader loader(cfg);
    ASSERT_FALSE(loader.run_spill_directory().empty());

    // Pre-populate all keys once so every key exists before concurrent stress.
    for (uint32_t k = 0; k < kNumKeys; ++k) {
        PipelinedImageLoaderCacheTestAccess::put(
            loader, "key_" + std::to_string(k), make_tagged_payload(k, 1u, kEntryBytes));
    }

    // 2a. Concurrent readers + release_host_cache(128 KiB) (no concurrent put budget-skips):
    //     zero deadlocks, zero lost keys, zero corruption, live RAM strictly <= budget.
    {
        std::atomic<bool> stop{false};
        std::atomic<bool> failed{false};
        std::atomic<size_t> missing_keys{0};
        std::atomic<size_t> corrupt_keys{0};
        std::atomic<size_t> peak_live{0};

        std::thread probe([&] {
            while (!stop.load(std::memory_order_relaxed)) {
                const size_t live = PipelinedImageLoaderCacheTestAccess::live_ram_bytes(loader);
                size_t prev = peak_live.load(std::memory_order_relaxed);
                while (live > prev &&
                       !peak_live.compare_exchange_weak(prev, live, std::memory_order_relaxed)) {
                }
            }
        });
        std::vector<std::thread> readers;
        for (int r = 0; r < 3; ++r) {
            readers.emplace_back([&, r] {
                size_t iter = 0;
                while (!stop.load(std::memory_order_relaxed) || iter < 60) {
                    const uint32_t k = static_cast<uint32_t>((iter * 5 + r * 3) % kNumKeys);
                    auto got = PipelinedImageLoaderCacheTestAccess::get(loader, "key_" + std::to_string(k));
                    if (!got) {
                        missing_keys.fetch_add(1u, std::memory_order_relaxed);
                        failed.store(true, std::memory_order_relaxed);
                    } else if (!verify_tagged_payload(*got, k, kEntryBytes)) {
                        corrupt_keys.fetch_add(1u, std::memory_order_relaxed);
                        failed.store(true, std::memory_order_relaxed);
                    }
                    ++iter;
                    if (iter > 300)
                        break;
                }
            });
        }
        std::thread evictor([&] {
            for (int i = 0; i < 40; ++i) {
                (void)loader.release_host_cache(128u * 1024u);
                std::this_thread::yield();
            }
        });

        evictor.join();
        stop.store(true, std::memory_order_relaxed);
        for (auto& t : readers)
            t.join();
        probe.join();

        EXPECT_FALSE(failed.load()) << "missing_keys=" << missing_keys.load()
                                    << " corrupt_keys=" << corrupt_keys.load();
        EXPECT_EQ(missing_keys.load(), 0u);
        EXPECT_EQ(corrupt_keys.load(), 0u);
        EXPECT_LE(peak_live.load(), kBudgetBytes);
        EXPECT_EQ(loader.get_stats().jpeg_cache_entries + loader.get_stats().spill_cache_entries, kNumKeys);
        EXPECT_TRUE(PipelinedImageLoaderCacheTestAccess::verify_lru_invariants(loader));
    }

    // 2b. Concurrent readers, writers, and release_host_cache(128 KiB):
    //     zero deadlocks, zero corrupted bytes, strict live RAM cap, exact accounting.
    //     (Under concurrent re-promotion/spill saturation, put may best-effort skip RAM
    //     insertion rather than overshooting max_cache_bytes, so cache misses are allowed here.)
    {
        std::atomic<bool> stop{false};
        std::atomic<bool> failed{false};
        std::atomic<size_t> corrupt_keys{0};
        std::atomic<size_t> peak_live{0};
        std::atomic<uint32_t> version_seq{2u};

        std::thread probe([&] {
            while (!stop.load(std::memory_order_relaxed)) {
                const size_t live = PipelinedImageLoaderCacheTestAccess::live_ram_bytes(loader);
                size_t prev = peak_live.load(std::memory_order_relaxed);
                while (live > prev &&
                       !peak_live.compare_exchange_weak(prev, live, std::memory_order_relaxed)) {
                }
            }
        });
        std::vector<std::thread> workers;
        // Writers overwriting existing keys with monotonically increasing versions.
        for (int w = 0; w < 2; ++w) {
            workers.emplace_back([&, w] {
                for (int i = 0; i < 120; ++i) {
                    const uint32_t k = static_cast<uint32_t>((i * 7 + w * 11) % kNumKeys);
                    const uint32_t ver = version_seq.fetch_add(1u, std::memory_order_relaxed);
                    PipelinedImageLoaderCacheTestAccess::put(
                        loader, "key_" + std::to_string(k), make_tagged_payload(k, ver, kEntryBytes));
                }
            });
        }
        // Readers looking up keys concurrently with evictions, writes, and spills.
        for (int r = 0; r < 3; ++r) {
            workers.emplace_back([&, r] {
                size_t iter = 0;
                while (!stop.load(std::memory_order_relaxed) || iter < 60) {
                    const uint32_t k = static_cast<uint32_t>((iter * 5 + r * 3) % kNumKeys);
                    auto got = PipelinedImageLoaderCacheTestAccess::get(loader, "key_" + std::to_string(k));
                    if (got && !verify_tagged_payload(*got, k, kEntryBytes)) {
                        corrupt_keys.fetch_add(1u, std::memory_order_relaxed);
                        failed.store(true, std::memory_order_relaxed);
                    }
                    ++iter;
                    if (iter > 400)
                        break;
                }
            });
        }
        // Evictor thread repeatedly spilling 128 KiB from RAM to disk.
        std::thread evictor([&] {
            for (int i = 0; i < 40; ++i) {
                (void)loader.release_host_cache(128u * 1024u);
                std::this_thread::yield();
            }
        });

        for (size_t i = 0; i < 2; ++i)
            workers[i].join();
        evictor.join();
        stop.store(true, std::memory_order_relaxed);
        for (size_t i = 2; i < workers.size(); ++i)
            workers[i].join();
        probe.join();

        EXPECT_FALSE(failed.load()) << "corrupt_keys=" << corrupt_keys.load();
        EXPECT_EQ(corrupt_keys.load(), 0u);
        EXPECT_LE(peak_live.load(), kBudgetBytes);

        const auto stats = loader.get_stats();
        EXPECT_LE(stats.jpeg_cache_bytes, kBudgetBytes);
        EXPECT_EQ(stats.jpeg_cache_bytes, PipelinedImageLoaderCacheTestAccess::cached_bytes_exact(loader));
        EXPECT_EQ(stats.spill_cache_bytes, PipelinedImageLoaderCacheTestAccess::spilled_bytes_exact(loader));
        EXPECT_LE(stats.jpeg_cache_entries + stats.spill_cache_entries, kNumKeys);
        EXPECT_TRUE(PipelinedImageLoaderCacheTestAccess::verify_lru_invariants(loader));
    }

    // Re-populate all keys deterministically before Step 3 in case Step 2b skipped a RAM insert at cap.
    for (uint32_t k = 0; k < kNumKeys; ++k) {
        PipelinedImageLoaderCacheTestAccess::put(
            loader, "key_" + std::to_string(k), make_tagged_payload(k, 1000u, kEntryBytes));
    }

    // 3. Re-promotion: release all cached RAM entries to spill, then read one back when RAM & budget allow.
    {
        const size_t before_release_ram = loader.get_stats().jpeg_cache_bytes;
        const size_t released = loader.release_host_cache(before_release_ram + kBudgetBytes);
        EXPECT_EQ(released, before_release_ram);
        const auto after_release = loader.get_stats();
        ASSERT_EQ(after_release.jpeg_cache_entries, 0u);
        ASSERT_EQ(after_release.jpeg_cache_bytes, 0u);
        ASSERT_EQ(after_release.spill_cache_entries, kNumKeys);
        EXPECT_TRUE(PipelinedImageLoaderCacheTestAccess::verify_lru_invariants(loader));

        const auto key0_spill_path = PipelinedImageLoaderCacheTestAccess::spill_path_for(loader, "key_0");
        ASSERT_TRUE(key0_spill_path.has_value());
        std::error_code fs_ec;
        ASSERT_TRUE(std::filesystem::exists(*key0_spill_path, fs_ec));

        const size_t available = get_available_physical_memory();
        const size_t min_free = static_cast<size_t>(static_cast<double>(total_phys) * 0.10);
        const size_t repromote_threshold = min_free + static_cast<size_t>(static_cast<double>(total_phys) * 0.10);
        if (available > repromote_threshold) {
            auto got = PipelinedImageLoaderCacheTestAccess::get(loader, "key_0");
            ASSERT_NE(got, nullptr);
            EXPECT_TRUE(verify_tagged_payload(*got, 0u, kEntryBytes));

            const auto after_read = loader.get_stats();
            EXPECT_EQ(after_read.jpeg_cache_entries, 1u);
            EXPECT_EQ(after_read.jpeg_cache_bytes, kEntryBytes);
            EXPECT_EQ(after_read.spill_cache_entries, kNumKeys - 1u);
            EXPECT_EQ(after_read.spill_cache_bytes,
                      PipelinedImageLoaderCacheTestAccess::spilled_bytes_exact(loader));
            EXPECT_FALSE(std::filesystem::exists(*key0_spill_path, fs_ec));
            EXPECT_TRUE(PipelinedImageLoaderCacheTestAccess::verify_lru_invariants(loader));
        } else {
            GTEST_SKIP() << "Host free RAM below 20% re-promotion threshold";
        }
    }

    // 4. Cooldown: repeated relief calls within 5s must NOT avalanche-evict remaining cached entries.
    {
        for (uint32_t k = 0; k < 16u; ++k) {
            PipelinedImageLoaderCacheTestAccess::put(
                loader, "cd_" + std::to_string(k), make_tagged_payload(100u + k, 1u, kEntryBytes));
        }
        ASSERT_EQ(loader.get_stats().jpeg_cache_bytes, kBudgetBytes);
        ASSERT_EQ(loader.get_stats().jpeg_cache_entries, 16u);

        // total = 1,000,000 => min_free = 100,000, hysteresis = 50,000, deficit = 1,000 => target release = 51,000 (4 entries = 64 KiB)
        constexpr size_t kFakeTotal = 1'000'000u;
        constexpr size_t kFakeAvailable = 99'000u;
        constexpr std::int64_t kT0 = 100'000'000'000LL;
        constexpr std::int64_t kMs = 1'000'000LL;

        PipelinedImageLoaderCacheTestAccess::relieve_pressure_at(loader, kT0, kFakeTotal, kFakeAvailable);
        EXPECT_EQ(loader.get_stats().jpeg_cache_entries, 12u);
        EXPECT_EQ(loader.get_stats().jpeg_cache_bytes, 12u * kEntryBytes);

        // Inside 5s cooldown (600ms and 4900ms later, past the 500ms check interval): no additional eviction.
        PipelinedImageLoaderCacheTestAccess::relieve_pressure_at(loader, kT0 + 600 * kMs, kFakeTotal, kFakeAvailable);
        EXPECT_EQ(loader.get_stats().jpeg_cache_entries, 12u);
        PipelinedImageLoaderCacheTestAccess::relieve_pressure_at(loader, kT0 + 4900 * kMs, kFakeTotal, kFakeAvailable);
        EXPECT_EQ(loader.get_stats().jpeg_cache_entries, 12u);

        // After 5s cooldown expires: relief triggers again and evicts another 4 entries (64 KiB).
        PipelinedImageLoaderCacheTestAccess::relieve_pressure_at(loader, kT0 + 5100 * kMs, kFakeTotal, kFakeAvailable);
        EXPECT_EQ(loader.get_stats().jpeg_cache_entries, 8u);
        EXPECT_EQ(loader.get_stats().jpeg_cache_bytes, 8u * kEntryBytes);
        EXPECT_TRUE(PipelinedImageLoaderCacheTestAccess::verify_lru_invariants(loader));
    }

    // 5. Live in-flight spill bytes gate re-promotion and eviction budget, then drain cleanly to zero.
    {
        const size_t cur_ram = loader.get_stats().jpeg_cache_bytes;
        ASSERT_EQ(cur_ram, 8u * kEntryBytes); // 128 KiB cached, 128 KiB remaining under 256 KiB budget
        ASSERT_EQ(PipelinedImageLoaderCacheTestAccess::in_flight_spill_bytes(loader), 0u);

        // Pin 128 KiB as in-flight spill so cached + in_flight == max_cache_bytes (256 KiB).
        PipelinedImageLoaderCacheTestAccess::inject_in_flight_spill(
            loader, "inflight_blocker", make_tagged_payload(999u, 1u, 128u * 1024u));
        ASSERT_EQ(PipelinedImageLoaderCacheTestAccess::in_flight_spill_bytes(loader), 128u * 1024u);

        // Re-promotion of a spilled entry must be blocked while live RAM is at budget.
        ASSERT_TRUE(PipelinedImageLoaderCacheTestAccess::spill_path_for(loader, "key_1").has_value());
        auto blocked_get = PipelinedImageLoaderCacheTestAccess::get(loader, "key_1");
        ASSERT_NE(blocked_get, nullptr);
        EXPECT_TRUE(verify_tagged_payload(*blocked_get, 1u, kEntryBytes));
        EXPECT_EQ(loader.get_stats().jpeg_cache_bytes, 8u * kEntryBytes);
        EXPECT_TRUE(PipelinedImageLoaderCacheTestAccess::spill_path_for(loader, "key_1").has_value());

        // Inserting 16 KiB while cached (128 KiB) + in_flight (128 KiB) == 256 KiB must evict
        // and drain to disk FIRST so live RAM (cached + in_flight) NEVER exceeds 256 KiB.
        std::atomic<bool> stop_probe{false};
        std::atomic<size_t> peak_live{0};
        std::thread probe([&] {
            while (!stop_probe.load(std::memory_order_relaxed)) {
                const size_t live = PipelinedImageLoaderCacheTestAccess::live_ram_bytes(loader);
                size_t prev = peak_live.load(std::memory_order_relaxed);
                while (live > prev &&
                       !peak_live.compare_exchange_weak(prev, live, std::memory_order_relaxed)) {
                }
            }
        });
        PipelinedImageLoaderCacheTestAccess::put(
            loader, "budget_probe", make_tagged_payload(888u, 1u, kEntryBytes));
        stop_probe.store(true, std::memory_order_relaxed);
        probe.join();
        EXPECT_LE(peak_live.load(), kBudgetBytes);
        EXPECT_EQ(loader.get_stats().jpeg_cache_bytes, 8u * kEntryBytes);
        EXPECT_EQ(PipelinedImageLoaderCacheTestAccess::in_flight_spill_bytes(loader), 128u * 1024u);

        // Once the in-flight spill finishes draining, in_flight_spill_bytes_ returns to 0 and
        // re-promotion succeeds when budget allows.
        PipelinedImageLoaderCacheTestAccess::clear_in_flight_spill(loader, "inflight_blocker");
        ASSERT_EQ(PipelinedImageLoaderCacheTestAccess::in_flight_spill_bytes(loader), 0u);
        auto unblocked_get = PipelinedImageLoaderCacheTestAccess::get(loader, "key_1");
        ASSERT_NE(unblocked_get, nullptr);
        EXPECT_TRUE(verify_tagged_payload(*unblocked_get, 1u, kEntryBytes));
        const size_t available = get_available_physical_memory();
        const size_t repromote_threshold =
            static_cast<size_t>(static_cast<double>(total_phys) * 0.10) +
            static_cast<size_t>(static_cast<double>(total_phys) * 0.10);
        if (available > repromote_threshold) {
            EXPECT_EQ(loader.get_stats().jpeg_cache_bytes, 9u * kEntryBytes);
            EXPECT_FALSE(PipelinedImageLoaderCacheTestAccess::spill_path_for(loader, "key_1").has_value());
        }

        // Full cap (256 KiB) occupied by another thread's in-flight spill: put(16 KiB) must
        // evict RAM down to 0 and skip RAM insertion so live RAM never exceeds 256 KiB.
        PipelinedImageLoaderCacheTestAccess::inject_in_flight_spill(
            loader, "inflight_full", make_tagged_payload(777u, 1u, kBudgetBytes));
        ASSERT_EQ(PipelinedImageLoaderCacheTestAccess::in_flight_spill_bytes(loader), kBudgetBytes);
        PipelinedImageLoaderCacheTestAccess::put(
            loader, "full_cap_probe", make_tagged_payload(778u, 1u, kEntryBytes));
        EXPECT_EQ(loader.get_stats().jpeg_cache_bytes, 0u);
        EXPECT_EQ(PipelinedImageLoaderCacheTestAccess::live_ram_bytes(loader), kBudgetBytes);
        EXPECT_EQ(PipelinedImageLoaderCacheTestAccess::get(loader, "full_cap_probe"), nullptr);

        PipelinedImageLoaderCacheTestAccess::clear_in_flight_spill(loader, "inflight_full");
        EXPECT_TRUE(PipelinedImageLoaderCacheTestAccess::verify_lru_invariants(loader));
    }
}

TEST(NvJpegIo, DecodedFrameRingWaitsForConsumerStreamBeforeReuse) {
    using namespace geosun::splat::core;
    using namespace geosun::splat::io;

    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count <= 0) {
        GTEST_SKIP() << "CUDA device required";
    }
    if (!NvJpegDecoder::is_available()) {
        GTEST_SKIP() << "nvJPEG decoder required";
    }

    const auto tmp_dir = std::filesystem::temp_directory_path() / "geosunsplat_ring_sync_test";
    std::error_code ec;
    std::filesystem::remove_all(tmp_dir, ec);
    ASSERT_TRUE(std::filesystem::create_directories(tmp_dir, ec) || std::filesystem::exists(tmp_dir));

    auto write_solid_jpeg = [&](const std::filesystem::path& path, const uint8_t r, const uint8_t g, const uint8_t b) {
        constexpr int kW = 512;
        constexpr int kH = 512;
        std::vector<uint8_t> rgb(static_cast<size_t>(kW) * kH * 3);
        for (size_t i = 0; i < static_cast<size_t>(kW) * kH; ++i) {
            rgb[i * 3 + 0] = r;
            rgb[i * 3 + 1] = g;
            rgb[i * 3 + 2] = b;
        }
        const auto jpeg = compress_jpeg_turbo(rgb, kW, kH, 95);
        std::ofstream out(path, std::ios::binary);
        ASSERT_TRUE(out.is_open());
        out.write(reinterpret_cast<const char*>(jpeg.data()), static_cast<std::streamsize>(jpeg.size()));
        ASSERT_TRUE(out.good());
    };

    const auto red_path = tmp_dir / "red.jpg";
    const auto blue_path = tmp_dir / "blue.jpg";
    write_solid_jpeg(red_path, 235u, 20u, 20u);
    write_solid_jpeg(blue_path, 20u, 20u, 235u);

    cudaStream_t consumer_stream = nullptr;
    ASSERT_EQ(cudaStreamCreate(&consumer_stream), cudaSuccess);

    {
        PipelinedLoaderConfig cfg{};
        cfg.jpeg_batch_size = 1;
        cfg.prefetch_count = 2;
        cfg.output_queue_size = 2;
        cfg.decode_frame_ring_capacity = 2;
        cfg.decoder_pool_size = 1;
        cfg.io_threads = 1;
        cfg.cold_process_threads = 1;
        cfg.use_gpu_jpeg_decode = true;

        PipelinedImageLoader loader(cfg);
        size_t seq = 1;

        auto make_req = [&](const bool is_red) {
            ImageRequest req{};
            req.sequence_id = seq++;
            req.path = is_red ? red_path : blue_path;
            req.params.resize_factor = 1;
            req.params.max_width = 0;
            req.params.output_uint8 = true;
            return req;
        };

        // Epoch 1: warm both JPEGs into hot cache.
        loader.prefetch({make_req(true), make_req(false)});
        for (int i = 0; i < 2; ++i) {
            auto ready = loader.get();
            ASSERT_TRUE(ready.tensor.is_valid());
        }

        // Epoch 2+: stress high-priority decode_stream_ racing against a busy consumer_stream.
        // Without per-slot consumer-stream event synchronization, dropping `ready` on CPU while
        // `consumer_stream` is still queued behind the delay buffer lets decode_stream_ overwrite
        // the ring slot with the opposite color before the snapshot copy runs.
        constexpr size_t kDelayBytes = size_t{32} * 1024u * 1024u;
        Tensor delay_src = Tensor::zeros({kDelayBytes}, Device::CUDA, DataType::UInt8);
        Tensor delay_dst = Tensor::zeros({kDelayBytes}, Device::CUDA, DataType::UInt8);
        delay_src.set_stream(consumer_stream);
        delay_dst.set_stream(consumer_stream);

        constexpr int kSteps = 32;
        std::vector<Tensor> snapshots;
        std::vector<bool> expected_red;
        snapshots.reserve(kSteps);
        expected_red.reserve(kSteps);

        // Use period-4 color pattern (R, R, B, B, R, R, B, B, ...) across the 2-slot ring
        // so EVERY slot reuse overwrites the slot with the CONTRASTING color (period-2 would
        // map slot 0 -> R and slot 1 -> B forever, masking overwrites).
        auto is_red_step = [](const int s) { return ((s / 2) % 2) == 0; };
        loader.prefetch({make_req(is_red_step(0)), make_req(is_red_step(1))});
        for (int step = 0; step < kSteps; ++step) {
            const bool is_red = is_red_step(step);
            if (step + 2 < kSteps) {
                loader.prefetch({make_req(is_red_step(step + 2))});
            }

            Tensor snap;
            {
                auto ready = loader.get();
                ASSERT_TRUE(ready.tensor.is_valid());
                ASSERT_EQ(ready.tensor.dtype(), DataType::UInt8);
                ASSERT_EQ(ready.tensor.shape(), TensorShape({3u, 512u, 512u}));

                // First half tests explicit bind_consumer_stream WITHOUT set_stream (validating
                // both ready_for_reuse sync and CudaMemoryPool record_stream on bind-only callers);
                // second half tests automatic fallback via set_stream(consumer_stream) alone.
                ready.tensor.sync_to_stream(consumer_stream);
                if (step < kSteps / 2) {
                    for (const auto& lease : ready.decoded_frame_leases) {
                        if (lease) {
                            lease->bind_consumer_stream(consumer_stream);
                        }
                    }
                } else {
                    ready.tensor.set_stream(consumer_stream);
                }

                // Queue ~2ms of work on consumer_stream BEFORE reading ready.tensor.
                for (int r = 0; r < 6; ++r) {
                    ASSERT_EQ(cudaMemcpyAsync(delay_dst.data_ptr(), delay_src.data_ptr(),
                                              kDelayBytes, cudaMemcpyDeviceToDevice, consumer_stream),
                              cudaSuccess);
                }
                {
                    const CUDAStreamGuard guard(consumer_stream);
                    snap = Tensor::empty(ready.tensor.shape(), Device::CUDA, DataType::UInt8);
                }
                ASSERT_EQ(cudaMemcpyAsync(snap.data_ptr(), ready.tensor.data_ptr(),
                                          ready.tensor.bytes(), cudaMemcpyDeviceToDevice, consumer_stream),
                          cudaSuccess);
                // `ready` (and its DecodedFrameRing lease) is destroyed right here while
                // `consumer_stream` is still running the delay copies!
            }
            snapshots.push_back(std::move(snap));
            expected_red.push_back(is_red);
        }

        ASSERT_EQ(cudaStreamSynchronize(consumer_stream), cudaSuccess);
        const auto loader_stats = loader.get_stats();
        EXPECT_GE(loader_stats.hot_path_hits, static_cast<size_t>(kSteps));
        EXPECT_GE(loader_stats.gpu_batch_decodes, 1u);
        for (int step = 0; step < kSteps; ++step) {
            const Tensor cpu = snapshots[step].cpu().contiguous();
            const uint8_t* p = cpu.ptr<uint8_t>();
            constexpr size_t kPlane = 512u * 512u;
            // Sample corners + center across all 3 planes to detect partial or full overwrites.
            for (const size_t idx : {size_t{0}, kPlane / 4u, kPlane / 2u, (kPlane * 3u) / 4u, kPlane - 1u}) {
                const uint8_t r = p[idx];
                const uint8_t b = p[2u * kPlane + idx];
                if (expected_red[step]) {
                    EXPECT_GT(r, 180u) << "step=" << step << " idx=" << idx;
                    EXPECT_LT(b, 80u) << "step=" << step << " idx=" << idx;
                } else {
                    EXPECT_LT(r, 80u) << "step=" << step << " idx=" << idx;
                    EXPECT_GT(b, 180u) << "step=" << step << " idx=" << idx;
                }
            }
        }
    }

    CudaMemoryPool::instance().release_stream(consumer_stream);
    ASSERT_EQ(cudaStreamDestroy(consumer_stream), cudaSuccess);
    std::filesystem::remove_all(tmp_dir, ec);
}

TEST(NvJpegIo, GpuHybridConcurrentMultiThreadBitExact) {
    using namespace geosun::splat::core;
    using namespace geosun::splat::io;

    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count <= 0) {
        GTEST_SKIP() << "CUDA device required";
    }
    if (!NvJpegDecoder::is_available()) {
        GTEST_SKIP() << "nvJPEG decoder required";
    }

    constexpr int kWidth = 512;
    constexpr int kHeight = 512;
    constexpr int kThreads = 4;
    constexpr int kIters = 16;

    std::vector<std::vector<uint8_t>> jpegs(kThreads);
    std::vector<Tensor> refs(kThreads);
    NvJpegDecoder ref_decoder;

    for (int t = 0; t < kThreads; ++t) {
        std::vector<uint8_t> rgb(static_cast<size_t>(kWidth) * kHeight * 3);
        for (int y = 0; y < kHeight; ++y) {
            for (int x = 0; x < kWidth; ++x) {
                const bool stripe = (((x + t * 5) / 16) + ((y + t * 7) / 16)) % 2 == 0;
                const size_t idx = (static_cast<size_t>(y) * kWidth + x) * 3;
                rgb[idx + 0] = static_cast<uint8_t>((x * (t + 1) * 3) & 0xFF);
                rgb[idx + 1] = static_cast<uint8_t>((y * (t + 2) * 3) & 0xFF);
                rgb[idx + 2] = stripe ? static_cast<uint8_t>(220 - t * 20) : static_cast<uint8_t>(30 + t * 15);
            }
        }
        jpegs[t] = compress_jpeg_turbo(rgb, kWidth, kHeight, 95);
        refs[t] = ref_decoder.load_image_from_memory_gpu(
                      jpegs[t], 1, 0, nullptr, DecodeFormat::RGB, /*output_uint8=*/true)
                      .cpu()
                      .contiguous();
    }

    NvJpegDecoder decoder;
    std::array<cudaStream_t, kThreads> streams{};
    for (int t = 0; t < kThreads; ++t) {
        ASSERT_EQ(cudaStreamCreateWithFlags(&streams[t], cudaStreamNonBlocking), cudaSuccess);
    }

    std::atomic<bool> failed{false};
    std::vector<std::thread> workers;
    for (int t = 0; t < kThreads; ++t) {
        workers.emplace_back([&, t] {
            const uint8_t* ref_ptr = refs[t].ptr<uint8_t>();
            const size_t nbytes = refs[t].bytes();
            for (int iter = 0; iter < kIters; ++iter) {
                auto gpu = decoder.load_image_from_memory_gpu(
                    jpegs[t], 1, 0, streams[t], DecodeFormat::RGB, /*output_uint8=*/true);
                if (!gpu.is_valid() || cudaStreamSynchronize(streams[t]) != cudaSuccess) {
                    failed.store(true);
                    return;
                }
                const auto cpu = gpu.to(Device::CPU, streams[t]);
                if (cudaStreamSynchronize(streams[t]) != cudaSuccess ||
                    cpu.bytes() != nbytes ||
                    std::memcmp(cpu.data_ptr(), ref_ptr, nbytes) != 0) {
                    failed.store(true);
                    return;
                }
            }
        });
    }
    for (auto& w : workers) {
        w.join();
    }
    for (int t = 0; t < kThreads; ++t) {
        CudaMemoryPool::instance().release_stream(streams[t]);
        EXPECT_EQ(cudaStreamDestroy(streams[t]), cudaSuccess);
    }

    EXPECT_FALSE(failed.load());
    EXPECT_EQ(decoder.nvjpeg_decode_count(), static_cast<uint64_t>(kThreads * kIters));
    EXPECT_EQ(decoder.fallback_decode_count(), 0u);
}

TEST(NvJpegIo, PipelinedRawU16DepthAndNormalDirectCacheBitExact) {
    namespace fs = std::filesystem;
    using namespace geosun::splat::core;
    using namespace geosun::splat::io;

    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count <= 0) {
        GTEST_SKIP() << "CUDA device required";
    }
    if (!NvJpegDecoder::is_available()) {
        GTEST_SKIP() << "nvJPEG decoder required";
    }

    const fs::path tmp_dir = fs::temp_directory_path() / "geosunsplat_p0_u16_depth_cache_test";
    std::error_code ec;
    fs::remove_all(tmp_dir, ec);
    ASSERT_TRUE(fs::create_directories(tmp_dir, ec) || fs::exists(tmp_dir));
    struct Cleanup {
        fs::path dir;
        ~Cleanup() {
            std::error_code cleanup_ec;
            fs::remove_all(dir, cleanup_ec);
        }
    } cleanup{tmp_dir};

    constexpr int kImgW = 256;
    constexpr int kImgH = 256;
    constexpr int kAuxW = 128;
    constexpr int kAuxH = 128;
    constexpr size_t kAuxPixels = static_cast<size_t>(kAuxW) * kAuxH;

    const auto rgb = make_test_rgb_image(kImgW, kImgH);
    const auto jpg = compress_jpeg_turbo(rgb, kImgW, kImgH, 95);
    const fs::path img_path = tmp_dir / "cam0.jpg";
    {
        std::ofstream out(img_path, std::ios::binary);
        ASSERT_TRUE(out.is_open());
        out.write(reinterpret_cast<const char*>(jpg.data()), static_cast<std::streamsize>(jpg.size()));
        ASSERT_TRUE(out.good());
    }

    std::vector<uint16_t> depth_u16(kAuxPixels);
    constexpr std::array<uint16_t, 4> kSentinels{0u, 1311u, 32768u, 65535u};
    for (size_t i = 0; i < kSentinels.size(); ++i) {
        depth_u16[i] = kSentinels[i];
    }
    for (size_t i = kSentinels.size(); i < kAuxPixels; ++i) {
        depth_u16[i] = static_cast<uint16_t>((i * 65535u) / (kAuxPixels - 1));
    }
    const fs::path depth_path = tmp_dir / "cam0_depth.png";
    std::string write_err;
    ASSERT_TRUE(image_codecs::write_png(depth_path, depth_u16.data(), kAuxW, kAuxH,
                                        /*channels=*/1, /*bit_depth=*/16, 0, std::nullopt, write_err))
        << write_err;

    std::vector<uint8_t> normal_u8(kAuxPixels * 3);
    for (size_t i = 0; i < kAuxPixels; ++i) {
        normal_u8[i * 3 + 0] = static_cast<uint8_t>((i * 7) & 0xFF);
        normal_u8[i * 3 + 1] = static_cast<uint8_t>((i * 13 + 40) & 0xFF);
        normal_u8[i * 3 + 2] = 220u;
    }
    const fs::path normal_path = tmp_dir / "cam0_normal.png";
    ASSERT_TRUE(image_codecs::write_png(normal_path, normal_u8.data(), kAuxW, kAuxH,
                                        /*channels=*/3, /*bit_depth=*/8, 0, std::nullopt, write_err))
        << write_err;

    PipelinedLoaderConfig cfg{};
    cfg.jpeg_batch_size = 4;
    cfg.prefetch_count = 4;
    cfg.output_queue_size = 4;
    cfg.decode_frame_ring_capacity = 6;
    cfg.decoder_pool_size = 2;
    cfg.io_threads = 2;
    cfg.cold_process_threads = 2;
    cfg.raw_cache_memory_ratio = 0.2f;
    cfg.use_gpu_jpeg_decode = true;

    PipelinedImageLoader loader(cfg);
    auto make_req = [&](const size_t seq_id) {
        ImageRequest req{};
        req.sequence_id = seq_id;
        req.path = img_path;
        req.depth_path = depth_path;
        req.normal_path = normal_path;
        req.params.resize_factor = 1;
        req.params.max_width = 0;
        req.params.output_uint8 = true;
        req.aux_target_width = kImgW;
        req.aux_target_height = kImgH;
        req.depth_own_size = true;
        req.normal_own_size = true;
        return req;
    };

    // Epoch 1 (cold): direct CPU u16 depth & u8 normal caching + GPU_HYBRID RGB decode.
    loader.prefetch({make_req(1)});
    auto cold = loader.get();
    ASSERT_TRUE(cold.tensor.is_valid());
    ASSERT_TRUE(cold.depth.has_value() && cold.depth->is_valid());
    ASSERT_TRUE(cold.normal.has_value() && cold.normal->is_valid());
    if (cold.depth_ready_event) {
        ASSERT_EQ(cudaEventSynchronize(cold.depth_ready_event), cudaSuccess);
        ASSERT_EQ(cudaEventDestroy(cold.depth_ready_event), cudaSuccess);
        cold.depth_ready_event = nullptr;
    }
    if (cold.normal_ready_event) {
        ASSERT_EQ(cudaEventSynchronize(cold.normal_ready_event), cudaSuccess);
        ASSERT_EQ(cudaEventDestroy(cold.normal_ready_event), cudaSuccess);
        cold.normal_ready_event = nullptr;
    }
    const Tensor cold_rgb = cold.tensor.cpu().contiguous();
    const Tensor cold_depth = cold.depth->cpu().contiguous();
    const Tensor cold_normal = cold.normal->cpu().contiguous();

    // Epoch 2 (hot): verify bit-exact parity across RGB, raw u16 depth, and raw u8 normal.
    loader.prefetch({make_req(2), make_req(3), make_req(4)});
    for (int i = 0; i < 3; ++i) {
        auto hot = loader.get();
        ASSERT_TRUE(hot.tensor.is_valid());
        ASSERT_TRUE(hot.depth.has_value() && hot.depth->is_valid());
        ASSERT_TRUE(hot.normal.has_value() && hot.normal->is_valid());
        if (hot.depth_ready_event) {
            ASSERT_EQ(cudaEventSynchronize(hot.depth_ready_event), cudaSuccess);
            ASSERT_EQ(cudaEventDestroy(hot.depth_ready_event), cudaSuccess);
            hot.depth_ready_event = nullptr;
        }
        if (hot.normal_ready_event) {
            ASSERT_EQ(cudaEventSynchronize(hot.normal_ready_event), cudaSuccess);
            ASSERT_EQ(cudaEventDestroy(hot.normal_ready_event), cudaSuccess);
            hot.normal_ready_event = nullptr;
        }
        if (i == 0) {
            const Tensor hot_rgb = hot.tensor.cpu().contiguous();
            const Tensor hot_depth = hot.depth->cpu().contiguous();
            const Tensor hot_normal = hot.normal->cpu().contiguous();
            ASSERT_EQ(hot_rgb.bytes(), cold_rgb.bytes());
            EXPECT_EQ(std::memcmp(hot_rgb.data_ptr(), cold_rgb.data_ptr(), cold_rgb.bytes()), 0);
            ASSERT_EQ(hot_depth.shape(), cold_depth.shape());
            ASSERT_EQ(hot_depth.bytes(), cold_depth.bytes());
            EXPECT_EQ(std::memcmp(hot_depth.data_ptr(), cold_depth.data_ptr(), cold_depth.bytes()), 0);
            ASSERT_EQ(hot_normal.shape(), cold_normal.shape());
            ASSERT_EQ(hot_normal.bytes(), cold_normal.bytes());
            EXPECT_EQ(std::memcmp(hot_normal.data_ptr(), cold_normal.data_ptr(), cold_normal.bytes()), 0);
        }
    }

    const auto stats = loader.get_stats();
    EXPECT_GE(stats.hot_path_hits, 9u);
    EXPECT_GE(PipelinedImageLoaderCacheTestAccess::pinned_upload_allocated(loader), 1u);
}

TEST(NvJpegIo, NormalSamples8BudgetExhaustionFallsBackToLosslessZlibBitExact) {
    namespace fs = std::filesystem;
    using namespace geosun::splat::core;
    using namespace geosun::splat::io;

    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count <= 0) {
        GTEST_SKIP() << "CUDA device required";
    }
    if (!NvJpegDecoder::is_available()) {
        GTEST_SKIP() << "nvJPEG decoder required";
    }

    const fs::path tmp_dir = fs::temp_directory_path() / "geosunsplat_u8_normal_budget_fallback_test";
    std::error_code ec;
    fs::remove_all(tmp_dir, ec);
    ASSERT_TRUE(fs::create_directories(tmp_dir, ec) || fs::exists(tmp_dir));
    struct Cleanup {
        fs::path dir;
        ~Cleanup() {
            std::error_code cleanup_ec;
            fs::remove_all(dir, cleanup_ec);
        }
    } cleanup{tmp_dir};

    constexpr int kImgW = 256;
    constexpr int kImgH = 256;
    constexpr int kAuxW = 128;
    constexpr int kAuxH = 128;
    constexpr size_t kAuxPixels = static_cast<size_t>(kAuxW) * kAuxH;

    const auto rgb = make_test_rgb_image(kImgW, kImgH);
    const auto jpg = compress_jpeg_turbo(rgb, kImgW, kImgH, 95);
    const fs::path img_path = tmp_dir / "cam0.jpg";
    {
        std::ofstream out(img_path, std::ios::binary);
        ASSERT_TRUE(out.is_open());
        out.write(reinterpret_cast<const char*>(jpg.data()), static_cast<std::streamsize>(jpg.size()));
        ASSERT_TRUE(out.good());
    }

    // Smooth compressible normal & depth maps so compressed zlib cache is strictly smaller than raw.
    std::vector<uint16_t> depth_u16(kAuxPixels);
    for (int y = 0; y < kAuxH; ++y) {
        for (int x = 0; x < kAuxW; ++x) {
            depth_u16[static_cast<size_t>(y) * kAuxW + x] = static_cast<uint16_t>((y * 512) & 0xFFFF);
        }
    }
    const fs::path depth_path = tmp_dir / "cam0_depth.png";
    std::string write_err;
    ASSERT_TRUE(image_codecs::write_png(depth_path, depth_u16.data(), kAuxW, kAuxH,
                                        /*channels=*/1, /*bit_depth=*/16, 0, std::nullopt, write_err))
        << write_err;

    std::vector<uint8_t> normal_u8(kAuxPixels * 3);
    for (int y = 0; y < kAuxH; ++y) {
        for (int x = 0; x < kAuxW; ++x) {
            const size_t i = static_cast<size_t>(y) * kAuxW + x;
            normal_u8[i * 3 + 0] = static_cast<uint8_t>(128 + ((x / 16) * 4));
            normal_u8[i * 3 + 1] = static_cast<uint8_t>(128 + ((y / 16) * 4));
            normal_u8[i * 3 + 2] = 240u;
        }
    }
    const fs::path normal_path = tmp_dir / "cam0_normal.png";
    ASSERT_TRUE(image_codecs::write_png(normal_path, normal_u8.data(), kAuxW, kAuxH,
                                        /*channels=*/3, /*bit_depth=*/8, 0, std::nullopt, write_err))
        << write_err;

    PipelinedLoaderConfig cfg{};
    cfg.jpeg_batch_size = 4;
    cfg.prefetch_count = 4;
    cfg.output_queue_size = 4;
    cfg.decode_frame_ring_capacity = 6;
    cfg.decoder_pool_size = 2;
    cfg.io_threads = 2;
    cfg.cold_process_threads = 2;
    // Zero raw budget forces BOTH 16-bit depth and 8-bit normal onto lossless zlib fallback.
    cfg.raw_cache_memory_ratio = 0.0f;
    cfg.use_gpu_jpeg_decode = true;

    PipelinedImageLoader loader(cfg);
    auto make_req = [&](const size_t seq_id) {
        ImageRequest req{};
        req.sequence_id = seq_id;
        req.path = img_path;
        req.depth_path = depth_path;
        req.normal_path = normal_path;
        req.params.resize_factor = 1;
        req.params.max_width = 0;
        req.params.output_uint8 = true;
        req.aux_target_width = kImgW;
        req.aux_target_height = kImgH;
        req.depth_own_size = true;
        req.normal_own_size = true;
        return req;
    };

    loader.prefetch({make_req(1)});
    auto cold = loader.get();
    ASSERT_TRUE(cold.depth.has_value() && cold.depth->is_valid());
    ASSERT_TRUE(cold.normal.has_value() && cold.normal->is_valid());
    if (cold.depth_ready_event) {
        ASSERT_EQ(cudaEventSynchronize(cold.depth_ready_event), cudaSuccess);
        ASSERT_EQ(cudaEventDestroy(cold.depth_ready_event), cudaSuccess);
        cold.depth_ready_event = nullptr;
    }
    if (cold.normal_ready_event) {
        ASSERT_EQ(cudaEventSynchronize(cold.normal_ready_event), cudaSuccess);
        ASSERT_EQ(cudaEventDestroy(cold.normal_ready_event), cudaSuccess);
        cold.normal_ready_event = nullptr;
    }
    const Tensor cold_depth = cold.depth->cpu().contiguous();
    const Tensor cold_normal = cold.normal->cpu().contiguous();

    // Verify compressed cache is strictly smaller than raw RGB+Depth+Normal bytes.
    const size_t raw_normal_bytes = kAuxPixels * 3u;
    const size_t raw_depth_bytes = kAuxPixels * sizeof(uint16_t);
    const auto stats_after_cold = loader.get_stats();
    EXPECT_LT(stats_after_cold.jpeg_cache_bytes, jpg.size() + raw_depth_bytes + raw_normal_bytes);

    loader.prefetch({make_req(2)});
    auto hot = loader.get();
    ASSERT_TRUE(hot.depth.has_value() && hot.depth->is_valid());
    ASSERT_TRUE(hot.normal.has_value() && hot.normal->is_valid());
    if (hot.depth_ready_event) {
        ASSERT_EQ(cudaEventSynchronize(hot.depth_ready_event), cudaSuccess);
        ASSERT_EQ(cudaEventDestroy(hot.depth_ready_event), cudaSuccess);
        hot.depth_ready_event = nullptr;
    }
    if (hot.normal_ready_event) {
        ASSERT_EQ(cudaEventSynchronize(hot.normal_ready_event), cudaSuccess);
        ASSERT_EQ(cudaEventDestroy(hot.normal_ready_event), cudaSuccess);
        hot.normal_ready_event = nullptr;
    }
    const Tensor hot_depth = hot.depth->cpu().contiguous();
    const Tensor hot_normal = hot.normal->cpu().contiguous();

    ASSERT_EQ(hot_depth.bytes(), cold_depth.bytes());
    EXPECT_EQ(std::memcmp(hot_depth.data_ptr(), cold_depth.data_ptr(), cold_depth.bytes()), 0);
    ASSERT_EQ(hot_normal.bytes(), cold_normal.bytes());
    EXPECT_EQ(std::memcmp(hot_normal.data_ptr(), cold_normal.data_ptr(), cold_normal.bytes()), 0);
    EXPECT_GE(loader.get_stats().hot_path_hits, 3u);
}

TEST(NvJpegIo, DeferredNormalLoadingWindowActivatesExactlyAtStartIter) {
    namespace fs = std::filesystem;
    using namespace geosun::splat::core;
    using namespace geosun::splat::io;
    using namespace geosun::splat::training;

    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count <= 0) {
        GTEST_SKIP() << "CUDA device required";
    }

    const fs::path tmp_dir = fs::temp_directory_path() / "geosunsplat_deferred_normal_window_test";
    std::error_code ec;
    fs::remove_all(tmp_dir, ec);
    ASSERT_TRUE(fs::create_directories(tmp_dir, ec) || fs::exists(tmp_dir));
    struct Cleanup {
        fs::path dir;
        ~Cleanup() {
            std::error_code cleanup_ec;
            fs::remove_all(dir, cleanup_ec);
        }
    } cleanup{tmp_dir};

    constexpr int kW = 128;
    constexpr int kH = 128;
    const auto rgb = make_test_rgb_image(kW, kH);
    const auto jpg = compress_jpeg_turbo(rgb, kW, kH, 90);
    const fs::path img_path = tmp_dir / "cam0.jpg";
    {
        std::ofstream out(img_path, std::ios::binary);
        ASSERT_TRUE(out.is_open());
        out.write(reinterpret_cast<const char*>(jpg.data()), static_cast<std::streamsize>(jpg.size()));
        ASSERT_TRUE(out.good());
    }

    std::vector<uint8_t> normal_u8(static_cast<size_t>(kW) * kH * 3u, 200u);
    const fs::path normal_path = tmp_dir / "cam0_normal.png";
    std::string write_err;
    ASSERT_TRUE(image_codecs::write_png(normal_path, normal_u8.data(), kW, kH,
                                        /*channels=*/3, /*bit_depth=*/8, 0, std::nullopt, write_err))
        << write_err;

    Tensor R = Tensor::eye(3, Device::CPU);
    Tensor T = Tensor::zeros({3}, Device::CPU);
    auto cam = std::make_shared<Camera>(
        R, T, 100.0f, 100.0f, 64.0f, 64.0f,
        Tensor(), Tensor(), CameraModelType::PINHOLE,
        "cam0.jpg", img_path, fs::path{}, kW, kH, /*uid=*/0, /*camera_id=*/0,
        fs::path{}, normal_path);

    DatasetConfig ds_cfg{};
    ds_cfg.resize_factor = 1;
    ds_cfg.max_width = 0;
    auto dataset = std::make_shared<CameraDataset>(std::vector<std::shared_ptr<Camera>>{cam}, ds_cfg, CameraDataset::Split::ALL);

    PipelinedLoaderConfig loader_cfg{};
    loader_cfg.prefetch_count = 3;
    loader_cfg.output_queue_size = 2;
    loader_cfg.decode_frame_ring_capacity = 6;
    loader_cfg.io_threads = 2;
    loader_cfg.cold_process_threads = 2;
    loader_cfg.use_gpu_jpeg_decode = NvJpegDecoder::is_available();

    // Window [14, 20) with prefetch_count=3 -> internal safety margin is 2*3=6 -> effective [8, 26).
    // Each next() step also prefetches ahead with predicted_iter = iter + (prefetch_count - 1) = iter + 2,
    // so the first normal-bearing request is enqueued during iter=6 (predicted_iter=8) and can be popped
    // out-of-order starting at iter=7. Verify:
    //  - strictly before lookahead reaches effective_start (iter 1..6): normals are never loaded;
    //  - across the entire active window [14, 20), including a simulated OOM repeat_iteration at iter 19
    //    and multi-threaded out-of-order workers: EVERY active step receives a valid normal;
    //  - after the pipeline drains past effective_end (iter 30..32): normals stop loading again.
    PipelinedAuxiliaryImageConfig aux_cfg{};
    aux_cfg.load_normals = true;
    aux_cfg.initial_iteration = 1;
    aux_cfg.normal_start_iter = 14;
    aux_cfg.normal_end_iter = 20;

    auto dl = create_infinite_pipelined_dataloader(dataset, loader_cfg, aux_cfg, /*sampler_seed=*/42u, /*sampler_offset=*/0);
    auto consume_step = [&](const size_t iter) {
        dl->set_current_iteration(iter);
        auto ex = dl->next();
        EXPECT_TRUE(ex.has_value()) << "iter=" << iter;
        if (!ex)
            return false;
        if (ex->normal_ready_event) {
            EXPECT_EQ(cudaEventSynchronize(ex->normal_ready_event), cudaSuccess);
            EXPECT_EQ(cudaEventDestroy(ex->normal_ready_event), cudaSuccess);
            ex->normal_ready_event = nullptr;
        }
        return ex->normal.has_value() && ex->normal->is_valid();
    };

    for (size_t iter = 1; iter <= 32; ++iter) {
        const bool has_normal = consume_step(iter);
        if (iter <= 6) {
            EXPECT_FALSE(has_normal) << "iter=" << iter;
        } else if (iter >= 14 && iter < 20) {
            EXPECT_TRUE(has_normal) << "iter=" << iter;
        } else if (iter >= 30) {
            EXPECT_FALSE(has_normal) << "iter=" << iter;
        }
        // Simulate an OOM repeat_iteration at the last active normal step (iter=19).
        if (iter == 19) {
            const bool retry_has_normal = consume_step(iter);
            EXPECT_TRUE(retry_has_normal) << "OOM retry at iter=" << iter;
        }
    }
    dl->shutdown();
}

TEST(NvJpegIo, AsyncNonBlockingDecodeSurvivesImmediateInputOverwriteAndProgressiveFallback) {
    using namespace geosun::splat::core;
    using namespace geosun::splat::io;

    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count <= 0) {
        GTEST_SKIP() << "CUDA device required";
    }
    if (!NvJpegDecoder::is_available()) {
        GTEST_SKIP() << "nvJPEG decoder required";
    }

    constexpr int kW = 512;
    constexpr int kH = 512;
    const auto src_rgb = make_test_rgb_image(kW, kH);
    const auto baseline_jpg = compress_jpeg_turbo(src_rgb, kW, kH, 95);

    // 1. Reference resized output (synchronous default stream).
    NvJpegDecoder ref_decoder;
    const Tensor ref_resized = ref_decoder.load_image_from_memory_gpu(
        baseline_jpg, /*resize_factor=*/2, /*max_width=*/0,
        nullptr, DecodeFormat::RGB, /*output_uint8=*/true)
                                   .cpu()
                                   .contiguous();

    // 2. Async non-blocking decode with resize_factor=2 where caller immediately corrupts & frees
    //    the input JPEG buffer right after load_image_from_memory_gpu returns (before stream sync).
    cudaStream_t stream = nullptr;
    ASSERT_EQ(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), cudaSuccess);
    NvJpegDecoder::Options opts{};
    opts.decoder_pool_size = 2;
    NvJpegDecoder decoder(opts);
    {
        auto ephemeral_jpg = baseline_jpg;
        Tensor async_out = decoder.load_image_from_memory_gpu(
            ephemeral_jpg, /*resize_factor=*/2, /*max_width=*/0,
            stream, DecodeFormat::RGB, /*output_uint8=*/true);
        // Immediately poison and release input bitstream while GPU work is still queued on `stream`.
        std::fill(ephemeral_jpg.begin(), ephemeral_jpg.end(), uint8_t{0xAA});
        ephemeral_jpg.clear();
        ephemeral_jpg.shrink_to_fit();

        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        const Tensor got = async_out.to(Device::CPU, stream);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        ASSERT_EQ(got.bytes(), ref_resized.bytes());
        EXPECT_EQ(std::memcmp(got.data_ptr(), ref_resized.data_ptr(), ref_resized.bytes()), 0);
    }

    // 3. Progressive JPEG (SOF2): GPU_HYBRID declines -> seamlessly falls back to per-context HYBRID.
    std::vector<uint8_t> prog_jpg;
    {
        tjhandle handle = tjInitCompress();
        ASSERT_NE(handle, nullptr);
        unsigned char* buf = nullptr;
        unsigned long sz = 0;
        const int rc = tjCompress2(
            handle, src_rgb.data(), kW, kW * 3, kH, TJPF_RGB,
            &buf, &sz, TJSAMP_444, 95, TJFLAG_ACCURATEDCT | TJFLAG_PROGRESSIVE);
        ASSERT_EQ(rc, 0) << tjGetErrorStr2(handle);
        prog_jpg.assign(buf, buf + sz);
        tjFree(buf);
        tjDestroy(handle);
    }
    {
        Tensor prog_out = decoder.load_image_from_memory_gpu(
            prog_jpg, /*resize_factor=*/1, /*max_width=*/0,
            stream, DecodeFormat::RGB, /*output_uint8=*/true);
        ASSERT_EQ(cudaStreamSynchronize(stream), cudaSuccess);
        ASSERT_TRUE(prog_out.is_valid());
        EXPECT_EQ(prog_out.shape(), TensorShape({3u, static_cast<size_t>(kH), static_cast<size_t>(kW)}));
        EXPECT_EQ(decoder.nvjpeg_decode_count(), 2u);
        EXPECT_EQ(decoder.fallback_decode_count(), 0u);
    }

    CudaMemoryPool::instance().release_stream(stream);
    EXPECT_EQ(cudaStreamDestroy(stream), cudaSuccess);
}

TEST(NvJpegIoTest, WddmHostCacheBudgetDropWithoutSpillAndCustomSpillDir) {
    using geosun::splat::io::PipelinedImageLoader;
    using geosun::splat::io::PipelinedImageLoaderCacheTestAccess;
    using geosun::splat::io::PipelinedLoaderConfig;
    using geosun::splat::io::TrainingHostCacheBudgetInput;
    using geosun::splat::io::compute_training_host_cache_budget;
    using geosun::splat::io::select_available_host_memory;

    constexpr size_t kGiB = size_t{1} << 30;
    constexpr size_t kMiB = size_t{1} << 20;

    // 1. Windows host availability must clamp to commit headroom when commit < physical RAM.
    EXPECT_EQ(select_available_host_memory(18u * kGiB, 16u * kGiB), 16u * kGiB);
    EXPECT_EQ(select_available_host_memory(6u * kGiB, 14u * kGiB), 6u * kGiB);

    // 2. WDDM-aware training host cache budget caps large 24M-splat scenes on 32 GiB hosts
    //    while preserving large caches for small scenes or 64 GiB workstations.
    const size_t large_32g_budget = compute_training_host_cache_budget(TrainingHostCacheBudgetInput{
        .total_physical_bytes = 30u * kGiB,
        .available_host_bytes = 22u * kGiB,
        .free_vram_bytes = 21u * kGiB,
        .estimated_remaining_model_bytes = 16u * kGiB,
        .peer_host_cache_bytes = 3600u * kMiB,
        .wddm_shared_commit = true,
    });
    EXPECT_GE(large_32g_budget, 256u * kMiB);
    EXPECT_LE(large_32g_budget, 4u * kGiB);

    const size_t tight_commit_budget = compute_training_host_cache_budget(TrainingHostCacheBudgetInput{
        .total_physical_bytes = 30u * kGiB,
        .available_host_bytes = 14u * kGiB,
        .free_vram_bytes = 21u * kGiB,
        .estimated_remaining_model_bytes = 16u * kGiB,
        .peer_host_cache_bytes = 3600u * kMiB,
        .wddm_shared_commit = true,
    });
    EXPECT_EQ(tight_commit_budget, 256u * kMiB);

    const size_t small_32g_budget = compute_training_host_cache_budget(TrainingHostCacheBudgetInput{
        .total_physical_bytes = 30u * kGiB,
        .available_host_bytes = 22u * kGiB,
        .free_vram_bytes = 21u * kGiB,
        .estimated_remaining_model_bytes = 1500u * kMiB,
        .peer_host_cache_bytes = 3600u * kMiB,
        .wddm_shared_commit = true,
    });
    EXPECT_EQ(small_32g_budget, 6u * kGiB);
    EXPECT_GT(small_32g_budget, large_32g_budget + 3u * kGiB);

    // Simulated 32 GiB RAM with abundant headroom is strictly capped at <= 6 GiB;
    // simulated 16 GiB RAM caps at min(6 GiB, 25% of 16 GiB) = 4 GiB.
    const size_t cap_32g_budget = compute_training_host_cache_budget(TrainingHostCacheBudgetInput{
        .total_physical_bytes = 32u * kGiB,
        .available_host_bytes = 28u * kGiB,
        .free_vram_bytes = 8u * kGiB,
        .estimated_remaining_model_bytes = 512u * kMiB,
        .peer_host_cache_bytes = 0u,
        .wddm_shared_commit = false,
    });
    EXPECT_LE(cap_32g_budget, 6u * kGiB);
    EXPECT_EQ(cap_32g_budget, 6u * kGiB);

    const size_t cap_16g_budget = compute_training_host_cache_budget(TrainingHostCacheBudgetInput{
        .total_physical_bytes = 16u * kGiB,
        .available_host_bytes = 14u * kGiB,
        .free_vram_bytes = 8u * kGiB,
        .estimated_remaining_model_bytes = 512u * kMiB,
        .peer_host_cache_bytes = 0u,
        .wddm_shared_commit = false,
    });
    EXPECT_EQ(cap_16g_budget, 4u * kGiB);

    const size_t large_64g_budget = compute_training_host_cache_budget(TrainingHostCacheBudgetInput{
        .total_physical_bytes = 64u * kGiB,
        .available_host_bytes = 52u * kGiB,
        .free_vram_bytes = 21u * kGiB,
        .estimated_remaining_model_bytes = 16u * kGiB,
        .peer_host_cache_bytes = 4u * kGiB,
        .wddm_shared_commit = true,
    });
    EXPECT_GT(large_64g_budget, 24u * kGiB);

    // 3. Emergency drop (allow_spill=false) frees RAM immediately with zero disk spill,
    //    preserves LRU order on partial drop, handles >64-entry multi-batch drops + raw
    //    accounting, and custom spill_base_dir is created and cleanly pruned on shutdown.
    struct TempPathGuard {
        std::filesystem::path path;
        ~TempPathGuard() {
            std::error_code cleanup_ec;
            std::filesystem::remove_all(path, cleanup_ec);
        }
    };
    TempPathGuard custom_spill_guard{
        std::filesystem::temp_directory_path() /
        ("geosunsplat_custom_spill_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()))};
    const auto& custom_spill_base = custom_spill_guard.path;
    std::error_code ec;
    std::filesystem::remove_all(custom_spill_base, ec);

    {
        PipelinedLoaderConfig cfg;
        cfg.use_gpu_jpeg_decode = false;
        cfg.io_threads = 0;
        cfg.cold_process_threads = 0;
        cfg.max_cache_bytes = 512u * 1024u;
        cfg.raw_cache_memory_ratio = 0.25f;
        cfg.spill_base_dir = custom_spill_base;
        cfg.min_spill_free_bytes = 0;
        PipelinedImageLoader loader(cfg);

        const auto run_dir = loader.run_spill_directory();
        ASSERT_FALSE(run_dir.empty());
        EXPECT_EQ(run_dir.parent_path(), custom_spill_base);
        EXPECT_TRUE(std::filesystem::exists(run_dir, ec));

        for (uint32_t k = 0; k < 8u; ++k) {
            PipelinedImageLoaderCacheTestAccess::put(
                loader, "drop_" + std::to_string(k), make_tagged_payload(k, 1u, 32u * 1024u));
        }
        ASSERT_EQ(loader.get_stats().jpeg_cache_bytes, 256u * 1024u);

        // Partial drop: evicts the 4 oldest (LRU) entries while keeping the 4 MRU entries.
        const size_t partial_dropped = loader.release_host_cache(128u * 1024u, /*allow_spill=*/false);
        EXPECT_EQ(partial_dropped, 128u * 1024u);
        const auto mid = loader.get_stats();
        EXPECT_EQ(mid.jpeg_cache_entries, 4u);
        EXPECT_EQ(mid.jpeg_cache_bytes, 128u * 1024u);
        EXPECT_EQ(mid.spill_cache_entries, 0u);
        EXPECT_EQ(mid.spill_cache_bytes, 0u);
        EXPECT_TRUE(PipelinedImageLoaderCacheTestAccess::verify_lru_invariants(loader));
        EXPECT_EQ(PipelinedImageLoaderCacheTestAccess::get(loader, "drop_0"), nullptr);
        auto kept_mru = PipelinedImageLoaderCacheTestAccess::get(loader, "drop_7");
        ASSERT_NE(kept_mru, nullptr);
        EXPECT_TRUE(verify_tagged_payload(*kept_mru, 7u, 32u * 1024u));

        // Multi-batch drop (>64 entries) + raw cache byte accounting.
        for (uint32_t k = 0; k < 80u; ++k) {
            ASSERT_TRUE(PipelinedImageLoaderCacheTestAccess::put_raw(
                loader, "batch_raw_" + std::to_string(k), make_tagged_payload(100u + k, 1u, 4u * 1024u), 4u * 1024u));
        }
        ASSERT_EQ(PipelinedImageLoaderCacheTestAccess::raw_cache_bytes(loader), 80u * 4u * 1024u);

        const size_t full_dropped =
            loader.release_host_cache(std::numeric_limits<size_t>::max(), /*allow_spill=*/false);
        EXPECT_EQ(full_dropped, 128u * 1024u + 80u * 4u * 1024u);
        const auto after = loader.get_stats();
        EXPECT_EQ(after.jpeg_cache_entries, 0u);
        EXPECT_EQ(after.jpeg_cache_bytes, 0u);
        EXPECT_EQ(after.spill_cache_entries, 0u);
        EXPECT_EQ(after.spill_cache_bytes, 0u);
        EXPECT_EQ(PipelinedImageLoaderCacheTestAccess::raw_cache_bytes(loader), 0u);
        EXPECT_TRUE(PipelinedImageLoaderCacheTestAccess::verify_lru_invariants(loader));

        loader.shutdown();
        EXPECT_FALSE(std::filesystem::exists(run_dir, ec));
    }
    EXPECT_FALSE(std::filesystem::exists(custom_spill_base, ec));
}

TEST(NvJpegIoTest, PipelinedDataLoaderNextResultPreservesTypedError) {
    using namespace geosun::splat::core;
    using namespace geosun::splat::io;
    using namespace geosun::splat::training;

    struct TempFileGuard {
        std::filesystem::path path;
        ~TempFileGuard() {
            std::error_code cleanup_ec;
            std::filesystem::remove(path, cleanup_ec);
        }
    };
    TempFileGuard missing_file_guard{
        std::filesystem::temp_directory_path() / "geosunsplat_definitely_missing_frame_999999.jpg"};
    const auto& missing_path = missing_file_guard.path;
    std::error_code ec;
    std::filesystem::remove(missing_path, ec);

    // Create and probe a valid image first (matching dataset startup), then remove it
    // before DataLoader prefetch so the failure happens inside PipelinedImageLoader.
    {
        const auto rgb = make_test_rgb_image(64, 64);
        const auto jpg = compress_jpeg_turbo(rgb, 64, 64, 90);
        std::ofstream ofs(missing_path, std::ios::binary | std::ios::trunc);
        ASSERT_TRUE(ofs.is_open());
        ofs.write(reinterpret_cast<const char*>(jpg.data()), static_cast<std::streamsize>(jpg.size()));
        ASSERT_TRUE(ofs.good());
    }

    auto cam = std::make_shared<Camera>(
        Tensor::eye(3, Device::CPU),
        Tensor::zeros({3}, Device::CPU),
        500.0f, 500.0f, 32.0f, 32.0f,
        Tensor(), Tensor(),
        CameraModelType::PINHOLE,
        "missing.jpg",
        missing_path,
        std::filesystem::path{},
        64, 64, 0);
    cam->load_image_size(1, 0);
    ASSERT_TRUE(std::filesystem::remove(missing_path, ec));

    auto dataset = std::make_shared<CameraDataset>(
        std::vector<std::shared_ptr<Camera>>{cam},
        DatasetConfig{});

    PipelinedLoaderConfig cfg;
    cfg.use_gpu_jpeg_decode = false;
    cfg.io_threads = 1;
    cfg.cold_process_threads = 1;
    cfg.prefetch_count = 2;
    cfg.output_queue_size = 2;

    auto dataloader = create_infinite_pipelined_dataloader(dataset, cfg);
    auto res = dataloader->next_result();
    ASSERT_FALSE(res.has_value());
    EXPECT_EQ(res.error().domain(), geosun::splat::ErrorDomain::IO);
    EXPECT_EQ(res.error().code(), geosun::splat::ErrorCode::DataLoss);
    EXPECT_NE(res.error().detail().find("geosunsplat_definitely_missing_frame_999999.jpg"),
              std::string_view::npos)
        << res.error().detail();
}

TEST(NvJpegIo, ParallelCachedSidecarDecodeAndLockFreeRamStat) {
    using namespace geosun::splat::core;
    using namespace geosun::splat::io;

    const auto unique_tag = std::to_string(
        std::chrono::steady_clock::now().time_since_epoch().count());
    const auto temp_dir =
        std::filesystem::temp_directory_path() / ("geosunsplat_parallel_cached_sidecars_" + unique_tag);
    std::error_code ec;
    std::filesystem::remove_all(temp_dir, ec);
    ASSERT_TRUE(std::filesystem::create_directories(temp_dir, ec));
    struct Cleanup {
        std::filesystem::path dir;
        ~Cleanup() {
            std::error_code rm_ec;
            std::filesystem::remove_all(dir, rm_ec);
        }
    } cleanup{temp_dir};

    constexpr int kW = 128;
    constexpr int kH = 96;
    const auto rgb = make_test_rgb_image(kW, kH);
    const auto jpeg = compress_jpeg_turbo(rgb, kW, kH, 95);
    const auto img_path = temp_dir / "frame_000.jpg";
    {
        std::ofstream ofs(img_path, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(jpeg.data()), static_cast<std::streamsize>(jpeg.size()));
        ASSERT_TRUE(ofs.good());
    }

    // Create 8-bit PNG mask, 16-bit PNG depth, and 8-bit PNG normal sidecars.
    const auto mask_path = temp_dir / "frame_000_mask.png";
    const auto depth_path = temp_dir / "frame_000_depth.png";
    const auto normal_path = temp_dir / "frame_000_normal.png";
    std::vector<uint8_t> mask_u8(static_cast<size_t>(kW) * kH);
    std::vector<uint16_t> depth_u16(static_cast<size_t>(kW) * kH);
    std::vector<uint8_t> normal_u8(static_cast<size_t>(kW) * kH * 3);
    for (int y = 0; y < kH; ++y) {
        for (int x = 0; x < kW; ++x) {
            const size_t i = static_cast<size_t>(y) * kW + x;
            mask_u8[i] = (y < kH / 4) ? 128u : 255u;
            depth_u16[i] = static_cast<uint16_t>((i * 37u) & 0xFFFFu);
            normal_u8[i * 3 + 0] = static_cast<uint8_t>((x * 2) & 0xFF);
            normal_u8[i * 3 + 1] = static_cast<uint8_t>((y * 2) & 0xFF);
            normal_u8[i * 3 + 2] = 240u;
        }
    }
    std::string png_err;
    ASSERT_TRUE(image_codecs::write_png(mask_path, mask_u8.data(), kW, kH, 1, 8, 1, std::nullopt, png_err)) << png_err;
    ASSERT_TRUE(image_codecs::write_png(depth_path, depth_u16.data(), kW, kH, 1, 16, 1, std::nullopt, png_err)) << png_err;
    ASSERT_TRUE(image_codecs::write_png(normal_path, normal_u8.data(), kW, kH, 3, 8, 1, std::nullopt, png_err)) << png_err;

    PipelinedLoaderConfig cfg;
    cfg.use_gpu_jpeg_decode = true;
    cfg.io_threads = 2;
    cfg.cold_process_threads = 4;
    cfg.prefetch_count = 6;
    cfg.output_queue_size = 4;
    cfg.jpeg_batch_size = 4;
    cfg.raw_cache_memory_ratio = 0.0f; // force lossless zlib LFZSIDE cache path

    PipelinedImageLoader loader(cfg);
    auto make_req = [&](const size_t seq) {
        ImageRequest req;
        req.sequence_id = seq;
        req.path = img_path;
        req.mask_path = mask_path;
        req.depth_path = depth_path;
        req.normal_path = normal_path;
        req.params.resize_factor = 1;
        req.params.max_width = 0;
        req.params.output_uint8 = true;
        req.aux_target_width = kW;
        req.aux_target_height = kH;
        req.depth_own_size = true;
        req.normal_own_size = true;
        req.fill_masked_rgb = false;
        return req;
    };

    // Epoch 1: cold decode populates compressed LFZSIDE caches for mask, depth, and normal.
    loader.prefetch({make_req(0)});
    auto first = loader.get();
    ASSERT_TRUE(first.error.empty()) << first.error;
    ASSERT_TRUE(first.mask.has_value() && first.mask->is_valid());
    ASSERT_TRUE(first.depth.has_value() && first.depth->is_valid());
    ASSERT_TRUE(first.normal.has_value() && first.normal->is_valid());
    if (first.depth_ready_event) {
        ASSERT_EQ(cudaEventSynchronize(first.depth_ready_event), cudaSuccess);
        ASSERT_EQ(cudaEventDestroy(first.depth_ready_event), cudaSuccess);
    }
    if (first.normal_ready_event) {
        ASSERT_EQ(cudaEventSynchronize(first.normal_ready_event), cudaSuccess);
        ASSERT_EQ(cudaEventDestroy(first.normal_ready_event), cudaSuccess);
    }
    const auto mask_ref = first.mask->cpu().contiguous().to_vector();
    const auto depth_ref = first.depth->cpu().contiguous().to_vector();
    const auto normal_ref = first.normal->cpu().contiguous().to_vector();

    const auto stats_after_cold = loader.get_stats();
    EXPECT_EQ(loader.cached_ram_bytes(), stats_after_cold.jpeg_cache_bytes);
    if (NvJpegDecoder::is_available()) {
        EXPECT_GT(loader.cached_ram_bytes(), 0u);
    }

    // Epoch 2+: parallel cached sidecar decode on cold workers must match Epoch-1 bit-for-bit.
    std::vector<ImageRequest> warm_reqs;
    for (size_t s = 1; s <= 4; ++s) {
        warm_reqs.push_back(make_req(s));
    }
    loader.prefetch(warm_reqs);
    for (size_t i = 0; i < 4; ++i) {
        auto warm = loader.get();
        ASSERT_TRUE(warm.error.empty()) << warm.error;
        ASSERT_TRUE(warm.mask.has_value() && warm.mask->is_valid());
        ASSERT_TRUE(warm.depth.has_value() && warm.depth->is_valid());
        ASSERT_TRUE(warm.normal.has_value() && warm.normal->is_valid());
        if (warm.depth_ready_event) {
            ASSERT_EQ(cudaEventSynchronize(warm.depth_ready_event), cudaSuccess);
            ASSERT_EQ(cudaEventDestroy(warm.depth_ready_event), cudaSuccess);
        }
        if (warm.normal_ready_event) {
            ASSERT_EQ(cudaEventSynchronize(warm.normal_ready_event), cudaSuccess);
            ASSERT_EQ(cudaEventDestroy(warm.normal_ready_event), cudaSuccess);
        }
        EXPECT_EQ(warm.mask->cpu().contiguous().to_vector(), mask_ref);
        EXPECT_EQ(warm.depth->cpu().contiguous().to_vector(), depth_ref);
        EXPECT_EQ(warm.normal->cpu().contiguous().to_vector(), normal_ref);
    }

    const auto stats_after_warm = loader.get_stats();
    EXPECT_EQ(loader.cached_ram_bytes(), stats_after_warm.jpeg_cache_bytes);
    if (NvJpegDecoder::is_available()) {
        EXPECT_GE(stats_after_warm.mask_cache_hits, 4u);
        EXPECT_GE(stats_after_warm.hot_path_hits, 8u);
    }
    loader.shutdown();
}
