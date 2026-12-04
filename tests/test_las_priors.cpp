/* SPDX-FileCopyrightText: 2026 LichtFeld Studio Authors
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "core/camera.hpp"
#include "core/image_io.hpp"
#include "core/parameters.hpp"
#include "core/tensor.hpp"
#include "io/pipelined_image_loader.hpp"
#include "training/depth_anchor/depth_anchor_cache.hpp"
#include "training/kernels/depth_loss.hpp"
#include "training/las_prior_sidecar.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cuda_runtime.h>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

    using lfs::core::Device;
    using lfs::core::Tensor;

    class TempDir {
    public:
        TempDir() {
            path_ = fs::temp_directory_path() /
                    ("lfs_las_priors_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
            fs::create_directories(path_);
        }
        ~TempDir() {
            std::error_code ec;
            fs::remove_all(path_, ec);
        }
        [[nodiscard]] const fs::path& path() const { return path_; }

    private:
        fs::path path_;
    };

    void write_text(const fs::path& path, const std::string& text) {
        std::ofstream file(path, std::ios::binary);
        file << text;
    }

    bool cuda_available() {
        int device_count = 0;
        return cudaGetDeviceCount(&device_count) == cudaSuccess && device_count > 0;
    }

} // namespace

TEST(LasPriorSidecar, AbsentFileYieldsNothing) {
    TempDir dir;
    EXPECT_FALSE(lfs::training::read_las_prior_sidecar(dir.path()).has_value());
}

TEST(LasPriorSidecar, ReadsGeosunSupervisionAndAppliesDefaults) {
    TempDir dir;
    write_text(dir.path() / "supervision.json",
               R"({"source": "moge2_ssi", "depth_source": "moge2_ssi", "normal_source": "moge2_normals",
                   "depth_format": "uint16_png_ssi", "depth_type": "ray_distance",
                   "normal_frame": "opencv_camera"})");
    const auto sidecar = lfs::training::read_las_prior_sidecar(dir.path());
    ASSERT_TRUE(sidecar.has_value());
    EXPECT_TRUE(sidecar->ssi_depth);
    EXPECT_TRUE(sidecar->ray_distance);
    EXPECT_TRUE(sidecar->normals_camera_opencv);

    lfs::core::param::OptimizationParameters opt;
    const auto changes = lfs::training::apply_las_prior_defaults(opt, *sidecar);
    EXPECT_EQ(changes.size(), 3u);
    EXPECT_EQ(opt.depth_loss_mode, "ssi");
    EXPECT_FALSE(opt.depth_auto_generate);
    EXPECT_EQ(opt.normal_loss_space, lfs::core::param::NormalLossSpace::CameraOpenCV);
    EXPECT_FALSE(opt.normal_auto_generate);
}

TEST(LasPriorSidecar, DetectsSsiDepthFromSourceMetadataWithoutFormatField) {
    TempDir dir;
    write_text(dir.path() / "supervision.json",
               R"({"source": "moge2_ssi", "depth_source": "moge2_ssi", "depth_type": "ray_distance"})");
    const auto sidecar = lfs::training::read_las_prior_sidecar(dir.path());
    ASSERT_TRUE(sidecar.has_value());
    EXPECT_TRUE(sidecar->ssi_depth);
    EXPECT_TRUE(sidecar->ray_distance);
    EXPECT_FALSE(sidecar->normals_camera_opencv);

    lfs::core::param::OptimizationParameters opt;
    const auto changes = lfs::training::apply_las_prior_defaults(opt, *sidecar);
    EXPECT_EQ(changes.size(), 1u);
    EXPECT_EQ(opt.depth_loss_mode, "ssi");
    EXPECT_FALSE(opt.depth_auto_generate);
    EXPECT_EQ(opt.normal_loss_space, lfs::core::param::NormalLossSpace::Auto);
    EXPECT_TRUE(opt.normal_auto_generate);
}

TEST(LasPriorSidecar, KeepsExplicitChoices) {
    lfs::core::param::OptimizationParameters opt;
    opt.depth_loss_mode = "ssi-depth";
    opt.normal_loss_space = lfs::core::param::NormalLossSpace::World;
    opt.depth_auto_generate = false;
    opt.normal_auto_generate = false;
    const auto changes = lfs::training::apply_las_prior_defaults(
        opt, lfs::training::LasPriorSidecar{.ssi_depth = true, .normals_camera_opencv = true});
    EXPECT_TRUE(changes.empty());
    EXPECT_EQ(opt.depth_loss_mode, "ssi-depth");
    EXPECT_EQ(opt.normal_loss_space, lfs::core::param::NormalLossSpace::World);
}

TEST(LasPriorSidecar, IgnoresUnrelatedOrBrokenJson) {
    TempDir dir;
    write_text(dir.path() / "supervision.json", R"({"depth_format": "png8"})");
    EXPECT_FALSE(lfs::training::read_las_prior_sidecar(dir.path()).has_value());
    write_text(dir.path() / "supervision.json", "{not json");
    EXPECT_FALSE(lfs::training::read_las_prior_sidecar(dir.path()).has_value());
}

TEST(LasPriorSidecar, ParsesExactMetricDepthRangesWhenLasAligned) {
    TempDir dir;
    write_text(dir.path() / "supervision.json",
               R"({
                   "depth_alignment": "las_face_bilateral_v1",
                   "depth_encoding": "linear_[min_d,max_d]_to_[0.02,1.0]*65535",
                   "depth_format": "uint16_png_ssi",
                   "depth_source": "moge2_ssi",
                   "depth_type": "ray_distance",
                   "normal_frame": "opencv_camera",
                   "images": [
                       {"name": "L\\frame_001.JPG", "monocular": {"min_distance_m": 0.4, "max_distance_m": 10.2}},
                       {"name": "R/frame_002.JPG", "monocular": {"min_distance_m": 1.0, "max_distance_m": 5.0}},
                       {"name": "bad.JPG", "monocular": {"min_distance_m": 0.0, "max_distance_m": 5.0}}
                   ]
               })");
    const auto sidecar = lfs::training::read_las_prior_sidecar(dir.path());
    ASSERT_TRUE(sidecar.has_value());
    EXPECT_TRUE(sidecar->metric_aligned);
    EXPECT_EQ(sidecar->depth_alignment, "las_face_bilateral_v1");
    ASSERT_EQ(sidecar->metric_depth_ranges.size(), 2u);
    EXPECT_FLOAT_EQ(sidecar->metric_depth_ranges.at("L/frame_001.JPG").min_distance_m, 0.4f);
    EXPECT_FLOAT_EQ(sidecar->metric_depth_ranges.at("L/frame_001.JPG").max_distance_m, 10.2f);
    EXPECT_FLOAT_EQ(sidecar->metric_depth_ranges.at("R/frame_002.JPG").min_distance_m, 1.0f);
    EXPECT_FLOAT_EQ(sidecar->metric_depth_ranges.at("R/frame_002.JPG").max_distance_m, 5.0f);

    // Without depth_alignment starting with "las_", metric_aligned stays false.
    write_text(dir.path() / "supervision.json",
               R"({
                   "depth_encoding": "linear_[min_d,max_d]_to_[0.02,1.0]*65535",
                   "depth_format": "uint16_png_ssi",
                   "images": [{"name": "L/frame_001.JPG", "monocular": {"min_distance_m": 0.4, "max_distance_m": 10.2}}]
               })");
    const auto non_las = lfs::training::read_las_prior_sidecar(dir.path());
    ASSERT_TRUE(non_las.has_value());
    EXPECT_FALSE(non_las->metric_aligned);
    EXPECT_TRUE(non_las->metric_depth_ranges.empty());
}

TEST(NormalPriorBlank, ZeroRgbDecodesToZeroVector) {
    if (!cuda_available()) {
        GTEST_SKIP() << "No CUDA device available";
    }
    TempDir dir;
    constexpr int size = 8;
    constexpr size_t pixels = size * size;
    std::vector<uint8_t> rgb(pixels * 3, 128);
    std::vector<uint8_t> normal(pixels * 3);
    for (size_t i = 0; i < pixels; ++i) {
        // Left half has no normal; right half faces the camera (0, 0, -1).
        const bool blank = (i % size) < size / 2;
        normal[i * 3 + 0] = blank ? 0 : 128;
        normal[i * 3 + 1] = blank ? 0 : 128;
        normal[i * 3 + 2] = blank ? 0 : 0;
    }
    const auto rgb_path = dir.path() / "image.png";
    const auto normal_path = dir.path() / "normal.png";
    ASSERT_TRUE(lfs::core::save_png(rgb_path, rgb.data(), size, size, 3, 8, 1));
    ASSERT_TRUE(lfs::core::save_png(normal_path, normal.data(), size, size, 3, 8, 1));

    lfs::io::PipelinedLoaderConfig config;
    config.io_threads = 1;
    config.cold_process_threads = 1;
    config.decoder_pool_size = 1;
    config.output_queue_size = 2;
    config.prefetch_count = 2;
    lfs::io::PipelinedImageLoader loader(config);
    lfs::io::ImageRequest request;
    request.path = rgb_path;
    request.normal_path = normal_path;
    request.sequence_id = 1;
    request.aux_target_width = size;
    request.aux_target_height = size;
    loader.prefetch({request});
    auto ready = loader.try_get_for(std::chrono::seconds(20));
    ASSERT_TRUE(ready.has_value());
    ASSERT_TRUE(ready->normal.has_value());
    if (ready->normal_ready_event) {
        ASSERT_EQ(cudaEventSynchronize(ready->normal_ready_event), cudaSuccess);
        ASSERT_EQ(cudaEventDestroy(ready->normal_ready_event), cudaSuccess);
        ready->normal_ready_event = nullptr;
    }
    const auto values = ready->normal->cpu().to_vector();
    ASSERT_EQ(values.size(), pixels * 3);
    for (size_t i = 0; i < pixels; ++i) {
        const bool blank = (i % size) < size / 2;
        for (size_t c = 0; c < 3; ++c) {
            const float v = values[c * pixels + i];
            if (blank) {
                EXPECT_EQ(v, 0.0f) << "pixel " << i << " channel " << c;
            } else if (c == 2) {
                EXPECT_LT(v, -0.9f) << "pixel " << i;
            }
        }
    }
}

TEST(LasPriorSidecar, NativePinholeRayDistanceUsesRayGridAndZeroesPlanarMetricLoss) {
    if (!cuda_available()) {
        GTEST_SKIP() << "No CUDA device available";
    }
    constexpr int w = 16, h = 16;
    constexpr float fx = 12.0f, fy = 12.0f, cx = 8.0f, cy = 8.0f;
    constexpr float plane_z = 4.0f;

    lfs::core::Camera pinhole(
        Tensor::eye(3, Device::CPU), Tensor::zeros({3}, Device::CPU),
        fx, fy, cx, cy, Tensor{}, Tensor{}, lfs::core::CameraModelType::PINHOLE,
        "pinhole.png", {}, {}, w, h, 0);
    lfs::core::Camera fisheye(
        Tensor::eye(3, Device::CPU), Tensor::zeros({3}, Device::CPU),
        fx, fy, cx, cy, Tensor{}, Tensor{}, lfs::core::CameraModelType::FISHEYE,
        "fisheye.png", {}, {}, w, h, 1);

    EXPECT_FALSE(lfs::training::depth_prior_ray_grid(pinhole, 0, 0, false).has_value());
    EXPECT_FALSE(lfs::training::depth_camera_projection(pinhole, false).pinhole_ray_distance);
    const auto grid = lfs::training::depth_prior_ray_grid(pinhole, 0, 0, true);
    ASSERT_TRUE(grid.has_value());
    EXPECT_TRUE(lfs::training::depth_camera_projection(pinhole, true).pinhole_ray_distance);
    EXPECT_FALSE(lfs::training::depth_prior_ray_grid(fisheye, 0, 0, true).has_value());

    // Target encodes ray distance for a fronto-parallel plane at Z = plane_z, while rendered_depth holds Z.
    const size_t n = static_cast<size_t>(w) * h;
    std::vector<float> target(n);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const float dx = (x + 0.5f - cx) / fx;
            const float dy = (y + 0.5f - cy) / fy;
            target[static_cast<size_t>(y) * w + x] = plane_z * std::sqrt(1.0f + dx * dx + dy * dy);
        }
    }
    const auto rendered_depth = Tensor::full({h, w}, plane_z, Device::CUDA);
    const auto rendered_alpha = Tensor::ones({h, w}, Device::CUDA);
    const auto target_depth = Tensor::from_vector(target, {h, w}, Device::CUDA);
    auto grad_depth = Tensor::zeros({h, w}, Device::CUDA);
    auto grad_alpha = Tensor::zeros({h, w}, Device::CUDA);
    auto loss = Tensor::zeros({1}, Device::CUDA);
    auto partials = Tensor::zeros({lfs::training::kernels::depth_loss_partial_count(n)}, Device::CUDA);

    lfs::training::kernels::DepthAnchor anchor;
    anchor.valid = true;
    anchor.metric_exact = true;
    anchor.model = 1;
    anchor.scale = 1.0f;
    anchor.shift = 0.0f;
    anchor.floor = 0.05f;

    // Without ray_grid, comparing Z depth directly to ray distance produces non-zero loss.
    lfs::training::kernels::launch_metric_depth_loss(
        rendered_depth.ptr<float>(), rendered_alpha.ptr<float>(), nullptr, target_depth.ptr<float>(),
        grad_depth.ptr<float>(), grad_alpha.ptr<float>(), nullptr, loss.ptr<float>(), partials.ptr<float>(),
        w, h, 1.0f, 0.0f, 1.0f, 0.0f, &anchor, nullptr, nullptr, nullptr);
    const float loss_without_grid = loss.cpu().item<float>();
    EXPECT_GT(loss_without_grid, 0.05f);

    // With ray_grid for native PINHOLE + ray_distance, loss on the exact plane drops to zero.
    lfs::training::kernels::launch_metric_depth_loss(
        rendered_depth.ptr<float>(), rendered_alpha.ptr<float>(), nullptr, target_depth.ptr<float>(),
        grad_depth.ptr<float>(), grad_alpha.ptr<float>(), nullptr, loss.ptr<float>(), partials.ptr<float>(),
        w, h, 1.0f, 0.0f, 1.0f, 0.0f, &anchor, nullptr, nullptr, &*grid);
    const float loss_with_grid = loss.cpu().item<float>();
    EXPECT_NEAR(loss_with_grid, 0.0f, 1e-6f);
}
