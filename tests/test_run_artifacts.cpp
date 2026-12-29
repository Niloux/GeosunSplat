/* SPDX-FileCopyrightText: 2026 Geosun. All rights reserved.
 *
 * SPDX-License-Identifier: GPL-3.0-or-later */

#include "app/run_artifacts.hpp"
#include "app/training_session.hpp"
#include "core/checkpoint_format.hpp"
#include "core/logger.hpp"
#include "core/parameters.hpp"
#include "core/splat_data.hpp"
#include "core/tensor.hpp"
#include "core/tensor/internal/cuda_stream_context.hpp"
#include "core/tensor/internal/memory_pool.hpp"
#include "core/tensor/internal/tensor_serialization.hpp"
#include "training/checkpoint.hpp"
#include "training/metrics/metrics.hpp"
#include "training/strategies/mrnf.hpp"
#include "training/trainer.hpp"

#include <cuda_runtime.h>
#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <limits>
#include <ostream>
#include <string>
#include <vector>

namespace {

    struct TempDirGuard {
        std::filesystem::path path;
        explicit TempDirGuard(const std::string& tag) {
            const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
            path = std::filesystem::temp_directory_path() /
                   ("geosunsplat_test_" + tag + "_" + std::to_string(stamp));
            std::filesystem::create_directories(path);
        }
        ~TempDirGuard() {
            std::error_code ec;
            std::filesystem::remove_all(path, ec);
        }
    };

    void write_lfkp_header_file(const std::filesystem::path& file,
                                const int32_t iteration,
                                const uint32_t num_gaussians,
                                const int32_t sh_degree = 3) {
        std::filesystem::create_directories(file.parent_path());
        geosun::splat::core::CheckpointHeader hdr{};
        hdr.magic = geosun::splat::core::CHECKPOINT_MAGIC;
        hdr.version = geosun::splat::core::CHECKPOINT_VERSION;
        hdr.iteration = iteration;
        hdr.num_gaussians = num_gaussians;
        hdr.sh_degree = sh_degree;
        hdr.flags = geosun::splat::core::CheckpointFlags::NONE;
        hdr.params_json_offset = 0;
        hdr.params_json_size = 0;

        std::ofstream ofs(file, std::ios::binary | std::ios::trunc);
        ASSERT_TRUE(ofs.is_open());
        ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
        ofs.flush();
        ASSERT_TRUE(ofs.good());
    }

} // namespace

TEST(RunArtifactsTest, RunArtifactsPeeksLfkCheckpointAndRestoresEvalHistory) {
    using geosun::splat::app::EvalHistoryRecord;
    using geosun::splat::app::RunArtifacts;
    using geosun::splat::training::DiffuseEvalSummary;
    using geosun::splat::training::EvalMetrics;

    TempDirGuard tmp("run_artifacts");

    // 1. Write LFKP .resume headers (default checkpoint.resume + checkpoints/*.resume).
    const auto main_ckpt = tmp.path / "checkpoint.resume";
    const auto older_ckpt = tmp.path / "checkpoints" / "ckpt_005000.resume";
    write_lfkp_header_file(main_ckpt, /*iteration=*/12345, /*num_gaussians=*/67890, /*sh_degree=*/3);
    write_lfkp_header_file(older_ckpt, /*iteration=*/5000, /*num_gaussians=*/32000, /*sh_degree=*/3);

    const auto discovered = RunArtifacts::discover_checkpoints(tmp.path);
    ASSERT_GE(discovered.size(), 2u);
    EXPECT_EQ(discovered.front().filename(), "checkpoint.resume");

    const auto peek = RunArtifacts::peek_run_checkpoint(tmp.path);
    EXPECT_TRUE(peek.valid);
    EXPECT_EQ(peek.iteration, 12345);
    EXPECT_EQ(peek.num_gaussians, 67890u);
    EXPECT_EQ(peek.sh_degree, 3);
    EXPECT_EQ(peek.version, geosun::splat::core::CHECKPOINT_VERSION);
    EXPECT_EQ(peek.file_size_bytes, sizeof(geosun::splat::core::CheckpointHeader));

    // Corrupted checkpoint must be rejected explicitly.
    const auto bad_ckpt = tmp.path / "bad.resume";
    {
        std::ofstream ofs(bad_ckpt, std::ios::binary | std::ios::trunc);
        const char junk[] = "NOT_LFKP_HEADER_DATA_AT_ALL_0123456789";
        ofs.write(junk, sizeof(junk));
    }
    const auto bad_peek = RunArtifacts::peek_run_checkpoint(bad_ckpt);
    EXPECT_FALSE(bad_peek.valid);
    EXPECT_FALSE(bad_peek.error.empty());

    // 2. Round-trip training_config.json via v1.2.4 TrainingParameters JSON serialization.
    geosun::splat::core::param::TrainingParameters params{};
    params.optimization.iterations = 24000;
    params.optimization.max_cap = 500000;
    ASSERT_TRUE(RunArtifacts::save_run_config(tmp.path, params).has_value());
    const auto loaded_cfg = RunArtifacts::load_run_config(tmp.path);
    ASSERT_TRUE(loaded_cfg.has_value());
    EXPECT_EQ(loaded_cfg->optimization.iterations, size_t{24000});
    EXPECT_EQ(loaded_cfg->optimization.max_cap, 500000);

    // 3. Write eval_summary.json preserving v1.2.4 top-level keys alongside 2 history records.
    EvalMetrics m1{};
    m1.valid = true;
    m1.iteration = 5000;
    m1.num_gaussians = 32000;
    m1.psnr = 26.5f;
    m1.ssim = 0.85f;
    m1.lpips = 0.21f;
    m1.flip = 0.14f;
    m1.psnr_aligned = 27.1f;
    m1.solid255_alpha_lt05_frac = 0.03f;
    m1.depth_absrel = 0.09f;
    m1.normal_angle_deg = 12.4f;

    EvalMetrics m2{};
    m2.valid = true;
    m2.iteration = 12345;
    m2.num_gaussians = 67890;
    m2.psnr = 29.25f;
    m2.ssim = 0.91f;
    m2.lpips = 0.15f;
    m2.flip = 0.09f;
    m2.psnr_aligned = 29.8f;
    m2.solid255_alpha_lt05_frac = 0.015f;
    m2.depth_absrel = 0.055f;
    m2.normal_angle_deg = 8.7f;
    m2.diffuse_summary = DiffuseEvalSummary{
        .psnr = 28.9f,
        .ssim = 0.90f,
        .lpips = 0.16f,
        .flip = 0.10f,
    };

    const std::vector<EvalHistoryRecord> history = {
        RunArtifacts::make_history_record(m1, "periodic"),
        RunArtifacts::make_history_record(m2, "completed"),
    };
    ASSERT_TRUE(RunArtifacts::save_eval_summary(tmp.path, m2, &history, "completed", 123.4, 0.025f).has_value());

    const auto summary_path = tmp.path / RunArtifacts::kEvalSummaryFileName;
    std::ifstream ifs(summary_path, std::ios::binary);
    ASSERT_TRUE(ifs.is_open());
    const auto parsed = nlohmann::json::parse(ifs);
    ASSERT_TRUE(parsed.is_object());

    // Assert v1.2.4 top-level keys remain intact.
    EXPECT_NEAR(parsed.at("psnr").get<float>(), 29.25f, 1e-4f);
    EXPECT_NEAR(parsed.at("ssim").get<float>(), 0.91f, 1e-4f);
    EXPECT_NEAR(parsed.at("lpips").get<float>(), 0.15f, 1e-4f);
    EXPECT_NEAR(parsed.at("flip").get<float>(), 0.09f, 1e-4f);
    EXPECT_NEAR(parsed.at("psnr_aligned").get<float>(), 29.8f, 1e-4f);
    EXPECT_NEAR(parsed.at("solid255_alpha_lt05_frac").get<float>(), 0.015f, 1e-5f);
    EXPECT_NEAR(parsed.at("depth_absrel").get<float>(), 0.055f, 1e-5f);
    EXPECT_NEAR(parsed.at("normal_angle_deg").get<float>(), 8.7f, 1e-4f);
    ASSERT_TRUE(parsed.contains("diffuse") && parsed["diffuse"].is_object());
    EXPECT_NEAR(parsed["diffuse"].at("psnr").get<float>(), 28.9f, 1e-4f);
    ASSERT_TRUE(parsed.contains("history") && parsed["history"].is_array());
    EXPECT_EQ(parsed["history"].size(), 2u);

    // 4. Restore full eval history and verify max_iter filter.
    std::string warning;
    const auto restored = RunArtifacts::load_eval_history(tmp.path, 12345, &warning);
    EXPECT_TRUE(warning.empty());
    ASSERT_EQ(restored.size(), 2u);
    EXPECT_EQ(restored[0].iter, 5000);
    EXPECT_NEAR(restored[0].psnr, 26.5f, 1e-4f);
    EXPECT_EQ(restored[1].iter, 12345);
    EXPECT_NEAR(restored[1].psnr, 29.25f, 1e-4f);
    ASSERT_TRUE(restored[1].depth_absrel.has_value());
    EXPECT_NEAR(*restored[1].depth_absrel, 0.055f, 1e-5f);

    const auto truncated = RunArtifacts::load_eval_history(tmp.path, 5000);
    ASSERT_EQ(truncated.size(), 1u);
    EXPECT_EQ(truncated[0].iter, 5000);

    // 5. Inspect output directory summary.
    const auto insp = RunArtifacts::inspect_output_dir(tmp.path);
    EXPECT_TRUE(insp.dir_exists);
    EXPECT_TRUE(insp.has_config);
    EXPECT_TRUE(insp.has_eval);
    EXPECT_TRUE(insp.has_checkpoint);
    ASSERT_TRUE(insp.checkpoint_info.has_value());
    EXPECT_EQ(insp.checkpoint_info->iteration, 12345);
}

TEST(RunArtifactsTest, StepTimingProfilerIsReadOnlyAndNonNegative) {
    using geosun::splat::app::EvalMode;
    using geosun::splat::app::TrainingClockTracker;
    using geosun::splat::app::TrainingSession;
    using geosun::splat::app::TrainingStats;
    using geosun::splat::app::computeTrainingTiming;
    using geosun::splat::training::PerfSnapshot;

    PerfSnapshot defaults{};
    EXPECT_FALSE(defaults.valid);
    EXPECT_FALSE(defaults.timing_valid);
    EXPECT_GE(defaults.raster_fwd_ms, 0.0f);
    EXPECT_GE(defaults.loss_ms, 0.0f);
    EXPECT_GE(defaults.raster_bwd_ms, 0.0f);
    EXPECT_GE(defaults.optim_ms, 0.0f);
    EXPECT_GE(defaults.densify_ms, 0.0f);
    EXPECT_GE(defaults.total_ms, 0.0f);
    EXPECT_EQ(defaults.dxgi_used_bytes, 0u);
    EXPECT_EQ(defaults.dxgi_budget_bytes, 0u);
    EXPECT_EQ(defaults.cuda_free_bytes, 0u);
    EXPECT_EQ(defaults.cuda_total_bytes, 0u);
    EXPECT_EQ(defaults.model_bytes, 0u);
    EXPECT_EQ(defaults.optimizer_bytes, 0u);
    EXPECT_EQ(defaults.arena_bytes, 0u);
    EXPECT_EQ(defaults.other_bytes, 0u);

    // Verify 3-state eval schedule generation and RunOptions::apply_eval_policy default.
    EXPECT_TRUE(TrainingSession::build_eval_steps(EvalMode::Off, 5000, 30000).empty());
    EXPECT_TRUE(TrainingSession::build_eval_steps(EvalMode::FinalOnly, 5000, 30000).empty());
    const auto periodic = TrainingSession::build_eval_steps(EvalMode::Periodic, 5000, 16000);
    const std::vector<size_t> expected = {5000u, 10000u, 15000u};
    EXPECT_EQ(periodic, expected);
    geosun::splat::app::RunOptions default_opts{};
    EXPECT_TRUE(default_opts.apply_eval_policy);

    // Compile-time contract check: MetricsEvaluator::evaluate supports write_summary flag.
    using EvaluateFn = geosun::splat::training::EvalMetrics (geosun::splat::training::MetricsEvaluator::*)(
        int,
        const geosun::splat::core::SplatData&,
        std::shared_ptr<geosun::splat::training::CameraDataset>,
        geosun::splat::core::Tensor&,
        geosun::splat::io::PipelinedImageLoader*,
        std::function<bool()>,
        bool);
    const EvaluateFn eval_fn = &geosun::splat::training::MetricsEvaluator::evaluate;
    EXPECT_NE(eval_fn, nullptr);

    // Verify freeze-safe steady-clock tracker and ETA computation.
    TrainingClockTracker clk;
    clk.reset(100);
    clk.start(10.0);
    EXPECT_NEAR(clk.elapsedSeconds(14.5), 4.5, 1e-9);
    clk.pause(15.0);
    EXPECT_NEAR(clk.elapsedSeconds(25.0), 5.0, 1e-9);
    clk.start(30.0);
    EXPECT_NEAR(clk.elapsedSeconds(33.0), 8.0, 1e-9);

    TrainingStats stats{};
    stats.session_start_iter = 100;
    stats.iteration = 200;
    stats.total_iterations = 400;
    stats.elapsed_seconds = 10.0;
    stats.recent_iters_per_sec = 20.0;
    const auto timing = computeTrainingTiming(stats);
    EXPECT_NEAR(timing.avg_ips, 10.0, 1e-9);
    EXPECT_NEAR(timing.effective_ips, 20.0, 1e-9);
    ASSERT_TRUE(timing.eta_seconds.has_value());
    EXPECT_NEAR(*timing.eta_seconds, 10.0, 1e-9);

    // Read-only perf_snapshot() on an idle TrainingSession must stay finite and non-negative.
    TrainingSession session;
    const PerfSnapshot snap = session.perf_snapshot();
    EXPECT_FALSE(snap.timing_valid);
    EXPECT_TRUE(std::isfinite(snap.raster_fwd_ms) && snap.raster_fwd_ms >= 0.0f);
    EXPECT_TRUE(std::isfinite(snap.loss_ms) && snap.loss_ms >= 0.0f);
    EXPECT_TRUE(std::isfinite(snap.raster_bwd_ms) && snap.raster_bwd_ms >= 0.0f);
    EXPECT_TRUE(std::isfinite(snap.optim_ms) && snap.optim_ms >= 0.0f);
    EXPECT_TRUE(std::isfinite(snap.densify_ms) && snap.densify_ms >= 0.0f);
    EXPECT_TRUE(std::isfinite(snap.total_ms) && snap.total_ms >= 0.0f);
    EXPECT_TRUE(std::isfinite(snap.wall_step_ms) && snap.wall_step_ms >= 0.0);
    EXPECT_TRUE(std::isfinite(snap.prefetch_wait_ms) && snap.prefetch_wait_ms >= 0.0);
}

TEST(RunArtifactsTest, AsyncCheckpointJoinOrderAndLowRamSyncFallback) {
    using geosun::splat::app::ChunkedCheckpointPayload;
    using geosun::splat::app::ChunkedOstreamBuf;
    using geosun::splat::app::TrainingSession;
    using namespace geosun::splat::core;
    using namespace geosun::splat::training;

    constexpr size_t kMiB = size_t{1} << 20;
    constexpr size_t kGiB = size_t{1} << 30;
    EXPECT_EQ(TrainingSession::kAsyncCkptMinFreeRamBytes, 1ULL * kGiB);
    EXPECT_FALSE(TrainingSession::should_use_async_checkpoint_write(512ULL * kMiB));
    EXPECT_FALSE(TrainingSession::should_use_async_checkpoint_write(1ULL * kGiB - 1));
    EXPECT_TRUE(TrainingSession::should_use_async_checkpoint_write(1ULL * kGiB));
    EXPECT_TRUE(TrainingSession::should_use_async_checkpoint_write(4ULL * kGiB));
    // Size-aware guard: fixed-chunk staging needs 1x payload + 128 MiB slack + 1 GiB headroom (no 2x doubling).
    constexpr size_t kReq5GiB = 6ULL * kGiB + TrainingSession::kAsyncCkptChunkSlackBytes;
    EXPECT_FALSE(TrainingSession::should_use_async_checkpoint_write(kReq5GiB - 1, 5ULL * kGiB));
    EXPECT_TRUE(TrainingSession::should_use_async_checkpoint_write(kReq5GiB, 5ULL * kGiB));
    // Real 24M park scene (~6 GiB checkpoint) fits in ~7.2 GiB free RAM on a 32 GiB host.
    EXPECT_TRUE(TrainingSession::should_use_async_checkpoint_write(7264ULL * kMiB, 5990ULL * kMiB));
    EXPECT_FALSE(TrainingSession::should_use_async_checkpoint_write(
        std::numeric_limits<size_t>::max(), std::numeric_limits<size_t>::max()));

    TempDirGuard tmp("async_ckpt");
    const auto read_all = [](const std::filesystem::path& p) {
        std::ifstream ifs(p, std::ios::binary);
        EXPECT_TRUE(ifs.is_open());
        return std::vector<char>(std::istreambuf_iterator<char>(ifs),
                                 std::istreambuf_iterator<char>());
    };

    // 1. Two consecutive async writes to the same target path: strict join barrier guarantees
    // no .tmp collision, final file bytes strictly equal payload B, and zero leftover .tmp.
    const auto ckpt_path = tmp.path / "ckpt.resume";
    auto tmp_path = ckpt_path;
    tmp_path += ".tmp";

    TrainingSession session;
    std::vector<char> payload_a(8ULL << 20, 'A');
    std::vector<char> payload_b(1ULL << 20, 'B');
    payload_b.front() = 'Z';
    payload_b.back() = 'Y';

    std::string err_a;
    std::string err_b;
    ASSERT_TRUE(session.enqueueAsyncCheckpointWrite(
        ckpt_path, ChunkedCheckpointPayload::from_bytes(std::vector<char>(payload_a), 2ULL << 20), err_a))
        << err_a;
    ASSERT_TRUE(session.enqueueAsyncCheckpointWrite(
        ckpt_path, ChunkedCheckpointPayload::from_bytes(std::vector<char>(payload_b), 256ULL << 10), err_b))
        << err_b;
    session.waitPendingCheckpointWriter();

    EXPECT_FALSE(std::filesystem::exists(tmp_path));
    ASSERT_TRUE(std::filesystem::exists(ckpt_path));
    EXPECT_EQ(read_all(ckpt_path), payload_b);
    EXPECT_EQ(session.last_checkpoint_path(), ckpt_path);

    // 2. Real micro-checkpoint serialized via ChunkedOstreamBuf + writeSerializedCheckpointAtomic
    // must be byte-for-byte identical to direct std::ofstream and pass load_checkpoint round-trip.
    auto make_splats = []() {
        return SplatData(
            0,
            Tensor::zeros({4, 3}, Device::CUDA),
            Tensor::zeros({4, 1, 3}, Device::CUDA),
            Tensor::empty({4, 0, 3}, Device::CUDA),
            Tensor::full({4, 3}, -3.0f, Device::CUDA),
            Tensor::from_vector(
                {1.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f, 1.f, 0.f, 0.f, 0.f},
                {4, 4}, Device::CUDA),
            Tensor::zeros({4, 1}, Device::CUDA),
            1.0f);
    };

    param::TrainingParameters params;
    params.optimization = param::OptimizationParameters::mrnf_defaults();
    params.optimization.iterations = 2000;

    auto s_src = make_splats();
    MRNF mrnf_src(s_src);
    mrnf_src.initialize(params.optimization);
    ASSERT_EQ(cudaDeviceSynchronize(), cudaSuccess);

    const auto ref_path = tmp.path / "ref.resume";
    const auto vec_path = tmp.path / "vec.resume";
    constexpr int kSavedIter = 42;

    {
        std::ofstream ofs(ref_path, std::ios::out | std::ios::binary | std::ios::trunc);
        ASSERT_TRUE(ofs.is_open());
        const auto ser_ref = serialize_checkpoint(ofs, kSavedIter, mrnf_src, params, nullptr, nullptr);
        ASSERT_TRUE(ser_ref.has_value()) << ser_ref.error().detail();
        ofs.flush();
        ASSERT_TRUE(ofs.good());
    }

    // Use a small 4 KiB chunk size to exercise cross-chunk writes and seekp backpatching.
    ChunkedOstreamBuf chunk_buf(4096u);
    std::ostream vec_os(&chunk_buf);
    const auto ser_vec = serialize_checkpoint(vec_os, kSavedIter, mrnf_src, params, nullptr, nullptr);
    ASSERT_TRUE(ser_vec.has_value()) << ser_vec.error().detail();
    vec_os.flush();
    ASSERT_TRUE(vec_os.good());
    ASSERT_FALSE(chunk_buf.oom());
    auto chunk_payload = chunk_buf.take_payload();
    EXPECT_GT(chunk_payload.chunks.size(), 1u);

    std::string write_err;
    ASSERT_TRUE(TrainingSession::writeSerializedCheckpointAtomic(
        vec_path, chunk_payload, write_err, /*release_chunks_as_written=*/true))
        << write_err;
    for (const auto& c : chunk_payload.chunks) {
        EXPECT_TRUE(c.empty());
    }
    auto vec_tmp_path = vec_path;
    vec_tmp_path += ".tmp";
    EXPECT_FALSE(std::filesystem::exists(vec_tmp_path));
    EXPECT_EQ(read_all(vec_path), read_all(ref_path));

    auto s_dst = make_splats();
    MRNF mrnf_dst(s_dst);
    param::TrainingParameters params_dst = params;
    mrnf_dst.initialize(params_dst.optimization);
    std::ifstream vec_is(vec_path, std::ios::binary);
    ASSERT_TRUE(vec_is.is_open());
    const auto vec_size = static_cast<std::uint64_t>(std::filesystem::file_size(vec_path));
    const auto loaded = load_checkpoint(vec_is, vec_size, mrnf_dst, params_dst, nullptr, nullptr, "vec_ckpt");
    ASSERT_TRUE(loaded.has_value()) << loaded.error();
    EXPECT_EQ(*loaded, kSavedIter);
    EXPECT_EQ(mrnf_dst.get_model().size(), 4);
    EXPECT_EQ(mrnf_dst.get_model().get_max_sh_degree(), 0);
}

TEST(RunArtifactsTest, LargeCudaTensorChunkedSerializationRoundTrip) {
    using namespace geosun::splat::core;

    int device_count = 0;
    if (cudaGetDeviceCount(&device_count) != cudaSuccess || device_count <= 0) {
        GTEST_SKIP() << "CUDA device required";
    }

    // 40 MiB (> 32 MiB streaming threshold) exercises multi-chunk D2H serialization across
    // contiguous, strided view, zero-stride expand, and non-default CUDA stream tensors.
    constexpr size_t kRows = 2048;
    constexpr size_t kCols = 5120; // 2048 * 5120 * 4 B = 40 MiB
    constexpr size_t kElems = kRows * kCols;
    Tensor host_src = Tensor::empty({kRows, kCols}, Device::CPU, DataType::Float32);
    auto* ptr = host_src.ptr<float>();
    for (size_t i = 0; i < kElems; ++i) {
        ptr[i] = static_cast<float>((i * 2654435761u) & 0xFFFFu) * 0.25f;
    }

    TempDirGuard tmp("chunked_tensor_ser");
    const auto verify_roundtrip = [&](const Tensor& dev_tensor,
                                      const Tensor& expected_host,
                                      const char* name) {
        const auto file_path = tmp.path / name;
        {
            std::ofstream ofs(file_path, std::ios::out | std::ios::binary | std::ios::trunc);
            ASSERT_TRUE(ofs.is_open());
            ofs << dev_tensor;
            ofs.flush();
            ASSERT_TRUE(ofs.good());
        }
        Tensor restored;
        {
            std::ifstream ifs(file_path, std::ios::in | std::ios::binary);
            ASSERT_TRUE(ifs.is_open());
            ifs >> restored;
            ASSERT_TRUE(ifs.good() || ifs.eof());
        }
        ASSERT_TRUE(restored.is_valid()) << name;
        EXPECT_EQ(restored.shape(), expected_host.shape()) << name;
        EXPECT_EQ(restored.dtype(), expected_host.dtype()) << name;
        const Tensor host_dst = restored.cpu().contiguous();
        ASSERT_EQ(host_dst.bytes(), expected_host.bytes()) << name;
        EXPECT_EQ(std::memcmp(host_dst.data_ptr(), expected_host.data_ptr(), expected_host.bytes()), 0) << name;
    };

    // 1. Dense contiguous CUDA tensor (> 32 MiB).
    const Tensor dev_src = host_src.to(Device::CUDA);
    verify_roundtrip(dev_src, host_src, "dense_contiguous.bin");

    // 2. Non-contiguous strided CUDA view (transpose > 32 MiB).
    const Tensor dev_transposed = dev_src.transpose(0, 1);
    ASSERT_FALSE(dev_transposed.is_contiguous());
    const Tensor host_transposed = host_src.transpose(0, 1).contiguous();
    verify_roundtrip(dev_transposed, host_transposed, "strided_transpose.bin");

    // 3. Zero-stride expanded CUDA view (> 32 MiB).
    Tensor host_row = Tensor::empty({1, kCols}, Device::CPU, DataType::Float32);
    auto* row_ptr = host_row.ptr<float>();
    for (size_t c = 0; c < kCols; ++c) {
        row_ptr[c] = static_cast<float>(c) * 0.5f + 1.0f;
    }
    const Tensor dev_expanded = host_row.to(Device::CUDA).expand(TensorShape({kRows, kCols}));
    ASSERT_TRUE(dev_expanded.has_zero_stride());
    const Tensor host_expanded = host_row.expand(TensorShape({kRows, kCols})).contiguous();
    verify_roundtrip(dev_expanded, host_expanded, "zero_stride_expand.bin");

    // 4. Async/deferred tensor produced on a non-default CUDA stream without explicit pre-sync.
    cudaStream_t async_stream = nullptr;
    ASSERT_EQ(cudaStreamCreateWithFlags(&async_stream, cudaStreamNonBlocking), cudaSuccess);
    Tensor dev_stream_expr;
    {
        const CUDAStreamGuard stream_guard(async_stream);
        dev_stream_expr = dev_src.mul(2.0f);
    }
    Tensor host_doubled = Tensor::empty({kRows, kCols}, Device::CPU, DataType::Float32);
    auto* doubled_ptr = host_doubled.ptr<float>();
    for (size_t i = 0; i < kElems; ++i) {
        doubled_ptr[i] = ptr[i] * 2.0f;
    }
    verify_roundtrip(dev_stream_expr, host_doubled, "non_default_stream_expr.bin");
    dev_stream_expr = Tensor();
    CudaMemoryPool::instance().release_stream(async_stream);
    ASSERT_EQ(cudaStreamDestroy(async_stream), cudaSuccess);
}

TEST(RunArtifactsTest, ChunkedOstreamBufSeekOverwriteCapacityAndProgressiveRelease) {
    using namespace geosun::splat::app;

    const TempDirGuard temp("chunked_buf_edge");
    const auto& root = temp.path;

    constexpr std::size_t kChunk = 16;

    // 1. Seek past EOF (zero-fill gap), cross-chunk overwrite, exact-boundary write, invalid seek.
    {
        ChunkedOstreamBuf buf(kChunk, /*estimated_total_bytes=*/0);
        std::ostream os(&buf);

        const std::string head = "ABCD";
        os.write(head.data(), static_cast<std::streamsize>(head.size()));
        ASSERT_TRUE(os.good());
        EXPECT_EQ(buf.size(), 4u);

        // Seek past current end across a chunk boundary -> gap [4, 20) must be zero-filled.
        os.seekp(20, std::ios::beg);
        ASSERT_TRUE(os.good());
        const std::string tail = "0123456789XY"; // [20, 32) -> exact 2-chunk boundary (32)
        os.write(tail.data(), static_cast<std::streamsize>(tail.size()));
        ASSERT_TRUE(os.good());
        EXPECT_EQ(buf.size(), 32u);

        // Overwrite spanning chunk 0 -> chunk 1 boundary [14, 22) without growing total_size_.
        os.seekp(14, std::ios::beg);
        ASSERT_TRUE(os.good());
        const std::string patch = "PPQQRRSS";
        os.write(patch.data(), static_cast<std::streamsize>(patch.size()));
        ASSERT_TRUE(os.good());
        EXPECT_EQ(buf.size(), 32u);

        // Negative seek from beginning must fail without corrupting payload.
        EXPECT_EQ(buf.pubseekoff(-1, std::ios::beg, std::ios::out), std::streambuf::pos_type(-1));
        EXPECT_EQ(buf.pubseekoff(-100, std::ios::cur, std::ios::out), std::streambuf::pos_type(-1));

        ChunkedCheckpointPayload payload = buf.take_payload();
        EXPECT_EQ(payload.size(), 32u);
        ASSERT_EQ(payload.chunks.size(), 2u);
        // Chunk idx > 0 reserves exact kChunk up front (no MSVC 1.5x overshoot).
        EXPECT_EQ(payload.chunks[1].capacity(), kChunk);

        std::string expected(32, '\0');
        expected.replace(0, head.size(), head);
        expected.replace(20, tail.size(), tail);
        expected.replace(14, patch.size(), patch);

        const auto dst = root / "chunked.bin";
        std::string err;
        ASSERT_TRUE(TrainingSession::writeSerializedCheckpointAtomic(
            dst, payload, err, /*release_chunks_as_written=*/true))
            << err;
        // Progressive release must zero out total_size and free every chunk.
        EXPECT_EQ(payload.size(), 0u);
        for (const auto& ch : payload.chunks) {
            EXPECT_TRUE(ch.empty());
        }

        std::ifstream ifs(dst, std::ios::binary);
        ASSERT_TRUE(ifs.is_open());
        const std::string actual((std::istreambuf_iterator<char>(ifs)),
                                 std::istreambuf_iterator<char>());
        EXPECT_EQ(actual, expected);
    }

    // 2. Underestimated multi-chunk stream must still reserve exact kChunk for chunks beyond estimate.
    {
        ChunkedOstreamBuf buf(kChunk, /*estimated_total_bytes=*/10);
        std::ostream os(&buf);
        const std::string data(kChunk * 3u + 5u, 'Z');
        for (std::size_t off = 0; off < data.size(); off += 3u) {
            const std::size_t step = std::min<std::size_t>(3u, data.size() - off);
            os.write(data.data() + off, static_cast<std::streamsize>(step));
        }
        ASSERT_TRUE(os.good());
        const auto payload = buf.take_payload();
        ASSERT_EQ(payload.chunks.size(), 4u);
        EXPECT_EQ(payload.size(), data.size());
        EXPECT_EQ(payload.chunks[1].capacity(), kChunk);
        EXPECT_EQ(payload.chunks[2].capacity(), kChunk);
        EXPECT_EQ(payload.chunks[3].capacity(), kChunk);
    }
}
