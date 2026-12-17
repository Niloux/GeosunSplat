# Native CUDA Multi-Metric Reconstruction Evaluator Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Implement 100% native C++23/CUDA evaluation metrics inside `GeosunSplat` — foreground alpha/hole ratios, `median_depth` geometric errors + normalized floater gap, NVIDIA LDR-FLIP (with Magma GUI heatmap), and a pure-CUDA SM80+ WMMA VGG-16 shared engine for LPIPS and DISTS — wired end-to-end into `DiffuseEvaluator`, `Trainer::evaluate()`, `--eval-only`, `eval_summary.json`, `ImageComparePanel`, and `TelemetryDock`, with zero Python runtime and zero new third-party DLLs.

**Architecture:** All new evaluation kernels live under `src/engine/eval/` and allocate transient buffers strictly from the caller's `PhaseArena` so training keeps zero persistent eval VRAM. LPIPS (`MaxPool2x2`) and DISTS (`L2Pool2d` 5×5 Hanning) share a single ~29.5 MB FP16 binary (`resources/weights/perceptual_vgg16_fp16.bin`, SHA-256 verified at startup via `src/base/sha256.{hpp,cpp}`) executed by a handwritten SM80+ FP16 WMMA NHWC `3×3` implicit-GEMM kernel. Shared dataset evaluation logic unifies `Trainer::evaluate()` and `--eval-only` `.gsckpt` PPISP interpolation.

**Tech Stack:** C++23, CUDA 20 (`nvcuda::wmma`, SM80/86/89/120), CMake/Ninja/MSVC x64, ImGui/ImPlot/D3D11 (GUI builds), GoogleTest/CTest (`geosunsplat_tests`). One-time developer weight export script (`tools/export_perceptual_weights.py`) uses PyTorch/torchvision + `lpips` + `DISTS_pytorch` + `flip_evaluator` offline only.

**Spec:** [docs/superpowers/specs/2026-12-17-native-eval-metrics-design.md](file:///c:/Users/youwu/Documents/GeosunSplat/docs/superpowers/specs/2026-12-17-native-eval-metrics-design.md)

## Global Constraints

- C++23 / CUDA 20, MSVC x64 + Ninja Release with `-DENABLE_COMPILER_CACHE=OFF` and `chcp 65001`; `/W4` zero new warnings across `windows-release`, `windows-headless`, `windows-delivery`, and `build-tests`.
- Target CUDA architectures: `GEOSUNSPLAT_CUDA_ARCH="80-virtual;86-real;89-real;120-real"`, `GSPLAT_MIN_SM=80`.
- Zero new runtime DLLs (`cublas`, `cublasLt`, `cudnn`, `nvinfer`, `onnxruntime`, `libtorch` strictly forbidden).
- `GSPLAT_DELIVERY_MODE=1` (`gs_train.exe`): never bundles `perceptual_vgg16_fp16.bin`, rejects `--eval-weights` in `cli_parser.cpp`, and preserves existing delivery `log::info` & `eval_summary.json` isolation unchanged.
- All transient FLIP and VGG-16 GPU workspace must come from `PhaseArena` (reset after eval); VGG-16 weights (~29.5 MB) upload lazily on first eval and release on `release_perceptual_gpu()`.
- Masked invalid regions (`Ignore`, excluded dynamic masks, `Sky` per metric rule) must be set `pred = gt` prior to spatial filtering/convolutions and excluded via mask-weighted spatial reductions.
- `perceptual_vgg16_fp16.bin` is ignored by Git (`resources/weights/*.bin` in `.gitignore`); `geosunsplat_tests` executes LPIPS/DISTS parity tests when the file is present and `GTEST_SKIP()`s only those parity tests when absent on a fresh checkout.

## Review Focus

- **Premultiplied `expected_depth` on clean semi-transparent surfaces:** `raster_forward.cu` writes `accum_depth = sum(w_i * tau_i)` without dividing by `alpha`; on a single clean surface at 10 m with `alpha = 0.6`, `depth_floater_gap_m` must divide by `alpha` and report `0.0 m`, never `4.0 m` (pinned in Task 2).
- **All-masked / zero-valid-pixel frames:** A frame with 100% `Ignore`/`Sky` or missing `depth_u16` must yield finite `0.0f` and `has_* = false`, never `NaN`/`Inf` or division by zero (pinned in Tasks 2, 3, 4).
- **Odd / non-multiple-of-16 / non-square dimensions & `> perceptual_max_side` downsampling:** Dimensions like `131×97`, `192×128`, and `2048×1536` must not read out-of-bounds in WMMA tiles, separable FLIP convolutions, or `L2Pool2d` reflection padding (pinned in Tasks 3 and 4).
- **Corrupt auto-probed weights vs. missing default weights vs. invalid explicit `--eval-weights`:** Corrupt SHA-256 or bad header must hard-fail at startup preflight (CLI) or refuse-to-load with error banner (GUI), while missing default auto-probed file skips LPIPS/DISTS cleanly (pinned in Tasks 4 and 5).
- **`--eval-only` `.gsckpt` parity and overwrite safety:** `--eval-only` on a `.gsckpt` with appearance state must match `Trainer::evaluate()` PPISP interpolation and write `eval_only_summary.json` rather than clobbering `eval_summary.json` when `-o` points to the training directory (pinned in Task 5).

---

## File Structure Overview

- **Base utilities:** `src/base/sha256.{hpp,cpp}` (pure C++ SHA-256 for weight verification).
- **One-time developer weight export:** `tools/export_perceptual_weights.py` (generates local `resources/weights/perceptual_vgg16_fp16.bin` + prints exact PyTorch/NVlabs golden test constants).
- **Eval kernels (`gsplat_train`):**
  - `src/engine/eval/eval_geom_alpha.{hpp,cu}` — foreground alpha/hole + `median_depth` errors + normalized floater gap.
  - `src/engine/eval/eval_flip.{hpp,cu}` — native CUDA LDR-FLIP (Andersson 2020) + masked `mean`/`p95` + Magma RGBA8 heatmap.
  - `src/engine/eval/eval_vgg_perceptual.{hpp,cu}` — weight resolver/preflight + SM80+ FP16 WMMA NHWC VGG-16 engine (LPIPS + DISTS).
  - `src/engine/eval/evaluator.{hpp,cu}` — unified `EvalOptions`, `EvalViewMetrics`, `EvalSummary`, `DiffuseEvaluator`, and shared `evaluate_dataset_views(...)`.
- **App / CLI / Trainer:** `src/engine/trainer.{hpp,cpp}`, `src/app/cli_parser.{hpp,cpp}`, `src/app/headless_runner.cpp`, `src/app/training_session.{hpp,cpp}`.
- **GUI:** `src/gui/cuda_renderer.{hpp,cpp}`, `src/gui/image_compare.{hpp,cpp}`, `src/gui/telemetry_dock.cpp`, `src/gui/sidebar_panel.cpp`.
- **Build / Packaging / Licenses:** `CMakeLists.txt`, `cmake/DeployRuntimeDeps.cmake`, `.gitignore`, `THIRD_PARTY_LICENSES.md`.
- **Tests:** `tests/test_base_io.cpp`, `tests/test_train.cpp`, `tests/test_app_cli.cpp`.

---

### Task 1: Pure C++ SHA-256 Utility & One-Time Weight Export / Golden Reference Tool

**Files:**
- Create: `src/base/sha256.hpp`
- Create: `src/base/sha256.cpp`
- Create: `tools/export_perceptual_weights.py`
- Modify: `CMakeLists.txt` (add `src/base/sha256.cpp` to `gsplat_base`)
- Modify: `.gitignore` (add `resources/weights/*.bin`)
- Test: `tests/test_base_io.cpp`

**Interfaces:**
- Produces (`src/base/sha256.hpp`):
  - `struct Sha256Digest { std::array<uint8_t, 32> bytes{}; bool operator==(const Sha256Digest&) const = default; };`
  - `class Sha256Hasher { public: void update(const void* data, size_t len) noexcept; Sha256Digest finalize() noexcept; };`
  - `Sha256Digest sha256_bytes(const void* data, size_t len) noexcept;`
  - `std::string sha256_hex(const Sha256Digest& digest);`
- Produces (`resources/weights/perceptual_vgg16_fp16.bin`, local gitignored artifact):
  - Binary format `GSPRCP01` v1: 64-byte header (`char magic[8]`, `uint32_t version`, `uint32_t flags`, `uint64_t payload_bytes`, `uint8_t sha256[32]`, `uint8_t reserved[12]`) where `flags & 1u` signals whether LPIPS & DISTS share exact Stage 1 input normalization (`0` = separate Stage 1 `shift/scale` vs ImageNet `mean/std`, `1` = shared). Followed by:
    - 13 VGG-16 conv layers in order (`conv1_1`..`conv5_3`): `weight_fp16` stored in WMMA-ready `[9 * Cin, Cout]` row-major layout for layers 1..12 and `[Cout, 3, 3, 3]` for layer 0 (`Cin=3, Cout=64`), plus `bias_fp32[Cout]`.
    - LPIPS head: `float lpips_shift[3]`, `float lpips_scale[3]`, `float lpips_lin[1472]` (`64+128+256+512+512`).
    - DISTS head: `float dists_mean[3]`, `float dists_std[3]`, `float dists_alpha[1475]`, `float dists_beta[1475]` (pre-normalized so `sum(alpha + beta) == 1.0`).

- [ ] **Step 1: Write failing SHA-256 unit tests in `tests/test_base_io.cpp`**
  - Add `TEST(Sha256Test, NistStandardVectors)` verifying:
    - `sha256_hex(sha256_bytes("", 0)) == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"`
    - `sha256_hex(sha256_bytes("abc", 3)) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"`
    - Streaming `Sha256Hasher` fed in chunks (1, 7, 63, 64, 129 bytes) over a 1024-byte pattern equals single-shot `sha256_bytes`.

- [ ] **Step 2: Run build to confirm failure**
  - Run `cmake --build build-tests --target geosunsplat_tests`
  - Expected: FAIL (`sha256.hpp` not found).

- [ ] **Step 3: Implement `src/base/sha256.{hpp,cpp}` and register in `CMakeLists.txt`**
  - Implement standard FIPS 180-4 SHA-256 in pure C++23 with zero external library dependencies; add `src/base/sha256.cpp` to `gsplat_base` in `CMakeLists.txt`.

- [ ] **Step 4: Build and run `Sha256Test`**
  - Run `cmake --build build-tests --target geosunsplat_tests` and `build-tests\tests\geosunsplat_tests.exe --gtest_filter=Sha256Test.*`
  - Expected: PASS, `/W4` zero warnings.

- [ ] **Step 5: Implement `tools/export_perceptual_weights.py` and add `resources/weights/*.bin` to `.gitignore`**
  - Script exports `resources/weights/perceptual_vgg16_fp16.bin` with the exact `GSPRCP01` v1 header + SHA-256 digest using `torchvision.models.vgg16(weights=VGG16_Weights.IMAGENET1K_V1)`, `lpips.LPIPS(net='vgg')`, and `DISTS_pytorch.DISTS()`.
  - Also evaluates 3 deterministic synthetic image pairs (generated identically by simple closed-form math replicable in C++ tests: Pair A `128×128` smooth color gradient vs shifted+blurred+noisy copy; Pair B `192×128` multi-frequency checkerboard+blocks vs degraded copy; Pair C `131×97` odd-dimension color patches vs degraded copy) against official `flip_evaluator` (`ppd=67.0179`), `lpips(net='vgg')`, and `DISTS_pytorch` (full resolution, no 256 resize), printing the exact reference `flip_mean`, `flip_p95`, `lpips`, `dists`, and whether LPIPS vs ImageNet normalization differs by `< 5e-4`.
  - Run the script once using an ephemeral scratch directory (using `GeosunPre/.cache/model-prepare/venv` Python + `uv pip install --target` in conversation scratch dir so `GeosunPre` stays untouched) to produce local `resources/weights/perceptual_vgg16_fp16.bin` and capture the exact golden reference numbers for Tasks 3 and 4.

- [ ] **Step 6: Commit**
  - Commit `src/base/sha256.{hpp,cpp}`, `CMakeLists.txt`, `.gitignore`, `tools/export_perceptual_weights.py`, `tests/test_base_io.cpp`.

---

### Task 2: Native CUDA Geometry Depth & Foreground Alpha/Hole Evaluator (`eval_geom_alpha`)

**Files:**
- Create: `src/engine/eval/eval_geom_alpha.hpp`
- Create: `src/engine/eval/eval_geom_alpha.cu`
- Modify: `CMakeLists.txt` (add `src/engine/eval/eval_geom_alpha.cu` to `gsplat_train`)
- Test: `tests/test_train.cpp`

**Interfaces:**
- Produces (`src/engine/eval/eval_geom_alpha.hpp`):
  ```cpp
  struct GeomAlphaMetrics {
    float alpha_mean = 0.0f;
    float hole_ratio_95 = 0.0f;
    float hole_ratio_50 = 0.0f;
    bool has_alpha = false;

    float depth_mae_m = 0.0f;
    float depth_absrel = 0.0f;
    float depth_rmse_m = 0.0f;
    float depth_floater_gap_m = 0.0f;
    uint64_t depth_valid_pixels = 0;
    bool has_depth = false;
  };

  GeomAlphaMetrics compute_geom_alpha_metrics(
      int width, int height,
      const float* alpha_hw,
      const float* expected_depth_hw,
      const float* median_depth_hw,
      const uint8_t* mask_band,
      bool use_mask,
      int sup_w, int sup_h,
      const uint16_t* depth_u16,
      float depth_min_m, float depth_max_m,
      GpuBuffer<double>& accum_buf,
      cudaStream_t stream = nullptr);
  ```

- [ ] **Step 1: Write failing unit tests in `tests/test_train.cpp`**
  - `TEST(GeomAlphaMetricsTest, AnalyticalHolesDepthAndFloaterGap)`:
    - 16×16 synthetic grid with `Solid` interior, `Sky` & `Ignore` & `Transition` borders, known holes (`alpha = 0.25` and `alpha = 0.80`), clean semi-transparent pixels (`alpha = 0.60`, `median_depth = 10.0f`, `expected_depth = 6.0f` = `0.60 * 10.0f` -> asserts `depth_floater_gap_m` contribution is `0.0`), floater pixels (`alpha = 0.90`, `median_depth = 10.0f`, `expected_depth = 0.90 * 7.0f` -> `|7.0 - 10.0| = 3.0 m`), and a depth-jump edge row that must be excluded by `is_boundary_deadzone`.
    - Assert `has_alpha == true`, `has_depth == true`, and `alpha_mean`, `hole_ratio_95`, `hole_ratio_50`, `depth_mae_m`, `depth_absrel`, `depth_rmse_m`, `depth_floater_gap_m`, `depth_valid_pixels` match exact closed-form values within `1e-4`.
  - `TEST(GeomAlphaMetricsTest, NonMatchingSupervisionResolutionAndAllMasked)`:
    - Verify `sup_w = width / 2, sup_h = height / 2` bilinear edge-aware decoding matches analytical depth.
    - Verify 100% `Sky`/`Ignore` mask yields `has_alpha == false`, `has_depth == false`, all floats finite `0.0f`.
    - Verify `depth_u16 == nullptr` yields `has_alpha == true`, `has_depth == false`.

- [ ] **Step 2: Run build to confirm failure**
  - Run `cmake --build build-tests --target geosunsplat_tests`
  - Expected: FAIL (`eval_geom_alpha.hpp` not found).

- [ ] **Step 3: Implement `src/engine/eval/eval_geom_alpha.{hpp,cu}` and add to `CMakeLists.txt`**
  - Single fused CUDA kernel (`eval_geom_alpha_kernel`) using block reduction into 9 `double` accumulators (`alpha_sum`, `hole95_cnt`, `hole50_cnt`, `solid_cnt`, `mae_sum`, `absrel_sum`, `sqerr_sum`, `floater_sum`, `depth_cnt`).
  - Exact matching helpers for `decode_depth_u16`, `sample_depth_bilinear_edge_aware`, and `is_boundary_deadzone` from `src/engine/losses/geometry_losses.cu`.
  - Foreground alpha stats filter `MaskBand::Solid` when `use_mask && mask_band`; depth stats require `Solid` (when masked), valid GT depth, `!is_boundary_deadzone`, `median_depth > 0`, and `alpha >= 0.50`, computing `floater_gap = fabsf(expected_depth / alpha - median_depth)` when `expected_depth > 0`.

- [ ] **Step 4: Build and run `GeomAlphaMetricsTest`**
  - Run `cmake --build build-tests --target geosunsplat_tests` and `build-tests\tests\geosunsplat_tests.exe --gtest_filter=GeomAlphaMetricsTest.*`
  - Expected: PASS, `/W4` zero warnings.

- [ ] **Step 5: Commit**
  - Commit `src/engine/eval/eval_geom_alpha.{hpp,cu}`, `CMakeLists.txt`, `tests/test_train.cpp`.

---

### Task 3: Native CUDA LDR-FLIP Evaluator & Magma Heatmap (`eval_flip`)

**Files:**
- Create: `src/engine/eval/eval_flip.hpp`
- Create: `src/engine/eval/eval_flip.cu`
- Modify: `CMakeLists.txt` (add `src/engine/eval/eval_flip.cu` to `gsplat_train`)
- Test: `tests/test_train.cpp`

**Interfaces:**
- Produces (`src/engine/eval/eval_flip.hpp`):
  ```cpp
  constexpr float kDefaultFlipPpd = 67.0179f;

  struct FlipMetrics {
    float flip_mean = 0.0f;
    float flip_p95 = 0.0f;
    uint64_t valid_pixels = 0;
    bool has_flip = false;
  };

  FlipMetrics compute_ldr_flip(
      int width, int height,
      const float* pred_rgb_chw,
      const float* gt_rgb_chw,
      const uint8_t* mask_band,
      bool use_mask,
      float ppd,
      PhaseArena& arena,
      cudaStream_t stream = nullptr,
      uchar4* out_magma_rgba8 = nullptr,
      int mask_show_mode = 1);
  ```

- [ ] **Step 1: Write failing LDR-FLIP unit tests in `tests/test_train.cpp`**
  - `TEST(FlipMetricsTest, ZeroOnIdenticalAndMonotonicUnderDegradation)`:
    - Identical image -> `has_flip == true`, `flip_mean == 0.0f`, `flip_p95 == 0.0f`.
    - Increasing additive perturbation / box blur -> strictly increasing `flip_mean` and `flip_p95`.
  - `TEST(FlipMetricsTest, MaskIsolationAndAllMaskedAndMagmaOutput)`:
    - Corrupting `Ignore`/`Sky` region with bright magenta when `use_mask=true` leaves `flip_mean` and `flip_p95` strictly identical (diff `< 1e-6`) to uncorrupted masked run.
    - 100% `Ignore` mask -> `has_flip == false`, `flip_mean == 0.0f`, `flip_p95 == 0.0f`.
    - Non-null `out_magma_rgba8` writes valid opaque RGBA8 Magma pixels (`a == 255`) and respects `mask_show_mode` (`0=Dim`, `1=Unmarked`, `2=Hide`).
  - `TEST(FlipMetricsTest, OfficialNvidiaFlipReferenceParity)`:
    - Reconstruct the 3 deterministic synthetic pairs from Task 1 (`128×128`, `192×128`, `131×97`) and assert `|flip_mean - ref_mean| < 1e-3f` and `|flip_p95 - ref_p95| < 3e-3f` at `ppd = kDefaultFlipPpd`.

- [ ] **Step 2: Run build to confirm failure**
  - Run `cmake --build build-tests --target geosunsplat_tests`
  - Expected: FAIL (`eval_flip.hpp` not found).

- [ ] **Step 3: Implement `src/engine/eval/eval_flip.{hpp,cu}` and add to `CMakeLists.txt`**
  - Implement Andersson et al. (HPG 2020) / `NVlabs/flip` LDR-FLIP directly on GPU:
    - Host precomputes separable 1D CSF Gaussian kernels (`Y` 1-Gaussian, `Cx` & `Cz` 2-Gaussian sums with corrected `b21 = 1e-5`) and 1st/2nd Gaussian derivative feature kernels (`w = 0.082`, `std = 0.5 * w * ppd`) into small constant/arena buffers.
    - All image-sized intermediates (`YCxCz` ref/test, separable scratch, feature responses) allocated from `arena` (caller or internal `arena.reset()` managed cleanly without disturbing caller-owned `GpuBuffer`s).
    - Mask enforcement: for excluded pixels (`use_mask && mask_band && b != Transition && b != Solid`), set `test_rgb = ref_rgb` before `sRGB -> linRGB -> XYZ -> YCxCz`.
    - Compute Hunt-adjusted `HyAB` (`q_c = 0.7`, `c_max = 203`), feature diff (`q_f = 0.5`), combined `FLIP = powf(dE_c, 1.0f - dE_f)` clamped `[0, 1]`.
    - Single finalize kernel accumulates masked `double` sum + `valid_count`, increments a 1024-bin `uint32_t` GPU histogram for exact `flip_p95`, and optionally renders 256-entry Magma LUT `uchar4` with `mask_show_mode`.

- [ ] **Step 4: Build and run `FlipMetricsTest`**
  - Run `cmake --build build-tests --target geosunsplat_tests` and `build-tests\tests\geosunsplat_tests.exe --gtest_filter=FlipMetricsTest.*`
  - Expected: PASS (including official `NVlabs/flip` golden parity `< 1e-3`), `/W4` zero warnings.

- [ ] **Step 5: Commit**
  - Commit `src/engine/eval/eval_flip.{hpp,cu}`, `CMakeLists.txt`, `tests/test_train.cpp`.

---

### Task 4: Pure-CUDA SM80+ WMMA VGG-16 Shared Engine (`eval_vgg_perceptual`) + Packaging Rules

**Files:**
- Create: `src/engine/eval/eval_vgg_perceptual.hpp`
- Create: `src/engine/eval/eval_vgg_perceptual.cu`
- Modify: `CMakeLists.txt` (add `src/engine/eval/eval_vgg_perceptual.cu` to `gsplat_train`, add `GSPLAT_DEPLOY_EVAL_WEIGHTS` option)
- Modify: `cmake/DeployRuntimeDeps.cmake` (deploy/install `resources/weights/perceptual_vgg16_fp16.bin` to `assets/weights/` when `GSPLAT_DEPLOY_EVAL_WEIGHTS` is `ON` and `NOT GSPLAT_DELIVERY_MODE`)
- Modify: `THIRD_PARTY_LICENSES.md` (add NVlabs FLIP BSD-3-Clause, LPIPS BSD-2-Clause, DISTS MIT, VGG-16 CC-BY 4.0)
- Test: `tests/test_train.cpp`

**Interfaces:**
- Produces (`src/engine/eval/eval_vgg_perceptual.hpp`):
  ```cpp
  constexpr int kDefaultPerceptualMaxSide = 1536;

  struct PerceptualMetrics {
    float lpips = 0.0f;
    float dists = 0.0f;
    bool has_perceptual = false;
  };

  struct PerceptualWeightResolution {
    std::filesystem::path path;
    bool explicit_source = false;  // true if from CLI --eval-weights or GSPLAT_EVAL_WEIGHTS
    bool found = false;
  };

  PerceptualWeightResolution resolve_perceptual_weights_path(
      const std::filesystem::path& cli_override = {});

  class VggPerceptualEvaluator {
   public:
    VggPerceptualEvaluator() = default;
    ~VggPerceptualEvaluator();
    VggPerceptualEvaluator(const VggPerceptualEvaluator&) = delete;
    VggPerceptualEvaluator& operator=(const VggPerceptualEvaluator&) = delete;

    // Host-only validation: magic, version, byte length, and full SHA-256 digest.
    Status preflight(const std::filesystem::path& weights_path);
    bool is_preflighted() const noexcept;
    const std::filesystem::path& weights_path() const noexcept;

    // Lazily uploads validated weights to GPU; release_gpu() frees all GPU weight buffers.
    Status ensure_loaded_gpu(cudaStream_t stream = nullptr);
    void release_gpu() noexcept;

    Result<PerceptualMetrics> evaluate(
        int width, int height,
        const float* pred_rgb_chw,
        const float* gt_rgb_chw,
        const uint8_t* mask_band,
        bool use_mask,
        int max_side,
        PhaseArena& arena,
        cudaStream_t stream = nullptr);
  };
  ```

- [ ] **Step 1: Write failing unit tests in `tests/test_train.cpp`**
  - `TEST(VggPerceptualTest, PreflightRejectsCorruptAndMissingFiles)`:
    - Craft a minimal temporary file with valid `GSPRCP01` header + wrong byte length -> `preflight()` returns Error.
    - Craft a temporary file with bad magic -> `preflight()` returns Error.
    - If local `resources/weights/perceptual_vgg16_fp16.bin` exists, copy to temp file, flip 1 byte in payload -> `preflight()` returns SHA-256 mismatch Error (also test with synthetic payload + matching header size where 1 byte is flipped so this test runs even without the 29.5 MB file!).
    - `resolve_perceptual_weights_path("nonexistent_explicit.bin")` returns `explicit_source == true, found == false`.
  - `TEST(VggPerceptualTest, ParityMaskingOddSizesAndDownsample)`:
    - Locate `perceptual_vgg16_fp16.bin` via `resolve_perceptual_weights_path()`; if `!found`, `GTEST_SKIP() << "perceptual_vgg16_fp16.bin not present"`.
    - `preflight()` succeeds; `evaluate(x, x)` yields `lpips < 1e-5f` and `dists < 1e-5f`.
    - Monotonicity: larger blur/noise increases both `lpips` and `dists`.
    - Mask isolation: corrupting `Ignore` pixels with `use_mask=true` keeps `lpips` & `dists` identical (`< 1e-4` diff).
    - All-masked image (`100% Ignore`) -> `has_perceptual == false`, finite `0.0f`.
    - PyTorch golden reference parity on Task 1's 3 synthetic pairs (`128×128`, `192×128`, `131×97`): assert `|lpips - ref_lpips| < 2e-3f` and `|dists - ref_dists| < 2e-3f`.
    - Downsample path (`width = 2048, height = 1536, max_side = 512`): executes cleanly without OOM/error and yields finite scores in `[0, 1]`.
    - Call `release_gpu()`, verify subsequent `evaluate()` reloads cleanly.

- [ ] **Step 2: Run build to confirm failure**
  - Run `cmake --build build-tests --target geosunsplat_tests`
  - Expected: FAIL (`eval_vgg_perceptual.hpp` not found).

- [ ] **Step 3: Implement `src/engine/eval/eval_vgg_perceptual.{hpp,cu}` and CMake/license updates**
  - Implement `resolve_perceptual_weights_path()` checking: (1) `cli_override`, (2) `env_value("GSPLAT_EVAL_WEIGHTS")` (non-delivery only), (3) `executable_dir() / "assets/weights/perceptual_vgg16_fp16.bin"`, (4) `executable_dir() / "../resources/weights/perceptual_vgg16_fp16.bin"`, (5) `executable_dir() / "../../resources/weights/perceptual_vgg16_fp16.bin"` (covers `build-tests/tests/geosunsplat_tests.exe`).
  - Implement `preflight()` reading header + streaming SHA-256 over exact payload byte count, storing validated path.
  - Implement CUDA kernels:
    - Optional area/bilinear GPU downsampler for RGB + `valid_mask` when `max(W, H) > max_side` (even target dims), plus `pred = valid ? pred : gt` masking and ImageNet / LPIPS input normalization to NHWC FP16.
    - `conv3x3_rgb_to_c64_kernel` (direct FP32 accum -> FP16 NHWC, `Cin=3 -> Cout=64`).
    - `conv3x3_wmma_nhwc_kernel` (SM80+ `nvcuda::wmma` `16×16×16` FP16->FP32 implicit GEMM over `K = 9 * Cin`, FP32 bias + ReLU -> FP16 NHWC for all 12 layers `Cin, Cout ∈ {64, 128, 256, 512}`).
    - `maxpool2x2_nhwc_kernel` (LPIPS) and `l2pool5x5_hanning_nhwc_kernel` (separable 5-tap Hanning `[0.25, 0.75, 1.0, 0.75, 0.25] / 3.0` on `x^2` with reflection padding, stride 2, `sqrt(max(v, 0) + 1e-12)`, DISTS).
    - `mask_avgpool2x2_kernel` propagating spatial mask weights `m_s`.
    - `lpips_stage_reduce_kernel` (per-pixel channel L2 norm, weighted squared diff, masked `double` reduction) and `dists_stage_reduce_kernel` (per-channel masked `double` mean/var/cov -> `S1`, `S2`, weighted by pre-normalized `alpha`, `beta`).
    - Lockstep stage-by-stage execution using `PhaseArena` scratch buffers (reusing Stage 1 when `flags & 1u`, or running separate Stage 1 normalization when `flags == 0` for strict parity).
  - Update `CMakeLists.txt`, `cmake/DeployRuntimeDeps.cmake` (deploy weights to app + test target dirs when `GSPLAT_DEPLOY_EVAL_WEIGHTS` is `ON` and `NOT GSPLAT_DELIVERY_MODE`), and `THIRD_PARTY_LICENSES.md`.

- [ ] **Step 4: Build and run `VggPerceptualTest`**
  - Run `cmake --build build-tests --target geosunsplat_tests` and `build-tests\tests\geosunsplat_tests.exe --gtest_filter=VggPerceptualTest.*`
  - Expected: ALL tests PASS (not skipped, since local `.bin` is deployed), PyTorch parity `< 2e-3`, `/W4` zero warnings.

- [ ] **Step 5: Commit**
  - Commit `src/engine/eval/eval_vgg_perceptual.{hpp,cu}`, `CMakeLists.txt`, `cmake/DeployRuntimeDeps.cmake`, `THIRD_PARTY_LICENSES.md`, `tests/test_train.cpp`.

---

### Task 5: Unified `DiffuseEvaluator`, `Trainer::evaluate()`, `--eval-only`, CLI & JSON Reporting

**Files:**
- Modify: `src/engine/eval/evaluator.hpp`
- Modify: `src/engine/eval/evaluator.cu`
- Modify: `src/engine/trainer.hpp`
- Modify: `src/engine/trainer.cpp`
- Modify: `src/app/cli_parser.hpp`
- Modify: `src/app/cli_parser.cpp`
- Modify: `src/app/headless_runner.cpp`
- Test: `tests/test_train.cpp`, `tests/test_app_cli.cpp`

**Interfaces:**
- Produces (`src/engine/eval/evaluator.hpp`):
  - `struct EvalOptions { bool compute_geom_alpha = true; bool compute_flip = true; bool compute_perceptual = true; float flip_ppd = kDefaultFlipPpd; int perceptual_max_side = kDefaultPerceptualMaxSide; };`
  - Extended `EvalViewMetrics` & `EvalSummary` containing all spec fields (`flip_mean`, `flip_p95`, `lpips`, `dists`, `alpha_mean`, `hole_ratio_95`, `hole_ratio_50`, `depth_mae_m`, `depth_absrel`, `depth_rmse_m`, `depth_floater_gap_m`, `depth_valid_pixels`, `has_*`, `num_*_views`, `mean_full_flip`, `mean_full_lpips`, `mean_full_dists`, `flip_ppd`, `perceptual_max_side`).
  - `DiffuseEvaluator::preflight_perceptual_weights(const std::filesystem::path& cli_override, bool delivery_mode, std::string& out_warning)` returning `Status` (errors on explicit missing/invalid or corrupt auto-probed file; succeeds with warning/silent skip on missing default).
  - `DiffuseEvaluator::release_perceptual_gpu() noexcept`.
  - Shared dataset helper `evaluate_dataset_views(DiffuseEvaluator& evaluator, FramePrefetcher& prefetcher, const std::vector<CameraFrameMeta>& frames, const std::vector<uint32_t>& eval_indices, const std::vector<uint32_t>& train_indices, const GaussianModel& model, const SkyboxSH* skybox, bool use_mask, bool use_exposure_correction, const std::vector<float>& exp_ev, const std::vector<float>& col_off, float sb_min_beta, const EvalOptions& opts, PhaseArena& arena, cudaStream_t stream)` returning `Result<EvalSummary>`.
- Produces (`src/app/cli_parser.hpp`):
  - `ParsedCli::eval_weights_path` populated by `--eval-weights <path>` (rejected in `GSPLAT_DELIVERY_MODE`).

- [ ] **Step 1: Write failing tests in `tests/test_app_cli.cpp` and `tests/test_train.cpp`**
  - In `tests/test_app_cli.cpp`:
    - Test `--eval-weights path/to/w.bin` parses into `cli.eval_weights_path` in non-delivery builds and returns an error in `#ifdef GSPLAT_DELIVERY_MODE` builds.
  - In `tests/test_train.cpp`:
    - Test `DiffuseEvaluator::evaluate_view()` populates `has_alpha`, `has_flip`, and (when weights preflighted) `has_perceptual`, while `EvalOptions{.compute_geom_alpha = false}` skips geom/alpha cleanly.
    - Test `evaluate_dataset_views()` with synthetic `exp_ev`/`col_off` produces identical `EvalSummary` whether invoked via `Trainer::evaluate()` or standalone checkpoint-style call (`--eval-only` path), and verify helper writing `eval_only_summary.json` leaves an existing `eval_summary.json` untouched.

- [ ] **Step 2: Run build to confirm failure**
  - Run `cmake --build build-tests --target geosunsplat_tests`
  - Expected: FAIL (missing `EvalOptions` / `eval_weights_path` / `evaluate_dataset_views`).

- [ ] **Step 3: Implement unified evaluation, CLI flag, startup preflight, and logging/JSON**
  - Update `evaluator.{hpp,cu}`:
    - Render `expected_depth` & `median_depth` when `opts.compute_geom_alpha` is true.
    - Run `compute_geom_alpha_metrics` right after rasterization, then reset `arena` and run `compute_ldr_flip` and `VggPerceptualEvaluator::evaluate` on `corrected_rgb_` (if PPISP override active) or `render_rgb_`.
    - Implement `evaluate_dataset_views(...)` performing PPISP neighbor interpolation + primary Diffuse pass + secondary `Full(SB)` pass (`compute_geom_alpha = false`) when `model.num_sb_lobes > 0`.
  - Update `Trainer::evaluate()` in `src/engine/trainer.cpp` to delegate to `evaluate_dataset_views(...)` and call `evaluator_.release_perceptual_gpu()` before returning; add `Trainer::preflight_eval_weights(...)` forwarding to `evaluator_`.
  - Update `src/app/cli_parser.{hpp,cpp}` to parse `--eval-weights <path>` (rejected under `#ifdef GSPLAT_DELIVERY_MODE`) and document it in `--help`.
  - Update `src/app/headless_runner.cpp`:
    - Call startup preflight before training begins (when `cli.enable_eval`) and at the start of `run_headless_eval_only` — fail fast on explicit invalid or corrupt auto-probed weights.
    - Format two-line eval logs (Line 1: photometric + FLIP/LPIPS/DISTS; Line 2: alpha/holes + depth/floater gap).
    - Expand `eval_summary.json` (kept inside `#ifndef GSPLAT_DELIVERY_MODE`) with all new summary scalars, view counts, `flip_ppd`, `perceptual_max_side`, `perceptual_available`, and `per_view` array.
    - Update `run_headless_eval_only()` to call `evaluate_dataset_views()` using `ckpt->appearance.exposure_ev`/`color_offset` when `.gsckpt` has appearance state, and write `eval_only_summary.json` when `cli.output_path` is non-empty.

- [ ] **Step 4: Build and run `geosunsplat_tests`**
  - Run `cmake --build build-tests --target geosunsplat_tests` and `ctest --test-dir build-tests --output-on-failure`
  - Expected: ALL tests PASS, `/W4` zero warnings.

- [ ] **Step 5: Commit**
  - Commit evaluator, trainer, cli_parser, headless_runner, and test changes.

---

### Task 6: GUI Integration (`TrainingSession`, `ImageComparePanel`, `CudaViewportRenderer`, `TelemetryDock`)

**Files:**
- Modify: `src/app/training_session.hpp`
- Modify: `src/app/training_session.cpp`
- Modify: `src/gui/cuda_renderer.hpp`
- Modify: `src/gui/cuda_renderer.cpp`
- Modify: `src/gui/image_compare.hpp`
- Modify: `src/gui/image_compare.cpp`
- Modify: `src/gui/telemetry_dock.cpp`
- Modify: `src/gui/sidebar_panel.cpp`

**Interfaces:**
- Consumes: `compute_ldr_flip(..., uchar4* out_magma_rgba8, int mask_show_mode)` (Task 3), `EvalSummary` / `Trainer::preflight_eval_weights` (Task 5).
- Produces:
  - `CompareCapture`: adds `float flip_mean = 0.0f`, `float flip_p95 = 0.0f`, `bool has_flip = false`.
  - `CudaViewportRenderer`: owns a lightweight `PhaseArena flip_arena_` (released on `shutdown()`/`reset()`); `recomputeErrorHeatmap(..., bool use_flip, ...)` and `reapplyMaskOverlay(..., bool use_flip, ...)` dispatch `compute_ldr_flip` (Magma RGBA8) when `use_flip` is true or existing L1 heatmap when false.
  - `EvalResultSummary` & `EvalHistoryPoint`: add `flip_mean`, `flip_p95`, `lpips`, `dists`, `depth_mae_m`, `hole_ratio_95`, and `has_flip`, `has_perceptual`, `has_depth`, `has_alpha`.

- [ ] **Step 1: Wire `TrainingSession` preflight and expanded eval structs**
  - In `TrainingSession::startTraining` / trainer setup, invoke `trainer_->preflight_eval_weights({}, false, warn)`: on corrupt auto-probed weights log `log::error` and surface toast/warning without crashing GUI, refusing to load corrupt weights (`has_perceptual = false`).
  - Populate all new fields in `last_eval_` and `pending_eval_points_` at both periodic (5k) and final eval points, and log the two-line summary.

- [ ] **Step 2: Wire `CudaViewportRenderer` and `ImageComparePanel` FLIP error map mode**
  - Add `enum class ErrorMapMode : int { L1 = 0, Flip = 1 };` to `ImageComparePanel` with compact `[L1 | FLIP]` segmented buttons next to the Error toggle in `drawToolbar()`.
  - When `error_mode_ == ErrorMapMode::Flip`, hide the L1 `error_gain_` slider, call `recomputeErrorHeatmap(..., /*use_flip=*/true, ...)`, show caption `误差热图 (FLIP 0.xxx · p95 0.xxx)`, and render a Magma `[0.00 -> 1.00]` colorbar legend.
  - Ensure `flip_arena_.release()` is called on renderer shutdown/reset so zero GPU memory leaks.

- [ ] **Step 3: Wire `TelemetryDock` metric switcher & rich tooltips (plus `SidebarPanel` hover tooltip)**
  - In `TelemetryDock` Chart 2:
    - Header displays `PSNR` + `LPIPS` + `DISTS` + `FLIP` (omitting unavailable metrics cleanly).
    - Add small chips to switch plotted trend curve between `PSNR` / `LPIPS` / `DISTS` / `FLIP` (default `PSNR`).
    - Hover tooltip shows full metrics (`PSNR`, `SSIM`, `L1`, `FLIP (p95)`, `LPIPS`, `DISTS`, `Depth MAE`, `Hole<95%`).
  - In `SidebarPanel`: keep `Eval PSNR` KPI tile compact; add hover tooltip listing `SSIM / FLIP / LPIPS / DISTS / Depth MAE / Hole<95%`.

- [ ] **Step 4: Build `windows-release` (GUI + Headless) and verify zero warnings**
  - Run `scripts\build-windows-release.cmd` (or `cmake --build build-windows-release --target GeosunSplat`)
  - Expected: Clean build, `/W4` zero new warnings, `build-windows-release\assets\weights\perceptual_vgg16_fp16.bin` deployed alongside `GeosunSplat.exe`.

- [ ] **Step 5: Commit**
  - Commit GUI & `TrainingSession` changes.

---

### Task 7: Full Build Matrix, CTest, Delivery Isolation & End-to-End Verification

**Files:**
- Verify only (fix any issue discovered during full verification).

- [ ] **Step 1: Rebuild and run full `build-tests` CTest suite**
  - Run:
    ```powershell
    cmake --preset windows-headless -B build-tests -DGSPLAT_BUILD_TESTS=ON
    cmake --build build-tests --target geosunsplat_tests
    ctest --test-dir build-tests --output-on-failure
    ```
  - Verify `VggPerceptualTest.ParityMaskingOddSizesAndDownsample` **RAN AND PASSED** (confirm NOT skipped in output!).

- [ ] **Step 2: Build `windows-headless`, `windows-release`, and `windows-delivery`**
  - Build all three presets cleanly with zero new `/W4` warnings:
    ```powershell
    cmake --preset windows-headless; cmake --build build-windows-headless --target GeosunSplat
    cmake --preset windows-release; cmake --build build-windows-release --target GeosunSplat
    cmake --preset windows-delivery; cmake --build build-windows-delivery --target GeosunSplat
    ```

- [ ] **Step 3: Verify `windows-delivery` (`gs_train.exe`) footprint and CLI gate**
  - Confirm `build-windows-delivery\assets\weights\perceptual_vgg16_fp16.bin` does **NOT** exist.
  - Confirm `build-windows-delivery\*.dll` contains **ZERO** new DLLs (`cublas*`, `cudnn*`, `nvinfer*`, `onnxruntime*` absent).
  - Run `build-windows-delivery\gs_train.exe --headless --eval-weights foo.bin` and verify non-zero exit with explicit rejection message.
  - Run `build-windows-headless\GeosunSplat.exe --headless --help` and verify `--eval-weights` appears cleanly.
  - Run `build-windows-release\GeosunSplat.exe --version` and `build-windows-delivery\gs_train.exe --version`.

- [ ] **Step 4: Final git status & diff audit**
  - Verify `git -C c:\Users\youwu\Documents\GeosunSplat status` shows `resources/weights/perceptual_vgg16_fp16.bin` is ignored (not untracked), working tree clean except intended commits.
