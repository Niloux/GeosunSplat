# Agent Guide (`GeosunSplat`)

Copyright (c) 2026 Geosun. All rights reserved.

`GeosunSplat` is a proprietary clean-room C++23 / CUDA 3D Gaussian Splatting (3DGUT) trainer and lightweight Win32 / D3D11 GUI viewer designed for `GeosunPre` `SceneBundle v3` / `supervision.pack` datasets.

## Module Map

- `src/base/`: `Result<T>` / `Status`, `GSPLAT_CUDA_CHECK`, `GpuBuffer<T>` / `PinnedBuffer<T>`, CUDA VMM `PhaseArena`, thread-safe `geosun::splat::log`, Win32/UTF-8 platform & PNG screenshot helpers.
- `src/model/`: `TrainConfig` (X-macro `train_config.def` + JSON), `CameraFrameMeta`, `OrientedCropBox`, `GaussianModel`, `SkyboxSH`.
- `src/io/`: `scene_bundle.h`, `scene_policy.{hpp,cpp}`, `colmap_reader.{hpp,cpp}`, `nvjpeg_decoder.{hpp,cu}`, `frame_prefetcher.{hpp,cu}`, `ply_io.{hpp,cpp}`, `sog_io.{hpp,cu}`, `checkpoint_io.{hpp,cpp}`.
- `src/engine/`:
  - `raster/`: CUDA forward/backward 3DGUT tile rasterizer (`raster_api.hpp`, `raster_forward.cu`, `raster_backward.cu`).
  - `appearance/`: `PhysicalAppearanceChain`.
  - `losses/`: photometric (L1/D-SSIM/Sobel/thin-structure/color-variance), geometry (metric depth Huber, camera normal, distortion), `GrazingSurfelPrior`.
  - `optim/`: fused `JointAdamOptimizer`.
  - `density/`: `MrnfController` + Morton spatial reordering.
  - `eval/`: `DiffuseEvaluator`.
  - `trainer.{hpp,cpp}`: main training loop orchestrating Phase A (`PhaseArena` rasterize) and Phase B (appearance, losses, backward, Adam, MRNF).
- `src/app/`: CLI parser (standard + `GSPLAT_DELIVERY_MODE=1` `gs_train`), `RuntimeContext` (`scene_bundle` -> `scene_policy` -> `ColmapReader`), `HeadlessRunner` (`train_progress.jsonl`, Win32 `--cancel-event`), and async `TrainingSession`.
- `src/gui/`: Win32/D3D11 host, CUDA-D3D11 interop renderer, Spirula-style `NavCamera`, `ImageCompare`, 2-tier `ParamsPanel`, `ViewportStage`.
- `tests/`: Unified GoogleTest/CTest suite (`geosunsplat_tests`: `test_base_io.cpp`, `test_raster.cpp`, `test_train.cpp`, `test_app_cli.cpp`).

## Build & Verification (Windows x64)

Always initialize MSVC x64 and run `chcp 65001` with `-DENABLE_COMPILER_CACHE=OFF` so Ninja tracks `/showIncludes` dependencies cleanly on Chinese Windows.

- **GUI + Headless (`windows-release`)**:
  ```cmd
  scripts\build-windows-release.cmd
  build-windows-release\GeosunSplat.exe --version
  build-windows-release\GeosunSplat.exe --headless --help
  ```
- **Headless / Delivery (`windows-headless` / `windows-delivery`)**:
  ```cmd
  cmake --preset windows-headless
  cmake --build build-windows-headless --target GeosunSplat
  cmake --preset windows-delivery
  cmake --build build-windows-delivery --target GeosunSplat
  ```
- **Tests (`build-tests`)**:
  ```cmd
  cmake --preset windows-headless -B build-tests -DGSPLAT_BUILD_TESTS=ON
  cmake --build build-tests --target geosunsplat_tests
  ctest --test-dir build-tests --output-on-failure
  ```
