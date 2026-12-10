# Agent Guide (`GeosunSplat`)

This repository holds `GeosunSplat`, a native C++23/CUDA 3D Gaussian Splatting trainer and lightweight Win32/D3D11 GUI viewer derived from LichtFeld Studio.

## Targets & Architecture

- **`GeosunSplat.exe`** (Windows) / **`GeosunSplat`** (Linux) (`src/app/`, optional `src/gui/`): Unified desktop trainer & viewer and headless CLI executable. Built with `-DGSPLAT_ENABLE_GUI=ON` on Windows for the Win32 + Direct3D 11 + Dear ImGui + ImPlot GUI (`gsplat_gui`) using CUDA-D3D11 interop directly with the CUDA/gsplat rasterizer (`gsplat_raster_backend`), or with `-DGSPLAT_ENABLE_GUI=OFF` for a headless-only build (zero GUI dependencies).
- **Workflow & Runtime Paths**: Direct `dataset (scene.dat + built-in tuned defaults, with optional --config JSON override) -> output (.ply / .sog / .resume)` workflow with no `.licht` project files and no global user directory (`%USERPROFILE%/.lichtfeld` removed). Logs resolve via `--log-file` -> `GSPLAT_LOG_DIR` -> `<output>/logs` -> `<exe_dir>/logs` -> console-only fallback.

## Module Map

- `src/app/`: Unified executable entrypoint (`GeosunSplat`), CLI parser, multi-GPU selection (`--gpu` / `GSPLAT_GPU_DEVICE`), runtime context, training session, and headless runner (`gsplat_app`).
- `src/gui/`: Win32/D3D11 host, Graphite Neutral theme, Spirula-style navigation camera, live training session, searchable parameters panel, and ImageCompare view (`gsplat_gui`, built when `GSPLAT_ENABLE_GUI=ON`).
- `src/training/`: Trainer loop, strategies (`mrnf`, `mcmc`), losses, PPISP, CropBox mask, metrics (PSNR/SSIM/LPIPS), and exporters (PLY/SOG/checkpoint) (`gsplat_training`, `gsplat_training_kernels`, `gsplat_adam_cuda`, `gsplat_depth_anchor`, `gsplat_raster_backend`).
- `src/io/`: Dataset loaders, nvImageCodec pipelined loader, checkpoints, PLY/SOG I/O (`gsplat_io`, `gsplat_io_cuda`).
- `src/core/`: Tensor runtime, CUDA kernels, memory arena, LPIPS evaluation kernels, parameters, logger, runtime path resolution, crash handler (`gsplat_core`, `gsplat_core_cuda`, `gsplat_tensor_kernels`, `gsplat_nn_kernels`, `gsplat_logger`).
- `src/geometry/`: `EuclideanTransform`, `BoundingBox`, and geometry utilities (`gsplat_geometry`).
- `src/diagnostics/`: Structured diagnostic reporting (`gsplat_diagnostics`).
- `cmake/vcpkg-overlays/`: Vendored vcpkg overlay ports referenced by `vcpkg-configuration.json`.
- `tests/`: Minimal CTest/GTest regression suite (`geosunsplat_tests`, enabled with `-DGSPLAT_BUILD_TESTS=ON`).

## Upstream Sync Note

Internal C++ namespaces (`lfs::*`), export macros (`LFS_CORE_API`, etc.), and `src/` layouts are intentionally preserved alongside GPLv3/SPDX headers to keep cherry-picking upstream fixes low-conflict.

## Build & Smoke Verification (Windows)

On Chinese Windows systems, initialize MSVC and switch the console code page to UTF-8 (`chcp 65001`) with compiler cache disabled so Ninja tracks `/showIncludes` header dependencies properly.

- **Build GUI + run smoke test (`windows-release`)**:
  ```cmd
  scripts\build-windows-release.cmd
  ```
  Or manually inside an MSVC x64 UTF-8 (`chcp 65001`) shell:
  ```cmd
  cmake --preset windows-release -DENABLE_COMPILER_CACHE=OFF
  cmake --build build-windows-release --target GeosunSplat
  build-windows-release\GeosunSplat.exe --version
  build-windows-release\GeosunSplat.exe --headless --help
  ```

- **Build Headless (`windows-headless`)**:
  ```cmd
  cmake --preset windows-headless -DENABLE_COMPILER_CACHE=OFF
  cmake --build build-windows-headless --target GeosunSplat
  build-windows-headless\GeosunSplat.exe --version
  build-windows-headless\GeosunSplat.exe --headless --help
  ```

- **Build & Run Tests**:
  ```cmd
  cmake --preset windows-headless -B build-tests -DGSPLAT_BUILD_TESTS=ON -DENABLE_COMPILER_CACHE=OFF
  cmake --build build-tests --target geosunsplat_tests
  ctest --test-dir build-tests --output-on-failure
  ```
