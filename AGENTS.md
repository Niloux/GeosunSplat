# Agent Guide (`LichtFeld-Studio-slim`)

This repository is the slimmed Windows/CUDA branch of LichtFeld Studio focused on fast Gaussian Splatting training and a lightweight native GUI.

## Targets & Architecture

- **`LichtFeld-Slim.exe`** (`src/slim_gui/`): Native Win32 + Direct3D 11 + Dear ImGui + ImPlot desktop trainer & viewer using CUDA-D3D11 interop directly with the CUDA/gsplat rasterizer (`fastlfs_backend` / `gsplat_backend_lfs`).
- **`geosun_3dgs_train.exe`** (`src/train_cli/`, target `lfs_train`): Headless CLI trainer built with `LFS_TRAINER_ONLY=ON` (zero GUI dependencies).

## Module Map

- `src/slim_gui/`: Win32/D3D11 host, Graphite Neutral theme, Spirula-style navigation camera, live training session, searchable parameters panel, and ImageCompare view.
- `src/train_cli/`: Headless training executable entrypoint.
- `src/training/`: Trainer loop, strategies (`mrnf`, `mcmc`, `default`), losses, PPISP, CropBox mask, metrics (PSNR/SSIM/LPIPS), and exporters (PLY/SOG/checkpoint).
- `src/io/`: Dataset loaders, nvImageCodec pipelined loader, checkpoints, PLY/SOG/SPZ/USD I/O.
- `src/core/`: Tensor runtime, CUDA kernels, memory arena, LPIPS evaluation kernels, parameters, logger, crash handler.
- `src/geometry/`: `EuclideanTransform`, `BoundingBox`, and geometry utilities.
- `src/diagnostics/`: Structured diagnostic reporting.
- `src/app/include/app/headless_run_coordinator.hpp`: Shared coordinator header for headless CLI execution.

## Build & Smoke Verification (Windows)

On Chinese Windows systems, initialize MSVC and switch the console code page to UTF-8 (`chcp 65001`) with compiler cache disabled so Ninja tracks `/showIncludes` header dependencies properly.

- **Build GUI + run smoke test (`windows-release`)**:
  ```cmd
  scripts\build-windows-release.cmd
  ```
  Or manually inside an MSVC x64 UTF-8 (`chcp 65001`) shell:
  ```cmd
  cmake --preset windows-release -DENABLE_COMPILER_CACHE=OFF
  cmake --build build-windows-release --target LichtFeld-Slim
  build-windows-release\LichtFeld-Slim.exe --version
  ```

- **Build Headless Trainer (`windows-trainer`)**:
  ```cmd
  cmake --preset windows-trainer -DENABLE_COMPILER_CACHE=OFF
  cmake --build build-windows-trainer --target lfs_train
  build-windows-trainer\geosun_3dgs_train.exe --version
  ```
